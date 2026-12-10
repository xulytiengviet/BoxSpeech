#!/usr/bin/env python3
"""BoxSpeech-nano inference with onnxruntime (CPU or GPU) - batched, for large jobs.

Features: kaldi-native-fbank, 80 mel bins (same settings as sherpa-onnx). Decoding implemented here on the ONNX
encoder/decoder/joiner: greedy (max 1 symbol per frame) or modified beam search (hypotheses merged by log-add,
best = highest total log-probability).

Examples:
  python infer_onnxruntime.py audio.wav                                   # fp32, greedy, GPU if available else CPU
  python infer_onnxruntime.py --device cpu --decoding beam a.wav b.wav    # force CPU
  python infer_onnxruntime.py --list files.txt --output hyps.tsv --batch-size 32
"""
import argparse
import sys
import time

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

from boxspeech_common import SAMPLE_RATE, get_model_dir, load_audio, model_paths, pieces_to_text, read_tokens

LOG_EPS = float(np.log(1e-10))  # padding value for features
ort.set_default_logger_severity(3)  # hide onnxruntime performance hints


def fbank(x: np.ndarray) -> np.ndarray:
    """mono float32 [-1, 1] at 16 kHz -> (frames, 80) log-mel features."""
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    f = knf.OnlineFbank(opts)
    f.accept_waveform(SAMPLE_RATE, x.tolist())
    f.input_finished()
    return np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).astype(np.float32)


def log_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


class BoxSpeechOnnx:
    def __init__(self, model_dir, precision="fp32", device="auto", num_threads=4):
        """device: 'auto' (GPU if onnxruntime-gpu and a CUDA GPU are available, else CPU), 'cuda' or 'cpu'."""
        p = model_paths(model_dir, precision)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        want_gpu = device in ("auto", "cuda")
        has_cuda_ep = "CUDAExecutionProvider" in ort.get_available_providers()
        if want_gpu and has_cuda_ep:
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:  # noqa: BLE001  missing CUDA libraries -> CPU fallback below
                    pass
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), "CPUExecutionProvider"]
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        else:
            providers = ["CPUExecutionProvider"]
        try:
            self.encoder, self.decoder, self.joiner = (
                ort.InferenceSession(p[n], so, providers=providers) for n in ("encoder", "decoder", "joiner"))
        except Exception:  # noqa: BLE001  CUDA provider failed to start -> CPU
            self.encoder, self.decoder, self.joiner = (
                ort.InferenceSession(p[n], so, providers=["CPUExecutionProvider"]) for n in ("encoder", "decoder", "joiner"))
        self.device = "cuda" if self.encoder.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        if device == "cuda" and self.device == "cpu":
            reason = "no GPU usable" if has_cuda_ep else "onnxruntime-gpu not installed"
            print(f"warning: CUDA requested but {reason}; running on CPU", file=sys.stderr)
        print(f"device: {self.device}", file=sys.stderr)
        self.context_size = int(self.decoder.get_modelmeta().custom_metadata_map.get("context_size", 2))
        self.tokens = read_tokens(p["tokens"])
        self.blank = 0
        self.unk = next((i for i, s in self.tokens.items() if s == "<unk>"), None)

    # ---- network calls
    def run_decoder(self, contexts):
        y = np.asarray(contexts, dtype=np.int64).reshape(-1, self.context_size)
        return self.decoder.run(None, {"y": y})[0]

    def run_joiner(self, enc, dec):
        return self.joiner.run(None, {"encoder_out": np.ascontiguousarray(enc, dtype=np.float32),
                                      "decoder_out": np.ascontiguousarray(dec, dtype=np.float32)})[0]

    def encode(self, waveforms):
        feats = [fbank(x) for x in waveforms]
        lens = np.asarray([f.shape[0] for f in feats], dtype=np.int64)
        x = np.full((len(feats), int(lens.max()), 80), LOG_EPS, dtype=np.float32)
        for i, f in enumerate(feats):
            x[i, :f.shape[0]] = f
        enc, enc_lens = self.encoder.run(None, {"x": x, "x_lens": lens})
        return enc, enc_lens

    # ---- search
    def greedy(self, enc, lens):
        n, c = enc.shape[0], self.context_size
        hyps = [[self.blank] * c for _ in range(n)]
        dec = self.run_decoder([h[-c:] for h in hyps])
        for t in range(int(lens.max())):
            active = np.nonzero(lens > t)[0]
            best = self.run_joiner(enc[active, t], dec[active]).argmax(-1)
            emitted = [int(i) for i, k in zip(active, best) if k != self.blank]
            if not emitted:
                continue
            for i, k in zip(active, best):
                if k != self.blank:
                    hyps[i].append(int(k))
            dec[emitted] = self.run_decoder([hyps[i][-c:] for i in emitted])
        return [h[c:] for h in hyps]

    def beam_search(self, enc, lens, beam=4):
        n, c = enc.shape[0], self.context_size
        beams = [{(self.blank,) * c: 0.0} for _ in range(n)]  # token tuple -> total log-prob
        cache = {}
        for t in range(int(lens.max())):
            active = [i for i in range(n) if lens[i] > t]
            rows, owner = [], []
            for i in active:
                for ys, score in beams[i].items():
                    rows.append((ys, score))
                    owner.append(i)
            new_ctx = list({ys[-c:] for ys, _ in rows if ys[-c:] not in cache})
            if new_ctx:
                for ctx, vec in zip(new_ctx, self.run_decoder(new_ctx)):
                    cache[ctx] = vec
            dec = np.stack([cache[ys[-c:]] for ys, _ in rows])
            logp = log_softmax(self.run_joiner(enc[np.asarray(owner), t], dec))
            logp += np.asarray([s for _, s in rows], dtype=np.float32)[:, None]
            vocab = logp.shape[1]
            start = 0
            for i in active:
                h = len(beams[i])
                flat = logp[start:start + h].reshape(-1)
                k = min(beam, flat.size)
                nxt = {}
                for f in np.argpartition(-flat, k - 1)[:k]:
                    r, tok = divmod(int(f), vocab)
                    ys = rows[start + r][0]
                    if tok not in (self.blank, self.unk):
                        ys = ys + (tok,)
                    v = float(flat[f])
                    nxt[ys] = np.logaddexp(nxt[ys], v) if ys in nxt else v
                beams[i] = nxt
                start += h
            if len(cache) > 200000:
                cache.clear()
        return [list(max(b.items(), key=lambda kv: kv[1])[0][c:]) for b in beams]

    def transcribe(self, waveforms, decoding="greedy", beam=4):
        """waveforms: list of mono float32 arrays at 16 kHz -> list of texts."""
        enc, lens = self.encode(waveforms)
        ids = self.beam_search(enc, lens, beam) if decoding == "beam" else self.greedy(enc, lens)
        return [pieces_to_text([self.tokens.get(int(i), "") for i in h]) for h in ids]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="*", help="audio files (wav/flac/ogg/...; any sample rate, mono or stereo)")
    ap.add_argument("--list", help="text file with one audio path per line")
    ap.add_argument("--model-dir", help="local model directory (default: download from Hugging Face)")
    ap.add_argument("--precision", choices=["fp32", "int8"], default="fp32",
                    help="fp32 is recommended on GPU; int8 is smaller and meant for CPU")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto: GPU when onnxruntime-gpu and a CUDA GPU are available, otherwise CPU")
    ap.add_argument("--decoding", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--num-threads", type=int, default=4, help="onnxruntime intra-op threads (use 1 on GPU)")
    ap.add_argument("--batch-size", type=int, default=16, help="files decoded together (sort by length for speed)")
    ap.add_argument("--output", help="write 'path<TAB>text' lines here instead of stdout")
    args = ap.parse_args()

    files = list(args.audio)
    if args.list:
        with open(args.list, encoding="utf-8") as f:
            files += [line.strip() for line in f if line.strip()]
    if not files:
        ap.error("no audio given")

    model = BoxSpeechOnnx(get_model_dir(args.model_dir, args.precision), args.precision, args.device, args.num_threads)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    audio_sec = decode_sec = 0.0
    for i in range(0, len(files), args.batch_size):
        batch = files[i:i + args.batch_size]
        wavs = [load_audio(f) for f in batch]
        t0 = time.perf_counter()
        texts = model.transcribe(wavs, args.decoding, args.beam)
        decode_sec += time.perf_counter() - t0
        audio_sec += sum(len(w) for w in wavs) / SAMPLE_RATE
        for f, t in zip(batch, texts):
            print(f"{f}\t{t}", file=out, flush=True)
    if out is not sys.stdout:
        out.close()
    print(f"{len(files)} files, {audio_sec:.1f} s audio, RTF {decode_sec / max(audio_sec, 1e-9):.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
