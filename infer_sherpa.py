#!/usr/bin/env python3
"""BoxSpeech-nano inference with sherpa-onnx (CPU; same runtime as the Android/iOS builds of sherpa-onnx).

Examples:
  python infer_sherpa.py audio1.wav audio2.flac                      # int8, greedy, model downloaded from Hugging Face
  python infer_sherpa.py --decoding beam --beam 4 audio.wav          # modified beam search
  python infer_sherpa.py --precision fp32 --model-dir ./BoxSpeech-nano audio.wav
  python infer_sherpa.py --list files.txt --output hyps.tsv          # one audio path per line -> "path<TAB>text"
"""
import argparse
import sys
import time

import sherpa_onnx

from boxspeech_common import SAMPLE_RATE, get_model_dir, load_audio, model_paths, pieces_to_text


def build_recognizer(model_dir, precision="int8", decoding="greedy", beam=4, num_threads=4):
    p = model_paths(model_dir, precision)
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=p["encoder"], decoder=p["decoder"], joiner=p["joiner"], tokens=p["tokens"],
        num_threads=num_threads, sample_rate=SAMPLE_RATE, feature_dim=80,
        decoding_method="modified_beam_search" if decoding == "beam" else "greedy_search",
        max_active_paths=beam, provider="cpu")


def transcribe(recognizer, waveforms):
    """waveforms: list of mono float32 arrays at 16 kHz -> list of texts."""
    streams = []
    for x in waveforms:
        s = recognizer.create_stream()
        s.accept_waveform(SAMPLE_RATE, x)
        streams.append(s)
    recognizer.decode_streams(streams)
    return [pieces_to_text(list(s.result.tokens)) for s in streams]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="*", help="audio files (wav/flac/ogg/...; any sample rate, mono or stereo)")
    ap.add_argument("--list", help="text file with one audio path per line")
    ap.add_argument("--model-dir", help="local model directory (default: download from Hugging Face)")
    ap.add_argument("--precision", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--decoding", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--beam", type=int, default=4, help="active paths for --decoding beam")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16, help="files decoded together")
    ap.add_argument("--output", help="write 'path<TAB>text' lines here instead of stdout")
    args = ap.parse_args()

    files = list(args.audio)
    if args.list:
        with open(args.list, encoding="utf-8") as f:
            files += [line.strip() for line in f if line.strip()]
    if not files:
        ap.error("no audio given")

    rec = build_recognizer(get_model_dir(args.model_dir, args.precision), args.precision,
                           args.decoding, args.beam, args.num_threads)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    audio_sec = decode_sec = 0.0
    for i in range(0, len(files), args.batch_size):
        batch = files[i:i + args.batch_size]
        wavs = [load_audio(f) for f in batch]
        t0 = time.perf_counter()
        texts = transcribe(rec, wavs)
        decode_sec += time.perf_counter() - t0
        audio_sec += sum(len(w) for w in wavs) / SAMPLE_RATE
        for f, t in zip(batch, texts):
            print(f"{f}\t{t}", file=out, flush=True)
    if out is not sys.stdout:
        out.close()
    print(f"{len(files)} files, {audio_sec:.1f} s audio, RTF {decode_sec / max(audio_sec, 1e-9):.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
