"""Command line: boxspeech audio.wav [more files] [options]"""
import argparse
import sys
import time

from . import SAMPLE_RATE, __version__, load, load_audio


def main(argv=None):
    ap = argparse.ArgumentParser(prog="boxspeech", description="Offline Vietnamese speech recognition (BoxSpeech).")
    ap.add_argument("audio", nargs="*", help="audio files (wav/flac/ogg/...; any sample rate, mono or stereo)")
    ap.add_argument("--list", help="text file with one audio path per line")
    ap.add_argument("--model", default="nano", help="model name, Hugging Face repo id or local directory (default: nano)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--backend", choices=["auto", "sherpa", "onnxruntime"], default="auto",
                    help="auto: sherpa-onnx on CPU, onnxruntime on GPU")
    ap.add_argument("--precision", choices=["int8", "fp32"], default=None,
                    help="default: int8 with sherpa-onnx, fp32 with onnxruntime")
    ap.add_argument("--decoding", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--beam", type=int, default=4, help="active paths for --decoding beam")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("-o", "--output", help="write 'path<TAB>text' lines to this file instead of stdout")
    ap.add_argument("--version", action="version", version=f"boxspeech {__version__}")
    args = ap.parse_args(argv)

    files = list(args.audio)
    if args.list:
        with open(args.list, encoding="utf-8") as f:
            files += [line.strip() for line in f if line.strip()]
    if not files:
        ap.error("no audio given")

    model = load(args.model, args.device, args.backend, args.precision, args.decoding, args.beam, args.num_threads)
    print(f"{model!r}", file=sys.stderr)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    audio_sec = decode_sec = 0.0
    try:
        for i in range(0, len(files), args.batch_size):
            batch = files[i:i + args.batch_size]
            wavs = [load_audio(f) for f in batch]
            t0 = time.perf_counter()
            texts = model.transcribe_waveforms(wavs)
            decode_sec += time.perf_counter() - t0
            audio_sec += sum(len(w) for w in wavs) / SAMPLE_RATE
            for f, t in zip(batch, texts):
                print(f"{f}\t{t}", file=out, flush=True)
    finally:
        if out is not sys.stdout:
            out.close()
    print(f"{len(files)} files, {audio_sec:.1f} s audio, RTF {decode_sec / max(audio_sec, 1e-9):.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
