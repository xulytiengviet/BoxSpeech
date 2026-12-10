"""Command line: boxspeech audio.wav [more files] [options]"""
import argparse
import os
import sys
import time

from . import MAX_SEGMENT_S, __version__, load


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
    ap.add_argument("--batch-size", type=int, default=None, help="segments decoded together (default: 4 on CPU, 16 on GPU)")
    ap.add_argument("--max-segment", type=float, default=MAX_SEGMENT_S,
                    help=f"long audio is split at pauses into segments of at most this many seconds "
                         f"(default: {MAX_SEGMENT_S:g})")
    ap.add_argument("--segments", action="store_true",
                    help="print one line per segment with start/end times: 'path<TAB>start<TAB>end<TAB>text'")
    ap.add_argument("-o", "--output", help="write 'path<TAB>text' lines to this file instead of stdout")
    ap.add_argument("--version", action="version", version=f"boxspeech {__version__}")
    args = ap.parse_args(argv)

    files = list(args.audio)
    if args.list:
        with open(args.list, encoding="utf-8") as f:
            files += [line.strip() for line in f if line.strip()]
    if not files:
        ap.error("no audio given")

    missing = [f for f in files if not os.path.isfile(f)]
    for f in missing:
        print(f"error: file not found: {f}", file=sys.stderr)
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        return 1

    model = load(args.model, args.device, args.backend, args.precision, args.decoding, args.beam, args.num_threads)
    print(f"{model!r}", file=sys.stderr)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    audio_sec, failed, t0 = 0.0, len(missing), time.perf_counter()
    try:
        for i, segs in model._segments(files, args.batch_size, args.max_segment, errors="skip"):
            if isinstance(segs, Exception):
                failed += 1
                print(f"error: {files[i]}: {segs}", file=sys.stderr)
                continue
            audio_sec += segs[-1][1] if segs else 0.0
            if args.segments:
                for s, e, t in segs:
                    if t:
                        print(f"{files[i]}\t{s:.2f}\t{e:.2f}\t{t}", file=out, flush=True)
            else:
                print(f"{files[i]}\t{model._join(segs)}", file=out, flush=True)
    finally:
        if out is not sys.stdout:
            out.close()
    sec = time.perf_counter() - t0
    print(f"{len(files) - failed + len(missing)} files, {audio_sec:.1f} s audio, {sec:.1f} s, "
          f"RTF {sec / max(audio_sec, 1e-9):.4f}" + (f", {failed} failed" if failed else ""), file=sys.stderr)
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
