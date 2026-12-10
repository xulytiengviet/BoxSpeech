"""Audio loading, model download and detokenization shared by the backends."""
import os
import shutil
import subprocess
from math import gcd

import numpy as np

SAMPLE_RATE = 16000
MIN_SAMPLES = int(0.2 * SAMPLE_RATE)  # clips shorter than 0.2 s are zero-padded
MAX_SEGMENT_S = 15.0  # audio longer than NO_SPLIT_S is split into segments of at most this length (at pauses)
NO_SPLIT_S = 30.0  # audio up to this length is decoded in one piece
MODELS = {"nano": "contextboxai/BoxSpeech-nano"}  # name -> Hugging Face repo
MODEL_FILES = ("encoder", "decoder", "joiner")


def model_paths(model_dir: str, precision: str = "int8") -> dict:
    """encoder/decoder/joiner/tokens paths inside model_dir. precision: 'int8' or 'fp32'."""
    suffix = ".int8.onnx" if precision == "int8" else ".onnx"
    paths = {name: os.path.join(model_dir, name + suffix) for name in MODEL_FILES}
    paths["tokens"] = os.path.join(model_dir, "tokens.txt")
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"missing model files: {missing}")
    return paths


def get_model_dir(model: str = "nano", precision: str = "int8") -> str:
    """model: a name from MODELS, a Hugging Face repo id or a local directory -> local directory with the ONNX files
    (only the files for the requested precision are downloaded)."""
    if os.path.isdir(model):
        return model
    repo = MODELS.get(model, model)
    from huggingface_hub import snapshot_download
    patterns = ["tokens.txt"] + ([f"{n}.int8.onnx" for n in MODEL_FILES] if precision == "int8"
                                 else [f"{n}.onnx" for n in MODEL_FILES])
    try:  # already downloaded: no network access (works offline)
        local = snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
        if all(os.path.exists(os.path.join(local, p)) for p in patterns):
            return local
    except Exception:  # noqa: BLE001  not in the cache yet
        pass
    return snapshot_download(repo, allow_patterns=patterns)


def _read_ffmpeg(path: str) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {r.stderr.decode(errors='ignore').strip()[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32)


def load_audio(path: str) -> np.ndarray:
    """Read an audio file -> mono float32 in [-1, 1] at 16 kHz.

    wav/flac/ogg/mp3 are read with soundfile; other formats (m4a, mp4, aac, webm, ...) need ffmpeg on PATH."""
    import soundfile as sf
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"audio file not found: {path}")
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001  format not supported by libsndfile
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(f"cannot read {path} ({e}); install ffmpeg to read m4a/mp4/aac/webm files") from e
        return prepare_waveform(_read_ffmpeg(path))
    return prepare_waveform(x.mean(axis=1), sr)


def prepare_waveform(x, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """numpy array (mono, or 2-D samples x channels) -> mono float32 at 16 kHz (resampled if needed)."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1) if x.shape[1] <= 8 else x.mean(axis=0)
    elif x.ndim != 1:
        raise ValueError(f"expected a 1-D (mono) or 2-D (samples, channels) array, got shape {x.shape}")
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    if sample_rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, int(sample_rate))
        x = resample_poly(x, SAMPLE_RATE // g, int(sample_rate) // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def pad_min(x: np.ndarray) -> np.ndarray:
    return np.pad(x, (0, MIN_SAMPLES - x.shape[0])) if x.shape[0] < MIN_SAMPLES else x


def split_audio(x: np.ndarray, max_seconds: float = MAX_SEGMENT_S, no_split_seconds: float = NO_SPLIT_S) -> list:
    """Split long audio into segments of at most max_seconds -> list of (start, end) sample indices.

    Each cut is placed at the quietest 100 ms in the last 40 % of the allowed length, so cuts fall in pauses
    between words whenever there is one. Audio not longer than max(max_seconds, no_split_seconds) is returned as one
    segment."""
    n = x.shape[0]
    limit = int(max_seconds * SAMPLE_RATE)
    if max_seconds <= 0 or n <= max(limit, int(no_split_seconds * SAMPLE_RATE)):
        return [(0, n)]
    hop = SAMPLE_RATE // 100  # 10 ms frames
    nf = n // hop
    energy = (x[:nf * hop].astype(np.float32).reshape(nf, hop) ** 2).mean(axis=1)
    energy = np.convolve(energy, np.ones(10, dtype=np.float32) / 10, mode="same")  # 100 ms smoothing
    lim_f, search_f = limit // hop, max(1, int(0.4 * limit) // hop)
    spans, start_f = [], 0
    while nf - start_f > lim_f:
        lo, hi = start_f + lim_f - search_f, start_f + lim_f
        cut_f = lo + int(np.argmin(energy[lo:hi]))
        spans.append((start_f * hop, cut_f * hop))
        start_f = cut_f
    spans.append((start_f * hop, n))
    return spans


def read_tokens(path: str) -> dict:
    """tokens.txt ('<symbol> <id>' per line) -> {id: symbol}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").rsplit(" ", 1)
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                out[int(parts[1])] = parts[0]
    return out


def pieces_to_text(pieces) -> str:
    """SentencePiece detokenization: '\u2581' -> space, <0xNN> byte-fallback pieces -> UTF-8, special symbols dropped."""
    buf, out = bytearray(), []

    def flush():
        if buf:
            out.append(buf.decode("utf-8", errors="ignore"))
            buf.clear()

    for s in pieces:
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            buf.append(int(s[3:5], 16))
            continue
        flush()
        if s in ("<blk>", "<unk>", "<sos/eos>", "<s>", "</s>"):
            continue
        out.append(s)
    flush()
    text = "".join(out).replace("\u2581", " ")
    text = "".join(c for c in text if c >= " " or c == "\t")
    return " ".join(text.split())
