"""Audio loading, model download and detokenization shared by the backends."""
import os
from math import gcd

import numpy as np

SAMPLE_RATE = 16000
MIN_SAMPLES = int(0.2 * SAMPLE_RATE)  # clips shorter than 0.2 s are zero-padded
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
    return snapshot_download(repo, allow_patterns=patterns)


def load_audio(path: str) -> np.ndarray:
    """Read an audio file -> mono float32 in [-1, 1] at 16 kHz."""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, sr)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[0] < MIN_SAMPLES:
        x = np.pad(x, (0, MIN_SAMPLES - x.shape[0]))
    return x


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
