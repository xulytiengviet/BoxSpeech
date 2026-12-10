"""BoxSpeech: offline Vietnamese speech recognition (ONNX, CPU / GPU / on-device).

    import boxspeech
    model = boxspeech.load("nano")                 # downloads contextboxai/BoxSpeech-nano on first use
    print(model.transcribe("audio.wav"))
    print(model.transcribe(["a.wav", "b.flac"]))   # list in -> list out
"""
from .common import MAX_SEGMENT_S, MODELS, SAMPLE_RATE, load_audio, prepare_waveform, split_audio

__version__ = "0.1.4"
__all__ = ["load", "BoxSpeech", "MODELS", "SAMPLE_RATE", "MAX_SEGMENT_S", "load_audio", "split_audio", "__version__"]


def _cuda_available() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _ort_backend_available() -> bool:
    try:
        import kaldi_native_fbank  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


class BoxSpeech:
    """A loaded model. Use boxspeech.load() to create one."""

    def __init__(self, model="nano", device="auto", backend="auto", precision=None, decoding="greedy", beam=4,
                 num_threads=4):
        from .common import get_model_dir
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be 'auto', 'cpu' or 'cuda'")
        if backend not in ("auto", "sherpa", "onnxruntime"):
            raise ValueError("backend must be 'auto', 'sherpa' or 'onnxruntime'")
        if decoding not in ("greedy", "beam"):
            raise ValueError("decoding must be 'greedy' or 'beam'")
        if backend == "sherpa" and device == "cuda":
            raise ValueError("the sherpa backend runs on CPU only; use backend='onnxruntime' for GPU")
        if backend == "auto":
            gpu = device == "cuda" or (device == "auto" and _cuda_available())
            if gpu and not _ort_backend_available():
                import warnings
                warnings.warn("GPU needs pip install 'boxspeech[gpu]'; running on CPU with sherpa-onnx", stacklevel=3)
                gpu = False
            backend = "onnxruntime" if gpu else "sherpa"
        if precision is None:
            precision = "int8" if backend == "sherpa" else "fp32"
        if precision not in ("int8", "fp32"):
            raise ValueError("precision must be 'int8' or 'fp32'")
        self.backend, self.precision, self.decoding, self.beam = backend, precision, decoding, beam
        model_dir = get_model_dir(model, precision)
        if backend == "sherpa":
            from .sherpa_backend import BoxSpeechSherpa
            self._impl = BoxSpeechSherpa(model_dir, precision, decoding, beam, num_threads)
        else:
            try:
                from .ort_backend import BoxSpeechOnnx
            except ImportError as e:
                raise ImportError("the onnxruntime backend needs: pip install 'boxspeech[gpu]' (GPU) or "
                                  "'boxspeech[onnxruntime]' (CPU)") from e
            self._impl = BoxSpeechOnnx(model_dir, precision, device, num_threads)
        self.device = self._impl.device

    def __repr__(self):
        return (f"BoxSpeech(backend={self.backend!r}, device={self.device!r}, precision={self.precision!r}, "
                f"decoding={self.decoding!r})")

    def transcribe_waveforms(self, waveforms):
        """list of short mono float32 numpy arrays at 16 kHz, values in [-1, 1] -> list of texts (one batch, no
        splitting; use transcribe() for long audio)."""
        from .common import pad_min
        waveforms = [pad_min(w) for w in waveforms]
        if self.backend == "sherpa":
            return self._impl.transcribe(waveforms)
        return self._impl.transcribe(waveforms, self.decoding, self.beam)

    @staticmethod
    def _to_waveform(x):
        import numpy as np
        if isinstance(x, np.ndarray):
            return prepare_waveform(x)
        return load_audio(x)

    def _segments(self, items, batch_size, max_segment_s, errors):
        """Yield (index, segments or exception) in input order; segments: list of (start_s, end_s, text).

        Every input is split into segments of at most max_segment_s, and segments from all inputs are decoded
        together in batches of batch_size, so memory use does not grow with the audio length."""
        batch_size = batch_size or (16 if self.device == "cuda" else 4)  # CPU: small batches keep memory low
        pending, parts, count, done = [], {}, {}, {}
        nxt = 0

        def flush():
            order = sorted(range(len(pending)), key=lambda k: pending[k][3].shape[0])  # less padding
            texts = self.transcribe_waveforms([pending[k][3] for k in order])
            for k, text in zip(order, texts):
                i, s, e, _ = pending[k]
                parts[i].append((s / SAMPLE_RATE, e / SAMPLE_RATE, text))
            pending.clear()
            for i in [i for i in parts if len(parts[i]) == count[i]]:
                done[i] = sorted(parts.pop(i))

        for i, item in enumerate(items):
            try:
                x = self._to_waveform(item)
            except Exception as e:  # noqa: BLE001
                if errors == "raise":
                    raise
                done[i] = e
            else:
                spans = split_audio(x, max_segment_s)
                parts[i], count[i] = [], len(spans)
                for s, e in spans:
                    pending.append((i, s, e, x[s:e]))
                    if len(pending) >= batch_size:
                        flush()
            while nxt in done:
                yield nxt, done.pop(nxt)
                nxt += 1
        if pending:
            flush()
        while nxt in done:
            yield nxt, done.pop(nxt)
            nxt += 1

    @staticmethod
    def _join(segments):
        return " ".join(t for _, _, t in segments if t)

    def transcribe(self, audio, batch_size=None, max_segment_s=MAX_SEGMENT_S):
        """audio: file path, numpy array (mono 16 kHz float32) or a list of them -> str, or a list of str.

        Audio of any length is accepted: it is split at pauses into segments of at most max_segment_s seconds,
        decoded in batches of batch_size segments (default: 4 on CPU, 16 on GPU), and the segment texts are joined."""
        single, items = self._as_items(audio)
        texts = [self._join(seg) for _, seg in self._segments(items, batch_size, max_segment_s, "raise")]
        return texts[0] if single else texts

    def transcribe_segments(self, audio, batch_size=None, max_segment_s=MAX_SEGMENT_S):
        """Like transcribe(), but returns a list of {"start", "end", "text"} (seconds) per input."""
        single, items = self._as_items(audio)
        out = [[{"start": round(s, 2), "end": round(e, 2), "text": t} for s, e, t in seg if t]
               for _, seg in self._segments(items, batch_size, max_segment_s, "raise")]
        return out[0] if single else out

    @staticmethod
    def _as_items(audio):
        import numpy as np
        single = isinstance(audio, (str, bytes, np.ndarray)) or hasattr(audio, "__fspath__")
        return single, ([audio] if single else list(audio))


def load(model="nano", device="auto", backend="auto", precision=None, decoding="greedy", beam=4, num_threads=4):
    """Load a BoxSpeech model.

    model: "nano" (default), a Hugging Face repo id or a local directory with the ONNX files.
    device: "auto" (GPU when onnxruntime-gpu and a CUDA GPU are available, else CPU), "cpu" or "cuda".
    backend: "auto" (sherpa-onnx on CPU, onnxruntime on GPU), "sherpa" or "onnxruntime".
    precision: "int8" or "fp32"; default int8 for sherpa-onnx (CPU), fp32 for onnxruntime.
    decoding: "greedy" or "beam" (modified beam search with `beam` active paths).
    """
    return BoxSpeech(model, device, backend, precision, decoding, beam, num_threads)
