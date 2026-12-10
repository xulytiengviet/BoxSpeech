"""BoxSpeech: offline Vietnamese speech recognition (ONNX, CPU / GPU / on-device).

    import boxspeech
    model = boxspeech.load("nano")                 # downloads contextboxai/BoxSpeech-nano on first use
    print(model.transcribe("audio.wav"))
    print(model.transcribe(["a.wav", "b.flac"]))   # list in -> list out
"""
from .common import MODELS, SAMPLE_RATE, load_audio

__version__ = "0.1.0"
__all__ = ["load", "BoxSpeech", "MODELS", "SAMPLE_RATE", "load_audio", "__version__"]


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
        """list of mono float32 numpy arrays at 16 kHz, values in [-1, 1] -> list of texts."""
        if self.backend == "sherpa":
            return self._impl.transcribe(waveforms)
        return self._impl.transcribe(waveforms, self.decoding, self.beam)

    def transcribe(self, audio, batch_size=16):
        """audio: file path, numpy array (mono, 16 kHz) or a list of them. Returns a str for one input, else a list."""
        import numpy as np
        single = isinstance(audio, (str, np.ndarray)) or hasattr(audio, "__fspath__")
        items = [audio] if single else list(audio)
        texts = []
        for i in range(0, len(items), batch_size):
            batch = [load_audio(str(x)) if not isinstance(x, np.ndarray) else np.asarray(x, dtype=np.float32)
                     for x in items[i:i + batch_size]]
            texts += self.transcribe_waveforms(batch)
        return texts[0] if single else texts


def load(model="nano", device="auto", backend="auto", precision=None, decoding="greedy", beam=4, num_threads=4):
    """Load a BoxSpeech model.

    model: "nano" (default), a Hugging Face repo id or a local directory with the ONNX files.
    device: "auto" (GPU when onnxruntime-gpu and a CUDA GPU are available, else CPU), "cpu" or "cuda".
    backend: "auto" (sherpa-onnx on CPU, onnxruntime on GPU), "sherpa" or "onnxruntime".
    precision: "int8" or "fp32"; default int8 for sherpa-onnx (CPU), fp32 for onnxruntime.
    decoding: "greedy" or "beam" (modified beam search with `beam` active paths).
    """
    return BoxSpeech(model, device, backend, precision, decoding, beam, num_threads)
