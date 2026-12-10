"""sherpa-onnx backend (CPU; same runtime as the sherpa-onnx Android/iOS builds)."""
import sherpa_onnx

from .common import SAMPLE_RATE, model_paths, pieces_to_text


class BoxSpeechSherpa:
    device = "cpu"

    def __init__(self, model_dir, precision="int8", decoding="greedy", beam=4, num_threads=4):
        p = model_paths(model_dir, precision)
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=p["encoder"], decoder=p["decoder"], joiner=p["joiner"], tokens=p["tokens"],
            num_threads=num_threads, sample_rate=SAMPLE_RATE, feature_dim=80,
            decoding_method="modified_beam_search" if decoding == "beam" else "greedy_search",
            max_active_paths=beam, provider="cpu")

    def transcribe(self, waveforms):
        streams = []
        for x in waveforms:
            s = self.recognizer.create_stream()
            s.accept_waveform(SAMPLE_RATE, x)
            streams.append(s)
        self.recognizer.decode_streams(streams)
        return [pieces_to_text(list(s.result.tokens)) for s in streams]
