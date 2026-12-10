<p align="center"><img src="https://raw.githubusercontent.com/iamdinhthuan/BoxSpeech/main/docs/banner.png" alt="BoxSpeech" width="100%"></p>

# BoxSpeech

Offline Vietnamese speech recognition that is small enough for phones and fast on CPU and GPU.

> Research and non-commercial use only. For commercial use, contact dinhthuan02022001@gmail.com.

| Model | Parameters | Size | Hugging Face |
|---|---|---|---|
| BoxSpeech-nano | 14M | int8 19.6 MB · fp32 60.3 MB | [contextboxai/BoxSpeech-nano](https://huggingface.co/contextboxai/BoxSpeech-nano) |

Zipformer encoder + RNN-T (transducer), non-streaming. The output is cased and punctuated. Model files are downloaded from Hugging Face on first use.

## Architecture

![BoxSpeech-nano architecture](https://raw.githubusercontent.com/iamdinhthuan/BoxSpeech/main/docs/architecture.png)

## Installation

```bash
pip install boxspeech                  # CPU (sherpa-onnx)
pip install "boxspeech[gpu]"           # adds onnxruntime-gpu for CUDA GPUs (CUDA 12)
pip install "boxspeech[onnxruntime]"   # adds the onnxruntime backend on CPU
```

## Command line

```bash
boxspeech audio.wav                                  # GPU if available, otherwise CPU
boxspeech --decoding beam a.wav b.flac               # modified beam search (beam 4)
boxspeech --list files.txt -o hyps.tsv               # one path per line -> "path<TAB>text"
boxspeech --device cpu --precision fp32 audio.wav
boxspeech --segments meeting.m4a                     # long audio: "path<TAB>start<TAB>end<TAB>text" per segment
```

## Python

```python
import boxspeech

model = boxspeech.load("nano")                       # or load("nano", device="cpu", decoding="beam")
print(model.transcribe("audio.wav"))                 # -> str
print(model.transcribe(["a.wav", "b.flac"]))         # -> list[str]
print(model.transcribe(samples))                     # float32 numpy array, mono, 16 kHz, values in [-1, 1]
print(model.transcribe_segments("meeting.mp3"))      # -> [{"start": 0.0, "end": 13.4, "text": "..."}, ...]
```

## Long audio

Audio of any length is accepted. Audio up to 30 s is decoded in one piece; longer audio is split at pauses into
segments of at most 15 s (`max_segment_s`), the segments are decoded in batches (`batch_size`, default 4 on CPU and 16 on GPU) and the
texts are joined, so memory use stays flat. A 60-minute recording takes about 27 s on 8 CPU threads
(sherpa-onnx int8, about 1.2 GB RAM) and about 7 s on a GPU. Use `transcribe_segments()` or `--segments` to get
start/end times for each segment.

## Options

| Option | Default | Description |
|---|---|---|
| `model` | `nano` | Model name, Hugging Face repo id, or a local directory with `encoder/decoder/joiner(.int8).onnx` and `tokens.txt` |
| `device` | `auto` | `auto`: GPU when `boxspeech[gpu]` is installed and a CUDA GPU is present, otherwise CPU; `cpu`; `cuda` |
| `backend` | `auto` | `auto`: sherpa-onnx on CPU, onnxruntime on GPU; `sherpa`; `onnxruntime` |
| `precision` | automatic | int8 with sherpa-onnx (CPU), fp32 with onnxruntime (GPU) |
| `decoding` | `greedy` | `greedy` or `beam` |
| `beam` | 4 | Number of active paths for beam search |
| `max_segment_s` | 15 | (`transcribe`) audio longer than 30 s is split at pauses into segments of at most this length |
| `batch_size` | 4 CPU / 16 GPU | (`transcribe`) segments decoded together |

Input audio: wav/flac/ogg/mp3, mono or stereo, any sample rate (converted to 16 kHz mono). Other formats
(m4a, mp4, aac, webm, ...) are decoded with `ffmpeg` when it is installed.

The model files are downloaded once from Hugging Face; after that everything runs offline.

On Android/iOS, use the ONNX files from Hugging Face with the transducer `OfflineRecognizer` API of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

## Results

[vi-asr-bench](https://github.com/nhathoang0110/vi-asr-bench), offline mode, syllable-level WER (%). The full table, with other models for comparison, is on the Hugging Face model page.

![BoxSpeech-nano vs. other models on vi-asr-bench](https://raw.githubusercontent.com/iamdinhthuan/BoxSpeech/main/docs/bench_vs_models.png)

| BoxSpeech-nano | Avg group A | Avg group B |
|---|---:|---:|
| int8, greedy | 5.52 | 15.93 |
| int8, beam 4 | 5.35 | 15.59 |
| fp32, greedy | 5.46 | 15.89 |
| fp32, beam 4 | 5.30 | 15.58 |

Speed: sherpa-onnx int8, 4 CPU threads, greedy: RTF ≈ 0.007.

## License

**Research and non-commercial use only.**

- Code (this repository and the `boxspeech` PyPI package): [PolyForm Noncommercial 1.0.0](https://github.com/iamdinhthuan/BoxSpeech/blob/main/LICENSE)
- Model weights ([contextboxai/BoxSpeech-nano](https://huggingface.co/contextboxai/BoxSpeech-nano)): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

For commercial use, contact **dinhthuan02022001@gmail.com** for a commercial license.


## ViOS / CVNSS4.0 Studio (research integration)
- [Browser Studio source](docs/index.html) — text simulation, microphone/file, CVNSS converter, ViOS trit ABI, JSON/SRT.
- [Install native CPU or build Chrome WASM](VISPEECH.md). No bundled weights or WASM binaries. Original licensing is unchanged; research/non-commercial only.
