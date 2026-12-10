<p align="center"><img src="https://raw.githubusercontent.com/iamdinhthuan/BoxSpeech/main/docs/banner.png" alt="BoxSpeech" width="100%"></p>

# BoxSpeech

Offline Vietnamese speech recognition that is small enough for phones and fast on CPU and GPU.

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
```

## Python

```python
import boxspeech

model = boxspeech.load("nano")                       # or load("nano", device="cpu", decoding="beam")
print(model.transcribe("audio.wav"))                 # -> str
print(model.transcribe(["a.wav", "b.flac"]))         # -> list[str]
print(model.transcribe(samples))                     # float32 numpy array, mono, 16 kHz, values in [-1, 1]
```

## Options

| Option | Default | Description |
|---|---|---|
| `model` | `nano` | Model name, Hugging Face repo id, or a local directory with `encoder/decoder/joiner(.int8).onnx` and `tokens.txt` |
| `device` | `auto` | `auto`: GPU when `boxspeech[gpu]` is installed and a CUDA GPU is present, otherwise CPU; `cpu`; `cuda` |
| `backend` | `auto` | `auto`: sherpa-onnx on CPU, onnxruntime on GPU; `sherpa`; `onnxruntime` |
| `precision` | automatic | int8 with sherpa-onnx (CPU), fp32 with onnxruntime (GPU) |
| `decoding` | `greedy` | `greedy` or `beam` |
| `beam` | 4 | Number of active paths for beam search |

Input audio: wav/flac/ogg/..., mono or stereo, any sample rate (converted to 16 kHz mono).

On Android/iOS, use the ONNX files from Hugging Face with the transducer `OfflineRecognizer` API of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

## Results

[vi-asr-bench](https://github.com/nhathoang0110/vi-asr-bench), offline mode, syllable-level WER (%). The full table, with other models for comparison, is on the Hugging Face model page.

| BoxSpeech-nano | Avg group A | Avg group B |
|---|---:|---:|
| int8, greedy | 5.52 | 15.93 |
| int8, beam 4 | 5.35 | 15.59 |
| fp32, greedy | 5.46 | 15.89 |
| fp32, beam 4 | 5.30 | 15.58 |

Speed: sherpa-onnx int8, 4 CPU threads, greedy: RTF ≈ 0.007.

## License

Apache License 2.0 (code and model).
