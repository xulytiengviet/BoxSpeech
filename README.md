# BoxSpeech

Nhận dạng tiếng nói tiếng Việt offline, nhỏ gọn, chạy trên CPU, GPU và điện thoại.

| Mô hình | Tham số | Kích thước | Hugging Face |
|---|---|---|---|
| BoxSpeech-nano | 14M | int8 19,6 MB · fp32 60,3 MB | [contextboxai/BoxSpeech-nano](https://huggingface.co/contextboxai/BoxSpeech-nano) |

Kiến trúc Zipformer + RNN-T (transducer), offline; đầu ra có viết hoa và dấu câu. Model được tải tự động từ Hugging Face ở lần chạy đầu.

## Kiến trúc

![Kiến trúc BoxSpeech-nano](https://raw.githubusercontent.com/iamdinhthuan/BoxSpeech/main/docs/architecture.png)

## Cài đặt

```bash
pip install boxspeech                  # CPU (sherpa-onnx)
pip install "boxspeech[gpu]"           # thêm onnxruntime-gpu để chạy GPU (CUDA 12)
pip install "boxspeech[onnxruntime]"   # thêm backend onnxruntime trên CPU
```

## Dòng lệnh

```bash
boxspeech audio.wav                                  # tự chọn: GPU nếu có, không thì CPU
boxspeech --decoding beam a.wav b.flac               # modified beam search (beam 4)
boxspeech --list files.txt -o hyps.tsv               # mỗi dòng một đường dẫn -> "đường_dẫn<TAB>văn_bản"
boxspeech --device cpu --precision fp32 audio.wav
```

## Python

```python
import boxspeech

model = boxspeech.load("nano")                       # hoặc load("nano", device="cpu", decoding="beam")
print(model.transcribe("audio.wav"))                 # -> str
print(model.transcribe(["a.wav", "b.flac"]))         # -> list[str]
print(model.transcribe(samples))                     # numpy float32, mono, 16 kHz, giá trị trong [-1, 1]
```

## Tham số

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `model` | `nano` | Tên model, repo Hugging Face hoặc thư mục chứa `encoder/decoder/joiner(.int8).onnx` và `tokens.txt` |
| `device` | `auto` | `auto`: GPU khi đã cài `boxspeech[gpu]` và có GPU CUDA, nếu không thì CPU; `cpu`; `cuda` |
| `backend` | `auto` | `auto`: sherpa-onnx trên CPU, onnxruntime trên GPU; `sherpa`; `onnxruntime` |
| `precision` | tự chọn | int8 với sherpa-onnx (CPU), fp32 với onnxruntime (GPU) |
| `decoding` | `greedy` | `greedy` hoặc `beam` |
| `beam` | 4 | Số giả thuyết khi dùng beam search |

Âm thanh đầu vào: wav/flac/ogg..., mono hoặc stereo, mọi tần số lấy mẫu (tự chuyển về 16 kHz mono).

Trên Android/iOS: dùng các tệp ONNX trên Hugging Face với API `OfflineRecognizer` (transducer) của [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

## Kết quả

[vi-asr-bench](https://github.com/nhathoang0110/vi-asr-bench), offline, WER (%) theo âm tiết. Bảng đầy đủ, có so sánh với các mô hình khác, nằm trên trang Hugging Face.

| BoxSpeech-nano | TB nhóm A | TB nhóm B |
|---|---:|---:|
| int8, greedy | 5.52 | 15.93 |
| int8, beam 4 | 5.35 | 15.59 |
| fp32, greedy | 5.46 | 15.89 |
| fp32, beam 4 | 5.30 | 15.58 |

Tốc độ: sherpa-onnx int8, CPU 4 luồng, greedy, RTF ≈ 0,007.

## Giấy phép

Apache License 2.0 (mã và mô hình).
