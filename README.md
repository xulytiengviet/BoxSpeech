# BoxSpeech

Nhận dạng tiếng nói tiếng Việt offline, nhỏ gọn, chạy được trên điện thoại và CPU.

| Mô hình | Tham số | Kích thước | Hugging Face |
|---|---|---|---|
| BoxSpeech-nano | 14M | int8 19,6 MB · fp32 60,3 MB | [contextboxai/BoxSpeech-nano](https://huggingface.co/contextboxai/BoxSpeech-nano) |

Kiến trúc Zipformer + RNN-T (transducer), offline, đầu ra có viết hoa và dấu câu. Repo này chứa mã suy luận cho các tệp ONNX; model được tải tự động từ Hugging Face ở lần chạy đầu.

## Cài đặt

```bash
git clone https://github.com/iamdinhthuan/BoxSpeech.git && cd BoxSpeech
pip install -r requirements.txt                # sherpa-onnx (CPU)
pip install -r requirements-onnxruntime.txt    # onnxruntime; trên GPU thay bằng onnxruntime-gpu
```

## Sử dụng

### sherpa-onnx (CPU, giống runtime trên Android/iOS)

```bash
python infer_sherpa.py audio.wav                                  # int8, greedy
python infer_sherpa.py --decoding beam --beam 4 a.wav b.flac      # modified beam search
python infer_sherpa.py --precision fp32 audio.wav
python infer_sherpa.py --list files.txt --output hyps.tsv         # mỗi dòng một đường dẫn -> "đường_dẫn<TAB>văn_bản"
```

### onnxruntime (CPU hoặc GPU, xử lý theo lô)

```bash
python infer_onnxruntime.py audio.wav                                    # fp32; tự dùng GPU nếu có, không thì CPU
python infer_onnxruntime.py --decoding beam --list files.txt --output hyps.tsv
python infer_onnxruntime.py --device cpu audio.wav                       # ép chạy CPU
```

`--device auto` (mặc định) dùng GPU khi đã cài `onnxruntime-gpu` và máy có GPU CUDA; nếu không thì tự chạy CPU. `infer_sherpa.py` luôn chạy CPU.

```bash
```

### Trong Python

```python
from boxspeech_common import get_model_dir, load_audio
from infer_sherpa import build_recognizer, transcribe

rec = build_recognizer(get_model_dir(precision="int8"), precision="int8", decoding="greedy")
print(transcribe(rec, [load_audio("audio.wav")]))
```

Tham số chung:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--model-dir` | tải từ HF | Thư mục chứa `encoder/decoder/joiner(.int8).onnx` và `tokens.txt` |
| `--precision` | int8 (sherpa), fp32 (onnxruntime) | int8 cho CPU/điện thoại, fp32 cho GPU |
| `--decoding` | greedy | `greedy` hoặc `beam` |
| `--beam` | 4 | Số giả thuyết khi dùng beam search |
| `--batch-size` | 16 | Số tệp giải mã cùng lúc |

Âm thanh đầu vào: wav/flac/ogg..., mono hoặc stereo, mọi tần số lấy mẫu (tự chuyển về 16 kHz mono).

Trên Android/iOS: dùng các tệp ONNX với API `OfflineRecognizer` (transducer) của [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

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
