# BoxSpeech

Nhận dạng tiếng nói tiếng Việt offline cho thiết bị di động.

Mô hình nhỏ nhất: **BoxSpeech-nano**, 14M tham số, kiến trúc Zipformer RNN-T, giải mã greedy.

- Trọng số, cấu hình và tokenizer: Hugging Face `contextboxai/BoxSpeech-nano` (hiện ở chế độ riêng tư).
- Repo này hiện chỉ chứa tài liệu; mã suy luận và chuyển đổi sẽ được thêm sau.

## Trạng thái

- Đã có: weight torch 14,14M tham số (đã kiểm tra khớp với checkpoint nguồn).
- Chưa có: bản ONNX (đang kiểm tra lại, encoder lệch so với torch).
- Giấy phép: chưa quyết định.
