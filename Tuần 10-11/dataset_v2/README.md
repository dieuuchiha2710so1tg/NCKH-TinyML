# Dataset v2 (Causal float32 — Bản chuẩn đồng bộ PC ↔ ESP32-S3)

- **Tiền xử lý**: Lọc nhân quả thông dải Butterworth 0,5–45 Hz (2 tầng SOS, `float32`, `zi = 0`, giữ trạng thái giữa các khối 360 mẫu) trên toàn bộ bản ghi trước khi cắt nhịp.
- **Loại quá độ đầu**: Bỏ mọi nhịp có cửa sổ chồng vào 720 mẫu (2,0 giây) đầu bản ghi (`r_aligned - 90 >= 720`), đồng bộ với thời gian khởi động 720 mẫu của detector nhân quả v2.
- **Căn vị trí R**: Tìm đỉnh cục bộ `argmax(|x_causal|)` trong `[-10, +20]` quanh annotation R chuẩn để khớp đồng nhất với quy tắc cắt cửa sổ trên ESP32-S3.
- **Chuẩn hóa**: Global z-score fit duy nhất trên 19 bản ghi Train (`normalization.json` và `ecg_preprocessing_v2.h`).
- **Tệp dữ liệu**: `train.npz`, `val.npz`, `test.npz` chứa `x` (float32, N×180), `y` (N/S/V/F/Q), `record`, `r_ref`, `r_aligned`, `classes`.
- **Đối chiếu**: Dataset v1 tại `Tuần 5-6-7/dataset_v1/` được giữ nguyên không sửa đổi.
