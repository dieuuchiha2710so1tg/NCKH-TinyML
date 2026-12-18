# TinyML ECG — NCKHSV 2026–2027

Đề tài phân loại nhịp tim ECG 5 lớp chuẩn AAMI (`N, S, V, F, Q`) trên dữ liệu MIT-BIH Arrhythmia và triển khai CNN lượng tử hóa INT8 trên bo **ESP32-S3** (TFLite Micro + ESP-NN).

- Đề cương chính thức: `TinyML_De_cuong_NCKHSV_2026-2027_900_tu.docx`
- Định hướng và trạng thái 3 giai đoạn: [GiaiDoan.md](GiaiDoan.md)

## Trạng thái hiện tại (18/12/2026)

- **Đã xong trên PC (đến Tuần 10–11):** hoàn thành toàn bộ kiểm chứng theo góp ý GVHD sau Tuần 8–9 — chốt giao thức lớp Q, phân tích lọc nhân quả `float32`, đóng gói **Dataset v2** (43.696/9.392/47.510 nhịp), xuất **Golden Vectors** cho ESP32-S3, lập nhật ký sử dụng Test và chạy kiểm chứng baseline 3-seed trên Val (chưa mở Test). Chi tiết xem tại [Tuần 10-11/TienDoTuan10-11.md](Tuần%2010-11/TienDoTuan10-11.md).
- **Đang tạm dừng:** Giai đoạn 2 (huấn luyện CNN A/B/C/D) và bước xác minh tiền xử lý trên phần cứng tạm dừng chờ nhóm mượn bo **ESP32-S3** từ thầy.

## Cấu trúc thư mục

| Thư mục | Nội dung chính | Ghi chú tiến độ |
|---|---|---|
| `mitdb/` | Dữ liệu MIT-BIH gốc (chỉ đọc, không sửa) | — |
| `Tuần 1-2/` | Khảo sát 48 bản ghi, lọc ECG ban đầu, thống kê AAMI | [TienDoTuan1-2.md](Tuần%201-2/TienDoTuan1-2.md) |
| `Tuần 3-4/` | Thử nghiệm lọc và detector R-peak ban đầu | [TienDoTuan3-4.md](Tuần%203-4/TienDoTuan3-4.md) |
| `Tuần 5-6-7/` | Kiểm định detector, chốt split theo bệnh nhân, Dataset v1 | [TienDoTuan5-6-7.md](Tuần%205-6-7/TienDoTuan5-6-7.md) |
| `Tuần 8-9/` | Sửa ghép nhãn ±50 ms, phân tích record 228, lọc & detector nhân quả v2 | [TienDoTuan8-9.md](Tuần%208-9/TienDoTuan8-9.md) |
| `Tuần 10-11/` | Giao thức lớp Q, Dataset v2 (`float32`), Golden Vectors, Nhật ký Test, baseline check | [TienDoTuan10-11.md](Tuần%2010-11/TienDoTuan10-11.md) |
