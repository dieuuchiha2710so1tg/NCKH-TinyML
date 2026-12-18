# Tiến độ tuần 3–4

## Việc đã làm

- `Bao_lam_tuan_3_4.ipynb`: xử lý 48 record; chọn MLII khi có, nếu không lấy kênh đầu và ghi tên kênh; lọc Butterworth 0,5–45 Hz bậc 2 bằng `sosfiltfilt`.
- Thử detector theo hướng Pan–Tompkins, cắt cửa sổ 180 mẫu (90 trước R, 90 từ R trở đi); lưu `cleaned.npz`, `beats_180.npz`, chỉ mục và manifest trong `ket_qua_ecg/`.
- Tạo split Train/Test ban đầu trên 44 record không paced, giữ 201 và 202 cùng phía; dữ liệu detector-aligned AAMI ban đầu có 52.572 Train và 45.687 Test.
- Báo cáo gốc: `Bao_cao_tien_do_tuan_3_4_TinyML.docx`.

## Kết quả và giới hạn

- Có 105.948 nhịp detector-aligned đủ cửa sổ trên 48 record; con số này chưa nói detector đúng bao nhiêu.
- Detector chưa đầy đủ search-back, loại sóng T và quy tắc ngưỡng kép của Pan–Tompkins gốc. Bước lọc dùng toàn record và không nhân quả.
- Nhãn detector-aligned được lấy từ annotation gần nhất trong ±150 ms, không ràng buộc một-một. Chưa dùng trực tiếp nhãn này để báo cáo độ đúng toàn chuỗi; phép kiểm định ±50 ms được làm ở tuần 5.
- Split Train/Test và dữ liệu detector-aligned này là đầu ra trung gian. Dataset v1 cuối dùng Train/Val/Test và nhịp căn theo annotation chuẩn của tuần 6–7.
