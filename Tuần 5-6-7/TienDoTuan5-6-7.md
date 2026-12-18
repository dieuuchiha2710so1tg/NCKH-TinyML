# Tiến độ tuần 5–7

## Tuần 5 — Kiểm định detector

- `01_kiem_dinh_detector_R_peak.ipynb` ghép một-một đỉnh detector với annotation nhịp MIT-BIH trong ±50 ms, xuất số TP/FP/FN từng record và ví dụ lỗi.
- `ket_qua_tuan_5/detector_summary.json`: 48 record, TP 103.104, FP 2.844, FN 6.390; PPV 97,32%, Recall 94,16%, F1 95,71%.
- Record 228 có Recall 19,19% (394/2.053); không suy rộng kết quả toàn bộ sang mọi record. Detector được kiểm định từ `beats_180.npz`, tức các đỉnh có đủ cửa sổ, chưa bao gồm mọi đỉnh ở biên record.

## Tuần 6 — Chốt chia dữ liệu

- `02_chot_train_val_test_theo_benh_nhan.ipynb`: tạo 44 record không paced; tách Train/Val/Test theo nhóm bệnh nhân, 201 và 202 cùng Train; ghi kiểm tra không giao nhau tại `ket_qua_tuan_6/split_validation_checks.json`.
- Train: 19 record/18 nhóm bệnh nhân; Val: 4/4; Test: 21/21. Tạo cả bộ reference-aligned và detector-aligned. Bộ reference-aligned dùng annotation chuẩn để cắt nhịp, phục vụ đánh giá riêng CNN.
- Bộ detector-aligned tuần 6 kế thừa nhãn gần nhất ±150 ms từ tuần 3–4. Rà soát tuần 8–9 xác nhận 338 FP trong cohort 44 record vẫn được gán nhãn hợp lệ. Bản sửa ghép một-một ±50 ms được tạo riêng ở `Tuần 8-9/ket_qua_kiem_tra/`; không dùng bộ tuần 6 để báo cáo độ đúng end-to-end.

## Tuần 7 — Dataset v1

- `03_dong_goi_dataset_v1.ipynb`: fit global mean/std trên Train, áp dụng cùng thống kê cho Val/Test; kiểm tra hình dạng, giá trị hữu hạn, nhãn và record đúng split; đóng gói `dataset_v1/train.npz`, `val.npz`, `test.npz`.
- Dataset v1 reference-aligned có 43.744 Train, 9.402 Val, 47.562 Test, tổng 100.708 nhịp. Thống kê Q lần lượt chỉ 6, 2, 7 nhịp; phải thống nhất cách báo cáo Macro-F1 và giới hạn suy luận cho Q, không tự loại lớp này.
- Thống kê, manifest và kiểm tra chất lượng nằm trong `dataset_v1/` và `ket_qua_tuan_7/`. Báo cáo gốc: `Báo cáo NCKH Tuần 5-7.docx`.

## Trạng thái sau tuần 7

Phần dữ liệu offline đã có phiên bản sử dụng được cho bước thử mô hình. Giai đoạn 1 chưa được chốt vì còn chính sách Q, phép đánh giá detector trên toàn tín hiệu và đối chiếu tiền xử lý nhân quả với hệ thống thời gian thực. Việc rà soát, thống nhất và đóng băng giao thức là mục tiêu tuần 8–9; chưa có baseline, CNN, INT8 hay phép đo ESP32-S3.

Baseline từng được dự kiến trong báo cáo tuần 3–4 cho tuần 6, nhưng hiện không có mã hay kết quả baseline; đã chuyển sang kế hoạch giai đoạn 2 và cần ghi rõ khi báo cáo tiến độ.
