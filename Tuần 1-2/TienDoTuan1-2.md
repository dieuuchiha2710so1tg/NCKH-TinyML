# Tiến độ tuần 1–2

## Việc đã làm

- Tìm hiểu TinyML, giới hạn ESP32-S3, công cụ `wfdb`, NumPy, SciPy và Matplotlib; tải bộ MIT-BIH 48 record.
- `01_khao_sat_mitdb.py`: đọc record 100, quan sát hai kênh và annotation.
- `02_loc_tin_hieu_ecg.py`: thử lọc Butterworth thông dải 0,5–45 Hz trên 10 giây record 100.
- `03_thong_ke_aami.py`: bản đầu thống kê thử 20 record; khi rà soát tuần 8–9 đã sửa để thống kê đủ 44 record không paced và loại `?` khỏi Q.
- Báo cáo gốc: `Bao_cao_tien_do_tuan_1_2_TinyML.docx`.

## Kết quả và giới hạn

- Đây là khảo sát và thử nghiệm, chưa phải pipeline 48 record hay bộ dữ liệu huấn luyện.
- Biểu đồ/báo cáo tuần 1–2 ban đầu đưa `?` vào Q và tính cả paced record; script hiện đã sửa theo quy ước Dataset v1 (44 bản ghi không paced), hình `hinh3_phan_bo_aami.png` đã được tạo lại và cập nhật đồng bộ vào `Bao_cao_tien_do_tuan_1_2_TinyML.docx`.
- Bộ lọc `filtfilt` cần tín hiệu tương lai, chỉ dùng offline; khi triển khai thời gian thực phải có phương án nhân quả.
