# Tiến độ tuần 10–11 — Rà soát theo góp ý GVHD và đóng gói Dataset v2 (18/12/2026)

Đợt này làm trọn các yêu cầu rà soát của TS. Nguyễn Việt Hưng sau báo cáo Tuần 8–9, giữ nguyên toàn bộ hiện vật cũ (`mitdb/`, Tuần 1–9, Dataset v1) không ghi đè. Phần Giai đoạn 2 và kiểm thử trực tiếp trên ESP32-S3 tạm dừng do nhóm chưa mượn bo ESP32-S3 từ thầy.

## 1. Các hạng mục đã hoàn thành

### Chốt giao thức đánh giá lớp Q
- Mã nguồn và đầu ra: `eval_protocol.py`, `giao_thuc_danh_gia.json`, `01_phan_tich_do_nhay_lop_Q.py`, thư mục `ket_qua_giao_thuc_va_lop_Q/`.
- Giữ đủ 5 lớp AAMI (`N, S, V, F, Q`), lấy **Macro-F1 5 lớp** làm chỉ số báo cáo chính thức, kèm **Macro-F1 4 lớp (N, S, V, F)** làm chỉ số phụ; cố định `zero_division = 0.0`, luôn xuất `support` từng lớp, ma trận nhầm lẫn 5×5 và kết quả theo từng bản ghi.
- Phân tích độ nhạy cho thấy trên Test (7 nhịp Q), chỉ lệch 1 nhịp Q khi FP = 0 đã làm Macro-F1 5 lớp dao động 1,54–5,00 điểm phần trăm; trên Val (2 nhịp Q ở record 101) dao động 6,67–13,33 điểm phần trăm. Vì vậy khi chọn cấu hình trên Validation sẽ ưu tiên `Macro-F1 4 lớp` kèm theo dõi `mean_record_macro_f1_present_NSVF` trên 4 bản ghi Val (`101, 118, 205, 223`) để tránh 2 nhịp Q hoặc riêng record 118 kéo lệch quyết định.

### Phân tích bộ lọc nhân quả (chỉ trên 23 bản ghi Train/Val, 0 bản ghi Test)
- Mã nguồn và đầu ra: `02_phan_tich_bo_loc_nhan_qua.py`, thư mục `ket_qua_phan_tich_loc_nhan_qua/`.
- Độ trễ nhóm lý thuyết của bộ lọc Butterworth thông dải 0,5–45 Hz ở dải QRS (10–20 Hz) nằm trong khoảng 2,08–2,20 mẫu (trung bình 2,11 mẫu ≈ 5,87 ms); thực nghiệm `causal_peak − offline_peak` có trung vị 2,0 mẫu (trung bình 2,15 mẫu).
- Quá độ khởi tạo (`zi = 0` so với `sosfilt_zi * x[0]`): sau 2,0 giây (720 mẫu), sai lệch lớn nhất trên cả 23 bản ghi giảm còn 0,00974 mV (trung vị 0,00306 mV), khớp với 720 mẫu khởi động của detector v2 và không mất nhịp Q hay S nào.
- So sánh 3 cách căn vị trí R quanh annotation chuẩn: giữ nguyên `R_ref`, dịch cố định +2 mẫu, và tìm đỉnh cục bộ `argmax(|x_causal|)` trong `[-10, +20]`. Chọn cách thứ ba vì khớp 99,86% chính xác 0 mẫu (99,93% trong ±2 mẫu) với vị trí cắt cửa sổ của detector nhân quả v2.

### Đóng gói Dataset v2 (bản chuẩn causal float32)
- Mã nguồn và đầu ra: `03_dong_goi_dataset_v2.py`, thư mục `dataset_v2/` (Dataset v1 ở `Tuần 5-6-7/dataset_v1/` giữ nguyên).
- Lọc nhân quả `float32` toàn bộ bản ghi trước khi cắt nhịp, bỏ nhịp có cửa sổ chồng vào 720 mẫu đầu, giữ nguyên split 19/4/21 bản ghi (201 và 202 cùng Train, loại 4 bản ghi paced).
- Số nhịp sau đóng gói: **43.696 Train / 9.392 Val / 47.510 Test** (tổng 100.598 nhịp; giữ nguyên **6 / 2 / 7 nhịp lớp Q**).
- Chuẩn hóa z-score chỉ fit trên 19 bản ghi Train: `mean = 0.008472256`, `std = 0.426145017`. Xuất sẵn header C `dataset_v2/ecg_preprocessing_v2.h` và bảng băm `dataset_v2/sha256.json`.

### Xuất Golden Vectors đối chiếu ESP32-S3
- Mã nguồn và đầu ra: `04_xuat_golden_vectors.py`, thư mục `golden_vectors/`.
- Trích 3 đoạn 4 giây (1.440 mẫu) từ Train/Val (`rec101_start_4s`, `rec118_start_4s`, `rec106_mid_4s`; không lấy từ Test).
- Kiểm chứng vòng lặp tường minh Direct Form II Transposed `float32` (tương đương mã C sẽ nạp lên ESP32-S3) khớp bit-exact (`0,000e+00 mV`) với `scipy.signal.sosfilt(float32)`.
- Chốt trước ngưỡng nghiệm thu khi có bo: `max_abs_err(filtered) <= 1e-4 mV`, `rmse <= 2e-5 mV`, `max_abs_err(normalized) <= 3e-4`.

### Kiểm chứng biến thiên QRS trên Train/Val và phân tích record 118
- Mã nguồn và đầu ra: `05_kiem_tra_bien_do_qrs_train.py`, thư mục `ket_qua_kiem_tra_train_val/`, file `nhat_ky_su_dung_test.json`.
- Quét 19 bản ghi Train (không đọc Test) để tìm các ca biến thiên biên độ/năng lượng QRS mạnh nhất làm đối chứng thay cho record 228: `108, 106, 203, 116`.
- Thống kê từng bản ghi trên Val cho thấy riêng **record 118** chiếm 96,44% FP (217/225) và 87,95% FN (219/249) của cả tập Val; 3 bản ghi còn lại (`101, 205, 223`) đạt Precision 99,89%, Recall 99,58%, F1 99,73%.

### Kiểm chứng pipeline baseline 3-seed trên Train → Val (0 bản ghi Test)
- Mã nguồn và đầu ra: `06_baseline_pipeline_check.py`, thư mục `ket_qua_baseline_val/`.
- Chạy thử `SGDClassifier (log_loss, balanced)` và `HistGradientBoostingClassifier (balanced)` với 3 seed `[42, 123, 2026]` trên Dataset v1 (chạy thử `official=False`) và Dataset v2 (`official=True`) để kiểm tra `eval_protocol.py`.
- Lưu ý rút ra cho Giai đoạn 2: dùng `class_weight="balanced"` không chặn trần đẩy trọng số lớp Q lên khoảng 1.458×, khiến mô hình tuyến tính dự đoán nhầm hàng loạt sang Q (trên Dataset v2, `SGDClassifier` bị kéo Macro-F1 5 lớp xuống 0,1324). Khi huấn luyện CNN cần làm mịn hoặc chặn trần trọng số lớp trên Train. Ngoài ra, trên Val, record `118` tiếp tục kéo mạnh kết quả phân loại (HGB v2 đạt accuracy 98,01% ở 101, 98,57% ở 205, 85,63% ở 223 nhưng chỉ 30,77% ở 118).

## 2. Nhật ký sử dụng tập Test

Nguyên tắc giữ cố định đến hết đề tài: không đổi danh sách 21 bản ghi Test (`100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`), đóng băng hoàn toàn thông tin từ record 228 (mọi chỉnh sửa ngưỡng về sau chỉ làm trên Train/Val), và khóa SHA-256 toàn bộ cấu hình trước khi mở Test một lần duy nhất. Bản dữ liệu có cấu trúc lưu tại `nhat_ky_su_dung_test.json`.

| Đợt | Script / Nguồn | Nội dung đã xem trên Test | Ảnh hưởng chọn mô hình / ngưỡng |
|---|---|---|---|
| Tuần 5 | `Tuần 5-6-7/01_kiem_dinh_detector_R_peak.ipynb` | Kiểm định detector Pan–Tompkins offline trên cả 48 bản ghi MIT-BIH. | Không (detector cố định theo luật, không chỉnh ngưỡng theo Test). |
| Tuần 6–7 | `02_chot_train_val_test...`, `03_dong_goi_dataset_v1.ipynb` | Đóng gói `test.npz` v1, kiểm tra NaN/Inf, đếm phân bố 5 lớp và áp mean/std từ Train. | Không (chỉ kiểm tra toàn vẹn dữ liệu). |
| Tuần 8–9 | `01_kiem_tra_detector_aligned.py`, `02_kiem_dinh_toan_tin_hieu.py`, `05_kiem_tra_va_luu_phien_ban.py` | Sửa ghép nhãn ±50 ms, kiểm định toàn tín hiệu 48 bản ghi, băm SHA-256 Dataset v1. | Không (chỉ sửa lỗi kỹ thuật và kiểm tra toàn vẹn). |
| Tuần 8–9 | `03_phan_tich_record_228.py` | Truy vết 1.659 nhịp bỏ sót của detector cũ trên record 228 (thuộc Test): 1.641 nhịp bị loại ở bước ngưỡng. | Cần ghi trong mục Hạn chế. Đã khắc phục bằng cách đóng băng thông tin 228; vòng detector v2 và kiểm chứng QRS Tuần 10–11 chỉ dùng Train/Val. |
| Tuần 10–11 | `03_dong_goi_dataset_v2.py` | Áp bộ lọc nhân quả `float32`, căn R và mean/std đã chốt từ Train/Val để đóng gói `dataset_v2/test.npz`. | Không (không phân tích dạng sóng, không huấn luyện hay đánh giá trên Test). |

Hiện tại, với bài toán phân loại nhịp ECG (Baseline và CNN A/B/C/D), tập Test vẫn sạch 100% (0 lần huấn luyện, 0 lần chọn checkpoint hay xem ma trận nhầm lẫn).

## 3. Hiện trạng và dự định 2 tuần tiếp theo (Tuần 12–13)

- **Đã xong trên PC:** toàn bộ yêu cầu rà soát của thầy sau Tuần 8–9 đã có mã nguồn, kết quả định lượng và khóa SHA-256.
- **Đang tạm dừng:** chưa bắt đầu Giai đoạn 2 (huấn luyện CNN A/B/C/D) và chưa chạy thử trên phần cứng vì nhóm **chưa mượn bo ESP32-S3 từ thầy**.
- **Dự định ngay khi mượn được bo ESP32-S3:**
  1. Dựng project ESP-IDF/PlatformIO (ghi cố định xung nhịp, PSRAM, ESP-NN), nạp `dataset_v2/ecg_preprocessing_v2.h` và `golden_vectors/ecg_golden_vectors.h` kiểm tra sai số lọc/chuẩn hóa theo ngưỡng đã chốt (`<= 1e-4 mV`).
  2. Chuyển detector nhân quả v2 (`float32`, lookback 90, warm-up 720, chờ 72 mẫu) sang C++ trên bo và đối chiếu với PC trên các bản ghi Train/Val (không đụng record 228).
  3. Sau khi xác minh tiền xử lý trên bo khớp với PC, chuyển sang **Giai đoạn 2**: huấn luyện 2 kiến trúc CNN (gốc A/B và tinh gọn C/D) trên `dataset_v2` với 3 seed `[42, 123, 2026]`, lượng tử hóa Full-Integer INT8 bằng Train, chọn cấu hình trên Val rồi khóa `pre_test_lock.json` + SHA-256 trước khi sang Giai đoạn 3 và chạy Test một lần duy nhất.

## 4. Thứ tự chạy tái lập

Chạy từ thư mục gốc `d:\Nghiên Cứu Khoa Học`:

```powershell
python "Tuần 10-11/01_phan_tich_do_nhay_lop_Q.py"
python "Tuần 10-11/02_phan_tich_bo_loc_nhan_qua.py"
python "Tuần 10-11/03_dong_goi_dataset_v2.py"
python "Tuần 10-11/04_xuat_golden_vectors.py"
python "Tuần 10-11/05_kiem_tra_bien_do_qrs_train.py"
python "Tuần 10-11/06_baseline_pipeline_check.py"
python "Tuần 10-11/07_xac_minh_va_khoa_phien_ban.py"
```
