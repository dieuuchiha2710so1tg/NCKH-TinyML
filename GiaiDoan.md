# Định hướng ba giai đoạn — TinyML ECG

Đề cương chính thức: `TinyML_De_cuong_NCKHSV_2026-2027_900_tu.docx`. Tài liệu này ghi hướng thực hiện và trạng thái theo hiện vật đã có; nếu có khác biệt, đối chiếu với đề cương và thống nhất với giảng viên hướng dẫn. Đề tài kéo dài 9 tháng (9/2026–5/2027); làm sớm phần dữ liệu không đồng nghĩa đã hoàn thành toàn bộ nghiên cứu.

## Giai đoạn 1 — Dữ liệu và giao thức đánh giá

**Hướng đi:** dùng MIT-BIH Arrhythmia Database, một kênh ECG, năm lớp AAMI N/S/V/F/Q, cửa sổ 180 mẫu quanh R. Chia Train/Validation/Test theo bệnh nhân; 201 và 202 cùng tập. Công bố danh sách record, ánh xạ nhãn, số nhịp từng lớp và quy ước lớp hiếm. Tách rõ nhịp căn theo annotation chuẩn để đánh giá riêng bộ phân loại và nhịp căn theo R tự động để đánh giá hệ thống. Mọi phép học từ dữ liệu, gồm chuẩn hóa và hiệu chuẩn INT8, chỉ fit trên Train; chọn cấu hình trên Validation; giữ Test cho đánh giá cuối.

**Đã có qua tuần 7:** khảo sát 48 record, lọc ECG và thử detector; split 44 record không paced thành 19/4/21 record Train/Val/Test, tương ứng 18/4/21 nhóm bệnh nhân; Dataset v1 reference-aligned gồm 43.744/9.402/47.562 nhịp. Đã kiểm định detector trên 48 record bằng ghép một-một ±50 ms: PPV 97,32%, Recall 94,16%, F1 95,71%. Chi tiết theo từng đợt ở `Tuần 1-2/TienDoTuan1-2.md`, `Tuần 3-4/TienDoTuan3-4.md`, `Tuần 5-6-7/TienDoTuan5-6-7.md`.

**Chưa chốt:** dữ liệu hiện dùng bộ lọc `sosfiltfilt` hai chiều, còn bộ lọc và detector nhân quả trên ESP32-S3 chưa có. Lớp Q chỉ có 6/2/7 nhịp Train/Val/Test; phải thống nhất quy ước đánh giá lớp thiếu/hiếm, không âm thầm loại Q khỏi Macro-F1. Dataset detector-aligned tuần 6 dùng nhãn gần nhất ±150 ms của tuần 3–4; bản sửa ghép một-một ±50 ms nằm ở `Tuần 8-9/ket_qua_kiem_tra/`. Record 228 trong Test có Recall detector cũ 19,19%; đã phân tích riêng ở tuần 8–9, chưa đánh giá bản cải tiến v2 trên record này. Số liệu detector tuần 5 chỉ tính đỉnh đủ cửa sổ 180 mẫu; bản kiểm định toàn tín hiệu tuần 8–9 ghi riêng, không thay nghĩa số liệu cũ.

**Kết quả tuần 8–9 (16/11/2026):** đã sửa ghép nhãn, kiểm định toàn tín hiệu, truy vết 1.641/1.659 nhịp bỏ sót của record 228 đến bước loại ứng viên bởi ngưỡng, kiểm tra bộ lọc nhân quả và cải tiến detector trên Train. Vòng v2 chọn trong hai cấu hình bằng Train rồi đánh giá Val: Precision 97,60%, Recall 97,35%; record Val 118 còn Recall 90,39%. Vòng cải tiến không đọc Test; việc Test đã được quan sát ở vòng cũ phải công bố. Có kiểm tra streaming, quy trình tái lập và kiểm tra phiên bản dữ liệu; xem `Tuần 8-9/TienDoTuan8-9.md`.

**Còn mở trước khi chốt:** giữ tạm 5 lớp, ghi Q là vấn đề xin ý kiến trong báo cáo; chưa coi cách đánh giá Q đã được thầy duyệt. Bộ lọc/detector nhân quả mới được kiểm tra trên máy tính, Dataset v1 vẫn lọc hai chiều. Cần chốt dữ liệu huấn luyện tương ứng với pipeline nhân quả và xác minh trên bo trước khi khẳng định tiền xử lý máy tính/ESP32-S3 thống nhất. Các kết quả tuần 8–9 không đồng nghĩa đã hoàn tất Giai đoạn 1 hoặc đã sẵn sàng triển khai cuối cùng.

**Kết quả tuần 10–11 (18/12/2026):** đã làm xong các hạng mục rà soát theo góp ý của thầy hướng dẫn mà không ghi đè hiện vật cũ (chi tiết tại `Tuần 10-11/TienDoTuan10-11.md`). Cụ thể: chốt giao thức đánh giá lớp Q (`giao_thuc_danh_gia.json`, giữ đủ 5 lớp AAMI lấy Macro-F1 5 lớp làm chỉ số chính, kèm Macro-F1 4 lớp N/S/V/F làm chỉ số phụ, `zero_division = 0.0`, chọn cấu hình trên Val theo Macro-F1 4 lớp kèm guardrail từng bản ghi); phân tích lọc nhân quả `float32` trên 23 bản ghi Train/Val (độ trễ nhóm 2,08–2,20 mẫu ≈ 5,87 ms, quá độ sau 720 mẫu ≤ 0,00974 mV, chọn căn R cục bộ `argmax(|x_causal|)` trong `[-10, +20]` khớp 99,86% với detector v2); đóng gói **Dataset v2** (`Tuần 10-11/dataset_v2/`, 43.696/9.392/47.510 nhịp, giữ nguyên 6/2/7 nhịp Q, mean/std chỉ fit trên Train, kèm `ecg_preprocessing_v2.h`); xuất bộ **Golden Vectors** 3 đoạn 4s từ Train/Val khớp bit-exact `0,000e+00 mV` giữa DF2T `float32` và `scipy.signal.sosfilt`; lập nhật ký sử dụng Test (`nhat_ky_su_dung_test.json`), đóng băng record 228 và kiểm tra biến thiên QRS trên Train (`108, 106, 203, 116`) cùng tác động của record Val `118` (96,44% FP và 87,95% FN của Val).

**Cập nhật phần còn mở (18/12/2026):** giao thức lớp Q và dữ liệu huấn luyện nhân quả (Dataset v2) đã chốt xong trên PC. Phần còn mở duy nhất của Giai đoạn 1 là chạy xác minh `ecg_preprocessing_v2.h` + `ecg_golden_vectors.h` và detector nhân quả v2 trực tiếp trên bo ESP32-S3 sau khi mượn bo từ thầy.

## Giai đoạn 2 — Mô hình và lượng tử hóa

**Hướng đi:** Dataset v1 dùng làm mốc thử nghiệm offline. Trước thí nghiệm mô hình chính thức, chốt một phiên bản dữ liệu phù hợp pipeline tiền xử lý đã chọn; nếu chuyển sang lọc nhân quả thì tạo phiên bản mới và fit chuẩn hóa lại trên Train. Huấn luyện hai kiến trúc trên cùng phiên bản dữ liệu đã chốt, cùng ba seed và ngân sách tối ưu: A CNN gốc FP32, B CNN gốc INT8, C CNN tinh gọn FP32, D CNN tinh gọn INT8. CNN tinh gọn ưu tiên giảm kênh và thay Flatten/Dense lớn bằng Global Average Pooling khi hợp lý. Mọi class weight/oversampling/augmentation chỉ học từ Train. Dùng Validation để chọn kiến trúc, siêu tham số và ngưỡng; không xem Test trong quá trình chọn.

**Đánh giá:** A–B và C–D đo tác động lượng tử hóa, D–B đo tác động kiến trúc trong cùng chế độ INT8. Báo cáo trung bình và độ lệch chuẩn Macro-F1 qua seed, Precision/Recall/F1 từng lớp, ma trận nhầm lẫn và số mẫu từng lớp. Đánh giá riêng phân loại với R chuẩn; chưa thay thế được kiểm thử R tự động. Đối chiếu mục tiêu của đề cương: INT8 giảm Macro-F1 không quá 3 điểm phần trăm so với FP32 cùng kiến trúc; D giảm tensor arena ít nhất 20% so với B và giảm Macro-F1 không quá 2 điểm phần trăm. Các ngưỡng phải chốt bằng Train/Val trước khi đánh giá Test, báo cáo cả khi không đạt.

**Trạng thái:** chưa có baseline, CNN, mô hình INT8 hoặc kết quả Test. Dataset v1 chỉ là đầu vào cho giai đoạn này.

Đề cương dự kiến thử mô hình mẫu trên bo mạch trong hai tháng đầu; cần sắp xếp mốc thử phần cứng sớm trong kế hoạch giai đoạn 2, không đợi hoàn tất mọi thí nghiệm mô hình.

**Bổ sung từ tuần 10–11 (18/12/2026):** dữ liệu đầu vào chính thức cho A, B, C, D đã chốt là **Dataset v2** (`Tuần 10-11/dataset_v2/`; Dataset v1 chỉ giữ làm mốc đối chiếu offline). Dùng cố định 3 seed `[42, 123, 2026]` và giao thức `Tuần 10-11/giao_thuc_danh_gia.json`; lượng tử hóa INT8 đầy đủ (`int8` đầu vào/ra) hiệu chuẩn chỉ bằng tập Train. Qua bước kiểm chứng baseline 3-seed trên Val (`06_baseline_pipeline_check.py`, 0 lần đọc Test), dùng `class_weight="balanced"` không chặn trần đẩy trọng số lớp Q lên ~1.458× gây dự đoán nhầm hàng loạt sang Q, nên khi huấn luyện CNN cần làm mịn/chặn trần trọng số trên Train và theo dõi riêng record Val `118`. Trước khi chạy đánh giá cuối trên Test (1 lần duy nhất), khóa toàn bộ cấu hình detector và 4 mô hình A/B/C/D kèm mã băm SHA-256 (`pre_test_lock.json`).

**Trạng thái (cập nhật 18/12/2026):** đã kiểm chứng xong pipeline baseline trên Train → Val; **Giai đoạn 2 tạm dừng** do nhóm chưa mượn bo ESP32-S3 từ thầy để xác minh phần cứng sớm trước, chưa huấn luyện CNN (A, C), chưa lượng tử hóa INT8 (B, D) và chưa mở Test.

## Giai đoạn 3 — ESP32-S3 và kiểm thử toàn chuỗi

**Hướng đi:** triển khai B và D trên cùng bo ESP32-S3, xung nhịp, PSRAM, ESP-NN và cấu hình kết nối. Tiền xử lý trên bo phải là nhân quả và được đối chiếu với pipeline máy tính; phát lại ECG thô 360 mẫu/giây. Ghi kích thước `.tflite`, firmware, tensor arena, RAM tĩnh, heap, stack và bộ đệm ngoài arena, tránh cộng trùng.

**Đánh giá:** làm nóng 20 lượt, đo `invoke()` trên 1.000 nhịp cùng thứ tự; báo cáo trung vị, p95, lớn nhất. Phát lại 30 phút; đếm mẫu mất, nhịp R bỏ sót, báo sai, và nhịp vừa phát hiện đúng vừa phân loại đúng trên tổng nhịp chuẩn. Ghép R một-một trong ±50 ms. Đo độ trễ từ R tới kết quả gồm chờ 90 mẫu sau R (xấp xỉ 250 ms), tiền xử lý và suy luận. Ghi log, cấu hình, mã Python/C++ và hướng dẫn tái lập.

**Trạng thái:** chưa có hiện vật firmware, phép đo tài nguyên hay chạy phát lại. Mục tiêu đề cương là nguyên mẫu nghiên cứu, không thử nghiệm lâm sàng trên người.

**Bổ sung từ tuần 10–11 (18/12/2026):** ngay khi mượn được bo ESP32-S3, chạy trước bước xác minh tiền xử lý (`ecg_preprocessing_v2.h` + `ecg_golden_vectors.h`, ngưỡng đạt `max_abs_err(filtered) <= 1e-4 mV`, `rmse <= 2e-5 mV`, `max_abs_err(normalized) <= 3e-4`) và chuyển detector nhân quả v2 (`float32`, lookback 90, warm-up 720, chờ 72 mẫu) sang C++ đối chiếu trên Train/Val (đóng băng record 228). Khi đo B và D trên bo, đối chiếu các mốc đề cương (`tensor_arena < 50 KB`, `.tflite < 100 KB`, `p95 < 100 ms/nhịp`, D giảm arena ≥ 20% so với B); khi phát lại 30 phút (360 Hz), ghép R một-một trong ±50 ms để tính Precision/Recall, báo cáo tỷ lệ nhịp phát hiện đúng kèm phân loại đúng trên tổng nhịp chuẩn và số báo sai **không bỏ nhịp phát hiện hụt (FN)**, tính đủ độ trễ chờ 90 mẫu sau R (~250 ms) trước suy luận.

**Trạng thái (cập nhật 18/12/2026):** đã có sẵn header C tiền xử lý và bộ Golden Vectors từ Tuần 10–11; đang chờ mượn bo ESP32-S3 từ thầy nên chưa có project firmware, phép đo tài nguyên hay chạy phát lại 30 phút.

## Quy tắc làm việc

- Giữ dữ liệu `mitdb/` nguyên gốc; không ghi đè đầu ra tuần 3–4 hoặc Dataset v1. Thử nghiệm thay đổi dữ liệu phải có phiên bản mới.
- Mỗi kết luận định lượng phải truy được về code, cấu hình và file kết quả. Phân biệt việc đã làm, giới hạn và kế hoạch.
- Mỗi đợt tuần lưu mã, kết quả và file `TienDoTuan...md` trong folder tương ứng. Báo cáo chính thức do nhóm tự biên soạn sau khi đã thống nhất kết quả.
- Bảo toàn nguyên vẹn các tệp đã khóa mã băm SHA-256 (`Tuần 10-11/sha256_tuan10_11.json`, `Tuần 10-11/dataset_v2/sha256.json`) và ghi lại mọi thao tác liên quan đến tập Test vào `Tuần 10-11/nhat_ky_su_dung_test.json` và mục Nhật ký Test trong `TienDoTuan...md`.
