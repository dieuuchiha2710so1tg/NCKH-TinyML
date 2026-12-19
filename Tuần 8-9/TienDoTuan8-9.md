# Tiến độ tuần 8–9 — kết quả kỹ thuật ngày 16/11/2026

Mục tiêu của đợt này: kiểm tra dữ liệu đã chuẩn bị, giải thích lỗi detector, thử cách nhận tín hiệu lần lượt và lưu kết quả có thể chạy lại. Đây chưa phải báo cáo chính thức hoặc xác nhận Giai đoạn 1 đã hoàn tất.

## Đã làm trong đợt rà soát

- Đổi tên file tiến độ các đợt trước thành `TienDoTuan1-2.md`, `TienDoTuan3-4.md`, `TienDoTuan5-6-7.md`.
- Sửa `Tuần 1-2/03_thong_ke_aami.py` để thống kê đúng 44 record không paced và không gộp ký hiệu `?` vào Q; chạy lại hình phân bố. Báo cáo Word cũ giữ nguyên làm tư liệu lịch sử.
- Đối chiếu `beat_index.csv` với kết quả ghép một-một ±50 ms tuần 5: trong 44 record phân loại có 658 FP, trong đó 338 FP đã từng được gán nhãn AAMI hợp lệ bởi quy tắc ±150 ms. Có thêm 3 trường hợp ghép đúng nhưng nhãn cũ khác ký hiệu annotation được ghép.
- Tạo `01_kiem_tra_detector_aligned.py` và đầu ra `ket_qua_kiem_tra/`: chỉ đưa TP có nhãn AAMI vào các file `detector_matched_train.npz`, `detector_matched_val.npz`, `detector_matched_test.npz`, lấy nhãn từ annotation được ghép một-một; lưu số FP/FN riêng trong `summary.json`. Áp dụng mean/std Train của Dataset v1 cho cả ba tập. Không ghi đè Dataset v1 hoặc đầu ra tuần 6.
- Đối chiếu TP/FP/FN từng split với bảng kiểm định tuần 5 và kiểm tra số mẫu, cửa sổ 180, giá trị hữu hạn, record đúng split, sai lệch R không quá 18 mẫu ở 360 Hz. Kết quả khớp: Train TP/FP/FN = 43.071/382/682; Val = 9.364/25/40; Test = 45.489/251/2.087. Các đỉnh detector đầu vào chỉ gồm đỉnh đủ cửa sổ 180 mẫu, nhưng nhịp chuẩn dùng làm mẫu số vẫn lấy trên toàn record; vì vậy nhịp chuẩn sát biên có thể được tính vào FN.
- `02_kiem_dinh_toan_tin_hieu.py` chạy lại đúng detector tuần 3 trên tín hiệu đã lọc của cả 48 record; xác nhận mọi đỉnh đủ cửa sổ tái tạo trùng `beats_180.npz`, rồi tính TP/FP/FN cả ở biên. Có thêm 29 đỉnh sát biên trên 48 record, trong đó 28 thuộc cohort 44. Kết quả toàn tín hiệu 48 record: TP 103.130, FP 2.847, FN 6.364; PPV 97,31%, Recall 94,19%, F1 95,73%. Riêng cohort 44: TP 97.949, FP 661, FN 2.784; PPV 99,33%, Recall 97,24%, F1 98,27%. File nguồn: `ket_qua_kiem_tra/detector_full_record_by_record.csv` và `detector_full_record_summary.json`.
- Rà lại Q theo annotation: chỉ xuất hiện ở năm record (Train 203: 4, 208: 2; Val 101: 2; Test 105: 5, 214: 2). Detector ghép đúng còn 3/2/5 nhịp Q trong Train/Val/Test. Đây là giới hạn dữ liệu, không thể sửa bằng cách đổi tên lớp hoặc tự thêm nhịp Test vào Train.

## Đã làm tiếp ngày 16/11/2026

### Giải thích lỗi record 228

`03_phan_tich_record_228.py` tái tạo đúng detector cũ và ghi từng ứng viên cùng ngưỡng tại thời điểm xét. Trong 1.659 nhịp bỏ sót, 1.641 nhịp có ứng viên sau hiệu chỉnh nằm trong ±50 ms nhưng bị ngưỡng loại; 18 nhịp không có ứng viên sau hiệu chỉnh trong khoảng đó. Phân tích này chỉ ra bước loại ứng viên liên quan đến các nhịp bỏ sót; chưa chứng minh rằng chỉ hạ ngưỡng sẽ sửa được lỗi mà không tăng FP, cũng chưa xác định nguyên nhân sinh lý/nhiễu của tín hiệu. Detector cũ còn dùng thống kê toàn record để khởi tạo ngưỡng nên không thể đưa nguyên trạng lên luồng thời gian thực.

Kết quả nằm trong `ket_qua_phan_tich_228/`. Record 228 thuộc Test và chỉ được chẩn đoán, không dùng để thử các ngưỡng cải tiến. Việc Test đã được quan sát phải được công bố trong báo cáo.

### Bộ lọc nhân quả

`04_kiem_tra_bo_loc_nhan_qua.py` dùng bộ lọc SOS có trạng thái, chỉ dựa vào mẫu hiện tại và quá khứ. Đã kiểm tra trên 23 record Train/Val: chia khối 127/360/1.024 mẫu cho kết quả giống xử lý liên tục trong phép đo float64 (sai khác lớn nhất 0); kiểm tra từng mẫu trên 4.096 mẫu đầu cũng đạt. Thay đổi phần tín hiệu tương lai không làm thay đổi đầu ra trước đó. Sai khác lớn nhất giữa bộ lọc float32 và float64 là khoảng 0,001020 mV.

Đã xuất hệ số, cấu hình, bảng sai số và header C ở `ket_qua_loc_nhan_qua/`. Đây là kiểm chứng trên máy tính; chưa phải xác nhận tương đương với firmware. Lọc một chiều làm thay đổi pha/biên độ so với Dataset v1, vì vậy chưa dùng dữ liệu nhân quả thay thế ngầm dữ liệu CNN hiện tại.

### Cải tiến detector nhân quả

Giữ nguyên kết quả nguyên mẫu `05a_thu_detector_nhan_qua.py`: Validation Precision 88,50%, Recall 77,49%. Mã này áp dụng khoảng cách ứng viên ngay khi gặp đỉnh cục bộ đầu tiên; ứng viên nhỏ đến sớm có thể chặn đỉnh mạnh hơn đến sau.

Trước khi chạy v2, ghi `giao_thuc_detector_v2.json`: gom ứng viên trong khoảng chờ hữu hạn 72 mẫu, chọn đỉnh mạnh nhất; thử đúng hai cửa sổ tìm lại R (54 và 90 mẫu). Chọn bằng trung bình F1 theo record của **19 record Train**, hòa điểm ưu tiên cửa sổ ngắn. Chỉ cấu hình được chọn mới được đánh giá trên 4 record Val. Không thử thêm cấu hình theo kết quả Val trong vòng này. Thông số chung: hệ số ngưỡng 0,25 trong công thức `threshold = noise_level + 0.25 × (signal_level − noise_level)`; khởi động 720 mẫu (2 giây); dung sai ghép 18 mẫu (50 ms); giữ cả nhịp khởi động/biên trong mẫu số. Giá trị ngưỡng thực tế thay đổi theo tín hiệu, không cố định bằng 0,25.

| Kết quả | TP | FP | FN | Precision | Recall | F1 gộp |
|---|---:|---:|---:|---:|---:|---:|
| v2, Train, cửa sổ 54 | 42.839 | 853 | 914 | 98,05% | 97,91% | 97,98% |
| v2, Train, cửa sổ 90 — được chọn | 43.047 | 538 | 706 | 98,77% | 98,39% | 98,58% |
| v2, Validation, cửa sổ 90 | 9.155 | 225 | 249 | 97,60% | 97,35% | 97,48% |

Mẫu số detector là toàn bộ nhịp chuẩn: Train 43.753, Val 9.404. Dataset v1 chỉ có nhịp đủ cửa sổ nên tương ứng là 43.744 và 9.402; khác biệt này do phạm vi tính, không phải đổi split.

Đạt điều kiện kỹ thuật tạm đặt trước vòng thử: Precision và Recall gộp trên Val đều từ 95%, cùng kiểm tra streaming. Đây không phải ngưỡng lâm sàng hoặc ngưỡng đã được thầy duyệt. Record Val 118 còn yếu: TP 2.059, FP 217, FN 219; Precision 90,47%, Recall 90,39%. Kết quả gộp không thay thế kết quả từng record.

`07_kiem_thu_detector.py` kiểm tra ghép một-một ở biên ±18 mẫu và khi một nhịp có hai phát hiện, không tạo đỉnh trên tín hiệu bằng 0, không phát hiện lặp trong 72 mẫu. Trên các đoạn Train 106/208, phát hiện giống nhau khi xử lý khối 1/127/360/1.024/20.000 mẫu; thay đổi tương lai không thay đổi các sự kiện đã phát trước đó. Chưa kiểm chứng detector float32 hoặc ESP32-S3. Thời gian nhận biết R có thể tăng do chờ ứng viên: giá trị lớn nhất của `(mẫu phát sự kiện − mẫu R do detector ước lượng)` trên Val là 131/360 ≈ 364 ms. Đây chưa phải độ trễ từ R chuẩn đến kết quả phân loại và chưa tính truyền khối hay suy luận.

### Kiểm tra dữ liệu và khả năng tái lập

`05_kiem_tra_va_luu_phien_ban.py` kiểm tra Dataset v1: shape, nhãn, số record, nhóm bệnh nhân không giao nhau, 201/202 cùng tập, và tính lại chuẩn hóa từ Train để so với toàn bộ mảng đã đóng gói. Sau kiểm tra, lưu `ket_qua_chot_du_lieu/validation.json` cùng SHA-256 dữ liệu thô, hiện vật đầu vào/đầu ra và mã nguồn. Các mục bên dưới ghi thứ tự chạy và giới hạn từng phép đo. Việc đọc Test ở đây chỉ nhằm kiểm tra tính toàn vẹn, không dùng để chọn cấu hình.

## Vấn đề chưa giải quyết — để nhóm đưa vào báo cáo

1. **Q:** giữ tạm 5 lớp theo đề cương; Q chỉ có 6/2/7 nhịp Train/Val/Test. Đề xuất cố định Macro-F1 đủ 5 lớp, công bố support và quy ước chỉ số không xác định, nhưng chưa ghi là thầy đã duyệt. Tăng trọng số/lặp mẫu không tạo thêm bệnh nhân mới. Nhóm tự đưa nội dung xin ý kiến vào báo cáo.
2. **Thống nhất dữ liệu offline và nhân quả:** Dataset v1 vẫn lọc hai chiều. Trước huấn luyện mô hình chính thức để triển khai, cần chốt phiên bản dữ liệu nhân quả, fit chuẩn hóa từ Train và kiểm tra CNN trên Val. Không coi việc cùng dải lọc là bảo đảm hai pipeline tương đương.
3. **Giới hạn detector:** chưa có search-back/loại sóng T, record 118 trên Val còn thấp, chưa đo trên bo. Bản v2 đủ để tiếp tục thử nghiệm, chưa có bằng chứng đạt độ chính xác triển khai cuối cùng.
4. **Test và phạm vi kết luận:** Test đã được xem trong kiểm định cũ/record 228; vòng cải tiến v2 không đọc Test. Phân biệt tính đúng kỹ thuật, điểm trên tập phát triển và đánh giá cuối.

Các hạng mục kỹ thuật của đợt tuần 8–9 đã có mã và hiện vật; Giai đoạn 1 vẫn chưa được đánh dấu hoàn tất vì những quyết định/phép kiểm chứng trên còn mở. Chưa huấn luyện CNN, lượng tử hóa INT8 hay viết báo cáo thay nhóm.

## Tái lập

Chạy từ thư mục gốc dự án bằng Python có NumPy, SciPy, wfdb. Môi trường chính xác của lần kiểm tra được ghi trong `ket_qua_chot_du_lieu/validation.json`. Các script cần dữ liệu và đầu ra tuần 3, 5, 6, 7 đã có; chỉ chạy tuần tự từng lệnh, không dùng Python `-O` vì các kiểm tra dùng `assert`.

```powershell
python "Tuần 8-9/01_kiem_tra_detector_aligned.py"
python "Tuần 8-9/02_kiem_dinh_toan_tin_hieu.py"
python "Tuần 8-9/03_phan_tich_record_228.py"
python "Tuần 8-9/04_kiem_tra_bo_loc_nhan_qua.py"
python "Tuần 8-9/05a_thu_detector_nhan_qua.py"
python "Tuần 8-9/06_cai_tien_detector.py" --stage train
python "Tuần 8-9/06_cai_tien_detector.py" --stage val
python "Tuần 8-9/07_kiem_thu_detector.py"
python "Tuần 8-9/05_kiem_tra_va_luu_phien_ban.py"
python "Tuần 8-9/08_xac_minh_phien_ban.py"
```

Script `05_kiem_tra_va_luu_phien_ban.py` chạy sau mọi bước sinh kết quả để dấu vân tay SHA-256 phản ánh hiện vật cuối cùng. Script 08 chỉ đối chiếu với snapshot này và báo file thiếu/đổi, không cập nhật snapshot. Chạy lại script sinh kết quả sẽ ghi lại đầu ra tương ứng; muốn thực hiện thí nghiệm khác cần thư mục và giao thức mới, tránh ghi đè kết quả v2 đã chọn. Thứ tự số 05/05a được giữ do hai file được tạo trước vòng cải tiến v2.

## Những phép đo khác nhau

| Hiện vật | Ý nghĩa |
|---|---|
| `ket_qua_kiem_tra/summary.json` | Detector offline, chỉ những đỉnh đủ cửa sổ 180 mẫu; số FP/FN đi kèm tập ghép đúng. |
| `detector_full_record_summary.json` trong folder trên | Detector offline trên toàn bản ghi, tính cả biên và cohort 44/48 riêng. |
| `ket_qua_phan_tich_228/` | Chẩn đoán lỗi Test đã được quan sát; không dùng để dò ngưỡng mới. |
| `ket_qua_loc_nhan_qua/` | Bộ lọc nhân quả trên Train/Val; kiểm tra chia khối, ảnh hưởng tương lai và sai số float32. |
| `ket_qua_detector_nhan_qua/` | Nguyên mẫu nhân quả ban đầu, giữ lại cả kết quả kém. |
| `ket_qua_detector_v2/` | Hai thử nghiệm Train được quy định trước, một cấu hình được đánh giá Val; không chạy Test. |
| `ket_qua_chot_du_lieu/` | Kiểm tra Dataset v1, nhóm bệnh nhân, chuẩn hóa và dấu vân tay các file. |

## Cách đọc các chỉ số và giới hạn phép thử

- F1 theo record của detector khác Macro-F1 năm lớp của CNN. F1 gộp được tính từ tổng TP/FP/FN; trung bình F1 theo record cho mỗi record trọng số bằng nhau. Cả hai đều được lưu trong JSON; bảng kết quả ở trên dùng F1 gộp.
- Kiểm tra float32 hiện chỉ áp dụng cho bộ lọc; detector v2 được đánh giá bằng float64 trên máy tính. Hệ số trong header C chưa chứng minh tính tương đương với firmware.
- Với khối 360 mẫu, chờ nhận đủ khối còn có thể thêm độ trễ. Cần đo cả chờ cửa sổ nhịp, tiền xử lý, suy luận và giao tiếp trên bo; không coi thời điểm sự kiện trong Python là benchmark ESP32-S3.
- Dữ liệu sửa chỉ chứa TP có nhãn; các NPZ này dùng thống kê chuẩn hóa của Train Dataset v1 và vẫn là dữ liệu offline. Khi tính kết quả toàn chuỗi phải giữ FP/FN trong phép đánh giá. Chi tiết giới hạn Q, tiền xử lý và Test đã ghi ở mục “Vấn đề chưa giải quyết”.

## Nguồn phương pháp và phần tự triển khai

API [SciPy sosfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html) hỗ trợ truyền trạng thái bộ lọc giữa các khối; [sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html) lọc hai chiều. Quy tắc gom ứng viên trong 72 mẫu ở v2 là lựa chọn thực nghiệm của dự án, không được trình bày như một thuật toán mới đã được công nhận hay bản cài đặt đầy đủ của Pan–Tompkins.

## Cấu trúc dữ liệu detector-aligned

Các đường dẫn kết quả trong mục này thuộc `ket_qua_kiem_tra/`.

Script 01 đọc đầu ra tuần 3, 5, 6 và thống kê chuẩn hóa Dataset v1; `summary.json` ghi số liệu và giới hạn. Dùng các lệnh ở mục “Tái lập” từ thư mục gốc dự án.

Mỗi `detector_matched_<split>.npz` chứa `x` (180 mẫu đã chuẩn hóa theo Train của Dataset v1), `y` (nhãn AAMI của annotation ghép đúng), `record`, `detected_sample`, `reference_sample`. Các file này **chỉ chứa TP có nhãn**. Khi tính kết quả toàn chuỗi phải đưa FP/FN trong `summary.json` vào mẫu số và báo sai; không tính chỉ trên các file NPZ. Đây vẫn là dữ liệu lọc hai chiều offline, chưa phải tín hiệu thời gian thực trên ESP32-S3.

Script 02 tái tạo detector trên toàn record và so sánh với các đỉnh tuần 3 đã đủ cửa sổ. `detector_full_record_by_record.csv` và `detector_full_record_summary.json` ghi kết quả toàn tín hiệu; không trộn các số này với phép đo chỉ trên cửa sổ 180 mẫu của tuần 5.
