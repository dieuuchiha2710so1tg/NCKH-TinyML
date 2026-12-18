"""Tạo lại tập detector-aligned bằng kết quả ghép R một-một ±50 ms tuần 5.

Giữ nguyên các đầu ra tuần 3–7; chạy từ bất kỳ thư mục con nào của dự án.
Tập xuất ra chỉ chứa TP có nhãn AAMI. FP/FN được lưu riêng để phép đánh giá
end-to-end không vô tình loại nhịp bỏ sót hoặc phát hiện thừa khỏi mẫu số.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "mitdb").is_dir()), None)
if PROJECT is None:
    raise FileNotFoundError("Không tìm thấy thư mục dự án chứa mitdb")
WEEK3 = PROJECT / "Tuần 3-4" / "ket_qua_ecg"
WEEK5 = PROJECT / "Tuần 5-6-7" / "ket_qua_tuan_5"
WEEK6 = PROJECT / "Tuần 5-6-7" / "ket_qua_tuan_6"
DATASET_V1 = PROJECT / "Tuần 5-6-7" / "dataset_v1"
OUT = PROJECT / "Tuần 8-9" / "ket_qua_kiem_tra"
OUT.mkdir(parents=True, exist_ok=True)
normalization = json.loads((DATASET_V1 / "normalization.json").read_text(encoding="utf-8"))
train_mean = float(normalization["train_mean"])
train_std = float(normalization["train_std"])
if not np.isfinite(train_mean) or not np.isfinite(train_std) or train_std <= 0:
    raise ValueError("Thống kê chuẩn hóa Dataset v1 không hợp lệ")

AAMI = {
    "N": set("N L R e j".split()),
    "S": set("A a J S".split()),
    "V": set("V E".split()),
    "F": {"F"},
    "Q": set("/ f Q".split()),
}
LABEL = {symbol: cls for cls, symbols in AAMI.items() for symbol in symbols}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


split_rows = read_csv(WEEK6 / "split_train_val_test.csv")
split_by_record = {row["record"]: row["split"] for row in split_rows}
if len(split_by_record) != 44 or set(split_by_record.values()) != {"train", "val", "test"}:
    raise ValueError("Split 44 record không hợp lệ")

matches = read_csv(WEEK5 / "matched_peaks.csv")
match_by_peak = {}
for row in matches:
    if row["record"] not in split_by_record:
        continue
    key = (row["record"], int(row["detected_sample"]))
    if key in match_by_peak:
        raise ValueError(f"Đỉnh detector ghép nhiều lần: {key}")
    match_by_peak[key] = row

old_symbols = {
    (row["record"], int(row["r_peak_sample"])): row["symbol"]
    for row in read_csv(WEEK3 / "beat_index.csv")
    if row["record"] in split_by_record
}

parts = {split: {k: [] for k in ("x", "y", "record", "detected_sample", "reference_sample")}
         for split in ("train", "val", "test")}
seen = set()
counts = Counter()
for record, split in sorted(split_by_record.items()):
    with np.load(WEEK3 / record / "beats_180.npz") as saved:
        beats, peaks = saved["beats"], saved["r_peaks"]
        if len(beats) != len(peaks):
            raise ValueError(f"Số cửa sổ và đỉnh R không khớp ở record {record}")
        for beat, peak_value in zip(beats, peaks):
            key = (record, int(peak_value))
            if key in seen:
                raise ValueError(f"Đỉnh R bị lặp: {key}")
            seen.add(key)
            match = match_by_peak.get(key)
            if match is None:
                counts[f"{split}_fp"] += 1
                if old_symbols.get(key) in LABEL:
                    counts[f"{split}_fp_previously_labeled"] += 1
                continue
            counts[f"{split}_tp"] += 1
            symbol = match["symbol"]
            label = LABEL.get(symbol)
            if label is None:
                counts[f"{split}_matched_excluded_symbol"] += 1
                continue
            item = parts[split]
            item["x"].append(beat)
            item["y"].append(label)
            item["record"].append(record)
            item["detected_sample"].append(key[1])
            item["reference_sample"].append(int(match["reference_sample"]))

if not set(match_by_peak).issubset(seen):
    raise ValueError("Một số ghép tuần 5 không có cửa sổ detector tương ứng")

for row in read_csv(WEEK5 / "false_negative_beats.csv"):
    if row["record"] in split_by_record:
        counts[f"{split_by_record[row['record']]}_fn"] += 1

for split, item in parts.items():
    arrays = {
        "x": ((np.asarray(item["x"], dtype=np.float32).reshape(-1, 180) - train_mean) / train_std).astype(np.float32),
        "y": np.asarray(item["y"], dtype="U1"),
        "record": np.asarray(item["record"], dtype="U3"),
        "detected_sample": np.asarray(item["detected_sample"], dtype=np.int32),
        "reference_sample": np.asarray(item["reference_sample"], dtype=np.int32),
    }
    if not (len(arrays["x"]) == len(arrays["y"]) == len(arrays["record"])):
        raise ValueError(f"Kích thước mảng không khớp ở {split}")
    np.savez_compressed(OUT / f"detector_matched_{split}.npz", **arrays)
    counts[f"{split}_labeled_tp"] = len(arrays["y"])

summary = {
    "source": "Tuần 5 ±50 ms one-to-one matches on 180-sample eligible detector peaks",
    "normalization": "Dataset v1 train mean/std applied to all splits",
    "cohort_records": 44,
    "counts": dict(sorted(counts.items())),
    "limits": ["Detector peaks at record edges are absent from the week 3 beat files.",
               "Only matched peaks with AAMI labels are in the NPZ files; include FP/FN when reporting end-to-end metrics.",
               "These windows still use offline zero-phase filtering and are not a real-time ESP32 measurement."],
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
