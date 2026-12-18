"""Kiểm định lại detector tuần 3 trên toàn record, gồm đỉnh sát biên.

Thuật toán được chép nguyên logic từ Bao_lam_tuan_3_4.ipynb. Trước khi tính
chỉ số, script xác nhận những đỉnh đủ cửa sổ tái tạo đúng beats_180.npz.
"""

import csv
import json
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, find_peaks, sosfiltfilt


PROJECT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "mitdb").is_dir()), None)
if PROJECT is None:
    raise FileNotFoundError("Không tìm thấy thư mục dự án chứa mitdb")
WEEK3 = PROJECT / "Tuần 3-4" / "ket_qua_ecg"
WEEK6 = PROJECT / "Tuần 5-6-7" / "ket_qua_tuan_6"
DATA = PROJECT / "mitdb" / "mit-bih-arrhythmia-database-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
OUT = PROJECT / "Tuần 8-9" / "ket_qua_kiem_tra"
OUT.mkdir(parents=True, exist_ok=True)
BEAT_SYMBOLS = set("N L R e j A a J S V E F / f Q ?".split())


def pan_tompkins(signal, fs):
    lo, hi = 5.0, min(15.0, fs * 0.45)
    sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    qrs = sosfiltfilt(sos, signal)
    derivative = np.diff(qrs, prepend=qrs[0]) * fs
    squared = derivative ** 2
    width = max(1, int(round(0.150 * fs)))
    integrated = np.convolve(squared, np.ones(width) / width, mode="same")
    distance = max(1, int(0.200 * fs))
    candidates, _ = find_peaks(integrated, distance=distance, prominence=0)
    if not len(candidates):
        return np.array([], dtype=int)
    heights = integrated[candidates]
    signal_level = float(np.percentile(heights, 90))
    noise_level = float(np.percentile(heights, 25))
    threshold = noise_level + 0.25 * (signal_level - noise_level)
    accepted = []
    for idx in candidates:
        level = integrated[idx]
        if level >= threshold:
            left, right = max(0, idx - int(.075 * fs)), min(len(signal), idx + int(.075 * fs) + 1)
            accepted.append(left + int(np.argmax(np.abs(signal[left:right]))))
            signal_level = 0.125 * level + 0.875 * signal_level
        else:
            noise_level = 0.125 * level + 0.875 * noise_level
        threshold = noise_level + 0.25 * (signal_level - noise_level)
    refined = []
    for peak in accepted:
        if not refined or peak - refined[-1] >= int(.200 * fs):
            refined.append(peak)
        elif abs(signal[peak]) > abs(signal[refined[-1]]):
            refined[-1] = peak
    return np.asarray(refined, dtype=int)


def match_counts(detected, reference, tolerance):
    i = j = tp = fp = fn = 0
    while i < len(detected) and j < len(reference):
        delta = int(detected[i] - reference[j])
        if abs(delta) <= tolerance:
            tp += 1
            i += 1
            j += 1
        elif detected[i] < reference[j]:
            fp += 1
            i += 1
        else:
            fn += 1
            j += 1
    return tp, fp + len(detected) - i, fn + len(reference) - j


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    split_by_record = {r["record"]: r["split"] for r in read_csv(WEEK6 / "split_train_val_test.csv")}
    records = json.loads((WEEK3 / "manifest.json").read_text(encoding="utf-8"))["records"]
    if len(records) != 48 or len(split_by_record) != 44:
        raise ValueError("Danh sách record không hợp lệ")

    rows = []
    for record in records:
        with np.load(WEEK3 / record / "cleaned.npz") as saved:
            signal = saved["filtered"].astype(np.float64)
            fs = float(saved["fs"])
        detected = pan_tompkins(signal, fs)
        eligible = detected[(detected >= 90) & (detected + 90 <= len(signal))]
        with np.load(WEEK3 / record / "beats_180.npz") as saved:
            stored = saved["r_peaks"]
        if not np.array_equal(eligible, stored):
            raise ValueError(f"Detector tái tạo không khớp nhịp tuần 3 ở record {record}")
        annotation = wfdb.rdann(str(DATA / record), "atr")
        reference = np.asarray([int(p) for p, symbol in zip(annotation.sample, annotation.symbol)
                                if symbol in BEAT_SYMBOLS], dtype=int)
        tp, fp, fn = match_counts(detected, reference, int(round(.05 * fs)))
        rows.append({"record": record, "cohort": "classifier_44" if record in split_by_record else "paced_excluded",
                     "split": split_by_record.get(record, ""), "reference_beats": len(reference),
                     "detected_all": len(detected), "detected_with_window": len(eligible),
                     "edge_peaks": len(detected) - len(eligible), "TP": tp, "FP": fp, "FN": fn})

    with (OUT / "detector_full_record_by_record.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for name, group in (("all_48", rows), ("classifier_44", [r for r in rows if r["cohort"] == "classifier_44"])):
        tp, fp, fn = (sum(int(r[key]) for r in group) for key in ("TP", "FP", "FN"))
        ppv = tp / (tp + fp)
        recall = tp / (tp + fn)
        summary[name] = {"records": len(group), "TP": tp, "FP": fp, "FN": fn,
                         "edge_peaks": sum(r["edge_peaks"] for r in group),
                         "precision_ppv": ppv, "recall_sensitivity": recall,
                         "f1": 2 * ppv * recall / (ppv + recall)}
    (OUT / "detector_full_record_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
