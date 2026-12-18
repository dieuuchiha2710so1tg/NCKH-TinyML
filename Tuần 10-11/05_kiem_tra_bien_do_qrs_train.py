"""Kiểm tra biến thiên biên độ QRS trên 19 bản ghi Train và báo cáo chi tiết theo từng bản ghi Train/Val.

Trả lời trực tiếp câu hỏi & lưu ý của TS. Nguyễn Việt Hưng:
1. Trong tập Train (19 bản ghi), có bản ghi nào có biên độ QRS thay đổi mạnh tương tự hiện tượng
   gây bỏ sót do ngưỡng thích nghi ở record 228 hay không? (KHÔNG đọc Test!)
2. Báo cáo chi tiết kết quả detector nhân quả v2 theo TỪNG BẢN GHI trên Train (19) và Validation (4),
   phân tích riêng record 118 trên Validation đang kéo điểm gộp xuống.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEEK3 = ROOT / "Tuần 3-4" / "ket_qua_ecg"
WEEK6 = ROOT / "Tuần 5-6-7" / "ket_qua_tuan_6"
WEEK89 = ROOT / "Tuần 8-9"
DATA = ROOT / "mitdb" / "mit-bih-arrhythmia-database-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
OUT = HERE / "ket_qua_kiem_tra_train_val"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FS = 360.0
BEAT_SYMBOLS = set("N L R e j A a J S V E F / f Q ?".split())


def read_csv_map(path: Path, key: str) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def qrs_amplitude_stats(raw: np.ndarray, ref_peaks: np.ndarray, sos32: np.ndarray, qrs_sos32: np.ndarray) -> dict:
    """Đo phân bố biên độ đỉnh |ECG lọc nhân quả| và năng lượng tích phân QRS tại các nhịp chuẩn."""
    ecg = sosfilt(sos32, raw.astype(np.float32))
    qrs = sosfilt(qrs_sos32, ecg)
    deriv = np.diff(qrs, prepend=qrs[0]) * FS
    sq = deriv.astype(np.float64) ** 2
    kernel = np.ones(54, dtype=np.float64) / 54.0
    mwi = np.convolve(sq, kernel, mode="full")[: len(sq)]

    amps = []
    energies = []
    for p in ref_peaks:
        if p < 720 or p + 30 >= len(ecg):
            continue
        amps.append(float(np.max(np.abs(ecg[p - 15 : p + 25]))))
        energies.append(float(np.max(mwi[p - 10 : p + 55])))

    a = np.asarray(amps, dtype=np.float64)
    e = np.asarray(energies, dtype=np.float64)

    # Đo tỷ lệ thay đổi đột ngột giữa cửa sổ 10 giây kề nhau (đặc trưng gây kẹt ngưỡng thích nghi)
    n_blocks = len(e) // 10
    block_meds = np.array([np.median(e[i * 10 : (i + 1) * 10]) for i in range(n_blocks)]) if n_blocks >= 2 else np.array([1.0])
    step_ratios = np.maximum(block_meds[1:], 1e-12) / np.maximum(block_meds[:-1], 1e-12) if len(block_meds) >= 2 else np.array([1.0])
    max_drop_ratio = float(np.max(np.maximum(block_meds[:-1], 1e-12) / np.maximum(block_meds[1:], 1e-12))) if len(block_meds) >= 2 else 1.0

    # Tỷ lệ phân vị cao/thấp đo độ rộng dải động (dynamic range) biên độ & năng lượng QRS
    amp_p95_p05 = float(np.percentile(a, 95) / max(np.percentile(a, 5), 1e-6))
    amp_p99_p10 = float(np.percentile(a, 99) / max(np.percentile(a, 10), 1e-6))
    amp_cv = float(np.std(a) / max(np.mean(a), 1e-6))
    energy_p95_p05 = float(np.percentile(e, 95) / max(np.percentile(e, 5), 1e-6))
    energy_p99_p10 = float(np.percentile(e, 99) / max(np.percentile(e, 10), 1e-6))
    energy_cv = float(np.std(e) / max(np.mean(e), 1e-6))

    return {
        "beats_analyzed": int(len(a)),
        "qrs_amp_median_mv": round(float(np.median(a)), 4),
        "qrs_amp_p05_mv": round(float(np.percentile(a, 5)), 4),
        "qrs_amp_p95_mv": round(float(np.percentile(a, 95)), 4),
        "qrs_amp_cv": round(amp_cv, 4),
        "qrs_amp_p95_to_p05_ratio": round(amp_p95_p05, 3),
        "qrs_amp_p99_to_p10_ratio": round(amp_p99_p10, 3),
        "mwi_energy_cv": round(energy_cv, 4),
        "mwi_energy_p95_to_p05_ratio": round(energy_p95_p05, 3),
        "mwi_energy_p99_to_p10_ratio": round(energy_p99_p10, 3),
        "max_10beat_energy_drop_ratio": round(max_drop_ratio, 3),
    }


def main() -> None:
    sos32 = butter(2, [0.5, 45.0], fs=FS, btype="bandpass", output="sos").astype(np.float32)
    qrs_sos32 = butter(2, [5.0, 15.0], fs=FS, btype="bandpass", output="sos").astype(np.float32)

    with (WEEK6 / "split_train_val_test.csv").open(encoding="utf-8-sig") as f:
        split_rows = [r for r in csv.DictReader(f) if r["split"] in ("train", "val")]
    assert len(split_rows) == 23

    det_train_map = read_csv_map(WEEK89 / "ket_qua_detector_v2" / "train_lookback_90.csv", "record")
    det_val_map = read_csv_map(WEEK89 / "ket_qua_detector_v2" / "validation.csv", "record")
    det_v2_map = {**det_train_map, **det_val_map}

    # Cũng đọc kết quả detector offline cũ (chỉ cho 23 bản ghi Train/Val!) để xem bản ghi nào từng tụt Recall ở detector cũ
    det_old_all = read_csv_map(WEEK89 / "ket_qua_kiem_tra" / "detector_full_record_by_record.csv", "record")

    rows = []
    for sr in split_rows:
        rec = sr["record"]
        split = sr["split"]
        with np.load(WEEK3 / rec / "cleaned.npz") as d:
            raw = d["raw"].astype(np.float32)
        ann = wfdb.rdann(str(DATA / rec), "atr")
        ref = np.asarray([int(p) for p, s in zip(ann.sample, ann.symbol) if s in BEAT_SYMBOLS], dtype=int)

        stats = qrs_amplitude_stats(raw, ref, sos32, qrs_sos32)
        v2 = det_v2_map[rec]
        old = det_old_all[rec]
        old_tp, old_fp, old_fn = int(old["TP"]), int(old["FP"]), int(old["FN"])
        old_rec = old_tp / (old_tp + old_fn) if (old_tp + old_fn) else 0.0
        old_prec = old_tp / (old_tp + old_fp) if (old_tp + old_fp) else 0.0

        rows.append({
            "record": rec,
            "split": split,
            "ref_beats": int(len(ref)),
            "old_offline_precision": round(old_prec, 4),
            "old_offline_recall": round(old_rec, 4),
            "old_offline_FN": old_fn,
            "v2_causal_TP": int(v2["TP"]),
            "v2_causal_FP": int(v2["FP"]),
            "v2_causal_FN": int(v2["FN"]),
            "v2_causal_precision": round(float(v2["precision"]), 4),
            "v2_causal_recall": round(float(v2["recall"]), 4),
            "v2_causal_f1": round(float(v2["f1"]), 4),
            **stats,
        })

    with (OUT / "per_record_train_val_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    # Xếp hạng bản ghi Train có biến thiên biên độ/năng lượng QRS mạnh nhất (ứng viên kiểm chứng ngưỡng thích nghi)
    top_qrs_var_train = sorted(
        train_rows,
        key=lambda r: (r["mwi_energy_p95_to_p05_ratio"], r["qrs_amp_p95_to_p05_ratio"]),
        reverse=True,
    )[:6]

    # Phân tích ảnh hưởng record 118 trên Validation
    val_all_tp = sum(r["v2_causal_TP"] for r in val_rows)
    val_all_fp = sum(r["v2_causal_FP"] for r in val_rows)
    val_all_fn = sum(r["v2_causal_FN"] for r in val_rows)
    val_no118 = [r for r in val_rows if r["record"] != "118"]
    n118_tp = sum(r["v2_causal_TP"] for r in val_no118)
    n118_fp = sum(r["v2_causal_FP"] for r in val_no118)
    n118_fn = sum(r["v2_causal_FN"] for r in val_no118)

    # Vẽ biểu đồ biến thiên QRS vs Recall trên Train & Val
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for split, color, marker in (("train", "tab:blue", "o"), ("val", "tab:orange", "s")):
        sub = [r for r in rows if r["split"] == split]
        x = [r["mwi_energy_p95_to_p05_ratio"] for r in sub]
        y = [r["v2_causal_recall"] * 100.0 for r in sub]
        axes[0].scatter(x, y, c=color, marker=marker, s=55, label=split)
        for r in sub:
            if r["v2_causal_recall"] < 0.97 or r["mwi_energy_p95_to_p05_ratio"] > 8:
                axes[0].annotate(r["record"], (r["mwi_energy_p95_to_p05_ratio"], r["v2_causal_recall"] * 100.0),
                                 xytext=(4, 3), textcoords="offset points", fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Tỷ số năng lượng QRS p95/p05 (log scale)")
    axes[0].set_ylabel("Recall detector nhân quả v2 (%)")
    axes[0].set_title("Biến thiên năng lượng QRS vs Recall (23 bản ghi Train/Val)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    val_names = [r["record"] for r in val_rows]
    xpos = np.arange(len(val_names))
    axes[1].bar(xpos - 0.18, [r["v2_causal_precision"] * 100 for r in val_rows], width=0.35, label="Precision")
    axes[1].bar(xpos + 0.18, [r["v2_causal_recall"] * 100 for r in val_rows], width=0.35, label="Recall")
    axes[1].set_xticks(xpos)
    axes[1].set_xticklabels(val_names)
    axes[1].set_ylim(85, 101)
    axes[1].set_ylabel("%")
    axes[1].set_title("Kết quả detector v2 theo từng bản ghi Validation")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "bien_thien_qrs_train_val.png", dpi=160)
    plt.close(fig)

    summary = {
        "scope": "19_train_and_4_val_records_only_zero_test",
        "test_records_used": 0,
        "train_high_qrs_variability_candidates": [
            {
                "record": r["record"],
                "qrs_amp_p95_to_p05_ratio": r["qrs_amp_p95_to_p05_ratio"],
                "qrs_amp_cv": r["qrs_amp_cv"],
                "mwi_energy_p95_to_p05_ratio": r["mwi_energy_p95_to_p05_ratio"],
                "max_10beat_energy_drop_ratio": r["max_10beat_energy_drop_ratio"],
                "old_offline_recall": r["old_offline_recall"],
                "old_offline_FN": r["old_offline_FN"],
                "v2_causal_recall": r["v2_causal_recall"],
                "v2_causal_FN": r["v2_causal_FN"],
                "v2_causal_FP": r["v2_causal_FP"],
            }
            for r in top_qrs_var_train
        ],
        "validation_per_record": [
            {
                "record": r["record"],
                "TP": r["v2_causal_TP"],
                "FP": r["v2_causal_FP"],
                "FN": r["v2_causal_FN"],
                "precision": r["v2_causal_precision"],
                "recall": r["v2_causal_recall"],
                "f1": r["v2_causal_f1"],
                "qrs_amp_p95_to_p05_ratio": r["qrs_amp_p95_to_p05_ratio"],
                "mwi_energy_p95_to_p05_ratio": r["mwi_energy_p95_to_p05_ratio"],
            }
            for r in val_rows
        ],
        "validation_record_118_impact": {
            "all_4_val_pooled": {
                "TP": val_all_tp,
                "FP": val_all_fp,
                "FN": val_all_fn,
                "precision": round(val_all_tp / (val_all_tp + val_all_fp), 4),
                "recall": round(val_all_tp / (val_all_tp + val_all_fn), 4),
                "f1": round(2 * val_all_tp / (2 * val_all_tp + val_all_fp + val_all_fn), 4),
            },
            "other_3_val_without_118": {
                "TP": n118_tp,
                "FP": n118_fp,
                "FN": n118_fn,
                "precision": round(n118_tp / (n118_tp + n118_fp), 4),
                "recall": round(n118_tp / (n118_tp + n118_fn), 4),
                "f1": round(2 * n118_tp / (2 * n118_tp + n118_fp + n118_fn), 4),
            },
            "record_118_share_of_val_FP_pct": round(det_val_map["118"] and int(det_val_map["118"]["FP"]) / max(val_all_fp, 1) * 100.0, 2),
            "record_118_share_of_val_FN_pct": round(det_val_map["118"] and int(det_val_map["118"]["FN"]) / max(val_all_fn, 1) * 100.0, 2),
        },
    }
    (OUT / "summary_train_val_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
