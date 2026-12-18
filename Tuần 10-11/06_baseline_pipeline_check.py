"""Chạy thử nghiệm Baseline phân loại 5 lớp AAMI (CHỈ Train -> Validation, KHÔNG đọc Test).

Mục tiêu theo chỉ đạo của TS. Nguyễn Việt Hưng:
1. Kiểm chứng toàn bộ pipeline đánh giá chính thức (eval_protocol.py):
   - Macro-F1 5 lớp (chỉ số chính, zero_division=0.0)
   - Macro-F1 4 lớp N/S/V/F (chỉ số phụ)
   - Precision / Recall / F1 / support từng lớp và ma trận nhầm lẫn 5x5
   - Kết quả theo từng bản ghi Validation (101, 118, 205, 223)
   - Trung bình ± độ lệch chuẩn qua 3 seed cố định (42, 123, 2026)
   - Xử lý mất cân bằng (class_weight='balanced') chỉ trên Train.
2. So sánh chạy thử trên Dataset v1 (chỉ để test pipeline, không đưa vào kết quả chính thức)
   với Dataset v2 (bản chuẩn lọc nhân quả float32).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier

from eval_protocol import CLASSES_5, ZERO_DIVISION, evaluate_predictions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATASET_V1 = ROOT / "Tuần 5-6-7" / "dataset_v1"
DATASET_V2 = HERE / "dataset_v2"
OUT = HERE / "ket_qua_baseline_val"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]


def load_train_val(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chỉ nạp train.npz và val.npz; tuyệt đối không đọc test.npz."""
    with np.load(dataset_dir / "train.npz") as tr:
        x_tr = tr["x"].astype(np.float32)
        y_tr = tr["y"].astype("U1")
    with np.load(dataset_dir / "val.npz") as va:
        x_va = va["x"].astype(np.float32)
        y_va = va["y"].astype("U1")
        rec_va = va["record"].astype(str)
    return x_tr, y_tr, x_va, y_va, rec_va


def run_model_family(
    dataset_name: str,
    dataset_dir: Path,
    official_for_results: bool,
) -> dict:
    x_tr, y_tr, x_va, y_va, rec_va = load_train_val(dataset_dir)

    # 1) Baseline tuyến tính gọn: SGDClassifier (log_loss, balanced trên Train, 3 seed)
    lr_runs = []
    for seed in SEEDS:
        print(f"[{dataset_name}] Fitting SGD-LogReg seed={seed}...", flush=True)
        clf = SGDClassifier(
            loss="log_loss",
            alpha=1e-3,
            max_iter=50,
            tol=1e-3,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_tr, y_tr)
        y_pred = clf.predict(x_va)
        ev = evaluate_predictions(y_va, y_pred, records=rec_va, classes=CLASSES_5, zero_division=ZERO_DIVISION)
        lr_runs.append({"seed": seed, "metrics": ev})

    # 2) Baseline phi tuyến: HistGradientBoostingClassifier (balanced trên Train, 3 seed)
    hgb_runs = []
    for seed in SEEDS:
        print(f"[{dataset_name}] Fitting HistGradientBoosting seed={seed}...", flush=True)
        clf = HistGradientBoostingClassifier(
            max_iter=60,
            max_depth=6,
            max_bins=128,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_tr, y_tr)
        y_pred = clf.predict(x_va)
        ev = evaluate_predictions(y_va, y_pred, records=rec_va, classes=CLASSES_5, zero_division=ZERO_DIVISION)
        hgb_runs.append({"seed": seed, "metrics": ev})

    def summarize_runs(runs: list[dict]) -> dict:
        m5 = [r["metrics"]["macro_f1_5class"] for r in runs]
        m4 = [r["metrics"]["macro_f1_4class_NSVF"] for r in runs]
        acc = [r["metrics"]["accuracy"] for r in runs]
        mr4 = [r["metrics"]["mean_record_macro_f1_present_NSVF"] for r in runs]
        per_cls_summary = {}
        for c in CLASSES_5:
            f1s = [r["metrics"]["per_class"][c]["f1"] for r in runs]
            ps = [r["metrics"]["per_class"][c]["precision"] for r in runs]
            rs = [r["metrics"]["per_class"][c]["recall"] for r in runs]
            per_cls_summary[c] = {
                "support": runs[0]["metrics"]["per_class"][c]["support"],
                "f1_mean": round(float(np.mean(f1s)), 4),
                "f1_std": round(float(np.std(f1s)), 4),
                "precision_mean": round(float(np.mean(ps)), 4),
                "recall_mean": round(float(np.mean(rs)), 4),
            }
        return {
            "seeds": SEEDS,
            "macro_f1_5class_primary": {"mean": round(float(np.mean(m5)), 4), "std": round(float(np.std(m5)), 4)},
            "macro_f1_4class_NSVF_secondary": {"mean": round(float(np.mean(m4)), 4), "std": round(float(np.std(m4)), 4)},
            "mean_record_macro_f1_present_NSVF": {"mean": round(float(np.mean(mr4)), 4), "std": round(float(np.std(mr4)), 4)},
            "accuracy": {"mean": round(float(np.mean(acc)), 4), "std": round(float(np.std(acc)), 4)},
            "per_class": per_cls_summary,
            "seed0_confusion_matrix": runs[0]["metrics"]["confusion_matrix"],
            "seed0_per_record_val": [
                {
                    "record": pr["record"],
                    "beats": pr["beats"],
                    "accuracy": round(pr["accuracy"], 4),
                    "macro_f1_present_NSVF": round(pr["macro_f1_present_NSVF"], 4),
                    "present_classes": pr["present_classes"],
                }
                for pr in runs[0]["metrics"]["per_record"]
            ],
        }

    return {
        "dataset": dataset_name,
        "official_for_results": official_for_results,
        "note": (
            "Dataset v2 (causal float32) là dữ liệu chính thức cho thí nghiệm Giai đoạn 2."
            if official_for_results
            else "Dataset v1 chỉ dùng chạy thử kiểm tra pipeline, KHÔNG đưa vào kết quả chính thức."
        ),
        "train_beats": int(len(y_tr)),
        "val_beats": int(len(y_va)),
        "test_records_used": 0,
        "models": {
            "sgd_logistic_balanced": summarize_runs(lr_runs),
            "hist_gradient_boosting_balanced": summarize_runs(hgb_runs),
        },
    }


def main() -> None:
    res_v1 = run_model_family("dataset_v1_offline_dry_run", DATASET_V1, official_for_results=False)
    res_v2 = run_model_family("dataset_v2_causal_fp32_official", DATASET_V2, official_for_results=True)

    full = {
        "protocol_file": "Tuần 10-11/giao_thuc_danh_gia.json",
        "evaluation_split": "validation_only",
        "test_data_accessed": False,
        "results": {
            "dataset_v1_dry_run": res_v1,
            "dataset_v2_official": res_v2,
        },
    }
    (OUT / "baseline_validation_summary.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")

    # Xuất bảng CSV gọn dễ đưa vào báo cáo
    table_rows = []
    for ds_key, ds_obj in (("dataset_v1_dry_run", res_v1), ("dataset_v2_official", res_v2)):
        for m_name, m_obj in ds_obj["models"].items():
            table_rows.append({
                "dataset": ds_key,
                "official": ds_obj["official_for_results"],
                "model": m_name,
                "macro_f1_5class_mean": m_obj["macro_f1_5class_primary"]["mean"],
                "macro_f1_5class_std": m_obj["macro_f1_5class_primary"]["std"],
                "macro_f1_4class_mean": m_obj["macro_f1_4class_NSVF_secondary"]["mean"],
                "macro_f1_4class_std": m_obj["macro_f1_4class_NSVF_secondary"]["std"],
                "mean_rec_f1_4class": m_obj["mean_record_macro_f1_present_NSVF"]["mean"],
                "f1_N": m_obj["per_class"]["N"]["f1_mean"],
                "f1_S": m_obj["per_class"]["S"]["f1_mean"],
                "f1_V": m_obj["per_class"]["V"]["f1_mean"],
                "f1_F": m_obj["per_class"]["F"]["f1_mean"],
                "f1_Q": m_obj["per_class"]["Q"]["f1_mean"],
            })
    with (OUT / "baseline_validation_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    print(json.dumps(full, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
