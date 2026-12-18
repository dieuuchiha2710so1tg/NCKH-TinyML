"""Giao thức đánh giá dùng chung cho Giai đoạn 2 (Baseline và CNN A/B/C/D).

Áp dụng đúng định hướng của TS. Nguyễn Việt Hưng:
- Giữ đủ 5 lớp AAMI (N, S, V, F, Q); Macro-F1 5 lớp là chỉ số chính.
- Báo cáo thêm Macro-F1 4 lớp (N, S, V, F) làm chỉ số phụ (không thay thế chỉ số chính).
- Quy ước zero_division = 0.0 được chốt cứng trước khi chạy.
- Luôn báo cáo support từng lớp, ma trận nhầm lẫn 5x5 và kết quả theo từng bản ghi.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

CLASSES_5 = ["N", "S", "V", "F", "Q"]
CLASSES_4 = ["N", "S", "V", "F"]
ZERO_DIVISION = 0.0


def evaluate_predictions(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    records: Iterable[str] | None = None,
    classes: list[str] = CLASSES_5,
    zero_division: float = ZERO_DIVISION,
) -> dict:
    """Tính đầy đủ các chỉ số chính, chỉ số phụ, từng lớp, ma trận nhầm lẫn và theo bản ghi."""
    y_true_arr = np.asarray(list(y_true), dtype="U1")
    y_pred_arr = np.asarray(list(y_pred), dtype="U1")

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=classes,
        average=None,
        zero_division=zero_division,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=classes)

    per_class = {}
    for idx, cls in enumerate(classes):
        per_class[cls] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
            "predicted_count": int(np.sum(y_pred_arr == cls)),
        }

    macro_f1_5 = float(np.mean([per_class[c]["f1"] for c in CLASSES_5]))
    macro_f1_4 = float(np.mean([per_class[c]["f1"] for c in CLASSES_4]))
    accuracy = float(np.mean(y_true_arr == y_pred_arr))

    result = {
        "protocol_version": "v2_supervisor_approved",
        "zero_division": float(zero_division),
        "primary_metric": "macro_f1_5class",
        "secondary_metric": "macro_f1_4class_NSVF",
        "total_beats": int(len(y_true_arr)),
        "accuracy": accuracy,
        "macro_f1_5class": macro_f1_5,
        "macro_f1_4class_NSVF": macro_f1_4,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": classes,
            "matrix": cm.tolist(),
        },
    }

    if records is not None:
        rec_arr = np.asarray(list(records), dtype=str)
        per_record = []
        for rec_id in sorted(set(rec_arr.tolist())):
            mask = rec_arr == rec_id
            yt_r = y_true_arr[mask]
            yp_r = y_pred_arr[mask]
            p_r, r_r, f_r, s_r = precision_recall_fscore_support(
                yt_r, yp_r, labels=classes, average=None, zero_division=zero_division
            )
            present_idx = [i for i, s in enumerate(s_r) if s > 0]
            present_4_idx = [i for i in range(4) if s_r[i] > 0]
            per_record.append({
                "record": rec_id,
                "beats": int(mask.sum()),
                "accuracy": float(np.mean(yt_r == yp_r)),
                "macro_f1_5class_all": float(np.mean(f_r)),
                "macro_f1_present_classes": float(np.mean([f_r[i] for i in present_idx])) if present_idx else 0.0,
                "macro_f1_present_NSVF": float(np.mean([f_r[i] for i in present_4_idx])) if present_4_idx else 0.0,
                "present_classes": [classes[i] for i in present_idx],
                "per_class": {
                    classes[i]: {
                        "precision": float(p_r[i]),
                        "recall": float(r_r[i]),
                        "f1": float(f_r[i]),
                        "support": int(s_r[i]),
                        "predicted_count": int(np.sum(yp_r == classes[i])),
                    }
                    for i in range(len(classes))
                },
            })
        result["per_record"] = per_record
        result["mean_record_accuracy"] = float(np.mean([r["accuracy"] for r in per_record]))
        result["mean_record_macro_f1_present_NSVF"] = float(
            np.mean([r["macro_f1_present_NSVF"] for r in per_record])
        )

    return result


def save_protocol_config(path: Path) -> dict:
    """Lưu file cấu hình giao thức đánh giá chốt cứng trước khi huấn luyện."""
    config = {
        "protocol_name": "TinyML_ECG_Evaluation_Protocol_v2",
        "classes": CLASSES_5,
        "secondary_classes": CLASSES_4,
        "zero_division": ZERO_DIVISION,
        "zero_division_explanation": (
            "Nếu mô hình không dự đoán bất kỳ nhịp nào thuộc lớp c (TP+FP=0), "
            "Precision(c)=0.0 và F1(c)=0.0; nếu lớp c không có mẫu nào trong tập con (TP+FN=0), "
            "Recall(c)=0.0 và F1(c)=0.0."
        ),
        "primary_reporting_metric": "macro_f1_5class",
        "secondary_reporting_metric": "macro_f1_4class_NSVF",
        "validation_model_selection": {
            "primary_selection_criterion": "macro_f1_4class_NSVF",
            "guardrails": [
                "Kiểm tra đồng thời mean_record_macro_f1_present_NSVF trên 4 bản ghi Val (101, 118, 205, 223) để tránh một bản ghi (như 118) kéo lệch quyết định.",
                "Kiểm tra F1 lớp V và lớp S không bị sụp đổ.",
                "Nếu hai cấu hình chênh nhau < 0.5 điểm phần trăm về Macro-F1 4 lớp, ưu tiên cấu hình có Macro-F1 5 lớp cao hơn hoặc nhẹ hơn (ít tham số/arena hơn)."
            ],
            "rationale": (
                "Validation chỉ có 2 nhịp lớp Q (đều ở bản ghi 101). Nếu chọn checkpoint/siêu tham số thuần "
                "theo Macro-F1 5 lớp, chỉ 1 nhịp Q đổi nhãn có thể làm Macro-F1 nhảy 6.67–13.33 điểm phần trăm, "
                "gây nhiễu nghiêm trọng. Macro-F1 5 lớp vẫn luôn là chỉ số báo cáo chính thức của đề tài."
            ),
        },
        "imbalance_handling_policy": (
            "Chỉ áp dụng xử lý mất cân bằng (class weight hoặc oversampling) trên tập Train. "
            "Tuyệt đối không chuyển bản ghi giữa Train/Val/Test để tăng số mẫu lớp Q."
        ),
        "required_outputs_per_experiment": [
            "macro_f1_5class (mean ± std across 3 seeds)",
            "macro_f1_4class_NSVF (mean ± std across 3 seeds, clearly labeled secondary)",
            "per-class precision, recall, f1, and support",
            "5x5 confusion matrix",
            "per-record metrics table on Validation (and on Test at final evaluation)"
        ],
        "seeds": [42, 123, 2026],
        "proposal_targets": {
            "int8_vs_fp32_max_macro_f1_drop_pp": 3.0,
            "compact_vs_base_int8_max_macro_f1_drop_pp": 2.0,
            "compact_vs_base_int8_min_arena_reduction_pct": 20.0,
            "reference_macro_f1_pct": 85.0,
            "reference_v_f1_pct": 85.0,
            "reference_arena_max_kb": 50.0,
            "reference_model_max_kb": 100.0,
            "reference_p95_invoke_max_ms": 100.0
        }
    }
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config
