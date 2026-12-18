"""Phân tích định lượng độ nhạy của Macro-F1 đối với lớp Q (6/2/7 nhịp) và lưu giao thức đánh giá.

Thuần tính toán lý thuyết từ phân bố support đã công bố (Train=6, Val=2, Test=7);
không đọc dữ liệu Test hay bất kỳ dự đoán nào trên Test.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from eval_protocol import save_protocol_config

HERE = Path(__file__).resolve().parent
OUT = HERE / "ket_qua_giao_thuc_va_lop_Q"
OUT.mkdir(parents=True, exist_ok=True)


def f1_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def analyze_split(support_q: int, fp_values: tuple[int, ...] = (0, 1, 2, 5)) -> list[dict]:
    rows = []
    for fp in fp_values:
        prev_f1 = None
        for tp in range(support_q, -1, -1):
            fn = support_q - tp
            prec, rec, f1 = f1_from_counts(tp, fp, fn)
            delta_f1_q_pp = (prev_f1 - f1) * 100.0 if prev_f1 is not None else 0.0
            delta_macro_f1_pp = delta_f1_q_pp / 5.0
            rows.append({
                "support_Q": support_q,
                "FP_Q": fp,
                "TP_Q": tp,
                "FN_Q": fn,
                "precision_Q_pct": round(prec * 100.0, 4),
                "recall_Q_pct": round(rec * 100.0, 4),
                "f1_Q_pct": round(f1 * 100.0, 4),
                "drop_f1_Q_per_1_missed_pp": round(delta_f1_q_pp, 4),
                "drop_macro_f1_5class_per_1_missed_pp": round(delta_macro_f1_pp, 4),
            })
            prev_f1 = f1
    return rows


def main() -> None:
    protocol = save_protocol_config(HERE / "giao_thuc_danh_gia.json")

    test_rows = analyze_split(support_q=7, fp_values=(0, 1, 2, 5))
    val_rows = analyze_split(support_q=2, fp_values=(0, 1, 2))

    for name, rows in (("sensitivity_test_7Q.csv", test_rows), ("sensitivity_val_2Q.csv", val_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Trích xuất các con số trọng tâm cho câu hỏi của thầy (trường hợp FP_Q = 0)
    test_fp0 = [r for r in test_rows if r["FP_Q"] == 0 and r["TP_Q"] < 7]
    val_fp0 = [r for r in val_rows if r["FP_Q"] == 0 and r["TP_Q"] < 2]

    summary = {
        "support_by_split": {"train": 6, "val": 2, "test": 7},
        "test_7Q_single_miss_impact_fp0": {
            "recall_drop_per_1_missed_beat_pp": round(100.0 / 7.0, 4),
            "min_macro_f1_drop_pp": min(r["drop_macro_f1_5class_per_1_missed_pp"] for r in test_fp0),
            "max_macro_f1_drop_pp": max(r["drop_macro_f1_5class_per_1_missed_pp"] for r in test_fp0),
            "examples": [
                {
                    "transition": f"TP {r['TP_Q']+1}->TP {r['TP_Q']} (FP=0)",
                    "f1_Q_after_pct": r["f1_Q_pct"],
                    "drop_f1_Q_pp": r["drop_f1_Q_per_1_missed_pp"],
                    "drop_macro_f1_pp": r["drop_macro_f1_5class_per_1_missed_pp"],
                }
                for r in test_fp0
            ],
            "comparison_with_2pp_threshold": (
                "Đoán sai chỉ 1/7 nhịp Q (khi FP=0) làm F1(Q) giảm từ 7.69 đến 25.00 điểm phần trăm, "
                "kéo Macro-F1 5 lớp giảm từ 1.54 đến 5.00 điểm phần trăm. Mức dao động của một mẫu đơn lẻ "
                "đã xấp xỉ hoặc vượt ngưỡng cho phép 2.00 điểm phần trăm giữa mô hình D và B."
            ),
        },
        "val_2Q_single_miss_impact_fp0": {
            "recall_drop_per_1_missed_beat_pp": 50.0,
            "transitions": [
                {
                    "transition": f"TP {r['TP_Q']+1}->TP {r['TP_Q']} (FP=0)",
                    "f1_Q_after_pct": r["f1_Q_pct"],
                    "drop_f1_Q_pp": r["drop_f1_Q_per_1_missed_pp"],
                    "drop_macro_f1_pp": r["drop_macro_f1_5class_per_1_missed_pp"],
                }
                for r in val_fp0
            ],
            "val_selection_policy": protocol["validation_model_selection"],
        },
        "test_data_accessed": False,
    }
    (OUT / "summary_lop_Q.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
