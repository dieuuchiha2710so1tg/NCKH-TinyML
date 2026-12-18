"""Xuất bộ Golden Vectors (đầu vào thô, sau lọc nhân quả float32, sau chuẩn hóa float32) cho ESP32-S3.

Chỉ sử dụng các bản ghi Train/Val (0 bản ghi Test).
Đồng thời đối chiếu trực tiếp vòng lặp Direct Form II Transposed viết tường minh bằng float32
(giống hệt mã C trên ESP32-S3) với scipy.signal.sosfilt(float32) để chốt ngưỡng sai số chấp nhận được.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEEK3 = ROOT / "Tuần 3-4" / "ket_qua_ecg"
DATASET_V2 = HERE / "dataset_v2"
OUT = HERE / "golden_vectors"
OUT.mkdir(parents=True, exist_ok=True)


def sos_df2t_c_equivalent_fp32(x: np.ndarray, sos32: np.ndarray) -> np.ndarray:
    """Triển khai tường minh Direct Form II Transposed bằng float32, tương đương 1-1 với code C trên ESP32-S3."""
    x32 = np.asarray(x, dtype=np.float32)
    y = np.empty_like(x32, dtype=np.float32)
    z = np.zeros((len(sos32), 2), dtype=np.float32)

    b0 = [np.float32(s[0]) for s in sos32]
    b1 = [np.float32(s[1]) for s in sos32]
    b2 = [np.float32(s[2]) for s in sos32]
    a1 = [np.float32(s[4]) for s in sos32]
    a2 = [np.float32(s[5]) for s in sos32]

    for i in range(len(x32)):
        val = x32[i]
        for s in range(len(sos32)):
            out_s = np.float32(b0[s] * val + z[s, 0])
            z[s, 0] = np.float32(b1[s] * val - a1[s] * out_s + z[s, 1])
            z[s, 1] = np.float32(b2[s] * val - a2[s] * out_s)
            val = out_s
        y[i] = val
    return y


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((DATASET_V2 / "manifest.json").read_text(encoding="utf-8"))
    norm = json.loads((DATASET_V2 / "normalization.json").read_text(encoding="utf-8"))
    sos32 = np.asarray(manifest["filter"]["sos_float32"], dtype=np.float32)
    mean32 = np.float32(norm["train_mean_f32"])
    std32 = np.float32(norm["train_std_f32"])

    # 3 đoạn mẫu hoàn toàn từ Train/Val (KHÔNG dùng Test):
    # - rec101_start: đầu bản ghi Val (kiểm tra khởi tạo zi=0 và tắt quá độ 0..4s)
    # - rec118_start: đầu bản ghi Val khó (RBBB/nhiễu)
    # - rec106_seg: đoạn giữa bản ghi Train có nhịp V/N, reset zi=0 tại đầu đoạn để dễ nạp trực tiếp trên ESP32-S3
    segments_spec = [
        {"name": "rec101_start_4s", "record": "101", "split": "val", "start": 0, "length": 1440,
         "purpose": "Kiểm tra khởi tạo zi=0 và đáp ứng quá độ qua mốc 720 mẫu (2s) trên bản ghi Val 101"},
        {"name": "rec118_start_4s", "record": "118", "split": "val", "start": 0, "length": 1440,
         "purpose": "Kiểm tra lọc nhân quả trên bản ghi Val 118 (RBBB/biên độ lớn)"},
        {"name": "rec106_mid_4s", "record": "106", "split": "train", "start": 18000, "length": 1440,
         "purpose": "Kiểm tra đoạn tín hiệu Train 106 có biến thiên nhịp N/V (chạy độc lập từ zi=0)"},
    ]

    npz_payload = {}
    summary_segments = []
    c_header_lines = [
        "// Golden vectors (float32) cho kiem thu tung mau PC <-> ESP32-S3",
        "// Chi trich tu ban ghi Train/Val (khong dung Test). Chay voi zi = 0 tu dau moi doan.",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "// Nguong sai so chap nhan duoc chot truoc khi do tren ESP32-S3:",
        "#define GOLDEN_MAX_ABS_ERR_FILTER_MV    1.0e-4f",
        "#define GOLDEN_MAX_ABS_ERR_NORM         3.0e-4f",
        "#define GOLDEN_SEGMENT_LEN              1440",
        "",
    ]

    max_df2t_vs_scipy = 0.0
    for seg in segments_spec:
        with np.load(WEEK3 / seg["record"] / "cleaned.npz") as d:
            raw = d["raw"][seg["start"] : seg["start"] + seg["length"]].astype(np.float32)

        # Bản chuẩn: scipy sosfilt float32 theo khối 360 mẫu với zi = 0
        state = np.zeros((len(sos32), 2), dtype=np.float32)
        ref_filt = np.empty_like(raw, dtype=np.float32)
        for st in range(0, len(raw), 360):
            y_blk, state = sosfilt(sos32, raw[st : st + 360], zi=state)
            ref_filt[st : st + 360] = y_blk.astype(np.float32)

        # Kiểm chứng với vòng lặp C-equivalent DF-II-T float32
        c_filt = sos_df2t_c_equivalent_fp32(raw, sos32)
        diff_c = float(np.max(np.abs(ref_filt - c_filt)))
        max_df2t_vs_scipy = max(max_df2t_vs_scipy, diff_c)

        ref_norm = ((ref_filt - mean32) / std32).astype(np.float32)

        # Lưu CSV
        csv_path = OUT / f"golden_{seg['name']}.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["sample_idx", "raw_f32_mv", "filtered_f32_mv", "normalized_f32"])
            for i in range(len(raw)):
                w.writerow([i, f"{float(raw[i]):.9e}", f"{float(ref_filt[i]):.9e}", f"{float(ref_norm[i]):.9e}"])

        npz_payload[f"{seg['name']}_raw"] = raw
        npz_payload[f"{seg['name']}_filtered"] = ref_filt
        npz_payload[f"{seg['name']}_normalized"] = ref_norm

        # Xuất 1 đoạn ngắn 360 mẫu (1 giây) cho rec118/rec106 và đủ 1440 mẫu cho rec101 vào header C để tránh tràn flash khi test
        c_len = 1440 if seg["name"] == "rec101_start_4s" else 360
        c_name = seg["name"].upper()
        c_header_lines.append(f"// {seg['purpose']} (xuat {c_len} mau dau trong header C; day du 1440 mau o CSV/NPZ)")
        c_header_lines.append(f"#define {c_name}_C_LEN {c_len}")
        for arr_label, arr_data in (("RAW", raw[:c_len]), ("FILT", ref_filt[:c_len]), ("NORM", ref_norm[:c_len])):
            c_header_lines.append(f"static const float GOLDEN_{c_name}_{arr_label}[{c_len}] = {{")
            for k in range(0, c_len, 8):
                chunk = ", ".join(f"{float(v):.9e}f" for v in arr_data[k : k + 8])
                c_header_lines.append(f"    {chunk},")
            c_header_lines.append("};")
        c_header_lines.append("")

        summary_segments.append({
            **seg,
            "c_header_samples": c_len,
            "df2t_c_loop_vs_scipy_max_abs_err_mv": diff_c,
            "filtered_min_mv": round(float(np.min(ref_filt)), 6),
            "filtered_max_mv": round(float(np.max(ref_filt)), 6),
            "norm_after_warmup_std": round(float(np.std(ref_norm[720:])), 6),
        })

    np.savez_compressed(OUT / "golden_vectors.npz", **npz_payload)
    (OUT / "ecg_golden_vectors.h").write_text("\n".join(c_header_lines), encoding="utf-8")

    spec = {
        "purpose": "Đối chiếu từng mẫu giữa bản chuẩn float32 trên PC và firmware ESP32-S3",
        "test_records_used": 0,
        "acceptance_thresholds": {
            "filter_max_abs_error_mv": 1e-4,
            "filter_rmse_mv": 2e-5,
            "normalized_max_abs_error": 3e-4,
            "rationale": (
                f"Sai khác đo được giữa vòng lặp Direct Form II Transposed float32 tường minh và "
                f"scipy.signal.sosfilt(float32) trên PC tối đa là {max_df2t_vs_scipy:.3e} mV. "
                "Đặt ngưỡng 1e-4 mV (≈ 0.01% biên độ QRS 1 mV) đủ chặt để bắt lỗi sai hệ số/thứ tự trạng thái "
                "và đủ dung sai cho khác biệt làm tròn FMA trên ESP32-S3 Xtensa LX7."
            ),
        },
        "max_df2t_vs_scipy_err_mv": max_df2t_vs_scipy,
        "segments": summary_segments,
    }
    (OUT / "golden_vectors_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    hashes = {
        p.name: sha256_file(p)
        for p in sorted(OUT.iterdir())
        if p.is_file() and p.name != "sha256.json"
    }
    (OUT / "sha256.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(spec, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
