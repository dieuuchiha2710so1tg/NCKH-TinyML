"""Đóng gói Dataset v2 (lọc nhân quả float32, căn đỉnh R đồng bộ PC <-> ESP32-S3).

Thực hiện đúng checklist của TS. Nguyễn Việt Hưng:
- Dùng bản float32 trên máy tính làm bản chuẩn (reference) cho firmware ESP32-S3.
- Lọc toàn bộ bản ghi theo kiểu nhân quả (SOS bậc 2, 0.5-45 Hz, zi=0, giữ trạng thái qua khối) rồi mới cắt nhịp.
- Bỏ đoạn quá độ đầu 720 mẫu (2.0 giây, khớp warm-up của detector v2): chỉ giữ nhịp có r_aligned - 90 >= 720.
- Căn vị trí R theo đỉnh cục bộ |x_causal| trong [-10, +20] quanh R_ref (khớp 99.86% chính xác 0 mẫu với detector v2).
- Giữ nguyên danh sách chia bệnh nhân từ Tuần 6; tính lại mean/std duy nhất trên Train và xuất header C cho firmware.
- Lưu SHA-256, giữ nguyên Dataset v1 để đối chiếu.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import wfdb
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEEK3 = ROOT / "Tuần 3-4" / "ket_qua_ecg"
WEEK6 = ROOT / "Tuần 5-6-7" / "ket_qua_tuan_6"
DATA = ROOT / "mitdb" / "mit-bih-arrhythmia-database-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
DATASET_V2 = HERE / "dataset_v2"
FIG = DATASET_V2 / "figures"
DATASET_V2.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FS = 360.0
WARMUP_SAMPLES = 720  # 2.0 giây — khớp warm-up detector v2; sai lệch quá độ < 0.01 mV
WINDOW_HALF = 90
WINDOW_LEN = 180
REFINE_LEFT = 10
REFINE_RIGHT = 20

CLASSES = ["N", "S", "V", "F", "Q"]
AAMI = {
    "N": set("N L R e j".split()),
    "S": set("A a J S".split()),
    "V": set("V E".split()),
    "F": {"F"},
    "Q": set("/ f Q".split()),
}
SYMBOL_TO_CLASS = {sym: cls for cls, syms in AAMI.items() for sym in syms}


def causal_filter_fp32(raw: np.ndarray, sos32: np.ndarray, block_size: int = 360) -> np.ndarray:
    """Lọc nhân quả float32 từng khối giữ trạng thái, khởi tạo zi = 0."""
    x32 = np.asarray(raw, dtype=np.float32)
    state = np.zeros((len(sos32), 2), dtype=np.float32)
    out = np.empty_like(x32, dtype=np.float32)
    for start in range(0, len(x32), block_size):
        y_blk, state = sosfilt(sos32, x32[start : start + block_size], zi=state)
        out[start : start + block_size] = y_blk.astype(np.float32)
    return out


def extract_record_beats_v2(record: str, sos32: np.ndarray) -> dict:
    with np.load(WEEK3 / record / "cleaned.npz") as d:
        assert float(d["fs"]) == FS
        raw = d["raw"].astype(np.float32)
    filtered = causal_filter_fp32(raw, sos32, block_size=360)
    assert np.isfinite(filtered).all()

    ann = wfdb.rdann(str(DATA / record), "atr")
    xs, ys, recs, r_refs, r_aligneds = [], [], [], [], []
    excluded_warmup = 0
    excluded_end = 0

    for peak, sym in zip(ann.sample, ann.symbol):
        cls = SYMBOL_TO_CLASS.get(sym)
        if cls is None:
            continue
        p = int(peak)
        lo = max(0, p - REFINE_LEFT)
        hi = min(len(filtered), p + REFINE_RIGHT + 1)
        p_aligned = lo + int(np.argmax(np.abs(filtered[lo:hi])))

        start = p_aligned - WINDOW_HALF
        stop = p_aligned + WINDOW_HALF
        if start < WARMUP_SAMPLES:
            excluded_warmup += 1
            continue
        if stop > len(filtered):
            excluded_end += 1
            continue

        xs.append(filtered[start:stop])
        ys.append(cls)
        recs.append(record)
        r_refs.append(p)
        r_aligneds.append(p_aligned)

    return {
        "x": np.asarray(xs, dtype=np.float32).reshape(-1, WINDOW_LEN),
        "y": np.asarray(ys, dtype="U1"),
        "record": np.asarray(recs, dtype="U3"),
        "r_ref": np.asarray(r_refs, dtype=np.int32),
        "r_aligned": np.asarray(r_aligneds, dtype=np.int32),
        "excluded_warmup": excluded_warmup,
        "excluded_end": excluded_end,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sos64 = butter(2, [0.5, 45.0], fs=FS, btype="bandpass", output="sos")
    sos32 = sos64.astype(np.float32)

    with (WEEK6 / "split_train_val_test.csv").open(encoding="utf-8-sig") as f:
        split_rows = list(csv.DictReader(f))
    assert len(split_rows) == 44

    splits = {"train": [], "val": [], "test": []}
    for r in split_rows:
        splits[r["split"]].append(r["record"])
    for k in splits:
        splits[k].sort()

    raw_data = {}
    exclusion_log = {}
    for split, rec_list in splits.items():
        parts = [extract_record_beats_v2(rec, sos32) for rec in rec_list]
        raw_data[split] = {
            key: np.concatenate([p[key] for p in parts])
            for key in ("x", "y", "record", "r_ref", "r_aligned")
        }
        exclusion_log[split] = {
            "excluded_warmup_lt_720": int(sum(p["excluded_warmup"] for p in parts)),
            "excluded_end_boundary": int(sum(p["excluded_end"] for p in parts)),
        }

    # Chuẩn hóa global z-score: fit DUY NHẤT trên Train (tính chính xác bằng float64 rồi lưu float32)
    train_x = raw_data["train"]["x"]
    train_mean = float(np.mean(train_x, dtype=np.float64))
    train_std = float(np.std(train_x, dtype=np.float64))
    assert np.isfinite(train_mean) and np.isfinite(train_std) and train_std > 0.0

    mean32 = np.float32(train_mean)
    std32 = np.float32(train_std)
    for split, item in raw_data.items():
        item["x_norm"] = ((item["x"] - mean32) / std32).astype(np.float32)

    # Kiểm tra chất lượng nghiêm ngặt
    split_spec = json.loads((WEEK6 / "split_validation_checks.json").read_text(encoding="utf-8"))
    allowed = set(CLASSES)
    checks = []
    for split, item in raw_data.items():
        xn, y, recs, r_al = item["x_norm"], item["y"], item["record"], item["r_aligned"]
        checks.append({"check": f"{split}: đúng 180 mẫu/nhịp", "passed": bool(xn.ndim == 2 and xn.shape[1] == 180), "detail": str(xn.shape)})
        checks.append({"check": f"{split}: kiểu float32", "passed": bool(xn.dtype == np.float32), "detail": str(xn.dtype)})
        checks.append({"check": f"{split}: không NaN/Inf", "passed": bool(np.isfinite(xn).all()), "detail": f"finite={np.isfinite(xn).sum()}/{xn.size}"})
        checks.append({"check": f"{split}: nhãn hợp lệ 5 lớp AAMI", "passed": bool(set(y.tolist()).issubset(allowed)), "detail": str(sorted(set(y.tolist())))})
        checks.append({"check": f"{split}: record đúng split", "passed": bool(set(recs.tolist()) == set(split_spec[f"{split}_records"])), "detail": f"{len(set(recs.tolist()))} records"})
        checks.append({"check": f"{split}: sau warm-up 720 mẫu", "passed": bool(np.all(r_al - WINDOW_HALF >= WARMUP_SAMPLES)), "detail": f"min_start={int(np.min(r_al - WINDOW_HALF))}"})

    p_train = set(split_spec["train_patients"])
    p_val = set(split_spec["val_patients"])
    p_test = set(split_spec["test_patients"])
    checks.append({
        "check": "Không giao nhau bệnh nhân giữa Train/Val/Test",
        "passed": bool(p_train.isdisjoint(p_val) and p_train.isdisjoint(p_test) and p_val.isdisjoint(p_test)),
        "detail": f"patients: {len(p_train)}/{len(p_val)}/{len(p_test)}",
    })
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]

    # Lưu các tập NPZ
    for split, item in raw_data.items():
        np.savez_compressed(
            DATASET_V2 / f"{split}.npz",
            x=item["x_norm"],
            y=item["y"],
            record=item["record"],
            r_ref=item["r_ref"],
            r_aligned=item["r_aligned"],
            classes=np.asarray(CLASSES, dtype="U1"),
        )

    # Phân bố lớp & thống kê chuẩn hóa
    class_rows = []
    norm_rows = []
    for split, item in raw_data.items():
        counts = Counter(item["y"].tolist())
        for c in CLASSES:
            class_rows.append({"split": split, "AAMI_class": c, "beats": int(counts[c])})
        norm_rows.append({
            "split": split,
            "beats": int(len(item["y"])),
            "mean_before": round(float(np.mean(item["x"], dtype=np.float64)), 6),
            "std_before": round(float(np.std(item["x"], dtype=np.float64)), 6),
            "mean_after": round(float(np.mean(item["x_norm"], dtype=np.float64)), 6),
            "std_after": round(float(np.std(item["x_norm"], dtype=np.float64)), 6),
        })

    with (DATASET_V2 / "class_distribution.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        w.writeheader()
        w.writerows(class_rows)

    with (DATASET_V2 / "quality_check_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0].keys()))
        w.writeheader()
        w.writerows(checks)

    normalization = {
        "method": "global_zscore_fit_on_train_only",
        "dtype": "float32",
        "train_mean_f64": train_mean,
        "train_std_f64": train_std,
        "train_mean_f32": float(mean32),
        "train_std_f32": float(std32),
        "formula": "x_normalized = (x_f32 - train_mean_f32) / train_std_f32",
        "split_stats": norm_rows,
    }
    (DATASET_V2 / "normalization.json").write_text(json.dumps(normalization, ensure_ascii=False, indent=2), encoding="utf-8")

    # Header C cho firmware ESP32-S3 (hệ số lọc + hằng số chuẩn hóa + quy tắc cửa sổ)
    header_lines = [
        "// Dataset v2 — Cau hinh tien xu ly nhan qua float32 dong bo PC <-> ESP32-S3",
        "// Chuan hoa fit duy nhat tren 19 ban ghi Train (Dataset v2).",
        "#pragma once",
        "",
        "#define ECG_FS_HZ               360.0f",
        f"#define ECG_WARMUP_SAMPLES      {WARMUP_SAMPLES}    // 2.0 giay bo qua do loc & khoi dong detector",
        f"#define ECG_WINDOW_SAMPLES      {WINDOW_LEN}",
        f"#define ECG_R_PEAK_INDEX        {WINDOW_HALF}",
        "#define ECG_SOS_NUM_SECTIONS    2",
        "",
        "// Bo loc thong dai Butterworth 0.5-45 Hz, bac 2 (2 tang SOS, Direct Form II Transposed, zi=0)",
        "// Thu tu he so moi tang: {b0, b1, b2, a0, a1, a2} voi a0 = 1.0f",
        "static const float ECG_SOS_COEFFS[2][6] = {",
    ]
    for sec in sos32:
        header_lines.append("    {" + ", ".join(f"{float(v):.9e}f" for v in sec) + "},")
    header_lines.extend([
        "};",
        "",
        f"static const float ECG_NORM_MEAN = {float(mean32):.9e}f;",
        f"static const float ECG_NORM_STD  = {float(std32):.9e}f;",
        f"static const float ECG_NORM_INV_STD = {float(np.float32(1.0) / std32):.9e}f;",
        "",
    ])
    (DATASET_V2 / "ecg_preprocessing_v2.h").write_text("\n".join(header_lines), encoding="utf-8")

    manifest = {
        "dataset_name": "ECG_AAMI_Dataset_v2_causal_fp32_reference_aligned",
        "version": "v2",
        "supersedes_for_official_training": "Tuần 5-6-7/dataset_v1 (v1 kept intact for comparison)",
        "classes": CLASSES,
        "beat_samples": WINDOW_LEN,
        "r_peak_index": WINDOW_HALF,
        "filter": {
            "type": "Butterworth causal bandpass SOS (direct form II transposed)",
            "band_hz": [0.5, 45.0],
            "prototype_order": 2,
            "num_sections": 2,
            "fs_hz": FS,
            "dtype": "float32",
            "initial_state": "zeros_per_record",
            "state_across_blocks": "preserve",
            "block_size_reference": 360,
            "warmup_discard_samples": WARMUP_SAMPLES,
            "sos_float32": [[float(v) for v in sec] for sec in sos32],
        },
        "r_peak_alignment": {
            "method": "local_abs_peak_on_causal_filtered_signal",
            "search_window_around_ref": [-REFINE_LEFT, REFINE_RIGHT],
            "rationale": (
                "Khớp 99.86% chính xác 0 mẫu (99.93% trong ±2 mẫu) với vị trí cắt cửa sổ "
                "của detector nhân quả v2 trên ESP32-S3 (đều tìm argmax |x_causal|), đo trên Train/Val."
            ),
        },
        "split_file": str((WEEK6 / "split_train_val_test.csv").relative_to(ROOT)),
        "normalization_file": "normalization.json",
        "c_header_file": "ecg_preprocessing_v2.h",
        "split_sizes": {s: int(len(raw_data[s]["y"])) for s in ("train", "val", "test")},
        "exclusions": exclusion_log,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "wfdb": wfdb.__version__,
        },
    }
    (DATASET_V2 / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Vẽ hình kiểm tra dạng sóng mẫu 5 lớp trên Train (không vẽ Test)
    rng = np.random.default_rng(20261218)
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(11, 9.5), sharex=True)
    for ax, cls in zip(axes, CLASSES):
        idxs = np.flatnonzero(raw_data["train"]["y"] == cls)
        idx = int(rng.choice(idxs))
        ax.plot(np.arange(WINDOW_LEN), raw_data["train"]["x_norm"][idx], lw=1.1, color="tab:blue")
        ax.axvline(WINDOW_HALF, color="crimson", ls="--", lw=1, label="Tâm cửa sổ (90)")
        ax.set_title(
            f"Dataset v2 (Train) — Lớp {cls} | record {raw_data['train']['record'][idx]} "
            f"| R_ref={raw_data['train']['r_ref'][idx]}, R_aligned={raw_data['train']['r_aligned'][idx]}"
        )
        ax.set_ylabel("z-score")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Chỉ số mẫu (0..179)")
    fig.tight_layout()
    fig.savefig(FIG / "waveform_mau_dataset_v2_train.png", dpi=150)
    plt.close(fig)

    readme = """# Dataset v2 (Causal float32 — Bản chuẩn đồng bộ PC ↔ ESP32-S3)

- **Tiền xử lý**: Lọc nhân quả thông dải Butterworth 0,5–45 Hz (2 tầng SOS, `float32`, `zi = 0`, giữ trạng thái giữa các khối 360 mẫu) trên toàn bộ bản ghi trước khi cắt nhịp.
- **Loại quá độ đầu**: Bỏ mọi nhịp có cửa sổ chồng vào 720 mẫu (2,0 giây) đầu bản ghi (`r_aligned - 90 >= 720`), đồng bộ với thời gian khởi động 720 mẫu của detector nhân quả v2.
- **Căn vị trí R**: Tìm đỉnh cục bộ `argmax(|x_causal|)` trong `[-10, +20]` quanh annotation R chuẩn để khớp đồng nhất với quy tắc cắt cửa sổ trên ESP32-S3.
- **Chuẩn hóa**: Global z-score fit duy nhất trên 19 bản ghi Train (`normalization.json` và `ecg_preprocessing_v2.h`).
- **Tệp dữ liệu**: `train.npz`, `val.npz`, `test.npz` chứa `x` (float32, N×180), `y` (N/S/V/F/Q), `record`, `r_ref`, `r_aligned`, `classes`.
- **Đối chiếu**: Dataset v1 tại `Tuần 5-6-7/dataset_v1/` được giữ nguyên không sửa đổi.
"""
    (DATASET_V2 / "README.md").write_text(readme, encoding="utf-8")

    # Tính SHA-256 cho toàn bộ hiện vật Dataset v2
    hashes = {}
    for p in sorted(DATASET_V2.rglob("*")):
        if p.is_file() and p.name != "sha256.json":
            hashes[str(p.relative_to(DATASET_V2)).replace("\\", "/")] = sha256_file(p)
    (DATASET_V2 / "sha256.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": "OK",
        "split_sizes": manifest["split_sizes"],
        "exclusions": exclusion_log,
        "train_mean_f32": float(mean32),
        "train_std_f32": float(std32),
        "class_distribution": {
            s: {c: int(Counter(raw_data[s]["y"].tolist())[c]) for c in CLASSES}
            for s in ("train", "val", "test")
        },
        "files_hashed": len(hashes),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
