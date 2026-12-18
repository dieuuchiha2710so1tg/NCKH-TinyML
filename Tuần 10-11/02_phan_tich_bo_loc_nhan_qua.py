"""Phân tích bộ lọc nhân quả float32 trên 23 bản ghi Train/Val (KHÔNG đọc Test).

Trả lời trực tiếp các câu hỏi và checklist của TS. Nguyễn Việt Hưng trước khi đóng gói Dataset v2:
1. Độ trễ nhóm (group delay) ở dải phức bộ QRS (10-20 Hz) tính theo mẫu và ms.
2. Trạng thái đầu bộ lọc (zi=0 vs zi=sosfilt_zi*x[0]) và thời gian tắt quá độ (transient).
3. Quy tắc căn vị trí R: giữ R_ref vs dịch cố định theo độ trễ nhóm vs tìm đỉnh |x| quanh R_ref;
   đối chiếu trực tiếp với vị trí đỉnh R do detector nhân quả v2 phát hiện (để PC và ESP32-S3 khớp nhau).
4. Kiểm tra lệch hình dạng cửa sổ 90 mẫu trước/sau R so với Dataset v1 (lọc hai chiều).
"""

from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import butter, group_delay, sosfilt, sosfilt_zi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEEK3 = ROOT / "Tuần 3-4" / "ket_qua_ecg"
WEEK6 = ROOT / "Tuần 5-6-7" / "ket_qua_tuan_6"
DATA = ROOT / "mitdb" / "mit-bih-arrhythmia-database-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
OUT = HERE / "ket_qua_phan_tich_loc_nhan_qua"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FS = 360.0
AAMI = {
    "N": set("N L R e j".split()),
    "S": set("A a J S".split()),
    "V": set("V E".split()),
    "F": {"F"},
    "Q": set("/ f Q".split()),
}
SYMBOL_TO_CLASS = {sym: cls for cls, syms in AAMI.items() for sym in syms}


def sos_group_delay(sos: np.ndarray, freqs_hz: np.ndarray, fs: float) -> np.ndarray:
    """Tính tổng độ trễ nhóm của chuỗi các tầng SOS (chính xác hơn chuyển về đa thức bậc cao)."""
    total_gd = np.zeros_like(freqs_hz, dtype=np.float64)
    for sec in sos:
        b, a = sec[:3], sec[3:]
        _, gd = group_delay((b, a), w=freqs_hz, fs=fs)
        total_gd += gd
    return total_gd


def filter_causal_fp32(raw: np.ndarray, sos_fp32: np.ndarray, init_mode: str) -> np.ndarray:
    x32 = np.asarray(raw, dtype=np.float32)
    if init_mode == "zeros":
        zi = np.zeros((len(sos_fp32), 2), dtype=np.float32)
    elif init_mode == "steady_first_sample":
        zi = (sosfilt_zi(sos_fp32.astype(np.float64)) * float(x32[0])).astype(np.float32)
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")
    out = np.empty_like(x32, dtype=np.float32)
    state = zi.copy()
    for start in range(0, len(x32), 360):
        y_blk, state = sosfilt(sos_fp32, x32[start:start + 360], zi=state)
        out[start:start + 360] = y_blk.astype(np.float32)
    return out


def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a0 * b0, axis=1)
    den = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)


def main() -> None:
    sos64 = butter(2, [0.5, 45.0], fs=FS, btype="bandpass", output="sos")
    sos32 = sos64.astype(np.float32)

    # 1. Độ trễ nhóm lý thuyết
    freqs_dense = np.linspace(0.5, 45.0, 446)
    gd_dense = sos_group_delay(sos64, freqs_dense, FS)
    qrs_mask = (freqs_dense >= 10.0) & (freqs_dense <= 20.0)
    gd_qrs = gd_dense[qrs_mask]

    key_freqs = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0, 45.0])
    gd_keys = sos_group_delay(sos64, key_freqs, FS)
    gd_table = [
        {"freq_hz": float(f), "group_delay_samples": round(float(g), 4), "group_delay_ms": round(float(g * 1000.0 / FS), 3)}
        for f, g in zip(key_freqs, gd_keys)
    ]

    # Đọc danh sách 23 bản ghi Train + Val (TUYỆT ĐỐI KHÔNG ĐỌC TEST)
    with (WEEK6 / "split_train_val_test.csv").open(encoding="utf-8-sig") as f:
        split_rows = [r for r in csv.DictReader(f) if r["split"] in ("train", "val")]
    assert len(split_rows) == 23

    # Nạp detector nhân quả v2 từ Tuần 8-9 để kiểm tra vị trí R do detector phát hiện
    det_mod = runpy.run_path(str(ROOT / "Tuần 8-9" / "06_cai_tien_detector.py"))
    detect_fn = det_mod["detect"]

    # 2. Phân tích trạng thái đầu & quá độ trên 23 bản ghi
    checkpoints_sec = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    transient_rows = []
    beats_lost_by_warmup = {sec: {"total": 0, "N": 0, "S": 0, "V": 0, "F": 0, "Q": 0} for sec in checkpoints_sec}

    # 3. Thu thập thống kê căn đỉnh R và so sánh hình dạng sóng với v1
    lag_causal_vs_ref = []
    lag_offline_vs_ref = []
    lag_causal_vs_offline = []
    lag_detv2_vs_ref = []
    lag_detv2_vs_causal_peak = []

    # So sánh 3 chiến lược cắt cửa sổ 180 mẫu sau warm-up 2s (720 mẫu)
    fixed_shift = int(round(float(np.mean(gd_qrs))))  # ~ 4 mẫu ở 10-20 Hz
    strategy_stats = {
        "A_ref_unshifted": {"corrs": [], "rmses": [], "peak_idx": [], "det_diff": []},
        f"B_fixed_shift_plus{fixed_shift}": {"corrs": [], "rmses": [], "peak_idx": [], "det_diff": []},
        "C_causal_local_peak": {"corrs": [], "rmses": [], "peak_idx": [], "det_diff": []},
    }
    example_waveforms = {}

    for row in split_rows:
        rec = row["record"]
        with np.load(WEEK3 / rec / "cleaned.npz") as d:
            raw = d["raw"].astype(np.float32)
            offline = d["filtered"].astype(np.float32)

        y_zeros = filter_causal_fp32(raw, sos32, "zeros")
        y_steady = filter_causal_fp32(raw, sos32, "steady_first_sample")
        diff_tr = np.abs(y_zeros - y_steady)

        t_rec = {"record": rec, "split": row["split"], "raw_x0_mv": round(float(raw[0]), 5)}
        for sec in checkpoints_sec:
            n0 = int(round(sec * FS))
            t_rec[f"max_diff_after_{sec}s_mv"] = round(float(np.max(diff_tr[n0:])), 6)
        transient_rows.append(t_rec)

        ann = wfdb.rdann(str(DATA / rec), "atr")
        ref_peaks = []
        ref_labels = []
        for s, sym in zip(ann.sample, ann.symbol):
            cls = SYMBOL_TO_CLASS.get(sym)
            if cls is None:
                continue
            ref_peaks.append(int(s))
            ref_labels.append(cls)
            for sec in checkpoints_sec:
                if int(s) < int(round(sec * FS)) + 90:
                    beats_lost_by_warmup[sec]["total"] += 1
                    beats_lost_by_warmup[sec][cls] += 1

        # Detector nhân quả v2 (lookback=90) để xem đỉnh R thực tế trên luồng thời gian thực
        events = detect_fn(raw.astype(np.float64), 90)
        det_peaks = np.asarray([p for p, _ in events], dtype=int)

        # Khớp 1-1 ±18 mẫu giữa det_peaks và ref_peaks
        det_map = {}
        i = j = 0
        while i < len(det_peaks) and j < len(ref_peaks):
            delta = int(det_peaks[i] - ref_peaks[j])
            if abs(delta) <= 18:
                det_map[ref_peaks[j]] = int(det_peaks[i])
                i += 1
                j += 1
            elif det_peaks[i] < ref_peaks[j]:
                i += 1
            else:
                j += 1

        # So sánh dạng sóng & đỉnh trên nhịp đủ cửa sổ sau 2s warm-up (720 mẫu)
        v1_beats = []
        a_beats, b_beats, c_beats = [], [], []
        for pk, cls in zip(ref_peaks, ref_labels):
            if pk < 720 + 90 or pk + 90 + 25 >= len(raw):
                continue

            # Đỉnh cục bộ trong cửa sổ [-10, +20] quanh R_ref (bắt trễ lọc nhân quả)
            lo_c, hi_c = pk - 10, pk + 21
            pk_causal = lo_c + int(np.argmax(np.abs(y_zeros[lo_c:hi_c])))

            # Đỉnh cục bộ trên tín hiệu offline [-10, +10]
            lo_o, hi_o = pk - 10, pk + 11
            pk_offline = lo_o + int(np.argmax(np.abs(offline[lo_o:hi_o])))

            lag_causal_vs_ref.append(pk_causal - pk)
            lag_offline_vs_ref.append(pk_offline - pk)
            lag_causal_vs_offline.append(pk_causal - pk_offline)

            if pk in det_map:
                dp = det_map[pk]
                lag_detv2_vs_ref.append(dp - pk)
                lag_detv2_vs_causal_peak.append(dp - pk_causal)
                strategy_stats["A_ref_unshifted"]["det_diff"].append(dp - pk)
                strategy_stats[f"B_fixed_shift_plus{fixed_shift}"]["det_diff"].append(dp - (pk + fixed_shift))
                strategy_stats["C_causal_local_peak"]["det_diff"].append(dp - pk_causal)

            w_v1 = offline[pk - 90:pk + 90]
            w_a = y_zeros[pk - 90:pk + 90]
            w_b = y_zeros[pk + fixed_shift - 90:pk + fixed_shift + 90]
            w_c = y_zeros[pk_causal - 90:pk_causal + 90]

            v1_beats.append(w_v1)
            a_beats.append(w_a)
            b_beats.append(w_b)
            c_beats.append(w_c)

            strategy_stats["A_ref_unshifted"]["peak_idx"].append(int(np.argmax(np.abs(w_a[60:120])) + 60))
            strategy_stats[f"B_fixed_shift_plus{fixed_shift}"]["peak_idx"].append(int(np.argmax(np.abs(w_b[60:120])) + 60))
            strategy_stats["C_causal_local_peak"]["peak_idx"].append(int(np.argmax(np.abs(w_c[60:120])) + 60))

            if cls not in example_waveforms and row["split"] == "train":
                example_waveforms[cls] = {
                    "record": rec,
                    "r_ref": pk,
                    "r_causal": pk_causal,
                    "v1": w_v1.copy(),
                    "A": w_a.copy(),
                    "B": w_b.copy(),
                    "C": w_c.copy(),
                }

        v1_arr = np.asarray(v1_beats, dtype=np.float32)
        for key, arr_list in (
            ("A_ref_unshifted", a_beats),
            (f"B_fixed_shift_plus{fixed_shift}", b_beats),
            ("C_causal_local_peak", c_beats),
        ):
            arr = np.asarray(arr_list, dtype=np.float32)
            strategy_stats[key]["corrs"].extend(pearson_rows(v1_arr, arr).tolist())
            strategy_stats[key]["rmses"].extend(np.sqrt(np.mean((v1_arr - arr) ** 2, axis=1)).tolist())

    # Tổng hợp bảng quá độ
    with (OUT / "transient_by_record.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(transient_rows[0].keys()))
        w.writeheader()
        w.writerows(transient_rows)

    transient_summary = {}
    for sec in checkpoints_sec:
        col = f"max_diff_after_{sec}s_mv"
        vals = [r[col] for r in transient_rows]
        transient_summary[f"{sec}s_{int(round(sec * FS))}samples"] = {
            "max_across_23_records_mv": round(float(max(vals)), 6),
            "median_across_23_records_mv": round(float(np.median(vals)), 6),
            "beats_excluded_in_train_val": beats_lost_by_warmup[sec],
        }

    def summarize_vec(v: list[int | float]) -> dict:
        a = np.asarray(v, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(np.mean(a)), 4),
            "std": round(float(np.std(a)), 4),
            "median": round(float(np.median(a)), 4),
            "p05": round(float(np.percentile(a, 5)), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "p75": round(float(np.percentile(a, 75)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
        }

    strat_summary = {}
    for key, st in strategy_stats.items():
        pk_arr = np.asarray(st["peak_idx"])
        dd_arr = np.asarray(st["det_diff"])
        strat_summary[key] = {
            "pearson_vs_v1": summarize_vec(st["corrs"]),
            "rmse_vs_v1_mv": summarize_vec(st["rmses"]),
            "qrs_peak_index_in_180": summarize_vec(st["peak_idx"]),
            "pct_peak_within_87_93": round(float(np.mean((pk_arr >= 87) & (pk_arr <= 93)) * 100.0), 2),
            "detv2_minus_aligned_samples": summarize_vec(st["det_diff"]),
            "pct_detv2_within_pm2_samples": round(float(np.mean(np.abs(dd_arr) <= 2) * 100.0), 2),
            "pct_detv2_exact_0_samples": round(float(np.mean(dd_arr == 0) * 100.0), 2),
        }

    # Vẽ hình 1: Group delay + phân bố độ lệch đỉnh R
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(freqs_dense, gd_dense, lw=1.8, color="tab:blue")
    axes[0].axvspan(10, 20, color="tab:orange", alpha=0.2, label="Dải QRS (10–20 Hz)")
    axes[0].set_xlabel("Tần số (Hz)")
    axes[0].set_ylabel("Độ trễ nhóm (mẫu @ 360 Hz)")
    axes[0].set_title("Độ trễ nhóm bộ lọc nhân quả Butterworth 0,5–45 Hz (SOS bậc 2)")
    axes[0].set_ylim(0, min(40, float(np.percentile(gd_dense, 98))))
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    bins = np.arange(-8.5, 16.5, 1.0)
    axes[1].hist(lag_causal_vs_ref, bins=bins, alpha=0.6, label="Đỉnh |lọc nhân quả| − R chuẩn")
    axes[1].hist(lag_detv2_vs_ref, bins=bins, alpha=0.5, label="Đỉnh detector v2 − R chuẩn")
    axes[1].axvline(float(np.mean(gd_qrs)), color="crimson", ls="--", lw=1.5, label=f"Group delay TB 10–20 Hz ({np.mean(gd_qrs):.2f} mẫu)")
    axes[1].set_xlabel("Độ trễ (mẫu @ 360 Hz)")
    axes[1].set_ylabel("Số nhịp (Train + Val)")
    axes[1].set_title("Phân bố độ trễ đỉnh R thực tế trên tín hiệu lọc nhân quả")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "group_delay_va_do_lech_R.png", dpi=160)
    plt.close(fig)

    # Vẽ hình 2: So sánh dạng sóng v1 vs các chiến lược căn R của v2
    classes_plot = [c for c in ["N", "S", "V", "F", "Q"] if c in example_waveforms]
    fig, axes = plt.subplots(len(classes_plot), 1, figsize=(11, 2.3 * len(classes_plot)), sharex=True)
    if len(classes_plot) == 1:
        axes = [axes]
    t_idx = np.arange(180)
    for ax, cls in zip(axes, classes_plot):
        ex = example_waveforms[cls]
        ax.plot(t_idx, ex["v1"], label="Dataset v1 (sosfiltfilt 2 chiều)", lw=1.5, color="black")
        ax.plot(t_idx, ex["A"], label="Nhân quả — giữ R_ref (A)", lw=1.1, ls="--", color="tab:red", alpha=0.8)
        ax.plot(t_idx, ex["B"], label=f"Nhân quả — dịch +{fixed_shift} mẫu (B)", lw=1.2, color="tab:green", alpha=0.85)
        ax.plot(t_idx, ex["C"], label="Nhân quả — căn đỉnh |x| cục bộ (C)", lw=1.2, color="tab:blue", alpha=0.9)
        ax.axvline(90, color="gray", ls=":", lw=1)
        ax.set_title(f"Lớp {cls} — record {ex['record']} (R_ref={ex['r_ref']}, R_causal={ex['r_causal']}, lệch={ex['r_causal']-ex['r_ref']} mẫu)")
        ax.set_ylabel("mV")
        ax.grid(alpha=0.25)
        if cls == classes_plot[0]:
            ax.legend(loc="upper right", fontsize=8, ncol=2)
    axes[-1].set_xlabel("Chỉ số mẫu trong cửa sổ 180 mẫu (tâm = 90)")
    fig.tight_layout()
    fig.savefig(FIG / "so_sanh_dang_song_v1_vs_v2.png", dpi=160)
    plt.close(fig)

    summary = {
        "scope": "23_records_train_and_val_only_zero_test",
        "test_records_used": 0,
        "filter_spec": {
            "type": "Butterworth bandpass SOS, prototype order 2 (4th-order bandpass, 2 biquad sections)",
            "band_hz": [0.5, 45.0],
            "fs_hz": FS,
            "dtype": "float32",
        },
        "group_delay_10_20_hz": {
            "min_samples": round(float(np.min(gd_qrs)), 4),
            "mean_samples": round(float(np.mean(gd_qrs)), 4),
            "median_samples": round(float(np.median(gd_qrs)), 4),
            "max_samples": round(float(np.max(gd_qrs)), 4),
            "min_ms": round(float(np.min(gd_qrs) * 1000.0 / FS), 3),
            "mean_ms": round(float(np.mean(gd_qrs) * 1000.0 / FS), 3),
            "max_ms": round(float(np.max(gd_qrs) * 1000.0 / FS), 3),
            "rounded_shift_samples": fixed_shift,
        },
        "group_delay_table": gd_table,
        "transient_zeros_vs_steady_init": transient_summary,
        "empirical_r_lag_samples": {
            "causal_peak_minus_ref": summarize_vec(lag_causal_vs_ref),
            "offline_peak_minus_ref": summarize_vec(lag_offline_vs_ref),
            "causal_peak_minus_offline_peak": summarize_vec(lag_causal_vs_offline),
            "detector_v2_minus_ref": summarize_vec(lag_detv2_vs_ref),
            "detector_v2_minus_causal_peak": summarize_vec(lag_detv2_vs_causal_peak),
        },
        "alignment_strategy_comparison": strat_summary,
    }
    (OUT / "summary_loc_nhan_qua.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
