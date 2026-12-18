"""Chẩn đoán detector hiện tại trên 228; không chọn/thử ngưỡng mới trên Test."""
import csv
import json
import runpy
from collections import Counter
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, find_peaks, sosfiltfilt

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / '02_kiem_dinh_toan_tin_hieu.py'))
OUT = HERE / 'ket_qua_phan_tich_228'
OUT.mkdir(exist_ok=True)


def main():
    with np.load(api['WEEK3'] / '228' / 'cleaned.npz') as data:
        signal = data['filtered'].astype(np.float64)
        fs = float(data['fs'])
    qrs = sosfiltfilt(butter(2, [5, 15], fs=fs, btype='bandpass', output='sos'), signal)
    squared = (np.diff(qrs, prepend=qrs[0]) * fs) ** 2
    width = int(round(.150 * fs))
    integrated = np.convolve(squared, np.ones(width) / width, mode='same')
    candidates, _ = find_peaks(integrated, distance=int(.200 * fs), prominence=0)
    sl, nl = np.percentile(integrated[candidates], [90, 25])
    initial = {'signal_level': float(sl), 'noise_level': float(nl),
               'threshold': float(nl + .25 * (sl - nl))}
    rows = []
    refined = []
    for idx in candidates:
        threshold = nl + .25 * (sl - nl)
        level = integrated[idx]
        left, right = max(0, idx-int(.075*fs)), min(len(signal), idx+int(.075*fs)+1)
        peak = left + int(np.argmax(np.abs(signal[left:right])))
        accepted = bool(level >= threshold)
        rows.append({'candidate_sample': int(idx), 'refined_sample': peak,
                     'level': float(level), 'threshold_before': float(threshold), 'accepted': accepted})
        if accepted:
            if not refined or peak-refined[-1] >= int(.200*fs):
                refined.append(peak)
            elif abs(signal[peak]) > abs(signal[refined[-1]]):
                refined[-1] = peak
            sl = .125*level + .875*sl
        else:
            nl = .125*level + .875*nl
    expected = api['pan_tompkins'](signal, fs)
    assert np.array_equal(refined, expected), 'Trace không tái tạo đúng detector'
    ann = wfdb.rdann(str(api['DATA'] / '228'), 'atr')
    reference = np.array([p for p, s in zip(ann.sample, ann.symbol) if s in api['BEAT_SYMBOLS']])
    i = j = 0
    matched = set()
    while i < len(expected) and j < len(reference):
        delta = expected[i]-reference[j]
        if abs(delta) <= 18:
            matched.add(int(reference[j])); i += 1; j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    candidate_locations = np.array([r['refined_sample'] for r in rows])
    acceptance = np.array([r['accepted'] for r in rows])
    failures = []
    for p in reference:
        if int(p) in matched:
            continue
        near = np.flatnonzero(abs(candidate_locations-p) <= 18)
        reason = ('no_refined_candidate_within_50ms' if not len(near) else
                  'candidate_rejected_by_threshold' if not acceptance[near].any() else
                  'accepted_candidate_not_matched_after_refractory')
        failures.append({'reference_sample': int(p), 'time_seconds': float(p/fs), 'reason': reason})
    for filename, data in [('candidate_trace.csv', rows), ('missed_beats_by_reason.csv', failures)]:
        with (OUT / filename).open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    tp, fp, fn = api['match_counts'](expected, reference, 18)
    summary = {'record': '228', 'split': 'test', 'purpose': 'diagnosis_only_no_parameter_tuning',
               'TP': tp, 'FP': fp, 'FN': fn, 'recall': tp/len(reference),
               'initial_levels_from_entire_record': initial,
               'candidate_count': len(rows), 'accepted_before_refractory': int(acceptance.sum()),
               'missed_by_reason': dict(Counter(r['reason'] for r in failures)),
               'trace_matches_original_detector': True,
               'warning': 'Failure categories describe this implementation; they do not establish a medical cause.'}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
