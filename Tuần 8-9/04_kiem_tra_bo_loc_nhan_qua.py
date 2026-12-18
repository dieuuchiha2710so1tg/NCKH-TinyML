"""Ứng viên lọc nhân quả, kiểm chứng trên Train/Val; chưa thay Dataset v1."""
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'ket_qua_loc_nhan_qua'
OUT.mkdir(exist_ok=True)


def filter_blocks(x, sos, block_size):
    state = np.zeros((len(sos), 2), dtype=sos.dtype)
    output = np.empty_like(x, dtype=sos.dtype)
    for start in range(0, len(x), block_size):
        output[start:start+block_size], state = sosfilt(sos, x[start:start+block_size], zi=state)
    return output


def main():
    sos = butter(2, [.5, 45], fs=360, btype='bandpass', output='sos')
    with (ROOT / 'Tuần 5-6-7/ket_qua_tuan_6/split_train_val_test.csv').open(encoding='utf-8-sig') as f:
        split_rows = [r for r in csv.DictReader(f) if r['split'] in ('train', 'val')]
    assert len(split_rows) == 23
    rows = []
    for record in split_rows:
        with np.load(ROOT / 'Tuần 3-4/ket_qua_ecg' / record['record'] / 'cleaned.npz') as d:
            assert float(d['fs']) == 360
            raw, offline = d['raw'].astype(np.float64), d['filtered'].astype(np.float64)
        full = sosfilt(sos, raw)
        errors = [float(np.max(abs(full-filter_blocks(raw, sos, size)))) for size in (127, 360, 1024)]
        prefix = min(4096, len(raw))
        sample_error = float(np.max(abs(full[:prefix]-filter_blocks(raw[:prefix], sos, 1))))
        assert max(errors + [sample_error]) < 1e-10
        # Thay đổi tương lai không được làm thay đổi tiền tố đầu ra.
        altered = raw.copy(); altered[prefix:] = 100
        assert np.array_equal(sosfilt(sos, altered)[:prefix], full[:prefix])
        fp32 = filter_blocks(raw.astype(np.float32), sos.astype(np.float32), 360)
        assert np.isfinite(fp32).all()
        rows.append({'record': record['record'], 'split': record['split'],
                     'max_block_difference': max(errors), 'samplewise_prefix_difference': sample_error,
                     'fp32_max_abs_difference_mv': float(np.max(abs(fp32-full))),
                     'fp32_rmse_mv': float(np.sqrt(np.mean((fp32-full)**2))),
                     'offline_vs_causal_rmse_mv': float(np.sqrt(np.mean((offline-full)**2)))})
    with (OUT / 'validation_by_record.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    config = {'status': 'candidate_not_adopted_for_training', 'fs_hz': 360, 'band_hz': [.5,45],
              'butterworth_prototype_order': 2, 'sos': sos.tolist(), 'initial_state': 'zeros_per_record',
              'state_across_blocks': 'preserve', 'coefficient_order': ['b0','b1','b2','a0','a1','a2'],
              'implementation': 'SOS direct form II transposed, a0=1',
              'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__}
    (OUT / 'filter_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    header = '// Candidate coefficients; not yet validated on ESP32-S3.\n#pragma once\nstatic const float ecg_sos[2][6] = {\n'
    for section in sos:
        header += '    {' + ', '.join(f'{float(v):.9e}f' for v in section) + '},\n'
    (OUT / 'ecg_filter_coefficients.h').write_text(header+'};\n', encoding='utf-8')
    summary = {'records_tested': len(rows), 'splits': ['train','val'], 'test_records_used': 0,
               'block_sizes': [127,360,1024], 'single_sample_prefix_length': 4096,
               'max_block_difference': max(r['max_block_difference'] for r in rows),
               'max_fp32_difference_mv': max(r['fp32_max_abs_difference_mv'] for r in rows),
               'future_change_invariance_passed': True,
               'scope': 'filter_only_not_causal_detector_or_hardware_validation'}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
