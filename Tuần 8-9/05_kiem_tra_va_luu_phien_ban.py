"""Kiểm tra Dataset v1 và lưu dấu vân tay hiện vật; không huấn luyện mô hình."""
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import wfdb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'ket_qua_chot_du_lieu'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    dataset = ROOT / 'Tuần 5-6-7/dataset_v1'
    week6 = ROOT / 'Tuần 5-6-7/ket_qua_tuan_6'
    with (week6 / 'split_train_val_test.csv').open(encoding='utf-8-sig') as f:
        spec = list(csv.DictReader(f))
    assert len(spec) == len({r['record'] for r in spec}) == 44
    mapping = {r['record']: r for r in spec}
    assert mapping['201']['patient_group'] == mapping['202']['patient_group']
    assert mapping['201']['split'] == mapping['202']['split']
    assert not set(mapping) & {'102','104','107','217'}
    params = json.loads((dataset / 'normalization.json').read_text(encoding='utf-8'))
    groups, rows = {}, []
    with np.load(week6 / 'aami_reference_aligned.npz') as source:
        assert params['train_mean'] == float(source['x_train'].astype(np.float32).mean())
        assert params['train_std'] == float(source['x_train'].astype(np.float32).std())
        for split in ('train','val','test'):
            with np.load(dataset / f'{split}.npz') as d:
                x, y, records = d['x'], d['y'], d['record']
                assert len(x) == len(y) == len(records)
                assert x.shape[1:] == (180,) and np.isfinite(x).all()
                assert set(y) <= set('NSVFQ')
                assert set(records) == {r['record'] for r in spec if r['split'] == split}
                groups[split] = {mapping[r]['patient_group'] for r in records}
                expected = ((source[f'x_{split}'].astype(np.float32)-params['train_mean'])/params['train_std']).astype(np.float32)
                assert np.array_equal(x, expected)
                assert np.array_equal(y, source[f'y_{split}'])
                assert np.array_equal(records, source[f'record_{split}'])
                rows.append({'split': split, 'beats': len(y), 'records': len(set(records)),
                             'patient_groups': len(groups[split]),
                             'classes': {c: int((y == c).sum()) for c in 'NSVFQ'}})
    assert not (groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test'])
    files = list(dataset.glob('*')) + [week6/'split_train_val_test.csv', week6/'aami_reference_aligned.npz']
    files += list(HERE.glob('*.py'))
    files += list((HERE/'ket_qua_kiem_tra').glob('*.npz'))
    files += list((HERE/'ket_qua_kiem_tra').glob('*.json'))
    files += list((HERE/'ket_qua_kiem_tra').glob('*.csv'))
    files += list((HERE/'ket_qua_loc_nhan_qua').glob('*'))
    files += list((HERE/'ket_qua_phan_tich_228').glob('*'))
    files += list((HERE/'ket_qua_detector_nhan_qua').glob('*'))
    files += list((HERE/'ket_qua_detector_v2').glob('*'))
    files += list(HERE.glob('*.md')) + list(HERE.glob('*.json'))
    files += list((ROOT/'Tuần 5-6-7/ket_qua_tuan_5').glob('*.csv'))
    files += list((ROOT/'Tuần 5-6-7/ket_qua_tuan_5').glob('*.json'))
    files += list((ROOT/'Tuần 5-6-7').glob('*.ipynb'))
    files += list((ROOT/'Tuần 3-4').glob('*.ipynb'))
    files += [ROOT/'Tuần 3-4/ket_qua_ecg/manifest.json',ROOT/'Tuần 3-4/ket_qua_ecg/beat_index.csv',ROOT/'GiaiDoan.md']
    selection=json.loads((HERE/'ket_qua_detector_v2/selection.json').read_text(encoding='utf-8'))
    assert selection['code_sha256']==sha256(HERE/'06_cai_tien_detector.py')
    assert selection['selection_split']=='train' and selection['test_records_used']==0
    val=json.loads((HERE/'ket_qua_detector_v2/validation_summary.json').read_text(encoding='utf-8'))
    assert val['lookback']==selection['selected_lookback'] and val['test_records_used']==0
    data_root=ROOT/'mitdb/mit-bih-arrhythmia-database-1.0.0/mit-bih-arrhythmia-database-1.0.0'
    source_records=json.loads((ROOT/'Tuần 3-4/ket_qua_ecg/manifest.json').read_text(encoding='utf-8'))['records']
    for record in source_records:
        files.extend(data_root/f'{record}.{ext}' for ext in ('dat','hea','atr'))
        files.extend(ROOT/'Tuần 3-4/ket_qua_ecg'/record/name for name in ('cleaned.npz','beats_180.npz'))
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(files)) if p.is_file()}
    (OUT/'sha256.json').write_text(json.dumps(hashes, indent=2, ensure_ascii=False), encoding='utf-8')
    result = {'status': 'technical_checks_passed_protocol_pending_supervisor',
              'normalization_recomputed_from_train_only': True, 'splits': rows,
              'patient_overlap': False, 'files_hashed': len(hashes),
              'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                           'scipy': scipy.__version__, 'wfdb': wfdb.__version__}}
    (OUT/'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
