"""Nguyên mẫu streaming cố định trên Train/Val; chưa phải Pan–Tompkins đầy đủ."""
import csv
import json
import runpy
from collections import deque
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / '02_kiem_dinh_toan_tin_hieu.py'))
OUT = HERE / 'ket_qua_detector_nhan_qua'


class StreamingDetector:
    def __init__(self):
        self.ecg_sos = butter(2, [.5,45], fs=360, btype='bandpass', output='sos')
        self.qrs_sos = butter(2, [5,15], fs=360, btype='bandpass', output='sos')
        self.ecg_state = np.zeros((2,2)); self.qrs_state = np.zeros((2,2))
        self.energy = deque(); self.signal = deque(maxlen=54)
        self.energy_sum = 0.; self.prev_qrs = 0.
        self.previous = self.before_previous = 0.
        self.index = -1; self.last_candidate = -72; self.last_peak = -72
        self.calibration = []; self.sl = self.nl = 0.

    def process(self, raw):
        ecg, self.ecg_state = sosfilt(self.ecg_sos, np.asarray(raw, dtype=float), zi=self.ecg_state)
        qrs, self.qrs_state = sosfilt(self.qrs_sos, ecg, zi=self.qrs_state)
        events = []
        for value, band in zip(ecg, qrs):
            self.index += 1
            self.signal.append(float(value))
            energy = ((band-self.prev_qrs)*360)**2
            self.prev_qrs = band
            self.energy.append(energy); self.energy_sum += energy
            if len(self.energy) > 54:
                self.energy_sum -= self.energy.popleft()
            current = self.energy_sum/54
            if self.index < 720:
                self.calibration.append(float(current))
                if self.index == 719:
                    self.sl, self.nl = np.percentile(self.calibration, [90,25])
                    self.calibration.clear()
            elif self.before_previous < self.previous >= current and self.index-1-self.last_candidate >= 72:
                self.last_candidate = self.index-1
                threshold = self.nl+.25*(self.sl-self.nl)
                if self.previous >= threshold:
                    peak = self.index-len(self.signal)+1+int(np.argmax(np.abs(self.signal)))
                    if peak-self.last_peak >= 72:
                        self.last_peak = peak
                        events.append((peak, self.index))
                    self.sl = .125*self.previous+.875*self.sl
                else:
                    self.nl = .125*self.previous+.875*self.nl
            self.before_previous, self.previous = self.previous, current
        return events


def detect(raw, size):
    detector = StreamingDetector()
    events = []
    for start in range(0,len(raw),size):
        events.extend(detector.process(raw[start:start+size]))
    return events


def main():
    OUT.mkdir(exist_ok=True)
    spec=api['read_csv'](api['WEEK6']/'split_train_val_test.csv')
    rows=[]
    for r in spec:
        if r['split'] == 'test':
            continue
        with np.load(api['WEEK3']/r['record']/'cleaned.npz') as d:
            raw=d['raw'].astype(float)
        prefix=raw[:4096]
        assert detect(prefix,1) == detect(prefix,127) == detect(prefix,360)
        events=detect(raw,360)
        # Prefix output must not change after processing the suffix.
        assert [e for e in events if e[1]<4096] == detect(prefix,360)
        ann=wfdb.rdann(str(api['DATA']/r['record']),'atr')
        ref=np.array([p for p,s in zip(ann.sample,ann.symbol) if s in api['BEAT_SYMBOLS']])
        tp,fp,fn=api['match_counts'](np.array([p for p,t in events],dtype=int),ref,18)
        rows.append({'record':r['record'],'split':r['split'],'TP':tp,'FP':fp,'FN':fn,
                     'warmup_reference_beats':int((ref<720).sum()),
                     'precision':tp/(tp+fp) if tp+fp else 0,
                     'recall':tp/(tp+fn) if tp+fn else 0})
    with (OUT/'metrics_by_record.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'status':'prototype_not_approved_for_deployment','test_records_used':0,
             'warmup_samples':720,'warmup_FN_included':True,'chunk_and_prefix_checks_passed':True,
             'limitations':['No search-back or T-wave rejection.','Not measured on ESP32-S3.',
                            'No model trained on causal windows yet.'],'splits':{}}
    for split in ('train','val'):
        group=[r for r in rows if r['split']==split]
        tp,fp,fn=(sum(r[k] for r in group) for k in ('TP','FP','FN'))
        summary['splits'][split]={'TP':tp,'FP':fp,'FN':fn,'precision':tp/(tp+fp),'recall':tp/(tp+fn)}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
