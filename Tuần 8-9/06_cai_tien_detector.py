"""Thí nghiệm hữu hạn: chọn ứng viên mạnh nhất trong cửa sổ, chọn cấu hình trên Train."""
import argparse
import csv
import hashlib
import json
import runpy
from collections import deque
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / '02_kiem_dinh_toan_tin_hieu.py'))
OUT = HERE / 'ket_qua_detector_v2'


class Detector:
    def __init__(self, lookback):
        self.lookback = lookback
        self.sos = butter(2, [.5,45], fs=360, btype='bandpass', output='sos')
        self.qrs_sos = butter(2, [5,15], fs=360, btype='bandpass', output='sos')
        self.state = np.zeros((2,2)); self.qrs_state = np.zeros((2,2))
        self.signal = deque(maxlen=512); self.energy = deque()
        self.total = self.prev_qrs = self.prev = self.prevprev = 0.
        self.index = -1; self.last_peak = -72; self.pending = None
        self.calibration = []; self.sl = self.nl = 0.

    def process(self, raw):
        ecg, self.state = sosfilt(self.sos, np.asarray(raw, dtype=float), zi=self.state)
        qrs, self.qrs_state = sosfilt(self.qrs_sos, ecg, zi=self.qrs_state)
        events = []
        for value, band in zip(ecg,qrs):
            self.index += 1; self.signal.append(float(value))
            energy = ((band-self.prev_qrs)*360)**2; self.prev_qrs = band
            self.energy.append(energy); self.total += energy
            if len(self.energy)>54: self.total -= self.energy.popleft()
            current = self.total/54
            if self.index<720:
                self.calibration.append(float(current))
                if self.index==719:
                    self.sl,self.nl = np.percentile(self.calibration,[90,25]); self.calibration.clear()
            else:
                # Chờ hữu hạn 72 mẫu để đỉnh nhỏ xuất hiện sớm không chặn đỉnh QRS lớn hơn.
                if self.prevprev<self.prev>=current:
                    candidate=self.index-1
                    if self.pending is None:
                        self.pending=[candidate,self.prev,candidate+72]
                    elif candidate<=self.pending[2] and self.prev>self.pending[1]:
                        self.pending[:2]=[candidate,self.prev]
                if self.pending is not None and self.index>=self.pending[2]:
                    center,level,_=self.pending
                    threshold=self.nl+.25*(self.sl-self.nl)
                    if level>=threshold:
                        start=max(0,center-self.lookback+1)
                        buffer_start=self.index-len(self.signal)+1
                        values=np.asarray(self.signal)[start-buffer_start:center-buffer_start+1]
                        peak=start+int(np.argmax(abs(values)))
                        if peak-self.last_peak>=72:
                            self.last_peak=peak; events.append((peak,self.index))
                        self.sl=.125*level+.875*self.sl
                    else:
                        self.nl=.125*level+.875*self.nl
                    self.pending=None
            self.prevprev,self.prev=self.prev,current
        return events


def detect(raw,lookback,size=360):
    d=Detector(lookback); events=[]
    for start in range(0,len(raw),size): events.extend(d.process(raw[start:start+size]))
    return events


def evaluate(spec,lookback):
    rows=[]
    for r in spec:
        with np.load(api['WEEK3']/r['record']/'cleaned.npz') as f: raw=f['raw'].astype(float)
        events=detect(raw,lookback)
        ann=wfdb.rdann(str(api['DATA']/r['record']),'atr')
        ref=np.array([p for p,s in zip(ann.sample,ann.symbol) if s in api['BEAT_SYMBOLS']])
        tp,fp,fn=api['match_counts'](np.array([p for p,t in events],dtype=int),ref,18)
        rows.append({'record':r['record'],'split':r['split'],'lookback':lookback,
                     'TP':tp,'FP':fp,'FN':fn,'f1':2*tp/(2*tp+fp+fn),
                     'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn),
                     'max_detection_delay_samples':max((t-p for p,t in events),default=0)})
    return rows


def save_rows(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def aggregate(rows):
    tp,fp,fn=(sum(r[k] for r in rows) for k in ('TP','FP','FN'))
    return {'TP':tp,'FP':fp,'FN':fn,'precision':tp/(tp+fp),'recall':tp/(tp+fn),
            'pooled_f1':2*tp/(2*tp+fp+fn),'mean_record_f1':float(np.mean([r['f1'] for r in rows]))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['train','val'],required=True)
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    protocol=json.loads((HERE/'giao_thuc_detector_v2.json').read_text(encoding='utf-8'))
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec=[r for r in api['read_csv'](api['WEEK6']/'split_train_val_test.csv') if r['split']==args.stage]
    assert len(spec)==(19 if args.stage=='train' else 4)
    if args.stage=='train':
        results=[]
        for lookback in protocol['lookback_candidates']:
            rows=evaluate(spec,lookback);save_rows(f'train_lookback_{lookback}.csv',rows)
            results.append({'lookback':lookback,**aggregate(rows)})
            print(json.dumps(results[-1]),flush=True)
        best=max(results,key=lambda r:(r['mean_record_f1'],-r['lookback']))
        selection={'code_sha256':source_hash,'selected_lookback':best['lookback'],
                   'selection_split':'train','train_results':results,'test_records_used':0}
        (OUT/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    else:
        selection=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
        assert selection['code_sha256']==source_hash,'Code đã đổi sau khi chọn trên Train'
        rows=evaluate(spec,selection['selected_lookback']);save_rows('validation.csv',rows)
        summary={'lookback':selection['selected_lookback'],'test_records_used':0,**aggregate(rows)}
        (OUT/'validation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
