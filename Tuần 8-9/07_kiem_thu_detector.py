"""Kiểm thử các tính chất streaming và phép ghép, không dùng Test."""
import json
import runpy
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
v2=runpy.run_path(str(HERE/'06_cai_tien_detector.py'))
match=v2['api']['match_counts']


def main():
    # Biên ±18 mẫu, hai phát hiện quanh cùng một nhịp, và các tập rỗng.
    assert match(np.array([82,218,319]),np.array([100,200,300]),18)==(2,1,1)
    assert match(np.array([99,101]),np.array([100]),18)==(1,1,0)
    assert match(np.array([],dtype=int),np.array([100]),18)==(0,0,1)
    assert match(np.array([100]),np.array([],dtype=int),18)==(0,1,0)
    rows=[]
    for record in ('106','208'):
        with np.load(v2['api']['WEEK3']/record/'cleaned.npz') as d: raw=d['raw'][:20000].astype(float)
        for lookback in (54,90):
            event_sets=[v2['detect'](raw,lookback,size) for size in (1,127,360,1024,len(raw))]
            assert all(e==event_sets[0] for e in event_sets)
            events=event_sets[0]
            assert events and all(p<=t for p,t in events)
            assert all(events[i+1][0]-events[i][0]>=72 for i in range(len(events)-1))
            for boundary in (719,720,721,4096,10001):
                prefix=v2['detect'](raw[:boundary],lookback,127)
                assert prefix==[e for e in events if e[1]<boundary]
                changed=raw.copy();changed[boundary:]=1000
                assert prefix==[e for e in v2['detect'](changed,lookback,360) if e[1]<boundary]
            rows.append({'record':record,'lookback':lookback,'events':len(events),'passed':True})
    for lookback in (54,90):
        assert v2['detect'](np.zeros(4096),lookback)==[]
    result={'matching_boundary_and_uniqueness':True,'zero_signal_no_peaks':True,
            'block_sizes':[1,127,360,1024,20000],'future_invariance':True,'rows':rows}
    out=HERE/'ket_qua_detector_v2';out.mkdir(exist_ok=True)
    (out/'streaming_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
