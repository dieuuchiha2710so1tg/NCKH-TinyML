"""Đối chiếu SHA-256 với snapshot đã lưu, không ghi đè snapshot."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    snapshot=root/'Tuần 8-9/ket_qua_chot_du_lieu/sha256.json'
    expected=json.loads(snapshot.read_text(encoding='utf-8'))
    errors=[]
    for relative,digest in expected.items():
        path=root/relative
        if not path.is_file():
            errors.append({'file':relative,'reason':'missing'});continue
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        if h.hexdigest()!=digest:errors.append({'file':relative,'reason':'changed'})
    print(json.dumps({'files_checked':len(expected),'passed':not errors,'errors':errors},ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
