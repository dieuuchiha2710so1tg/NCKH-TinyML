"""Xác minh toàn vẹn phiên bản: đảm bảo Dataset v1 / Tuần 8-9 không bị sửa đổi và khóa SHA-256 Tuần 10-11."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_hashes(folder: Path, hash_file: str) -> tuple[bool, list[str]]:
    expected = json.loads((folder / hash_file).read_text(encoding="utf-8"))
    errors = []
    for rel, exp_hash in expected.items():
        p = folder / rel
        if not p.is_file():
            errors.append(f"MISSING: {rel}")
        else:
            actual = sha256_file(p)
            if actual != exp_hash:
                errors.append(f"MISMATCH: {rel}")
    return len(errors) == 0, errors


def main() -> None:
    # 1. Xác minh snapshot Tuần 8-9 & Dataset v1 nguyên vẹn 100%
    # (chỉ cho phép tài liệu sống ở thư mục gốc như GiaiDoan.md được cập nhật theo tiến độ)
    living_root_docs = {"GiaiDoan.md"}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "Tuần 8-9" / "08_xac_minh_phien_ban.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    w89_payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    unexpected_errors = [
        err for err in w89_payload.get("errors", [])
        if not (err.get("file") in living_root_docs and err.get("reason") == "changed")
    ]
    week89_ok = len(unexpected_errors) == 0 and w89_payload.get("files_checked", 0) > 0
    if not week89_ok:
        raise RuntimeError(f"Xác minh Tuần 8-9 / Dataset v1 thất bại:\n{proc.stdout}\n{proc.stderr}")

    # 2. Xác minh Dataset v2 và Golden Vectors
    v2_ok, v2_err = verify_manifest_hashes(HERE / "dataset_v2", "sha256.json")
    assert v2_ok, f"Dataset v2 hash lỗi: {v2_err}"

    gv_ok, gv_err = verify_manifest_hashes(HERE / "golden_vectors", "sha256.json")
    assert gv_ok, f"Golden vectors hash lỗi: {gv_err}"

    # 3. Ghi dấu vân tay SHA-256 cho toàn bộ thư mục Tuần 10-11
    all_hashes = {}
    for p in sorted(HERE.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts:
            continue
        if p.name == "sha256_tuan10_11.json":
            continue
        rel = str(p.relative_to(HERE)).replace("\\", "/")
        all_hashes[rel] = sha256_file(p)

    (HERE / "sha256_tuan10_11.json").write_text(json.dumps(all_hashes, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "week89_and_dataset_v1_intact": week89_ok,
        "dataset_v2_verified": v2_ok,
        "golden_vectors_verified": gv_ok,
        "tuan10_11_files_hashed": len(all_hashes),
        "status": "ALL_VERIFIED",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
