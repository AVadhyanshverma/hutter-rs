#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - <<'PY'
import zipfile
from pathlib import Path

out = Path("hutter_rs_kaggle.zip")
out.unlink(missing_ok=True)
items = [
    Path("Cargo.toml"),
    Path(".cargo/config.toml"),
    Path("py_train/train_transformer.py"),
    Path("py_train/gpu_bench.py"),
    Path("py_train/README.md"),
    Path("models/proto_450k.htfw"),
    Path("models/proto_parity.bin"),
    Path("kaggle/kaggle_run.py"),
    Path("kaggle/README.md"),
]
for d in [Path("src"), Path("tests")]:
    items.extend(sorted(p for p in d.rglob("*") if p.is_file()))

with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in items:
        zf.write(p, arcname=p.as_posix())
print(f"Built {out} ({out.stat().st_size:,} bytes, {len(items)} files)")
PY
