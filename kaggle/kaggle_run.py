"""
Self-contained Kaggle / Colab runner (auto-finds /kaggle/input or auto-downloads enwik8/enwik9!):
  1) CPU-only benchmark & EXACT MATCH verification:
     !python3 hutter-rs/kaggle/kaggle_run.py cpu-check --max-bytes 100000000 --hash-log2 21 --threads 4
  2) GPU-accelerated compress + EXACT MATCH verification (Kaggle T4/P100 or Colab GPU):
     !python3 hutter-rs/kaggle/kaggle_run.py gpu-check --max-bytes 100000000 --hash-log2 21
  3) TPU training (`d_model=192, n_layers=12, window=512`) -> `hutter_6m.htfw`:
     !python3 hutter-rs/kaggle/kaggle_run.py tpu-train
"""

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


def ensure_rust_bin(repo_dir: Path) -> Path:
    bin_path = repo_dir / "target" / "release" / "hutter_rs"
    if bin_path.exists():
        return bin_path

    cargo = shutil.which("cargo")
    if cargo is None:
        cargo_home = Path.home() / ".cargo" / "bin"
        if (cargo_home / "cargo").exists():
            os.environ["PATH"] = f"{cargo_home}:{os.environ['PATH']}"
            cargo = str(cargo_home / "cargo")
        else:
            print("[Kaggle] Installing Rust toolchain via rustup...")
            subprocess.run(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
                shell=True,
                check=True,
            )
            os.environ["PATH"] = f"{cargo_home}:{os.environ['PATH']}"
            cargo = str(cargo_home / "cargo")

    print("[Kaggle] Building release binary...")
    subprocess.run([cargo, "build", "--release"], cwd=repo_dir, check=True)
    return bin_path


def find_existing_dataset(want_enwik8: bool) -> Path | None:
    search_roots = [
        Path("/kaggle/input"),
        Path("/kaggle/working/data"),
        Path("/content"),
        Path("data"),
        Path("../data"),
    ]
    names = ["enwik8", "enwik9"] if want_enwik8 else ["enwik9"]
    for root in search_roots:
        if not root.exists():
            continue
        for name in names:
            for match in root.rglob(name):
                if match.is_file() and match.stat().st_size >= 1_000_000:
                    return match
            for zmatch in root.rglob(f"{name}.zip"):
                if zmatch.is_file():
                    return zmatch
    return None


def download_and_extract(name: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_path = dest_dir / name
    if raw_path.exists() and raw_path.stat().st_size >= 100_000_000:
        return raw_path
    zip_path = dest_dir / f"{name}.zip"
    url = f"https://mattmahoney.net/dc/{name}.zip"
    if not zip_path.exists():
        print(f"[Kaggle] Downloading {url} -> {zip_path} ...")
        urllib.request.urlretrieve(url, zip_path)
    print(f"[Kaggle] Extracting {zip_path} -> {dest_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Expected {raw_path} after extracting {zip_path}")
    return raw_path


def resolve_input(given: Path | None, max_bytes: int | None) -> Path:
    work_dir = Path("/kaggle/working/data") if Path("/kaggle/working").exists() else Path("/tmp/hutter_data")
    want_enwik8 = max_bytes is not None and max_bytes <= 100_000_000

    if given is not None and given.exists():
        if given.suffix == ".zip":
            out_name = given.stem
            target = work_dir / out_name
            if not target.exists():
                work_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(given, "r") as zf:
                    zf.extractall(work_dir)
            return target
        return given

    if given is not None:
        print(f"[Kaggle] Note: {given} not found; searching /kaggle/input and local cache...")

    found = find_existing_dataset(want_enwik8)
    if found is not None:
        print(f"[Kaggle] Found dataset at {found}")
        if found.suffix == ".zip":
            work_dir.mkdir(parents=True, exist_ok=True)
            target = work_dir / found.stem
            if not target.exists():
                print(f"[Kaggle] Extracting {found} -> {work_dir} ...")
                with zipfile.ZipFile(found, "r") as zf:
                    zf.extractall(work_dir)
            return target
        return found

    target_name = "enwik8" if want_enwik8 else "enwik9"
    return download_and_extract(target_name, work_dir)


def maybe_slice_input(src: Path, max_bytes: int | None) -> Path:
    if not max_bytes or src.stat().st_size <= max_bytes:
        return src
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
    sliced = work_dir / f"{src.name}.slice_{max_bytes}"
    if not sliced.exists() or sliced.stat().st_size != max_bytes:
        print(f"[Kaggle] Slicing first {max_bytes:,} B of {src} -> {sliced} ...")
        with open(src, "rb") as fin, open(sliced, "wb") as fout:
            rem = max_bytes
            while rem > 0:
                chunk = fin.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    break
                fout.write(chunk)
                rem -= len(chunk)
    return sliced


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    cpu = sub.add_parser("cpu-check", help="Run pure CPU-only Hutter verification on Kaggle/Colab")
    cpu.add_argument("--input", type=Path, default=None, help="Optional path (auto-detects or auto-downloads if omitted)")
    cpu.add_argument("--max-bytes", type=int, default=None, help="Optional prefix bytes (e.g. 100000000 for enwik8)")
    cpu.add_argument("--weights", type=Path, default=Path("models/proto_450k.htfw"))
    cpu.add_argument("--hash-log2", type=int, default=21)
    cpu.add_argument("--threads", type=int, default=4, help="Use 1 for strict Hutter single-core check, or 4 on Kaggle CPU")
    cpu.add_argument("--test-suite", action="store_true", help="Also run `cargo test --release` first")

    gpu = sub.add_parser("gpu-check", help="Run GPU-accelerated compress + EXACT MATCH check on Kaggle/Colab GPU")
    gpu.add_argument("--input", type=Path, default=None, help="Optional path (auto-detects or auto-downloads if omitted)")
    gpu.add_argument("--max-bytes", type=int, default=None)
    gpu.add_argument("--weights", type=Path, default=Path("models/proto_450k.htfw"))
    gpu.add_argument("--hash-log2", type=int, default=21)
    gpu.add_argument("--seq", type=int, default=512)
    gpu.add_argument("--stride", type=int, default=384)
    gpu.add_argument("--batch", type=int, default=32)

    tpu = sub.add_parser("tpu-train", help="Preprocess and train 6M-param HTFW on Kaggle TPU")
    tpu.add_argument("--input", type=Path, default=None, help="Optional path (auto-detects or auto-downloads enwik9 if omitted)")
    tpu.add_argument("--out", type=Path, default=Path("/kaggle/working/hutter_6m.htfw"))
    tpu.add_argument("--steps", type=int, default=40000)
    tpu.add_argument("--qat-start", type=int, default=20000)

    args = ap.parse_args()
    repo_dir = Path(__file__).resolve().parent.parent
    bin_path = ensure_rust_bin(repo_dir)

    if args.cmd == "cpu-check":
        if args.test_suite:
            subprocess.run(["cargo", "test", "--release", "--", "--nocapture"], cwd=repo_dir, check=True)
        resolved = resolve_input(args.input, args.max_bytes)
        inp = maybe_slice_input(resolved, args.max_bytes)
        w_path = args.weights if args.weights.is_absolute() else (repo_dir / args.weights)
        if args.threads <= 1:
            cmd = [str(bin_path), "bench-4b", str(inp), str(w_path), str(args.hash_log2)]
        else:
            cmd = [
                str(bin_path),
                "bench-4b-mt",
                str(inp),
                str(w_path),
                str(args.hash_log2),
                str(args.threads),
            ]
        print("[Kaggle CPU-Only]", " ".join(cmd))
        subprocess.run(cmd, cwd=repo_dir, check=True)

    elif args.cmd == "gpu-check":
        resolved = resolve_input(args.input, args.max_bytes)
        inp = maybe_slice_input(resolved, args.max_bytes)
        w_path = args.weights if args.weights.is_absolute() else (repo_dir / args.weights)
        cmd = [
            sys.executable,
            str(repo_dir / "py_train" / "gpu_bench.py"),
            str(inp),
            str(w_path),
            "--hash-log2",
            str(args.hash_log2),
            "--seq",
            str(args.seq),
            "--stride",
            str(args.stride),
            "--batch",
            str(args.batch),
            "--bin",
            str(bin_path),
        ]
        print("[Kaggle GPU]", " ".join(cmd))
        subprocess.run(cmd, cwd=repo_dir, check=True)

    elif args.cmd == "tpu-train":
        resolved = resolve_input(args.input, None)
        work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
        pre_path = work_dir / "train.pre"
        if not pre_path.exists():
            print(f"[Kaggle] Preprocessing {resolved} -> {pre_path} ...")
            subprocess.run([str(bin_path), "preprocess", str(resolved), str(pre_path)], check=True)
        cmd = [
            sys.executable,
            str(repo_dir / "py_train" / "train_transformer.py"),
            "--tpu",
            "--data",
            str(pre_path),
            "--out",
            str(args.out),
            "--d-model",
            "192",
            "--n-layers",
            "12",
            "--n-heads",
            "6",
            "--d-mlp",
            "512",
            "--window",
            "512",
            "--seq-len",
            "512",
            "--batch-size",
            "32",
            "--steps",
            str(args.steps),
            "--qat-start",
            str(args.qat_start),
            "--lr",
            "2e-3",
        ]
        print("[Kaggle TPU]", " ".join(cmd))
        subprocess.run(cmd, cwd=repo_dir, check=True)


if __name__ == "__main__":
    main()
