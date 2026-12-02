"""
Self-contained Kaggle / Colab runner:
  1) CPU-only benchmark & EXACT MATCH verification:
     !python kaggle_run.py cpu-check --input /kaggle/input/.../enwik9 --max-bytes 100000000 --threads 4 --hash-log2 21
  2) GPU-accelerated compress + EXACT MATCH verification (Kaggle T4/P100 or Colab GPU):
     !python kaggle_run.py gpu-check --input /kaggle/input/.../enwik9 --max-bytes 100000000 --hash-log2 21
  3) TPU training (`d_model=192, n_layers=12, window=512`) -> `hutter_6m.htfw`:
     !python kaggle_run.py tpu-train --input /kaggle/input/.../enwik9 --out /kaggle/working/hutter_6m.htfw
"""

import argparse
import os
import shutil
import subprocess
import sys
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
    cpu.add_argument("--input", type=Path, required=True)
    cpu.add_argument("--max-bytes", type=int, default=None, help="Optional prefix bytes (e.g. 100000000 for enwik8 from enwik9)")
    cpu.add_argument("--weights", type=Path, default=Path("models/proto_450k.htfw"))
    cpu.add_argument("--hash-log2", type=int, default=21)
    cpu.add_argument("--threads", type=int, default=4, help="Use 1 for strict Hutter single-core check, or 4 on Kaggle CPU")
    cpu.add_argument("--test-suite", action="store_true", help="Also run `cargo test --release` first")

    gpu = sub.add_parser("gpu-check", help="Run GPU-accelerated compress + EXACT MATCH check on Kaggle/Colab GPU")
    gpu.add_argument("--input", type=Path, required=True)
    gpu.add_argument("--max-bytes", type=int, default=None)
    gpu.add_argument("--weights", type=Path, default=Path("models/proto_450k.htfw"))
    gpu.add_argument("--hash-log2", type=int, default=21)
    gpu.add_argument("--seq", type=int, default=512)
    gpu.add_argument("--stride", type=int, default=384)
    gpu.add_argument("--batch", type=int, default=32)

    tpu = sub.add_parser("tpu-train", help="Preprocess and train 6M-param HTFW on Kaggle TPU")
    tpu.add_argument("--input", type=Path, required=True)
    tpu.add_argument("--out", type=Path, default=Path("/kaggle/working/hutter_6m.htfw"))
    tpu.add_argument("--steps", type=int, default=40000)
    tpu.add_argument("--qat-start", type=int, default=20000)

    args = ap.parse_args()
    repo_dir = Path(__file__).resolve().parent.parent
    bin_path = ensure_rust_bin(repo_dir)

    if args.cmd == "cpu-check":
        if args.test_suite:
            subprocess.run(["cargo", "test", "--release", "--", "--nocapture"], cwd=repo_dir, check=True)
        inp = maybe_slice_input(args.input, args.max_bytes)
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
        inp = maybe_slice_input(args.input, args.max_bytes)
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
        work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
        pre_path = work_dir / "train.pre"
        if not pre_path.exists():
            print(f"[Kaggle] Preprocessing {args.input} -> {pre_path} ...")
            subprocess.run([str(bin_path), "preprocess", str(args.input), str(pre_path)], check=True)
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
