# `hutter-rs` (`hutter_rs`)

Zero-dependency Rust lossless compressor (`std`-only, `x86-64-v3` AVX2/FMA) combining:
- **Reversible Wikipedia Preprocessing:** 25 XML/entity tokens, 31-bit `<timestamp>` packing, `<id>` varints (`src/preprocess.rs`).
- **34-Model Context Mixing (`Level4BPredictor`):** Order-0..14, `case6`, `alpha4`, sparse skips, `WordModel` (with `<title>` topic tracking), dual-range `MatchModel`, `IndirectModel`, Order-5 PPM-D, 2-layer logistic `Mixer`, and 3-stage `Sse`.
- **Neural Predictors:** Online chunked-BPTT `ByteLstm` (`H=64`), quantized `HTFW0001` (`int4` weights / `i8` activations) AVX2 streaming `ByteTransformer`, 32-bit SimHash `SemCache`, and `ByteMixer`.
- **Portable PyTorch CUDA/TPU Trainer (`py_train/train_transformer.py`)** + **Overlapped GPU Bench (`py_train/gpu_bench.py`)**.

## Verified Benchmarks (`EXACT MATCH`)

| Dataset | Mode | Archive Size | Archive `bpc` | Factor | Notes |
|---|---|---:|---:|---:|---|
| `enwik6` (`1 MB`) | CPU Level 5 (`h=19`) | `205,090 B` | `1.6407` | `4.876x` | `30.78s` C / `35.90s` D |
| `enwik6` (`1 MB`) | GPU+CPU Level 5 (`h=19`) | `205,013 B` | `1.6401` | `4.878x` | `30.69s` C / `19.81s` D |
| `enwik7` (`10 MB`) | GPU+CPU Level 5 (`h=20`) | `1,986,163 B` | `1.5889` | `5.035x` | `+weights(210,540 B) = 2,196,703 B` (`1.7574 bpc`) |
| `enwik8` (`100 MB`) | CPU 8T Level 4B (`h=20`) | `20,316,710 B` | `1.6253` | `4.922x` | `+weights = 20,527,250 B` (`1.6422 bpc`) |

## Quickstart (Local)

```bash
cargo test --release -- --nocapture
cargo run --release -- bench-4b /path/to/enwik6 models/proto_450k.htfw 19
```

## Kaggle / Colab Notebook Usage (Zero-Setup Auto-Download)

You don't even have to attach `enwik8`/`enwik9` manually — `kaggle_run.py` auto-detects `/kaggle/input/` or auto-downloads `enwik8`/`enwik9` from `mattmahoney.net`:

### CPU-Only Verification (`enwik8` 100 MB or omit `--max-bytes` for full 1 GB `enwik9`)
```python
!git clone https://github.com/AVadhyanshverma/hutter-rs.git
!python3 hutter-rs/kaggle/kaggle_run.py cpu-check --max-bytes 100000000 --hash-log2 21 --threads 4
```

### Kaggle / Colab GPU Verification (`T4` / `P100`)
```python
!git clone https://github.com/AVadhyanshverma/hutter-rs.git
!python3 hutter-rs/kaggle/kaggle_run.py gpu-check --max-bytes 100000000 --hash-log2 21
```

### Kaggle TPU Training (`6M+` params -> `hutter_6m.htfw`)
```python
!git clone https://github.com/AVadhyanshverma/hutter-rs.git
!python3 hutter-rs/kaggle/kaggle_run.py tpu-train
```
