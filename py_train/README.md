# Phase 4B — Portable Byte Transformer Training (GTX 1650 CUDA / Kaggle TPU)

## 1. Local Prototype (NVIDIA GTX 1650 4 GB via `~/.venv`)
Prepare preprocessed splits so `enwik6` (first 1 MB) stays 100% held-out from training (`enwik7_tail` = remaining 9 MB of `enwik7`):

```bash
cd /home/adhyansh/hutter/hutter_rs
cargo run --release -- preprocess /home/adhyansh/hutter/data/enwik6 /tmp/enwik6.pre
head -c 9000000 <(tail -c +1000001 /home/adhyansh/hutter/data/enwik7) > /tmp/enwik7_tail.raw
cargo run --release -- preprocess /tmp/enwik7_tail.raw /tmp/enwik7_tail.pre

/home/adhyansh/.venv/bin/python py_train/train_transformer.py \
  --data /tmp/enwik7_tail.pre \
  --val-data /tmp/enwik6.pre \
  --out models/proto_450k.htfw \
  --parity-out models/proto_parity.bin \
  --d-model 96 --n-layers 4 --n-heads 4 --d-mlp 256 --window 128 \
  --seq-len 256 --batch-size 16 --steps 2000 --qat-start 700
```

## 2. Scaling Up on Kaggle TPU (`v3-8` / `v5e-8`)
Upload `train_transformer.py` + preprocessed `enwik8.pre` / `enwik9.pre` as a Kaggle Dataset and run with `--tpu`:

```bash
python train_transformer.py \
  --tpu \
  --data /kaggle/input/enwik-pre/enwik9.pre \
  --out /kaggle/working/hutter_6m.htfw \
  --d-model 192 --n-layers 12 --n-heads 6 --d-mlp 512 --window 512 \
  --seq-len 512 --batch-size 32 --steps 40000 --qat-start 20000 --lr 2e-3
```
