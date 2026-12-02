# Running `hutter_rs` on Kaggle / Colab (CPU-Only, GPU, and TPU)

1. Build the tiny `~300 KB` bundle on your machine (or simply `!git clone` the repo directly inside Kaggle/Colab):
   ```bash
   cd /home/adhyansh/hutter/hutter_rs
   bash kaggle/build_kaggle_zip.sh
   ```

2. **Kaggle CPU-Only Check (no GPU needed, 4 vCPUs, 30 GB RAM):**
   ```python
   # Recommended on Kaggle's 12h free CPU VM: slice 100 MB (enwik8) from enwik9 (~40-60 min)
   !python3 hutter-rs/kaggle/kaggle_run.py cpu-check \
       --input /kaggle/input/enwik9/enwik9 \
       --max-bytes 100000000 \
       --hash-log2 21 --threads 4
   ```
   *(Pass `--threads 1` for strict 1-core Hutter-legal verification, omit `--max-bytes` for full 1 GB, and add `--test-suite` to run all 27 unit/parity tests on Kaggle CPU.)*

3. **Kaggle / Colab GPU Check (`T4` / `P100`):**
   ```python
   !python3 hutter-rs/kaggle/kaggle_run.py gpu-check \
       --input /kaggle/input/enwik9/enwik9 \
       --max-bytes 100000000 --hash-log2 21
   ```

4. **Kaggle TPU Training (`6M+` parameter Transformer -> `.htfw`):**
   Attach a Kaggle TPU VM (`v3-8` / `v5e-8`) and run:
   ```python
   !python3 hutter-rs/kaggle/kaggle_run.py tpu-train --input /kaggle/input/enwik9/enwik9
   ```
