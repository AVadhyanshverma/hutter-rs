# Running `hutter_rs` on Kaggle (CPU-Only Verification + TPU Training)

1. Build the tiny `< 300 KB` bundle on your machine:
   ```bash
   cd /home/adhyansh/hutter/hutter_rs
   bash kaggle/build_kaggle_zip.sh
   ```
   This produces `hutter_rs_kaggle.zip` (Cargo source, `.cargo/config.toml`, `py_train/`, `models/proto_450k.htfw`, `tests/`, and `kaggle/`).

2. Upload `hutter_rs_kaggle.zip` as a Kaggle Dataset (plus `enwik9` / `enwik8` dataset).

3. **Kaggle CPU-Only Check (no GPU needed, 4 vCPUs, 30 GB RAM):**
   ```python
   !unzip -q /kaggle/input/hutter-rs/hutter_rs_kaggle.zip -d /kaggle/working/hutter_rs
   !python3 /kaggle/working/hutter_rs/kaggle/kaggle_run.py cpu-check \
       --input /kaggle/input/enwik9/enwik9 \
       --weights /kaggle/working/hutter_rs/models/proto_450k.htfw \
       --hash-log2 22 --threads 4
   ```
   *(Pass `--threads 1` on `enwik6`/`enwik7`/`enwik8` for a strict 1-core Hutter-legal verification, and `--test-suite` to run all 27 unit/parity tests on Kaggle CPU.)*

4. **Kaggle TPU Training (`6M+` parameter Transformer -> `.htfw`):**
   Attach a Kaggle TPU VM (`v3-8` / `v5e-8`) and run:
   ```python
   !unzip -q /kaggle/input/hutter-rs/hutter_rs_kaggle.zip -d /kaggle/working/hutter_rs
   !python3 /kaggle/working/hutter_rs/kaggle/kaggle_run.py tpu-train --input /kaggle/input/enwik9/enwik9
   ```
