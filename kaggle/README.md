# Running `hutter_rs` on Kaggle / Colab (CPU-Only, GPU, and TPU)

`kaggle_run.py` automatically searches `/kaggle/input/`, `/kaggle/working/data/`, `/content/`, and `data/` — and if no dataset is attached, automatically downloads `enwik8.zip` (`~35 MB`) or `enwik9.zip` (`~300 MB`) from `mattmahoney.net`.

1. **Kaggle CPU-Only Check (no GPU needed, 4 vCPUs, 30 GB RAM):**
   ```python
   !git clone https://github.com/AVadhyanshverma/hutter-rs.git
   !python3 hutter-rs/kaggle/kaggle_run.py cpu-check --max-bytes 100000000 --hash-log2 21 --threads 4
   ```
   *(Omit `--max-bytes` for full 1 GB `enwik9`, pass `--threads 1` for strict 1-core check, or add `--test-suite` to run all 27 Rust tests on Kaggle CPU.)*

2. **Kaggle / Colab GPU Check (`T4` / `P100`):**
   ```python
   !git clone https://github.com/AVadhyanshverma/hutter-rs.git
   !python3 hutter-rs/kaggle/kaggle_run.py gpu-check --max-bytes 100000000 --hash-log2 21
   ```

3. **Kaggle TPU Training (`6M+` parameter Transformer -> `/kaggle/working/hutter_6m.htfw`):**
   Attach a Kaggle TPU VM (`v3-8` / `v5e-8`) and run:
   ```python
   !git clone https://github.com/AVadhyanshverma/hutter-rs.git
   !python3 hutter-rs/kaggle/kaggle_run.py tpu-train
   ```
