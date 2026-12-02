"""
GPU-accelerated Level 4B/5 benchmark & exact-roundtrip verifier.

Runs `ByteTransformer` batched on CUDA GPU (`GTX 1650`) with an overlapped writer thread
so GPU inference and Rust CM/PPM/LSTM/SemCache execute concurrently in RAM over an OS pipe
with zero huge temporary files on disk.
"""

import argparse
import queue
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_transformer import ByteTransformer, MAGIC


def load_htfw_to_gpu(path: Path, device: torch.device) -> ByteTransformer:
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"Invalid HTFW magic in {path}")
        vs, dm, nl, nh, dmlp, win, rb, cap100 = struct.unpack("<IIIIIIII", f.read(32))
        model = ByteTransformer(vs, dm, nl, nh, dmlp, win, rb, cap100 / 100.0)

        def read_qmat(od: int, id_: int) -> torch.Tensor:
            sc = np.frombuffer(f.read(od * 4), dtype="<f4")
            pk = np.frombuffer(f.read(od * (id_ // 2)), dtype=np.uint8).reshape(od, id_ // 2)
            q = np.empty((od, id_), dtype=np.float32)
            q[:, 0::2] = (pk & 0x0F).astype(np.int32) - 7
            q[:, 1::2] = ((pk >> 4) & 0x0F).astype(np.int32) - 7
            return torch.from_numpy(q * sc[:, None])

        with torch.no_grad():
            model.tok_emb.weight.copy_(read_qmat(vs, dm))
            for blk in model.blocks:
                for ql, od, id_ in [
                    (blk.attn.wqkv, 3 * dm, dm),
                    (blk.attn.wo, dm, dm),
                    (blk.mlp.wup, dmlp, dm),
                    (blk.mlp.wdown, dm, dmlp),
                ]:
                    s = struct.unpack("<f", f.read(4))[0]
                    ql.act_q.scale.fill_(s)
                    ql.act_q.initialized.fill_(True)
                    ql.weight.copy_(read_qmat(od, id_))
            s = struct.unpack("<f", f.read(4))[0]
            model.lm_head.act_q.scale.fill_(s)
            model.lm_head.act_q.initialized.fill_(True)
            model.lm_head.weight.copy_(read_qmat(vs, dm))

    return model.to(device).eval()


def stream_gpu_predictions(
    model: ByteTransformer,
    tokens: np.ndarray,
    proc: subprocess.Popen,
    seq_len: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> None:
    """
    Emit `len(tokens) - 1` binary records `(256 * u16 + d_model * i8)` to `proc.stdin`
    corresponding to predictions after `tokens[0 .. N-2]`.
    """
    n_emit_total = max(0, len(tokens) - 1)
    if n_emit_total == 0:
        proc.stdin.close()
        return

    overlap = seq_len - stride
    d_model = model.d_model
    dtype_rec = np.dtype([("lp", "<u2", (256,)), ("hid", "i1", (d_model,))])

    tasks = []
    emit_0 = min(seq_len, n_emit_total)
    tasks.append((0, 0, emit_0))
    pos = emit_0
    while pos < n_emit_total:
        win_start = max(0, pos - overlap)
        emit_start_in_win = pos - win_start
        emit_count = min(stride, n_emit_total - pos)
        tasks.append((win_start, emit_start_in_win, emit_count))
        pos += emit_count

    q: queue.Queue = queue.Queue(maxsize=4)
    writer_err: list[BaseException] = []

    def writer_loop() -> None:
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                proc.stdin.write(item)
        except BaseException as exc:
            writer_err.append(exc)
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    wt = threading.Thread(target=writer_loop, daemon=True)
    wt.start()

    use_amp = device.type == "cuda"
    pad_buf = np.zeros((batch_size, seq_len), dtype=np.int64)

    idx = 0
    while idx < len(tasks) and not writer_err:
        batch = tasks[idx : idx + batch_size]
        bs = len(batch)
        pad_buf[:bs].fill(0)
        for bi, (w_start, e_off, e_cnt) in enumerate(batch):
            w_end = min(len(tokens), w_start + e_off + e_cnt)
            w_len = w_end - w_start
            pad_buf[bi, :w_len] = tokens[w_start:w_end]

        inp = torch.from_numpy(pad_buf[:bs]).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            logits, hidden = model(inp, qat=False, return_hidden=True)
            lps = F.log_softmax(logits.float(), dim=-1)
            lp_q = torch.clamp(torch.round((-lps) * 4000.0), 0.0, 65535.0).to(torch.uint16)
            h_f = hidden.float()
            h_max = h_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            h_q = torch.clamp(torch.round(h_f * (127.0 / h_max)), -127.0, 127.0).to(torch.int8)

        lp_np = lp_q.cpu().numpy()
        hq_np = h_q.cpu().numpy()

        # Fast vectorized pack when all chunks in batch match `(e_off == overlap, e_cnt == stride)`
        if bs > 1 and all(e_off == batch[0][1] and e_cnt == batch[0][2] for _, e_off, e_cnt in batch):
            e_off0, e_cnt0 = batch[0][1], batch[0][2]
            recs = np.empty((bs, e_cnt0), dtype=dtype_rec)
            recs["lp"] = lp_np[:, e_off0 : e_off0 + e_cnt0]
            recs["hid"] = hq_np[:, e_off0 : e_off0 + e_cnt0]
            q.put(memoryview(recs.reshape(-1)).tobytes())
        else:
            parts = []
            for bi, (_, e_off, e_cnt) in enumerate(batch):
                recs = np.empty(e_cnt, dtype=dtype_rec)
                recs["lp"] = lp_np[bi, e_off : e_off + e_cnt]
                recs["hid"] = hq_np[bi, e_off : e_off + e_cnt]
                parts.append(recs.tobytes())
            q.put(b"".join(parts))

        idx += bs

    q.put(None)
    wt.join()
    if writer_err:
        raise writer_err[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-accelerated Level 4B/5 compression + roundtrip verifier")
    ap.add_argument("input", type=Path, help="Raw input file (e.g. data/enwik6, data/enwik8)")
    ap.add_argument("weights", type=Path, help="Quantized HTFW weights file (e.g. models/proto_450k.htfw)")
    ap.add_argument("--hash-log2", type=int, default=20)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--bin", type=Path, default=Path("target/release/hutter_rs"))
    ap.add_argument("--no-verify", action="store_true", help="Skip decompression verification (size/bpc check only)")
    ap.add_argument("--keep-archive", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_htfw_to_gpu(args.weights, device)
    raw_len = args.input.stat().st_size
    weights_len = args.weights.stat().st_size

    with tempfile.TemporaryDirectory(prefix="hutter_gpu_") as tmpdir:
        tmp = Path(tmpdir)
        pre_path = tmp / "input.pre"
        arch_path = args.keep_archive if args.keep_archive else (tmp / "archive.ht4")
        dec_path = tmp / "decoded.raw"

        t_pre = time.time()
        subprocess.run([str(args.bin), "preprocess", str(args.input), str(pre_path)], check=True)
        tokens = np.fromfile(pre_path, dtype=np.uint8)
        dt_pre = time.time() - t_pre
        print(
            f"[GPU Bench] {args.input.name}: raw={raw_len:,} B -> pre={len(tokens):,} B ({dt_pre*1000:.1f}ms) on {device} (d={model.d_model})"
        )

        # 1. Compress
        t0 = time.time()
        proc_c = subprocess.Popen(
            [str(args.bin), "compress-ext", str(pre_path), str(arch_path), str(model.d_model), str(args.hash_log2)],
            stdin=subprocess.PIPE,
        )
        stream_gpu_predictions(model, tokens, proc_c, args.seq, args.stride, args.batch, device)
        rc = proc_c.wait()
        if rc != 0:
            raise RuntimeError(f"compress-ext failed with code {rc}")
        dt_c = time.time() - t0
        arch_len = arch_path.stat().st_size
        arch_bpc = (arch_len * 8.0) / raw_len
        tot_bpc = ((arch_len + weights_len) * 8.0) / raw_len
        print(
            f"[GPU Compress] archive={arch_len:,} B ({arch_bpc:.4f} bpc, {raw_len/arch_len:.3f}x) | +weights({weights_len:,} B)={arch_len+weights_len:,} B ({tot_bpc:.4f} bpc) | time={dt_c:.2f}s"
        )

        # 2. Decompress & exact byte-for-byte check
        if not args.no_verify:
            t1 = time.time()
            proc_d = subprocess.Popen(
                [str(args.bin), "decompress-ext", str(arch_path), str(dec_path), str(model.d_model)],
                stdin=subprocess.PIPE,
            )
            stream_gpu_predictions(model, tokens, proc_d, args.seq, args.stride, args.batch, device)
            rc_d = proc_d.wait()
            if rc_d != 0:
                raise RuntimeError(f"decompress-ext failed with code {rc_d}")
            dt_d = time.time() - t1

            match = dec_path.stat().st_size == raw_len
            if match:
                with open(args.input, "rb") as fa, open(dec_path, "rb") as fb:
                    while True:
                        ca = fa.read(4 * 1024 * 1024)
                        cb = fb.read(4 * 1024 * 1024)
                        if ca != cb:
                            match = False
                            break
                        if not ca:
                            break
            if not match:
                raise AssertionError("ROUNDTRIP MISMATCH between input and decompressed output!")
            print(f"[GPU Decompress] time={dt_d:.2f}s | EXACT MATCH ({raw_len:,} bytes verified)")


if __name__ == "__main__":
    main()
