"""
Portable Byte-Level Transformer with Quantization-Aware Training (QAT) & HTFW0001 Export.

Runs on:
  - Local NVIDIA CUDA GPU (e.g. GTX 1650 4GB in ~/.venv)
  - Kaggle TPU v3-8 / v5e-8 via --tpu (torch_xla)
  - CPU fallback (for testing / export)

Zero CUDA-only dependencies (uses PyTorch built-in SDPA).
"""

import argparse
from contextlib import nullcontext
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"HTFW0001"


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def fake_quant_weight_int4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric int4 [-7, 7] fake quantization with STE."""
    scale = (w.detach().abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = round_ste(w / scale).clamp(-7.0, 7.0)
    return q * scale, scale.squeeze(-1)


class ActQuant(nn.Module):
    """Static-scale symmetric int8 [-128, 127] activation quantizer with EMA tracking."""

    def __init__(self, init_scale: float = 0.05):
        super().__init__()
        self.register_buffer("scale", torch.tensor(float(init_scale), dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False))
        self._init_done = False

    def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
        if self.training and qat:
            with torch.no_grad():
                cur = (x.detach().abs().max() / 127.0).clamp(min=1e-6).to(torch.float32)
                new_scale = torch.where(self.initialized, self.scale * 0.98 + cur * 0.02, cur)
                self.scale.copy_(new_scale)
                self.initialized.fill_(True)
        if not qat:
            return x
        s = self.scale.to(x.dtype)
        q = round_ste(x / s).clamp(-128.0, 127.0)
        return q * s


class QLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        assert in_features % 2 == 0, "in_features must be even for int4 nibble packing"
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.act_q = ActQuant()

    def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
        xq = self.act_q(x, qat)
        if qat:
            wq, _ = fake_quant_weight_int4(self.weight)
        else:
            wq = self.weight
        return F.linear(xq, wq)


def rms_norm(x: torch.Tensor, eps: float = 1.1920928955078125e-07) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D/2]
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window_size: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.wqkv = QLinear(d_model, 3 * d_model)
        self.wo = QLinear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor, qat: bool
    ) -> torch.Tensor:
        bsz, seqlen, d_model = x.shape
        qkv = self.wqkv(x, qat).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each [B, T, H, D_h]
        q = rms_norm(q).transpose(1, 2)  # [B, H, T, D_h]
        k = rms_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, d_model)
        return self.wo(y, qat)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.wup = QLinear(d_model, d_mlp)
        self.wdown = QLinear(d_mlp, d_model)

    def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
        h = F.relu(self.wup(x, qat)).square()
        return self.wdown(h, qat)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, window_size: int):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, window_size)
        self.mlp = MLP(d_model, d_mlp)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor, qat: bool
    ) -> torch.Tensor:
        x = x + self.attn(rms_norm(x), cos, sin, attn_mask, qat)
        x = x + self.mlp(rms_norm(x), qat)
        return x


class ByteTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 96,
        n_layers: int = 4,
        n_heads: int = 4,
        d_mlp: int = 256,
        window_size: int = 128,
        rope_base: int = 10000,
        logit_softcap: float = 15.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_mlp = d_mlp
        self.window_size = window_size
        self.rope_base = rope_base
        self.logit_softcap = logit_softcap

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.05)

        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_mlp, window_size) for _ in range(n_layers)]
        )
        self.lm_head = QLinear(d_model, vocab_size)

    def build_rope_and_mask(
        self, seqlen: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_head = self.d_model // self.n_heads
        inv_freq = 1.0 / (
            self.rope_base ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head)
        )
        pos = torch.arange(seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [T, d_head/2]
        cos = freqs.cos().to(dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype)[None, None, :, :]

        idx = torch.arange(seqlen, device=device)
        diff = idx[:, None] - idx[None, :]
        allowed = (diff >= 0) & (diff < self.window_size)
        mask = torch.zeros((seqlen, seqlen), device=device, dtype=dtype)
        mask.masked_fill_(~allowed, float("-inf"))
        return cos, sin, mask[None, None, :, :]

    def forward(
        self, tokens: torch.Tensor, qat: bool = True, return_hidden: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _, seqlen = tokens.shape
        cos, sin, mask = self.build_rope_and_mask(seqlen, tokens.device, self.tok_emb.weight.dtype)

        if qat:
            emb_w, _ = fake_quant_weight_int4(self.tok_emb.weight)
        else:
            emb_w = self.tok_emb.weight
        x = F.embedding(tokens, emb_w)
        x = rms_norm(x)

        for blk in self.blocks:
            x = blk(x, cos, sin, mask, qat)

        h_final = rms_norm(x).float()
        logits = self.lm_head(h_final.to(x.dtype), qat).float()
        logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        if return_hidden:
            return logits, h_final
        return logits


def write_quantized_matrix(f, weight: torch.Tensor) -> None:
    """Write [out, in] weight as f32 row scales followed by packed int4 (q+7 nibbles)."""
    w = weight.detach().to(torch.float32).cpu()
    out_dim, in_dim = w.shape
    assert in_dim % 2 == 0
    scales = (w.abs().amax(dim=1) / 7.0).clamp(min=1e-8)
    q = torch.round(w / scales[:, None]).clamp(-7, 7).to(torch.int32) + 7  # 0..=14
    q_np = q.numpy().astype(np.uint8)
    packed = q_np[:, 0::2] | (q_np[:, 1::2] << 4)
    f.write(scales.numpy().astype("<f4").tobytes())
    f.write(packed.tobytes())


def export_htfw(model: ByteTransformer, path: Path) -> None:
    model.eval()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(
            struct.pack(
                "<IIIIIIII",
                model.vocab_size,
                model.d_model,
                model.n_layers,
                model.n_heads,
                model.d_mlp,
                model.window_size,
                model.rope_base,
                int(round(model.logit_softcap * 100)),
            )
        )
        write_quantized_matrix(f, model.tok_emb.weight)
        for blk in model.blocks:
            for ql in [blk.attn.wqkv, blk.attn.wo, blk.mlp.wup, blk.mlp.wdown]:
                f.write(struct.pack("<f", float(ql.act_q.scale.item())))
                write_quantized_matrix(f, ql.weight)
        f.write(struct.pack("<f", float(model.lm_head.act_q.scale.item())))
        write_quantized_matrix(f, model.lm_head.weight)


def export_parity_vectors(model: ByteTransformer, tokens_np: np.ndarray, out_path: Path) -> None:
    """Save 32 input bytes + exact QAT float32 output logits & final hidden state for Rust parity test."""
    model.eval()
    device = next(model.parameters()).device
    sample = tokens_np[:32]
    inp = torch.from_numpy(sample.astype(np.int64))[None, :].to(device)
    with torch.no_grad():
        logits, hidden = model(inp, qat=True, return_hidden=True)
    logits_np = logits[0].to(torch.float32).cpu().numpy()
    hidden_np = hidden[0].to(torch.float32).cpu().numpy()
    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", len(sample), model.d_model))
        f.write(sample.astype(np.uint8).tobytes())
        f.write(logits_np.astype("<f4").tobytes())
        f.write(hidden_np.astype("<f4").tobytes())


def xla_sync() -> None:
    import torch_xla  # type: ignore

    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
    else:
        import torch_xla.core.xla_model as xm  # type: ignore

        xm.mark_step()


def probe_tpu_autocast(device: torch.device, enabled: bool):
    """Return a validated XLA bfloat16 autocast factory, falling back safely across torch_xla versions."""
    if not enabled:
        return lambda: nullcontext(), False
    probe = torch.ones((2, 2), device=device, dtype=torch.float32)
    try:
        def make_torch_ac():
            return torch.autocast("xla", dtype=torch.bfloat16)

        with make_torch_ac():
            _ = (probe @ probe).sum()
        xla_sync()
        return make_torch_ac, True
    except Exception:
        pass
    try:
        import torch_xla.amp as xamp  # type: ignore

        def make_xla_ac():
            return xamp.autocast(device, dtype=torch.bfloat16)

        with make_xla_ac():
            _ = (probe @ probe).sum()
        xla_sync()
        return make_xla_ac, True
    except Exception:
        return lambda: nullcontext(), False


def calibrate_and_export(
    model: ByteTransformer,
    raw: np.ndarray,
    val_raw: np.ndarray | None,
    seq_len: int,
    batch_size: int,
    max_start: int,
    rng: np.random.Generator,
    device: torch.device,
    out_path: Path,
    parity_out: Path | None,
    use_tpu: bool,
    calib_batches: int = 20,
) -> float | None:
    # Calibrate activation scales cleanly in eval-warm mode before export
    was_training = model.training
    if not bool(model.lm_head.act_q.initialized.item()):
        model.train()
        with torch.no_grad():
            for _ in range(calib_batches):
                starts = rng.integers(0, max_start, size=batch_size)
                batch = np.stack([raw[s : s + seq_len] for s in starts])
                x = torch.from_numpy(batch.astype(np.int64)).to(device)
                _ = model(x, qat=True)
                if use_tpu:
                    xla_sync()
    else:
        model.train()
        with torch.no_grad():
            for _ in range(min(8, calib_batches)):
                starts = rng.integers(0, max_start, size=batch_size)
                batch = np.stack([raw[s : s + seq_len] for s in starts])
                x = torch.from_numpy(batch.astype(np.int64)).to(device)
                _ = model(x, qat=True)
                if use_tpu:
                    xla_sync()

    val_bpc: float | None = None
    if val_raw is not None and len(val_raw) > seq_len + 1:
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for off in range(0, min(len(val_raw) - seq_len - 1, 200_000), seq_len):
                chunk = val_raw[off : off + seq_len + 1]
                vx = torch.from_numpy(chunk[:-1].astype(np.int64))[None, :].to(device)
                vy = torch.from_numpy(chunk[1:].astype(np.int64))[None, :].to(device)
                vlogits = model(vx, qat=True)
                vloss = F.cross_entropy(vlogits.reshape(-1, 256), vy.reshape(-1))
                if use_tpu:
                    xla_sync()
                val_losses.append(float(vloss.item()))
        if val_losses:
            val_bpc = (sum(val_losses) / len(val_losses)) / math.log(2.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    export_htfw(model, tmp_out)
    os.replace(tmp_out, out_path)
    if parity_out is not None:
        ref_arr = val_raw if val_raw is not None else raw
        export_parity_vectors(model, ref_arr, parity_out)

    model.train(was_training)
    return val_bpc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Preprocessed training byte file")
    ap.add_argument("--val-data", type=Path, default=None, help="Optional held-out validation byte file")
    ap.add_argument("--val-bytes", type=int, default=0, help="Hold out trailing N bytes from --data when --val-data is unset")
    ap.add_argument("--out", type=Path, default=Path("model.htfw"))
    ap.add_argument("--parity-out", type=Path, default=None)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-mlp", type=int, default=256)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--qat-start", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--save-every", type=int, default=0, help="Periodically export .htfw checkpoint every N steps")
    ap.add_argument("--tpu", action="store_true", help="Use torch_xla for Kaggle TPU")
    ap.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 autocast on TPU")
    args = ap.parse_args()

    if args.tpu:
        import torch_xla  # type: ignore
        import torch_xla.core.xla_model as xm  # type: ignore

        device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        use_amp = False
        make_tpu_ac, use_tpu_bf16 = probe_tpu_autocast(device, not args.no_bf16)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        use_amp = True
        make_tpu_ac, use_tpu_bf16 = (lambda: nullcontext()), False
    else:
        device = torch.device("cpu")
        use_amp = False
        make_tpu_ac, use_tpu_bf16 = (lambda: nullcontext()), False

    torch.manual_seed(42)
    full_raw = np.memmap(args.data, dtype=np.uint8, mode="r")
    if args.val_data is not None:
        raw = full_raw
        val_raw = np.memmap(args.val_data, dtype=np.uint8, mode="r")
    elif args.val_bytes > 0 and len(full_raw) > args.val_bytes + args.seq_len + 2:
        split = len(full_raw) - args.val_bytes
        raw = full_raw[:split]
        val_raw = full_raw[split:]
    else:
        raw = full_raw
        val_raw = None

    print(
        f"Loaded {len(raw):,} train bytes"
        + (f" (+ {len(val_raw):,} val bytes)" if val_raw is not None else "")
        + f" on {device} (cuda_amp={use_amp}, tpu_bf16={use_tpu_bf16})",
        flush=True,
    )

    model = ByteTransformer(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_mlp=args.d_mlp,
        window_size=args.window,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (~{n_params // 2:,} packed int4 bytes)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=False if args.tpu else None)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    max_start = len(raw) - args.seq_len - 1
    rng = np.random.default_rng(42)

    t0 = time.time()
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    log_every = max(50, args.steps // 20)
    lr_buckets = 25

    for step in range(1, args.steps + 1):
        model.train()
        qat = step >= args.qat_start
        # Quantize LR schedule into discrete buckets on TPU to avoid per-step HLO recompilation
        progress = (step - 1) / max(1, args.steps - 1)
        if args.tpu:
            progress = math.floor(progress * lr_buckets) / lr_buckets
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, max_start, size=args.batch_size)
        batch = np.stack([raw[s : s + args.seq_len + 1] for s in starts])
        x = torch.from_numpy(batch[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(batch[:, 1:].astype(np.int64)).to(device)

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                logits = model(x, qat=qat)
                loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        elif use_tpu_bf16:
            with make_tpu_ac():
                logits = model(x, qat=qat)
            loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
        else:
            logits = model(x, qat=qat)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if args.tpu:
                xla_sync()

        loss_acc = loss_acc + loss.detach().float()
        if step % log_every == 0 or step == args.steps:
            if args.tpu:
                xla_sync()
            denom = log_every if step % log_every == 0 else (step % log_every)
            avg_nat = float(loss_acc.item()) / denom
            avg_bpc = avg_nat / math.log(2.0)
            loss_acc.zero_()
            elapsed = time.time() - t0
            print(
                f"step {step:5d}/{args.steps} | qat={int(qat)} | lr={cur_lr:.2e} | "
                f"train_bpc={avg_bpc:.4f} | {elapsed:.1f}s",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            val_bpc = calibrate_and_export(
                model,
                raw,
                val_raw,
                args.seq_len,
                args.batch_size,
                max_start,
                rng,
                device,
                args.out,
                None,
                args.tpu,
            )
            extra = f" | val_bpc={val_bpc:.4f}" if val_bpc is not None else ""
            print(
                f"[ckpt step {step}] saved {args.out} ({os.path.getsize(args.out):,} B){extra}",
                flush=True,
            )

    val_bpc = calibrate_and_export(
        model,
        raw,
        val_raw,
        args.seq_len,
        args.batch_size,
        max_start,
        rng,
        device,
        args.out,
        args.parity_out,
        args.tpu,
    )
    if val_bpc is not None:
        print(f"Held-out QAT val_bpc (first 200 KB): {val_bpc:.4f}", flush=True)
    print(f"Exported quantized model to {args.out} ({os.path.getsize(args.out):,} bytes)", flush=True)
    if args.parity_out is not None:
        print(f"Exported parity test vectors to {args.parity_out}", flush=True)


if __name__ == "__main__":
    main()
