//! Quantized `HTFW0001` Byte-Level Transformer with portable AVX2 `int8 x int4` kernels.
//!
//! Matches `py_train/train_transformer.py` QAT math bit-near-identically and runs
//! deterministically on a single CPU core (portable `x86-64-v3`).

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const MAGIC: &[u8; 8] = b"HTFW0001";
const RMS_EPS: f32 = 1.1920928955078125e-07;

#[derive(Clone)]
struct QuantMatrix {
    out_dim: usize,
    in_dim: usize,
    scales: Vec<f32>,
    q_i8: Vec<i8>, // unpacked [-7..=7] weights, row-major [out_dim * in_dim]
}

impl QuantMatrix {
    fn read_from<R: Read>(r: &mut R, out_dim: usize, in_dim: usize) -> io::Result<Self> {
        if in_dim % 2 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "in_dim must be even",
            ));
        }
        let mut scale_bytes = vec![0u8; out_dim * 4];
        r.read_exact(&mut scale_bytes)?;
        let mut scales = Vec::with_capacity(out_dim);
        for chunk in scale_bytes.chunks_exact(4) {
            scales.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }

        let packed_len = out_dim * (in_dim / 2);
        let mut packed = vec![0u8; packed_len];
        r.read_exact(&mut packed)?;

        let mut q_i8 = Vec::with_capacity(out_dim * in_dim);
        for &byte in &packed {
            let q0 = ((byte & 0x0F) as i8) - 7;
            let q1 = (((byte >> 4) & 0x0F) as i8) - 7;
            q_i8.push(q0);
            q_i8.push(q1);
        }

        Ok(Self {
            out_dim,
            in_dim,
            scales,
            q_i8,
        })
    }

    #[inline(always)]
    fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        let s = self.scales[row];
        let base = row * self.in_dim;
        for i in 0..self.in_dim {
            dst[i] = (self.q_i8[base + i] as f32) * s;
        }
    }
}

struct QLinear {
    act_scale: f32,
    mat: QuantMatrix,
}

impl QLinear {
    fn read_from<R: Read>(r: &mut R, out_dim: usize, in_dim: usize) -> io::Result<Self> {
        let mut sb = [0u8; 4];
        r.read_exact(&mut sb)?;
        let act_scale = f32::from_le_bytes(sb);
        let mat = QuantMatrix::read_from(r, out_dim, in_dim)?;
        Ok(Self { act_scale, mat })
    }

    fn forward(&self, x: &[f32], q_buf: &mut [i8], out: &mut [f32]) {
        let in_dim = self.mat.in_dim;
        let out_dim = self.mat.out_dim;
        let inv_s = 1.0 / self.act_scale;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            quantize_i8_avx2(&x[..in_dim], inv_s, &mut q_buf[..in_dim]);
            qmatvec_avx2(
                &q_buf[..in_dim],
                &self.mat.q_i8,
                &self.mat.scales,
                self.act_scale,
                out_dim,
                in_dim,
                out,
            );
            return;
        }

        #[allow(unreachable_code)]
        {
            for i in 0..in_dim {
                q_buf[i] = (x[i] * inv_s).round_ties_even().clamp(-128.0, 127.0) as i8;
            }
            qmatvec_scalar(
                &q_buf[..in_dim],
                &self.mat.q_i8,
                &self.mat.scales,
                self.act_scale,
                out_dim,
                in_dim,
                out,
            );
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_i8_avx2(x: &[f32], inv_s: f32, q_buf: &mut [i8]) {
    let n = x.len();
    let chunks = n / 8;
    let v_inv = _mm256_set1_ps(inv_s);
    let v_min = _mm256_set1_ps(-128.0);
    let v_max = _mm256_set1_ps(127.0);
    for c in 0..chunks {
        let off = c * 8;
        let vx = _mm256_loadu_ps(x.as_ptr().add(off));
        let scaled = _mm256_mul_ps(vx, v_inv);
        let clamped = _mm256_min_ps(_mm256_max_ps(scaled, v_min), v_max);
        let vi = _mm256_cvtps_epi32(clamped);
        let lo = _mm256_castsi256_si128(vi);
        let hi = _mm256_extracti128_si256(vi, 1);
        let p16 = _mm_packs_epi32(lo, hi);
        let p8 = _mm_packs_epi16(p16, p16);
        std::ptr::write_unaligned(
            q_buf.as_mut_ptr().add(off) as *mut i64,
            _mm_cvtsi128_si64(p8),
        );
    }
    for i in (chunks * 8)..n {
        q_buf[i] = (x[i] * inv_s).round_ties_even().clamp(-128.0, 127.0) as i8;
    }
}

#[inline(always)]
fn qmatvec_scalar(
    qx: &[i8],
    qw: &[i8],
    w_scales: &[f32],
    act_scale: f32,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    for o in 0..out_dim {
        let row = &qw[o * in_dim..(o + 1) * in_dim];
        let mut acc: i32 = 0;
        for i in 0..in_dim {
            acc += (qx[i] as i32) * (row[i] as i32);
        }
        out[o] = (acc as f32) * act_scale * w_scales[o];
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn qmatvec_avx2(
    qx: &[i8],
    qw: &[i8],
    w_scales: &[f32],
    act_scale: f32,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    let ones16 = _mm256_set1_epi16(1);
    let v_act = _mm_set1_ps(act_scale);
    let chunks = in_dim / 32;
    let tail_start = chunks * 32;
    let qx_ptr = qx.as_ptr();
    let qw_ptr = qw.as_ptr();

    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = qw_ptr.add(o * in_dim);
        let r1 = r0.add(in_dim);
        let r2 = r1.add(in_dim);
        let r3 = r2.add(in_dim);

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let mut c = 0usize;
        while c < chunks {
            let off = c * 32;
            let vx = _mm256_loadu_si256(qx_ptr.add(off) as *const __m256i);
            let abs_x = _mm256_abs_epi8(vx);

            let s0 = _mm256_sign_epi8(_mm256_loadu_si256(r0.add(off) as *const __m256i), vx);
            let s1 = _mm256_sign_epi8(_mm256_loadu_si256(r1.add(off) as *const __m256i), vx);
            let s2 = _mm256_sign_epi8(_mm256_loadu_si256(r2.add(off) as *const __m256i), vx);
            let s3 = _mm256_sign_epi8(_mm256_loadu_si256(r3.add(off) as *const __m256i), vx);

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(abs_x, s0), ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(abs_x, s1), ones16));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(abs_x, s2), ones16));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(abs_x, s3), ones16));
            c += 1;
        }

        let h01 = _mm256_hadd_epi32(acc0, acc1);
        let h23 = _mm256_hadd_epi32(acc2, acc3);
        let sum4 = _mm256_hadd_epi32(h01, h23);
        let lo = _mm256_castsi256_si128(sum4);
        let hi = _mm256_extracti128_si256(sum4, 1);
        let mut dots = _mm_add_epi32(lo, hi);

        if tail_start < in_dim {
            let mut t_arr = [0i32; 4];
            for i in tail_start..in_dim {
                let x_v = *qx_ptr.add(i) as i32;
                t_arr[0] += x_v * (*r0.add(i) as i32);
                t_arr[1] += x_v * (*r1.add(i) as i32);
                t_arr[2] += x_v * (*r2.add(i) as i32);
                t_arr[3] += x_v * (*r3.add(i) as i32);
            }
            dots = _mm_add_epi32(dots, _mm_loadu_si128(t_arr.as_ptr() as *const __m128i));
        }

        let f_dots = _mm_cvtepi32_ps(dots);
        let ws = _mm_loadu_ps(w_scales.as_ptr().add(o));
        let res = _mm_mul_ps(f_dots, _mm_mul_ps(v_act, ws));
        _mm_storeu_ps(out.as_mut_ptr().add(o), res);
        o += 4;
    }

    while o < out_dim {
        let row_ptr = qw_ptr.add(o * in_dim);
        let mut acc = _mm256_setzero_si256();
        for c in 0..chunks {
            let off = c * 32;
            let vx = _mm256_loadu_si256(qx_ptr.add(off) as *const __m256i);
            let vw = _mm256_loadu_si256(row_ptr.add(off) as *const __m256i);
            let abs_x = _mm256_abs_epi8(vx);
            let sgn_w = _mm256_sign_epi8(vw, vx);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(abs_x, sgn_w), ones16));
        }
        let hi = _mm256_extracti128_si256(acc, 1);
        let lo = _mm256_castsi256_si128(acc);
        let sum128 = _mm_add_epi32(lo, hi);
        let shuf = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
        let sum64 = _mm_add_epi32(sum128, shuf);
        let shuf2 = _mm_shuffle_epi32(sum64, 0b10_11_00_01);
        let mut dot = _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2));
        for i in tail_start..in_dim {
            dot += (*qx_ptr.add(i) as i32) * (*row_ptr.add(i) as i32);
        }
        out[o] = (dot as f32) * act_scale * w_scales[o];
        o += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp8_avx2(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(-88.0));
    let log2e = _mm256_set1_ps(1.4426950408889634f32);
    let ln2_hi = _mm256_set1_ps(0.693145751953125f32);
    let ln2_lo = _mm256_set1_ps(1.4286068203094172e-6f32);
    let n_f = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(n_f, ln2_lo, _mm256_fnmadd_ps(n_f, ln2_hi, x));

    let c1 = _mm256_set1_ps(1.0f32);
    let c2 = _mm256_set1_ps(0.5f32);
    let c3 = _mm256_set1_ps(0.16666667f32);
    let c4 = _mm256_set1_ps(0.041666668f32);
    let c5 = _mm256_set1_ps(0.008333334f32);

    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c1);

    let n_i = _mm256_cvtps_epi32(n_f);
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n_i, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2)
}

#[inline(always)]
fn rms_norm_into(x: &[f32], out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0f32 / ((sum_sq / (x.len() as f32)) + RMS_EPS).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv;
    }
}

struct Layer {
    wqkv: QLinear,
    wo: QLinear,
    wup: QLinear,
    wdown: QLinear,
    k_ring: Vec<f32>,
    v_ring: Vec<f32>,
    ring_head: usize,
    ring_len: usize,
}

impl Layer {
    fn reset(&mut self) {
        self.ring_head = 0;
        self.ring_len = 0;
    }
}

pub struct ByteTransformer {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_head: usize,
    pub d_mlp: usize,
    pub window_size: usize,
    pub rope_base: f32,
    pub logit_softcap: f32,

    tok_emb: QuantMatrix,
    layers: Vec<Layer>,
    lm_head: QLinear,
    inv_freqs: Vec<f32>,

    // Scratch buffers (zero allocations during streaming inference)
    x: Vec<f32>,
    x_norm: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    q_buf: Vec<i8>,
    scores: Vec<f32>,
    logits: Vec<f32>,
    pos: usize,

    pub last_hidden: Vec<f32>,
    pub probs: [f32; 256],
    pub log_probs: [f32; 256],
}

fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

impl ByteTransformer {
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid HTFW magic header",
            ));
        }

        let vocab_size = read_u32_le(&mut f)? as usize;
        let d_model = read_u32_le(&mut f)? as usize;
        let n_layers = read_u32_le(&mut f)? as usize;
        let n_heads = read_u32_le(&mut f)? as usize;
        let d_mlp = read_u32_le(&mut f)? as usize;
        let window_size = read_u32_le(&mut f)? as usize;
        let rope_base = read_u32_le(&mut f)? as f32;
        let logit_softcap = (read_u32_le(&mut f)? as f32) / 100.0;

        if vocab_size != 256 || d_model % n_heads != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported model dimensions",
            ));
        }
        let d_head = d_model / n_heads;

        let tok_emb = QuantMatrix::read_from(&mut f, vocab_size, d_model)?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let wqkv = QLinear::read_from(&mut f, 3 * d_model, d_model)?;
            let wo = QLinear::read_from(&mut f, d_model, d_model)?;
            let wup = QLinear::read_from(&mut f, d_mlp, d_model)?;
            let wdown = QLinear::read_from(&mut f, d_model, d_mlp)?;
            layers.push(Layer {
                wqkv,
                wo,
                wup,
                wdown,
                k_ring: vec![0.0; window_size * d_model],
                v_ring: vec![0.0; window_size * d_model],
                ring_head: 0,
                ring_len: 0,
            });
        }
        let lm_head = QLinear::read_from(&mut f, vocab_size, d_model)?;

        let d2 = d_head / 2;
        let mut inv_freqs = Vec::with_capacity(d2);
        for k in 0..d2 {
            inv_freqs.push(1.0 / rope_base.powf((2 * k) as f32 / (d_head as f32)));
        }

        let max_in = d_model.max(d_mlp);
        Ok(Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            d_head,
            d_mlp,
            window_size,
            rope_base,
            logit_softcap,
            tok_emb,
            layers,
            lm_head,
            inv_freqs,
            x: vec![0.0; d_model],
            x_norm: vec![0.0; d_model],
            qkv: vec![0.0; 3 * d_model],
            attn_out: vec![0.0; d_model],
            proj_out: vec![0.0; d_model],
            mlp_up: vec![0.0; d_mlp],
            mlp_down: vec![0.0; d_model],
            q_buf: vec![0; max_in],
            scores: vec![0.0; window_size],
            logits: vec![0.0; vocab_size],
            pos: 0,
            last_hidden: vec![0.0; d_model],
            probs: [1.0 / 256.0; 256],
            log_probs: [-(256.0f32.ln()); 256],
        })
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
        self.pos = 0;
        self.probs = [1.0 / 256.0; 256];
        self.log_probs = [-(256.0f32.ln()); 256];
    }

    /// Run one autoregressive streaming step for `token` and return `&[f32; 256]` logits slice.
    pub fn step_raw_logits(&mut self, token: u8) -> &[f32] {
        let d = self.d_model;
        let nh = self.n_heads;
        let dh = self.d_head;
        let d2 = dh / 2;
        let w = self.window_size;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        let pos_f = self.pos as f32;

        // 1. Token embedding + initial RMSNorm
        self.tok_emb.dequant_row(token as usize, &mut self.x_norm);
        rms_norm_into(&self.x_norm, &mut self.x);

        // Precompute RoPE cos/sin for current position
        let mut cos_v = [0.0f32; 64];
        let mut sin_v = [0.0f32; 64];
        debug_assert!(d2 <= 64);
        for k in 0..d2 {
            let ang = pos_f * self.inv_freqs[k];
            cos_v[k] = ang.cos();
            sin_v[k] = ang.sin();
        }

        // 2. Transformer blocks
        for layer in &mut self.layers {
            rms_norm_into(&self.x, &mut self.x_norm);
            layer.wqkv.forward(&self.x_norm, &mut self.q_buf, &mut self.qkv);

            let (q_slice, rest) = self.qkv.split_at_mut(d);
            let (k_slice, rest2) = rest.split_at_mut(d);
            let v_slice = &rest2[..d];

            // Per-head Q/K RMSNorm + RoPE
            for h in 0..nh {
                let off = h * dh;
                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for i in 0..dh {
                    q_sq += q_slice[off + i] * q_slice[off + i];
                    k_sq += k_slice[off + i] * k_slice[off + i];
                }
                let q_inv = 1.0f32 / (q_sq / (dh as f32) + RMS_EPS).sqrt();
                let k_inv = 1.0f32 / (k_sq / (dh as f32) + RMS_EPS).sqrt();
                for k in 0..d2 {
                    let q1 = q_slice[off + k] * q_inv;
                    let q2 = q_slice[off + k + d2] * q_inv;
                    q_slice[off + k] = q1 * cos_v[k] - q2 * sin_v[k];
                    q_slice[off + k + d2] = q2 * cos_v[k] + q1 * sin_v[k];

                    let k1 = k_slice[off + k] * k_inv;
                    let k2 = k_slice[off + k + d2] * k_inv;
                    k_slice[off + k] = k1 * cos_v[k] - k2 * sin_v[k];
                    k_slice[off + k + d2] = k2 * cos_v[k] + k1 * sin_v[k];
                }
            }

            // Push current K, V into head-major sliding ring buffer [h * (w * dh) + slot * dh]
            let slot = layer.ring_head;
            let head_stride = w * dh;
            for h in 0..nh {
                let src_off = h * dh;
                let dst_off = h * head_stride + slot * dh;
                layer.k_ring[dst_off..dst_off + dh].copy_from_slice(&k_slice[src_off..src_off + dh]);
                layer.v_ring[dst_off..dst_off + dh].copy_from_slice(&v_slice[src_off..src_off + dh]);
            }
            layer.ring_head = (slot + 1) % w;
            if layer.ring_len < w {
                layer.ring_len += 1;
            }

            // Causal sliding-window attention across `ring_len` valid slots
            let rlen = layer.ring_len;
            self.attn_out.fill(0.0);
            for h in 0..nh {
                let h_off = h * dh;
                let ring_off = h * head_stride;
                let qh = &q_slice[h_off..h_off + dh];
                let k_h = &layer.k_ring[ring_off..ring_off + rlen * dh];
                let v_h = &layer.v_ring[ring_off..ring_off + rlen * dh];
                let out_h = &mut self.attn_out[h_off..h_off + dh];
                attend_head(
                    qh,
                    k_h,
                    v_h,
                    rlen,
                    dh,
                    attn_scale,
                    &mut self.scores[..rlen],
                    out_h,
                );
            }

            layer.wo.forward(&self.attn_out, &mut self.q_buf, &mut self.proj_out);
            for i in 0..d {
                self.x[i] += self.proj_out[i];
            }

            // MLP block (RMSNorm -> wup -> ReLU^2 -> wdown -> residual)
            rms_norm_into(&self.x, &mut self.x_norm);
            layer.wup.forward(&self.x_norm, &mut self.q_buf, &mut self.mlp_up);
            for v in &mut self.mlp_up {
                let r = if *v > 0.0 { *v } else { 0.0 };
                *v = r * r;
            }
            layer.wdown.forward(&self.mlp_up, &mut self.q_buf, &mut self.mlp_down);
            for i in 0..d {
                self.x[i] += self.mlp_down[i];
            }
        }

        // 3. Final RMSNorm -> lm_head -> softcap -> probabilities & log_probs
        rms_norm_into(&self.x, &mut self.last_hidden);
        self.lm_head
            .forward(&self.last_hidden, &mut self.q_buf, &mut self.logits);
        softcap_and_softmax_256(
            &mut self.logits,
            self.logit_softcap,
            &mut self.probs,
            &mut self.log_probs,
        );

        self.pos += 1;
        &self.logits
    }

    #[inline]
    pub fn on_byte_complete(&mut self, byte: u8) {
        self.step_raw_logits(byte);
    }
}

#[inline(always)]
fn attend_head(
    qh: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    rlen: usize,
    dh: usize,
    attn_scale: f32,
    scores: &mut [f32],
    out_h: &mut [f32],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        if dh == 24 {
            attend_head_dh24_avx2(qh, k_h, v_h, rlen, attn_scale, scores, out_h);
            return;
        } else if dh % 8 == 0 {
            attend_head_generic_avx2(qh, k_h, v_h, rlen, dh, attn_scale, scores, out_h);
            return;
        }
    }
    let mut max_s = f32::NEG_INFINITY;
    for t in 0..rlen {
        let k_t = &k_h[t * dh..(t + 1) * dh];
        let mut dot = 0.0f32;
        for i in 0..dh {
            dot += qh[i] * k_t[i];
        }
        let s = dot * attn_scale;
        scores[t] = s;
        if s > max_s {
            max_s = s;
        }
    }
    let mut sum_e = 0.0f32;
    for t in 0..rlen {
        let e = (scores[t] - max_s).exp();
        scores[t] = e;
        sum_e += e;
    }
    let inv_e = 1.0 / sum_e;
    for t in 0..rlen {
        let wt = scores[t] * inv_e;
        let v_t = &v_h[t * dh..(t + 1) * dh];
        for i in 0..dh {
            out_h[i] += wt * v_t[i];
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend_head_dh24_avx2(
    qh: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    rlen: usize,
    attn_scale: f32,
    scores: &mut [f32],
    out_h: &mut [f32],
) {
    let qp = qh.as_ptr();
    let q0 = _mm256_loadu_ps(qp);
    let q1 = _mm256_loadu_ps(qp.add(8));
    let q2 = _mm256_loadu_ps(qp.add(16));

    let mut max_s = f32::NEG_INFINITY;
    let kp_base = k_h.as_ptr();
    for t in 0..rlen {
        let kp = kp_base.add(t * 24);
        let mut a = _mm256_mul_ps(q0, _mm256_loadu_ps(kp));
        a = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp.add(8)), a);
        a = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kp.add(16)), a);
        let s = hsum_ps_avx2(a) * attn_scale;
        *scores.get_unchecked_mut(t) = s;
        if s > max_s {
            max_s = s;
        }
    }

    let chunks = rlen / 8;
    let v_max = _mm256_set1_ps(max_s);
    let mut v_sum = _mm256_setzero_ps();
    let sp = scores.as_mut_ptr();
    for c in 0..chunks {
        let off = c * 8;
        let sv = _mm256_loadu_ps(sp.add(off));
        let ev = fast_exp8_avx2(_mm256_sub_ps(sv, v_max));
        _mm256_storeu_ps(sp.add(off), ev);
        v_sum = _mm256_add_ps(v_sum, ev);
    }
    let mut sum_e = hsum_ps_avx2(v_sum);
    for t in (chunks * 8)..rlen {
        let e = (*sp.add(t) - max_s).exp();
        *sp.add(t) = e;
        sum_e += e;
    }

    let inv_e = 1.0 / sum_e;
    let mut o0 = _mm256_setzero_ps();
    let mut o1 = _mm256_setzero_ps();
    let mut o2 = _mm256_setzero_ps();
    let vp_base = v_h.as_ptr();
    for t in 0..rlen {
        let wt = _mm256_set1_ps(*sp.add(t) * inv_e);
        let vp = vp_base.add(t * 24);
        o0 = _mm256_fmadd_ps(wt, _mm256_loadu_ps(vp), o0);
        o1 = _mm256_fmadd_ps(wt, _mm256_loadu_ps(vp.add(8)), o1);
        o2 = _mm256_fmadd_ps(wt, _mm256_loadu_ps(vp.add(16)), o2);
    }
    let op = out_h.as_mut_ptr();
    _mm256_storeu_ps(op, o0);
    _mm256_storeu_ps(op.add(8), o1);
    _mm256_storeu_ps(op.add(16), o2);
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend_head_generic_avx2(
    qh: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    rlen: usize,
    dh: usize,
    attn_scale: f32,
    scores: &mut [f32],
    out_h: &mut [f32],
) {
    let d8 = dh / 8;
    let qp = qh.as_ptr();
    let mut max_s = f32::NEG_INFINITY;
    for t in 0..rlen {
        let kp = k_h.as_ptr().add(t * dh);
        let mut a = _mm256_setzero_ps();
        for c in 0..d8 {
            let off = c * 8;
            a = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(off)), _mm256_loadu_ps(kp.add(off)), a);
        }
        let s = hsum_ps_avx2(a) * attn_scale;
        scores[t] = s;
        if s > max_s {
            max_s = s;
        }
    }
    let chunks = rlen / 8;
    let v_max = _mm256_set1_ps(max_s);
    let mut v_sum = _mm256_setzero_ps();
    let sp = scores.as_mut_ptr();
    for c in 0..chunks {
        let off = c * 8;
        let ev = fast_exp8_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(off)), v_max));
        _mm256_storeu_ps(sp.add(off), ev);
        v_sum = _mm256_add_ps(v_sum, ev);
    }
    let mut sum_e = hsum_ps_avx2(v_sum);
    for t in (chunks * 8)..rlen {
        let e = (*sp.add(t) - max_s).exp();
        *sp.add(t) = e;
        sum_e += e;
    }
    let inv_e = 1.0 / sum_e;
    let op = out_h.as_mut_ptr();
    for t in 0..rlen {
        let wt = _mm256_set1_ps(*sp.add(t) * inv_e);
        let vp = v_h.as_ptr().add(t * dh);
        for c in 0..d8 {
            let off = c * 8;
            let cur = _mm256_loadu_ps(op.add(off));
            _mm256_storeu_ps(op.add(off), _mm256_fmadd_ps(wt, _mm256_loadu_ps(vp.add(off)), cur));
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_tanh8_avx2(x: __m256) -> __m256 {
    let sign_mask = _mm256_set1_ps(-0.0);
    let v_sign = _mm256_and_ps(x, sign_mask);
    let abs_x = _mm256_min_ps(_mm256_andnot_ps(sign_mask, x), _mm256_set1_ps(10.0));
    let e = fast_exp8_avx2(_mm256_mul_ps(abs_x, _mm256_set1_ps(-2.0)));
    let one = _mm256_set1_ps(1.0);
    let mag = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    _mm256_or_ps(mag, v_sign)
}

#[inline(always)]
fn softcap_and_softmax_256(
    logits: &mut [f32],
    cap: f32,
    probs: &mut [f32; 256],
    log_probs: &mut [f32; 256],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        softcap_and_softmax_256_avx2(logits, cap, probs, log_probs);
        return;
    }
    #[allow(unreachable_code)]
    {
        let inv_cap = 1.0 / cap;
        let mut max_l = f32::NEG_INFINITY;
        for l in logits.iter_mut() {
            *l = cap * (*l * inv_cap).tanh();
            if *l > max_l {
                max_l = *l;
            }
        }
        softmax_256(logits, max_l, probs, log_probs);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn softcap_and_softmax_256_avx2(
    logits: &mut [f32],
    cap: f32,
    probs: &mut [f32; 256],
    log_probs: &mut [f32; 256],
) {
    let v_cap = _mm256_set1_ps(cap);
    let v_inv_cap = _mm256_set1_ps(1.0 / cap);
    let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);
    let lp = logits.as_mut_ptr();
    for c in 0..32 {
        let off = c * 8;
        let z = _mm256_mul_ps(v_cap, fast_tanh8_avx2(_mm256_mul_ps(_mm256_loadu_ps(lp.add(off)), v_inv_cap)));
        _mm256_storeu_ps(lp.add(off), z);
        v_max = _mm256_max_ps(v_max, z);
    }
    let m128 = _mm_max_ps(_mm256_castps256_ps128(v_max), _mm256_extractf128_ps(v_max, 1));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
    let max_l = _mm_cvtss_f32(m32);
    softmax_256_avx2(logits, max_l, probs, log_probs);
}

#[inline(always)]
fn softmax_256(logits: &[f32], max_l: f32, probs: &mut [f32; 256], log_probs: &mut [f32; 256]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        softmax_256_avx2(logits, max_l, probs, log_probs);
        return;
    }
    #[allow(unreachable_code)]
    {
        let mut sum_exp = 0.0f32;
        for i in 0..256 {
            let d = (logits[i] - max_l).clamp(-30.0, 0.0);
            let e = d.exp();
            probs[i] = e;
            log_probs[i] = d;
            sum_exp += e;
        }
        let inv_s = 1.0 / sum_exp;
        let lse = sum_exp.ln();
        for i in 0..256 {
            probs[i] = (probs[i] * inv_s).max(1e-7);
            log_probs[i] = (log_probs[i] - lse).max(-16.118095);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_256_avx2(
    logits: &[f32],
    max_l: f32,
    probs: &mut [f32; 256],
    log_probs: &mut [f32; 256],
) {
    let v_max = _mm256_set1_ps(max_l);
    let v_floor = _mm256_set1_ps(-30.0);
    let v_zero = _mm256_setzero_ps();
    let mut v_sum = _mm256_setzero_ps();
    let lp = logits.as_ptr();
    let pp = probs.as_mut_ptr();
    let lpp = log_probs.as_mut_ptr();

    for c in 0..32 {
        let off = c * 8;
        let d = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_loadu_ps(lp.add(off)), v_max), v_zero), v_floor);
        _mm256_storeu_ps(lpp.add(off), d);
        let e = fast_exp8_avx2(d);
        _mm256_storeu_ps(pp.add(off), e);
        v_sum = _mm256_add_ps(v_sum, e);
    }
    let sum_exp = hsum_ps_avx2(v_sum);
    let v_inv = _mm256_set1_ps(1.0 / sum_exp);
    let v_lse = _mm256_set1_ps(sum_exp.ln());
    let v_pmin = _mm256_set1_ps(1e-7);
    let v_lmin = _mm256_set1_ps(-16.118095);
    for c in 0..32 {
        let off = c * 8;
        let p = _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(pp.add(off)), v_inv), v_pmin);
        let lg = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(lpp.add(off)), v_lse), v_lmin);
        _mm256_storeu_ps(pp.add(off), p);
        _mm256_storeu_ps(lpp.add(off), lg);
    }
}
