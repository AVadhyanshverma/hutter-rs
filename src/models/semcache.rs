//! Semantic Retrieval Cache (`SemCache`, inspired by `cmix-neif 2.0`).
//!
//! Indexes Transformer final hidden states via 32-bit SimHash LSH and retrieves
//! next-byte distributions from historically similar states via exact `i8` cosine similarity.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const V: usize = 256;
const LSH_BITS: usize = 32;

#[derive(Clone)]
struct CacheEntry {
    h_q: Vec<i8>,
    inv_norm: f32,
    next_byte: u8,
}

pub struct SemCache {
    d_model: usize,
    proj: Vec<f32>, // [LSH_BITS * d_model]
    ring: Vec<Option<CacheEntry>>,
    ring_cap: usize,
    ring_pos: usize,
    table1: Vec<[u32; 4]>, // stores entry_idx + 1 (0 = empty)
    table2: Vec<[u32; 4]>,
    mask: usize,

    // Pending state from current step to record once next_byte is observed
    cur_hq: Vec<i8>,
    cur_inv_norm: f32,
    cur_sig: u32,
    has_cur: bool,

    pub probs: [f32; V],
    pub log_probs: [f32; V],
    pub best_sim: f32,
}

impl SemCache {
    pub fn new(d_model: usize, log2_entries: u32) -> Self {
        let ring_cap = 1usize << log2_entries;
        let table_len = ring_cap;
        let mut rng = 0xCA7E_5EED_1234_9876u64;
        let mut proj = Vec::with_capacity(LSH_BITS * d_model);
        for _ in 0..(LSH_BITS * d_model) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (((rng >> 40) as f32) / 16777216.0) * 2.0 - 1.0;
            proj.push(u);
        }

        Self {
            d_model,
            proj,
            ring: vec![None; ring_cap],
            ring_cap,
            ring_pos: 0,
            table1: vec![[0; 4]; table_len],
            table2: vec![[0; 4]; table_len],
            mask: table_len - 1,
            cur_hq: vec![0; d_model],
            cur_inv_norm: 0.0,
            cur_sig: 0,
            has_cur: false,
            probs: [1.0 / V as f32; V],
            log_probs: [-(256.0f32.ln()); V],
            best_sim: 0.0,
        }
    }

    /// Query semantic cache for `hidden` (`d_model` floats) and compute `self.probs` + `self.log_probs`.
    pub fn query(&mut self, hidden: &[f32]) {
        let d = self.d_model;
        let mut max_abs = 1e-6f32;
        for &v in hidden {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let inv_s = 127.0 / max_abs;
        let mut norm_sq: i32 = 0;
        for i in 0..d {
            let q = (hidden[i] * inv_s).round_ties_even().clamp(-127.0, 127.0) as i8;
            self.cur_hq[i] = q;
            norm_sq += (q as i32) * (q as i32);
        }
        self.cur_inv_norm = if norm_sq > 0 {
            1.0 / (norm_sq as f32).sqrt()
        } else {
            0.0
        };

        let sig = compute_sig(hidden, &self.proj, d);
        self.cur_sig = sig;
        self.has_cur = true;

        let idx1 = (sig as usize) & self.mask;
        let idx2 = ((sig >> 16) ^ (sig << 5)) as usize & self.mask;

        const BASE_W: f32 = 1e-3;
        let mut hit_bytes = [0u8; 8];
        let mut hit_weights = [0.0f32; 8];
        let mut n_hits = 0usize;
        let mut total_w = (V as f32) * BASE_W;
        let mut best = 0.0f32;

        let b1 = self.table1[idx1];
        let b2 = self.table2[idx2];
        let mut checked = [0u32; 8];
        let mut n_checked = 0usize;

        for &raw_id in b1.iter().chain(b2.iter()) {
            if raw_id == 0 || checked[..n_checked].contains(&raw_id) {
                continue;
            }
            checked[n_checked] = raw_id;
            n_checked += 1;

            if let Some(ref entry) = self.ring[(raw_id as usize) - 1] {
                let mut dot: i32 = 0;
                for i in 0..d {
                    dot += (self.cur_hq[i] as i32) * (entry.h_q[i] as i32);
                }
                let sim = (dot as f32) * self.cur_inv_norm * entry.inv_norm;
                if sim > best {
                    best = sim;
                }
                if sim > 0.65 {
                    let w = ((sim - 0.65) * 12.0).min(12.0).exp();
                    let nb = entry.next_byte;
                    total_w += w;
                    if let Some(pos) = hit_bytes[..n_hits].iter().position(|&x| x == nb) {
                        hit_weights[pos] += w;
                    } else {
                        hit_bytes[n_hits] = nb;
                        hit_weights[n_hits] = BASE_W + w;
                        n_hits += 1;
                    }
                }
            }
        }

        self.best_sim = best;
        let inv_t = 1.0 / total_w;
        let base_p = (BASE_W * inv_t).max(1e-7);
        let base_lp = base_p.ln();
        self.probs.fill(base_p);
        self.log_probs.fill(base_lp);
        for k in 0..n_hits {
            let b = hit_bytes[k] as usize;
            let p = (hit_weights[k] * inv_t).max(1e-7);
            self.probs[b] = p;
            self.log_probs[b] = p.ln();
        }
    }

    /// Record the previous queried hidden state together with observed `next_byte`.
    pub fn record(&mut self, next_byte: u8) {
        if !self.has_cur {
            return;
        }
        let slot = self.ring_pos;
        self.ring[slot] = Some(CacheEntry {
            h_q: self.cur_hq.clone(),
            inv_norm: self.cur_inv_norm,
            next_byte,
        });
        let raw_id = (slot + 1) as u32;
        self.ring_pos = (slot + 1) % self.ring_cap;

        let idx1 = (self.cur_sig as usize) & self.mask;
        let idx2 = ((self.cur_sig >> 16) ^ (self.cur_sig << 5)) as usize & self.mask;

        let b1 = &mut self.table1[idx1];
        b1[3] = b1[2];
        b1[2] = b1[1];
        b1[1] = b1[0];
        b1[0] = raw_id;

        let b2 = &mut self.table2[idx2];
        b2[3] = b2[2];
        b2[2] = b2[1];
        b2[1] = b2[0];
        b2[0] = raw_id;
    }
}

#[inline(always)]
fn compute_sig(hidden: &[f32], proj: &[f32], d: usize) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        if d % 8 == 0 {
            return compute_sig_avx2(hidden, proj, d);
        }
    }
    let mut sig = 0u32;
    for b in 0..LSH_BITS {
        let row = &proj[b * d..(b + 1) * d];
        let mut dot = 0.0f32;
        for i in 0..d {
            dot += hidden[i] * row[i];
        }
        if dot >= 0.0 {
            sig |= 1u32 << b;
        }
    }
    sig
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_sig_avx2(hidden: &[f32], proj: &[f32], d: usize) -> u32 {
    let d8 = d / 8;
    let hp = hidden.as_ptr();
    let pp = proj.as_ptr();
    let mut sig = 0u32;
    for b in 0..LSH_BITS {
        let rp = pp.add(b * d);
        let mut a = _mm256_setzero_ps();
        for c in 0..d8 {
            let off = c * 8;
            a = _mm256_fmadd_ps(_mm256_loadu_ps(hp.add(off)), _mm256_loadu_ps(rp.add(off)), a);
        }
        let hi = _mm256_extractf128_ps(a, 1);
        let lo = _mm256_castps256_ps128(a);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        if _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) >= 0.0 {
            sig |= 1u32 << b;
        }
    }
    sig
}
