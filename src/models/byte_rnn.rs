//! Online Byte-Level LSTM (`ByteLstm`) trained via chunked truncated BPTT + Adam.
//!
//! Zero saved weights: starts from a deterministic seeded initialization and learns
//! sequentially over the byte stream during both compression and decompression.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const H: usize = 64; // hidden & embedding width (8 AVX2 lanes)
const V: usize = 256; // byte vocabulary
const HORIZON: usize = 32; // truncated BPTT window

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-15.0, 15.0)).exp())
}

#[inline(always)]
fn clamp_grad(g: f32) -> f32 {
    g.clamp(-5.0, 5.0)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp8_avx2(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(-88.0));
    let log2e = _mm256_set1_ps(1.4426950408889634f32);
    let ln2_hi = _mm256_set1_ps(0.693145751953125f32);
    let ln2_lo = _mm256_set1_ps(1.4286068203094172e-6f32);
    let n_f = _mm256_round_ps(
        _mm256_mul_ps(x, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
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
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(n_i, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2)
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_sigmoid8_avx2(x: __m256) -> __m256 {
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-15.0)), _mm256_set1_ps(15.0));
    let e = fast_exp8_avx2(_mm256_sub_ps(_mm256_setzero_ps(), xc));
    let one = _mm256_set1_ps(1.0);
    _mm256_div_ps(one, _mm256_add_ps(one, e))
}

#[derive(Clone)]
struct StepCache {
    prev_byte: u8,
    prev_byte2: u8,
    h_prev: [f32; H],
    c_prev: [f32; H],
    i_gate: [f32; H],
    f_gate: [f32; H],
    g_gate: [f32; H],
    o_gate: [f32; H],
    tanh_c: [f32; H],
    h_cur: [f32; H],
    probs: [f32; V],
}

impl Default for StepCache {
    fn default() -> Self {
        Self {
            prev_byte: 0,
            prev_byte2: 0,
            h_prev: [0.0; H],
            c_prev: [0.0; H],
            i_gate: [0.0; H],
            f_gate: [0.0; H],
            g_gate: [0.0; H],
            o_gate: [0.0; H],
            tanh_c: [0.0; H],
            h_cur: [0.0; H],
            probs: [1.0 / V as f32; V],
        }
    }
}

struct AdamTensor {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
}

impl AdamTensor {
    fn new_init(len: usize, scale: f32, rng: &mut u64) -> Self {
        let mut w = Vec::with_capacity(len);
        for _ in 0..len {
            *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Uniform in [-scale, +scale]
            let u = (((*rng >> 40) as f32) / 16777216.0) * 2.0 - 1.0;
            w.push(u * scale);
        }
        Self {
            w,
            m: vec![0.0; len],
            v: vec![0.0; len],
            g: vec![0.0; len],
        }
    }

    fn new_const(len: usize, val: f32) -> Self {
        Self {
            w: vec![val; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
            g: vec![0.0; len],
        }
    }

    #[inline]
    fn step_adam(&mut self, lr: f32, b1_corr: f32, b2_corr: f32) {
        let len = self.w.len();
        self.step_adam_range(0, len, lr, b1_corr, b2_corr);
    }

    #[inline]
    fn step_adam_range(&mut self, start: usize, end: usize, lr: f32, b1_corr: f32, b2_corr: f32) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            step_adam_avx2(
                &mut self.w[start..end],
                &mut self.m[start..end],
                &mut self.v[start..end],
                &mut self.g[start..end],
                lr,
                b1_corr,
                b2_corr,
            );
            return;
        }
        #[allow(unreachable_code)]
        {
            const BETA1: f32 = 0.9;
            const BETA2: f32 = 0.999;
            const EPS: f32 = 1e-8;
            for i in start..end {
                let grad = clamp_grad(self.g[i]);
                self.g[i] = 0.0;
                self.m[i] = BETA1 * self.m[i] + (1.0 - BETA1) * grad;
                self.v[i] = BETA2 * self.v[i] + (1.0 - BETA2) * grad * grad;
                let m_hat = self.m[i] * b1_corr;
                let v_hat = self.v[i] * b2_corr;
                self.w[i] -= lr * m_hat / (v_hat.sqrt() + EPS);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn step_adam_avx2(
    w: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    g: &mut [f32],
    lr: f32,
    b1_corr: f32,
    b2_corr: f32,
) {
    let n = w.len();
    let chunks = n / 8;
    let v_b1 = _mm256_set1_ps(0.9);
    let v_1mb1 = _mm256_set1_ps(0.1);
    let v_b2 = _mm256_set1_ps(0.999);
    let v_1mb2 = _mm256_set1_ps(0.001);
    let v_gmin = _mm256_set1_ps(-5.0);
    let v_gmax = _mm256_set1_ps(5.0);
    let v_zero = _mm256_setzero_ps();
    let v_lr_b1 = _mm256_set1_ps(lr * b1_corr);
    let v_b2c = _mm256_set1_ps(b2_corr);
    let v_eps = _mm256_set1_ps(1e-8);

    let wp = w.as_mut_ptr();
    let mp = m.as_mut_ptr();
    let vp = v.as_mut_ptr();
    let gp = g.as_mut_ptr();

    for c in 0..chunks {
        let off = c * 8;
        let gr = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(gp.add(off)), v_gmin), v_gmax);
        _mm256_storeu_ps(gp.add(off), v_zero);

        let m_new = _mm256_fmadd_ps(v_b1, _mm256_loadu_ps(mp.add(off)), _mm256_mul_ps(v_1mb1, gr));
        let v_new = _mm256_fmadd_ps(
            v_b2,
            _mm256_loadu_ps(vp.add(off)),
            _mm256_mul_ps(v_1mb2, _mm256_mul_ps(gr, gr)),
        );
        _mm256_storeu_ps(mp.add(off), m_new);
        _mm256_storeu_ps(vp.add(off), v_new);

        let denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(v_new, v_b2c)), v_eps);
        let step = _mm256_div_ps(_mm256_mul_ps(v_lr_b1, m_new), denom);
        let w_new = _mm256_sub_ps(_mm256_loadu_ps(wp.add(off)), step);
        _mm256_storeu_ps(wp.add(off), w_new);
    }

    for i in (chunks * 8)..n {
        let grad = clamp_grad(*gp.add(i));
        *gp.add(i) = 0.0;
        let mn = 0.9 * (*mp.add(i)) + 0.1 * grad;
        let vn = 0.999 * (*vp.add(i)) + 0.001 * grad * grad;
        *mp.add(i) = mn;
        *vp.add(i) = vn;
        *wp.add(i) -= lr * (mn * b1_corr) / ((vn * b2_corr).sqrt() + 1e-8);
    }
}

pub struct ByteLstm {
    // Direct gate embeddings for b[-1] and b[-2] (zero extra matmul FLOPs!) + recurrent W_h
    e_gates: AdamTensor,  // [V * 4 * H]
    e2_gates: AdamTensor, // [V * 4 * H]
    w_h: AdamTensor,      // [4 * H * H]
    b_gates: AdamTensor,  // [4 * H]
    w_out: AdamTensor,    // [V * H]
    b_out: AdamTensor,    // [V]

    e_touched: [u64; 4],
    e2_touched: [u64; 4],
    e_steps: [u32; V],
    e2_steps: [u32; V],

    h: [f32; H],
    c: [f32; H],
    prev_byte: u8,
    prev_byte2: u8,

    history: Vec<StepCache>,
    targets: [u8; HORIZON],
    pos: usize,
    adam_step: u64,
    lr: f32,

    /// Current predicted probability distribution over next byte.
    pub probs: [f32; V],
    pub log_probs: [f32; V],
}

impl ByteLstm {
    pub fn new(lr: f32) -> Self {
        let mut rng = 0x5EED_CAFE_BABE_1234u64;
        let gate_scale = (1.0 / (H as f32)).sqrt() * 0.5;
        let out_scale = (1.0 / (H as f32)).sqrt() * 0.25;

        let e_gates = AdamTensor::new_init(V * 4 * H, gate_scale, &mut rng);
        let e2_gates = AdamTensor::new_init(V * 4 * H, gate_scale * 0.5, &mut rng);
        let w_h = AdamTensor::new_init(4 * H * H, gate_scale, &mut rng);
        // Initialize forget gate bias (`H..2*H`) to +1.0 for better long-range memory
        let mut b_gates = AdamTensor::new_const(4 * H, 0.0);
        for val in &mut b_gates.w[H..2 * H] {
            *val = 1.0;
        }
        let w_out = AdamTensor::new_init(V * H, out_scale, &mut rng);
        let b_out = AdamTensor::new_const(V, 0.0);

        let mut lstm = Self {
            e_gates,
            e2_gates,
            w_h,
            b_gates,
            w_out,
            b_out,
            e_touched: [0; 4],
            e2_touched: [0; 4],
            e_steps: [0; V],
            e2_steps: [0; V],
            h: [0.0; H],
            c: [0.0; H],
            prev_byte: 0,
            prev_byte2: 0,
            history: vec![StepCache::default(); HORIZON],
            targets: [0; HORIZON],
            pos: 0,
            adam_step: 0,
            lr,
            probs: [1.0 / V as f32; V],
            log_probs: [-(256.0f32.ln()); V],
        };
        lstm.forward_step();
        lstm
    }

    #[inline(never)]
    fn forward_step(&mut self) {
        let emb_base = (self.prev_byte as usize) * (4 * H);
        let emb2_base = (self.prev_byte2 as usize) * (4 * H);

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            self.forward_step_avx2(emb_base, emb2_base);
            return;
        }

        #[allow(unreachable_code)]
        {
            let emb = &self.e_gates.w[emb_base..emb_base + 4 * H];
            let emb2 = &self.e2_gates.w[emb2_base..emb2_base + 4 * H];
            let mut pre = [0.0f32; 4 * H];
            for r in 0..(4 * H) {
                let mut sum = emb[r] + emb2[r] + self.b_gates.w[r];
                let row = &self.w_h.w[r * H..(r + 1) * H];
                for c_idx in 0..H {
                    sum += row[c_idx] * self.h[c_idx];
                }
                pre[r] = sum;
            }

            let slot = &mut self.history[self.pos];
            slot.prev_byte = self.prev_byte;
            slot.prev_byte2 = self.prev_byte2;
            slot.h_prev = self.h;
            slot.c_prev = self.c;

            for j in 0..H {
                let i_g = sigmoid(pre[j]);
                let f_g = sigmoid(pre[H + j]);
                let g_g = pre[2 * H + j].clamp(-10.0, 10.0).tanh();
                let o_g = sigmoid(pre[3 * H + j]);

                let c_new = f_g * self.c[j] + i_g * g_g;
                let tc = c_new.clamp(-10.0, 10.0).tanh();
                let h_new = o_g * tc;

                slot.i_gate[j] = i_g;
                slot.f_gate[j] = f_g;
                slot.g_gate[j] = g_g;
                slot.o_gate[j] = o_g;
                slot.tanh_c[j] = tc;
                slot.h_cur[j] = h_new;
                self.c[j] = c_new;
                self.h[j] = h_new;
            }

            let mut logits = [0.0f32; V];
            let mut max_logit = f32::NEG_INFINITY;
            for v in 0..V {
                let row = &self.w_out.w[v * H..(v + 1) * H];
                let mut sum = self.b_out.w[v];
                for j in 0..H {
                    sum += row[j] * self.h[j];
                }
                logits[v] = sum;
                if sum > max_logit {
                    max_logit = sum;
                }
            }

            let mut sum_exp = 0.0f32;
            for v in 0..V {
                let d = (logits[v] - max_logit).clamp(-30.0, 0.0);
                let e = d.exp();
                logits[v] = e;
                self.log_probs[v] = d;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            let lse = sum_exp.ln();
            for v in 0..V {
                let p = (logits[v] * inv_sum).max(1e-7);
                self.probs[v] = p;
                slot.probs[v] = p;
                self.log_probs[v] = (self.log_probs[v] - lse).max(-16.118095);
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_step_avx2(&mut self, emb_base: usize, emb2_base: usize) {
        let mut pre = [0.0f32; 4 * H];
        matvec_h64_avx2(
            &self.h,
            &self.w_h.w,
            &self.b_gates.w,
            Some((
                &self.e_gates.w[emb_base..emb_base + 4 * H],
                &self.e2_gates.w[emb2_base..emb2_base + 4 * H],
            )),
            &mut pre,
            4 * H,
        );

        let slot = &mut self.history[self.pos];
        slot.prev_byte = self.prev_byte;
        slot.prev_byte2 = self.prev_byte2;
        slot.h_prev = self.h;
        slot.c_prev = self.c;

        let pp = pre.as_ptr();
        let cp = self.c.as_mut_ptr();
        let hp = self.h.as_mut_ptr();
        for c_blk in 0..(H / 8) {
            let off = c_blk * 8;
            let ig = fast_sigmoid8_avx2(_mm256_loadu_ps(pp.add(off)));
            let fg = fast_sigmoid8_avx2(_mm256_loadu_ps(pp.add(H + off)));
            let gg = fast_tanh8_avx2(_mm256_loadu_ps(pp.add(2 * H + off)));
            let og = fast_sigmoid8_avx2(_mm256_loadu_ps(pp.add(3 * H + off)));

            let c_prev = _mm256_loadu_ps(cp.add(off));
            let c_new = _mm256_fmadd_ps(fg, c_prev, _mm256_mul_ps(ig, gg));
            let tc = fast_tanh8_avx2(c_new);
            let h_new = _mm256_mul_ps(og, tc);

            _mm256_storeu_ps(slot.i_gate.as_mut_ptr().add(off), ig);
            _mm256_storeu_ps(slot.f_gate.as_mut_ptr().add(off), fg);
            _mm256_storeu_ps(slot.g_gate.as_mut_ptr().add(off), gg);
            _mm256_storeu_ps(slot.o_gate.as_mut_ptr().add(off), og);
            _mm256_storeu_ps(slot.tanh_c.as_mut_ptr().add(off), tc);
            _mm256_storeu_ps(slot.h_cur.as_mut_ptr().add(off), h_new);
            _mm256_storeu_ps(cp.add(off), c_new);
            _mm256_storeu_ps(hp.add(off), h_new);
        }

        let mut logits = [0.0f32; V];
        matvec_h64_avx2(&self.h, &self.w_out.w, &self.b_out.w, None, &mut logits, V);

        let lp = logits.as_mut_ptr();
        let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);
        for c in 0..32 {
            v_max = _mm256_max_ps(v_max, _mm256_loadu_ps(lp.add(c * 8)));
        }
        // Horizontal max of 8 lanes
        let m128 = _mm_max_ps(_mm256_castps256_ps128(v_max), _mm256_extractf128_ps(v_max, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
        let v_max_b = _mm256_set1_ps(_mm_cvtss_f32(m32));

        let v_floor = _mm256_set1_ps(-30.0);
        let v_zero = _mm256_setzero_ps();
        let mut v_sum = _mm256_setzero_ps();
        let pp_out = self.probs.as_mut_ptr();
        let lpp_out = self.log_probs.as_mut_ptr();
        for c in 0..32 {
            let off = c * 8;
            let d = _mm256_max_ps(
                _mm256_min_ps(_mm256_sub_ps(_mm256_loadu_ps(lp.add(off)), v_max_b), v_zero),
                v_floor,
            );
            _mm256_storeu_ps(lpp_out.add(off), d);
            let e = fast_exp8_avx2(d);
            _mm256_storeu_ps(pp_out.add(off), e);
            v_sum = _mm256_add_ps(v_sum, e);
        }

        let sum_exp = hsum_ps_avx2(v_sum);
        let v_inv = _mm256_set1_ps(1.0 / sum_exp);
        let v_lse = _mm256_set1_ps(sum_exp.ln());
        let v_pmin = _mm256_set1_ps(1e-7);
        let v_lmin = _mm256_set1_ps(-16.118095);
        let sp_out = slot.probs.as_mut_ptr();
        for c in 0..32 {
            let off = c * 8;
            let p = _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(pp_out.add(off)), v_inv), v_pmin);
            let lg = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(lpp_out.add(off)), v_lse), v_lmin);
            _mm256_storeu_ps(pp_out.add(off), p);
            _mm256_storeu_ps(sp_out.add(off), p);
            _mm256_storeu_ps(lpp_out.add(off), lg);
        }
    }

    #[inline(never)]
    fn backward_horizon(&mut self) {
        let mut dh_next = [0.0f32; H];
        let mut dc_next = [0.0f32; H];
        let scale = 1.0 / (HORIZON as f32);

        for t in (0..HORIZON).rev() {
            let step = &self.history[t];
            let target = self.targets[t] as usize;

            let mut dh = dh_next;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            unsafe {
                bwd_mat_h64_avx2(
                    &step.probs,
                    Some(target),
                    scale,
                    &step.h_cur,
                    &self.w_out.w,
                    &mut self.b_out.g,
                    &mut self.w_out.g,
                    &mut dh,
                );
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
            for v in 0..V {
                let mut dl = step.probs[v];
                if v == target {
                    dl -= 1.0;
                }
                dl *= scale;
                self.b_out.g[v] += dl;
                let w_row = &self.w_out.w[v * H..(v + 1) * H];
                let g_row = &mut self.w_out.g[v * H..(v + 1) * H];
                for j in 0..H {
                    g_row[j] += dl * step.h_cur[j];
                    dh[j] += dl * w_row[j];
                }
            }

            let mut dpre = [0.0f32; 4 * H];
            for j in 0..H {
                let dh_j = clamp_grad(dh[j]);
                let o = step.o_gate[j];
                let tc = step.tanh_c[j];
                let i = step.i_gate[j];
                let f = step.f_gate[j];
                let g = step.g_gate[j];

                let do_raw = dh_j * tc * o * (1.0 - o);
                let dc = clamp_grad(dh_j * o * (1.0 - tc * tc) + dc_next[j]);
                let di_raw = dc * g * i * (1.0 - i);
                let df_raw = dc * step.c_prev[j] * f * (1.0 - f);
                let dg_raw = dc * i * (1.0 - g * g);

                dpre[j] = di_raw;
                dpre[H + j] = df_raw;
                dpre[2 * H + j] = dg_raw;
                dpre[3 * H + j] = do_raw;
                dc_next[j] = dc * f;
            }

            let pb = step.prev_byte as usize;
            let pb2 = step.prev_byte2 as usize;
            self.e_touched[pb >> 6] |= 1u64 << (pb & 63);
            self.e2_touched[pb2 >> 6] |= 1u64 << (pb2 & 63);
            let emb_base = pb * (4 * H);
            let emb2_base = pb2 * (4 * H);
            let emb_g = &mut self.e_gates.g[emb_base..emb_base + 4 * H];
            let emb2_g = &mut self.e2_gates.g[emb2_base..emb2_base + 4 * H];
            for r in 0..(4 * H) {
                let dp = dpre[r];
                self.b_gates.g[r] += dp;
                emb_g[r] += dp;
                emb2_g[r] += dp;
            }

            dh_next = [0.0; H];
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            unsafe {
                bwd_mat_h64_avx2(
                    &dpre,
                    None,
                    1.0,
                    &step.h_prev,
                    &self.w_h.w,
                    &mut self.b_gates.g[..0],
                    &mut self.w_h.g,
                    &mut dh_next,
                );
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
            for r in 0..(4 * H) {
                let dp = dpre[r];
                let w_row = &self.w_h.w[r * H..(r + 1) * H];
                let g_row = &mut self.w_h.g[r * H..(r + 1) * H];
                for j in 0..H {
                    g_row[j] += dp * step.h_prev[j];
                    dh_next[j] += dp * w_row[j];
                }
            }
        }

        self.adam_step += 1;
        let t_f = self.adam_step as f32;
        let b1_corr = 1.0 / (1.0 - 0.9f32.powf(t_f));
        let b2_corr = 1.0 / (1.0 - 0.999f32.powf(t_f));
        let eff_lr = self.lr / (1.0 + 2e-5 * t_f);

        for w_idx in 0..4 {
            let mut m1 = self.e_touched[w_idx];
            self.e_touched[w_idx] = 0;
            while m1 != 0 {
                let b = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                let row = (w_idx << 6) | b;
                self.e_steps[row] += 1;
                let rf = self.e_steps[row] as f32;
                let rb1 = 1.0 / (1.0 - 0.9f32.powf(rf));
                let rb2 = 1.0 / (1.0 - 0.999f32.powf(rf));
                let off = row * (4 * H);
                self.e_gates.step_adam_range(off, off + 4 * H, eff_lr, rb1, rb2);
            }

            let mut m2 = self.e2_touched[w_idx];
            self.e2_touched[w_idx] = 0;
            while m2 != 0 {
                let b = m2.trailing_zeros() as usize;
                m2 &= m2 - 1;
                let row = (w_idx << 6) | b;
                self.e2_steps[row] += 1;
                let rf = self.e2_steps[row] as f32;
                let rb1 = 1.0 / (1.0 - 0.9f32.powf(rf));
                let rb2 = 1.0 / (1.0 - 0.999f32.powf(rf));
                let off = row * (4 * H);
                self.e2_gates.step_adam_range(off, off + 4 * H, eff_lr, rb1, rb2);
            }
        }

        self.w_h.step_adam(eff_lr, b1_corr, b2_corr);
        self.b_gates.step_adam(eff_lr, b1_corr, b2_corr);
        self.w_out.step_adam(eff_lr, b1_corr, b2_corr);
        self.b_out.step_adam(eff_lr, b1_corr, b2_corr);
    }

    /// Observe completed `byte`, update BPTT if horizon reached, and compute next `probs`.
    #[inline]
    pub fn on_byte_complete(&mut self, byte: u8) {
        self.targets[self.pos] = byte;
        self.prev_byte2 = self.prev_byte;
        self.prev_byte = byte;
        self.pos += 1;
        if self.pos == HORIZON {
            self.backward_horizon();
            self.pos = 0;
        }
        self.forward_step();
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_h64_avx2(
    x: &[f32; H],
    w: &[f32],
    bias: &[f32],
    emb: Option<(&[f32], &[f32])>,
    out: &mut [f32],
    out_dim: usize,
) {
    let xp = x.as_ptr();
    let x0 = _mm256_loadu_ps(xp);
    let x1 = _mm256_loadu_ps(xp.add(8));
    let x2 = _mm256_loadu_ps(xp.add(16));
    let x3 = _mm256_loadu_ps(xp.add(24));
    let x4 = _mm256_loadu_ps(xp.add(32));
    let x5 = _mm256_loadu_ps(xp.add(40));
    let x6 = _mm256_loadu_ps(xp.add(48));
    let x7 = _mm256_loadu_ps(xp.add(56));

    let wp = w.as_ptr();
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    for r in 0..out_dim {
        let rp = wp.add(r * H);
        let mut a0 = _mm256_mul_ps(x0, _mm256_loadu_ps(rp));
        let mut a1 = _mm256_mul_ps(x1, _mm256_loadu_ps(rp.add(8)));
        a0 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(rp.add(16)), a0);
        a1 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(rp.add(24)), a1);
        a0 = _mm256_fmadd_ps(x4, _mm256_loadu_ps(rp.add(32)), a0);
        a1 = _mm256_fmadd_ps(x5, _mm256_loadu_ps(rp.add(40)), a1);
        a0 = _mm256_fmadd_ps(x6, _mm256_loadu_ps(rp.add(48)), a0);
        a1 = _mm256_fmadd_ps(x7, _mm256_loadu_ps(rp.add(56)), a1);
        let mut s = hsum_ps_avx2(_mm256_add_ps(a0, a1)) + *bp.add(r);
        if let Some((e1, e2)) = emb {
            s += *e1.get_unchecked(r) + *e2.get_unchecked(r);
        }
        *op.add(r) = s;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bwd_mat_h64_avx2(
    src: &[f32; V],
    target: Option<usize>,
    scale: f32,
    h_vec: &[f32; H],
    w: &[f32],
    b_g: &mut [f32],
    w_g: &mut [f32],
    dh: &mut [f32; H],
) {
    let hp = h_vec.as_ptr();
    let h0 = _mm256_loadu_ps(hp);
    let h1 = _mm256_loadu_ps(hp.add(8));
    let h2 = _mm256_loadu_ps(hp.add(16));
    let h3 = _mm256_loadu_ps(hp.add(24));
    let h4 = _mm256_loadu_ps(hp.add(32));
    let h5 = _mm256_loadu_ps(hp.add(40));
    let h6 = _mm256_loadu_ps(hp.add(48));
    let h7 = _mm256_loadu_ps(hp.add(56));

    let dhp = dh.as_mut_ptr();
    let mut d0 = _mm256_loadu_ps(dhp);
    let mut d1 = _mm256_loadu_ps(dhp.add(8));
    let mut d2 = _mm256_loadu_ps(dhp.add(16));
    let mut d3 = _mm256_loadu_ps(dhp.add(24));
    let mut d4 = _mm256_loadu_ps(dhp.add(32));
    let mut d5 = _mm256_loadu_ps(dhp.add(40));
    let mut d6 = _mm256_loadu_ps(dhp.add(48));
    let mut d7 = _mm256_loadu_ps(dhp.add(56));

    let wp = w.as_ptr();
    let gp = w_g.as_mut_ptr();
    for r in 0..V {
        let mut dl = *src.get_unchecked(r);
        if let Some(t) = target {
            if r == t {
                dl -= 1.0;
            }
            dl *= scale;
            *b_g.get_unchecked_mut(r) += dl;
        }
        let v_dl = _mm256_set1_ps(dl);
        let wr = wp.add(r * H);
        let gr = gp.add(r * H);

        _mm256_storeu_ps(gr, _mm256_fmadd_ps(v_dl, h0, _mm256_loadu_ps(gr)));
        _mm256_storeu_ps(gr.add(8), _mm256_fmadd_ps(v_dl, h1, _mm256_loadu_ps(gr.add(8))));
        _mm256_storeu_ps(gr.add(16), _mm256_fmadd_ps(v_dl, h2, _mm256_loadu_ps(gr.add(16))));
        _mm256_storeu_ps(gr.add(24), _mm256_fmadd_ps(v_dl, h3, _mm256_loadu_ps(gr.add(24))));
        _mm256_storeu_ps(gr.add(32), _mm256_fmadd_ps(v_dl, h4, _mm256_loadu_ps(gr.add(32))));
        _mm256_storeu_ps(gr.add(40), _mm256_fmadd_ps(v_dl, h5, _mm256_loadu_ps(gr.add(40))));
        _mm256_storeu_ps(gr.add(48), _mm256_fmadd_ps(v_dl, h6, _mm256_loadu_ps(gr.add(48))));
        _mm256_storeu_ps(gr.add(56), _mm256_fmadd_ps(v_dl, h7, _mm256_loadu_ps(gr.add(56))));

        d0 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr), d0);
        d1 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(8)), d1);
        d2 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(16)), d2);
        d3 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(24)), d3);
        d4 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(32)), d4);
        d5 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(40)), d5);
        d6 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(48)), d6);
        d7 = _mm256_fmadd_ps(v_dl, _mm256_loadu_ps(wr.add(56)), d7);
    }

    _mm256_storeu_ps(dhp, d0);
    _mm256_storeu_ps(dhp.add(8), d1);
    _mm256_storeu_ps(dhp.add(16), d2);
    _mm256_storeu_ps(dhp.add(24), d3);
    _mm256_storeu_ps(dhp.add(32), d4);
    _mm256_storeu_ps(dhp.add(40), d5);
    _mm256_storeu_ps(dhp.add(48), d6);
    _mm256_storeu_ps(dhp.add(56), d7);
}
