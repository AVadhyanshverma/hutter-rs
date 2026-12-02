//! ByteMixer: combines 256-way byte distributions from `PpmModel`, `ByteLstm`,
//! optional `ByteTransformer`, and optional `SemCache` in log-probability space
//! with online adaptive weights, building 255-node segment bit-trees.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const V: usize = 256;

pub struct ByteMixer {
    w_ppm: [f32; 8],
    w_lstm: [f32; 8],
    w_tf: [f32; 8],
    w_sem: [f32; 8],

    last_log_ppm: [f32; V],
    last_log_lstm: [f32; V],
    last_log_tf: [f32; V],
    last_log_sem: [f32; V],
    last_probs: [f32; V],
    last_cls: usize,

    lstm_tree: [f32; 512],
    tf_tree: [f32; 512],
    sem_tree: [f32; 512],
    mix_tree: [f32; 512],
}

impl ByteMixer {
    pub fn new() -> Self {
        let mut bm = Self {
            w_ppm: [1.0; 8],
            w_lstm: [0.15; 8],
            w_tf: [0.55; 8],
            w_sem: [0.25; 8],
            last_log_ppm: [0.0; V],
            last_log_lstm: [0.0; V],
            last_log_tf: [0.0; V],
            last_log_sem: [0.0; V],
            last_probs: [1.0 / V as f32; V],
            last_cls: 0,
            lstm_tree: [0.0; 512],
            tf_tree: [0.0; 512],
            sem_tree: [0.0; 512],
            mix_tree: [0.0; 512],
        };
        let uni = [1.0 / V as f32; V];
        Self::build_tree(&uni, &mut bm.lstm_tree);
        Self::build_tree(&uni, &mut bm.tf_tree);
        Self::build_tree(&uni, &mut bm.sem_tree);
        Self::build_tree(&uni, &mut bm.mix_tree);
        bm
    }

    fn build_tree(probs: &[f32; V], tree: &mut [f32; 512]) {
        for i in 0..V {
            tree[V + i] = probs[i];
        }
        for i in (1..V).rev() {
            tree[i] = tree[2 * i] + tree[2 * i + 1];
        }
    }

    #[inline(always)]
    fn tree_bit_p12(tree: &[f32; 512], partial: usize) -> u16 {
        let p0 = tree[2 * partial];
        let p1 = tree[2 * partial + 1];
        let total = p0 + p1;
        if total > 0.0 {
            ((p1 / total) * 4096.0).round().clamp(1.0, 4095.0) as u16
        } else {
            2048
        }
    }

    /// Level 4A step: blend `ppm_probs` and `lstm_probs`.
    pub fn step(
        &mut self,
        observed_byte: Option<u8>,
        next_cls: usize,
        ppm_probs: &[f32; V],
        lstm_probs: &[f32; V],
    ) {
        self.step_full(observed_byte, next_cls, ppm_probs, lstm_probs, None, None);
    }

    /// Level 4B step: blend `ppm_probs`, `lstm_probs`, and optional `tf_probs` + `sem_probs`.
    pub fn step_full(
        &mut self,
        observed_byte: Option<u8>,
        next_cls: usize,
        ppm_probs: &[f32; V],
        lstm_probs: &[f32; V],
        tf_probs: Option<&[f32; V]>,
        sem_probs: Option<&[f32; V]>,
    ) {
        let mut log_lstm = [0.0f32; V];
        let mut log_tf = [0.0f32; V];
        let mut log_sem = [0.0f32; V];
        compute_logs_256(lstm_probs, &mut log_lstm);
        let l_tf_opt = tf_probs.map(|tp| {
            compute_logs_256(tp, &mut log_tf);
            &log_tf
        });
        let l_sem_opt = sem_probs.map(|sp| {
            compute_logs_256(sp, &mut log_sem);
            &log_sem
        });
        self.step_full_logs(
            observed_byte,
            next_cls,
            ppm_probs,
            lstm_probs,
            &log_lstm,
            tf_probs,
            l_tf_opt,
            sem_probs,
            l_sem_opt,
        );
    }

    /// Fast Level 4A/4B step reusing precomputed `log_probs` from neural/cache models.
    #[allow(clippy::too_many_arguments)]
    pub fn step_full_logs(
        &mut self,
        observed_byte: Option<u8>,
        next_cls: usize,
        ppm_probs: &[f32; V],
        lstm_probs: &[f32; V],
        log_lstm: &[f32; V],
        tf_probs: Option<&[f32; V]>,
        log_tf: Option<&[f32; V]>,
        sem_probs: Option<&[f32; V]>,
        log_sem: Option<&[f32; V]>,
    ) {
        let has_tf = tf_probs.is_some() && log_tf.is_some();
        let has_sem = sem_probs.is_some() && log_sem.is_some();

        if let Some(b) = observed_byte {
            let idx = b as usize;
            let c = self.last_cls;
            let (ep_ppm, ep_lstm, ep_tf, ep_sem) = expected_logs_dot(
                &self.last_probs,
                &self.last_log_ppm,
                &self.last_log_lstm,
                if has_tf { Some(&self.last_log_tf) } else { None },
                if has_sem { Some(&self.last_log_sem) } else { None },
            );
            let g_ppm = ep_ppm - self.last_log_ppm[idx];
            let g_lstm = ep_lstm - self.last_log_lstm[idx];

            const LR: f32 = 0.01;
            self.w_ppm[c] = (self.w_ppm[c] - LR * g_ppm).clamp(0.05, 2.5);
            self.w_lstm[c] = (self.w_lstm[c] - LR * g_lstm).clamp(0.05, 2.5);
            if has_tf {
                let g_tf = ep_tf - self.last_log_tf[idx];
                self.w_tf[c] = (self.w_tf[c] - LR * g_tf).clamp(0.05, 2.5);
            }
            if has_sem {
                let g_sem = ep_sem - self.last_log_sem[idx];
                self.w_sem[c] = (self.w_sem[c] - LR * g_sem).clamp(0.02, 2.5);
            }
        }

        self.last_cls = next_cls;
        let wp = self.w_ppm[next_cls];
        let wl = self.w_lstm[next_cls];
        let wt = if has_tf { self.w_tf[next_cls] } else { 0.0 };
        let ws = if has_sem { self.w_sem[next_cls] } else { 0.0 };

        compute_logs_256(ppm_probs, &mut self.last_log_ppm);
        self.last_log_lstm.copy_from_slice(log_lstm);
        if let Some(lt) = log_tf {
            self.last_log_tf.copy_from_slice(lt);
        }
        if let Some(ls) = log_sem {
            self.last_log_sem.copy_from_slice(ls);
        }

        blend_and_softmax_256(
            &self.last_log_ppm,
            &self.last_log_lstm,
            log_tf,
            log_sem,
            wp,
            wl,
            wt,
            ws,
            &mut self.last_probs,
        );

        Self::build_tree(lstm_probs, &mut self.lstm_tree);
        if let Some(tp) = tf_probs {
            Self::build_tree(tp, &mut self.tf_tree);
        }
        if let Some(sp) = sem_probs {
            Self::build_tree(sp, &mut self.sem_tree);
        }
        Self::build_tree(&self.last_probs, &mut self.mix_tree);
    }

    /// Return `(lstm_p12, bytemix_p12)` for Level 4A.
    #[inline(always)]
    pub fn predict_bits(&self, partial: usize) -> (u16, u16) {
        (
            Self::tree_bit_p12(&self.lstm_tree, partial),
            Self::tree_bit_p12(&self.mix_tree, partial),
        )
    }

    /// Return `(lstm_p12, tf_p12, sem_p12, bytemix_p12)` for Level 4B.
    #[inline(always)]
    pub fn predict_bits_full(&self, partial: usize) -> (u16, u16, u16, u16) {
        (
            Self::tree_bit_p12(&self.lstm_tree, partial),
            Self::tree_bit_p12(&self.tf_tree, partial),
            Self::tree_bit_p12(&self.sem_tree, partial),
            Self::tree_bit_p12(&self.mix_tree, partial),
        )
    }
}

impl Default for ByteMixer {
    fn default() -> Self {
        Self::new()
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
unsafe fn fast_ln8_avx2(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(1e-7));
    let min_norm = _mm256_set1_epi32(0x3f80_0000);
    let mant_mask = _mm256_set1_epi32(0x007f_ffff);
    let sqrt2 = _mm256_set1_ps(1.4142135623730951f32);

    let xi = _mm256_castps_si256(x);
    let mut e2 = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127));
    let mut m2 = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), min_norm));
    let gt_mask = _mm256_cmp_ps(m2, sqrt2, _CMP_GT_OQ);
    m2 = _mm256_blendv_ps(m2, _mm256_mul_ps(m2, _mm256_set1_ps(0.5)), gt_mask);
    e2 = _mm256_sub_epi32(e2, _mm256_castps_si256(gt_mask));

    // ln(m2) via y = (m2 - 1)/(m2 + 1), ln(m2) = 2 * (y + y^3/3 + y^5/5 + y^7/7)
    let one = _mm256_set1_ps(1.0);
    let y = _mm256_div_ps(_mm256_sub_ps(m2, one), _mm256_add_ps(m2, one));
    let y2 = _mm256_mul_ps(y, y);
    let mut poly = _mm256_set1_ps(1.0 / 7.0);
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(1.0 / 5.0));
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(1.0 / 3.0));
    poly = _mm256_fmadd_ps(poly, y2, one);
    let ln_m = _mm256_mul_ps(_mm256_set1_ps(2.0), _mm256_mul_ps(y, poly));
    let ef = _mm256_cvtepi32_ps(e2);
    _mm256_fmadd_ps(ef, _mm256_set1_ps(core::f32::consts::LN_2), ln_m)
}

#[inline(always)]
fn compute_logs_256(probs: &[f32; V], out: &mut [f32; V]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let pp = probs.as_ptr();
        let op = out.as_mut_ptr();
        for c in 0..32 {
            let off = c * 8;
            _mm256_storeu_ps(op.add(off), fast_ln8_avx2(_mm256_loadu_ps(pp.add(off))));
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..V {
        out[i] = probs[i].max(1e-7).ln();
    }
}

#[inline(always)]
fn expected_logs_dot(
    p: &[f32; V],
    l_ppm: &[f32; V],
    l_lstm: &[f32; V],
    l_tf: Option<&[f32; V]>,
    l_sem: Option<&[f32; V]>,
) -> (f32, f32, f32, f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        return expected_logs_dot_avx2(p, l_ppm, l_lstm, l_tf, l_sem);
    }
    #[allow(unreachable_code)]
    {
        let mut s_p = 0.0f32;
        let mut s_l = 0.0f32;
        let mut s_t = 0.0f32;
        let mut s_s = 0.0f32;
        for j in 0..V {
            let pj = p[j];
            s_p += pj * l_ppm[j];
            s_l += pj * l_lstm[j];
            if let Some(tf) = l_tf {
                s_t += pj * tf[j];
            }
            if let Some(sem) = l_sem {
                s_s += pj * sem[j];
            }
        }
        (s_p, s_l, s_t, s_s)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn expected_logs_dot_avx2(
    p: &[f32; V],
    l_ppm: &[f32; V],
    l_lstm: &[f32; V],
    l_tf: Option<&[f32; V]>,
    l_sem: Option<&[f32; V]>,
) -> (f32, f32, f32, f32) {
    let mut ap = _mm256_setzero_ps();
    let mut al = _mm256_setzero_ps();
    let mut at = _mm256_setzero_ps();
    let mut as_ = _mm256_setzero_ps();

    let pp = p.as_ptr();
    let lp = l_ppm.as_ptr();
    let ll = l_lstm.as_ptr();

    match (l_tf, l_sem) {
        (Some(tf), Some(sem)) => {
            let lt = tf.as_ptr();
            let ls = sem.as_ptr();
            for c in 0..32 {
                let off = c * 8;
                let pv = _mm256_loadu_ps(pp.add(off));
                ap = _mm256_fmadd_ps(pv, _mm256_loadu_ps(lp.add(off)), ap);
                al = _mm256_fmadd_ps(pv, _mm256_loadu_ps(ll.add(off)), al);
                at = _mm256_fmadd_ps(pv, _mm256_loadu_ps(lt.add(off)), at);
                as_ = _mm256_fmadd_ps(pv, _mm256_loadu_ps(ls.add(off)), as_);
            }
        }
        _ => {
            for c in 0..32 {
                let off = c * 8;
                let pv = _mm256_loadu_ps(pp.add(off));
                ap = _mm256_fmadd_ps(pv, _mm256_loadu_ps(lp.add(off)), ap);
                al = _mm256_fmadd_ps(pv, _mm256_loadu_ps(ll.add(off)), al);
            }
        }
    }
    (
        hsum_ps_avx2(ap),
        hsum_ps_avx2(al),
        hsum_ps_avx2(at),
        hsum_ps_avx2(as_),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blend_and_softmax_256(
    l_ppm: &[f32; V],
    l_lstm: &[f32; V],
    l_tf: Option<&[f32; V]>,
    l_sem: Option<&[f32; V]>,
    wp: f32,
    wl: f32,
    wt: f32,
    ws: f32,
    out_probs: &mut [f32; V],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        blend_and_softmax_256_avx2(l_ppm, l_lstm, l_tf, l_sem, wp, wl, wt, ws, out_probs);
        return;
    }
    #[allow(unreachable_code)]
    {
        let mut logits = [0.0f32; V];
        let mut max_l = f32::NEG_INFINITY;
        for i in 0..V {
            let mut l = wp * l_ppm[i] + wl * l_lstm[i];
            if let Some(lt) = l_tf {
                l += wt * lt[i];
            }
            if let Some(ls) = l_sem {
                l += ws * ls[i];
            }
            logits[i] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_exp = 0.0f32;
        for i in 0..V {
            let e = (logits[i] - max_l).clamp(-30.0, 0.0).exp();
            logits[i] = e;
            sum_exp += e;
        }
        let inv = 1.0 / sum_exp;
        for i in 0..V {
            out_probs[i] = (logits[i] * inv).max(1e-7);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn blend_and_softmax_256_avx2(
    l_ppm: &[f32; V],
    l_lstm: &[f32; V],
    l_tf: Option<&[f32; V]>,
    l_sem: Option<&[f32; V]>,
    wp: f32,
    wl: f32,
    wt: f32,
    ws: f32,
    out_probs: &mut [f32; V],
) {
    let mut logits = [0.0f32; V];
    let v_wp = _mm256_set1_ps(wp);
    let v_wl = _mm256_set1_ps(wl);
    let v_wt = _mm256_set1_ps(wt);
    let v_ws = _mm256_set1_ps(ws);

    let lp = l_ppm.as_ptr();
    let ll = l_lstm.as_ptr();
    let lop = logits.as_mut_ptr();
    let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);

    match (l_tf, l_sem) {
        (Some(tf), Some(sem)) => {
            let lt = tf.as_ptr();
            let ls = sem.as_ptr();
            for c in 0..32 {
                let off = c * 8;
                let mut l = _mm256_mul_ps(v_wp, _mm256_loadu_ps(lp.add(off)));
                l = _mm256_fmadd_ps(v_wl, _mm256_loadu_ps(ll.add(off)), l);
                l = _mm256_fmadd_ps(v_wt, _mm256_loadu_ps(lt.add(off)), l);
                l = _mm256_fmadd_ps(v_ws, _mm256_loadu_ps(ls.add(off)), l);
                _mm256_storeu_ps(lop.add(off), l);
                v_max = _mm256_max_ps(v_max, l);
            }
        }
        _ => {
            for c in 0..32 {
                let off = c * 8;
                let l = _mm256_fmadd_ps(
                    v_wl,
                    _mm256_loadu_ps(ll.add(off)),
                    _mm256_mul_ps(v_wp, _mm256_loadu_ps(lp.add(off))),
                );
                _mm256_storeu_ps(lop.add(off), l);
                v_max = _mm256_max_ps(v_max, l);
            }
        }
    }

    let m128 = _mm_max_ps(_mm256_castps256_ps128(v_max), _mm256_extractf128_ps(v_max, 1));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
    let v_max_b = _mm256_set1_ps(_mm_cvtss_f32(m32));

    let v_floor = _mm256_set1_ps(-30.0);
    let v_zero = _mm256_setzero_ps();
    let mut v_sum = _mm256_setzero_ps();
    let op = out_probs.as_mut_ptr();
    for c in 0..32 {
        let off = c * 8;
        let d = _mm256_max_ps(
            _mm256_min_ps(_mm256_sub_ps(_mm256_loadu_ps(lop.add(off)), v_max_b), v_zero),
            v_floor,
        );
        let e = fast_exp8_avx2(d);
        _mm256_storeu_ps(op.add(off), e);
        v_sum = _mm256_add_ps(v_sum, e);
    }

    let v_inv = _mm256_set1_ps(1.0 / hsum_ps_avx2(v_sum));
    let v_pmin = _mm256_set1_ps(1e-7);
    for c in 0..32 {
        let off = c * 8;
        let p = _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(op.add(off)), v_inv), v_pmin);
        _mm256_storeu_ps(op.add(off), p);
    }
}
