//! 2-Layer Multi-Context Logistic Mixer and interpolated SSE calibration.

use crate::math::{squash, stretch};

const WEIGHT_CLAMP: i32 = 1 << 21; // ~32.0 in 16-bit fixed point

/// A single context-keyed logistic regression mixer over `N` logit inputs (+ bias).
struct MixerBank<const N: usize> {
    weights: Vec<[i32; N]>,
    bias: Vec<i32>,
    rate_shift: i32,
    last_p12: u16,
}

impl<const N: usize> MixerBank<N> {
    fn new(num_contexts: usize, init_weight: i32, rate_shift: i32) -> Self {
        Self {
            weights: vec![[init_weight; N]; num_contexts],
            bias: vec![0; num_contexts],
            rate_shift,
            last_p12: 2048,
        }
    }

    #[inline(always)]
    fn predict(&mut self, ctx: usize, inputs: &[i16; N]) -> (u16, i32) {
        let w = &self.weights[ctx];
        let mut acc: i64 = (self.bias[ctx] as i64) * 256;
        for i in 0..N {
            acc += (w[i] as i64) * (inputs[i] as i64);
        }
        let logit = (acc >> 16) as i32;
        let p12 = squash(logit);
        self.last_p12 = p12;
        (p12, logit)
    }

    #[inline(always)]
    fn update(&mut self, ctx: usize, inputs: &[i16; N], target: i32) {
        let err = target - (self.last_p12 as i32);
        let w = &mut self.weights[ctx];
        let shift = self.rate_shift;
        let b_delta = ((err as i64) * 256) >> (shift + 1);
        self.bias[ctx] = (self.bias[ctx] + b_delta as i32).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP);
        for i in 0..N {
            let delta = ((err as i64) * (inputs[i] as i64)) >> shift;
            w[i] = (w[i] + delta as i32).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP);
        }
    }
}

/// 2-Layer Logistic Mixer:
/// - Layer 0: 5 independent context-keyed mixers over `N` base models
/// - Layer 1: meta-mixer blending the 5 Layer-0 outputs + `4` top raw models (or `2` padded)
pub struct Mixer<const N: usize> {
    l0_class: MixerBank<N>,
    l0_partial: MixerBank<N>,
    l0_prev: MixerBank<N>,
    l0_pair: MixerBank<N>,
    l0_struct: MixerBank<N>,
    l1_meta: MixerBank<9>,

    inputs: [i16; N],
    l1_inputs: [i16; 9],
}

impl<const N: usize> Mixer<N> {
    pub fn new(num_classes: usize) -> Self {
        let init_w = (65536 / N as i32).max(1);
        let init_l1 = 65536 / 9;
        Self {
            l0_class: MixerBank::new(num_classes * 8, init_w, 11),
            l0_partial: MixerBank::new(256, init_w, 12),
            l0_prev: MixerBank::new(256, init_w, 12),
            l0_pair: MixerBank::new(num_classes * num_classes * 8, init_w, 12),
            l0_struct: MixerBank::new(128, init_w, 11),
            l1_meta: MixerBank::new(16, init_l1, 13),
            inputs: [0; N],
            l1_inputs: [0; 9],
        }
    }

    /// Mix `N` 12-bit probabilities (`1..=4095`) + 4 direct expert probabilities (`1..=4095`).
    #[inline(always)]
    pub fn predict(
        &mut self,
        probs: &[u16; N],
        extras: [u16; 4],
        class_ctx: usize,
        partial_ctx: usize,
        prev_byte: usize,
        pair_ctx: usize,
        struct_ctx: usize,
        meta_ctx: usize,
    ) -> (u16, i32) {
        for i in 0..N {
            self.inputs[i] = stretch(probs[i]);
        }

        let (_, lg0) = self.l0_class.predict(class_ctx, &self.inputs);
        let (_, lg1) = self.l0_partial.predict(partial_ctx, &self.inputs);
        let (_, lg2) = self.l0_prev.predict(prev_byte, &self.inputs);
        let (_, lg3) = self.l0_pair.predict(pair_ctx, &self.inputs);
        let (_, lg4) = self.l0_struct.predict(struct_ctx, &self.inputs);

        self.l1_inputs = [
            lg0.clamp(-2048, 2047) as i16,
            lg1.clamp(-2048, 2047) as i16,
            lg2.clamp(-2048, 2047) as i16,
            lg3.clamp(-2048, 2047) as i16,
            lg4.clamp(-2048, 2047) as i16,
            stretch(extras[0]),
            stretch(extras[1]),
            stretch(extras[2]),
            stretch(extras[3]),
        ];
        self.l1_meta.predict(meta_ctx, &self.l1_inputs)
    }

    /// Update Layer-0 and Layer-1 mixers given actual `bit` (`0` or `1`).
    #[inline(always)]
    pub fn update(
        &mut self,
        bit: u8,
        class_ctx: usize,
        partial_ctx: usize,
        prev_byte: usize,
        pair_ctx: usize,
        struct_ctx: usize,
        meta_ctx: usize,
    ) {
        let target = if bit != 0 { 4096 } else { 0 };
        self.l0_class.update(class_ctx, &self.inputs, target);
        self.l0_partial.update(partial_ctx, &self.inputs, target);
        self.l0_prev.update(prev_byte, &self.inputs, target);
        self.l0_pair.update(pair_ctx, &self.inputs, target);
        self.l0_struct.update(struct_ctx, &self.inputs, target);
        self.l1_meta.update(meta_ctx, &self.l1_inputs, target);
    }
}

/// Secondary Symbol Estimation (SSE): piecewise-linear interpolated calibration table
/// indexed by `(context, quantized_logit)`.
pub struct Sse {
    table: Vec<u32>,
    limit: u32,
    last_slot: usize,
}

const SSE_BINS: usize = 33;

impl Sse {
    pub fn new(num_contexts: usize, limit: u32) -> Self {
        let mut table = vec![0u32; num_contexts * SSE_BINS];
        for ctx in 0..num_contexts {
            for b in 0..SSE_BINS {
                let logit = (b as i32) * 128 - 2048;
                let p12 = squash(logit) as u32;
                let p22 = p12 << 10;
                table[ctx * SSE_BINS + b] = (p22 << 10) | 4;
            }
        }
        Self {
            table,
            limit: limit.min(1023),
            last_slot: 0,
        }
    }

    /// Return calibrated 12-bit probability `1..=4095`.
    #[inline(always)]
    pub fn predict(&mut self, logit: i32, ctx: usize) -> u16 {
        let pos = (logit + 2048).clamp(0, 4095) as usize;
        let bin = (pos >> 7).min(SSE_BINS - 2);
        let frac = pos & 127;
        let base = ctx * SSE_BINS + bin;

        let p0 = (self.table[base] >> 20) as usize;
        let p1 = (self.table[base + 1] >> 20) as usize;
        let interp = (p0 * (128 - frac) + p1 * frac) >> 7;

        self.last_slot = base + ((frac >= 64) as usize);
        (interp as u16).clamp(1, 4095)
    }

    #[inline(always)]
    pub fn update(&mut self, bit: u8) {
        let val = self.table[self.last_slot];
        let count = val & 1023;
        let p = val >> 10;
        let target: u32 = if bit != 0 { (1 << 22) - 1 } else { 0 };
        let new_p = if target >= p {
            p + ((target - p) / (count + 2))
        } else {
            p - ((p - target) / (count + 2))
        };
        let new_count = (count + 1).min(self.limit);
        self.table[self.last_slot] = (new_p << 10) | new_count;
    }
}
