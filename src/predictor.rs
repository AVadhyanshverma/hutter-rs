//! Predictors:
//! - `Level2Predictor`: 20-model statistical CM + Order-5 PPM-D (used by Level 2 & 3).
//! - `Level4Predictor`: 25-model deep CM + Order-5 PPM-D + Online ByteLSTM + ByteMixer + 3-stage SSE.

use crate::math::{p12_to_p16, stretch};
use crate::mixer::{Mixer, Sse};
use crate::models::byte_mixer::ByteMixer;
use crate::models::byte_rnn::ByteLstm;
use crate::models::context_map::ContextMap;
use crate::models::direct::{Order1Model, RunModel};
use crate::models::indirect::IndirectModel;
use crate::models::match_model::MatchModel;
use crate::models::order0::Order0Model;
use crate::models::ppm::PpmModel;
use crate::models::semcache::SemCache;
use crate::models::transformer::ByteTransformer;
use crate::models::word::WordModel;

const NUM_CHAR_CLASSES: usize = 8;

#[inline(always)]
fn char_class(b: u8) -> usize {
    match b {
        b'a'..=b'z' => 0,
        b'A'..=b'Z' => 1,
        b'0'..=b'9' => 2,
        b' ' => 3,
        b'\n' | b'\r' | b'\t' => 4,
        b'<' | b'>' | b'/' | b'=' | b'"' | 0x01..=0x08 | 0x0B..=0x0C | 0x0E..=0x1F => 5,
        b'[' | b']' | b'{' | b'}' | b'|' => 6,
        _ => 7,
    }
}

const L2_MODELS: usize = 20;

pub struct Level2Predictor {
    order0: Order0Model,
    order1: Order1Model,
    run: RunModel,
    ppm: PpmModel,
    order2: ContextMap,
    order3: ContextMap,
    order4: ContextMap,
    order6: ContextMap,
    order8: ContextMap,
    skip_gap1: ContextMap,
    skip_13: ContextMap,
    col_ctx: ContextMap,
    ind3: IndirectModel,
    ind4: IndirectModel,
    ind5: IndirectModel,
    word: WordModel,
    matcher: MatchModel,

    mixer: Mixer<L2_MODELS>,
    sse1: Sse,
    sse2: Sse,

    hist: [u8; 8],
    line_pos: u32,
    in_xml: u8,
    bracket_depth: u8,
    bit_pos: u8,
    partial: u8,
}

impl Level2Predictor {
    pub fn new(hash_log2: u32) -> Self {
        let ppm_nodes = 1usize << (hash_log2 + 2).min(23);
        let ind_log2 = (hash_log2 + 1).min(22);
        let mut pred = Self {
            order0: Order0Model::new(),
            order1: Order1Model::new(),
            run: RunModel::new(),
            ppm: PpmModel::new(5, ppm_nodes),
            order2: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            order3: ContextMap::new(hash_log2),
            order4: ContextMap::new(hash_log2),
            order6: ContextMap::new(hash_log2),
            order8: ContextMap::new(hash_log2),
            skip_gap1: ContextMap::new(hash_log2.saturating_sub(2).max(12)),
            skip_13: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            col_ctx: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            ind3: IndirectModel::new(ind_log2),
            ind4: IndirectModel::new(ind_log2),
            ind5: IndirectModel::new(ind_log2),
            word: WordModel::new(hash_log2.saturating_sub(1).max(12)),
            matcher: MatchModel::new((hash_log2 + 2).min(24)),
            mixer: Mixer::new(NUM_CHAR_CLASSES),
            sse1: Sse::new(256, 400),
            sse2: Sse::new(NUM_CHAR_CLASSES * 256, 300),
            hist: [0; 8],
            line_pos: 0,
            in_xml: 0,
            bracket_depth: 0,
            bit_pos: 0,
            partial: 1,
        };
        pred.refresh_byte_contexts();
        pred
    }

    /// Warm up `CM` / `PPM` / `Word` / `Order0` / `Order1` / `Indirect` on `bytes` without updating `MatchModel` or `Mixer`.
    pub fn pretrain(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.bit_pos = 0;
            self.partial = 1;
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                let partial_ctx = self.partial as usize;
                let partial_after = (self.partial << 1) | bit;
                let bp = self.bit_pos;

                self.order0.update(partial_ctx, bit);
                self.order1.update(partial_ctx, bit);
                self.order2.update(bit, bp, partial_after);
                self.order3.update(bit, bp, partial_after);
                self.order4.update(bit, bp, partial_after);
                self.order6.update(bit, bp, partial_after);
                self.order8.update(bit, bp, partial_after);
                self.skip_gap1.update(bit, bp, partial_after);
                self.skip_13.update(bit, bp, partial_after);
                self.col_ctx.update(bit, bp, partial_after);
                self.ind3.update_bit(bp, bit);
                self.ind4.update_bit(bp, bit);
                self.ind5.update_bit(bp, bit);
                self.word.update_all(bit, bp, partial_after);

                self.bit_pos += 1;
                self.partial = partial_after;
            }
            self.hist.copy_within(0..7, 1);
            self.hist[0] = byte;
            self.ind3.on_byte_complete(byte);
            self.ind4.on_byte_complete(byte);
            self.ind5.on_byte_complete(byte);
            self.ppm.on_byte_complete(byte);
            self.word.advance_byte(byte);
            self.refresh_byte_contexts();
        }
        self.hist = [0; 8];
        self.line_pos = 0;
        self.in_xml = 0;
        self.bracket_depth = 0;
        self.bit_pos = 0;
        self.partial = 1;
        self.word.reset_cursors();
        self.refresh_byte_contexts();
    }

    #[inline(always)]
    fn refresh_byte_contexts(&mut self) {
        let b1 = self.hist[0] as u64;
        let b2 = self.hist[1] as u64;
        let b3 = self.hist[2] as u64;
        let b4 = self.hist[3] as u64;
        let b5 = self.hist[4] as u64;
        let b6 = self.hist[5] as u64;
        let b7 = self.hist[6] as u64;
        let b8 = self.hist[7] as u64;

        let c2 = (b2 << 8) | b1;
        let c3 = (c2 << 8) | b3;
        let c4 = (c3 << 8) | b4;
        let c5 = c4 ^ (b5 << 32);
        let c6 = c5 ^ (b6 << 40);
        let c8 = c6 ^ ((b7 << 48) | (b8 << 56));

        self.order1.set_prev_byte(self.hist[0]);
        self.run.on_byte_start(self.hist[0], self.hist[0] == self.hist[1]);
        self.order2.set_context(c2 ^ 0x1001);
        self.order3.set_context(c3 ^ 0x2002);
        self.order4.set_context(c4 ^ 0x3003);
        self.order6.set_context(c6 ^ 0x4004);
        self.order8.set_context(c8 ^ 0x5005);
        self.skip_gap1.set_context(b2 ^ 0x6006);
        self.skip_13.set_context(((b3 << 8) | b1) ^ 0x7007);

        let col_hash = ((self.line_pos.min(127) as u64) << 24)
            | ((self.in_xml as u64) << 20)
            | ((self.bracket_depth.min(7) as u64) << 16)
            | c2;
        self.col_ctx.set_context(col_hash ^ 0x9009);

        self.ind3.set_context(c3 ^ 0xA00A);
        self.ind4.set_context(c4 ^ 0xB00B);
        self.ind5.set_context(c5 ^ 0xC00C);
    }

    #[inline(always)]
    pub fn predict(&mut self) -> u16 {
        let p0 = ((self.order0.predict(self.partial as usize) as u32) >> 4).clamp(1, 4095) as u16;
        let p1 = self.order1.predict(self.partial as usize);
        let prun = self.run.predict(self.bit_pos);
        let pppm = self.ppm.predict(self.partial as usize);
        let [mlong, mshort] = self.matcher.predict(self.bit_pos);
        let [pw1, pw2, ptok] = self.word.predict_all();

        let probs: [u16; L2_MODELS] = [
            p0,
            p1,
            prun,
            pppm,
            self.order2.predict(),
            self.order3.predict(),
            self.order4.predict(),
            self.order6.predict(),
            self.order8.predict(),
            self.skip_gap1.predict(),
            self.skip_13.predict(),
            self.col_ctx.predict(),
            self.ind3.predict(self.bit_pos),
            self.ind4.predict(self.bit_pos),
            self.ind5.predict(self.bit_pos),
            pw1,
            pw2,
            ptok,
            mlong,
            mshort,
        ];

        let cls = char_class(self.hist[0]);
        let cls2 = char_class(self.hist[1]);
        let class_ctx = (cls << 3) | (self.bit_pos as usize);
        let partial_ctx = self.partial as usize;
        let prev_byte = self.hist[0] as usize;
        let pair_ctx = ((cls2 * NUM_CHAR_CLASSES + cls) << 3) | (self.bit_pos as usize);
        let lp_bucket = (self.line_pos >> 3).min(7) as usize;
        let struct_ctx = ((self.in_xml as usize) << 6) | (lp_bucket << 3) | (self.bit_pos as usize);
        let meta_ctx = ((self.in_xml as usize) << 3) | (self.bit_pos as usize);

        let (p_mix, logit_mix) = self.mixer.predict(
            &probs,
            [pppm, mlong, mshort, 2048],
            class_ctx,
            partial_ctx,
            prev_byte,
            pair_ctx,
            struct_ctx,
            meta_ctx,
        );

        let p_sse1 = self.sse1.predict(logit_mix, partial_ctx);
        let p_blend1 = ((3 * (p_sse1 as u32) + (p_mix as u32) + 2) >> 2) as u16;

        let sse2_ctx = (cls << 8) | partial_ctx;
        let p_sse2 = self.sse2.predict(stretch(p_blend1) as i32, sse2_ctx);
        let p_final = (((p_sse2 as u32) + (p_blend1 as u32) + 1) >> 1) as u16;

        p12_to_p16(p_final.clamp(1, 4095))
    }

    #[inline(always)]
    pub fn update(&mut self, bit: u8) {
        let cls = char_class(self.hist[0]);
        let cls2 = char_class(self.hist[1]);
        let class_ctx = (cls << 3) | (self.bit_pos as usize);
        let partial_ctx = self.partial as usize;
        let prev_byte = self.hist[0] as usize;
        let pair_ctx = ((cls2 * NUM_CHAR_CLASSES + cls) << 3) | (self.bit_pos as usize);
        let lp_bucket = (self.line_pos >> 3).min(7) as usize;
        let struct_ctx = ((self.in_xml as usize) << 6) | (lp_bucket << 3) | (self.bit_pos as usize);
        let meta_ctx = ((self.in_xml as usize) << 3) | (self.bit_pos as usize);

        self.sse2.update(bit);
        self.sse1.update(bit);
        self.mixer.update(
            bit,
            class_ctx,
            partial_ctx,
            prev_byte,
            pair_ctx,
            struct_ctx,
            meta_ctx,
        );

        let partial_after = (self.partial << 1) | bit;
        let bp = self.bit_pos;

        self.order0.update(partial_ctx, bit);
        self.order1.update(partial_ctx, bit);
        self.run.update(bp, bit);
        self.order2.update(bit, bp, partial_after);
        self.order3.update(bit, bp, partial_after);
        self.order4.update(bit, bp, partial_after);
        self.order6.update(bit, bp, partial_after);
        self.order8.update(bit, bp, partial_after);
        self.skip_gap1.update(bit, bp, partial_after);
        self.skip_13.update(bit, bp, partial_after);
        self.col_ctx.update(bit, bp, partial_after);
        self.ind3.update_bit(bp, bit);
        self.ind4.update_bit(bp, bit);
        self.ind5.update_bit(bp, bit);
        self.word.update_all(bit, bp, partial_after);
        self.matcher.update(bp, bit);

        if self.bit_pos == 7 {
            let completed_byte = partial_after;
            self.hist.copy_within(0..7, 1);
            self.hist[0] = completed_byte;

            if completed_byte == b'\n' {
                self.line_pos = 0;
            } else {
                self.line_pos = self.line_pos.saturating_add(1);
            }
            match completed_byte {
                b'<' => self.in_xml = 1,
                b'>' => self.in_xml = 0,
                b'[' | b'{' => self.bracket_depth = self.bracket_depth.saturating_add(1),
                b']' | b'}' => self.bracket_depth = self.bracket_depth.saturating_sub(1),
                _ => {}
            }

            self.ind3.on_byte_complete(completed_byte);
            self.ind4.on_byte_complete(completed_byte);
            self.ind5.on_byte_complete(completed_byte);
            self.ppm.on_byte_complete(completed_byte);
            self.word.advance_byte(completed_byte);
            self.matcher.on_byte_complete(completed_byte);
            self.refresh_byte_contexts();

            self.bit_pos = 0;
            self.partial = 1;
        } else {
            self.bit_pos += 1;
            self.partial = partial_after;
        }
    }
}

// ============================================================================
// Level 4 Predictor: Deep Contexts + Online ByteLSTM + ByteMixer + 3-Stage SSE
// ============================================================================

const L4_MODELS: usize = 25;

pub struct Level4Predictor {
    order0: Order0Model,
    order1: Order1Model,
    run: RunModel,
    ppm: PpmModel,
    lstm: ByteLstm,
    byte_mixer: ByteMixer,

    order2: ContextMap,
    order3: ContextMap,
    order4: ContextMap,
    order5: ContextMap,
    order6: ContextMap,
    order8: ContextMap,
    order10: ContextMap,
    order12: ContextMap,
    skip_gap1: ContextMap,
    skip_13: ContextMap,
    skip_24: ContextMap,
    col_ctx: ContextMap,
    ind3: IndirectModel,
    ind4: IndirectModel,
    ind5: IndirectModel,
    word: WordModel,
    matcher: MatchModel,

    mixer: Mixer<L4_MODELS>,
    sse1: Sse,
    sse2: Sse,
    sse3: Sse,

    hist: [u8; 12],
    line_pos: u32,
    in_xml: u8,
    bracket_depth: u8,
    bit_pos: u8,
    partial: u8,
}

impl Level4Predictor {
    pub fn new(hash_log2: u32) -> Self {
        let ppm_nodes = 1usize << (hash_log2 + 2).min(23);
        let ind_log2 = (hash_log2 + 1).min(22);
        let lstm = ByteLstm::new(0.004);
        let ppm = PpmModel::new(5, ppm_nodes);
        let mut byte_mixer = ByteMixer::new();
        let ppm_p = ppm.normalized_probs();
        byte_mixer.step_full_logs(
            None,
            7,
            &ppm_p,
            &lstm.probs,
            &lstm.log_probs,
            None,
            None,
            None,
            None,
        );

        let mut pred = Self {
            order0: Order0Model::new(),
            order1: Order1Model::new(),
            run: RunModel::new(),
            ppm,
            lstm,
            byte_mixer,
            order2: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            order3: ContextMap::new(hash_log2),
            order4: ContextMap::new(hash_log2),
            order5: ContextMap::new(hash_log2),
            order6: ContextMap::new(hash_log2),
            order8: ContextMap::new(hash_log2),
            order10: ContextMap::new(hash_log2),
            order12: ContextMap::new(hash_log2),
            skip_gap1: ContextMap::new(hash_log2.saturating_sub(2).max(12)),
            skip_13: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            skip_24: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            col_ctx: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            ind3: IndirectModel::new(ind_log2),
            ind4: IndirectModel::new(ind_log2),
            ind5: IndirectModel::new(ind_log2),
            word: WordModel::new(hash_log2.saturating_sub(1).max(12)),
            matcher: MatchModel::new((hash_log2 + 2).min(24)),
            mixer: Mixer::new(NUM_CHAR_CLASSES),
            sse1: Sse::new(256, 400),
            sse2: Sse::new(NUM_CHAR_CLASSES * 256, 300),
            sse3: Sse::new(8 * 256, 250),
            hist: [0; 12],
            line_pos: 0,
            in_xml: 0,
            bracket_depth: 0,
            bit_pos: 0,
            partial: 1,
        };
        pred.refresh_byte_contexts();
        pred
    }

    #[inline(always)]
    fn refresh_byte_contexts(&mut self) {
        let mut h = 0u64;
        let mut hashes = [0u64; 12];
        for (i, &b) in self.hist.iter().enumerate() {
            h = h.wrapping_mul(1315423911).wrapping_add((b as u64) + 1);
            hashes[i] = h;
        }
        let b1 = self.hist[0] as u64;
        let b2 = self.hist[1] as u64;
        let b3 = self.hist[2] as u64;
        let b4 = self.hist[3] as u64;

        self.order1.set_prev_byte(self.hist[0]);
        self.run.on_byte_start(self.hist[0], self.hist[0] == self.hist[1]);
        self.order2.set_context(((b2 << 8) | b1) ^ 0x1001);
        self.order3.set_context(hashes[2] ^ 0x2002);
        self.order4.set_context(hashes[3] ^ 0x3003);
        self.order5.set_context(hashes[4] ^ 0x3505);
        self.order6.set_context(hashes[5] ^ 0x4004);
        self.order8.set_context(hashes[7] ^ 0x5005);
        self.order10.set_context(hashes[9] ^ 0x5505);
        self.order12.set_context(hashes[11] ^ 0x5A0A);
        self.skip_gap1.set_context(b2 ^ 0x6006);
        self.skip_13.set_context(((b3 << 8) | b1) ^ 0x7007);
        self.skip_24.set_context(((b4 << 8) | b2) ^ 0x8008);

        let col_hash = ((self.line_pos.min(127) as u64) << 24)
            | ((self.in_xml as u64) << 20)
            | ((self.bracket_depth.min(7) as u64) << 16)
            | ((b2 << 8) | b1);
        self.col_ctx.set_context(col_hash ^ 0x9009);

        self.ind3.set_context(hashes[2] ^ 0xA00A);
        self.ind4.set_context(hashes[3] ^ 0xB00B);
        self.ind5.set_context(hashes[4] ^ 0xC00C);
    }

    #[inline(always)]
    pub fn predict(&mut self) -> u16 {
        let p0 = ((self.order0.predict(self.partial as usize) as u32) >> 4).clamp(1, 4095) as u16;
        let p1 = self.order1.predict(self.partial as usize);
        let prun = self.run.predict(self.bit_pos);
        let pppm = self.ppm.predict(self.partial as usize);
        let (plstm, pbmix) = self.byte_mixer.predict_bits(self.partial as usize);
        let [mlong, mshort] = self.matcher.predict(self.bit_pos);
        let [pw1, pw2, ptok] = self.word.predict_all();

        let probs: [u16; L4_MODELS] = [
            p0,
            p1,
            prun,
            pppm,
            plstm,
            pbmix,
            self.order2.predict(),
            self.order3.predict(),
            self.order4.predict(),
            self.order5.predict(),
            self.order6.predict(),
            self.order8.predict(),
            self.order10.predict(),
            self.order12.predict(),
            self.skip_gap1.predict(),
            self.skip_13.predict(),
            self.skip_24.predict(),
            self.col_ctx.predict(),
            self.ind3.predict(self.bit_pos),
            self.ind4.predict(self.bit_pos),
            self.ind5.predict(self.bit_pos),
            pw1,
            pw2,
            ptok,
            mlong,
        ];

        let cls = char_class(self.hist[0]);
        let cls2 = char_class(self.hist[1]);
        let class_ctx = (cls << 3) | (self.bit_pos as usize);
        let partial_ctx = self.partial as usize;
        let prev_byte = self.hist[0] as usize;
        let pair_ctx = ((cls2 * NUM_CHAR_CLASSES + cls) << 3) | (self.bit_pos as usize);
        let lp_bucket = (self.line_pos >> 3).min(7) as usize;
        let struct_ctx = ((self.in_xml as usize) << 6) | (lp_bucket << 3) | (self.bit_pos as usize);
        let meta_ctx = ((self.in_xml as usize) << 3) | (self.bit_pos as usize);

        let (p_mix, logit_mix) = self.mixer.predict(
            &probs,
            [pbmix, plstm, mlong, mshort],
            class_ctx,
            partial_ctx,
            prev_byte,
            pair_ctx,
            struct_ctx,
            meta_ctx,
        );

        let p_sse1 = self.sse1.predict(logit_mix, partial_ctx);
        let p_blend1 = ((3 * (p_sse1 as u32) + (p_mix as u32) + 2) >> 2) as u16;

        let sse2_ctx = (cls << 8) | partial_ctx;
        let p_sse2 = self.sse2.predict(stretch(p_blend1) as i32, sse2_ctx);
        let p_blend2 = (((p_sse2 as u32) + (p_blend1 as u32) + 1) >> 1) as u16;

        let sse3_ctx = ((self.bit_pos as usize) << 8) | prev_byte;
        let p_sse3 = self.sse3.predict(stretch(p_blend2) as i32, sse3_ctx);
        let p_final = (((p_sse3 as u32) + (p_blend2 as u32) + 1) >> 1) as u16;

        p12_to_p16(p_final.clamp(1, 4095))
    }

    #[inline(always)]
    pub fn update(&mut self, bit: u8) {
        let cls = char_class(self.hist[0]);
        let cls2 = char_class(self.hist[1]);
        let class_ctx = (cls << 3) | (self.bit_pos as usize);
        let partial_ctx = self.partial as usize;
        let prev_byte = self.hist[0] as usize;
        let pair_ctx = ((cls2 * NUM_CHAR_CLASSES + cls) << 3) | (self.bit_pos as usize);
        let lp_bucket = (self.line_pos >> 3).min(7) as usize;
        let struct_ctx = ((self.in_xml as usize) << 6) | (lp_bucket << 3) | (self.bit_pos as usize);
        let meta_ctx = ((self.in_xml as usize) << 3) | (self.bit_pos as usize);

        self.sse3.update(bit);
        self.sse2.update(bit);
        self.sse1.update(bit);
        self.mixer.update(
            bit,
            class_ctx,
            partial_ctx,
            prev_byte,
            pair_ctx,
            struct_ctx,
            meta_ctx,
        );

        let partial_after = (self.partial << 1) | bit;
        let bp = self.bit_pos;

        self.order0.update(partial_ctx, bit);
        self.order1.update(partial_ctx, bit);
        self.run.update(bp, bit);
        self.order2.update(bit, bp, partial_after);
        self.order3.update(bit, bp, partial_after);
        self.order4.update(bit, bp, partial_after);
        self.order5.update(bit, bp, partial_after);
        self.order6.update(bit, bp, partial_after);
        self.order8.update(bit, bp, partial_after);
        self.order10.update(bit, bp, partial_after);
        self.order12.update(bit, bp, partial_after);
        self.skip_gap1.update(bit, bp, partial_after);
        self.skip_13.update(bit, bp, partial_after);
        self.skip_24.update(bit, bp, partial_after);
        self.col_ctx.update(bit, bp, partial_after);
        self.ind3.update_bit(bp, bit);
        self.ind4.update_bit(bp, bit);
        self.ind5.update_bit(bp, bit);
        self.word.update_all(bit, bp, partial_after);
        self.matcher.update(bp, bit);

        if self.bit_pos == 7 {
            let completed_byte = partial_after;
            self.hist.copy_within(0..11, 1);
            self.hist[0] = completed_byte;

            if completed_byte == b'\n' {
                self.line_pos = 0;
            } else {
                self.line_pos = self.line_pos.saturating_add(1);
            }
            match completed_byte {
                b'<' => self.in_xml = 1,
                b'>' => self.in_xml = 0,
                b'[' | b'{' => self.bracket_depth = self.bracket_depth.saturating_add(1),
                b']' | b'}' => self.bracket_depth = self.bracket_depth.saturating_sub(1),
                _ => {}
            }

            self.ind3.on_byte_complete(completed_byte);
            self.ind4.on_byte_complete(completed_byte);
            self.ind5.on_byte_complete(completed_byte);
            self.ppm.on_byte_complete(completed_byte);
            self.lstm.on_byte_complete(completed_byte);
            let next_cls = char_class(completed_byte);
            let ppm_p = self.ppm.normalized_probs();
            self.byte_mixer.step_full_logs(
                Some(completed_byte),
                next_cls,
                &ppm_p,
                &self.lstm.probs,
                &self.lstm.log_probs,
                None,
                None,
                None,
                None,
            );

            self.word.advance_byte(completed_byte);
            self.matcher.on_byte_complete(completed_byte);
            self.refresh_byte_contexts();

            self.bit_pos = 0;
            self.partial = 1;
        } else {
            self.bit_pos += 1;
            self.partial = partial_after;
        }
    }
}

// ============================================================================
// Level 4B Predictor: Level 4A + Quantized ByteTransformer + SemCache
// ============================================================================

const L4B_MODELS: usize = 34;

pub struct Level4BPredictor {
    order0: Order0Model,
    order1: Order1Model,
    run: RunModel,
    ppm: PpmModel,
    lstm: ByteLstm,
    transformer: Option<ByteTransformer>,
    ext_tf_probs: [f32; 256],
    ext_tf_log_probs: [f32; 256],
    ext_tf_hidden: Vec<f32>,
    semcache: SemCache,
    byte_mixer: ByteMixer,

    order2: ContextMap,
    order3: ContextMap,
    order4: ContextMap,
    order5: ContextMap,
    order6: ContextMap,
    order8: ContextMap,
    order10: ContextMap,
    order12: ContextMap,
    order14: ContextMap,
    case6: ContextMap,
    alpha4: ContextMap,
    skip_gap1: ContextMap,
    skip_13: ContextMap,
    skip_24: ContextMap,
    skip_124: ContextMap,
    col_ctx: ContextMap,
    ind3: IndirectModel,
    ind4: IndirectModel,
    ind5: IndirectModel,
    word: WordModel,
    matcher: MatchModel,

    mixer: Mixer<L4B_MODELS>,
    sse1: Sse,
    sse2: Sse,
    sse3: Sse,

    hist: [u8; 16],
    alpha_hist: [u8; 4],
    line_pos: u32,
    in_xml: u8,
    bracket_depth: u8,
    bit_pos: u8,
    partial: u8,
}

impl Level4BPredictor {
    pub fn new(hash_log2: u32, transformer: ByteTransformer) -> Self {
        let d_model = transformer.d_model;
        Self::new_inner(hash_log2, d_model, Some(transformer))
    }

    /// Construct a Level 4B/5 predictor whose Transformer predictions come externally (e.g. GPU pipe).
    pub fn new_external(hash_log2: u32, d_model: usize) -> Self {
        Self::new_inner(hash_log2, d_model, None)
    }

    fn new_inner(hash_log2: u32, d_model: usize, transformer: Option<ByteTransformer>) -> Self {
        let ppm_nodes = 1usize << (hash_log2 + 2).min(23);
        let ind_log2 = (hash_log2 + 1).min(22);
        let lstm = ByteLstm::new(0.004);
        let ppm = PpmModel::new(5, ppm_nodes);
        let semcache = SemCache::new(d_model, 16);
        let ext_tf_probs = [1.0 / 256.0; 256];
        let ext_tf_log_probs = [-(256.0f32.ln()); 256];
        let ext_tf_hidden = vec![0.0; d_model];
        let mut byte_mixer = ByteMixer::new();
        let ppm_p = ppm.normalized_probs();
        let (tf_p, tf_lp) = match &transformer {
            Some(tf) => (&tf.probs, &tf.log_probs),
            None => (&ext_tf_probs, &ext_tf_log_probs),
        };
        byte_mixer.step_full_logs(
            None,
            7,
            &ppm_p,
            &lstm.probs,
            &lstm.log_probs,
            Some(tf_p),
            Some(tf_lp),
            Some(&semcache.probs),
            Some(&semcache.log_probs),
        );

        let mut pred = Self {
            order0: Order0Model::new(),
            order1: Order1Model::new(),
            run: RunModel::new(),
            ppm,
            lstm,
            transformer,
            ext_tf_probs,
            ext_tf_log_probs,
            ext_tf_hidden,
            semcache,
            byte_mixer,
            order2: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            order3: ContextMap::new(hash_log2),
            order4: ContextMap::new(hash_log2),
            order5: ContextMap::new(hash_log2),
            order6: ContextMap::new(hash_log2),
            order8: ContextMap::new(hash_log2),
            order10: ContextMap::new(hash_log2),
            order12: ContextMap::new(hash_log2),
            order14: ContextMap::new(hash_log2),
            case6: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            alpha4: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            skip_gap1: ContextMap::new(hash_log2.saturating_sub(2).max(12)),
            skip_13: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            skip_24: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            skip_124: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            col_ctx: ContextMap::new(hash_log2.saturating_sub(1).max(12)),
            ind3: IndirectModel::new(ind_log2),
            ind4: IndirectModel::new(ind_log2),
            ind5: IndirectModel::new(ind_log2),
            word: WordModel::new(hash_log2.saturating_sub(1).max(12)),
            matcher: MatchModel::new((hash_log2 + 2).min(24)),
            mixer: Mixer::new(NUM_CHAR_CLASSES),
            sse1: Sse::new(256, 400),
            sse2: Sse::new(NUM_CHAR_CLASSES * 256, 300),
            sse3: Sse::new(8 * 256, 250),
            hist: [0; 16],
            alpha_hist: [0; 4],
            line_pos: 0,
            in_xml: 0,
            bracket_depth: 0,
            bit_pos: 0,
            partial: 1,
        };
        pred.pretrain(&crate::preprocess::pretrain_bytes(false));
        pred
    }

    /// Warm up statistical contexts (`CM`, `PPM`, `Word`, `Order0`, `Order1`, `Indirect`)
    /// without polluting `ByteTransformer`, `SemCache`, `ByteLstm`, `MatchModel`, or `Mixer`.
    pub fn pretrain(&mut self, bytes: &[u8]) {
        self.refresh_byte_contexts();
        for &byte in bytes {
            self.bit_pos = 0;
            self.partial = 1;
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                let partial_ctx = self.partial as usize;
                let partial_after = (self.partial << 1) | bit;
                let bp = self.bit_pos;

                self.order0.update(partial_ctx, bit);
                self.order1.update(partial_ctx, bit);
                self.order2.update(bit, bp, partial_after);
                self.order3.update(bit, bp, partial_after);
                self.order4.update(bit, bp, partial_after);
                self.order5.update(bit, bp, partial_after);
                self.order6.update(bit, bp, partial_after);
                self.order8.update(bit, bp, partial_after);
                self.order10.update(bit, bp, partial_after);
                self.order12.update(bit, bp, partial_after);
                self.order14.update(bit, bp, partial_after);
                self.case6.update(bit, bp, partial_after);
                self.alpha4.update(bit, bp, partial_after);
                self.skip_gap1.update(bit, bp, partial_after);
                self.skip_13.update(bit, bp, partial_after);
                self.skip_24.update(bit, bp, partial_after);
                self.skip_124.update(bit, bp, partial_after);
                self.col_ctx.update(bit, bp, partial_after);
                self.ind3.update_bit(bp, bit);
                self.ind4.update_bit(bp, bit);
                self.ind5.update_bit(bp, bit);
                self.word.update_all_l5(bit, bp, partial_after);

                self.bit_pos += 1;
                self.partial = partial_after;
            }
            self.hist.copy_within(0..15, 1);
            self.hist[0] = byte;
            if byte.is_ascii_alphanumeric() {
                self.alpha_hist.copy_within(0..3, 1);
                self.alpha_hist[0] = byte.to_ascii_lowercase();
            }
            self.ind3.on_byte_complete(byte);
            self.ind4.on_byte_complete(byte);
            self.ind5.on_byte_complete(byte);
            self.ppm.on_byte_complete(byte);
            self.word.advance_byte(byte);
            self.refresh_byte_contexts();
        }
        self.hist = [0; 16];
        self.alpha_hist = [0; 4];
        self.line_pos = 0;
        self.in_xml = 0;
        self.bracket_depth = 0;
        self.bit_pos = 0;
        self.partial = 1;
        self.word.reset_cursors();
        self.refresh_byte_contexts();
    }

    #[inline(always)]
    fn refresh_byte_contexts(&mut self) {
        let mut h = 0u64;
        let mut hashes = [0u64; 16];
        for (i, &b) in self.hist.iter().enumerate() {
            h = h.wrapping_mul(1315423911).wrapping_add((b as u64) + 1);
            hashes[i] = h;
        }
        let b1 = self.hist[0] as u64;
        let b2 = self.hist[1] as u64;
        let b3 = self.hist[2] as u64;
        let b4 = self.hist[3] as u64;

        let mut hc = 0u64;
        for &b in &self.hist[..6] {
            let lb = b.to_ascii_lowercase() as u64;
            hc = hc.wrapping_mul(1315423911).wrapping_add(lb + 1);
        }
        let a_hash = ((self.alpha_hist[3] as u64) << 24)
            | ((self.alpha_hist[2] as u64) << 16)
            | ((self.alpha_hist[1] as u64) << 8)
            | (self.alpha_hist[0] as u64);

        self.order1.set_prev_byte(self.hist[0]);
        self.run.on_byte_start(self.hist[0], self.hist[0] == self.hist[1]);
        self.order2.set_context(((b2 << 8) | b1) ^ 0x1001);
        self.order3.set_context(hashes[2] ^ 0x2002);
        self.order4.set_context(hashes[3] ^ 0x3003);
        self.order5.set_context(hashes[4] ^ 0x3505);
        self.order6.set_context(hashes[5] ^ 0x4004);
        self.order8.set_context(hashes[7] ^ 0x5005);
        self.order10.set_context(hashes[9] ^ 0x5505);
        self.order12.set_context(hashes[11] ^ 0x5A0A);
        self.order14.set_context(hashes[13] ^ 0x5E0E);
        self.case6.set_context(hc ^ 0xC606);
        self.alpha4.set_context(a_hash ^ 0xA404);
        self.skip_gap1.set_context(b2 ^ 0x6006);
        self.skip_13.set_context(((b3 << 8) | b1) ^ 0x7007);
        self.skip_24.set_context(((b4 << 8) | b2) ^ 0x8008);
        self.skip_124.set_context(((b4 << 16) | (b2 << 8) | b1) ^ 0x8808);

        let col_hash = ((self.line_pos.min(127) as u64) << 24)
            | ((self.in_xml as u64) << 20)
            | ((self.bracket_depth.min(7) as u64) << 16)
            | ((b2 << 8) | b1);
        self.col_ctx.set_context(col_hash ^ 0x9009);

        self.ind3.set_context(hashes[2] ^ 0xA00A);
        self.ind4.set_context(hashes[3] ^ 0xB00B);
        self.ind5.set_context(hashes[4] ^ 0xC00C);
    }

    #[inline(always)]
    pub fn predict(&mut self) -> u16 {
        let p0 = ((self.order0.predict(self.partial as usize) as u32) >> 4).clamp(1, 4095) as u16;
        let p1 = self.order1.predict(self.partial as usize);
        let prun = self.run.predict(self.bit_pos);
        let pppm = self.ppm.predict(self.partial as usize);
        let (plstm, ptf, psem, pbmix) = self.byte_mixer.predict_bits_full(self.partial as usize);
        let [mlong, mshort] = self.matcher.predict(self.bit_pos);
        let [pw1, pw2, pw3, ptok, ptitle] = self.word.predict_all_l5();

        let probs: [u16; L4B_MODELS] = [
            p0,
            p1,
            prun,
            pppm,
            plstm,
            ptf,
            psem,
            pbmix,
            self.order2.predict(),
            self.order3.predict(),
            self.order4.predict(),
            self.order5.predict(),
            self.order6.predict(),
            self.order8.predict(),
            self.order10.predict(),
            self.order12.predict(),
            self.order14.predict(),
            self.case6.predict(),
            self.alpha4.predict(),
            self.skip_gap1.predict(),
            self.skip_13.predict(),
            self.skip_24.predict(),
            self.skip_124.predict(),
            self.col_ctx.predict(),
            self.ind3.predict(self.bit_pos),
            self.ind4.predict(self.bit_pos),
            self.ind5.predict(self.bit_pos),
            pw1,
            pw2,
            pw3,
            ptok,
            ptitle,
            mlong,
            mshort,
        ];

        let cls = char_class(self.hist[0]);
        let cls2 = char_class(self.hist[1]);
        let class_ctx = (cls << 3) | (self.bit_pos as usize);
        let partial_ctx = self.partial as usize;
        let prev_byte = self.hist[0] as usize;
        let pair_ctx = ((cls2 * NUM_CHAR_CLASSES + cls) << 3) | (self.bit_pos as usize);
        let lp_bucket = (self.line_pos >> 3).min(7) as usize;
        let struct_ctx = ((self.in_xml as usize) << 6) | (lp_bucket << 3) | (self.bit_pos as usize);
        let meta_ctx = ((self.in_xml as usize) << 3) | (self.bit_pos as usize);

        let (p_mix, logit_mix) = self.mixer.predict(
            &probs,
            [pbmix, ptf, plstm, mlong],
            class_ctx,
            partial_ctx,
            prev_byte,
            pair_ctx,
            struct_ctx,
            meta_ctx,
        );

        let p_sse1 = self.sse1.predict(logit_mix, partial_ctx);
        let p_blend1 = ((3 * (p_sse1 as u32) + (p_mix as u32) + 2) >> 2) as u16;

        let sse2_ctx = (cls << 8) | partial_ctx;
        let p_sse2 = self.sse2.predict(stretch(p_blend1) as i32, sse2_ctx);
        let p_blend2 = (((p_sse2 as u32) + (p_blend1 as u32) + 1) >> 1) as u16;

        let sse3_ctx = ((self.bit_pos as usize) << 8) | prev_byte;
        let p_sse3 = self.sse3.predict(stretch(p_blend2) as i32, sse3_ctx);
        let p_final = (((p_sse3 as u32) + (p_blend2 as u32) + 1) >> 1) as u16;

        p12_to_p16(p_final.clamp(1, 4095))
    }

    #[inline(always)]
    pub fn update(&mut self, bit: u8) {
        self.update_with_ext(bit, None);
    }

    #[inline(always)]
    pub fn update_with_ext(
        &mut self,
        bit: u8,
        mut ext_next: Option<&mut dyn FnMut(&mut [f32; 256], &mut [f32; 256], &mut [f32])>,
    ) {
        let cls = char_class(self.hist[0]);
        let cls2 = char_class(self.hist[1]);
        let class_ctx = (cls << 3) | (self.bit_pos as usize);
        let partial_ctx = self.partial as usize;
        let prev_byte = self.hist[0] as usize;
        let pair_ctx = ((cls2 * NUM_CHAR_CLASSES + cls) << 3) | (self.bit_pos as usize);
        let lp_bucket = (self.line_pos >> 3).min(7) as usize;
        let struct_ctx = ((self.in_xml as usize) << 6) | (lp_bucket << 3) | (self.bit_pos as usize);
        let meta_ctx = ((self.in_xml as usize) << 3) | (self.bit_pos as usize);

        self.sse3.update(bit);
        self.sse2.update(bit);
        self.sse1.update(bit);
        self.mixer.update(
            bit,
            class_ctx,
            partial_ctx,
            prev_byte,
            pair_ctx,
            struct_ctx,
            meta_ctx,
        );

        let partial_after = (self.partial << 1) | bit;
        let bp = self.bit_pos;

        self.order0.update(partial_ctx, bit);
        self.order1.update(partial_ctx, bit);
        self.run.update(bp, bit);
        self.order2.update(bit, bp, partial_after);
        self.order3.update(bit, bp, partial_after);
        self.order4.update(bit, bp, partial_after);
        self.order5.update(bit, bp, partial_after);
        self.order6.update(bit, bp, partial_after);
        self.order8.update(bit, bp, partial_after);
        self.order10.update(bit, bp, partial_after);
        self.order12.update(bit, bp, partial_after);
        self.order14.update(bit, bp, partial_after);
        self.case6.update(bit, bp, partial_after);
        self.alpha4.update(bit, bp, partial_after);
        self.skip_gap1.update(bit, bp, partial_after);
        self.skip_13.update(bit, bp, partial_after);
        self.skip_24.update(bit, bp, partial_after);
        self.skip_124.update(bit, bp, partial_after);
        self.col_ctx.update(bit, bp, partial_after);
        self.ind3.update_bit(bp, bit);
        self.ind4.update_bit(bp, bit);
        self.ind5.update_bit(bp, bit);
        self.word.update_all_l5(bit, bp, partial_after);
        self.matcher.update(bp, bit);

        if self.bit_pos == 7 {
            let completed_byte = partial_after;
            self.hist.copy_within(0..15, 1);
            self.hist[0] = completed_byte;
            if completed_byte.is_ascii_alphanumeric() {
                self.alpha_hist.copy_within(0..3, 1);
                self.alpha_hist[0] = completed_byte.to_ascii_lowercase();
            }

            if completed_byte == b'\n' {
                self.line_pos = 0;
            } else {
                self.line_pos = self.line_pos.saturating_add(1);
            }
            match completed_byte {
                b'<' => self.in_xml = 1,
                b'>' => self.in_xml = 0,
                b'[' | b'{' => self.bracket_depth = self.bracket_depth.saturating_add(1),
                b']' | b'}' => self.bracket_depth = self.bracket_depth.saturating_sub(1),
                _ => {}
            }

            self.ind3.on_byte_complete(completed_byte);
            self.ind4.on_byte_complete(completed_byte);
            self.ind5.on_byte_complete(completed_byte);
            self.ppm.on_byte_complete(completed_byte);
            self.lstm.on_byte_complete(completed_byte);

            self.semcache.record(completed_byte);
            if let Some(ref mut tf) = self.transformer {
                tf.on_byte_complete(completed_byte);
                self.semcache.query(&tf.last_hidden);
            } else {
                if let Some(cb) = ext_next.as_mut() {
                    cb(
                        &mut self.ext_tf_probs,
                        &mut self.ext_tf_log_probs,
                        &mut self.ext_tf_hidden,
                    );
                }
                self.semcache.query(&self.ext_tf_hidden);
            }

            let next_cls = char_class(completed_byte);
            let ppm_p = self.ppm.normalized_probs();
            let (tf_p, tf_lp) = match &self.transformer {
                Some(tf) => (&tf.probs, &tf.log_probs),
                None => (&self.ext_tf_probs, &self.ext_tf_log_probs),
            };
            self.byte_mixer.step_full_logs(
                Some(completed_byte),
                next_cls,
                &ppm_p,
                &self.lstm.probs,
                &self.lstm.log_probs,
                Some(tf_p),
                Some(tf_lp),
                Some(&self.semcache.probs),
                Some(&self.semcache.log_probs),
            );

            self.word.advance_byte(completed_byte);
            self.matcher.on_byte_complete(completed_byte);
            self.refresh_byte_contexts();

            self.bit_pos = 0;
            self.partial = 1;
        } else {
            self.bit_pos += 1;
            self.partial = partial_after;
        }
    }
}
