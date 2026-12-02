//! Cache-friendly 8-byte bucket `ContextMap` with 2-way associative probing.

use crate::states::{StateMap, StateTable};

#[repr(C)]
#[derive(Clone, Copy)]
struct Bucket {
    tag: u8,
    states: [u8; 7],
}

impl Default for Bucket {
    fn default() -> Self {
        Self {
            tag: 0,
            states: [0; 7],
        }
    }
}

/// Fast 64-bit mixing hash (SplitMix64-style).
#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Maps arbitrary 64-bit byte contexts + sub-byte bit trees to adaptive 12-bit probabilities.
pub struct ContextMap {
    table: Vec<Bucket>,
    mask: usize,
    state_map: StateMap,
    states: &'static StateTable,
    // Current byte cursor state
    ctx_hash: u64,
    bucket_idx: usize,
    sub_idx: usize, // 1..=7 inside current bucket
    cur_state: u8,
}

impl ContextMap {
    /// `log2_buckets` controls size: `2^log2_buckets * 8` bytes.
    /// E.g., `log2_buckets = 20` -> 1M buckets -> 8 MB.
    pub fn new(log2_buckets: u32) -> Self {
        let len = 1usize << log2_buckets;
        Self {
            table: vec![Bucket::default(); len],
            mask: len - 1,
            state_map: StateMap::new(256, 300),
            states: StateTable::global(),
            ctx_hash: 0,
            bucket_idx: 0,
            sub_idx: 1,
            cur_state: 0,
        }
    }

    /// Set the context hash at the start of a byte (`bit_pos == 0`).
    #[inline(always)]
    pub fn set_context(&mut self, hash: u64) {
        self.ctx_hash = mix64(hash);
        self.select_bucket(self.ctx_hash);
        self.sub_idx = 1;
        self.cur_state = self.table[self.bucket_idx].states[0];
    }

    #[inline(always)]
    fn select_bucket(&mut self, h: u64) {
        let tag = ((h >> 56) as u8) | 1; // reserve 0 for empty slot
        // 4-way set-associative within a single 32-byte half-cacheline
        let base = ((h as usize) & self.mask) & !3;

        let mut victim = base;
        let mut min_score = u16::MAX;

        for slot in base..(base + 4) {
            let b = &self.table[slot];
            if b.tag == tag {
                self.bucket_idx = slot;
                return;
            }
            if b.tag == 0 {
                self.table[slot] = Bucket {
                    tag,
                    states: [0; 7],
                };
                self.bucket_idx = slot;
                return;
            }
            let score = self.states.weight(b.states[0]) as u16
                + self.states.weight(b.states[1]) as u16
                + self.states.weight(b.states[2]) as u16;
            if score < min_score {
                min_score = score;
                victim = slot;
            }
        }

        self.table[victim] = Bucket {
            tag,
            states: [0; 7],
        };
        self.bucket_idx = victim;
    }

    /// Predict 12-bit probability `P(bit = 1)` for the current bit.
    /// Returns neutral `2048` (`0.5`, logit `0`) when the context has never been seen (`cur_state == 0`).
    #[inline(always)]
    pub fn predict(&self) -> u16 {
        if self.cur_state == 0 {
            2048
        } else {
            self.state_map.predict(self.cur_state as usize)
        }
    }

    /// Update state & StateMap for `bit`, and advance sub-byte position (`bit_pos` in `0..8`,
    /// `partial_byte` is the 1-prefixed bits decoded so far BEFORE `bit`, or AFTER `bit`).
    /// Here `bit_pos` is `0..=7` and `partial` has the bits accumulated *after* pushing `bit`.
    #[inline(always)]
    pub fn update(&mut self, bit: u8, bit_pos: u8, partial_after: u8) {
        let next_s = self.states.next_state(self.cur_state, bit);
        self.table[self.bucket_idx].states[self.sub_idx - 1] = next_s;
        self.state_map.update(self.cur_state as usize, bit);

        match bit_pos {
            2 => {
                // Re-hash for bits 3, 4, 5 using top 3 bits (`partial_after & 0x07`)
                let h = mix64(self.ctx_hash ^ ((partial_after as u64) << 17) ^ 0xA5A5_5A5A);
                self.select_bucket(h);
                self.sub_idx = 1;
            }
            5 => {
                // Re-hash for bits 6, 7 using top 6 bits (`partial_after & 0x3F`)
                let h = mix64(self.ctx_hash ^ ((partial_after as u64) << 23) ^ 0x55AA_CC33);
                self.select_bucket(h);
                self.sub_idx = 1;
            }
            7 => {
                // Byte finished; `set_context` will be called before next byte.
                return;
            }
            _ => {
                self.sub_idx = (self.sub_idx << 1) | (bit as usize);
            }
        }
        self.cur_state = self.table[self.bucket_idx].states[self.sub_idx - 1];
    }
}
