//! Dual-Range History Match Model: tracks both a deep long match (`h12`/`h8`)
//! and a fast short match (`h6`/`h4`) with 4-way hash buckets, predicting bits
//! conditioned on match length and expected bit.

use crate::models::context_map::mix64;
use crate::states::StateMap;

struct MatchCursor {
    match_pos: usize,
    match_len: usize,
    expected_byte: u8,
    min_len: usize,
    state_map: StateMap,
}

impl MatchCursor {
    fn new(min_len: usize) -> Self {
        Self {
            match_pos: 0,
            match_len: 0,
            expected_byte: 0,
            min_len,
            // 64 length buckets * 8 bit_pos * 2 exp_bit = 1024 contexts
            state_map: StateMap::new(1024, 512),
        }
    }

    #[inline(always)]
    fn ctx(&self, bit_pos: u8) -> usize {
        if self.match_len == 0 {
            0
        } else {
            let len_bucket = ((self.match_len - self.min_len + 1).min(63)).max(1);
            let exp_bit = ((self.expected_byte >> (7 - bit_pos)) & 1) as usize;
            (len_bucket << 4) | ((bit_pos as usize) << 1) | exp_bit
        }
    }

    #[inline(always)]
    fn predict(&self, bit_pos: u8) -> u16 {
        self.state_map.predict(self.ctx(bit_pos))
    }

    #[inline(always)]
    fn update_bit(&mut self, bit_pos: u8, bit: u8) {
        let c = self.ctx(bit_pos);
        self.state_map.update(c, bit);
        if self.match_len > 0 && ((self.expected_byte >> (7 - bit_pos)) & 1) != bit {
            self.match_len = 0;
        }
    }
}

pub struct MatchModel {
    history: Vec<u8>,
    table_long: Vec<u32>,  // 4-way buckets for h12 / h8
    table_short: Vec<u32>, // 4-way buckets for h6 / h4
    mask: usize,
    long_cursor: MatchCursor,
    short_cursor: MatchCursor,
}

impl MatchModel {
    pub fn new(log2_table: u32) -> Self {
        let len = (1usize << log2_table).max(16);
        Self {
            history: Vec::with_capacity(1 << 20),
            table_long: vec![0; len],
            table_short: vec![0; len],
            mask: len - 1,
            long_cursor: MatchCursor::new(7),
            short_cursor: MatchCursor::new(3),
        }
    }

    #[inline(always)]
    fn hash_tail(buf: &[u8], k: usize) -> usize {
        let n = buf.len();
        let mut h = 0x1234_5678_9ABC_DEF0u64 ^ (k as u64);
        for &b in &buf[n - k..n] {
            h = h.wrapping_mul(1099511628211).wrapping_add(b as u64 + 1);
        }
        mix64(h) as usize
    }

    fn search_bucket(
        &self,
        table: &[u32],
        base_slot: usize,
        n: usize,
        min_back: usize,
    ) -> Option<(usize, usize)> {
        let base = (base_slot & self.mask) & !3;
        let mut best_cand = 0usize;
        let mut best_back = 0usize;
        for slot in base..(base + 4) {
            let cand_raw = table[slot];
            if cand_raw > 0 {
                let cand = cand_raw as usize;
                if cand >= min_back && cand < n {
                    let mut back = 0usize;
                    while back < 64
                        && back < cand
                        && back < n
                        && self.history[cand - 1 - back] == self.history[n - 1 - back]
                    {
                        back += 1;
                    }
                    if back >= min_back && back > best_back {
                        best_back = back;
                        best_cand = cand;
                    }
                }
            }
        }
        if best_back >= min_back {
            Some((best_cand, best_back))
        } else {
            None
        }
    }

    #[inline(always)]
    fn insert_bucket(table: &mut [u32], mask: usize, base_slot: usize, n: u32) {
        let base = (base_slot & mask) & !3;
        table[base + 3] = table[base + 2];
        table[base + 2] = table[base + 1];
        table[base + 1] = table[base];
        table[base] = n;
    }

    /// Push completed `byte` and refresh long & short match cursors for the next byte.
    #[inline(always)]
    pub fn on_byte_complete(&mut self, byte: u8) {
        self.history.push(byte);
        let n = self.history.len();

        for cursor in [&mut self.long_cursor, &mut self.short_cursor] {
            if cursor.match_len > 0 {
                if byte == cursor.expected_byte {
                    cursor.match_pos += 1;
                    cursor.match_len = (cursor.match_len + 1).min(255);
                } else {
                    cursor.match_len = 0;
                }
            }
        }

        if n >= 12 {
            let h12 = Self::hash_tail(&self.history, 12);
            let h8 = Self::hash_tail(&self.history, 8);
            let h6 = Self::hash_tail(&self.history, 6);
            let h4 = Self::hash_tail(&self.history, 4);

            if self.long_cursor.match_len == 0 {
                if let Some((cand, back)) = self
                    .search_bucket(&self.table_long, h12, n, 7)
                    .or_else(|| self.search_bucket(&self.table_long, h8, n, 7))
                {
                    self.long_cursor.match_pos = cand;
                    self.long_cursor.match_len = back;
                }
            }
            if self.short_cursor.match_len == 0 {
                if let Some((cand, back)) = self
                    .search_bucket(&self.table_short, h6, n, 3)
                    .or_else(|| self.search_bucket(&self.table_short, h4, n, 3))
                {
                    self.short_cursor.match_pos = cand;
                    self.short_cursor.match_len = back;
                }
            }

            Self::insert_bucket(&mut self.table_long, self.mask, h12, n as u32);
            Self::insert_bucket(&mut self.table_long, self.mask, h8, n as u32);
            Self::insert_bucket(&mut self.table_short, self.mask, h6, n as u32);
            Self::insert_bucket(&mut self.table_short, self.mask, h4, n as u32);
        } else if n >= 4 {
            let h4 = Self::hash_tail(&self.history, 4);
            if self.short_cursor.match_len == 0 {
                if let Some((cand, back)) = self.search_bucket(&self.table_short, h4, n, 3) {
                    self.short_cursor.match_pos = cand;
                    self.short_cursor.match_len = back;
                }
            }
            Self::insert_bucket(&mut self.table_short, self.mask, h4, n as u32);
        }

        for cursor in [&mut self.long_cursor, &mut self.short_cursor] {
            if cursor.match_len > 0 && cursor.match_pos < n {
                cursor.expected_byte = self.history[cursor.match_pos];
            } else {
                cursor.match_len = 0;
            }
        }
    }

    #[inline(always)]
    pub fn predict(&self, bit_pos: u8) -> [u16; 2] {
        [
            self.long_cursor.predict(bit_pos),
            self.short_cursor.predict(bit_pos),
        ]
    }

    #[inline(always)]
    pub fn update(&mut self, bit_pos: u8, bit: u8) {
        self.long_cursor.update_bit(bit_pos, bit);
        self.short_cursor.update_bit(bit_pos, bit);
    }
}
