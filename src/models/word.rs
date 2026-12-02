//! Word & XML-tag context tracker feeding ContextMaps.

use crate::models::context_map::{mix64, ContextMap};

/// Tracks hashes of current partial word, previous 2 words, skip-1 word pair,
/// non-space tokens, and current Wikipedia `<title>` topic context.
pub struct WordModel {
    cur_word: u64,
    prev_word_1: u64,
    prev_word_2: u64,
    cur_len: u8,
    // Separate hash for any non-space token (catches XML tags/links/punctuation runs)
    cur_token: u64,
    prev_token: u64,
    // Wikipedia <title>...</title> tracking (Mode 1 tokens 0x07 opens, 0x08 closes)
    in_title: bool,
    cur_title: u64,
    page_title: u64,

    map_w1: ContextMap,
    map_w2: ContextMap,
    map_w3: ContextMap,
    map_tok: ContextMap,
    map_title: ContextMap,
}

impl WordModel {
    pub fn new(log2_buckets: u32) -> Self {
        Self {
            cur_word: 0,
            prev_word_1: 0,
            prev_word_2: 0,
            cur_len: 0,
            cur_token: 0,
            prev_token: 0,
            in_title: false,
            cur_title: 0,
            page_title: 0,
            map_w1: ContextMap::new(log2_buckets),
            map_w2: ContextMap::new(log2_buckets),
            map_w3: ContextMap::new(log2_buckets),
            map_tok: ContextMap::new(log2_buckets),
            map_title: ContextMap::new(log2_buckets),
        }
    }

    pub fn reset_cursors(&mut self) {
        self.cur_word = 0;
        self.prev_word_1 = 0;
        self.prev_word_2 = 0;
        self.cur_len = 0;
        self.cur_token = 0;
        self.prev_token = 0;
        self.in_title = false;
        self.cur_title = 0;
        self.page_title = 0;
    }

    /// Call once at each byte boundary after feeding `last_byte`.
    #[inline(always)]
    pub fn advance_byte(&mut self, last_byte: u8) {
        // Track Wikipedia Mode 1 `<page><title>` (0x07) ... `</title>` (0x08)
        if last_byte == 0x07 {
            self.in_title = true;
            self.cur_title = 0x5449_544C_45u64;
        } else if last_byte == 0x08 && self.in_title {
            self.page_title = mix64(self.cur_title);
            self.in_title = false;
        } else if self.in_title {
            let norm = last_byte.to_ascii_lowercase() as u64;
            self.cur_title = self.cur_title.wrapping_mul(1315423911).wrapping_add(norm + 1);
        }

        let is_word_byte = last_byte.is_ascii_alphabetic();
        if is_word_byte {
            let lower = last_byte.to_ascii_lowercase() as u64;
            self.cur_word = self.cur_word.wrapping_mul(1315423911).wrapping_add(lower + 1);
            self.cur_len = self.cur_len.saturating_add(1);
        } else if self.cur_len > 0 {
            self.prev_word_2 = self.prev_word_1;
            self.prev_word_1 = self.cur_word;
            self.cur_word = 0;
            self.cur_len = 0;
        }

        if last_byte > b' ' && last_byte != b'<' && last_byte != b'>' {
            self.cur_token = self
                .cur_token
                .wrapping_mul(16777619)
                .wrapping_add(last_byte as u64 + 1);
        } else {
            if self.cur_token != 0 {
                self.prev_token = self.cur_token;
                self.cur_token = 0;
            }
            self.prev_token = mix64(self.prev_token ^ (last_byte as u64));
        }

        let h1 = self.cur_word ^ mix64(self.prev_word_1 ^ (last_byte as u64));
        let h2 = self.cur_word
            ^ mix64(self.prev_word_1)
            ^ mix64(self.prev_word_2 ^ ((self.cur_len as u64) << 8));
        let h3 = self.cur_word
            ^ mix64(self.prev_word_2 ^ ((last_byte as u64) << 8))
            ^ ((self.cur_len as u64) << 16);
        let ht = self.cur_token ^ mix64(self.prev_token ^ ((last_byte as u64) << 16));
        let h_title = self.page_title
            ^ mix64(self.cur_word ^ ((last_byte as u64) << 24));

        self.map_w1.set_context(h1);
        self.map_w2.set_context(h2);
        self.map_w3.set_context(h3);
        self.map_tok.set_context(ht);
        self.map_title.set_context(h_title);
    }

    #[inline(always)]
    pub fn predict_all(&self) -> [u16; 3] {
        [
            self.map_w1.predict(),
            self.map_w2.predict(),
            self.map_tok.predict(),
        ]
    }

    #[inline(always)]
    pub fn predict_all_l5(&self) -> [u16; 5] {
        [
            self.map_w1.predict(),
            self.map_w2.predict(),
            self.map_w3.predict(),
            self.map_tok.predict(),
            self.map_title.predict(),
        ]
    }

    #[inline(always)]
    pub fn update_all(&mut self, bit: u8, bit_pos: u8, partial_after: u8) {
        self.map_w1.update(bit, bit_pos, partial_after);
        self.map_w2.update(bit, bit_pos, partial_after);
        self.map_tok.update(bit, bit_pos, partial_after);
    }

    #[inline(always)]
    pub fn update_all_l5(&mut self, bit: u8, bit_pos: u8, partial_after: u8) {
        self.map_w1.update(bit, bit_pos, partial_after);
        self.map_w2.update(bit, bit_pos, partial_after);
        self.map_w3.update(bit, bit_pos, partial_after);
        self.map_tok.update(bit, bit_pos, partial_after);
        self.map_title.update(bit, bit_pos, partial_after);
    }
}
