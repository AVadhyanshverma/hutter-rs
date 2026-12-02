//! Indirect byte-prediction model: maps context hashes to the last 2 bytes
//! observed in that context, then predicts bit probabilities conditioned on
//! `(predicted_byte_match, bit_pos, expected_bit)`.

use crate::models::context_map::mix64;
use crate::states::StateMap;

#[derive(Clone, Copy, Default)]
struct IndirectSlot {
    tag: u16,
    b1: u8,    // most recent byte in this context
    b2: u8,    // second most recent byte in this context
    count: u8, // repeat confidence for b1 (0..=7)
}

pub struct IndirectModel {
    table: Vec<IndirectSlot>,
    mask: usize,
    state_map: StateMap,
    cand1: u8,
    cand2: u8,
    conf: u8,
    match1: bool,
    match2: bool,
    last_slot: usize,
    last_tag: u16,
}

impl IndirectModel {
    pub fn new(log2_slots: u32) -> Self {
        let len = 1usize << log2_slots;
        Self {
            table: vec![IndirectSlot::default(); len],
            mask: len - 1,
            // 16 unseen + 8*16 cand1*(conf 0..7) + 16 cand2 = 160 -> pad 256
            state_map: StateMap::new(256, 400),
            cand1: 0,
            cand2: 0,
            conf: 0,
            match1: false,
            match2: false,
            last_slot: 0,
            last_tag: 0,
        }
    }

    #[inline(always)]
    pub fn set_context(&mut self, hash: u64) {
        let h = mix64(hash);
        let idx = (h as usize) & self.mask;
        let tag = ((h >> 48) as u16) | 1;
        self.last_slot = idx;
        self.last_tag = tag;

        let slot = self.table[idx];
        if slot.tag == tag {
            self.cand1 = slot.b1;
            self.cand2 = slot.b2;
            self.conf = slot.count.min(7);
            self.match1 = true;
            self.match2 = slot.b2 != slot.b1;
        } else {
            self.conf = 0;
            self.match1 = false;
            self.match2 = false;
        }
    }

    #[inline(always)]
    fn ctx(&self, bit_pos: u8) -> usize {
        if self.match1 {
            let exp = ((self.cand1 >> (7 - bit_pos)) & 1) as usize;
            16 + ((self.conf as usize) << 4) + ((bit_pos as usize) << 1) + exp
        } else if self.match2 {
            let exp = ((self.cand2 >> (7 - bit_pos)) & 1) as usize;
            144 + ((bit_pos as usize) << 1) + exp
        } else {
            bit_pos as usize
        }
    }

    #[inline(always)]
    pub fn predict(&self, bit_pos: u8) -> u16 {
        self.state_map.predict(self.ctx(bit_pos))
    }

    #[inline(always)]
    pub fn update_bit(&mut self, bit_pos: u8, bit: u8) {
        let c = self.ctx(bit_pos);
        self.state_map.update(c, bit);
        if self.match1 && ((self.cand1 >> (7 - bit_pos)) & 1) != bit {
            self.match1 = false;
        }
        if self.match2 && ((self.cand2 >> (7 - bit_pos)) & 1) != bit {
            self.match2 = false;
        }
    }

    #[inline(always)]
    pub fn on_byte_complete(&mut self, byte: u8) {
        let slot = &mut self.table[self.last_slot];
        if slot.tag == self.last_tag {
            if slot.b1 == byte {
                slot.count = slot.count.saturating_add(1).min(7);
            } else {
                slot.b2 = slot.b1;
                slot.b1 = byte;
                slot.count = 0;
            }
        } else {
            *slot = IndirectSlot {
                tag: self.last_tag,
                b1: byte,
                b2: byte,
                count: 0,
            };
        }
    }
}
