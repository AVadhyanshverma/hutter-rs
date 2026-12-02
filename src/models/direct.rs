//! Direct collision-free Order-1 + Run-Length byte context models.

use crate::states::{StateMap, StateTable};

/// Exact Order-1 model: `(prev_byte, partial_bit_ctx)` -> 65,536 byte-state slots.
pub struct Order1Model {
    states: Vec<u8>, // 256 * 256
    state_map: StateMap,
    fsm: &'static StateTable,
    prev_byte: u8,
}

impl Order1Model {
    pub fn new() -> Self {
        Self {
            states: vec![0; 256 * 256],
            state_map: StateMap::new(256, 512),
            fsm: StateTable::global(),
            prev_byte: 0,
        }
    }

    #[inline(always)]
    pub fn set_prev_byte(&mut self, prev: u8) {
        self.prev_byte = prev;
    }

    #[inline(always)]
    pub fn predict(&self, bit_ctx: usize) -> u16 {
        let idx = ((self.prev_byte as usize) << 8) | bit_ctx;
        let s = self.states[idx];
        self.state_map.predict(s as usize)
    }

    #[inline(always)]
    pub fn update(&mut self, bit_ctx: usize, bit: u8) {
        let idx = ((self.prev_byte as usize) << 8) | bit_ctx;
        let s = self.states[idx];
        self.state_map.update(s as usize, bit);
        self.states[idx] = self.fsm.next_state(s, bit);
    }
}

impl Default for Order1Model {
    fn default() -> Self {
        Self::new()
    }
}

/// Run-length / byte-repeat model: predicts whether the current byte continues matching
/// `b[-1]` or `b[-2]` (great for repeated spaces, indentation, runs of digits/dashes).
pub struct RunModel {
    state_map: StateMap,
    run_len: u8,
    matching_prev: bool,
    prev_byte: u8,
}

impl RunModel {
    pub fn new() -> Self {
        // 512 contexts: (min(run_len, 15) * 32) + bit_pos + matching*16
        Self {
            state_map: StateMap::new(512, 400),
            run_len: 0,
            matching_prev: false,
            prev_byte: 0,
        }
    }

    #[inline(always)]
    pub fn on_byte_start(&mut self, prev: u8, same_as_prev2: bool) {
        if same_as_prev2 {
            self.run_len = self.run_len.saturating_add(1).min(15);
        } else {
            self.run_len = 0;
        }
        self.prev_byte = prev;
        self.matching_prev = true;
    }

    #[inline(always)]
    fn ctx(&self, bit_pos: u8) -> usize {
        let exp_bit = ((self.prev_byte >> (7 - bit_pos)) & 1) as usize;
        if self.matching_prev {
            ((self.run_len as usize) << 4) | ((bit_pos as usize) << 1) | exp_bit
        } else {
            256 + ((bit_pos as usize) << 1) | exp_bit
        }
    }

    #[inline(always)]
    pub fn predict(&self, bit_pos: u8) -> u16 {
        self.state_map.predict(self.ctx(bit_pos))
    }

    #[inline(always)]
    pub fn update(&mut self, bit_pos: u8, bit: u8) {
        let c = self.ctx(bit_pos);
        self.state_map.update(c, bit);
        let exp_bit = (self.prev_byte >> (7 - bit_pos)) & 1;
        if bit != exp_bit {
            self.matching_prev = false;
        }
    }
}

impl Default for RunModel {
    fn default() -> Self {
        Self::new()
    }
}
