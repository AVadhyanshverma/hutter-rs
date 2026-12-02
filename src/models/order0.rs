//! Level 1: Adaptive Order-0 Bit-Tree Model (255 bit contexts per byte).

/// Tracks `(c0, c1)` adaptive counts in a binary tree indexed `1..=255`.
/// Rescales counts when `c0 + c1` exceeds `MAX_COUNT` so it adapts to non-stationary data.
pub struct Order0Model {
    counts: [(u16, u16); 256],
}

const MAX_COUNT: u16 = 4096;

impl Order0Model {
    pub fn new() -> Self {
        Self {
            counts: [(1, 1); 256],
        }
    }

    /// Returns 16-bit probability `P(bit = 1) * 65536` in `1..=65535`.
    #[inline(always)]
    pub fn predict(&self, ctx: usize) -> u16 {
        let (c0, c1) = self.counts[ctx];
        let total = (c0 as u32) + (c1 as u32);
        let p = (((c1 as u32) << 16) / total).clamp(1, 65535);
        p as u16
    }

    #[inline(always)]
    pub fn update(&mut self, ctx: usize, bit: u8) {
        let (c0, c1) = &mut self.counts[ctx];
        if bit != 0 {
            *c1 += 1;
        } else {
            *c0 += 1;
        }
        if *c0 + *c1 >= MAX_COUNT {
            *c0 = (*c0 >> 1).max(1);
            *c1 = (*c1 >> 1).max(1);
        }
    }
}

impl Default for Order0Model {
    fn default() -> Self {
        Self::new()
    }
}
