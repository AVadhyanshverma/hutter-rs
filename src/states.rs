//! Compact 256-state bit-history FSM (`StateTable`) and adaptive `StateMap`.
//!
//! Each byte in a context map encodes a quantized `(n0, n1)` bit history in `u8`,
//! while `StateMap` learns the empirical probability of each state on the fly.

use std::sync::OnceLock;

/// Deterministic 256-state bit history transition table.
/// States track `(n0, n1)` counts with non-stationary rescaling so models adapt
/// rapidly when text shifts between prose, XML, numbers, and tables.
pub struct StateTable {
    next: [[u8; 2]; 256],
    weights: [u8; 256],
}

impl StateTable {
    pub fn global() -> &'static Self {
        static TABLE: OnceLock<StateTable> = OnceLock::new();
        TABLE.get_or_init(Self::build)
    }

    fn build() -> Self {
        // Map each state id 0..=255 to a canonical (n0, n1) pair and reverse lookup.
        // We allocate states greedily by BFS from (0, 0) using PAQ-style aging:
        // when counts get large or one side grows after the opposite side was seen,
        // the opposite count is halved so recent bits dominate.
        let mut pairs: Vec<(u8, u8)> = Vec::with_capacity(256);
        let mut index = [[255u8; 64]; 64];

        let mut push_pair = |n0: u8, n1: u8, pairs: &mut Vec<(u8, u8)>| -> u8 {
            let a = n0.min(63);
            let b = n1.min(63);
            if index[a as usize][b as usize] != 255 {
                return index[a as usize][b as usize];
            }
            if pairs.len() < 256 {
                let id = pairs.len() as u8;
                pairs.push((a, b));
                index[a as usize][b as usize] = id;
                id
            } else {
                255
            }
        };

        // Pre-populate reachable low-count states: keep ALL (n0, n1) with total <= 15 exact (136 states),
        // then pure runs and skewed/quantized pairs up to 256 states.
        push_pair(0, 0, &mut pairs);
        for total in 1u8..=15 {
            for n0 in 0..=total {
                push_pair(n0, total - n0, &mut pairs);
            }
        }
        // Pure runs up to 45
        for n in 16u8..=45 {
            push_pair(n, 0, &mut pairs);
            push_pair(0, n, &mut pairs);
        }
        // Nearly-pure runs (1 or 2 exceptions)
        for n in 15u8..=28 {
            push_pair(n, 1, &mut pairs);
            push_pair(1, n, &mut pairs);
            push_pair(n, 2, &mut pairs);
            push_pair(2, n, &mut pairs);
        }
        // Coarser grid for mixed counts up to 36
        for n0 in (3u8..=36).step_by(3) {
            for n1 in (3u8..=36).step_by(3) {
                if pairs.len() < 256 {
                    push_pair(n0, n1, &mut pairs);
                }
            }
        }
        // Fill any remaining slots if < 256
        'fill: for n0 in 0u8..48 {
            for n1 in 0u8..48 {
                if pairs.len() == 256 {
                    break 'fill;
                }
                push_pair(n0, n1, &mut pairs);
            }
        }

        let snap = |mut n0: u8, mut n1: u8| -> u8 {
            loop {
                let a = n0.min(63) as usize;
                let b = n1.min(63) as usize;
                if index[a][b] != 255 {
                    return index[a][b];
                }
                if n0 >= n1 && n0 > 1 {
                    n0 -= 1;
                } else if n1 > 1 {
                    n1 -= 1;
                } else {
                    n0 >>= 1;
                    n1 >>= 1;
                }
            }
        };

        let mut next = [[0u8; 2]; 256];
        for (s, &(n0, n1)) in pairs.iter().enumerate() {
            for bit in 0u8..=1 {
                let (mut a, mut b) = (n0, n1);
                if bit == 0 {
                    a = a.saturating_add(1);
                    if a + b > 20 && b > 3 {
                        b = (b * 3) >> 2;
                    }
                    if a > 42 {
                        a = 32;
                        b = (b * 3) >> 2;
                    }
                } else {
                    b = b.saturating_add(1);
                    if a + b > 20 && a > 3 {
                        a = (a * 3) >> 2;
                    }
                    if b > 42 {
                        b = 32;
                        a = (a * 3) >> 2;
                    }
                }
                next[s][bit as usize] = snap(a, b);
            }
        }

        let mut weights = [0u8; 256];
        for (s, &(n0, n1)) in pairs.iter().enumerate() {
            weights[s] = n0.saturating_add(n1);
        }

        Self { next, weights }
    }

    #[inline(always)]
    pub fn next_state(&self, state: u8, bit: u8) -> u8 {
        self.next[state as usize][(bit & 1) as usize]
    }

    #[inline(always)]
    pub fn weight(&self, state: u8) -> u8 {
        self.weights[state as usize]
    }
}

/// Adaptive probability map: maps discrete state/context indices to 12-bit probabilities
/// and learns online via count-decayed updates (exact PAQ/`cmix` StateMap style).
pub struct StateMap {
    /// Upper 22 bits = probability `0..=4_194_303`, lower 10 bits = sample count `0..=1023`.
    table: Vec<u32>,
    limit: u32,
}

impl StateMap {
    pub fn new(size: usize, limit: u32) -> Self {
        Self {
            table: vec![1u32 << 31; size], // init p = 0.5, count = 0
            limit: limit.min(1023),
        }
    }

    /// Returns 12-bit probability `1..=4095` for `ctx`.
    #[inline(always)]
    pub fn predict(&self, ctx: usize) -> u16 {
        ((self.table[ctx] >> 20) as u16).clamp(1, 4095)
    }

    /// Update `ctx` toward `bit` (`0` or `1`) with adaptive rate `1 / (count + 2)`.
    #[inline(always)]
    pub fn update(&mut self, ctx: usize, bit: u8) {
        let val = self.table[ctx];
        let count = val & 1023;
        let p = val >> 10; // 22-bit probability
        let target: u32 = if bit != 0 { (1 << 22) - 1 } else { 0 };
        let new_p = if target >= p {
            p + ((target - p) / (count + 2))
        } else {
            p - ((p - target) / (count + 2))
        };
        let new_count = (count + 1).min(self.limit);
        self.table[ctx] = (new_p << 10) | new_count;
    }
}
