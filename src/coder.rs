//! 32-bit bit-level Arithmetic Encoder & Decoder (PAQ / cmix style).
//!
//! Probabilities `p` are 16-bit fixed-point integers in `1..=65535` representing
//! `P(bit = 1) = p / 65536`.

/// Convert a float probability in `(0.0, 1.0)` to a valid 16-bit integer in `1..=65535`.
#[inline(always)]
pub fn discretize_prob(p: f32) -> u16 {
    if !p.is_finite() {
        return 32768;
    }
    let clamped = p.clamp(0.0, 1.0);
    ((1.0 + 65534.0 * clamped) as u16).clamp(1, 65535)
}

pub struct Encoder {
    x1: u32,
    x2: u32,
    out: Vec<u8>,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            x1: 0,
            x2: u32::MAX,
            out: Vec::new(),
        }
    }

    /// Encode a single bit (`0` or `1`) given `p = P(bit = 1) * 65536` in `1..=65535`.
    #[inline(always)]
    pub fn encode_bit(&mut self, p: u16, bit: u8) {
        debug_assert!(p >= 1);
        let range = (self.x2 - self.x1) as u64;
        let xmid = self.x1 + ((range * (p as u64)) >> 16) as u32;

        if bit != 0 {
            self.x2 = xmid;
        } else {
            self.x1 = xmid + 1;
        }

        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
        }
    }

    /// Flush remaining bytes into `dst` and return total encoded byte count.
    pub fn finish(mut self, dst: &mut Vec<u8>) -> usize {
        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
        }
        self.out.push((self.x2 >> 24) as u8);
        let n = self.out.len();
        dst.extend_from_slice(&self.out);
        n
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Decoder<'a> {
    x1: u32,
    x2: u32,
    x: u32,
    data: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            x1: 0,
            x2: u32::MAX,
            x: 0,
            data,
            pos: 0,
        };
        for _ in 0..4 {
            dec.x = (dec.x << 8) | (dec.read_byte() as u32);
        }
        dec
    }

    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    /// Decode a single bit (`0` or `1`) given the exact same `p` used by `Encoder`.
    #[inline(always)]
    pub fn decode_bit(&mut self, p: u16) -> u8 {
        debug_assert!(p >= 1);
        let range = (self.x2 - self.x1) as u64;
        let xmid = self.x1 + ((range * (p as u64)) >> 16) as u32;

        let bit = if self.x <= xmid {
            self.x2 = xmid;
            1
        } else {
            self.x1 = xmid + 1;
            0
        };

        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
            self.x = (self.x << 8) | (self.read_byte() as u32);
        }

        bit
    }
}
