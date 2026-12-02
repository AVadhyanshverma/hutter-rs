//! Fixed-point logistic math (`stretch` & `squash`) for deterministic mixing.
//!
//! Probabilities are 12-bit integers in `1..=4095` (`2048 = 0.5`).
//! Logits are `i32` scaled by `256` (`256 = logit 1.0`).

use std::sync::OnceLock;

pub const PROB12_MAX: u16 = 4095;
pub const LOGIT_OFFSET: i32 = 2048;

struct Tables {
    squash: [u16; 4096],
    stretch: [i16; 4096],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut squash = [0u16; 4096];
        for (i, slot) in squash.iter_mut().enumerate() {
            let x = (i as i32 - LOGIT_OFFSET) as f64 / 256.0;
            let s = 1.0 / (1.0 + (-x).exp());
            *slot = ((s * 4096.0).round() as i32).clamp(1, 4095) as u16;
        }

        let mut stretch = [0i16; 4096];
        for (p, slot) in stretch.iter_mut().enumerate() {
            let pf = (p as f64).clamp(1.0, 4095.0) / 4096.0;
            let l = (pf / (1.0 - pf)).ln() * 256.0;
            *slot = l.round() as i16;
        }

        Tables { squash, stretch }
    })
}

/// Map fixed-point logit (`256 == 1.0`) to 12-bit probability `1..=4095`.
#[inline(always)]
pub fn squash(logit: i32) -> u16 {
    let idx = (logit + LOGIT_OFFSET).clamp(0, 4095) as usize;
    tables().squash[idx]
}

/// Map 12-bit probability `1..=4095` to fixed-point logit (`256 == 1.0`).
#[inline(always)]
pub fn stretch(p12: u16) -> i16 {
    tables().stretch[(p12 as usize).min(4095)]
}

/// Convert 12-bit probability `1..=4095` to 16-bit probability `1..=65535` for the coder.
#[inline(always)]
pub fn p12_to_p16(p12: u16) -> u16 {
    ((p12 as u32) << 4).clamp(1, 65535) as u16
}
