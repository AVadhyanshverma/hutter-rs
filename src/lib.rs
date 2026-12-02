pub mod coder;
pub mod math;
pub mod mixer;
pub mod models;
pub mod predictor;
pub mod preprocess;
pub mod states;

use coder::{Decoder, Encoder};
use models::order0::Order0Model;
use models::transformer::ByteTransformer;
use predictor::{Level2Predictor, Level4BPredictor, Level4Predictor};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Compress raw bytes using Level 1 (Arithmetic Coder + Order-0 Bit-Tree Model).
/// Wire format: `[u64 LE uncompressed_len] + [arithmetic stream]`.
pub fn compress_order0(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + input.len());
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());

    let mut enc = Encoder::new();
    let mut model = Order0Model::new();

    for &byte in input {
        let mut ctx = 1usize;
        for shift in (0..8).rev() {
            let bit = ((byte >> shift) & 1) as u8;
            let p = model.predict(ctx);
            enc.encode_bit(p, bit);
            model.update(ctx, bit);
            ctx = (ctx << 1) | (bit as usize);
        }
    }

    enc.finish(&mut out);
    out
}

/// Decompress bytes produced by `compress_order0`.
pub fn decompress_order0(compressed: &[u8]) -> Result<Vec<u8>, &'static str> {
    if compressed.len() < 8 {
        return Err("compressed buffer too short for length header");
    }
    let len_u64 = u64::from_le_bytes(compressed[..8].try_into().unwrap());
    let len = usize::try_from(len_u64).map_err(|_| "uncompressed length exceeds usize")?;
    let mut out = Vec::with_capacity(len.min(64 * 1024 * 1024));

    let mut dec = Decoder::new(&compressed[8..]);
    let mut model = Order0Model::new();

    for _ in 0..len {
        let mut ctx = 1usize;
        let mut byte = 0u8;
        for _ in 0..8 {
            let p = model.predict(ctx);
            let bit = dec.decode_bit(p);
            model.update(ctx, bit);
            ctx = (ctx << 1) | (bit as usize);
            byte = (byte << 1) | bit;
        }
        out.push(byte);
    }

    Ok(out)
}

/// Compress raw bytes using Level 2 (Context Mixing + Logistic Mixer + 2-stage SSE).
/// Wire format: `[u64 LE uncompressed_len] + [u8 hash_log2] + [arithmetic stream]`.
pub fn compress_cm(input: &[u8], hash_log2: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + input.len() / 2);
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());
    out.push(hash_log2 as u8);

    let mut enc = Encoder::new();
    let mut pred = Level2Predictor::new(hash_log2);

    for &byte in input {
        for shift in (0..8).rev() {
            let bit = (byte >> shift) & 1;
            let p = pred.predict();
            enc.encode_bit(p, bit);
            pred.update(bit);
        }
    }

    enc.finish(&mut out);
    out
}

/// Decompress bytes produced by `compress_cm`.
pub fn decompress_cm(compressed: &[u8]) -> Result<Vec<u8>, &'static str> {
    if compressed.len() < 9 {
        return Err("compressed buffer too short for header");
    }
    let len_u64 = u64::from_le_bytes(compressed[..8].try_into().unwrap());
    let len = usize::try_from(len_u64).map_err(|_| "uncompressed length exceeds usize")?;
    let hash_log2 = compressed[8] as u32;
    if !(10..=26).contains(&hash_log2) {
        return Err("invalid hash_log2 in header");
    }
    let mut out = Vec::with_capacity(len.min(64 * 1024 * 1024));

    let mut dec = Decoder::new(&compressed[9..]);
    let mut pred = Level2Predictor::new(hash_log2);

    for _ in 0..len {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p = pred.predict();
            let bit = dec.decode_bit(p);
            pred.update(bit);
            byte = (byte << 1) | bit;
        }
        out.push(byte);
    }

    Ok(out)
}

/// Compress raw bytes using Level 3 (Reversible Wikipedia XML + WRT Preprocessing + Level 2 CM).
pub fn compress_l3(input: &[u8], hash_log2: u32) -> Vec<u8> {
    let pre = preprocess::encode(input);
    compress_cm(&pre, hash_log2)
}

/// Decompress bytes produced by `compress_l3`.
pub fn decompress_l3(compressed: &[u8]) -> Result<Vec<u8>, &'static str> {
    let pre = decompress_cm(compressed)?;
    preprocess::decode(&pre)
}

/// Compress raw bytes using Level 4A (XML/Timestamp/ID Preprocess + Deep CM + Online ByteLSTM + ByteMixer + 3-stage SSE).
pub fn compress_l4(input: &[u8], hash_log2: u32) -> Vec<u8> {
    let pre = preprocess::encode(input);
    let mut out = Vec::with_capacity(9 + pre.len() / 2);
    out.extend_from_slice(&(pre.len() as u64).to_le_bytes());
    out.push(hash_log2 as u8);

    let mut enc = Encoder::new();
    let mut pred = Level4Predictor::new(hash_log2);

    for &byte in &pre {
        for shift in (0..8).rev() {
            let bit = (byte >> shift) & 1;
            let p = pred.predict();
            enc.encode_bit(p, bit);
            pred.update(bit);
        }
    }

    enc.finish(&mut out);
    out
}

/// Decompress bytes produced by `compress_l4`.
pub fn decompress_l4(compressed: &[u8]) -> Result<Vec<u8>, &'static str> {
    if compressed.len() < 9 {
        return Err("compressed buffer too short for header");
    }
    let len_u64 = u64::from_le_bytes(compressed[..8].try_into().unwrap());
    let len = usize::try_from(len_u64).map_err(|_| "uncompressed length exceeds usize")?;
    let hash_log2 = compressed[8] as u32;
    if !(10..=26).contains(&hash_log2) {
        return Err("invalid hash_log2 in header");
    }
    let mut pre = Vec::with_capacity(len.min(64 * 1024 * 1024));

    let mut dec = Decoder::new(&compressed[9..]);
    let mut pred = Level4Predictor::new(hash_log2);

    for _ in 0..len {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p = pred.predict();
            let bit = dec.decode_bit(p);
            pred.update(bit);
            byte = (byte << 1) | bit;
        }
        pre.push(byte);
    }

    preprocess::decode(&pre)
}

fn format_duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let rem = s % 60;
    if h > 0 {
        format!("{h}h{m:02}m{rem:02}s")
    } else if m > 0 {
        format!("{m}m{rem:02}s")
    } else {
        format!("{rem}s")
    }
}

/// Run `work(&progress)` while printing periodic live `%`, throughput, and ETA when `total_bytes >= 2 MB`.
fn run_with_progress<F, R>(label: &str, total_bytes: u64, work: F) -> R
where
    F: FnOnce(&AtomicU64) -> R,
{
    let progress = AtomicU64::new(0);
    if total_bytes < 2_000_000 {
        return work(&progress);
    }

    let done = AtomicBool::new(false);
    let started = Instant::now();
    std::thread::scope(|s| {
        let p_ref = &progress;
        let d_ref = &done;
        let monitor = s.spawn(move || {
            while !d_ref.load(Ordering::Acquire) {
                std::thread::park_timeout(Duration::from_secs(15));
                if d_ref.load(Ordering::Acquire) {
                    break;
                }
                let cur = p_ref.load(Ordering::Relaxed).min(total_bytes);
                let elapsed = started.elapsed().as_secs_f64().max(1e-3);
                let pct = (cur as f64) * 100.0 / (total_bytes as f64);
                let cur_mb = (cur as f64) / 1_000_000.0;
                let tot_mb = (total_bytes as f64) / 1_000_000.0;
                let rate_bps = (cur as f64) / elapsed;
                let eta_str = if cur > 0 {
                    let rem = (total_bytes - cur) as f64;
                    format_duration(rem / rate_bps)
                } else {
                    "...".to_string()
                };
                eprintln!(
                    "[{label}] {pct:5.1}% ({cur_mb:.1} / {tot_mb:.1} MB) | {:.1} KB/s | elapsed {} | ETA {eta_str}",
                    rate_bps / 1000.0,
                    format_duration(elapsed),
                );
            }
        });
        let out = work(&progress);
        done.store(true, Ordering::Release);
        monitor.thread().unpark();
        out
    })
}

fn compress_l4b_internal(
    input: &[u8],
    hash_log2: u32,
    weights_path: &Path,
    progress: Option<&AtomicU64>,
) -> Result<Vec<u8>, String> {
    let tf = ByteTransformer::load(weights_path).map_err(|e| e.to_string())?;
    let pre = preprocess::encode(input);
    let mut out = Vec::with_capacity(9 + pre.len() / 2);
    out.extend_from_slice(&(pre.len() as u64).to_le_bytes());
    out.push(hash_log2 as u8);

    let mut enc = Encoder::new();
    let mut pred = Level4BPredictor::new(hash_log2, tf);

    let mut pending = 0u64;
    for &byte in &pre {
        for shift in (0..8).rev() {
            let bit = (byte >> shift) & 1;
            let p = pred.predict();
            enc.encode_bit(p, bit);
            pred.update(bit);
        }
        pending += 1;
        if pending >= 65_536 {
            if let Some(pg) = progress {
                pg.fetch_add(pending, Ordering::Relaxed);
            }
            pending = 0;
        }
    }
    if pending > 0 {
        if let Some(pg) = progress {
            pg.fetch_add(pending, Ordering::Relaxed);
        }
    }

    enc.finish(&mut out);
    Ok(out)
}

fn decompress_l4b_internal(
    compressed: &[u8],
    weights_path: &Path,
    progress: Option<&AtomicU64>,
) -> Result<Vec<u8>, String> {
    if compressed.len() < 9 {
        return Err("compressed buffer too short for header".into());
    }
    let len_u64 = u64::from_le_bytes(compressed[..8].try_into().unwrap());
    let len = usize::try_from(len_u64).map_err(|_| "uncompressed length exceeds usize".to_string())?;
    let hash_log2 = compressed[8] as u32;
    if !(10..=26).contains(&hash_log2) {
        return Err("invalid hash_log2 in header".into());
    }
    let tf = ByteTransformer::load(weights_path).map_err(|e| e.to_string())?;
    let mut pre = Vec::with_capacity(len.min(64 * 1024 * 1024));

    let mut dec = Decoder::new(&compressed[9..]);
    let mut pred = Level4BPredictor::new(hash_log2, tf);

    let mut pending = 0u64;
    for _ in 0..len {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p = pred.predict();
            let bit = dec.decode_bit(p);
            pred.update(bit);
            byte = (byte << 1) | bit;
        }
        pre.push(byte);
        pending += 1;
        if pending >= 65_536 {
            if let Some(pg) = progress {
                pg.fetch_add(pending, Ordering::Relaxed);
            }
            pending = 0;
        }
    }
    if pending > 0 {
        if let Some(pg) = progress {
            pg.fetch_add(pending, Ordering::Relaxed);
        }
    }

    preprocess::decode(&pre).map_err(|e| e.to_string())
}

/// Compress raw bytes using Level 4B (Level 4A + Quantized HTFW ByteTransformer + SemCache).
pub fn compress_l4b<P: AsRef<Path>>(
    input: &[u8],
    hash_log2: u32,
    weights_path: P,
) -> Result<Vec<u8>, String> {
    let w_path = weights_path.as_ref();
    run_with_progress("compress 1T", input.len() as u64, |pg| {
        compress_l4b_internal(input, hash_log2, w_path, Some(pg))
    })
}

/// Decompress bytes produced by `compress_l4b` using the matching `weights_path`.
pub fn decompress_l4b<P: AsRef<Path>>(
    compressed: &[u8],
    weights_path: P,
) -> Result<Vec<u8>, String> {
    let w_path = weights_path.as_ref();
    let total_pre = if compressed.len() >= 8 {
        u64::from_le_bytes(compressed[..8].try_into().unwrap())
    } else {
        0
    };
    run_with_progress("decompress 1T", total_pre, |pg| {
        decompress_l4b_internal(compressed, w_path, Some(pg))
    })
}

const MT_MAGIC: &[u8; 5] = b"HT4BM";

/// Parallel multi-core Level 4B compressor splitting `input` into `threads` contiguous chunks.
/// Container format: `b"HT4BM" | hash_log2(u8) | num_chunks(u32 LE) | chunk_lens[num_chunks * u64 LE] | chunks...`
pub fn compress_l4b_mt<P: AsRef<Path> + Sync>(
    input: &[u8],
    hash_log2: u32,
    weights_path: P,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let w_path = weights_path.as_ref();
    let num_chunks = if input.is_empty() {
        1
    } else {
        threads.clamp(1, 64).min(input.len())
    };
    let chunk_size = if input.is_empty() {
        0
    } else {
        (input.len() + num_chunks - 1) / num_chunks
    };

    let slices: Vec<&[u8]> = if input.is_empty() {
        vec![&[]]
    } else {
        input.chunks(chunk_size).collect()
    };
    let actual_chunks = slices.len();
    let label = format!("compress {actual_chunks}T");

    let results: Vec<Result<Vec<u8>, String>> = run_with_progress(&label, input.len() as u64, |pg| {
        std::thread::scope(|s| {
            let handles: Vec<_> = slices
                .iter()
                .map(|&slice| {
                    s.spawn(move || compress_l4b_internal(slice, hash_log2, w_path, Some(pg)))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into())))
                .collect()
        })
    });

    let mut chunks_out = Vec::with_capacity(actual_chunks);
    let mut payload_len = 0usize;
    for res in results {
        let buf = res?;
        payload_len += buf.len();
        chunks_out.push(buf);
    }

    let mut out = Vec::with_capacity(10 + actual_chunks * 8 + payload_len);
    out.extend_from_slice(MT_MAGIC);
    out.push(hash_log2 as u8);
    out.extend_from_slice(&(actual_chunks as u32).to_le_bytes());
    for buf in &chunks_out {
        out.extend_from_slice(&(buf.len() as u64).to_le_bytes());
    }
    for buf in chunks_out {
        out.extend_from_slice(&buf);
    }
    Ok(out)
}

/// Parallel multi-core Level 4B decompressor matching `compress_l4b_mt`.
pub fn decompress_l4b_mt<P: AsRef<Path> + Sync>(
    compressed: &[u8],
    weights_path: P,
) -> Result<Vec<u8>, String> {
    if compressed.len() < 10 || &compressed[..5] != MT_MAGIC {
        return Err("invalid HT4BM multi-chunk header".into());
    }
    let hash_log2 = compressed[5] as u32;
    if !(10..=26).contains(&hash_log2) {
        return Err("invalid hash_log2 in HT4BM header".into());
    }
    let num_chunks = u32::from_le_bytes(compressed[6..10].try_into().unwrap()) as usize;
    if num_chunks == 0 || num_chunks > 64 {
        return Err("invalid chunk count in HT4BM header".into());
    }
    let table_end = 10 + num_chunks * 8;
    if compressed.len() < table_end {
        return Err("compressed buffer truncated in chunk table".into());
    }

    let mut chunk_slices = Vec::with_capacity(num_chunks);
    let mut total_pre = 0u64;
    let mut cursor = table_end;
    for i in 0..num_chunks {
        let off = 10 + i * 8;
        let clen_u64 = u64::from_le_bytes(compressed[off..off + 8].try_into().unwrap());
        let clen = usize::try_from(clen_u64).map_err(|_| "chunk length exceeds usize".to_string())?;
        let end = cursor.checked_add(clen).ok_or("chunk length overflow")?;
        if end > compressed.len() {
            return Err("compressed chunk exceeds buffer size".into());
        }
        let slice = &compressed[cursor..end];
        if slice.len() >= 8 {
            total_pre = total_pre.saturating_add(u64::from_le_bytes(slice[..8].try_into().unwrap()));
        }
        chunk_slices.push(slice);
        cursor = end;
    }
    if cursor != compressed.len() {
        return Err("trailing bytes in HT4BM archive".into());
    }

    let w_path = weights_path.as_ref();
    let label = format!("decompress {num_chunks}T");
    let results: Vec<Result<Vec<u8>, String>> = run_with_progress(&label, total_pre, |pg| {
        std::thread::scope(|s| {
            let handles: Vec<_> = chunk_slices
                .iter()
                .map(|&slice| s.spawn(move || decompress_l4b_internal(slice, w_path, Some(pg))))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into())))
                .collect()
        })
    });

    let mut decoded_chunks = Vec::with_capacity(num_chunks);
    let mut total_len = 0usize;
    for res in results {
        let buf = res?;
        total_len += buf.len();
        decoded_chunks.push(buf);
    }

    let mut it = decoded_chunks.into_iter();
    let mut out = it.next().unwrap_or_default();
    if total_len > out.len() {
        out.reserve(total_len - out.len());
    }
    for buf in it {
        out.extend_from_slice(&buf);
    }
    Ok(out)
}

#[inline]
fn read_ext_tf_record<R: Read>(
    reader: &mut R,
    rec_buf: &mut [u8],
    probs: &mut [f32; 256],
    log_probs: &mut [f32; 256],
    hidden: &mut [f32],
) -> Result<(), String> {
    reader
        .read_exact(rec_buf)
        .map_err(|e| format!("failed reading external TF record: {e}"))?;
    for v in 0..256 {
        let q = u16::from_le_bytes([rec_buf[v * 2], rec_buf[v * 2 + 1]]);
        let lp = (-(q as f32) * (1.0 / 4000.0)).max(-16.118095);
        log_probs[v] = lp;
        probs[v] = lp.exp().max(1e-7);
    }
    for (d, out_h) in hidden.iter_mut().enumerate() {
        *out_h = (rec_buf[512 + d] as i8) as f32;
    }
    Ok(())
}

/// Compress already-preprocessed bytes using an external Transformer prediction stream (`reader`),
/// where each token emits `256 * u16` quantized `-log_prob * 4000` + `d_model * i8` hidden vector.
pub fn compress_l4b_ext<R: Read>(
    pre: &[u8],
    hash_log2: u32,
    d_model: usize,
    reader: &mut R,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(9 + pre.len() / 2);
    out.extend_from_slice(&(pre.len() as u64).to_le_bytes());
    out.push(hash_log2 as u8);

    let mut enc = Encoder::new();
    let mut pred = Level4BPredictor::new_external(hash_log2, d_model);
    let mut rec_buf = vec![0u8; 512 + d_model];
    let mut err: Option<String> = None;

    run_with_progress("compress GPU+CPU", pre.len() as u64, |pg| {
        let mut pending = 0u64;
        for (idx, &byte) in pre.iter().enumerate() {
            let need_next = idx + 1 < pre.len();
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                let p = pred.predict();
                enc.encode_bit(p, bit);
                if shift == 0 && need_next {
                    let mut cb = |probs: &mut [f32; 256], lps: &mut [f32; 256], hid: &mut [f32]| {
                        if err.is_none() {
                            if let Err(e) = read_ext_tf_record(reader, &mut rec_buf, probs, lps, hid) {
                                err = Some(e);
                            }
                        }
                    };
                    pred.update_with_ext(bit, Some(&mut cb));
                } else {
                    pred.update_with_ext(bit, None);
                }
            }
            if err.is_some() {
                break;
            }
            pending += 1;
            if pending >= 65_536 {
                pg.fetch_add(pending, Ordering::Relaxed);
                pending = 0;
            }
        }
        if pending > 0 {
            pg.fetch_add(pending, Ordering::Relaxed);
        }
    });

    if let Some(e) = err {
        return Err(e);
    }
    enc.finish(&mut out);
    Ok(out)
}

/// Decompress bytes produced by `compress_l4b_ext` given the matching external Transformer stream (`reader`).
pub fn decompress_l4b_ext<R: Read>(
    compressed: &[u8],
    d_model: usize,
    reader: &mut R,
) -> Result<Vec<u8>, String> {
    if compressed.len() < 9 {
        return Err("compressed buffer too short for header".into());
    }
    let len_u64 = u64::from_le_bytes(compressed[..8].try_into().unwrap());
    let len = usize::try_from(len_u64).map_err(|_| "uncompressed length exceeds usize".to_string())?;
    let hash_log2 = compressed[8] as u32;
    if !(10..=26).contains(&hash_log2) {
        return Err("invalid hash_log2 in header".into());
    }
    let mut pre = Vec::with_capacity(len.min(64 * 1024 * 1024));
    let mut dec = Decoder::new(&compressed[9..]);
    let mut pred = Level4BPredictor::new_external(hash_log2, d_model);
    let mut rec_buf = vec![0u8; 512 + d_model];
    let mut err: Option<String> = None;

    run_with_progress("decompress GPU+CPU", len as u64, |pg| {
        let mut pending = 0u64;
        for idx in 0..len {
            let need_next = idx + 1 < len;
            let mut byte = 0u8;
            for shift in (0..8).rev() {
                let p = pred.predict();
                let bit = dec.decode_bit(p);
                if shift == 0 && need_next {
                    let mut cb = |probs: &mut [f32; 256], lps: &mut [f32; 256], hid: &mut [f32]| {
                        if err.is_none() {
                            if let Err(e) = read_ext_tf_record(reader, &mut rec_buf, probs, lps, hid) {
                                err = Some(e);
                            }
                        }
                    };
                    pred.update_with_ext(bit, Some(&mut cb));
                } else {
                    pred.update_with_ext(bit, None);
                }
                byte = (byte << 1) | bit;
            }
            if err.is_some() {
                break;
            }
            pre.push(byte);
            pending += 1;
            if pending >= 65_536 {
                pg.fetch_add(pending, Ordering::Relaxed);
                pending = 0;
            }
        }
        if pending > 0 {
            pg.fetch_add(pending, Ordering::Relaxed);
        }
    });

    if let Some(e) = err {
        return Err(e);
    }
    preprocess::decode(&pre).map_err(|e| e.to_string())
}
