use hutter_rs::coder::{discretize_prob, Decoder, Encoder};
use hutter_rs::math::{squash, stretch};
use hutter_rs::mixer::{Mixer, Sse};
use hutter_rs::models::byte_mixer::ByteMixer;
use hutter_rs::models::byte_rnn::ByteLstm;
use hutter_rs::models::ppm::PpmModel;
use hutter_rs::models::semcache::SemCache;
use hutter_rs::models::transformer::ByteTransformer;
use hutter_rs::states::{StateMap, StateTable};
use hutter_rs::{
    compress_cm, compress_l3, compress_l4, compress_l4b, compress_l4b_ext, compress_l4b_mt,
    compress_order0, decompress_cm, decompress_l3, decompress_l4, decompress_l4b,
    decompress_l4b_ext, decompress_l4b_mt, decompress_order0, preprocess,
};

fn roundtrip_raw_bits(bits: &[(u16, u8)]) {
    let mut enc = Encoder::new();
    for &(p, b) in bits {
        enc.encode_bit(p, b);
    }
    let mut stream = Vec::new();
    enc.finish(&mut stream);

    let mut dec = Decoder::new(&stream);
    for (idx, &(p, expected)) in bits.iter().enumerate() {
        let got = dec.decode_bit(p);
        assert_eq!(got, expected, "bit mismatch at index {idx}");
    }
}

#[test]
fn coder_empty_and_single_bits() {
    roundtrip_raw_bits(&[]);
    roundtrip_raw_bits(&[(32768, 0)]);
    roundtrip_raw_bits(&[(32768, 1)]);
    roundtrip_raw_bits(&[(1, 1), (65535, 0), (1, 0), (65535, 1)]);
}

#[test]
fn coder_extreme_probabilities_stress() {
    let mut bits = Vec::new();
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    for i in 0..50_000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let p = match i % 5 {
            0 => 1,
            1 => 65535,
            2 => 32768,
            3 => ((state >> 48) as u16).clamp(1, 65535),
            _ => if (state & 1) == 0 { 2 } else { 65534 },
        };
        let b = ((state >> 33) & 1) as u8;
        bits.push((p, b));
    }
    roundtrip_raw_bits(&bits);
}

#[test]
fn order0_edge_cases() {
    let empty = b"";
    assert_eq!(decompress_order0(&compress_order0(empty)).unwrap(), empty);

    let single_zero = b"\x00";
    assert_eq!(
        decompress_order0(&compress_order0(single_zero)).unwrap(),
        single_zero
    );

    let single_ff = b"\xff";
    assert_eq!(
        decompress_order0(&compress_order0(single_ff)).unwrap(),
        single_ff
    );

    let all_zeros = vec![0u8; 20_000];
    let comp_zeros = compress_order0(&all_zeros);
    assert!(comp_zeros.len() < 100);
    assert_eq!(decompress_order0(&comp_zeros).unwrap(), all_zeros);

    let all_ffs = vec![0xFFu8; 20_000];
    let comp_ffs = compress_order0(&all_ffs);
    assert!(comp_ffs.len() < 100);
    assert_eq!(decompress_order0(&comp_ffs).unwrap(), all_ffs);
}

#[test]
fn order0_pseudo_random_incompressible() {
    let mut data = vec![0u8; 50_000];
    let mut x: u64 = 0xCAFE_BABE_DEAD_BEEF;
    for b in &mut data {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    let comp = compress_order0(&data);
    let decomp = decompress_order0(&comp).unwrap();
    assert_eq!(decomp, data);
}

#[test]
fn order0_enwik6_roundtrip() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let comp = compress_order0(&data);
    let decomp = decompress_order0(&comp).unwrap();
    assert_eq!(decomp, data);
    assert!(comp.len() < 687_500);
}

// --- Level 2 unit & integration tests ---

#[test]
fn math_squash_stretch_properties() {
    assert_eq!(squash(0), 2048);
    assert_eq!(stretch(2048), 0);
    // Roundtrip consistency around mid-probabilities
    for p in (200u16..=3800).step_by(50) {
        let s = stretch(p);
        let back = squash(s as i32);
        assert!(
            (back as i32 - p as i32).abs() <= 4,
            "p={p}, stretch={s}, back={back}"
        );
    }
}

#[test]
fn state_table_and_map_converge() {
    let tbl = StateTable::global();
    let mut s = 0u8;
    for _ in 0..20 {
        s = tbl.next_state(s, 1);
    }
    assert_ne!(s, 0);

    let mut map = StateMap::new(4, 200);
    for _ in 0..100 {
        map.update(1, 1);
        map.update(2, 0);
    }
    assert!(map.predict(1) > 3900);
    assert!(map.predict(2) < 200);
}

#[test]
fn mixer_and_sse_sanity() {
    let mut mixer: Mixer<3> = Mixer::new(2);
    let mut sse = Sse::new(4, 200);
    for _ in 0..800 {
        let (p, logit) = mixer.predict(&[3800, 2048, 500], [2048; 4], 0, 1, 65, 0, 0, 0);
        assert!((1..=4095).contains(&p));
        let ps = sse.predict(logit, 1);
        assert!((1..=4095).contains(&ps));
        sse.update(1);
        mixer.update(1, 0, 1, 65, 0, 0, 0);
    }
    let (p_after, _) = mixer.predict(&[3800, 2048, 500], [2048; 4], 0, 1, 65, 0, 0, 0);
    assert!(p_after > 3200, "mixer should learn to trust model 0: {p_after}");
}

#[test]
fn ppm_learns_pattern() {
    let mut ppm = PpmModel::new(4, 16_384);
    for _ in 0..30 {
        for &b in b"wikipedia " {
            ppm.on_byte_complete(b);
        }
    }
    // After "wikipedi", next byte should strongly favor 'a' (0x61 = 0110_0001 -> MSB 0)
    for &b in b"wikipedi" {
        ppm.on_byte_complete(b);
    }
    let p_msb = ppm.predict(1); // bit 0 of 'a' is 0 -> P(bit=1) should be very small
    assert!(p_msb < 400, "expected strong P(0) for 'a', got p1={p_msb}");
}

#[test]
fn cm_edge_cases() {
    for &sample in &[b"".as_slice(), b"\x00", b"\xff", b"hello world"] {
        let comp = compress_cm(sample, 13);
        let decomp = decompress_cm(&comp).unwrap();
        assert_eq!(decomp, sample);
    }

    let zeros = vec![0u8; 20_000];
    let comp_z = compress_cm(&zeros, 13);
    assert!(comp_z.len() < 120, "zeros too big: {}", comp_z.len());
    assert_eq!(decompress_cm(&comp_z).unwrap(), zeros);
}

#[test]
fn cm_enwik6_roundtrip_and_target() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let comp = compress_cm(&data, 19);
    let decomp = decompress_cm(&comp).unwrap();
    assert_eq!(decomp, data);

    let bpc = (comp.len() as f64 * 8.0) / (data.len() as f64);
    println!("enwik6 CM (h=19): {} bytes ({:.4} bpc)", comp.len(), bpc);
    // Level 2 goal: strictly < 2.0 bpc (< 250,000 bytes)
    assert!(
        comp.len() < 250_000,
        "expected < 250,000 bytes (< 2.0 bpc), got {} ({:.4} bpc)",
        comp.len(),
        bpc
    );
}

// --- Level 1 & 2 Audit Tests (edge cases, collisions, arena saturation, malformed headers) ---

#[test]
fn coder_discretize_bounds() {
    for &p in &[0.0f32, 0.5, 1.0, -10.0, 10.0, f32::NAN] {
        let q = discretize_prob(p);
        assert!(q >= 1, "discretize_prob({p}) returned {q}");
    }
}

#[test]
fn decompress_rejects_malformed_headers() {
    assert!(decompress_order0(&[]).is_err());
    assert!(decompress_order0(&[1, 2, 3]).is_err());
    assert!(decompress_cm(&[]).is_err());
    assert!(decompress_cm(&[0; 8]).is_err());
    // Invalid hash_log2 (e.g., 5 or 99)
    let mut bad = vec![0u8; 16];
    bad[8] = 99;
    assert!(decompress_cm(&bad).is_err());
    bad[8] = 3;
    assert!(decompress_cm(&bad).is_err());
}

#[test]
fn ppm_rescaling_and_arena_exhaustion() {
    // 1) Trigger count >= 250 rescaling inside PpmModel
    let mut ppm = PpmModel::new(4, 8192);
    for _ in 0..350 {
        ppm.on_byte_complete(b'x');
    }
    let p_msb = ppm.predict(1);
    assert!((1..=4095).contains(&p_msb));

    // 2) Trigger arena-full fallback (max_nodes clamped to 4096) with diverse bytes
    let mut ppm_small = PpmModel::new(5, 4096);
    let mut x: u64 = 0xDEAD_BEEF_1234_5678;
    for _ in 0..8000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let b = (x >> 56) as u8;
        let p = ppm_small.predict(1);
        assert!((1..=4095).contains(&p));
        ppm_small.on_byte_complete(b);
    }
}

#[test]
fn cm_all_ffs_cyclic_utf8_and_random_saturation() {
    // All 0xFF
    let all_ffs = vec![0xFFu8; 20_000];
    let comp_ff = compress_cm(&all_ffs, 13);
    assert!(comp_ff.len() < 150, "0xff too big: {}", comp_ff.len());
    assert_eq!(decompress_cm(&comp_ff).unwrap(), all_ffs);

    // Full 0..=255 cyclic pattern + UTF-8 multibyte text
    let mut mixed = Vec::new();
    for i in 0..4000 {
        mixed.push((i & 0xFF) as u8);
    }
    mixed.extend_from_slice("Wikipedia — Encyclopædia — 日本語 — Ελληνικά — 🎉\n".repeat(100).as_bytes());
    let comp_m = compress_cm(&mixed, 13);
    assert_eq!(decompress_cm(&comp_m).unwrap(), mixed);

    // 50 KB pseudo-random incompressible data with heavy ContextMap + PPM saturation (h=12)
    let mut rand_data = vec![0u8; 50_000];
    let mut x: u64 = 0xCAFE_BABE_DEAD_BEEF;
    for b in &mut rand_data {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    let comp_r = compress_cm(&rand_data, 12);
    assert_eq!(decompress_cm(&comp_r).unwrap(), rand_data);
}

#[test]
fn cm_enwik6_heavy_eviction_roundtrip() {
    // Force heavy ContextMap 4-way evictions & PPM arena saturation on real Wikipedia data (h=14)
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let comp = compress_cm(&data, 14);
    let decomp = decompress_cm(&comp).unwrap();
    assert_eq!(decomp, data);
}

// --- Level 3 Preprocessor + Full Pipeline Tests ---

#[test]
fn preprocess_edge_cases_and_reserved_bytes() {
    let empty = b"";
    assert_eq!(preprocess::decode(&preprocess::encode(empty)).unwrap(), empty);

    // Every single byte 0..=255 repeated (binary -> passthrough) + ASCII-padded (forces mode 1 on all 256 bytes!)
    let mut all_bytes = Vec::new();
    for _ in 0..8 {
        for b in 0u8..=255 {
            all_bytes.push(b);
        }
    }
    let enc_all = preprocess::encode(&all_bytes);
    assert_eq!(preprocess::decode(&enc_all).unwrap(), all_bytes);

    let mut padded_all = vec![b' '; 25_000];
    padded_all.extend_from_slice(&all_bytes);
    let enc_padded = preprocess::encode(&padded_all);
    assert_eq!(preprocess::decode(&enc_padded).unwrap(), padded_all);

    // Case-folding, timestamp & ID edge cases (including non-2000s year, bad month, leading zeros)
    let text = b"The <timestamp>2005-12-27T18:46:47Z</timestamp> <timestamp>1999-01-01T00:00:00Z</timestamp> <timestamp>2026-00-01T00:00:00Z</timestamp> <id>0</id> <id>32899315</id> <id>007</id> &quot;hello&quot; \x1b\x1e\x1f\xf8\xff".repeat(10);
    let enc_t = preprocess::encode(&text);
    assert_eq!(preprocess::decode(&enc_t).unwrap(), text);
}

#[test]
fn preprocess_random_and_enwik6_exact() {
    let mut rand_data = vec![0u8; 50_000];
    let mut x: u64 = 0x9876_5432_10FE_DCBA;
    for b in &mut rand_data {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    let enc_r = preprocess::encode(&rand_data);
    assert_eq!(preprocess::decode(&enc_r).unwrap(), rand_data);

    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let enc = preprocess::encode(&data);
    let dec = preprocess::decode(&enc).unwrap();
    assert_eq!(dec, data);
    println!(
        "preprocess enwik6: {} B -> {} B ({:.2}% size)",
        data.len(),
        enc.len(),
        (enc.len() as f64 * 100.0) / data.len() as f64
    );
    assert!(enc.len() < 950_000, "preprocessor didn't shrink enwik6 enough: {}", enc.len());
}

#[test]
fn l3_enwik6_roundtrip_and_target() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let comp = compress_l3(&data, 19);
    let decomp = decompress_l3(&comp).unwrap();
    assert_eq!(decomp, data);

    let bpc = (comp.len() as f64 * 8.0) / (data.len() as f64);
    println!("enwik6 Level 3 (h=19): {} bytes ({:.4} bpc)", comp.len(), bpc);
    // Must strictly beat Level 2 (232,211 B)
    assert!(
        comp.len() < 232_211,
        "expected < 232,211 bytes (Level 2 baseline), got {} ({:.4} bpc)",
        comp.len(),
        bpc
    );
}

// --- Level 4A Tests: ByteLSTM, ByteMixer, Deep CM + Metadata ---

#[test]
fn byte_lstm_and_byte_mixer_learn_sequence() {
    let mut lstm = ByteLstm::new(0.01);
    let mut bm = ByteMixer::new();
    let uniform = [1.0f32 / 256.0; 256];

    // Feed repeating "abcd" across 50 BPTT horizons (HORIZON=32)
    let pattern = b"abcd".repeat(400);
    for &b in &pattern {
        lstm.on_byte_complete(b);
        bm.step(Some(b), 0, &uniform, &lstm.probs);
    }
    // After 'a','b','c', LSTM should assign strong probability to 'd'
    for &b in b"abc" {
        lstm.on_byte_complete(b);
        bm.step(Some(b), 0, &uniform, &lstm.probs);
    }
    assert!(
        lstm.probs[b'd' as usize] > 0.25,
        "expected ByteLstm to learn 'd' after 'abc', got {}",
        lstm.probs[b'd' as usize]
    );
    let (p_lstm_bit0, p_mix_bit0) = bm.predict_bits(1);
    assert!((1..=4095).contains(&p_lstm_bit0));
    assert!((1..=4095).contains(&p_mix_bit0));
}

#[test]
fn l4_edge_cases_and_malformed() {
    assert!(decompress_l4(&[]).is_err());
    for &sample in &[b"".as_slice(), b"\x00", b"\xff", b"hello <id>42</id>"] {
        let comp = compress_l4(sample, 13);
        let decomp = decompress_l4(&comp).unwrap();
        assert_eq!(decomp, sample);
    }
}

#[test]
fn l4_enwik6_roundtrip_and_target() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let comp = compress_l4(&data, 19);
    let decomp = decompress_l4(&comp).unwrap();
    assert_eq!(decomp, data);

    let bpc = (comp.len() as f64 * 8.0) / (data.len() as f64);
    println!("enwik6 Level 4A (h=19): {} bytes ({:.4} bpc)", comp.len(), bpc);
    // Must strictly beat Level 3 (231,784 B)
    assert!(
        comp.len() < 231_784,
        "expected Level 4A < 231,784 bytes (Level 3), got {} ({:.4} bpc)",
        comp.len(),
        bpc
    );
}

#[test]
fn transformer_python_rust_parity() {
    let mut tf = ByteTransformer::load("models/proto_450k.htfw").expect("proto_450k.htfw missing");
    let parity = std::fs::read("models/proto_parity.bin").expect("proto_parity.bin missing");
    assert!(parity.len() >= 8);
    let seq_len = u32::from_le_bytes(parity[0..4].try_into().unwrap()) as usize;
    let d_model = u32::from_le_bytes(parity[4..8].try_into().unwrap()) as usize;
    assert_eq!(d_model, tf.d_model);

    let tok_off = 8;
    let logits_off = tok_off + seq_len;
    let hidden_off = logits_off + seq_len * 256 * 4;
    let expected_size = hidden_off + seq_len * d_model * 4;
    assert_eq!(parity.len(), expected_size);

    let read_f32 = |byte_off: usize| -> f32 {
        f32::from_le_bytes(parity[byte_off..byte_off + 4].try_into().unwrap())
    };

    let mut max_early_logit_diff = 0.0f32;
    let mut max_early_hidden_diff = 0.0f32;
    let mut min_cos = 1.0f32;
    let mut sum_abs_logit_diff = 0.0f64;
    let mut py_nll_sum = 0.0f64;
    let mut rs_nll_sum = 0.0f64;

    for t in 0..seq_len {
        let tok = parity[tok_off + t];
        let logits: [f32; 256] = tf.step_raw_logits(tok).try_into().unwrap();
        let mut s_ld = 0.0f32;
        for v in 0..256 {
            let py_l = read_f32(logits_off + (t * 256 + v) * 4);
            let diff = (logits[v] - py_l).abs();
            sum_abs_logit_diff += diff as f64;
            if diff > s_ld {
                s_ld = diff;
            }
        }
        let mut dot = 0.0f64;
        let mut n_rs = 0.0f64;
        let mut n_py = 0.0f64;
        let mut s_hd = 0.0f32;
        for d in 0..d_model {
            let py_h = read_f32(hidden_off + (t * d_model + d) * 4);
            let rs_h = tf.last_hidden[d];
            let diff = (rs_h - py_h).abs();
            if diff > s_hd {
                s_hd = diff;
            }
            dot += (rs_h as f64) * (py_h as f64);
            n_rs += (rs_h as f64) * (rs_h as f64);
            n_py += (py_h as f64) * (py_h as f64);
        }
        let cos = (dot / (n_rs.sqrt() * n_py.sqrt())) as f32;
        if cos < min_cos {
            min_cos = cos;
        }
        if t < 11 {
            max_early_logit_diff = max_early_logit_diff.max(s_ld);
            max_early_hidden_diff = max_early_hidden_diff.max(s_hd);
        }
        if t + 1 < seq_len {
            let next_tok = parity[tok_off + t + 1] as usize;
            let py_row: Vec<f32> = (0..256)
                .map(|v| read_f32(logits_off + (t * 256 + v) * 4))
                .collect();
            let py_max = py_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let py_lse = py_max as f64
                + py_row.iter().map(|&x| ((x - py_max) as f64).exp()).sum::<f64>().ln();
            py_nll_sum += py_lse - (py_row[next_tok] as f64);

            let rs_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let rs_lse = rs_max as f64
                + logits.iter().map(|&x| ((x - rs_max) as f64).exp()).sum::<f64>().ln();
            rs_nll_sum += rs_lse - (logits[next_tok] as f64);
        }
    }
    let mean_abs_logit_diff = sum_abs_logit_diff / ((seq_len * 256) as f64);
    let ln2 = std::f64::consts::LN_2;
    let py_bpc = py_nll_sum / (((seq_len - 1) as f64) * ln2);
    let rs_bpc = rs_nll_sum / (((seq_len - 1) as f64) * ln2);
    println!(
        "PyTorch vs Rust HTFW parity ({} steps): early_max_ld={:.6}, early_max_hd={:.6}, mean_ld={:.6}, min_cos={:.6}, py_bpc={:.4}, rs_bpc={:.4}",
        seq_len, max_early_logit_diff, max_early_hidden_diff, mean_abs_logit_diff, min_cos, py_bpc, rs_bpc
    );
    assert!(
        max_early_logit_diff < 1e-4 && max_early_hidden_diff < 1e-4,
        "early float parity failed: ld={} hd={}",
        max_early_logit_diff,
        max_early_hidden_diff
    );
    assert!(min_cos > 0.995, "min hidden cosine too low: {}", min_cos);
    assert!(
        (py_bpc - rs_bpc).abs() < 0.03,
        "cross-entropy parity drifted: py={} rs={}",
        py_bpc,
        rs_bpc
    );
    assert!(
        mean_abs_logit_diff < 0.05,
        "mean abs logit diff too high: {}",
        mean_abs_logit_diff
    );
}

#[test]
fn semcache_retrieves_similar_state() {
    let mut sc = SemCache::new(16, 10);
    let h: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.37).sin()).collect();
    sc.query(&h);
    sc.record(b'Z');

    let mut h_near = h.clone();
    h_near[0] += 0.02;
    h_near[5] -= 0.015;
    sc.query(&h_near);

    assert!(sc.best_sim > 0.9, "expected sim > 0.9, got {}", sc.best_sim);
    assert!(
        sc.probs[b'Z' as usize] > 0.5,
        "expected boosted prob for 'Z', got {}",
        sc.probs[b'Z' as usize]
    );
}

#[test]
fn l4b_small_roundtrip_and_missing_weights() {
    assert!(compress_l4b(b"hi", 14, "/nonexistent/weights.htfw").is_err());

    let cases: &[&[u8]] = &[
        b"",
        b"<page><title>Hutter</title><id>42</id><text>The quick brown fox jumps over the lazy dog. The quick brown fox!</text></page>",
    ];
    for &case in cases {
        let comp = compress_l4b(case, 14, "models/proto_450k.htfw").unwrap();
        let decomp = decompress_l4b(&comp, "models/proto_450k.htfw").unwrap();
        assert_eq!(decomp, case);
    }

    let mt_sample = b"<page><title>Hutter</title><id>1</id><text>Alpha beta gamma delta epsilon zeta eta theta iota kappa.</text></page>".repeat(4);
    let mt_comp = compress_l4b_mt(&mt_sample, 14, "models/proto_450k.htfw", 4).unwrap();
    let mt_decomp = decompress_l4b_mt(&mt_comp, "models/proto_450k.htfw").unwrap();
    assert_eq!(mt_decomp, mt_sample.as_slice());

    let mt_empty = compress_l4b_mt(b"", 14, "models/proto_450k.htfw", 4).unwrap();
    assert_eq!(decompress_l4b_mt(&mt_empty, "models/proto_450k.htfw").unwrap(), b"");
    assert!(decompress_l4b_mt(b"BAD", "models/proto_450k.htfw").is_err());

    let mut with_trailing = mt_comp.clone();
    with_trailing.push(0xAA);
    assert!(decompress_l4b_mt(&with_trailing, "models/proto_450k.htfw").is_err());

    let mut bad_chunks = mt_comp.clone();
    bad_chunks[6..10].copy_from_slice(&0u32.to_le_bytes());
    assert!(decompress_l4b_mt(&bad_chunks, "models/proto_450k.htfw").is_err());

    let mut bad_h = mt_comp;
    bad_h[5] = 99;
    assert!(decompress_l4b_mt(&bad_h, "models/proto_450k.htfw").is_err());

    let ext_raw = b"<page><title>GPU</title><id>7</id><text>External stream roundtrip check.</text></page>";
    let ext_pre = preprocess::encode(ext_raw);
    let d_model = 16usize;
    let rec_bytes = (ext_pre.len() - 1) * (512 + d_model);
    let mut mock_stream = vec![0u8; rec_bytes];
    for i in 0..(ext_pre.len() - 1) {
        let off = i * (512 + d_model);
        let lp_q = ((5.545f32 * 4000.0) as u16).to_le_bytes();
        for v in 0..256 {
            mock_stream[off + v * 2] = lp_q[0];
            mock_stream[off + v * 2 + 1] = lp_q[1];
        }
        mock_stream[off + 512] = 64;
    }
    let mut cur_c = std::io::Cursor::new(&mock_stream);
    let ext_comp = compress_l4b_ext(&ext_pre, 14, d_model, &mut cur_c).unwrap();
    let mut cur_d = std::io::Cursor::new(&mock_stream);
    let ext_dec = decompress_l4b_ext(&ext_comp, d_model, &mut cur_d).unwrap();
    assert_eq!(ext_dec, ext_raw);
    let mut short_cur = std::io::Cursor::new(&mock_stream[..10]);
    assert!(compress_l4b_ext(&ext_pre, 14, d_model, &mut short_cur).is_err());
}

#[test]
fn l4b_enwik6_roundtrip_and_benchmark() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let weights_len = std::fs::metadata("models/proto_450k.htfw")
        .expect("proto_450k.htfw missing")
        .len() as usize;
    let comp = compress_l4b(&data, 19, "models/proto_450k.htfw").unwrap();
    let decomp = decompress_l4b(&comp, "models/proto_450k.htfw").unwrap();
    assert_eq!(decomp, data);

    let arch_bpc = (comp.len() as f64 * 8.0) / (data.len() as f64);
    let total_bytes = comp.len() + weights_len;
    let total_bpc = (total_bytes as f64 * 8.0) / (data.len() as f64);
    println!(
        "enwik6 Level 4B (h=19): archive={} bytes ({:.4} bpc) | weights={} bytes | total={} bytes ({:.4} bpc)",
        comp.len(),
        arch_bpc,
        weights_len,
        total_bytes,
        total_bpc
    );
    assert!(
        comp.len() < 208_227,
        "expected Level 5/4B archive < 208,227 bytes (pre-Level 5 baseline), got {} ({:.4} bpc)",
        comp.len(),
        arch_bpc
    );
}

#[test]
#[ignore]
fn diag_l3_modes() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let pre = preprocess::encode(&data);
    let comp = compress_cm(&pre, 19);
    assert_eq!(preprocess::decode(&decompress_cm(&comp).unwrap()).unwrap(), data);
    let bpc = (comp.len() as f64 * 8.0) / data.len() as f64;
    println!("clustered+xml -> pre={} B -> comp={} B ({:.4} bpc)", pre.len(), comp.len(), bpc);
}

#[test]
#[ignore]
fn diag_ppm_only_enwik6() {
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    for order in [4usize, 5, 6] {
        let mut enc = Encoder::new();
        let mut ppm = PpmModel::new(order, 1 << 22);
        for &byte in &data {
            let mut partial = 1usize;
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                let p12 = ppm.predict(partial);
                let p16 = ((p12 as u32) << 4).clamp(1, 65535) as u16;
                enc.encode_bit(p16, bit);
                partial = (partial << 1) | (bit as usize);
            }
            ppm.on_byte_complete(byte);
        }
        let mut out = Vec::new();
        let n = enc.finish(&mut out);
        println!("PPM order={order} only enwik6: {n} bytes ({:.4} bpc)", (n as f64 * 8.0) / data.len() as f64);
    }
}

#[test]
#[ignore]
fn diag_profile_l4b() {
    use std::time::Instant;
    let data = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let slice = &data[..100_000];

    let t0 = Instant::now();
    let _c_l4b = compress_l4b(slice, 19, "models/proto_450k.htfw").unwrap();
    let d_l4b = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let _c_l4 = compress_l4(slice, 19);
    let d_l4 = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let _c_l3 = compress_l3(slice, 19);
    let d_l3 = t2.elapsed().as_secs_f64();

    let mut tf = ByteTransformer::load("models/proto_450k.htfw").unwrap();
    let mut sc = SemCache::new(tf.d_model, 16);
    let t3 = Instant::now();
    for &b in slice {
        tf.on_byte_complete(b);
    }
    let d_tf = t3.elapsed().as_secs_f64();

    let h = tf.last_hidden.clone();
    let t4 = Instant::now();
    for &b in slice {
        sc.record(b);
        sc.query(&h);
    }
    let d_sc = t4.elapsed().as_secs_f64();

    let mut lstm = ByteLstm::new(0.004);
    let t5 = Instant::now();
    for &b in slice {
        lstm.on_byte_complete(b);
    }
    let d_lstm = t5.elapsed().as_secs_f64();

    let mut ppm = PpmModel::new(5, 1 << 21);
    let t6 = Instant::now();
    for &b in slice {
        ppm.on_byte_complete(b);
        let _ = std::hint::black_box(ppm.normalized_probs());
    }
    let d_ppm = t6.elapsed().as_secs_f64();

    let mut bm = ByteMixer::new();
    let uni = [1.0 / 256.0; 256];
    let t7 = Instant::now();
    for (idx, &b) in slice.iter().enumerate() {
        bm.step_full(Some(b), idx & 7, &uni, &uni, Some(&uni), Some(&uni));
        for p in 1..256usize {
            let _ = std::hint::black_box(bm.predict_bits_full(p));
        }
    }
    let d_bm = t7.elapsed().as_secs_f64();

    println!(
        "Profile 100KB -> L4B={:.2}s | L4A={:.2}s | L3={:.2}s | TF={:.2}s | SemCache={:.2}s | LSTM={:.2}s | PPM={:.2}s | ByteMixer(255bits/B)={:.2}s",
        d_l4b, d_l4, d_l3, d_tf, d_sc, d_lstm, d_ppm, d_bm
    );
}

#[test]
fn preprocess_wrt_exact_edge_cases() {
    let repeated = b"Repeated the and was that for with his from are which not also have were! ".repeat(5);
    let cases: &[&[u8]] = &[
        b"",
        b"the and was",
        b"the123 the\x01the\x80\xff American there <id>0</id> <id>123</id>the <timestamp>2006-03-01T12:00:00Z</timestamp>",
        &repeated,
    ];
    for &case in cases {
        let enc = preprocess::encode_wrt(case);
        let dec = preprocess::decode(&enc).unwrap();
        assert_eq!(dec, case);
    }
    let raw = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let enc = preprocess::encode_wrt(&raw);
    let dec = preprocess::decode(&enc).unwrap();
    assert_eq!(dec, raw);
}

#[test]
#[ignore]
fn diag_wrt_ablation() {
    use hutter_rs::predictor::Level2Predictor;
    let raw = std::fs::read("/home/adhyansh/hutter/data/enwik6").expect("enwik6 missing");
    let pre1 = preprocess::encode(&raw);
    let pre2 = preprocess::encode_wrt(&raw);
    let c1 = compress_cm(&pre1, 19);
    let c2 = compress_cm(&pre2, 19);

    let run_pretrained = |pre: &[u8], wrt: bool| -> usize {
        let mut pred = Level2Predictor::new(19);
        pred.pretrain(&preprocess::pretrain_bytes(wrt));
        let mut enc = Encoder::new();
        for &byte in pre {
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                let p = pred.predict();
                enc.encode_bit(p, bit);
                pred.update(bit);
            }
        }
        let mut out = Vec::new();
        enc.finish(&mut out);
        out.len()
    };
    let c1_pt = run_pretrained(&pre1, false);
    let c2_pt = run_pretrained(&pre2, true);
    println!("enwik6 Mode1 CM:        cold={} B | pretrained={} B ({:.4} bpc)", c1.len(), c1_pt, (c1_pt as f64 * 8.0) / raw.len() as f64);
    println!("enwik6 Mode2 WRT CM:    cold={} B | pretrained={} B ({:.4} bpc)", c2.len(), c2_pt, (c2_pt as f64 * 8.0) / raw.len() as f64);
}
