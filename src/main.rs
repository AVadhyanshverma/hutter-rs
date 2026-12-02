use std::env;
use std::fs;
use std::time::Instant;

use std::io::BufReader;

use hutter_rs::{
    compress_cm, compress_l3, compress_l4, compress_l4b, compress_l4b_ext, compress_l4b_mt,
    compress_order0, decompress_cm, decompress_l3, decompress_l4, decompress_l4b,
    decompress_l4b_ext, decompress_l4b_mt, decompress_order0, preprocess,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage:");
        eprintln!("  {} bench <input_file> [hash_log2=19]                   (Level 4A: Pre + Deep CM + ByteLSTM)", args[0]);
        eprintln!("  {} bench-4b <input_file> <weights.htfw> [hash_log2=19] (Level 4B: + Transformer + SemCache)", args[0]);
        eprintln!("  {} bench-4b-mt <input_file> <weights.htfw> [hash_log2=20] [threads=8] (Multi-core block-parallel 4B)", args[0]);
        eprintln!("  {} bench-l3 <input_file> [hash_log2=19]                (Level 3: Pre + CM)", args[0]);
        eprintln!("  {} bench-l2 <input_file> [hash_log2=19]   (Level 2: CM only)", args[0]);
        eprintln!("  {} bench-l1 <input_file>                  (Level 1: Order-0)", args[0]);
        eprintln!("  {} compress <input_file> <output_file> [hash_log2=19]", args[0]);
        eprintln!("  {} decompress <input_file> <output_file>", args[0]);
        eprintln!("  {} preprocess <input_file> <output_file>", args[0]);
        std::process::exit(1);
    }

    match args[1].as_str() {
        "bench-l1" => {
            let input = fs::read(&args[2]).expect("failed to read input file");
            let t0 = Instant::now();
            let comp = compress_order0(&input);
            let comp_time = t0.elapsed();

            let t1 = Instant::now();
            let decomp = decompress_order0(&comp).expect("decompression failed");
            let decomp_time = t1.elapsed();
            assert_eq!(input, decomp, "ROUNDTRIP MISMATCH!");

            let bpc = (comp.len() as f64 * 8.0) / (input.len() as f64);
            let ratio = (input.len() as f64) / (comp.len() as f64);
            println!(
                "Level 1 (Order-0) | raw: {} B -> comp: {} B | {:.4} bpc | {:.3}x | comp: {:.2?} | decomp: {:.2?} | EXACT MATCH",
                input.len(),
                comp.len(),
                bpc,
                ratio,
                comp_time,
                decomp_time
            );
        }
        "bench-l2" => {
            let hash_log2: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(19);
            let input = fs::read(&args[2]).expect("failed to read input file");

            let t0 = Instant::now();
            let comp = compress_cm(&input, hash_log2);
            let comp_time = t0.elapsed();

            let t1 = Instant::now();
            let decomp = decompress_cm(&comp).expect("decompression failed");
            let decomp_time = t1.elapsed();
            assert_eq!(input, decomp, "ROUNDTRIP MISMATCH!");

            let bpc = (comp.len() as f64 * 8.0) / (input.len() as f64);
            let ratio = (input.len() as f64) / (comp.len() as f64);
            println!(
                "Level 2 (CM h={hash_log2}) | raw: {} B -> comp: {} B | {:.4} bpc | {:.3}x | comp: {:.2?} | decomp: {:.2?} | EXACT MATCH",
                input.len(),
                comp.len(),
                bpc,
                ratio,
                comp_time,
                decomp_time
            );
        }
        "bench-l3" => {
            let hash_log2: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(19);
            let input = fs::read(&args[2]).expect("failed to read input file");

            let tp = Instant::now();
            let pre = preprocess::encode(&input);
            let pre_time = tp.elapsed();

            let t0 = Instant::now();
            let comp = compress_l3(&input, hash_log2);
            let comp_time = t0.elapsed();

            let t1 = Instant::now();
            let decomp = decompress_l3(&comp).expect("decompression failed");
            let decomp_time = t1.elapsed();
            assert_eq!(input, decomp, "ROUNDTRIP MISMATCH!");

            let bpc = (comp.len() as f64 * 8.0) / (input.len() as f64);
            let ratio = (input.len() as f64) / (comp.len() as f64);
            println!(
                "Level 3 (Pre+CM h={hash_log2}) | raw: {} B -> pre: {} B ({:.2?}) -> comp: {} B | {:.4} bpc | {:.3}x | comp: {:.2?} | decomp: {:.2?} | EXACT MATCH",
                input.len(),
                pre.len(),
                pre_time,
                comp.len(),
                bpc,
                ratio,
                comp_time,
                decomp_time
            );
        }
        "bench" => {
            let hash_log2: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(19);
            let input = fs::read(&args[2]).expect("failed to read input file");

            let tp = Instant::now();
            let pre = preprocess::encode(&input);
            let pre_time = tp.elapsed();

            let t0 = Instant::now();
            let comp = compress_l4(&input, hash_log2);
            let comp_time = t0.elapsed();

            let t1 = Instant::now();
            let decomp = decompress_l4(&comp).expect("decompression failed");
            let decomp_time = t1.elapsed();
            assert_eq!(input, decomp, "ROUNDTRIP MISMATCH!");

            let bpc = (comp.len() as f64 * 8.0) / (input.len() as f64);
            let ratio = (input.len() as f64) / (comp.len() as f64);
            println!(
                "Level 4A (Pre+DeepCM+LSTM h={hash_log2}) | raw: {} B -> pre: {} B ({:.2?}) -> comp: {} B | {:.4} bpc | {:.3}x | comp: {:.2?} | decomp: {:.2?} | EXACT MATCH",
                input.len(),
                pre.len(),
                pre_time,
                comp.len(),
                bpc,
                ratio,
                comp_time,
                decomp_time
            );
        }
        "bench-4b" => {
            if args.len() < 4 {
                eprintln!("Usage: {} bench-4b <input_file> <weights.htfw> [hash_log2=19]", args[0]);
                std::process::exit(1);
            }
            let weights_path = &args[3];
            let hash_log2: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(19);
            let input = fs::read(&args[2]).expect("failed to read input file");
            let weights_len = fs::metadata(weights_path).expect("failed to stat weights").len() as usize;

            let tp = Instant::now();
            let pre = preprocess::encode(&input);
            let pre_time = tp.elapsed();

            let t0 = Instant::now();
            let comp = compress_l4b(&input, hash_log2, weights_path).expect("compress_l4b failed");
            let comp_time = t0.elapsed();

            let t1 = Instant::now();
            let decomp = decompress_l4b(&comp, weights_path).expect("decompress_l4b failed");
            let decomp_time = t1.elapsed();
            assert_eq!(input, decomp, "ROUNDTRIP MISMATCH!");

            let archive_bpc = (comp.len() as f64 * 8.0) / (input.len() as f64);
            let total_s = comp.len() + weights_len;
            let total_bpc = (total_s as f64 * 8.0) / (input.len() as f64);
            println!(
                "Level 4B (h={hash_log2}) | raw: {} B -> pre: {} B ({:.2?}) -> archive: {} B ({:.4} bpc) | +weights({} B): {} B ({:.4} bpc) | comp: {:.2?} | decomp: {:.2?} | EXACT MATCH",
                input.len(),
                pre.len(),
                pre_time,
                comp.len(),
                archive_bpc,
                weights_len,
                total_s,
                total_bpc,
                comp_time,
                decomp_time
            );
        }
        "bench-4b-mt" => {
            if args.len() < 4 {
                eprintln!(
                    "Usage: {} bench-4b-mt <input_file> <weights.htfw> [hash_log2=20] [threads=8]",
                    args[0]
                );
                std::process::exit(1);
            }
            let weights_path = &args[3];
            let hash_log2: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);
            let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
            let input = fs::read(&args[2]).expect("failed to read input file");
            let weights_len = fs::metadata(weights_path).expect("failed to stat weights").len() as usize;

            eprintln!(
                "[bench-4b-mt] compressing {} B across {} threads (h={})...",
                input.len(),
                threads,
                hash_log2
            );
            let t0 = Instant::now();
            let comp = compress_l4b_mt(&input, hash_log2, weights_path, threads)
                .expect("compress_l4b_mt failed");
            let comp_time = t0.elapsed();
            let archive_bpc = (comp.len() as f64 * 8.0) / (input.len() as f64);
            eprintln!(
                "[bench-4b-mt] compressed -> {} B ({:.4} bpc) in {:.2?}; verifying decompression...",
                comp.len(),
                archive_bpc,
                comp_time
            );

            let t1 = Instant::now();
            let decomp = decompress_l4b_mt(&comp, weights_path).expect("decompress_l4b_mt failed");
            let decomp_time = t1.elapsed();
            assert_eq!(input, decomp, "ROUNDTRIP MISMATCH!");

            let total_s = comp.len() + weights_len;
            let total_bpc = (total_s as f64 * 8.0) / (input.len() as f64);
            println!(
                "Level 4B-MT (h={hash_log2}, t={threads}) | raw: {} B -> archive: {} B ({:.4} bpc) | +weights({} B): {} B ({:.4} bpc) | comp: {:.2?} | decomp: {:.2?} | EXACT MATCH",
                input.len(),
                comp.len(),
                archive_bpc,
                weights_len,
                total_s,
                total_bpc,
                comp_time,
                decomp_time
            );
        }
        "compress" => {
            let hash_log2: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(19);
            let input = fs::read(&args[2]).expect("failed to read input file");
            let comp = compress_l4(&input, hash_log2);
            fs::write(&args[3], &comp).expect("failed to write output file");
        }
        "decompress" => {
            let comp = fs::read(&args[2]).expect("failed to read compressed file");
            let decomp = decompress_l4(&comp).expect("decompression failed");
            fs::write(&args[3], &decomp).expect("failed to write output file");
        }
        "preprocess" => {
            let input = fs::read(&args[2]).expect("failed to read input file");
            let pre = preprocess::encode(&input);
            fs::write(&args[3], &pre).expect("failed to write preprocessed file");
        }
        "compress-ext" => {
            if args.len() < 5 {
                eprintln!(
                    "Usage: {} compress-ext <pre_file> <out_archive> <d_model> [hash_log2=20]",
                    args[0]
                );
                std::process::exit(1);
            }
            let pre = fs::read(&args[2]).expect("failed to read preprocessed file");
            let d_model: usize = args[4].parse().expect("invalid d_model");
            let hash_log2: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(20);
            let mut stdin = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
            let comp = compress_l4b_ext(&pre, hash_log2, d_model, &mut stdin)
                .expect("compress_l4b_ext failed");
            fs::write(&args[3], &comp).expect("failed to write archive");
        }
        "decompress-ext" => {
            if args.len() < 5 {
                eprintln!(
                    "Usage: {} decompress-ext <in_archive> <out_raw_file> <d_model>",
                    args[0]
                );
                std::process::exit(1);
            }
            let comp = fs::read(&args[2]).expect("failed to read archive");
            let d_model: usize = args[4].parse().expect("invalid d_model");
            let mut stdin = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
            let raw = decompress_l4b_ext(&comp, d_model, &mut stdin)
                .expect("decompress_l4b_ext failed");
            fs::write(&args[3], &raw).expect("failed to write decoded output");
        }
        other => {
            eprintln!("Unknown command: {other}");
            std::process::exit(1);
        }
    }
}
