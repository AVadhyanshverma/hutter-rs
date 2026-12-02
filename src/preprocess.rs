//! Level 3/4A: Reversible Wikipedia XML, ISO Timestamp & Canonical ID Preprocessor.
//!
//! Mode `0`: raw passthrough (tiny/binary inputs).
//! Mode `1`: lossless compaction using unused ASCII control tokens (`0x01..=0x1F`, `0x7F`)
//!           with `0x1B` escaping for any literal reserved byte:
//!   - 24 frequent >=4-byte MediaWiki XML tags & entities
//!   - `TS_TOK (0x1E)` + 5 high-bit bytes (`0x80..=0xFF`) packing `YYYY-MM-DDTHH:MM:SSZ`
//!   - `ID_TOK (0x1F)` + self-delimiting high-bit varint (`0x80..=0xFF`) packing `<id>N</id>`

const ESC: u8 = 0x1B;
const TS_TOK: u8 = 0x1E;
const ID_TOK: u8 = 0x1F;

const XML_TOKENS: [u8; 25] = [
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13,
    0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1C, 0x1D,
];

/// Longest/most specific patterns first where prefixes overlap.
/// Designed so `<id>N</id>` and `<timestamp>...</timestamp>` remain intact for binary packing.
const XML_PATTERNS: [&[u8]; 25] = [
    b"\n      </contributor>\n      <text xml:space=\"preserve\">",
    b"\n      <contributor>\n        <username>",
    b"\n      <contributor>",
    b"</text>\n    </revision>\n  </page>",
    b"\n    <revision>\n      ",
    b"</username>\n        ",
    b"\n  <page>\n    <title>",
    b"</title>\n    ",
    b"\n      <comment>",
    b"\n      <minor />",
    b"<restrictions>",
    b"</restrictions>",
    b"[[Category:",
    b"#REDIRECT [[",
    b"</comment>",
    b"\n      ",
    b"http://",
    b"www.",
    b".org",
    b".com",
    b"&quot;",
    b"&amp;",
    b"&lt;",
    b"&gt;",
    b"</id>",
];

struct Tables {
    is_reserved: [bool; 256],
    xml_index: [i8; 256],
}

fn build_tables() -> Tables {
    let mut is_reserved = [false; 256];
    let mut xml_index = [-1i8; 256];

    is_reserved[ESC as usize] = true;
    is_reserved[TS_TOK as usize] = true;
    is_reserved[ID_TOK as usize] = true;
    for (idx, &tok) in XML_TOKENS.iter().enumerate() {
        is_reserved[tok as usize] = true;
        xml_index[tok as usize] = idx as i8;
    }

    Tables {
        is_reserved,
        xml_index,
    }
}

#[inline]
fn parse_2d(b: &[u8]) -> Option<u32> {
    if b.len() >= 2 && b[0].is_ascii_digit() && b[1].is_ascii_digit() {
        Some(((b[0] - b'0') as u32) * 10 + ((b[1] - b'0') as u32))
    } else {
        None
    }
}

/// Try parsing `<timestamp>YYYY-MM-DDTHH:MM:SSZ</timestamp>` (43 bytes) into 31 bits.
fn try_encode_timestamp(slice: &[u8]) -> Option<[u8; 5]> {
    const PREFIX: &[u8] = b"<timestamp>";
    const SUFFIX: &[u8] = b"</timestamp>";
    if slice.len() < 43 || !slice.starts_with(PREFIX) || &slice[31..43] != SUFFIX {
        return None;
    }
    let ts = &slice[11..31]; // YYYY-MM-DDTHH:MM:SSZ (20 bytes)
    if ts[4] != b'-' || ts[7] != b'-' || ts[10] != b'T' || ts[13] != b':' || ts[16] != b':' || ts[19] != b'Z' {
        return None;
    }
    let y_hi = parse_2d(&ts[0..2])?;
    let y_lo = parse_2d(&ts[2..4])?;
    let year = y_hi * 100 + y_lo;
    if !(2000..=2031).contains(&year) {
        return None;
    }
    let month = parse_2d(&ts[5..7])?;
    let day = parse_2d(&ts[8..10])?;
    let hour = parse_2d(&ts[11..13])?;
    let min = parse_2d(&ts[14..16])?;
    let sec = parse_2d(&ts[17..19])?;

    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
        return None;
    }

    let packed: u32 = ((year - 2000) << 26)
        | (month << 22)
        | (day << 17)
        | (hour << 12)
        | (min << 6)
        | sec;

    Some([
        0x80 | ((packed & 0x7F) as u8),
        0x80 | (((packed >> 7) & 0x7F) as u8),
        0x80 | (((packed >> 14) & 0x7F) as u8),
        0x80 | (((packed >> 21) & 0x7F) as u8),
        0x80 | (((packed >> 28) & 0x7F) as u8),
    ])
}

#[inline]
fn write_2d(out: &mut Vec<u8>, v: u32) {
    out.push(b'0' + (v / 10) as u8);
    out.push(b'0' + (v % 10) as u8);
}

fn decode_timestamp(bytes: &[u8; 5], out: &mut Vec<u8>) -> Result<(), &'static str> {
    for &b in bytes {
        if b < 0x80 {
            return Err("invalid timestamp payload byte");
        }
    }
    let packed: u32 = ((bytes[0] & 0x7F) as u32)
        | (((bytes[1] & 0x7F) as u32) << 7)
        | (((bytes[2] & 0x7F) as u32) << 14)
        | (((bytes[3] & 0x7F) as u32) << 21)
        | (((bytes[4] & 0x7F) as u32) << 28);

    let year = 2000 + (packed >> 26);
    let month = (packed >> 22) & 0xF;
    let day = (packed >> 17) & 0x1F;
    let hour = (packed >> 12) & 0x1F;
    let min = (packed >> 6) & 0x3F;
    let sec = packed & 0x3F;

    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
        return Err("invalid unpacked timestamp fields");
    }

    out.extend_from_slice(b"<timestamp>");
    write_2d(out, year / 100);
    write_2d(out, year % 100);
    out.push(b'-');
    write_2d(out, month);
    out.push(b'-');
    write_2d(out, day);
    out.push(b'T');
    write_2d(out, hour);
    out.push(b':');
    write_2d(out, min);
    out.push(b':');
    write_2d(out, sec);
    out.extend_from_slice(b"Z</timestamp>");
    Ok(())
}

/// Try matching `<id>DIGITS</id>` where `DIGITS` is canonical decimal `< 2^36`.
/// Returns `(total_consumed_bytes, varint_bytes)` where varint uses `0x80..=0xBF` (cont) / `0xC0..=0xFF` (end).
fn try_encode_id(slice: &[u8]) -> Option<(usize, [u8; 6], usize)> {
    const PREFIX: &[u8] = b"<id>";
    const SUFFIX: &[u8] = b"</id>";
    if slice.len() < 10 || !slice.starts_with(PREFIX) {
        return None;
    }
    let mut i = 4usize;
    let mut val: u64 = 0;
    let limit = slice.len().min(4 + 12);
    while i < limit && slice[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((slice[i] - b'0') as u64)?;
        i += 1;
    }
    let dlen = i - 4;
    if dlen == 0 || !slice[i..].starts_with(SUFFIX) {
        return None;
    }
    // Reject leading zeros (except "0" itself) so roundtrip is exact
    if dlen > 1 && slice[4] == b'0' {
        return None;
    }
    if val >= (1u64 << 36) {
        return None;
    }

    let mut buf = [0u8; 6];
    let mut k = 0usize;
    let mut rem = val;
    loop {
        let chunk = (rem & 0x3F) as u8;
        rem >>= 6;
        if rem == 0 {
            buf[k] = 0xC0 | chunk;
            k += 1;
            break;
        } else {
            buf[k] = 0x80 | chunk;
            k += 1;
        }
    }
    Some((i + SUFFIX.len(), buf, k))
}

/// Losslessly preprocess `input`.
pub fn encode(input: &[u8]) -> Vec<u8> {
    if input.len() < 128 {
        let mut out = Vec::with_capacity(1 + input.len());
        out.push(0);
        out.extend_from_slice(input);
        return out;
    }

    let tbl = build_tables();
    let reserved_count = input.iter().filter(|&&b| tbl.is_reserved[b as usize]).count();
    if reserved_count * 20 > input.len() {
        let mut out = Vec::with_capacity(1 + input.len());
        out.push(0);
        out.extend_from_slice(input);
        return out;
    }

    let mut xml_first = [false; 256];
    for p in XML_PATTERNS {
        xml_first[p[0] as usize] = true;
    }

    let mut out = Vec::with_capacity(input.len() + 1);
    out.push(1);

    let mut pos = 0usize;
    while pos < input.len() {
        let b = input[pos];

        // 1. Try <timestamp>...</timestamp> or <id>...</id> when starting with '<'
        if b == b'<' {
            if let Some(ts_bytes) = try_encode_timestamp(&input[pos..]) {
                out.push(TS_TOK);
                out.extend_from_slice(&ts_bytes);
                pos += 43;
                continue;
            }
            if let Some((consumed, buf, k)) = try_encode_id(&input[pos..]) {
                out.push(ID_TOK);
                out.extend_from_slice(&buf[..k]);
                pos += consumed;
                continue;
            }
        }

        // 2. Try XML/entity structural pattern match
        if xml_first[b as usize] {
            let mut matched = false;
            for (tok_idx, &pat) in XML_PATTERNS.iter().enumerate() {
                if input[pos..].starts_with(pat) {
                    out.push(XML_TOKENS[tok_idx]);
                    pos += pat.len();
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
        }

        // 3. Literal byte
        if tbl.is_reserved[b as usize] {
            out.push(ESC);
        }
        out.push(b);
        pos += 1;
    }

    out
}

const WRT_WORDS: [&[u8]; 128] = [
    b"the", b"and", b"was", b"that", b"for", b"with", b"his", b"from",
    b"are", b"which", b"not", b"also", b"have", b"were", b"this", b"but",
    b"has", b"had", b"one", b"first", b"their", b"its", b"been", b"other",
    b"who", b"all", b"more", b"they", b"most", b"sub", b"text", b"used",
    b"into", b"some", b"such", b"two", b"can", b"than", b"after", b"many",
    b"time", b"only", b"space", b"name", b"html", b"right", b"years", b"would",
    b"align", b"when", b"language", b"math", b"about", b"may", b"preserve", b"between",
    b"him", b"known", b"contributor", b"left", b"xml", b"people", b"called", b"over",
    b"these", b"year", b"sup", b"there", b"jpg", b"thumb", b"use", b"them",
    b"number", b"where", b"ndash", b"made", b"being", b"style", b"century", b"any",
    b"out", b"small", b"ref", b"state", b"under", b"before", b"world", b"see",
    b"well", b"often", b"nbsp", b"then", b"system", b"htm", b"film", b"title",
    b"during", b"will", b"her", b"new", b"later", b"history", b"against", b"both",
    b"found", b"city", b"part", b"while", b"three", b"links", b"became", b"form",
    b"through", b"same", b"like", b"work", b"center", b"could", b"example", b"very",
    b"life", b"war", b"death", b"now", b"even", b"several", b"early", b"each",
];

fn wrt_lookup(word: &[u8]) -> Option<u8> {
    if word.len() < 3 || word.len() > 11 {
        return None;
    }
    for (idx, &w) in WRT_WORDS.iter().enumerate() {
        if w == word {
            return Some(0x80 + (idx as u8));
        }
    }
    None
}

/// Losslessly preprocess `input` with Mode 1 (XML + Timestamp + ID) plus Mode 2 static 128-word WRT.
pub fn encode_wrt(input: &[u8]) -> Vec<u8> {
    if input.len() < 128 {
        let mut out = Vec::with_capacity(1 + input.len());
        out.push(0);
        out.extend_from_slice(input);
        return out;
    }

    let tbl = build_tables();
    let high_or_reserved = input
        .iter()
        .filter(|&&b| tbl.is_reserved[b as usize] || b >= 0x80)
        .count();
    if high_or_reserved * 10 > input.len() {
        return encode(input);
    }

    let mut xml_first = [false; 256];
    for p in XML_PATTERNS {
        xml_first[p[0] as usize] = true;
    }

    let mut out = Vec::with_capacity(input.len() + 1);
    out.push(2);

    let mut pos = 0usize;
    while pos < input.len() {
        let b = input[pos];

        if b == b'<' {
            if let Some(ts_bytes) = try_encode_timestamp(&input[pos..]) {
                out.push(TS_TOK);
                out.extend_from_slice(&ts_bytes);
                pos += 43;
                continue;
            }
            if let Some((consumed, buf, k)) = try_encode_id(&input[pos..]) {
                out.push(ID_TOK);
                out.extend_from_slice(&buf[..k]);
                pos += consumed;
                continue;
            }
        }

        if xml_first[b as usize] {
            let mut matched = false;
            for (tok_idx, &pat) in XML_PATTERNS.iter().enumerate() {
                if input[pos..].starts_with(pat) {
                    out.push(XML_TOKENS[tok_idx]);
                    pos += pat.len();
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
        }

        // Whole ASCII alphabetic word match -> single 0x80..=0xFF token
        if b.is_ascii_alphabetic() {
            let mut end = pos + 1;
            while end < input.len() && input[end].is_ascii_alphabetic() {
                end += 1;
            }
            if let Some(tok) = wrt_lookup(&input[pos..end]) {
                out.push(tok);
                pos = end;
                continue;
            }
            out.extend_from_slice(&input[pos..end]);
            pos = end;
            continue;
        }

        if tbl.is_reserved[b as usize] || b >= 0x80 {
            out.push(ESC);
        }
        out.push(b);
        pos += 1;
    }

    out
}

/// Deterministic Wikipedia + WRT pretraining corpus for statistical models (`CM` / `PPM` / `Word`).
pub fn pretrain_bytes(include_wrt_tokens: bool) -> Vec<u8> {
    let mut s = Vec::with_capacity(8192);
    // Warm up common XML + Wikipedia structures
    for pat in XML_PATTERNS {
        s.extend_from_slice(pat);
        s.push(b' ');
    }
    let templates: &[&[u8]] = &[
        b"  <page>\n    <title>Wikipedia article</title>\n    <id>12345</id>\n    <revision>\n      <timestamp>2006-03-01T12:00:00Z</timestamp>\n      <contributor>\n        <username>User</username>\n        <id>100</id>\n      </contributor>\n      <minor />\n      <comment>clean up</comment>\n      <text xml:space=\"preserve\">",
        b"== External links ==\n== References ==\n== See also ==\n== History ==\n[[Category:",
        b"{{cite web|url=http://www.|title=|accessdate=}} {{cite book|author=|title=|year=}}",
        b"the of and in to a was is that for on as with by he it from at are which this be or an have not were has had one",
    ];
    for _ in 0..3 {
        for &t in templates {
            if include_wrt_tokens {
                let enc = encode_wrt(t);
                if enc.len() > 1 {
                    s.extend_from_slice(&enc[1..]);
                }
            } else {
                let enc = encode(t);
                if enc.len() > 1 {
                    s.extend_from_slice(&enc[1..]);
                }
            }
            s.push(b'\n');
        }
    }
    if include_wrt_tokens {
        for (idx, _) in WRT_WORDS.iter().enumerate() {
            let tok = 0x80 + (idx as u8);
            s.extend_from_slice(&[b' ', tok, b' ']);
            s.extend_from_slice(&[b' ', tok, b',', b' ']);
            s.extend_from_slice(&[b' ', tok, b'.', b'\n']);
        }
    }
    s
}

/// Invert `preprocess::encode` and `preprocess::encode_wrt` bit-for-bit.
pub fn decode(encoded: &[u8]) -> Result<Vec<u8>, &'static str> {
    if encoded.is_empty() {
        return Err("empty preprocessed stream");
    }
    match encoded[0] {
        0 => Ok(encoded[1..].to_vec()),
        mode @ (1 | 2) => {
            let is_wrt = mode == 2;
            let tbl = build_tables();
            let mut out = Vec::with_capacity(encoded.len() + encoded.len() / 5);
            let mut pos = 1usize;
            while pos < encoded.len() {
                let b = encoded[pos];
                pos += 1;
                if b == ESC {
                    if pos >= encoded.len() {
                        return Err("dangling escape byte");
                    }
                    out.push(encoded[pos]);
                    pos += 1;
                } else if b == TS_TOK {
                    if pos + 5 > encoded.len() {
                        return Err("truncated timestamp payload");
                    }
                    let arr: [u8; 5] = encoded[pos..pos + 5].try_into().unwrap();
                    decode_timestamp(&arr, &mut out)?;
                    pos += 5;
                } else if b == ID_TOK {
                    let mut val: u64 = 0;
                    let mut shift = 0u32;
                    loop {
                        if pos >= encoded.len() || shift > 36 {
                            return Err("truncated or invalid id varint");
                        }
                        let vb = encoded[pos];
                        pos += 1;
                        if vb < 0x80 {
                            return Err("invalid id varint byte");
                        }
                        val |= ((vb & 0x3F) as u64) << shift;
                        if vb >= 0xC0 {
                            break;
                        }
                        shift += 6;
                    }
                    out.extend_from_slice(b"<id>");
                    out.extend_from_slice(val.to_string().as_bytes());
                    out.extend_from_slice(b"</id>");
                } else if tbl.xml_index[b as usize] >= 0 {
                    out.extend_from_slice(XML_PATTERNS[tbl.xml_index[b as usize] as usize]);
                } else if is_wrt && b >= 0x80 {
                    out.extend_from_slice(WRT_WORDS[(b - 0x80) as usize]);
                } else {
                    out.push(b);
                }
            }
            Ok(out)
        }
        _ => Err("unknown preprocessing mode"),
    }
}
