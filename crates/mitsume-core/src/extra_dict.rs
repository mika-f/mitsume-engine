//! Large-scale extra dictionaries (追加辞書): file-based, zero-copy mmap dictionaries that extend the system
//! dictionary without polluting the user's personal word list or blowing up Pruner/CharLM latency.
//!
//! Supported input formats (auto-detected):
//! 1. Pre-compiled `MTSMDICT` binary (`.mdict` / `.dict`): opened directly via `mmap` in < 0.1 ms with near-zero RAM.
//! 2. Mozc / NEologd 5-column TSV (`reading \t left_id \t right_id \t cost \t surface`).
//! 3. Mitsume / Google Japanese Input / Mozc user / ATOK / MS-IME TSV or CSV (`reading \t surface [\t pos ...]`).
//! 4. SKK dictionary format (`SKK-JISYO.*`: `reading /cand1;annotation/cand2/`), skipping okuri-ari entries.
//!
//! Text dictionaries are compiled once into the same compact `MTSMDICT` binary layout used by the system dictionary
//! (sorted UTF-8 readings + `PrefixCache` + `CachedDictionary`), so 100k–1M+ words incur almost zero startup time,
//! RAM overhead, or per-conversion lookup cost.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use crate::dictionary::{self, CachedDictionary, Dictionary, PrefixCache};
use crate::error::{Error, Result};
use crate::lexicon::kata_to_hira;
use crate::user_lexicon::Kind as UserKind;

/// Maximum reading length (in characters) indexed by extra dictionaries.
pub const MAX_EXTRA_READING_CHARS: usize = 32;
/// Maximum surface length (in characters) accepted by extra dictionaries.
pub const MAX_EXTRA_SURFACE_CHARS: usize = 64;
/// Maximum surfaces retained per reading inside a compiled extra dictionary.
pub const EXTRA_TOP_N: usize = 60;
/// Maximum surfaces injected per reading per extra dictionary during lattice construction so huge dictionaries
/// never crowd out regular candidates inside the 128-edge-per-position lattice cap.
pub const EXTRA_LATTICE_PER_READING: usize = 16;

const DEFAULT_EXTRA_COST: i32 = 7000;

/// Statistics reported when compiling or loading an extra dictionary file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompileStats {
    pub entry_count: usize,
    pub reading_count: usize,
    pub skipped_lines: usize,
    pub was_prebuilt: bool,
}

/// An opened extra dictionary backed by `CachedDictionary` + `PrefixCache` (zero-copy mmap for `.mdict`).
pub struct ExtraDict {
    id: String,
    dict: CachedDictionary,
    prefix_cache: PrefixCache,
    max_span: usize,
}

impl ExtraDict {
    /// Opens an extra dictionary from `path`. Pre-compiled `MTSMDICT` binaries are memory-mapped directly;
    /// text dictionaries (TSV, CSV, Mozc 5-col, SKK) are compiled in memory on the fly.
    pub fn open(id: impl Into<String>, path: &Path) -> Result<Self> {
        let io = |source| Error::Io { path: path.to_path_buf(), source };
        let mut magic = [0u8; 8];
        let is_prebuilt = {
            let mut f = File::open(path).map_err(io)?;
            f.read_exact(&mut magic).is_ok() && &magic == b"MTSMDICT"
        };
        let dict = if is_prebuilt {
            Dictionary::open(path)?
        } else {
            let raw = fs::read(path).map_err(io)?;
            let (bytes, _) = compile_bytes(&raw, path)?;
            Dictionary::from_bytes(bytes)?
        };
        Ok(Self::from_dictionary(id.into(), dict))
    }

    pub fn from_dictionary(id: String, dict: Dictionary) -> Self {
        let max_span = dict.max_span().clamp(1, MAX_EXTRA_READING_CHARS);
        let prefix_cache = dict.prefix_cache();
        Self {
            id,
            dict: CachedDictionary::new(dict),
            prefix_cache,
            max_span,
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn max_span(&self) -> usize {
        self.max_span
    }

    pub fn entry_count(&self) -> usize {
        self.dict.entry_count()
    }

    pub fn reading_count(&self) -> usize {
        self.dict.len()
    }

    pub(crate) fn dict(&self) -> &CachedDictionary {
        &self.dict
    }

    pub(crate) fn prefix_cache(&self) -> &PrefixCache {
        &self.prefix_cache
    }
}

/// Compiles `src_path` (text or pre-compiled `MTSMDICT`) into a compact mmap-ready `.mdict` file at `dst_path`.
/// Writes atomically via a temporary sibling file.
pub fn compile_file(src_path: &Path, dst_path: &Path) -> Result<CompileStats> {
    let raw = fs::read(src_path).map_err(|source| Error::Io { path: src_path.to_path_buf(), source })?;
    let (bytes, stats) = compile_bytes(&raw, src_path)?;
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| Error::Io { path: parent.to_path_buf(), source })?;
        }
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        dst_path.file_name().and_then(|s| s.to_str()).unwrap_or("extra"),
        std::process::id()
    );
    let tmp_path = dst_path.with_file_name(tmp_name);
    fs::write(&tmp_path, &bytes).map_err(|source| Error::Io { path: tmp_path.clone(), source })?;
    if let Err(source) = fs::rename(&tmp_path, dst_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(Error::Io { path: dst_path.to_path_buf(), source });
    }
    Ok(stats)
}

/// Compiles raw file bytes (pre-compiled `MTSMDICT` or text dictionary) into `MTSMDICT` bytes + stats.
pub fn compile_bytes(raw: &[u8], path: &Path) -> Result<(Vec<u8>, CompileStats)> {
    if raw.len() >= 8 && &raw[..8] == b"MTSMDICT" {
        let dict = Dictionary::from_bytes(raw.to_vec())?;
        let stats = CompileStats {
            entry_count: dict.entry_count(),
            reading_count: dict.len(),
            skipped_lines: 0,
            was_prebuilt: true,
        };
        return Ok((raw.to_vec(), stats));
    }
    let text = decode_text(raw)
        .ok_or_else(|| Error::format(path, "file is not valid UTF-8 or UTF-16 text"))?;
    compile_text(&text)
}

/// Compiles UTF-8 text (TSV, CSV, Mozc 5-column, or SKK dictionary) into `MTSMDICT` bytes + stats.
pub fn compile_text(text: &str) -> Result<(Vec<u8>, CompileStats)> {
    let mut rows: Vec<(String, String, i32)> = Vec::new();
    let mut skipped_lines = 0usize;
    let mut max_span = 1usize;

    let is_mitsume_tsv = text.starts_with(crate::user_lexicon::FORMAT);
    let mut in_skk_okuri_ari = false;

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Comments (TSV/CSV `#` / `!`, SKK `;;`)
        if trimmed.starts_with(";;") {
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains("okuri-ari") {
                in_skk_okuri_ari = true;
            } else if lower.contains("okuri-nasi") {
                in_skk_okuri_ari = false;
            }
            continue;
        }
        if trimmed.starts_with('#') || trimmed.starts_with('!') {
            continue;
        }

        // 1. SKK dictionary line: `reading /cand1;note/cand2/` (no tabs)
        if !line.contains('\t') {
            if let Some((skk_key, skk_rest)) = split_skk_line(trimmed) {
                if in_skk_okuri_ari || is_skk_okuri_ari_key(skk_key) {
                    continue;
                }
                let Some(reading) = normalize_extra_reading(skk_key) else {
                    skipped_lines += 1;
                    continue;
                };
                let rlen = reading.chars().count();
                let mut added_any = false;
                for raw_cand in skk_rest.split('/') {
                    if raw_cand.is_empty() {
                        continue;
                    }
                    let surface = raw_cand.split(';').next().unwrap_or("").trim();
                    if surface.is_empty() || surface.starts_with("(concat ") {
                        continue;
                    }
                    if check_extra_surface(surface) {
                        rows.push((reading.clone(), surface.to_string(), DEFAULT_EXTRA_COST));
                        max_span = max_span.max(rlen);
                        added_any = true;
                    }
                }
                if !added_any {
                    skipped_lines += 1;
                }
                continue;
            }
        }

        // 2. Delimited line (TSV or CSV)
        let sep = if line.contains('\t') { '\t' } else { ',' };
        let mut cols_buf = [""; 6];
        let mut ncols = 0usize;
        for part in line.split(sep) {
            if ncols < cols_buf.len() {
                cols_buf[ncols] = if sep == ',' {
                    part.trim().trim_matches('"').trim()
                } else {
                    part.trim()
                };
                ncols += 1;
            } else {
                break;
            }
        }
        if ncols < 2 {
            skipped_lines += 1;
            continue;
        }

        // 2a. Mozc / NEologd 5-column system dictionary format: reading \t lid \t rid \t cost \t surface
        if sep == '\t'
            && !is_mitsume_tsv
            && ncols >= 5
            && !cols_buf[4].is_empty()
            && cols_buf[1].parse::<i32>().is_ok()
            && cols_buf[2].parse::<i32>().is_ok()
        {
            if let Ok(cost) = cols_buf[3].parse::<i32>() {
                let Some(reading) = normalize_extra_reading(cols_buf[0]) else {
                    skipped_lines += 1;
                    continue;
                };
                let surface = cols_buf[4];
                if !check_extra_surface(surface) {
                    skipped_lines += 1;
                    continue;
                }
                max_span = max_span.max(reading.chars().count());
                rows.push((reading, surface.to_string(), cost.clamp(-5000, 30000)));
                continue;
            }
        }

        // 2b. Standard TSV/CSV: reading \t surface [\t pos ...]
        let Some(reading) = normalize_extra_reading(cols_buf[0]) else {
            skipped_lines += 1;
            continue;
        };
        let surface = cols_buf[1];
        if !check_extra_surface(surface) {
            skipped_lines += 1;
            continue;
        }
        let cost = if ncols >= 3 && !cols_buf[2].is_empty() {
            cost_from_pos(cols_buf[2])
        } else {
            DEFAULT_EXTRA_COST
        };
        max_span = max_span.max(reading.chars().count());
        rows.push((reading, surface.to_string(), cost));
    }

    let (bytes, entry_count, reading_count) =
        dictionary::serialize_extra(rows, EXTRA_TOP_N, max_span.min(MAX_EXTRA_READING_CHARS));
    Ok((
        bytes,
        CompileStats {
            entry_count,
            reading_count,
            skipped_lines,
            was_prebuilt: false,
        },
    ))
}

fn decode_text(raw: &[u8]) -> Option<String> {
    if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE {
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16(&units).ok();
    }
    if raw.len() >= 2 && raw[0] == 0xFE && raw[1] == 0xFF {
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16(&units).ok();
    }
    let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(raw);
    std::str::from_utf8(body).ok().map(str::to_string)
}

fn split_skk_line(line: &str) -> Option<(&str, &str)> {
    let (key, rest) = line.split_once(' ')?;
    let rest = rest.trim_start();
    if !key.is_empty() && rest.starts_with('/') && rest.ends_with('/') && rest.len() >= 3 {
        Some((key, &rest[1..rest.len() - 1]))
    } else {
        None
    }
}

fn is_skk_okuri_ari_key(key: &str) -> bool {
    let mut chars = key.chars();
    let Some(first) = chars.next() else { return false };
    let Some(last) = chars.last() else { return false };
    let first_kana = ('\u{3041}'..='\u{3096}').contains(&first) || first == 'ー';
    first_kana && last.is_ascii_lowercase()
}

/// Normalizes a reading for extra dictionaries: katakana -> hiragana, full-width ASCII -> half-width,
/// ASCII letters -> lower case; accepts hiragana, `ー`, and ASCII alphanumeric (`1..=32` chars).
pub fn normalize_extra_reading(reading: &str) -> Option<String> {
    let reading = reading.trim();
    if reading.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(reading.len());
    let mut count = 0usize;
    for c in reading.chars() {
        count += 1;
        if count > MAX_EXTRA_READING_CHARS {
            return None;
        }
        let c = match c as u32 {
            0x30A1..=0x30F6 => kata_to_hira(c),
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            _ => c,
        };
        let c = c.to_ascii_lowercase();
        let ok = ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー' || c.is_ascii_alphanumeric();
        if !ok {
            return None;
        }
        out.push(c);
    }
    (!out.is_empty()).then_some(out)
}

fn check_extra_surface(surface: &str) -> bool {
    let mut count = 0usize;
    for c in surface.chars() {
        count += 1;
        if count > MAX_EXTRA_SURFACE_CHARS || c == '\t' || c == '\n' || c == '\r' {
            return false;
        }
    }
    count > 0
}

fn cost_from_pos(pos: &str) -> i32 {
    if let Some(kind) = UserKind::parse(pos) {
        return kind.mozc_cost();
    }
    let p = pos.trim();
    if p.contains("姓") {
        UserKind::Surname.mozc_cost()
    } else if p == "名" || p.contains("人名") || p.contains("人他") || p.contains("名前") {
        UserKind::GivenName.mozc_cost()
    } else if p.contains("地") {
        UserKind::Place.mozc_cost()
    } else if p.contains("組織") || p.contains("団体") {
        UserKind::Organization.mozc_cost()
    } else if p.contains("固有") || p.contains("製品") || p.contains("作品") {
        UserKind::Product.mozc_cost()
    } else if ["短縮", "定型", "固定句", "感動", "顔文字", "独立", "挨拶"]
        .iter()
        .any(|k| p.contains(k))
    {
        UserKind::Phrase.mozc_cost()
    } else {
        DEFAULT_EXTRA_COST
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_tsv_csv_mozc5_and_skk() {
        let tsv = "# comment\nみつめ\t蜜目\t製品/作品\nラズパイ\tRaspberry Pi\t一般名詞\n";
        let (bytes, stats) = compile_text(tsv).unwrap();
        assert_eq!((stats.entry_count, stats.reading_count, stats.skipped_lines), (2, 2, 0));
        let dict = Dictionary::from_bytes(bytes).unwrap();
        assert!(dict.lookup("みつめ").is_some());
        assert!(dict.lookup("らずぱい").is_some());

        let mozc5 = "ねこ\t1851\t1851\t4200\t猫ちゃん\n";
        let (bytes, stats) = compile_text(mozc5).unwrap();
        assert_eq!(stats.entry_count, 1);
        let dict = Dictionary::from_bytes(bytes).unwrap();
        let idx = dict.lookup("ねこ").unwrap();
        let cached = CachedDictionary::new(dict);
        let first = cached.mozc_cached(idx).next().unwrap();
        assert_eq!((first.0, first.1), ("猫ちゃん", 4200));

        let skk = concat!(
            ";; okuri-ari entries.\n",
            "あるk /歩/\n",
            ";; okuri-nasi entries.\n",
            "みつめ /蜜目;IME/三つ目/\n",
            "きゅーばねてぃす /Kubernetes/(concat \"bad\")/\n",
        );
        let (bytes, stats) = compile_text(skk).unwrap();
        assert_eq!((stats.entry_count, stats.reading_count), (3, 2));
        let dict = Dictionary::from_bytes(bytes).unwrap();
        assert!(dict.lookup("あるk").is_none());
        assert!(dict.lookup("みつめ").is_some());
        assert!(dict.lookup("きゅーばねてぃす").is_some());
    }

    #[test]
    fn prebuilt_round_trips_and_compiles_100k_fast() {
        let mut big = String::with_capacity(4_000_000);
        for i in 0..100_000u32 {
            // 100,000 distinct entries across 50,000 readings
            let r = format!("てすと{:05}", i / 2);
            let s = format!("用語{i}");
            big.push_str(&r);
            big.push('\t');
            big.push_str(&s);
            big.push_str("\t一般名詞\n");
        }
        let t0 = std::time::Instant::now();
        let (bytes, stats) = compile_text(&big).unwrap();
        let dt = t0.elapsed();
        assert_eq!(stats.entry_count, 100_000);
        assert_eq!(stats.reading_count, 50_000);
        assert_eq!(stats.skipped_lines, 0);
        assert!(!stats.was_prebuilt);
        // Prebuilt passthrough
        let (bytes2, stats2) = compile_bytes(&bytes, Path::new("big.mdict")).unwrap();
        assert!(stats2.was_prebuilt);
        assert_eq!(stats2.entry_count, 100_000);
        assert_eq!(bytes2.len(), bytes.len());
        assert!(dt.as_secs() < 5, "100k compile took too long: {dt:?}");
    }
}
