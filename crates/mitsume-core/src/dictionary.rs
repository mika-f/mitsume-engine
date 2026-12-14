//! The dictionary as one compact file: per reading, the top N surfaces (with costs) of the Mozc OSS dictionary and
//! of SudachiDict (only surfaces Mozc lacks for that reading), which is all the lattice uses. `build` makes it once
//! from the raw dictionaries; `Dictionary::open` maps it into memory, so nothing is parsed at startup and only the
//! pages a lattice touches are read.
//!
//! Layout (little-endian; every section starts at a multiple of 4 bytes):
//!
//! | section | contents |
//! |---|---|
//! | header (64 bytes) | magic "MTSMDICT", version, top N, longest reading, reading count R, surface count S, entry count N, readings blob length, surfaces blob length, (table rows: fields 8 and 9), lattice (field 10, version 2) |
//! | reading offsets [R + 1] u32 | byte offsets into the readings blob; readings are sorted by their UTF-8 bytes |
//! | entry starts [R + 1] u32 | first entry of each reading: its Mozc entries, then its Sudachi entries |
//! | Sudachi starts [R] u32 | first Sudachi entry of each reading |
//! | entries [N] (u32, i32) | surface id, cost |
//! | surface offsets [S + 1] u32 | byte offsets into the surfaces blob |
//! | readings blob, surfaces blob | UTF-8 |
//!
//! Optionally, each surface's row in a surface table follows (`table_rows`; header fields 8 and 9).
//!
//! Each reading keeps its top N surfaces (default: Mozc 60, Sudachi 30) ordered with personal names after non-names.

use std::cell::Cell;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::ops::{Deref, Range};
use std::path::Path;

use memmap2::Mmap;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{Error, Result};
use crate::lexicon::kata_to_hira;

mod table_rows;

const MAGIC: &[u8; 8] = b"MTSMDICT";
const VERSION: u32 = 1;
const VERSION_CURRENT: u32 = 2;
/// Default Mozc surfaces per reading in the unified lattice dictionary.
pub const DEFAULT_TOP_N: usize = 60;
/// Default Sudachi surfaces per reading in the unified lattice dictionary.
pub const DEFAULT_TOP_N_SUDACHI: usize = 30;
const HEADER_LEN: usize = 64;
/// Sudachi spelling variants with decorations the reading never contains (e.g. "なぁ〜" for な) are never gold.
const DECORATIONS: &[char] = &['〜', '~', '!', '?', '！', '？', 'ー', '・'];

/// Reading -> (surface, cost), cheapest first.
type Lists = FxHashMap<String, Vec<(String, i32)>>;

/// One dictionary row: reading, surface, cost, and whether it is a personal name.
type Row = (String, String, i32, bool);

/// Mozc's id.def features of personal names (名詞,固有名詞,人名,{一般,名,姓}; mitsume's `MOZC_NAME_FEATURES`).
const MOZC_NAME_FEATURES: &str = "名詞,固有名詞,人名,";
/// Sudachi's part of speech of personal names (its POS columns 1 to 3; mitsume's `SUDACHI_NAME_POS`).
const SUDACHI_NAME_POS: [&str; 3] = ["名詞", "固有名詞", "人名"];

/// Reads the raw Mozc and Sudachi dictionaries and returns the compact dictionary file's bytes.
/// Readings longer than `max_span` characters are left out; each reading keeps its top `top_n` Mozc and
/// `top_n_sudachi` Sudachi surfaces with personal names ordered after other surfaces.
pub fn build(mozc_dir: &Path, sudachi_dir: &Path, top_n: usize, top_n_sudachi: usize, max_span: usize)
             -> Result<Vec<u8>> {
    let name_ids = mozc_name_ids(mozc_dir)?;
    let mut mozc = top_entries(read_mozc(mozc_dir, max_span, Some(&name_ids))?, top_n, true);
    let mut sudachi = top_entries(read_sudachi(sudachi_dir, max_span, &mozc)?, top_n_sudachi, true);
    filter_cross_reading_traps(&mut mozc, &mut sudachi);
    Ok(serialize(&mozc, &sudachi, top_n, max_span))
}

/// Mozc's ids (dictionary_oss_id.def) whose features are a personal name's.
fn mozc_name_ids(dir: &Path) -> Result<FxHashSet<u32>> {
    let path = dir.join("dictionary_oss_id.def");
    let mut ids = FxHashSet::default();
    for_each_line(&path, |number, line| {
        let Some((id, features)) = line.split_once(' ') else {
            return Err(Error::format(&path, format!("line {number}: no features")));
        };
        if features.starts_with(MOZC_NAME_FEATURES) {
            ids.insert(id.parse().map_err(|_| Error::format(&path, format!("line {number}: the id is not an integer")))?);
        }
        Ok(())
    })?;
    Ok(ids)
}

fn for_each_line(path: &Path, mut f: impl FnMut(usize, &str) -> Result<()>) -> Result<()> {
    let io = |source| Error::Io { path: path.to_path_buf(), source };
    let file = File::open(path).map_err(io)?;
    for (number, line) in BufReader::with_capacity(1 << 20, file).lines().enumerate() {
        f(number + 1, &line.map_err(io)?)?;
    }
    Ok(())
}

/// Mozc's rows; a row is marked as a proper-noun name when `name_ids` contains its left ID.
fn read_mozc(dir: &Path, max_span: usize, name_ids: Option<&FxHashSet<u32>>) -> Result<Vec<Row>> {
    let mut entries = Vec::new();
    let names = (0..10).map(|i| format!("dictionary_oss_dictionary0{i}.txt")).chain(["dictionary_oss_suffix.txt".into()]);
    for name in names {
        let path = dir.join(name);
        for_each_line(&path, |number, line| {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 5 || parts[0].chars().count() > max_span {
                return Ok(());
            }
            let cost = parts[3].parse().map_err(|_| Error::format(&path, format!("line {number}: cost is not an integer")))?;
            let name = match name_ids {
                Some(ids) => ids.contains(&parts[1].parse().map_err(|_| {
                    Error::format(&path, format!("line {number}: the left id is not an integer"))
                })?),
                None => false,
            };
            entries.push((parts[0].to_string(), parts[4].to_string(), cost, name));
            Ok(())
        })?;
    }
    Ok(entries)
}

/// SudachiDict `cost == 0` single-kanji entries on readings of 3+ chars that Mozc already covers (typically
/// `left_id == -1` split/normalization headwords or rare nanori such as `むすめ -> 女`, `かみのけ -> 髪`,
/// `あける -> 暁`) receive the cheapest Sudachi cost bucket and beat everyday multi-character words under a
/// character-level LM. Filter them at dictionary build time without shifting calibrated entry costs.
fn is_sudachi_single_kanji_zero_cost_trap(reading: &str, surface: &str, cost: i32, mozc: &Lists) -> bool {
    if cost != 0 || !mozc.contains_key(reading) || reading.chars().count() < 3 {
        return false;
    }
    let mut chars = surface.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c),
        _ => false,
    }
}

fn read_sudachi(dir: &Path, max_span: usize, mozc: &Lists) -> Result<Vec<Row>> {
    let mut entries = Vec::new();
    for name in ["small_lex.csv", "core_lex.csv", "notcore_lex.csv"] {
        for_each_line(&dir.join(name), |_, line| {
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() < 12 || parts[5] == "補助記号" || parts[5] == "空白" || ["キゴウ", "*", ""].contains(&parts[11]) {
                return Ok(());
            }
            let reading: String = parts[11].chars().map(kata_to_hira).collect();
            if reading.chars().count() > max_span {
                return Ok(());
            }
            let surface = unescape_unicode(parts[4]);
            if mozc.get(&reading).is_some_and(|list| list.iter().any(|(s, _)| *s == surface)) {
                return Ok(());
            }
            if surface.chars().any(|c| DECORATIONS.contains(&c) && !reading.contains(c)) {
                return Ok(());
            }
            let digits = parts[3].trim_start_matches('-');
            let cost = if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                parts[3].parse().unwrap_or(10000)
            } else {
                10000
            };
            if is_sudachi_single_kanji_zero_cost_trap(&reading, &surface, cost, mozc) {
                return Ok(());
            }
            let name = parts[5..8] == SUDACHI_NAME_POS;
            entries.push((reading, surface, cost, name));
            Ok(())
        })?;
    }
    Ok(entries)
}

const CROSS_READING_GAP_MOZC: i32 = 1800;
const CROSS_READING_GAP_SUDACHI: i32 = 2500;
const CROSS_READING_MIN_MAIN_COST: i32 = 1000;
const CROSS_READING_DEMOTE_COST: i32 = 14500;

fn has_cjk_kanji(s: &str) -> bool {
    s.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c))
}

fn is_pure_kana(s: &str) -> bool {
    s.chars().all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー')
}

/// Maps a hiragana character to its unvoiced base (folding yotsugana ず/づ and じ/ぢ) for rendaku checks.
fn unvoiced_kana_class(c: char) -> char {
    match c {
        'が' => 'か', 'ぎ' => 'き', 'ぐ' => 'く', 'げ' => 'け', 'ご' => 'こ',
        'ざ' => 'さ', 'ぜ' => 'せ', 'ぞ' => 'そ',
        'だ' => 'た', 'で' => 'て', 'ど' => 'と',
        'し' | 'じ' | 'ち' | 'ぢ' => 'ち',
        'す' | 'ず' | 'つ' | 'づ' => 'つ',
        'ば' | 'ぱ' => 'は', 'び' | 'ぴ' => 'ひ', 'ぶ' | 'ぷ' => 'ふ', 'べ' | 'ぺ' => 'へ', 'ぼ' | 'ぽ' => 'ほ',
        'ゔ' => 'う',
        _ => c,
    }
}

fn is_rendaku_or_voicing(r1: &str, r2: &str) -> bool {
    let mut c1 = r1.chars();
    let mut c2 = r2.chars();
    let mut diff_pair = None;
    loop {
        match (c1.next(), c2.next()) {
            (Some(a), Some(b)) => {
                if a != b {
                    if diff_pair.is_some() {
                        return false;
                    }
                    diff_pair = Some((a, b));
                }
            }
            (None, None) => break,
            _ => return false,
        }
    }
    diff_pair.is_some_and(|(a, b)| unvoiced_kana_class(a) == unvoiced_kana_class(b))
}

fn is_prefix_truncation(r1: &str, r2: &str) -> bool {
    r1.starts_with(r2) || r2.starts_with(r1)
}

/// Removes or demotes cross-reading traps where a minor/archaic reading maps to a high-frequency kanji
/// surface whose primary Mozc reading is different and much cheaper (e.g. `うまさ -> 甘さ` vs `あまさ`,
/// `たがい -> 違い` vs `ちがい`, `きしょ -> 気色` vs `けしき`, `ふひょう -> 歩兵` vs `ほへい`).
///
/// Unconditional character LMs score `P(surface)` without knowing the input reading, so these entries
/// hijack legitimate candidates. Rendaku/voicing pairs, prefix truncations, bound suffix fragments
/// (`cost < 1000`), sole non-kana candidates (e.g. `まあじゃん -> 麻雀`), and verb/adj stems ending
/// in `っ/な/じ/し` (demoted rather than dropped) are preserved.
fn filter_cross_reading_traps(mozc: &mut Lists, sudachi: &mut Lists) {
    let mut surf_best_mozc: FxHashMap<String, (i32, String)> = FxHashMap::default();
    for (reading, list) in mozc.iter() {
        for (surface, cost) in list {
            if *cost >= CROSS_READING_MIN_MAIN_COST {
                match surf_best_mozc.get_mut(surface) {
                    Some(best) if *cost < best.0 => {
                        best.0 = *cost;
                        best.1 = reading.clone();
                    }
                    None => {
                        surf_best_mozc.insert(surface.clone(), (*cost, reading.clone()));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut all_readings: Vec<String> = mozc.keys().cloned().collect();
    all_readings.extend(sudachi.keys().filter(|r| !mozc.contains_key(*r)).cloned());

    for reading in all_readings {
        if reading.chars().count() < 2 {
            continue;
        }
        let has_mozc = mozc.get(&reading).is_some_and(|l| !l.is_empty());
        let mut non_kana: FxHashSet<String> = FxHashSet::default();
        if let Some(list) = mozc.get(&reading) {
            for (s, _) in list {
                if !is_pure_kana(s) {
                    non_kana.insert(s.clone());
                }
            }
        }
        if let Some(list) = sudachi.get(&reading) {
            for (s, _) in list {
                if !is_pure_kana(s) {
                    non_kana.insert(s.clone());
                }
            }
        }

        let is_trap = |surface: &str, cost: i32, is_mozc: bool| -> bool {
            if surface.chars().count() < 2 || !has_cjk_kanji(surface) {
                return false;
            }
            let Some((bc, br)) = surf_best_mozc.get(surface) else {
                return false;
            };
            if br == &reading || is_rendaku_or_voicing(&reading, br) || is_prefix_truncation(&reading, br) {
                return false;
            }
            let gap = cost.saturating_sub(*bc);
            let th = if is_mozc { CROSS_READING_GAP_MOZC } else { CROSS_READING_GAP_SUDACHI };
            if gap < th {
                return false;
            }
            let other_non_kana = non_kana.len().saturating_sub(usize::from(non_kana.contains(surface)));
            if is_mozc {
                other_non_kana > 0
            } else {
                has_mozc || other_non_kana > 0
            }
        };

        if let Some(list) = mozc.get_mut(&reading) {
            let mut kept = Vec::with_capacity(list.len());
            let mut demoted = Vec::new();
            for (surface, cost) in list.drain(..) {
                if is_trap(&surface, cost, true) {
                    if surface.chars().last().is_some_and(|c| matches!(c, 'っ' | 'な' | 'じ' | 'し')) {
                        demoted.push((surface, (cost + 5000).max(CROSS_READING_DEMOTE_COST)));
                    }
                } else {
                    kept.push((surface, cost));
                }
            }
            demoted.sort_by_key(|(_, c)| *c);
            kept.extend(demoted);
            *list = kept;
        }

        if let Some(list) = sudachi.get_mut(&reading) {
            list.retain(|(surface, cost)| !is_trap(surface, *cost, false));
        }
    }
}

/// Per reading, the `top_n` cheapest surfaces (cheapest cost per surface; ties keep the first-seen order). With
/// `names_last`, surfaces whose rows are exclusively proper-noun names are ordered after non-name entries.
fn top_entries(entries: Vec<Row>, top_n: usize, names_last: bool) -> Lists {
    // per surface: cost, and whether some row of it is not a name
    type Entries = (Vec<(String, i32, bool)>, FxHashMap<String, usize>);
    let mut by_reading: FxHashMap<String, Entries> = FxHashMap::default();
    for (reading, surface, cost, name) in entries {
        let (list, index) = by_reading.entry(reading).or_default();
        match index.get(&surface) {
            Some(&i) => {
                if cost < list[i].1 {
                    list[i].1 = cost;
                }
                list[i].2 |= !name;
            }
            None => {
                index.insert(surface.clone(), list.len());
                list.push((surface, cost, !name));
            }
        }
    }
    by_reading
        .into_iter()
        .map(|(reading, (mut list, _))| {
            // stable
            if names_last {
                list.sort_by_key(|&(_, cost, other)| (!other, cost));
            } else {
                list.sort_by_key(|&(_, cost, _)| cost);
            }
            list.truncate(top_n);
            (reading, list.into_iter().map(|(surface, cost, _)| (surface, cost)).collect())
        })
        .collect()
}

fn unescape_unicode(text: &str) -> String {
    if !text.contains("\\u") {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' && i + 5 < chars.len() && chars[i + 1] == 'u' {
            let hex: String = chars[i + 2..i + 6].iter().collect();
            if hex.chars().all(|c| c.is_ascii_hexdigit()) {
                if let Some(c) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    out.push(c);
                    i += 6;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn serialize(mozc: &Lists, sudachi: &Lists, top_n: usize, max_span: usize) -> Vec<u8> {
    let mut readings: Vec<&str> = mozc.keys().map(String::as_str).collect();
    readings.extend(sudachi.keys().map(String::as_str).filter(|r| !mozc.contains_key(*r)));
    readings.sort_unstable();

    let mut surface_ids: FxHashMap<&str, u32> = FxHashMap::default();
    let mut surfaces: Vec<&str> = Vec::new();
    let mut readings_blob = Vec::new();
    let (mut reading_offsets, mut entry_starts, mut sudachi_starts) = (Vec::new(), Vec::new(), Vec::new());
    let mut entries: Vec<(u32, i32)> = Vec::new();
    for &reading in &readings {
        reading_offsets.push(readings_blob.len() as u32);
        readings_blob.extend_from_slice(reading.as_bytes());
        entry_starts.push(entries.len() as u32);
        for (list, is_sudachi) in [(mozc.get(reading), false), (sudachi.get(reading), true)] {
            if is_sudachi {
                sudachi_starts.push(entries.len() as u32);
            }
            for (surface, cost) in list.into_iter().flatten() {
                let id = *surface_ids.entry(surface).or_insert_with(|| {
                    surfaces.push(surface);
                    (surfaces.len() - 1) as u32
                });
                entries.push((id, *cost));
            }
        }
    }
    reading_offsets.push(readings_blob.len() as u32);
    entry_starts.push(entries.len() as u32);
    let mut surfaces_blob = Vec::new();
    let mut surface_offsets = Vec::with_capacity(surfaces.len() + 1);
    for surface in &surfaces {
        surface_offsets.push(surfaces_blob.len() as u32);
        surfaces_blob.extend_from_slice(surface.as_bytes());
    }
    surface_offsets.push(surfaces_blob.len() as u32);

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    for field in [VERSION_CURRENT as usize, top_n, max_span, readings.len(), surfaces.len(), entries.len(),
                  readings_blob.len(), surfaces_blob.len(), 0, 0, 0] {
        out.extend_from_slice(&(field as u32).to_le_bytes());
    }
    out.resize(HEADER_LEN, 0);
    for section in [&reading_offsets, &entry_starts, &sudachi_starts] {
        section.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    }
    for (id, cost) in &entries {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&cost.to_le_bytes());
    }
    surface_offsets.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    out.extend_from_slice(&readings_blob);
    out.resize(out.len().next_multiple_of(4), 0);
    out.extend_from_slice(&surfaces_blob);
    out
}

/// Serializes extra-dictionary `(reading, surface, cost)` rows into the compact `MTSMDICT` binary format
/// (Mozc section only, zero Sudachi rows) so extra dictionaries reuse the exact same zero-copy mmap + PrefixCache
/// lookup engine as the system dictionary. Returns `(bytes, entry_count, reading_count)`.
pub(crate) fn serialize_extra(rows: Vec<(String, String, i32)>, top_n: usize, max_span: usize)
                              -> (Vec<u8>, usize, usize) {
    let mut by_reading: FxHashMap<String, (Vec<(String, i32)>, FxHashMap<String, usize>)> = FxHashMap::default();
    for (reading, surface, cost) in rows {
        let (list, index) = by_reading.entry(reading).or_default();
        match index.get(&surface) {
            Some(&i) => {
                if cost < list[i].1 {
                    list[i].1 = cost;
                }
            }
            None => {
                index.insert(surface.clone(), list.len());
                list.push((surface, cost));
            }
        }
    }
    let mut mozc: Lists = FxHashMap::default();
    mozc.reserve(by_reading.len());
    let mut entry_count = 0usize;
    for (reading, (mut list, _)) in by_reading {
        list.sort_by_key(|&(_, cost)| cost);
        if top_n > 0 && list.len() > top_n {
            list.truncate(top_n);
        }
        entry_count += list.len();
        mozc.insert(reading, list);
    }
    let reading_count = mozc.len();
    let bytes = serialize(&mozc, &Lists::default(), top_n, max_span);
    (bytes, entry_count, reading_count)
}

/// A dictionary file with no readings, for tests elsewhere in the crate.
#[cfg(test)]
pub(crate) fn empty_for_tests() -> Vec<u8> {
    serialize(&Lists::default(), &Lists::default(), 60, 16)
}

/// A dictionary file with these Mozc entries (reading, surfaces with costs, cheapest first), for tests.
#[cfg(test)]
pub(crate) fn for_tests(mozc: &[(&str, &[(&str, i32)])]) -> Vec<u8> {
    let lists = mozc.iter().map(|(r, l)| (r.to_string(), l.iter().map(|(s, c)| (s.to_string(), *c)).collect())).collect();
    serialize(&lists, &Lists::default(), 60, 16)
}

enum Bytes {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(map) => map,
            Bytes::Owned(bytes) => bytes,
        }
    }
}

#[derive(Clone, Copy)]
struct PrefixRange {
    start: u32,
    end: u32,
    exact: u32,
}

#[derive(Clone, Copy)]
struct PrefixSubtree {
    start: u32,
    end: u32,
}

/// One lexicon's immutable first-character index and lazily found two-hiragana subtrees.
pub(crate) struct PrefixCache {
    ranges: [PrefixRange; 128 + 96],
    pairs: Box<[Cell<PrefixSubtree>]>,
}

/// An opened dictionary file. Lookups never parse: they binary-search the sorted readings in place.
///
/// Opening checks only the header and the section sizes, so it reads a few bytes whatever the file's size. Every
/// lookup stays within the file even if the file is damaged (a bad offset gives an empty reading or surface).
pub struct Dictionary {
    bytes: Bytes,
    top_n: usize,
    max_span: usize,
    reading_count: usize,
    entry_count: usize,
    surface_count: usize,
    /// Optional surface-embedding table rows, if the file includes them (`table_rows`).
    table: Option<table_rows::TableRows>,
    reading_offsets: usize,
    entry_starts: usize,
    sudachi_starts: usize,
    entries: usize,
    surface_offsets: usize,
    readings_blob: Range<usize>,
    surfaces_blob: Range<usize>,
}

const SURFACE_CACHE_SIZE: usize = 1024;

#[derive(Clone, Copy)]
struct CachedSurface {
    id: u32,
    start: u32,
    len: u32,
    prefix: u64,
}

/// Own the dictionary and its surface cache together: validated offsets must never be reused
/// with another dictionary's bytes. Returned strings borrow the dictionary, not the cache slots.
pub(crate) struct CachedDictionary {
    dictionary: Dictionary,
    surfaces: Box<[Cell<CachedSurface>]>,
}

impl Deref for CachedDictionary {
    type Target = Dictionary;

    fn deref(&self) -> &Dictionary {
        &self.dictionary
    }
}

impl CachedDictionary {
    pub(crate) fn new(dictionary: Dictionary) -> Self {
        Self {
            dictionary,
            // The u32 surface count guarantees that MAX is never a valid surface ID.
            surfaces: vec![Cell::new(CachedSurface { id: u32::MAX, start: 0, len: 0, prefix: 0 });
                           SURFACE_CACHE_SIZE].into_boxed_slice(),
        }
    }

    pub(crate) fn mozc_cached(&self, i: usize) -> impl Iterator<Item = (&str, i32, u64)> + '_ {
        self.entries_cached(self.u32_at(self.entry_starts, i), self.u32_at(self.sudachi_starts, i))
    }

    pub(crate) fn sudachi_cached(&self, i: usize) -> impl Iterator<Item = (&str, i32, u64)> + '_ {
        self.entries_cached(self.u32_at(self.sudachi_starts, i), self.u32_at(self.entry_starts, i + 1))
    }

    fn entries_cached(&self, start: usize, end: usize) -> impl Iterator<Item = (&str, i32, u64)> + '_ {
        self.records_between(start, end).filter_map(|record| self.entry_cached(record))
    }

    fn entry_cached(&self, record: &[u8]) -> Option<(&str, i32, u64)> {
        let id = u32::from_le_bytes(record[..4].try_into().unwrap());
        // Costs belong to entries, even when several readings or dictionaries share a surface.
        let cost = i32::from_le_bytes(record[4..].try_into().unwrap());
        if id as usize >= self.surface_count {
            return None;
        }
        let slot = &self.surfaces[id as usize & (SURFACE_CACHE_SIZE - 1)];
        let cached = slot.get();
        if cached.id == id {
            let start = self.surfaces_blob.start + cached.start as usize;
            let bytes = &self.bytes[start..start + cached.len as usize];
            // SAFETY: only a successful UTF-8 check below populates a slot, with validated
            // blob-relative offsets. This wrapper owns the same immutable dictionary for life.
            let surface = unsafe { std::str::from_utf8_unchecked(bytes) };
            return Some((surface, cost, cached.prefix));
        }
        let (start, end) = self.offsets_at(self.surface_offsets, id as usize);
        // Preserve Dictionary::slice's empty surface for damaged offsets. Never cache the
        // invalid offsets themselves, even though their fallback empty slice is valid UTF-8.
        let (start, end) = if start <= end && end <= self.surfaces_blob.len() { (start, end) } else { (0, 0) };
        let bytes = &self.bytes[self.surfaces_blob.start + start..self.surfaces_blob.start + end];
        let surface = std::str::from_utf8(bytes).ok()?;
        let mut prefix = [0; 8];
        let length = bytes.len().min(prefix.len());
        prefix[..length].copy_from_slice(&bytes[..length]);
        let prefix = u64::from_be_bytes(prefix);
        slot.set(CachedSurface { id, start: start as u32, len: (end - start) as u32, prefix });
        Some((surface, cost, prefix))
    }
}

impl Dictionary {
    /// Maps the file into memory. The file must not be modified while it is open; replace it with a new file.
    pub fn open(path: &Path) -> Result<Dictionary> {
        let file = File::open(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        // SAFETY: the mapping is read-only; the file is only ever replaced, never written in place.
        let map = unsafe { Mmap::map(&file) }.map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        Self::parse(Bytes::Mapped(map), path)
    }

    /// A dictionary held in memory (e.g. straight from `build`).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Dictionary> {
        Self::parse(Bytes::Owned(bytes), Path::new("<memory>"))
    }

    fn parse(bytes: Bytes, path: &Path) -> Result<Dictionary> {
        let bad = |message: &str| Error::format(path, message);
        if bytes.len() < HEADER_LEN || &bytes[..8] != MAGIC {
            return Err(bad("not a mitsume dictionary"));
        }
        let field = |i: usize| u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
        if field(0) != VERSION as usize && field(0) != VERSION_CURRENT as usize {
            return Err(bad(&format!("dictionary version {}, expected {VERSION} or {VERSION_CURRENT}", field(0))));
        }
        let (top_n, max_span, readings, surfaces, entries) = (field(1), field(2), field(3), field(4), field(5));
        let (readings_len, surfaces_len) = (field(6), field(7));
        let mut at = HEADER_LEN;
        let mut section = |len: usize| {
            let start = at;
            at += len;
            start
        };
        let reading_offsets = section(4 * (readings + 1));
        let entry_starts = section(4 * (readings + 1));
        let sudachi_starts = section(4 * readings);
        let entries_at = section(8 * entries);
        let surface_offsets = section(4 * (surfaces + 1));
        let readings_blob = section(readings_len.next_multiple_of(4));
        let surfaces_blob = section(surfaces_len);
        // Optional surface table: each surface's row and a hash index of the surfaces, after the padded blob
        let slots = field(8);
        if slots > 0 && !slots.is_power_of_two() {
            return Err(bad("the surface table's index is not a power of two"));
        }
        let table = (slots > 0).then(|| {
            section(surfaces_len.next_multiple_of(4) - surfaces_len);
            table_rows::TableRows { rows: section(4 * surfaces), slots: section(4 * slots), mask: slots - 1, count: field(9) }
        });
        if at != bytes.len() {
            return Err(bad("the file is truncated or has trailing bytes"));
        }
        Ok(Dictionary {
            bytes,
            top_n,
            max_span,
            reading_count: readings,
            entry_count: entries,
            surface_count: surfaces,
            table,
            reading_offsets,
            entry_starts,
            sudachi_starts,
            entries: entries_at,
            surface_offsets,
            readings_blob: readings_blob..readings_blob + readings_len,
            surfaces_blob: surfaces_blob..surfaces_blob + surfaces_len,
        })
    }

    fn u32_at(&self, section: usize, index: usize) -> usize {
        let at = section + 4 * index;
        u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) as usize
    }

    fn offsets_at(&self, section: usize, index: usize) -> (usize, usize) {
        let at = section + 4 * index;
        let pair: &[u8; 8] = self.bytes[at..at + 8].try_into().unwrap();
        (u32::from_le_bytes(pair[..4].try_into().unwrap()) as usize,
         u32::from_le_bytes(pair[4..].try_into().unwrap()) as usize)
    }

    /// How many surfaces per reading and dictionary were kept.
    pub fn top_n(&self) -> usize {
        self.top_n
    }

    /// The longest reading, in characters.
    pub fn max_span(&self) -> usize {
        self.max_span
    }

    /// Returns a copy of the dictionary bytes without any appended surface-table rows section.
    pub fn without_table_rows(&self) -> Vec<u8> {
        let end = self.surfaces_blob.end;
        let mut out = self.bytes[..end].to_vec();
        // Zero out surface table fields (fields 8 and 9 in the header)
        out[8 + 4 * 8..8 + 4 * 10].fill(0);
        out
    }

    /// The number of readings.
    pub fn len(&self) -> usize {
        self.reading_count
    }

    /// The total number of (reading, surface) entries.
    pub fn entry_count(&self) -> usize {
        self.entry_count
    }

    /// The number of unique surfaces.
    pub fn surface_count(&self) -> usize {
        self.surface_count
    }

    pub fn is_empty(&self) -> bool {
        self.reading_count == 0
    }

    /// Every reading, as a range for `narrow`.
    pub fn all(&self) -> Range<usize> {
        0..self.reading_count
    }

    /// Bytes `start..end` of `blob`, or nothing if the offsets are bad.
    fn slice(&self, blob: &Range<usize>, start: usize, end: usize) -> &[u8] {
        // The parser has already checked the blob's absolute bounds. Relative bounds also ensure
        // that adding blob.start cannot overflow, including when the file's offsets are damaged.
        if start <= end && end <= blob.len() {
            &self.bytes[blob.start + start..blob.start + end]
        } else {
            &[]
        }
    }

    fn reading(&self, i: usize) -> &[u8] {
        let (start, end) = self.offsets_at(self.reading_offsets, i);
        self.slice(&self.readings_blob, start, end)
    }

    /// Reading `i` as text.
    pub fn reading_text(&self, i: usize) -> String {
        String::from_utf8_lossy(self.reading(i)).into_owned()
    }

    /// The readings in `range` that start with `prefix`, where every reading in `range` already starts with all of
    /// `prefix` but its last characters (e.g. the previous result of `narrow`, or `all()`). Narrowing one span
    /// character by character this way walks the sorted readings like a trie.
    pub fn narrow(&self, range: Range<usize>, prefix: &[u8]) -> Range<usize> {
        let first = partition(range.clone(), |i| self.reading(i) < prefix);
        let end = partition(first..range.end, |i| {
            let reading = self.reading(i);
            &reading[..reading.len().min(prefix.len())] <= prefix
        });
        first..end
    }

    /// The index of `reading` if it is in `range` (a result of `narrow` with `reading` as the prefix).
    pub fn find(&self, range: &Range<usize>, reading: &[u8]) -> Option<usize> {
        (!range.is_empty() && self.reading(range.start) == reading).then_some(range.start)
    }

    /// The index of `reading`.
    pub fn lookup(&self, reading: &str) -> Option<usize> {
        self.find(&self.narrow(self.all(), reading.as_bytes()), reading.as_bytes())
    }

    /// Precompute ASCII and hiragana ranges without scanning the dictionary. Independent searches
    /// also preserve narrow's handling of gaps and malformed bytes between UTF-8 character prefixes.
    pub(crate) fn prefix_cache(&self) -> PrefixCache {
        PrefixCache {
            ranges: std::array::from_fn(|slot| {
                let mut prefix = [0u8; 3];
                let length = if slot < 128 {
                    prefix[0] = slot as u8;
                    1
                } else {
                    let kana = slot - 128;
                    prefix = [0xe3, 0x81 + (kana / 64) as u8, 0x80 + (kana % 64) as u8];
                    3
                };
                let prefix = &prefix[..length];
                let range = self.narrow(self.all(), prefix);
                PrefixRange {
                    start: range.start as u32,
                    end: range.end as u32,
                    exact: self.find(&range, prefix).map_or(u32::MAX, |index| index as u32),
                }
            }),
            // A nonempty subtree starts below reading_count, which is at most u32::MAX.
            // Empty subtrees are stored as 0..0, leaving MAX as the uninitialized sentinel.
            pairs: vec![Cell::new(PrefixSubtree { start: u32::MAX, end: 0 }); 96 * 96].into_boxed_slice(),
        }
    }

    /// Finds every nonempty prefix ending at one of `offsets[1..]` in one shared binary search.
    /// `offsets` are byte boundaries in `text`, starting at the beginning of the reading span;
    /// `matches[i]` receives its reading index, or `u32::MAX` for a miss. The header's u32 reading
    /// count ensures that every valid index is smaller than this sentinel.
    pub(crate) fn prefix_matches(&self, text: &str, offsets: &[usize], matches: &mut [u32]) {
        assert_eq!(offsets.len(), matches.len() + 1);
        matches.fill(u32::MAX);
        let start = offsets[0];
        let query = &text.as_bytes()[start..offsets[offsets.len() - 1]];
        self.prefix_matches_in(self.all(), query, start, &offsets[1..], matches, (0, 0));
    }

    /// Reuse the first character's range and exact match, then search only the longer prefixes.
    pub(crate) fn prefix_matches_cached(&self, text: &str, offsets: &[usize], matches: &mut [u32],
                                       cache: &PrefixCache) {
        assert_eq!(offsets.len(), matches.len() + 1);
        if matches.is_empty() {
            return;
        }
        let start = offsets[0];
        let prefix = &text.as_bytes()[start..offsets[1]];
        let slot = match prefix {
            [byte] if byte.is_ascii() => usize::from(*byte),
            [0xe3, 0x81, last @ 0x80..=0xbf] => 128 + usize::from(*last - 0x80),
            [0xe3, 0x82, last @ 0x80..=0x9f] => 128 + 64 + usize::from(*last - 0x80),
            _ => return self.prefix_matches(text, offsets, matches),
        };
        matches.fill(u32::MAX);
        let cached = cache.ranges[slot];
        matches[0] = cached.exact;
        // The one-character entry has already been handled. Skipping it also helps tiny ranges.
        let first = cached.start as usize + usize::from(cached.exact != u32::MAX);
        let mut range = first..cached.end as usize;
        if matches.len() > 1 && !range.is_empty() {
            let query = &text.as_bytes()[start..offsets[offsets.len() - 1]];
            if slot >= 128 {
                let second = match query.get(3..6) {
                    Some([0xe3, 0x81, last @ 0x80..=0xbf]) => Some(usize::from(*last - 0x80)),
                    Some([0xe3, 0x82, last @ 0x80..=0x9f]) => Some(64 + usize::from(*last - 0x80)),
                    _ => None,
                };
                if let Some(second) = second {
                    range = self.prefix_subtree(range, &query[..6], &cache.pairs[(slot - 128) * 96 + second]);
                }
            }
            self.prefix_matches_in(range, query, start, &offsets[2..], &mut matches[1..],
                                   (prefix.len(), prefix.len()));
        }
    }

    /// Cache the binary-search subtree containing every reading beginning with two hiragana.
    /// Stopping at the first matching midpoint avoids computing both exact prefix boundaries.
    /// Other readings can remain in this range, so only the first character's LCP is guaranteed.
    fn prefix_subtree(&self, mut range: Range<usize>, prefix: &[u8], cache: &Cell<PrefixSubtree>) -> Range<usize> {
        let cached = cache.get();
        if cached.start != u32::MAX {
            return cached.start as usize..cached.end as usize;
        }
        while !range.is_empty() {
            let middle = range.start + (range.end - range.start) / 2;
            let reading = self.reading(middle);
            match reading[..reading.len().min(prefix.len())].cmp(prefix) {
                std::cmp::Ordering::Less => range.start = middle + 1,
                std::cmp::Ordering::Greater => range.end = middle,
                std::cmp::Ordering::Equal => break,
            }
        }
        if range.is_empty() {
            range = 0..0;
        }
        cache.set(PrefixSubtree { start: range.start as u32, end: range.end as u32 });
        range
    }

    fn prefix_matches_in(&self, mut range: Range<usize>, query: &[u8], start: usize,
                         mut ends: &[usize], mut matches: &mut [u32], mut bounds: (usize, usize)) {
        while !range.is_empty() && !ends.is_empty() {
            let middle = range.start + (range.end - range.start) / 2;
            let reading = self.reading(middle);
            // Readings between the two bounds share at least their shorter common prefix.
            // A damaged reading offset can return a shorter slice, so clamp before slicing it.
            let skip = bounds.0.min(bounds.1).min(reading.len());
            let common = skip + reading[skip..].iter().zip(&query[skip..]).position(|(a, b)| a != b)
                .unwrap_or(reading.len().min(query.len()) - skip);
            let (left, right) = if common == reading.len() {
                // This dictionary reading is a prefix of the query: shorter requested prefixes
                // are to its left and longer ones to its right. Empty dictionary keys never match.
                let left = ends.partition_point(|&end| end < start + common);
                let exact = common > 0 && ends.get(left) == Some(&(start + common));
                if exact {
                    // The builder emits unique readings. Also retain lookup's first-entry behavior
                    // for a file containing duplicate sorted readings.
                    let first = if middle == range.start || self.reading(middle - 1) != reading {
                        middle
                    } else {
                        partition(range.start..middle, |i| self.reading(i) < reading)
                    };
                    matches[left] = first as u32;
                }
                (left, left + usize::from(exact))
            } else if common == query.len() || reading[common] > query[common] {
                // Every requested prefix is smaller than this reading.
                range.end = middle;
                bounds.1 = common;
                continue;
            } else {
                // Prefixes ending before the differing byte are smaller; the others are larger.
                let left = ends.partition_point(|&end| end <= start + common);
                (left, left)
            };
            if right == ends.len() {
                range.end = middle;
                bounds.1 = common;
                ends = &ends[..left];
                matches = &mut matches[..left];
            } else {
                if left > 0 {
                    self.prefix_matches_in(range.start..middle, query, start, &ends[..left], &mut matches[..left],
                                           (bounds.0, common));
                }
                range.start = middle + 1;
                bounds.0 = common;
                ends = &ends[right..];
                matches = &mut matches[right..];
            }
        }
    }

    /// The Mozc surfaces of reading `i`, cheapest first.
    pub fn mozc(&self, i: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        self.entries_between(self.u32_at(self.entry_starts, i), self.u32_at(self.sudachi_starts, i))
    }

    /// The Sudachi surfaces of reading `i` (those Mozc lacks), cheapest first.
    pub fn sudachi(&self, i: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        self.entries_between(self.u32_at(self.sudachi_starts, i), self.u32_at(self.entry_starts, i + 1))
    }

    fn entries_between(&self, start: usize, end: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        self.records_between(start, end).filter_map(|record| self.entry(record))
    }

    fn records_between(&self, start: usize, end: usize) -> std::slice::ChunksExact<'_, u8> {
        let start = start.min(self.entry_count);
        // Reversed ranges in damaged files are empty, just like an integer Range iterator.
        let end = end.min(self.entry_count).max(start);
        let records = &self.bytes[self.entries + start * 8..self.entries + end * 8];
        records.chunks_exact(8)
    }

    fn entry(&self, record: &[u8]) -> Option<(&str, i32)> {
        let id = u32::from_le_bytes(record[..4].try_into().unwrap()) as usize;
        let cost = i32::from_le_bytes(record[4..].try_into().unwrap());
        if id >= self.surface_count {
            return None;
        }
        let (start, end) = self.offsets_at(self.surface_offsets, id);
        let bytes = self.slice(&self.surfaces_blob, start, end);
        Some((std::str::from_utf8(bytes).ok()?, cost))
    }
}

/// The first index in `range` where `before` is false (`before` is true, then false, along the range).
fn partition(range: Range<usize>, before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (range.start, range.end);
    while low < high {
        let middle = low + (high - low) / 2;
        if before(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lists(items: &[(&str, &[(&str, i32)])]) -> Lists {
        items.iter().map(|(r, l)| (r.to_string(), l.iter().map(|(s, c)| (s.to_string(), *c)).collect())).collect()
    }

    fn sample() -> Dictionary {
        let mozc = lists(&[("かん", &[("缶", 10), ("間", 20)]), ("かんじ", &[("漢字", 5), ("感じ", 6)]), ("き", &[("木", 1)])]);
        let sudachi = lists(&[("かんじ", &[("幹事", 7)]), ("かんじょう", &[("感情", 3)])]);
        Dictionary::from_bytes(serialize(&mozc, &sudachi, 10, 16)).unwrap()
    }

    #[test]
    fn lookups() {
        let d = sample();
        assert_eq!(d.len(), 4);
        let i = d.lookup("かんじ").unwrap();
        assert_eq!(d.mozc(i).collect::<Vec<_>>(), [("漢字", 5), ("感じ", 6)]);
        assert_eq!(d.sudachi(i).collect::<Vec<_>>(), [("幹事", 7)]);
        let j = d.lookup("かんじょう").unwrap();
        assert_eq!(d.mozc(j).count(), 0);
        assert_eq!(d.sudachi(j).collect::<Vec<_>>(), [("感情", 3)]);
        assert!(d.lookup("か").is_none());
        assert!(d.lookup("かんじょ").is_none());
    }

    #[test]
    fn narrowing_walks_like_a_trie() {
        let d = sample();
        let mut range = d.all();
        let mut found = vec![];
        let reading = "かんじょう";
        for end in reading.char_indices().map(|(i, c)| i + c.len_utf8()) {
            range = d.narrow(range, &reading.as_bytes()[..end]);
            found.push((range.len(), d.find(&range, &reading.as_bytes()[..end]).is_some()));
        }
        // か: 3 readings start with it; かん: 3 (exact); かんじ: 2 (exact); かんじょ: 1; かんじょう: 1 (exact)
        assert_eq!(found, [(3, false), (3, true), (2, true), (1, false), (1, true)]);
    }

    #[test]
    fn damaged_files_fail_to_open_or_miss() {
        let bytes = serialize(&lists(&[("き", &[("木", 1)])]), &Lists::default(), 10, 16);
        assert!(Dictionary::from_bytes(bytes[..bytes.len() - 1].to_vec()).is_err());
        let mut wrong = bytes.clone();
        wrong[0] = b'X';
        assert!(Dictionary::from_bytes(wrong).is_err());
        // Offsets and ids pointing outside the file: the lookups come back empty instead of reading out of bounds.
        let mut bad = bytes;
        bad[HEADER_LEN + 4] = 0xFF; // the end offset of the only reading
        let entries = HEADER_LEN + 4 * (2 + 2 + 1);
        bad[entries] = 0xFF; // the surface id of the only entry
        let d = Dictionary::from_bytes(bad).unwrap();
        assert!(d.lookup("き").is_none());
        assert_eq!(d.mozc(0).count(), 0);
    }

    #[test]
    fn names_last_orders_the_top_n() {
        let row = |s: &str, cost: i32, name: bool| ("こう".to_string(), s.to_string(), cost, name);
        // 浩 is only a name; 江 is a name in one row and a word in another; 皇 is a word
        let rows = vec![row("浩", 100, true), row("江", 150, true), row("皇", 300, false), row("江", 400, false),
                        row("鉱", 200, false), row("孝", 50, true)];
        let by_cost: Vec<_> = top_entries(rows.clone(), 10, false)["こう"].iter().map(|(s, c)| (s.clone(), *c)).collect();
        assert_eq!(by_cost, [("孝".into(), 50), ("浩".into(), 100), ("江".into(), 150), ("鉱".into(), 200), ("皇".into(), 300)]);
        let names_last: Vec<_> = top_entries(rows.clone(), 10, true)["こう"].iter().map(|(s, _)| s.clone()).collect();
        assert_eq!(names_last, ["江", "鉱", "皇", "孝", "浩"]);
        let top3: Vec<_> = top_entries(rows, 3, true)["こう"].iter().map(|(s, _)| s.clone()).collect();
        assert_eq!(top3, ["江", "鉱", "皇"]);
    }

    #[test]
    fn without_table_rows_strips_table_section() {
        let base = Dictionary::from_bytes(for_tests(&[("き", &[("木", 100)])])).unwrap();
        let (with_rows, _, _) = base.with_table_rows(["木"]).unwrap();
        let loaded = Dictionary::from_bytes(with_rows).unwrap();
        assert_eq!(loaded.table_row_count(), Some(1));
        let stripped = Dictionary::from_bytes(loaded.without_table_rows()).unwrap();
        assert_eq!(stripped.table_row_count(), None);
        assert_eq!(stripped.mozc(0).collect::<Vec<_>>(), vec![("木", 100)]);
    }

    #[test]
    fn filters_sudachi_zero_cost_single_kanji_traps() {
        let mozc = lists(&[
            ("むすめ", &[("娘", 3881)]),
            ("かみのけ", &[("髪の毛", 4584)]),
            ("あい", &[("合い", 1000)]),
            ("しおきじん", &[("仕置人", 5000)]),
        ]);
        // Dropped: cost == 0, reading >= 3 chars, Mozc already has reading, surface is 1 kanji
        assert!(is_sudachi_single_kanji_zero_cost_trap("むすめ", "女", 0, &mozc));
        assert!(is_sudachi_single_kanji_zero_cost_trap("かみのけ", "髪", 0, &mozc));
        // Kept: non-zero calibrated cost, multi-char surface, short reading (<3), or reading absent from Mozc
        assert!(!is_sudachi_single_kanji_zero_cost_trap("むすめ", "女", 5000, &mozc));
        assert!(!is_sudachi_single_kanji_zero_cost_trap("むすめ", "むす美", 0, &mozc));
        assert!(!is_sudachi_single_kanji_zero_cost_trap("しおきじん", "仕置人", 0, &mozc));
        assert!(!is_sudachi_single_kanji_zero_cost_trap("あい", "哀", 0, &mozc));
        assert!(!is_sudachi_single_kanji_zero_cost_trap("あける", "暁", 0, &mozc));
    }

    #[test]
    fn filters_cross_reading_traps_safely() {
        let mut mozc = lists(&[
            ("あまさ", &[("甘さ", 2393)]),
            ("うまさ", &[("うまさ", 3887), ("美味さ", 4216), ("甘さ", 5064)]),
            ("ちがい", &[("違い", 1107)]),
            ("たがい", &[("違い", 3043), ("互い", 4949)]),
            ("けしき", &[("気色", 6978)]),
            ("きしょ", &[("きしょ", 2456)]),
            ("つけ", &[("付け", 1688)]),
            ("づけ", &[("付け", 58)]),
            ("ものがたり", &[("物語", 3451)]),
            ("ものがた", &[("物語", 13343), ("物がた", 9000)]),
            ("まーじゃん", &[("麻雀", 4757)]),
            ("まあじゃん", &[("麻雀", 15264)]),
            ("はいっ", &[("入っ", 1800)]),
            ("いっ", &[("行っ", 2000), ("入っ", 5315)]),
        ]);
        let mut sudachi = lists(&[
            ("きしょ", &[("気色", 11310)]),
            ("たがい", &[("他害", 7403)]),
        ]);
        filter_cross_reading_traps(&mut mozc, &mut sudachi);

        // True cross-reading traps removed
        assert!(!mozc["うまさ"].iter().any(|(s, _)| s == "甘さ"));
        assert!(mozc["うまさ"].iter().any(|(s, _)| s == "美味さ"));
        assert!(!mozc["たがい"].iter().any(|(s, _)| s == "違い"));
        assert!(mozc["たがい"].iter().any(|(s, _)| s == "互い"));
        assert!(!sudachi["きしょ"].iter().any(|(s, _)| s == "気色"));
        assert!(sudachi["たがい"].iter().any(|(s, _)| s == "他害"));

        // Safe guards preserved: rendaku/suffix (<1000), prefix truncation, sole gikun, verb stem demoted
        assert!(mozc["つけ"].iter().any(|(s, _)| s == "付け"));
        assert!(mozc["ものがた"].iter().any(|(s, _)| s == "物語"));
        assert!(mozc["まあじゃん"].iter().any(|(s, _)| s == "麻雀"));
        assert!(mozc["いっ"].iter().any(|(s, c)| s == "入っ" && *c >= CROSS_READING_DEMOTE_COST));
    }
}
