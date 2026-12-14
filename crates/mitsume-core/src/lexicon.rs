//! Dictionary lattice: builds the candidate edge lattice for a kana reading.
//!
//! An edge covers the reading span [start, end) and carries one surface string. Edges come from the Mozc OSS
//! dictionary, SudachiDict entries that Mozc lacks (both through `Dictionary`, with personal names ordered after
//! non-names), rendaku compound lookups at non-initial positions, and rule-generated fallbacks (kana passthrough,
//! numbers including native Japanese numerals with counters and sokuon hundred, dates, Latin letter names, symbol
//! words). At most `max_edges_per_position` (128) edges start (and end) at any position, keeping edges in the learned
//! cap priority order (`cap`).

use std::borrow::Cow;
use std::cell::RefCell;
use std::path::Path;

use rustc_hash::FxHashMap;
use unicode_normalization::UnicodeNormalization;

use crate::dictionary::{self, Dictionary};
use crate::error::Result;
use crate::extra_dict::{ExtraDict, EXTRA_LATTICE_PER_READING, MAX_EXTRA_READING_CHARS};

mod cap;
mod rules;

pub const NO_RANK: u16 = 255;
pub const KIND_DICT: u8 = 1;
pub const KIND_SUDACHI: u8 = 2;
pub const KIND_NUM: u8 = 4;
pub const KIND_LATIN: u8 = 8;
pub const KIND_PASS: u8 = 16;

/// The longest reading the dictionary is searched for, in characters.
pub const MAX_SPAN: usize = 16;
const MAX_NUMBER_SPAN: usize = 24;
/// Cache integer surfaces by value so alternate readings share their allocations. The bound keeps memory
/// independent of the IME's lifetime; non-numbers and decimal readings never enter the cache.
const NUMBER_CACHE_SIZE: usize = 1 << 14;
const KANJI_DIGITS: [char; 10] = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edge {
    pub start: u16,
    pub end: u16,
    pub surface: String,
    pub kinds: u8,
    pub mozc_rank: u16,
    pub mozc_cost: i32,
    pub sudachi_rank: u16,
    pub sudachi_cost: i32,
}

/// Dictionary and table surfaces stay borrowed until both caps have selected the output.
struct Candidate<'a> {
    start: u16,
    end: u16,
    surface: Cow<'a, str>,
    prefix: u64,
    kinds: u8,
    mozc_rank: u8,
    mozc_cost: i32,
    sudachi_rank: u8,
    sudachi_cost: i32,
    from_extra: bool,
}

impl<'a> Candidate<'a> {
    fn new(start: usize, end: usize, surface: Cow<'a, str>, kind: u8, rank: u16, cost: i32) -> Self {
        // Most comparisons finish within the first few UTF-8 bytes. Keep that prefix beside the
        // metadata so sorting need not visit the surface allocation unless the prefixes tie.
        let mut prefix = [0u8; 8];
        let n = surface.len().min(prefix.len());
        prefix[..n].copy_from_slice(&surface.as_bytes()[..n]);
        Self::new_prefixed(start, end, surface, u64::from_be_bytes(prefix), kind, rank, cost)
    }

    fn new_prefixed(start: usize, end: usize, surface: Cow<'a, str>, prefix: u64,
                    kind: u8, rank: u16, cost: i32) -> Self {
        let mut edge = Self {
            start: start as u16, end: end as u16, surface, prefix, kinds: kind,
            mozc_rank: NO_RANK as u8, mozc_cost: -1, sudachi_rank: NO_RANK as u8, sudachi_cost: -1,
            from_extra: false,
        };
        if rank < NO_RANK {
            if kind == KIND_DICT {
                edge.mozc_rank = rank as u8;
                edge.mozc_cost = cost;
            } else if kind == KIND_SUDACHI {
                edge.sudachi_rank = rank as u8;
                edge.sudachi_cost = cost;
            }
        }
        edge
    }

    fn new_extra(start: usize, end: usize, surface: Cow<'a, str>, prefix: u64, rank: u16, cost: i32) -> Self {
        let mut edge = Self::new_prefixed(start, end, surface, prefix, KIND_DICT, rank, cost);
        edge.from_extra = true;
        edge
    }

    fn protected(&self) -> bool {
        self.kinds & (KIND_PASS | KIND_NUM | KIND_LATIN) != 0
    }

    /// The cap keeps lower values first in the learned order (`cap`); ties keep the lattice order.
    /// Extra-dictionary edges always sort strictly AFTER system dictionary and rule edges so a large
    /// extra dictionary (e.g. mozcdic-ut 2.2M entries) can never evict core system vocabulary at the
    /// 128-edge lattice cap; longer extra proper nouns (`len >= 3`) take priority over short 1–2 char extras.
    fn priority(&self) -> u16 {
        let reading_len = usize::from(self.end.wrapping_sub(self.start));
        if self.from_extra {
            return if reading_len >= 3 {
                (cap::CELLS + 1) as u16
            } else {
                (cap::CELLS + 2) as u16
            };
        }
        cap_priority(u16::from(self.mozc_rank), u16::from(self.sudachi_rank),
                     reading_len, self.surface.chars().count())
    }

    fn merge(&mut self, other: &Self) {
        // System dictionary entries always take strict precedence over extra-dictionary duplicates,
        // preserving exact system Mozc/Sudachi ranks and costs untouched.
        if !self.from_extra && other.from_extra {
            return;
        }
        if self.from_extra && !other.from_extra {
            self.kinds = other.kinds;
            self.mozc_rank = other.mozc_rank;
            self.mozc_cost = other.mozc_cost;
            self.sudachi_rank = other.sudachi_rank;
            self.sudachi_cost = other.sudachi_cost;
            self.from_extra = false;
            return;
        }
        self.kinds |= other.kinds;
        if other.mozc_rank < self.mozc_rank {
            self.mozc_rank = other.mozc_rank;
            self.mozc_cost = other.mozc_cost;
        }
        if other.sudachi_rank < self.sudachi_rank {
            self.sudachi_rank = other.sudachi_rank;
            self.sudachi_cost = other.sudachi_cost;
        }
    }

    fn into_edge(self) -> Edge {
        Edge {
            start: self.start, end: self.end, surface: self.surface.into_owned(), kinds: self.kinds,
            mozc_rank: u16::from(self.mozc_rank), mozc_cost: self.mozc_cost,
            sudachi_rank: u16::from(self.sudachi_rank), sudachi_cost: self.sudachi_cost,
        }
    }
}

fn merge_candidates(edges: &mut Vec<Candidate<'_>>) {
    // Stable order preserves the first cost when equal ranks merge (including wrapped u16 positions).
    edges.sort_by(|a, b| (a.start, a.end, a.prefix, &a.surface).cmp(&(b.start, b.end, b.prefix, &b.surface)));
    edges.dedup_by(|later, first| {
        if (first.start, first.end, &first.surface) != (later.start, later.end, &later.surface) {
            return false;
        }
        first.merge(later);
        true
    });
}

/// The tail contains one span. Sort and merge only its surfaces, leaving earlier spans in place.
fn merge_span(edges: &mut Vec<Candidate<'_>>, start: usize) {
    edges[start..].sort_by(|a, b| a.prefix.cmp(&b.prefix).then_with(|| a.surface.cmp(&b.surface)));
    let mut kept = start;
    for i in start..edges.len() {
        if kept > start && edges[kept - 1].prefix == edges[i].prefix && edges[kept - 1].surface == edges[i].surface {
            let (before, after) = edges.split_at_mut(i);
            before[kept - 1].merge(&after[0]);
        } else {
            if kept != i {
                edges.swap(kept, i);
            }
            kept += 1;
        }
    }
    edges.truncate(kept);
}

/// The place of an edge's cell (Mozc / Sudachi, rank, reading length, surface length in characters)
/// in the learned cap order; edges without a dictionary rank come last.
fn cap_priority(mozc_rank: u16, sudachi_rank: u16, reading: usize, surface: usize) -> u16 {
    let (source, rank) = if mozc_rank < NO_RANK {
        (0, mozc_rank)
    } else if sudachi_rank < NO_RANK {
        (1, sudachi_rank)
    } else {
        return cap::CELLS as u16;
    };
    let (reading, surface) = (reading.clamp(1, 6), surface.clamp(1, 4));
    cap::PRIORITY[((source * 20 + usize::from(rank).min(19)) * 6 + reading - 1) * 4 + surface - 1]
}

/// Marks excess edges in one sorted start group. Rank ties keep the first edges in lattice order.
fn cap_start(edges: &mut [Candidate<'_>], limit: usize) {
    if edges.len() <= limit {
        return;
    }
    let mut ranks = [0usize; cap::CELLS + 3];
    let mut protected = 0;
    for edge in edges.iter() {
        if edge.protected() {
            protected += 1;
        } else {
            ranks[edge.priority() as usize] += 1;
        }
    }
    let mut remaining = limit.saturating_sub(protected);
    let mut cutoff = 0;
    while cutoff < ranks.len() - 1 && remaining >= ranks[cutoff] {
        remaining -= ranks[cutoff];
        cutoff += 1;
    }
    for edge in edges {
        if !edge.protected() {
            let rank = edge.priority() as usize;
            if rank > cutoff || (rank == cutoff && remaining == 0) {
                edge.kinds = 0;
            } else if rank == cutoff {
                remaining -= 1;
            }
        }
    }
}

fn cap_ends(edges: &mut Vec<Candidate<'_>>, limit: usize, positions: usize) {
    let mut counts = vec![0usize; positions];
    for edge in edges.iter() {
        counts[edge.end as usize] += 1;
    }
    if counts.iter().all(|&count| count <= limit) {
        return;
    }
    // Groups are independent, so discard in global worst-first order. Packed rank/index keys
    // avoid loading candidate metadata on every comparison; larger indices lose rank ties.
    if edges.len() <= u32::MAX as usize {
        let mut droppable: Vec<u64> = edges.iter().enumerate()
            .filter_map(|(i, edge)| (counts[edge.end as usize] > limit && !edge.protected())
                .then_some(((edge.priority() as u64) << 32) | i as u64))
            .collect();
        droppable.sort_unstable();
        for key in droppable.into_iter().rev() {
            let i = key as u32 as usize;
            let count = &mut counts[edges[i].end as usize];
            if *count > limit {
                edges[i].kinds = 0;
                *count -= 1;
            }
        }
    } else {
        let mut droppable: Vec<usize> = edges.iter().enumerate()
            .filter_map(|(i, edge)| (counts[edge.end as usize] > limit && !edge.protected()).then_some(i))
            .collect();
        droppable.sort_unstable_by_key(|&i| (edges[i].priority(), i));
        for i in droppable.into_iter().rev() {
            let count = &mut counts[edges[i].end as usize];
            if *count > limit {
                edges[i].kinds = 0;
                *count -= 1;
            }
        }
    }
    edges.retain(|edge| edge.kinds != 0);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumKind {
    Digit,
    Small,
    Big,
}

fn decimal_digits(mut value: u64, buffer: &mut [u8; 20]) -> &str {
    let mut start = buffer.len();
    loop {
        start -= 1;
        buffer[start] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 { break; }
    }
    std::str::from_utf8(&buffer[start..]).unwrap()
}

/// One allocation holds all spellings of an integer. Byte offsets avoid scanning delimiters on cache hits.
/// The supported integer range needs at most 178 bytes across all four spellings.
struct NumberSurfaces {
    text: Box<str>,
    ends: [u8; 4],
    count: u8,
}

impl NumberSurfaces {
    fn new(value: u64) -> Self {
        let mut digit_buffer = [0u8; 20];
        let digits = decimal_digits(value, &mut digit_buffer);
        let mut kanji = ['\0'; 31];
        let kanji_len = kanji_chars(value, &mut kanji);
        let comma_len = if value >= 1000 { digits.len() + (digits.len() - 1) / 3 } else { 0 };
        let mut text = String::with_capacity(digits.len() * 4 + kanji_len * 3 + comma_len);
        for byte in digits.bytes() {
            text.push(char::from_u32(0xFF10 + u32::from(byte - b'0')).unwrap());
        }
        let first = u8::try_from(text.len()).expect("integer surface offsets fit in u8");
        text.extend(&kanji[..kanji_len]);
        let second = u8::try_from(text.len()).expect("integer surface offsets fit in u8");
        // Keep the ASCII spelling third so decimal prefixes can borrow it directly.
        text.push_str(digits);
        let third = u8::try_from(text.len()).expect("integer surface offsets fit in u8");
        if value >= 1000 {
            let first = (digits.len() - 1) % 3 + 1;
            text.push_str(&digits[..first]);
            for i in (first..digits.len()).step_by(3) {
                text.push(',');
                text.push_str(&digits[i..i + 3]);
            }
        }
        let fourth = u8::try_from(text.len()).expect("integer surface offsets fit in u8");
        Self { text: text.into_boxed_str(), ends: [first, second, third, fourth], count: if value >= 1000 { 4 } else { 3 } }
    }

    fn iter(&self) -> impl Iterator<Item = &str> {
        let mut start = 0;
        self.ends[..usize::from(self.count)].iter().map(move |&end| {
            let surface = &self.text[start..usize::from(end)];
            start = usize::from(end);
            surface
        })
    }
    fn ascii(&self) -> &str {
        &self.text[usize::from(self.ends[1])..usize::from(self.ends[2])]
    }
}

pub struct Lexicon {
    dictionary: dictionary::CachedDictionary,
    prefix_cache: dictionary::PrefixCache,
    max_span: usize,
    max_edges_per_position: usize,
    number_cache: RefCell<FxHashMap<u64, NumberSurfaces>>,
    number_cache_size: usize,
    extras: Vec<ExtraDict>,
}

/// Unvoices a voiced hiragana character (`だくてん`) for rendaku compound lookup (e.g. が -> か).
/// Excludes handakuten (`ぱぴぷぺぽ`) because katakana loanwords (`パラダ`, `パーティー`) are not rendaku.
fn unvoice(c: char) -> Option<char> {
    match c {
        'が' => Some('か'), 'ぎ' => Some('き'), 'ぐ' => Some('く'), 'げ' => Some('け'), 'ご' => Some('こ'),
        'ざ' => Some('さ'), 'じ' => Some('し'), 'ず' => Some('す'), 'ぜ' => Some('せ'), 'ぞ' => Some('そ'),
        'だ' => Some('た'), 'ぢ' => Some('ち'), 'づ' => Some('つ'), 'で' => Some('て'), 'ど' => Some('と'),
        'ば' => Some('は'), 'び' => Some('ひ'), 'ぶ' => Some('ふ'), 'べ' => Some('へ'), 'ぼ' => Some('ほ'),
        _ => None,
    }
}

fn contains_kanji(s: &str) -> bool {
    s.chars().any(|c| matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3005))
}

pub fn kata_to_hira(c: char) -> char {
    let code = c as u32;
    if (0x30A1..=0x30F6).contains(&code) {
        char::from_u32(code - 0x60).unwrap()
    } else {
        c
    }
}

fn full_width(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for c in text.chars() {
        out.push(if ('!'..='~').contains(&c) {
            char::from_u32(c as u32 + 0xFEE0).unwrap()
        } else {
            c
        });
    }
    out
}

/// The only possible single-character spelling besides `c` itself.
fn width_variant(c: char) -> Option<char> {
    match c {
        '!'..='~' => char::from_u32(c as u32 + 0xFEE0),
        '！'..='～' => char::from_u32(c as u32 - 0xFEE0),
        // Spaces are preserved verbatim as typed (training segments are split on spaces).
        ' ' | '　' => None,
        // These characters are already in NFKC, including all kana mapped by kata_to_hira.
        '\0'..='\u{7f}' | 'ぁ'..='ゖ' | 'ァ'..='ヺ' => None,
        _ => {
            let mut nfkc = std::iter::once(c).nfkc();
            let first = nfkc.next()?;
            (first != c && nfkc.next().is_none()).then_some(first)
        }
    }
}

/// Four sections need at most seven characters each, plus the three large unit characters.
fn kanji_chars(mut value: u64, out: &mut [char; 31]) -> usize {
    fn section(mut value: u64, out: &mut [char; 31], len: &mut usize) {
        for (unit_value, unit_char) in [(1000, '千'), (100, '百'), (10, '十')] {
            let digit = value / unit_value;
            if digit > 0 {
                if digit != 1 {
                    out[*len] = KANJI_DIGITS[digit as usize];
                    *len += 1;
                }
                out[*len] = unit_char;
                *len += 1;
            }
            value %= unit_value;
        }
        if value > 0 {
            out[*len] = KANJI_DIGITS[value as usize];
            *len += 1;
        }
    }
    if value == 0 {
        out[0] = '〇';
        return 1;
    }
    let mut len = 0;
    for (unit_value, unit_char) in [(1_000_000_000_000u64, '兆'), (100_000_000, '億'), (10_000, '万')] {
        if value >= unit_value {
            section(value / unit_value, out, &mut len);
            out[len] = unit_char;
            len += 1;
            value %= unit_value;
        }
    }
    if value > 0 {
        section(value, out, &mut len);
    }
    len
}

pub fn kanji_numeral(value: u64) -> String {
    let mut chars = ['\0'; 31];
    let len = kanji_chars(value, &mut chars);
    let mut out = String::with_capacity(len * 3);
    out.extend(&chars[..len]);
    out
}

/// All matching numeric tokens, longest first. Every token character is a three-byte hiragana.
/// Keep both alternatives for ambiguous prefixes such as `しちょう` (`し` + `ちょう`), and include the
/// sokuon forms of hundred (`ひゃっ`, `びゃっ`, `ぴゃっ`).
fn number_tokens(text: &str) -> &'static [(usize, NumKind, u64)] {
    match text.chars().next() {
        Some('い') if text.starts_with("いち") || text.starts_with("いっ") => &[(6, NumKind::Digit, 1)],
        Some('に') => &[(3, NumKind::Digit, 2)],
        Some('さ') if text.starts_with("さん") => &[(6, NumKind::Digit, 3)],
        Some('よ') if text.starts_with("よん") => &[(6, NumKind::Digit, 4), (3, NumKind::Digit, 4)],
        Some('よ') => &[(3, NumKind::Digit, 4)],
        Some('し') if text.starts_with("しち") => &[(6, NumKind::Digit, 7), (3, NumKind::Digit, 4)],
        Some('し') => &[(3, NumKind::Digit, 4)],
        Some('ご') => &[(3, NumKind::Digit, 5)],
        Some('ろ') if text.starts_with("ろく") || text.starts_with("ろっ") => &[(6, NumKind::Digit, 6)],
        Some('な') if text.starts_with("なな") => &[(6, NumKind::Digit, 7)],
        Some('は') if text.starts_with("はち") || text.starts_with("はっ") => &[(6, NumKind::Digit, 8)],
        Some('き') if text.starts_with("きゅう") => &[(9, NumKind::Digit, 9)],
        Some('く') => &[(3, NumKind::Digit, 9)],
        Some('ぜ') if text.starts_with("ぜろ") => &[(6, NumKind::Digit, 0)],
        Some('ぜ') if text.starts_with("ぜん") => &[(6, NumKind::Small, 1000)],
        Some('れ') if text.starts_with("れい") => &[(6, NumKind::Digit, 0)],
        Some('じ') if text.starts_with("じゅう") || text.starts_with("じゅっ") => &[(9, NumKind::Small, 10)],
        Some('じ') if text.starts_with("じっ") => &[(6, NumKind::Small, 10)],
        Some('ひ') if text.starts_with("ひゃく") || text.starts_with("ひゃっ") => &[(9, NumKind::Small, 100)],
        Some('び') if text.starts_with("びゃく") || text.starts_with("びゃっ") => &[(9, NumKind::Small, 100)],
        Some('ぴ') if text.starts_with("ぴゃく") || text.starts_with("ぴゃっ") => &[(9, NumKind::Small, 100)],
        Some('せ') if text.starts_with("せん") => &[(6, NumKind::Small, 1000)],
        Some('ま') if text.starts_with("まん") => &[(6, NumKind::Big, 10_000)],
        Some('お') if text.starts_with("おく") => &[(6, NumKind::Big, 100_000_000)],
        Some('ち') if text.starts_with("ちょう") => &[(9, NumKind::Big, 1_000_000_000_000)],
        _ => &[],
    }
}

impl Lexicon {
    /// A lexicon over a compact dictionary file (see `dictionary`).
    pub fn open(path: &Path) -> Result<Lexicon> {
        Ok(Lexicon::new(Dictionary::open(path)?))
    }

    /// A lexicon built in memory from the raw Mozc and Sudachi dictionaries (slow: seconds).
    pub fn from_sources(mozc_dir: &Path, sudachi_dir: &Path, top_n: usize, top_n_sudachi: usize) -> Result<Lexicon> {
        Ok(Lexicon::new(Dictionary::from_bytes(dictionary::build(mozc_dir, sudachi_dir, top_n, top_n_sudachi, MAX_SPAN)?)?))
    }

    /// Builds a lexicon over `dictionary` with the unified lattice rules (cap=128, learned cap order,
    /// extra letter names, native numerals with counters, sokuon hundred, and rendaku compound lookup).
    pub fn new(dictionary: Dictionary) -> Lexicon {
        let prefix_cache = dictionary.prefix_cache();
        Lexicon {
            dictionary: dictionary::CachedDictionary::new(dictionary),
            prefix_cache,
            max_span: MAX_SPAN,
            max_edges_per_position: 128,
            number_cache: RefCell::new(FxHashMap::default()),
            number_cache_size: NUMBER_CACHE_SIZE,
            extras: Vec::new(),
        }
    }

    /// Adds or replaces an extra dictionary file (zero-copy mmap for `.mdict`) by `id`.
    pub fn add_extra(&mut self, extra: ExtraDict) {
        if let Some(slot) = self.extras.iter_mut().find(|e| e.id() == extra.id()) {
            *slot = extra;
        } else {
            self.extras.push(extra);
        }
    }

    /// Removes the extra dictionary with `id`; returns whether it was present.
    pub fn remove_extra(&mut self, id: &str) -> bool {
        if let Some(pos) = self.extras.iter().position(|e| e.id() == id) {
            self.extras.remove(pos);
            true
        } else {
            false
        }
    }

    /// Removes all loaded extra dictionaries.
    pub fn clear_extras(&mut self) {
        self.extras.clear();
    }

    /// Number of loaded extra dictionaries.
    pub fn extra_count(&self) -> usize {
        self.extras.len()
    }

    pub fn extras(&self) -> &[ExtraDict] {
        &self.extras
    }

    pub fn top_n(&self) -> usize {
        self.dictionary.top_n()
    }

    pub fn dictionary(&self) -> &Dictionary {
        &self.dictionary
    }

    /// Surfaces depend on the integer value, so aliases and overlapping readings share an entry.
    fn integer_surfaces(cache: &mut FxHashMap<u64, NumberSurfaces>, value: u64,
                        cache_size: usize) -> &NumberSurfaces {
        if cache.len() >= cache_size && !cache.contains_key(&value) {
            cache.clear();
        }
        cache.entry(value).or_insert_with(|| NumberSurfaces::new(value))
    }

    /// Parse a starting position once and emit every valid number ending within the supplied span.
    fn number_prefixes(&self, reading: &str, mut emit: impl FnMut(usize, String)) {
        let tokens = number_tokens(reading);
        let Some(&(_, first_kind, _)) = tokens.first() else { return };
        // A large unit cannot start a number without a nonzero preceding section.
        if first_kind == NumKind::Big {
            return;
        }
        let mut cache = self.number_cache.borrow_mut();
        #[derive(Clone, Copy)]
        struct State {
            total: u64,
            section: u64,
            current: Option<u8>,
            last_small: u32,
        }
        impl State {
            fn advance(mut self, kind: NumKind, value: u64) -> Option<Self> {
                match kind {
                    NumKind::Digit => {
                        if self.current.is_some() {
                            return None;
                        }
                        self.current = Some(u8::try_from(value).expect("numeric digit fits in u8"));
                    }
                    NumKind::Small => {
                        if value >= u64::from(self.last_small) || self.current == Some(0) {
                            return None;
                        }
                        self.section += u64::from(self.current.unwrap_or(1)) * value;
                        self.current = None;
                        // The comparison above bounds value by the preceding u32 unit.
                        self.last_small = value as u32;
                    }
                    NumKind::Big => {
                        self.section += u64::from(self.current.take().unwrap_or(0));
                        if self.section == 0 {
                            return None;
                        }
                        self.total += self.section * value;
                        self.section = 0;
                        self.last_small = 100_000;
                    }
                }
                Some(self)
            }

            fn value(self) -> u64 {
                self.total + self.section + u64::from(self.current.unwrap_or(0))
            }
        }
        fn digits(reading: &str, position: usize, text: &mut [u8; MAX_NUMBER_SPAN + 21], text_len: usize,
                  emit: &mut impl FnMut(usize, String)) {
            for &(length, kind, value) in number_tokens(reading) {
                if kind == NumKind::Digit {
                    text[text_len] = b'0' + value as u8;
                    let end = position + length / 3;
                    let surface = std::str::from_utf8(&text[..text_len + 1]).unwrap();
                    emit(end, full_width(surface));
                    emit(end, surface.to_owned());
                    digits(&reading[length..], end, text, text_len + 1, emit);
                }
            }
        }
        fn integers(cache: &mut FxHashMap<u64, NumberSurfaces>, cache_size: usize,
                    reading: &str, position: usize, state: State, tokens: &[(usize, NumKind, u64)],
                    emit: &mut impl FnMut(usize, String)) {
            for &(length, kind, value) in tokens {
                let Some(next) = state.advance(kind, value) else { continue };
                let end = position + length / 3;
                let value = next.value();
                let surfaces = Lexicon::integer_surfaces(cache, value, cache_size);
                for surface in surfaces.iter() {
                    emit(end, surface.to_owned());
                }
                let suffix = &reading[length..];
                if let Some(tail) = suffix.strip_prefix("てん") {
                    if number_tokens(tail).iter().any(|&(_, kind, _)| kind == NumKind::Digit) {
                        let ascii = surfaces.ascii();
                        let mut text = [0u8; MAX_NUMBER_SPAN + 21];
                        text[..ascii.len()].copy_from_slice(ascii.as_bytes());
                        text[ascii.len()] = b'.';
                        digits(tail, end + 2, &mut text, ascii.len() + 1, emit);
                    }
                }
                let tokens = number_tokens(suffix);
                if !tokens.is_empty() {
                    integers(cache, cache_size, suffix, end, next, tokens, emit);
                }
            }
        }
        integers(&mut cache, self.number_cache_size, reading, 0, State {
            total: 0, section: 0, current: None, last_small: 100_000,
        }, tokens, &mut emit);
    }

    /// The reading (hiragana) and the lattice of a katakana (or mixed) input.
    pub fn lattice(&self, source: &str) -> (String, Vec<Edge>) {
        let mut reading_str = String::with_capacity(source.len());
        let mut offsets = Vec::with_capacity(source.len() / 3 + 1);
        for c in source.chars() {
            offsets.push(reading_str.len());
            reading_str.push(kata_to_hira(c));
        }
        let length = offsets.len();
        offsets.push(reading_str.len());
        let distinct_positions = length <= u16::MAX as usize;
        let limit = self.max_edges_per_position;
        let mut ordered = Vec::new();
        let mut fallbacks = Vec::new();
        let mut plain = String::with_capacity(MAX_SPAN * 3);
        let mut extra_found: Vec<[u32; MAX_EXTRA_READING_CHARS]> = if self.extras.is_empty() {
            Vec::new()
        } else {
            vec![[u32::MAX; MAX_EXTRA_READING_CHARS]; self.extras.len()]
        };
        for (start, (source_offset, original)) in source.char_indices().enumerate() {
            let first_start = ordered.len();
            let end_limit = length.min(start + self.max_span);
            let mut found = [u32::MAX; MAX_SPAN];
            let span_len = end_limit - start;
            self.dictionary.prefix_matches_cached(&reading_str, &offsets[start..=end_limit],
                                                   &mut found[..span_len], &self.prefix_cache);
            let mut extra_last = 0usize;
            for (ei, extra) in self.extras.iter().enumerate() {
                let espan = length.min(start + extra.max_span()) - start;
                let buf = &mut extra_found[ei];
                buf.fill(u32::MAX);
                if espan > 0 {
                    extra.dict().prefix_matches_cached(
                        &reading_str,
                        &offsets[start..=start + espan],
                        &mut buf[..espan],
                        extra.prefix_cache(),
                    );
                    if let Some(pos) = buf[..espan].iter().rposition(|&i| i != u32::MAX) {
                        extra_last = extra_last.max(pos + 1);
                    }
                }
            }
            let reading_char = kata_to_hira(original);
            let mut rendaku_found = [u32::MAX; MAX_SPAN];
            if start > 0 && span_len >= 2 {
                if let Some(unvoiced) = unvoice(reading_char) {
                    let tail = &reading_str[offsets[start + 1]..offsets[end_limit]];
                    plain.clear();
                    plain.push(unvoiced);
                    plain.push_str(tail);
                    let mut plain_offsets = [0usize; MAX_SPAN + 1];
                    plain_offsets[0] = 0;
                    plain_offsets[1] = unvoiced.len_utf8();
                    let delta = offsets[start + 1] - unvoiced.len_utf8();
                    for k in 2..=span_len {
                        plain_offsets[k] = offsets[start + k] - delta;
                    }
                    self.dictionary.prefix_matches_cached(&plain, &plain_offsets[..=span_len],
                                                           &mut rendaku_found[..span_len], &self.prefix_cache);
                }
            }
            let suffix = &reading_str[offsets[start]..];
            for rule in rules::starting_with(reading_char, suffix) {
                if rule.length <= self.max_span && suffix.starts_with(rule.reading) {
                    for &surface in rule.surfaces {
                        fallbacks.push(Candidate::new(start, start + rule.length, Cow::Borrowed(surface), rule.kind, NO_RANK, -1));
                    }
                }
            }
            let number_end = length.min(start + MAX_NUMBER_SPAN);
            self.number_prefixes(&reading_str[offsets[start]..offsets[number_end]], |length, surface| {
                fallbacks.push(Candidate::new(start, start + length, Cow::Owned(surface), KIND_NUM, NO_RANK, -1));
            });
            // Rule edges carry no dictionary rank or cost, so equal-end ties need no stable order.
            let span_length = |edge: &Candidate<'_>| edge.end.wrapping_sub(start as u16) as usize;
            fallbacks.sort_unstable_by_key(span_length);
            let last = found.iter().rposition(|&i| i != u32::MAX).map_or(0, |i| i + 1)
                .max(extra_last)
                .max(rendaku_found.iter().rposition(|&i| i != u32::MAX).map_or(0, |i| i + 1))
                .max(fallbacks.last().map_or(0, span_length)).max(1);
            let mut rules = fallbacks.drain(..).peekable();
            for length in 1..=last {
                let end = start + length;
                let first_edge = ordered.len();
                if let Some(&i) = found.get(length - 1).filter(|&&i| i != u32::MAX) {
                    let i = i as usize;
                    for (rank, (surface, cost, prefix)) in self.dictionary.mozc_cached(i).enumerate() {
                        ordered.push(Candidate::new_prefixed(start, end, Cow::Borrowed(surface), prefix, KIND_DICT, rank as u16, cost));
                    }
                    for (rank, (surface, cost, prefix)) in self.dictionary.sudachi_cached(i).enumerate() {
                        ordered.push(Candidate::new_prefixed(start, end, Cow::Borrowed(surface), prefix, KIND_SUDACHI, rank as u16, cost));
                    }
                }
                if !self.extras.is_empty() && length <= MAX_EXTRA_READING_CHARS {
                    let extra_take = if length <= 2 { 4 } else { EXTRA_LATTICE_PER_READING };
                    for (ei, extra) in self.extras.iter().enumerate() {
                        let idx = extra_found[ei][length - 1];
                        if idx != u32::MAX {
                            for (rank, (surface, cost, prefix)) in extra
                                .dict()
                                .mozc_cached(idx as usize)
                                .take(extra_take)
                                .enumerate()
                            {
                                // Use rank >= 10 (Pruner bucket 6) and floor cost >= 7000 so novel extra-dict words
                                // never impersonate top-frequency core Mozc entries or cost=0 traps, while `from_extra`
                                // ensures system dictionary entries are never overwritten or evicted at the 128 cap.
                                let r = (rank + 10).min((NO_RANK - 1) as usize) as u16;
                                let safe_cost = cost.max(7000);
                                ordered.push(Candidate::new_extra(
                                    start, end, Cow::Borrowed(surface), prefix, r, safe_cost,
                                ));
                            }
                        }
                    }
                }
                if length >= 2 {
                    if let Some(&i) = rendaku_found.get(length - 1).filter(|&&i| i != u32::MAX) {
                        let i = i as usize;
                        // Only emit kanji-bearing rendaku compounds (e.g. よがけ -> 夜駆け) with a fallback rank/cost
                        // so Pruner never hijacks exact-reading surfaces or 1-char particles.
                        for (rank, (surface, cost, prefix)) in self.dictionary.mozc_cached(i).enumerate() {
                            if contains_kanji(surface) {
                                let r = (rank + 10).min((NO_RANK - 1) as usize) as u16;
                                ordered.push(Candidate::new_prefixed(start, end, Cow::Borrowed(surface), prefix, KIND_DICT, r, cost.saturating_add(1500)));
                            }
                        }
                        for (rank, (surface, cost, prefix)) in self.dictionary.sudachi_cached(i).enumerate() {
                            if contains_kanji(surface) {
                                let r = (rank + 10).min((NO_RANK - 1) as usize) as u16;
                                ordered.push(Candidate::new_prefixed(start, end, Cow::Borrowed(surface), prefix, KIND_SUDACHI, r, cost.saturating_add(1500)));
                            }
                        }
                    }
                }
                while rules.peek().is_some_and(|edge| span_length(edge) == length) {
                    ordered.push(rules.next().unwrap());
                }
                if length == 1 {
                    // Passthrough has a fixed span, so it needs neither the rule buffer nor its sort.
                    let surface = &reading_str[offsets[start]..offsets[start + 1]];
                    ordered.push(Candidate::new(start, end, Cow::Borrowed(surface), KIND_PASS, NO_RANK, -1));
                    if original != reading_char {
                        // Katakana and its hiragana counterpart each normalize to themselves.
                        let surface = &source[source_offset..source_offset + original.len_utf8()];
                        ordered.push(Candidate::new(start, end, Cow::Borrowed(surface), KIND_PASS, NO_RANK, -1));
                    } else if let Some(c) = width_variant(original) {
                        ordered.push(Candidate::new(start, end, Cow::Owned(c.to_string()), KIND_PASS, NO_RANK, -1));
                    }
                }
                // A span is usually only a handful of surfaces; merge it before adding the next.
                merge_span(&mut ordered, first_edge);
            }
            if distinct_positions && limit > 0 && ordered.len() - first_start > limit {
                cap_start(&mut ordered[first_start..], limit);
                // Compact only this start's tail, keeping earlier starts in their final buffer.
                let mut kept = first_start;
                for i in first_start..ordered.len() {
                    if ordered[i].kinds != 0 {
                        if kept != i { ordered.swap(kept, i); }
                        kept += 1;
                    }
                }
                ordered.truncate(kept);
            }
        }
        if !distinct_positions {
            // Preserve the original u16 wrapping and merging even for inputs beyond the position range.
            merge_candidates(&mut ordered);
            if limit > 0 {
                let mut start = 0;
                while start < ordered.len() {
                    let mut end = start + 1;
                    while end < ordered.len() && ordered[end].start == ordered[start].start {
                        end += 1;
                    }
                    cap_start(&mut ordered[start..end], limit);
                    start = end;
                }
                ordered.retain(|edge| edge.kinds != 0);
            }
        }
        if limit > 0 && !ordered.is_empty() {
            cap_ends(&mut ordered, limit, (length + 1).min(u16::MAX as usize + 1));
        }
        let edges = ordered.into_iter().map(Candidate::into_edge).collect();
        (reading_str, edges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn a_space_is_written_as_typed() {
        let lexicon = Lexicon::new(Dictionary::from_bytes(crate::dictionary::empty_for_tests()).unwrap());
        let spaces = |source: &str| -> Vec<String> {
            let mut out: Vec<String> = lexicon.lattice(source).1.into_iter()
                .filter(|e| (e.start, e.end) == (2, 3)).map(|e| e.surface).collect();
            out.sort();
            out
        };
        assert_eq!(spaces("アイ ウ"), vec![" ".to_string()]);
        assert_eq!(spaces("アイ\u{3000}ウ"), vec!["\u{3000}".to_string()]);
        // other characters keep both widths
        let widths = |source: &str| -> usize {
            lexicon.lattice(source).1.into_iter().filter(|e| (e.start, e.end) == (0, 1)).count()
        };
        assert_eq!(widths("A"), 2);
        assert_eq!(widths("Ａ"), 2);
    }

    #[test]
    fn the_number_cache_stays_bounded() {
        let mut lexicon = Lexicon::new(Dictionary::from_bytes(crate::dictionary::empty_for_tests()).unwrap());
        lexicon.number_cache_size = 4;
        let readings = ["にじゅうさん", "さんびゃくよんじゅう", "はちまんごせん", "いちおくにせんまん", "ろくじゅうななてんご"];
        // Distinct integer values exceed the cache capacity, forcing it to start over.
        let mut values = BTreeSet::new();
        for reading in readings {
            let (_, edges) = lexicon.lattice(reading);
            values.extend(edges.iter().filter(|edge| edge.kinds & KIND_NUM != 0)
                .filter_map(|edge| edge.surface.parse::<u64>().ok()));
        }
        assert!(values.len() > lexicon.number_cache_size);
        assert!(lexicon.number_cache.borrow().len() <= lexicon.number_cache_size);
        // Numbers are still read after it starts over.
        let (_, edges) = lexicon.lattice("にじゅうさん");
        assert!(edges.iter().any(|e| e.surface == "23" && e.start == 0 && e.end == 6));
    }

    #[test]
    fn lattice_reads_letter_names_without_the_long_vowel() {
        let lexicon = Lexicon::new(Dictionary::from_bytes(crate::dictionary::empty_for_tests()).unwrap());
        let has = |surface: &str| {
            lexicon.lattice("アイディ").1.iter().any(|e| e.surface == surface && (e.start, e.end) == (2, 4))
        };
        assert!(has("D") && has("ｄ"));
    }

    #[test]
    fn lattice_caps_in_the_learned_order() {
        // Twenty single kanji for each of か, かい, かいし and かいしゃ: 80 dictionary edges start at 0.
        const KANJI: &str = "一二三四五六七八九十百千万円口日月火水木";
        let surfaces: Vec<(String, i32)> = KANJI.chars().enumerate().map(|(i, c)| (c.to_string(), 1000 + i as i32)).collect();
        let list: Vec<(&str, i32)> = surfaces.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let entries: Vec<(&str, &[(&str, i32)])> = ["か", "かい", "かいし", "かいしゃ"].iter().map(|r| (*r, list.as_slice())).collect();
        let mut lexicon = Lexicon::new(Dictionary::from_bytes(crate::dictionary::for_tests(&entries)).unwrap());
        let starting = |lexicon: &Lexicon| -> Vec<Edge> {
            lexicon.lattice("カイシャ").1.into_iter().filter(|e| e.start == 0 && e.kinds & KIND_PASS == 0).collect()
        };
        lexicon.max_edges_per_position = 0;
        let all = starting(&lexicon);
        lexicon.max_edges_per_position = 64;
        let capped = starting(&lexicon);
        assert_eq!(all.len(), 80);
        assert!(capped.len() < 80);
        let priority = |e: &Edge| cap_priority(e.mozc_rank, e.sudachi_rank, usize::from(e.end - e.start), e.surface.chars().count());
        let kept_worst = capped.iter().map(priority).max().unwrap();
        let dropped_best = all.iter().filter(|e| !capped.contains(e)).map(priority).min().unwrap();
        assert!(kept_worst <= dropped_best, "{kept_worst} {dropped_best}");
    }

    #[test]
    fn lattice_reads_numerals_with_counters_and_sokuon_hundred() {
        let numbers = |lexicon: &Lexicon, source: &str| -> Vec<(u16, u16, String)> {
            let mut out: Vec<_> = lexicon.lattice(source).1.into_iter().filter(|e| e.kinds & KIND_NUM != 0)
                .map(|e| (e.start, e.end, e.surface)).collect();
            out.sort();
            out
        };
        let lexicon = Lexicon::new(Dictionary::from_bytes(crate::dictionary::empty_for_tests()).unwrap());
        assert_eq!(numbers(&lexicon, "フタツ"), [(0, 3, "2つ".to_string()), (0, 3, "２つ".to_string())]);
        assert_eq!(numbers(&lexicon, "トウカ").iter().map(|e| e.2.as_str()).collect::<Vec<_>>(), ["10日", "十日", "１０日"]);
        let has = |surface: &str| numbers(&lexicon, "ゴヒャッサイ").iter().any(|e| e.2 == surface);
        assert!(has("500") && has("５００") && has("五百"));
        // Zero before a small multiplier (ぜろせん = 零戦, not 0*1000=0) must never produce a bogus "0" edge.
        assert!(!numbers(&lexicon, "ゼロセン").iter().any(|&(s, e, ref surf)| s == 0 && e == 4 && surf == "0"));
    }

    #[test]
    fn lattice_enables_rendaku_and_128_cap() {
        let entries: &[(&str, &[(&str, i32)])] = &[
            ("よ", &[("夜", 1000)]),
            ("がけ", &[("崖", 1000)]),
            ("かけ", &[("駆け", 1500), ("掛け", 1600)]),
        ];
        let lex = Lexicon::new(Dictionary::from_bytes(crate::dictionary::for_tests(entries)).unwrap());
        assert_eq!(lex.max_edges_per_position, 128);
        let has_span = |src: &str, s: u16, e: u16, surf: &str| {
            lex.lattice(src).1.iter().any(|edge| edge.start == s && edge.end == e && edge.surface == surf)
        };
        assert!(has_span("よがけ", 1, 3, "駆け"));
        assert!(has_span("よがけ", 1, 3, "崖"));
        // rendaku must NOT fire at start == 0
        assert!(!has_span("がけ", 0, 2, "駆け"));
    }

    #[test]
    fn extra_dictionaries_add_merge_and_remove_cleanly() {
        let sys: &[(&str, &[(&str, i32)])] = &[("しんこう", &[("進行", 3500)])];
        let mut lex = Lexicon::new(Dictionary::from_bytes(crate::dictionary::for_tests(sys)).unwrap());

        let tsv = "しんこう\t進行\t一般名詞\nしんこう\t深紅\t製品/作品\nきゅーばねてぃす\tKubernetes\t製品/作品\n";
        let (bytes, _) = crate::extra_dict::compile_text(tsv).unwrap();
        let extra = ExtraDict::from_dictionary("tech".into(), Dictionary::from_bytes(bytes).unwrap());
        lex.add_extra(extra);
        assert_eq!(lex.extra_count(), 1);

        let (_, edges) = lex.lattice("しんこうきゅーばねてぃす");
        // System rank-0 entry must preserve its exact original cost (3500) on merge!
        let shinko_sys = edges.iter().find(|e| e.start == 0 && e.end == 4 && e.surface == "進行").unwrap();
        assert_eq!((shinko_sys.mozc_rank, shinko_sys.mozc_cost), (0, 3500));
        // Novel extra-dict entries appear with KIND_DICT and near-top rank
        assert!(edges.iter().any(|e| e.start == 0 && e.end == 4 && e.surface == "深紅" && e.kinds & KIND_DICT != 0));
        assert!(edges.iter().any(|e| e.start == 4 && e.end == 12 && e.surface == "Kubernetes" && e.kinds & KIND_DICT != 0));

        // Removing the file immediately removes its words without affecting system dictionary
        assert!(lex.remove_extra("tech"));
        assert!(!lex.remove_extra("tech"));
        assert_eq!(lex.extra_count(), 0);
        let (_, after) = lex.lattice("しんこうきゅーばねてぃす");
        assert!(after.iter().any(|e| e.surface == "進行"));
        assert!(!after.iter().any(|e| e.surface == "深紅"));
        assert!(!after.iter().any(|e| e.surface == "Kubernetes"));
    }

    #[test]
    fn extra_dictionaries_never_evict_or_overwrite_system_words() {
        // Build 127 system entries at start=0 so a 128-edge cap leaves almost no room
        let sys_words: Vec<(String, i32)> = (0..120).map(|i| (format!("語{i}"), 4000 + i * 10)).collect();
        let sys_refs: Vec<(&str, i32)> = sys_words.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let sys: &[(&str, &[(&str, i32)])] = &[("かき", &sys_refs)];
        let mut lex = Lexicon::new(Dictionary::from_bytes(crate::dictionary::for_tests(sys)).unwrap());

        // Extra dict duplicates a low-rank system word ("語119") at rank 0 with cost 0 AND adds 16 novel entries
        let mut tsv = String::from("かき\t0\t0\t0\t語119\n");
        for i in 0..16 {
            tsv.push_str(&format!("かき\t0\t0\t8000\t外部語{i}\n"));
        }
        let (bytes, _) = crate::extra_dict::compile_text(&tsv).unwrap();
        lex.add_extra(ExtraDict::from_dictionary("ut".into(), Dictionary::from_bytes(bytes).unwrap()));

        let (_, edges) = lex.lattice("かき");
        // Every single system word (including rank 119) MUST survive untouched with its original rank and cost!
        for i in 0..120 {
            let surf = format!("語{i}");
            let e = edges.iter().find(|e| e.start == 0 && e.end == 2 && e.surface == surf)
                .unwrap_or_else(|| panic!("system word {surf} was evicted by extra_dict!"));
            assert_eq!(e.mozc_rank, i as u16);
            assert_eq!(e.mozc_cost, 4000 + i * 10);
        }
    }
}
