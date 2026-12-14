//! Input history features for the neural Pruner (`mitsume-v1`): what the user typed before, supplied as per-edge
//! categorical features to a Pruner trained to read them. Unlike confirmed history (`history`, score bonuses added
//! after the Pruner without retraining), these are learned inputs: each edge gets buckets summarizing what the
//! history holds for its reading, and the Pruner adds its learned rows (`hist_emb_k`) to the edge's features. Bucket
//! 0 adds nothing (row 0 stays at zero), so a model with the tables and no history behaves identically to one without.
//!
//! An item represents a historical commit entry: `[reading, surface, count, age (sentences typed since; 0 for the
//! immediately preceding sentence), part of speech (`POS_*`), up to 3 reading characters before it, up to 3 after]`.
//! `features` maps a conversion's recalled items into per-edge feature buckets across `HISTORY_FEATURES` columns
//! (with `HISTORY_BUCKETS` rows each):
//! 0. matching (reading, surface) count summed (each at least 1), bucketed 1, 2, 3–4, 5–9, 10+
//! 1. youngest matching item's age, bucketed ≤1, ≤3, ≤10, ≤30, ≤100, >100 (1 … 6)
//! 2. youngest matching item's part of speech
//! 3. maximum agreeing reading context around the edge (up to 3 chars each side, outward from the edge, stopping at
//!    the first mismatch), bucketed 0, 1–2, 3–4, 5–6
//! 4. … 6. same as 0 … 2 for items with the same reading and a different surface.
//!
//! Readings are compared as Pruner vocabulary IDs (katakana normalized to hiragana).
//!
//! `InputHistory` tracks one writer's commit stream: each commit is a sentence (`InputHistory::record`). Its words are
//! its segments (`Written`, the engine's committed segments) and runs of two or three of them, within 12 characters of
//! surface and 16 of reading, that have a content word (the first one's part of speech is the word's), leaving out
//! single characters that are neither kanji nor katakana. Each `(reading, surface)` keeps its count, the sentence it
//! was last typed in, its part of speech (from the first time), and the 3 reading characters on each side of its last
//! use. An emoji or another sign (`signs`) chosen for a word (すし: 🍣, やじるし: →) is kept by itself without a part of
//! speech, for the order of the candidates (`InputHistory::surfaces`), unless it is a registered word, and is never
//! recalled: training had none. Registered or no longer so, it gets or loses the part of speech when it is typed next.
//! Over 1.25 × capacity (20,000), the least recent items are evicted down to capacity. A conversion recalls items
//! whose reading (2–16 characters) occurs in its reading, longest first then most recent, at most 24
//! (`InputHistory::recall`).
//!
//! Parts of speech (`part_of_speech`): training took them from Sudachi's analysis (1 proper noun, 2 other noun or
//! pronoun, 3 verb, adjective or adjectival noun, 4 other content word: adverb, adnominal, conjunction, interjection,
//! prefix; function words, symbols and suffixes are not content words). The engine's dictionary has no part of
//! speech, so they are guessed from the surface, and from the kind of a registered word.
//!
//! The file (`InputHistory::load` / `save`) is TSV: a header line naming the format and the sentence counter, then
//! per item reading, surface, count, the sentence last typed in, part of speech, before, after, the oldest first.

use std::path::Path;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::signs;
use crate::error::{Error, Result};
use crate::features::{Inputs, Vocab};
use crate::lexicon::{kata_to_hira, Edge};
use crate::user_lexicon::Kind;

/// Number of history feature columns per edge.
pub const HISTORY_FEATURES: usize = 7;
/// Number of embedding buckets per feature column (0 = no matching history item).
pub const HISTORY_BUCKETS: [usize; HISTORY_FEATURES] = [6, 7, 5, 4, 6, 7, 5];
/// Maximum recalled items per conversion.
pub const MAX_ITEMS: usize = 24;
/// Maximum retained items in history.
pub const CAPACITY: usize = 20_000;
/// Recalled reading length bounds (in characters).
pub const MIN_READING: usize = 2;
pub const MAX_READING: usize = 16;
/// Maximum surface length (in characters).
pub const MAX_SURFACE: usize = 12;
/// A word spans one to three segments.
const MAX_RUN: usize = 3;
/// Reading context characters kept on each side of a word.
pub const CONTEXT_CHARS: usize = 3;

/// Coarse part-of-speech class (0 = not a content word).
pub const POS_NONE: u8 = 0;
pub const POS_PROPER_NOUN: u8 = 1;
pub const POS_NOUN: u8 = 2;
/// Verbs, adjectives and adjectival nouns.
pub const POS_VERB: u8 = 3;
/// Adverbs, adnominals, conjunctions, interjections, prefixes.
pub const POS_OTHER: u8 = 4;

/// The format's header line (the sentence counter follows, after a tab).
pub const FORMAT: &str = "# mitsume input history 1";

/// One recalled history item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// Hiragana or katakana.
    pub reading: String,
    pub surface: String,
    pub count: i64,
    /// The sentences typed since (0: the one just before).
    pub age: i64,
    /// `POS_*` (clamped to 0 … 4).
    pub pos: i64,
    /// The reading characters before it (nearest last) and after it, up to 3 each.
    pub left: String,
    pub right: String,
}

/// Parses a JSON array of `[reading, surface, count, age, part_of_speech, left, right]` history entries.
/// Entries that are not arrays of at least 7 elements with two strings and three whole numbers are skipped;
/// non-string `left`/`right` fields default to empty. Returns an error if the root value is not a JSON array.
pub fn items_from_json(text: &str) -> Result<Vec<Item>> {
    let value: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| Error::InvalidArgument(format!("the items are not JSON: {e}")))?;
    let entries = value.as_array().ok_or_else(|| Error::InvalidArgument("the items are not a JSON array".into()))?;
    let int = |v: &serde_json::Value| v.as_i64().or_else(|| v.as_f64().filter(|d| d.fract() == 0.0).map(|d| d as i64));
    let text = |v: &serde_json::Value| v.as_str().unwrap_or("").to_string();
    Ok(entries.iter().filter_map(|e| {
        let a = e.as_array().filter(|a| a.len() >= 7)?;
        let (reading, surface) = (a[0].as_str()?, a[1].as_str()?);
        Some(Item {
            reading: reading.into(), surface: surface.into(), count: int(&a[2])?, age: int(&a[3])?, pos: int(&a[4])?,
            left: text(&a[5]), right: text(&a[6]),
        })
    }).collect())
}

fn count_bucket(c: i64) -> u8 {
    match c {
        c if c <= 0 => 0,
        1 => 1,
        2 => 2,
        c if c <= 4 => 3,
        c if c <= 9 => 4,
        _ => 5,
    }
}

fn age_bucket(a: i64) -> u8 {
    match a {
        a if a <= 1 => 1,
        a if a <= 3 => 2,
        a if a <= 10 => 3,
        a if a <= 30 => 4,
        a if a <= 100 => 5,
        _ => 6,
    }
}

fn context_bucket(agree: usize) -> u8 {
    match agree {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        _ => 3,
    }
}

struct Matched<'a> {
    surface: &'a str,
    count: i64,
    age: i64,
    pos: u8,
    left: Vec<u32>,
    right: Vec<u32>,
}

/// Computes per-edge history feature buckets (`[E][HISTORY_FEATURES]`, row-major) for `items` over a conversion's
/// pruner inputs and edges (in input order). Returns an empty vector when no edge matches any history item.
pub fn features(vocab: &Vocab, items: &[Item], inputs: &Inputs, edges: &[Edge]) -> Vec<u8> {
    let ids = |s: &str| -> Vec<u32> { s.chars().map(|c| vocab.id(kata_to_hira(c))).collect() };
    let mut by_reading: FxHashMap<Vec<u32>, Vec<Matched>> = FxHashMap::default();
    for item in items {
        let reading = ids(&item.reading);
        if reading.is_empty() {
            continue;
        }
        by_reading.entry(reading).or_default().push(Matched {
            surface: &item.surface, count: item.count, age: item.age,
            pos: item.pos.clamp(0, HISTORY_BUCKETS[2] as i64 - 1) as u8, left: ids(&item.left), right: ids(&item.right),
        });
    }
    if by_reading.is_empty() {
        return Vec::new();
    }
    let rid: Vec<u32> = inputs.read_tok.iter().map(|&t| inputs.tokens[t as usize]).collect();
    let n = rid.len();
    let mut out = vec![0u8; inputs.feats.len() * HISTORY_FEATURES];
    let mut any = false;
    for (j, row) in inputs.feats.iter().enumerate() {
        let (s, t) = (row[0], row[1]);
        if t <= s || s < 0 || t as usize > n {
            continue;
        }
        let (s, t) = (s as usize, t as usize);
        let Some(matched) = by_reading.get(&rid[s..t]) else { continue };
        let surface = edges[j].surface.as_str();
        let (mut same_count, mut same_age, mut same_pos, mut best_context) = (0i64, -1i64, 0u8, 0usize);
        let (mut other_count, mut other_age, mut other_pos) = (0i64, -1i64, 0u8);
        for x in matched {
            if x.surface == surface {
                same_count += x.count.max(1);
                if same_age < 0 || x.age < same_age {
                    (same_age, same_pos) = (x.age, x.pos);
                }
                let mut agree = 0;
                for k in 0..x.left.len().min(CONTEXT_CHARS) {
                    if k + 1 > s || x.left[x.left.len() - 1 - k] != rid[s - 1 - k] {
                        break;
                    }
                    agree += 1;
                }
                for k in 0..x.right.len().min(CONTEXT_CHARS) {
                    if t + k >= n || x.right[k] != rid[t + k] {
                        break;
                    }
                    agree += 1;
                }
                best_context = best_context.max(agree);
            } else {
                other_count += x.count.max(1);
                if other_age < 0 || x.age < other_age {
                    (other_age, other_pos) = (x.age, x.pos);
                }
            }
        }
        let f = &mut out[j * HISTORY_FEATURES..(j + 1) * HISTORY_FEATURES];
        if same_count > 0 {
            f[..4].copy_from_slice(&[count_bucket(same_count), age_bucket(same_age), same_pos, context_bucket(best_context)]);
        }
        if other_count > 0 {
            f[4..].copy_from_slice(&[count_bucket(other_count), age_bucket(other_age), other_pos]);
        }
        any |= same_count > 0 || other_count > 0;
    }
    if any { out } else { Vec::new() }
}

// ----------------------------------------------------------------------------
// Parts of speech

fn is_kanji(c: char) -> bool {
    ('一'..='鿿').contains(&c) || ('㐀'..='䶿').contains(&c) || c == '々'
}

/// Kanji outside `is_kanji`'s ranges, which are the training data's: 﨑, 𠮟.
fn is_other_kanji(c: char) -> bool {
    ('\u{F900}'..='\u{FAFF}').contains(&c) || ('\u{20000}'..='\u{3FFFF}').contains(&c)
}

fn is_katakana(c: char) -> bool {
    ('゠'..='ヿ').contains(&c)
}

fn is_hiragana(c: char) -> bool {
    ('ぁ'..='ゖ').contains(&c) || c == 'ー'
}

/// Hiragana function words that can be a segment of their own: particles, auxiliaries (and their inflections) and
/// suffixes.
const FUNCTION_WORDS: &[&str] = &[
    "から", "まで", "より", "けど", "けれど", "けれども", "ので", "のに", "ながら", "たり", "だり", "だけ", "しか", "ばかり",
    "ほど", "くらい", "ぐらい", "など", "なら", "って", "ても", "でも", "たら", "だら", "とか", "こそ", "さえ", "すら",
    "ずつ", "には", "では", "とは", "への", "での", "との", "からの", "までの", "について", "として", "による", "により",
    "です", "でし", "でしょ", "ます", "まし", "ませ", "ましょ", "ません", "でした", "ました", "だっ", "だろ", "だろう",
    "ない", "なかっ", "なく", "なけれ", "れる", "られる", "せる", "させる", "たい", "たく", "たかっ", "らしい", "かも",
    "てる", "ている", "でる", "ちゃう", "じゃ", "じゃない", "よね", "かな", "かしら",
    // suffixes
    "さん", "さま", "くん", "ちゃん", "たち", "ども", "がた",
];

/// Hiragana nouns: pronouns, demonstratives and formal nouns (名詞, 代名詞).
const NOUNS: &[&str] = &[
    "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "どこ", "こちら", "そちら", "あちら", "どちら", "こっち",
    "そっち", "あっち", "どっち", "わたし", "わたくし", "あたし", "ぼく", "おれ", "あなた", "きみ", "かれ", "かのじょ",
    "だれ", "なに", "なん", "いつ", "みんな", "こと", "もの", "ところ", "とき", "わけ", "はず", "ため",
];

/// Hiragana interjections and greetings (other words, though some end like a verb).
const INTERJECTIONS: &[&str] = &[
    "ありがとう", "おはよう", "おめでとう", "こんにちは", "こんばんは", "さようなら", "すみません", "ごめん", "ごめんなさい",
    "よろしく", "もしもし", "はい", "いいえ", "うん", "ええ",
];

/// A segment's part of speech, guessed from its surface (the dictionary has none), or from the kind of the
/// registered word it is (`kind`): names, places, organizations and products are proper nouns, other nouns nouns,
/// phrases other words, adjectives adjectives. Otherwise: no letter at all (symbols, punctuation) and a sign (1️⃣, ²)
/// are not a content word; in hiragana alone,
/// one character (a particle) or one of the common function words (`FUNCTION_WORDS`) is not one either, a pronoun or
/// formal noun (`NOUNS`) is a noun, an interjection another word, a word ending in an u-row kana or い (the dictionary form) a verb or
/// adjective, anything else another word; お / ご / 御 then kanji (a
/// prefix first) is another word; kanji then hiragana (okurigana) a verb, adjective or adjectival noun; the rest
/// (kanji, katakana, Latin letters, digits) a noun.
pub fn part_of_speech(surface: &str, kind: Option<Kind>) -> u8 {
    if let Some(kind) = kind {
        return match kind {
            Kind::Surname | Kind::GivenName | Kind::Place | Kind::Organization | Kind::Product => POS_PROPER_NOUN,
            Kind::Noun => POS_NOUN,
            Kind::Phrase => POS_OTHER,
            Kind::Adjective => POS_VERB,
        };
    }
    let chars: Vec<char> = surface.chars().collect();
    if !chars.iter().any(|c| c.is_alphanumeric()) || signs::is_sign(surface) {
        return POS_NONE;
    }
    if chars.iter().all(|&c| is_hiragana(c)) {
        if chars.len() == 1 || FUNCTION_WORDS.contains(&surface) {
            return POS_NONE;
        }
        if NOUNS.contains(&surface) {
            return POS_NOUN;
        }
        if INTERJECTIONS.contains(&surface) {
            return POS_OTHER;
        }
        return match chars.last() {
            Some('う' | 'く' | 'ぐ' | 'す' | 'ず' | 'つ' | 'づ' | 'ぬ' | 'ふ' | 'ぶ' | 'ぷ' | 'む' | 'る' | 'い') => POS_VERB,
            _ => POS_OTHER,
        };
    }
    if chars.len() > 1 && matches!(chars[0], 'お' | 'ご' | '御') && is_kanji(chars[1]) {
        return POS_OTHER;
    }
    if chars.iter().any(|&c| is_kanji(c)) && chars.last().is_some_and(|&c| is_hiragana(c) && c != 'ー') {
        return POS_VERB;
    }
    POS_NOUN
}

/// One committed segment: its reading (hiragana; katakana is read as hiragana), spelling and part of speech
/// (`POS_*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    pub reading: String,
    pub surface: String,
    pub pos: u8,
}

/// The segments of a commit, as (reading, surface) in order, with their parts of speech (`part_of_speech`; `kind`
/// gives a registered word's kind). A run of one-character katakana segments spelling their own reading (the
/// lattice's passthroughs, for a word the dictionary lacks) is one segment, a noun, as an analyzer reads an unknown
/// katakana word.
pub fn written<'a>(segments: impl IntoIterator<Item = (&'a str, &'a str)>, kind: impl Fn(&str, &str) -> Option<Kind>)
    -> Vec<Written> {
    // one katakana letter spelling its one reading character; ー only after one
    let passthrough = |reading: &str, surface: &str, after_one: bool| {
        let (mut r, mut s) = (reading.chars(), surface.chars());
        match (r.next(), r.next(), s.next(), s.next()) {
            (Some(rc), None, Some('ー'), None) => after_one && rc == 'ー',
            (Some(rc), None, Some(sc), None) => ('ァ'..='ヺ').contains(&sc) && kata_to_hira(sc) == kata_to_hira(rc),
            _ => false,
        }
    };
    let mut out: Vec<Written> = Vec::new();
    let mut merging = false;
    for (reading, surface) in segments {
        let hiragana: String = reading.chars().map(kata_to_hira).collect();
        let through = passthrough(reading, surface, merging);
        if through && merging {
            let last = out.last_mut().unwrap();
            last.reading.push_str(&hiragana);
            last.surface.push_str(surface);
            continue;
        }
        merging = through;
        let pos = if through { POS_NOUN } else { part_of_speech(surface, kind(&hiragana, surface)) };
        out.push(Written { reading: hiragana, surface: surface.to_string(), pos });
    }
    out
}

/// A commit's words: (reading start, end, surface, part of speech) for each segment and run of two or three, as
/// export_hist.py's `words` over the analyzers' shared boundaries. What it does not have: one of the `signs` chosen for
/// a word is also taken by itself, without a part of speech, and an emoji is in no run (training had none).
pub fn words(segments: &[Written]) -> Vec<(usize, usize, String, u8)> {
    let mut reading_at = vec![0usize];
    let mut surface_at = vec![0usize];
    for w in segments {
        reading_at.push(reading_at.last().unwrap() + w.reading.chars().count());
        surface_at.push(surface_at.last().unwrap() + w.surface.chars().count());
    }
    let mut out = Vec::new();
    let is_emoji = |w: &Written| w.pos == POS_NONE && signs::version(&w.surface).is_some();
    // (not punctuation, 、 and ー, nor what one typed as it is)
    let is_chosen = |w: &Written| {
        w.pos == POS_NONE && signs::is_sign(&w.surface) && w.reading.chars().any(|c| c.is_alphanumeric() && c != 'ー')
            && signs::normalized(&w.surface) != signs::normalized(&w.reading)
    };
    for i in 0..segments.len() {
        if is_emoji(&segments[i]) || is_chosen(&segments[i]) {
            out.push((reading_at[i], reading_at[i + 1], segments[i].surface.clone(), POS_NONE));
        }
        for k in 1..=MAX_RUN {
            if i + k > segments.len() || is_emoji(&segments[i + k - 1]) {
                break;
            }
            let (o1, o2, r1, r2) = (surface_at[i], surface_at[i + k], reading_at[i], reading_at[i + k]);
            if o2 - o1 > MAX_SURFACE || r2 - r1 > MAX_READING || o2 <= o1 || r2 <= r1 {
                break;
            }
            let run = &segments[i..i + k];
            let Some(pos) = run.iter().map(|w| w.pos).find(|&p| p != POS_NONE) else { continue };
            let surface: String = run.iter().map(|w| w.surface.as_str()).collect();
            // (export_hist.py does not take `is_other_kanji` for a kanji. Here the user may have chosen one by itself,
            // among the `single_kanji`.)
            let one = |c| is_kanji(c) || is_other_kanji(c) || is_katakana(c);
            if !surface.chars().any(one) && surface.chars().count() < 2 {
                continue;
            }
            out.push((r1, r2, surface, pos));
        }
    }
    out
}

// ----------------------------------------------------------------------------
// The history

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    count: u32,
    /// The sentence it was last typed in.
    last: u64,
    pos: u8,
    left: String,
    right: String,
    /// When it was added (the stream's insertion order).
    seq: u64,
}

/// What the user typed, as export_hist.py's stream of one writer: (reading, surface) with a count, the sentence it was
/// last typed in, a part of speech and the reading around it.
#[derive(Debug, Clone)]
pub struct InputHistory {
    entries: FxHashMap<(String, String), Entry>,
    /// Each reading's surfaces.
    by_reading: FxHashMap<String, Vec<String>>,
    /// The sentences recorded so far (the next one's number).
    sentence: u64,
    next_seq: u64,
    capacity: usize,
}

impl Default for InputHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl InputHistory {
    pub fn new() -> InputHistory {
        InputHistory {
            entries: FxHashMap::default(), by_reading: FxHashMap::default(), sentence: 0, next_seq: 0, capacity: CAPACITY,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The sentences recorded so far.
    pub fn sentences(&self) -> u64 {
        self.sentence
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The items kept (at least 1); over 1.25 × this many, the least recent go.
    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity.max(1);
        self.prune();
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        *self = InputHistory { capacity: self.capacity, ..InputHistory::new() };
    }

    /// Records one sentence: the words of a commit's segments (`words`), each one more time typed, in this sentence,
    /// with the reading around it.
    pub fn record(&mut self, segments: &[Written]) {
        let reading: Vec<char> = segments.iter().flat_map(|w| w.reading.chars()).map(kata_to_hira).collect();
        let unstorable = |text: &str| text.chars().any(|c| c == '\t' || c == '\n' || c == '\r');
        for (r1, r2, surface, pos) in words(segments) {
            let word: String = reading[r1..r2].iter().collect();
            if unstorable(&word) || unstorable(&surface) {
                continue;
            }
            let left: String = reading[r1.saturating_sub(CONTEXT_CHARS)..r1].iter().collect();
            let right: String = reading[r2..(r2 + CONTEXT_CHARS).min(reading.len())].iter().collect();
            self.add(word, surface, pos, left, right);
        }
        self.sentence += 1;
        self.prune();
    }

    fn add(&mut self, reading: String, surface: String, pos: u8, left: String, right: String) {
        let key = (reading, surface);
        if !self.entries.contains_key(&key) {
            self.by_reading.entry(key.0.clone()).or_default().push(key.1.clone());
            let seq = self.next_seq;
            self.next_seq += 1;
            self.entries.insert(key.clone(), Entry { count: 0, last: 0, pos, left: String::new(), right: String::new(), seq });
        }
        let entry = self.entries.get_mut(&key).unwrap();
        entry.count = entry.count.saturating_add(1);
        // A sign may be registered as a word later, or no longer be one. Any other word keeps its first time's.
        if (entry.pos == POS_NONE) != (pos == POS_NONE) {
            entry.pos = pos;
        }
        entry.last = self.sentence;
        entry.left = left;
        entry.right = right;
    }

    /// Over 1.25 × the capacity, the least recently typed go (the oldest added first among equals), down to it.
    fn prune(&mut self) {
        if self.entries.len() * 4 <= self.capacity * 5 {
            return;
        }
        let mut order: Vec<(u64, u64, (String, String))> =
            self.entries.iter().map(|(k, e)| (e.last, e.seq, k.clone())).collect();
        order.sort_unstable_by_key(|&(last, seq, _)| (last, seq));
        let drop = self.entries.len() - self.capacity;
        for (_, _, key) in order.into_iter().take(drop) {
            self.entries.remove(&key);
            if let Some(surfaces) = self.by_reading.get_mut(&key.0) {
                surfaces.retain(|s| *s != key.1);
                if surfaces.is_empty() {
                    self.by_reading.remove(&key.0);
                }
            }
        }
    }

    /// The items with a part of speech (no signs) whose reading (2 to 16 characters) occurs in `reading` (hiragana or
    /// katakana): the longest first, then the most recent, at most `limit`. Among equals, the earlier in `reading`, then the earlier added (Python's
    /// set order, which export_hist.py leaves them in, is arbitrary).
    pub fn recall(&self, reading: &str, limit: usize) -> Vec<Item> {
        let reading: Vec<char> = reading.chars().map(kata_to_hira).collect();
        let n = reading.len();
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut found: Vec<(usize, u64, usize, u64, String, &str, &Entry)> = Vec::new();
        for i in 0..n {
            for j in i + MIN_READING..=n.min(i + MAX_READING) {
                let sub: String = reading[i..j].iter().collect();
                if !seen.insert(sub.clone()) {
                    continue;
                }
                for surface in self.by_reading.get(&sub).into_iter().flatten() {
                    let entry = &self.entries[&(sub.clone(), surface.clone())];
                    if entry.pos == POS_NONE {
                        continue;
                    }
                    found.push((j - i, entry.last, i, entry.seq, sub.clone(), surface, entry));
                }
            }
        }
        found.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
        found.truncate(limit);
        found.into_iter().map(|(_, _, _, _, reading, surface, e)| Item {
            reading, surface: surface.to_string(), count: e.count as i64, age: self.sentence as i64 - 1 - e.last as i64,
            pos: e.pos as i64, left: e.left.clone(), right: e.right.clone(),
        }).collect()
    }

    /// What `reading` (hiragana) was typed as, the latest first.
    pub fn surfaces(&self, reading: &str) -> Vec<&str> {
        let mut found: Vec<(&str, &Entry)> = self.by_reading.get(reading).into_iter().flatten()
            .map(|surface| (surface.as_str(), &self.entries[&(reading.to_string(), surface.clone())]))
            .collect();
        found.sort_unstable_by_key(|(_, entry)| std::cmp::Reverse((entry.last, entry.seq)));
        found.into_iter().map(|(surface, _)| surface).collect()
    }

    /// Every item as `recall` gives them (age from now), the oldest added first: for listing and checks.
    pub fn items(&self) -> Vec<Item> {
        let mut all: Vec<(&(String, String), &Entry)> = self.entries.iter().collect();
        all.sort_unstable_by_key(|(_, e)| e.seq);
        all.into_iter().map(|((reading, surface), e)| Item {
            reading: reading.clone(), surface: surface.clone(), count: e.count as i64,
            age: self.sentence as i64 - 1 - e.last as i64, pos: e.pos as i64, left: e.left.clone(), right: e.right.clone(),
        }).collect()
    }

    // ------------------------------------------------------------------------
    // The file

    pub fn to_tsv(&self) -> String {
        let mut out = format!("{FORMAT}\t{}\n# reading\tsurface\tcount\tlast typed (sentence)\tpart of speech\tbefore\tafter\n",
                              self.sentence);
        let mut all: Vec<(&(String, String), &Entry)> = self.entries.iter().collect();
        all.sort_unstable_by_key(|(_, e)| e.seq);
        for ((reading, surface), e) in all {
            out.push_str(&format!("{reading}\t{surface}\t{}\t{}\t{}\t{}\t{}\n", e.count, e.last, e.pos, e.left, e.right));
        }
        out
    }

    /// Reads `to_tsv`'s text (`path` names it in errors).
    pub fn parse(text: &str, path: &Path) -> Result<InputHistory> {
        let mut lines = text.lines().enumerate();
        let header = lines.next().map(|(_, l)| l.trim_end_matches('\r')).unwrap_or("");
        let sentence = header.strip_prefix(FORMAT).and_then(|rest| rest.strip_prefix('\t'))
            .and_then(|n| n.parse::<u64>().ok())
            .ok_or_else(|| Error::format(path, format!("line 1: not \"{FORMAT}<TAB>sentences\"")))?;
        let mut history = InputHistory { sentence, ..InputHistory::new() };
        for (number, line) in lines {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |what: &str| Error::format(path, format!("line {}: {what}", number + 1));
            let fields: Vec<&str> = line.split('\t').collect();
            let [reading, surface, count, last, pos, left, right] = fields.as_slice() else {
                return Err(bad("reading TAB surface TAB count TAB last typed TAB part of speech TAB before TAB after"));
            };
            let count: u32 = count.parse().map_err(|_| bad("the count is not an integer"))?;
            let last: u64 = last.parse().map_err(|_| bad("the sentence last typed in is not an integer"))?;
            let pos: u8 = pos.parse().map_err(|_| bad("the part of speech is not an integer"))?;
            if count == 0 || last >= sentence || pos as usize >= HISTORY_BUCKETS[2] {
                return Err(bad("a count of 0, a sentence after the last one, or an unknown part of speech"));
            }
            let reading: String = reading.chars().map(kata_to_hira).collect();
            if reading.is_empty() || surface.is_empty() || left.chars().count() > CONTEXT_CHARS
                || right.chars().count() > CONTEXT_CHARS {
                return Err(bad("an empty reading or surface, or a context over the characters kept"));
            }
            let key = (reading, surface.to_string());
            if history.entries.contains_key(&key) {
                return Err(bad("the same reading and surface twice"));
            }
            history.by_reading.entry(key.0.clone()).or_default().push(key.1.clone());
            let seq = history.next_seq;
            history.next_seq += 1;
            history.entries.insert(key, Entry {
                count, last, pos, left: left.chars().map(kata_to_hira).collect(),
                right: right.chars().map(kata_to_hira).collect(), seq,
            });
        }
        history.prune();
        Ok(history)
    }

    pub fn load(path: &Path) -> Result<InputHistory> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
        Self::parse(&text, path)
    }

    /// Writes the file whole or not at all (a temporary file beside it, renamed over it).
    pub fn save(&self, path: &Path) -> Result<()> {
        let io = |source| Error::Io { path: path.into(), source };
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(format!(".{}.tmp", std::process::id()));
        let temporary = std::path::PathBuf::from(temporary);
        std::fs::write(&temporary, self.to_tsv()).map_err(io)?;
        std::fs::rename(&temporary, path).map_err(|e| {
            let _ = std::fs::remove_file(&temporary);
            io(e)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::make_inputs;
    use crate::lexicon::KIND_DICT;

    fn edge(start: u16, end: u16, surface: &str) -> Edge {
        Edge { start, end, surface: surface.into(), kinds: KIND_DICT, mozc_rank: 0, mozc_cost: 3000, sudachi_rank: 255,
               sudachi_cost: -1 }
    }

    fn item(reading: &str, surface: &str, count: i64, age: i64, pos: i64, left: &str, right: &str) -> Item {
        Item { reading: reading.into(), surface: surface.into(), count, age, pos, left: left.into(), right: right.into() }
    }

    /// The buckets of the edge (start, end, surface).
    fn row(features: &[u8], edges: &[Edge], start: u16, end: u16, surface: &str) -> Vec<u8> {
        let e = edges.iter().position(|e| (e.start, e.end, e.surface.as_str()) == (start, end, surface)).unwrap();
        features[e * HISTORY_FEATURES..(e + 1) * HISTORY_FEATURES].to_vec()
    }

    /// きしゃのきしゃ with its homophones and の.
    fn kisha() -> (Vocab, Vec<Edge>) {
        let chars: Vec<String> = "きしゃの記者汽車帰社".chars().map(String::from).collect();
        let edges = vec![edge(0, 3, "記者"), edge(0, 3, "汽車"), edge(0, 3, "帰社"), edge(3, 4, "の"), edge(4, 7, "記者"),
                         edge(4, 7, "汽車"), edge(4, 7, "帰社")];
        (Vocab::from_chars(&chars), edges)
    }

    #[test]
    fn history_buckets_match_spec() {
        // Sample sentence: {"input": "キシャノキシャ", "output": "記者の汽車", "hist": [["キシャ", "記者", 2, 0, 2, "", "ノ"], ["きしゃ", "帰社", 1, 5, 3, "", ""]]}
        let (vocab, edges) = kisha();
        let inputs = make_inputs(&vocab, "", "きしゃのきしゃ", &edges);
        let items = [item("キシャ", "記者", 2, 0, 2, "", "ノ"), item("きしゃ", "帰社", 1, 5, 3, "", "")];
        let f = features(&vocab, &items, &inputs, &edges);
        assert_eq!(f.len(), edges.len() * HISTORY_FEATURES);
        // count 2 -> 2, age 0 -> 1, noun 2, "ノ" after it agrees (1 character -> 1); the other surface 帰社 (its reading
        // in hiragana, the first in katakana: both match): count 1 -> 1, age 5 -> 3, part of speech 3
        assert_eq!(row(&f, &edges, 0, 3, "記者"), [2, 1, 2, 1, 1, 3, 3]);
        // 汽車 has no item; the others (記者 x2, 帰社 x1) count 3 -> 3, the youngest (age 0) is 記者's
        assert_eq!(row(&f, &edges, 0, 3, "汽車"), [0, 0, 0, 0, 3, 1, 2]);
        // at the end: no reading after it, and before it "の" where the item has none
        assert_eq!(row(&f, &edges, 4, 7, "記者"), [2, 1, 2, 0, 1, 3, 3]);
        // the edges of another reading have no item
        assert_eq!(row(&f, &edges, 3, 4, "の"), [0; HISTORY_FEATURES]);
        // no items: nothing
        assert!(features(&vocab, &[], &inputs, &edges).is_empty());
    }

    #[test]
    fn history_buckets_handle_edge_cases() {
        let (vocab, edges) = kisha();
        let inputs = make_inputs(&vocab, "", "きしゃのきしゃ", &edges);
        let bucket = |items: &[Item], start, end, surface| row(&features(&vocab, items, &inputs, &edges), &edges, start, end, surface);
        // counts add up, each at least 1; the youngest gives the age and the part of speech
        assert_eq!(bucket(&[item("きしゃ", "記者", 0, 40, 1, "", ""), item("きしゃ", "記者", 3, 2, 4, "", "")], 0, 3, "記者"),
                   [3, 2, 4, 0, 0, 0, 0]);
        assert_eq!(bucket(&[item("きしゃ", "記者", 9, 101, 1, "", "")], 0, 3, "記者"), [4, 6, 1, 0, 0, 0, 0]);
        assert_eq!(bucket(&[item("きしゃ", "記者", 10, 31, 1, "", "")], 0, 3, "記者"), [5, 5, 1, 0, 0, 0, 0]);
        // the context: outward from the edge, up to 3 a side, stopping at the first difference; the best item's
        assert_eq!(bucket(&[item("きしゃ", "記者", 1, 0, 2, "しゃの", "")], 4, 7, "記者"), [1, 1, 2, 2, 0, 0, 0]);
        assert_eq!(bucket(&[item("きしゃ", "記者", 1, 0, 2, "きゃの", ""), item("きしゃ", "記者", 1, 9, 2, "の", "のき")], 4, 7, "記者"),
                   [2, 1, 2, 1, 0, 0, 0]);
        assert_eq!(bucket(&[item("きしゃ", "記者", 1, 0, 2, "", "のきし")], 0, 3, "記者"), [1, 1, 2, 2, 0, 0, 0]);
        // a part of speech out of range is clamped; an empty reading is no item
        assert_eq!(bucket(&[item("きしゃ", "記者", 1, 0, 9, "", ""), item("", "記者", 5, 0, 1, "", "")], 0, 3, "記者"),
                   [1, 1, 4, 0, 0, 0, 0]);
        // a reading the lattice does not have (another span) matches nothing
        assert!(features(&vocab, &[item("しゃの", "車の", 1, 0, 2, "", "")], &inputs, &edges).is_empty());
    }

    #[test]
    fn items_are_parsed_from_json_hist() {
        let items = items_from_json(r#"[["キシャ", "記者", 2, 0, 2, "", "ノ"], ["きしゃ", "帰社", 1.0, 5, 3, null, 7],
            ["きしゃ", "汽車", 1, 5], ["きしゃ", 3, 1, 5, 3, "", ""], ["きしゃ", "汽車", "1", 5, 3, "", ""],
            ["きしゃ", "汽車", 1.5, 5, 3, "", ""], "きしゃ", ["きしゃ", "喜捨", 1, 2, 4, "", "", "more"]]"#).unwrap();
        assert_eq!(items, [item("キシャ", "記者", 2, 0, 2, "", "ノ"), item("きしゃ", "帰社", 1, 5, 3, "", ""),
                           item("きしゃ", "喜捨", 1, 2, 4, "", "")]);
        assert!(items_from_json("{}").is_err() && items_from_json("[").is_err());
        assert!(items_from_json("[]").unwrap().is_empty());
    }

    #[test]
    fn readings_compare_as_the_vocabularys_ids() {
        // Out-of-vocabulary characters map to <unk> consistently.
        let chars: Vec<String> = "か".chars().map(String::from).collect();
        let vocab = Vocab::from_chars(&chars);
        let edges = vec![edge(0, 2, "火具")];
        let inputs = make_inputs(&vocab, "", "かぐ", &edges);
        assert_eq!(row(&features(&vocab, &[item("かみ", "火具", 1, 0, 2, "", "")], &inputs, &edges), &edges, 0, 2, "火具"),
                   [1, 1, 2, 0, 0, 0, 0]);
    }

    #[test]
    fn parts_of_speech_are_guessed_from_the_surface() {
        let pos = |s: &str| part_of_speech(s, None);
        assert_eq!([pos("天気"), pos("東京"), pos("ミツメ"), pos("GitHub"), pos("2024")], [POS_NOUN; 5]);
        assert_eq!([pos("書い"), pos("美しい"), pos("静か"), pos("する"), pos("いい")], [POS_VERB; 5]);
        assert_eq!([pos("お茶"), pos("ご飯"), pos("とても"), pos("ありがとう")], [POS_OTHER; 4]);
        assert_eq!([pos("は"), pos("を"), pos("です"), pos("ません"), pos("さん"), pos("。"), pos("（")], [POS_NONE; 7]);
        assert_eq!(pos("これ"), POS_NOUN);
        assert_eq!(part_of_speech("中澤", Some(Kind::Surname)), POS_PROPER_NOUN);
        assert_eq!(part_of_speech("はろー", Some(Kind::Phrase)), POS_OTHER);
        assert_eq!(part_of_speech("違く", Some(Kind::Adjective)), POS_VERB);
    }

    #[test]
    fn katakana_passthroughs_are_one_noun() {
        let segments = [("み", "ミ"), ("つ", "ツ"), ("ー", "ー"), ("め", "メ"), ("を", "を"), ("つかう", "使う"), ("ー", "ー"),
                        ("え", "エ")];
        let got: Vec<(String, String, u8)> =
            written(segments, |_, _| None).into_iter().map(|w| (w.reading, w.surface, w.pos)).collect();
        let expected: Vec<(String, String, u8)> = [("みつーめ", "ミツーメ", POS_NOUN), ("を", "を", POS_NONE),
            ("つかう", "使う", POS_VERB), ("ー", "ー", POS_NONE), ("え", "エ", POS_NOUN)]
            .iter().map(|&(r, s, p)| (r.to_string(), s.to_string(), p)).collect();
        assert_eq!(got, expected);
        // a registered word's kind
        let got = written([("なかざわ", "中澤")], |r, s| ((r, s) == ("なかざわ", "中澤")).then_some(Kind::Surname));
        assert_eq!(got[0].pos, POS_PROPER_NOUN);
    }

    fn segments(list: &[(&str, &str)]) -> Vec<Written> {
        written(list.iter().copied(), |_, _| None)
    }

    fn spans(list: &[(usize, usize, &str, u8)]) -> Vec<(usize, usize, String, u8)> {
        list.iter().map(|&(a, b, s, p)| (a, b, s.to_string(), p)).collect()
    }

    #[test]
    fn words_are_segments_and_runs_of_two_or_three_with_a_content_word() {
        // 今日|は|いい|天気|です: は alone and です alone have no content word
        let s = segments(&[("きょう", "今日"), ("は", "は"), ("いい", "いい"), ("てんき", "天気"), ("です", "です")]);
        assert_eq!(words(&s), spans(&[
            (0, 3, "今日", POS_NOUN), (0, 4, "今日は", POS_NOUN), (0, 6, "今日はいい", POS_NOUN),
            (3, 6, "はいい", POS_VERB), (3, 9, "はいい天気", POS_VERB),
            (4, 6, "いい", POS_VERB), (4, 9, "いい天気", POS_VERB), (4, 11, "いい天気です", POS_VERB),
            (6, 9, "天気", POS_NOUN), (6, 11, "天気です", POS_NOUN),
        ]));
        // one character that is neither kanji nor katakana is no word; one kanji or katakana is
        let s = segments(&[("め", "目"), ("を", "を"), ("あ", "あ"), ("え", "エ")]);
        let got: Vec<String> = words(&s).into_iter().map(|w| w.2).collect();
        assert_eq!(got, ["目", "目を", "目をあ", "をあエ", "あエ", "エ"]);
        // runs stop past 12 characters of surface or 16 of reading
        let s = segments(&[("あいうえおかきく", "亜伊宇絵尾加木区"), ("けこさしすせそた", "毛子佐詩巣背曽田")]);
        let got: Vec<String> = words(&s).into_iter().map(|w| w.2).collect();
        assert_eq!(got, ["亜伊宇絵尾加木区", "毛子佐詩巣背曽田"]);
    }

    #[test]
    fn the_history_records_and_recalls_as_export_hist_does() {
        let mut h = InputHistory::new();
        // sentence 0: 記者|の|汽車
        h.record(&segments(&[("きしゃ", "記者"), ("の", "の"), ("きしゃ", "汽車")]));
        // sentence 1: 汽車|が|来る
        h.record(&segments(&[("きしゃ", "汽車"), ("が", "が"), ("くる", "来る")]));
        assert_eq!(h.sentences(), 2);
        let got: Vec<(String, String, i64, i64, i64, String, String)> = h.recall("キシャガクル", MAX_ITEMS).into_iter()
            .map(|i| (i.reading, i.surface, i.count, i.age, i.pos, i.left, i.right)).collect();
        let expected: Vec<(String, String, i64, i64, i64, String, String)> = [
            // the longest first, then the most recent; among equals the earlier in the reading
            ("きしゃがくる", "汽車が来る", 1, 0, 2, "", ""),
            ("きしゃが", "汽車が", 1, 0, 2, "", "くる"),
            ("きしゃ", "汽車", 2, 0, 2, "", "がくる"),
            ("がくる", "が来る", 1, 0, 3, "きしゃ", ""),
            ("きしゃ", "記者", 1, 1, 2, "", "のきし"),
            ("くる", "来る", 1, 0, 3, "しゃが", ""),
        ].iter().map(|&(r, s, c, a, p, l, rr)| (r.into(), s.into(), c, a, p, l.into(), rr.into())).collect();
        assert_eq!(got, expected);
        // the limit
        assert_eq!(h.recall("きしゃがくる", 2).len(), 2);
        // a reading of one character is kept but never recalled
        let mut h = InputHistory::new();
        h.record(&segments(&[("め", "目")]));
        assert_eq!(h.len(), 1);
        assert!(h.recall("め", MAX_ITEMS).is_empty());
        // a sentence without words still counts
        h.record(&segments(&[("。", "。")]));
        assert_eq!((h.sentences(), h.len()), (2, 1));
        assert_eq!(h.items()[0].age, 1);
    }

    #[test]
    fn the_surfaces_of_a_reading_are_the_latest_first() {
        let mut h = InputHistory::new();
        // (a kanji by itself is a word, whichever block of Unicode has it; a kana or a sign is not)
        for (r, s) in [("さき", "崎"), ("さき", "﨑"), ("しつ", "𠮟"), ("さき", "先"), ("さき", "﨑"), ("き", "き"), ("。", "。")] {
            h.record(&segments(&[(r, s)]));
        }
        assert_eq!(h.surfaces("さき"), ["﨑", "先", "崎"]);
        assert_eq!(h.surfaces("しつ"), ["𠮟"]);
        assert!(h.surfaces("き").is_empty() && h.surfaces("。").is_empty() && h.surfaces("さ").is_empty());
    }

    #[test]
    fn a_sign_is_kept_for_its_reading_alone() {
        let mut h = InputHistory::new();
        h.record(&segments(&[("すし", "寿司"), ("すし", "🍣"), ("を", "を"), ("たべる", "食べる"), ("いち", "1️⃣")]));
        assert_eq!(h.surfaces("すし"), ["🍣", "寿司"]);
        assert_eq!(h.surfaces("いち"), ["1️⃣"]);
        // in no run with what is around it, and never recalled
        let kept: Vec<String> = h.items().into_iter().map(|i| i.surface).collect();
        assert_eq!(kept, ["寿司", "🍣", "を食べる", "食べる", "1️⃣"]);
        let recalled: Vec<String> = h.recall("すしすしをたべるいち", MAX_ITEMS).into_iter().map(|i| i.surface).collect();
        assert_eq!(recalled, ["を食べる", "食べる", "寿司"]);
        // ❤ is in no table (❤️ is), and 、 is what one typed
        h.record(&segments(&[("はーと", "❤"), ("、", "、")]));
        assert!(h.surfaces("はーと").is_empty() && h.surfaces("、").is_empty());
        // ² is not, though 2 is no word either
        h.record(&segments(&[("2", "²"), ("ー", "−"), ("²", "²")]));
        assert!(h.surfaces("2") == ["²"] && h.surfaces("ー").is_empty() && h.surfaces("²").is_empty());
        // other signs too, in the runs they were always in
        h.record(&segments(&[("みぎ", "右"), ("やじるし", "→"), ("ひだり", "左"), ("にじょう", "²")]));
        assert_eq!((h.surfaces("やじるし"), h.surfaces("にじょう")), (vec!["→"], vec!["²"]));
        assert!(h.recall("やじるし", MAX_ITEMS).is_empty());
        assert_eq!(h.surfaces("みぎやじるしひだり"), ["右→左"]);
        let back = InputHistory::parse(&h.to_tsv(), Path::new("x")).unwrap();
        assert_eq!(back.surfaces("すし"), ["🍣", "寿司"]);
        assert_eq!(back.recall("すし", MAX_ITEMS), h.recall("すし", MAX_ITEMS));
    }

    #[test]
    fn an_emoji_is_recalled_only_as_a_registered_word() {
        let mut h = InputHistory::new();
        for (pos, recalled) in [(POS_NONE, false), (POS_NOUN, true), (POS_NONE, false)] {
            let mut written = segments(&[("はーと", "❤️")]);
            written[0].pos = pos;
            h.record(&written);
            assert_eq!(h.surfaces("はーと"), ["❤️"]);
            assert_eq!(!h.recall("はーと", MAX_ITEMS).is_empty(), recalled);
        }
    }

    #[test]
    fn over_the_capacity_the_least_recent_go() {
        let mut h = InputHistory::new();
        h.set_capacity(4);
        // 5 items: not over 1.25 × 4
        for (r, s) in [("いち", "一"), ("に", "二"), ("さん", "三"), ("よん", "四"), ("ご", "五")] {
            h.record(&segments(&[(r, s)]));
        }
        assert_eq!(h.len(), 5);
        // typing the first again keeps it; the sixth item goes over: the two least recent go
        h.record(&segments(&[("いち", "一")]));
        h.record(&segments(&[("ろく", "六")]));
        let kept: Vec<String> = h.items().into_iter().map(|i| i.surface).collect();
        assert_eq!(kept, ["一", "四", "五", "六"]);
    }

    #[test]
    fn the_file_keeps_everything() {
        let mut h = InputHistory::new();
        h.record(&segments(&[("きしゃ", "記者"), ("の", "の"), ("きしゃ", "汽車")]));
        h.record(&segments(&[("みつめ", "ミツメ"), ("を", "を"), ("つかう", "使う")]));
        let text = h.to_tsv();
        assert!(text.starts_with("# mitsume input history 1\t2\n"), "{text}");
        let back = InputHistory::parse(&text, Path::new("x")).unwrap();
        assert_eq!(back.items(), h.items());
        assert_eq!(back.sentences(), 2);
        assert_eq!(back.recall("きしゃ", MAX_ITEMS), h.recall("きしゃ", MAX_ITEMS));
        // saved whole, read back
        let dir = std::env::temp_dir().join(format!("input_history_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("input_history.tsv");
        h.save(&path).unwrap();
        assert_eq!(InputHistory::load(&path).unwrap().items(), h.items());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        std::fs::remove_dir_all(&dir).unwrap();
        // errors name the line
        for bad in ["", "# mitsume history 1\n", "# mitsume input history 1\t2\nきしゃ\t記者\t1\t2\t2\t\t\n",
                    "# mitsume input history 1\t2\nきしゃ\t記者\t0\t1\t2\t\t\n", "# mitsume input history 1\t2\nきしゃ\t記者\t1\n",
                    "# mitsume input history 1\t2\nきしゃ\t記者\t1\t1\t2\t\t\nきしゃ\t記者\t1\t1\t2\t\t\n"] {
            assert!(InputHistory::parse(bad, Path::new("x")).is_err(), "{bad:?}");
        }
        let mut cleared = h.clone();
        cleared.clear();
        assert_eq!((cleared.len(), cleared.sentences()), (0, 0));
    }
}
