//! Confirmed commit history (確定の履歴): learns what the user commits without retraining so subsequent
//! conversions prefer the same spelling for the same reading, capturing the writer's orthography preferences
//! (kana vs. kanji variants, proper nouns, and number formatting) across a document.
//!
//! The history never changes the lattice or pruner's inputs: after pruner has scored every edge, the engine adds
//! each learned item's bonus to the scores of the edges that spell it (`History::bonuses`), as it adds the user
//! lexicon's. With nothing learned, or nothing matching, a conversion is exactly what it was. A committed spelling
//! came from the candidates, so the lattice spells it: by one edge of that surface, or by a run of edges inside the
//! span (one katakana passthrough per character for a word the dictionary lacks), which then share the bonus by
//! their reading lengths.
//!
//! What a commit teaches (`History::commit`): every committed segment, as an item (reading, surface), except a
//! one-character segment written as its own hiragana (particles); a run of one-character katakana segments is one
//! item (ウ|サ|ギ is ウサギ); a segment that is a whole number teaches the number's format for the counter after it
//! (年, 人, つ: the first character of the next segment), not the number itself, and so does a number with one of the
//! lattice's own counters (日, 人, つ: 24日, ２人, 一つ) for that counter. Committing a spelling halves the
//! other spellings of its reading (the writer switched). An item's bonus grows with how often it was committed, more
//! for a spelling the user chose over the first candidate (`Committed::chosen`) than for one kept as offered, decays
//! by half every `half_life_days`, and is halved for a reading of one or two characters. It is weighted by what it
//! competes with: against the other spellings of the span in the same script (`Class`: another kana spelling,
//! ウサギ / うさぎ; another kanji spelling, a name's 中澤 / 中沢; another case or width, HP / hp) it is strong, against a
//! spelling in another script (書き分け: できる / 出来る, ほう / 方, which writers vary by use) weak
//! (`HistoryScoring::mixed`): the item's spelling gets the weak bonus, and the same-script alternatives lose the rest
//! of the strong one. Numbers have their own weight. An item also keeps
//! the reading around it when last committed (`CONTEXT_CHARS` on each side, ^ and $ for the reading's ends): where the
//! reading around a match is the same, the bonus grows (`HistoryScoring::context`), as Mozc's segment history weighs
//! a choice in its context more. The same phrase typed again gets the user's spelling; the same word elsewhere, a
//! nudge.
//!
//! The file is TSV (`History::load` / `save`): reading, surface, class, count, times chosen, last committed (seconds
//! since 1970-01-01T00:00:00Z), the reading before and after it, after a header line naming the format. A number's
//! format has an empty reading, the counter as its surface (∅ for none), 数字:<format> as its class and no context.
//!
//! The setting of the character width (`CharWidth`, the user's: automatic, half-width, full-width) is applied here
//! too (`width_pairs`): under half- or full-width, of every two edges over the same span that differ only in width
//! (23 / ２３, A / Ａ, % / ％), the preferred one gets the better of their two scores and a margin; everything else
//! (kanji numerals, kana) is left to the model.

use std::path::Path;

use rustc_hash::FxHashMap;

use crate::error::{Error, Result};
use crate::lexicon::{kata_to_hira, Edge};
use crate::signs;

/// The first line of the file.
pub const FORMAT: &str = "# mitsume history 1";
/// The most items kept (`History::set_capacity`); the least recently committed go first.
pub const CAPACITY: usize = 10_000;
/// The most number formats kept.
pub const NUMBER_CAPACITY: usize = 1_000;
/// The longest reading of an item, in characters (longer segments are not learned).
pub const MAX_READING_CHARS: usize = 32;
/// The longest surface of an item, in characters.
pub const MAX_SURFACE_CHARS: usize = 64;
/// The counter of a number with none after it (the end of the reading, or a particle).
pub const NO_COUNTER: &str = "∅";
/// Hiragana that can be a counter (ひとつ's つ, 3か月's か); any other hiragana after a number is a particle.
const HIRAGANA_COUNTERS: &[char] = &['つ', 'か'];
/// The reading kept on each side of an item, in characters (with ^ and $ for the reading's ends).
pub const CONTEXT_CHARS: usize = 3;
/// The counters the lattice's rules write with their number as one edge (ついたち 1日, ふたり 2人, ひとつ 1つ): such an
/// edge's number has its format too.
const JOINED_COUNTERS: &[char] = &['日', '人', 'つ'];

/// How an item's bonus is weighted, from its surface (`Class::of`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Kana only (ウサギ / うさぎ, ぎりぎり, できる): the kana spelling of the span.
    Kana,
    /// Latin letters, or full-width letters, digits and symbols (HP / hp, ＨＪ / HJ, ％ / %).
    Latin,
    /// Anything else: kanji spellings (names, words written one way or another).
    Word,
}

impl Class {
    pub const ALL: [Class; 3] = [Class::Kana, Class::Latin, Class::Word];

    pub fn name(self) -> &'static str {
        match self {
            Class::Kana => "かな",
            Class::Latin => "英字",
            Class::Word => "語",
        }
    }

    pub fn parse(name: &str) -> Option<Class> {
        Class::ALL.into_iter().find(|c| c.name() == name)
    }

    /// The class of a surface: Latin if it has a printable ASCII or full-width ASCII character, kana if it is kana
    /// only (with ー and ・), else a word.
    pub fn of(surface: &str) -> Class {
        if surface.chars().any(|c| ('!'..='~').contains(&c) || ('！'..='～').contains(&c)) {
            Class::Latin
        } else if surface.chars().all(is_kana) {
            Class::Kana
        } else {
            Class::Word
        }
    }

    /// The class's number in the C interface (its place in `ALL`).
    pub fn index(self) -> u32 {
        Class::ALL.iter().position(|&c| c == self).unwrap() as u32
    }
}

fn is_kana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c) || ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー' || c == '・'
}

fn is_hiragana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

fn hira_to_kata(c: char) -> char {
    if is_hiragana(c) { char::from_u32(c as u32 + 0x60).unwrap() } else { c }
}

/// How a number is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumberFormat {
    /// 2023
    Half,
    /// ２０２３
    Full,
    /// 二千二十三
    Kanji,
    /// 2,023
    Comma,
}

impl NumberFormat {
    pub const ALL: [NumberFormat; 4] = [NumberFormat::Half, NumberFormat::Full, NumberFormat::Kanji, NumberFormat::Comma];

    pub fn name(self) -> &'static str {
        match self {
            NumberFormat::Half => "半角",
            NumberFormat::Full => "全角",
            NumberFormat::Kanji => "漢数字",
            NumberFormat::Comma => "桁区切り",
        }
    }

    pub fn parse(name: &str) -> Option<NumberFormat> {
        NumberFormat::ALL.into_iter().find(|f| f.name() == name)
    }

    pub fn index(self) -> u32 {
        NumberFormat::ALL.iter().position(|&f| f == self).unwrap() as u32
    }
}

const KANJI_NUMERALS: &str = "〇一二三四五六七八九十百千万億兆";

/// The format of a surface that is a whole number (digits with , or . between them, full-width digits with ，．, or
/// kanji numerals), else None.
pub fn number_format(surface: &str) -> Option<NumberFormat> {
    match split_number(surface) {
        Some((format, "")) => Some(format),
        _ => None,
    }
}

/// The number a surface starts with: its format and the rest of the surface (empty for a whole number). The number is
/// digits with , or . between them, full-width digits with ，．between them, or kanji numerals.
fn split_number(surface: &str) -> Option<(NumberFormat, &str)> {
    let first = surface.chars().next()?;
    let (digit, marks, format): (fn(char) -> bool, &[char], NumberFormat) = if first.is_ascii_digit() {
        (|c| c.is_ascii_digit(), &[',', '.'], NumberFormat::Half)
    } else if ('０'..='９').contains(&first) {
        (|c| ('０'..='９').contains(&c), &['，', '．'], NumberFormat::Full)
    } else if KANJI_NUMERALS.contains(first) {
        (|c| KANJI_NUMERALS.contains(c), &[], NumberFormat::Kanji)
    } else {
        return None;
    };
    // `end`: the byte after the last digit; a mark counts only between digits
    let (mut end, mut comma) = (0, false);
    let mut chars = surface.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if digit(c) {
            end = at + c.len_utf8();
        } else if marks.contains(&c) && chars.peek().is_some_and(|&(_, next)| digit(next)) {
            comma |= c == ',';
        } else {
            break;
        }
    }
    Some((if comma { NumberFormat::Comma } else { format }, &surface[end..]))
}

/// A number's format and the counter its own edge writes: (format, None) for a whole number, (format, the counter) for
/// a number with one of `JOINED_COUNTERS` (24日, ２人, 一つ), else None.
fn number_and_counter(surface: &str) -> Option<(NumberFormat, Option<char>)> {
    let (format, rest) = split_number(surface)?;
    let mut rest = rest.chars();
    match (rest.next(), rest.next()) {
        (None, _) => Some((format, None)),
        (Some(c), None) if JOINED_COUNTERS.contains(&c) => Some((format, Some(c))),
        _ => None,
    }
}

/// The counter a number before `next` (a surface) has: its first character, or `NO_COUNTER` for none or a particle.
fn counter_of(next: Option<&str>) -> String {
    match next.and_then(|s| s.chars().next()) {
        Some(c) if !is_hiragana(c) || HIRAGANA_COUNTERS.contains(&c) => c.to_string(),
        _ => NO_COUNTER.to_string(),
    }
}

/// The user's width for Latin letters, digits and symbols (`EngineConfig::char_width`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CharWidth {
    /// The model's, and the history's.
    #[default]
    Auto,
    Half,
    Full,
}

/// The half-width spelling of a surface with full-width ASCII characters (or the ideographic space), if it has any.
fn half_width(surface: &str) -> Option<String> {
    let mut changed = false;
    let half: String = surface.chars().map(|c| match c {
        '！'..='～' => {
            changed = true;
            char::from_u32(c as u32 - 0xFEE0).unwrap()
        }
        '\u{3000}' => {
            changed = true;
            ' '
        }
        c => c,
    }).collect();
    changed.then_some(half)
}

/// Under half- or full-width (`CharWidth`), the pairs (preferred, other) of edges over the same span whose surfaces
/// differ only in width; none under automatic.
pub fn width_pairs(edges: &[Edge], width: CharWidth) -> Vec<(u32, u32)> {
    if width == CharWidth::Auto {
        return Vec::new();
    }
    let index: FxHashMap<(u16, u16, &str), u32> =
        edges.iter().enumerate().map(|(i, e)| ((e.start, e.end, e.surface.as_str()), i as u32)).collect();
    let mut pairs = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        let Some(half) = half_width(&e.surface) else { continue };
        if let Some(&h) = index.get(&(e.start, e.end, half.as_str())) {
            pairs.push(if width == CharWidth::Full { (i as u32, h) } else { (h, i as u32) });
        }
    }
    pairs
}

/// The fixed weights of the learned items' bonuses (`History::bonuses`): settings, not learned. An item's strength
/// term is ln(1 + strength) (decayed, halved for a short reading, grown by its context); against the span's
/// spellings in the item's own script it counts its class's weight, against other scripts `mixed`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistoryScoring {
    /// The weight of each class (`Class`) against the other spellings of its own script, and of numbers' formats.
    pub kana: f32,
    pub latin: f32,
    pub word: f32,
    pub number: f32,
    /// The weight against spellings in another script (kana against kanji: 書き分け).
    pub mixed: f32,
    /// How much a commit that kept the first candidate counts, against one where the user chose the spelling: the
    /// strength is (times chosen) + `default` × (times kept).
    pub default: f32,
    /// The fraction of the bonus for a reading of one or two characters (short readings match everywhere).
    pub short: f32,
    /// The bonus halves every `half_life_days` since the item was last committed (0 or less: no decay).
    pub half_life_days: f32,
    /// Where the reading around a match is the one the item was last committed in, the bonus is multiplied by
    /// 1 + `context` × the share of the 2 × `CONTEXT_CHARS` characters around it that are the same.
    pub context: f32,
    /// The most strength counted (0 or less: no limit): a spelling committed a thousand times is no surer than one
    /// committed a few times, and a counter's number format is committed far more often than any word.
    pub cap: f32,
    /// The most the commits kept as offered add to the strength (0 or less: no limit): a frequent word the model
    /// already writes so is committed over and over, which says little about the next time it would write it
    /// otherwise.
    pub kept_cap: f32,
}

/// Tuned via document-level sequential commit simulation while constraining regression on unrelated inputs.
impl Default for HistoryScoring {
    fn default() -> Self {
        HistoryScoring {
            kana: 2.0, latin: 2.0, word: 2.0, number: 1.0, mixed: 0.6, default: 0.3, short: 0.5, half_life_days: 30.0,
            context: 6.0, cap: 7.0, kept_cap: 0.5,
        }
    }
}

impl HistoryScoring {
    /// Every weight 0: the history changes nothing.
    pub const OFF: HistoryScoring = HistoryScoring {
        kana: 0.0, latin: 0.0, word: 0.0, number: 0.0, mixed: 0.0, default: 0.0, short: 0.0, half_life_days: 0.0,
        context: 0.0, cap: 0.0, kept_cap: 0.0,
    };

    fn weight(&self, class: Class) -> f32 {
        match class {
            Class::Kana => self.kana,
            Class::Latin => self.latin,
            Class::Word => self.word,
        }
    }

    /// weight × ln(1 + chosen + default × kept), decayed since `last`.
    fn strength_bonus(&self, weight: f32, count: u32, chosen: u32, last: u64, now: u64) -> f32 {
        if weight == 0.0 {
            return 0.0;
        }
        let kept = count.saturating_sub(chosen);
        let mut kept_strength = self.default as f64 * kept as f64;
        if self.kept_cap > 0.0 {
            kept_strength = kept_strength.min(self.kept_cap as f64);
        }
        let mut strength = chosen as f64 + kept_strength;
        if strength <= 0.0 {
            return 0.0;
        }
        if self.cap > 0.0 {
            strength = strength.min(self.cap as f64);
        }
        let decay = if self.half_life_days > 0.0 {
            let days = now.saturating_sub(last) as f64 / 86_400.0;
            0.5f64.powf(days / self.half_life_days as f64)
        } else {
            1.0
        };
        (weight as f64 * (1.0 + strength).ln() * decay) as f32
    }
}

/// One learned spelling of a reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Learned {
    /// Hiragana (the lattice's reading of the span).
    pub reading: String,
    pub surface: String,
    /// Always `Class::of(surface)`.
    pub class: Class,
    /// How often it was committed.
    pub count: u32,
    /// How many of those commits chose it over the first candidate.
    pub chosen: u32,
    /// When it was last committed, in seconds since 1970-01-01T00:00:00Z.
    pub last: u64,
    /// The reading before and after it then (`CONTEXT_CHARS` characters each at most; ^ and $ for the reading's
    /// ends).
    pub left: String,
    pub right: String,
}

/// The reading's `CONTEXT_CHARS` characters before position `at` (^ for its start, when within reach).
fn context_before(reading: &[char], at: usize) -> String {
    let from = at.saturating_sub(CONTEXT_CHARS);
    let mut out = String::new();
    if at < CONTEXT_CHARS {
        out.push('^');
    }
    out.extend(&reading[from..at]);
    let skip = out.chars().count().saturating_sub(CONTEXT_CHARS);
    out.chars().skip(skip).collect()
}

/// The reading's `CONTEXT_CHARS` characters after position `at` ($ for its end, when within reach).
fn context_after(reading: &[char], at: usize) -> String {
    let to = (at + CONTEXT_CHARS).min(reading.len());
    let mut out: String = reading[at..to].iter().collect();
    if to - at < CONTEXT_CHARS {
        out.push('$');
    }
    out.chars().take(CONTEXT_CHARS).collect()
}

/// The share of the context around [s, t) of `reading` that is the item's: matching characters outward from the
/// span on each side, over 2 × `CONTEXT_CHARS`.
fn context_share(item: &Learned, reading: &[char], s: usize, t: usize) -> f32 {
    // outward from the span, as `context_before` / `context_after` keep them (^ and $ at the reading's ends)
    let n = reading.len();
    let before = (0..CONTEXT_CHARS).map_while(|k| match k.cmp(&s) {
        std::cmp::Ordering::Less => Some(reading[s - 1 - k]),
        std::cmp::Ordering::Equal => Some('^'),
        std::cmp::Ordering::Greater => None,
    });
    let after = (0..CONTEXT_CHARS).map_while(|k| match (t + k).cmp(&n) {
        std::cmp::Ordering::Less => Some(reading[t + k]),
        std::cmp::Ordering::Equal => Some('$'),
        std::cmp::Ordering::Greater => None,
    });
    let left = before.zip(item.left.chars().rev()).take_while(|(a, b)| a == b).count();
    let right = after.zip(item.right.chars()).take_while(|(a, b)| a == b).count();
    (left + right) as f32 / (2 * CONTEXT_CHARS) as f32
}

/// One learned format of numbers before a counter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumberStyle {
    /// The counter's first character (年, 人, つ), or `NO_COUNTER`.
    pub counter: String,
    pub format: NumberFormat,
    pub count: u32,
    pub chosen: u32,
    pub last: u64,
}

/// One committed segment: reading positions [start, end) spelled `surface`, and whether the user chose that spelling
/// over the engine's first candidate (false: the first candidate already spelled the span so).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Committed {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    pub chosen: bool,
}

/// What the user committed, indexed for conversions.
#[derive(Debug, Clone)]
pub struct History {
    items: Vec<Learned>,
    numbers: Vec<NumberStyle>,
    capacity: usize,
    number_capacity: usize,
    /// reading -> items
    by_reading: FxHashMap<String, Vec<u32>>,
    /// every prefix of every reading, with how many readings have it: a span stops growing when it is none
    prefixes: FxHashMap<String, u32>,
    /// the longest reading, at least (removals leave it as it was)
    max_reading: usize,
    /// counter -> number formats
    by_counter: FxHashMap<String, Vec<u32>>,
}

impl Default for History {
    fn default() -> Self {
        History::new()
    }
}

impl History {
    pub fn new() -> History {
        History {
            items: Vec::new(), numbers: Vec::new(), capacity: CAPACITY, number_capacity: NUMBER_CAPACITY,
            by_reading: FxHashMap::default(), prefixes: FxHashMap::default(), max_reading: 0,
            by_counter: FxHashMap::default(),
        }
    }

    /// The learned spellings, in no particular order (`by_time` orders them).
    pub fn items(&self) -> &[Learned] {
        &self.items
    }

    /// Learned multi-character non-hiragana spellings (proper nouns, fandom compounds, abbreviations) whose
    /// reading matches a span `[start, end)` in `reading` (hiragana). Requires either an explicit user choice
    /// (`chosen > 0`) or repeated confirmation (`count >= 2`) so accidental one-off misconversions are never
    /// injected as dynamic lattice edges. Never one of the `signs` (🍣 for すし, in a file written before
    /// `Engine::commit` left them out): the user chooses those on the list, and no reading converts to one by itself.
    pub fn oov_matches(&self, reading: &str) -> Vec<(u16, u16, &str)> {
        if self.items.is_empty() || self.max_reading < 2 {
            return Vec::new();
        }
        let mut offsets: Vec<usize> = Vec::with_capacity(reading.len() / 2 + 1);
        for (i, _) in reading.char_indices() {
            offsets.push(i);
        }
        offsets.push(reading.len());
        let n = offsets.len() - 1;
        let max_len = self.max_reading.min(16).min(n);
        let mut out = Vec::new();
        for s in 0..n {
            for len in 1..=max_len.min(n - s) {
                let slice = &reading[offsets[s]..offsets[s + len]];
                if !self.prefixes.contains_key(slice) {
                    break;
                }
                if len < 2 {
                    continue;
                }
                if let Some(indices) = self.by_reading.get(slice) {
                    for &idx in indices {
                        let item = &self.items[idx as usize];
                        if item.chosen == 0 && item.count < 2 {
                            continue;
                        }
                        if item.surface == item.reading {
                            continue;
                        }
                        if item.surface.chars().all(is_hiragana) || signs::is_sign(&item.surface) {
                            continue;
                        }
                        out.push((s as u16, (s + len) as u16, item.surface.as_str()));
                    }
                }
            }
        }
        out
    }

    /// The learned spellings, the least recently committed first (then by reading and surface): the file's order.
    pub fn by_time(&self) -> Vec<&Learned> {
        let mut items: Vec<&Learned> = self.items.iter().collect();
        items.sort_by(|a, b| (a.last, &a.reading, &a.surface).cmp(&(b.last, &b.reading, &b.surface)));
        items
    }

    /// The learned number formats.
    pub fn numbers(&self) -> &[NumberStyle] {
        &self.numbers
    }

    /// Spellings and number formats together.
    pub fn len(&self) -> usize {
        self.items.len() + self.numbers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty() && self.numbers.is_empty()
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.numbers.clear();
        self.index();
    }

    /// The most spellings kept (at least 1); the least recently committed are dropped first.
    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity.max(1);
        self.evict();
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The learned spelling (reading, surface), if any (the reading in hiragana or katakana).
    pub fn get(&self, reading: &str, surface: &str) -> Option<&Learned> {
        let reading: String = reading.chars().map(kata_to_hira).collect();
        self.position(&reading, surface).map(|i| &self.items[i])
    }

    /// Forgets the spelling (reading, surface); whether it was there.
    pub fn forget(&mut self, reading: &str, surface: &str) -> bool {
        let reading: String = reading.chars().map(kata_to_hira).collect();
        match self.position(&reading, surface) {
            Some(i) => {
                self.remove_at(i);
                true
            }
            None => false,
        }
    }

    fn position(&self, reading: &str, surface: &str) -> Option<usize> {
        self.by_reading.get(reading)?.iter().map(|&i| i as usize).find(|&i| self.items[i].surface == surface)
    }

    /// The whole index, afresh (after loading).
    fn index(&mut self) {
        self.by_reading.clear();
        self.prefixes.clear();
        self.max_reading = 0;
        for i in 0..self.items.len() {
            self.index_item(i);
        }
        self.index_numbers();
    }

    /// Indexes item `i`, just added.
    fn index_item(&mut self, i: usize) {
        let reading = &self.items[i].reading;
        self.by_reading.entry(reading.clone()).or_default().push(i as u32);
        let mut length = 0;
        for (at, c) in reading.char_indices() {
            *self.prefixes.entry(reading[..at + c.len_utf8()].to_string()).or_default() += 1;
            length += 1;
        }
        self.max_reading = self.max_reading.max(length);
    }

    /// Removes item `i`; the last item takes its place.
    fn remove_at(&mut self, i: usize) {
        let gone = self.items.swap_remove(i);
        if let Some(ids) = self.by_reading.get_mut(&gone.reading) {
            ids.retain(|&x| x as usize != i);
            if ids.is_empty() {
                self.by_reading.remove(&gone.reading);
            }
        }
        for (at, c) in gone.reading.char_indices() {
            let prefix = &gone.reading[..at + c.len_utf8()];
            if let Some(count) = self.prefixes.get_mut(prefix) {
                *count -= 1;
                if *count == 0 {
                    self.prefixes.remove(prefix);
                }
            }
        }
        let moved = self.items.len();
        if i < moved {
            if let Some(ids) = self.by_reading.get_mut(&self.items[i].reading) {
                for x in ids.iter_mut().filter(|x| **x as usize == moved) {
                    *x = i as u32;
                }
            }
        }
    }

    fn index_numbers(&mut self) {
        self.by_counter.clear();
        for (i, style) in self.numbers.iter().enumerate() {
            self.by_counter.entry(style.counter.clone()).or_default().push(i as u32);
        }
    }

    /// Drops the least recently committed (then the least committed) beyond the capacities.
    fn evict(&mut self) {
        while self.items.len() > self.capacity {
            let worst = (0..self.items.len())
                .min_by(|&a, &b| {
                    let (x, y) = (&self.items[a], &self.items[b]);
                    (x.last, x.count, &x.reading, &x.surface).cmp(&(y.last, y.count, &y.reading, &y.surface))
                })
                .unwrap();
            self.remove_at(worst);
        }
        if self.numbers.len() > self.number_capacity {
            while self.numbers.len() > self.number_capacity {
                let worst = (0..self.numbers.len()).min_by_key(|&i| (self.numbers[i].last, self.numbers[i].count, i)).unwrap();
                self.numbers.remove(worst);
            }
            self.index_numbers();
        }
    }

    // ------------------------------------------------------------------------
    // Learning

    /// Learns what the user committed for `reading` (hiragana or katakana): `segments` in order, not overlapping,
    /// inside the reading (gaps are allowed: a segment the history cannot learn, such as an English word, is left
    /// out; a segment with a tab or a line break, which the file cannot hold, is skipped). `registered` says whether
    /// (reading, surface) is one of the user's registered words: those are not
    /// learned here (the user lexicon records their use) but returned, in order. Committing a spelling halves the
    /// other spellings of its reading, and a number's format the other formats of its counter.
    pub fn commit(&mut self, reading: &str, segments: &[Committed], now: u64, registered: impl Fn(&str, &str) -> bool)
                  -> Result<Vec<(String, String)>> {
        let reading: Vec<char> = reading.chars().map(kata_to_hira).collect();
        let mut end = 0;
        for s in segments {
            if s.start < end || s.start >= s.end || s.end > reading.len() {
                return Err(Error::InvalidArgument(format!(
                    "segment {}..{} of a reading of {}: segments go in order, inside the reading", s.start, s.end, reading.len())));
            }
            if s.surface.is_empty() {
                return Err(Error::InvalidArgument("a segment's surface is empty".into()));
            }
            end = s.end;
        }
        let read = |s: &Committed| -> String { reading[s.start..s.end].iter().collect() };
        // a run of one-character katakana segments (passthroughs) is one word
        let single_katakana = |s: &Committed| {
            let mut chars = s.surface.chars();
            let c = chars.next();
            s.end == s.start + 1 && chars.next().is_none() && c.is_some_and(|c| c == hira_to_kata(reading[s.start]))
                && (c != Some('ー') || reading[s.start] == 'ー') && c.is_some_and(|c| !is_hiragana(c) && is_kana(c))
        };
        let mut units: Vec<Committed> = Vec::new();
        let mut i = 0;
        while i < segments.len() {
            let mut j = i + 1;
            if single_katakana(&segments[i]) {
                while j < segments.len() && segments[j].start == segments[j - 1].end && single_katakana(&segments[j]) {
                    j += 1;
                }
            }
            let run = &segments[i..j];
            units.push(Committed {
                start: run[0].start, end: run[run.len() - 1].end,
                surface: run.iter().map(|s| s.surface.as_str()).collect(), chosen: run.iter().any(|s| s.chosen),
            });
            i = j;
        }
        let unstorable = |text: &str| text.chars().any(|c| c == '\t' || c == '\n' || c == '\r');
        let mut returned = Vec::new();
        for (k, unit) in units.iter().enumerate() {
            let unit_reading = read(unit);
            if unstorable(&unit_reading) || unstorable(&unit.surface) {
                continue;
            }
            match number_and_counter(&unit.surface) {
                Some((format, None)) => {
                    let next = units.get(k + 1).filter(|n| n.start == unit.end).map(|n| n.surface.as_str());
                    self.learn_number(counter_of(next), format, unit.chosen, now);
                    continue;   // the number itself is not learned
                }
                Some((format, Some(counter))) => self.learn_number(counter.to_string(), format, unit.chosen, now),
                None => {}
            }
            let length = unit.end - unit.start;
            if length > MAX_READING_CHARS || unit.surface.chars().count() > MAX_SURFACE_CHARS {
                continue;
            }
            if length == 1 && unit.surface == unit_reading && unit.surface.chars().all(is_hiragana) {
                continue;   // a particle, or a kana written as itself
            }
            if unit.surface == unit_reading && !unit_reading.chars().any(is_kana) {
                continue;   // symbols, digits or letters of the reading as they are: no choice made
            }
            if crate::brackets::is_bracket_reading(&unit_reading) {
                continue;   // context-dependent bracket choices must not stick globally in history
            }
            if registered(&unit_reading, &unit.surface) {
                returned.push((unit_reading, unit.surface.clone()));
                continue;
            }
            let context = (context_before(&reading, unit.start), context_after(&reading, unit.end));
            self.learn(unit_reading, &unit.surface, unit.chosen, now, context);
        }
        self.evict();
        Ok(returned)
    }

    fn learn(&mut self, reading: String, surface: &str, chosen: bool, now: u64, (left, right): (String, String)) {
        let mut found = None;
        let mut gone = Vec::new();
        if let Some(ids) = self.by_reading.get(&reading) {
            for &i in ids {
                let item = &mut self.items[i as usize];
                if item.surface == surface {
                    found = Some(i as usize);
                } else {
                    item.count /= 2;
                    item.chosen = (item.chosen / 2).min(item.count);
                    if item.count == 0 {
                        gone.push(i as usize);
                    }
                }
            }
        }
        match found {
            Some(i) => {
                let item = &mut self.items[i];
                item.count = item.count.saturating_add(1);
                item.chosen = item.chosen.saturating_add(chosen as u32);
                item.last = now;
                (item.left, item.right) = (left, right);
            }
            None => {
                self.items.push(Learned {
                    class: Class::of(surface), reading, surface: surface.to_string(), count: 1, chosen: chosen as u32,
                    last: now, left, right,
                });
                self.index_item(self.items.len() - 1);
            }
        }
        // from the highest place down: a removal moves only the last item, never one still to remove
        gone.sort_unstable();
        for i in gone.into_iter().rev() {
            self.remove_at(i);
        }
    }

    fn learn_number(&mut self, counter: String, format: NumberFormat, chosen: bool, now: u64) {
        let mut found = None;
        for (i, style) in self.numbers.iter_mut().enumerate().filter(|(_, s)| s.counter == counter) {
            if style.format == format {
                found = Some(i);
            } else {
                style.count /= 2;
                style.chosen = (style.chosen / 2).min(style.count);
            }
        }
        match found {
            Some(i) => {
                let style = &mut self.numbers[i];
                style.count = style.count.saturating_add(1);
                style.chosen = style.chosen.saturating_add(chosen as u32);
                style.last = now;
            }
            None => self.numbers.push(NumberStyle { counter, format, count: 1, chosen: chosen as u32, last: now }),
        }
        self.numbers.retain(|s| s.count > 0);
        self.index_numbers();
    }

    // ------------------------------------------------------------------------
    // Conversions

    /// The bonus of item `item` at `now` against the spellings of its own script, outside any context.
    pub fn bonus(&self, item: &Learned, scoring: &HistoryScoring, now: u64) -> f32 {
        scoring.weight(item.class) * self.factor(item, scoring, now)
    }

    /// ln(1 + strength), decayed, halved for a short reading: the bonus over the weight.
    fn factor(&self, item: &Learned, scoring: &HistoryScoring, now: u64) -> f32 {
        self.factor_of(item, item.reading.chars().count(), scoring, now)
    }

    /// The same for an item whose reading is `length` characters.
    fn factor_of(&self, item: &Learned, length: usize, scoring: &HistoryScoring, now: u64) -> f32 {
        let factor = scoring.strength_bonus(1.0, item.count, item.chosen, item.last, now);
        if length <= 2 { factor * scoring.short } else { factor }
    }

    fn number_bonus(&self, style: &NumberStyle, scoring: &HistoryScoring, now: u64) -> f32 {
        scoring.strength_bonus(scoring.number, style.count, style.chosen, style.last, now)
    }

    /// Adds the history's bonus of every edge of `edges` (the lattice of `reading`, hiragana, over reading
    /// positions) to `out` (one value per edge). A learned spelling, wherever its reading matches [s, t): its weak
    /// (`mixed`) bonus to the edge over [s, t) of its surface, else to the fewest edges inside [s, t) that spell it,
    /// shared by their reading lengths (nothing if the lattice cannot spell it); and the rest of its strong (class)
    /// bonus off the span's spellings in its own script (`alternatives`), the same way. A learned number format,
    /// among the number edges of one span (whole numbers, or numbers with the lattice's joined counters) before its
    /// counter (an edge starting where they end, or the end of the reading for none): the other formats lose the
    /// difference, so that the format changes and the number does not gain on the words around it (さんせい stays
    /// 産生, not 3世).
    pub fn bonuses(&self, reading: &str, edges: &[Edge], scoring: &HistoryScoring, now: u64, out: &mut [f32]) {
        if self.is_empty() || edges.is_empty() {
            return;
        }
        let offsets: Vec<usize> = reading.char_indices().map(|(i, _)| i).chain([reading.len()]).collect();
        let n = offsets.len() - 1;
        let mut by_start: Vec<Vec<u32>> = vec![Vec::new(); n + 1];
        for (i, e) in edges.iter().enumerate() {
            if (e.start as usize) <= n {
                by_start[e.start as usize].push(i as u32);
            }
        }
        if !self.items.is_empty() {
            let chars: Vec<char> = reading.chars().collect();
            let longest = self.max_reading.min(n);
            for s in 0..n {
                for length in 1..=longest.min(n - s) {
                    let span = &reading[offsets[s]..offsets[s + length]];
                    if !self.prefixes.contains_key(span) {
                        break;
                    }
                    let Some(ids) = self.by_reading.get(span) else { continue };
                    for &i in ids {
                        let item = &self.items[i as usize];
                        let mut factor = self.factor_of(item, length, scoring, now);
                        if factor == 0.0 {
                            continue;
                        }
                        if scoring.context != 0.0 {
                            factor *= 1.0 + scoring.context * context_share(item, &chars, s, s + length);
                        }
                        let t = s + length;
                        let Some(mine) = spelling(edges, &by_start, s, t, &item.surface) else { continue };
                        let cross = scoring.mixed * factor;
                        for &(e, share) in &mine {
                            out[e as usize] += cross * share;
                        }
                        let rest = scoring.weight(item.class) * factor - cross;
                        if rest > 0.0 {
                            for (e, share) in alternatives(edges, &by_start, s, t, item, &mine) {
                                out[e as usize] -= rest * share;
                            }
                        }
                    }
                }
            }
        }
        if !self.numbers.is_empty() && scoring.number != 0.0 {
            // the number edges of each span, and each one's learned bonus (its format before its counters)
            let mut spans: FxHashMap<(u16, u16), Vec<(usize, f32)>> = FxHashMap::default();
            for (i, e) in edges.iter().enumerate() {
                let Some((format, joined)) = number_and_counter(&e.surface) else { continue };
                let end = e.end as usize;
                let mut counters: Vec<String> = match joined {
                    Some(c) => vec![c.to_string()],
                    None => by_start.get(end).map_or(Vec::new(), |next| {
                        next.iter().map(|&c| counter_of(Some(&edges[c as usize].surface))).collect()
                    }),
                };
                if end == n && joined.is_none() {
                    counters.push(NO_COUNTER.to_string());
                }
                counters.sort_unstable();
                counters.dedup();
                let learned = counters.iter()
                    .filter_map(|c| self.by_counter.get(c))
                    .flatten()
                    .map(|&k| &self.numbers[k as usize])
                    .filter(|s| s.format == format)
                    .map(|s| self.number_bonus(s, scoring, now))
                    .fold(0f32, f32::max);
                spans.entry((e.start, e.end)).or_default().push((i, learned));
            }
            for group in spans.values() {
                let best = group.iter().map(|&(_, b)| b).fold(0f32, f32::max);
                for &(i, learned) in group {
                    out[i] -= best - learned;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // The file

    pub fn load(path: &Path) -> Result<History> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
        Self::parse(&text, path)
    }

    /// The same from the file's text (`path` names it in errors).
    pub fn parse(text: &str, path: &Path) -> Result<History> {
        let mut history = History::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |what: &str| Error::format(path, format!("line {}: {what}", number + 1));
            let fields: Vec<&str> = line.split('\t').collect();
            let [reading, surface, class, count, chosen, last, left, right] = fields.as_slice() else {
                return Err(bad("reading TAB surface TAB class TAB count TAB chosen TAB last committed TAB before TAB after"));
            };
            let int = |s: &str, what: &str| s.parse::<u64>().map_err(|_| bad(&format!("{what} is not an integer")));
            let count = u32::try_from(int(count, "the count")?).map_err(|_| bad("the count is too large"))?;
            let chosen = u32::try_from(int(chosen, "the times chosen")?).map_err(|_| bad("the times chosen are too large"))?;
            let last = int(last, "the time last committed")?;
            if chosen > count || count == 0 {
                return Err(bad("the count is 0, or less than the times chosen"));
            }
            if let Some(format) = class.strip_prefix("数字:") {
                let format = NumberFormat::parse(format).ok_or_else(|| bad(&format!("unknown number format {format:?}")))?;
                if !reading.is_empty() || surface.chars().count() != 1 || !left.is_empty() || !right.is_empty() {
                    return Err(bad("a number format has no reading, one character as its counter, and no context"));
                }
                history.numbers.push(NumberStyle { counter: surface.to_string(), format, count, chosen, last });
                continue;
            }
            Class::parse(class).ok_or_else(|| bad(&format!("unknown class {class:?}")))?;
            let reading: String = reading.chars().map(kata_to_hira).collect();
            let length = reading.chars().count();
            if length == 0 || length > MAX_READING_CHARS || surface.is_empty() || surface.chars().count() > MAX_SURFACE_CHARS {
                return Err(bad("an empty or too long reading or surface"));
            }
            if history.items.iter().any(|item| item.reading == reading && item.surface == *surface) {
                return Err(bad("the same reading and surface twice"));
            }
            if left.chars().count() > CONTEXT_CHARS || right.chars().count() > CONTEXT_CHARS {
                return Err(bad("a context over the characters kept"));
            }
            history.items.push(Learned {
                class: Class::of(surface), reading, surface: surface.to_string(), count, chosen, last,
                left: left.chars().map(kata_to_hira).collect(), right: right.chars().map(kata_to_hira).collect(),
            });
        }
        history.index();
        history.evict();
        Ok(history)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_tsv()).map_err(|source| Error::Io { path: path.into(), source })
    }

    pub fn to_tsv(&self) -> String {
        let mut out = format!("{FORMAT}\n# reading\tsurface\tclass\tcount\tchosen\tlast committed (seconds since \
                               1970-01-01T00:00:00Z)\tbefore\tafter\n");
        for item in self.by_time() {
            out.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", item.reading, item.surface, item.class.name(),
                                  item.count, item.chosen, item.last, item.left, item.right));
        }
        for style in &self.numbers {
            out.push_str(&format!("\t{}\t数字:{}\t{}\t{}\t{}\t\t\n", style.counter, style.format.name(), style.count,
                                  style.chosen, style.last));
        }
        out
    }
}

/// The edge over [s, t) spelled `surface`, or else the fewest edges inside [s, t) that spell it, each with its
/// share of the span's reading; None if the lattice cannot spell it there.
fn spelling(edges: &[Edge], by_start: &[Vec<u32>], s: usize, t: usize, surface: &str) -> Option<Vec<(u32, f32)>> {
    if let Some(&e) = by_start[s].iter().find(|&&e| edges[e as usize].end as usize == t && edges[e as usize].surface == surface) {
        return Some(vec![(e, 1.0)]);
    }
    // breadth first over (reading position, bytes of the surface spelled), from (s, 0) to (t, all): few states, kept
    // in a list with the one each came from and its edge
    let goal = (t, surface.len());
    let mut states: Vec<(usize, usize, usize, u32)> = vec![(s, 0, usize::MAX, u32::MAX)];
    let mut head = 0;
    let found = loop {
        let &(p, q, _, _) = states.get(head)?;
        if (p, q) == goal {
            break head;
        }
        for &e in &by_start[p] {
            let edge = &edges[e as usize];
            let end = edge.end as usize;
            if end > t || end <= p || !surface[q..].starts_with(edge.surface.as_str()) {
                continue;
            }
            let state = (end, q + edge.surface.len());
            if !states.iter().any(|&(a, b, _, _)| (a, b) == state) {
                states.push((state.0, state.1, head, e));
            }
        }
        head += 1;
    };
    let length = (t - s) as f32;
    let mut path = Vec::new();
    let mut at = found;
    while states[at].2 != usize::MAX {
        let e = states[at].3;
        path.push((e, (edges[e as usize].end - edges[e as usize].start) as f32 / length));
        at = states[at].2;
    }
    path.reverse();
    Some(path)
}

/// Case and width folded: half-width, lower case.
fn fold_latin(surface: &str) -> String {
    half_width(surface).unwrap_or_else(|| surface.to_string()).to_lowercase()
}

fn full_width(surface: &str) -> String {
    surface.chars().map(|c| if ('!'..='~').contains(&c) { char::from_u32(c as u32 + 0xFEE0).unwrap() } else { c }).collect()
}

fn has_kanji(surface: &str) -> bool {
    surface.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c) || c == '々')
}

/// The spellings of [s, t) in the item's own script other than its own, with their edges' shares (the largest where
/// two overlap; never the item's own edges `mine`): every edge over the span in that script (kana: all kana; Latin
/// letters: the same letters in another case or width; a word: with kanji), and for kana the other kana script and
/// for Latin letters the other cases and widths, spelled by several edges too.
fn alternatives(edges: &[Edge], by_start: &[Vec<u32>], s: usize, t: usize, item: &Learned, mine: &[(u32, f32)])
                -> Vec<(u32, f32)> {
    let surface = item.surface.as_str();
    let same_script = |other: &str| match item.class {
        Class::Kana => other.chars().all(is_kana),
        Class::Latin => fold_latin(other) == fold_latin(surface),
        Class::Word => has_kanji(other),
    };
    let mut out: Vec<(u32, f32)> = by_start[s].iter()
        .filter(|&&e| edges[e as usize].end as usize == t && edges[e as usize].surface != surface && same_script(&edges[e as usize].surface))
        .map(|&e| (e, 1.0)).collect();
    let others: Vec<String> = match item.class {
        Class::Kana => vec![surface.chars().map(kata_to_hira).collect(), surface.chars().map(hira_to_kata).collect()],
        Class::Latin => {
            let half = half_width(surface).unwrap_or_else(|| surface.to_string());
            let full = full_width(&half);
            [half.clone(), half.to_lowercase(), half.to_uppercase(), full.clone(), full.to_lowercase(), full.to_uppercase()].into()
        }
        Class::Word => Vec::new(),
    };
    for other in others.iter().filter(|o| o.as_str() != surface) {
        if let Some(spelled) = spelling(edges, by_start, s, t, other) {
            out.extend(spelled);
        }
    }
    out.retain(|(e, _)| !mine.iter().any(|(m, _)| m == e));
    out.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
    out.dedup_by_key(|(e, _)| *e);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexicon::{KIND_DICT, KIND_NUM, KIND_PASS, NO_RANK};

    fn seg(start: usize, end: usize, surface: &str, chosen: bool) -> Committed {
        Committed { start, end, surface: surface.into(), chosen }
    }

    fn edge(start: u16, end: u16, surface: &str, kinds: u8) -> Edge {
        Edge { start, end, surface: surface.into(), kinds, mozc_rank: 0, mozc_cost: 3000, sudachi_rank: NO_RANK, sudachi_cost: -1 }
    }

    const NONE: fn(&str, &str) -> bool = |_, _| false;

    #[test]
    fn classes_and_number_formats_come_from_the_surface() {
        assert_eq!([Class::of("ウサギ"), Class::of("うさぎ"), Class::of("ラーメン・スープ")], [Class::Kana; 3]);
        assert_eq!([Class::of("HP"), Class::of("ＨＪ"), Class::of("％"), Class::of("Tシャツ")], [Class::Latin; 4]);
        assert_eq!([Class::of("中澤"), Class::of("出来る"), Class::of("ヶ月間")], [Class::Word; 3]);
        for class in Class::ALL {
            assert_eq!(Class::parse(class.name()), Some(class));
        }
        assert_eq!(number_format("2023"), Some(NumberFormat::Half));
        assert_eq!(number_format("1.5"), Some(NumberFormat::Half));
        assert_eq!(number_format("2,023"), Some(NumberFormat::Comma));
        assert_eq!(number_format("２０２３"), Some(NumberFormat::Full));
        assert_eq!(number_format("二千二十三"), Some(NumberFormat::Kanji));
        assert_eq!(number_format("〇"), Some(NumberFormat::Kanji));
        for not in ["", "2年", "一緒", "千葉", ",5", "5,", "1..2", "２a", "x"] {
            assert_eq!(number_format(not), None, "{not}");
        }
        // with the lattice's joined counters
        assert_eq!(number_and_counter("24日"), Some((NumberFormat::Half, Some('日'))));
        assert_eq!(number_and_counter("２人"), Some((NumberFormat::Full, Some('人'))));
        assert_eq!(number_and_counter("二十日"), Some((NumberFormat::Kanji, Some('日'))));
        assert_eq!(number_and_counter("一つ"), Some((NumberFormat::Kanji, Some('つ'))));
        assert_eq!(number_and_counter("2,000"), Some((NumberFormat::Comma, None)));
        for not in ["2年", "一緒", "千葉", "十分", "1日目", "日"] {
            assert_eq!(number_and_counter(not), None, "{not}");
        }
        assert_eq!(counter_of(Some("年")), "年");
        assert_eq!(counter_of(Some("つ")), "つ");
        assert_eq!(counter_of(Some("の")), NO_COUNTER);
        assert_eq!(counter_of(None), NO_COUNTER);
    }

    #[test]
    fn a_commit_teaches_its_segments() {
        let mut history = History::new();
        // うさぎがすき: ウサギ | が | すき; が is a particle, not learned
        let segments = [seg(0, 3, "ウサギ", true), seg(3, 4, "が", false), seg(4, 6, "好き", false)];
        assert!(history.commit("うさぎがすき", &segments, 100, NONE).unwrap().is_empty());
        let learned: Vec<(&str, &str, Class, u32, u32)> = history.items().iter()
            .map(|i| (i.reading.as_str(), i.surface.as_str(), i.class, i.count, i.chosen)).collect();
        assert_eq!(learned, [("うさぎ", "ウサギ", Class::Kana, 1, 1), ("すき", "好き", Class::Word, 1, 0)]);
        assert_eq!(history.get("ウサギ", "ウサギ").unwrap().last, 100, "katakana readings are read as hiragana");
        // again: one more commit, kept as offered this time
        history.commit("うさぎ", &[seg(0, 3, "ウサギ", false)], 200, NONE).unwrap();
        let rabbit = history.get("うさぎ", "ウサギ").unwrap();
        assert_eq!((rabbit.count, rabbit.chosen, rabbit.last), (2, 1, 200));
        // a segment with a tab: skipped, the rest learned
        let mut tabbed = History::new();
        tabbed.commit("あ\tいぬ", &[seg(0, 2, "亜\t", true), seg(2, 4, "犬", false)], 0, NONE).unwrap();
        assert_eq!(tabbed.items().iter().map(|i| i.surface.as_str()).collect::<Vec<_>>(), ["犬"]);
        // segments out of order, overlapping, outside the reading, or empty: an error, nothing learned
        for bad in [vec![seg(2, 3, "a", false), seg(0, 1, "b", false)], vec![seg(0, 2, "a", false), seg(1, 3, "b", false)],
                    vec![seg(0, 9, "a", false)], vec![seg(0, 1, "", false)], vec![seg(1, 1, "a", false)]] {
            assert!(history.commit("うさぎ", &bad, 300, NONE).is_err());
        }
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn katakana_passthroughs_make_one_word_and_registered_words_are_returned() {
        let mut history = History::new();
        // ジ|ョ|ナ|ー (one character each) and a registered word
        let segments = [seg(0, 1, "ジ", true), seg(1, 2, "ョ", false), seg(2, 3, "ナ", false), seg(3, 4, "ー", false),
                        seg(4, 5, "と", false), seg(5, 7, "箕岸", true)];
        let registered = |r: &str, s: &str| (r, s) == ("みき", "箕岸");
        let returned = history.commit("じょなーとみき", &segments, 0, registered).unwrap();
        assert_eq!(returned, [("みき".to_string(), "箕岸".to_string())]);
        let learned: Vec<(&str, &str, u32)> = history.items().iter().map(|i| (i.reading.as_str(), i.surface.as_str(), i.chosen)).collect();
        assert_eq!(learned, [("じょなー", "ジョナー", 1)]);
        // a lone katakana character stays a one-character item; hiragana runs are not merged
        let mut history = History::new();
        history.commit("けじゃ", &[seg(0, 1, "ケ", false), seg(1, 2, "じ", false), seg(2, 3, "ゃ", false)], 0, NONE).unwrap();
        assert_eq!(history.items().iter().map(|i| i.surface.as_str()).collect::<Vec<_>>(), ["ケ"]);
    }

    #[test]
    fn numbers_teach_their_format_before_the_counter() {
        let mut history = History::new();
        // 2023年に3人: the numbers' formats, not the numbers
        let segments = [seg(0, 9, "2023", true), seg(9, 11, "年", false), seg(11, 12, "に", false), seg(12, 14, "三", true),
                        seg(14, 16, "人", false)];
        history.commit("にせんにじゅうさんねんにさんにん", &segments, 50, NONE).unwrap();
        let styles: Vec<(&str, NumberFormat, u32, u32)> =
            history.numbers().iter().map(|s| (s.counter.as_str(), s.format, s.count, s.chosen)).collect();
        assert_eq!(styles, [("年", NumberFormat::Half, 1, 1), ("人", NumberFormat::Kanji, 1, 1)]);
        assert!(history.items().iter().all(|i| number_format(&i.surface).is_none()));
        // a number at the end, or before a particle: no counter
        history.commit("さんの", &[seg(0, 2, "３", false), seg(2, 3, "の", false)], 60, NONE).unwrap();
        history.commit("ご", &[seg(0, 1, "5", false)], 70, NONE).unwrap();
        let none: Vec<NumberFormat> = history.numbers().iter().filter(|s| s.counter == NO_COUNTER).map(|s| s.format).collect();
        assert_eq!(none, [NumberFormat::Half], "the newer format halved the older one away");
        // another format for 年 halves the first
        history.commit("にねん", &[seg(0, 1, "二", false), seg(1, 3, "年", false)], 80, NONE).unwrap();
        let year: Vec<(NumberFormat, u32)> = history.numbers().iter().filter(|s| s.counter == "年").map(|s| (s.format, s.count)).collect();
        assert_eq!(year, [(NumberFormat::Kanji, 1)]);
        // a number with its counter in one segment teaches that counter's format, and is learned as a word too
        history.commit("にじゅうよっか", &[seg(0, 7, "24日", true)], 90, NONE).unwrap();
        assert!(history.numbers().iter().any(|s| (s.counter.as_str(), s.format) == ("日", NumberFormat::Half)));
        assert!(history.get("にじゅうよっか", "24日").is_some());
    }

    #[test]
    fn another_spelling_of_the_reading_halves_the_others() {
        let mut history = History::new();
        for t in 0..4 {
            history.commit("なかざわ", &[seg(0, 4, "中澤", true)], t, NONE).unwrap();
        }
        assert_eq!(history.get("なかざわ", "中澤").unwrap().count, 4);
        history.commit("なかざわ", &[seg(0, 4, "中沢", false)], 10, NONE).unwrap();
        let (a, b) = (history.get("なかざわ", "中澤").unwrap(), history.get("なかざわ", "中沢").unwrap());
        assert_eq!((a.count, a.chosen, b.count, b.chosen), (2, 2, 1, 0));
        history.commit("なかざわ", &[seg(0, 4, "中沢", false)], 11, NONE).unwrap();
        history.commit("なかざわ", &[seg(0, 4, "中沢", false)], 12, NONE).unwrap();
        assert!(history.get("なかざわ", "中澤").is_none(), "halved to 0: forgotten");
        assert_eq!(history.get("なかざわ", "中沢").unwrap().count, 3);
    }

    #[test]
    fn the_capacity_drops_the_least_recently_committed() {
        let mut history = History::new();
        history.set_capacity(3);
        for (t, (r, s)) in [("あ", "亜"), ("い", "胃"), ("う", "宇"), ("え", "絵")].into_iter().enumerate() {
            history.commit(r, &[seg(0, 1, s, true)], 10 + t as u64, NONE).unwrap();
        }
        // あ (time 10) went; using い again keeps it past う
        assert!(history.get("あ", "亜").is_none());
        history.commit("い", &[seg(0, 1, "胃", true)], 20, NONE).unwrap();
        history.commit("お", &[seg(0, 1, "尾", true)], 21, NONE).unwrap();
        let left: Vec<&str> = history.by_time().iter().map(|i| i.surface.as_str()).collect();
        assert_eq!(left, ["絵", "胃", "尾"], "by the time last committed");
        assert!(history.forget("い", "胃") && !history.forget("い", "胃"));
        assert_eq!(history.len(), 2);
        history.clear();
        assert!(history.is_empty());
    }

    #[test]
    fn the_index_kept_up_to_date_is_the_index_built_afresh() {
        // commits (switches halve, capacity evicts) and forgetting, in a pseudo-random order
        let readings = ["あ", "あい", "あいう", "いう", "う", "かん", "かんじ", "じ"];
        let surfaces = ["亜", "愛", "会う", "言う", "宇", "缶", "漢字", "字", "ア", "アイ"];
        let mut history = History::new();
        history.set_capacity(12);
        let mut state = 12345u64;
        let mut next = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        for t in 0..400u64 {
            let reading = readings[next(readings.len())];
            let surface = surfaces[next(surfaces.len())];
            if next(10) == 0 {
                history.forget(reading, surface);
            } else {
                let length = reading.chars().count();
                history.commit(reading, &[seg(0, length, surface, next(2) == 0)], t, NONE).unwrap();
            }
            let mut fresh = history.clone();
            fresh.index();
            let sorted = |h: &History| {
                let mut by: Vec<(String, Vec<(String, String)>)> = h.by_reading.iter()
                    .map(|(r, ids)| {
                        let mut v: Vec<(String, String)> = ids.iter().map(|&i| (h.items[i as usize].reading.clone(), h.items[i as usize].surface.clone())).collect();
                        v.sort();
                        (r.clone(), v)
                    }).collect();
                by.sort();
                let mut prefixes: Vec<(String, u32)> = h.prefixes.iter().map(|(p, &c)| (p.clone(), c)).collect();
                prefixes.sort();
                (by, prefixes)
            };
            assert_eq!(sorted(&history), sorted(&fresh), "step {t}");
            assert!(history.max_reading >= fresh.max_reading);
            assert!(history.items().len() <= 12);
            assert!(history.items().iter().all(|i| history.get(&i.reading, &i.surface) == Some(i)));
        }
    }

    #[test]
    fn the_file_round_trips() {
        let mut history = History::new();
        history.commit("うさぎ", &[seg(0, 3, "ウサギ", true)], 1_760_000_000, NONE).unwrap();
        history.commit("にねん", &[seg(0, 1, "2", true), seg(1, 3, "年", false)], 1_760_000_100, NONE).unwrap();
        let text = history.to_tsv();
        assert!(text.starts_with(FORMAT));
        assert!(text.contains("うさぎ\tウサギ\tかな\t1\t1\t1760000000\t^\t$\n"), "{text}");
        assert!(text.contains("\t年\t数字:半角\t1\t1\t1760000100\t\t\n"), "{text}");
        let path = Path::new("history.tsv");
        let again = History::parse(&text, path).unwrap();
        assert_eq!((again.by_time(), again.numbers()), (history.by_time(), history.numbers()));
        let bad = |line: &str| History::parse(line, path).unwrap_err().to_string();
        assert!(bad("うさぎ\tウサギ\tかな\t1\t1\t0\n").contains("line 1"));
        assert!(bad("うさぎ\tウサギ\t動詞\t1\t1\t0\t\t\n").contains("動詞"));
        assert!(bad("うさぎ\tウサギ\tかな\t1\t2\t0\t\t\n").contains("less than"));
        assert!(bad("\t年\t数字:ローマ\t1\t0\t0\t\t\n").contains("ローマ"));
        assert!(bad("うさぎ\tウサギ\tかな\t1\t0\t0\t\t\nうさぎ\tウサギ\tかな\t2\t0\t0\t\t\n").contains("twice"));
        assert!(bad("うさぎ\tウサギ\tかな\t1\t0\t0\tあいうえ\t\n").contains("context"));
    }

    #[test]
    fn the_bonus_grows_with_use_more_for_choices_and_decays() {
        let scoring = HistoryScoring {
            kana: 1.0, latin: 1.0, word: 0.7, number: 0.5, mixed: 0.3, default: 0.25, short: 0.5, half_life_days: 30.0,
            context: 0.0, cap: 0.0, kept_cap: 0.0,
        };
        let item = |count, chosen, reading: &str| Learned {
            reading: reading.into(), surface: "ウサギ".into(), class: Class::Kana, count, chosen, last: 0,
            left: String::new(), right: String::new(),
        };
        let history = History::new();
        let ln = |x: f32| (1.0 + x).ln();
        assert!((history.bonus(&item(1, 1, "うさぎ"), &scoring, 0) - ln(1.0)).abs() < 1e-6);
        assert!((history.bonus(&item(4, 0, "うさぎ"), &scoring, 0) - ln(1.0)).abs() < 1e-6, "four kept = one chosen");
        assert!((history.bonus(&item(3, 1, "うさぎ"), &scoring, 0) - ln(1.5)).abs() < 1e-6);
        assert!((history.bonus(&item(1, 1, "うさ"), &scoring, 0) - 0.5 * ln(1.0)).abs() < 1e-6, "short readings: half");
        let day = 86_400;
        assert!((history.bonus(&item(1, 1, "うさぎ"), &scoring, 30 * day) - 0.5 * ln(1.0)).abs() < 1e-6, "a half-life later");
        let word = Learned { class: Class::Word, ..item(1, 1, "うさぎ") };
        assert!((history.bonus(&word, &scoring, 0) - 0.7 * ln(1.0)).abs() < 1e-6, "a word's weight");
        assert_eq!(history.bonus(&item(1, 1, "うさぎ"), &HistoryScoring::OFF, 0), 0.0);
        // the strength's limits: in all, and from commits kept as offered
        let capped = HistoryScoring { cap: 2.0, ..scoring };
        assert!((history.bonus(&item(9, 9, "うさぎ"), &capped, 0) - ln(2.0)).abs() < 1e-6);
        let kept_capped = HistoryScoring { kept_cap: 0.5, ..scoring };
        assert!((history.bonus(&item(40, 0, "うさぎ"), &kept_capped, 0) - ln(0.5)).abs() < 1e-6);
        assert!((history.bonus(&item(41, 1, "うさぎ"), &kept_capped, 0) - ln(1.5)).abs() < 1e-6);
    }

    #[test]
    fn bonuses_go_to_the_edges_that_spell_the_learned_surface() {
        let scoring = HistoryScoring { context: 0.0, ..HistoryScoring::default() };
        let mut history = History::new();
        history.commit("うさぎ", &[seg(0, 3, "ウサギ", true)], 0, NONE).unwrap();
        history.commit("じょな", &[seg(0, 1, "ジ", true), seg(1, 2, "ョ", true), seg(2, 3, "ナ", true)], 0, NONE).unwrap();
        let factor = 2f32.ln();     // chosen once
        let (cross, rest) = (scoring.mixed * factor, (scoring.kana - scoring.mixed) * factor);
        // うさぎのうさぎ: the dictionary's ウサギ at 0..3 and katakana passthroughs at 4..7
        let mut edges = vec![edge(0, 3, "ウサギ", KIND_DICT), edge(0, 3, "兎", KIND_DICT), edge(3, 4, "の", KIND_DICT)];
        for (p, (h, k)) in [('う', 'ウ'), ('さ', 'サ'), ('ぎ', 'ギ')].into_iter().enumerate() {
            edges.push(edge(4 + p as u16, 5 + p as u16, &h.to_string(), KIND_PASS));
            edges.push(edge(4 + p as u16, 5 + p as u16, &k.to_string(), KIND_PASS));
        }
        let mut out = vec![0f32; edges.len()];
        history.bonuses("うさぎのうさぎ", &edges, &scoring, 0, &mut out);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(out[0], cross), "the edge of the surface: the weak bonus, {}", out[0]);
        assert_eq!(&out[1..3], [0.0, 0.0], "兎 is another script, の outside the span");
        // the katakana passthroughs share the weak bonus; the hiragana ones (the other kana script) lose the rest
        let shares: Vec<f32> = (3..edges.len()).map(|e| out[e]).collect();
        let expected = [-rest / 3.0, cross / 3.0, -rest / 3.0, cross / 3.0, -rest / 3.0, cross / 3.0];
        assert!(shares.iter().zip(expected).all(|(&a, b)| close(a, b)), "{shares:?}");
        // a kanji spelling against another kanji spelling of the reading: the strong part
        let mut names = History::new();
        names.commit("なかざわ", &[seg(0, 4, "中澤", true)], 0, NONE).unwrap();
        let edges = vec![edge(0, 4, "中沢", KIND_DICT), edge(0, 4, "中澤", KIND_DICT), edge(0, 4, "なかざわ", KIND_DICT)];
        let mut out = vec![0f32; edges.len()];
        names.bonuses("なかざわ", &edges, &scoring, 0, &mut out);
        let word_rest = (scoring.word - scoring.mixed) * factor;
        assert!(close(out[0], -word_rest) && close(out[1], cross) && out[2] == 0.0, "{out:?}");
        // a reading the lattice cannot spell as learned, and an unknown reading: nothing
        let edges = vec![edge(0, 3, "兎", KIND_DICT), edge(0, 2, "じょ", KIND_DICT), edge(2, 3, "な", KIND_DICT)];
        let mut out = vec![0f32; edges.len()];
        history.bonuses("じょな", &edges, &scoring, 0, &mut out);
        assert!(out.iter().all(|&b| b == 0.0));
        history.bonuses("かな", &edges, &scoring, 0, &mut out);
        assert!(out.iter().all(|&b| b == 0.0));
    }

    #[test]
    fn number_formats_go_to_numbers_before_their_counter() {
        let scoring = HistoryScoring { context: 0.0, ..HistoryScoring::default() };
        let mut history = History::new();
        history.commit("にせんねん", &[seg(0, 3, "2000", true), seg(3, 5, "年", false)], 0, NONE).unwrap();
        // さんねん: 3 / ３ / 三 before 年; さん at the end has no counter
        let edges = vec![edge(0, 2, "3", KIND_NUM), edge(0, 2, "３", KIND_NUM), edge(0, 2, "三", KIND_NUM),
                         edge(2, 4, "年", KIND_DICT), edge(2, 4, "念", KIND_DICT)];
        let mut out = vec![0f32; edges.len()];
        history.bonuses("さんねん", &edges, &scoring, 0, &mut out);
        // 年 itself was learned as a word too (kept as offered, a reading of two characters): its weak bonus, and
        // the rest off 念, another kanji spelling of ねん
        let year = history.bonus(history.get("ねん", "年").unwrap(), &scoring, 0) / scoring.word;
        assert!(year > 0.0);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        // the number: ３ and 三 lose what 3 (the learned format before 年) has
        let number = scoring.number * 2f32.ln();
        let expected = [0.0, -number, -number, scoring.mixed * year, -(scoring.word - scoring.mixed) * year];
        assert!(out.iter().zip(expected).all(|(&a, b)| close(a, b)), "{out:?} {expected:?}");
        let edges = vec![edge(0, 2, "3", KIND_NUM), edge(0, 2, "三", KIND_NUM)];
        let mut out = vec![0f32; edges.len()];
        history.bonuses("さん", &edges, &scoring, 0, &mut out);
        assert_eq!(out, [0.0, 0.0]);
        // a number with its counter in one edge: that counter's format
        history.commit("はつか", &[seg(0, 3, "二十日", true)], 0, NONE).unwrap();
        let edges = vec![edge(0, 3, "3日", KIND_NUM), edge(0, 3, "三日", KIND_NUM), edge(0, 3, "３日", KIND_NUM)];
        let mut out = vec![0f32; edges.len()];
        history.bonuses("みっか", &edges, &scoring, 0, &mut out);
        let number = scoring.number * 2f32.ln();
        assert_eq!(out, [-number, 0.0, -number]);
        // a number never gains on the words over its span: 産生 against 3 before 世 (a learned format)
        history.commit("さんせい", &[seg(0, 2, "3", true), seg(2, 4, "世", false)], 0, NONE).unwrap();
        let only_numbers = HistoryScoring { kana: 0.0, latin: 0.0, word: 0.0, mixed: 0.0, ..scoring };
        let edges = vec![edge(0, 4, "産生", KIND_DICT), edge(0, 2, "3", KIND_NUM), edge(0, 2, "三", KIND_NUM),
                         edge(2, 4, "世", KIND_DICT)];
        let mut out = vec![0f32; edges.len()];
        history.bonuses("さんせい", &edges, &only_numbers, 0, &mut out);
        assert_eq!(out, [0.0, 0.0, -number, 0.0]);
    }

    #[test]
    fn the_reading_around_a_match_weighs_it() {
        let scoring = HistoryScoring::default();
        let mut history = History::new();
        history.commit("うさぎがすき", &[seg(0, 3, "ウサギ", true), seg(3, 4, "が", false), seg(4, 6, "好き", false)], 0, NONE)
            .unwrap();
        let rabbit = history.get("うさぎ", "ウサギ").unwrap();
        assert_eq!((rabbit.left.as_str(), rabbit.right.as_str()), ("^", "がすき"));
        let like = history.get("すき", "好き").unwrap();
        assert_eq!((like.left.as_str(), like.right.as_str()), ("さぎが", "$"));
        let base = history.bonus(rabbit, &scoring, 0) / scoring.kana * scoring.mixed;   // the edge's weak bonus
        let at = |reading: &str, s: u16| {
            let n = reading.chars().count() as u16;
            let mut edges = vec![edge(s, s + 3, "ウサギ", KIND_DICT)];
            edges.extend((0..n).filter(|&p| p < s || p >= s + 3).map(|p| edge(p, p + 1, "x", KIND_PASS)));
            let mut out = vec![0f32; edges.len()];
            history.bonuses(reading, &edges, &scoring, 0, &mut out);
            out[0]
        };
        // the same phrase: ^ and がすき; the same start only; neither
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(at("うさぎがすき", 0), base * (1.0 + scoring.context * 4.0 / 6.0)), "{}", at("うさぎがすき", 0));
        assert!(close(at("うさぎをみた", 0), base * (1.0 + scoring.context / 6.0)));
        assert!(close(at("しろいうさぎ", 3), base));
        assert_eq!((context_before(&['あ', 'い'], 2), context_before(&['あ', 'い', 'う', 'え'], 4)), ("^あい".into(), "いうえ".into()));
        assert_eq!((context_after(&['あ', 'い'], 0), context_after(&['あ', 'い', 'う', 'え'], 0)), ("あい$".into(), "あいう".into()));
    }

    #[test]
    fn width_pairs_prefer_the_users_width() {
        let edges = vec![edge(0, 2, "23", KIND_NUM), edge(0, 2, "２３", KIND_NUM), edge(0, 2, "二十三", KIND_NUM),
                         edge(2, 3, "A", KIND_PASS), edge(2, 3, "Ａ", KIND_PASS), edge(3, 4, "％", KIND_PASS)];
        assert!(width_pairs(&edges, CharWidth::Auto).is_empty());
        assert_eq!(width_pairs(&edges, CharWidth::Full), [(1, 0), (4, 3)]);
        assert_eq!(width_pairs(&edges, CharWidth::Half), [(0, 1), (3, 4)]);
        assert_eq!(half_width("ＨＪ　ｘ").as_deref(), Some("HJ x"));
        assert_eq!(half_width("HJ"), None);
    }

    #[test]
    fn oov_matches_requires_chosen_or_repeated_confirmation() {
        let mut h = History::new();
        // Single non-chosen commit must NOT be injected as an OOV lattice edge (prevents accidental misconversion lock-in)
        h.commit("ときおか", &[Committed { start: 0, end: 4, surface: "時オカ".into(), chosen: false }], 100, |_, _| false).unwrap();
        assert!(h.oov_matches("ときおかしよう").is_empty());

        // Second confirmation reaches count == 2 -> overlaid
        h.commit("ときおか", &[Committed { start: 0, end: 4, surface: "時オカ".into(), chosen: false }], 200, |_, _| false).unwrap();
        assert_eq!(h.oov_matches("ときおかしよう"), vec![(0, 4, "時オカ")]);

        // Explicit user choice (chosen == true) overlays immediately on count == 1
        h.commit("きょうだいかがみ", &[Committed { start: 0, end: 8, surface: "兄弟鏡".into(), chosen: true }], 300, |_, _| false).unwrap();
        assert_eq!(h.oov_matches("ぶじにきょうだいかがみをげと"), vec![(3, 11, "兄弟鏡")]);

        // Pure hiragana is skipped (already covered by lattice passthrough)
        h.commit("わちゃわちゃ", &[Committed { start: 0, end: 6, surface: "わちゃわちゃ".into(), chosen: true }], 400, |_, _| false).unwrap();
        assert!(h.oov_matches("わちゃわちゃしてる").is_empty());
    }
}
