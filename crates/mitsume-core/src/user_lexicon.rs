//! User-registered custom words (nouns, fixed phrases and adjectives), overlaid onto the dictionary lattice without
//! retraining. An entry is a reading (hiragana, or the spelling of a word typed in Latin letters), a surface, a kind
//! (a surname, a given name, a place, an organization, a product or work, a common noun, a set phrase, an adjective),
//! and its history: how often the user chose it and when last.
//!
//! The engine draws the lexicon over the dictionary lattice (`Engine::user_lattice`): wherever a reading matches, one
//! edge per entry, shaped like a dictionary edge of rank 0 with the median Mozc cost of its kind (pruner never saw a
//! separate "user" kind, so the edge borrows the dictionary's), or, when the dictionary already has that surface over
//! that span, that edge with its rank set to 0. The entries whose reading is a spelling in Latin letters also lie over
//! the English word list for conversions of keys (`english::Overlay`).
//!
//! An adjective is registered once, as the dictionary writes it (ちがい 違い), and inflects (`inflections`): 違く,
//! 違かっ, 違けれ, ... are laid over the lattice too, cut where the dictionary cuts its adjectives' (高く | て). Their
//! readings are short and turn up in other words (ちがく: 地学; どっちがかった: どっちが勝った), so they get the bonus only
//! where they are surely the adjective (`Engine::overlay`).
//!
//! Pruner's score of a registered edge gets a fixed bonus (`Scoring`): `a` (half of it for a reading of one or two
//! characters) and the history's `b × ln(1 + count) × 2^(−days since last chosen / half-life)`. Settings, not
//! learning: the model is fixed, and a word works as soon as it is registered.
//!
//! The file is TSV (`UserLexicon::load` / `save`): reading, surface, kind, count, last chosen (seconds since
//! 1970-01-01T00:00:00Z; empty for never), after a header line naming the format.

use std::path::Path;

use rustc_hash::FxHashMap;

use crate::english::Overlay;
use crate::error::{Error, Result};
use crate::lexicon::kata_to_hira;

/// The first line of the file.
pub const FORMAT: &str = "# mitsume user lexicon 1";
/// The longest reading, in characters.
pub const MAX_READING_CHARS: usize = 32;
/// The longest surface, in characters.
pub const MAX_SURFACE_CHARS: usize = 64;

/// What a registered word is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// 人名姓
    Surname,
    /// 人名名
    GivenName,
    /// 地名
    Place,
    /// 組織
    Organization,
    /// 製品/作品
    Product,
    /// 一般名詞
    Noun,
    /// 固定句
    Phrase,
    /// 形容詞: inflects (`inflections`)
    Adjective,
}

impl Kind {
    pub const ALL: [Kind; 8] = [Kind::Surname, Kind::GivenName, Kind::Place, Kind::Organization, Kind::Product,
                                Kind::Noun, Kind::Phrase, Kind::Adjective];

    /// The kind's name, as the file and the IME write it.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Surname => "人名姓",
            Kind::GivenName => "人名名",
            Kind::Place => "地名",
            Kind::Organization => "組織",
            Kind::Product => "製品/作品",
            Kind::Noun => "一般名詞",
            Kind::Phrase => "固定句",
            Kind::Adjective => "形容詞",
        }
    }

    pub fn parse(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// The kind's number in the C interface (its place in `ALL`).
    pub fn index(self) -> u32 {
        Kind::ALL.iter().position(|&k| k == self).unwrap() as u32
    }

    pub fn from_index(index: u32) -> Option<Kind> {
        Kind::ALL.get(index as usize).copied()
    }

    /// The Mozc cost a registered edge of this kind carries (the dictionary never has the word, so pruner reads a
    /// stand-in): the median cost over the (reading, surface) pairs whose cheapest Mozc OSS entry is of the kind
    /// (人名姓 / 人名名 / 地名 / 組織 from Mozc's 名詞,固有名詞,人名,姓 / 人名,名 / 地域 / 組織; 製品/作品 as
    /// 名詞,固有名詞,一般; 一般名詞 as 名詞,一般; 固定句 as 感動詞; 形容詞 over the dictionary forms of the words
    /// lexicon.dict has in -い, -く, -かっ and -けれ).
    pub fn mozc_cost(self) -> i32 {
        match self {
            Kind::Surname => 7218,
            Kind::GivenName => 6666,
            Kind::Place => 7358,
            Kind::Organization => 7081,
            Kind::Product => 6655,
            Kind::Noun => 7792,
            Kind::Phrase => 4976,
            Kind::Adjective => 6296,
        }
    }
}

/// One registered word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Hiragana, or a spelling in Latin letters (lower case): see `normalize_reading`.
    pub reading: String,
    pub surface: String,
    pub kind: Kind,
    /// How often the user chose the word.
    pub count: u32,
    /// When the user chose it last, in seconds since 1970-01-01T00:00:00Z.
    pub last_selected: Option<u64>,
}

/// What an adjective's stem takes, as the dictionary cuts it (高く, 高かっ, 高けれ, ...), with what the form surely goes
/// on with: て, た, ば and the like, which follow no noun of the same reading (ちがくて), and not は, も, と or なら, which
/// do (地学は, 地学なら). って is here for the words no noun reads as (エモくって); the engine leaves it out for the others.
const ENDINGS: [(&str, &[&str]); 8] = [
    ("く", &["て", "って", "ちゃ", "ない", "なか", "なく", "なけ", "なき", "なり", "なる", "なっ", "なれ", "ね", "する", "すれ", "して",
            "した", "しな", "しよ", "しま"]),
    ("かっ", &["た"]),
    ("けれ", &["ば", "ど"]),
    ("かろ", &["う"]),
    ("けりゃ", &[""]),
    ("さ", &[]),
    ("そう", &[]),
    ("すぎ", &[]),
];

/// A form an entry is also written in (`inflections`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Form {
    pub reading: String,
    pub surface: String,
    /// What the stem takes: く, かっ, ...
    pub ending: &'static str,
    follows: &'static [&'static str],
}

impl Form {
    /// What `rest`, the reading after the form, begins with if it goes on as the form does (違かっ | た): the longest.
    pub fn goes_on_with(&self, rest: &str) -> Option<&'static str> {
        self.follows.iter().copied().filter(|f| rest.starts_with(f)).max_by_key(|f| f.len())
    }
}

/// The forms of an adjective besides the one it is registered in, which ends in い in both its reading and its surface
/// (or イ, in katakana): none for another word. One in いい (かっこいい, 気持ち良い) takes よ (かっこよく, 気持ち良く), but for
/// かわいい.
pub fn inflections(entry: &Entry) -> Vec<Form> {
    if entry.kind != Kind::Adjective {
        return Vec::new();
    }
    let (Some(mut reading), Some(mut surface)) =
        (entry.reading.strip_suffix('い').map(str::to_string), entry.surface.strip_suffix(['い', 'イ']).map(str::to_string))
    else {
        return Vec::new();
    };
    if reading.ends_with('い') && !reading.ends_with("わい") {
        reading.pop();
        reading.push('よ');
        if let Some(stem) = surface.strip_suffix(['い', 'イ']) {
            surface = format!("{stem}よ");
        }
    }
    if reading.is_empty() || surface.is_empty() {
        return Vec::new();
    }
    ENDINGS.iter()
        .map(|&(ending, follows)| Form { reading: format!("{reading}{ending}"), surface: format!("{surface}{ending}"), ending, follows })
        .filter(|f| f.reading.chars().count() <= MAX_READING_CHARS && f.surface.chars().count() <= MAX_SURFACE_CHARS)
        .collect()
}

/// The fixed bonuses on a registered edge's pruner score (`bonus`): settings, not learned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scoring {
    /// Added to every registered edge; half of it for a reading of one or two characters (short readings match
    /// everywhere).
    pub a: f32,
    /// The history's weight: `b × ln(1 + count)`, decayed by half every `half_life_days` since the word was last
    /// chosen.
    pub b: f32,
    /// The history's half-life, in days (0 or less: no decay).
    pub half_life_days: f32,
}

impl Default for Scoring {
    fn default() -> Self {
        Scoring { a: 4.0, b: 1.0, half_life_days: 30.0 }
    }
}

/// The bonus of `entry`'s edges at time `now` (seconds since the epoch).
pub fn bonus(entry: &Entry, scoring: &Scoring, now: u64) -> f32 {
    let a = if entry.reading.chars().count() <= 2 { scoring.a * 0.5 } else { scoring.a };
    if entry.count == 0 || scoring.b == 0.0 {
        return a;
    }
    let decay = match entry.last_selected {
        Some(last) if scoring.half_life_days > 0.0 => {
            let days = now.saturating_sub(last) as f64 / 86_400.0;
            0.5f64.powf(days / scoring.half_life_days as f64)
        }
        _ => 1.0,
    };
    a + (scoring.b as f64 * (1.0 + entry.count as f64).ln() * decay) as f32
}

/// The reading as the lexicon keys it: katakana as hiragana, Latin letters in lower case. An error for an empty
/// reading, one over `MAX_READING_CHARS`, or one with other characters (hiragana, ー, Latin letters and digits are
/// allowed: a word is read in kana, or typed as its spelling).
pub fn normalize_reading(reading: &str) -> Result<String> {
    let reading = reading.trim();
    let count = reading.chars().count();
    if count == 0 || count > MAX_READING_CHARS {
        return Err(Error::InvalidArgument(format!("a reading of {count} characters (1 to {MAX_READING_CHARS})")));
    }
    let mut out = String::with_capacity(reading.len());
    for c in reading.chars().map(kata_to_hira) {
        let ok = ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー' || c.is_ascii_alphanumeric();
        if !ok {
            return Err(Error::InvalidArgument(format!("the reading {reading:?}: {c:?} is not kana or a Latin letter")));
        }
        out.push(c.to_ascii_lowercase());
    }
    Ok(out)
}

fn check_surface(surface: &str) -> Result<()> {
    let count = surface.chars().count();
    if count == 0 || count > MAX_SURFACE_CHARS {
        return Err(Error::InvalidArgument(format!("a surface of {count} characters (1 to {MAX_SURFACE_CHARS})")));
    }
    if surface.chars().any(|c| c == '\t' || c == '\n' || c == '\r') {
        return Err(Error::InvalidArgument("a surface with a tab or a line break".into()));
    }
    Ok(())
}

fn is_spelling(reading: &str) -> bool {
    reading.chars().all(|c| c.is_ascii_alphabetic())
}

/// The registered words, indexed by reading.
#[derive(Debug, Default, Clone)]
pub struct UserLexicon {
    entries: Vec<Entry>,
    /// reading -> entries, in the lexicon's order
    by_reading: FxHashMap<String, Vec<u32>>,
    /// reading -> the adjectives' forms read so (`inflections`), each with its entry, in the lexicon's order
    forms: FxHashMap<String, Vec<(u32, Form)>>,
    /// spelling (Latin letters, lower case) -> (surface, entry), for the English overlay
    english: FxHashMap<String, Vec<(String, u32)>>,
    /// first char of reading (of an entry or a form) -> bitmask of reading lengths present (bit `len - 1`, max 32)
    first_char_masks: FxHashMap<char, u64>,
    max_reading: usize,
    max_spelling: usize,
}

impl UserLexicon {
    pub fn new() -> UserLexicon {
        UserLexicon::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every entry, in the order they were added (the file's order).
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The entry of (reading, surface), if registered.
    pub fn get(&self, reading: &str, surface: &str) -> Option<&Entry> {
        let reading = normalize_reading(reading).ok()?;
        self.by_reading.get(&reading)?.iter().map(|&i| &self.entries[i as usize]).find(|e| e.surface == surface)
    }

    /// The entry that writes (reading, surface), as it is registered or in one of its forms (`inflections`).
    pub fn written_by(&self, reading: &str, surface: &str) -> Option<&Entry> {
        let reading = normalize_reading(reading).ok()?;
        self.writer(&reading, surface).map(|i| &self.entries[i])
    }

    /// Adds `entry`, replacing an entry of the same reading and surface (history included: the caller passes what
    /// it wants kept). Returns the entry's place in `entries`. O(1) amortized (no full re-index).
    pub fn add(&mut self, entry: Entry) -> Result<usize> {
        let reading = normalize_reading(&entry.reading)?;
        check_surface(&entry.surface)?;
        let entry = Entry { reading, ..entry };
        if let Some(i) = self.position(&entry.reading, &entry.surface) {
            let inflects = |e: &Entry| e.kind == Kind::Adjective;
            let changed = inflects(&entry) != inflects(&self.entries[i]);
            self.entries[i] = entry;
            if changed {
                self.index();
            }
            return Ok(i);
        }
        self.entries.push(entry);
        self.index_entry(self.entries.len() - 1);
        Ok(self.entries.len() - 1)
    }

    /// Removes (reading, surface); whether it was there.
    pub fn remove(&mut self, reading: &str, surface: &str) -> bool {
        let Some(reading) = normalize_reading(reading).ok() else { return false };
        match self.position(&reading, surface) {
            Some(i) => {
                self.entries.remove(i);
                self.index();
                true
            }
            None => false,
        }
    }

    /// The user chose (reading, surface), an entry or a form of one (`written_by`), at `now`: one more use of the
    /// entry, the latest; whether it is registered.
    pub fn record_use(&mut self, reading: &str, surface: &str, now: u64) -> bool {
        let Some(reading) = normalize_reading(reading).ok() else { return false };
        match self.writer(&reading, surface) {
            Some(i) => {
                let entry = &mut self.entries[i];
                entry.count = entry.count.saturating_add(1);
                entry.last_selected = Some(now);
                true
            }
            None => false,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.index();
    }

    fn position(&self, reading: &str, surface: &str) -> Option<usize> {
        self.by_reading.get(reading)?.iter().map(|&i| i as usize).find(|&i| self.entries[i].surface == surface)
    }

    /// The entry that writes (`reading`, `surface`): the one registered so, else the first with such a form.
    fn writer(&self, reading: &str, surface: &str) -> Option<usize> {
        self.position(reading, surface)
            .or_else(|| self.forms_with_reading(reading).iter().find(|(_, f)| f.surface == surface).map(|&(i, _)| i as usize))
    }

    fn index(&mut self) {
        self.by_reading.clear();
        self.forms.clear();
        self.english.clear();
        self.first_char_masks.clear();
        self.max_reading = 0;
        self.max_spelling = 0;
        for i in 0..self.entries.len() {
            self.index_entry(i);
        }
    }

    fn index_entry(&mut self, i: usize) {
        let entry = &self.entries[i];
        let forms = inflections(entry);
        for reading in std::iter::once(&entry.reading).chain(forms.iter().map(|f| &f.reading)) {
            let rlen = reading.chars().count();
            self.max_reading = self.max_reading.max(rlen);
            if let Some(first) = reading.chars().next() {
                *self.first_char_masks.entry(first).or_insert(0) |= 1u64 << (rlen - 1);
            }
        }
        self.by_reading.entry(entry.reading.clone()).or_default().push(i as u32);
        if is_spelling(&entry.reading) {
            self.english.entry(entry.reading.clone()).or_default().push((entry.surface.clone(), i as u32));
            self.max_spelling = self.max_spelling.max(entry.reading.chars().count());
        }
        for form in forms {
            self.forms.entry(form.reading.clone()).or_default().push((i as u32, form));
        }
    }

    /// Bitmask of reading lengths present starting with `first` (bit `len - 1`).
    pub fn length_mask_for(&self, first: char) -> u64 {
        self.first_char_masks.get(&first).copied().unwrap_or(0)
    }

    /// The entries read exactly `reading` (hiragana, as the lattice's reading is), in the lexicon's order.
    pub fn with_reading(&self, reading: &str) -> &[u32] {
        self.by_reading.get(reading).map_or(&[], |v| v.as_slice())
    }

    /// The forms read exactly `reading` (`inflections`), each with its entry, in the lexicon's order.
    pub fn forms_with_reading(&self, reading: &str) -> &[(u32, Form)] {
        self.forms.get(reading).map_or(&[], |v| v.as_slice())
    }

    /// The longest reading, of an entry or a form, in characters (0 when empty).
    pub fn max_reading_chars(&self) -> usize {
        self.max_reading
    }

    /// The entries whose reading is a spelling in Latin letters, laid over the English word list.
    pub fn english_overlay(&self) -> Overlay<'_> {
        Overlay { words: &self.english, max_len: self.max_spelling }
    }

    // ------------------------------------------------------------------------
    // The file

    pub fn load(path: &Path) -> Result<UserLexicon> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
        Self::parse(&text, path)
    }

    /// The same from the file's text (`path` names it in errors).
    pub fn parse(text: &str, path: &Path) -> Result<UserLexicon> {
        let mut lexicon = UserLexicon::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |what: &str| Error::format(path, format!("line {}: {what}", number + 1));
            let fields: Vec<&str> = line.split('\t').collect();
            let [reading, surface, kind, rest @ ..] = fields.as_slice() else {
                return Err(bad("reading TAB surface TAB kind [TAB count TAB last chosen]"));
            };
            let kind = Kind::parse(kind).ok_or_else(|| bad(&format!("unknown kind {kind:?}")))?;
            let count = match rest.first() {
                Some(c) if !c.is_empty() => c.parse().map_err(|_| bad("the count is not an integer"))?,
                _ => 0,
            };
            let last_selected = match rest.get(1) {
                Some(t) if !t.is_empty() => Some(t.parse().map_err(|_| bad("the time last chosen is not an integer"))?),
                _ => None,
            };
            let entry = Entry { reading: reading.to_string(), surface: surface.to_string(), kind, count, last_selected };
            lexicon.add(entry).map_err(|e| bad(&e.to_string()))?;
        }
        Ok(lexicon)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_tsv()).map_err(|source| Error::Io { path: path.into(), source })
    }

    pub fn to_tsv(&self) -> String {
        let mut out = format!("{FORMAT}\n# reading\tsurface\tkind\tcount\tlast chosen (seconds since 1970-01-01T00:00:00Z)\n");
        for e in &self.entries {
            let last = e.last_selected.map(|t| t.to_string()).unwrap_or_default();
            out.push_str(&format!("{}\t{}\t{}\t{}\t{}\n", e.reading, e.surface, e.kind.name(), e.count, last));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(reading: &str, surface: &str, kind: Kind) -> Entry {
        Entry { reading: reading.into(), surface: surface.into(), kind, count: 0, last_selected: None }
    }

    #[test]
    fn readings_are_normalized_and_checked() {
        assert_eq!(normalize_reading("ミノキシ").unwrap(), "みのきし");
        assert_eq!(normalize_reading(" GitHub ").unwrap(), "github");
        assert_eq!(normalize_reading("らーめん").unwrap(), "らーめん");
        assert!(normalize_reading("").is_err());
        assert!(normalize_reading("箕岸").is_err());
        assert!(normalize_reading(&"あ".repeat(MAX_READING_CHARS + 1)).is_err());
        assert!(check_surface("").is_err() && check_surface("a\tb").is_err() && check_surface("箕岸").is_ok());
    }

    #[test]
    fn kinds_have_names_numbers_and_costs() {
        for (i, kind) in Kind::ALL.into_iter().enumerate() {
            assert_eq!(Kind::parse(kind.name()), Some(kind));
            assert_eq!((kind.index(), Kind::from_index(i as u32)), (i as u32, Some(kind)));
            assert!(kind.mozc_cost() > 0);
        }
        assert_eq!(Kind::parse("動詞"), None);
        assert_eq!(Kind::from_index(8), None);
        // Median Mozc OSS costs for core proper-noun kinds
        assert_eq!([Kind::Surname, Kind::GivenName, Kind::Place, Kind::Organization].map(Kind::mozc_cost), [7218, 6666, 7358, 7081]);
    }

    #[test]
    fn entries_are_added_replaced_removed_and_used() {
        let mut lexicon = UserLexicon::new();
        assert_eq!(lexicon.add(entry("みのきし", "箕岸", Kind::Surname)).unwrap(), 0);
        assert_eq!(lexicon.add(entry("ミノキシ", "蓑岸", Kind::Surname)).unwrap(), 1);
        assert_eq!(lexicon.add(entry("github", "GitHub", Kind::Product)).unwrap(), 2);
        // the same reading and surface again: replaced in place, with the new kind
        assert_eq!(lexicon.add(entry("みのきし", "箕岸", Kind::Place)).unwrap(), 0);
        assert_eq!(lexicon.len(), 3);
        assert_eq!(lexicon.get("ミノキシ", "箕岸").unwrap().kind, Kind::Place);
        assert_eq!(lexicon.with_reading("みのきし"), [0, 1]);
        assert!(lexicon.with_reading("みの").is_empty());
        assert_eq!(lexicon.max_reading_chars(), 6);
        let overlay = lexicon.english_overlay();
        assert_eq!(overlay.words.get("github").unwrap(), &[("GitHub".to_string(), 2)]);
        assert_eq!(overlay.max_len, 6);
        assert!(lexicon.record_use("みのきし", "箕岸", 1_000) && !lexicon.record_use("みのきし", "簑岸", 1_000));
        assert!(lexicon.record_use("みのきし", "箕岸", 2_000));
        let used = lexicon.get("みのきし", "箕岸").unwrap();
        assert_eq!((used.count, used.last_selected), (2, Some(2_000)));
        assert!(lexicon.remove("みのきし", "蓑岸") && !lexicon.remove("みのきし", "蓑岸"));
        assert_eq!(lexicon.with_reading("みのきし"), [0]);
        assert_eq!(lexicon.entries().iter().map(|e| e.surface.as_str()).collect::<Vec<_>>(), ["箕岸", "GitHub"]);
        assert!(lexicon.add(entry("", "x", Kind::Noun)).is_err());
        assert!(lexicon.add(entry("あ", "", Kind::Noun)).is_err());
        lexicon.clear();
        assert!(lexicon.is_empty() && lexicon.with_reading("みのきし").is_empty());
    }

    #[test]
    fn an_adjective_inflects() {
        let forms = |reading: &str, surface: &str| -> Vec<(String, String)> {
            inflections(&entry(reading, surface, Kind::Adjective)).into_iter().map(|f| (f.reading, f.surface)).collect()
        };
        let pair = |r: &str, s: &str| (r.to_string(), s.to_string());
        assert_eq!(forms("ちがい", "違い"),
                   [pair("ちがく", "違く"), pair("ちがかっ", "違かっ"), pair("ちがけれ", "違けれ"), pair("ちがかろ", "違かろ"),
                    pair("ちがけりゃ", "違けりゃ"), pair("ちがさ", "違さ"), pair("ちがそう", "違そう"),
                    pair("ちがすぎ", "違すぎ")]);
        assert_eq!(forms("やばい", "ヤバイ")[0], pair("やばく", "ヤバく"));
        // いい takes よ, kanji and kana; かわいい does not
        assert_eq!(forms("かっこいい", "カッコいい")[1], pair("かっこよかっ", "カッコよかっ"));
        assert_eq!(forms("きもちいい", "気持ち良い")[0], pair("きもちよく", "気持ち良く"));
        assert_eq!(forms("かわいい", "カワイイ")[0], pair("かわいく", "カワイく"));
        // nothing to inflect: no い (nor one with a variation selector), nothing before it, another kind, too long a form
        for (reading, surface) in [("ちがう", "違う"), ("きれい", "綺麗"), ("い", "い"), ("emoi", "エモい"), ("ちがい", "違い\u{fe0f}")] {
            assert!(forms(reading, surface).is_empty(), "{surface}");
        }
        assert!(inflections(&entry("ちがい", "違い", Kind::Noun)).is_empty());
        let long = "あ".repeat(MAX_READING_CHARS - 1) + "い";
        assert!(forms(&long, "長い").iter().all(|(r, _)| r.chars().count() <= MAX_READING_CHARS));
        // what a form goes on with
        let ku = &inflections(&entry("ちがい", "違い", Kind::Adjective))[0];
        for (rest, begins) in [("て", "て"), ("ってさ", "って"), ("なかった", "なか"), ("ねえ", "ね"), ("してほしい", "して")] {
            assert_eq!(ku.goes_on_with(rest), Some(begins));
        }
        for rest in ["", "ぶ", "は", "なら", "の", "くろい", "しつ"] {
            assert_eq!(ku.goes_on_with(rest), None, "{rest}");
        }
    }

    #[test]
    fn an_adjectives_forms_are_found_and_count_as_its_use() {
        let mut lexicon = UserLexicon::new();
        lexicon.add(entry("ちがい", "違い", Kind::Adjective)).unwrap();
        lexicon.add(entry("ちがかっ", "値がかっ", Kind::Noun)).unwrap();
        assert_eq!(lexicon.len(), 2, "the forms are no entries");
        let found: Vec<(u32, &str)> = lexicon.forms_with_reading("ちがく").iter().map(|(i, f)| (*i, f.surface.as_str())).collect();
        assert_eq!(found, [(0, "違く")]);
        assert_eq!(lexicon.max_reading_chars(), 5);
        assert!(lexicon.get("ちがく", "違く").is_none() && lexicon.written_by("チガク", "違く").is_some());
        assert!(lexicon.record_use("ちがく", "違く", 1_000) && lexicon.record_use("ちがかっ", "違かっ", 2_000));
        assert!(!lexicon.record_use("ちがく", "地学", 3_000));
        let used = lexicon.get("ちがい", "違い").unwrap();
        assert_eq!((used.count, used.last_selected), (2, Some(2_000)));
        // the file has the word as registered
        assert!(lexicon.to_tsv().contains("ちがい\t違い\t形容詞\t2\t2000\n") && !lexicon.to_tsv().contains("違く"));
        // registered again as a noun: no forms; and back
        lexicon.add(entry("ちがい", "違い", Kind::Noun)).unwrap();
        assert!(lexicon.forms_with_reading("ちがく").is_empty());
        lexicon.add(entry("ちがい", "違い", Kind::Adjective)).unwrap();
        assert_eq!(lexicon.forms_with_reading("ちがく").len(), 1);
        assert!(lexicon.remove("ちがい", "違い") && lexicon.forms_with_reading("ちがく").is_empty());
    }

    #[test]
    fn the_file_round_trips() {
        let mut lexicon = UserLexicon::new();
        lexicon.add(Entry { count: 3, last_selected: Some(1_760_000_000), ..entry("みのきし", "箕岸", Kind::Surname) }).unwrap();
        lexicon.add(entry("github", "GitHub", Kind::Product)).unwrap();
        let text = lexicon.to_tsv();
        assert!(text.starts_with(FORMAT));
        assert!(text.contains("みのきし\t箕岸\t人名姓\t3\t1760000000\n"));
        assert!(text.contains("github\tGitHub\t製品/作品\t0\t\n"));
        let path = Path::new("user.tsv");
        let again = UserLexicon::parse(&text, path).unwrap();
        assert_eq!(again.entries(), lexicon.entries());
        // three fields are enough; comments and blank lines are skipped; errors name the line
        let short = UserLexicon::parse("# a comment\n\nほざい\t保在\t地名\n", path).unwrap();
        assert_eq!(short.entries(), [entry("ほざい", "保在", Kind::Place)]);
        let bad = UserLexicon::parse("ほざい\t保在\t動詞\n", path).unwrap_err().to_string();
        assert!(bad.contains("line 1") && bad.contains("動詞"), "{bad}");
        assert!(UserLexicon::parse("ほざい\t保在\n", path).is_err());
        assert!(UserLexicon::parse("ほざい\t保在\t地名\tx\n", path).is_err());
    }

    #[test]
    fn the_bonus_is_a_and_the_decayed_history() {
        let scoring = Scoring::default();
        let plain = entry("みのきし", "箕岸", Kind::Surname);
        assert_eq!(bonus(&plain, &scoring, 0), 4.0);
        assert_eq!(bonus(&entry("き", "木", Kind::Noun), &scoring, 0), 2.0, "half for a reading of one or two characters");
        assert_eq!(bonus(&entry("きし", "岸", Kind::Noun), &scoring, 0), 2.0);
        let day = 86_400;
        let used = Entry { count: 3, last_selected: Some(100 * day), ..plain.clone() };
        let ln4 = (4f64).ln() as f32;
        assert!((bonus(&used, &scoring, 100 * day) - (4.0 + ln4)).abs() < 1e-6, "just chosen: the whole history");
        assert!((bonus(&used, &scoring, 130 * day) - (4.0 + ln4 * 0.5)).abs() < 1e-6, "one half-life later: half");
        assert!((bonus(&used, &scoring, 190 * day) - (4.0 + ln4 * 0.125)).abs() < 1e-6);
        assert!((bonus(&used, &scoring, 50 * day) - (4.0 + ln4)).abs() < 1e-6, "a clock set back: no decay");
        let never = Entry { count: 3, last_selected: None, ..plain.clone() };
        assert!((bonus(&never, &scoring, 0) - (4.0 + ln4)).abs() < 1e-6, "a count without a time: no decay");
        let no_decay = Scoring { half_life_days: 0.0, ..scoring };
        assert!((bonus(&used, &no_decay, 1000 * day) - (4.0 + ln4)).abs() < 1e-6);
        let off = Scoring { a: 0.0, b: 0.0, ..scoring };
        assert_eq!(bonus(&used, &off, 100 * day), 0.0);
    }
}
