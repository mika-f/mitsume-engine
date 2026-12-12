//! Romaji typing: the IME's romaji-to-kana composer (MitsumeApp's RomajiComposer; mitsume's src/romaji.py), recording
//! which keys made which kana, and the reverse, keys that type a given kana string.
//!
//! The built-in default table is `data/romaji.tsv`, and callers may supply any custom UTF-8 `RomajiTable` at runtime
//! (including non-BMP Unicode scalars such as `𛀆` U+1B006, emoji, IVS, or custom layouts).

use std::path::Path;
use std::sync::LazyLock;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{Error, Result};

const CONSONANTS: &str = "bcdfghjklmpqrstvwxyz";
const SMALL_KANA: &str = "ぁぃぅぇぉゃゅょゎっヵヶ";
const SMALL_VOWEL: [(char, char); 5] = [('ぁ', 'a'), ('ぃ', 'i'), ('ぅ', 'u'), ('ぇ', 'e'), ('ぉ', 'o')];
const MAX_CARRY_DEPTH: usize = 8;

/// The keys `start..end` (Unicode scalar positions in the key string) made `kana`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
    pub kana: String,
}

/// One rule in a UTF-8 romaji table: typing `keys` emits `output`, optionally leaving `next_input` pending for the
/// next keystroke (the optional third column in Mozc / Google Japanese Input TSV tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomajiRule {
    pub keys: String,
    pub output: String,
    pub next_input: String,
}

impl RomajiRule {
    pub fn new(keys: impl Into<String>, output: impl Into<String>) -> Self {
        Self { keys: keys.into(), output: output.into(), next_input: String::new() }
    }

    pub fn with_next_input(keys: impl Into<String>, output: impl Into<String>, next_input: impl Into<String>) -> Self {
        Self { keys: keys.into(), output: output.into(), next_input: next_input.into() }
    }
}

/// A compiled UTF-8 romaji-to-text table.
#[derive(Debug, Clone)]
pub struct RomajiTable {
    rules: Vec<RomajiRule>,
    map: FxHashMap<String, RomajiRule>,
    prefixes: FxHashSet<String>,
    /// The vowel each one-kana rule ends in (for `english::odd_chunks`).
    vowel: FxHashMap<char, char>,
    /// Kana + small kana combinations present in this table (for `english::odd_chunks`).
    attach: FxHashSet<(char, char)>,
}

fn contains_forbidden_control(s: &str) -> bool {
    s.chars().any(|c| matches!(c, '\t' | '\n' | '\r' | '\0'))
}

fn validate_rule(rule: &RomajiRule) -> Result<()> {
    if rule.keys.is_empty() {
        return Err(Error::InvalidArgument("romaji rule keys must not be empty".into()));
    }
    if contains_forbidden_control(&rule.keys) {
        return Err(Error::InvalidArgument("romaji rule keys cannot contain tab, newline, or NUL".into()));
    }
    if rule.output.is_empty() {
        return Err(Error::InvalidArgument("romaji rule output must not be empty".into()));
    }
    if contains_forbidden_control(&rule.output) {
        return Err(Error::InvalidArgument("romaji rule output cannot contain tab, newline, or NUL".into()));
    }
    if contains_forbidden_control(&rule.next_input) {
        return Err(Error::InvalidArgument("romaji rule next_input cannot contain tab, newline, or NUL".into()));
    }
    Ok(())
}

impl RomajiTable {
    /// The built-in default table loaded from `data/romaji.tsv`.
    pub fn default_table() -> &'static RomajiTable {
        &TABLE
    }

    /// Builds a validated table from `rules`. Duplicate `keys` override earlier entries in place while preserving
    /// display order.
    pub fn from_rules(rules: Vec<RomajiRule>) -> Result<RomajiTable> {
        let mut deduped: Vec<RomajiRule> = Vec::with_capacity(rules.len());
        let mut index_by_key: FxHashMap<String, usize> = FxHashMap::default();
        for rule in rules {
            validate_rule(&rule)?;
            if let Some(&idx) = index_by_key.get(&rule.keys) {
                deduped[idx] = rule;
            } else {
                index_by_key.insert(rule.keys.clone(), deduped.len());
                deduped.push(rule);
            }
        }
        Ok(Self::from_validated(deduped))
    }

    /// Parses a UTF-8 TSV romaji table (`keys<TAB>output` or `keys<TAB>output<TAB>next_input`).
    /// Strips an optional UTF-8 BOM, normalizes CRLF/CR, ignores blank lines and `#` comments without a tab
    /// (so `#\t＃` is still accepted as a rule).
    pub fn from_tsv(raw: &str) -> Result<RomajiTable> {
        let text = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
        let mut rules = Vec::new();
        for (offset, raw_line) in text.split('\n').enumerate() {
            let line_no = offset + 1;
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if line.is_empty() || (line.starts_with('#') && !line.contains('\t')) {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let rule = match fields.as_slice() {
                [keys, output] => RomajiRule::new(*keys, *output),
                [keys, output, next_input] => RomajiRule::with_next_input(*keys, *output, *next_input),
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "romaji table line {line_no}: expected 2 or 3 tab-separated fields"
                    )));
                }
            };
            validate_rule(&rule).map_err(|e| Error::InvalidArgument(format!("romaji table line {line_no}: {e}")))?;
            rules.push(rule);
        }
        Self::from_rules(rules)
    }

    /// Loads a UTF-8 TSV romaji table from disk.
    pub fn load(path: &Path) -> Result<RomajiTable> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        Self::from_tsv(&text).map_err(|e| Error::format(path, e.to_string()))
    }

    fn from_validated(rules: Vec<RomajiRule>) -> RomajiTable {
        let mut map: FxHashMap<String, RomajiRule> = FxHashMap::default();
        let mut prefixes: FxHashSet<String> = FxHashSet::default();
        for rule in &rules {
            map.insert(rule.keys.clone(), rule.clone());
            let chars: Vec<char> = rule.keys.chars().collect();
            for n in 1..chars.len() {
                prefixes.insert(chars[..n].iter().collect());
            }
        }
        let mut sorted: Vec<&RomajiRule> = rules.iter().collect();
        sorted.sort_by_key(|r| std::cmp::Reverse(r.keys.chars().count()));
        let mut vowel = FxHashMap::default();
        for rule in sorted {
            let mut chars = rule.output.chars();
            let Some(last) = rule.keys.chars().last() else { continue };
            if let (Some(c), None) = (chars.next(), chars.next()) {
                if !SMALL_KANA.contains(c) && "aiueo".contains(last) {
                    vowel.insert(c, last);
                }
            }
        }
        vowel.extend([('ゃ', 'a'), ('ゅ', 'u'), ('ょ', 'o')]);
        vowel.extend(SMALL_VOWEL);

        let mut attach: FxHashSet<(char, char)> = rules
            .iter()
            .filter_map(|rule| {
                let chars: Vec<char> = rule.output.chars().collect();
                (chars.len() == 2 && SMALL_KANA.contains(chars[1])).then(|| (chars[0], chars[1]))
            })
            .collect();
        attach.extend([('す', 'ぃ'), ('ず', 'ぃ')]);

        RomajiTable { rules, map, prefixes, vowel, attach }
    }

    pub fn rules(&self) -> &[RomajiRule] {
        &self.rules
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn get(&self, keys: &str) -> Option<&RomajiRule> {
        self.map.get(keys)
    }

    pub(crate) fn vowel(&self) -> &FxHashMap<char, char> {
        &self.vowel
    }

    pub(crate) fn attach(&self) -> &FxHashSet<(char, char)> {
        &self.attach
    }

    fn settle(&self, romaji: &str) -> String {
        self.map
            .get(romaji)
            .map(|r| r.output.clone())
            .unwrap_or_else(|| if romaji == "n" { "ん".into() } else { romaji.into() })
    }

    /// Composes `keys` into chunks using this table, settled at the end (matching Swift `RomajiComposer`).
    pub fn compose(&self, keys: &[char]) -> Vec<Chunk> {
        let mut chunks: Vec<Chunk> = Vec::new();
        let mut pending = String::new();
        let mut start = 0usize;

        for (position, &c) in keys.iter().enumerate() {
            let mut carry_depth = 0usize;
            loop {
                let key = format!("{pending}{c}");
                if self.prefixes.contains(&key) {
                    pending = key;
                    break;
                }
                if let Some(rule) = self.map.get(&key) {
                    if rule.next_input.is_empty() {
                        chunks.push(Chunk { start, end: position + 1, kana: rule.output.clone() });
                        pending.clear();
                        start = position + 1;
                    } else {
                        let key_chars = key.chars().count();
                        let next_chars = rule.next_input.chars().count();
                        let end = if key_chars > next_chars && key.ends_with(&rule.next_input) {
                            (position + 1).saturating_sub(next_chars).max(start + 1)
                        } else {
                            position + 1
                        };
                        chunks.push(Chunk { start, end, kana: rule.output.clone() });
                        start = end;
                        pending.clear();
                        if carry_depth < MAX_CARRY_DEPTH && self.prefixes.contains(&rule.next_input) {
                            pending = rule.next_input.clone();
                        } else if !rule.next_input.is_empty() {
                            let tail = self.settle(&rule.next_input);
                            if let Some(last) = chunks.last_mut() {
                                last.kana.push_str(&tail);
                            }
                        }
                    }
                    break;
                }
                if pending.is_empty() {
                    // Digits, capitals and unmapped symbols go in as typed.
                    chunks.push(Chunk { start: position, end: position + 1, kana: c.to_string() });
                    start = position + 1;
                    break;
                }
                // `key` can never become a rule: settle what was pending, then type `c` again.
                if let Some(pending_rule) = self.map.get(&pending) {
                    if position > start {
                        chunks.push(Chunk { start, end: position, kana: pending_rule.output.clone() });
                        start = position;
                    } else if let Some(last) = chunks.last_mut() {
                        last.kana.push_str(&pending_rule.output);
                    }
                    if pending_rule.next_input.is_empty() || carry_depth >= MAX_CARRY_DEPTH {
                        pending.clear();
                    } else if self.prefixes.contains(&pending_rule.next_input) {
                        pending = pending_rule.next_input.clone();
                        carry_depth += 1;
                    } else {
                        let tail = self.settle(&pending_rule.next_input);
                        if let Some(last) = chunks.last_mut() {
                            last.kana.push_str(&tail);
                        }
                        pending.clear();
                    }
                } else {
                    let kana = if is_sokuon(&pending, c) { "っ".to_string() } else { self.settle(&pending) };
                    if position > start {
                        chunks.push(Chunk { start, end: position, kana });
                        start = position;
                    } else if let Some(last) = chunks.last_mut() {
                        last.kana.push_str(&kana);
                    }
                    pending.clear();
                }
            }
        }
        if !pending.is_empty() {
            let settled = self.settle(&pending);
            if keys.len() > start {
                chunks.push(Chunk { start, end: keys.len(), kana: settled });
            } else if let Some(last) = chunks.last_mut() {
                last.kana.push_str(&settled);
            }
        }
        chunks
    }
}

pub(crate) static TABLE: LazyLock<RomajiTable> = LazyLock::new(|| {
    RomajiTable::from_tsv(include_str!("../data/romaji.tsv")).expect("built-in romaji.tsv must be valid")
});

/// A doubled consonant ("kk", "tt") or "tc" (as in "matcha") starts with a small っ.
fn is_sokuon(pending: &str, next: char) -> bool {
    let mut chars = pending.chars();
    match (chars.next(), chars.next()) {
        (Some(first), None) => CONSONANTS.contains(first) && (next == first || (first == 't' && next == 'c')),
        _ => false,
    }
}

/// The IME's composition of `keys` using the default table, settled at the end (a trailing "n" is ん, other pending
/// romaji stays as typed).
pub fn compose(keys: &[char]) -> Vec<Chunk> {
    TABLE.compose(keys)
}

pub fn reading_of(chunks: &[Chunk]) -> String {
    chunks.iter().map(|c| c.kana.as_str()).collect()
}

pub fn hira_to_kata(text: &str) -> String {
    text.chars().map(|c| if ('\u{3041}'..='\u{3096}').contains(&c) { char::from_u32(c as u32 + 0x60).unwrap() } else { c }).collect()
}

pub fn kata_to_hira(text: &str) -> String {
    text.chars().map(crate::lexicon::kata_to_hira).collect()
}

/// The usual keys for each kana (for typing a reading): the shortest key of the table, then common choices.
static TYPE: LazyLock<FxHashMap<String, String>> = LazyLock::new(|| {
    let mut rules: Vec<&RomajiRule> = TABLE.rules.iter().collect();
    rules.sort_by_key(|r| (r.keys.chars().count(), r.keys.clone()));
    let mut table: FxHashMap<String, String> = FxHashMap::default();
    for rule in rules {
        table.entry(rule.output.clone()).or_insert_with(|| rule.keys.clone());
    }
    for (kana, keys) in [("し", "shi"), ("ち", "chi"), ("つ", "tsu"), ("ふ", "fu"), ("じ", "ji"), ("を", "wo"), ("ん", "nn"),
                         ("か", "ka"), ("く", "ku"), ("こ", "ko"), ("せ", "se"), ("しゃ", "sha"), ("しゅ", "shu"),
                         ("しょ", "sho"), ("しぇ", "she"), ("ちゃ", "cha"), ("ちゅ", "chu"), ("ちょ", "cho"), ("ちぇ", "che"),
                         ("じゃ", "ja"), ("じゅ", "ju"), ("じょ", "jo"), ("じぇ", "je"), ("う", "u"), ("い", "i"), ("うぃ", "wi"),
                         ("うぇ", "we"), ("くぁ", "kwa"), ("ぁ", "la"), ("ぃ", "li"), ("ぅ", "lu"), ("ぇ", "le"), ("ぉ", "lo"),
                         ("ゃ", "lya"), ("ゅ", "lyu"), ("ょ", "lyo"), ("っ", "ltu"), ("ゎ", "lwa"), ("・", "/"), ("〜", "~")] {
        table.insert(kana.into(), keys.into());
    }
    table
});

/// Keys that the composer turns into `text` (hiragana or katakana; anything else is typed as itself), Hepburn style:
/// a port of `type_kana` in mitsume's src/romaji.py, for building the Japanese letter model.
pub fn type_kana(text: &str) -> String {
    const SMALL: &str = "ぁぃぅぇぉゃゅょゎ";
    let text: Vec<char> = kata_to_hira(text).chars().collect();
    let mut pieces: Vec<String> = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if i + 1 < text.len() && SMALL.contains(text[i + 1]) {
            let two: String = text[i..i + 2].iter().collect();
            if let Some(keys) = TYPE.get(&two) {
                pieces.push(keys.clone());
                i += 2;
                continue;
            }
        }
        let one = text[i].to_string();
        pieces.push(TYPE.get(&one).cloned().unwrap_or(one));
        i += 1;
    }
    let mut keys = String::new();
    for (k, piece) in pieces.iter().enumerate() {
        let after = pieces.get(k + 1).and_then(|p| p.chars().next());
        let consonant = after.filter(|c| CONSONANTS.contains(*c));
        let piece = match (piece.as_str(), consonant) {
            ("nn", Some(c)) if !"ny".contains(c) => "n".to_string(), // ん before a consonant: one n is enough
            ("ltu", Some(c)) if c != 'n' => if c == 'c' { "t".into() } else { c.to_string() }, // っ: double the consonant
            _ => piece.clone(),
        };
        keys.push_str(&piece);
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunks(keys: &str) -> Vec<(usize, usize, String)> {
        compose(&keys.chars().collect::<Vec<_>>()).into_iter().map(|c| (c.start, c.end, c.kana)).collect()
    }

    #[test]
    fn composes_as_the_ime_does() {
        assert_eq!(chunks("github"), [(0, 2, "ぎ".into()), (2, 5, "てゅ".into()), (5, 6, "b".into())]);
        assert_eq!(chunks("kitte"), [(0, 2, "き".into()), (2, 3, "っ".into()), (3, 5, "て".into())]);
        assert_eq!(chunks("kanji"), [(0, 2, "か".into()), (2, 3, "ん".into()), (3, 5, "じ".into())]);
        assert_eq!(chunks("pythonno"), [(0, 2, "py".into()), (2, 5, "てょ".into()), (5, 7, "ん".into()), (7, 8, "お".into())]);
        assert_eq!(reading_of(&compose(&"hon".chars().collect::<Vec<_>>())), "ほん");
        assert_eq!(chunks("A1"), [(0, 1, "A".into()), (1, 2, "1".into())]);
    }

    #[test]
    fn types_kana_back() {
        assert_eq!(type_kana("きょうはいいてんきです"), "kyouhaiitenkidesu");
        assert_eq!(type_kana("しんぶん"), "shinbunn");
        assert_eq!(type_kana("きって"), "kitte");
        assert_eq!(type_kana("まっちゃ"), "matcha");
        assert_eq!(type_kana("こんにちは"), "konnnichiha");
    }

    #[test]
    fn custom_utf8_table_composes_non_bmp_and_next_input() {
        let tsv = "\u{FEFF}# custom UTF-8 table\nyi\t𛀆\n#\t♯\nkk\tっ\tk\nka\tか\nkan\tかん\n";
        let table = RomajiTable::from_tsv(tsv).unwrap();
        let composed = table.compose(&"yi#kkka".chars().collect::<Vec<_>>());
        assert_eq!(composed, vec![
            Chunk { start: 0, end: 2, kana: "𛀆".into() },
            Chunk { start: 2, end: 3, kana: "♯".into() },
            Chunk { start: 3, end: 4, kana: "っ".into() },
            Chunk { start: 4, end: 5, kana: "っ".into() },
            Chunk { start: 5, end: 7, kana: "か".into() },
        ]);
        assert_eq!(reading_of(&table.compose(&"kan".chars().collect::<Vec<_>>())), "かん");
        assert_eq!(reading_of(&table.compose(&"ka".chars().collect::<Vec<_>>())), "か");
    }
}
