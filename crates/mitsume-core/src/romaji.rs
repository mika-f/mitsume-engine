//! Romaji typing: the IME's romaji-to-kana composer (MitsumeApp's RomajiComposer; mitsume's src/romaji.py), recording
//! which keys made which kana, and the reverse, keys that type a given kana string.
//!
//! The table is data/romaji.tsv, the one source of it: MitsumeApp generates its Swift table from the same file.

use std::sync::LazyLock;

use rustc_hash::{FxHashMap, FxHashSet};

/// The keys `start..end` (character positions in the key string) made `kana`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
    pub kana: String,
}

pub(crate) struct Table {
    /// (keys, kana) in the file's order.
    pub(crate) rules: Vec<(String, String)>,
    pub(crate) map: FxHashMap<String, String>,
    prefixes: FxHashSet<String>,
}

pub(crate) static TABLE: LazyLock<Table> = LazyLock::new(|| {
    let rules: Vec<(String, String)> = include_str!("../data/romaji.tsv")
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let (keys, kana) = line.split_once('\t').expect("romaji.tsv: keys TAB kana");
            (keys.to_string(), kana.to_string())
        })
        .collect();
    let map = rules.iter().cloned().collect();
    let prefixes = rules
        .iter()
        .flat_map(|(keys, _)| (1..keys.chars().count()).map(move |n| keys.chars().take(n).collect::<String>()))
        .collect();
    Table { rules, map, prefixes }
});

const CONSONANTS: &str = "bcdfghjklmpqrstvwxyz";

fn settle(romaji: &str) -> String {
    TABLE.map.get(romaji).cloned().unwrap_or_else(|| if romaji == "n" { "ん".into() } else { romaji.into() })
}

/// A doubled consonant ("kk", "tt") or "tc" (as in "matcha") starts with a small っ.
fn is_sokuon(pending: &str, next: char) -> bool {
    let mut chars = pending.chars();
    match (chars.next(), chars.next()) {
        (Some(first), None) => CONSONANTS.contains(first) && (next == first || (first == 't' && next == 'c')),
        _ => false,
    }
}

/// The IME's composition of `keys`, settled at the end (a trailing "n" is ん, other pending romaji stays as typed).
pub fn compose(keys: &[char]) -> Vec<Chunk> {
    let (mut chunks, mut pending, mut start) = (Vec::new(), String::new(), 0);
    for (position, &c) in keys.iter().enumerate() {
        loop {
            let key = format!("{pending}{c}");
            if TABLE.prefixes.contains(&key) {
                pending = key;
                break;
            }
            if let Some(kana) = TABLE.map.get(&key) {
                chunks.push(Chunk { start, end: position + 1, kana: kana.clone() });
                pending.clear();
                start = position + 1;
                break;
            }
            if pending.is_empty() {
                // Digits, capitals and unmapped symbols go in as typed.
                chunks.push(Chunk { start: position, end: position + 1, kana: c.to_string() });
                start = position + 1;
                break;
            }
            // `key` can never become a rule: settle what was pending, then type the character again on its own.
            let kana = if is_sokuon(&pending, c) { "っ".to_string() } else { settle(&pending) };
            chunks.push(Chunk { start, end: position, kana });
            pending.clear();
            start = position;
        }
    }
    if !pending.is_empty() {
        chunks.push(Chunk { start, end: keys.len(), kana: settle(&pending) });
    }
    chunks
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
    let mut rules: Vec<&(String, String)> = TABLE.rules.iter().collect();
    rules.sort_by_key(|(keys, _)| (keys.chars().count(), keys.clone()));
    let mut table: FxHashMap<String, String> = FxHashMap::default();
    for (keys, kana) in rules {
        table.entry(kana.clone()).or_insert_with(|| keys.clone());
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
}
