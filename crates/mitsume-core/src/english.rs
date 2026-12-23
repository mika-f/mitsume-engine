//! English words typed in romaji: extra lattice edges over the raw key sequence so mixed Japanese/English
//! inputs (e.g. "github") can be converted directly without switching input modes.
//!
//! The IME passes the keys and which keys made which kana (`romaji::Chunk`). "github" is composed ぎ|てゅ|b; the
//! usual lattice over that reading cannot write GitHub. The edges added here (`special_edges`) write English words
//! and the keys as typed, and lead back into the lattice where a word ends inside a romaji chunk. Pruner never saw
//! them: the engine scores them by rule, and ranks the paths through them with the rest by the CRF.
//!
//! The word list and the two letter models come from one data file (`EnglishLexicon::build` writes it from the
//! counted words and the dictionary; `open` reads it).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use memmap2::Mmap;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::dictionary::Dictionary;
use crate::error::{Error, Result};
use crate::lexicon::MAX_SPAN;
use crate::romaji::{compose, hira_to_kata, reading_of, type_kana, Chunk, RomajiTable};

const FORMAT: &str = "mitsume-english 1";
const SMALL_KANA: &str = "ぁぃぅぇぉゃゅょゎっヵヶ";

fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// A character n-gram model (add-k, the longest seen context) over lower-case letter strings: `LetterModel` in
/// english.py. This one counts, to build the data file; `PackedModel` scores.
pub struct LetterModel {
    bounds: bool,
    counts: FxHashMap<String, f64>,
    context: FxHashMap<String, f64>,
}

impl LetterModel {
    const N: usize = 4;
    const K: f64 = 0.1;
    const VOCAB: f64 = 28.0;

    fn text(&self, word: &str) -> Vec<char> {
        if self.bounds {
            "^".repeat(Self::N - 1).chars().chain(word.chars()).chain(['$']).collect()
        } else {
            word.chars().collect()
        }
    }

    /// From (word, weight), in this order (the sums are accumulated in it, as Python does).
    pub fn build<'a>(words: impl IntoIterator<Item = (&'a str, f64)>, bounds: bool) -> LetterModel {
        let mut model = LetterModel { bounds, counts: FxHashMap::default(), context: FxHashMap::default() };
        for (word, weight) in words {
            let text = model.text(word);
            for i in (if bounds { Self::N - 1 } else { 0 })..text.len() {
                for order in 1..=Self::N {
                    if order > i + 1 {
                        break;
                    }
                    let gram: String = text[i + 1 - order..=i].iter().collect();
                    let context: String = text[i + 1 - order..i].iter().collect();
                    *model.counts.entry(gram).or_default() += weight;
                    *model.context.entry(context).or_default() += weight;
                }
            }
        }
        model
    }

    /// The score `PackedModel::logp` must give.
    #[cfg(test)]
    fn logp(&self, word: &str) -> f64 {
        let text = self.text(word);
        let mut total = 0.0;
        for i in (if self.bounds { Self::N - 1 } else { 0 })..text.len() {
            for order in (1..=Self::N).rev() {
                if order > i + 1 {
                    continue;
                }
                let context: String = text[i + 1 - order..i].iter().collect();
                let seen = self.context.get(&context).copied().unwrap_or(0.0);
                if seen > 0.0 || order == 1 {
                    let gram: String = text[i + 1 - order..=i].iter().collect();
                    let count = self.counts.get(&gram).copied().unwrap_or(0.0);
                    total += ((count + Self::K) / (seen + Self::K * Self::VOCAB)).ln();
                    break;
                }
            }
        }
        total
    }
}

/// The weights of n-grams of at most `LetterModel::N` characters. An ASCII one is its bytes in a u32, looked up by
/// binary search: 12 bytes each, where a hash map of strings takes about 80.
#[derive(Default)]
struct Grams {
    keys: Vec<u32>,
    values: Vec<f64>,
    /// Those that do not fit in a key.
    others: FxHashMap<String, f64>,
}

impl Grams {
    /// The key of `gram`: its bytes, zero-padded (no gram holds a NUL).
    fn key(gram: impl Iterator<Item = char>) -> Option<u32> {
        let mut key = [0u8; 4];
        for (i, c) in gram.enumerate() {
            if i == key.len() || !c.is_ascii() || c == '\0' {
                return None;
            }
            key[i] = c as u8;
        }
        Some(u32::from_be_bytes(key))
    }

    /// From the file's rows; the last one of a gram counts.
    fn new(mut rows: Vec<(u32, f64)>, others: FxHashMap<String, f64>) -> Grams {
        rows.sort_by_key(|row| row.0);
        let mut grams = Grams { keys: Vec::with_capacity(rows.len()), values: Vec::with_capacity(rows.len()), others };
        for (key, value) in rows {
            if grams.keys.last() == Some(&key) {
                *grams.values.last_mut().unwrap() = value;
            } else {
                grams.keys.push(key);
                grams.values.push(value);
            }
        }
        grams
    }

    fn get(&self, gram: &[char]) -> f64 {
        match Self::key(gram.iter().copied()) {
            Some(key) => self.keys.binary_search(&key).map_or(0.0, |i| self.values[i]),
            None => self.others.get(&gram.iter().collect::<String>()).copied().unwrap_or(0.0),
        }
    }
}

/// A `LetterModel` read from the data file.
struct PackedModel {
    bounds: bool,
    counts: Grams,
    context: Grams,
}

impl PackedModel {
    fn logp(&self, word: &str) -> f64 {
        let first = if self.bounds { LetterModel::N - 1 } else { 0 };
        let mut text = vec!['^'; first];
        text.extend(word.chars());
        if self.bounds {
            text.push('$');
        }
        let mut total = 0.0;
        for i in first..text.len() {
            for order in (1..=LetterModel::N.min(i + 1)).rev() {
                let seen = self.context.get(&text[i + 1 - order..i]);
                if seen > 0.0 || order == 1 {
                    let count = self.counts.get(&text[i + 1 - order..=i]);
                    total += ((count + LetterModel::K) / (seen + LetterModel::K * LetterModel::VOCAB)).ln();
                    break;
                }
            }
        }
        total
    }
}

/// The data file's text: mapped, so that its pages are the system's to drop, or held in memory.
enum Text {
    Mapped(Mmap),
    Owned(String),
}

impl Text {
    fn as_str(&self) -> &str {
        match self {
            // SAFETY: `EnglishLexicon::open` checked it; the file is only ever replaced, never written in place.
            Text::Mapped(map) => unsafe { std::str::from_utf8_unchecked(map) },
            Text::Owned(text) => text,
        }
    }
}

/// The English words (by their lower-case spelling) and the letter models of English and of Japanese romaji.
pub struct EnglishLexicon {
    text: Text,
    /// Where each word's line starts in `text`, in the order of the words' bytes. The lines are read when looked up.
    words: Vec<u32>,
    max_len: usize,
    ascii: bool,
    en: PackedModel,
    ja: PackedModel,
}

/// Clean kana with a Mozc reading at most this cheap is a Japanese word (Mozc also lists rare readings such as
/// んば -> ンバ at high costs).
const WORD_COST: i32 = 5000;

impl EnglishLexicon {
    /// The data file's contents from english_words.tsv (word TAB count, counted in the training text) and the
    /// dictionary (for the Japanese romaji model: every 5th kana reading, typed). `EnglishLexicon` in english.py.
    pub fn build(words_path: &Path, dictionary: &Dictionary) -> Result<String> {
        let text = std::fs::read_to_string(words_path).map_err(|source| Error::Io { path: words_path.into(), source })?;
        Self::build_from(&text, words_path, dictionary)
    }

    /// The same from the words' text (`words_path` names it in errors).
    pub fn build_from(text: &str, words_path: &Path, dictionary: &Dictionary) -> Result<String> {
        const MIN_COUNT: u64 = 5;
        const MAX_LEN: usize = 24;
        const MAX_SURFACES: usize = 3;
        const MIN_SHARE: f64 = 0.02;
        let mut letters: Vec<(String, f64)> = Vec::new();
        let mut letter_index: FxHashMap<String, usize> = FxHashMap::default();
        let mut by_key: FxHashMap<String, Vec<(u64, String)>> = FxHashMap::default();
        let mut key_order: Vec<String> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let (word, count) = line.split_once('\t')
                .ok_or_else(|| Error::format(words_path, format!("line {}: word TAB count", number + 1)))?;
            let count: u64 = count.parse().map_err(|_| Error::format(words_path, format!("line {}: count", number + 1)))?;
            let lower = word.to_lowercase();
            if !word.is_empty() && word.chars().all(is_latin) {
                let i = *letter_index.entry(lower.clone()).or_insert_with(|| {
                    letters.push((lower.clone(), 0.0));
                    letters.len() - 1
                });
                letters[i].1 += (count as f64).ln_1p();
            }
            if count >= MIN_COUNT && word.chars().count() <= MAX_LEN {
                by_key.entry(lower.clone()).or_insert_with(|| {
                    key_order.push(lower.clone());
                    Vec::new()
                }).push((count, word.to_string()));
            }
        }
        let mut out = format!("{FORMAT}\n#words\n");
        for key in &key_order {
            let chars: Vec<char> = key.chars().collect();
            let kana = reading_of(&compose(&chars));
            if kana.chars().count() <= 1 && !kana.chars().any(is_latin) {
                continue; // "no", "ka", "shi": romanized Japanese syllables
            }
            let mut items = by_key[key].clone();
            items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let (top, first) = (items[0].0, items[0].1.clone());
            let plain = [key.clone(), capitalize(key), key.to_uppercase(), first];
            let surfaces: Vec<&str> = items.iter()
                .filter(|(c, w)| *c as f64 >= top as f64 * MIN_SHARE && plain.contains(w))
                .map(|(_, w)| w.as_str())
                .take(MAX_SURFACES)
                .collect();
            let count: u64 = items.iter().map(|(c, _)| c).sum();
            writeln!(out, "{key}\t{count}\t{}", surfaces.join("\t")).unwrap();
        }
        let en = LetterModel::build(letters.iter().map(|(w, c)| (w.as_str(), *c)), true);
        let readings: Vec<String> = (0..dictionary.len())
            .map(|i| dictionary.reading_text(i))
            .filter(|r| !r.is_empty() && r.chars().all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー'))
            .step_by(5)
            .map(|r| type_kana(&r))
            .collect();
        let ja = LetterModel::build(readings.iter().map(|r| (r.as_str(), 1.0)), false);
        for (name, model) in [("en", &en), ("ja", &ja)] {
            for (section, table) in [("grams", &model.counts), ("contexts", &model.context)] {
                writeln!(out, "#{name} {section} {}", model.bounds as u8).unwrap();
                let mut rows: Vec<(&String, &f64)> = table.iter().collect();
                rows.sort_by(|a, b| a.0.cmp(b.0));
                for (gram, value) in rows {
                    writeln!(out, "{gram}\t{value}").unwrap();
                }
            }
        }
        Ok(out)
    }

    pub fn open(path: &Path) -> Result<EnglishLexicon> {
        let io = |source| Error::Io { path: path.into(), source };
        let file = std::fs::File::open(path).map_err(io)?;
        // SAFETY: the mapping is read-only; the file is only ever replaced, never written in place.
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        std::str::from_utf8(&map).map_err(|e| io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))?;
        Self::index(Text::Mapped(map), path)
    }

    /// The same from the file's text (`path` names it in errors).
    pub fn parse(text: &str, path: &Path) -> Result<EnglishLexicon> {
        Self::index(Text::Owned(text.to_string()), path)
    }

    fn index(source: Text, path: &Path) -> Result<EnglishLexicon> {
        /// A model being read: its bounds, and for "grams" and "contexts" the packed rows and the others.
        type Rows = (Vec<(u32, f64)>, FxHashMap<String, f64>);
        let bad = |message: &str| Error::format(path, message);
        let text = source.as_str();
        if u32::try_from(text.len()).is_err() {
            return Err(bad("over 4 GiB"));
        }
        let mut lines = text.lines();
        if lines.next() != Some(FORMAT) {
            return Err(bad("not an English word file of this version"));
        }
        let mut words: Vec<u32> = Vec::new();
        let mut models: FxHashMap<&str, (bool, [Rows; 2])> = FxHashMap::default();
        let mut section: Option<(&str, &str)> = None; // (model, table) or ("", "words")
        for line in lines {
            if let Some(header) = line.strip_prefix('#') {
                let parts: Vec<&str> = header.split(' ').collect();
                section = match parts.as_slice() {
                    ["words"] => Some(("", "words")),
                    [name, table, bounds] => {
                        models.entry(name).or_insert_with(|| (*bounds == "1", Default::default()));
                        Some((name, table))
                    }
                    _ => return Err(bad("unknown section")),
                };
                continue;
            }
            match section {
                Some((_, "words")) => {
                    let mut fields = line.split('\t');
                    let (Some(_), Some(count)) = (fields.next(), fields.next()) else { return Err(bad("bad word line")) };
                    count.parse::<u64>().map_err(|_| bad("bad count"))?;
                    words.push((line.as_ptr() as usize - text.as_ptr() as usize) as u32);
                }
                Some((name, table)) => {
                    let Some((gram, value)) = line.split_once('\t') else { return Err(bad("bad gram line")) };
                    let value: f64 = value.parse().map_err(|_| bad("bad gram count"))?;
                    let (rows, others) = &mut models.get_mut(name).unwrap().1[usize::from(table != "grams")];
                    match Grams::key(gram.chars()) {
                        Some(key) => rows.push((key, value)),
                        None => _ = others.insert(gram.to_string(), value),
                    }
                }
                None => return Err(bad("data before a section")),
            }
        }
        let mut model = |name: &str| {
            let (bounds, [counts, context]) = models.remove(name).ok_or_else(|| bad("missing models"))?;
            Ok(PackedModel { bounds, counts: Grams::new(counts.0, counts.1), context: Grams::new(context.0, context.1) })
        };
        let (en, ja) = (model("en")?, model("ja")?);
        words.sort_by_cached_key(|&at| word_line(text, at).0); // stable: of a repeated word, the last line counts
        let repeated: Vec<bool> = words.iter().enumerate()
            .map(|(i, &at)| words.get(i + 1).is_some_and(|&next| word_line(text, next).0 == word_line(text, at).0))
            .collect();
        let mut repeated = repeated.into_iter();
        words.retain(|_| !repeated.next().unwrap());
        words.shrink_to_fit();
        let max_len = words.iter().map(|&at| word_line(text, at).0.chars().count()).max().unwrap_or(0);
        let ascii = words.iter().all(|&at| word_line(text, at).0.is_ascii());
        Ok(EnglishLexicon { text: source, words, max_len, ascii, en, ja })
    }

    /// The longest listed spelling, in characters.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Whether every listed spelling is ASCII.
    pub fn is_ascii(&self) -> bool {
        self.ascii
    }

    /// The number of listed words.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// A listed word's total count and casings, by its lower-case spelling.
    pub fn entry(&self, key: &str) -> Option<(u64, Vec<&str>)> {
        let text = self.text.as_str();
        let i = self.words.binary_search_by_key(&key, |&at| word_line(text, at).0).ok()?;
        let mut fields = word_line(text, self.words[i]).1.split('\t');
        let count = fields.next()?.parse().ok()?;
        Some((count, fields.collect()))
    }

    /// How much more `keys` look like an English word than like Japanese romaji (log ratio per key).
    pub fn typed_score(&self, keys: &str) -> f64 {
        (self.en.logp(keys) - self.ja.logp(keys)) / keys.chars().count() as f64
    }
}

/// The word on the line of `text` that starts at `at`, and the rest of the line.
fn word_line(text: &str, at: u32) -> (&str, &str) {
    text[at as usize..].lines().next().and_then(|line| line.split_once('\t')).unwrap_or_default()
}

/// Python's str.capitalize: the first character upper case, the rest lower case.
pub(crate) fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars.flat_map(char::to_lowercase)).collect(),
        None => String::new(),
    }
}

// ----------------------------------------------------------------------------
// Odd keys

static SMALL_VOWEL: [(char, char); 5] = [('ぁ', 'a'), ('ぃ', 'i'), ('ぅ', 'u'), ('ぇ', 'e'), ('ぉ', 'o')];

/// Does a small kana typed on its own (with l / x) belong to the kana before it: a combination (て + ぃ) or a drawn-out
/// vowel (さ + ぁ, ー + ぇ)?
fn attaches(table: &RomajiTable, previous: Option<char>, small: char) -> bool {
    let Some(previous) = previous else { return false };
    if table.attach().contains(&(previous, small)) {
        return true;
    }
    match SMALL_VOWEL.iter().find(|(s, _)| *s == small) {
        Some((_, vowel)) => previous == 'ー' || table.vowel().get(&previous) == Some(vowel),
        None => false,
    }
}

/// Chunks that Japanese typing hardly makes: letters the romaji left over, and small kana typed on their own with
/// l / x that do not belong to the kana before them. っ never counts (a final っ is typed "ltu").
pub fn odd_chunks(keys: &[char], chunks: &[Chunk]) -> Vec<(usize, usize)> {
    odd_chunks_with_table(keys, chunks, RomajiTable::default_table())
}

/// Same as `odd_chunks`, using `table` for valid kana combinations and vowels.
pub fn odd_chunks_with_table(keys: &[char], chunks: &[Chunk], table: &RomajiTable) -> Vec<(usize, usize)> {
    let mut odd = Vec::new();
    let mut previous: Option<char> = None;
    for chunk in chunks {
        let small = chunk.kana.chars().all(|c| SMALL_KANA.contains(c));
        if chunk.kana.chars().any(is_latin)
            || ("lx".contains(keys[chunk.start]) && chunk.kana != "っ" && small
                && !attaches(table, previous, chunk.kana.chars().next().unwrap()))
        {
            odd.push((chunk.start, chunk.end));
        }
        if let Some(last) = chunk.kana.chars().last() {
            previous = Some(last);
        }
    }
    odd
}

// ----------------------------------------------------------------------------
// Edges

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Node {
    /// A position of the usual reading.
    Reading(usize),
    /// A key position inside a romaji chunk (where a word ends).
    Key(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A listed word over keys that did not make clean kana.
    English,
    /// A frequent listed word over clean kana that is no Japanese word.
    EnglishClean,
    /// The keys as typed.
    Typed,
    /// The kana the keys after a word make, composed afresh, back into the lattice.
    Bridge,
    /// That kana's katakana and the dictionary words over it.
    BridgeWord,
}

impl Kind {
    /// Edges that write a word over keys (two of them never follow each other directly).
    pub fn is_word(self) -> bool {
        matches!(self, Kind::English | Kind::EnglishClean | Kind::Typed)
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::English => "english",
            Kind::EnglishClean => "english_clean",
            Kind::Typed => "typed",
            Kind::Bridge => "bridge",
            Kind::BridgeWord => "bridge_word",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpecialEdge {
    pub start: Node,
    pub end: Node,
    pub surface: String,
    pub kind: Kind,
    /// The span of the usual reading the edge stands for (an edge ending inside a chunk: up to where its bridge
    /// rejoins the reading; a bridge: the reading it covers past that point).
    pub span: (usize, usize),
    /// The user's entry (its number in the user lexicon) the surface came from, for a registered spelling
    /// (`Overlay`).
    pub user: Option<u32>,
}

/// Spellings the user registered (`user_lexicon`), laid over the word list by `special_edges`: lower-case spelling
/// -> (surface, the entry's number in the user lexicon). A registered spelling is written wherever a listed word may
/// be, whatever its count, and over clean kana even when that kana is a Japanese word (the user asked for it); its
/// surfaces come before the list's casings of the same spelling.
pub struct Overlay<'a> {
    pub words: &'a FxHashMap<String, Vec<(String, u32)>>,
    /// The longest spelling, in characters.
    pub max_len: usize,
}

/// Compose keys[b..] afresh using `table` until a chunk ends on one of the original chunk ends: (kana, that key
/// position), or None if that takes more than 4 chunks.
fn bridge(keys: &[char], b: usize, bounds: &BTreeMap<usize, usize>, table: &RomajiTable) -> Option<(String, usize)> {
    for (count, chunk) in table.compose(&keys[b..]).iter().enumerate() {
        if count + 1 > 4 {
            return None;
        }
        if bounds.contains_key(&(b + chunk.end)) {
            return Some((reading_of(&table.compose(&keys[b..b + chunk.end])), b + chunk.end));
        }
    }
    None
}

/// The edges for English words, typed spans and bridges over the reading `chunks` make of `keys` (v1 settings:
/// `special_edges` in english.py with its defaults), with the user's spellings (`overlay`) among the words.
pub fn special_edges(keys: &[char], chunks: &[Chunk], dictionary: &Dictionary, english: &EnglishLexicon,
                     overlay: Option<&Overlay>) -> Vec<SpecialEdge> {
    special_edges_with_table(keys, chunks, dictionary, english, overlay, RomajiTable::default_table())
}

/// Same as `special_edges`, using `table` to re-compose bridge spans and detect odd chunks.
pub fn special_edges_with_table(keys: &[char], chunks: &[Chunk], dictionary: &Dictionary, english: &EnglishLexicon,
                                overlay: Option<&Overlay>, table: &RomajiTable) -> Vec<SpecialEdge> {
    const MAX_WORDS_PER_RUN: usize = 4;
    const MAX_TYPED_PER_RUN: usize = 3;
    const MAX_TYPED_LEN: usize = 20;
    const BRIDGE_SURFACES: usize = 3;
    const BRIDGE_EXTRA: usize = 6;
    const CLEAN_MIN_LEN: usize = 3;
    const MIN_CLEAN_COUNT: u64 = 100;
    let min_count_by_len = |len: usize| match len { 2 => 1000, 3 => 50, _ => 0 };

    let reading: Vec<char> = reading_of(chunks).chars().collect();
    let n = reading.len();
    // chunk end (key position) -> reading position; its keys are the chunk bounds
    let mut kana_at = BTreeMap::from([(0, 0)]);
    let mut p = 0;
    for chunk in chunks {
        p += chunk.kana.chars().count();
        kana_at.insert(chunk.end, p);
    }
    let odd = odd_chunks_with_table(keys, chunks, table);
    let leftover: FxHashSet<usize> = odd.iter().flat_map(|&(s, e)| s..e).collect();
    let mut bridges: FxHashMap<usize, Option<(String, usize)>> = FxHashMap::default();
    let node = |b: usize| kana_at.get(&b).map_or(Node::Key(b), |&p| Node::Reading(p));
    let bridge_ok = |b: usize, bridges: &mut FxHashMap<usize, Option<(String, usize)>>| {
        if kana_at.contains_key(&b) {
            return true;
        }
        let found = bridges.entry(b).or_insert_with(|| bridge(keys, b, &kana_at, table));
        found.as_ref().is_some_and(|(kana, _)| !kana.chars().any(is_latin))
    };

    // runs of odd chunks (gaps of at most 4 keys)
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &(s, e) in &odd {
        match runs.last_mut() {
            Some(run) if s - run.1 <= 4 => run.1 = e,
            _ => runs.push((s, e)),
        }
    }
    let run_of: FxHashMap<usize, usize> = runs.iter().enumerate().flat_map(|(r, &(g0, g1))| (g0..g1).map(move |k| (k, r))).collect();

    // A word's casings: the user's registered surfaces (with their entries) first, then the list's. A registered
    // spelling counts as if listed countless times.
    type Surfaces = Vec<(String, Option<u32>)>;
    /// A candidate edge: keys [a, b), its surface, kind, and the user's entry for a registered spelling.
    type Found = (usize, usize, String, Kind, Option<u32>);
    let lookup = |key: &str| -> Option<(u64, bool, Surfaces)> {
        let user = overlay.and_then(|o| o.words.get(key));
        let listed = english.entry(key);
        if user.is_none() && listed.is_none() {
            return None;
        }
        let mut surfaces: Surfaces = user.into_iter().flatten().map(|(s, e)| (s.clone(), Some(*e))).collect();
        let count = if user.is_some() { u64::MAX } else { listed.as_ref().unwrap().0 };
        for s in listed.into_iter().flat_map(|(_, listed)| listed) {
            if !surfaces.iter().any(|(t, _)| t == s) {
                surfaces.push((s.to_string(), None));
            }
        }
        Some((count, user.is_some(), surfaces))
    };
    let max_len = english.max_len.max(overlay.map_or(0, |o| o.max_len));
    let mut candidates: Vec<Found> = Vec::new();
    let mut by_run: Vec<(usize, Vec<(f64, usize, usize, Surfaces)>)> = Vec::new();
    for &a in kana_at.keys().filter(|&&a| a != keys.len()) {
        for b in a + 2..=keys.len().min(a + max_len) {
            let key: String = keys[a..b].iter().collect::<String>().to_lowercase();
            let Some((count, registered, surfaces)) = lookup(&key) else { continue };
            if count < min_count_by_len(b - a) {
                continue;
            }
            let covered: Vec<usize> = (a..b).filter(|k| leftover.contains(k)).collect();
            if let Some(&first) = covered.first() {
                if !bridge_ok(b, &mut bridges) {
                    continue;
                }
                let score = 2.0 * covered.len() as f64 + (count as f64).log10() + 0.3 * (b - a) as f64;
                let run = run_of[&first];
                match by_run.iter_mut().find(|(r, _)| *r == run) {
                    Some((_, options)) => options.push((score, a, b, surfaces)),
                    None => by_run.push((run, vec![(score, a, b, surfaces)])),
                }
                continue;
            }
            if !kana_at.contains_key(&b) {
                continue;
            }
            // The list's minimum length and count, and the test for a Japanese word, are for the list's words: a
            // registered spelling over clean kana is the user's choice.
            if !registered {
                if b - a < CLEAN_MIN_LEN || count < MIN_CLEAN_COUNT {
                    continue;
                }
                // clean kana: is it a Japanese word as typed?
                let kana: String = reading[kana_at[&a]..kana_at[&b]].iter().collect();
                let japanese = dictionary.lookup(&kana).and_then(|i| dictionary.mozc(i).map(|(_, cost)| cost).min())
                    .is_some_and(|cost| cost <= WORD_COST);
                if japanese {
                    continue;
                }
            }
            candidates.extend(surfaces.into_iter().map(|(s, user)| (a, b, s, Kind::EnglishClean, user)));
        }
    }
    for (_, mut options) in by_run {
        options.sort_by(|x, y| y.0.total_cmp(&x.0)); // stable
        for (_, a, b, surfaces) in options.into_iter().take(MAX_WORDS_PER_RUN) {
            candidates.extend(surfaces.into_iter().map(|(s, user)| (a, b, s, Kind::English, user)));
        }
    }

    // typed spans around keys that did not become kana
    let have: FxHashSet<(usize, usize, String)> = candidates.iter().map(|(a, b, s, ..)| (*a, *b, s.to_lowercase())).collect();
    for &(g0, g1) in &runs {
        let last = odd.iter().filter(|(s, _)| *s < g1).map(|(s, _)| *s).max().unwrap();
        let mut options: Vec<(f64, usize, usize, String)> = Vec::new();
        for &a in kana_at.keys() {
            if a > g0 || g0 - a > 12 {
                continue;
            }
            for b in last + 1..=keys.len().min(g1 + 4) {
                if b <= a {
                    continue;
                }
                let span: String = keys[a..b].iter().collect();
                let len = b - a;
                if (2..=MAX_TYPED_LEN).contains(&len) && span.chars().all(is_latin) && bridge_ok(b, &mut bridges)
                    && !have.contains(&(a, b, span.to_lowercase()))
                {
                    options.push((english.typed_score(&span.to_lowercase()), a, b, span));
                }
            }
        }
        options.sort_by(|x, y| y.0.total_cmp(&x.0).then(y.1.cmp(&x.1)).then(y.2.cmp(&x.2)).then(y.3.cmp(&x.3)));
        options.truncate(MAX_TYPED_PER_RUN);
        candidates.extend(options.iter().map(|(_, a, b, span)| (*a, *b, span.clone(), Kind::Typed, None)));
        for (_, a, b, span) in &options {
            let variants: BTreeSet<String> = [capitalize(span), span.to_uppercase()].into_iter().filter(|v| v != span).collect();
            for variant in variants {
                if variant == capitalize(span) || span.chars().count() <= 4 {
                    candidates.push((*a, *b, variant, Kind::Typed, None));
                }
            }
        }
    }

    // keep the edges on some path that leaves no letters behind
    let rejoin = |b: usize, bridges: &FxHashMap<usize, Option<(String, usize)>>| {
        kana_at.get(&b).copied().unwrap_or_else(|| kana_at[&bridges[&b].as_ref().unwrap().1])
    };
    let mut succ: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for (p, &c) in reading.iter().enumerate() {
        if !is_latin(c) {
            succ.entry(Node::Reading(p)).or_default().push(Node::Reading(p + 1));
        }
    }
    for (a, b, ..) in &candidates {
        succ.entry(node(*a)).or_default().push(node(*b));
        if !kana_at.contains_key(b) {
            succ.entry(Node::Key(*b)).or_default().push(Node::Reading(rejoin(*b, &bridges)));
        }
    }
    let mut pred: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for (u, vs) in &succ {
        for v in vs {
            pred.entry(*v).or_default().push(*u);
        }
    }
    let reach = |start: Node, graph: &FxHashMap<Node, Vec<Node>>| {
        let (mut seen, mut stack) = (FxHashSet::from_iter([start]), vec![start]);
        while let Some(u) = stack.pop() {
            for &v in graph.get(&u).into_iter().flatten() {
                if seen.insert(v) {
                    stack.push(v);
                }
            }
        }
        seen
    };
    let (forward, backward) = (reach(Node::Reading(0), &succ), reach(Node::Reading(n), &pred));
    let kept: Vec<&Found> = candidates.iter()
        .filter(|(a, b, ..)| forward.contains(&node(*a)) && backward.contains(&node(*b)))
        .collect();
    let mut edges: Vec<SpecialEdge> = kept.iter()
        .map(|(a, b, surface, kind, user)| SpecialEdge {
            start: node(*a), end: node(*b), surface: surface.clone(), kind: *kind,
            span: (rejoin(*a, &bridges), rejoin(*b, &bridges)), user: *user,
        })
        .collect();

    // bridges back into the lattice from inside chunks
    let ends: BTreeSet<usize> = kept.iter().map(|(_, b, ..)| *b).filter(|b| !kana_at.contains_key(b)).collect();
    for b in ends {
        let (kana, r) = bridges[&b].clone().unwrap();
        let p = kana_at[&r];
        let kana_len = kana.chars().count();
        let mut found: BTreeSet<(usize, String)> = BTreeSet::new();
        if kana_len <= MAX_SPAN {
            for extra in 0..=BRIDGE_EXTRA.min(MAX_SPAN - kana_len) {
                if p + extra > n {
                    break;
                }
                let text: String = kana.chars().chain(reading[p..p + extra].iter().copied()).collect();
                if let Some(i) = dictionary.lookup(&text) {
                    for (surface, _) in dictionary.mozc(i).take(BRIDGE_SURFACES).chain(dictionary.sudachi(i).take(BRIDGE_SURFACES)) {
                        if !surface.chars().any(is_latin) {
                            found.insert((p + extra, surface.to_string()));
                        }
                    }
                }
            }
        }
        found.insert((p, hira_to_kata(&kana)));
        found.remove(&(p, kana.clone()));
        edges.push(SpecialEdge { start: Node::Key(b), end: Node::Reading(p), surface: kana, kind: Kind::Bridge, span: (p, p), user: None });
        edges.extend(found.into_iter().map(|(end, surface)| SpecialEdge {
            start: Node::Key(b), end: Node::Reading(end), surface, kind: Kind::BridgeWord, span: (p, end), user: None,
        }));
    }
    edges
}

/// Sort keys for nodes so that every edge goes forward: reading positions by the key position of their chunk
/// (positions inside a chunk of several kana just after the chunk's start), positions inside chunks by key.
pub fn node_order(chunks: &[Chunk], node: Node) -> (usize, usize) {
    match node {
        Node::Key(b) => (b, 0),
        Node::Reading(p) => {
            let mut at = 0;
            for chunk in chunks {
                let len = chunk.kana.chars().count();
                if p < at + len {
                    return (chunk.start, p - at); // 0 at the chunk's start, then its later kana
                }
                at += len;
            }
            (chunks.last().map_or(0, |c| c.end), 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capitalizes_as_python_does() {
        assert_eq!(capitalize("github"), "Github");
        assert_eq!(capitalize("gITHub"), "Github");
    }

    fn rows(name: &str, model: &LetterModel) -> String {
        let mut out = String::new();
        for (section, table) in [("grams", &model.counts), ("contexts", &model.context)] {
            out += &format!("#{name} {section} {}\n", model.bounds as u8);
            out.extend(table.iter().map(|(gram, value)| format!("{gram}\t{value}\n")));
        }
        out
    }

    #[test]
    fn scores_as_the_counted_models_do() {
        let en = LetterModel::build([("github", 3.0), ("the", 9.5), ("naïve", 1.0)], true);
        let ja = LetterModel::build([("kyou", 1.0), ("ra-menn", 1.0)], false);
        let text = format!("{FORMAT}\n#words\nthe\t9\tthe\n{}{}", rows("en", &en), rows("ja", &ja));
        let lexicon = EnglishLexicon::parse(&text, Path::new("test")).unwrap();
        for keys in ["github", "the", "naïve", "kyou", "ra-menn", "x", "gitkyou", "日本"] {
            let expected = (en.logp(keys) - ja.logp(keys)) / keys.chars().count() as f64;
            assert_eq!(lexicon.typed_score(keys), expected, "{keys}");
        }
    }

    #[test]
    fn finds_words_in_any_order_and_the_last_of_a_repeated_one() {
        let models = "#en grams 1\n#en contexts 1\n#ja grams 0\n#ja contexts 0\n";
        let text = format!("{FORMAT}\n#words\nzoo\t5\tzoo\nab\t1\tab\nios\t7\tiOS\tIOS\nab\t2\tAB\nabc\t3\n{models}");
        let dir = std::env::temp_dir().join(format!("mitsume-english-{}", std::process::id()));
        std::fs::write(&dir, &text).unwrap();
        let opened = EnglishLexicon::open(&dir).unwrap();
        std::fs::remove_file(&dir).unwrap();
        for lexicon in [EnglishLexicon::parse(&text, Path::new("test")).unwrap(), opened] {
            assert_eq!(lexicon.len(), 4);
            assert_eq!(lexicon.max_len(), 3);
            assert_eq!(lexicon.entry("ios"), Some((7, vec!["iOS", "IOS"])));
            assert_eq!(lexicon.entry("ab"), Some((2, vec!["AB"])));
            assert_eq!(lexicon.entry("abc"), Some((3, vec![])));
            assert_eq!(lexicon.entry("zoo"), Some((5, vec!["zoo"])));
            assert_eq!(lexicon.entry("a"), None);
        }
    }

    #[test]
    fn rejects_damaged_files() {
        let models = "#en grams 1\n#en contexts 1\n#ja grams 0\n#ja contexts 0\n";
        for text in ["", "other\n", &format!("{FORMAT}\nab\t1\n"), &format!("{FORMAT}\n#words\nab\n{models}"),
                     &format!("{FORMAT}\n#words\nab\tx\n{models}"), &format!("{FORMAT}\n#words\nab\t1\n"),
                     &format!("{FORMAT}\n{models}a\tx\n")] {
            assert!(EnglishLexicon::parse(text, Path::new("test")).is_err(), "{text:?}");
        }
    }

    #[test]
    fn odd_keys() {
        let keys: Vec<char> = "githubwolinux".chars().collect();
        let chunks = compose(&keys);
        // ぎ|てゅ|b|を|ぃ|ぬ|x: the leftover b and x, and ぃ after を (it does not belong to を)
        let odd: Vec<String> = odd_chunks(&keys, &chunks).iter().map(|&(s, e)| keys[s..e].iter().collect()).collect();
        assert_eq!(odd, ["b", "li", "x"]);
        let keys: Vec<char> = "sala".chars().collect();
        assert!(odd_chunks(&keys, &compose(&keys)).is_empty(), "さぁ is a drawn-out vowel");
    }
}
