//! Orders the kanji of the single-kanji table (mitsume-core's `single_kanji`) by how much the dictionary's words use
//! them with each reading: ぼう 望 (願望, 希望), which Mozc's own order puts after 亡 and 乏 and many others, comes
//! first of those the dictionary lacks by themselves.
//!
//!     cargo run --release --bin mitsume-single-kanji -- --table <mozc>/src/data/single_kanji/single_kanji.tsv \
//!         --dictionary lexicon.dict --out crates/mitsume-core/data/single_kanji.tsv [--probe ぼう しょう ...]
//!
//! Every Mozc word of the dictionary is split into its characters' readings (願望 がんぼう = 願 がん + 望 ぼう), taken from
//! the table and from the dictionary's words of one kanji. A kanji's use with a reading is the sum of exp(-cost / 1000)
//! over the words that read it so (shared by the ways a word can be split). Uses before hiragana count apart, after the
//! others: there the reading is what is left of a word without its ending (申 もう for 申す), and seldom what one types
//! for the kanji. Kanji that no word uses with that reading keep Mozc's order, after the others.
//!
//! SudachiDict's words are left out: its cost is 0 for many names. The rows and their characters stay as they are.
//!
//! --probe prints the rows of these readings, before and after.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;

use mitsume_core::Dictionary;

/// The cost over which a word counts e times less.
const COST_SCALE: f64 = 1000.0;

/// One kanji of a word as the word reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Read<'a> {
    kanji: char,
    reading: &'a str,
    /// Whether hiragana follows it in the word.
    before_hiragana: bool,
}

/// How much the words use a kanji with a reading: not before hiragana, and before hiragana.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Use {
    whole: f64,
    stem: f64,
}

fn is_hiragana(c: char) -> bool {
    ('ぁ'..='ゖ').contains(&c) || c == 'ー'
}

fn kana_to_hiragana(c: char) -> Option<char> {
    match c {
        'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60),
        c if is_hiragana(c) => Some(c),
        _ => None,
    }
}

fn rows(table: &str) -> impl Iterator<Item = (&str, &str)> {
    table.lines().filter_map(|line| line.split_once('\t'))
}

/// Each kanji's readings: the table's, and those of the words of one kanji.
fn readings<'a>(table: &'a str, words: &'a [(String, String, i32)]) -> HashMap<char, Vec<&'a str>> {
    let mut readings: HashMap<char, Vec<&str>> = HashMap::new();
    let of_words = words.iter().map(|(reading, surface, _)| (reading.as_str(), surface.as_str()))
        .filter(|(_, surface)| surface.chars().count() == 1);
    for (reading, kanji) in rows(table).chain(of_words) {
        for kanji in kanji.chars().filter(|&c| kana_to_hiragana(c).is_none()) {
            let known = readings.entry(kanji).or_default();
            if !known.contains(&reading) {
                known.push(reading);
            }
        }
    }
    readings
}

/// Adds to `found` every way to read `surface` as `reading`, kana as themselves and kanji by `readings`, after `read`.
fn splits<'a>(surface: &[char], reading: &str, readings: &HashMap<char, Vec<&'a str>>, read: &mut Vec<Read<'a>>,
              found: &mut Vec<Vec<Read<'a>>>) {
    let Some((&c, rest)) = surface.split_first() else {
        if reading.is_empty() {
            found.push(read.clone());
        }
        return;
    };
    if let Some(kana) = kana_to_hiragana(c) {
        if let Some(reading) = reading.strip_prefix(kana) {
            splits(rest, reading, readings, read, found);
        }
        return;
    }
    let before_hiragana = rest.first().is_some_and(|&next| is_hiragana(next));
    for &one in readings.get(&c).into_iter().flatten() {
        if let Some(reading) = reading.strip_prefix(one) {
            read.push(Read { kanji: c, reading: one, before_hiragana });
            splits(rest, reading, readings, read, found);
            read.pop();
        }
    }
}

/// How much `words` (reading, surface, cost) use each kanji with each reading.
fn uses<'a>(words: &'a [(String, String, i32)], readings: &HashMap<char, Vec<&'a str>>) -> HashMap<(char, &'a str), Use> {
    let mut uses: HashMap<(char, &str), Use> = HashMap::new();
    for (reading, surface, cost) in words {
        let surface: Vec<char> = surface.chars().collect();
        let mut found = Vec::new();
        splits(&surface, reading, readings, &mut Vec::new(), &mut found);
        let weight = (-f64::from(*cost) / COST_SCALE).exp() / found.len() as f64;
        for read in found.iter().flatten() {
            let used = uses.entry((read.kanji, read.reading)).or_default();
            *(if read.before_hiragana { &mut used.stem } else { &mut used.whole }) += weight;
        }
    }
    uses
}

/// `table` with each row's kanji the most used with its reading first.
fn ordered(table: &str, words: &[(String, String, i32)]) -> String {
    let readings = readings(table, words);
    let uses = uses(words, &readings);
    rows(table).map(|(reading, kanji)| {
        let mut kanji: Vec<(char, Use)> = kanji.chars()
            .map(|c| (c, uses.get(&(c, reading)).copied().unwrap_or_default())).collect();
        kanji.sort_by(|(_, a), (_, b)| b.whole.total_cmp(&a.whole).then(b.stem.total_cmp(&a.stem)));   // stable
        format!("{reading}\t{}\n", kanji.into_iter().map(|(c, _)| c).collect::<String>())
    }).collect()
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|at| args.get(at + 1).cloned())
}

fn run() -> Result<(), String> {
    let (Some(table), Some(dictionary), Some(out)) = (arg("--table"), arg("--dictionary"), arg("--out")) else {
        return Err("usage: mitsume-single-kanji --table FILE --dictionary FILE --out FILE [--probe READING ...]".into());
    };
    let before = std::fs::read_to_string(&table).map_err(|e| format!("{table}: {e}"))?;
    let dictionary = Dictionary::open(&PathBuf::from(dictionary)).map_err(|e| e.to_string())?;
    let words: Vec<(String, String, i32)> = dictionary.all().flat_map(|i| {
        let reading = dictionary.reading_text(i);
        dictionary.mozc(i).map(move |(surface, cost)| (reading.clone(), surface.to_string(), cost)).collect::<Vec<_>>()
    }).collect();
    let after = ordered(&before, &words);
    std::fs::write(&out, &after).map_err(|e| format!("{out}: {e}"))?;
    println!("{}", serde_json::json!({
        "out": out, "words": words.len(), "rows": rows(&after).count(),
        "rows_changed": rows(&before).zip(rows(&after)).filter(|(a, b)| a != b).count(),
    }));
    let args: Vec<String> = std::env::args().collect();
    if let Some(at) = args.iter().position(|a| a == "--probe") {
        for reading in &args[at + 1..] {
            let row = |table: &str| rows(table).find(|(other, _)| other == reading).map(|(_, kanji)| kanji.to_string());
            println!("{}", serde_json::json!({ "probe": reading, "before": row(&before), "after": row(&after) }));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(list: &[(&str, &str, i32)]) -> Vec<(String, String, i32)> {
        list.iter().map(|&(reading, surface, cost)| (reading.into(), surface.into(), cost)).collect()
    }

    #[test]
    fn words_are_split_into_their_kanjis_readings() {
        let words = words(&[("ぐん", "軍", 3000)]);
        let readings = readings("がん\t願\nぼう\t望\nもう\t望申\nもうし\t申\n", &words);
        let split = |surface: &str, reading: &str| {
            let mut found = Vec::new();
            splits(&surface.chars().collect::<Vec<_>>(), reading, &readings, &mut Vec::new(), &mut found);
            found.into_iter().map(|reads| reads.iter().map(|r| format!("{}{}{}", r.kanji, r.reading, if r.before_hiragana { "~" } else { "" }))
                .collect::<Vec<_>>().join(" ")).collect::<Vec<_>>()
        };
        assert_eq!(split("願望", "がんぼう"), ["願がん 望ぼう"]);
        assert_eq!(split("申す", "もうす"), ["申もう~"]);
        assert_eq!(split("ボウ軍", "ぼうぐん"), ["軍ぐん"]);
        assert_eq!(split("申し軍", "もうしぐん"), ["申もう~ 軍ぐん"]);
        assert!(split("願望", "がんぽう").is_empty() && split("願望", "がんぼうを").is_empty() && split("海", "うみ").is_empty());
    }

    #[test]
    fn the_most_used_come_first_and_the_others_stay_in_order() {
        let table = "がん\t願\nき\t希\nこう\t亙申亘紅\nぼう\t亡乏萌望某卯肪\nぼつ\t没\nもう\t申亡耗望\nし\t脂\nほん\t本\nしょう\t消\n";
        let words = words(&[
            ("がんぼう", "願望", 4000), ("きぼう", "希望", 3000), ("しぼう", "脂肪", 4500), ("ぼう", "某", 4600),
            ("ぼつぼう", "没亡", 9000), ("もうす", "申す", 2000), ("ほんもう", "本望", 6000), ("しょうもう", "消耗", 5000),
        ]);
        let after = ordered(table, &words);
        let row = |reading: &str| rows(&after).find(|(r, _)| *r == reading).unwrap().1;
        assert_eq!(row("ぼう"), "望肪某亡乏萌卯");
        // (申す is used the most, but only before hiragana)
        assert_eq!(row("もう"), "耗望申亡");
        assert_eq!(row("こう"), "亙申亘紅", "no word: as it was");
        let readings = |table: &str| rows(table).map(|(r, _)| r.to_string()).collect::<Vec<_>>();
        assert_eq!(readings(&after), readings(table));
        assert_eq!(ordered(&after, &words), after, "ordered already");
    }

    #[test]
    fn a_word_with_two_splits_counts_once() {
        let table = "か\t香\nかお\t香\nおり\t織\nり\t織\n";
        let words = words(&[("かおり", "香織", 1000)]);
        let readings = readings(table, &words);
        let uses = uses(&words, &readings);
        let half = (-1.0f64).exp() / 2.0;
        assert_eq!(uses[&('香', "か")], Use { whole: half, stem: 0.0 });
        assert_eq!(uses[&('香', "かお")], Use { whole: half, stem: 0.0 });
    }
}
