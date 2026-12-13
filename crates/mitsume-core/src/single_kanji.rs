//! Single kanji by their readings (ぼう 望, しょう 象): what a segment's candidates also offer
//! (`Engine::span_candidates`). The dictionaries list words, so they lack most kanji that are seldom a word by
//! themselves under that reading.
//!
//! The kanji stay out of the lattice, as in Mozc, which appends them to a segment's candidates after the conversion
//! (its `SingleKanjiRewriter`). Some readings have hundreds (こう over 300): as edges they would push words out of the
//! lattice's cap, and the pruner was trained without them.
//!
//! The table (`data/single_kanji.tsv`) has a reading, a tab and its kanji on each line, sorted by reading. It is
//! Mozc's `single_kanji.tsv` (its source and license are in `data/single_kanji.LICENSE`) with each reading's kanji put
//! in order of how much the dictionary's words use them with that reading, by mitsume-tools' `mitsume-single-kanji`
//! (uses before hiragana, as もう in 申す, count after all the others).

use std::sync::OnceLock;

use unicode_normalization::UnicodeNormalization;

fn table() -> &'static [(&'static str, &'static str)] {
    static TABLE: OnceLock<Vec<(&str, &str)>> = OnceLock::new();
    TABLE.get_or_init(|| include_str!("../data/single_kanji.tsv").lines().filter_map(|line| line.split_once('\t')).collect())
}

/// The kanji read `reading` (hiragana), in the table's order.
///
/// A few rows have kana among the kanji (うまる 生る): they are left out. So are the compatibility ideographs
/// (U+FA19 for 神): normalizing a text turns them into the ordinary kanji, which the same row has.
pub fn kanji(reading: &str) -> impl Iterator<Item = char> {
    let table = table();
    let row = table.binary_search_by(|(other, _)| (*other).cmp(reading)).map_or("", |i| table[i].1);
    row.chars().filter(|&c| !('ぁ'..='ゖ').contains(&c) && std::iter::once(c).nfc().eq([c]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_list_their_kanji() {
        assert_eq!(kanji("あいだ").collect::<String>(), "間");
        // (the words use 望 with ぼう (願望) much more than 乏, which is before it in Mozc's order)
        let bou: Vec<char> = kanji("ぼう").collect();
        let at = |kanji: char| bou.iter().position(|&c| c == kanji).unwrap();
        assert!(at('望') < at('乏') && at('乏') < at('牡'));
        for reading in ["", "ぼ う", "ぼうを", "ボウ", "bou"] {
            assert_eq!(kanji(reading).count(), 0, "{reading}");
        }
    }

    #[test]
    fn kana_and_compatibility_ideographs_are_left_out() {
        assert_eq!(kanji("うまる").collect::<String>(), "生");
        let shin: Vec<char> = kanji("しん").collect();
        assert!(shin.contains(&'神') && !shin.contains(&'\u{FA19}'));
        // 﨑 and 𠮟 look like the ones above, but are characters of their own
        assert!(kanji("さき").any(|c| c == '﨑') && kanji("しか").any(|c| c == '𠮟'));
    }

    #[test]
    fn the_table_is_sorted_and_repeats_nothing() {
        let table = table();
        assert_eq!(table.len(), 3726);
        assert!(table.windows(2).all(|w| w[0].0 < w[1].0), "binary search needs the readings in order");
        for (reading, _) in table {
            let row: Vec<char> = kanji(reading).collect();
            let mut unique = row.clone();
            unique.sort_unstable();
            unique.dedup();
            assert!(!row.is_empty() && unique.len() == row.len(), "{reading}");
        }
    }
}
