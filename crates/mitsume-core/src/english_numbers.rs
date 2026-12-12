//! Numbers read in English (ふぁいぶ 5, ふぃふてぃ 50, とぅえんてぃわん 21): what a segment's candidates also offer
//! (`Engine::segment_candidates`), as the model hardly ever spells them in digits.

const UNITS: &[(&str, u32)] = &[
    ("わん", 1), ("つー", 2), ("とぅー", 2), ("すりー", 3), ("ふぉー", 4), ("ふぁいぶ", 5), ("しっくす", 6), ("せぶん", 7),
    ("えいと", 8), ("ないん", 9),
];

const TEENS: &[(&str, u32)] = &[
    ("ぜろ", 0), ("てん", 10), ("いれぶん", 11), ("とぅえるぶ", 12), ("とうぇるぶ", 12), ("さーてぃーん", 13),
    ("ふぉーてぃーん", 14), ("ふぃふてぃーん", 15), ("しっくすてぃーん", 16), ("せぶんてぃーん", 17), ("えいてぃーん", 18),
    ("ないんてぃーん", 19), ("はんどれっど", 100), ("さうざんど", 1000),
];

/// Also with ー after them.
const TENS: &[(&str, u32)] = &[
    ("とぅえんてぃ", 20), ("とうぇんてぃ", 20), ("さーてぃ", 30), ("ふぉーてぃ", 40), ("ふぃふてぃ", 50),
    ("しっくすてぃ", 60), ("せぶんてぃ", 70), ("えいてぃ", 80), ("ないんてぃ", 90),
];

fn exactly(words: &[(&str, u32)], reading: &str) -> Option<u32> {
    words.iter().find(|(word, _)| *word == reading).map(|&(_, value)| value)
}

/// The number `reading` (hiragana) names in English.
pub fn value(reading: &str) -> Option<u32> {
    exactly(UNITS, reading).or_else(|| exactly(TEENS, reading)).or_else(|| {
        TENS.iter().find_map(|&(word, tens)| {
            let rest = reading.strip_prefix(word)?;
            let rest = rest.strip_prefix('ー').unwrap_or(rest);
            if rest.is_empty() { Some(tens) } else { exactly(UNITS, rest).map(|unit| tens + unit) }
        })
    })
}

/// Its spellings in digits, half-width and full-width.
pub fn spellings(reading: &str) -> Option<[String; 2]> {
    let half = value(reading)?.to_string();
    let full = half.chars().map(|c| char::from_u32(c as u32 + 0xFEE0).unwrap()).collect();
    Some([half, full])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_name_numbers() {
        for (reading, number) in [("ぜろ", 0), ("ふぁいぶ", 5), ("てん", 10), ("ふぃふてぃーん", 15), ("ふぃふてぃ", 50),
                                  ("ふぃふてぃー", 50), ("とぅえんてぃわん", 21), ("ないんてぃーないん", 99), ("はんどれっど", 100)] {
            assert_eq!(value(reading), Some(number), "{reading}");
        }
        for reading in ["", "ふぁい", "ふぁいぶす", "ふぃふてぃてん", "てんわん", "ふぃふてぃーー"] {
            assert_eq!(value(reading), None, "{reading}");
        }
        assert_eq!(spellings("ふぃふてぃ"), Some(["50".into(), "５０".into()]));
    }
}
