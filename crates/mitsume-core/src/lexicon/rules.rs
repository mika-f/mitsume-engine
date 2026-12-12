//! Fixed date, letter and symbol readings, grouped by their first character.

use super::{KIND_LATIN, KIND_NUM};

pub(super) struct Rule {
    pub reading: &'static str,
    pub length: usize,
    pub kind: u8,
    pub surfaces: &'static [&'static str],
}

pub(super) fn starting_with(first: char, suffix: &str) -> &'static [Rule] {
    match first {
        'あ' => &[
            Rule { reading: "あい", length: 2, kind: KIND_LATIN, surfaces: &["I", "i", "Ｉ", "ｉ"] },
            Rule { reading: "あっと", length: 3, kind: KIND_LATIN, surfaces: &["@", "＠"] },
            Rule { reading: "あんど", length: 3, kind: KIND_LATIN, surfaces: &["&", "＆"] },
            Rule { reading: "あーる", length: 3, kind: KIND_LATIN, surfaces: &["R", "r", "Ｒ", "ｒ"] },
        ],
        'い' => &[
            Rule { reading: "いこーる", length: 4, kind: KIND_LATIN, surfaces: &["=", "＝"] },
            Rule { reading: "いちにち", length: 4, kind: KIND_NUM, surfaces: &["1日", "一日", "１日"] },
            Rule { reading: "いつか", length: 3, kind: KIND_NUM, surfaces: &["5日", "五日", "５日"] },
            Rule { reading: "いつつ", length: 3, kind: KIND_NUM, surfaces: &["5つ", "５つ"] },
            Rule { reading: "いー", length: 2, kind: KIND_LATIN, surfaces: &["E", "e", "Ｅ", "ｅ"] },
        ],
        'え' => &[
            Rule { reading: "えい", length: 2, kind: KIND_LATIN, surfaces: &["A", "a", "Ａ", "ａ"] },
            Rule { reading: "えいち", length: 3, kind: KIND_LATIN, surfaces: &["H", "h", "Ｈ", "ｈ"] },
            Rule { reading: "えす", length: 2, kind: KIND_LATIN, surfaces: &["S", "s", "Ｓ", "ｓ"] },
            Rule { reading: "えっくす", length: 4, kind: KIND_LATIN, surfaces: &["X", "x", "Ｘ", "ｘ"] },
            Rule { reading: "えっち", length: 3, kind: KIND_LATIN, surfaces: &["H", "h", "Ｈ", "ｈ"] },
            Rule { reading: "えぬ", length: 2, kind: KIND_LATIN, surfaces: &["N", "n", "Ｎ", "ｎ"] },
            Rule { reading: "えふ", length: 2, kind: KIND_LATIN, surfaces: &["F", "f", "Ｆ", "ｆ"] },
            Rule { reading: "えむ", length: 2, kind: KIND_LATIN, surfaces: &["M", "m", "Ｍ", "ｍ"] },
            Rule { reading: "える", length: 2, kind: KIND_LATIN, surfaces: &["L", "l", "Ｌ", "ｌ"] },
            Rule { reading: "えー", length: 2, kind: KIND_LATIN, surfaces: &["A", "a", "Ａ", "ａ"] },
        ],
        'お' => &[
            Rule { reading: "おー", length: 2, kind: KIND_LATIN, surfaces: &["O", "o", "Ｏ", "ｏ"] },
        ],
        'き' => &[
            Rule { reading: "きゅー", length: 3, kind: KIND_LATIN, surfaces: &["Q", "q", "Ｑ", "ｑ"] },
        ],
        'け' => &[
            Rule { reading: "けい", length: 2, kind: KIND_LATIN, surfaces: &["K", "k", "Ｋ", "ｋ"] },
            Rule { reading: "けー", length: 2, kind: KIND_LATIN, surfaces: &["K", "k", "Ｋ", "ｋ"] },
        ],
        'こ' => &[
            Rule { reading: "ここのか", length: 4, kind: KIND_NUM, surfaces: &["9日", "九日", "９日"] },
            Rule { reading: "ここのつ", length: 4, kind: KIND_NUM, surfaces: &["9つ", "９つ"] },
        ],
        'さ' => &[
            Rule { reading: "さんじゅういちにち", length: 9, kind: KIND_NUM, surfaces: &["31日", "三十一日", "３１日"] },
            Rule { reading: "さんじゅうにち", length: 7, kind: KIND_NUM, surfaces: &["30日", "三十日", "３０日"] },
        ],
        'し' => &[
            Rule { reading: "しー", length: 2, kind: KIND_LATIN, surfaces: &["C", "c", "Ｃ", "ｃ"] },
        ],
        'じ' if suffix.starts_with("じゅう") => &[
            Rule { reading: "じゅういちにち", length: 7, kind: KIND_NUM, surfaces: &["11日", "十一日", "１１日"] },
            Rule { reading: "じゅうきゅうにち", length: 8, kind: KIND_NUM, surfaces: &["19日", "十九日", "１９日"] },
            Rule { reading: "じゅうくにち", length: 6, kind: KIND_NUM, surfaces: &["19日", "十九日", "１９日"] },
            Rule { reading: "じゅうごにち", length: 6, kind: KIND_NUM, surfaces: &["15日", "十五日", "１５日"] },
            Rule { reading: "じゅうさんにち", length: 7, kind: KIND_NUM, surfaces: &["13日", "十三日", "１３日"] },
            Rule { reading: "じゅうしちにち", length: 7, kind: KIND_NUM, surfaces: &["17日", "十七日", "１７日"] },
            Rule { reading: "じゅうななにち", length: 7, kind: KIND_NUM, surfaces: &["17日", "十七日", "１７日"] },
            Rule { reading: "じゅうににち", length: 6, kind: KIND_NUM, surfaces: &["12日", "十二日", "１２日"] },
            Rule { reading: "じゅうはちにち", length: 7, kind: KIND_NUM, surfaces: &["18日", "十八日", "１８日"] },
            Rule { reading: "じゅうよっか", length: 6, kind: KIND_NUM, surfaces: &["14日", "十四日", "１４日"] },
            Rule { reading: "じゅうろくにち", length: 7, kind: KIND_NUM, surfaces: &["16日", "十六日", "１６日"] },
        ],
        'じ' => &[
            Rule { reading: "じぇい", length: 3, kind: KIND_LATIN, surfaces: &["J", "j", "Ｊ", "ｊ"] },
            Rule { reading: "じぇー", length: 3, kind: KIND_LATIN, surfaces: &["J", "j", "Ｊ", "ｊ"] },
            Rule { reading: "じー", length: 2, kind: KIND_LATIN, surfaces: &["G", "g", "Ｇ", "ｇ"] },
        ],
        'す' => &[
            Rule { reading: "すらっしゅ", length: 5, kind: KIND_LATIN, surfaces: &["/", "／"] },
        ],
        'ず' => &[
            Rule { reading: "ずぃー", length: 3, kind: KIND_LATIN, surfaces: &["Z", "z", "Ｚ", "ｚ"] },
        ],
        'ぜ' => &[
            Rule { reading: "ぜっと", length: 3, kind: KIND_LATIN, surfaces: &["Z", "z", "Ｚ", "ｚ"] },
        ],
        'だ' => &[
            Rule { reading: "だぶりゅ", length: 4, kind: KIND_LATIN, surfaces: &["W", "w", "Ｗ", "ｗ"] },
            Rule { reading: "だぶりゅー", length: 5, kind: KIND_LATIN, surfaces: &["W", "w", "Ｗ", "ｗ"] },
            Rule { reading: "だぶる", length: 3, kind: KIND_LATIN, surfaces: &["W", "w", "Ｗ", "ｗ"] },
        ],
        'つ' => &[
            Rule { reading: "ついたち", length: 4, kind: KIND_NUM, surfaces: &["1日", "一日", "１日"] },
        ],
        'て' => &[
            Rule { reading: "てぃ", length: 2, kind: KIND_LATIN, surfaces: &["T", "t", "Ｔ", "ｔ"] },
            Rule { reading: "てぃー", length: 3, kind: KIND_LATIN, surfaces: &["T", "t", "Ｔ", "ｔ"] },
            Rule { reading: "てー", length: 2, kind: KIND_LATIN, surfaces: &["T", "t", "Ｔ", "ｔ"] },
        ],
        'で' => &[
            Rule { reading: "でぃ", length: 2, kind: KIND_LATIN, surfaces: &["D", "d", "Ｄ", "ｄ"] },
            Rule { reading: "でぃー", length: 3, kind: KIND_LATIN, surfaces: &["D", "d", "Ｄ", "ｄ"] },
            Rule { reading: "でー", length: 2, kind: KIND_LATIN, surfaces: &["D", "d", "Ｄ", "ｄ"] },
        ],
        'と' => &[
            Rule { reading: "とおか", length: 3, kind: KIND_NUM, surfaces: &["10日", "十日", "１０日"] },
            Rule { reading: "とうか", length: 3, kind: KIND_NUM, surfaces: &["10日", "十日", "１０日"] },
        ],
        'ど' => &[
            Rule { reading: "どっと", length: 3, kind: KIND_LATIN, surfaces: &[".", "．"] },
        ],
        'な' => &[
            Rule { reading: "ななつ", length: 3, kind: KIND_NUM, surfaces: &["7つ", "７つ"] },
            Rule { reading: "なぬか", length: 3, kind: KIND_NUM, surfaces: &["7日", "七日", "７日"] },
            Rule { reading: "なのか", length: 3, kind: KIND_NUM, surfaces: &["7日", "七日", "７日"] },
        ],
        'に' if suffix.starts_with("にじゅう") => &[
            Rule { reading: "にじゅういちにち", length: 8, kind: KIND_NUM, surfaces: &["21日", "二十一日", "２１日"] },
            Rule { reading: "にじゅうきゅうにち", length: 9, kind: KIND_NUM, surfaces: &["29日", "二十九日", "２９日"] },
            Rule { reading: "にじゅうくにち", length: 7, kind: KIND_NUM, surfaces: &["29日", "二十九日", "２９日"] },
            Rule { reading: "にじゅうごにち", length: 7, kind: KIND_NUM, surfaces: &["25日", "二十五日", "２５日"] },
            Rule { reading: "にじゅうさんにち", length: 8, kind: KIND_NUM, surfaces: &["23日", "二十三日", "２３日"] },
            Rule { reading: "にじゅうしちにち", length: 8, kind: KIND_NUM, surfaces: &["27日", "二十七日", "２７日"] },
            Rule { reading: "にじゅうななにち", length: 8, kind: KIND_NUM, surfaces: &["27日", "二十七日", "２７日"] },
            Rule { reading: "にじゅうににち", length: 7, kind: KIND_NUM, surfaces: &["22日", "二十二日", "２２日"] },
            Rule { reading: "にじゅうはちにち", length: 8, kind: KIND_NUM, surfaces: &["28日", "二十八日", "２８日"] },
            Rule { reading: "にじゅうよっか", length: 7, kind: KIND_NUM, surfaces: &["24日", "二十四日", "２４日"] },
            Rule { reading: "にじゅうろくにち", length: 8, kind: KIND_NUM, surfaces: &["26日", "二十六日", "２６日"] },
        ],
        'は' => &[
            Rule { reading: "はいふん", length: 4, kind: KIND_LATIN, surfaces: &["-", "－"] },
            Rule { reading: "はつか", length: 3, kind: KIND_NUM, surfaces: &["20日", "二十日", "２０日"] },
        ],
        'ぱ' => &[
            Rule { reading: "ぱーせんと", length: 5, kind: KIND_LATIN, surfaces: &["%", "％"] },
        ],
        'ひ' => &[
            Rule { reading: "ひとつ", length: 3, kind: KIND_NUM, surfaces: &["1つ", "１つ"] },
            Rule { reading: "ひとり", length: 3, kind: KIND_NUM, surfaces: &["1人", "１人"] },
        ],
        'び' => &[
            Rule { reading: "びー", length: 2, kind: KIND_LATIN, surfaces: &["B", "b", "Ｂ", "ｂ"] },
        ],
        'ぴ' => &[
            Rule { reading: "ぴー", length: 2, kind: KIND_LATIN, surfaces: &["P", "p", "Ｐ", "ｐ"] },
        ],
        'ふ' => &[
            Rule { reading: "ふたつ", length: 3, kind: KIND_NUM, surfaces: &["2つ", "２つ"] },
            Rule { reading: "ふたり", length: 3, kind: KIND_NUM, surfaces: &["2人", "２人"] },
            Rule { reading: "ふつか", length: 3, kind: KIND_NUM, surfaces: &["2日", "二日", "２日"] },
        ],
        'ぶ' => &[
            Rule { reading: "ぶい", length: 2, kind: KIND_LATIN, surfaces: &["V", "v", "Ｖ", "ｖ"] },
        ],
        'ぷ' => &[
            Rule { reading: "ぷらす", length: 3, kind: KIND_LATIN, surfaces: &["+", "＋"] },
        ],
        'ま' => &[
            Rule { reading: "まいなす", length: 4, kind: KIND_LATIN, surfaces: &["-", "－"] },
        ],
        'み' => &[
            Rule { reading: "みっか", length: 3, kind: KIND_NUM, surfaces: &["3日", "三日", "３日"] },
            Rule { reading: "みっつ", length: 3, kind: KIND_NUM, surfaces: &["3つ", "３つ"] },
        ],
        'む' => &[
            Rule { reading: "むいか", length: 3, kind: KIND_NUM, surfaces: &["6日", "六日", "６日"] },
            Rule { reading: "むっつ", length: 3, kind: KIND_NUM, surfaces: &["6つ", "６つ"] },
        ],
        'や' => &[
            Rule { reading: "やっつ", length: 3, kind: KIND_NUM, surfaces: &["8つ", "８つ"] },
        ],
        'ゆ' => &[
            Rule { reading: "ゆー", length: 2, kind: KIND_LATIN, surfaces: &["U", "u", "Ｕ", "ｕ"] },
        ],
        'よ' => &[
            Rule { reading: "ようか", length: 3, kind: KIND_NUM, surfaces: &["8日", "八日", "８日"] },
            Rule { reading: "よっか", length: 3, kind: KIND_NUM, surfaces: &["4日", "四日", "４日"] },
            Rule { reading: "よっつ", length: 3, kind: KIND_NUM, surfaces: &["4つ", "４つ"] },
        ],
        'わ' => &[
            Rule { reading: "わい", length: 2, kind: KIND_LATIN, surfaces: &["Y", "y", "Ｙ", "ｙ"] },
        ],
        'ゔ' => &[
            Rule { reading: "ゔぃー", length: 3, kind: KIND_LATIN, surfaces: &["V", "v", "Ｖ", "ｖ"] },
        ],
        _ => &[],
    }
}
