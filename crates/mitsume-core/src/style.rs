//! Writer style preferences: how the user writes numerals and the width of Latin letters, digits, and symbols,
//! provided as per-edge categorical features to a Pruner trained to read them. Each edge gets, per axis, a bucket
//! combining the setting and the edge's side: 0 when either is unset, else (setting − 1) × 2 + side (1 … 4). The
//! pruner adds its learned rows (`style_emb_k`) to the edge's features; bucket 0 adds nothing, so a model with the
//! tables and no active setting behaves identically to one without them.
//!
//! The axes (`STYLE_AXES`) and sides (`sides`):
//! 0. numerals (quantities: dates, amounts, counts, ordinals): 1 Arabic, 2 kanji. An edge with a digit of either
//!    width is side 1; one made only of kanji numerals (三, 二十四) side 2; a native count none.
//! 1. the width of Latin letters and digits: 1 half, 2 full; an edge with a half-width one is side 1, else one with a
//!    full-width one side 2.
//! 2. the width of symbols (the ASCII ones with a full-width form, without `,` and `.`): likewise.
//! 3. native counts: 1つ / 一つ, 2人 / 二人 (ひとつ … ここのつ, ひとり, ふたり): 1 Arabic, 2 kanji. An edge that is one
//!    digit 1–9 or kanji numeral 一–九 then つ, or 1 / 2 / 一 / 二 then 人, is side 1 (digit) or 2 (kanji).

/// Number of writer-style feature axes.
pub const STYLE_AXES: usize = 4;

/// A setting's values: unset, then Arabic numerals / half width, then kanji numerals / full width.
pub const UNSET: u8 = 0;
pub const ARABIC: u8 = 1;
pub const KANJI: u8 = 2;
pub const HALF: u8 = 1;
pub const FULL: u8 = 2;

/// The user's settings, each 0 (unset: the model's own choice), 1 (Arabic numerals / half width) or 2 (kanji
/// numerals / full width).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Style {
    pub numerals: u8,
    pub alnum_width: u8,
    pub symbol_width: u8,
    pub native_counts: u8,
}

impl Style {
    pub fn axes(&self) -> [u8; STYLE_AXES] {
        [self.numerals, self.alnum_width, self.symbol_width, self.native_counts]
    }

    pub fn is_set(&self) -> bool {
        self.axes().iter().any(|&s| s != 0)
    }

    /// The settings with any value other than 1 or 2 read as unset.
    pub fn sanitized(self) -> Style {
        let f = |s: u8| if s == 1 || s == 2 { s } else { 0 };
        Style {
            numerals: f(self.numerals), alnum_width: f(self.alnum_width), symbol_width: f(self.symbol_width),
            native_counts: f(self.native_counts),
        }
    }

    /// Infers unset width preferences from the left context so conversions naturally follow the surrounding
    /// document's typography (e.g. full-width numerals/letters like `２００６年` or `ＮＨＫ` when the context
    /// exclusively uses full-width alphanumerics). Explicit user settings are never overridden.
    pub fn with_context_fallback(self, context: &str) -> Style {
        let mut s = self.sanitized();
        if context.is_empty() || s.alnum_width != UNSET {
            return s;
        }
        let mut half_alnum = 0usize;
        let mut full_alnum = 0usize;
        for c in context.chars() {
            if ascii_alnum(c) {
                half_alnum += 1;
            } else if ascii_of(c).is_some_and(ascii_alnum) {
                full_alnum += 1;
            }
        }
        if full_alnum > 0 && half_alnum == 0 {
            s.alnum_width = FULL;
        }
        s
    }
}

const KANJI_NUMERALS: &str = "〇一二三四五六七八九十百千万億兆";
const NATIVE_KANJI: &str = "一二三四五六七八九";

fn ascii_alnum(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

/// The symbols that have the other width, without , and . (the punctuation and the decimal point: not this axis).
fn ascii_symbol(c: char) -> bool {
    ('!'..='~').contains(&c) && !ascii_alnum(c) && c != ',' && c != '.'
}

/// The ASCII form of a full-width character (！ … ～), if it is one.
fn ascii_of(c: char) -> Option<char> {
    matches!(c, '！'..='～').then(|| char::from_u32(c as u32 - 0xFEE0).unwrap())
}

/// A native count's side (axis 3): 1 digit, 2 kanji, 0 when the surface is not one.
fn native_count_side(surface: &str) -> u8 {
    let mut chars = surface.chars();
    let (Some(n), Some(c), None) = (chars.next(), chars.next(), chars.next()) else { return 0 };
    let a = ascii_of(n).unwrap_or(n);
    let digit = ('1'..='9').contains(&a);
    let kanji = NATIVE_KANJI.contains(n);
    match c {
        'つ' if digit => 1,
        'つ' if kanji => 2,
        '人' if a == '1' || a == '2' => 1,
        '人' if n == '一' || n == '二' => 2,
        _ => 0,
    }
}

/// The edge's side on each axis (see the module docs).
pub fn sides(surface: &str) -> [u8; STYLE_AXES] {
    let (mut digit, mut all_kanji, mut any) = (false, true, false);
    let (mut alnum_h, mut alnum_f, mut sym_h, mut sym_f) = (false, false, false, false);
    for c in surface.chars() {
        any = true;
        let a = ascii_of(c);
        if c.is_ascii_digit() || a.is_some_and(|a| a.is_ascii_digit()) {
            digit = true;
        }
        if !KANJI_NUMERALS.contains(c) {
            all_kanji = false;
        }
        alnum_h |= ascii_alnum(c);
        alnum_f |= a.is_some_and(ascii_alnum);
        sym_h |= ascii_symbol(c);
        sym_f |= a.is_some_and(ascii_symbol);
    }
    let native = native_count_side(surface);
    let numerals = if native != 0 { 0 } else if digit { 1 } else if any && all_kanji { 2 } else { 0 };
    let width = |h: bool, f: bool| if h { 1 } else if f { 2 } else { 0 };
    [numerals, width(alnum_h, alnum_f), width(sym_h, sym_f), native]
}

/// Every edge's buckets under `style` ([edges][STYLE_AXES], row-major), or empty when nothing is set.
pub fn buckets<'s>(style: &Style, surfaces: impl Iterator<Item = &'s str>) -> Vec<u8> {
    let style = style.sanitized();
    if !style.is_set() {
        return Vec::new();
    }
    let setting = style.axes();
    let mut out = Vec::new();
    for surface in surfaces {
        let side = sides(surface);
        for k in 0..STYLE_AXES {
            out.push(if setting[k] != 0 && side[k] != 0 { (setting[k] - 1) * 2 + side[k] } else { 0 });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference surface classification test cases for all four style axes.
    #[test]
    fn sides_match_reference_cases() {
        let cases: &[(&str, [u8; 4])] = &[
            ("24", [1, 1, 0, 0]), ("２４", [1, 2, 0, 0]), ("二十四", [2, 0, 0, 0]), ("一緒", [0, 0, 0, 0]),
            ("1,000", [1, 1, 0, 0]), ("！", [0, 0, 2, 0]), ("!", [0, 0, 1, 0]), ("ＮＨＫ", [0, 2, 0, 0]),
            ("記者", [0, 0, 0, 0]), ("1つ", [0, 1, 0, 1]), ("９つ", [0, 2, 0, 1]), ("一つ", [0, 0, 0, 2]),
            ("2人", [0, 1, 0, 1]), ("二人", [0, 0, 0, 2]), ("三人", [0, 0, 0, 0]), ("3人", [1, 1, 0, 0]),
            ("10日", [1, 1, 0, 0]),
        ];
        for (surface, want) in cases {
            assert_eq!(sides(surface), *want, "{surface}");
        }
    }

    #[test]
    fn buckets_are_the_setting_against_the_side() {
        // numerals Arabic, digits and letters full width, symbols half width, native counts kanji
        let style = Style { numerals: 1, alnum_width: 2, symbol_width: 1, native_counts: 2 };
        let got = buckets(&style, ["3", "３", "三", "!", "！", "1つ", "一つ", "記者"].into_iter());
        assert_eq!(got, vec![
            1, 3, 0, 0, //  3: numerals (1-1)*2+1, width (2-1)*2+1
            1, 4, 0, 0, //  ３
            2, 0, 0, 0, //  三
            0, 0, 1, 0, //  !
            0, 0, 2, 0, //  ！
            0, 3, 0, 3, //  1つ: native (2-1)*2+1
            0, 0, 0, 4, //  一つ
            0, 0, 0, 0, //  記者
        ]);
        assert!(buckets(&Style::default(), ["3"].into_iter()).is_empty());
        assert!(buckets(&Style { numerals: 7, ..Style::default() }, ["3"].into_iter()).is_empty());
    }

    #[test]
    fn context_fallback_infers_fullwidth_only_when_unambiguous() {
        let base = Style::default();
        assert_eq!(base.with_context_fallback("２００６年７月５日、").alnum_width, FULL);
        assert_eq!(base.with_context_fallback("2006年7月5日、").alnum_width, UNSET);
        assert_eq!(base.with_context_fallback("２００６年と2007年").alnum_width, UNSET);
        // Explicit user preference is never overridden.
        let explicit = Style { alnum_width: HALF, ..Style::default() };
        assert_eq!(explicit.with_context_fallback("２００６年").alnum_width, HALF);
    }
}
