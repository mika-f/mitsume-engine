//! Bracket pair inference (context + in-conversion stack) and symbol/bracket candidate expansion.
//!
//! Keeps the neural Pruner's lattice and training distribution untouched while providing:
//! - rich opening/closing bracket candidates for `「` / `」` (and other bracket/symbol keys),
//! - both full-width and half-width candidates for every symbol reading, and
//! - deterministic stack-based closing-bracket inference across committed left context and within a conversion.

/// Asymmetric opening/closing bracket pairs tracked by the closing-bracket inference stack.
///
/// Intentionally excludes `<`/`>` and `＜`/`＞` so comparisons and arrows (`a < b`, `->`) never trigger
/// spurious closing-bracket inference.
pub const BRACKET_PAIRS: &[(char, char)] = &[
    ('「', '」'),
    ('『', '』'),
    ('【', '】'),
    ('“', '”'),
    ('（', '）'),
    ('［', '］'),
    ('〈', '〉'),
    ('《', '》'),
    ('〔', '〕'),
    ('｛', '｝'),
    ('‘', '’'),
    ('〝', '〟'),
    ('[', ']'),
    ('(', ')'),
    ('{', '}'),
    ('≪', '≫'),
    ('｢', '｣'),
];

/// Returns the matching closing bracket for an opening bracket `open`, if tracked.
pub fn open_to_close(open: char) -> Option<char> {
    BRACKET_PAIRS.iter().find_map(|&(o, c)| (o == open).then_some(c))
}

/// Returns the matching opening bracket for a closing bracket `close`, if tracked.
pub fn close_to_open(close: char) -> Option<char> {
    BRACKET_PAIRS.iter().find_map(|&(o, c)| (c == close).then_some(o))
}

/// Whether `reading` is a single-character bracket reading whose choices should never be learned into `History`
/// (so context-dependent closing brackets or one-off bracket selections do not stick globally).
pub fn is_bracket_reading(reading: &str) -> bool {
    let mut chars = reading.chars();
    let Some(c) = chars.next() else { return false };
    chars.next().is_none() && (open_to_close(c).is_some() || close_to_open(c).is_some())
}

/// Stack of unmatched opening brackets from the current line of text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BracketStack {
    stack: Vec<char>,
}

impl BracketStack {
    /// Builds the unmatched opening-bracket stack from the left `context`.
    /// Resets on newlines (`\n` / `\r`) so an unclosed bracket on an earlier line never leaks across paragraphs.
    pub fn from_context(context: &str) -> Self {
        let line = match context.rfind(['\n', '\r']) {
            Some(pos) => &context[pos + 1..],
            None => context,
        };
        let mut s = Self::default();
        s.push_str(line);
        s
    }

    /// Updates the stack with a single character.
    pub fn push_char(&mut self, c: char) {
        if c == '\n' || c == '\r' {
            self.stack.clear();
            return;
        }
        if open_to_close(c).is_some() {
            self.stack.push(c);
        } else if let Some(expected_open) = close_to_open(c) {
            if let Some(pos) = self.stack.iter().rposition(|&o| o == expected_open) {
                self.stack.truncate(pos);
            }
        }
    }

    /// Updates the stack with every character of `text`.
    pub fn push_str(&mut self, text: &str) {
        for c in text.chars() {
            self.push_char(c);
        }
    }

    /// The top unmatched opening bracket, if any.
    pub fn top(&self) -> Option<char> {
        self.stack.last().copied()
    }

    /// The closing bracket inferred for a single-character closing-bracket reading `reading_char`:
    /// - `'」'` (from the `]` key) closes whatever opening bracket is currently on top of the stack.
    /// - `'）'` (from the `)` key) closes `'('` as half-width `')'` when `'('` is on top of the stack,
    ///   without overriding explicit `）` inside other brackets (e.g. `【1）`).
    pub fn expected_close_for(&self, reading_char: char) -> Option<char> {
        match reading_char {
            '」' => self.stack.last().and_then(|&open| open_to_close(open)),
            '）' => (self.stack.last() == Some(&'(')).then_some(')'),
            _ => None,
        }
    }
}

/// Convenience helper: infers the closing bracket for `reading_char` immediately after `context`.
pub fn infer_closing_bracket(context: &str, reading_char: char) -> Option<char> {
    BracketStack::from_context(context).expected_close_for(reading_char)
}

/// Curated ordered candidate list for a single-character bracket or symbol reading.
///
/// Always includes both full-width and half-width forms for symbols, and rich bracket alternatives for
/// opening/closing bracket keys (`「`, `」`, `『`, `』`, `（`, `）`, etc.). Returns `None` for non-symbol
/// or multi-character readings.
pub fn symbol_candidates(reading: &str) -> Option<Vec<String>> {
    let mut chars = reading.chars();
    let c = chars.next()?;
    if chars.next().is_some() {
        return None;
    }

    let static_list: Option<&[&str]> = match c {
        '「' => Some(&["「", "『", "【", "“", "（", "［", "〈", "《", "〔", "｛", "‘", "〝", "[", "(", "{", "｢"]),
        '」' => Some(&["」", "』", "】", "”", "）", "］", "〉", "》", "〕", "｝", "’", "〟", "]", ")", "}", "｣"]),
        '『' => Some(&["『", "「", "【", "“", "（", "［", "〈", "《", "〔", "｛", "‘", "〝", "[", "(", "{", "｢"]),
        '』' => Some(&["』", "」", "】", "”", "）", "］", "〉", "》", "〕", "｝", "’", "〟", "]", ")", "}", "｣"]),
        '【' => Some(&["【", "「", "『", "“", "（", "［", "〈", "《", "〔", "｛", "‘", "〝", "[", "(", "{"]),
        '】' => Some(&["】", "」", "』", "”", "）", "］", "〉", "》", "〕", "｝", "’", "〟", "]", ")", "}"]),
        '（' => Some(&["（", "(", "「", "『", "【", "“", "［", "〈", "《", "〔", "｛", "[", "{"]),
        '(' => Some(&["(", "（", "「", "『", "【", "“", "［", "〈", "《", "〔", "｛", "[", "{"]),
        '）' => Some(&["）", ")", "」", "』", "】", "”", "］", "〉", "》", "〕", "｝", "]", "}"]),
        ')' => Some(&[")", "）", "」", "』", "】", "”", "］", "〉", "》", "〕", "｝", "]", "}"]),
        '［' => Some(&["［", "[", "「", "『", "【", "“", "（", "｛"]),
        '[' => Some(&["[", "［", "「", "『", "【", "“", "（", "｛"]),
        '］' => Some(&["］", "]", "」", "』", "】", "”", "）", "｝"]),
        ']' => Some(&["]", "］", "」", "』", "】", "”", "）", "｝"]),
        '｛' => Some(&["｛", "{", "「", "『", "【", "（", "［"]),
        '{' => Some(&["{", "｛", "「", "『", "【", "（", "［"]),
        '｝' => Some(&["｝", "}", "」", "』", "】", "）", "］"]),
        '}' => Some(&["}", "｝", "」", "』", "】", "）", "］"]),
        '！' => Some(&["！", "!"]),
        '!' => Some(&["!", "！"]),
        '？' => Some(&["？", "?"]),
        '?' => Some(&["?", "？"]),
        '、' => Some(&["、", "，", ",", "､"]),
        '，' => Some(&["，", ",", "、", "､"]),
        ',' => Some(&[",", "，", "、", "､"]),
        '。' => Some(&["。", "．", ".", "｡"]),
        '．' => Some(&["．", ".", "。", "｡"]),
        '.' => Some(&[".", "．", "。", "｡"]),
        '・' => Some(&["・", "／", "/", "･"]),
        '／' => Some(&["／", "/", "・", "･"]),
        '/' => Some(&["/", "／", "・", "･"]),
        'ー' => Some(&["ー", "－", "-", "−", "―", "‐", "ｰ"]),
        '－' => Some(&["－", "-", "ー", "−", "―", "‐"]),
        '-' => Some(&["-", "－", "ー", "−", "―", "‐"]),
        '〜' => Some(&["〜", "～", "~"]),
        '～' => Some(&["～", "~", "〜"]),
        '~' => Some(&["~", "～", "〜"]),
        '"' => Some(&["\"", "＂", "“", "”"]),
        '＂' => Some(&["＂", "\"", "“", "”"]),
        '\'' => Some(&["'", "＇", "‘", "’"]),
        '＇' => Some(&["＇", "'", "‘", "’"]),
        '<' => Some(&["<", "＜", "〈", "《", "≪"]),
        '＜' => Some(&["＜", "<", "〈", "《", "≪"]),
        '>' => Some(&[">", "＞", "〉", "》", "≫"]),
        '＞' => Some(&["＞", ">", "〉", "》", "≫"]),
        _ => None,
    };

    if let Some(list) = static_list {
        return Some(list.iter().map(|&s| s.to_string()).collect());
    }

    // Any remaining ASCII punctuation/symbol: offer both half-width and full-width.
    if ('!'..='~').contains(&c) && !c.is_ascii_alphanumeric() {
        let full = char::from_u32(c as u32 + 0xFEE0)?;
        return Some(vec![c.to_string(), full.to_string()]);
    }
    // Any remaining full-width ASCII punctuation/symbol: offer both full-width and half-width.
    if ('！'..='～').contains(&c) {
        let half = char::from_u32(c as u32 - 0xFEE0)?;
        if !half.is_ascii_alphanumeric() {
            return Some(vec![c.to_string(), half.to_string()]);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bracket_stack_tracks_nesting_and_resets_on_newline() {
        assert_eq!(infer_closing_bracket("", '」'), None);
        assert_eq!(infer_closing_bracket("【お知らせ", '」'), Some('】'));
        assert_eq!(infer_closing_bracket("【お知らせ】", '」'), None);
        assert_eq!(infer_closing_bracket("「彼は『すごい", '」'), Some('』'));
        assert_eq!(infer_closing_bracket("「彼は『すごい』と言った", '」'), Some('」'));
        assert_eq!(infer_closing_bracket("“AI", '」'), Some('”'));
        assert_eq!(infer_closing_bracket("（補足", '」'), Some('）'));
        assert_eq!(infer_closing_bracket("【古い見出し\nあたらしい文", '」'), None);
        assert_eq!(infer_closing_bracket("【項目1】\n【項目2", '」'), Some('】'));
        // Unmatched stray closer is ignored
        assert_eq!(infer_closing_bracket("1) テスト", '」'), None);
        // Inner unclosed bracket unwinds cleanly when outer closes
        assert_eq!(infer_closing_bracket("「テスト（注釈」", '」'), None);
        // Comparisons / arrows do not trigger bracket inference
        assert_eq!(infer_closing_bracket("a < b", '」'), None);
        // Explicit `）` closes `(` as `)` but does not override other bracket types
        assert_eq!(infer_closing_bracket("(test", '）'), Some(')'));
        assert_eq!(infer_closing_bracket("【1", '）'), None);
    }

    #[test]
    fn symbol_candidates_cover_brackets_and_both_widths() {
        let open = symbol_candidates("「").unwrap();
        assert_eq!(&open[..5], ["「", "『", "【", "“", "（"]);
        assert!(open.contains(&"[".to_string()));
        assert!(open.contains(&"［".to_string()));

        let close = symbol_candidates("」").unwrap();
        assert_eq!(&close[..5], ["」", "』", "】", "”", "）"]);
        assert!(close.contains(&"]".to_string()));
        assert!(close.contains(&"］".to_string()));

        assert_eq!(symbol_candidates("！").unwrap(), vec!["！", "!"]);
        assert_eq!(symbol_candidates("？").unwrap(), vec!["？", "?"]);
        assert_eq!(symbol_candidates("@").unwrap(), vec!["@", "＠"]);
        assert_eq!(symbol_candidates("＠").unwrap(), vec!["＠", "@"]);
        assert_eq!(symbol_candidates("+").unwrap(), vec!["+", "＋"]);
        assert!(symbol_candidates("、").unwrap().contains(&",".to_string()));
        assert!(symbol_candidates("、").unwrap().contains(&"，".to_string()));
        assert!(symbol_candidates("。").unwrap().contains(&".".to_string()));
        assert!(symbol_candidates("。").unwrap().contains(&"．".to_string()));
        assert!(symbol_candidates("・").unwrap().contains(&"/".to_string()));
        assert!(symbol_candidates("・").unwrap().contains(&"／".to_string()));
        assert!(symbol_candidates("ー").unwrap().contains(&"-".to_string()));
        assert!(symbol_candidates("ー").unwrap().contains(&"－".to_string()));
        assert!(symbol_candidates("〜").unwrap().contains(&"~".to_string()));
        assert!(symbol_candidates("〜").unwrap().contains(&"～".to_string()));
        assert!(symbol_candidates("あ").is_none());
        assert!(symbol_candidates("a").is_none());
        assert!(symbol_candidates("1").is_none());
        assert!(symbol_candidates("かっこ").is_none());
    }
}
