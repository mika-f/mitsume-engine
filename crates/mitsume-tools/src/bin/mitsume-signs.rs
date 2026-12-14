//! Builds the table of emoji and other signs by their Japanese keywords (mitsume-core's `signs`) from Unicode CLDR.
//!
//!     cargo run --release --bin mitsume-signs -- --annotations <cldr>/common/annotations/ja.xml \
//!         --derived <cldr>/common/annotationsDerived/ja.xml --emoji-test emoji-test.txt \
//!         --out-dir crates/mitsume-core/data [--probe 寿司 矢印 ...]
//!
//! - `--annotations` has a name and keywords for each sign. Its signs are all taken, but for the parts of emoji by
//!   themselves (the skin tones and the kinds of hair, `component` in emoji-test.txt).
//! - `--derived` has those CLDR makes from them and its names of regions: only for the emoji the first leaves out, which
//!   are of several characters (🇯🇵 旗: 日本). Those of a skin tone are left out.
//! - `--emoji-test` is Unicode's (https://unicode.org/Public/<version>/emoji/emoji-test.txt): which emoji there are, how
//!   they are written (with U+FE0F or without it, but `PLAIN_GLYPHS` always with it), and which version of Unicode
//!   Emoji added each.
//!
//! The keywords are the names and the keywords, written as `signs::normalized` has them, but for those nobody types: what
//! CLDR puts together with a colon or a parenthesis to tell signs apart (家族: 男性、女の子). Instead of these,
//!
//! - the name of a flag or of a keycap has what it is of: ガーナ of 旗: ガーナ, and both ミャンマー and ビルマ of
//!   旗: ミャンマー (ビルマ);
//! - another one that ends with a parenthesis has what is before it, as a keyword and not the sign's name: 地球 of
//!   地球 (アメリカ大陸).
//!
//! A keyword's signs are those of that name, then the others: first the emoji there were before Unicode Emoji 1.0 and the
//! signs that are no emoji; of these, the ones whose name has the keyword in it, the more of the name it is the earlier
//! (ハート: 赤いハート before 大きくなるハート); and then in CLDR's order. In both, the woman and the man of a person with the
//! same keyword are the last.
//!
//! Writes `signs.tsv` (keyword, tab, signs separated by spaces) sorted by keyword, and `emoji_versions.tsv`
//! (version, tab, emoji). A line that is not understood, and an emoji without a name, is an error.
//!
//! --probe prints the rows of these keywords.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::process::ExitCode;

use mitsume_core::signs::normalized;

const EMOJI_STYLE: char = '\u{FE0F}';
const JOINER: &str = "\u{200D}";
const GENDERS: [&str; 2] = ["\u{2640}", "\u{2642}"];
/// Emoji that Unicode writes without U+FE0F, but Japanese fonts also have a plain glyph for (they are old signs that can
/// have both styles): with it, an app draws the emoji whatever the font of its text is.
const PLAIN_GLYPHS: &str = "⌚⌛◽◾☔☕♈♉♊♋♌♍♎♏♐♑♒♓♿⚓⚡⚪⚫⚽⚾⛄⛅⛔⛪⛲⛳⛵⛺⛽❗➿⬛⬜⭐⭕🀄🈚🈯";
/// The kinds of names that have what the sign is of after a colon (旗: ガーナ, 囲み数字: 10). The others have only what
/// tells it from its like there (家族: 男性、女の子).
const KINDS_OF: [&str; 2] = ["旗", "囲み数字"];

/// `emoji` without U+FE0F, as CLDR writes it.
fn plain(emoji: &str) -> String {
    emoji.replace(EMOJI_STYLE, "")
}

fn has_skin_tone(emoji: &str) -> bool {
    emoji.chars().count() > 1 && emoji.contains(|c| ('\u{1F3FB}'..='\u{1F3FF}').contains(&c))
}

/// The person `emoji` (`plain`) is the woman or the man of: 🙇 of 🙇‍♀, 🧑‍🍳 of 👩‍🍳. It may not be an emoji.
fn person_of(emoji: &str) -> Option<String> {
    for gender in GENDERS {
        let sign = format!("{JOINER}{gender}");
        if let Some(at) = emoji.find(&sign) {
            let after = &emoji[at + sign.len()..];
            if after.is_empty() || after.starts_with(JOINER) {
                return Some(format!("{}{after}", &emoji[..at]));
            }
        }
    }
    let rest = emoji.strip_prefix('👩').or_else(|| emoji.strip_prefix('👨'))?;
    rest.starts_with(JOINER).then(|| format!("🧑{rest}"))
}

/// Unicode's emoji, without those of a skin tone: how each is written by its `plain` spelling, and its version.
#[derive(Default)]
struct Emoji {
    /// `plain` spellings in Unicode's order.
    order: Vec<String>,
    all: HashMap<String, (String, (u8, u8))>,
    /// The skin tones and the kinds of hair by themselves, which are parts of emoji and none that one would write.
    components: HashSet<String>,
}

impl Emoji {
    fn parse(text: &str) -> Result<Emoji, String> {
        let mut emoji = Emoji::default();
        for (index, line) in text.lines().enumerate().filter(|(_, line)| !line.is_empty() && !line.starts_with('#')) {
            // 1F363 ; fully-qualified # 🍣 E0.6 sushi
            let bad = |what: &str| format!("emoji-test.txt's line {}: {what}", index + 1);
            let (points, rest) = line.split_once(';').ok_or_else(|| bad("no code points"))?;
            let (status, name) = rest.split_once('#').ok_or_else(|| bad("no name"))?;
            let is_component = status.trim() == "component";
            if !is_component && status.trim() != "fully-qualified" {
                continue;
            }
            if points.trim().is_empty() {
                return Err(bad("no code points"));
            }
            let mut written = points.split_whitespace().map(|point| u32::from_str_radix(point, 16).ok().and_then(char::from_u32))
                .collect::<Option<String>>().ok_or_else(|| bad("a code point that is none"))?;
            if is_component {
                emoji.components.insert(plain(&written));
                continue;
            }
            if has_skin_tone(&written) {
                continue;
            }
            if PLAIN_GLYPHS.contains(&written) {
                written.push(EMOJI_STYLE);
            }
            let version = name.split_whitespace().nth(1).and_then(|v| v.strip_prefix('E')).and_then(|v| v.split_once('.'))
                .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)))
                .ok_or_else(|| bad("no version"))?;
            let key = plain(&written);
            if emoji.all.insert(key.clone(), (written, version)).is_some() {
                return Err(bad("an emoji twice"));
            }
            emoji.order.push(key);
        }
        if emoji.order.is_empty() {
            return Err("emoji-test.txt has no emoji".into());
        }
        Ok(emoji)
    }

    fn versions_table(&self) -> String {
        let mut by_version: BTreeMap<(u8, u8), Vec<&str>> = BTreeMap::new();
        for (written, version) in self.order.iter().map(|key| &self.all[key]) {
            by_version.entry(*version).or_default().push(written);
        }
        by_version.iter().map(|((major, minor), emoji)| format!("{major}.{minor}\t{}\n", emoji.join(" "))).collect()
    }
}

/// What CLDR says of a sign.
#[derive(Debug, Default, PartialEq)]
struct Annotation {
    name: String,
    keywords: Vec<String>,
}

/// The annotations of an XML file of CLDR, in its order: one element on each line, as CLDR writes them.
fn annotations(file: &str, xml: &str) -> Result<Vec<(String, Annotation)>, String> {
    let mut all: Vec<(String, Annotation)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (number, line) in xml.lines().enumerate().filter(|(_, line)| line.contains("<annotation ")) {
        // <annotation cp="🍣">お寿司 | すし | 寿司</annotation>
        // <annotation cp="🍣" type="tts">すし</annotation>
        let bad = || format!("{file}'s line {}: not an annotation as expected", number + 1);
        let element = line.trim().strip_prefix("<annotation cp=\"").and_then(|rest| rest.strip_suffix("</annotation>"));
        let (sign, rest) = element.and_then(|element| element.split_once('"')).ok_or_else(bad)?;
        let (is_name, text) = match (rest.strip_prefix(" type=\"tts\">"), rest.strip_prefix('>')) {
            (Some(text), _) => (true, text),
            (None, Some(text)) => (false, text),
            (None, None) => return Err(bad()),
        };
        let (sign, text) = (unescaped(sign).ok_or_else(bad)?, unescaped(text).ok_or_else(bad)?);
        if sign.is_empty() || sign.contains(char::is_whitespace) || text.trim().is_empty() {
            return Err(bad());
        }
        let at = *index.entry(sign.clone()).or_insert_with(|| {
            all.push((sign, Annotation::default()));
            all.len() - 1
        });
        let annotation = &mut all[at].1;
        if is_name {
            annotation.name = text.trim().to_string();
        } else {
            annotation.keywords = text.split('|').map(|keyword| keyword.trim().to_string()).collect();
        }
    }
    match all.iter().find(|(_, annotation)| annotation.name.is_empty()) {
        Some((sign, _)) => Err(format!("{file}: {sign} has no name")),
        None if all.is_empty() => Err(format!("{file} has no annotations")),
        None => Ok(all),
    }
}

/// `text` without XML's escapes; None if it has markup or another escape.
fn unescaped(text: &str) -> Option<String> {
    let mut parts = text.split('&');
    let mut out = parts.next()?.to_string();
    for part in parts {
        let (escape, rest) = part.split_once(';')?;
        out.push(match escape {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => return None,
        });
        out.push_str(rest);
    }
    (!text.contains('<')).then_some(out)
}

/// The names and the other keywords that a sign's name gives: itself, or what the sign is of if it is one of `KINDS_OF`,
/// and what is before a parenthesis.
fn of_name(name: &str) -> (Vec<String>, Vec<String>) {
    let name = normalized(name);
    let of = name.split_once(':').filter(|(kind, _)| KINDS_OF.contains(kind)).map(|(_, of)| of);
    let in_parentheses = of.unwrap_or(&name).split_once('(').and_then(|(before, rest)| {
        let (inside, after) = rest.split_once(')')?;
        Some((before.to_string(), inside.to_string(), after))
    });
    match (of, in_parentheses) {
        // ミャンマー(ビルマ), ココス(キーリング)諸島
        (Some(_), Some((before, inside, after))) => (vec![format!("{before}{after}"), before, inside], vec![]),
        (Some(of), None) => (vec![of.to_string()], vec![]),
        // (what goes on after it may say the opposite: 正規部分群(逆方向)又は等しいの否定)
        (None, Some((before, _, ""))) => (vec![name], vec![before]),
        (None, _) => (vec![name], vec![]),
    }
}

/// Whether one would type `keyword` (`normalized`): not if it has a parenthesis, or a colon but in a time (10:30).
fn is_typed(keyword: &str) -> bool {
    !keyword.contains(['(', ')']) && (!keyword.contains(':') || keyword.chars().all(|c| c == ':' || c.is_ascii_digit()))
}

/// A sign of a keyword's row, by what puts it before others.
struct Ranked<'a> {
    /// The woman or the man of a person of the same row.
    gendered: bool,
    /// An emoji of Unicode Emoji 1.0 or later.
    recent: bool,
    /// How much of its name the keyword is, as a fraction (0 if the name does not have it).
    share: (usize, usize),
    /// Where it is in CLDR.
    order: usize,
    sign: &'a str,
}

/// `signs.tsv`, from the annotations of each sign.
///
/// An error if none is left for a sign.
fn table(emoji: &Emoji, signs: &[(String, Annotation)]) -> Result<String, String> {
    let mut named: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut others: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (at, (sign, annotation)) in signs.iter().enumerate() {
        // (a sign that is its own keyword, ※, is what one typed)
        let own = normalized(sign);
        let mut seen: HashSet<String> = [String::new(), own].into();
        let none = seen.len();
        let (names, more) = of_name(&annotation.name);
        for name in names {
            if is_typed(&name) && seen.insert(name.clone()) {
                named.entry(name).or_default().push(at);
            }
        }
        for keyword in annotation.keywords.iter().map(|keyword| normalized(keyword)).chain(more) {
            if is_typed(&keyword) && seen.insert(keyword.clone()) {
                others.entry(keyword).or_default().push(at);
            }
        }
        if seen.len() == none {
            return Err(format!("{sign} has no keyword that one would type"));
        }
    }
    let row = |keyword: &str, group: &[usize], inside: &HashSet<&str>| -> Vec<String> {
        let mut ranked: Vec<Ranked> = group.iter().map(|&order| {
            let (sign, annotation) = &signs[order];
            let name = normalized(&annotation.name);
            let share = if name.contains(keyword) { keyword.chars().count() } else { 0 };
            Ranked {
                gendered: person_of(sign).is_some_and(|person| inside.contains(person.as_str())),
                recent: emoji.all.get(sign).is_some_and(|(_, version)| *version >= (1, 0)),
                share: (share, name.chars().count()), order, sign,
            }
        }).collect();
        ranked.sort_by(|a, b| {
            a.gendered.cmp(&b.gendered).then(a.recent.cmp(&b.recent))
                .then((b.share.0 * a.share.1).cmp(&(a.share.0 * b.share.1)))
                .then(a.order.cmp(&b.order))
        });
        let written = |sign: &'_ str| emoji.all.get(sign).map_or(sign.to_string(), |(written, _)| written.clone());
        ranked.iter().map(|ranked| written(ranked.sign)).collect()
    };
    let keywords: BTreeSet<&String> = named.keys().chain(others.keys()).collect();
    Ok(keywords.into_iter().map(|keyword| {
        let groups: Vec<&Vec<usize>> = [named.get(keyword), others.get(keyword)].into_iter().flatten().collect();
        let inside: HashSet<&str> = groups.iter().copied().flatten().map(|&at| signs[at].0.as_str()).collect();
        let row: Vec<Vec<String>> = groups.into_iter().map(|group| row(keyword, group, &inside)).collect();
        format!("{keyword}\t{}\n", row.concat().join(" "))
    }).collect())
}

/// The signs of both files: all of the first but the components, and the emoji only the second has, in Unicode's order.
fn signs(emoji: &Emoji, annotations: Vec<(String, Annotation)>, derived: Vec<(String, Annotation)>)
         -> Result<Vec<(String, Annotation)>, String> {
    let mut signs: Vec<(String, Annotation)> = annotations.into_iter().map(|(sign, what)| (plain(&sign), what))
        .filter(|(sign, _)| !emoji.components.contains(sign)).collect();
    let known: HashSet<String> = signs.iter().map(|(sign, _)| sign.clone()).collect();
    let mut derived: HashMap<String, Annotation> = derived.into_iter().map(|(sign, what)| (plain(&sign), what)).collect();
    for sign in emoji.order.iter().filter(|sign| !known.contains(*sign)) {
        let annotation = derived.remove(sign).ok_or_else(|| format!("{sign} has no name in either file"))?;
        signs.push((sign.clone(), annotation));
    }
    Ok(signs)
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|at| args.get(at + 1).cloned())
}

fn run() -> Result<(), String> {
    let (Some(first), Some(derived), Some(unicode), Some(out)) =
        (arg("--annotations"), arg("--derived"), arg("--emoji-test"), arg("--out-dir")) else {
        return Err("usage: mitsume-signs --annotations FILE --derived FILE --emoji-test FILE --out-dir DIR [--probe KEYWORD ...]".into());
    };
    let read = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let emoji = Emoji::parse(&read(&unicode)?)?;
    let signs = signs(&emoji, annotations(&first, &read(&first)?)?, annotations(&derived, &read(&derived)?)?)?;
    let table = table(&emoji, &signs)?;
    for (name, text) in [("signs.tsv", &table), ("emoji_versions.tsv", &emoji.versions_table())] {
        let path = PathBuf::from(&out).join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!("{}", serde_json::json!({
        "out": out, "signs": signs.len(), "emoji": emoji.order.len(), "keywords": table.lines().count(),
        "pairs": table.split([' ', '\n']).count() - 1,
    }));
    let args: Vec<String> = std::env::args().collect();
    if let Some(at) = args.iter().position(|a| a == "--probe") {
        for keyword in &args[at + 1..] {
            let signs = table.lines().find_map(|line| line.strip_prefix(&format!("{}\t", normalized(keyword))));
            println!("{}", serde_json::json!({ "probe": keyword, "signs": signs }));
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

    const UNICODE: &str = "# group: Smileys & Emotion\n\
        2764 FE0F ; fully-qualified # ❤️ E0.6 red heart\n\
        2764 ; unqualified # ❤ E0.6 red heart\n\
        1F498 ; fully-qualified # 💘 E0.6 heart with arrow\n\
        1F647 ; fully-qualified # 🙇 E0.6 person bowing\n\
        1F647 1F3FB ; fully-qualified # 🙇🏻 E1.0 person bowing: light skin tone\n\
        1F647 200D 2640 FE0F ; fully-qualified # 🙇‍♀️ E4.0 woman bowing\n\
        1F647 200D 2640 ; minimally-qualified # 🙇‍♀ E4.0 woman bowing\n\
        1F64F ; fully-qualified # 🙏 E0.6 folded hands\n\
        1F3FB ; component # 🏻 E1.0 light skin tone\n\
        1F469 200D 1F373 ; fully-qualified # 👩‍🍳 E4.0 woman cook\n\
        1F9D1 200D 1F373 ; fully-qualified # 🧑‍🍳 E12.1 cook\n\
        1F970 ; fully-qualified # 🥰 E11.0 smiling face with hearts\n\
        2614 ; fully-qualified # ☔ E0.6 umbrella with rain drops\n\
        1F1E8 1F1E8 ; fully-qualified # 🇨🇨 E2.0 flag: Cocos (Keeling) Islands\n\
        1F1F2 1F1F2 ; fully-qualified # 🇲🇲 E2.0 flag: Myanmar (Burma)\n\
        1F468 200D 1F467 ; fully-qualified # 👨‍👧 E4.0 family: man, girl\n\
        1F51F ; fully-qualified # 🔟 E0.6 keycap: 10\n\
        1F565 ; fully-qualified # 🕥 E0.7 ten-thirty\n";
    const ANNOTATIONS: &str = "<ldml>\n\t<annotations>\n\
        \t\t<annotation cp=\"&lt;\">よりも小 | 記号</annotation>\n\
        \t\t<annotation cp=\"&lt;\" type=\"tts\">小なり</annotation>\n\
        \t\t<annotation cp=\"※\">※ | 米印</annotation>\n\
        \t\t<annotation cp=\"※\" type=\"tts\">米印</annotation>\n\
        \t\t<annotation cp=\"🏻\">薄い肌色</annotation>\n\
        \t\t<annotation cp=\"🏻\" type=\"tts\">薄い肌色</annotation>\n\
        \t\t<annotation cp=\"💘\">ハート | ハートに矢</annotation>\n\
        \t\t<annotation cp=\"💘\" type=\"tts\">ハートに矢を射る</annotation>\n\
        \t\t<annotation cp=\"👩‍🍳\">コック | 女性</annotation>\n\
        \t\t<annotation cp=\"👩‍🍳\" type=\"tts\">女性のコック</annotation>\n\
        \t\t<annotation cp=\"🧑‍🍳\">コック</annotation>\n\
        \t\t<annotation cp=\"🧑‍🍳\" type=\"tts\">コック</annotation>\n\
        \t\t<annotation cp=\"🕥\">10:30 | 10時半</annotation>\n\
        \t\t<annotation cp=\"🕥\" type=\"tts\">10時半</annotation>\n\
        \t\t<annotation cp=\"⊆\">部分集合</annotation>\n\
        \t\t<annotation cp=\"⊆\" type=\"tts\">部分集合</annotation>\n\
        \t\t<annotation cp=\"⊇\">部分集合（逆方向）</annotation>\n\
        \t\t<annotation cp=\"⊇\" type=\"tts\">部分集合（逆方向）</annotation>\n\
        \t\t<annotation cp=\"⋭\">群論 | 正規部分群（逆方向）又は等しいの否定</annotation>\n\
        \t\t<annotation cp=\"⋭\" type=\"tts\">正規部分群（逆方向）又は等しいの否定</annotation>\n\
        \t\t<annotation cp=\"⊂\">部分集合 | 集合</annotation>\n\
        \t\t<annotation cp=\"⊂\" type=\"tts\">真部分集合</annotation>\n\
        \t\t<annotation cp=\"♥\">ハート | トランプ</annotation>\n\
        \t\t<annotation cp=\"♥\" type=\"tts\">ハート</annotation>\n\
        \t\t<annotation cp=\"❤\">ハート | 赤いハート</annotation>\n\
        \t\t<annotation cp=\"❤\" type=\"tts\">赤いハート</annotation>\n\
        \t\t<annotation cp=\"🙇‍♀\">お願い</annotation>\n\
        \t\t<annotation cp=\"🙇‍♀\" type=\"tts\">おじぎする女</annotation>\n\
        \t\t<annotation cp=\"🙇\">お願い</annotation>\n\
        \t\t<annotation cp=\"🙇\" type=\"tts\">おじぎする人</annotation>\n\
        \t\t<annotation cp=\"🙏\">お願い</annotation>\n\
        \t\t<annotation cp=\"🙏\" type=\"tts\">祈り</annotation>\n\
        \t\t<annotation cp=\"🥰\">ハート | 顔 | お願い | コック</annotation>\n\
        \t\t<annotation cp=\"🥰\" type=\"tts\">ハートの顔</annotation>\n\
        \t\t<annotation cp=\"☔\">ＯＫ | 傘</annotation>\n\
        \t\t<annotation cp=\"☔\" type=\"tts\">傘と 雨</annotation>\n";
    const DERIVED: &str = "\t\t<annotation cp=\"🇲🇲\">旗</annotation>\n\
        \t\t<annotation cp=\"🇲🇲\" type=\"tts\">旗: ミャンマー (ビルマ)</annotation>\n\
        \t\t<annotation cp=\"🇨🇨\">旗</annotation>\n\
        \t\t<annotation cp=\"🇨🇨\" type=\"tts\">旗: ココス(キーリング)諸島</annotation>\n\
        \t\t<annotation cp=\"👨‍👧\">女の子 | 家族 | 男性</annotation>\n\
        \t\t<annotation cp=\"👨‍👧\" type=\"tts\">家族: 男性、女の子</annotation>\n\
        \t\t<annotation cp=\"🔟\">囲み数字</annotation>\n\
        \t\t<annotation cp=\"🔟\" type=\"tts\">囲み数字: 10</annotation>\n\
        \t\t<annotation cp=\"🙏🏻\">薄い肌色</annotation>\n\
        \t\t<annotation cp=\"🙏🏻\" type=\"tts\">祈り: 薄い肌色</annotation>\n";

    fn built() -> HashMap<String, String> {
        let emoji = Emoji::parse(UNICODE).unwrap();
        let signs = signs(&emoji, annotations("a", ANNOTATIONS).unwrap(), annotations("d", DERIVED).unwrap()).unwrap();
        assert_eq!(signs.len(), 21);
        let table = table(&emoji, &signs).unwrap();
        assert!(table.lines().is_sorted());
        table.lines().map(|line| {
            let (keyword, signs) = line.split_once('\t').unwrap();
            (keyword.to_string(), signs.to_string())
        }).collect()
    }

    #[test]
    fn every_name_and_keyword_has_its_signs() {
        let rows = built();
        let row = |keyword: &str| rows.get(keyword).map(String::as_str);
        assert_eq!(row("小なり"), Some("<"));
        assert_eq!(row("よりも小"), Some("<"));
        assert_eq!(row("薄い肌色"), None, "no skin tone, by itself or of an emoji");
        assert_eq!(row("傘と雨"), Some("☔️"));
        assert_eq!(row("ok"), Some("☔️"));
        // ※ is what one types for itself.
        assert_eq!((row("※"), row("米印")), (None, Some("※")));
        assert_eq!(row("旗"), Some("🇲🇲 🇨🇨"));
    }

    #[test]
    fn names_that_tell_signs_apart_are_no_keywords() {
        let rows = built();
        let of = |signs: &str| -> Vec<&str> {
            let mut keywords: Vec<&str> = rows.iter().filter(|(_, row)| *row == signs).map(|(keyword, _)| keyword.as_str()).collect();
            keywords.sort();
            keywords
        };
        // A flag's has the region, under each of its names.
        assert_eq!(of("🇲🇲"), ["びるま", "みゃんまー"]);
        assert_eq!(of("🇨🇨"), ["きーりんぐ", "ここす", "ここす諸島"]);
        assert_eq!(of("🔟"), ["10", "囲み数字"]);
        assert_eq!(of("👨‍👧"), ["女の子", "家族", "男性"]);
        assert_eq!(of("🕥"), ["10:30", "10時半"], "a time is what one types");
        assert_eq!(rows["部分集合"], "⊆ ⊂ ⊇", "the one it is the name of first, the one told apart from it last");
        assert_eq!(of("⋭"), ["群論"], "not what its name is the opposite of");
        assert!(rows.keys().all(|keyword| !keyword.contains(['(', ')'])));
    }

    #[test]
    fn the_more_of_the_name_a_keyword_is_the_earlier() {
        let rows = built();
        assert_eq!(rows["はーと"], "♥ ❤️ 💘 🥰", "its own name first, recent emoji last");
        assert_eq!(rows["はーとに矢"], "💘");
        assert_eq!(rows["お願い"], "🙇 🙏 🥰 🙇‍♀️", "the woman last, though CLDR has 🥰 later");
        assert_eq!(rows["こっく"], "🧑‍🍳 🥰 👩‍🍳", "also where only the person has the name");
    }

    #[test]
    fn every_emoji_has_its_version() {
        let versions = Emoji::parse(UNICODE).unwrap().versions_table();
        assert_eq!(versions, "0.6\t❤️ 💘 🙇 🙏 ☔️ 🔟\n0.7\t🕥\n2.0\t🇨🇨 🇲🇲\n4.0\t🙇‍♀️ 👩‍🍳 👨‍👧\n11.0\t🥰\n12.1\t🧑‍🍳\n");
    }

    #[test]
    fn what_is_wrong_in_the_files_is_an_error() {
        for xml in [
            "", "<annotation cp=\"🍣\">すし</annotation>\n", "<annotation cp=\"🍣\" type=\"tts\"></annotation>\n",
            "<annotation cp=\"🍣\" type=\"tts\" draft=\"x\">すし</annotation>\n", "<annotation cp=\"\" type=\"tts\">すし</annotation>\n",
            "<annotation cp=\"🍣\" type=\"tts\">&sushi;</annotation>\n", "<annotation cp=\"🍣\" type=\"tts\">すし\n",
        ] {
            assert!(annotations("a", xml).is_err(), "{xml:?}");
        }
        for lines in ["", "1F363\n", "; fully-qualified # x E0.6 nothing\n", "1F363 ; fully-qualified\n", "1F363 ; fully-qualified # 🍣 sushi\n", "FFFFFF ; fully-qualified # 🍣 E0.6 sushi\n"] {
            assert!(Emoji::parse(lines).is_err(), "{lines:?}");
        }
        assert!(Emoji::parse(&format!("{UNICODE}2764 FE0F ; fully-qualified # ❤️ E0.6 red heart\n")).is_err(), "twice");
        let emoji = Emoji::parse(UNICODE).unwrap();
        assert!(signs(&emoji, annotations("a", ANNOTATIONS).unwrap(), vec![]).is_err(), "🇲🇲 has no name");
        let untyped = annotations("a", "<annotation cp=\"⩽\" type=\"tts\">不等号: 斜め</annotation>\n").unwrap();
        assert!(table(&emoji, &untyped).is_err(), "no keyword of ⩽ is one that one would type");
        // (・ itself is nothing as `normalized` has it)
        for (name, is_typed) in [("中点", true), ("点: 中", false)] {
            let dot = annotations("a", &format!("<annotation cp=\"・\" type=\"tts\">{name}</annotation>\n")).unwrap();
            assert_eq!(table(&emoji, &dot).is_ok(), is_typed, "{name}");
        }
    }
}
