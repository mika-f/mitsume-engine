# Dictionaries & Personalization

`mitsume-engine` supports personalization without retraining the neural models: personal user dictionaries, large zero-copy extra dictionaries, 4-axis writer style preferences, decode-time commit history, and neural input history.

---

## 1. User Lexicon (Personal Words)

Use the **user lexicon** (`mitsume_core::user_lexicon::UserLexicon` / `mitsume_user_lexicon_*`) for personal vocabulary such as names, projects, handles, and fixed phrases.

- Registered entries are overlaid directly onto the lattice at rank 0 with the median Mozc cost of their `Kind`, scored by the Pruner plus a fixed bonus (`a + b * ln(1 + count) * 2^(-days / half_life_days)`, defaults: `a = 4.0`, `b = 1.0`, `half_life_days = 30.0`), and kept reachable among candidates (`Candidate.user == true`).
- Readings may be hiragana/katakana (normalized to hiragana, 1–32 chars) **or** lowercase Latin spellings (e.g. `github` -> `GitHub`, overlaid on English key conversions).

### Kinds

| Rust (`user_lexicon::Kind`) | C Constant (`mitsume.h`) | TSV Name |
|---|---|---|
| `Kind::Surname` | `MITSUME_USER_KIND_SURNAME` (`0`) | `人名姓` |
| `Kind::GivenName` | `MITSUME_USER_KIND_GIVEN_NAME` (`1`) | `人名名` |
| `Kind::Place` | `MITSUME_USER_KIND_PLACE` (`2`) | `地名` |
| `Kind::Organization` | `MITSUME_USER_KIND_ORGANIZATION` (`3`) | `組織` |
| `Kind::Product` | `MITSUME_USER_KIND_PRODUCT` (`4`) | `製品/作品` |
| `Kind::Noun` | `MITSUME_USER_KIND_NOUN` (`5`) | `一般名詞` |
| `Kind::Phrase` | `MITSUME_USER_KIND_PHRASE` (`6`) | `固定句` |
| `Kind::Adjective` | `MITSUME_USER_KIND_ADJECTIVE` (`7`) | `形容詞` |

### Adjectives

Register an adjective once, in the form ending in い, and its other forms convert too (`user_lexicon::inflections`). `ちがい` → `違い` gives 違くて, 違かった, 違くない and 違ければ; `かっこいい` → `カッコいい` gives カッコよくて.

- The forms are cut as the dictionary cuts its own adjectives: `違く`, `違かっ`, `違けれ`, `違かろ`, `違けりゃ`, `違さ`, `違そう`, `違すぎ`.
- The forms are short and turn up inside other words, so a form gets the bonus only where it is surely the adjective:
  - before what the form goes on with (`違く` + て / ない / なる / する, `違かっ` + た), so `ちがくぶ` stays 地学部;
  - not over a common word and its particle, so `どっちがかった` stays どっちが勝った;
  - not over a verb and たい, so with `いたい` → `イタい`, `あいたかった` stays 会いたかった;
  - not over a noun with the same reading before another noun or って, so `ちがくてすと` stays 地学テスト;
  - not where the dictionary already has that spelling first, so `まちがい` stays 間違い.
- Elsewhere a form is an ordinary edge without the bonus, and `Candidate::user` is not set for it.
- Choosing a form counts as a use of the registered word. The TSV holds only the word as registered.
- An adjective whose reading or surface does not end in い converts only as registered.

### TSV File Format

Saved/loaded with `UserLexicon::save` / `UserLexicon::load` (or `mitsume_user_lexicon_save` / `mitsume_user_lexicon_load`; also auto-loaded in `mitsume-ffi` if `MITSUME_USER_LEXICON` is set):

```tsv
# mitsume user lexicon 1
みつめ	Mitsume	製品/作品	3	1735689600
しずみ	sizumita	人名名	0	
github	GitHub	製品/作品	5	1735689600
```

Columns: `reading`, `surface`, `kind`, `count`, `last_selected` (Unix seconds, empty if never selected).

---

## 2. Large-Scale Extra Dictionaries (`.mdict`)

For large domain dictionaries (10,000 to 1,000,000+ entries such as medical terms, NEologd, anime/game vocabularies, or SKK dictionaries), use **extra dictionaries** (`ExtraDict` / `add_extra_dict` / `mitsume_engine_add_extra_dict`) rather than the user lexicon.

### Supported Input Formats (Auto-Detected)

1. **Pre-compiled `.mdict` (`MTSMDICT` binary)** — memory-mapped directly in `< 0.1 ms` with near-zero RAM overhead.
2. **Mozc / NEologd 5-column TSV** — `reading \t left_id \t right_id \t cost \t surface`
3. **Google Japanese Input / Mozc user / ATOK / MS-IME TSV or CSV** — `reading \t surface [\t pos ...]`
4. **SKK dictionaries (`SKK-JISYO.*`)** — `reading /cand1;annotation/cand2/` (okuri-ari entries are automatically skipped)

### Pre-Compiling to `.mdict` for Instant Startup

Text dictionaries can be loaded directly (compiled in memory on load), or compiled once to `.mdict` for instant zero-copy `mmap` loading:

```rust
use std::path::Path;
use mitsume_core::extra_dict;

let stats = extra_dict::compile_file(
    Path::new("./SKK-JISYO.L"),
    Path::new("./SKK-JISYO.L.mdict"),
)?;
println!(
    "Compiled {} entries across {} readings (skipped {})",
    stats.entry_count, stats.reading_count, stats.skipped_lines
);
```

In C (`mitsume.h`):

```c
MitsumeExtraDictStats stats = {0};
mitsume_extra_dict_compile("SKK-JISYO.L", "SKK-JISYO.L.mdict", &stats);
mitsume_engine_add_extra_dict(engine, "skk-l", "SKK-JISYO.L.mdict", NULL, NULL);
/* Later, unload by ID: */
mitsume_engine_remove_extra_dict(engine, "skk-l", NULL);
```

- Multiple extra dictionaries can be loaded simultaneously under distinct string IDs (`"medical"`, `"skk-l"`, etc.) and added/removed independently at runtime.
- Per reading, up to 16 surfaces per extra dictionary are injected so huge dictionaries never crowd out regular candidates inside the per-position lattice cap.

---

## 3. Writer Style Preferences (4 Axes)

`mitsume-v1` Pruners accept 4 per-edge categorical style axes (with zero overhead when unset):

| Axis | Field (`Style`) | Values | Effect |
|---|---|---|---|
| 0 | `numerals` | `UNSET (0)`, `ARABIC (1)`, `KANJI (2)` | Quantities, dates, counts (`3人` / `2024年` vs `三人` / `二〇二四年`). Lexicalized kanji words (`一般`, `一番`) stay untouched. |
| 1 | `alnum_width` | `UNSET (0)`, `HALF (1)`, `FULL (2)` | Latin letters and digits (`A1` vs `Ａ１`). When `UNSET`, full-width context automatically triggers full-width fallback (`Style::with_context_fallback`). |
| 2 | `symbol_width` | `UNSET (0)`, `HALF (1)`, `FULL (2)` | ASCII symbols with full-width forms (`!` vs `！`; excludes `,` and `.`). |
| 3 | `native_counts` | `UNSET (0)`, `ARABIC (1)`, `KANJI (2)` | Native counters (`1つ` / `2人` vs `一つ` / `二人`). |

---

## 4. Commit History & Neural Input History

`mitsume-engine` tracks two complementary forms of user history:

1. **Confirmed Commit History (`History` / `mitsume_history_*`)**
   - Applied as a decode-time score bonus after the Pruner (never alters the lattice).
   - Learns spelling preferences (kana, Latin/width, kanji/names) and number formats before counters (`半角`, `全角`, `漢数字`, `カンマ区切り`), with exponential half-life decay (default 30 days) and surrounding-reading context boost.
   - Capacity defaults to 10,000 items (LRU eviction). Persisted as `# mitsume history 1` TSV (`History::save` / `History::load`, or auto-loaded in `mitsume-ffi` via `MITSUME_HISTORY`).

2. **Neural Input History (`InputHistory` / `mitsume_input_history_*`)**
   - Records committed sentences (1–3 segment phrases with count, recency age, coarse POS, and 3-char left/right reading context; up to 25,000 entries, evicted to 20,000).
   - Recalls up to 24 matching items per conversion and feeds 7 categorical feature columns directly into the neural Pruner (`Backend::reads_history() == true`).
   - Persisted as `# mitsume input history 1` TSV (`mitsume_input_history_save` / `mitsume_input_history_load`).

---

## 5. Building System Dictionaries Offline (`mitsume-tools`)

Official `mitsume-v1` bundles on Hugging Face already ship pre-built `lexicon.dict` and `english.dat` files. If you want to rebuild them from raw Mozc OSS + SudachiDict sources or a custom English word list, use `crates/mitsume-tools`:

### Build `lexicon.dict` (`mitsume-dict`)

```bash
cargo run --release -p mitsume-tools --bin mitsume-dict -- \
  --mozc /path/to/mozc_dict_dir \
  --sudachi /path/to/sudachi_csv_dir \
  --out ./lexicon.dict \
  --top-n 60 \
  --top-n-sudachi 30
```

### Build `english.dat` (`mitsume-english`)

```bash
cargo run --release -p mitsume-tools --bin mitsume-english -- \
  --dictionary ./lexicon.dict \
  --words /path/to/english_words.tsv \
  --out ./english.dat
```

Pass `--probe github pythonno` to inspect individual English word entries and typed-key scores.

---

## 6. Single Kanji

Neither Mozc's word dictionary nor SudachiDict lists every kanji by itself: under `ぼう` they have `防`, `棒` and `某`, but not `望`. The engine carries Mozc's single-kanji table (`crates/mitsume-core/data/single_kanji.tsv`, reading -> kanji), with each reading's kanji put in order of how much the dictionary's words use them, and offers the kanji the lattice lacks when the candidates of a segment or span are asked for (`segment_candidates` / `span_candidates`, `mitsume_conversion_segment_candidates` / `mitsume_conversion_span_candidates`).

- They come after the full-span candidates and before the partial prefixes, in the table's order, scored 10 below the lowest full-span candidate: they never change which candidate is best, and take no visible share of the probabilities. With a limit (`k > 0`), they only fill the room the full-span candidates leave, except the one the segment is spelled as, which is always there, and those typed before where the span has [signs](#7-emoji-and-other-signs) too, which share the signs' places; the partial prefixes get what is left after them.
- A partial prefix spelled the same stays a candidate of its own: for `たかの`, 鷹 for the whole reading and 鷹 + の.
- They are not part of the lattice. The Pruner does not see them, `lexicon.dict` does not hold them, and whole-sentence candidates never use them.
- A kanji the user typed before with the same reading (the neural input history) goes right after the candidates at the front.
- When a chosen kanji is committed, the neural input history records it; the confirmed commit history does not learn it.

### Build `single_kanji.tsv` (`mitsume-single-kanji`)

The table is compiled into the engine, so it is made only when Mozc's table or the dictionary changes:

```bash
cargo run --release -p mitsume-tools --bin mitsume-single-kanji -- \
  --table /path/to/mozc/src/data/single_kanji/single_kanji.tsv \
  --dictionary ./lexicon.dict \
  --out crates/mitsume-core/data/single_kanji.tsv
```

It splits every Mozc word of the dictionary into its characters' readings (願望 がんぼう = 願 がん + 望 ぼう) and puts the kanji the words use most with a reading first, cheaper words counting more. Uses before hiragana only count after all the others: in 申す, もう is what is left of a word without its ending, and seldom what one types for 申. The kanji no word uses with a reading keep Mozc's order, at the end; no row and no kanji is added or left out. Pass `--probe ぼう しょう` to print rows before and after. Mozc's commit is in `single_kanji.LICENSE`.

---

## 7. Emoji and Other Signs

The engine offers the characters of Unicode CLDR's Japanese annotations, [`common/annotations/ja.xml`](https://github.com/unicode-org/cldr/blob/main/common/annotations/ja.xml), under their names and keywords there: emoji, and also arrows, brackets, currency and mathematical signs, shapes and notes (`寿司` 🍣, `矢印` →, `平方根` √, `米印` ※). The table (`crates/mitsume-core/data/signs.tsv`, keyword -> signs) is made from these and from no list of our own; which names and keywords it leaves out, what it takes from inside a name, and the order of a keyword's signs are [the builder's rules](#build-signstsv-and-emoji_versionstsv-mitsume-signs). The emoji that the file leaves to CLDR's derived annotations (the flags, `日本` 🇯🇵, the families and couples, the people with a kind of hair) come from `common/annotationsDerived/ja.xml`. Other characters that only that file has are not in the table (`฿` and some more currency signs).

The keywords are words as people write them, not readings, and the engine does not guess readings for them. When the candidates of a segment or span are asked for, it walks the lattice for the keywords that some path over the whole span spells (`Conversion::keywords`): `すし` can be 寿司, and `あかいはーと` 赤い + ハート.

- **Which keywords**: katakana and hiragana, full- and half-width letters, digits and symbols, and upper and lower case are the same, and spaces and `・` do not count (`signs::normalized`). A keyword that only several words side by side spell must score within 8 of the best path of the span (one for each kana of a longer reading), without what the user's words and the history add to either, or 生 + 命 would put 🧬 under `しょうめい`.
- **Which signs first**: a keyword is as likely as its spelling in its context is for the Pruner, and its signs share that, the nth 1/n as much as the first. So `かみ` has 📜 (紙), 💇 (髪) and ⬆️ (上) near the top, the likeliest word's first.
- They stay outside the lattice, as the [single kanji](#6-single-kanji) do, with a score that takes no visible share of the probabilities. `Candidate.sign` (`MitsumeCandidate.sign`) marks them. A sign that the dictionary has as a word (`どる`: $, `まる`: ○) stays that word, unmarked, and comes before the other signs.
- The first twenty come right after the candidates at the front (the first candidate, the user's words, what the history learned, and those words that are signs), and any others after the other full-span candidates, before the single kanji, so that a keyword with a hundred signs (`動物`) does not bury the words. With a limit `k`, those that go before the words, the signs that are words among them, have up to a third of it, however many words there are; the others only the room that is left. The one the span is spelled as is always there. A symbol's signs (`！`: ❗️) all come after its variants.
- A sign is never the first candidate, nor in a whole-sentence one, unless it was chosen.
- One typed before with the same reading (the neural input history) goes before the others (a symbol's too). It is recorded by itself for this, and not recalled for the Pruner. An emoji is left out of the runs of segments that the Pruner does read; another sign is in them as any symbol (`右→`). The confirmed commit history does not learn a sign.
- One the user registered (`すし` -> 🍣) is a word like any other, and none of the above applies to it.
- `Engine::set_emoji` (`mitsume_engine_set_emoji`) sets the newest version of Unicode Emoji to offer, for a system whose font draws no newer one; `signs::Version::NONE` offers no signs at all. `emoji_versions.tsv` has the version of each emoji.
- Emoji with a skin tone are not offered, nor the skin tones and the kinds of hair by themselves (🏻, 🦰).
- `Engine::has_signs` (`mitsume_conversion_has_signs`) tells whether a span has any without making its candidates.

### Build `signs.tsv` and `emoji_versions.tsv` (`mitsume-signs`)

Both are compiled into the engine, so they are made only when a new CLDR or Unicode Emoji comes out. The list of emoji, their spelling and their versions are from [`emoji-test.txt`](https://unicode.org/Public/emoji/), except that the old signs Japanese fonts also have a plain glyph for (⭐️, ❗️) get U+FE0F too:

```bash
cargo run --release -p mitsume-tools --bin mitsume-signs -- \
  --annotations /path/to/cldr/common/annotations/ja.xml \
  --derived /path/to/cldr/common/annotationsDerived/ja.xml \
  --emoji-test /path/to/emoji-test.txt \
  --out-dir crates/mitsume-core/data
```

The keywords are CLDR's names and keywords, but for the ones nobody types: those with a colon or a parenthesis, which only tell a sign from its like (`家族: 男性、女の子`). Of these,

- a flag's name has the region instead, under each of its names (`旗: ミャンマー (ビルマ)`: `ミャンマー`, `ビルマ`), and a keycap's its key (`囲み数字: 10`: `10`);
- what another name has before a parenthesis at its end is a keyword (`地球 (アメリカ大陸)`: `地球`);
- a time is one (`10:30`).

A keyword's signs are those it is the name of, then the others. In each, the emoji of before Unicode Emoji 1.0, which are the better known ones, and the signs that are no emoji come before the newer emoji; then those with the keyword in their name, the more of the name it is the earlier; then the rest in CLDR's order; and last the woman and the man of a person who has the keyword too. A sign that is left without a keyword is an error. Pass `--probe 寿司 矢印` to print rows. CLDR's commit is in `signs.LICENSE`.
