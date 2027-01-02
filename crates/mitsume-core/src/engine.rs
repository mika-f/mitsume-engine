//! One conversion, end to end: the lattice of the reading, pruner's scores of every edge (`mitsume-v1`), and the CRF's
//! top K distinct outputs as the candidates, best first. Pruner runs in a `Backend` (ggml / MLX); everything else is
//! implemented here.
//!
//! The engine builds the unified dictionary lattice, runs pruner (via `Backend`), prunes the DAG, and searches the
//! CRF's top K candidates.
//!
//! A `Conversion` keeps one reading's lattice and scores, so that a candidate can then be edited segment by segment:
//! the segments are the edges of its path (the model's own units), and a segment's candidates, or a conversion that
//! must break at a new segment boundary, come from the same CRF searched over part of the reading. Pruner does not
//! run again.
//!
//! Given the keys behind the reading (`open_keys`), the lattice also gets the edges of `english`: English words and
//! the keys as typed, scored by rule and ranked with the rest by their CRF scores.
//!
//! A self-conditioned pruner (an intermediate head whose CRF marginals feed its upper layers) runs in two backend
//! calls with exact marginals computed here between them (`self_cond`). `EngineConfig` can toggle this behavior.
//!
//! User-registered words (`user_lexicon`) need no retraining: they are laid over the dictionary lattice as
//! dictionary-shaped edges (`Engine::user_lattice`), scored by pruner like any edge plus a fixed bonus
//! (`EngineConfig::user`), always kept reachable among the candidates (`Candidate::user`), and a span can be fixed
//! to them (`fix_user_span`) with the rest converted again over the same scores.
//!
//! Confirmed commit history (`history`) needs no retraining either: what the user commits (`commit`, with
//! `Conversion::committed`) is learned, and a later conversion adds each learned spelling's bonus to the pruner
//! scores of the edges that spell it (`EngineConfig::history`), next to the user's words' bonus. It never changes the
//! lattice or pruner's inputs, so with nothing learned a conversion is identical. The user's width for Latin letters,
//! digits and symbols (`EngineConfig::char_width`) is applied with it.
//!
//! Input history (`input_history`) provides learned per-edge pruner inputs (`Backend::reads_history`). What the user
//! commits is recorded (`record_input`, one commit per sentence), and each conversion supplies the pruner with feature
//! buckets of recalled items (`Inputs::history`). A pruner that does not read them receives none.

use std::collections::BTreeSet;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::brackets;
use crate::signs::{self, Keywords};
use crate::english_numbers;
use crate::english::{self, EnglishLexicon, Kind, Node};
use crate::error::{Error, Result};
use crate::features::{make_inputs, Inputs, Vocab};
use crate::history::{self, CharWidth, Committed, History, HistoryScoring};
use crate::input_history::{self, InputHistory};
use crate::kbest::{best_through_in, dot, kbest_span, path_score, search, span_values, top_outputs_with_paths, Potentials, Span};
use crate::lexicon::{kata_to_hira, Edge, Lexicon, KIND_DICT, KIND_PASS, KIND_SUDACHI, NO_RANK};
use crate::prune::{self, PruneConfig, PrunedDag};
use crate::style::{self, Style};
use crate::romaji::{hira_to_kata, reading_of, Chunk, RomajiTable};
use crate::self_cond;
use crate::single_kanji;
use crate::user_lexicon::{self, Form, Scoring, UserLexicon};

/// Symbols typed as keys that are written full-width only (`EngineConfig::full_width_symbols`): (key, its kana).
const FULL_WIDTH_KEYS: [(char, char); 4] = [('(', '（'), (')', '）'), ('!', '！'), ('?', '？')];

/// Scoring rules for non-dictionary English/raw-key edges (unseen by the neural Pruner): English words receive a
/// constant score; clean-kana words and typed spans receive the Pruner's best score over the underlying reading plus
/// a constant; bridge kana and leftover romaji characters receive fixed penalties.
mod rules {
    pub const ENGLISH: f32 = 2.0;
    pub const ENGLISH_CLEAN: f32 = 1.0;
    pub const TYPED: f32 = 1.0;
    pub const BRIDGE: f32 = -2.0;
    pub const BRIDGE_WORD: f32 = -3.0;
    pub const LEFTOVER: f32 = -2.0;
    /// Best paths through English and typed edges added to the top K, at most `PER_SPAN` per key span.
    pub const THROUGH: usize = 4;
    pub const PER_SPAN: usize = 1;
    /// At most this many of the top K may go through a clean-kana word (its casings would crowd the rest out).
    pub const CLEAN_CAP: usize = 1;
    /// Best paths through the user's words added to the top K so registered words remain reachable, at most
    /// `USER_PER_SPAN` per span.
    pub const USER_THROUGH: usize = 4;
    pub const USER_PER_SPAN: usize = 1;
}

/// Candidates before ranking: (text, score, path).
type Tops = Vec<(String, f32, Vec<u32>)>;

/// Preserve the old stable descending score order (ascending predecessor, then
/// rank for ties) even when partitioning a long row before the final sort.
fn retain_fused_beam(row: &mut Vec<(f32, i32, i32)>, beam: usize) {
    if row.len() > beam * 2 {
        let order = |x: &(f32, i32, i32), y: &(f32, i32, i32)| {
            y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2))
        };
        row.select_nth_unstable_by(beam, order);
        row.truncate(beam);
        row.sort_unstable_by(order);
    } else {
        row.sort_by(|x, y| y.0.total_cmp(&x.0));
        row.truncate(beam);
    }
}

/// Pruner, the neural network of one conversion.
pub trait Backend {
    /// Width of pruner's transition factors.
    fn rank(&self) -> usize;
    /// The CRF's start and end vectors, `rank` long each.
    fn bos(&self) -> &[f32];
    fn eos(&self) -> &[f32];
    /// Pruner over `inputs`: every edge's score `phi` [E] and transition factors `left`, `right` [E × rank]
    /// (row-major). The output slices have exactly those lengths.
    fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
        -> std::result::Result<(), String>;
    /// Self-conditioning: whether pruner has an intermediate head whose CRF marginals feed its upper layers.
    /// The engine then runs `pruner_lower`, computes intermediate CRF marginals (`self_cond`), and calls
    /// `pruner_upper`, instead of calling `pruner` once. A backend that runs the intermediate CRF internally
    /// (e.g. fused on GPU) may return `false` here and execute both passes inside `pruner`.
    fn self_conditioned(&self) -> bool {
        false
    }
    /// The intermediate CRF's start and end vectors, `rank` long each.
    fn inter_bos(&self) -> &[f32] {
        &[]
    }
    fn inter_eos(&self) -> &[f32] {
        &[]
    }
    /// The layers up to the intermediate head, and its scores of every edge (as `pruner`'s). The backend keeps what
    /// `pruner_upper` needs.
    fn pruner_lower(&mut self, _inputs: &Inputs, _phi: &mut [f32], _left: &mut [f32], _right: &mut [f32])
        -> std::result::Result<(), String> {
        Err("this backend's pruner has no intermediate head".into())
    }
    /// After `pruner_lower`: the feedback, the upper layers and the final head. `coverage` [reading positions × E],
    /// row-major, holds each edge's marginal under the intermediate CRF at every position the edge covers, else 0.
    fn pruner_upper(&mut self, _coverage: &[f32], _phi: &mut [f32], _left: &mut [f32], _right: &mut [f32])
        -> std::result::Result<(), String> {
        Err("this backend's pruner has no intermediate head".into())
    }
    /// Whether pruner reads writer style preferences (`Inputs::style`) when active (`EngineConfig::style`).
    fn reads_style(&self) -> bool {
        false
    }
    /// Whether pruner reads input history features (`Inputs::history`) when enabled (`EngineConfig::input_history`).
    fn reads_history(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    /// Partial paths kept per edge in the CRF's K-best search.
    pub beam: usize,
    /// ( ) ! ? typed as keys (and （ ） ！ ？ in a reading) are written full-width only: the lattice drops their
    /// half-width passthrough (the user's decision, 2026-10-08). The romaji table already makes them （ ） ！ ？, as
    /// Mozc does; the IME offers the half-width forms separately.
    pub full_width_symbols: bool,
    /// Run a self-conditioned pruner (`Backend::self_conditioned`) with its feedback. Off, the backend runs it in
    /// one call without the feedback (not how it was trained: for measuring what the feedback costs).
    pub self_cond: bool,
    /// The fixed bonuses on the user's words (`user_lexicon::bonus`): a constant and the history's term.
    pub user: Scoring,
    /// The weights of the confirmed history's bonuses (`History::bonuses`).
    pub history: HistoryScoring,
    /// The user's width for Latin letters, digits and symbols (`history::width_pairs`): automatic (the model's and
    /// the history's), half-width or full-width.
    pub char_width: CharWidth,
    /// The writer's settings (numerals, widths, native counts) for a pruner that reads them (`Backend::reads_style`,
    /// `style`); all unset by default. A pruner without them ignores them.
    pub style: Style,
    /// Use the input history (`input_history`) with a pruner that reads it (`Backend::reads_history`): record
    /// commits and give each conversion's edges their buckets. On by default; off, neither (what was recorded is
    /// kept).
    pub input_history: bool,
    /// The newest version of Unicode Emoji whose emoji are offered among the `signs`: the one the system's font draws.
    /// All of them by default; `signs::Version::NONE` offers no signs at all.
    pub emoji: signs::Version,
    /// Decoupled-temperature (`T_prune = 1.25`) homophone-safe DAG pruning configuration.
    pub prune: PruneConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            beam: 16, full_width_symbols: true, self_cond: true, user: Scoring::default(),
            history: HistoryScoring::default(), char_width: CharWidth::Auto, style: Style::default(),
            input_history: true, emoji: signs::Version::ALL, prune: PruneConfig::default(),
        }
    }
}

/// Under half- or full-width (`EngineConfig::char_width`), the preferred of two edges that differ only in width gets
/// the better of their scores and this much more.
pub const WIDTH_MARGIN: f32 = 1.0;

/// A number read in English that the lattice does not spell in digits is offered so this far below the segment's own
/// spelling (a share of e^-10): chosen by the user only.
const ENGLISH_NUMBER_MARGIN: f32 = 10.0;

/// Synthesized bracket/symbol alternatives sit this far below #1 (a share of e^-10), keeping #1 confident (no spurious
/// Ghost Ruby) while letting the user pick any alternative from the candidate list in curated order.
const SYMBOL_ALT_MARGIN: f32 = 10.0;

/// What the lattice lacks for a span (its `signs` and `single_kanji`) is offered this far below the lowest of the
/// span's other candidates: chosen by the user only, and even hundreds of them take no share worth showing.
const EXTRA_MARGIN: f32 = 10.0;

/// How many of a span's `signs` go before the words that are not at the front of its candidates; the others go after
/// them. Few spans have more (どうぶつ, やじるし), and the words are not to be out of reach behind hundreds.
const SIGNS_BEFORE_WORDS: usize = 20;

/// A keyword of `signs` that only several words of the lattice side by side spell is the span's if its score is at most
/// this far below that of the best spelling (すい星, 赤いハート). Past it, it is mostly no reading of the keyword at all:
/// kanji each read in some other word's way (しょうめい: 生命, かみ: 果実). A reading of more kana than this has as many
/// instead: the longer it is the more words there are to lose by, and the fewer keywords it can be by accident.
const COMPOSED_KEYWORD_MARGIN: f32 = 8.0;

/// Where the last conversion's time went (`Engine::last_timing`), for profiling: the engine's own parts and the time
/// inside the backend's calls.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timing {
    /// The lattice of the reading (`Lexicon::lattice`).
    pub lattice: Duration,
    /// Pruner's input arrays, with each edge's table row.
    pub inputs: Duration,
    /// Inside the backend's calls (`pruner`, or `pruner_lower` and `pruner_upper`).
    pub pruner_lower: Duration,
    pub pruner_upper: Duration,
    /// E8: the intermediate CRF's marginals and their coverage of the reading, between the two calls.
    pub marginals: Duration,
    /// The candidates: the CRF's top K (and the English edges, for keys).
    pub search: Duration,
    /// The whole conversion.
    pub total: Duration,
}

/// The longest reading `convert` accepts, in characters.
pub const MAX_READING_CHARS: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub text: String,
    /// The score of the candidate's best path in the CRF (over its span, for a segment's candidate; below all of these
    /// for a sign or a single kanji the lattice lacks). Whole-sentence candidates are best first by it; a segment's
    /// have the order `Engine::span_candidates` gives.
    pub score: f32,
    /// The edges of that path, as indices into the conversion's lattice. Always empty for a sign or a single kanji
    /// the lattice lacks (`signs`, `single_kanji`): choosing it gives the segment an edge, not the candidate.
    pub path: Vec<u32>,
    /// Whether that path writes an English word, or keys as typed.
    pub english: bool,
    /// Whether that path writes one of the user's words (`user_lexicon`).
    pub user: bool,
    /// True when this candidate covers only a prefix `[start, mid)` of the offered segment/span (Apple IME-style
    /// progressive prefix splitting); choosing it splits the span into `[prefix] + [remainder]`.
    pub partial: bool,
    /// Whether it is one of the `signs` offered for what the span can be spelled as (🍣, →; not one that a word of the
    /// dictionary or a registered one spells).
    pub sign: bool,
}

/// What the lattice lacks and a span's candidates also have: one of its `signs` or of its reading's `single_kanji`.
struct Extra {
    text: String,
    sign: bool,
    /// Whether the user typed it with that reading before (the input history).
    typed: bool,
}

/// One offered candidate for a segment/span.
#[derive(Clone)]
enum OfferedItem {
    /// Its chosen `prefix` edges, plus `tail` edges covering the remainder `[prefix.end, span.end)` when this is a
    /// partial prefix candidate (empty for full-span candidates).
    Edges { prefix: Vec<u32>, tail: Vec<u32> },
    /// A sign or a single kanji the lattice lacks, for the whole span.
    Extra(String),
}

/// The last segment range whose candidates were offered, tracked across preview selections so the caller can move
/// freely between full-span and partial prefix candidates in the same list.
struct OfferedSpan {
    first: usize,
    last: usize,
    single_unit: bool,
    items: Vec<OfferedItem>,
    /// The best of the span's other candidates, which an extra one chosen for the span is shaped like.
    extra_shape: Vec<u32>,
}

/// Part of the reading converted as one unit: lattice positions [start, end), spelled by `edges`. The positions are
/// those of the reading, except in a conversion of keys with English words (`Engine::open_keys`), where the lattice
/// also has nodes inside romaji chunks; `Conversion::reading_span` maps them back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub edges: Vec<u32>,
}

/// One reading's conversion, kept so that its segments can be edited.
pub struct Conversion {
    /// The reading converted (hiragana).
    reading: String,
    length: usize,
    rank: usize,
    /// How many outputs a conversion again takes (K).
    k: usize,
    starts: Vec<u16>,
    ends: Vec<u16>,
    surfaces: Vec<String>,
    phi: Vec<f32>,
    left: Vec<f32>,
    right: Vec<f32>,
    /// English words and keys as typed (empty without them); two of them never follow each other directly (the v1
    /// rules).
    words: Vec<bool>,
    /// The user's words (`user_lexicon`): the edges laid over the dictionary and the registered spellings among the
    /// English words.
    user: Vec<bool>,
    /// True for pure passthrough fallback edges (`kinds == KIND_PASS` and not a user word); skipped as partial prefix
    /// candidates so fallback single-kana edges do not clutter prefix suggestions.
    pass_only: Vec<bool>,
    /// Dictionary ranks per edge (`NO_RANK` when absent) for Apple IME-style frequency/non-name-first ordering
    /// within the same reading length.
    mozc_rank: Vec<u16>,
    sudachi_rank: Vec<u16>,
    /// Each edge's bonus from the user's words (`user_lexicon::bonus`) and the confirmed history
    /// (`History::bonuses`), until `finish` adds it to the edge's score.
    bonus: Vec<f32>,
    /// Preserved user/history bonus after `finish` (for mitsume-v1 additive fusion so user words keep full weight).
    saved_bonus: Vec<f32>,
    /// Edges affected by an active writing-style setting (so mitsume-v1 respects explicit user style choices).
    style_sensitive: Vec<bool>,
    /// Under half- or full-width, the (preferred, other) edges that differ only in width, until `finish`.
    width: Vec<(u32, u32)>,
    /// The edges of the usual lattice come first; English words, keys as typed and their bridges after them.
    usual: usize,
    /// The edges of the signs and single kanji chosen so far (`OfferedItem::Extra`), in ascending order. No search goes
    /// through them, so that what is offered and converted again does not depend on what was chosen before.
    extra_edges: Vec<u32>,
    /// The reading positions around each lattice position: the same twice, or for a position inside a romaji chunk,
    /// the chunk's start and end (empty when the lattice positions are the reading's).
    reading_positions: Vec<(usize, usize)>,
    candidates: Vec<Candidate>,
    /// The decoupled-temperature (`T_prune = 1.25`) homophone-safe pruned DAG over this conversion's lattice.
    pruned_dag: Option<PrunedDag>,
    /// Exact post-LM Forward-Backward edge marginals over `pruned_dag.edges` computed by `fuse_dag_lm`.
    fused_marginals: Option<Vec<f32>>,
    segments: Vec<Segment>,
    /// The segment range whose candidates were offered last, and their prefix/tail paths.
    offered: Option<OfferedSpan>,
    /// Unmatched opening brackets from the left context before this conversion (reset on newline).
    context_brackets: brackets::BracketStack,
}

impl Conversion {
    /// The reading converted, in hiragana (the kana of the keys, for a conversion of keys).
    pub fn reading(&self) -> &str {
        &self.reading
    }

    /// The whole-reading candidates, best first.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// Replaces the whole-reading candidates (`lm_plan::run_three_tier` adds some to those of `fuse_dag_lm`).
    pub(crate) fn set_candidates(&mut self, candidates: Vec<Candidate>) {
        self.candidates = candidates;
    }

    /// The connected pruned DAG (`T_prune = 1.25`, homophone-safe), if computed.
    pub fn pruned_dag(&self) -> Option<&PrunedDag> {
        self.pruned_dag.as_ref()
    }

    /// Exact post-LM Forward-Backward edge marginals over `pruned_dag.edges` (available after `fuse_dag_lm`).
    pub fn fused_marginals(&self) -> Option<&[f32]> {
        self.fused_marginals.as_deref()
    }

    /// The reading span `(start, end)` and surface string of lattice edge `edge`.
    pub fn edge_info(&self, edge: u32) -> (usize, usize, &str) {
        let e = edge as usize;
        let (start, end) = self.reading_span(self.starts[e] as usize, self.ends[e] as usize);
        (start, end, &self.surfaces[e])
    }

    /// The raw lattice positions `(start, end)` (in `0..=lattice_len()`) and surface string of lattice edge `edge`.
    pub fn lattice_edge_info(&self, edge: u32) -> (usize, usize, &str) {
        let e = edge as usize;
        (self.starts[e] as usize, self.ends[e] as usize, &self.surfaces[e])
    }

    /// Number of edges in the conversion's full lattice.
    pub(crate) fn lattice_edge_count(&self) -> usize {
        self.surfaces.len()
    }

    /// The pruner's unary score of a full-lattice edge.
    pub(crate) fn lattice_edge_score(&self, edge: u32) -> f32 {
        self.phi.get(edge as usize).copied().unwrap_or(0.0)
    }

    /// Number of positions in this conversion's lattice (`0..=lattice_len()`).
    pub fn lattice_len(&self) -> usize {
        self.length
    }

    /// Which edges of the lattice are the user's words (one flag per edge).
    pub fn user_edges(&self) -> &[bool] {
        &self.user
    }

    /// The segments of the candidate being edited (empty until `split`).
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The spelling of `edges`.
    pub fn text(&self, edges: &[u32]) -> String {
        edges.iter().map(|&e| self.surfaces[e as usize].as_str()).collect()
    }

    /// Starts editing candidate `candidate`: its segments are the edges of its path.
    pub fn split(&mut self, candidate: usize) -> Result<&[Segment]> {
        let path = &self.candidates.get(candidate).ok_or_else(|| invalid("no such candidate"))?.path;
        self.segments = units(path, &self.starts, &self.ends);
        self.offered = None;
        Ok(&self.segments)
    }

    /// The segments of whole candidate `candidate` (the edges of its path), without starting to edit it.
    pub fn candidate_segments(&self, candidate: usize) -> Result<Vec<Segment>> {
        let path = &self.candidates.get(candidate).ok_or_else(|| invalid("no such candidate"))?.path;
        Ok(units(path, &self.starts, &self.ends))
    }

    /// The bunsetsu segments of an arbitrary edge `path` over this conversion's lattice.
    pub fn path_segments(&self, path: &[u32]) -> Vec<Segment> {
        units(path, &self.starts, &self.ends)
    }

    /// What committing this conversion teaches the confirmed history (`Engine::commit`): the segments being edited
    /// (after `split`; candidate 0's path before it), or with `candidate`, that whole candidate's path, as reading
    /// spans and spellings, each marked `chosen` unless the first candidate spells its span the same way (breaking
    /// at both of its ends). Segments with English words, keys as typed or their bridges are left out, and those with
    /// what the candidates add to the lattice (numbers read in English, symbols, signs, single kanji).
    pub fn committed(&self, candidate: Option<usize>) -> Result<Vec<Committed>> {
        let first = &self.candidates.first().ok_or_else(|| invalid("no candidates"))?.path;
        let segments = match candidate {
            Some(c) => units(&self.candidates.get(c).ok_or_else(|| invalid("no such candidate"))?.path, &self.starts, &self.ends),
            None if self.segments.is_empty() => units(first, &self.starts, &self.ends),
            None => self.segments.clone(),
        };
        let mut out = Vec::with_capacity(segments.len());
        for segment in &segments {
            if segment.edges.iter().any(|&e| e as usize >= self.usual) {
                continue;
            }
            let surface = self.text(&segment.edges);
            let chosen = !self.spells(first, segment.start, segment.end, &surface);
            let (start, end) = self.reading_span(segment.start, segment.end);
            out.push(Committed { start, end, surface, chosen });
        }
        Ok(out)
    }

    /// Whether the first candidate breaks at lattice positions `start` and `end` and spells what lies between as
    /// `text` (a segment committed so was kept as offered, not chosen).
    pub fn first_spells(&self, start: usize, end: usize, text: &str) -> bool {
        self.candidates.first().is_some_and(|c| self.spells(&c.path, start, end, text))
    }

    /// Whether `path` breaks at lattice positions `start` and `end` and spells what lies between as `text`.
    fn spells(&self, path: &[u32], start: usize, end: usize, text: &str) -> bool {
        let (starts, ends) = (&self.starts, &self.ends);
        let inside: Vec<u32> =
            path.iter().copied().filter(|&e| starts[e as usize] as usize >= start && ends[e as usize] as usize <= end).collect();
        inside.first().map(|&e| starts[e as usize] as usize) == Some(start)
            && inside.last().map(|&e| ends[e as usize] as usize) == Some(end)
            && inside.windows(2).all(|w| ends[w[0] as usize] == starts[w[1] as usize])
            && self.text(&inside) == text
    }

    /// Spells segments `first..=last` as whole candidate `candidate` spells their span, with the segments around them
    /// as they are: they become the edges of its path there. Its path must break where the span starts and ends.
    pub fn take(&mut self, first: usize, last: usize, candidate: usize) -> Result<&[Segment]> {
        if first > last || last >= self.segments.len() {
            return Err(invalid("no such segments"));
        }
        let path = &self.candidates.get(candidate).ok_or_else(|| invalid("no such candidate"))?.path;
        let (start, end) = (self.segments[first].start, self.segments[last].end);
        let (starts, ends) = (&self.starts, &self.ends);
        let inside: Vec<u32> =
            path.iter().copied().filter(|&e| starts[e as usize] as usize >= start && ends[e as usize] as usize <= end).collect();
        let covers = inside.first().map(|&e| starts[e as usize] as usize) == Some(start)
            && inside.last().map(|&e| ends[e as usize] as usize) == Some(end)
            && inside.windows(2).all(|w| ends[w[0] as usize] == starts[w[1] as usize]);
        if !covers {
            return Err(invalid("the candidate does not break where the segments start and end"));
        }
        let spelled = units(&inside, starts, ends);
        self.segments.splice(first..=last, spelled);
        self.offered = None;
        Ok(&self.segments)
    }

    /// Spells segment `segment` as its candidate `candidate`, from the candidates last offered for it.
    pub fn choose(&mut self, segment: usize, candidate: usize) -> Result<&[Segment]> {
        self.choose_span(segment, segment, candidate)
    }

    /// Spells segments `first..=last` as candidate `candidate`, from the candidates last offered for that span.
    /// Choosing a partial prefix candidate splits the span into `[prefix] + [best remainder]`; choosing a full-span
    /// candidate restores the whole span. `self.offered` tracks the updated span range so the caller can preview
    /// multiple choices in the same candidate list without re-querying.
    pub fn choose_span(&mut self, first: usize, last: usize, candidate: usize) -> Result<&[Segment]> {
        if first > last || last >= self.segments.len() {
            return Err(invalid("no such segments"));
        }
        let (item, single_unit, extra_shape) = match &self.offered {
            Some(o) if o.first == first && o.last == last => {
                let item = o.items.get(candidate)
                    .ok_or_else(|| invalid("choose among the candidates last offered for that segment"))?;
                (item.clone(), o.single_unit, o.extra_shape.clone())
            }
            _ => return Err(invalid("choose among the candidates last offered for that segment")),
        };
        let (prefix, tail) = match item {
            OfferedItem::Edges { prefix, tail } => (prefix, tail),
            OfferedItem::Extra(text) => {
                let (start, end) = (self.segments[first].start, self.segments[last].end);
                (vec![self.extra_edge(start, end, &text, &extra_shape)], Vec::new())
            }
        };
        let replacement: Vec<Segment> = if !tail.is_empty() {
            let p_start = self.starts[prefix[0] as usize] as usize;
            let p_end = self.ends[*prefix.last().unwrap() as usize] as usize;
            let mut segs = Vec::with_capacity(1 + tail.len());
            segs.push(Segment { start: p_start, end: p_end, edges: prefix });
            segs.extend(units(&tail, &self.starts, &self.ends));
            segs
        } else if single_unit {
            let s_start = self.segments[first].start;
            let s_end = self.segments[last].end;
            vec![Segment { start: s_start, end: s_end, edges: prefix }]
        } else {
            units(&prefix, &self.starts, &self.ends)
        };
        let old_single_open = if first == last {
            let text = self.text(&self.segments[first].edges);
            let mut chars = text.chars();
            chars.next().filter(|&c| chars.next().is_none() && brackets::open_to_close(c).is_some())
        } else {
            None
        };
        let new_last = first + replacement.len() - 1;
        self.segments.splice(first..=last, replacement);
        if let Some(o) = &mut self.offered {
            o.last = new_last;
        }
        if let Some(old_open) = old_single_open {
            if first == new_last {
                let text = self.text(&self.segments[first].edges);
                let mut chars = text.chars();
                if let Some(new_open) = chars.next().filter(|&c| chars.next().is_none() && brackets::open_to_close(c).is_some()) {
                    self.sync_matching_closing_bracket(first, old_open, new_open);
                }
            }
        }
        Ok(&self.segments)
    }

    /// Ensures a single-span symbol/bracket edge `(start, end, surface)` exists in the conversion's lattice, reusing an
    /// existing edge if present or synthesizing one after `self.usual` (so `committed()` does not feed it to `History`).
    fn ensure_symbol_edge(&mut self, start: usize, end: usize, template_edge: u32, surface: &str, phi_score: f32) -> u32 {
        if let Some(edge) = (0..self.surfaces.len()).find(|&e| {
            self.starts[e] as usize == start && self.ends[e] as usize == end && self.surfaces[e] == surface
        }) {
            return edge as u32;
        }
        let left = self.left_row(template_edge);
        let right = self.right_row(template_edge);
        self.push_edge(start, end, surface.to_string(), phi_score, &left, &right)
    }

    /// Adds an edge the lattice lacks, after its own (`usual`).
    fn push_edge(&mut self, start: usize, end: usize, surface: String, phi: f32, left: &[f32], right: &[f32]) -> u32 {
        self.starts.push(start as u16);
        self.ends.push(end as u16);
        self.surfaces.push(surface);
        self.phi.push(phi);
        self.left.extend_from_slice(left);
        self.right.extend_from_slice(right);
        self.user.push(false);
        self.pass_only.push(false);
        self.mozc_rank.push(NO_RANK);
        self.sudachi_rank.push(NO_RANK);
        if !self.bonus.is_empty() {
            self.bonus.push(0.0);
        }
        if !self.saved_bonus.is_empty() {
            self.saved_bonus.push(0.0);
        }
        if !self.style_sensitive.is_empty() {
            self.style_sensitive.push(false);
        }
        if !self.words.is_empty() {
            self.words.push(false);
        }
        (self.surfaces.len() - 1) as u32
    }

    /// The reading of lattice positions [start, end) (None where one is inside a romaji chunk: no reading is theirs).
    fn whole_reading(&self, start: usize, end: usize) -> Option<String> {
        let (start, end) = self.whole_reading_span(start, end)?;
        Some(self.reading.chars().skip(start).take(end - start).collect())
    }

    /// The keywords of `signs` that `span` can be spelled as, the best first: each with the score of its best path (as
    /// `path_score`, with `phi` for the edges' scores) and whether a word of the lattice spells it by itself.
    fn keywords(&self, span: &Span, phi: &[f32]) -> Vec<(Keywords, f32, bool)> {
        let (start, end) = (span.range.start, span.range.end);
        let mut edges: Vec<Vec<u32>> = vec![Vec::new(); end - start];
        for e in (0..self.surfaces.len()).filter(|&e| (span.allowed)(e)) {
            let (from, to) = (self.starts[e] as usize, self.ends[e] as usize);
            if start <= from && from < to && to <= end {
                edges[from - start].push(e as u32);
            }
        }
        let scale = 1.0 / (self.rank as f32).sqrt();
        let row = |e: u32| e as usize * self.rank..(e as usize + 1) * self.rank;
        let is_word = |e: u32| span.words.is_some_and(|words| words[e as usize]);
        // For each position, what the paths from the start to it have spelled, as the beginning of which keywords, and
        // their last edge: the best score so far.
        let mut reached: Vec<FxHashMap<(Keywords, u32), f32>> = vec![FxHashMap::default(); end - start + 1];
        for at in 0..end - start {
            let mut before: FxHashMap<Keywords, Vec<(Option<u32>, f32)>> = FxHashMap::default();
            if at == 0 {
                before.insert(Keywords::all(), vec![(None, 0.0)]);
            }
            for ((keywords, edge), score) in std::mem::take(&mut reached[at]) {
                before.entry(keywords).or_default().push((Some(edge), score));
            }
            if before.is_empty() {
                continue;
            }
            for &e in &edges[at] {
                let text = signs::normalized(&self.surfaces[e as usize]);
                for (keywords, paths) in &before {
                    let Some(keywords) = keywords.then(&text) else { continue };
                    let into = paths.iter().filter(|&&(previous, _)| !previous.is_some_and(|p| is_word(p) && is_word(e)))
                        .map(|&(previous, score)| {
                            let left = previous.map_or(span.first, |p| &self.left[row(p)]);
                            score + dot(&self.right[row(e)], left) * scale
                        }).fold(f32::NEG_INFINITY, f32::max);
                    if into == f32::NEG_INFINITY {
                        continue;
                    }
                    let best = reached[self.ends[e as usize] as usize - start].entry((keywords, e)).or_insert(f32::NEG_INFINITY);
                    *best = best.max(into + phi[e as usize]);
                }
            }
        }
        let mut whole: FxHashMap<Keywords, (f32, bool)> = FxHashMap::default();
        for (&(keywords, e), score) in reached[end - start].iter().filter(|((keywords, _), _)| keywords.is_whole()) {
            let (best, alone) = whole.entry(keywords).or_insert((f32::NEG_INFINITY, false));
            *best = best.max(score + dot(&self.left[row(e)], span.last) * scale);
            *alone |= self.starts[e as usize] as usize == start;
        }
        let mut whole: Vec<(Keywords, f32, bool)> = whole.into_iter()
            .map(|(keywords, (score, alone))| (keywords, score, alone)).collect();
        whole.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        whole
    }

    /// The `signs` of what `span` can be spelled as, the best first, up to Unicode Emoji `newest` (none where the span
    /// has no reading of its own). A keyword is as likely as its spelling is for the model, and its signs share that,
    /// the nth 1/n as much as the first: so the first sign of one comes before the nth of another that is up to n times
    /// as likely.
    fn signs(&self, span: &Span, newest: signs::Version) -> Vec<&'static str> {
        let Some(reading) = self.whole_reading(span.range.start, span.range.end) else { return Vec::new() };
        if newest == signs::Version::NONE {
            return Vec::new();
        }
        let mut keywords = self.keywords(span, &self.phi);
        // (in kana, whatever its words are, it is what was typed)
        let kana = Keywords::all().then(&signs::normalized(&reading));
        let is_sure = |&(keyword, _, is_word): &(Keywords, f32, bool)| is_word || Some(keyword) == kana;
        if !keywords.iter().all(is_sure) {
            // (but for what the user's words and the history add: that is how the user writes it, and no less can the reading
            // be the others)
            let phi: Vec<f32> = self.phi.iter().enumerate()
                .map(|(e, phi)| phi - self.saved_bonus.get(e).copied().unwrap_or(0.0)).collect();
            let lattice = Potentials { phi: &phi, ..self.potentials() };
            let best = search(&lattice, span, 1).paths(&lattice, span, 1).first().map_or(f32::NEG_INFINITY, |&(score, _)| score);
            let margin = COMPOSED_KEYWORD_MARGIN.max(reading.chars().count() as f32);
            let likely: FxHashSet<Keywords> = self.keywords(span, &phi).into_iter().filter(|&(_, score, _)| score >= best - margin)
                .map(|(keyword, _, _)| keyword).collect();
            keywords.retain(|keyword| is_sure(keyword) || likely.contains(&keyword.0));
        }
        let mut shares: Vec<(&str, f32)> = Vec::new();
        for &(row, score, _) in &keywords {
            let signs: Vec<&str> = row.signs(newest).collect();
            let all: f32 = (1..=signs.len()).map(|n| 1.0 / n as f32).sum();
            for (n, &sign) in (1..).zip(&signs) {
                let share = (score - keywords[0].1).exp() / (n as f32 * all);
                match shares.iter_mut().find(|(other, _)| *other == sign) {
                    Some((_, sum)) => *sum += share,
                    None => shares.push((sign, share)),
                }
            }
        }
        shares.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable
        shares.into_iter().map(|(sign, _)| sign).collect()
    }

    /// Segments `first..=last` as one, and what it is spelled as if that is a sign or single kanji the lattice lacks.
    fn as_one(&self, first: usize, last: usize) -> (Segment, Option<String>) {
        let edges: Vec<u32> = self.segments[first..=last].iter().flat_map(|segment| segment.edges.iter().copied()).collect();
        let extra = match edges[..] {
            [edge] if self.is_extra_edge(edge as usize) => Some(self.surfaces[edge as usize].clone()),
            _ => None,
        };
        (Segment { start: self.segments[first].start, end: self.segments[last].end, edges }, extra)
    }

    fn whole_reading_span(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        let whole = |p: usize| self.reading_positions.get(p).is_none_or(|&(before, after)| before == after);
        if !whole(start) || !whole(end) {
            return None;
        }
        Some(self.reading_span(start, end))
    }

    /// Bracket stack immediately before segment `index`, combining `context_brackets` with preceding segments' text.
    fn brackets_before_segment(&self, index: usize) -> brackets::BracketStack {
        let mut stack = self.context_brackets.clone();
        for seg in self.segments.iter().take(index) {
            for &e in &seg.edges {
                stack.push_str(&self.surfaces[e as usize]);
            }
        }
        stack
    }

    /// The closing bracket edge `e` should become immediately after `stack`, when its one-character reading
    /// infers a bracket width different from the edge's own spelling.
    fn inferred_closing_bracket(&self, e: u32, stack: &brackets::BracketStack, reading_chars: &[char]) -> Option<char> {
        let eu = e as usize;
        let (s, t) = (self.starts[eu] as usize, self.ends[eu] as usize);
        self.whole_reading_span(s, t).and_then(|(rs, re)| {
            if re != rs + 1 {
                return None;
            }
            let rc = *reading_chars.get(rs)?;
            let mut surf_chars = self.surfaces[eu].chars();
            let sc = surf_chars.next()?;
            if surf_chars.next().is_some() || sc != rc {
                return None;
            }
            stack.expected_close_for(rc).filter(|&close| close != rc)
        })
    }

    /// Whether `path` still has a closing-bracket edge `rewrite_closing_brackets` would change.
    pub(crate) fn path_needs_bracket_rewrite(&self, path: &[u32]) -> bool {
        if path.is_empty() || !self.reading.contains(['」', '）']) {
            return false;
        }
        let reading_chars: Vec<char> = self.reading.chars().collect();
        let mut stack = self.context_brackets.clone();
        for &e in path {
            if self.inferred_closing_bracket(e, &stack, &reading_chars).is_some() {
                return true;
            }
            stack.push_str(&self.surfaces[e as usize]);
        }
        false
    }

    /// Rewrites closing-bracket edges (`」` / `）`) in every whole candidate to match the innermost unmatched opening
    /// bracket from `context_brackets` and earlier edges in the candidate's own path.
    fn rewrite_closing_brackets(&mut self) {
        self.rewrite_closing_brackets_inner(None);
    }

    fn rewrite_closing_brackets_with_provenance(&mut self, provenance: &mut Vec<bool>) {
        self.rewrite_closing_brackets_inner(Some(provenance));
    }

    fn rewrite_closing_brackets_inner(&mut self, provenance: Option<&mut Vec<bool>>) {
        if self.candidates.is_empty() || !self.reading.contains(['」', '）']) {
            return;
        }
        if let Some(flags) = provenance.as_ref() {
            assert_eq!(flags.len(), self.candidates.len(), "candidate provenance must align before bracket rewriting");
        }
        let reading_chars: Vec<char> = self.reading.chars().collect();
        let mut candidates = std::mem::take(&mut self.candidates);
        let mut any_changed = false;
        for cand in &mut candidates {
            let mut stack = self.context_brackets.clone();
            let mut new_path = Vec::with_capacity(cand.path.len());
            let mut changed = false;
            for &e in &cand.path {
                let eu = e as usize;
                let (s, t) = (self.starts[eu] as usize, self.ends[eu] as usize);
                let inferred = self.inferred_closing_bracket(e, &stack, &reading_chars);
                if let Some(close) = inferred {
                    let phi = self.phi[eu] + SYMBOL_ALT_MARGIN;
                    let edge = self.ensure_symbol_edge(s, t, e, &close.to_string(), phi);
                    new_path.push(edge);
                    stack.push_char(close);
                    changed = true;
                } else {
                    new_path.push(e);
                    stack.push_str(&self.surfaces[eu]);
                }
            }
            if changed {
                cand.text = self.text(&new_path);
                cand.path = new_path;
                any_changed = true;
            }
        }
        if any_changed {
            let mut seen = FxHashSet::default();
            if let Some(flags) = provenance {
                let mut kept_candidates = Vec::with_capacity(candidates.len());
                let mut kept_flags = Vec::with_capacity(candidates.len());
                for (candidate, measured) in candidates.into_iter().zip(flags.iter().copied()) {
                    if seen.insert(candidate.text.clone()) {
                        kept_candidates.push(candidate);
                        kept_flags.push(measured);
                    }
                }
                candidates = kept_candidates;
                *flags = kept_flags;
            } else {
                candidates.retain(|c| seen.insert(c.text.clone()));
            }
        }
        self.candidates = candidates;
    }

    /// When segment `open_seg` changes from `old_open` to `new_open`, updates its matching closing-bracket segment
    /// later in `self.segments` (respecting nested brackets) to `open_to_close(new_open)`.
    fn sync_matching_closing_bracket(&mut self, open_seg: usize, old_open: char, new_open: char) {
        let (Some(old_close), Some(new_close)) = (brackets::open_to_close(old_open), brackets::open_to_close(new_open))
        else {
            return;
        };
        if old_close == new_close {
            return;
        }
        let reading_chars: Vec<char> = self.reading.chars().collect();
        let mut depth: usize = 0;
        for j in (open_seg + 1)..self.segments.len() {
            let seg_text = self.text(&self.segments[j].edges);
            let mut chars = seg_text.chars();
            let first_ch = chars.next();
            let is_single = first_ch.is_some() && chars.next().is_none();
            if is_single {
                let ch = first_ch.unwrap();
                if brackets::close_to_open(ch).is_some() {
                    if depth == 0 {
                        let (s, t) = (self.segments[j].start, self.segments[j].end);
                        let reading_is_close = self.whole_reading_span(s, t).is_some_and(|(rs, re)| {
                            re == rs + 1 && matches!(reading_chars.get(rs), Some('」' | '）'))
                        });
                        if (ch == old_close || reading_is_close) && !self.segments[j].edges.is_empty() {
                            let template = self.segments[j].edges[0];
                            let phi = self.phi[template as usize];
                            let edge = self.ensure_symbol_edge(s, t, template, &new_close.to_string(), phi);
                            self.segments[j].edges = vec![edge];
                        }
                        break;
                    }
                    depth -= 1;
                } else if brackets::open_to_close(ch).is_some() {
                    depth += 1;
                }
            } else {
                for ch in seg_text.chars() {
                    if brackets::open_to_close(ch).is_some() {
                        depth += 1;
                    } else if brackets::close_to_open(ch).is_some() {
                        if depth == 0 {
                            return;
                        }
                        depth -= 1;
                    }
                }
            }
        }
    }

    /// Synthesizes curated bracket/symbol expansion edges for a single-character symbol segment, ordered with any
    /// context-inferred closing bracket first. Returns `(ordered_edges, inferred_close)`.
    fn symbol_expansion_edges(&mut self, segment: &Segment, first_seg: usize) -> (Vec<u32>, Option<char>) {
        if segment.edges.is_empty() {
            return (Vec::new(), None);
        }
        let Some((rs, re)) = self.whole_reading_span(segment.start, segment.end) else {
            return (Vec::new(), None);
        };
        if re != rs + 1 {
            return (Vec::new(), None);
        }
        let reading: String = self.reading.chars().skip(rs).take(1).collect();
        let Some(mut list) = brackets::symbol_candidates(&reading) else {
            return (Vec::new(), None);
        };
        let reading_char = reading.chars().next().unwrap();
        let inferred = self.brackets_before_segment(first_seg).expected_close_for(reading_char);
        if let Some(close) = inferred {
            let close_str = close.to_string();
            list.retain(|s| s != &close_str);
            list.insert(0, close_str);
            if close != reading_char {
                let raw = reading_char.to_string();
                list.retain(|s| s != &raw);
                list.insert(1, raw);
            }
        }
        let template = segment.edges[0];
        let own_phi = self.phi[template as usize];
        let edges = list
            .into_iter()
            .map(|text| {
                let phi = if inferred.is_some_and(|c| text.len() == c.len_utf8() && text.starts_with(c)) {
                    own_phi + SYMBOL_ALT_MARGIN
                } else {
                    own_phi - SYMBOL_ALT_MARGIN
                };
                self.ensure_symbol_edge(segment.start, segment.end, template, &text, phi)
            })
            .collect();
        (edges, inferred)
    }

    /// The edges that spell `segment` in digits, if it reads a number in English: the lattice's, or else new ones
    /// shaped like the segment's own spelling with its score less `ENGLISH_NUMBER_MARGIN` (they teach the history
    /// nothing: they come after the usual edges).
    fn english_number_edges(&mut self, segment: &Segment) -> Vec<u32> {
        if segment.edges.is_empty() {
            return Vec::new();
        }
        let Some(reading) = self.whole_reading(segment.start, segment.end) else { return Vec::new() };
        let Some(spellings) = english_numbers::spellings(&reading) else { return Vec::new() };
        let none = vec![0.0; self.rank];
        let own = path_score(&self.phi, &self.left, &self.right, self.rank, &none, &none, &segment.edges);
        let (left, right) = (self.left_row(*segment.edges.last().unwrap()), self.right_row(segment.edges[0]));
        spellings.into_iter().map(|text| {
            let found = (0..self.surfaces.len()).find(|&e| {
                (self.starts[e] as usize, self.ends[e] as usize) == (segment.start, segment.end) && self.surfaces[e] == text
            });
            if let Some(edge) = found {
                return edge as u32;
            }
            self.push_edge(segment.start, segment.end, text, own - ENGLISH_NUMBER_MARGIN, &left, &right)
        }).collect()
    }

    /// The edge that spells lattice positions [start, end) as `text`, which the lattice lacks, shaped like `shape` (a
    /// path over them, not empty) and scored `EXTRA_MARGIN` below it: the one from when it was last chosen, if that was
    /// the same.
    fn extra_edge(&mut self, start: usize, end: usize, text: &str, shape: &[u32]) -> u32 {
        let none = vec![0.0; self.rank];
        let phi = path_score(&self.phi, &self.left, &self.right, self.rank, &none, &none, shape) - EXTRA_MARGIN;
        let (left, right) = (self.left_row(*shape.last().unwrap()), self.right_row(shape[0]));
        let same = |&edge: &u32| {
            let e = edge as usize;
            (self.starts[e] as usize, self.ends[e] as usize) == (start, end) && self.surfaces[e] == text
                && self.phi[e] == phi && self.left_row(edge) == left && self.right_row(edge) == right
        };
        if let Some(edge) = self.extra_edges.iter().copied().find(same) {
            return edge;
        }
        let edge = self.push_edge(start, end, text.to_string(), phi, &left, &right);
        self.extra_edges.push(edge);
        edge
    }

    fn is_extra_edge(&self, edge: usize) -> bool {
        self.extra_edges.binary_search(&(edge as u32)).is_ok()
    }

    fn left_row(&self, edge: u32) -> Vec<f32> {
        self.left[edge as usize * self.rank..(edge as usize + 1) * self.rank].to_vec()
    }

    fn right_row(&self, edge: u32) -> Vec<f32> {
        self.right[edge as usize * self.rank..(edge as usize + 1) * self.rank].to_vec()
    }

    /// The lattice length: the reading's, or more with nodes inside romaji chunks.
    pub fn length(&self) -> usize {
        self.length
    }

    /// The reading positions of lattice positions [start, end), widened to whole romaji chunks.
    pub fn reading_span(&self, start: usize, end: usize) -> (usize, usize) {
        match (self.reading_positions.get(start), self.reading_positions.get(end)) {
            (Some(&(start, _)), Some(&(_, end))) => (start, end),
            _ => (start, end),
        }
    }

    pub(crate) fn words(&self) -> Option<&[bool]> {
        (!self.words.is_empty()).then_some(self.words.as_slice())
    }

    fn potentials(&self) -> Potentials<'_> {
        Potentials { phi: &self.phi, lp: &self.left, rp: &self.right, rank: self.rank, starts: &self.starts, ends: &self.ends }
    }
}

/// The segments of a path: the model's own units, one per edge. (Bunsetsu, each content word with the particles and
/// auxiliaries after it, would be grouped here.)
fn units(path: &[u32], starts: &[u16], ends: &[u16]) -> Vec<Segment> {
    path.iter()
        .map(|&e| Segment { start: starts[e as usize] as usize, end: ends[e as usize] as usize, edges: vec![e] })
        .collect()
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.to_string())
}

pub struct Engine<B> {
    lexicon: Lexicon,
    vocab: Vocab,
    backend: B,
    config: EngineConfig,
    english: Option<EnglishLexicon>,
    /// Custom UTF-8 romaji table; `None` uses `RomajiTable::default_table()`.
    romaji: Option<RomajiTable>,
    /// The user's words (empty until given).
    user: UserLexicon,
    /// What the user committed (empty until given or learned).
    history: History,
    /// What the user typed, for a pruner that reads it (empty until given or recorded).
    input_history: InputHistory,
    /// Items every conversion reads in place of what `input_history` recalls (for evaluation lines that carry them).
    history_items: Option<Vec<input_history::Item>>,
    /// The time the histories' decay is measured from (seconds since the epoch), in place of the clock (for checks).
    user_now: Option<u64>,
    timing: Timing,
}

impl<B: Backend> Engine<B> {
    /// Creates a new conversion engine over `lexicon` (unified dictionary lattice with learned edge-cap priority),
    /// character `vocab`, neural `backend`, and `config`.
    pub fn new(lexicon: Lexicon, vocab: Vocab, backend: B, config: EngineConfig) -> Result<Engine<B>> {
        let rank = backend.rank();
        if rank == 0 || backend.bos().len() != rank || backend.eos().len() != rank {
            return Err(Error::InvalidArgument(format!(
                "the backend's rank is {rank}, its bos and eos are {} and {} long", backend.bos().len(), backend.eos().len())));
        }
        if config.beam == 0 || config.beam > crate::kbest::MAX_BEAM {
            return Err(Error::InvalidArgument(format!("beam must be 1 to {}", crate::kbest::MAX_BEAM)));
        }
        if backend.self_conditioned() && (backend.inter_bos().len() != rank || backend.inter_eos().len() != rank) {
            return Err(Error::InvalidArgument(format!(
                "the backend's rank is {rank}, its intermediate bos and eos are {} and {} long",
                backend.inter_bos().len(), backend.inter_eos().len())));
        }
        Ok(Engine { lexicon, vocab, backend, config, english: None, romaji: None, user: UserLexicon::new(), history: History::new(),
                    input_history: InputHistory::new(), history_items: None, user_now: None, timing: Timing::default() })
    }

    /// English words for conversions of keys (`open_keys`). Without them, keys convert as their reading.
    pub fn set_english(&mut self, english: EnglishLexicon) {
        self.english = Some(english);
    }

    pub fn english(&self) -> Option<&EnglishLexicon> {
        self.english.as_ref()
    }

    /// Replaces the engine's romaji table (used by `compose_romaji` and English-word bridge re-composition in
    /// `open_keys`).
    pub fn set_romaji_table(&mut self, table: RomajiTable) {
        self.romaji = Some(table);
    }

    /// Restores the built-in default romaji table.
    pub fn reset_romaji_table(&mut self) {
        self.romaji = None;
    }

    /// The active romaji table (custom if set, else the built-in default).
    pub fn romaji_table(&self) -> &RomajiTable {
        self.romaji.as_ref().unwrap_or_else(|| RomajiTable::default_table())
    }

    /// The user's words, in place of the ones the engine had. They are in every conversion from now on: registering
    /// a word needs no training and no reopening.
    pub fn set_user_lexicon(&mut self, user: UserLexicon) {
        self.user = user;
    }

    pub fn user_lexicon(&self) -> &UserLexicon {
        &self.user
    }

    /// The user's words, for adding, removing and recording uses.
    pub fn user_lexicon_mut(&mut self) -> &mut UserLexicon {
        &mut self.user
    }

    /// Loads (or replaces by `id`) an extra dictionary file (zero-copy mmap for `.mdict`, or on-the-fly compiled
    /// text dictionary). Returns `(entry_count, reading_count)`.
    pub fn add_extra_dict(&mut self, id: impl Into<String>, path: &std::path::Path) -> Result<(usize, usize)> {
        let extra = crate::extra_dict::ExtraDict::open(id, path)?;
        let counts = (extra.entry_count(), extra.reading_count());
        self.lexicon.add_extra(extra);
        Ok(counts)
    }

    /// Removes the extra dictionary registered under `id`. Returns whether it was loaded.
    pub fn remove_extra_dict(&mut self, id: &str) -> bool {
        self.lexicon.remove_extra(id)
    }

    /// Unloads all extra dictionaries.
    pub fn clear_extra_dicts(&mut self) {
        self.lexicon.clear_extras();
    }

    /// Number of currently loaded extra dictionaries.
    pub fn extra_dict_count(&self) -> usize {
        self.lexicon.extra_count()
    }

    /// The fixed bonuses on the user's words (`EngineConfig::user`).
    pub fn set_user_scoring(&mut self, scoring: Scoring) {
        self.config.user = scoring;
    }

    pub fn user_scoring(&self) -> Scoring {
        self.config.user
    }

    /// The confirmed history, in place of the one the engine had (`History::load`, for one).
    pub fn set_history(&mut self, history: History) {
        self.history = history;
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    /// The history, for forgetting items and setting its capacity.
    pub fn history_mut(&mut self) -> &mut History {
        &mut self.history
    }

    /// The weights of the history's bonuses (`EngineConfig::history`).
    pub fn set_history_scoring(&mut self, scoring: HistoryScoring) {
        self.config.history = scoring;
    }

    pub fn history_scoring(&self) -> HistoryScoring {
        self.config.history
    }

    /// The user's width for Latin letters, digits and symbols (`EngineConfig::char_width`).
    pub fn set_char_width(&mut self, width: CharWidth) {
        self.config.char_width = width;
    }

    pub fn char_width(&self) -> CharWidth {
        self.config.char_width
    }

    /// The newest version of Unicode Emoji whose emoji are offered (`EngineConfig::emoji`).
    pub fn set_emoji(&mut self, newest: signs::Version) {
        self.config.emoji = newest;
    }

    pub fn emoji(&self) -> signs::Version {
        self.config.emoji
    }

    /// The writer's settings (`EngineConfig::style`); a value other than 1 or 2 is unset.
    pub fn set_style(&mut self, style: Style) {
        self.config.style = style.sanitized();
    }

    pub fn style(&self) -> Style {
        self.config.style
    }

    /// Whether the pruner reads the writer's settings (`Backend::reads_style`).
    pub fn reads_style(&self) -> bool {
        self.backend.reads_style()
    }

    /// Whether the pruner reads the input history (`Backend::reads_history`).
    pub fn reads_history(&self) -> bool {
        self.backend.reads_history()
    }

    /// Whether the input history is used (`EngineConfig::input_history`).
    pub fn set_input_history_enabled(&mut self, on: bool) {
        self.config.input_history = on;
    }

    pub fn input_history_enabled(&self) -> bool {
        self.config.input_history
    }

    /// The input history, in place of the one the engine had (`InputHistory::load`, for one).
    pub fn set_input_history(&mut self, history: InputHistory) {
        self.input_history = history;
    }

    pub fn input_history(&self) -> &InputHistory {
        &self.input_history
    }

    /// The input history, for clearing it and setting its capacity.
    pub fn input_history_mut(&mut self) -> &mut InputHistory {
        &mut self.input_history
    }

    /// The user committed `segments` (each segment's reading, in hiragana or katakana, and spelling, in order): with a
    /// pruner that reads the input history and the history on, it records them as one sentence (a registered word
    /// takes its part of speech from its kind) and returns true; otherwise it records nothing.
    pub fn record_input(&mut self, segments: &[(&str, &str)]) -> bool {
        if !self.backend.reads_history() || !self.config.input_history {
            return false;
        }
        let user = &self.user;
        let written = input_history::written(segments.iter().copied(), |r, s| user.written_by(r, s).map(|e| e.kind));
        self.input_history.record(&written);
        true
    }

    /// Overrides the history items supplied to each conversion (Pass `None` to resume automatic recall from
    /// `InputHistory`). Useful for deterministic evaluation benchmarks.
    pub fn set_history_items(&mut self, items: Option<Vec<input_history::Item>>) {
        self.history_items = items;
    }

    /// The items a conversion of `reading` reads: the ones set (`set_history_items`), else what the history recalls
    /// (`InputHistory::recall`, at most `input_history::MAX_ITEMS`).
    pub fn history_items(&self, reading: &str) -> Vec<input_history::Item> {
        match &self.history_items {
            Some(items) => items.clone(),
            None => self.input_history.recall(reading, input_history::MAX_ITEMS),
        }
    }

    /// The user committed `segments` (reading spans, spellings, and whether each was chosen over the first
    /// candidate; `Conversion::committed` gives them for a conversion) of `reading` at `now` (seconds since
    /// 1970-01-01T00:00:00Z; None for the clock): the history learns them (`History::commit`), and a segment that is
    /// one of the user's registered words counts as one more use of it instead (`UserLexicon::record_use`). Nothing is
    /// learned of a sign that is no word for its reading (すし: 🍣), as with `Conversion::committed`.
    pub fn commit(&mut self, reading: &str, segments: &[Committed], now: Option<u64>) -> Result<()> {
        let now = now.unwrap_or_else(|| self.now());
        let chars: Vec<char> = reading.chars().map(kata_to_hira).collect();
        let words: Vec<Committed> = segments.iter().filter(|s| !self.is_sign_only(&chars, s)).cloned().collect();
        let user = &self.user;
        let registered = self.history.commit(reading, &words, now, |r, s| user.written_by(r, s).is_some())?;
        for (reading, surface) in registered {
            self.user.record_use(&reading, &surface, now);
        }
        Ok(())
    }

    /// Whether `segment` of `reading` (hiragana) is spelled as one of the `signs` that neither the dictionary (どる: $)
    /// nor the user has as a word for its reading. False for a span outside the reading, which `History::commit` refuses.
    fn is_sign_only(&self, reading: &[char], segment: &Committed) -> bool {
        if !signs::is_sign(&segment.surface) {
            return false;
        }
        let Some(span) = reading.get(segment.start..segment.end) else { return false };
        let span: String = span.iter().collect();
        self.user.written_by(&span, &segment.surface).is_none()
            && !self.lexicon.lattice(&hira_to_kata(&span)).1.iter()
                .any(|e| e.start == 0 && e.end as usize == segment.end - segment.start && e.surface == segment.surface)
    }

    /// The lattice `open` converts over (`user_lattice`) and each edge's bonus from the history alone: for checking.
    pub fn history_bonuses(&self, reading: &str) -> (String, Vec<Edge>, Vec<f32>) {
        let (reading, edges, _) = self.user_lattice(reading);
        let mut bonus = vec![0f32; edges.len()];
        self.history.bonuses(&reading, &edges, &self.config.history, self.now(), &mut bonus);
        (reading, edges, bonus)
    }

    /// The time (seconds since 1970-01-01T00:00:00Z) the history's decay is measured from: None for the clock (the
    /// default), a fixed time for checks against the reference.
    pub fn set_user_now(&mut self, now: Option<u64>) {
        self.user_now = now;
    }

    fn now(&self) -> u64 {
        self.user_now.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()))
    }

    pub fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Where the last `open` or `open_keys` spent its time.
    pub fn last_timing(&self) -> Timing {
        self.timing
    }

    /// Up to `k` candidates for `reading` (hiragana or katakana) after `context` (the text before it), best first.
    pub fn convert(&mut self, context: &str, reading: &str, k: usize) -> Result<Vec<Candidate>> {
        Ok(self.open(context, reading, k)?.candidates)
    }

    /// The same, kept as a `Conversion` for editing segments.
    pub fn open(&mut self, context: &str, reading: &str, k: usize) -> Result<Conversion> {
        let start = Instant::now();
        self.timing = Timing::default();
        let conversion = self.open_reading(context, reading, k);
        self.timing.total = start.elapsed();
        conversion
    }

    fn open_reading(&mut self, context: &str, reading: &str, k: usize) -> Result<Conversion> {
        let conversion = self.usual(context, reading, k, &Self::half_width(reading))?;
        self.finish(conversion, &[], &[])
    }

    /// （ ） ！ ？ in a reading are written only as they are: (reading position, the half-width key) of each.
    fn half_width(reading: &str) -> Vec<(usize, char)> {
        reading.chars().enumerate()
            .filter_map(|(p, c)| FULL_WIDTH_KEYS.iter().find(|(_, full)| *full == c).map(|&(key, _)| (p, key)))
            .collect()
    }

    /// The lattice `open` converts over: the dictionary's (`Lexicon::lattice`), without the half-width symbols
    /// `full_width_symbols` drops, with the user's words laid over it (`overlay`). Returns the reading (hiragana),
    /// the edges, and which of them are the user's. For checking against the reference; `open` builds the same.
    pub fn user_lattice(&self, reading: &str) -> (String, Vec<Edge>, Vec<bool>) {
        let (reading, mut edges) = self.dictionary_lattice(reading, &Self::half_width(reading));
        let (user, _) = self.overlay(&reading, &mut edges);
        (reading, edges, user)
    }

    /// The dictionary lattice of `reading` (as katakana, matching pruner training), without the one-character
    /// edges of the half-width symbols in `half` (under `full_width_symbols`). A writer who explicitly selects
    /// half-width symbols (`EngineConfig::style`) keeps both widths so the style preference can take effect.
    fn dictionary_lattice(&self, reading: &str, half: &[(usize, char)]) -> (String, Vec<Edge>) {
        let (reading, mut edges) = self.lexicon.lattice(&hira_to_kata(reading));
        let half_set = self.backend.reads_style() && self.config.style.sanitized().symbol_width == style::HALF;
        if self.config.full_width_symbols && !half_set && !half.is_empty() {
            edges.retain(|e| {
                let mut surface = e.surface.chars();
                let single = surface.next().filter(|_| surface.next().is_none() && e.end == e.start + 1);
                !single.is_some_and(|c| half.contains(&(e.start as usize, c)))
            });
        }
        (reading, edges)
    }

    /// Overlays the user's registered words onto `edges`, the lattice of `reading` (hiragana): for each entry, at
    /// every matching position, adds a dictionary-shaped edge of rank 0 with its kind's median Mozc cost and no
    /// Sudachi cost, or promotes an existing dictionary edge with the same surface and span to rank 0. Returns which
    /// edges belong to the user lexicon and each edge's score bonus (`user_lexicon::bonus`).
    ///
    /// An adjective is laid over in all its forms (`user_lexicon::inflections`). They are short and turn up inside
    /// other words, so one is the user's edge, with the bonus, only where it is surely the adjective
    /// (`surely_adjective`). Elsewhere it is an edge like the dictionary's.
    fn overlay(&self, reading: &str, edges: &mut Vec<Edge>) -> (Vec<bool>, Vec<f32>) {
        let mut user = vec![false; edges.len()];
        let mut bonus = vec![0f32; edges.len()];
        let hist_oov = self.history.oov_matches(reading);
        if self.user.is_empty() && hist_oov.is_empty() {
            return (user, bonus);
        }
        // Index existing edges by (start, end) once so duplicate detection is O(1) amortized instead of O(M * E).
        let mut by_span: FxHashMap<(u16, u16), Vec<usize>> = FxHashMap::default();
        by_span.reserve(edges.len() / 4);
        for (idx, edge) in edges.iter().enumerate() {
            by_span.entry((edge.start, edge.end)).or_default().push(idx);
        }
        if !self.user.is_empty() {
            let mut offsets: Vec<usize> = Vec::with_capacity(reading.len() / 2 + 1);
            let mut chars: Vec<char> = Vec::with_capacity(reading.len() / 2 + 1);
            for (i, c) in reading.char_indices() {
                offsets.push(i);
                chars.push(c);
            }
            offsets.push(reading.len());
            let n = chars.len();
            let longest = self.user.max_reading_chars().min(n);
            // (entry, start, length, the adjective's form if not the entry as registered): the lexicon's order, then the
            // position.
            // Prune candidate lengths using each starting character's length bitmask so non-matching spans skip hashing.
            let mut matches: Vec<(u32, usize, usize, Option<&Form>)> = Vec::new();
            for s in 0..n {
                let max_len = longest.min(n - s);
                let mut mask = self.user.length_mask_for(chars[s]);
                if max_len < 64 {
                    mask &= (1u64 << max_len) - 1;
                }
                while mask != 0 {
                    let len = mask.trailing_zeros() as usize + 1;
                    mask &= mask - 1;
                    let span = &reading[offsets[s]..offsets[s + len]];
                    matches.extend(self.user.with_reading(span).iter().map(|&i| (i, s, len, None)));
                    matches.extend(self.user.forms_with_reading(span).iter().map(|(i, form)| (*i, s, len, Some(form))));
                }
            }
            if !matches.is_empty() {
                matches.sort_unstable_by_key(|&(i, s, len, _)| (i, s, len));
                // Decided over the dictionary's edges alone, before the user's join them: the lexicon's order does not matter.
                let users: Vec<bool> = matches.iter().map(|&(i, s, len, form)| {
                    let entry = &self.user.entries()[i as usize];
                    entry.kind != user_lexicon::Kind::Adjective
                        || surely_adjective(edges, &by_span, &chars, &reading[offsets[s + len]..], s, s + len, entry, form)
                }).collect();
                let now = self.now();
                for ((i, s, len, form), users) in matches.into_iter().zip(users) {
                    let entry = &self.user.entries()[i as usize];
                    let surface = form.map_or(entry.surface.as_str(), |f| f.surface.as_str());
                    let (start, end) = (s as u16, (s + len) as u16);
                    let b = user_lexicon::bonus(entry, &self.config.user, now);
                    let existing = by_span
                        .get(&(start, end))
                        .and_then(|indices| indices.iter().copied().find(|&e| edges[e].surface == surface));
                    match existing {
                        Some(_) if !users => {}
                        Some(e) => {
                            let edge = &mut edges[e];
                            if edge.kinds & KIND_DICT != 0 {
                                edge.mozc_rank = 0;
                            } else if edge.kinds & KIND_SUDACHI != 0 {
                                edge.sudachi_rank = 0;
                            }
                            // Two entries can write one edge (a noun, and an adjective's form): the larger bonus.
                            bonus[e] = if user[e] { bonus[e].max(b) } else { b };
                            user[e] = true;
                        }
                        None => {
                            let new_idx = edges.len();
                            edges.push(Edge {
                                start, end, surface: surface.to_string(), kinds: KIND_DICT, mozc_rank: 0,
                                mozc_cost: entry.kind.mozc_cost(), sudachi_rank: NO_RANK, sudachi_cost: -1,
                            });
                            user.push(users);
                            bonus.push(if users { b } else { 0.0 });
                            by_span.entry((start, end)).or_default().push(new_idx);
                        }
                    }
                }
            }
        }
        // Auto-overlay OOV personal/fandom words from confirmed commit history (`chosen > 0 || count >= 2`)
        // when the exact (start, end, surface) edge does not yet exist in the dictionary lattice.
        for (start, end, surface) in hist_oov {
            let exists = by_span
                .get(&(start, end))
                .is_some_and(|indices| indices.iter().any(|&e| edges[e].surface == surface));
            if !exists {
                let new_idx = edges.len();
                edges.push(Edge {
                    start, end, surface: surface.to_string(), kinds: KIND_DICT, mozc_rank: 10,
                    mozc_cost: user_lexicon::Kind::Product.mozc_cost(), sudachi_rank: NO_RANK, sudachi_cost: -1,
                });
                user.push(false);
                bonus.push(0.0);
                by_span.entry((start, end)).or_default().push(new_idx);
            }
        }
        (user, bonus)
    }

    /// The conversion of a reading typed as `keys`: `chunks` say which keys made which kana (the IME's composition,
    /// covering the keys in order). With English words loaded, the lattice also gets their edges (`english`), and
    /// the candidates the best paths through them; without, this converts the reading alone.
    pub fn open_keys(&mut self, context: &str, keys: &str, chunks: &[Chunk], k: usize) -> Result<Conversion> {
        let start = Instant::now();
        self.timing = Timing::default();
        let conversion = self.open_typed(context, keys, chunks, k);
        self.timing.total = start.elapsed();
        conversion
    }

    fn open_typed(&mut self, context: &str, keys: &str, chunks: &[Chunk], k: usize) -> Result<Conversion> {
        let keys: Vec<char> = keys.chars().collect();
        let mut end = 0;
        for chunk in chunks {
            if chunk.start != end || chunk.end <= chunk.start || chunk.kana.is_empty() {
                return Err(invalid("the chunks must cover the keys in order, each with its kana"));
            }
            end = chunk.end;
        }
        if end != keys.len() {
            return Err(invalid("the chunks must cover the keys in order, each with its kana"));
        }
        let reading = reading_of(chunks);
        // ( ) ! ? typed as one key each mapping to their default full-width form
        let mut half = Vec::new();
        let mut position = 0;
        for chunk in chunks {
            let length = chunk.kana.chars().count();
            if chunk.end - chunk.start == 1 && length == 1
                && FULL_WIDTH_KEYS.iter().any(|&(key, full)| key == keys[chunk.start] && chunk.kana.chars().next() == Some(full))
            {
                half.push((position, keys[chunk.start]));
            }
            position += length;
        }
        let mut conversion = self.usual(context, &reading, k, &half)?;
        let Some(english) = &self.english else {
            return self.finish(conversion, &[], &[]);
        };
        if conversion.surfaces.is_empty() {
            return Ok(conversion);
        }
        let overlay = self.user.english_overlay();
        let romaji = self.romaji_table();
        let special = english::special_edges_with_table(&keys, chunks, self.lexicon.dictionary(), english,
                                                        (!self.user.is_empty()).then_some(&overlay), romaji);
        let now = self.now();
        let n = conversion.length;
        let reading: Vec<char> = reading.chars().collect();
        let rank = conversion.rank;

        // The usual edges over letters the romaji left over.
        for e in 0..conversion.surfaces.len() {
            let (start, end) = (conversion.starts[e] as usize, conversion.ends[e] as usize);
            if reading[start..end].iter().any(char::is_ascii_alphabetic) {
                conversion.phi[e] = rules::LEFTOVER;
                conversion.left[e * rank..(e + 1) * rank].fill(0.0);
                conversion.right[e * rank..(e + 1) * rank].fill(0.0);
            }
        }
        // V of the spans clean-kana words and typed spans stand for, over the usual lattice (reading positions).
        let spans: BTreeSet<(usize, usize)> = special.iter()
            .filter(|e| matches!(e.kind, Kind::EnglishClean | Kind::Typed)).map(|e| e.span).collect();
        let values = span_values(&conversion.potentials(), &spans);

        // One numbering of the nodes: the reading positions, and the key positions inside chunks where words end.
        let mut nodes: Vec<Node> = vec![Node::Reading(0), Node::Reading(n)];
        nodes.extend(conversion.starts.iter().chain(&conversion.ends).map(|&p| Node::Reading(p as usize)));
        nodes.extend(special.iter().flat_map(|e| [e.start, e.end]));
        nodes.sort_by_key(|&node| (english::node_order(chunks, node), node));
        nodes.dedup();
        if nodes.len() > u16::MAX as usize {
            return Err(invalid("too many lattice nodes"));
        }
        let index: FxHashMap<Node, u16> = nodes.iter().enumerate().map(|(i, &node)| (node, i as u16)).collect();
        let c = &mut conversion;
        for p in c.starts.iter_mut().chain(c.ends.iter_mut()) {
            *p = index[&Node::Reading(*p as usize)];
        }
        let usual = c.surfaces.len();
        for edge in &special {
            c.starts.push(index[&edge.start]);
            c.ends.push(index[&edge.end]);
            c.surfaces.push(edge.surface.clone());
            c.phi.push(match edge.kind {
                Kind::English => rules::ENGLISH,
                Kind::EnglishClean => values[&edge.span] + rules::ENGLISH_CLEAN,
                Kind::Typed => values[&edge.span] + rules::TYPED,
                Kind::Bridge => rules::BRIDGE,
                Kind::BridgeWord => rules::BRIDGE_WORD,
            });
            // a registered spelling: the user's bonus on top of the rules' score
            c.user.push(edge.user.is_some());
            c.pass_only.push(false);
            c.mozc_rank.push(NO_RANK);
            c.sudachi_rank.push(NO_RANK);
            c.bonus.push(edge.user.map_or(0.0, |i| user_lexicon::bonus(&self.user.entries()[i as usize], &self.config.user, now)));
        }
        c.left.resize(c.surfaces.len() * rank, 0.0);
        c.right.resize(c.surfaces.len() * rank, 0.0);
        c.words = (0..c.surfaces.len()).map(|e| e >= usual && special[e - usual].kind.is_word()).collect();
        c.length = index[&Node::Reading(n)] as usize;
        c.reading_positions = nodes.iter().map(|&node| match node {
            Node::Reading(p) => (p, p),
            Node::Key(b) => {
                let before: usize = chunks.iter().take_while(|chunk| chunk.end <= b).map(|chunk| chunk.kana.chars().count()).sum();
                let inside = chunks.iter().find(|chunk| chunk.start < b && b < chunk.end).map_or(0, |chunk| chunk.kana.chars().count());
                (before, before + inside)
            }
        }).collect();
        let clean: Vec<bool> = (0..c.surfaces.len()).map(|e| e >= usual && special[e - usual].kind == Kind::EnglishClean).collect();
        let through: Vec<usize> = (usual..c.surfaces.len())
            .filter(|&e| matches!(special[e - usual].kind, Kind::English | Kind::Typed)).collect();
        self.finish(conversion, &clean, &through)
    }

    /// The usual lattice of `reading` (as katakana, the reading pruner was trained on) and pruner's scores.
    /// `half`: (reading position, half-width symbol) whose one-character edge of that spelling is dropped, under
    /// `full_width_symbols`.
    fn usual(&mut self, context: &str, reading: &str, k: usize, half: &[(usize, char)]) -> Result<Conversion> {
        let length = reading.chars().count();
        if length > MAX_READING_CHARS {
            return Err(Error::InvalidArgument(format!("the reading is {length} characters, over {MAX_READING_CHARS}")));
        }
        let rank = self.backend.rank();
        let mut conversion = Conversion {
            reading: String::new(), length, rank, k, starts: vec![], ends: vec![], surfaces: vec![], phi: vec![], left: vec![], right: vec![],
            words: vec![], user: vec![], pass_only: vec![], mozc_rank: vec![], sudachi_rank: vec![], bonus: vec![], saved_bonus: vec![], style_sensitive: vec![], width: vec![], usual: 0, extra_edges: vec![], reading_positions: vec![],
            candidates: vec![], pruned_dag: None, fused_marginals: None, segments: vec![], offered: None,
            context_brackets: brackets::BracketStack::from_context(context),
        };
        if length == 0 || k == 0 {
            return Ok(conversion);
        }
        let start = Instant::now();
        let (reading, mut edges) = self.dictionary_lattice(reading, half);
        (conversion.user, conversion.bonus) = self.overlay(&reading, &mut edges);
        conversion.pass_only = edges.iter().zip(&conversion.user)
            .map(|(e, &u)| !u && e.kinds == KIND_PASS)
            .collect();
        conversion.mozc_rank = edges.iter().map(|e| e.mozc_rank).collect();
        conversion.sudachi_rank = edges.iter().map(|e| e.sudachi_rank).collect();
        self.history.bonuses(&reading, &edges, &self.config.history, self.now(), &mut conversion.bonus);
        conversion.width = history::width_pairs(&edges, self.config.char_width);
        conversion.usual = edges.len();
        let built = Instant::now();
        self.timing.lattice = built - start;
        let mut inputs = make_inputs(&self.vocab, context, &reading, &edges);
        if self.backend.reads_style() {
            let eff_style = self.config.style.with_context_fallback(context);
            inputs.style = style::buckets(&eff_style, edges.iter().map(|e| e.surface.as_str()));
            if !inputs.style.is_empty() {
                conversion.style_sensitive = inputs.style.chunks_exact(style::STYLE_AXES)
                    .map(|row| row.iter().any(|&b| b != 0))
                    .collect();
            }
        }
        if self.backend.reads_history() && self.config.input_history {
            let recalled;
            let items = match &self.history_items {
                Some(items) => items,
                None => {
                    recalled = self.input_history.recall(&reading, input_history::MAX_ITEMS);
                    &recalled
                }
            };
            inputs.history = input_history::features(&self.vocab, items, &inputs, &edges);
        }
        conversion.phi = vec![0f32; edges.len()];
        conversion.left = vec![0f32; edges.len() * rank];
        conversion.right = vec![0f32; edges.len() * rank];
        conversion.starts = edges.iter().map(|e| e.start).collect();
        conversion.ends = edges.iter().map(|e| e.end).collect();
        self.timing.inputs = built.elapsed();
        Self::run_pruner(&mut self.backend, &self.config, &inputs, &mut conversion, &mut self.timing)?;
        conversion.surfaces = edges.into_iter().map(|e| e.surface).collect();
        conversion.reading = reading;
        Ok(conversion)
    }

    /// Pruner's scores of every edge: in one call, or for a self-conditioned pruner, the layers up to its
    /// intermediate head, that head's CRF marginals spread over the reading, and the rest.
    fn run_pruner(backend: &mut B, config: &EngineConfig, inputs: &Inputs, conversion: &mut Conversion,
                  timing: &mut Timing) -> Result<()> {
        let Conversion { phi, left, right, starts, ends, .. } = conversion;
        let start = Instant::now();
        if !(config.self_cond && backend.self_conditioned()) {
            let result = backend.pruner(inputs, phi, left, right).map_err(Error::Backend);
            timing.pruner_upper = start.elapsed();
            return result;
        }
        // The intermediate scores die as soon as coverage is built. Reuse the
        // conversion's output buffers and restore their initial state for the upper head.
        let rank = backend.rank();
        backend.pruner_lower(inputs, phi, left, right).map_err(Error::Backend)?;
        let lowered = Instant::now();
        timing.pruner_lower = lowered - start;
        let positions = inputs.read_tok.len();
        let marginals = self_cond::marginals(phi, left, right, rank, backend.inter_bos(),
                                             backend.inter_eos(), starts, ends, positions);
        let coverage = self_cond::coverage(&marginals, starts, ends, positions);
        phi.fill(0.0);
        left.fill(0.0);
        right.fill(0.0);
        let upper = Instant::now();
        timing.marginals = upper - lowered;
        let result = backend.pruner_upper(&coverage, phi, left, right).map_err(Error::Backend);
        timing.pruner_upper = upper.elapsed();
        result
    }

    fn finish(&mut self, mut conversion: Conversion, clean: &[bool], through: &[usize]) -> Result<Conversion> {
        if conversion.surfaces.is_empty() {
            return Ok(conversion);
        }
        let start = Instant::now();
        // the user's words and the history: their bonus on pruner's score (the rules' score, for a registered
        // spelling over keys)
        let bonuses = std::mem::take(&mut conversion.bonus);
        for (phi, &bonus) in conversion.phi.iter_mut().zip(&bonuses) {
            *phi += bonus;
        }
        conversion.saved_bonus = bonuses;
        // the user's width: the better score of the two widths, and a margin, to the preferred one
        for (preferred, other) in std::mem::take(&mut conversion.width) {
            let (p, o) = (preferred as usize, other as usize);
            conversion.phi[p] = conversion.phi[p].max(conversion.phi[o]) + WIDTH_MARGIN;
        }
        let (tops, user_texts, pruned_dag) = self.top(&conversion, clean, through);
        conversion.pruned_dag = Some(pruned_dag);
        conversion.candidates = rank(&conversion, tops, &user_texts);
        conversion.rewrite_closing_brackets();
        self.timing.search = start.elapsed();
        Ok(conversion)
    }

    /// The whole-reading candidates, each with its path's score, plus the decoupled-temperature (`T_prune = 1.25`)
    /// homophone-safe pruned DAG. For small `k` (`<= 5`), keeps the exact CRF top K distinct outputs; for larger
    /// mitsume-v1 candidate pools (`k > 5`), reserves slots to rescue the best whole-sentence paths through every
    /// protected same-span homophone and high-marginal pruned DAG edge so overconfident Pruner mistakes stay
    /// reachable for mitsume-v1.
    fn top(&self, c: &Conversion, clean: &[bool], through: &[usize]) -> (Tops, FxHashSet<String>, PrunedDag) {
        let (bos, eos) = (self.backend.bos(), self.backend.eos());
        let span = Span { range: 0..c.length, first: bos, last: eos, allowed: &|_| true, words: c.words() };
        let lattice = c.potentials();
        let beam = if self.config.beam == 1 {
            1
        } else if c.k > 5 {
            self.config.beam.max(c.k * 2).max(64)
        } else {
            self.config.beam
        };
        let pass = search(&lattice, &span, beam);
        let paths = pass.paths(&lattice, &span, beam);

        // Protect every registered user-dictionary edge and its best connecting 0 -> n path so user words
        // are never dropped by marginal pruning or disconnected by the 0 -> n filter.
        let registered: Vec<usize> = (0..c.surfaces.len()).filter(|&e| c.user[e]).collect();
        let user_paths = if !registered.is_empty() {
            best_through_in(&pass, &lattice, &c.surfaces, &span, &registered, rules::USER_THROUGH, rules::USER_PER_SPAN)
        } else {
            Vec::new()
        };
        let mut extra_protected: Vec<u32> = Vec::new();
        if !registered.is_empty() {
            extra_protected.extend(registered.iter().map(|&e| e as u32));
            for (_, path) in &user_paths {
                extra_protected.extend_from_slice(path);
            }
        }

        // Decoupled-temperature (T_prune = 1.25 for pruning; T_attn = 1.0 for Bi-DAG-LM attention soft-bias),
        // reusing `pass`'s AMX-computed transition table (zero redundant dot products).
        let best_path = paths.first().map(|(_, p)| p.as_slice()).unwrap_or(&[]);
        let (prune_marginals, attn_marginals) = pass.dual_marginals(&lattice, &span, self.config.prune.temp, 1.0);
        let regret = pass.max_marginal_regret(&lattice, &span);
        let dag = prune::prune_dag_homophone_safe_with_protected(
            &c.starts, &c.ends, &prune_marginals, &attn_marginals, &c.phi, &regret, best_path, &extra_protected,
            &c.surfaces, c.length, self.config.prune,
        );

        // When running fast 1-best Viterbi mode (beam == 1, used by mitsume-v1 Bi-DAG-LM), also extract
        // top-K fallback candidates over the compact Pruned DAG (~0.01ms) instead of beam=16 over the full 128-cap lattice.
        let paths = if beam == 1 && c.k > 1 && !dag.edges.is_empty() {
            let mut in_dag = vec![false; c.surfaces.len()];
            for &e in &dag.edges {
                if let Some(slot) = in_dag.get_mut(e as usize) {
                    *slot = true;
                }
            }
            let dag_span = Span {
                range: 0..c.length,
                first: bos,
                last: eos,
                allowed: &|e| in_dag[e],
                words: c.words(),
            };
            let dag_beam = c.k.max(8);
            search(&lattice, &dag_span, dag_beam).paths(&lattice, &dag_span, dag_beam)
        } else {
            paths
        };

        let (mut out, mut seen, mut cleans) = (Vec::new(), FxHashSet::default(), 0);
        let crf_quota = if c.k > 5 { ((c.k * 3) / 4).max(16).min(c.k) } else { c.k };
        for (score, path) in &paths {
            if out.len() == crf_quota {
                break;
            }
            let text = c.text(path);
            if seen.contains(&text) {
                continue;
            }
            if path.iter().any(|&e| clean.get(e as usize) == Some(&true)) {
                if cleans == rules::CLEAN_CAP {
                    continue;
                }
                cleans += 1;
            }
            seen.insert(text.clone());
            out.push((text, *score, path.clone()));
        }

        // For mitsume-v1 candidate pools (k > 5), rescue whole-sentence paths through protected homophones and
        // remaining pruned-DAG edges, then backfill any unused slots with remaining CRF k-best paths.
        if c.k > 5 && out.len() < c.k {
            let hom_edges: Vec<usize> = dag.protected_homophones.iter().map(|&e| e as usize).collect();
            for (score, path) in best_through_in(&pass, &lattice, &c.surfaces, &span, &hom_edges, c.k, 10) {
                if out.len() == c.k {
                    break;
                }
                let text = c.text(&path);
                if seen.insert(text.clone()) {
                    out.push((text, score, path));
                }
            }
            if out.len() < c.k {
                let mut skip = vec![false; c.surfaces.len()];
                for &e in dag.best_path.iter().chain(&dag.protected_homophones) {
                    if let Some(slot) = skip.get_mut(e as usize) {
                        *slot = true;
                    }
                }
                let extra_dag_edges: Vec<usize> = dag.edges.iter().copied()
                    .filter(|&e| !skip.get(e as usize).copied().unwrap_or(true))
                    .map(|e| e as usize)
                    .collect();
                for (score, path) in best_through_in(&pass, &lattice, &c.surfaces, &span, &extra_dag_edges, c.k, 2) {
                    if out.len() == c.k {
                        break;
                    }
                    let text = c.text(&path);
                    if seen.insert(text.clone()) {
                        out.push((text, score, path));
                    }
                }
            }
            if out.len() < c.k {
                for (score, path) in &paths {
                    if out.len() == c.k {
                        break;
                    }
                    let text = c.text(path);
                    if seen.contains(&text) {
                        continue;
                    }
                    if path.iter().any(|&e| clean.get(e as usize) == Some(&true)) {
                        if cleans == rules::CLEAN_CAP {
                            continue;
                        }
                        cleans += 1;
                    }
                    seen.insert(text.clone());
                    out.push((text, *score, path.clone()));
                }
            }
        }

        let mut user_texts = FxHashSet::default();
        for (score, path) in best_through_in(&pass, &lattice, &c.surfaces, &span, through, rules::THROUGH, rules::PER_SPAN) {
            let text = c.text(&path);
            if seen.insert(text.clone()) {
                out.push((text, score, path));
            }
        }
        for (score, path) in user_paths {
            let text = c.text(&path);
            user_texts.insert(text.clone());
            if seen.insert(text.clone()) {
                out.push((text, score, path));
            }
        }
        (out, user_texts, dag)
    }

    /// mitsume-v1 Exact Additive Semi-Markov CRF Fusion over the conversion's Pruned DAG:
    ///
    /// `score(p) = (LM_fwd(p) + rw * LM_rev(p)) + pruner_weight * (phi_S1(p) + psi_S1(p))`
    ///
    /// Runs exact K-best Semi-Markov DP directly over the pruned DAG (no K-best beam truncation before LM),
    /// updates `conversion.candidates` (preserving user-word & English candidates and explicit writing-style
    /// preferences), and returns the updated top `k` candidates.
    /// Raw Pruner CRF path score (`bos + sum(phi) + sum(trans) + eos`) for a lattice edge path.
    /// Used by decoupled Tier-3 exact verification (`F_exact + lambda * P_CRF`) to avoid
    /// double-counting approximate `F_DAG` scores during final reranking.
    pub fn crf_path_score(&self, conversion: &Conversion, path: &[u32]) -> f32 {
        if path.is_empty() {
            return 0.0;
        }
        let dim = conversion.rank;
        if dim == 0 {
            return 0.0;
        }
        let scale = 1.0 / (dim as f32).sqrt();
        let (bos_vec, eos_vec) = (self.backend.bos(), self.backend.eos());
        let dot = crate::kbest::dot;
        let first = path[0] as usize;
        if first >= conversion.phi.len() {
            return 0.0;
        }
        let mut score = dot(&conversion.right[first * dim..(first + 1) * dim], bos_vec) * scale;
        for (idx, &edge_u32) in path.iter().enumerate() {
            let e = edge_u32 as usize;
            if e >= conversion.phi.len() {
                return 0.0;
            }
            score += conversion.phi[e];
            if idx + 1 < path.len() {
                let next = path[idx + 1] as usize;
                if next >= conversion.phi.len() {
                    return 0.0;
                }
                score += dot(
                    &conversion.left[e * dim..(e + 1) * dim],
                    &conversion.right[next * dim..(next + 1) * dim],
                ) * scale;
            }
        }
        let last = *path.last().unwrap() as usize;
        score += dot(&conversion.left[last * dim..(last + 1) * dim], eos_vec) * scale;
        score
    }

    /// Score a path that replaces one edge of a previously scored path, recomputing only the
    /// local unary and transition terms. This is the same semi-Markov CRF score as
    /// `crf_path_score` on the substituted path, but costs O(rank) per boundary instead of
    /// O(path_len * rank), which matters when exact verification enumerates many substitutions.
    pub fn crf_substituted_edge_score(
        &self,
        conversion: &Conversion,
        top_crf: f32,
        top_path: &[u32],
        at: usize,
        replacement: &[u32],
    ) -> f32 {
        if top_path.is_empty() || replacement.is_empty() || at >= top_path.len() {
            return 0.0;
        }
        let dim = conversion.rank;
        if dim == 0 {
            return 0.0;
        }
        let edge_count = conversion.phi.len();
        if top_path.iter().chain(replacement.iter()).any(|&e| e as usize >= edge_count) {
            return 0.0;
        }
        let scale = 1.0 / (dim as f32).sqrt();
        let dot = crate::kbest::dot;
        let left = |e: usize| &conversion.left[e * dim..(e + 1) * dim];
        let right = |e: usize| &conversion.right[e * dim..(e + 1) * dim];
        let bos_score = |e: usize| dot(right(e), self.backend.bos()) * scale;
        let eos_score = |e: usize| dot(left(e), self.backend.eos()) * scale;
        let transition = |from: usize, to: usize| dot(left(from), right(to)) * scale;

        let original = top_path[at] as usize;
        let mut old_terms = conversion.phi[original];
        if at > 0 {
            old_terms += transition(top_path[at - 1] as usize, original);
        } else {
            old_terms += bos_score(original);
        }
        if at + 1 < top_path.len() {
            old_terms += transition(original, top_path[at + 1] as usize);
        } else {
            old_terms += eos_score(original);
        }

        let first = replacement[0] as usize;
        let last = replacement[replacement.len() - 1] as usize;
        let mut new_terms: f32 = replacement.iter().map(|&e| conversion.phi[e as usize]).sum();
        if at > 0 {
            new_terms += transition(top_path[at - 1] as usize, first);
        } else {
            new_terms += bos_score(first);
        }
        for pair in replacement.windows(2) {
            new_terms += transition(pair[0] as usize, pair[1] as usize);
        }
        if at + 1 < top_path.len() {
            new_terms += transition(last, top_path[at + 1] as usize);
        } else {
            new_terms += eos_score(last);
        }

        top_crf - old_terms + new_terms
    }

    /// Computes the preserved personalization bonus for a full candidate `path` during Tier-3 exact
    /// verification so user lexicon words (`1.15x`), confirmed history (`0.65x`), and active explicit
    /// writing-style choices (`+12.0` for `style_sensitive` edges on the Pruner's 1-best path) are not
    /// attenuated by `prior_weight` / `exact_pruner_weight`. Returns `0.0` on cold start.
    pub fn path_preserved_bonus(&self, conversion: &Conversion, path: &[u32]) -> f32 {
        if path.is_empty() || (conversion.saved_bonus.is_empty() && conversion.style_sensitive.is_empty()) {
            return 0.0;
        }
        let s1_best: &[u32] = conversion.candidates.first().map_or(&[], |c| c.path.as_slice());
        let mut total = 0.0f32;
        for &edge_u32 in path {
            let e = edge_u32 as usize;
            let b = conversion.saved_bonus.get(e).copied().unwrap_or(0.0);
            if b != 0.0 {
                let mult = if conversion.user.get(e).copied().unwrap_or(false) { 1.15 } else { 0.65 };
                total += b * mult;
            }
            if conversion.style_sensitive.get(e).copied().unwrap_or(false) && s1_best.contains(&edge_u32) {
                total += 12.0;
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fuse_dag_lm(&self, conversion: &mut Conversion, lm_bos: &[f32], lm_unary: &[f32], lm_eos: &[f32],
                       trans_from: &[u32], trans_to: &[u32], trans_score: &[f32], pruner_weight: f32, k: usize)
                       -> Result<Vec<Candidate>> {
        self.fuse_dag_lm_with_provenance(conversion, lm_bos, lm_unary, lm_eos, trans_from, trans_to, trans_score, pruner_weight, k)
            .map(|(candidates, _)| candidates)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fuse_dag_lm_with_provenance(&self, conversion: &mut Conversion, lm_bos: &[f32], lm_unary: &[f32], lm_eos: &[f32],
                       trans_from: &[u32], trans_to: &[u32], trans_score: &[f32], pruner_weight: f32, k: usize)
                       -> Result<(Vec<Candidate>, Vec<bool>)> {
        let Some(dag) = conversion.pruned_dag.as_ref() else {
            return Ok((conversion.candidates.clone(), vec![false; conversion.candidates.len()]));
        };
        let d = dag.edges.len();
        let n = conversion.length;
        if d == 0 || n == 0 || k == 0 {
            return Ok((conversion.candidates.clone(), vec![false; conversion.candidates.len()]));
        }
        if lm_bos.len() != d || lm_unary.len() != d || lm_eos.len() != d {
            return Err(invalid("lm_bos, lm_unary, and lm_eos must match pruned DAG edge count"));
        }
        if trans_from.len() != trans_to.len() || trans_from.len() != trans_score.len() {
            return Err(invalid("transition arrays must have equal length"));
        }

        let dim = conversion.rank;
        let scale = 1.0 / (dim as f32).sqrt();
        let (bos_vec, eos_vec) = (self.backend.bos(), self.backend.eos());
        let dot = crate::kbest::dot;

        // Per-DAG-edge combined unary, BOS, and EOS potentials.
        let mut by_start = vec![Vec::<usize>::new(); n + 1];
        let mut by_end = vec![Vec::<usize>::new(); n + 1];
        let mut unary = vec![0f32; d];
        let mut bos_s = vec![f32::NEG_INFINITY; d];
        let mut eos_s = vec![f32::NEG_INFINITY; d];

        let mut on_s1_best = vec![false; conversion.surfaces.len()];
        for &e in &dag.best_path {
            if let Some(slot) = on_s1_best.get_mut(e as usize) {
                *slot = true;
            }
        }

        // Check whether any DAG edge is a registered user-dictionary word; when none is present (common case),
        // skip all OOV calibration work with zero overhead.
        let mut dag_is_user = vec![false; d];
        let mut has_user_edge = false;
        for (a, &edge_u32) in dag.edges.iter().enumerate() {
            if conversion.user.get(edge_u32 as usize).copied().unwrap_or(false) {
                dag_is_user[a] = true;
                has_user_edge = true;
            }
        }

        // For user-dictionary words (often OOV rare kanji / ASCII / coined terms / custom homophones),
        // neutralize the CharLM's internal-spelling & rare-boundary OOV penalty by flooring against the
        // best competing non-user LM baseline on the same span/boundary while keeping contextual fit.
        let mut span_best_unary: FxHashMap<(usize, usize), f32> = FxHashMap::default();
        let mut start_best_bos = f32::NEG_INFINITY;
        let mut end_best_eos = f32::NEG_INFINITY;
        if has_user_edge {
            for (a, &edge_u32) in dag.edges.iter().enumerate() {
                if dag_is_user[a] {
                    continue;
                }
                let e = edge_u32 as usize;
                let (s, t) = (conversion.starts[e] as usize, conversion.ends[e] as usize);
                if s > n || t > n {
                    continue;
                }
                span_best_unary
                    .entry((s, t))
                    .and_modify(|v| *v = v.max(lm_unary[a]))
                    .or_insert(lm_unary[a]);
                if s == 0 && lm_bos[a].is_finite() {
                    start_best_bos = start_best_bos.max(lm_bos[a]);
                }
                if t == n && lm_eos[a].is_finite() {
                    end_best_eos = end_best_eos.max(lm_eos[a]);
                }
            }
        }

        for (a, &edge_u32) in dag.edges.iter().enumerate() {
            let e = edge_u32 as usize;
            let (s, t) = (conversion.starts[e] as usize, conversion.ends[e] as usize);
            if s > n || t > n {
                continue;
            }
            by_start[s].push(a);
            by_end[t].push(a);

            // Preserve user-word bonus (scaled to 1.5x to match LM_fwd + 0.5*LM_rev) and learned history bonus,
            // as well as explicit writing-style choices selected by the Pruner under active style settings.
            let is_user = dag_is_user[a];
            let bonus = conversion.saved_bonus.get(e).copied().unwrap_or(0.0);
            let mut s1_term = pruner_weight * conversion.phi[e];
            if is_user && bonus > 0.0 {
                s1_term += (1.15 - pruner_weight).max(0.0) * bonus;
            } else if bonus > 0.0 {
                s1_term += (1.0 - pruner_weight).max(0.0) * bonus;
            }
            if on_s1_best[e] && conversion.style_sensitive.get(e).copied().unwrap_or(false) {
                s1_term += 12.0;
            }
            let eff_lm_unary = if is_user {
                let char_len = conversion.surfaces[e].chars().count();
                let fallback = -1.5 * (char_len.saturating_sub(1).min(8) as f32);
                let baseline = span_best_unary.get(&(s, t)).copied().unwrap_or(fallback);
                lm_unary[a].max(baseline)
            } else {
                lm_unary[a]
            };
            unary[a] = eff_lm_unary + s1_term;
            if s == 0 {
                let s1_bos = dot(&conversion.right[e * dim..(e + 1) * dim], bos_vec) * scale;
                let eff_bos = if is_user {
                    let base = if start_best_bos.is_finite() { start_best_bos - 0.5 } else { -3.0 };
                    lm_bos[a].max(base)
                } else {
                    lm_bos[a]
                };
                bos_s[a] = eff_bos + pruner_weight * s1_bos;
            }
            if t == n {
                let s1_eos = dot(&conversion.left[e * dim..(e + 1) * dim], eos_vec) * scale;
                let eff_eos = if is_user {
                    let base = if end_best_eos.is_finite() { end_best_eos - 0.5 } else { -3.0 };
                    lm_eos[a].max(base)
                } else {
                    lm_eos[a]
                };
                eos_s[a] = eff_eos + pruner_weight * s1_eos;
            }
        }

        // Index incoming LM transitions by destination. The DP still visits
        // source edges in lattice order, independent of the caller's ordering.
        let mut first_in = vec![usize::MAX; d];
        let mut next_in = vec![usize::MAX; trans_from.len()];
        let mut incoming = vec![(usize::MAX, 0.0f32); d];
        let mut in_best_non_user_tr = if has_user_edge { vec![f32::NEG_INFINITY; d] } else { Vec::new() };
        for i in 0..trans_from.len() {
            let (u, v, sc) = (trans_from[i], trans_to[i], trans_score[i]);
            if let Some(head) = first_in.get_mut(v as usize) {
                next_in[i] = std::mem::replace(head, i);
            }
            if has_user_edge && !dag_is_user[v as usize] && sc.is_finite() {
                let slot = &mut in_best_non_user_tr[u as usize];
                if sc > *slot {
                    *slot = sc;
                }
            }
        }

        // Exact K-best Semi-Markov DP + exact Forward-Backward edge marginals over the compact Pruned DAG (0..d).
        #[inline]
        fn logaddexp_f64(a: f64, b: f64) -> f64 {
            if a == f64::NEG_INFINITY {
                return b;
            }
            if b == f64::NEG_INFINITY {
                return a;
            }
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }

        let beam = k.max(16).min(64);
        let words = conversion.words();
        // Sorted (score, previous DAG edge, previous rank) lists share a single allocation.
        let mut dp: Vec<(f32, i32, i32)> = Vec::with_capacity(d * beam);
        let mut rows = vec![0..0; d];
        let mut alpha = vec![f64::NEG_INFINITY; d];
        for &a in &by_start[0] {
            let sc = bos_s[a] + unary[a];
            if sc.is_finite() {
                rows[a] = dp.len()..dp.len() + 1;
                dp.push((sc, -1, -1));
                alpha[a] = sc as f64;
            }
        }
        let mut fb_trans: Vec<(u32, u32, f32)> = Vec::with_capacity(trans_from.len());
        let mut cands_buf: Vec<(f32, i32, i32)> = Vec::new();
        for pos in 1..n {
            if by_end[pos].is_empty() || by_start[pos].is_empty() {
                continue;
            }
            for &b in &by_start[pos] {
                let eb = dag.edges[b] as usize;
                let rb = &conversion.right[eb * dim..(eb + 1) * dim];
                let b_is_user = dag_is_user[b];
                cands_buf.clear();
                // A destination tag avoids clearing the scratch row. The list
                // is newest-first, so duplicate (a,b) keys still use the last score.
                let mut t = first_in[b];
                while t != usize::MAX {
                    if let Some(slot) = incoming.get_mut(trans_from[t] as usize) {
                        if slot.0 != b {
                            *slot = (b, trans_score[t]);
                        }
                    }
                    t = next_in[t];
                }
                for &a in &by_end[pos] {
                    if rows[a].is_empty() || incoming[a].0 != b {
                        continue;
                    }
                    let ea = dag.edges[a] as usize;
                    if words.is_some_and(|w| w[ea] && w[eb]) {
                        continue;
                    }
                    let mut lm_tr = incoming[a].1;
                    if b_is_user {
                        // Neutralize OOV entry cliff into rare first char of a user word.
                        let base = if in_best_non_user_tr[a].is_finite() {
                            in_best_non_user_tr[a] - 0.5
                        } else {
                            -3.0
                        };
                        lm_tr = lm_tr.max(base);
                    }
                    let s1_tr = dot(&conversion.left[ea * dim..(ea + 1) * dim], rb) * scale;
                    let tr = lm_tr + pruner_weight * s1_tr + unary[b];
                    if !tr.is_finite() {
                        continue;
                    }
                    fb_trans.push((a as u32, b as u32, tr));
                    if alpha[a].is_finite() {
                        alpha[b] = logaddexp_f64(alpha[b], alpha[a] + tr as f64);
                    }
                    for (r, &(prev_sc, _, _)) in dp[rows[a].clone()].iter().enumerate() {
                        cands_buf.push((prev_sc + tr, a as i32, r as i32));
                    }
                }
                if !cands_buf.is_empty() {
                    retain_fused_beam(&mut cands_buf, beam);
                    rows[b] = dp.len()..dp.len() + cands_buf.len();
                    dp.extend_from_slice(&cands_buf);
                }
            }
        }

        // Exact Backward pass (reverse topological order) -> exact post-LM edge marginals in ~5us
        let mut log_z = f64::NEG_INFINITY;
        let mut beta = vec![f64::NEG_INFINITY; d];
        for &a in &by_end[n] {
            if eos_s[a].is_finite() {
                beta[a] = eos_s[a] as f64;
                if alpha[a].is_finite() {
                    log_z = logaddexp_f64(log_z, alpha[a] + beta[a]);
                }
            }
        }
        for &(a, b, tr) in fb_trans.iter().rev() {
            let bb = beta[b as usize];
            if bb.is_finite() {
                beta[a as usize] = logaddexp_f64(beta[a as usize], tr as f64 + bb);
            }
        }
        let mut fused_m = vec![0.0f32; d];
        if log_z.is_finite() {
            for a in 0..d {
                if alpha[a].is_finite() && beta[a].is_finite() {
                    fused_m[a] = ((alpha[a] + beta[a] - log_z).exp() as f32).clamp(0.0, 1.0);
                }
            }
        }
        conversion.fused_marginals = Some(fused_m);

        let mut finals: Vec<(f32, usize, usize)> = Vec::new();
        for &a in &by_end[n] {
            if !eos_s[a].is_finite() {
                continue;
            }
            for (r, &(sc, _, _)) in dp[rows[a].clone()].iter().enumerate() {
                finals.push((sc + eos_s[a], a, r));
            }
        }
        finals.sort_by(|x, y| y.0.total_cmp(&x.0));

        let reconstruct = |mut a: usize, mut r: usize| -> Vec<u32> {
            let mut rev = Vec::new();
            loop {
                rev.push(dag.edges[a]);
                let (_, pa, pr) = dp[rows[a].start + r];
                if pa < 0 {
                    break;
                }
                a = pa as usize;
                r = pr as usize;
            }
            rev.reverse();
            rev
        };

        let mut out: Tops = Vec::new();
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut user_texts: FxHashSet<String> = FxHashSet::default();
        for (score, a, r) in finals {
            if out.len() == k {
                break;
            }
            let path = reconstruct(a, r);
            let text = conversion.text(&path);
            if path.iter().any(|&e| conversion.user.get(e as usize).copied().unwrap_or(false)) {
                user_texts.insert(text.clone());
            }
            if seen.insert(text.clone()) {
                out.push((text, score, path));
            }
        }

        if out.is_empty() {
            return Ok((conversion.candidates.clone(), vec![false; conversion.candidates.len()]));
        }

        // Preserve any English or user-word candidates from the initial Pruner conversion not already in top K.
        // Their scores are ordering placeholders, not fused DAG-LM measurements.
        let measured_count = out.len();
        let floor = out.last().map_or(0.0, |(_, s, _)| *s) - 1.0;
        for (idx, prev) in conversion.candidates.iter().enumerate() {
            if prev.user {
                user_texts.insert(prev.text.clone());
            }
            if (prev.english || prev.user) && seen.insert(prev.text.clone()) {
                // Keep relative ordering for preserved English/user fallback entries.
                out.push((prev.text.clone(), floor - (idx as f32) * 0.01, prev.path.clone()));
            }
        }

        let (ranked, mut measured) = rank_with_provenance(conversion, out, &user_texts, measured_count);
        conversion.candidates = ranked;
        conversion.rewrite_closing_brackets_with_provenance(&mut measured);
        Ok((conversion.candidates.clone(), measured))
    }

    /// Fixes the user's word over lattice positions [start, end): only the registered edges inside the span stay (the
    /// other edges inside it, and every edge across either end, are dropped), and the CRF is searched again over the
    /// whole reading with the same lattice and scores; pruner does not run again. The conversion's candidates become
    /// that search's top K (best first, every one through a registered word) and its segments the best one's; the
    /// candidates are returned. An error when no registered edge lies inside the span, or no path fits.
    pub fn fix_user_span(&mut self, conversion: &mut Conversion, start: usize, end: usize) -> Result<Vec<Candidate>> {
        if start >= end || end > conversion.length {
            return Err(invalid("the span is empty or runs past the reading"));
        }
        let candidates = {
            let c = &*conversion;
            let (starts, ends) = (&c.starts, &c.ends);
            let inside = |e: usize| starts[e] as usize >= start && ends[e] as usize <= end;
            if !(0..c.surfaces.len()).any(|e| inside(e) && c.user[e]) {
                return Err(invalid("no registered word inside the span"));
            }
            let allowed = |e: usize| {
                let (s, t) = (starts[e] as usize, ends[e] as usize);
                let fits = if t <= start || s >= end { true } else if inside(e) { c.user[e] } else { false };
                fits && !c.is_extra_edge(e)
            };
            let span = Span { range: 0..c.length, first: self.backend.bos(), last: self.backend.eos(), allowed: &allowed, words: c.words() };
            let beam = self.config.beam.max(EngineConfig::default().beam);
            let paths = kbest_span(&c.phi, &c.left, &c.right, c.rank, &c.starts, &c.ends, &span, beam);
            rank(c, top_outputs_with_paths(&paths, &c.surfaces, c.k), &FxHashSet::default())
        };
        let Some(best) = candidates.first() else { return Err(invalid("no path through the registered word")) };
        conversion.segments = units(&best.path, &conversion.starts, &conversion.ends);
        conversion.candidates = candidates.clone();
        conversion.offered = None;
        Ok(candidates)
    }

    /// Up to `k` candidates for segment `index` (`k == 0`: all there are), with the segments around it as they
    /// are: full-span candidates best first (`partial == false`), followed by Apple IME-style prefix candidates
    /// (`partial == true`) ranked by their full-span CRF fit. `Conversion::choose` picks one.
    pub fn segment_candidates(&mut self, conversion: &mut Conversion, index: usize, k: usize) -> Result<Vec<Candidate>> {
        self.span_candidates(conversion, index, index, k)
    }

    /// Up to `k` candidates for segments `first..=last` (`k == 0`: all there are), with the segments around them as
    /// they are:
    /// 1. Full-span candidates (`partial == false`): every full-span single-edge word in the lattice plus top
    ///    high-scoring multi-edge whole-span spellings (plus the current spelling, full-span kana, and English-number
    ///    digits), ranked best first by CRF score, and what the lattice lacks, scored below them all: the span's `signs`
    ///    right after those at the front (the first 20; the others, and all of a symbol's, after all the words), and its
    ///    reading's `single_kanji` after all of them. Signs and kanji the user typed before (the input history) go
    ///    before both; signs that are words of the lattice too, before these.
    /// 2. Prefix candidates (`partial == true`): non-passthrough prefix words starting at `segments[first].start` and
    ///    ending strictly before `segments[last].end`, ranked by `prefix + best remainder` CRF score so natural split
    ///    points (e.g. `なる` in `なるほど`, `ご` in `ごふじん`) appear next without combinatorial explosion.
    ///
    /// `Conversion::choose_span` picks one (splitting into `[prefix] + [remainder]` for a partial candidate).
    pub fn span_candidates(&mut self, conversion: &mut Conversion, first: usize, last: usize, k: usize)
                           -> Result<Vec<Candidate>> {
        if first > last || last >= conversion.segments.len() {
            return Err(invalid("no such segment"));
        }
        // (the sign or single kanji the span is spelled as, if it is one the lattice lacks, is listed among its like)
        let (combined, current_extra) = conversion.as_one(first, last);
        let (start, end) = (combined.start, combined.end);
        let digits = conversion.english_number_edges(&combined);
        let (symbol_edges, inferred_close) = conversion.symbol_expansion_edges(&combined, first);
        let c = &*conversion;
        let (first_vec, last_vec) = self.around(c, first, last);
        let span = Span {
            range: start..end,
            first: &first_vec,
            last: &last_vec,
            allowed: &|e| !c.is_extra_edge(e),
            words: c.words(),
        };
        let beam = if k == 0 {
            self.config.beam.max(32).min(crate::kbest::MAX_BEAM)
        } else {
            self.config.beam.max(k.clamp(EngineConfig::default().beam, 32)).min(crate::kbest::MAX_BEAM)
        };
        let lattice = c.potentials();
        let pass = search(&lattice, &span, beam);
        let structured = pass.span_candidates_structured(&lattice, &c.surfaces, &c.pass_only, &span);

        // Tier 1: full-span candidates.
        // Order: keep top-1 (context-best), user words, and learned history at the front by CRF score, and sort the
        // remaining same-length homophones in string lexicographical order (with full-span kana script fallbacks and
        // synthesized English-number digits after them).
        let mut full_tops = structured.full;
        let current = c.text(&combined.edges);
        if current_extra.is_none() && !full_tops.iter().any(|(text, _, _)| *text == current) {
            let score = path_score(&c.phi, &c.left, &c.right, c.rank, &first_vec, &last_vec, &combined.edges);
            full_tops.push((current.clone(), score, combined.edges));
        }
        // Ensure full-span hiragana and katakana spellings are reachable for script rows.
        let mut kana_scripts: FxHashSet<String> = FxHashSet::default();
        for katakana in [false, true] {
            if let Some((text, path)) = kana_span_path(c, start, end, katakana) {
                kana_scripts.insert(text.clone());
                if !full_tops.iter().any(|(other, _, _)| *other == text) {
                    let score = path_score(&c.phi, &c.left, &c.right, c.rank, &first_vec, &last_vec, &path);
                    full_tops.push((text, score, path));
                }
            }
        }
        let mut digit_texts: FxHashSet<String> = FxHashSet::default();
        for &edge in &digits {
            let text = &c.surfaces[edge as usize];
            digit_texts.insert(text.clone());
            if !full_tops.iter().any(|(other, _, _)| other == text) {
                let score = path_score(&c.phi, &c.left, &c.right, c.rank, &first_vec, &last_vec, &[edge]);
                full_tops.push((text.clone(), score, vec![edge]));
            }
        }
        let mut symbol_order: FxHashMap<String, usize> = FxHashMap::default();
        for (rank_idx, &edge) in symbol_edges.iter().enumerate() {
            let text = &c.surfaces[edge as usize];
            symbol_order.entry(text.clone()).or_insert(rank_idx);
            if !full_tops.iter().any(|(other, _, _)| other == text) {
                let score = path_score(&c.phi, &c.left, &c.right, c.rank, &first_vec, &last_vec, &[edge]);
                full_tops.push((text.clone(), score, vec![edge]));
            }
        }

        let mut candidates = rank(c, full_tops, &FxHashSet::default());
        // Invariant #1 anchor for this span: the inferred closing bracket when active, else the spelling chosen by the
        // whole-sentence top-1 candidate over `start..end` (falling back to the span's highest CRF-scoring candidate if
        // resized to a new boundary). Never depends on `current`, so stepping through candidates never re-orders the
        // list or shifts indices.
        let anchor_top = inferred_close
            .map(|ch| ch.to_string())
            .or_else(|| {
                c.candidates
                    .first()
                    .and_then(|c0| span_text_in_path(c, &c0.path, start, end))
            })
            .or_else(|| candidates.first().map(|cand| cand.text.clone()));
        let reading = c.whole_reading(start, end);
        let mut signs: Vec<&str> = c.signs(&span, self.config.emoji);
        // (one chosen stays, though what is around it has changed and made its keyword less likely)
        let chosen = current_extra.as_deref().filter(|text| signs::is_sign(text) && !signs.contains(text));
        signs.extend(chosen);
        let has_bonus = |path: &[u32]| -> bool {
            path.iter().any(|&e| c.saved_bonus.get(e as usize).copied().unwrap_or(0.0) > 0.0)
        };
        // (a sign that is a word of the dictionary too: どる $, まる ○)
        let sign_place = |text: &str| signs.iter().position(|sign| symbol_order.is_empty() && *sign == text);
        let tier1_bucket = |cand: &Candidate| -> u8 {
            if anchor_top.as_deref() == Some(cand.text.as_str()) || cand.user || has_bonus(&cand.path) {
                0
            } else if symbol_order.contains_key(&cand.text) {
                2
            } else if digit_texts.contains(&cand.text) {
                4
            } else if kana_scripts.contains(&cand.text) {
                3
            } else if sign_place(&cand.text).is_some() {
                1
            } else {
                2
            }
        };
        let sort_tier1 = |list: &mut [Candidate]| {
            list.sort_by(|a, b| {
                let ba = tier1_bucket(a);
                let bb = tier1_bucket(b);
                ba.cmp(&bb).then_with(|| match ba {
                    0 => (anchor_top.as_deref() == Some(b.text.as_str()))
                        .cmp(&(anchor_top.as_deref() == Some(a.text.as_str())))
                        .then_with(|| b.score.total_cmp(&a.score)),
                    1 => sign_place(&a.text).cmp(&sign_place(&b.text)),
                    3 | 4 => b.score.total_cmp(&a.score),
                    _ => match (symbol_order.get(&a.text), symbol_order.get(&b.text)) {
                        (Some(ia), Some(ib)) => ia.cmp(ib),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => a.text.cmp(&b.text),
                    },
                })
            });
        };
        // The signs and single kanji to add: those that no full-span candidate of the lattice spells. They score below
        // all of these. `ahead` of them go right after the front (top-1, user words, learned history) and the signs that
        // the lattice does spell, never first: those the user typed before and the first signs, but a symbol's signs have
        // its own order before them (! ❗️). The others go after the words.
        let mut extras = reading.map_or_else(Vec::new, |reading| self.extras(&reading, &signs, &candidates));
        let before_words = if symbol_order.is_empty() { SIGNS_BEFORE_WORDS } else { 0 };
        let ahead = |extras: &[Extra]| {
            let typed = extras.iter().filter(|extra| extra.typed).count();
            typed + extras.iter().filter(|extra| extra.sign && !extra.typed).count().min(before_words)
        };
        let extra_score = candidates.iter().map(|cand| cand.score).reduce(f32::min).unwrap_or(0.0) - EXTRA_MARGIN;
        let extra_shape = candidates.first().ok_or_else(|| invalid("nothing spells that span"))?.path.clone();
        // For symbol/bracket spans, apply curated symbol order before `k` truncation so top brackets/widths are kept.
        if !symbol_order.is_empty() {
            sort_tier1(&mut candidates);
        }
        // Truncate by CRF score first when `k > 0` (preserving `current`, `anchor_top`, signs, and English-number digits) so
        // live conversion softmax shares and Ghost Ruby always see the top-scoring candidates before lexicographical
        // display ordering. Where signs go ahead of the words, all that do (the kanji typed before too) have up to a
        // third of the `k` places, however many words there are (ゆき has over fifty, and ❄️), those that are words too
        // the first of them. The extra one the span is spelled as always has one.
        let mut sign_words: Vec<(usize, String)> = candidates.iter().filter(|cand| tier1_bucket(cand) == 1)
            .filter_map(|cand| Some((sign_place(&cand.text)?, cand.text.clone()))).collect();
        sign_words.sort();
        sign_words.truncate(k / 3);
        let first_extras = &extras[..ahead(&extras)];
        let reserved =
            if first_extras.iter().any(|extra| extra.sign) { first_extras.len().min(k / 3 - sign_words.len()) } else { 0 };
        let has_place = reserved > 0 && first_extras.iter().any(|extra| Some(&extra.text) == current_extra.as_ref());
        let room = k.saturating_sub(reserved + usize::from(current_extra.is_some() && !has_place));
        if k > 0 && candidates.len() > room {
            let mut kept = candidates[..room].to_vec();
            let mut pinned: FxHashSet<String> = FxHashSet::default();
            pinned.insert(current.clone());
            if !kept.iter().any(|cand| cand.text == current) {
                if let Some(pos) = candidates.iter().position(|cand| cand.text == current) {
                    kept.truncate(room.saturating_sub(1));
                    kept.push(candidates[pos].clone());
                }
            }
            if let Some(ref anchor) = anchor_top {
                if kept.iter().any(|cand| cand.text == *anchor) {
                    pinned.insert(anchor.clone());
                } else if let Some(pos) = candidates.iter().position(|cand| cand.text == *anchor) {
                    if let Some(drop_idx) = kept.iter().rposition(|cand| !pinned.contains(&cand.text)) {
                        kept.remove(drop_idx);
                        kept.push(candidates[pos].clone());
                        pinned.insert(anchor.clone());
                    }
                }
            }
            for text in sign_words.iter().map(|(_, text)| text).chain(digits.iter().map(|&edge| &c.surfaces[edge as usize])) {
                if kept.iter().any(|cand| cand.text == *text) {
                    pinned.insert(text.clone());
                    continue;
                }
                if let Some(pos) = candidates.iter().position(|cand| cand.text == *text) {
                    if let Some(drop_idx) = kept.iter().rposition(|cand| !pinned.contains(&cand.text)) {
                        kept.remove(drop_idx);
                        kept.push(candidates[pos].clone());
                        pinned.insert(text.clone());
                    }
                }
            }
            candidates = kept;
        }
        sort_tier1(&mut candidates);
        let mut offered_items: Vec<OfferedItem> = candidates
            .iter()
            .map(|cand| OfferedItem::Edges { prefix: cand.path.clone(), tail: Vec::new() })
            .collect();
        let front = candidates.iter().take_while(|cand| tier1_bucket(cand) <= 1).count().max(1).min(candidates.len());
        if k > 0 {
            let room = k - candidates.len();
            if let Some(at) = extras.iter().position(|extra| Some(&extra.text) == current_extra.as_ref()).filter(|&at| at >= room) {
                extras.swap(at, room - 1);
            }
            extras.truncate(room);
        }
        let after_words = extras.split_off(ahead(&extras));
        for (at, extras) in [(candidates.len(), after_words), (front, extras)] {
            let (listed, items): (Vec<Candidate>, Vec<OfferedItem>) = extras.into_iter().map(|Extra { text, sign, .. }| {
                let item = OfferedItem::Extra(text.clone());
                (Candidate { text, score: extra_score, path: vec![], english: false, user: false, partial: false, sign }, item)
            }).unzip();
            candidates.splice(at..at, listed);
            offered_items.splice(at..at, items);
        }
        // (a prefix spelled as a single kanji stays: 鷹 | の for たかの is not 鷹 for the whole)
        let mut seen: FxHashSet<String> = candidates.iter().filter(|cand| !cand.path.is_empty())
            .map(|cand| cand.text.clone()).collect();

        // Tier 2: Apple IME-style prefix candidates (`partial == true`), ordered longest reading span first
        // (L-1 -> L-2 -> ... -> 1), and within the same reading length user words & learned history first followed by
        // string lexicographical order.
        let mut prefixes = structured.prefixes;
        prefixes.sort_by(|a, b| {
            let (ea, eb) = (a.2 as usize, b.2 as usize);
            let len_a = c.ends[ea] as usize - start;
            let len_b = c.ends[eb] as usize - start;
            let user_a = c.user.get(ea).copied().unwrap_or(false);
            let user_b = c.user.get(eb).copied().unwrap_or(false);
            let bonus_a = c.saved_bonus.get(ea).copied().unwrap_or(0.0) > 0.0;
            let bonus_b = c.saved_bonus.get(eb).copied().unwrap_or(0.0) > 0.0;
            len_b.cmp(&len_a)
                .then_with(|| user_b.cmp(&user_a))
                .then_with(|| bonus_b.cmp(&bonus_a))
                .then_with(|| a.0.cmp(&b.0))
        });
        for (text, score, edge, tail) in prefixes {
            if k > 0 && candidates.len() >= k {
                break;
            }
            if !seen.insert(text.clone()) {
                continue;
            }
            let english = c.words.get(edge as usize) == Some(&true);
            let user = c.user.get(edge as usize) == Some(&true);
            candidates.push(Candidate { text, score, path: vec![edge], english, user, partial: true, sign: false });
            offered_items.push(OfferedItem::Edges { prefix: vec![edge], tail });
        }

        conversion.offered = Some(OfferedSpan { first, last, single_unit: first == last, items: offered_items, extra_shape });
        Ok(candidates)
    }

    /// What is before and after segments `first..=last`, as `Span` takes it.
    fn around(&self, conversion: &Conversion, first: usize, last: usize) -> (Vec<f32>, Vec<f32>) {
        let before = match first {
            0 => self.backend.bos().to_vec(),
            _ => conversion.left_row(*conversion.segments[first - 1].edges.last().unwrap()),
        };
        let after = match conversion.segments.get(last + 1) {
            None => self.backend.eos().to_vec(),
            Some(next) => conversion.right_row(next.edges[0]),
        };
        (before, after)
    }

    /// The `signs` (those of `span`, the best first) and the single kanji with its `reading` (`single_kanji`) that none
    /// of `candidates` spells: those the user typed with that reading before (the input history) first, the latest
    /// first, then the other signs, then the other kanji in their table's order.
    fn extras(&self, reading: &str, signs: &[&str], candidates: &[Candidate]) -> Vec<Extra> {
        let signs = signs.iter().map(|text| Extra { text: text.to_string(), sign: true, typed: false });
        let kanji = single_kanji::kanji(reading).map(|c| Extra { text: c.to_string(), sign: false, typed: false });
        let mut extras: Vec<Extra> = signs.chain(kanji).collect();
        if extras.is_empty() {
            return extras;
        }
        // (a registered ❤ is the emoji ❤️; the dictionary's ☄ is the sign, not the emoji ☄️)
        let spelled: FxHashSet<&str> = candidates.iter().map(|cand| cand.text.as_str()).collect();
        let registered: FxHashSet<String> =
            candidates.iter().filter(|cand| cand.user).map(|cand| signs::plain(&cand.text)).collect();
        extras.retain(|extra| !spelled.contains(extra.text.as_str()) && !registered.contains(&signs::plain(&extra.text)));
        if self.backend.reads_history() && self.config.input_history {
            let mut typed = 0;
            for surface in self.input_history.surfaces(reading) {
                if let Some(at) = extras.iter().position(|extra| !extra.typed && extra.text == surface) {
                    extras[typed..=at].rotate_right(1);
                    extras[typed].typed = true;
                    typed += 1;
                }
            }
        }
        extras
    }

    /// Whether `span_candidates` has a `Candidate::sign` for segments `first..=last`, found without the others.
    pub fn has_signs(&self, conversion: &mut Conversion, first: usize, last: usize) -> bool {
        if first > last || last >= conversion.segments.len() {
            return false;
        }
        let (combined, current_extra) = conversion.as_one(first, last);
        if current_extra.is_some_and(|text| signs::is_sign(&text)) {
            return true;
        }
        // (the edges it adds may spell a keyword: 100 💯)
        conversion.english_number_edges(&combined);
        conversion.symbol_expansion_edges(&combined, first);
        let c = &*conversion;
        let (before, after) = self.around(c, first, last);
        let allowed = |e| !c.is_extra_edge(e);
        let span = Span { range: combined.start..combined.end, first: &before, last: &after, allowed: &allowed, words: c.words() };
        let words: Vec<usize> = (0..c.surfaces.len())
            .filter(|&e| allowed(e) && (c.starts[e] as usize, c.ends[e] as usize) == (combined.start, combined.end)).collect();
        c.signs(&span, self.config.emoji).into_iter().any(|sign| !words.iter().any(|&e| {
            let word = &c.surfaces[e];
            word == sign || c.user.get(e) == Some(&true) && signs::plain(word) == signs::plain(sign)
        }))
    }

    /// Moves the end of segment `index` by `delta` lattice positions, then converts what follows it again (the search
    /// must break where the segment now ends). Returns false, changing nothing, if the segment would be empty or run
    /// past the reading.
    pub fn resize(&mut self, conversion: &mut Conversion, index: usize, delta: isize) -> Result<bool> {
        let segment = conversion.segments.get(index).cloned().ok_or_else(|| invalid("no such segment"))?;
        let end = segment.end as isize + delta;
        if end <= segment.start as isize || end > conversion.length as isize {
            return Ok(false);
        }
        let end = end as usize;
        let c = &*conversion;
        let first = match index {
            0 => self.backend.bos().to_vec(),
            _ => c.left_row(*c.segments[index - 1].edges.last().unwrap()),
        };
        let (starts, ends) = (&c.starts, &c.ends);
        let breaks_at_end = |e: usize| {
            !((starts[e] as usize) < end && (ends[e] as usize) > end) && !c.is_extra_edge(e)
        };
        let span = Span { range: segment.start..c.length, first: &first, last: self.backend.eos(), allowed: &breaks_at_end, words: c.words() };
        let paths = kbest_span(&c.phi, &c.left, &c.right, c.rank, &c.starts, &c.ends, &span, self.config.beam);
        let tops = top_outputs_with_paths(&paths, &c.surfaces, c.k);
        let Some(best) = rank(c, tops, &FxHashSet::default()).into_iter().next() else { return Ok(false) };
        let (inside, after): (Vec<u32>, Vec<u32>) = best.path.iter().partition(|&&e| (c.ends[e as usize] as usize) <= end);
        let following = units(&after, &c.starts, &c.ends);
        conversion.segments.truncate(index);
        conversion.segments.push(Segment { start: segment.start, end, edges: inside });
        conversion.segments.extend(following);
        conversion.offered = None;
        Ok(true)
    }
}

/// Returns the concatenated surface text of the contiguous sub-path of `path` covering `start..end`, if `path`
/// has exact edge boundaries at both `start` and `end`.
fn span_text_in_path(conversion: &Conversion, path: &[u32], start: usize, end: usize) -> Option<String> {
    let first = path.iter().position(|&e| conversion.starts[e as usize] as usize == start)?;
    let last = path[first..].iter().position(|&e| conversion.ends[e as usize] as usize == end)? + first;
    let mut text = String::new();
    for &e in &path[first..=last] {
        text.push_str(&conversion.surfaces[e as usize]);
    }
    Some(text)
}

/// Builds a lattice path spelling `start..end` in all hiragana (or all katakana) using single-character edges when
/// `start..end` aligns with reading characters.
fn kana_span_path(conversion: &Conversion, start: usize, end: usize, katakana: bool) -> Option<(String, Vec<u32>)> {
    if !conversion.reading_positions.is_empty() {
        let whole = |p: usize| conversion.reading_positions.get(p).is_some_and(|&(b, a)| b == a);
        if !whole(start) || !whole(end) {
            return None;
        }
    }
    let (r_start, r_end) = conversion.reading_span(start, end);
    let chars: Vec<char> = conversion.reading.chars().skip(r_start).take(r_end - r_start).collect();
    if chars.is_empty() {
        return None;
    }
    let target: String = if katakana { hira_to_kata(&chars.iter().collect::<String>()) } else { chars.iter().collect() };
    if let Some(e) = (0..conversion.surfaces.len()).find(|&e| {
        conversion.starts[e] as usize == start && conversion.ends[e] as usize == end && conversion.surfaces[e] == target
    }) {
        return Some((target, vec![e as u32]));
    }
    if !conversion.reading_positions.is_empty() {
        return None;
    }
    let mut path = Vec::with_capacity(chars.len());
    for (offset, target_ch) in target.chars().enumerate() {
        let pos = start + offset;
        let found = (0..conversion.surfaces.len()).find(|&e| {
            conversion.starts[e] as usize == pos
                && conversion.ends[e] as usize == pos + 1
                && conversion.surfaces[e].chars().count() == 1
                && conversion.surfaces[e].starts_with(target_ch)
        })?;
        path.push(found as u32);
    }
    Some((target, path))
}

/// Whether `start..end` of the reading (`chars`, then `rest`) is surely the adjective `entry` in `form` (None: as
/// registered), so that it may have the user's bonus. A form goes on as one (`Form::goes_on_with`), and the dictionary
/// does not have it first already (違い: 間違い would be ま違い). Nor may words commoner than the adjective (`by_span`:
/// `edges` by their span) read across its ends:
/// - a word begun before it, a particle and a word: どっち | が | 勝っ | た, not どっ | 違かっ | た;
/// - a verb begun before it and たい: 会い | たかっ | た, not あ | イタかっ | た;
/// - a noun that reads as the form, and one that begins with what the form goes on with: 地学 | テスト, not 違く | テスト.
///   After such a noun って is no sign of the form either (地学って).
#[allow(clippy::too_many_arguments)]
fn surely_adjective(edges: &[Edge], by_span: &FxHashMap<(u16, u16), Vec<usize>>, chars: &[char], rest: &str, start: usize,
                    end: usize, entry: &user_lexicon::Entry, form: Option<&Form>) -> bool {
    let follows = match form {
        Some(form) => match form.goes_on_with(rest) {
            Some(follows) => follows,
            None => return false,
        },
        None => "",
    };
    let cost = entry.kind.mozc_cost();
    let common = |e: &Edge| e.kinds & KIND_DICT != 0 && e.mozc_cost < cost;
    let any = |start: usize, end: usize, is: &dyn Fn(&Edge) -> bool| {
        by_span.get(&(start as u16, end as u16)).is_some_and(|indices| indices.iter().any(|&e| is(&edges[e])))
    };
    let surface = form.map_or(entry.surface.as_str(), |f| f.surface.as_str());
    if any(start, end, &|e| e.surface == surface && e.kinds & KIND_DICT != 0 && e.mozc_rank == 0) {
        return false;
    }
    let noun = form.is_some_and(|f| any(start, end, &|e| common(e) && !e.surface.ends_with(f.ending)));
    if noun && follows == "って" {
        return false;
    }
    let hiragana = |c: char| ('\u{3041}'..='\u{3096}').contains(&c);
    !edges.iter().filter(|e| common(e)).any(|word| {
        let (from, to) = (word.start as usize, word.end as usize);
        if from == end {
            return noun && to >= end + 3 && to > end + follows.chars().count() && !word.surface.chars().any(hiragana);
        }
        if from >= start || to <= start || to >= end {
            return false;
        }
        match chars[to] {
            'が' | 'は' | 'も' | 'を' | 'に' | 'と' | 'の' | 'で' | 'へ' => {
                to + 1 == end || any(to + 1, end, &|e| e.kinds & (KIND_DICT | KIND_SUDACHI) != 0)
            }
            // a verb's stem, written with its last kana (会い, 食べ)
            'た' => {
                let last = chars[to - 1];
                "いきぎしちにびみりえけげせてねべめれ".contains(last) && word.surface.ends_with(last)
                    && !word.surface.chars().all(hiragana) && any(to, end, &common)
            }
            _ => false,
        }
    })
}

/// `tops` as candidates, best first by their CRF scores (ties keep their order: the top K's, then the paths through
/// English words, then those through the user's words), each marked if its path writes an English word or keys as
/// typed, and if it writes one of the user's words (or its text is one a path through the user's words writes:
/// `user_texts`).
fn rank(conversion: &Conversion, tops: Tops, user_texts: &FxHashSet<String>) -> Vec<Candidate> {
    let measured_count = tops.len();
    rank_with_provenance(conversion, tops, user_texts, measured_count).0
}

fn rank_with_provenance(conversion: &Conversion, tops: Tops, user_texts: &FxHashSet<String>, measured_count: usize) -> (Vec<Candidate>, Vec<bool>) {
    let english = |path: &[u32]| path.iter().any(|&e| conversion.words.get(e as usize) == Some(&true));
    let user = |text: &str, path: &[u32]| {
        path.iter().any(|&e| conversion.user.get(e as usize) == Some(&true)) || user_texts.contains(text)
    };
    let mut candidates: Vec<(Candidate, bool)> = tops
        .into_iter()
        .enumerate()
        .map(|(i, (text, score, path))| {
            let candidate = Candidate {
                user: user(&text, &path), text, score, english: english(&path), path, partial: false, sign: false,
            };
            (candidate, i < measured_count)
        })
        .collect();
    candidates.sort_by(|a, b| b.0.score.total_cmp(&a.0.score)); // stable
    candidates.into_iter().unzip()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::{for_tests, Dictionary};
    use crate::features::EDGE_FEATURES;
    use crate::lexicon::KIND_DICT;

    /// Dictionary words score their length less 1 (less 0.5 per rank), other edges -1; no transitions.
    struct Fake;

    impl Backend for Fake {
        fn rank(&self) -> usize {
            2
        }
        fn bos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn eos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            for (e, f) in inputs.feats.iter().enumerate() {
                let [start, end, kinds, rank, ..]: [i32; EDGE_FEATURES] = *f;
                phi[e] = if kinds as u8 & KIND_DICT != 0 { (end - start) as f32 - 1.0 - 0.5 * rank as f32 } else { -1.0 };
            }
            left.fill(0.0);
            right.fill(0.0);
            Ok(())
        }
    }

    /// Without the signs, which the tests that count or number candidates are not about: what a reading has is the
    /// table's.
    fn no_signs() -> EngineConfig {
        EngineConfig { emoji: signs::Version::NONE, ..EngineConfig::default() }
    }

    fn engine() -> Engine<Fake> {
        engine_with(no_signs()).unwrap()
    }

    fn engine_with(config: EngineConfig) -> Result<Engine<Fake>> {
        engine_over(&[
            ("かんじ", &[("漢字", 1000), ("感じ", 2000)]),
            ("へんかん", &[("変換", 1000), ("返還", 2000)]),
            ("かん", &[("缶", 1000)]),
            ("じへん", &[("事変", 1500)]),
        ], config)
    }

    /// The test engine over this dictionary.
    fn engine_over(entries: &[(&str, &[(&str, i32)])], config: EngineConfig) -> Result<Engine<Fake>> {
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap());
        let chars: Vec<String> = "かんじへ漢字感変換返還缶事".chars().map(String::from).collect();
        Engine::new(lexicon, Vocab::from_chars(&chars), Fake, config)
    }

    #[test]
    fn fused_beam_matches_stable_sort_across_ties() {
        for predecessors in [1, 2, 3, 32] {
            let mut row: Vec<_> = (0..predecessors)
                .flat_map(|p| (0..16).map(move |r| ((p % 3 - r / 5) as f32, p, r)))
                .collect();
            let mut expected = row.clone();
            expected.sort_by(|x, y| y.0.total_cmp(&x.0));
            retain_fused_beam(&mut row, 16);
            assert_eq!(row, &expected[..16]);
        }
    }

    #[test]
    fn the_lattice_reads_extra_letter_names() {
        let engine = engine();
        assert!(engine.lexicon().lattice("アイディ").1.iter().any(|e| e.surface == "D" && (e.start, e.end) == (2, 4)));
    }

    #[test]
    fn candidates_are_the_crfs_best_first() {
        let mut engine = engine();
        let candidates = engine.convert("", "かんじへんかん", 5).unwrap();
        let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts[..2], ["漢字変換", "感じ変換"]);
        assert!(candidates.windows(2).all(|w| w[0].score >= w[1].score), "{candidates:?}");
    }

    fn texts(conversion: &Conversion) -> Vec<(usize, usize, String)> {
        conversion.segments().iter().map(|s| (s.start, s.end, conversion.text(&s.edges))).collect()
    }

    #[test]
    fn a_candidate_splits_into_the_edges_of_its_path() {
        let mut engine = engine();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        assert_eq!(conversion.candidates()[0].text, "漢字変換");
        conversion.split(0).unwrap();
        assert_eq!(texts(&conversion), [(0, 3, "漢字".into()), (3, 7, "変換".into())]);
    }

    #[test]
    fn a_segment_offers_its_spellings_and_takes_one() {
        let mut engine = engine();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        conversion.split(0).unwrap();
        let offered: Vec<String> = engine.segment_candidates(&mut conversion, 0, 5).unwrap().into_iter().map(|c| c.text).collect();
        assert_eq!(offered[..2], ["漢字", "感じ"]);
        assert!(offered.contains(&"缶じ".to_string()));
        conversion.choose(0, 1).unwrap();
        assert_eq!(texts(&conversion), [(0, 3, "感じ".into()), (3, 7, "変換".into())]);
        assert!(conversion.choose(1, 0).is_err(), "segment 1 was offered nothing");
    }

    #[test]
    fn segment_candidates_offer_alternatives_when_engine_beam_is_one() {
        let mut engine = engine_with(EngineConfig { beam: 1, ..no_signs() }).unwrap();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        conversion.split(0).unwrap();
        let offered: Vec<String> = engine.segment_candidates(&mut conversion, 0, 5).unwrap().into_iter().map(|c| c.text).collect();
        assert!(offered.len() > 1);
        assert_eq!(offered[..2], ["漢字", "感じ"]);
    }

    #[test]
    fn segments_take_a_span_as_another_candidate_spells_it() {
        let mut engine = engine();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        conversion.split(0).unwrap();
        let breaks = |segments: &[Segment]| segments.iter().any(|s| s.end == 3);
        let other = (1..conversion.candidates().len())
            .find(|&c| conversion.candidate_segments(c).unwrap().len() > 1)
            .expect("a candidate of more than one edge");
        let theirs = conversion.candidate_segments(other).unwrap();
        // Looking at a candidate starts nothing.
        assert_eq!(texts(&conversion), [(0, 3, "漢字".into()), (3, 7, "変換".into())]);
        // The whole span: their segments.
        conversion.take(0, 1, other).unwrap();
        let spelled: Vec<(usize, usize, String)> = theirs.iter().map(|s| (s.start, s.end, conversion.text(&s.edges))).collect();
        assert_eq!(texts(&conversion), spelled);
        // The first segment of 漢字 | 変換 again: only by a candidate that breaks after かんじ.
        conversion.split(0).unwrap();
        for candidate in 0..conversion.candidates().len() {
            let breaks_there = breaks(&conversion.candidate_segments(candidate).unwrap());
            let mut again = engine.open("", "かんじへんかん", 5).unwrap();
            again.split(0).unwrap();
            assert_eq!(again.take(0, 0, candidate).is_ok(), breaks_there, "candidate {candidate}");
        }
        assert!(conversion.take(1, 0, 0).is_err());
        assert!(conversion.take(0, 2, 0).is_err());
    }

    #[test]
    fn a_number_read_in_english_is_offered_in_digits() {
        let offered = |engine: &mut Engine<Fake>, c: &mut Conversion, index: usize, k: usize| -> Vec<String> {
            engine.segment_candidates(c, index, k).unwrap().into_iter().map(|c| c.text).collect()
        };
        let entries: &[(&str, &[(&str, i32)])] = &[
            ("ふぁいぶ", &[("ファイブ", 1000), ("5", 2000)]), ("ふぃふてぃ", &[("フィフティ", 1000)]),
            ("かんじ", &[("漢字", 1000)]), ("わん", &[("ワン", 1000)]),
        ];
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap());
        let mut engine = Engine::new(lexicon, Vocab::from_chars(&["漢".to_string()]), Fake, EngineConfig::default()).unwrap();
        let mut conversion = engine.open("", "ふぁいぶふぃふてぃかんじ", 5).unwrap();
        let before: Vec<Candidate> = conversion.candidates().to_vec();
        conversion.split(0).unwrap();
        assert_eq!(texts(&conversion).into_iter().map(|t| t.2).collect::<Vec<_>>(), ["ファイブ", "フィフティ", "漢字"]);
        // the lattice's 5 stays where its score puts it, and none is there twice
        let five = offered(&mut engine, &mut conversion, 0, 50);
        assert_eq!(five[0], "ファイブ");
        assert_eq!(five.iter().filter(|t| *t == "5").count(), 1);
        assert!(five.contains(&"５".to_string()));
        // no 50 in the lattice: a new edge, last; chosen and offered again, it is the same
        let fifty = offered(&mut engine, &mut conversion, 1, 50);
        assert_eq!(fifty[fifty.len() - 2..], ["50", "５０"]);
        conversion.choose(1, fifty.len() - 2).unwrap();
        assert_eq!(texts(&conversion)[1].2, "50");
        assert_eq!(offered(&mut engine, &mut conversion, 1, 50).iter().filter(|t| *t == "50").count(), 1);
        assert_eq!(texts(&conversion)[2].2, "漢字");
        assert!(conversion.committed(None).unwrap().iter().all(|c| c.surface != "50"));
        // room for k candidates only, and nothing for other readings; the whole candidates are as they were
        conversion.split(0).unwrap();
        assert_eq!(offered(&mut engine, &mut conversion, 1, 1), ["フィフティ"]);
        assert!(!offered(&mut engine, &mut conversion, 2, 50).iter().any(|t| t.contains("5")));
        assert_eq!(conversion.candidates(), before);
        // a joined span: ふぃふてぃ + わん
        let mut conversion = engine.open("", "ふぃふてぃわん", 5).unwrap();
        conversion.split(0).unwrap();
        assert!(engine.resize(&mut conversion, 0, 2).unwrap());
        assert!(offered(&mut engine, &mut conversion, 0, 50).contains(&"51".to_string()));
    }

    #[test]
    fn the_current_spelling_is_always_offered() {
        let mut engine = engine();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        conversion.split(0).unwrap();
        engine.segment_candidates(&mut conversion, 0, 5).unwrap();
        conversion.choose(0, 1).unwrap();   // 感じ, ranked second
        let offered: Vec<String> = engine.segment_candidates(&mut conversion, 0, 1).unwrap().into_iter().map(|c| c.text).collect();
        assert_eq!(offered, ["感じ"]);
    }

    #[test]
    fn resizing_converts_what_follows_again() {
        let mut engine = engine();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        conversion.split(0).unwrap();
        // Shorter: かん | じへんかん, and the rest becomes 事変 + 缶.
        assert!(engine.resize(&mut conversion, 0, -1).unwrap());
        assert_eq!(texts(&conversion), [(0, 2, "缶".into()), (2, 5, "事変".into()), (5, 7, "缶".into())]);
        // Longer again, past the old end: かんじへ is spelled by two edges, still one segment.
        assert!(engine.resize(&mut conversion, 0, 2).unwrap());
        assert_eq!(texts(&conversion)[0], (0, 4, "漢字へ".into()));
        assert_eq!(conversion.segments().last().unwrap().end, 7);
        // Not past the reading, and never empty.
        let last = conversion.segments().len() - 1;
        assert!(!engine.resize(&mut conversion, last, 1).unwrap());
        assert!(!engine.resize(&mut conversion, 0, -4).unwrap());
    }

    fn english_engine() -> Engine<Fake> {
        let entries: &[(&str, &[(&str, i32)])] = &[("の", &[("の", 1000)]), ("ぎ", &[("技", 3000)])];
        let dictionary = Dictionary::from_bytes(for_tests(entries)).unwrap();
        let path = std::path::Path::new("words.tsv");
        let words = "GitHub\t900\ngithub\t100\nPython\t800\npython\t50\n";
        let text = EnglishLexicon::build_from(words, path, &dictionary).unwrap();
        let english = EnglishLexicon::parse(&text, path).unwrap();
        let chars: Vec<String> = "のぎ技GitHubPython".chars().map(String::from).collect();
        let mut engine = Engine::new(Lexicon::new(dictionary), Vocab::from_chars(&chars), Fake, EngineConfig::default()).unwrap();
        engine.set_english(english);
        engine
    }

    fn open_keys(engine: &mut Engine<Fake>, keys: &str) -> Conversion {
        let chunks = crate::romaji::compose(&keys.chars().collect::<Vec<_>>());
        engine.open_keys("", keys, &chunks, 5).unwrap()
    }

    #[test]
    fn keys_convert_to_english_words() {
        let mut engine = english_engine();
        let conversion = open_keys(&mut engine, "github");
        let github = conversion.candidates().iter().find(|c| c.text == "GitHub").expect("GitHub is a candidate");
        assert!(github.english);
        assert!(conversion.candidates().iter().any(|c| c.text == "github"), "the keys as typed");
        let scores: Vec<f32> = conversion.candidates().iter().map(|c| c.score).collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]), "best first by the CRF: {scores:?}");
    }

    #[test]
    fn a_word_ending_inside_a_chunk_joins_the_reading() {
        // pythonno: py|てょ|ん|お; Python ends inside ん (keys "nn"), and the bridge "の" rejoins the reading.
        let mut engine = english_engine();
        let mut conversion = open_keys(&mut engine, "pythonno");
        let at = conversion.candidates().iter().position(|c| c.text == "Pythonの").expect("Pythonの is a candidate");
        conversion.split(at).unwrap();
        let spans: Vec<(String, (usize, usize))> = conversion.segments().iter()
            .map(|s| (conversion.text(&s.edges), conversion.reading_span(s.start, s.end))).collect();
        assert_eq!(spans, [("Python".to_string(), (0, 5)), ("の".to_string(), (4, 6))]);
    }

    #[test]
    fn typed_parentheses_are_full_width() {
        let mut engine = engine();
        let keys = "kanji(henkan)";
        let chunks = crate::romaji::compose(&keys.chars().collect::<Vec<_>>());
        assert_eq!(reading_of(&chunks), "かんじ（へんかん）");
        let conversion = engine.open_keys("", keys, &chunks, 20).unwrap();
        let texts: Vec<&str> = conversion.candidates().iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&"漢字（変換）"), "{texts:?}");
        assert!(!texts.iter().any(|t| t.contains('(') || t.contains(')')), "{texts:?}");
        // A half-width parenthesis in a reading stays as it is.
        let candidates = engine.convert("", "かんじ(", 20).unwrap();
        assert!(candidates.iter().any(|c| c.text.ends_with('(')));
        let candidates = engine.convert("", "かんじ（", 20).unwrap();
        assert!(candidates.iter().all(|c| !c.text.ends_with('(')));
    }

    /// Fake's scores from an intermediate head (and its table rows seen): the final head adds each edge's mean
    /// coverage, so the test sees what the feedback was given.
    struct SelfConditioned {
        fake: Fake,
        coverage: Vec<f32>,
        positions: usize,
        calls: Vec<&'static str>,
    }

    impl Backend for SelfConditioned {
        fn rank(&self) -> usize {
            2
        }
        fn bos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn eos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            self.calls.push("whole");
            self.fake.pruner(inputs, phi, left, right)
        }
        fn self_conditioned(&self) -> bool {
            true
        }
        fn inter_bos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn inter_eos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn pruner_lower(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            self.calls.push("lower");
            self.positions = inputs.read_tok.len();
            self.fake.pruner(inputs, phi, left, right)
        }
        fn pruner_upper(&mut self, coverage: &[f32], phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            self.calls.push("upper");
            self.coverage = coverage.to_vec();
            let edges = phi.len();
            for (e, p) in phi.iter_mut().enumerate() {
                *p = (0..self.positions).map(|i| coverage[i * edges + e]).sum::<f32>();
            }
            left.fill(0.0);
            right.fill(0.0);
            Ok(())
        }
    }

    #[test]
    fn a_self_conditioned_pruner_gets_the_intermediate_marginals() {
        let entries: &[(&str, &[(&str, i32)])] = &[("かんじ", &[("漢字", 1000), ("感じ", 2000)]), ("かん", &[("缶", 1000)])];
        let dictionary = Dictionary::from_bytes(for_tests(entries)).unwrap();
        let chars: Vec<String> = "かんじ漢字感缶".chars().map(String::from).collect();
        let backend = SelfConditioned { fake: Fake, coverage: vec![], positions: 0, calls: vec![] };
        let mut engine = Engine::new(Lexicon::new(dictionary), Vocab::from_chars(&chars),
                                     backend, EngineConfig::default()).unwrap();
        let conversion = engine.open("", "かんじ", 5).unwrap();
        let backend = engine.backend();
        assert_eq!(backend.calls, ["lower", "upper"]);
        assert_eq!(backend.positions, 3);
        let edges = conversion.surfaces.len();
        // each position's coverage sums to 1 (every path covers it once)
        for i in 0..3 {
            let sum: f32 = backend.coverage[i * edges..(i + 1) * edges].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "position {i}: {sum}");
        }
        // off: one call
        engine.config.self_cond = false;
        engine.backend_mut().calls.clear();
        engine.open("", "かんじ", 5).unwrap();
        assert_eq!(engine.backend().calls, ["whole"]);
    }

    /// Fake backend that records the style buckets passed to it.
    struct Styled {
        fake: Fake,
        reads: bool,
        seen: Vec<Vec<u8>>,
    }

    impl Backend for Styled {
        fn rank(&self) -> usize {
            2
        }
        fn bos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn eos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            self.seen.push(inputs.style.clone());
            self.fake.pruner(inputs, phi, left, right)
        }
        fn reads_style(&self) -> bool {
            self.reads
        }
    }

    #[test]
    fn the_writers_settings_reach_a_pruner_that_reads_them() {
        let entries: &[(&str, &[(&str, i32)])] = &[("さん", &[("三", 1000), ("山", 2000)])];
        let chars: Vec<String> = "さん三山3３".chars().map(String::from).collect();
        let open = |reads: bool| {
            Engine::new(Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap()), Vocab::from_chars(&chars),
                        Styled { fake: Fake, reads, seen: vec![] }, EngineConfig::default()).unwrap()
        };
        let mut engine = open(true);
        engine.open("", "さん", 5).unwrap();
        assert_eq!(engine.backend().seen, [Vec::<u8>::new()], "nothing set: no buckets");
        engine.set_style(Style { numerals: 2, alnum_width: 1, symbol_width: 0, native_counts: 9 });
        assert_eq!(engine.style(), Style { numerals: 2, alnum_width: 1, symbol_width: 0, native_counts: 0 });
        let conversion = engine.open("", "さん", 5).unwrap();
        let seen = engine.backend().seen[1].clone();
        assert_eq!(seen.len(), conversion.surfaces.len() * style::STYLE_AXES);
        let of = |surface: &str| {
            let e = conversion.surfaces.iter().position(|s| s == surface).unwrap_or_else(|| panic!("no {surface}"));
            seen[e * style::STYLE_AXES..(e + 1) * style::STYLE_AXES].to_vec()
        };
        // kanji numerals set: 三 is on the setting's side ((2-1)*2+2), 3 off it ((2-1)*2+1, and half width 1)
        assert_eq!(of("三"), [4, 0, 0, 0]);
        assert_eq!(of("3"), [3, 1, 0, 0]);
        assert_eq!(of("山"), [0, 0, 0, 0]);
        // a pruner that does not read them gets none
        let mut engine = open(false);
        engine.set_style(Style { numerals: 1, ..Style::default() });
        engine.open("", "さん", 5).unwrap();
        assert_eq!(engine.backend().seen, [Vec::<u8>::new()]);
    }

    struct Historied {
        fake: Fake,
        reads: bool,
        seen: Vec<Vec<u8>>,
    }

    impl Backend for Historied {
        fn rank(&self) -> usize {
            2
        }
        fn bos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn eos(&self) -> &[f32] {
            &[0.0, 0.0]
        }
        fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            self.seen.push(inputs.history.clone());
            self.fake.pruner(inputs, phi, left, right)
        }
        fn reads_history(&self) -> bool {
            self.reads
        }
    }

    #[test]
    fn the_input_history_reaches_a_pruner_that_reads_it() {
        let entries: &[(&str, &[(&str, i32)])] = &[("きしゃ", &[("記者", 1000), ("汽車", 2000)])];
        let chars: Vec<String> = "きしゃの記者汽車".chars().map(String::from).collect();
        let open = |reads: bool| {
            Engine::new(Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap()), Vocab::from_chars(&chars),
                        Historied { fake: Fake, reads, seen: vec![] }, EngineConfig::default()).unwrap()
        };
        let mut engine = open(true);
        assert!(engine.reads_history() && engine.input_history_enabled());
        engine.open("", "きしゃ", 5).unwrap();
        assert_eq!(engine.backend().seen, [Vec::<u8>::new()], "nothing recorded: no buckets");
        // one sentence: 汽車 (a noun), then の: the next conversion of きしゃ sees it, 0 sentences ago
        assert!(engine.record_input(&[("きしゃ", "汽車"), ("の", "の")]));
        assert_eq!(engine.input_history().len(), 2, "汽車 and 汽車の");
        let conversion = engine.open("", "きしゃ", 5).unwrap();
        let seen = engine.backend().seen[1].clone();
        assert_eq!(seen.len(), conversion.surfaces.len() * input_history::HISTORY_FEATURES);
        let of = |seen: &[u8], surface: &str| {
            let e = conversion.surfaces.iter().position(|s| s == surface).unwrap_or_else(|| panic!("no {surface}"));
            seen[e * input_history::HISTORY_FEATURES..(e + 1) * input_history::HISTORY_FEATURES].to_vec()
        };
        assert_eq!(of(&seen, "汽車"), [1, 1, 2, 0, 0, 0, 0]);
        assert_eq!(of(&seen, "記者"), [0, 0, 0, 0, 1, 1, 2]);
        // the reading after it agrees in きしゃの
        engine.open("", "きしゃの", 5).unwrap();
        assert_eq!(of(&engine.backend().seen[2], "汽車")[..4], [1, 1, 2, 1]);
        // items given in place of the history's (an evaluation line's)
        engine.set_history_items(Some(vec![input_history::Item {
            reading: "キシャ".into(), surface: "記者".into(), count: 5, age: 40, pos: 1, left: String::new(), right: String::new(),
        }]));
        engine.open("", "きしゃ", 5).unwrap();
        assert_eq!(of(&engine.backend().seen[3], "記者"), [4, 5, 1, 0, 0, 0, 0]);
        engine.set_history_items(None);
        // off: no buckets and nothing recorded; what was recorded is kept
        engine.set_input_history_enabled(false);
        engine.open("", "きしゃ", 5).unwrap();
        assert!(engine.backend().seen[4].is_empty());
        assert!(!engine.record_input(&[("きしゃ", "記者")]));
        assert_eq!((engine.input_history().len(), engine.input_history().sentences()), (2, 1));
        // a pruner that does not read it gets nothing, and nothing is recorded
        let mut engine = open(false);
        assert!(!engine.record_input(&[("きしゃ", "汽車")]));
        assert!(engine.input_history().is_empty());
        engine.set_history_items(Some(vec![input_history::Item {
            reading: "きしゃ".into(), surface: "記者".into(), count: 1, age: 0, pos: 2, left: String::new(), right: String::new(),
        }]));
        engine.open("", "きしゃ", 5).unwrap();
        assert_eq!(engine.backend().seen, [Vec::<u8>::new()]);
    }

    #[test]
    fn half_width_symbols_set_by_the_writer_keep_their_edges() {
        let chars: Vec<String> = "さん三（(！!".chars().map(String::from).collect();
        let open = |reads: bool, symbol_width: u8| {
            let mut engine = Engine::new(Lexicon::new(Dictionary::from_bytes(for_tests(&[])).unwrap()),
                                         Vocab::from_chars(&chars), Styled { fake: Fake, reads, seen: vec![] },
                                         EngineConfig::default()).unwrap();
            engine.set_style(Style { symbol_width, ..Style::default() });
            let surfaces = engine.open("", "（！", 5).unwrap().surfaces;
            (surfaces.iter().any(|s| s == "("), surfaces.iter().any(|s| s == "!"), surfaces.iter().any(|s| s == "（"))
        };
        // （ ） ！ ？ are full-width only by default (full_width_symbols), and under full-width symbols
        assert_eq!(open(true, 0), (false, false, true));
        assert_eq!(open(true, style::FULL), (false, false, true));
        // set half-width, a pruner that reads it gets both widths
        assert_eq!(open(true, style::HALF), (true, true, true));
        // one that does not read the settings keeps the default
        assert_eq!(open(false, style::HALF), (false, false, true));
    }

    #[test]
    fn without_english_words_keys_convert_as_their_reading() {
        let mut engine = engine();
        let chunks = crate::romaji::compose(&"kanji".chars().collect::<Vec<_>>());
        let conversion = engine.open_keys("", "kanji", &chunks, 5).unwrap();
        assert_eq!(conversion.candidates()[0].text, "漢字");
        assert!(engine.open_keys("", "kanj", &chunks, 5).is_err(), "the chunks must cover the keys");
    }

    // ------------------------------------------------------------------------
    // User-registered words (`user_lexicon`)

    use crate::user_lexicon::{Entry, Kind as UserKind, Scoring};

    fn registered(reading: &str, surface: &str, kind: UserKind) -> Entry {
        Entry { reading: reading.into(), surface: surface.into(), kind, count: 0, last_selected: None }
    }

    /// The test engine with these words registered and this scoring.
    fn user_engine(entries: &[Entry], scoring: Scoring) -> Engine<Fake> {
        let mut engine = engine_with(EngineConfig { user: scoring, ..EngineConfig::default() }).unwrap();
        for entry in entries {
            engine.user_lexicon_mut().add(entry.clone()).unwrap();
        }
        engine
    }

    const NO_BONUS: Scoring = Scoring { a: 0.0, b: 0.0, half_life_days: 30.0 };

    #[test]
    fn a_registered_word_is_laid_over_the_lattice_as_a_dictionary_edge_of_rank_0() {
        let engine = user_engine(&[registered("みのきし", "箕岸", UserKind::Surname)], Scoring::default());
        let (reading, edges, user) = engine.user_lattice("みのきしかんじ");
        assert_eq!(reading, "みのきしかんじ");
        let (plain_reading, plain) = engine.lexicon().lattice("ミノキシカンジ");
        assert_eq!(plain_reading, reading);
        // the dictionary's edges first, as they are; then the user's
        assert_eq!(edges[..plain.len()], plain[..]);
        assert_eq!(edges.len(), plain.len() + 1);
        let edge = &edges[plain.len()];
        assert_eq!(*edge, Edge { start: 0, end: 4, surface: "箕岸".into(), kinds: KIND_DICT, mozc_rank: 0,
                                 mozc_cost: UserKind::Surname.mozc_cost(), sudachi_rank: NO_RANK, sudachi_cost: -1 });
        assert_eq!(user.iter().filter(|&&u| u).count(), 1);
        assert!(user[plain.len()]);
        // pruner's inputs see it as a dictionary edge of rank bucket 0 and the kind's cost bucket, with its characters
        let inputs = make_inputs(engine.vocab(), "", &reading, &edges);
        let row = inputs.feats[plain.len()];
        assert_eq!(row, [0, 4, KIND_DICT as i32, 0, 1 + 7218 / 1000, 0, 4]);
        // at every position the reading matches, one edge each; entries in the lexicon's order, then by position
        let mut engine = engine;
        engine.user_lexicon_mut().add(registered("かん", "観", UserKind::Noun)).unwrap();
        let (_, edges, user) = engine.user_lattice("かんみのきしみのきしかん");
        let added: Vec<(u16, u16, &str)> = edges.iter().zip(&user).filter(|(_, &u)| u)
            .map(|(e, _)| (e.start, e.end, e.surface.as_str())).collect();
        assert_eq!(added, [(2, 6, "箕岸"), (6, 10, "箕岸"), (0, 2, "観"), (10, 12, "観")]);
        // nothing registered, or no match: the dictionary's lattice alone
        let (_, edges, user) = engine.user_lattice("じへん");
        assert_eq!(edges, engine.lexicon().lattice("ジヘン").1);
        assert!(user.iter().all(|&u| !u));
        engine.set_user_lexicon(UserLexicon::new());
        let (_, edges, _) = engine.user_lattice("みのきし");
        assert_eq!(edges, engine.lexicon().lattice("ミノキシ").1);
    }

    #[test]
    fn a_registered_surface_the_dictionary_has_gets_rank_0_only() {
        // 感じ is the dictionary's rank 1 for かんじ (cost 2000): registering it moves it to rank 0, adds no edge
        let engine = user_engine(&[registered("かんじ", "感じ", UserKind::Noun)], NO_BONUS);
        let (_, edges, user) = engine.user_lattice("かんじ");
        let (_, plain) = engine.lexicon().lattice("カンジ");
        assert_eq!(edges.len(), plain.len());
        let at = edges.iter().position(|e| e.surface == "感じ").unwrap();
        assert!(user[at] && user.iter().filter(|&&u| u).count() == 1);
        let (mine, theirs) = (&edges[at], &plain[at]);
        assert_eq!((mine.mozc_rank, theirs.mozc_rank), (0, 1));
        assert_eq!((mine.kinds, mine.mozc_cost, mine.sudachi_rank, mine.sudachi_cost),
                   (theirs.kinds, theirs.mozc_cost, theirs.sudachi_rank, theirs.sudachi_cost));
        // Fake scores rank 0 half a point above rank 1: 感じ now ties with 漢字, and the user's path is marked
        let mut engine = engine;
        let candidates = engine.convert("", "かんじ", 5).unwrap();
        let kanji = candidates.iter().find(|c| c.text == "漢字").unwrap();
        let kanji_feel = candidates.iter().find(|c| c.text == "感じ").unwrap();
        assert_eq!(kanji.score, kanji_feel.score);
        assert!(kanji_feel.user && !kanji.user);
    }

    #[test]
    fn an_adjectives_forms_are_the_users_only_where_they_are_surely_the_adjective() {
        let mut engine = engine_over(&[
            ("ちがい", &[("違い", 1107)]), ("どっち", &[("どっち", 2000)]), ("かっ", &[("勝っ", 2000)]), ("た", &[("た", 500)]),
            ("けっち", &[("ケッチ", 9000)]), ("ちがく", &[("地学", 5000)]), ("てすと", &[("テスト", 3000)]), ("てこ", &[("梃子", 5000)]),
            ("あい", &[("会い", 2000)]), ("はか", &[("果か", 2000)]), ("たかっ", &[("たかっ", 1000)]),
        ], EngineConfig::default()).unwrap();
        for (reading, surface) in [("ちがい", "違い"), ("いたい", "イタい"), ("えもい", "エモい")] {
            engine.user_lexicon_mut().add(registered(reading, surface, UserKind::Adjective)).unwrap();
        }
        // the edges of `surface` in the lattice of `reading`: (start, end, the user's)
        let laid = |reading: &str, surface: &str| -> Vec<(u16, u16, bool)> {
            let (_, edges, user) = engine.user_lattice(reading);
            edges.iter().zip(user).filter(|(e, _)| e.surface == surface).map(|(e, u)| (e.start, e.end, u)).collect()
        };
        // before what it goes on with
        assert_eq!(laid("ちがかった", "違かっ"), [(0, 4, true)]);
        assert_eq!(laid("ちがくて", "違く"), [(0, 3, true)]);
        // a word of its own there (地学): an edge like the dictionary's
        assert_eq!(laid("ちがく", "違く"), [(0, 3, false)]);
        assert_eq!(laid("ちがくぶ", "違く"), [(0, 3, false)]);
        // どっち | が | 勝っ | た; but a word rarer than the adjective does not count
        assert_eq!(laid("どっちがかった", "違かっ"), [(2, 6, false)]);
        assert_eq!(laid("けっちがかった", "違かっ"), [(2, 6, true)]);
        // 地学 | テスト, 地学 | って; but て alone, or with a word of two characters, is the adjective's
        assert_eq!(laid("ちがくてすと", "違く"), [(0, 3, false)]);
        assert_eq!(laid("ちがくって", "違く"), [(0, 3, false)]);
        assert_eq!(laid("ちがくてこまる", "違く"), [(0, 3, true)]);
        // no noun reads as えもく
        assert_eq!(laid("えもくてすと", "エモく"), [(0, 3, true)]);
        assert_eq!(laid("えもくって", "エモく"), [(0, 3, true)]);
        // 会い | たかっ | た, a verb and たい; はか is no verb's stem
        assert_eq!(laid("あいたかった", "イタかっ"), [(1, 5, false)]);
        assert_eq!(laid("いたかった", "イタかっ"), [(0, 4, true)]);
        assert_eq!(laid("はいたかった", "イタかっ"), [(1, 5, true)]);
        // the dictionary has 違い first: its edge, as it is
        let (_, edges, user) = engine.user_lattice("ちがい");
        let (_, plain) = engine.lexicon().lattice("チガイ");
        assert_eq!(edges, plain);
        assert!(user.iter().all(|&u| !u));
        // a form committed is a use of the word
        engine.commit("ちがくて", &[segment(0, 3, "違く", false), segment(3, 4, "て", false)], Some(7)).unwrap();
        assert_eq!(engine.user_lexicon().get("ちがい", "違い").unwrap().count, 1);
        assert!(engine.history().get("ちがく", "違く").is_none());
    }

    #[test]
    fn the_order_the_words_are_registered_in_does_not_change_an_adjectives_edge() {
        // どっち is the user's phrase, not the dictionary's: it takes nothing from 違かっ, before it or after
        let words = [registered("どっち", "ドッチ", UserKind::Phrase), registered("ちがい", "違い", UserKind::Adjective),
                     Entry { count: 3, ..registered("ちがかっ", "違かっ", UserKind::Noun) }];
        let laid = |order: [usize; 3]| {
            let engine = user_engine(&order.map(|i| words[i].clone()), Scoring::default());
            let (reading, mut edges) = engine.lexicon().lattice("ドッチガカッタ");
            let (user, bonus) = engine.overlay(&reading, &mut edges);
            let mut laid: Vec<(String, bool, u32)> = edges.iter().zip(user).zip(bonus).filter(|((_, u), _)| *u)
                .map(|((e, u), b)| (e.surface.clone(), u, b.to_bits())).collect();
            laid.sort();
            laid
        };
        let first = laid([0, 1, 2]);
        assert_eq!(first.iter().map(|l| l.0.as_str()).collect::<Vec<_>>(), ["ドッチ", "違かっ"]);
        for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            assert_eq!(laid(order), first, "{order:?}");
        }
    }

    #[test]
    fn the_bonus_is_added_to_pruners_score() {
        // Fake: a dictionary edge of rank 0 scores its length less 1; no transitions, zero bos and eos
        let mut engine = user_engine(&[registered("みのきし", "箕岸", UserKind::Surname), registered("きし", "岸", UserKind::Noun)],
                                     Scoring::default());
        let best = |engine: &mut Engine<Fake>, reading: &str| engine.convert("", reading, 5).unwrap().remove(0);
        let minokishi = best(&mut engine, "みのきし");
        assert_eq!((minokishi.text.as_str(), minokishi.score, minokishi.user), ("箕岸", 3.0 + 4.0, true));
        let kishi = best(&mut engine, "きし");
        assert_eq!((kishi.text.as_str(), kishi.score), ("岸", 1.0 + 2.0), "half of a for a reading of two characters");
        // the history: b x ln(1 + count), halved every 30 days
        let day = 86_400;
        engine.set_user_now(Some(1_000 * day));
        for _ in 0..3 {
            assert!(engine.user_lexicon_mut().record_use("みのきし", "箕岸", 1_000 * day));
        }
        let ln4 = (4f32).ln();
        assert!((best(&mut engine, "みのきし").score - (7.0 + ln4)).abs() < 1e-5);
        engine.set_user_now(Some(1_030 * day));
        assert!((best(&mut engine, "みのきし").score - (7.0 + ln4 / 2.0)).abs() < 1e-5);
        // the settings: a, b off
        engine.set_user_scoring(NO_BONUS);
        assert_eq!(best(&mut engine, "みのきし").score, 3.0);
        assert_eq!(engine.user_scoring(), NO_BONUS);
    }

    #[test]
    fn the_best_paths_through_registered_words_are_always_candidates() {
        // Without a bonus, 幹事 (rank 0) ties with 漢字 and the dictionary's edges come first: not in the top 1
        let mut engine = user_engine(&[registered("かんじ", "幹事", UserKind::Noun)], NO_BONUS);
        let candidates = engine.convert("", "かんじへんかん", 1).unwrap();
        let texts: Vec<(&str, bool)> = candidates.iter().map(|c| (c.text.as_str(), c.user)).collect();
        assert_eq!(texts, [("漢字変換", false), ("幹事変換", true)]);
        assert_eq!(candidates[0].score, candidates[1].score, "a tie keeps the top K first");
        // With the bonus, the registered word leads
        let mut engine = user_engine(&[registered("かんじ", "幹事", UserKind::Noun)], Scoring::default());
        let candidates = engine.convert("", "かんじへんかん", 1).unwrap();
        assert_eq!((candidates[0].text.as_str(), candidates[0].user), ("幹事変換", true));
        assert_eq!(candidates.len(), 1, "the top 1 already goes through it");
        // One path per span, at most four: five spans of registered words give four extra candidates
        let words = [registered("かんじ", "幹事", UserKind::Noun), registered("へんかん", "偏寒", UserKind::Noun),
                     registered("じへん", "字変", UserKind::Noun), registered("かん", "観", UserKind::Noun)];
        let mut engine = user_engine(&words, NO_BONUS);
        let candidates = engine.convert("", "かんじへんかん", 1).unwrap();
        assert_eq!(candidates.len(), 1 + rules::USER_THROUGH, "{candidates:?}");
        assert!(!candidates[0].user && candidates[1..].iter().all(|c| c.user), "{candidates:?}");
        assert!(candidates.windows(2).all(|w| w[0].score >= w[1].score), "best first: {candidates:?}");
        let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&"幹事変換") && texts.contains(&"漢字偏寒"), "{texts:?}");
        // the same reading registered twice: one path for the span
        let twice = [registered("かんじ", "幹事", UserKind::Noun), registered("かんじ", "完治", UserKind::Noun)];
        let mut engine = user_engine(&twice, NO_BONUS);
        let candidates = engine.convert("", "かんじへんかん", 1).unwrap();
        assert_eq!(candidates.len(), 2, "{candidates:?}");
    }

    #[test]
    fn a_span_is_fixed_to_the_registered_word_and_the_rest_converted_again() {
        let words = [registered("かんじ", "幹事", UserKind::Noun), registered("じへん", "字変", UserKind::Noun)];
        let mut engine = user_engine(&words, NO_BONUS);
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        assert_eq!(conversion.candidates()[0].text, "漢字変換");
        let fixed = engine.fix_user_span(&mut conversion, 0, 3).unwrap();
        assert!(!fixed.is_empty() && fixed.iter().all(|c| c.text.starts_with("幹事") && c.user), "{fixed:?}");
        assert_eq!(fixed, conversion.candidates());
        assert_eq!(texts(&conversion), [(0, 3, "幹事".into()), (3, 7, "変換".into())]);
        assert!(fixed.windows(2).all(|w| w[0].score >= w[1].score));
        // edges across the span's ends are dropped: 漢字 (0, 3) cannot cross 2, so 缶 + 字変 + 缶 remains
        let fixed = engine.fix_user_span(&mut conversion, 2, 5).unwrap();
        assert_eq!(fixed[0].text, "缶字変缶");
        assert!(fixed.iter().all(|c| c.user && c.text.contains("字変") && !c.text.contains("漢字")), "{fixed:?}");
        assert_eq!(texts(&conversion), [(0, 2, "缶".into()), (2, 5, "字変".into()), (5, 7, "缶".into())]);
        // no registered word there, or a span past the reading: an error, and nothing changes
        assert!(engine.fix_user_span(&mut conversion, 3, 7).is_err());
        assert!(engine.fix_user_span(&mut conversion, 0, 2).is_err());
        assert!(engine.fix_user_span(&mut conversion, 3, 3).is_err());
        assert!(engine.fix_user_span(&mut conversion, 5, 8).is_err());
        assert_eq!(texts(&conversion)[1], (2, 5, "字変".into()));
        // the candidates offered for a segment afterwards come from the fixed segments
        let offered: Vec<String> = engine.segment_candidates(&mut conversion, 0, 5).unwrap().into_iter().map(|c| c.text).collect();
        assert_eq!(offered[0], "缶");
    }

    #[test]
    fn a_registered_spelling_lies_over_the_english_words() {
        let mut engine = english_engine();
        engine.user_lexicon_mut().add(registered("github", "ギットハブ", UserKind::Product)).unwrap();
        // "no" is の, a Japanese word, and too short for the list: the user's spelling is written all the same
        engine.user_lexicon_mut().add(registered("no", "NO", UserKind::Product)).unwrap();
        let conversion = open_keys(&mut engine, "github");
        let mine = conversion.candidates().iter().find(|c| c.text == "ギットハブ").expect("the registered spelling");
        assert!(mine.user && mine.english);
        let listed = conversion.candidates().iter().find(|c| c.text == "GitHub").expect("the list's word too");
        assert!(!listed.user && listed.english);
        assert!(mine.score > listed.score, "the bonus: {mine:?} {listed:?}");
        let conversion = open_keys(&mut engine, "no");
        let no = conversion.candidates().iter().find(|c| c.text == "NO").expect("NO over の");
        assert!(no.user);
        assert!(conversion.candidates().iter().any(|c| c.text == "の"));
        // a reading of kana is laid over the dictionary in a conversion of keys too
        engine.user_lexicon_mut().add(registered("のぎ", "野木", UserKind::Place)).unwrap();
        let conversion = open_keys(&mut engine, "nogi");
        let nogi = conversion.candidates().iter().find(|c| c.text == "野木").expect("野木");
        assert!(nogi.user && !nogi.english);
    }

    // ------------------------------------------------------------------------
    // Confirmed commit history (`history`)

    fn segment(start: usize, end: usize, surface: &str, chosen: bool) -> Committed {
        Committed { start, end, surface: surface.into(), chosen }
    }

    fn summary(candidates: &[Candidate]) -> Vec<(String, f32, Vec<u32>, bool)> {
        candidates.iter().map(|c| (c.text.clone(), c.score, c.path.clone(), c.user)).collect()
    }

    #[test]
    fn a_committed_spelling_leads_the_next_conversions_of_its_reading() {
        let mut engine = engine();
        // weak weights without the context's first (the same phrase typed again weighs more: below)
        let weak = HistoryScoring { word: 0.7, mixed: 0.3, context: 0.0, ..HistoryScoring::default() };
        engine.set_history_scoring(weak);
        engine.set_user_now(Some(1_000));
        let plain = engine.convert("", "かんじへんかん", 5).unwrap();
        let unrelated = engine.convert("", "へんかん", 5).unwrap();
        assert_eq!(plain[0].text, "漢字変換");
        // 感じ (rank 1) chosen over 漢字 once: a bonus, not yet enough against rank 0
        engine.commit("かんじ", &[segment(0, 3, "感じ", true)], None).unwrap();
        let once = engine.convert("", "かんじ", 5).unwrap();
        assert_eq!(once[0].text, "漢字");
        // 感じ gets the weak part, 漢字 (another kanji spelling) loses the rest: 0.7 ln 2 apart, under 0.5 ... just
        let scoring = engine.history_scoring();
        let factor = engine.history().bonus(engine.history().get("かんじ", "感じ").unwrap(), &scoring, 1_000) / scoring.word;
        let feel = once.iter().find(|c| c.text == "感じ").unwrap();
        let kanji = once.iter().find(|c| c.text == "漢字").unwrap();
        assert!((feel.score - (1.5 + scoring.mixed * factor)).abs() < 1e-6, "{feel:?}");
        assert!((kanji.score - (2.0 - (scoring.word - scoring.mixed) * factor)).abs() < 1e-6, "{kanji:?}");
        // twice: it leads, in this reading and wherever the reading recurs
        engine.commit("かんじ", &[segment(0, 3, "感じ", true)], None).unwrap();
        assert_eq!(engine.convert("", "かんじ", 5).unwrap()[0].text, "感じ");
        assert_eq!(engine.convert("", "かんじへんかん", 5).unwrap()[0].text, "感じ変換");
        // a reading with nothing learned converts exactly as before
        assert_eq!(summary(&engine.convert("", "へんかん", 5).unwrap()), summary(&unrelated));
        // the history off, or cleared: as before
        engine.set_history_scoring(HistoryScoring::OFF);
        assert_eq!(summary(&engine.convert("", "かんじへんかん", 5).unwrap()), summary(&plain));
        engine.set_history_scoring(HistoryScoring { context: 2.0, ..weak });
        engine.history_mut().clear();
        assert_eq!(summary(&engine.convert("", "かんじへんかん", 5).unwrap()), summary(&plain));
        // with the context's weight, once is enough for the same reading typed again (^ かんじ $), and the bonus
        // is smaller where the reading around it differs
        engine.commit("かんじ", &[segment(0, 3, "感じ", true)], None).unwrap();
        assert_eq!(engine.convert("", "かんじ", 5).unwrap()[0].text, "感じ");
        let bonus_of = |engine: &Engine<Fake>, reading: &str| {
            let (_, edges, bonus) = engine.history_bonuses(reading);
            edges.iter().zip(&bonus).find(|(e, _)| e.surface == "感じ" && e.start == 0).map(|(_, &b)| b).unwrap()
        };
        let (alone, longer) = (bonus_of(&engine, "かんじ"), bonus_of(&engine, "かんじへんかん"));
        let scoring = engine.history_scoring();
        assert!((alone / longer - (1.0 + scoring.context * 2.0 / 6.0) / (1.0 + scoring.context / 6.0)).abs() < 1e-5);
    }

    #[test]
    fn a_conversion_says_what_its_commit_teaches() {
        let mut engine = engine();
        let mut conversion = engine.open("", "かんじへんかん", 5).unwrap();
        // as offered: nothing chosen
        let offered = conversion.committed(None).unwrap();
        assert_eq!(offered, [segment(0, 3, "漢字", false), segment(3, 7, "変換", false)]);
        // another whole candidate: chosen where it spells a span otherwise
        let other = conversion.candidates().iter().position(|c| c.text == "感じ変換").unwrap();
        assert_eq!(conversion.committed(Some(other)).unwrap(), [segment(0, 3, "感じ", true), segment(3, 7, "変換", false)]);
        // a segment edited: chosen there only
        conversion.split(0).unwrap();
        engine.segment_candidates(&mut conversion, 1, 5).unwrap();
        conversion.choose(1, 1).unwrap();
        assert_eq!(conversion.committed(None).unwrap(), [segment(0, 3, "漢字", false), segment(3, 7, "返還", true)]);
        assert!(conversion.committed(Some(99)).is_err());
        // committing it: 返還 is learned as chosen, 漢字 as kept
        let segments = conversion.committed(None).unwrap();
        engine.commit("かんじへんかん", &segments, Some(5)).unwrap();
        let learned: Vec<(&str, &str, u32, u32)> = engine.history().items().iter()
            .map(|i| (i.reading.as_str(), i.surface.as_str(), i.count, i.chosen)).collect();
        assert_eq!(learned, [("かんじ", "漢字", 1, 0), ("へんかん", "返還", 1, 1)]);
    }

    #[test]
    fn a_registered_word_committed_counts_as_its_use() {
        let mut engine = user_engine(&[registered("かんじ", "幹事", UserKind::Noun)], Scoring::default());
        engine.commit("かんじへんかん", &[segment(0, 3, "幹事", false), segment(3, 7, "変換", false)], Some(7)).unwrap();
        let word = engine.user_lexicon().get("かんじ", "幹事").unwrap();
        assert_eq!((word.count, word.last_selected), (1, Some(7)));
        assert!(engine.history().get("かんじ", "幹事").is_none(), "not learned twice");
        assert!(engine.history().get("へんかん", "変換").is_some());
    }

    #[test]
    fn the_users_width_decides_between_the_widths() {
        let mut engine = engine();
        // Fake scores every number edge -1: 23, ２３ and 二十三 tie
        let texts = |engine: &mut Engine<Fake>| -> Vec<String> {
            engine.convert("", "にじゅうさん", 5).unwrap().into_iter().map(|c| c.text).collect()
        };
        let auto = texts(&mut engine);
        assert!(auto.contains(&"23".to_string()) && auto.contains(&"２３".to_string()), "{auto:?}");
        engine.set_char_width(CharWidth::Full);
        assert_eq!(texts(&mut engine)[0], "２３");
        engine.set_char_width(CharWidth::Half);
        assert_eq!(texts(&mut engine)[0], "23");
        engine.set_char_width(CharWidth::Auto);
        assert_eq!(texts(&mut engine), auto);
        // the history learns a number's format before its counter
        let mut engine = self::engine();
        let before = texts(&mut engine);
        engine.commit("にじゅうさん", &[segment(0, 6, "二十三", true)], Some(0)).unwrap();
        engine.set_user_now(Some(0));
        let after = texts(&mut engine);
        assert_eq!(after[0], "二十三", "{before:?} -> {after:?}");
    }

    #[test]
    fn segment_candidates_exhaust_all_lattice_homophones_beyond_beam() {
        // 30 homophones on one reading — far more than the default beam of 16 — must all be offered.
        let homophones: Vec<(String, i32)> = (0..30).map(|i| (format!("語{i:02}"), 1000 + i * 10)).collect();
        let refs: Vec<(&str, i32)> = homophones.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let entries: &[(&str, &[(&str, i32)])] = &[("こうしょう", &refs)];
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap());
        let mut engine = Engine::new(
            lexicon,
            Vocab::from_chars(&["こ".to_string(), "語".to_string()]),
            Fake,
            EngineConfig { beam: 1, ..no_signs() },
        )
        .unwrap();
        let mut conversion = engine.open("", "こうしょう", 5).unwrap();
        conversion.split(0).unwrap();
        // k == 0 returns all lattice candidates without truncation.
        let offered: Vec<String> = engine
            .segment_candidates(&mut conversion, 0, 0)
            .unwrap()
            .into_iter()
            .map(|c| c.text)
            .collect();
        for (surface, _) in &homophones {
            assert!(offered.contains(surface), "missing homophone {surface} in {offered:?}");
        }
        // Selecting the lowest-ranked homophone succeeds.
        let last_idx = offered.iter().position(|t| t == "語29").unwrap();
        conversion.choose(0, last_idx).unwrap();
        assert_eq!(texts(&conversion), [(0, 5, "語29".into())]);
    }

    #[test]
    fn segment_and_span_candidates_use_apple_style_prefix_splitting_and_clean_ranking() {
        // "なるほど" (4 chars) with full 4-char words AND natural 2+2 split ("なる" + "ほど") PLUS 1-char "な":
        // Full-span 4-char words come first (partial == false), keeping #1 context-best first and sorting 2nd+
        // lexicographically; prefix words follow strictly longest-first (3 -> 2 -> 1) and lexicographically within
        // each reading length (partial == true), without enumerating all Cartesian combinations.
        let entries: &[(&str, &[(&str, i32)])] = &[
            ("なるほど", &[("なるほど", 1000), ("鳴る程", 1200), ("成程", 1500), ("成る程", 2000)]),
            ("なるほ", &[("鳴穂", 2000)]),
            ("なる", &[("なる", 1000), ("鳴る", 1200), ("成る", 1500)]),
            ("ほど", &[("ほど", 1000), ("程", 1500), ("保土", 2500)]),
            ("な", &[("名", 1000)]),
        ];
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap());
        let mut engine = Engine::new(
            lexicon,
            Vocab::from_chars(&["な".to_string(), "成".to_string()]),
            Fake,
            EngineConfig { beam: 1, ..no_signs() },
        )
        .unwrap();
        let mut conversion = engine.open("", "なるほど", 5).unwrap();
        conversion.split(0).unwrap();
        assert_eq!(texts(&conversion), [(0, 4, "なるほど".into())]);

        let offered = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        let full_texts: Vec<&str> = offered.iter().filter(|c| !c.partial).map(|c| c.text.as_str()).collect();
        let prefix_texts: Vec<&str> = offered.iter().filter(|c| c.partial).map(|c| c.text.as_str()).collect();

        // Top-1 stays first ("なるほど"), then remaining 4-char words in strict string lexicographical order.
        assert_eq!(full_texts[0], "なるほど");
        let non_kana_tail: Vec<&str> = full_texts[1..]
            .iter()
            .copied()
            .filter(|t| *t != "ナルホド")
            .collect();
        assert!(
            non_kana_tail.windows(2).all(|w| w[0] < w[1]),
            "expected lexicographical order after #1: {non_kana_tail:?}"
        );
        for expected in ["成る程", "成程", "鳴る程"] {
            assert!(non_kana_tail.contains(&expected), "missing {expected} in {non_kana_tail:?}");
        }
        assert!(!full_texts.contains(&"鳴る保土"), "should not dump Cartesian pairs: {full_texts:?}");
        // Prefix words are ordered strictly longest reading span first (3 -> 2 -> 1), and lexicographically within
        // each reading length (なる < 成る < 鳴る even though 鳴る has lower dictionary cost than 成る).
        assert_eq!(prefix_texts, ["鳴穂", "なる", "成る", "鳴る", "名"]);

        // Selecting each full-span candidate and re-offering must preserve the exact candidate order & indices
        // (regression test against 1<->2 alternation / index-shift skipping).
        let expected_texts: Vec<String> = offered.iter().map(|c| c.text.clone()).collect();
        for (idx, cand) in offered.iter().enumerate().filter(|(_, c)| !c.partial) {
            conversion.choose_span(0, 0, idx).unwrap();
            assert_eq!(texts(&conversion), [(0, 4, cand.text.clone())]);
            let reoffered: Vec<String> = engine
                .segment_candidates(&mut conversion, 0, 0)
                .unwrap()
                .into_iter()
                .map(|c| c.text)
                .collect();
            assert_eq!(reoffered, expected_texts, "order shifted after choosing idx {idx} ({})", cand.text);
        }
        // Reset back to #0 ("なるほど") before testing partial prefix preview/narrowing.
        conversion.choose_span(0, 0, 0).unwrap();

        // Choosing partial prefix "成る" splits into [0..2 成る, 2..4 ほど] and keeps the offer alive on 0..=1.
        let naru_idx = offered.iter().position(|c| c.partial && c.text == "成る").unwrap();
        conversion.choose_span(0, 0, naru_idx).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "成る".into()), (2, 4, "ほど".into())]);

        // Previewing another partial prefix "鳴る" in the same list updates 0..=1 cleanly.
        let naku_idx = offered.iter().position(|c| c.partial && c.text == "鳴る").unwrap();
        conversion.choose_span(0, 1, naku_idx).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "鳴る".into()), (2, 4, "ほど".into())]);

        // Returning to full-span "成る程" collapses back to a single 0..4 segment.
        let full_idx = offered.iter().position(|c| !c.partial && c.text == "成る程").unwrap();
        conversion.choose_span(0, 1, full_idx).unwrap();
        assert_eq!(texts(&conversion), [(0, 4, "成る程".into())]);

        // Re-pick "なる", then advance to segment 1 ("ほど") and pick "程" -> progressive narrowing!
        let hira_naru = offered.iter().position(|c| c.partial && c.text == "なる").unwrap();
        conversion.choose_span(0, 0, hira_naru).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "なる".into()), (2, 4, "ほど".into())]);
        let tail_offered = engine.segment_candidates(&mut conversion, 1, 0).unwrap();
        let hodo_kanji = tail_offered.iter().position(|c| !c.partial && c.text == "程").unwrap();
        conversion.choose(1, hodo_kanji).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "なる".into()), (2, 4, "程".into())]);
    }

    /// Entries with few of the kanji of `single_kanji`'s table for their readings: 防 and 某 of ぼう, 鷹 only of たか.
    const FEW_KANJI: &[(&str, &[(&str, i32)])] = &[
        ("ぼう", &[("防", 1000), ("帽子", 1500), ("某", 2000)]),
        ("ぼ", &[("簿", 1000)]),
        ("う", &[("鵜", 1000)]),
        ("たか", &[("鷹", 1000)]),
        ("たかの", &[("高野", 1000)]),
        ("かんじ", &[("漢字", 1000)]),
    ];

    #[test]
    fn single_kanji_the_lattice_lacks_follow_its_candidates() {
        let mut engine = engine_over(FEW_KANJI, no_signs()).unwrap();
        let mut conversion = engine.open("", "ぼう", 5).unwrap();
        let whole: Vec<Candidate> = conversion.candidates().to_vec();
        let edges = conversion.surfaces.len();
        conversion.split(0).unwrap();
        let offered = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        let all: Vec<String> = offered.iter().map(|c| c.text.clone()).collect();
        let at = |text: &str| all.iter().position(|t| t == text).unwrap_or_else(|| panic!("no {text} in {all:?}"));
        // The lattice's as ever, then the kanji in the table's order without those two again, then the prefixes.
        let words = offered.iter().take_while(|c| !c.path.is_empty()).count();
        assert_eq!(all[..3], ["防", "帽子", "某"]);
        assert!(words > 3 && at("ぼう") < words && at("ボウ") < words);
        let table: Vec<String> = single_kanji::kanji("ぼう").filter(|c| !"防某".contains(*c)).map(String::from).collect();
        let end = words + table.len();
        assert_eq!(all[words..end], table);
        assert!(table.contains(&"望".to_string()));
        assert_eq!(all[end..], ["簿"]);
        assert!(offered[end].partial && offered[..end].iter().all(|c| !c.partial));
        // Far below the rest, and nothing of the conversion has changed.
        let lowest = offered[..words].iter().map(|c| c.score).reduce(f32::min).unwrap();
        assert!(offered[words..end].iter().all(|c| c.score == lowest - EXTRA_MARGIN && c.path.is_empty()));
        assert_eq!(conversion.surfaces.len(), edges, "offered only: no edges");
        assert_eq!(conversion.candidates(), whole);

        // Chosen: the list stays as it was, whichever is chosen after it, and the history learns nothing of it.
        for text in ["望", "棒", "望", "某", "望"] {
            conversion.choose(0, at(text)).unwrap();
            assert_eq!(texts(&conversion), [(0, 2, text.into())]);
            let again = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
            assert_eq!(again.iter().map(|c| &c.text).collect::<Vec<_>>(), all.iter().collect::<Vec<_>>(), "after {text}");
        }
        assert_eq!(conversion.surfaces.len(), edges + 2, "one edge for 望 and one for 棒");
        assert_eq!(conversion.committed(None).unwrap(), []);
        assert_eq!(conversion.candidates(), whole);
        // A prefix and back: ぼ | う, then the whole again.
        engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        conversion.choose_span(0, 0, at("簿")).unwrap();
        assert_eq!(conversion.segments().len(), 2);
        conversion.choose_span(0, 1, at("望")).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "望".into())]);
    }

    #[test]
    fn k_bounds_the_single_kanji_too() {
        let mut engine = engine_over(FEW_KANJI, no_signs()).unwrap();
        let mut conversion = engine.open("", "ぼう", 5).unwrap();
        conversion.split(0).unwrap();
        let mut offered = |conversion: &mut Conversion, k: usize| engine.segment_candidates(conversion, 0, k).unwrap();
        let all = offered(&mut conversion, 0);
        let words = all.iter().take_while(|c| !c.path.is_empty()).count();
        // As many as there is room for after the others, and none in place of one of them.
        for k in 1..=all.len() {
            let some = offered(&mut conversion, k);
            assert_eq!(some.len(), k);
            assert_eq!(some.iter().filter(|c| c.path.is_empty()).count(), k.saturating_sub(words).min(all.len() - words - 1), "{k}");
        }
        assert_eq!(offered(&mut conversion, words + 3), all[..words + 3]);
        // The current spelling is among them, once, however few they are.
        offered(&mut conversion, 0);
        conversion.choose(0, all.iter().position(|c| c.text == "望").unwrap()).unwrap();
        for k in 1..=all.len() {
            let some = offered(&mut conversion, k);
            assert_eq!(some.len(), k);
            assert_eq!(some.iter().filter(|c| c.text == "望").count(), 1, "{k}");
            assert!(k == 1 || some[0].text == "防", "{k}");
        }
        assert_eq!(offered(&mut conversion, all.len()), all);
    }

    #[test]
    fn single_kanji_stay_out_of_what_is_converted_again() {
        let mut engine = engine_over(FEW_KANJI, no_signs()).unwrap();
        let open = |engine: &mut Engine<Fake>| {
            let mut conversion = engine.open("", "かんじぼうかんじ", 5).unwrap();
            conversion.split(0).unwrap();
            assert_eq!(texts(&conversion).iter().map(|t| t.2.as_str()).collect::<Vec<_>>(), ["漢字", "防", "漢字"]);
            conversion
        };
        let list = |engine: &mut Engine<Fake>, c: &mut Conversion, first: usize, last: usize| -> Vec<String> {
            engine.span_candidates(c, first, last, 0).unwrap().into_iter().map(|c| c.text).collect()
        };
        let (mut plain, mut conversion) = (open(&mut engine), open(&mut engine));
        let at = list(&mut engine, &mut conversion, 1, 1).iter().position(|t| t == "望").unwrap();
        conversion.choose(1, at).unwrap();
        assert_eq!(conversion.text(&conversion.segments()[1].edges), "望");
        // The neighbours' candidates are the same, and the span over it has only its current spelling more.
        assert_eq!(list(&mut engine, &mut conversion, 0, 0), list(&mut engine, &mut plain, 0, 0));
        assert_eq!(list(&mut engine, &mut conversion, 2, 2), list(&mut engine, &mut plain, 2, 2));
        let mut over = list(&mut engine, &mut conversion, 1, 2);
        let current = over.iter().position(|t| t == "望漢字").unwrap();
        over.remove(current);
        assert_eq!(over, list(&mut engine, &mut plain, 1, 2));
        // Resizing around it converts as if it had never been chosen.
        for (index, delta) in [(0, 1), (0, -1)] {
            assert!(engine.resize(&mut conversion, index, delta).unwrap());
            assert!(engine.resize(&mut plain, index, delta).unwrap());
            assert_eq!(texts(&conversion), texts(&plain));
        }
    }

    #[test]
    fn a_single_kanji_chosen_is_the_same_whatever_was_chosen_before() {
        let mut engine = engine_over(FEW_KANJI, no_signs()).unwrap();
        let choose = |engine: &mut Engine<Fake>, spellings: &[&str]| {
            let mut conversion = engine.open("", "かんじぼうかんじ", 5).unwrap();
            conversion.split(0).unwrap();
            for spelling in spellings {
                let offered = engine.segment_candidates(&mut conversion, 1, 0).unwrap();
                conversion.choose(1, offered.iter().position(|c| c.text == *spelling).unwrap()).unwrap();
            }
            let &[edge] = &conversion.segments()[1].edges[..] else { panic!("one edge") };
            (conversion.phi[edge as usize], conversion.left_row(edge), conversion.right_row(edge))
        };
        let direct = choose(&mut engine, &["望"]);
        assert_eq!(choose(&mut engine, &["某", "望"]), direct);
        assert_eq!(choose(&mut engine, &["ボウ", "棒", "望"]), direct);
        assert_eq!(choose(&mut engine, &["望", "某", "望"]), direct);
        assert_ne!(choose(&mut engine, &["某"]).0, choose(&mut engine, &["防"]).0, "(those do differ)");
    }

    #[test]
    fn a_prefix_spelled_as_a_single_kanji_stays() {
        assert!(single_kanji::kanji("たかの").any(|c| c == '鷹'));
        let mut engine = engine_over(FEW_KANJI, no_signs()).unwrap();
        let mut conversion = engine.open("", "たかの", 5).unwrap();
        conversion.split(0).unwrap();
        assert_eq!(texts(&conversion), [(0, 3, "高野".into())]);
        let offered = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        let hawks: Vec<usize> = (0..offered.len()).filter(|&i| offered[i].text == "鷹").collect();
        assert_eq!(hawks.iter().map(|&i| offered[i].partial).collect::<Vec<_>>(), [false, true]);
        conversion.choose(0, hawks[0]).unwrap();
        assert_eq!(texts(&conversion), [(0, 3, "鷹".into())]);
        engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        conversion.choose(0, hawks[1]).unwrap();
        assert_eq!(texts(&conversion)[0], (0, 2, "鷹".into()));
        assert_eq!(conversion.segments().len(), 2, "たか | の");
    }

    /// `Fake`, reading the input history (and scoring as if there were none).
    struct FakeReader(Fake);

    impl Backend for FakeReader {
        fn rank(&self) -> usize {
            self.0.rank()
        }
        fn bos(&self) -> &[f32] {
            self.0.bos()
        }
        fn eos(&self) -> &[f32] {
            self.0.eos()
        }
        fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            self.0.pruner(inputs, phi, left, right)
        }
        fn reads_history(&self) -> bool {
            true
        }
    }

    #[test]
    fn single_kanji_typed_before_go_before_the_words() {
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(FEW_KANJI)).unwrap());
        let mut engine = Engine::new(lexicon, Vocab::from_chars(&["防".to_string()]), FakeReader(Fake), no_signs()).unwrap();
        let offered = |engine: &mut Engine<FakeReader>| -> Vec<String> {
            let mut conversion = engine.open("", "ぼう", 5).unwrap();
            conversion.split(0).unwrap();
            engine.segment_candidates(&mut conversion, 0, 0).unwrap().into_iter().map(|c| c.text).collect()
        };
        let before = offered(&mut engine);
        assert_eq!(before[..3], ["防", "帽子", "某"]);
        assert!(engine.record_input(&[("ぼう", "望")]));
        assert!(engine.record_input(&[("ぼう", "棒"), ("かんじ", "漢字")]));
        assert!(engine.record_input(&[("ぼう", "某")]));
        let after = offered(&mut engine);
        assert_eq!(after[..5], ["防", "棒", "望", "帽子", "某"], "the latest first, after the top");
        assert!(engine.record_input(&[("ぼう", "望")]));
        let again = offered(&mut engine);
        assert_eq!(again[..5], ["防", "望", "棒", "帽子", "某"], "the latest, not the last added");
        // Only their places have changed.
        let sorted = |mut list: Vec<String>| {
            list.sort();
            list
        };
        assert_eq!(sorted(after), sorted(before.clone()));
        // With a limit too, whichever of them the segment is spelled as.
        let mut conversion = engine.open("", "ぼう", 5).unwrap();
        conversion.split(0).unwrap();
        let all = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        let words = all.iter().filter(|c| !c.path.is_empty() && !c.partial).count();
        conversion.choose(0, all.iter().position(|c| c.text == "棒").unwrap()).unwrap();
        let mut limited = |k: usize| -> Vec<String> {
            engine.segment_candidates(&mut conversion, 0, k).unwrap().into_iter().map(|c| c.text).collect()
        };
        assert_eq!(limited(1), ["棒"]);
        assert_eq!(limited(3)[..2], ["防", "棒"]);
        assert_eq!(limited(words + 1)[..3], ["防", "棒", "帽子"]);
        assert_eq!(limited(words + 2)[..4], ["防", "望", "棒", "帽子"]);
        engine.set_input_history_enabled(false);
        assert_eq!(offered(&mut engine), before, "the history is off");
    }

    /// Entries for readings with signs: すし with several words, and どうぶつ, which has more than go before the words.
    const WITH_SIGNS: &[(&str, &[(&str, i32)])] = &[
        ("すし", &[("寿司", 1000), ("鮨", 2000), ("寿し", 3000)]),
        ("す", &[("酢", 1000)]),
        ("し", &[("死", 1000)]),
        ("どうぶつ", &[("動物", 1000), ("同物", 2000)]),
        ("たべる", &[("食べる", 1000)]),
    ];

    fn offered_by<B: Backend>(engine: &mut Engine<B>, reading: &str, k: usize) -> Vec<Candidate> {
        let mut conversion = engine.open("", reading, 5).unwrap();
        conversion.split(0).unwrap();
        let last = conversion.segments().len() - 1;
        engine.span_candidates(&mut conversion, 0, last, k).unwrap()
    }

    fn spelled(candidates: &[Candidate]) -> Vec<&str> {
        candidates.iter().map(|c| c.text.as_str()).collect()
    }

    #[test]
    fn signs_follow_the_first_candidate() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        let mut conversion = engine.open("", "すしたべる", 5).unwrap();
        let whole: Vec<Candidate> = conversion.candidates().to_vec();
        assert!(whole.iter().all(|c| !c.sign && !c.text.contains('🍣')));
        conversion.split(0).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "寿司".into()), (2, 5, "食べる".into())]);
        let offered = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        let signs: Vec<&str> = signs::signs("寿司", signs::Version::ALL).collect();
        assert_eq!(signs[0], "🍣");
        let end = 1 + signs.len();
        assert_eq!(offered[0].text, "寿司");
        assert_eq!(spelled(&offered[1..end]), signs);
        let words = spelled(&offered[end..]);
        assert!(["寿し", "鮨", "すし"].iter().all(|word| words.contains(word)), "the other words as ever: {words:?}");
        assert!(offered.iter().enumerate().all(|(i, c)| c.sign == (1..end).contains(&i)));
        let lowest = offered.iter().filter(|c| !c.partial && !c.path.is_empty()).map(|c| c.score).reduce(f32::min).unwrap();
        assert!(offered[1..end].iter().all(|c| c.score == lowest - EXTRA_MARGIN && c.path.is_empty() && !c.user));

        // Chosen, it is the segment's spelling, and nothing else changes.
        let at = offered.iter().position(|c| c.text == "🍣").unwrap();
        conversion.choose(0, at).unwrap();
        assert_eq!(texts(&conversion), [(0, 2, "🍣".into()), (2, 5, "食べる".into())]);
        assert_eq!(engine.segment_candidates(&mut conversion, 0, 0).unwrap(), offered);
        assert_eq!(conversion.candidates(), whole);
        let taught: Vec<String> = conversion.committed(None).unwrap().into_iter().map(|c| c.surface).collect();
        assert_eq!(taught, ["食べる"], "the history learns nothing of a sign");
        // Resizing around it converts as if it had never been chosen.
        assert!(engine.resize(&mut conversion, 0, -1).unwrap());
        assert_eq!(texts(&conversion)[0], (0, 1, "酢".into()));
        assert!(texts(&conversion).iter().all(|(_, _, text)| !text.contains('🍣')));
    }

    #[test]
    fn many_signs_do_not_hide_the_words() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        let offered = offered_by(&mut engine, "どうぶつ", 0);
        let signs: Vec<&str> = signs::signs("動物", signs::Version::ALL).collect();
        assert!(signs.len() > SIGNS_BEFORE_WORDS + 5);
        let (first, rest) = signs.split_at(SIGNS_BEFORE_WORDS);
        assert_eq!(spelled(&offered[..1 + first.len()]), [&["動物"], first].concat());
        let after = offered.iter().position(|c| c.text == rest[0]).unwrap();
        assert_eq!(spelled(&offered[after..after + rest.len()]), rest);
        let words = &offered[1 + first.len()..after];
        assert!(words.iter().all(|c| !c.sign && !c.partial) && spelled(words).contains(&"同物"));
    }

    #[test]
    fn k_bounds_the_signs_too() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        let all = offered_by(&mut engine, "すし", 0);
        let words = all.iter().filter(|c| !c.path.is_empty() && !c.partial).count();
        let signs = all.iter().filter(|c| c.sign).count();
        for k in 1..=all.len() {
            let some = offered_by(&mut engine, "すし", k);
            assert_eq!(some.len(), k);
            assert_eq!(some[0].text, "寿司");
            let shown = some.iter().filter(|c| c.sign).count();
            assert_eq!(shown, (k / 3).max(k.saturating_sub(words)).min(signs), "a third, or the room the words leave: {k}");
            assert!(shown == 0 || some[1].text == "🍣");
        }
    }

    #[test]
    fn emoji_newer_than_the_systems_are_left_out() {
        let newest = signs::Version(0, 6);
        let mut engine = engine_over(WITH_SIGNS, EngineConfig { emoji: newest, ..EngineConfig::default() }).unwrap();
        assert_eq!(engine.emoji(), newest);
        let old: Vec<String> = offered_by(&mut engine, "どうぶつ", 0).into_iter().filter(|c| c.sign).map(|c| c.text).collect();
        assert!(!old.is_empty() && old.iter().all(|text| signs::version(text).unwrap() <= newest));
        engine.set_emoji(signs::Version::ALL);
        assert!(offered_by(&mut engine, "どうぶつ", 0).iter().filter(|c| c.sign).count() > old.len());
        engine.set_emoji(signs::Version::NONE);
        assert!(offered_by(&mut engine, "どうぶつ", 0).iter().all(|c| !c.sign));
    }

    #[test]
    fn a_symbols_signs_follow_its_variants() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        let offered = offered_by(&mut engine, "！", 0);
        let first = offered.iter().position(|c| c.sign).unwrap();
        assert!(signs::version(&offered[first].text).is_some());
        assert_eq!(offered[0].text, "！");
        assert!(spelled(&offered[..first]).contains(&"!") && offered[first..].iter().all(|c| c.sign));
    }

    #[test]
    fn a_sign_typed_before_goes_first() {
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(WITH_SIGNS)).unwrap());
        let mut engine = Engine::new(lexicon, Vocab::from_chars(&["寿".to_string()]), FakeReader(Fake), EngineConfig::default()).unwrap();
        let before = offered_by(&mut engine, "どうぶつ", 0);
        let signs: Vec<&str> = signs::signs("動物", signs::Version::ALL).collect();
        let (one, late) = (signs[3], signs[SIGNS_BEFORE_WORDS + 2]);
        assert!(engine.record_input(&[("どうぶつ", late), ("たべる", "食べる")]));
        assert!(engine.record_input(&[("どうぶつ", one)]));
        assert_eq!(spelled(&offered_by(&mut engine, "どうぶつ", 0)[..4]), ["動物", one, late, signs[0]]);
        // What the pruner reads has none of it, and no more than what was typed with it.
        assert!(engine.history_items("どうぶつたべる").iter().all(|item| item.surface == "食べる"));
        engine.set_input_history_enabled(false);
        assert_eq!(offered_by(&mut engine, "どうぶつ", 0), before);
    }

    #[test]
    fn a_sign_committed_is_never_what_a_reading_converts_to() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        let (alone, longer) = (engine.convert("", "すし", 5).unwrap(), engine.convert("", "すしたべる", 5).unwrap());
        // as an app commits it, chosen on the list again and again
        for now in 1..=3 {
            engine.commit("すしたべる", &[segment(0, 2, "🍣", true), segment(2, 5, "食べる", false)], Some(now)).unwrap();
        }
        let learned: Vec<&str> = engine.history().items().iter().map(|i| i.surface.as_str()).collect();
        assert_eq!(learned, ["食べる"], "the history learns nothing of a sign");
        // and one a file has from before this rule is no word either
        engine.history_mut().commit("すし", &[segment(0, 2, "🍣", true)], 4, |_, _| false).unwrap();
        assert_eq!(spelled(&engine.convert("", "すし", 5).unwrap()), spelled(&alone));
        assert_eq!(spelled(&engine.convert("", "すしたべる", 5).unwrap()), spelled(&longer));
    }

    #[test]
    fn a_registered_emoji_is_the_users_word_and_no_other() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        // (without U+FE0F: the same emoji)
        let heart = signs::signs("ハート", signs::Version::ALL).find(|e| *e == "❤️").unwrap();
        engine.set_user_lexicon(UserLexicon::parse("はーと\t❤\t一般名詞\n", std::path::Path::new("x")).unwrap());
        let offered = offered_by(&mut engine, "はーと", 0);
        let hearts: Vec<&Candidate> = offered.iter().filter(|c| signs::plain(&c.text) == signs::plain(heart)).collect();
        assert_eq!(hearts.len(), 1);
        assert!(hearts[0].user && !hearts[0].sign);
        assert!(offered.iter().any(|c| c.sign));
    }

    #[test]
    fn many_words_leave_room_for_the_signs() {
        let words: Vec<String> = std::iter::once("雪".to_string())
            .chain((0..60).map(|i| format!("雪{}", char::from_u32('一' as u32 + i).unwrap()))).collect();
        let entries: Vec<(&str, i32)> = words.iter().zip(1000..).map(|(word, cost)| (word.as_str(), cost)).collect();
        let mut engine = engine_over(&[("ゆき", &entries)], EngineConfig::default()).unwrap();
        let signs: Vec<&str> = signs::signs("雪", signs::Version::ALL).collect();
        assert!((5..16).contains(&signs.len()));
        let best = offered_by(&mut engine, "ゆき", 0)[0].text.clone();
        for (k, expected) in [(50, signs.len()), (9, 3), (2, 0), (1, 0)] {
            let offered = offered_by(&mut engine, "ゆき", k);
            assert_eq!(offered.len(), k);
            assert_eq!(offered[0].text, best);
            let shown: Vec<&str> = offered.iter().filter(|c| c.sign).map(|c| c.text.as_str()).collect();
            assert_eq!(shown, signs[..expected]);
        }

        // Spelled as the least likely word, it keeps that one, and the signs their places.
        let mut conversion = engine.open("", "ゆき", 5).unwrap();
        conversion.split(0).unwrap();
        let all = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
        let words = all.iter().enumerate().filter(|(_, c)| !c.partial && !c.path.is_empty());
        let (last, lowest) = words.min_by(|a, b| a.1.score.total_cmp(&b.1.score)).unwrap();
        conversion.choose(0, last).unwrap();
        for (k, expected) in [(50, signs.len()), (9, 3), (3, 1)] {
            let offered = engine.segment_candidates(&mut conversion, 0, k).unwrap();
            assert_eq!((offered.len(), offered[0].text.as_str()), (k, best.as_str()));
            assert!(offered.iter().any(|c| c.text == lowest.text));
            assert_eq!(offered.iter().filter(|c| c.sign).count(), expected);
        }
        // So it does spelled as a kanji that is none of the words, and as a sign, which takes one of these places.
        for sign in [false, true] {
            let all = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
            let last = all.iter().rposition(|c| c.path.is_empty() && c.sign == sign).unwrap();
            conversion.choose(0, last).unwrap();
            for (k, expected) in [(50, signs.len()), (9, 3), (3, 1)] {
                let offered = engine.segment_candidates(&mut conversion, 0, k).unwrap();
                assert_eq!((offered.len(), offered[0].text.as_str()), (k, best.as_str()));
                assert!(offered.iter().any(|c| c.text == all[last].text), "{k}");
                assert_eq!(offered.iter().filter(|c| c.sign).count(), expected, "{k}");
            }
        }
    }

    #[test]
    fn kanji_typed_before_leave_the_signs_their_places() {
        let words: Vec<String> = std::iter::once("木".to_string())
            .chain((0..60).map(|i| format!("木{}", char::from_u32('一' as u32 + i).unwrap()))).collect();
        let entries: Vec<(&str, i32)> = words.iter().zip(1000..).map(|(word, cost)| (word.as_str(), cost)).collect();
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(&[("き", &entries)])).unwrap());
        let vocab = Vocab::from_chars(&["木".to_string()]);
        let mut engine = Engine::new(lexicon, vocab, FakeReader(Fake), EngineConfig::default()).unwrap();
        let signs = signs::signs("木", signs::Version::ALL).count();
        assert!((1..16).contains(&signs));
        let count = |offered: &[Candidate]| offered.iter().filter(|c| c.sign).count();
        assert_eq!(count(&offered_by(&mut engine, "き", 50)), signs);
        assert!(engine.record_input(&[("き", "樹")]));
        let offered = offered_by(&mut engine, "き", 50);
        assert_eq!((offered.len(), offered[1].text.as_str(), count(&offered)), (50, "樹", signs));
    }

    #[test]
    fn a_text_style_sign_of_the_dictionary_leaves_the_emoji_of_it() {
        let words: &[(&str, &[(&str, i32)])] = &[("すいせい", &[("彗星", 1000), ("☄", 22000)])];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        let offered = offered_by(&mut engine, "すいせい", 0);
        for (text, emoji) in [("☄", false), ("☄️", true)] {
            assert!(offered.iter().any(|c| c.text == text && c.sign == emoji), "{text}");
        }
    }

    #[test]
    fn signs_are_those_of_what_the_span_can_be_spelled_as() {
        let words: &[(&str, &[(&str, i32)])] = &[
            ("はな", &[("花", 1000), ("鼻", 3000)]), ("あかい", &[("赤い", 1000)]), ("ひこうき", &[("飛行機", 1000)]), ("み", &[("実", 1000)]),
        ];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        let mut signs = |reading: &str| -> Vec<String> {
            offered_by(&mut engine, reading, 0).into_iter().filter(|c| c.sign).map(|c| c.text).collect()
        };
        // The first of a word about as likely before the rest of the other's.
        let hana = signs("はな");
        let at = |sign: &str| hana.iter().position(|s| s == sign).unwrap();
        let flowers: Vec<&str> = signs::signs("花", signs::Version::ALL).collect();
        assert!(at("👃") <= 2 && at(flowers[0]) <= 2 && at(flowers.last().unwrap()) > 2, "{hana:?}");
        // Of several words, in kana too, and of a name with more than kana in it.
        assert_eq!(signs("あかいはーと"), ["❤️"]);
        assert_eq!(signs("がーな"), ["🇬🇭"]);
        assert_eq!(signs("ひこうき")[0], signs::signs("飛行機", signs::Version::ALL).next().unwrap());
        // Not of a part of it.
        assert!(signs("はなみ").is_empty());
    }

    #[test]
    fn unlikely_words_side_by_side_are_no_keyword() {
        let words: &[(&str, &[(&str, i32)])] = &[
            ("しょう", &[("生", 1000)]), ("めい", &[("命", 1000)]), ("しょうめい", &[("証明", 1000)]), ("せいめい", &[("生命", 1000)]),
            ("ひだりむき", &[("左向", 1000)]), ("みぎむき", &[("右向", 1000)]), ("やじるし", &[("矢印", 1000)]),
        ];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        let dna: Vec<&str> = signs::signs("生命", signs::Version::ALL).collect();
        // The signs of `reading` when the best path of those that spell `text` scores `below` less than the best of all.
        let mut signs = |reading: &str, text: &str, below: f32, bonus: f32| -> Vec<&str> {
            let mut conversion = engine.open("", reading, 5).unwrap();
            let spells: Vec<u32> = (0..conversion.surfaces.len() as u32).filter(|&e| text.contains(&conversion.surfaces[e as usize])).collect();
            let length = conversion.length;
            let mut path: Vec<u32> = vec![];
            while path.last().map_or(0, |&e| conversion.ends[e as usize] as usize) < length {
                let at = path.last().map_or(0, |&e| conversion.ends[e as usize]);
                path.push(*spells.iter().filter(|&&e| conversion.starts[e as usize] == at).max_by_key(|&&e| conversion.ends[e as usize]).unwrap());
            }
            assert_eq!(conversion.text(&path), text);
            conversion.phi.fill(-100.0);
            path.iter().for_each(|&e| conversion.phi[e as usize] = 0.0);
            // (the others' best: one more edge over it all)
            let zeros = vec![0.0; conversion.rank];
            let other = conversion.push_edge(0, length, "ほか".into(), below + bonus, &zeros, &zeros) as usize;
            conversion.saved_bonus.resize(conversion.phi.len(), 0.0);
            conversion.saved_bonus[other] = bonus;
            let span = Span { range: 0..length, first: &zeros, last: &zeros, allowed: &|_| true, words: conversion.words() };
            conversion.signs(&span, signs::Version::ALL)
        };
        assert_eq!(signs("しょうめい", "生命", 7.0, 0.0), dna);
        assert!(signs("しょうめい", "生命", 9.0, 0.0).is_empty());
        assert_eq!(signs("しょうめい", "生命", 7.0, 5.0), dna, "what the user writes does not say what it can be");
        assert!(!signs("ひだりむきやじるしみぎむきやじるし", "左向矢印右向矢印", 16.0, 0.0).is_empty(), "a long one has more to lose by");
        assert!(signs("ひだりむきやじるしみぎむきやじるし", "左向矢印右向矢印", 18.0, 0.0).is_empty());
        assert_eq!(signs("せいめい", "生命", 30.0, 0.0), dna, "a word of its own, however unlikely");
        // Kana is what was typed, whatever its words are.
        assert!(!signs("にこにこ", "にこにこ", 30.0, 0.0).is_empty());
    }

    #[test]
    fn the_likelier_words_signs_come_first() {
        let words: &[(&str, &[(&str, i32)])] = &[("はな", &[("花", 1000), ("鼻", 1000)])];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        for (nose, first) in [(-5.0, "💐"), (5.0, "👃")] {
            let mut conversion = engine.open("", "はな", 5).unwrap();
            conversion.split(0).unwrap();
            let edge = |text: &str| conversion.surfaces.iter().position(|surface| surface == text).unwrap();
            let (flower, edge) = (edge("花"), edge("鼻"));
            conversion.phi[edge] = conversion.phi[flower] + nose;
            let offered = engine.segment_candidates(&mut conversion, 0, 0).unwrap();
            assert_eq!(offered.iter().find(|c| c.sign).unwrap().text, first);
        }
    }

    #[test]
    fn a_chosen_sign_stays_among_the_candidates() {
        let words: &[(&str, &[(&str, i32)])] = &[("しょう", &[("生", 1000)]), ("めい", &[("命", 1000)]), ("しょうめい", &[("証明", 1000)])];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        let mut conversion = engine.open("", "しょうめい", 5).unwrap();
        conversion.split(0).unwrap();
        let last = conversion.segments().len() - 1;
        let offered = engine.span_candidates(&mut conversion, 0, last, 0).unwrap();
        let at = offered.iter().position(|c| c.sign).unwrap();
        conversion.choose_span(0, last, at).unwrap();
        // (as when what is around it changes)
        let edge = conversion.surfaces.iter().position(|surface| surface == "生").unwrap();
        conversion.phi[edge] -= 100.0;
        for k in [0, 9, 1] {
            let after = engine.segment_candidates(&mut conversion, 0, k).unwrap();
            assert_eq!(after.iter().filter(|c| c.sign).map(|c| &c.text).collect::<Vec<_>>(), [&offered[at].text], "{k}");
        }
        assert!(engine.has_signs(&mut conversion, 0, 0));
    }

    #[test]
    fn a_keyword_has_the_score_of_its_best_path() {
        let words: &[(&str, &[(&str, i32)])] = &[
            ("あか", &[("赤", 1000), ("垢", 1500)]), ("い", &[("い", 500), ("胃", 1000)]), ("あかい", &[("赤い", 4000)]),
            ("はーと", &[("ハート", 1000), ("Heart", 900)]), ("いはーと", &[("いハート", 9000)]),
        ];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        let mut conversion = engine.open("", "あかいはーと", 5).unwrap();
        // (what fits next to what matters too)
        let some = |n: usize| (0..n).map(|i| ((i * 7919 + 13) % 101) as f32 / 10.0 - 5.0).collect::<Vec<f32>>();
        conversion.left = some(conversion.left.len());
        conversion.right = some(conversion.right.len() + 5)[5..].to_vec();
        let (bos, eos) = (some(conversion.rank), some(conversion.rank + 3)[3..].to_vec());
        let span = Span { range: 0..conversion.length, first: &bos, last: &eos, allowed: &|_| true, words: conversion.words() };
        let found = conversion.keywords(&span, &conversion.phi);
        assert_eq!(found.len(), 1);
        // every path, by brute force
        let mut paths: Vec<Vec<u32>> = vec![vec![]];
        let mut best = f32::NEG_INFINITY;
        while let Some(path) = paths.pop() {
            let at = path.last().map_or(0, |&e| conversion.ends[e as usize] as usize);
            if at == conversion.length {
                if signs::normalized(&conversion.text(&path)) == "赤いはーと" {
                    let score = path_score(&conversion.phi, &conversion.left, &conversion.right, conversion.rank, &bos, &eos, &path);
                    best = best.max(score);
                }
                continue;
            }
            for e in 0..conversion.surfaces.len() as u32 {
                if conversion.starts[e as usize] as usize == at {
                    paths.push([&path[..], &[e]].concat());
                }
            }
        }
        assert!((found[0].1 - best).abs() < 1e-3 && best.is_finite() && !found[0].2, "{found:?} {best}");
    }

    #[test]
    fn signs_that_are_words_too_come_before_the_other_words() {
        let words: &[(&str, &[(&str, i32)])] = &[("まる", &[("丸", 1000), ("MARU", 2000), ("○", 9000), ("●", 9500)])];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        let offered = offered_by(&mut engine, "まる", 0);
        let listed = spelled(&offered);
        assert_eq!(listed[..3], ["丸", "○", "●"]);
        assert!(offered[1..3].iter().all(|c| !c.sign && !c.path.is_empty()) && offered[3].sign);
        assert!(listed.iter().filter(|text| **text == "○").count() == 1 && listed[4..].contains(&"MARU"));
        // The first of the places that the signs have, where there are few.
        for (k, expected) in [(3, vec!["○"]), (6, vec!["○", "●"])] {
            let offered = offered_by(&mut engine, "まる", k);
            assert_eq!(offered.len(), k);
            assert_eq!(spelled(&offered)[1..1 + expected.len()], expected);
        }
    }

    #[test]
    fn has_signs_is_whether_candidates_are_signs() {
        let mut engine = engine_over(WITH_SIGNS, EngineConfig::default()).unwrap();
        let mut conversion = engine.open("", "すしたべる", 5).unwrap();
        conversion.split(0).unwrap();
        assert!(engine.has_signs(&mut conversion, 0, 0));
        assert!(!engine.has_signs(&mut conversion, 1, 1) && !engine.has_signs(&mut conversion, 0, 1));
        assert!(!engine.has_signs(&mut conversion, 1, 0) && !engine.has_signs(&mut conversion, 0, 2));
        engine.set_emoji(signs::Version::NONE);
        assert!(!engine.has_signs(&mut conversion, 0, 0));
        // Of what is only written when the candidates are asked for (100, ー's variants), and not of what a word spells.
        let words: &[(&str, &[(&str, i32)])] = &[("どっと", &[("ドット", 1000), (".", 2000)]), ("すいせい", &[("彗星", 1000), ("☄", 22000)])];
        let mut engine = engine_over(words, EngineConfig::default()).unwrap();
        engine.set_user_lexicon(UserLexicon::parse("ねむい\t😪\t一般名詞\n", std::path::Path::new("x")).unwrap());
        for (reading, expected) in [("はんどれっど", true), ("ー", true), ("・", true), ("どっと", false), ("すいせい", true), ("どれ", false)] {
            let mut conversion = engine.open("", reading, 5).unwrap();
            conversion.split(0).unwrap();
            let last = conversion.segments().len() - 1;
            for _ in 0..2 {
                assert_eq!(engine.has_signs(&mut conversion, 0, last), expected, "{reading}");
                assert_eq!(engine.span_candidates(&mut conversion, 0, last, 0).unwrap().iter().any(|c| c.sign), expected, "{reading}");
            }
        }
    }

    #[test]
    fn opening_bracket_expands_curated_candidates_and_both_widths() {
        let mut engine = engine();
        let mut conv = engine.open("", "「", 5).unwrap();
        assert_eq!(conv.candidates()[0].text, "「");
        conv.split(0).unwrap();
        let offered: Vec<String> = engine
            .segment_candidates(&mut conv, 0, 0)
            .unwrap()
            .into_iter()
            .map(|c| c.text)
            .collect();
        assert_eq!(&offered[..5], ["「", "『", "【", "“", "（"]);
        assert!(offered.contains(&"［".to_string()));
        assert!(offered.contains(&"[".to_string()));
        assert!(offered.contains(&"(".to_string()));
        assert!(offered.contains(&"｢".to_string()));

        // Selecting 【 works cleanly
        let idx = offered.iter().position(|t| t == "【").unwrap();
        conv.choose(0, idx).unwrap();
        assert_eq!(texts(&conv), [(0, 1, "【".into())]);
    }

    #[test]
    fn closing_bracket_infers_from_context_and_nested_stacks() {
        let mut engine = engine();
        // Committed left context with unclosed 【 -> infers 】
        let mut conv = engine.open("【お知らせ", "」", 5).unwrap();
        assert_eq!(conv.candidates()[0].text, "】");
        conv.split(0).unwrap();
        let offered: Vec<String> = engine
            .segment_candidates(&mut conv, 0, 0)
            .unwrap()
            .into_iter()
            .map(|c| c.text)
            .collect();
        assert_eq!(&offered[..4], ["】", "」", "』", "”"]);

        // Nested quotes: 「彼は『すごい + 」 -> 』
        let conv_nested = engine.open("「彼は『すごい", "」", 5).unwrap();
        assert_eq!(conv_nested.candidates()[0].text, "』");
        // After closing inner 『』: 「彼は『すごい』と言った + 」 -> 」
        let conv_outer = engine.open("「彼は『すごい』と言った", "」", 5).unwrap();
        assert_eq!(conv_outer.candidates()[0].text, "」");
        // Smart double quote: “AI + 」 -> ”
        let conv_quote = engine.open("“AI", "」", 5).unwrap();
        assert_eq!(conv_quote.candidates()[0].text, "”");
        // Newline resets unclosed bracket stack
        let conv_nl = engine.open("【古い見出し\n本文", "」", 5).unwrap();
        assert_eq!(conv_nl.candidates()[0].text, "」");

        // In-conversion closing inference: 『かんじ」 -> 『漢字』
        let conv_inline = engine.open("", "『かんじ」", 5).unwrap();
        assert_eq!(conv_inline.candidates()[0].text, "『漢字』");

        // History must not learn inferred closing brackets
        let committed = conv.committed(None).unwrap();
        assert!(committed.is_empty(), "synthesized bracket edge should not enter committed history: {committed:?}");
        engine
            .commit("」", &[Committed { start: 0, end: 1, surface: "】".into(), chosen: true }], Some(100))
            .unwrap();
        let (_, _, bonuses) = engine.history_bonuses("」");
        assert!(bonuses.iter().all(|&b| b == 0.0), "bracket reading must not be learned in history");
    }

    #[test]
    fn editing_opening_bracket_syncs_matching_closing_bracket_with_nesting() {
        let mut engine = engine();
        // Simple pair: 「かんじ」 -> change 「 to 【 -> 【漢字】
        let mut conv = engine.open("", "「かんじ」", 5).unwrap();
        assert_eq!(conv.candidates()[0].text, "「漢字」");
        conv.split(0).unwrap();
        let open_cands = engine.segment_candidates(&mut conv, 0, 0).unwrap();
        let idx_lenti = open_cands.iter().position(|c| c.text == "【").unwrap();
        let idx_double = open_cands.iter().position(|c| c.text == "『").unwrap();
        let idx_quote = open_cands.iter().position(|c| c.text == "“").unwrap();

        conv.choose(0, idx_lenti).unwrap();
        assert_eq!(texts(&conv), [(0, 1, "【".into()), (1, 4, "漢字".into()), (4, 5, "】".into())]);
        // Stepping again in the same offered list continues syncing
        conv.choose(0, idx_double).unwrap();
        assert_eq!(texts(&conv), [(0, 1, "『".into()), (1, 4, "漢字".into()), (4, 5, "』".into())]);
        conv.choose(0, idx_quote).unwrap();
        assert_eq!(texts(&conv), [(0, 1, "“".into()), (1, 4, "漢字".into()), (4, 5, "”".into())]);

        // Nested pair: 「かんじ「へんかん」」 -> changing outer 「 to 【 updates ONLY the outer 」
        let mut nested = engine.open("", "「かんじ「へんかん」」", 5).unwrap();
        nested.split(0).unwrap();
        let outer_cands = engine.segment_candidates(&mut nested, 0, 0).unwrap();
        let outer_lenti = outer_cands.iter().position(|c| c.text == "【").unwrap();
        nested.choose(0, outer_lenti).unwrap();
        let joined: String = nested.segments().iter().map(|s| nested.text(&s.edges)).collect();
        assert_eq!(joined, "【漢字「変換」】");
    }

    #[test]
    fn all_symbols_offer_both_fullwidth_and_halfwidth_candidates() {
        let mut engine = engine();
        for (reading, must_have) in [
            ("！", &["！", "!"][..]),
            ("？", &["？", "?"][..]),
            ("（", &["（", "(", "「", "【"][..]),
            ("）", &["）", ")", "」", "】"][..]),
            ("、", &["、", "，", ","][..]),
            ("。", &["。", "．", "."][..]),
            ("・", &["・", "／", "/"][..]),
            ("ー", &["ー", "－", "-"][..]),
            ("〜", &["〜", "～", "~"][..]),
            ("@", &["@", "＠"][..]),
            ("+", &["+", "＋"][..]),
            ("\"", &["\"", "＂", "“", "”"][..]),
        ] {
            let mut conv = engine.open("", reading, 5).unwrap();
            conv.split(0).unwrap();
            let offered: Vec<String> = engine
                .segment_candidates(&mut conv, 0, 0)
                .unwrap()
                .into_iter()
                .map(|c| c.text)
                .collect();
            for expected in must_have {
                assert!(
                    offered.iter().any(|t| t == expected),
                    "reading {reading:?} missing {expected:?} in {offered:?}"
                );
            }
        }
    }

    #[test]
    fn preserved_english_candidates_are_not_reported_as_fused_measurements() {
        let mut engine = english_engine();
        let mut conversion = open_keys(&mut engine, "github");
        let d = conversion.pruned_dag.as_ref().unwrap().edges.len();
        let lm_bos = vec![0.0; d];
        let lm_eos = vec![0.0; d];
        let mut lm_unary = vec![0.0; d];
        for (a, &edge) in conversion.pruned_dag.as_ref().unwrap().edges.iter().enumerate() {
            if conversion.words.get(edge as usize).copied().unwrap_or(false) {
                lm_unary[a] = -100.0;
            }
        }
        let mut trans_from = Vec::new();
        let mut trans_to = Vec::new();
        let mut trans_score = Vec::new();
        for from in 0..d as u32 {
            for to in 0..d as u32 {
                trans_from.push(from);
                trans_to.push(to);
                trans_score.push(0.0);
            }
        }
        let (candidates, measured) = engine
            .fuse_dag_lm_with_provenance(
                &mut conversion,
                &lm_bos,
                &lm_unary,
                &lm_eos,
                &trans_from,
                &trans_to,
                &trans_score,
                1.0,
                2,
            )
            .unwrap();
        assert_eq!(candidates.len(), measured.len());
        assert!(measured.iter().any(|&m| m));
        for text in ["GitHub", "github"] {
            let at = candidates.iter().position(|c| c.text == text).unwrap_or_else(|| panic!("{text} is preserved"));
            assert!(!measured[at], "{text} has an ordering placeholder score");
        }
        let first_unmeasured = measured.iter().position(|&m| !m).unwrap();
        assert!(measured[..first_unmeasured].iter().all(|&m| m));
        assert!(measured[first_unmeasured..].iter().all(|&m| !m));
    }

    #[test]
    fn bracket_rewrite_keeps_fused_provenance_aligned() {
        let mut engine = engine();
        let mut conversion = engine.open("", "『かんじ」", 10).unwrap();
        let d = conversion.pruned_dag.as_ref().unwrap().edges.len();
        let lm_bos = vec![0.0; d];
        let lm_unary = vec![0.0; d];
        let lm_eos = vec![0.0; d];
        let mut trans_from = Vec::new();
        let mut trans_to = Vec::new();
        let mut trans_score = Vec::new();
        for from in 0..d as u32 {
            for to in 0..d as u32 {
                trans_from.push(from);
                trans_to.push(to);
                trans_score.push(0.0);
            }
        }
        let (candidates, measured) = engine
            .fuse_dag_lm_with_provenance(
                &mut conversion,
                &lm_bos,
                &lm_unary,
                &lm_eos,
                &trans_from,
                &trans_to,
                &trans_score,
                1.0,
                20,
            )
            .unwrap();
        assert_eq!(candidates.len(), measured.len());
        assert_eq!(candidates.iter().filter(|c| c.text == "『漢字』").count(), 1, "{candidates:?}");
    }

}
