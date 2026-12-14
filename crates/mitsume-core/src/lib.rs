//! Core Japanese kana-kanji conversion engine shared across platforms:
//!
//! - `dictionary`: Mozc and Sudachi dictionaries packed into a single memory-mapped binary
//! - `lexicon`: character-level dictionary lattice construction with learned edge-cap priority
//! - `features`: feature extraction and vocabulary encoding for the neural Pruner
//! - `kbest`: Semi-Markov CRF K-best path search and segment-level re-ranking
//! - `romaji`: romaji-to-kana composer preserving key-span boundaries
//! - `self_cond`: intermediate CRF marginal computation for self-conditioned Pruner layers
//! - `english`: English words typed in romaji as lattice edges over raw keyspans
//! - `user_lexicon`: user-registered custom words overlaid onto the lattice without retraining
//! - `style`: writer style preferences (numerals, widths, native counters) as per-edge features
//! - `history`: confirmed commit history scoring applied at decode time
//! - `input_history`: recent commit history features fed into the Pruner
//! - `lm_plan`: three-tier bidirectional CharLM fusion (Pruned-DAG + Exact Prefix-Trie verification)
//! - `prefix_window`: O(1) sliding prefix-window promotion for long-sentence live typing
//! - `signs`: emoji and other signs by Unicode CLDR's Japanese keywords, offered right after a segment's first candidates
//! - `single_kanji`: single kanji by reading, offered after a segment's lattice candidates
//! - `engine`: end-to-end conversion orchestration and interactive segment editing (`Conversion`)

pub mod brackets;
pub mod dictionary;
pub mod engine;
pub mod english;
pub mod english_numbers;
pub mod error;
pub mod extra_dict;
pub mod features;
pub mod history;
pub mod input_history;
pub mod kbest;
pub mod lexicon;
pub mod lm_plan;
pub(crate) mod math;
pub mod prefix_window;
pub mod prune;
pub mod pruner_plan;
pub mod romaji;
pub mod self_cond;
pub mod signs;
pub mod single_kanji;
pub mod style;
pub mod user_lexicon;

pub use dictionary::Dictionary;
pub use engine::{Backend, Candidate, Conversion, Engine, EngineConfig, Segment, Timing};
pub use error::{Error, Result};
pub use extra_dict::{CompileStats, ExtraDict};
pub use features::{Inputs, Vocab};
pub use history::{CharWidth, Committed, History, HistoryScoring};
pub use input_history::InputHistory;
pub use lexicon::Lexicon;
pub use lm_plan::{
    can_early_exit, encode_forward_prefix, expected_positions, find_unanimous_bridge_prefix, run_three_tier,
    tail_context, DagEdgeView, DagPotentials, ExactForwardPlan, ExactReversePlan, ForwardDagCache, ForwardDagPlan,
    LmBackend, ReverseDagPlan, ThreeTierConfig, ThreeTierOutput,
};
pub use prefix_window::{PrefixWindow, PrefixWindowConfig, PromotedClause, WindowSlice};
pub use prune::{PruneConfig, PrunedDag};
pub use pruner_plan::{
    marginals_from_coverage, surface_lengths, surface_word_buckets, EdgeStackPlan, REL_AFTER, REL_BEFORE,
    REL_NEXT_ADJ, REL_OVERLAP, REL_PREV_ADJ, REL_SELF,
};
pub use romaji::{RomajiRule, RomajiTable};
pub use style::Style;
pub use user_lexicon::UserLexicon;
