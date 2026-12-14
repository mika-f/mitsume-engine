//! C interface to mitsume-core; the declarations are in include/mitsume.h. The caller supplies pruner as a backend
//! of function pointers.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;

use mitsume_core::english::EnglishLexicon;
use mitsume_core::features::MAX_SURFACE_CHARS;
use mitsume_core::input_history;
use mitsume_core::lm_plan::{
    encode_forward_prefix, run_three_tier, ExactForwardPlan, ExactReversePlan, ForwardDagCache, ForwardDagPlan,
    LmBackend, ReverseDagPlan, ThreeTierConfig,
};
use mitsume_core::prefix_window::PrefixWindow;
use mitsume_core::pruner_plan::{surface_lengths, surface_word_buckets, EdgeStackPlan};
use mitsume_core::romaji::{Chunk, RomajiRule, RomajiTable};
use mitsume_core::signs;
use mitsume_core::user_lexicon::{Entry, Kind as UserKind, Scoring};
use mitsume_core::{Backend, Candidate, CharWidth, Committed, Conversion, Engine, EngineConfig, Error, History,
                   HistoryScoring, InputHistory, Inputs, Lexicon, Segment, Style, UserLexicon, Vocab};

pub const MITSUME_OK: i32 = 0;
pub const MITSUME_ERROR_IO: i32 = 1;
pub const MITSUME_ERROR_FORMAT: i32 = 2;
pub const MITSUME_ERROR_INVALID_ARGUMENT: i32 = 3;
pub const MITSUME_ERROR_BACKEND: i32 = 4;
pub const MITSUME_ERROR_PANIC: i32 = 5;

#[repr(C)]
pub struct MitsumePrunerInput {
    pub token_ids: *const u32,
    pub segments: *const u8,
    pub token_count: usize,
    pub reading_positions: *const u32,
    pub reading_length: usize,
    pub features: *const i32,
    pub edge_count: usize,
    pub unique_surfaces: *const u32,
    pub unique_surface_count: usize,
    pub surface_index: *const u32,
    pub style: *const u8,
    pub history: *const u8,
}

pub type PrunerFn = unsafe extern "C" fn(*mut c_void, *const MitsumePrunerInput, *mut f32, *mut f32, *mut f32) -> i32;
pub type PrunerUpperFn = unsafe extern "C" fn(*mut c_void, *const f32, usize, usize, *mut f32, *mut f32, *mut f32) -> i32;
pub type ReleaseFn = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MitsumeBackend {
    pub context: *mut c_void,
    pub rank: u32,
    pub bos: *const f32,
    pub eos: *const f32,
    pub pruner: Option<PrunerFn>,
    pub release: Option<ReleaseFn>,
    pub inter_bos: *const f32,
    pub inter_eos: *const f32,
    pub pruner_lower: Option<PrunerFn>,
    pub pruner_upper: Option<PrunerUpperFn>,
    pub reads_style: bool,
    pub reads_history: bool,
}

#[repr(C)]
pub struct MitsumeEngineConfig {
    pub dictionary_path: *const c_char,
    pub vocab_path: *const c_char,
    pub english_path: *const c_char,
    pub beam: u32,
    pub self_cond: u32,
}

pub const MITSUME_SELF_COND_AUTO: u32 = 0;
pub const MITSUME_SELF_COND_OFF: u32 = 1;

/// Where the last conversion's time went, in nanoseconds (`mitsume_engine_last_timing`).
#[repr(C)]
#[derive(Default)]
pub struct MitsumeTiming {
    pub lattice_ns: u64,
    pub inputs_ns: u64,
    pub pruner_lower_ns: u64,
    pub marginals_ns: u64,
    pub pruner_upper_ns: u64,
    pub search_ns: u64,
    pub total_ns: u64,
}

#[repr(C)]
pub struct MitsumeCandidate {
    pub text: *mut c_char,
    pub score: f32,
    pub english: bool,
    pub user: bool,
    pub partial: bool,
    pub sign: bool,
}

#[repr(C)]
pub struct MitsumeCandidateList {
    pub items: *mut MitsumeCandidate,
    pub count: usize,
}

/// One of the user's words (`mitsume_user_lexicon_list`).
#[repr(C)]
pub struct MitsumeUserEntry {
    pub reading: *mut c_char,
    pub surface: *mut c_char,
    /// MITSUME_USER_KIND_*
    pub kind: u32,
    pub count: u32,
    /// Seconds since 1970-01-01T00:00:00Z the word was last chosen; 0 for never.
    pub last_selected: i64,
}

#[repr(C)]
pub struct MitsumeUserEntryList {
    pub items: *mut MitsumeUserEntry,
    pub count: usize,
}

/// The kinds of the user's words (`MitsumeUserEntry::kind`): `user_lexicon::Kind::index`.
pub const MITSUME_USER_KIND_SURNAME: u32 = 0;
pub const MITSUME_USER_KIND_GIVEN_NAME: u32 = 1;
pub const MITSUME_USER_KIND_PLACE: u32 = 2;
pub const MITSUME_USER_KIND_ORGANIZATION: u32 = 3;
pub const MITSUME_USER_KIND_PRODUCT: u32 = 4;
pub const MITSUME_USER_KIND_NOUN: u32 = 5;
pub const MITSUME_USER_KIND_PHRASE: u32 = 6;
pub const MITSUME_USER_KIND_ADJECTIVE: u32 = 7;
pub const MITSUME_USER_KIND_COUNT: u32 = 8;

/// The environment variable naming a user lexicon file to load when an engine opens (`mitsume_engine_open`): for
/// measuring with a caller that cannot call `mitsume_user_lexicon_load` (MitsumeApp's mitsume-eval); the IME loads
/// its own file.
pub const USER_LEXICON_ENV: &str = "MITSUME_USER_LEXICON";

/// The same for a confirmed history file (`mitsume_history_load`'s TSV).
pub const HISTORY_ENV: &str = "MITSUME_HISTORY";

/// The same for a custom UTF-8 romaji table TSV file (`mitsume_engine_load_romaji_table`).
pub const ROMAJI_TABLE_ENV: &str = "MITSUME_ROMAJI_TABLE";

/// One committed segment (`mitsume_history_commit`): reading characters [start, end) spelled `surface`, and whether
/// the user chose that spelling over the engine's first candidate.
#[repr(C)]
pub struct MitsumeCommitSegment {
    pub start: u32,
    pub end: u32,
    pub surface: *const c_char,
    pub chosen: bool,
}

/// The weights of the confirmed history's bonuses (`mitsume_engine_set_history_scoring`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MitsumeHistoryScoring {
    pub kana: f32,
    pub latin: f32,
    pub word: f32,
    pub number: f32,
    pub mixed: f32,
    pub default_weight: f32,
    pub short_weight: f32,
    pub half_life_days: f32,
    pub context: f32,
    pub cap: f32,
    pub kept_cap: f32,
}

/// The classes of the learned items (`MitsumeHistoryItem::kind`): `history::Class::index`, and numbers' formats.
pub const MITSUME_HISTORY_CLASS_KANA: u32 = 0;
pub const MITSUME_HISTORY_CLASS_LATIN: u32 = 1;
pub const MITSUME_HISTORY_CLASS_WORD: u32 = 2;
pub const MITSUME_HISTORY_CLASS_NUMBER: u32 = 3;
/// A number's format (`MitsumeHistoryItem::format`): `history::NumberFormat::index`.
pub const MITSUME_NUMBER_FORMAT_HALF: u32 = 0;
pub const MITSUME_NUMBER_FORMAT_FULL: u32 = 1;
pub const MITSUME_NUMBER_FORMAT_KANJI: u32 = 2;
pub const MITSUME_NUMBER_FORMAT_COMMA: u32 = 3;
/// The user's width for Latin letters, digits and symbols (`mitsume_engine_set_char_width`).
pub const MITSUME_CHAR_WIDTH_AUTO: u32 = 0;
pub const MITSUME_CHAR_WIDTH_HALF: u32 = 1;
pub const MITSUME_CHAR_WIDTH_FULL: u32 = 2;
/// The writer's settings (`mitsume_engine_set_style`).
pub const MITSUME_STYLE_AXES: usize = mitsume_core::style::STYLE_AXES;
pub const MITSUME_STYLE_UNSET: u32 = 0;
pub const MITSUME_STYLE_ARABIC: u32 = 1;
pub const MITSUME_STYLE_KANJI: u32 = 2;
pub const MITSUME_STYLE_HALF: u32 = 1;
pub const MITSUME_STYLE_FULL: u32 = 2;
/// The input history's columns per edge (`MitsumePrunerInput::history`).
pub const MITSUME_HISTORY_FEATURES: usize = input_history::HISTORY_FEATURES;

/// One committed segment for the input history (`mitsume_input_history_record`).
#[repr(C)]
pub struct MitsumeInputSegment {
    pub reading: *const c_char,
    pub surface: *const c_char,
}

/// One item of the input history (`mitsume_input_history_recall`).
#[repr(C)]
pub struct MitsumeInputHistoryItem {
    pub reading: *mut c_char,
    pub surface: *mut c_char,
    pub count: i64,
    /// The sentences (commits) typed since; 0 for the last one.
    pub age: i64,
    /// 1 proper noun, 2 noun, 3 verb / adjective, 4 other word.
    pub part_of_speech: i64,
    /// The reading before it (up to 3 characters) and after it.
    pub left: *mut c_char,
    pub right: *mut c_char,
}

#[repr(C)]
pub struct MitsumeInputHistoryItemList {
    pub items: *mut MitsumeInputHistoryItem,
    pub count: usize,
}

/// One learned item (`mitsume_history_list`).
#[repr(C)]
pub struct MitsumeHistoryItem {
    /// Hiragana; empty for a number's format.
    pub reading: *mut c_char,
    /// The spelling; for a number's format, its counter (∅ for none).
    pub surface: *mut c_char,
    /// MITSUME_HISTORY_CLASS_*
    pub kind: u32,
    /// MITSUME_NUMBER_FORMAT_* for a number's format, else 0.
    pub format: u32,
    pub count: u32,
    pub chosen: u32,
    /// Seconds since 1970-01-01T00:00:00Z it was last committed.
    pub last: i64,
}

#[repr(C)]
pub struct MitsumeHistoryItemList {
    pub items: *mut MitsumeHistoryItem,
    pub count: usize,
}

#[repr(C)]
pub struct MitsumeChunk {
    pub start: u32,
    pub end: u32,
    pub kana: *const c_char,
}

#[repr(C)]
pub struct MitsumeSegment {
    pub start: u32,
    pub end: u32,
    pub text: *mut c_char,
}

#[repr(C)]
pub struct MitsumeSegmentList {
    pub items: *mut MitsumeSegment,
    pub count: usize,
}

/// One edge in the conversion's decoupled-temperature (`T_prune = 1.25`) homophone-safe pruned DAG.
#[repr(C)]
pub struct MitsumeDagEdge {
    pub start: u32,
    pub end: u32,
    pub lattice_start: u32,
    pub lattice_end: u32,
    pub surface: *mut c_char,
    pub marginal: f32,
    pub attn_marginal: f32,
    pub protected_homophone: bool,
}

#[repr(C)]
pub struct MitsumeDagEdgeList {
    pub items: *mut MitsumeDagEdge,
    pub count: usize,
    pub lattice_len: u32,
}

/// The caller's backend. Owns its context once the engine is open.
struct ForeignBackend {
    raw: MitsumeBackend,
    pruner: PrunerFn,
    bos: Vec<f32>,
    eos: Vec<f32>,
    /// With an intermediate head (E8): its CRF's start and end vectors and the two calls.
    inter: Option<(Vec<f32>, Vec<f32>, PrunerFn, PrunerUpperFn)>,
    owns_context: bool,
}

impl ForeignBackend {
    fn input(inputs: &Inputs) -> MitsumePrunerInput {
        MitsumePrunerInput {
            token_ids: inputs.tokens.as_ptr(),
            segments: inputs.types.as_ptr(),
            token_count: inputs.tokens.len(),
            reading_positions: inputs.read_tok.as_ptr(),
            reading_length: inputs.read_tok.len(),
            features: inputs.feats.as_ptr().cast(),
            edge_count: inputs.feats.len(),
            unique_surfaces: inputs.surf_unique.as_ptr().cast(),
            unique_surface_count: inputs.surf_unique.len(),
            surface_index: inputs.surf_index.as_ptr(),
            style: if inputs.style.is_empty() { ptr::null() } else { inputs.style.as_ptr() },
            history: if inputs.history.is_empty() { ptr::null() } else { inputs.history.as_ptr() },
        }
    }
}

// The engine (and so the backend) is used from one thread at a time, as the header requires of the caller.
unsafe impl Send for ForeignBackend {}

impl Backend for ForeignBackend {
    fn rank(&self) -> usize {
        self.bos.len()
    }

    fn bos(&self) -> &[f32] {
        &self.bos
    }

    fn eos(&self) -> &[f32] {
        &self.eos
    }

    fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        let input = Self::input(inputs);
        // SAFETY: every pointer is valid for the lengths given, during the call.
        let status = unsafe { (self.pruner)(self.raw.context, &input, phi.as_mut_ptr(), left.as_mut_ptr(), right.as_mut_ptr()) };
        if status == 0 { Ok(()) } else { Err(format!("pruner returned {status}")) }
    }

    fn self_conditioned(&self) -> bool {
        self.inter.is_some()
    }

    fn inter_bos(&self) -> &[f32] {
        self.inter.as_ref().map_or(&[], |i| &i.0)
    }

    fn inter_eos(&self) -> &[f32] {
        self.inter.as_ref().map_or(&[], |i| &i.1)
    }

    fn pruner_lower(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        let lower = self.inter.as_ref().ok_or("no intermediate head")?.2;
        let input = Self::input(inputs);
        // SAFETY: as in pruner.
        let status = unsafe { lower(self.raw.context, &input, phi.as_mut_ptr(), left.as_mut_ptr(), right.as_mut_ptr()) };
        if status == 0 { Ok(()) } else { Err(format!("pruner's lower layers returned {status}")) }
    }

    fn pruner_upper(&mut self, coverage: &[f32], phi: &mut [f32], left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        let upper = self.inter.as_ref().ok_or("no intermediate head")?.3;
        let edges = phi.len();
        let positions = if edges == 0 { 0 } else { coverage.len() / edges };
        // SAFETY: coverage is positions × edges long; the outputs as in pruner.
        let status = unsafe {
            upper(self.raw.context, coverage.as_ptr(), positions, edges, phi.as_mut_ptr(), left.as_mut_ptr(), right.as_mut_ptr())
        };
        if status == 0 { Ok(()) } else { Err(format!("pruner's upper layers returned {status}")) }
    }


    fn reads_style(&self) -> bool {
        self.raw.reads_style
    }

    fn reads_history(&self) -> bool {
        self.raw.reads_history
    }
}

impl Drop for ForeignBackend {
    fn drop(&mut self) {
        if let (true, Some(release)) = (self.owns_context, self.raw.release) {
            // SAFETY: the context was handed over at open, and is released once.
            unsafe { release(self.raw.context) }
        }
    }
}

/// An open engine (plus incremental Forward DAG-LM metadata cache and live sliding-window promoter).
pub struct MitsumeEngine(Engine<ForeignBackend>, ForwardDagCache, PrefixWindow);

/// A conversion kept for editing segments (plus post-3-Tier fused candidates for live-window observation).
pub struct MitsumeConversion(Conversion, Option<Vec<Candidate>>);

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

struct Failure(i32, String);

impl From<Error> for Failure {
    fn from(error: Error) -> Failure {
        let status = match error {
            Error::Io { .. } => MITSUME_ERROR_IO,
            Error::Format { .. } => MITSUME_ERROR_FORMAT,
            Error::InvalidArgument(_) => MITSUME_ERROR_INVALID_ARGUMENT,
            Error::Backend(_) => MITSUME_ERROR_BACKEND,
        };
        Failure(status, error.to_string())
    }
}

fn invalid(message: &str) -> Failure {
    Failure(MITSUME_ERROR_INVALID_ARGUMENT, message.to_string())
}

fn set_error(message: String) {
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|last| *last.borrow_mut() = message);
}

/// Runs `f`, turning errors and panics into a status and the thread's last error.
fn guard(f: impl FnOnce() -> Result<(), Failure>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => MITSUME_OK,
        Ok(Err(Failure(status, message))) => {
            set_error(message);
            status
        }
        Err(panic) => {
            let message = panic.downcast_ref::<&str>().map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".into());
            set_error(format!("panic in the engine: {message}"));
            MITSUME_ERROR_PANIC
        }
    }
}

/// SAFETY: `s` is NULL or a NUL-terminated string.
unsafe fn string<'a>(s: *const c_char, name: &str) -> Result<&'a str, Failure> {
    if s.is_null() {
        return Err(invalid(&format!("{name} is NULL")));
    }
    CStr::from_ptr(s).to_str().map_err(|_| invalid(&format!("{name} is not UTF-8")))
}

/// # Safety
/// `config` and `backend` point to valid structures whose strings and arrays are valid; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_open(config: *const MitsumeEngineConfig, backend: *const MitsumeBackend,
                                             out: *mut *mut MitsumeEngine) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = ptr::null_mut();
        let config = config.as_ref().ok_or_else(|| invalid("config is NULL"))?;
        let raw = *backend.as_ref().ok_or_else(|| invalid("backend is NULL"))?;
        let pruner = raw.pruner.ok_or_else(|| invalid("backend.pruner is NULL"))?;
        let rank = raw.rank as usize;
        if rank == 0 || raw.bos.is_null() || raw.eos.is_null() {
            return Err(invalid("the backend needs a positive rank and its bos and eos"));
        }
        let lexicon = Lexicon::open(Path::new(string(config.dictionary_path, "dictionary_path")?))?;
        let vocab = Vocab::load(Path::new(string(config.vocab_path, "vocab_path")?))?;
        let inter = match (raw.pruner_lower, raw.pruner_upper) {
            (None, None) => None,
            (Some(lower), Some(upper)) => {
                if raw.inter_bos.is_null() || raw.inter_eos.is_null() {
                    return Err(invalid("a backend with pruner_lower and pruner_upper needs inter_bos and inter_eos"));
                }
                Some((std::slice::from_raw_parts(raw.inter_bos, rank).to_vec(),
                      std::slice::from_raw_parts(raw.inter_eos, rank).to_vec(), lower, upper))
            }
            _ => return Err(invalid("pruner_lower and pruner_upper go together")),
        };
        let backend = ForeignBackend {
            raw,
            pruner,
            bos: std::slice::from_raw_parts(raw.bos, rank).to_vec(),
            eos: std::slice::from_raw_parts(raw.eos, rank).to_vec(),
            inter,
            owns_context: false,
        };
        let defaults = EngineConfig::default();
        let beam = if config.beam == 0 { defaults.beam } else { config.beam as usize };
        let english = match config.english_path.is_null() {
            true => None,
            false => Some(EnglishLexicon::open(Path::new(string(config.english_path, "english_path")?))?),
        };
        let self_cond = match config.self_cond {
            MITSUME_SELF_COND_AUTO => true,
            MITSUME_SELF_COND_OFF => false,
            other => return Err(invalid(&format!("unknown self_cond {other}"))),
        };
        let mut engine = Engine::new(lexicon, vocab, backend, EngineConfig { beam, self_cond, ..defaults })?;
        engine.backend_mut().owns_context = true;
        if let Some(english) = english {
            engine.set_english(english);
        }
        if let Some(path) = std::env::var_os(USER_LEXICON_ENV).filter(|p| !p.is_empty()) {
            engine.set_user_lexicon(UserLexicon::load(Path::new(&path))?);
        }
        if let Some(path) = std::env::var_os(HISTORY_ENV).filter(|p| !p.is_empty()) {
            engine.set_history(History::load(Path::new(&path))?);
        }
        if let Some(path) = std::env::var_os(ROMAJI_TABLE_ENV).filter(|p| !p.is_empty()) {
            engine.set_romaji_table(RomajiTable::load(Path::new(&path))?);
        }
        *out = Box::into_raw(Box::new(MitsumeEngine(engine, ForwardDagCache::default(), PrefixWindow::default())));
        Ok(())
    })
}

/// The row count of the surface table whose rows the dictionary has (`mitsume-dict --surface-table`), 0 if none.
///
/// # Safety
/// `engine` is NULL or open.

/// The dictionary's Mozc surfaces per reading (`mitsume-dict --top-n`), 0 for a NULL engine: the caller checks it
/// against the dictionary its pruner was trained with.
///
/// # Safety
/// `engine` is NULL or open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_dictionary_top_n(engine: *const MitsumeEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.0.lexicon().top_n() as u32)
}

/// Where the last conversion (`mitsume_convert`, `mitsume_conversion_open`, `mitsume_conversion_open_keys`) spent its
/// time, for profiling. MITSUME_ERROR_INVALID_ARGUMENT for a NULL argument.
///
/// # Safety
/// `engine` is NULL or open; `out` is NULL or valid for writing.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_last_timing(engine: *const MitsumeEngine, out: *mut MitsumeTiming) -> i32 {
    let (Some(engine), Some(out)) = (engine.as_ref(), out.as_mut()) else { return MITSUME_ERROR_INVALID_ARGUMENT };
    let t = engine.0.last_timing();
    let ns = |d: std::time::Duration| d.as_nanos() as u64;
    *out = MitsumeTiming {
        lattice_ns: ns(t.lattice), inputs_ns: ns(t.inputs), pruner_lower_ns: ns(t.pruner_lower),
        marginals_ns: ns(t.marginals), pruner_upper_ns: ns(t.pruner_upper), search_ns: ns(t.search),
        total_ns: ns(t.total),
    };
    MITSUME_OK
}

/// # Safety
/// `engine` is NULL or was returned by `mitsume_engine_open` and not closed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_close(engine: *mut MitsumeEngine) {
    if !engine.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(engine))));
    }
}

/// # Safety
/// `engine` is open; `context` is NULL or a string; `reading` is a string; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_convert(engine: *mut MitsumeEngine, context: *const c_char, reading: *const c_char,
                                         k: u32, out: *mut MitsumeCandidateList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let context = if context.is_null() { "" } else { string(context, "context")? };
        let reading = string(reading, "reading")?;
        *out = candidate_list(engine.0.convert(context, reading, k as usize)?);
        Ok(())
    })
}

fn c_string(text: &str) -> *mut c_char {
    CString::new(text.replace('\0', "")).unwrap_or_default().into_raw()
}

fn candidate_list(candidates: Vec<Candidate>) -> MitsumeCandidateList {
    let items: Box<[MitsumeCandidate]> = candidates
        .into_iter()
        .map(|c| MitsumeCandidate {
            text: c_string(&c.text), score: c.score, english: c.english, user: c.user, partial: c.partial,
            sign: c.sign,
        })
        .collect();
    MitsumeCandidateList { count: items.len(), items: Box::into_raw(items).cast() }
}

fn segment_list(conversion: &Conversion) -> MitsumeSegmentList {
    segments_of(conversion, conversion.segments())
}

/// `segments` of `conversion`, with their reading spans.
fn segments_of(conversion: &Conversion, segments: &[Segment]) -> MitsumeSegmentList {
    let items: Box<[MitsumeSegment]> = segments
        .iter()
        .map(|s| {
            let (start, end) = conversion.reading_span(s.start, s.end);
            MitsumeSegment { start: start as u32, end: end as u32, text: c_string(&conversion.text(&s.edges)) }
        })
        .collect();
    MitsumeSegmentList { count: items.len(), items: Box::into_raw(items).cast() }
}

/// # Safety
/// As `mitsume_convert`; `out` and `candidates` are writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_open(engine: *mut MitsumeEngine, context: *const c_char,
                                                 reading: *const c_char, k: u32, out: *mut *mut MitsumeConversion,
                                                 candidates: *mut MitsumeCandidateList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = ptr::null_mut();
        let candidates = candidates.as_mut().ok_or_else(|| invalid("candidates is NULL"))?;
        *candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let context = if context.is_null() { "" } else { string(context, "context")? };
        let conversion = engine.0.open(context, string(reading, "reading")?, k as usize)?;
        *candidates = candidate_list(conversion.candidates().to_vec());
        *out = Box::into_raw(Box::new(MitsumeConversion(conversion, None)));
        Ok(())
    })
}

/// # Safety
/// As `mitsume_conversion_open`; `keys` is a string; `chunks` points to `chunk_count` chunks with valid strings.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_open_keys(engine: *mut MitsumeEngine, context: *const c_char,
                                                      keys: *const c_char, chunks: *const MitsumeChunk,
                                                      chunk_count: usize, k: u32, out: *mut *mut MitsumeConversion,
                                                      candidates: *mut MitsumeCandidateList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = ptr::null_mut();
        let candidates = candidates.as_mut().ok_or_else(|| invalid("candidates is NULL"))?;
        *candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let context = if context.is_null() { "" } else { string(context, "context")? };
        if chunks.is_null() && chunk_count > 0 {
            return Err(invalid("chunks is NULL"));
        }
        let chunks: Vec<Chunk> = match chunk_count {
            0 => Vec::new(),
            _ => std::slice::from_raw_parts(chunks, chunk_count)
                .iter()
                .map(|c| Ok(Chunk { start: c.start as usize, end: c.end as usize, kana: string(c.kana, "chunk kana")?.to_string() }))
                .collect::<Result<_, Failure>>()?,
        };
        let conversion = engine.0.open_keys(context, string(keys, "keys")?, &chunks, k as usize)?;
        *candidates = candidate_list(conversion.candidates().to_vec());
        *out = Box::into_raw(Box::new(MitsumeConversion(conversion, None)));
        Ok(())
    })
}

/// # Safety
/// `conversion` is NULL or was returned by `mitsume_conversion_open` and not closed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_close(conversion: *mut MitsumeConversion) {
    if !conversion.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(conversion))));
    }
}

/// Clears a segment list for writing, and finds the conversion.
unsafe fn conversion_and_list<'a>(conversion: *mut MitsumeConversion, out: *mut MitsumeSegmentList)
    -> Result<(&'a mut Conversion, &'a mut MitsumeSegmentList), Failure> {
    let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
    *out = MitsumeSegmentList { items: ptr::null_mut(), count: 0 };
    let conversion = conversion.as_mut().ok_or_else(|| invalid("conversion is NULL"))?;
    Ok((&mut conversion.0, out))
}

/// # Safety
/// `conversion` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_split(conversion: *mut MitsumeConversion, candidate: u32,
                                                  out: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let (conversion, out) = conversion_and_list(conversion, out)?;
        conversion.split(candidate as usize)?;
        *out = segment_list(conversion);
        Ok(())
    })
}

/// # Safety
/// `conversion` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_candidate_segments(conversion: *mut MitsumeConversion, candidate: u32,
                                                               out: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let (conversion, out) = conversion_and_list(conversion, out)?;
        let segments = conversion.candidate_segments(candidate as usize)?;
        *out = segments_of(conversion, &segments);
        Ok(())
    })
}

/// # Safety
/// `conversion` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_take(conversion: *mut MitsumeConversion, first: u32, last: u32,
                                                 candidate: u32, out: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let (conversion, out) = conversion_and_list(conversion, out)?;
        conversion.take(first as usize, last as usize, candidate as usize)?;
        *out = segment_list(conversion);
        Ok(())
    })
}

/// # Safety
/// `engine` is the engine that opened `conversion`; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_segment_candidates(engine: *mut MitsumeEngine,
                                                               conversion: *mut MitsumeConversion, segment: u32,
                                                               k: u32, out: *mut MitsumeCandidateList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let conversion = conversion.as_mut().ok_or_else(|| invalid("conversion is NULL"))?;
        *out = candidate_list(engine.0.segment_candidates(&mut conversion.0, segment as usize, k as usize)?);
        Ok(())
    })
}

/// # Safety
/// `engine` is the engine that opened `conversion`; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_span_candidates(engine: *mut MitsumeEngine,
                                                            conversion: *mut MitsumeConversion, first: u32, last: u32,
                                                            k: u32, out: *mut MitsumeCandidateList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let conversion = conversion.as_mut().ok_or_else(|| invalid("conversion is NULL"))?;
        *out = candidate_list(engine.0.span_candidates(&mut conversion.0, first as usize, last as usize, k as usize)?);
        Ok(())
    })
}

/// Whether segments `first..=last` have signs among their candidates; false if there are no such segments.
///
/// # Safety
/// `engine` is NULL or the engine that opened `conversion`, which is NULL or open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_has_signs(engine: *const MitsumeEngine, conversion: *mut MitsumeConversion,
                                                      first: u32, last: u32) -> bool {
    let (Some(engine), Some(conversion)) = (engine.as_ref(), conversion.as_mut()) else { return false };
    catch_unwind(AssertUnwindSafe(|| engine.0.has_signs(&mut conversion.0, first as usize, last as usize))).unwrap_or(false)
}

/// # Safety
/// `conversion` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_choose(conversion: *mut MitsumeConversion, segment: u32, candidate: u32,
                                                   out: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let (conversion, out) = conversion_and_list(conversion, out)?;
        conversion.choose(segment as usize, candidate as usize)?;
        *out = segment_list(conversion);
        Ok(())
    })
}

/// # Safety
/// `conversion` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_choose_span(conversion: *mut MitsumeConversion, first: u32, last: u32,
                                                        candidate: u32, out: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let (conversion, out) = conversion_and_list(conversion, out)?;
        conversion.choose_span(first as usize, last as usize, candidate as usize)?;
        *out = segment_list(conversion);
        Ok(())
    })
}

/// # Safety
/// `engine` is the engine that opened `conversion`; `resized` and `out` are writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_resize(engine: *mut MitsumeEngine, conversion: *mut MitsumeConversion,
                                                   segment: u32, delta: i32, resized: *mut i32,
                                                   out: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let resized = resized.as_mut().ok_or_else(|| invalid("resized is NULL"))?;
        *resized = 0;
        let (conversion, out) = conversion_and_list(conversion, out)?;
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        *resized = engine.0.resize(conversion, segment as usize, delta as isize)? as i32;
        *out = segment_list(conversion);
        Ok(())
    })
}

/// # Safety
/// `conversion` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_pruned_dag(conversion: *const MitsumeConversion,
                                                       out: *mut MitsumeDagEdgeList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeDagEdgeList { items: ptr::null_mut(), count: 0, lattice_len: 0 };
        let conversion = conversion.as_ref().ok_or_else(|| invalid("conversion is NULL"))?;
        let Some(dag) = conversion.0.pruned_dag() else {
            return Ok(());
        };
        let mut protected_set = std::collections::HashSet::with_capacity(dag.protected_homophones.len());
        for &e in &dag.protected_homophones {
            protected_set.insert(e);
        }
        let items: Box<[MitsumeDagEdge]> = dag.edges.iter()
            .zip(&dag.marginals)
            .zip(&dag.attn_marginals)
            .map(|((&edge, &marginal), &attn_marginal)| {
                let (start, end, surface) = conversion.0.edge_info(edge);
                let (lstart, lend, _) = conversion.0.lattice_edge_info(edge);
                MitsumeDagEdge {
                    start: start as u32,
                    end: end as u32,
                    lattice_start: lstart as u32,
                    lattice_end: lend as u32,
                    surface: c_string(surface),
                    marginal,
                    attn_marginal,
                    protected_homophone: protected_set.contains(&edge),
                }
            }).collect();
        *out = MitsumeDagEdgeList {
            count: items.len(),
            items: Box::into_raw(items).cast(),
            lattice_len: conversion.0.lattice_len() as u32,
        };
        Ok(())
    })
}

/// mitsume-v1 Exact Additive Semi-Markov CRF Fusion over the conversion's Pruned DAG.
///
/// # Safety
/// `engine` and `conversion` are open; arrays are valid for `edge_count` / `trans_count`; `out` is writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mitsume_conversion_fuse_dag_lm(
    engine: *const MitsumeEngine,
    conversion: *mut MitsumeConversion,
    lm_bos: *const f32,
    lm_unary: *const f32,
    lm_eos: *const f32,
    edge_count: usize,
    trans_from: *const u32,
    trans_to: *const u32,
    trans_score: *const f32,
    trans_count: usize,
    pruner_weight: f32,
    k: u32,
    out: *mut MitsumeCandidateList,
) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        let conversion = conversion.as_mut().ok_or_else(|| invalid("conversion is NULL"))?;
        if edge_count > 0 && (lm_bos.is_null() || lm_unary.is_null() || lm_eos.is_null()) {
            return Err(invalid("lm_bos, lm_unary, or lm_eos is NULL"));
        }
        if trans_count > 0 && (trans_from.is_null() || trans_to.is_null() || trans_score.is_null()) {
            return Err(invalid("transition array is NULL"));
        }
        let bos = if edge_count == 0 { &[] } else { std::slice::from_raw_parts(lm_bos, edge_count) };
        let unary = if edge_count == 0 { &[] } else { std::slice::from_raw_parts(lm_unary, edge_count) };
        let eos = if edge_count == 0 { &[] } else { std::slice::from_raw_parts(lm_eos, edge_count) };
        let t_from = if trans_count == 0 { &[] } else { std::slice::from_raw_parts(trans_from, trans_count) };
        let t_to = if trans_count == 0 { &[] } else { std::slice::from_raw_parts(trans_to, trans_count) };
        let t_sc = if trans_count == 0 { &[] } else { std::slice::from_raw_parts(trans_score, trans_count) };
        let candidates = engine.0.fuse_dag_lm(
            &mut conversion.0, bos, unary, eos, t_from, t_to, t_sc, pruner_weight, k as usize,
        )?;
        *out = candidate_list(candidates);
        Ok(())
    })
}

/// # Safety
/// `list` is NULL or was filled by `mitsume_conversion_pruned_dag` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_dag_edge_list_free(list: *mut MitsumeDagEdgeList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            if !item.surface.is_null() {
                drop(CString::from_raw(item.surface));
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
    list.lattice_len = 0;
}

/// # Safety
/// `list` is NULL or was filled by this library and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_segment_list_free(list: *mut MitsumeSegmentList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            if !item.text.is_null() {
                drop(CString::from_raw(item.text));
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
}

/// # Safety
/// `list` is NULL or was filled by `mitsume_convert` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_candidate_list_free(list: *mut MitsumeCandidateList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            if !item.text.is_null() {
                drop(CString::from_raw(item.text));
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
}

#[no_mangle]
pub extern "C" fn mitsume_last_error_message() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

// ----------------------------------------------------------------------------
// User-registered words (`mitsume_core::user_lexicon`)

/// The kind's name (人名姓, 人名名, 地名, 組織, 製品/作品, 一般名詞, 固定句, 形容詞), as the lexicon file writes it; NULL for
/// an unknown kind. A static string.
#[no_mangle]
pub extern "C" fn mitsume_user_kind_name(kind: u32) -> *const c_char {
    const NAMES: [&CStr; 8] = [c"人名姓", c"人名名", c"地名", c"組織", c"製品/作品", c"一般名詞", c"固定句", c"形容詞"];
    match UserKind::from_index(kind) {
        Some(k) => NAMES[k.index() as usize].as_ptr(),
        None => ptr::null(),
    }
}

/// Replaces the engine's user lexicon with the file's (`mitsume_user_lexicon_save`'s TSV). The words are in every
/// conversion from then on.
///
/// # Safety
/// `engine` is open; `path` is a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_load(engine: *mut MitsumeEngine, path: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let lexicon = UserLexicon::load(Path::new(string(path, "path")?))?;
        engine.0.set_user_lexicon(lexicon);
        Ok(())
    })
}

/// Writes the engine's user lexicon to `path` (TSV: reading, surface, kind, count, last chosen).
///
/// # Safety
/// `engine` is open; `path` is a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_save(engine: *const MitsumeEngine, path: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        engine.0.user_lexicon().save(Path::new(string(path, "path")?))?;
        Ok(())
    })
}

/// Registers a word: `reading` (hiragana or katakana, or the spelling of a word typed in Latin letters), `surface`,
/// `kind` (MITSUME_USER_KIND_*), and its history (`count` uses, `last_selected` seconds since 1970-01-01T00:00:00Z,
/// 0 for never). An adjective (MITSUME_USER_KIND_ADJECTIVE) is registered in the form ending in い, and its other forms
/// come up too. A word of the same reading and surface is replaced, history included. It is in every conversion
/// from then on: no training, no reopening.
///
/// # Safety
/// `engine` is open; `reading` and `surface` are strings.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_add(engine: *mut MitsumeEngine, reading: *const c_char,
                                                  surface: *const c_char, kind: u32, count: u32, last_selected: i64) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let kind = UserKind::from_index(kind).ok_or_else(|| invalid(&format!("unknown user kind {kind}")))?;
        let entry = Entry {
            reading: string(reading, "reading")?.to_string(), surface: string(surface, "surface")?.to_string(), kind, count,
            last_selected: (last_selected > 0).then_some(last_selected as u64),
        };
        engine.0.user_lexicon_mut().add(entry)?;
        Ok(())
    })
}

/// Removes the word of `reading` and `surface`; *removed says whether it was there.
///
/// # Safety
/// `engine` is open; `reading` and `surface` are strings; `removed` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_remove(engine: *mut MitsumeEngine, reading: *const c_char,
                                                     surface: *const c_char, removed: *mut i32) -> i32 {
    guard(|| {
        let removed = removed.as_mut().ok_or_else(|| invalid("removed is NULL"))?;
        *removed = 0;
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        *removed = engine.0.user_lexicon_mut().remove(string(reading, "reading")?, string(surface, "surface")?) as i32;
        Ok(())
    })
}

/// The user chose the word of `reading` and `surface` (in a candidate, or a segment; an adjective in any of its forms):
/// one more use, at `now`
/// (seconds since 1970-01-01T00:00:00Z; 0 for the clock). *found says whether the word is registered.
///
/// # Safety
/// `engine` is open; `reading` and `surface` are strings; `found` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_record_use(engine: *mut MitsumeEngine, reading: *const c_char,
                                                         surface: *const c_char, now: i64, found: *mut i32) -> i32 {
    guard(|| {
        let found = found.as_mut().ok_or_else(|| invalid("found is NULL"))?;
        *found = 0;
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let now = if now > 0 {
            now as u64
        } else {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
        };
        *found = engine.0.user_lexicon_mut().record_use(string(reading, "reading")?, string(surface, "surface")?, now) as i32;
        Ok(())
    })
}

/// Removes every word.
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_clear(engine: *mut MitsumeEngine) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        engine.0.user_lexicon_mut().clear();
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MitsumeExtraDictStats {
    pub entry_count: usize,
    pub reading_count: usize,
    pub skipped_lines: usize,
    pub was_prebuilt: bool,
}

/// Compiles `src_path` (TSV, CSV, Mozc 5-col, SKK, or pre-compiled `MTSMDICT`) into a compact mmap-ready `.mdict`
/// binary at `dst_path`.
///
/// # Safety
/// `src_path` and `dst_path` are NUL-terminated UTF-8 strings; `out_stats` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_extra_dict_compile(src_path: *const c_char, dst_path: *const c_char,
                                                    out_stats: *mut MitsumeExtraDictStats) -> i32 {
    guard(|| {
        let src = string(src_path, "src_path")?;
        let dst = string(dst_path, "dst_path")?;
        let stats = mitsume_core::extra_dict::compile_file(Path::new(src), Path::new(dst))?;
        if let Some(out) = out_stats.as_mut() {
            *out = MitsumeExtraDictStats {
                entry_count: stats.entry_count,
                reading_count: stats.reading_count,
                skipped_lines: stats.skipped_lines,
                was_prebuilt: stats.was_prebuilt,
            };
        }
        Ok(())
    })
}

/// Loads or replaces an extra dictionary file under `id` (zero-copy mmap for `.mdict`).
///
/// # Safety
/// `engine` is open; `id` and `path` are strings; `out_entry_count` and `out_reading_count` are NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_add_extra_dict(engine: *mut MitsumeEngine, id: *const c_char,
                                                       path: *const c_char, out_entry_count: *mut usize,
                                                       out_reading_count: *mut usize) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let id = string(id, "id")?;
        let path = string(path, "path")?;
        let (entries, readings) = engine.0.add_extra_dict(id, Path::new(path))?;
        engine.1.clear();
        if let Some(out) = out_entry_count.as_mut() {
            *out = entries;
        }
        if let Some(out) = out_reading_count.as_mut() {
            *out = readings;
        }
        Ok(())
    })
}

/// Removes the extra dictionary registered under `id`.
///
/// # Safety
/// `engine` is open; `id` is a string; `removed` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_remove_extra_dict(engine: *mut MitsumeEngine, id: *const c_char,
                                                          removed: *mut i32) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let id = string(id, "id")?;
        let did_remove = engine.0.remove_extra_dict(id);
        if did_remove {
            engine.1.clear();
        }
        if let Some(out) = removed.as_mut() {
            *out = did_remove as i32;
        }
        Ok(())
    })
}

/// Removes all loaded extra dictionaries.
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_clear_extra_dicts(engine: *mut MitsumeEngine) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        engine.0.clear_extra_dicts();
        engine.1.clear();
        Ok(())
    })
}

/// Number of currently loaded extra dictionaries; 0 for NULL.
///
/// # Safety
/// `engine` is NULL or open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_extra_dict_count(engine: *const MitsumeEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.0.extra_dict_count() as u32)
}

/// How many words are registered; 0 for NULL.
///
/// # Safety
/// `engine` is NULL or open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_count(engine: *const MitsumeEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.0.user_lexicon().len() as u32)
}

/// Every registered word, in the order they were added. Free *out with mitsume_user_entry_list_free.
///
/// # Safety
/// `engine` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_lexicon_list(engine: *const MitsumeEngine, out: *mut MitsumeUserEntryList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeUserEntryList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        let items: Box<[MitsumeUserEntry]> = engine.0.user_lexicon().entries().iter()
            .map(|e| MitsumeUserEntry {
                reading: c_string(&e.reading), surface: c_string(&e.surface), kind: e.kind.index(), count: e.count,
                last_selected: e.last_selected.map_or(0, |t| t as i64),
            })
            .collect();
        *out = MitsumeUserEntryList { count: items.len(), items: Box::into_raw(items).cast() };
        Ok(())
    })
}

/// # Safety
/// `list` is NULL or was filled by `mitsume_user_lexicon_list` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_user_entry_list_free(list: *mut MitsumeUserEntryList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            for text in [item.reading, item.surface] {
                if !text.is_null() {
                    drop(CString::from_raw(text));
                }
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
}

/// The fixed bonuses on the user's words' pruner scores: `a` on every one (half of it for a reading of one or two
/// characters), and the history's `b × ln(1 + count)`, halved every `half_life_days` since the word was last chosen
/// (0 or less: no decay). The defaults are 4, 1 and 30.
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_user_scoring(engine: *mut MitsumeEngine, a: f32, b: f32, half_life_days: f32) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        if !(a.is_finite() && b.is_finite() && half_life_days.is_finite()) {
            return Err(invalid("the user scoring must be finite"));
        }
        engine.0.set_user_scoring(Scoring { a, b, half_life_days });
        Ok(())
    })
}

/// Fixes the user's word over lattice positions [start, end) of `conversion` (reading characters; with English words
/// over keys, the lattice positions as mitsume_conversion_resize counts them): only the registered words inside the
/// span stay, every other edge inside it and every edge across either end is dropped, and the whole reading is
/// converted again over the same lattice and scores (pruner does not run again). *candidates gets the new whole-
/// reading candidates (best first, every one through a registered word; they replace the conversion's), *segments
/// the best one's segments (the conversion is being edited from then on, as after mitsume_conversion_split). An
/// error when no registered word lies inside the span.
///
/// # Safety
/// `engine` is the engine that opened `conversion`; `candidates` and `segments` are writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_fix_user_span(engine: *mut MitsumeEngine, conversion: *mut MitsumeConversion,
                                                          start: u32, end: u32, candidates: *mut MitsumeCandidateList,
                                                          segments: *mut MitsumeSegmentList) -> i32 {
    guard(|| {
        let candidates = candidates.as_mut().ok_or_else(|| invalid("candidates is NULL"))?;
        *candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let (conversion, segments) = conversion_and_list(conversion, segments)?;
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let found = engine.0.fix_user_span(conversion, start as usize, end as usize)?;
        *candidates = candidate_list(found);
        *segments = segment_list(conversion);
        Ok(())
    })
}

// ----------------------------------------------------------------------------
// Confirmed commit history (`mitsume_core::history`)

fn clock(now: i64) -> Option<u64> {
    (now > 0).then_some(now as u64)
}

/// The user committed `segments` (in order, not overlapping, inside `reading`; gaps allowed) of `reading` at `now`
/// (seconds since 1970-01-01T00:00:00Z; 0 for the clock): the history learns them, and a segment that is a registered
/// word counts as one more use of it instead.
///
/// # Safety
/// `engine` is open; `reading` is a string; `segments` points to `count` segments with valid strings.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_commit(engine: *mut MitsumeEngine, reading: *const c_char,
                                                segments: *const MitsumeCommitSegment, count: usize, now: i64) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        if segments.is_null() && count > 0 {
            return Err(invalid("segments is NULL"));
        }
        let segments: Vec<Committed> = match count {
            0 => Vec::new(),
            _ => std::slice::from_raw_parts(segments, count).iter()
                .map(|s| Ok(Committed { start: s.start as usize, end: s.end as usize,
                                        surface: string(s.surface, "segment surface")?.to_string(), chosen: s.chosen }))
                .collect::<Result<_, Failure>>()?,
        };
        engine.0.commit(string(reading, "reading")?, &segments, clock(now))?;
        Ok(())
    })
}

/// Commits `conversion` as it stands: its segments being edited (after mitsume_conversion_split; candidate 0 before
/// it), or with `candidate` 0 or more, that whole candidate. Each segment counts as chosen unless the first candidate
/// spells its span the same way; segments with English words or keys as typed are not learned.
///
/// # Safety
/// `engine` is the engine that opened `conversion`.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_commit(engine: *mut MitsumeEngine, conversion: *const MitsumeConversion,
                                                   candidate: i32, now: i64) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let conversion = &conversion.as_ref().ok_or_else(|| invalid("conversion is NULL"))?.0;
        let segments = conversion.committed((candidate >= 0).then_some(candidate as usize))?;
        let reading = conversion.reading().to_string();
        engine.0.commit(&reading, &segments, clock(now))?;
        Ok(())
    })
}

/// Replaces the engine's history with the file's (the TSV mitsume_history_save writes).
///
/// # Safety
/// `engine` is open; `path` is a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_load(engine: *mut MitsumeEngine, path: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let mut history = History::load(Path::new(string(path, "path")?))?;
        history.set_capacity(engine.0.history().capacity());
        engine.0.set_history(history);
        Ok(())
    })
}

/// Writes the engine's history to `path`.
///
/// # Safety
/// `engine` is open; `path` is a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_save(engine: *const MitsumeEngine, path: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        engine.0.history().save(Path::new(string(path, "path")?))?;
        Ok(())
    })
}

/// Forgets everything learned.
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_clear(engine: *mut MitsumeEngine) -> i32 {
    guard(|| {
        engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?.0.history_mut().clear();
        Ok(())
    })
}

/// How many items are learned (spellings and numbers' formats); 0 for NULL.
///
/// # Safety
/// `engine` is NULL or open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_count(engine: *const MitsumeEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.0.history().len() as u32)
}

/// Forgets the learned spelling of `reading` and `surface`; *removed says whether it was there.
///
/// # Safety
/// `engine` is open; `reading` and `surface` are strings; `removed` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_forget(engine: *mut MitsumeEngine, reading: *const c_char,
                                                surface: *const c_char, removed: *mut i32) -> i32 {
    guard(|| {
        let removed = removed.as_mut().ok_or_else(|| invalid("removed is NULL"))?;
        *removed = 0;
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        *removed = engine.0.history_mut().forget(string(reading, "reading")?, string(surface, "surface")?) as i32;
        Ok(())
    })
}

/// The most spellings kept (at least 1; the default 10,000); the least recently committed are dropped first.
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_set_capacity(engine: *mut MitsumeEngine, capacity: u32) -> i32 {
    guard(|| {
        engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?.0.history_mut().set_capacity(capacity as usize);
        Ok(())
    })
}

/// Every learned item: the spellings, oldest first, then the numbers' formats. Free *out with
/// mitsume_history_item_list_free.
///
/// # Safety
/// `engine` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_list(engine: *const MitsumeEngine, out: *mut MitsumeHistoryItemList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeHistoryItemList { items: ptr::null_mut(), count: 0 };
        let history = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?.0.history();
        let spellings = history.by_time().into_iter().map(|i| MitsumeHistoryItem {
            reading: c_string(&i.reading), surface: c_string(&i.surface), kind: i.class.index(), format: 0,
            count: i.count, chosen: i.chosen, last: i.last as i64,
        });
        let numbers = history.numbers().iter().map(|n| MitsumeHistoryItem {
            reading: c_string(""), surface: c_string(&n.counter), kind: MITSUME_HISTORY_CLASS_NUMBER,
            format: n.format.index(), count: n.count, chosen: n.chosen, last: n.last as i64,
        });
        let items: Box<[MitsumeHistoryItem]> = spellings.chain(numbers).collect();
        *out = MitsumeHistoryItemList { count: items.len(), items: Box::into_raw(items).cast() };
        Ok(())
    })
}

/// # Safety
/// `list` is NULL or was filled by `mitsume_history_list` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_history_item_list_free(list: *mut MitsumeHistoryItemList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            for text in [item.reading, item.surface] {
                if !text.is_null() {
                    drop(CString::from_raw(text));
                }
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
}

/// The weights of the history's bonuses: weight × ln(1 + times chosen + default_weight × times kept), halved every
/// half_life_days (0 or less: no decay), times short_weight for a reading of one or two characters, times 1 + context
/// × the share of the reading around the match that is the one the item was last committed in. The weight is the
/// class's (kana, latin, word) against the span's other spellings in the item's script, `mixed` against other
/// scripts (書き分け).
///
/// # Safety
/// `engine` is open; `scoring` points to a valid structure.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_history_scoring(engine: *mut MitsumeEngine,
                                                            scoring: *const MitsumeHistoryScoring) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let s = *scoring.as_ref().ok_or_else(|| invalid("scoring is NULL"))?;
        let values = [s.kana, s.latin, s.word, s.number, s.mixed, s.default_weight, s.short_weight, s.half_life_days, s.context,
                      s.cap, s.kept_cap];
        if !values.iter().all(|v| v.is_finite()) {
            return Err(invalid("the history scoring must be finite"));
        }
        engine.0.set_history_scoring(HistoryScoring {
            kana: s.kana, latin: s.latin, word: s.word, number: s.number, mixed: s.mixed, default: s.default_weight,
            short: s.short_weight, half_life_days: s.half_life_days, context: s.context, cap: s.cap, kept_cap: s.kept_cap,
        });
        Ok(())
    })
}

/// The engine's weights of the history's bonuses (the defaults, until set).
///
/// # Safety
/// `engine` is open; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_history_scoring(engine: *const MitsumeEngine, out: *mut MitsumeHistoryScoring) -> i32 {
    guard(|| {
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        let s = engine.0.history_scoring();
        *out = MitsumeHistoryScoring {
            kana: s.kana, latin: s.latin, word: s.word, number: s.number, mixed: s.mixed, default_weight: s.default,
            short_weight: s.short, half_life_days: s.half_life_days, context: s.context, cap: s.cap, kept_cap: s.kept_cap,
        };
        Ok(())
    })
}

/// The user's width for Latin letters, digits and symbols: MITSUME_CHAR_WIDTH_AUTO (the model's and the history's),
/// _HALF or _FULL (of two spellings that differ only in width, the preferred one).
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_char_width(engine: *mut MitsumeEngine, width: u32) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let width = match width {
            MITSUME_CHAR_WIDTH_AUTO => CharWidth::Auto,
            MITSUME_CHAR_WIDTH_HALF => CharWidth::Half,
            MITSUME_CHAR_WIDTH_FULL => CharWidth::Full,
            other => return Err(invalid(&format!("unknown char width {other}"))),
        };
        engine.0.set_char_width(width);
        Ok(())
    })
}

/// The newest version of Unicode Emoji whose emoji are offered: (15, 1) for E15.1, (0, 0) for no signs at all.
///
/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_emoji(engine: *mut MitsumeEngine, major: u8, minor: u8) -> i32 {
    guard(|| {
        engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?.0.set_emoji(signs::Version(major, minor));
        Ok(())
    })
}

/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_style(engine: *mut MitsumeEngine, numerals: u32, alnum_width: u32,
                                                   symbol_width: u32, native_counts: u32) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let value = |name: &str, v: u32| -> Result<u8, _> {
            if v <= 2 { Ok(v as u8) } else { Err(invalid(&format!("{name} {v}: not 0, 1 or 2"))) }
        };
        let style = Style {
            numerals: value("numerals", numerals)?, alnum_width: value("alnum_width", alnum_width)?,
            symbol_width: value("symbol_width", symbol_width)?, native_counts: value("native_counts", native_counts)?,
        };
        engine.0.set_style(style);
        Ok(())
    })
}

/// # Safety
/// `engine` is open or NULL.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_reads_style(engine: *const MitsumeEngine) -> bool {
    engine.as_ref().is_some_and(|e| e.0.reads_style())
}

/// # Safety
/// `engine` is open or NULL.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_reads_history(engine: *const MitsumeEngine) -> bool {
    engine.as_ref().is_some_and(|e| e.0.reads_history())
}

/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_input_history(engine: *mut MitsumeEngine, on: bool) -> i32 {
    guard(|| {
        engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?.0.set_input_history_enabled(on);
        Ok(())
    })
}

/// # Safety
/// `engine` is open; `segments` points to `count` segments whose strings are valid (NULL if `count` is 0);
/// `recorded` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_record(engine: *mut MitsumeEngine, segments: *const MitsumeInputSegment,
                                                      count: usize, recorded: *mut bool) -> i32 {
    guard(|| {
        if let Some(recorded) = recorded.as_mut() {
            *recorded = false;
        }
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        if count > 0 && segments.is_null() {
            return Err(invalid("segments is NULL"));
        }
        let raw = if count == 0 { &[][..] } else { std::slice::from_raw_parts(segments, count) };
        let mut pairs = Vec::with_capacity(raw.len());
        for segment in raw {
            pairs.push((string(segment.reading, "a segment's reading")?, string(segment.surface, "a segment's surface")?));
        }
        let done = engine.0.record_input(&pairs);
        if let Some(recorded) = recorded.as_mut() {
            *recorded = done;
        }
        Ok(())
    })
}

/// # Safety
/// `engine` is open; `path` is a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_load(engine: *mut MitsumeEngine, path: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let mut history = InputHistory::load(Path::new(string(path, "path")?))?;
        history.set_capacity(engine.0.input_history().capacity());
        engine.0.set_input_history(history);
        Ok(())
    })
}

/// # Safety
/// `engine` is open; `path` is a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_save(engine: *const MitsumeEngine, path: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        engine.0.input_history().save(Path::new(string(path, "path")?))?;
        Ok(())
    })
}

/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_clear(engine: *mut MitsumeEngine) -> i32 {
    guard(|| {
        engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?.0.input_history_mut().clear();
        Ok(())
    })
}

/// # Safety
/// `engine` is open or NULL.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_count(engine: *const MitsumeEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.0.input_history().len() as u32)
}

/// # Safety
/// `engine` is open; `items` is NULL or a string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_set_items(engine: *mut MitsumeEngine, items: *const c_char) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let items = match items.is_null() {
            true => None,
            false => Some(input_history::items_from_json(string(items, "items")?)?),
        };
        engine.0.set_history_items(items);
        Ok(())
    })
}

/// # Safety
/// `engine` is open; `reading` is a string; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_recall(engine: *const MitsumeEngine, reading: *const c_char,
                                                      out: *mut MitsumeInputHistoryItemList) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeInputHistoryItemList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        let items: Box<[MitsumeInputHistoryItem]> = engine.0.history_items(string(reading, "reading")?).into_iter()
            .map(|i| MitsumeInputHistoryItem {
                reading: c_string(&i.reading), surface: c_string(&i.surface), count: i.count, age: i.age,
                part_of_speech: i.pos, left: c_string(&i.left), right: c_string(&i.right),
            })
            .collect();
        *out = MitsumeInputHistoryItemList { count: items.len(), items: Box::into_raw(items).cast() };
        Ok(())
    })
}

/// # Safety
/// `list` is NULL or was filled by `mitsume_input_history_recall` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_input_history_item_list_free(list: *mut MitsumeInputHistoryItemList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            for text in [item.reading, item.surface, item.left, item.right] {
                if !text.is_null() {
                    drop(CString::from_raw(text));
                }
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
}

// ---------- Shared Pruner Preprocessing & EdgeStack Topology FFI ----------

/// # Safety
/// `unique_surfaces` points to `unique_count * MITSUME_SURFACE_WIDTH` u32s; `out_lengths` points to `unique_count` i32s.
#[no_mangle]
pub unsafe extern "C" fn mitsume_pruner_surface_lengths(
    unique_surfaces: *const u32,
    unique_count: usize,
    out_lengths: *mut i32,
) -> i32 {
    guard(|| {
        if unique_count == 0 {
            return Ok(());
        }
        if unique_surfaces.is_null() || out_lengths.is_null() {
            return Err(invalid("NULL pointer in mitsume_pruner_surface_lengths"));
        }
        let rows = std::slice::from_raw_parts(unique_surfaces.cast::<[u32; MAX_SURFACE_CHARS]>(), unique_count);
        let lens = surface_lengths(rows);
        ptr::copy_nonoverlapping(lens.as_ptr(), out_lengths, unique_count);
        Ok(())
    })
}

/// # Safety
/// `unique_surfaces` has `unique_count * 12` u32s; `word_hash_24` has 24 i64s; `out_buckets` has `unique_count * 2` i32s.
#[no_mangle]
pub unsafe extern "C" fn mitsume_pruner_surface_buckets(
    unique_surfaces: *const u32,
    unique_count: usize,
    word_hash_24: *const i64,
    buckets: i32,
    out_buckets: *mut i32,
) -> i32 {
    guard(|| {
        if unique_count == 0 {
            return Ok(());
        }
        if unique_surfaces.is_null() || word_hash_24.is_null() || out_buckets.is_null() {
            return Err(invalid("NULL pointer in mitsume_pruner_surface_buckets"));
        }
        let rows = std::slice::from_raw_parts(unique_surfaces.cast::<[u32; MAX_SURFACE_CHARS]>(), unique_count);
        let raw_wh = std::slice::from_raw_parts(word_hash_24, MAX_SURFACE_CHARS * 2);
        let mut wh = [[0i64; MAX_SURFACE_CHARS]; 2];
        wh[0].copy_from_slice(&raw_wh[0..MAX_SURFACE_CHARS]);
        wh[1].copy_from_slice(&raw_wh[MAX_SURFACE_CHARS..MAX_SURFACE_CHARS * 2]);
        let res = surface_word_buckets(rows, &wh, buckets);
        if !res.is_empty() {
            ptr::copy_nonoverlapping(res.as_ptr(), out_buckets, res.len());
        }
        Ok(())
    })
}

/// # Safety
/// Input arrays have `edge_count` elements; `out_k` is writable; non-NULL output buffers have sufficient capacity.
#[no_mangle]
pub unsafe extern "C" fn mitsume_pruner_edge_stack_plan(
    edge_starts: *const i32,
    edge_ends: *const i32,
    marginals: *const f32,
    edge_count: usize,
    n_reading: usize,
    per_char: f64,
    min_keep: usize,
    out_k: *mut usize,
    out_indices: *mut i32,
    out_rel: *mut u8,
    out_log_m: *mut f32,
) -> i32 {
    guard(|| {
        let out_k = out_k.as_mut().ok_or_else(|| invalid("out_k is NULL"))?;
        if edge_count == 0 {
            *out_k = 0;
            return Ok(());
        }
        if edge_starts.is_null() || edge_ends.is_null() || marginals.is_null() {
            return Err(invalid("NULL input pointer in mitsume_pruner_edge_stack_plan"));
        }
        let starts = std::slice::from_raw_parts(edge_starts, edge_count);
        let ends = std::slice::from_raw_parts(edge_ends, edge_count);
        let margs = std::slice::from_raw_parts(marginals, edge_count);
        let plan = EdgeStackPlan::build(starts, ends, margs, n_reading, per_char, min_keep);
        *out_k = plan.k;
        if !out_indices.is_null() {
            ptr::copy_nonoverlapping(plan.indices.as_ptr(), out_indices, plan.indices.len());
        }
        if !out_rel.is_null() {
            ptr::copy_nonoverlapping(plan.rel.as_ptr(), out_rel, plan.rel.len());
        }
        if !out_log_m.is_null() {
            ptr::copy_nonoverlapping(plan.log_m.as_ptr(), out_log_m, plan.log_m.len());
        }
        Ok(())
    })
}

// ---------- Unified 3-Tier CharLM Orchestrator FFI ----------

#[repr(C)]
pub struct MitsumeForwardDagPlan {
    pub ctx_slice: *const c_char,
    pub prefix_hit: bool,
    pub prefix_ids: *const i32,
    pub prefix_len: usize,
    pub dag_toks: *const i32,
    pub dag_pos: *const i32,
    pub dag_len: usize,
    pub reuse_tokens: usize,
    pub mask: *const f32,
    pub mask_rows: usize,
    pub mask_cols: usize,
    pub q_rows: *const i32,
    pub q_toks: *const i32,
    pub n_queries: usize,
}

#[repr(C)]
pub struct MitsumeReverseDagPlan {
    pub toks: *const i32,
    pub pos: *const i32,
    pub seq_len: usize,
    pub mask: *const f32,
    pub q_rows: *const i32,
    pub q_toks: *const i32,
    pub n_queries: usize,
}

#[repr(C)]
pub struct MitsumeExactForwardPlan {
    pub ctx_slice: *const c_char,
    pub prefix_ids: *const i32,
    pub prefix_len: usize,
    pub targets: *const i32,
    pub keep: *const f32,
    pub n_cands: usize,
    pub max_c: usize,
}

#[repr(C)]
pub struct MitsumeExactReversePlan {
    pub inputs: *const i32,
    pub targets: *const i32,
    pub out_mask: *const f32,
    pub ctx_mask: *const f32,
    pub n_cands: usize,
    pub seq_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MitsumeThreeTierConfig {
    pub rw: f32,
    pub rc: f32,
    pub pruner_weight: f32,
    pub rev_gate: f32,
    pub verify_gate: f32,
    pub prior_weight: f32,
    pub finalist_gap: f32,
    pub max_finalists: u32,
    pub has_exact_pruner_weight: bool,
    pub exact_pruner_weight: f32,
}

#[repr(C)]
#[derive(Default)]
pub struct MitsumeLmTiming {
    pub fwd_ns: u64,
    pub rev_ns: u64,
    pub fuse_ns: u64,
}

pub type EvalDagForwardFn =
    unsafe extern "C" fn(*mut c_void, *const MitsumeForwardDagPlan, *mut f32) -> i32;
pub type EvalDagReverseFn =
    unsafe extern "C" fn(*mut c_void, *const MitsumeReverseDagPlan, *mut f32) -> i32;
pub type EvalExactForwardFn =
    unsafe extern "C" fn(*mut c_void, *const MitsumeExactForwardPlan, *mut f32) -> i32;
pub type EvalExactReverseFn =
    unsafe extern "C" fn(*mut c_void, *const MitsumeExactReversePlan, *mut f32, *mut f32) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MitsumeLmBackend {
    pub context: *mut c_void,
    pub max_context: u32,
    pub rev_max_context: u32,
    pub rev_bos: i32,
    pub has_reverse: bool,
    pub eval_dag_forward: Option<EvalDagForwardFn>,
    pub eval_dag_reverse: Option<EvalDagReverseFn>,
    pub eval_exact_forward: Option<EvalExactForwardFn>,
    pub eval_exact_reverse: Option<EvalExactReverseFn>,
}

struct ForeignLmBackend {
    raw: MitsumeLmBackend,
}

impl LmBackend for ForeignLmBackend {
    fn max_context(&self) -> usize {
        self.raw.max_context as usize
    }
    fn rev_max_context(&self) -> usize {
        self.raw.rev_max_context as usize
    }
    fn rev_bos(&self) -> i32 {
        self.raw.rev_bos
    }
    fn has_reverse(&self) -> bool {
        self.raw.has_reverse
    }
    fn eval_dag_forward(&mut self, plan: &ForwardDagPlan) -> Result<Vec<f32>, String> {
        let cb = self.raw.eval_dag_forward.ok_or("lm.eval_dag_forward is NULL")?;
        let c_ctx = CString::new(plan.ctx_slice.as_str()).unwrap_or_default();
        let c_plan = MitsumeForwardDagPlan {
            ctx_slice: c_ctx.as_ptr(),
            prefix_hit: plan.prefix_hit,
            prefix_ids: plan.prefix_ids.as_ptr(),
            prefix_len: plan.prefix_len,
            dag_toks: plan.dag_toks.as_ptr(),
            dag_pos: plan.dag_pos.as_ptr(),
            dag_len: plan.dag_toks.len(),
            reuse_tokens: plan.reuse_tokens,
            mask: if plan.mask.is_empty() { ptr::null() } else { plan.mask.as_ptr() },
            mask_rows: plan.mask_rows,
            mask_cols: plan.mask_cols,
            q_rows: plan.q_rows.as_ptr(),
            q_toks: plan.q_toks.as_ptr(),
            n_queries: plan.q_rows.len(),
        };
        let mut out = vec![0.0f32; plan.q_rows.len()];
        let rc = unsafe { cb(self.raw.context, &c_plan, out.as_mut_ptr()) };
        if rc == 0 { Ok(out) } else { Err(format!("eval_dag_forward returned {rc}")) }
    }
    fn eval_dag_reverse(&mut self, plan: &ReverseDagPlan) -> Result<Vec<f32>, String> {
        let cb = self.raw.eval_dag_reverse.ok_or("lm.eval_dag_reverse is NULL")?;
        let c_plan = MitsumeReverseDagPlan {
            toks: plan.toks.as_ptr(),
            pos: plan.pos.as_ptr(),
            seq_len: plan.toks.len(),
            mask: plan.mask.as_ptr(),
            q_rows: plan.q_rows.as_ptr(),
            q_toks: plan.q_toks.as_ptr(),
            n_queries: plan.q_rows.len(),
        };
        let mut out = vec![0.0f32; plan.q_rows.len()];
        let rc = unsafe { cb(self.raw.context, &c_plan, out.as_mut_ptr()) };
        if rc == 0 { Ok(out) } else { Err(format!("eval_dag_reverse returned {rc}")) }
    }
    fn eval_exact_forward(&mut self, plan: &ExactForwardPlan) -> Result<Vec<f32>, String> {
        let cb = self.raw.eval_exact_forward.ok_or("lm.eval_exact_forward is NULL")?;
        let c_ctx = CString::new(plan.ctx_slice.as_str()).unwrap_or_default();
        let c_plan = MitsumeExactForwardPlan {
            ctx_slice: c_ctx.as_ptr(),
            prefix_ids: plan.prefix_ids.as_ptr(),
            prefix_len: plan.prefix_ids.len(),
            targets: plan.targets.as_ptr(),
            keep: plan.keep.as_ptr(),
            n_cands: plan.n_cands,
            max_c: plan.max_c,
        };
        let mut out = vec![0.0f32; plan.n_cands];
        let rc = unsafe { cb(self.raw.context, &c_plan, out.as_mut_ptr()) };
        if rc == 0 { Ok(out) } else { Err(format!("eval_exact_forward returned {rc}")) }
    }
    fn eval_exact_reverse(&mut self, plan: &ExactReversePlan) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cb = self.raw.eval_exact_reverse.ok_or("lm.eval_exact_reverse is NULL")?;
        let c_plan = MitsumeExactReversePlan {
            inputs: plan.inputs.as_ptr(),
            targets: plan.targets.as_ptr(),
            out_mask: plan.out_mask.as_ptr(),
            ctx_mask: plan.ctx_mask.as_ptr(),
            n_cands: plan.n_cands,
            seq_len: plan.seq_len,
        };
        let mut out_rev = vec![0.0f32; plan.n_cands];
        let mut out_ctx = vec![0.0f32; plan.n_cands];
        let rc = unsafe { cb(self.raw.context, &c_plan, out_rev.as_mut_ptr(), out_ctx.as_mut_ptr()) };
        if rc == 0 { Ok((out_rev, out_ctx)) } else { Err(format!("eval_exact_reverse returned {rc}")) }
    }
}

/// # Safety
/// All non-NULL pointers must be valid for the duration of the call; `out_candidates` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_conversion_fuse_three_tier(
    engine: *mut MitsumeEngine,
    conversion: *mut MitsumeConversion,
    context: *const c_char,
    limit: u32,
    cfg: *const MitsumeThreeTierConfig,
    lm: *const MitsumeLmBackend,
    out_candidates: *mut MitsumeCandidateList,
    out_order: *mut *mut u32,
    out_order_count: *mut usize,
    out_timing: *mut MitsumeLmTiming,
) -> i32 {
    guard(|| {
        let out_candidates = out_candidates.as_mut().ok_or_else(|| invalid("out_candidates is NULL"))?;
        *out_candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        if let Some(p) = out_order.as_mut() {
            *p = ptr::null_mut();
        }
        if let Some(c) = out_order_count.as_mut() {
            *c = 0;
        }
        if let Some(t) = out_timing.as_mut() {
            *t = MitsumeLmTiming::default();
        }
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let conv = conversion.as_mut().ok_or_else(|| invalid("conversion is NULL"))?;
        let ctx = if context.is_null() { "" } else { string(context, "context")? };
        let raw_cfg = *cfg.as_ref().ok_or_else(|| invalid("cfg is NULL"))?;
        let raw_lm = *lm.as_ref().ok_or_else(|| invalid("lm is NULL"))?;
        let tt_cfg = ThreeTierConfig {
            rw: raw_cfg.rw,
            rc: raw_cfg.rc,
            pruner_weight: raw_cfg.pruner_weight,
            rev_gate: raw_cfg.rev_gate,
            verify_gate: raw_cfg.verify_gate,
            prior_weight: raw_cfg.prior_weight,
            exact_pruner_weight: raw_cfg.has_exact_pruner_weight.then_some(raw_cfg.exact_pruner_weight),
            finalist_gap: raw_cfg.finalist_gap,
            max_finalists: raw_cfg.max_finalists as usize,
        };
        let mut backend = ForeignLmBackend { raw: raw_lm };
        let res = run_three_tier(
            &engine.0,
            &mut conv.0,
            ctx,
            limit as usize,
            tt_cfg,
            &mut engine.1,
            &mut backend,
        )?;
        conv.1 = Some(res.candidates.clone());
        *out_candidates = candidate_list(res.candidates);
        if let (Some(ord), Some(op), Some(oc)) = (res.order, out_order.as_mut(), out_order_count.as_mut()) {
            let boxed: Box<[u32]> = ord.into_iter().map(|i| i as u32).collect();
            *oc = boxed.len();
            *op = Box::into_raw(boxed).cast();
        }
        if let Some(t) = out_timing.as_mut() {
            t.fwd_ns = res.fwd_time.as_nanos() as u64;
            t.rev_ns = res.rev_time.as_nanos() as u64;
            t.fuse_ns = res.fuse_time.as_nanos() as u64;
        }
        Ok(())
    })
}

/// # Safety
/// `order` is NULL or was returned by `mitsume_conversion_fuse_three_tier` with `count` elements.
#[no_mangle]
pub unsafe extern "C" fn mitsume_order_free(order: *mut u32, count: usize) {
    if !order.is_null() {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(order, count)));
    }
}

/// # Safety
/// `engine` is open or NULL.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_clear_lm_cache(engine: *mut MitsumeEngine) {
    if let Some(e) = engine.as_mut() {
        e.1.clear();
        e.2.clear();
    }
}

/// # Safety
/// `engine` is open; `context` is NULL or a NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_mark_lm_prefix_cached(
    engine: *mut MitsumeEngine,
    context: *const c_char,
    max_context: u32,
) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let ctx = if context.is_null() { "" } else { string(context, "context")? };
        let (slice, ids) = encode_forward_prefix(engine.0.vocab(), ctx, max_context as usize);
        engine.1.mark_prefix_cached(slice, ids.len());
        Ok(())
    })
}

#[repr(C)]
pub struct MitsumePromotedClause {
    pub reading: *mut c_char,
    pub surface: *mut c_char,
}

#[repr(C)]
pub struct MitsumeLiveSlice {
    pub effective_context: *mut c_char,
    pub promoted_reading_bytes: usize,
    pub clauses: *mut MitsumePromotedClause,
    pub clause_count: usize,
}

/// # Safety
/// `engine` is open; `context` is NULL or UTF-8; `reading` is UTF-8; `out_slice` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_live_prepare(
    engine: *mut MitsumeEngine,
    context: *const c_char,
    reading: *const c_char,
    out_slice: *mut MitsumeLiveSlice,
) -> i32 {
    guard(|| {
        let out_slice = out_slice.as_mut().ok_or_else(|| invalid("out_slice is NULL"))?;
        *out_slice = MitsumeLiveSlice {
            effective_context: ptr::null_mut(),
            promoted_reading_bytes: 0,
            clauses: ptr::null_mut(),
            clause_count: 0,
        };
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let ctx = if context.is_null() { "" } else { string(context, "context")? };
        let read = string(reading, "reading")?;
        let slice = engine.2.prepare(ctx, read);
        let eff_ctx = CString::new(slice.effective_context.replace('\0', "")).unwrap_or_default().into_raw();
        let clauses: Box<[MitsumePromotedClause]> = engine
            .2
            .clauses()
            .iter()
            .map(|c| MitsumePromotedClause {
                reading: CString::new(c.reading.replace('\0', "")).unwrap_or_default().into_raw(),
                surface: CString::new(c.surface.replace('\0', "")).unwrap_or_default().into_raw(),
            })
            .collect();
        let clause_count = clauses.len();
        let clauses_ptr = if clause_count == 0 {
            ptr::null_mut()
        } else {
            Box::into_raw(clauses).cast()
        };
        *out_slice = MitsumeLiveSlice {
            effective_context: eff_ctx,
            promoted_reading_bytes: slice.promoted_reading_bytes,
            clauses: clauses_ptr,
            clause_count,
        };
        Ok(())
    })
}

/// # Safety
/// `slice` is NULL or was filled by `mitsume_engine_live_prepare` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_live_slice_free(slice: *mut MitsumeLiveSlice) {
    let Some(slice) = slice.as_mut() else { return };
    if !slice.effective_context.is_null() {
        drop(CString::from_raw(slice.effective_context));
    }
    if !slice.clauses.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(slice.clauses, slice.clause_count));
        for item in items.iter() {
            if !item.reading.is_null() {
                drop(CString::from_raw(item.reading));
            }
            if !item.surface.is_null() {
                drop(CString::from_raw(item.surface));
            }
        }
    }
    slice.effective_context = ptr::null_mut();
    slice.promoted_reading_bytes = 0;
    slice.clauses = ptr::null_mut();
    slice.clause_count = 0;
}

/// # Safety
/// `engine` is open; `active_reading` is UTF-8; `conversion` is open; `out_promoted_bytes` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_live_observe(
    engine: *mut MitsumeEngine,
    active_reading: *const c_char,
    conversion: *const MitsumeConversion,
    out_promoted_bytes: *mut usize,
) -> i32 {
    guard(|| {
        if let Some(p) = out_promoted_bytes.as_mut() {
            *p = 0;
        }
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let conv = conversion.as_ref().ok_or_else(|| invalid("conversion is NULL"))?;
        let read = string(active_reading, "active_reading")?;
        let before_bytes = engine.2.promoted_reading().len();
        let cands = conv.1.as_deref().unwrap_or_else(|| conv.0.candidates());
        let promoted = engine.2.observe_and_promote(read, &conv.0, cands);
        if promoted {
            let delta = engine.2.promoted_reading().len().saturating_sub(before_bytes);
            if let Some(p) = out_promoted_bytes.as_mut() {
                *p = delta;
            }
        }
        Ok(())
    })
}

/// # Safety
/// `engine` is open or NULL.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_live_reset(engine: *mut MitsumeEngine) {
    if let Some(e) = engine.as_mut() {
        e.2.clear();
    }
}

// ---------- Custom UTF-8 Romaji Table FFI ----------

#[repr(C)]
pub struct MitsumeRomajiRule {
    pub keys: *const c_char,
    pub output: *const c_char,
    pub next_input: *const c_char,
}

#[repr(C)]
pub struct MitsumeOwnedChunk {
    pub start: u32,
    pub end: u32,
    pub kana: *mut c_char,
}

#[repr(C)]
pub struct MitsumeChunkList {
    pub items: *mut MitsumeOwnedChunk,
    pub count: usize,
}

/// # Safety
/// `engine` is open; `rules` points to `rule_count` valid `MitsumeRomajiRule` items (or may be NULL when `rule_count == 0`).
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_romaji_table(
    engine: *mut MitsumeEngine,
    rules: *const MitsumeRomajiRule,
    rule_count: usize,
) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        if rules.is_null() && rule_count > 0 {
            return Err(invalid("rules is NULL"));
        }
        let parsed: Vec<RomajiRule> = if rule_count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(rules, rule_count)
                .iter()
                .map(|r| {
                    let keys = string(r.keys, "rule.keys")?;
                    let output = string(r.output, "rule.output")?;
                    let next_input = if r.next_input.is_null() { "" } else { string(r.next_input, "rule.next_input")? };
                    Ok(RomajiRule::with_next_input(keys, output, next_input))
                })
                .collect::<Result<_, Failure>>()?
        };
        let table = RomajiTable::from_rules(parsed)?;
        engine.0.set_romaji_table(table);
        engine.1.clear();
        Ok(())
    })
}

/// # Safety
/// `engine` is open; `tsv` is a NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_set_romaji_table_tsv(
    engine: *mut MitsumeEngine,
    tsv: *const c_char,
) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let text = string(tsv, "tsv")?;
        let table = RomajiTable::from_tsv(text)?;
        engine.0.set_romaji_table(table);
        engine.1.clear();
        Ok(())
    })
}

/// # Safety
/// `engine` is open; `path` is a NUL-terminated UTF-8 path string.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_load_romaji_table(
    engine: *mut MitsumeEngine,
    path: *const c_char,
) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        let path = string(path, "path")?;
        let table = RomajiTable::load(Path::new(path))?;
        engine.0.set_romaji_table(table);
        engine.1.clear();
        Ok(())
    })
}

/// # Safety
/// `engine` is open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_reset_romaji_table(engine: *mut MitsumeEngine) -> i32 {
    guard(|| {
        let engine = engine.as_mut().ok_or_else(|| invalid("engine is NULL"))?;
        engine.0.reset_romaji_table();
        engine.1.clear();
        Ok(())
    })
}

/// # Safety
/// `engine` is NULL or open.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_romaji_rule_count(engine: *const MitsumeEngine) -> usize {
    engine.as_ref().map_or(0, |e| e.0.romaji_table().len())
}

/// # Safety
/// `engine` is open; `keys` is a NUL-terminated UTF-8 string; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn mitsume_engine_compose_romaji(
    engine: *const MitsumeEngine,
    keys: *const c_char,
    out: *mut MitsumeChunkList,
) -> i32 {
    guard(|| {
        let out = out.as_mut().ok_or_else(|| invalid("out is NULL"))?;
        *out = MitsumeChunkList { items: ptr::null_mut(), count: 0 };
        let engine = engine.as_ref().ok_or_else(|| invalid("engine is NULL"))?;
        let keys: Vec<char> = string(keys, "keys")?.chars().collect();
        let chunks = engine.0.romaji_table().compose(&keys);
        if !chunks.is_empty() {
            let items: Box<[MitsumeOwnedChunk]> = chunks
                .into_iter()
                .map(|c| MitsumeOwnedChunk {
                    start: c.start as u32,
                    end: c.end as u32,
                    kana: c_string(&c.kana),
                })
                .collect();
            let count = items.len();
            *out = MitsumeChunkList { items: Box::into_raw(items).cast(), count };
        }
        Ok(())
    })
}

/// # Safety
/// `list` is NULL or was filled by `mitsume_engine_compose_romaji` and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn mitsume_chunk_list_free(list: *mut MitsumeChunkList) {
    let Some(list) = list.as_mut() else { return };
    if !list.items.is_null() {
        let items = Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count));
        for item in items.iter() {
            if !item.kana.is_null() {
                drop(CString::from_raw(item.kana));
            }
        }
    }
    list.items = ptr::null_mut();
    list.count = 0;
}
