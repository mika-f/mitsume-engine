//! The C interface end to end, through the same functions a C or Swift caller uses: a small dictionary, a backend of
//! `extern "C"` functions, conversions, errors, and the release of the backend's context.

use std::ffi::{c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use mitsume_core::dictionary;
use mitsume_core::lexicon::{KIND_DICT, MAX_SPAN};
use mitsume_ffi::*;

const RANK: usize = 4;
static ZEROS: [f32; RANK] = [0.0; RANK];

#[derive(Default)]
struct Calls {
    pruner: usize,
    released: usize,
    lower: usize,
    upper: usize,
    /// The sum of the coverage pruner_upper got (the reading's length: each position's marginals sum to 1).
    coverage_sum: f32,
    table_rows: bool,
    /// The writer's settings' buckets pruner got (None: NULL).
    style: Option<Vec<u8>>,
    /// The input history's buckets pruner got (None: NULL), and each edge's surface row (to find the edges).
    history: Option<Vec<u8>>,
    surfaces: Vec<Vec<u32>>,
}

/// Dictionary words score 1 per edge, less 0.1 per rank (so the cheaper spelling wins), everything else -1; no
/// transitions.
unsafe extern "C" fn pruner(context: *mut c_void, input: *const MitsumePrunerInput, phi: *mut f32, left: *mut f32,
                             right: *mut f32) -> i32 {
    let calls = &mut *(context as *mut Calls);
    calls.pruner += 1;
    let input = &*input;
    let width = mitsume_core::features::EDGE_FEATURES;   // MITSUME_EDGE_FEATURES
    let features = std::slice::from_raw_parts(input.features, input.edge_count * width);
    for e in 0..input.edge_count {
        let (kinds, rank) = (features[e * width + 2] as u8, features[e * width + 3]);
        *phi.add(e) = if kinds & KIND_DICT != 0 { 1.0 - 0.1 * rank as f32 } else { -1.0 };
    }
    ptr::write_bytes(left, 0, input.edge_count * RANK);
    ptr::write_bytes(right, 0, input.edge_count * RANK);
    0
}

unsafe extern "C" fn pruner_lower(context: *mut c_void, input: *const MitsumePrunerInput, phi: *mut f32,
                                   left: *mut f32, right: *mut f32) -> i32 {
    let calls = &mut *(context as *mut Calls);
    calls.lower += 1;
    calls.table_rows = !ptr::null::<i32>().is_null();
    let status = pruner(context, input, phi, left, right);
    calls.pruner -= 1;
    status
}

/// The final head scores what the intermediate one did, plus each edge's coverage over the reading.
unsafe extern "C" fn pruner_upper(context: *mut c_void, coverage: *const f32, positions: usize, edges: usize,
                                   phi: *mut f32, left: *mut f32, right: *mut f32) -> i32 {
    let calls = &mut *(context as *mut Calls);
    calls.upper += 1;
    let coverage = std::slice::from_raw_parts(coverage, positions * edges);
    calls.coverage_sum = coverage.iter().sum();
    for e in 0..edges {
        *phi.add(e) += (0..positions).map(|i| coverage[i * edges + e]).sum::<f32>();
    }
    ptr::write_bytes(left, 0, edges * RANK);
    ptr::write_bytes(right, 0, edges * RANK);
    0
}

unsafe extern "C" fn styled_pruner(context: *mut c_void, input: *const MitsumePrunerInput, phi: *mut f32,
                                    left: *mut f32, right: *mut f32) -> i32 {
    let calls = &mut *(context as *mut Calls);
    let i = &*input;
    calls.style = (!i.style.is_null()).then(|| std::slice::from_raw_parts(i.style, i.edge_count * MITSUME_STYLE_AXES).to_vec());
    pruner(context, input, phi, left, right)
}

unsafe extern "C" fn history_pruner(context: *mut c_void, input: *const MitsumePrunerInput, phi: *mut f32,
                                      left: *mut f32, right: *mut f32) -> i32 {
    let calls = &mut *(context as *mut Calls);
    let i = &*input;
    calls.history = (!i.history.is_null())
        .then(|| std::slice::from_raw_parts(i.history, i.edge_count * MITSUME_HISTORY_FEATURES).to_vec());
    let width = mitsume_core::features::MAX_SURFACE_CHARS;   // MITSUME_SURFACE_WIDTH
    let unique = std::slice::from_raw_parts(i.unique_surfaces, i.unique_surface_count * width);
    let index = std::slice::from_raw_parts(i.surface_index, i.edge_count);
    calls.surfaces = index.iter().map(|&u| unique[u as usize * width..(u as usize + 1) * width].to_vec()).collect();
    pruner(context, input, phi, left, right)
}

unsafe extern "C" fn failing_pruner(_: *mut c_void, _: *const MitsumePrunerInput, _: *mut f32, _: *mut f32, _: *mut f32) -> i32 {
    7
}

unsafe extern "C" fn release(context: *mut c_void) {
    (*(context as *mut Calls)).released += 1;
}

/// The test dictionary and vocabulary, in a directory of each call's own: the tests run in parallel, and one writing
/// the files while another reads them made both fail now and then.
fn files() -> (CString, CString) {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("c_api_{}_{}", std::process::id(), CALLS.fetch_add(1, Ordering::Relaxed)));
    let (mozc, sudachi) = (dir.join("mozc"), dir.join("sudachi"));
    std::fs::create_dir_all(&mozc).unwrap();
    std::fs::create_dir_all(&sudachi).unwrap();
    for i in 0..10 {
        std::fs::write(mozc.join(format!("dictionary_oss_dictionary0{i}.txt")), "").unwrap();
    }
    std::fs::write(mozc.join("dictionary_oss_id.def"), "1 名詞,一般,*,*,*,*,*\n").unwrap();
    std::fs::write(mozc.join("dictionary_oss_dictionary00.txt"),
                   "かんじ\t1\t1\t3000\t漢字\nかんじ\t1\t1\t3500\t感じ\nへんかん\t1\t1\t4000\t変換\n").unwrap();
    std::fs::write(mozc.join("dictionary_oss_suffix.txt"), "").unwrap();
    for name in ["small_lex.csv", "core_lex.csv", "notcore_lex.csv"] {
        std::fs::write(sudachi.join(name), "").unwrap();
    }
    let dictionary_path = dir.join("test.dict");
    std::fs::write(&dictionary_path, dictionary::build(&mozc, &sudachi, 10, 10, MAX_SPAN).unwrap()).unwrap();
    let vocab_path = dir.join("vocab.json");
    std::fs::write(&vocab_path, r#"["か","ん","じ","へ","漢","字","感","変","換"]"#).unwrap();
    (c_path(&dictionary_path), c_path(&vocab_path))
}

fn c_path(path: &Path) -> CString {
    CString::new(path.to_str().unwrap()).unwrap()
}

fn backend(calls: &mut Calls) -> MitsumeBackend {
    MitsumeBackend {
        context: calls as *mut Calls as *mut c_void,
        rank: RANK as u32,
        bos: ZEROS.as_ptr(),
        eos: ZEROS.as_ptr(),
        pruner: Some(pruner),
        release: Some(release),
        inter_bos: ptr::null(),
        inter_eos: ptr::null(),
        pruner_lower: None,
        pruner_upper: None,
            reads_style: false,
        reads_history: false,
    }
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(mitsume_last_error_message()) }.to_string_lossy().into_owned()
}

fn texts(list: &MitsumeCandidateList) -> Vec<String> {
    (0..list.count).map(|i| unsafe { CStr::from_ptr((*list.items.add(i)).text) }.to_string_lossy().into_owned()).collect()
}

#[test]
fn converts_and_releases_the_backend() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let reading = CString::new("かんじ").unwrap();
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        // One dictionary edge (score 1) beats three kana passthrough edges (-1 each); both spellings are words.
        assert_eq!(texts(&list)[..2], ["漢字", "感じ"]);
        assert!((*list.items).score >= (*list.items.add(1)).score, "best first by the CRF");
        mitsume_candidate_list_free(&mut list);
        assert!(list.items.is_null());

        let empty = CString::new("").unwrap();
        assert_eq!(mitsume_convert(engine, ptr::null(), empty.as_ptr(), 5, &mut list), MITSUME_OK);
        assert_eq!(list.count, 0);
        mitsume_candidate_list_free(&mut list);

        assert_eq!(mitsume_convert(engine, ptr::null(), ptr::null(), 5, &mut list), MITSUME_ERROR_INVALID_ARGUMENT);
        assert!(last_error().contains("reading"));
        mitsume_engine_close(engine);
    }
    assert_eq!((calls.pruner, calls.released), (1, 1));
}

#[test]
fn failures_report_and_keep_the_context() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let missing = CString::new("/nonexistent/mitsume.dict").unwrap();
    let config = MitsumeEngineConfig { dictionary_path: missing.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_ERROR_IO);
        assert!(engine.is_null());
        assert!(last_error().contains("/nonexistent/mitsume.dict"));
        assert_eq!(calls.released, 0);

        let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
        let mut failing = backend(&mut calls);
        failing.pruner = Some(failing_pruner);
        assert_eq!(mitsume_engine_open(&config, &failing, &mut engine), MITSUME_OK);
        let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        let reading = CString::new("かんじ").unwrap();
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_ERROR_BACKEND);
        assert!(last_error().contains("7"));
        assert_eq!(list.count, 0);
        mitsume_engine_close(engine);
    }
    assert_eq!(calls.released, 1);
}

fn segments(list: &MitsumeSegmentList) -> Vec<(u32, u32, String)> {
    (0..list.count)
        .map(|i| unsafe {
            let s = &*list.items.add(i);
            (s.start, s.end, CStr::from_ptr(s.text).to_string_lossy().into_owned())
        })
        .collect()
}

#[test]
fn edits_a_conversion_segment_by_segment() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_engine_set_emoji(engine, 0, 0), MITSUME_OK);   // (the candidates are numbered below)
        let reading = CString::new("かんじへんかん").unwrap();
        let mut conversion = ptr::null_mut();
        let mut candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_conversion_open(engine, ptr::null(), reading.as_ptr(), 5, &mut conversion, &mut candidates),
                   MITSUME_OK, "{}", last_error());
        assert_eq!(texts(&candidates)[0], "漢字変換");
        mitsume_candidate_list_free(&mut candidates);

        let mut list = MitsumeSegmentList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_conversion_split(conversion, 0, &mut list), MITSUME_OK);
        assert_eq!(segments(&list), [(0, 3, "漢字".into()), (3, 7, "変換".into())]);
        mitsume_segment_list_free(&mut list);

        // Another candidate's segments, and both segments taken as it spells them, then back as the first does.
        assert_eq!(mitsume_conversion_candidate_segments(conversion, 1, &mut list), MITSUME_OK);
        let theirs = segments(&list);
        mitsume_segment_list_free(&mut list);
        assert_eq!(mitsume_conversion_take(conversion, 0, 1, 1, &mut list), MITSUME_OK, "{}", last_error());
        assert_eq!(segments(&list), theirs);
        mitsume_segment_list_free(&mut list);
        let last = theirs.len() as u32 - 1;
        assert_eq!(mitsume_conversion_take(conversion, 0, last, 0, &mut list), MITSUME_OK, "{}", last_error());
        assert_eq!(segments(&list), [(0, 3, "漢字".into()), (3, 7, "変換".into())]);
        mitsume_segment_list_free(&mut list);
        assert_eq!(mitsume_conversion_take(conversion, 0, 5, 0, &mut list), MITSUME_ERROR_INVALID_ARGUMENT);
        assert_eq!(mitsume_conversion_candidate_segments(conversion, 99, &mut list), MITSUME_ERROR_INVALID_ARGUMENT);

        assert_eq!(mitsume_conversion_segment_candidates(engine, conversion, 0, 5, &mut candidates), MITSUME_OK);
        assert_eq!(texts(&candidates)[..2], ["漢字", "感じ"]);
        mitsume_candidate_list_free(&mut candidates);
        assert_eq!(mitsume_conversion_choose(conversion, 0, 1, &mut list), MITSUME_OK);
        assert_eq!(segments(&list)[0].2, "感じ");
        mitsume_segment_list_free(&mut list);
        assert_eq!(mitsume_conversion_choose(conversion, 1, 0, &mut list), MITSUME_ERROR_INVALID_ARGUMENT);

        // Multi-segment span candidates (full-span + partial prefix candidates) and choose_span.
        assert_eq!(mitsume_conversion_span_candidates(engine, conversion, 0, 1, 0, &mut candidates), MITSUME_OK);
        let items = std::slice::from_raw_parts(candidates.items, candidates.count);
        let span_texts = texts(&candidates);
        assert!(span_texts.contains(&"漢字変換".to_string()) && span_texts.contains(&"感じ".to_string()),
                "{span_texts:?}");
        let pick = items
            .iter()
            .zip(&span_texts)
            .position(|(item, t)| item.partial && t == "漢字")
            .unwrap() as u32;
        mitsume_candidate_list_free(&mut candidates);
        assert_eq!(mitsume_conversion_choose_span(conversion, 0, 1, pick, &mut list), MITSUME_OK);
        let chosen = segments(&list);
        assert_eq!(chosen, [(0, 3, "漢字".into()), (3, 7, "変換".into())]);
        mitsume_segment_list_free(&mut list);
        assert_eq!(mitsume_conversion_split(conversion, 0, &mut list), MITSUME_OK);
        mitsume_segment_list_free(&mut list);

        let mut resized = 0;
        assert_eq!(mitsume_conversion_resize(engine, conversion, 1, 1, &mut resized, &mut list), MITSUME_OK);
        assert_eq!(resized, 0, "the last segment cannot run past the reading");
        mitsume_segment_list_free(&mut list);
        assert_eq!(mitsume_conversion_resize(engine, conversion, 0, 1, &mut resized, &mut list), MITSUME_OK);
        assert_eq!(resized, 1);
        let after = segments(&list);
        assert_eq!((after[0].0, after[0].1), (0, 4));
        assert_eq!(after.last().unwrap().1, 7);
        mitsume_segment_list_free(&mut list);

        mitsume_conversion_close(conversion);
        mitsume_engine_close(engine);
    }
    assert_eq!(calls.released, 1);
}

#[test]
fn offers_signs_and_the_emoji_the_system_draws() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        let heart = CString::new("はーと").unwrap();

        // The signs offered for はーと, by their flag.
        let signs = || {
            let mut conversion = ptr::null_mut();
            let mut candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
            assert_eq!(mitsume_conversion_open(engine, ptr::null(), heart.as_ptr(), 5, &mut conversion, &mut candidates),
                       MITSUME_OK, "{}", last_error());
            assert!((0..candidates.count).all(|i| !(*candidates.items.add(i)).sign), "no whole candidate is one");
            mitsume_candidate_list_free(&mut candidates);
            let mut list = MitsumeSegmentList { items: ptr::null_mut(), count: 0 };
            assert_eq!(mitsume_conversion_split(conversion, 0, &mut list), MITSUME_OK);
            let last = list.count as u32 - 1;
            mitsume_segment_list_free(&mut list);
            assert_eq!(mitsume_conversion_span_candidates(engine, conversion, 0, last, 0, &mut candidates), MITSUME_OK);
            let spelled = texts(&candidates);
            let signs: Vec<(u32, String)> = (0..candidates.count).filter(|&i| (*candidates.items.add(i)).sign)
                .map(|i| (i as u32, spelled[i].clone())).collect();
            mitsume_candidate_list_free(&mut candidates);
            assert_eq!(mitsume_conversion_has_signs(engine, conversion, 0, last), !signs.is_empty());
            assert!(!mitsume_conversion_has_signs(engine, conversion, 0, last + 1));
            assert!(!mitsume_conversion_has_signs(ptr::null(), conversion, 0, last));
            assert!(!mitsume_conversion_has_signs(engine, ptr::null_mut(), 0, last));
            if let Some((index, text)) = signs.first() {
                assert_eq!(mitsume_conversion_choose_span(conversion, 0, last, *index, &mut list), MITSUME_OK);
                assert_eq!(segments(&list), [(0, 3, text.clone())]);
                mitsume_segment_list_free(&mut list);
            }
            mitsume_conversion_close(conversion);
            signs
        };
        // 🥰 is of 11.0 and ❤️ of 0.6
        let has = |signs: Vec<(u32, String)>| ["🥰", "❤️"].map(|text| signs.iter().any(|(_, sign)| sign == text));
        assert_eq!(has(signs()), [true, true]);
        for (major, minor, expected) in [(0, 0, [false, false]), (15, 1, [true, true]), (10, 99, [false, true]), (0, 6, [false, true])] {
            assert_eq!(mitsume_engine_set_emoji(engine, major, minor), MITSUME_OK);
            assert_eq!(has(signs()), expected, "{major}.{minor}");
        }
        assert_eq!(mitsume_engine_set_emoji(ptr::null_mut(), 15, 1), MITSUME_ERROR_INVALID_ARGUMENT);
        mitsume_engine_close(engine);
    }
}

#[test]
fn runs_a_self_conditioned_pruner_in_two_calls() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let mut raw = backend(&mut calls);
    raw.inter_bos = ZEROS.as_ptr();
    raw.inter_eos = ZEROS.as_ptr();
    raw.pruner_lower = Some(pruner_lower);
    raw.pruner_upper = Some(pruner_upper);
    let mut config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let reading = CString::new("かんじ").unwrap();
    let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
    unsafe {
        let mut engine = ptr::null_mut();
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        assert_eq!(texts(&list)[0], "漢字");
        mitsume_candidate_list_free(&mut list);
        mitsume_engine_close(engine);
    }
    assert_eq!((calls.pruner, calls.lower, calls.upper, calls.released), (0, 1, 1, 1));
    assert!((calls.coverage_sum - 3.0).abs() < 1e-4, "{}", calls.coverage_sum);

    // off: pruner alone
    config.self_cond = MITSUME_SELF_COND_OFF;
    let mut calls = Calls::default();
    let mut raw = backend(&mut calls);
    raw.inter_bos = ZEROS.as_ptr();
    raw.inter_eos = ZEROS.as_ptr();
    raw.pruner_lower = Some(pruner_lower);
    raw.pruner_upper = Some(pruner_upper);
    unsafe {
        let mut engine = ptr::null_mut();
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        mitsume_candidate_list_free(&mut list);
        mitsume_engine_close(engine);
    }
    assert_eq!((calls.pruner, calls.lower, calls.upper), (1, 0, 0));

    // half a pair is refused
    let mut calls = Calls::default();
    let mut raw = backend(&mut calls);
    raw.pruner_lower = Some(pruner_lower);
    unsafe {
        let mut engine = ptr::null_mut();
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_ERROR_INVALID_ARGUMENT);
    }
}

#[test]
fn converts_keys_with_english_words() {
    let (dictionary, vocab) = files();
    let dir = Path::new(dictionary.to_str().unwrap()).parent().unwrap().to_path_buf();
    let words = dir.join("english_words.tsv");
    std::fs::write(&words, "GitHub\t900\ngithub\t100\n").unwrap();
    let opened = mitsume_core::Dictionary::open(Path::new(dictionary.to_str().unwrap())).unwrap();
    let english = dir.join("english.dat");
    std::fs::write(&english, mitsume_core::english::EnglishLexicon::build(&words, &opened).unwrap()).unwrap();
    let english = c_path(&english);
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: english.as_ptr(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        // github: ぎ (keys 0..2), てゅ (2..5), b (5..6)
        let kana: Vec<CString> = ["ぎ", "てゅ", "b"].iter().map(|k| CString::new(*k).unwrap()).collect();
        let chunks: Vec<MitsumeChunk> = [(0, 2), (2, 5), (5, 6)].iter().zip(&kana)
            .map(|(&(start, end), kana)| MitsumeChunk { start, end, kana: kana.as_ptr() }).collect();
        let keys = CString::new("github").unwrap();
        let mut conversion = ptr::null_mut();
        let mut candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_conversion_open_keys(engine, ptr::null(), keys.as_ptr(), chunks.as_ptr(), chunks.len(), 5,
                                                &mut conversion, &mut candidates), MITSUME_OK, "{}", last_error());
        let found = texts(&candidates).iter().position(|t| t == "GitHub").expect("GitHub is a candidate");
        assert!((*candidates.items.add(found)).english);
        mitsume_candidate_list_free(&mut candidates);
        mitsume_conversion_close(conversion);

        let short = CString::new("githu").unwrap();
        assert_eq!(mitsume_conversion_open_keys(engine, ptr::null(), short.as_ptr(), chunks.as_ptr(), chunks.len(), 5,
                                                &mut conversion, &mut candidates), MITSUME_ERROR_INVALID_ARGUMENT);
        assert!(conversion.is_null());
        mitsume_engine_close(engine);
    }
}

#[test]
fn reports_the_dictionary() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(),
                                       english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        // this test dictionary keeps 10 surfaces per reading, and no table rows
        assert_eq!(mitsume_engine_dictionary_top_n(engine), 10);
        mitsume_engine_close(engine);
        assert_eq!(mitsume_engine_dictionary_top_n(ptr::null()), 0);
    }
}

#[test]
fn registers_words_and_offers_them() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(),
                                       english_path: ptr::null(), beam: 0, self_cond: 0 };
    let reading = CString::new("かんじへんかん").unwrap();
    let (minokishi, surname) = (CString::new("みのきし").unwrap(), CString::new("箕岸").unwrap());
    let (kanji, kanji_user) = (CString::new("カンジ").unwrap(), CString::new("幹事").unwrap());
    let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
    unsafe {
        let mut engine = ptr::null_mut();
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_user_lexicon_count(engine), 0);
        assert_eq!(mitsume_user_lexicon_add(engine, minokishi.as_ptr(), surname.as_ptr(), MITSUME_USER_KIND_SURNAME, 0, 0),
                   MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_user_lexicon_add(engine, kanji.as_ptr(), kanji_user.as_ptr(), MITSUME_USER_KIND_NOUN, 2, 1_760_000_000),
                   MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_user_lexicon_add(engine, kanji.as_ptr(), kanji_user.as_ptr(), 99, 0, 0), MITSUME_ERROR_INVALID_ARGUMENT);
        assert_eq!(mitsume_user_lexicon_count(engine), 2);
        assert_eq!(CStr::from_ptr(mitsume_user_kind_name(MITSUME_USER_KIND_PRODUCT)).to_str().unwrap(), "製品/作品");
        assert_eq!(CStr::from_ptr(mitsume_user_kind_name(MITSUME_USER_KIND_ADJECTIVE)).to_str().unwrap(), "形容詞");
        assert!(mitsume_user_kind_name(MITSUME_USER_KIND_COUNT).is_null());

        // the registered word leads (the default bonus), marked as the user's
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        assert_eq!(texts(&list)[0], "幹事変換");
        assert!((*list.items).user && !(*list.items).english);
        assert!(texts(&list).contains(&"漢字変換".to_string()));
        mitsume_candidate_list_free(&mut list);
        // the bonus off: still offered, marked, after the dictionary's
        assert_eq!(mitsume_engine_set_user_scoring(engine, 0.0, 0.0, 30.0), MITSUME_OK);
        assert_eq!(mitsume_engine_set_user_scoring(engine, f32::NAN, 0.0, 30.0), MITSUME_ERROR_INVALID_ARGUMENT);
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 1, &mut list), MITSUME_OK, "{}", last_error());
        let found = texts(&list).iter().position(|t| t == "幹事変換").expect("always a candidate");
        assert!((*list.items.add(found)).user && !(*list.items).user);
        mitsume_candidate_list_free(&mut list);

        // the list, a use recorded, a removal
        let mut entries = MitsumeUserEntryList { items: ptr::null_mut(), count: 0 };
        let mut found = 0;
        assert_eq!(mitsume_user_lexicon_record_use(engine, kanji.as_ptr(), kanji_user.as_ptr(), 1_760_086_400, &mut found), MITSUME_OK);
        assert_eq!(found, 1);
        assert_eq!(mitsume_user_lexicon_record_use(engine, kanji.as_ptr(), surname.as_ptr(), 0, &mut found), MITSUME_OK);
        assert_eq!(found, 0);
        assert_eq!(mitsume_user_lexicon_list(engine, &mut entries), MITSUME_OK);
        assert_eq!(entries.count, 2);
        let second = &*entries.items.add(1);
        assert_eq!(CStr::from_ptr(second.reading).to_str().unwrap(), "かんじ", "katakana was read as hiragana");
        assert_eq!(CStr::from_ptr(second.surface).to_str().unwrap(), "幹事");
        assert_eq!((second.kind, second.count, second.last_selected), (MITSUME_USER_KIND_NOUN, 3, 1_760_086_400));
        assert_eq!((*entries.items).last_selected, 0, "never chosen");
        mitsume_user_entry_list_free(&mut entries);
        assert!(entries.items.is_null());
        let mut removed = 0;
        assert_eq!(mitsume_user_lexicon_remove(engine, minokishi.as_ptr(), surname.as_ptr(), &mut removed), MITSUME_OK);
        assert_eq!(removed, 1);
        assert_eq!(mitsume_user_lexicon_remove(engine, minokishi.as_ptr(), surname.as_ptr(), &mut removed), MITSUME_OK);
        assert_eq!(removed, 0);
        assert_eq!(mitsume_user_lexicon_count(engine), 1);

        // the file, and a lexicon loaded from it
        let dir = Path::new(dictionary.to_str().unwrap()).parent().unwrap().to_path_buf();
        let path = c_path(&dir.join("user.tsv"));
        assert_eq!(mitsume_user_lexicon_save(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_user_lexicon_clear(engine), MITSUME_OK);
        assert_eq!(mitsume_user_lexicon_count(engine), 0);
        assert_eq!(mitsume_user_lexicon_load(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_user_lexicon_count(engine), 1);
        let missing = CString::new(dir.join("missing.tsv").to_str().unwrap()).unwrap();
        assert_eq!(mitsume_user_lexicon_load(engine, missing.as_ptr()), MITSUME_ERROR_IO);
        assert_eq!(mitsume_user_lexicon_count(engine), 1, "a failed load keeps the words");
        mitsume_engine_close(engine);
    }
    assert_eq!(unsafe { mitsume_user_lexicon_count(ptr::null()) }, 0);
}

#[test]
fn fixes_a_span_to_a_registered_word() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(),
                                       english_path: ptr::null(), beam: 0, self_cond: 0 };
    let reading = CString::new("かんじへんかん").unwrap();
    let (kanji, kanji_user) = (CString::new("かんじ").unwrap(), CString::new("幹事").unwrap());
    unsafe {
        let mut engine = ptr::null_mut();
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_user_lexicon_add(engine, kanji.as_ptr(), kanji_user.as_ptr(), MITSUME_USER_KIND_NOUN, 0, 0), MITSUME_OK);
        assert_eq!(mitsume_engine_set_user_scoring(engine, 0.0, 0.0, 30.0), MITSUME_OK);
        let mut conversion = ptr::null_mut();
        let mut candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_conversion_open(engine, ptr::null(), reading.as_ptr(), 5, &mut conversion, &mut candidates),
                   MITSUME_OK, "{}", last_error());
        assert_eq!(texts(&candidates)[0], "漢字変換");
        mitsume_candidate_list_free(&mut candidates);
        let mut list = MitsumeSegmentList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_conversion_fix_user_span(engine, conversion, 0, 3, &mut candidates, &mut list), MITSUME_OK, "{}", last_error());
        assert!(candidates.count > 0 && texts(&candidates).iter().all(|t| t.starts_with("幹事")), "{:?}", texts(&candidates));
        assert!((0..candidates.count).all(|i| (*candidates.items.add(i)).user));
        assert_eq!(segments(&list), [(0, 3, "幹事".into()), (3, 7, "変換".into())]);
        mitsume_candidate_list_free(&mut candidates);
        mitsume_segment_list_free(&mut list);
        // no registered word there
        assert_eq!(mitsume_conversion_fix_user_span(engine, conversion, 3, 7, &mut candidates, &mut list), MITSUME_ERROR_INVALID_ARGUMENT);
        assert_eq!((candidates.count, list.count), (0, 0));
        mitsume_conversion_close(conversion);
        mitsume_engine_close(engine);
    }
}

#[test]
fn learns_what_is_committed_and_prefers_it() {
    use mitsume_core::history::{Class, NumberFormat};
    // the C numbering is the core's
    assert_eq!([Class::Kana.index(), Class::Latin.index(), Class::Word.index()],
               [MITSUME_HISTORY_CLASS_KANA, MITSUME_HISTORY_CLASS_LATIN, MITSUME_HISTORY_CLASS_WORD]);
    assert_eq!(NumberFormat::ALL.map(NumberFormat::index),
               [MITSUME_NUMBER_FORMAT_HALF, MITSUME_NUMBER_FORMAT_FULL, MITSUME_NUMBER_FORMAT_KANJI, MITSUME_NUMBER_FORMAT_COMMA]);
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(),
                                       english_path: ptr::null(), beam: 0, self_cond: 0 };
    let reading = CString::new("かんじへんかん").unwrap();
    let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
    unsafe {
        let mut engine = ptr::null_mut();
        assert_eq!(mitsume_engine_open(&config, &backend(&mut calls), &mut engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_history_count(engine), 0);
        // 感じ変換, the second candidate, committed whole
        let mut conversion = ptr::null_mut();
        assert_eq!(mitsume_conversion_open(engine, ptr::null(), reading.as_ptr(), 5, &mut conversion, &mut list),
                   MITSUME_OK, "{}", last_error());
        assert_eq!(texts(&list)[0], "漢字変換");
        let feel = texts(&list).iter().position(|t| t == "感じ変換").expect("a candidate") as i32;
        mitsume_candidate_list_free(&mut list);
        // now = 0: the clock (a fixed time long ago would have decayed away)
        assert_eq!(mitsume_conversion_commit(engine, conversion, feel, 0), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_conversion_commit(engine, conversion, 99, 0), MITSUME_ERROR_INVALID_ARGUMENT);
        mitsume_conversion_close(conversion);
        assert_eq!(mitsume_history_count(engine), 2);
        // it leads now
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        assert_eq!(texts(&list)[0], "感じ変換");
        mitsume_candidate_list_free(&mut list);

        // the list: 感じ chosen, 変換 kept as offered
        let mut items = MitsumeHistoryItemList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_history_list(engine, &mut items), MITSUME_OK);
        let listed: Vec<(String, String, u32, u32, u32)> = (0..items.count).map(|i| {
            let item = &*items.items.add(i);
            assert!(item.last > 1_760_000_000, "the clock's time");
            (CStr::from_ptr(item.reading).to_str().unwrap().to_string(), CStr::from_ptr(item.surface).to_str().unwrap().to_string(),
             item.kind, item.count, item.chosen)
        }).collect();
        assert_eq!(listed, [("かんじ".to_string(), "感じ".to_string(), MITSUME_HISTORY_CLASS_WORD, 1, 1),
                            ("へんかん".to_string(), "変換".to_string(), MITSUME_HISTORY_CLASS_WORD, 1, 0)]);
        mitsume_history_item_list_free(&mut items);
        assert!(items.items.is_null());

        // segments given directly: a number's format before its counter
        let (two, year) = (CString::new("2").unwrap(), CString::new("年").unwrap());
        let segments = [MitsumeCommitSegment { start: 0, end: 1, surface: two.as_ptr(), chosen: true },
                        MitsumeCommitSegment { start: 1, end: 3, surface: year.as_ptr(), chosen: false }];
        let nen = CString::new("にねん").unwrap();
        assert_eq!(mitsume_history_commit(engine, nen.as_ptr(), segments.as_ptr(), 2, 0), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_history_commit(engine, nen.as_ptr(), segments.as_ptr().add(1), 1, 0), MITSUME_OK);
        let bad = [MitsumeCommitSegment { start: 2, end: 9, surface: two.as_ptr(), chosen: true }];
        assert_eq!(mitsume_history_commit(engine, nen.as_ptr(), bad.as_ptr(), 1, 0), MITSUME_ERROR_INVALID_ARGUMENT);
        assert_eq!(mitsume_history_list(engine, &mut items), MITSUME_OK);
        let number = &*items.items.add(items.count - 1);
        assert_eq!((number.kind, number.format, CStr::from_ptr(number.surface).to_str().unwrap()),
                   (MITSUME_HISTORY_CLASS_NUMBER, MITSUME_NUMBER_FORMAT_HALF, "年"));
        assert_eq!(CStr::from_ptr(number.reading).to_str().unwrap(), "");
        mitsume_history_item_list_free(&mut items);
        assert_eq!(mitsume_history_count(engine), 4);

        // the file, forgetting, the capacity
        let dir = Path::new(dictionary.to_str().unwrap()).parent().unwrap().to_path_buf();
        let path = c_path(&dir.join("history.tsv"));
        assert_eq!(mitsume_history_save(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_history_clear(engine), MITSUME_OK);
        assert_eq!(mitsume_history_count(engine), 0);
        assert_eq!(mitsume_history_load(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_history_count(engine), 4);
        let missing = c_path(&dir.join("missing.tsv"));
        assert_eq!(mitsume_history_load(engine, missing.as_ptr()), MITSUME_ERROR_IO);
        assert_eq!(mitsume_history_count(engine), 4, "a failed load keeps the history");
        let (kanji, feel_surface) = (CString::new("カンジ").unwrap(), CString::new("感じ").unwrap());
        let mut removed = 0;
        assert_eq!(mitsume_history_forget(engine, kanji.as_ptr(), feel_surface.as_ptr(), &mut removed), MITSUME_OK);
        assert_eq!(removed, 1);
        assert_eq!(mitsume_history_forget(engine, kanji.as_ptr(), feel_surface.as_ptr(), &mut removed), MITSUME_OK);
        assert_eq!(removed, 0);
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK);
        assert_eq!(texts(&list)[0], "漢字変換", "forgotten");
        mitsume_candidate_list_free(&mut list);
        assert_eq!(mitsume_history_set_capacity(engine, 1), MITSUME_OK);
        assert_eq!(mitsume_history_count(engine), 2, "one spelling and the number's format");

        // the settings
        let mut scoring = MitsumeHistoryScoring { kana: 0.0, latin: 0.0, word: 0.0, number: 0.0, mixed: 0.0,
                                                  default_weight: 0.0, short_weight: 0.0, half_life_days: 0.0, context: 0.0,
                                                  cap: 0.0, kept_cap: 0.0 };
        assert_eq!(mitsume_engine_history_scoring(engine, &mut scoring), MITSUME_OK);
        assert_eq!((scoring.kana, scoring.word, scoring.mixed, scoring.default_weight, scoring.half_life_days, scoring.context,
                    scoring.cap, scoring.kept_cap), (2.0, 2.0, 0.6, 0.3, 30.0, 6.0, 7.0, 0.5));
        scoring.word = 3.0;
        assert_eq!(mitsume_engine_set_history_scoring(engine, &scoring), MITSUME_OK);
        scoring.word = f32::INFINITY;
        assert_eq!(mitsume_engine_set_history_scoring(engine, &scoring), MITSUME_ERROR_INVALID_ARGUMENT);
        assert_eq!(mitsume_engine_history_scoring(engine, &mut scoring), MITSUME_OK);
        assert_eq!(scoring.word, 3.0);
        assert_eq!(mitsume_engine_set_char_width(engine, MITSUME_CHAR_WIDTH_FULL), MITSUME_OK);
        assert_eq!(mitsume_engine_set_char_width(engine, 9), MITSUME_ERROR_INVALID_ARGUMENT);
        mitsume_engine_close(engine);
    }
    assert_eq!(unsafe { mitsume_history_count(ptr::null()) }, 0);
}

#[test]
fn gives_the_writers_settings_to_a_pruner_that_reads_them() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let mut raw = backend(&mut calls);
    raw.pruner = Some(styled_pruner);
    raw.reads_style = true;
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    let reading = CString::new("さん").unwrap();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_OK, "{}", last_error());
        assert!(mitsume_engine_reads_style(engine));
        let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        mitsume_candidate_list_free(&mut list);
        assert_eq!(calls.style, None, "nothing set: NULL");
        // numerals kanji: 三 is on the setting's side (bucket 4), 3 and ３ off it (3)
        assert_eq!(mitsume_engine_set_style(engine, MITSUME_STYLE_KANJI, 0, 0, 0), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_convert(engine, ptr::null(), reading.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        mitsume_candidate_list_free(&mut list);
        let style = calls.style.clone().expect("the buckets");
        let numerals: Vec<u8> = style.chunks(MITSUME_STYLE_AXES).map(|b| b[0]).collect();
        assert!(numerals.contains(&4) && numerals.contains(&3), "{numerals:?}");
        assert_eq!(mitsume_engine_set_style(engine, 3, 0, 0, 0), MITSUME_ERROR_INVALID_ARGUMENT);
        assert!(last_error().contains("numerals"));
        mitsume_engine_close(engine);
        assert!(!mitsume_engine_reads_style(ptr::null()));
    }
}

#[test]
fn records_the_input_history_for_a_pruner_that_reads_it() {
    let (dictionary, vocab) = files();
    let mut calls = Calls::default();
    let mut raw = backend(&mut calls);
    raw.pruner = Some(history_pruner);
    raw.reads_history = true;
    let config = MitsumeEngineConfig { dictionary_path: dictionary.as_ptr(), vocab_path: vocab.as_ptr(), english_path: ptr::null(), beam: 0, self_cond: 0 };
    let mut engine = ptr::null_mut();
    let kanji = CString::new("かんじ").unwrap();
    let kan = CString::new("感じ").unwrap();
    // the buckets of the edge spelled `surface` (its first characters' vocabulary ids, as files() writes them)
    let of = |calls: &Calls, ids: [u32; 2]| -> Vec<u8> {
        let e = calls.surfaces.iter().position(|s| s[..2] == ids && s[2] == 0).expect("the edge");
        calls.history.as_ref().expect("the buckets")[e * MITSUME_HISTORY_FEATURES..(e + 1) * MITSUME_HISTORY_FEATURES].to_vec()
    };
    let (kan_ji, kanji_) = ([11, 7], [9, 10]);   // 感じ, 漢字
    unsafe {
        let convert = |engine: *mut MitsumeEngine| {
            let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
            assert_eq!(mitsume_convert(engine, ptr::null(), kanji.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
            mitsume_candidate_list_free(&mut list);
        };
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_OK, "{}", last_error());
        assert!(mitsume_engine_reads_history(engine));
        convert(engine);
        assert_eq!(calls.history, None, "nothing recorded: NULL");
        // 感じ (kanji then okurigana: part of speech 3), typed 0 sentences ago
        let segments = [MitsumeInputSegment { reading: kanji.as_ptr(), surface: kan.as_ptr() }];
        let mut recorded = false;
        assert_eq!(mitsume_input_history_record(engine, segments.as_ptr(), 1, &mut recorded), MITSUME_OK, "{}", last_error());
        assert!(recorded);
        assert_eq!(mitsume_input_history_count(engine), 1);
        convert(engine);
        assert_eq!(of(&calls, kan_ji), [1, 1, 3, 0, 0, 0, 0]);
        assert_eq!(of(&calls, kanji_), [0, 0, 0, 0, 1, 1, 3]);
        let mut items = MitsumeInputHistoryItemList { items: ptr::null_mut(), count: 0 };
        let longer = CString::new("かんじへんかん").unwrap();
        assert_eq!(mitsume_input_history_recall(engine, longer.as_ptr(), &mut items), MITSUME_OK, "{}", last_error());
        assert_eq!(items.count, 1);
        let item = &*items.items;
        assert_eq!((CStr::from_ptr(item.surface).to_str().unwrap(), item.count, item.age, item.part_of_speech),
                   ("感じ", 1, 0, 3));
        mitsume_input_history_item_list_free(&mut items);
        // saved, cleared, loaded back
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("c_api_input_history_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = c_path(&dir.join("input_history.tsv"));
        assert_eq!(mitsume_input_history_save(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_input_history_clear(engine), MITSUME_OK);
        assert_eq!(mitsume_input_history_count(engine), 0);
        convert(engine);
        assert_eq!(calls.history, None);
        assert_eq!(mitsume_input_history_load(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_input_history_count(engine), 1);
        // items given in place of the history's, as an evaluation line's "hist"
        let hist = CString::new(r#"[["かんじ", "漢字", 3, 40, 1, "", ""]]"#).unwrap();
        assert_eq!(mitsume_input_history_set_items(engine, hist.as_ptr()), MITSUME_OK, "{}", last_error());
        convert(engine);
        assert_eq!(of(&calls, kanji_), [3, 5, 1, 0, 0, 0, 0]);
        assert_eq!(mitsume_input_history_set_items(engine, ptr::null()), MITSUME_OK);
        let bad = CString::new("{").unwrap();
        assert_eq!(mitsume_input_history_set_items(engine, bad.as_ptr()), MITSUME_ERROR_INVALID_ARGUMENT);
        // off: no buckets, nothing recorded
        assert_eq!(mitsume_engine_set_input_history(engine, false), MITSUME_OK);
        convert(engine);
        assert_eq!(calls.history, None);
        assert_eq!(mitsume_input_history_record(engine, segments.as_ptr(), 1, &mut recorded), MITSUME_OK);
        assert!(!recorded);
        assert_eq!(mitsume_input_history_record(engine, ptr::null(), 1, ptr::null_mut()), MITSUME_ERROR_INVALID_ARGUMENT);
        mitsume_engine_close(engine);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!mitsume_engine_reads_history(ptr::null()));
        assert_eq!(mitsume_input_history_count(ptr::null()), 0);
    }
    // a pruner that does not read it: nothing recorded, no buckets
    let mut calls = Calls::default();
    let mut raw = backend(&mut calls);
    raw.pruner = Some(history_pruner);
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_OK, "{}", last_error());
        assert!(!mitsume_engine_reads_history(engine));
        let segments = [MitsumeInputSegment { reading: kanji.as_ptr(), surface: kan.as_ptr() }];
        let mut recorded = true;
        assert_eq!(mitsume_input_history_record(engine, segments.as_ptr(), 1, &mut recorded), MITSUME_OK);
        assert!(!recorded);
        assert_eq!(mitsume_input_history_count(engine), 0);
        let mut list = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_convert(engine, ptr::null(), kanji.as_ptr(), 5, &mut list), MITSUME_OK, "{}", last_error());
        mitsume_candidate_list_free(&mut list);
        assert_eq!(calls.history, None);
        mitsume_engine_close(engine);
    }
}

#[test]
fn custom_utf8_romaji_table_ffi() {
    let (dictionary_path, vocab_path) = files();
    let config = MitsumeEngineConfig {
        dictionary_path: dictionary_path.as_ptr(),
        vocab_path: vocab_path.as_ptr(),
        english_path: ptr::null(),
        beam: 0,
        self_cond: MITSUME_SELF_COND_AUTO,
    };
    let mut calls = Calls::default();
    let raw = backend(&mut calls);
    let mut engine = ptr::null_mut();
    unsafe {
        assert_eq!(mitsume_engine_open(&config, &raw, &mut engine), MITSUME_OK, "{}", last_error());
        let default_count = mitsume_engine_romaji_rule_count(engine);
        assert!(default_count > 200);
        assert_eq!(mitsume_engine_romaji_rule_count(ptr::null()), 0);

        // Set custom rules in memory including 4-byte non-BMP U+1B006 (𛀆) and next_input carry-over
        let k_yi = CString::new("yi").unwrap();
        let v_yi = CString::new("𛀆").unwrap();
        let k_kk = CString::new("kk").unwrap();
        let v_kk = CString::new("っ").unwrap();
        let n_kk = CString::new("k").unwrap();
        let k_ka = CString::new("ka").unwrap();
        let v_ka = CString::new("か").unwrap();
        let rules = [
            MitsumeRomajiRule { keys: k_yi.as_ptr(), output: v_yi.as_ptr(), next_input: ptr::null() },
            MitsumeRomajiRule { keys: k_kk.as_ptr(), output: v_kk.as_ptr(), next_input: n_kk.as_ptr() },
            MitsumeRomajiRule { keys: k_ka.as_ptr(), output: v_ka.as_ptr(), next_input: ptr::null() },
        ];
        assert_eq!(mitsume_engine_set_romaji_table(engine, rules.as_ptr(), rules.len()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_engine_romaji_rule_count(engine), 3);

        // Compose UTF-8 keys through FFI
        let typed = CString::new("yikka").unwrap();
        let mut composed = MitsumeChunkList { items: ptr::null_mut(), count: 0 };
        assert_eq!(mitsume_engine_compose_romaji(engine, typed.as_ptr(), &mut composed), MITSUME_OK, "{}", last_error());
        assert_eq!(composed.count, 3);
        let items = std::slice::from_raw_parts(composed.items, composed.count);
        let got: Vec<(u32, u32, &str)> = items
            .iter()
            .map(|c| (c.start, c.end, CStr::from_ptr(c.kana).to_str().unwrap()))
            .collect();
        assert_eq!(got, vec![(0, 2, "𛀆"), (2, 3, "っ"), (3, 5, "か")]);

        // Feed the composed chunks straight into mitsume_conversion_open_keys
        let open_chunks: Vec<MitsumeChunk> = items
            .iter()
            .map(|c| MitsumeChunk { start: c.start, end: c.end, kana: c.kana })
            .collect();
        let mut conversion = ptr::null_mut();
        let mut candidates = MitsumeCandidateList { items: ptr::null_mut(), count: 0 };
        assert_eq!(
            mitsume_conversion_open_keys(engine, ptr::null(), typed.as_ptr(), open_chunks.as_ptr(), open_chunks.len(), 5,
                                         &mut conversion, &mut candidates),
            MITSUME_OK,
            "{}",
            last_error()
        );
        assert!(texts(&candidates).contains(&"𛀆っか".to_string()));
        mitsume_candidate_list_free(&mut candidates);
        mitsume_conversion_close(conversion);
        mitsume_chunk_list_free(&mut composed);

        // Set via UTF-8 TSV string (including BOM and `#\t♯`)
        let tsv = CString::new("\u{FEFF}# comment\nyi\t𛀆\n#\t♯\n").unwrap();
        assert_eq!(mitsume_engine_set_romaji_table_tsv(engine, tsv.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_engine_romaji_rule_count(engine), 2);

        // Load from UTF-8 TSV file on disk
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("c_api_romaji_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("romaji_table.tsv");
        std::fs::write(&file, "# mitsume romaji table 1\nyi\t𛀆\n").unwrap();
        let path = c_path(&file);
        assert_eq!(mitsume_engine_load_romaji_table(engine, path.as_ptr()), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_engine_romaji_rule_count(engine), 1);

        // Reset restores built-in defaults
        assert_eq!(mitsume_engine_reset_romaji_table(engine), MITSUME_OK, "{}", last_error());
        assert_eq!(mitsume_engine_romaji_rule_count(engine), default_count);

        // Invalid rules are rejected cleanly
        let bad_empty = CString::new("").unwrap();
        let bad = [MitsumeRomajiRule { keys: bad_empty.as_ptr(), output: v_yi.as_ptr(), next_input: ptr::null() }];
        assert_eq!(mitsume_engine_set_romaji_table(engine, bad.as_ptr(), 1), MITSUME_ERROR_INVALID_ARGUMENT);

        mitsume_engine_close(engine);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
