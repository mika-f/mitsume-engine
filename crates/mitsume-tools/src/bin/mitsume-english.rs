//! Builds the English word file (mitsume-core's `english`): the listed words with their casings, and the letter
//! models of English and of Japanese romaji. Needs the compact dictionary (its readings make the romaji model).
//!
//! ```text
//! cargo run --release --bin mitsume-english -- --dictionary build/resources/mitsume.dict \
//!     --words <mitsume>/data/english_words.tsv --out build/resources/english.dat [--probe github pythonno ...]
//! ```
//!
//! --probe prints, for each string, its entry and its typed score (for comparing with mitsume's src/english.py).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use mitsume_core::english::EnglishLexicon;
use mitsume_core::Dictionary;

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|at| args.get(at + 1).cloned())
}

fn run() -> Result<(), String> {
    let (Some(dictionary), Some(words), Some(out)) = (arg("--dictionary"), arg("--words"), arg("--out")) else {
        return Err("usage: mitsume-english --dictionary FILE --words FILE --out FILE [--probe WORD ...]".into());
    };
    let start = Instant::now();
    let dictionary = Dictionary::open(&PathBuf::from(dictionary)).map_err(|e| e.to_string())?;
    let text = EnglishLexicon::build(&PathBuf::from(words), &dictionary).map_err(|e| e.to_string())?;
    std::fs::write(&out, &text).map_err(|e| format!("{out}: {e}"))?;
    let built = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let lexicon = EnglishLexicon::open(&PathBuf::from(&out)).map_err(|e| e.to_string())?;
    println!("{}", serde_json::json!({
        "out": out, "bytes": text.len(), "words": lexicon.len(),
        "build_s": (built * 100.0).round() / 100.0, "open_ms": (start.elapsed().as_secs_f64() * 1e5).round() / 100.0,
    }));
    let args: Vec<String> = std::env::args().collect();
    if let Some(at) = args.iter().position(|a| a == "--probe") {
        for word in &args[at + 1..] {
            println!("{}", serde_json::json!({
                "probe": word, "entry": lexicon.entry(word), "typed_score": lexicon.typed_score(word),
            }));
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
