//! Builds the compact dictionary file from the raw Mozc OSS dictionary and SudachiDict (see mitsume-core's
//! `dictionary`), then opens it (which checks its structure) and reports its size.
//!
//!     cargo run --release --bin mitsume-dict -- --mozc <mitsume>/data/mozc --sudachi <mitsume>/data/sudachi \
//!         --out build/resources/mitsume.dict [--top-n 60] [--top-n-sudachi 30]
//!
//! --top-n / --top-n-sudachi: Mozc's and Sudachi's surfaces per reading (60 and 30 by default; personal names are
//! ordered after non-names).
//!
//! --dictionary FILE takes an existing dictionary file instead of the raw dictionaries (to attach `--surface-table` or
//! strip it with `--strip-table`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use mitsume_core::{dictionary, lexicon::MAX_SPAN, Dictionary};

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|at| args.get(at + 1).cloned())
}

fn run() -> Result<serde_json::Value, String> {
    let usage = "usage: mitsume-dict (--mozc DIR --sudachi DIR [--top-n 60] [--top-n-sudachi 30] | --dictionary FILE) \
                 --out FILE [--strip-table]";
    let strip_table = std::env::args().any(|a| a == "--strip-table");
    let out = PathBuf::from(arg("--out").ok_or(usage)?);
    let start = Instant::now();
    let mut top_n_sudachi = None;
    let mut bytes = match (arg("--dictionary"), arg("--mozc"), arg("--sudachi")) {
        (Some(path), _, _) => std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?,
        (None, Some(mozc), Some(sudachi)) => {
            let top_n = arg("--top-n").map_or(Ok(dictionary::DEFAULT_TOP_N), |n| n.parse()).unwrap_or(0);
            let sudachi_n = arg("--top-n-sudachi").map_or(Ok(dictionary::DEFAULT_TOP_N_SUDACHI), |n| n.parse()).unwrap_or(0);
            if top_n == 0 || sudachi_n == 0 {
                return Err("--top-n and --top-n-sudachi must be positive integers".into());
            }
            top_n_sudachi = Some(sudachi_n);
            dictionary::build(&PathBuf::from(mozc), &PathBuf::from(sudachi), top_n, sudachi_n, MAX_SPAN)
                .map_err(|e| e.to_string())?
        }
        _ => return Err(usage.into()),
    };
    let built = start.elapsed().as_secs_f64();
    let mut report = serde_json::json!({});
    if strip_table {
        let dictionary = Dictionary::from_bytes(bytes).map_err(|e| e.to_string())?;
        bytes = dictionary.without_table_rows();
    }
    if let Some(dir) = out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(&out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    let start = Instant::now();
    let dictionary = Dictionary::open(&out).map_err(|e| e.to_string())?;
    let opened = start.elapsed().as_secs_f64();
    let entries: usize = (0..dictionary.len()).map(|i| dictionary.mozc(i).count() + dictionary.sudachi(i).count()).sum();
    report["out"] = out.display().to_string().into();
    report["bytes"] = bytes.len().into();
    report["readings"] = dictionary.len().into();
    report["entries"] = entries.into();
    report["top_n"] = dictionary.top_n().into();
    if let Some(n) = top_n_sudachi {
        report["top_n_sudachi"] = n.into();
    }
    report["build_s"] = ((built * 100.0).round() / 100.0).into();
    report["open_ms"] = ((opened * 1e5).round() / 100.0).into();
    Ok(report)
}

fn main() -> ExitCode {
    match run() {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
