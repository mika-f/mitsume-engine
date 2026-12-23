//! Memory and results of mitsume-v1-nano on Apple CPUs, as an iOS keyboard extension would run it: the system kills
//! the extension over its physical footprint, so the peak while loading counts as much as the memory kept afterwards.
//!
//! Needs the model: `MITSUME_NANO_MODEL=<dir> cargo test --release -p mitsume-ggml --test nano_memory`. Skipped without.
#![cfg(target_vendor = "apple")]

use std::path::PathBuf;
use std::process::Command;

use mitsume_ggml::{DeviceMode, GgmlRuntime, QuantMode, RuntimeOptions};

fn model() -> Option<PathBuf> {
    let dir = std::env::var_os("MITSUME_NANO_MODEL").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MITSUME_NANO_MODEL is not set");
    }
    dir
}

unsafe extern "C" {
    // The libc crate declares it for macOS only; iOS has it too.
    fn proc_pid_rusage(pid: libc::c_int, flavor: libc::c_int, buffer: *mut libc::c_void) -> libc::c_int;
}

/// (now, peak) physical footprint in MB.
fn footprint() -> (f64, f64) {
    // SAFETY: proc_pid_rusage fills the struct of the flavor it is given.
    let usage = unsafe {
        let mut usage: libc::rusage_info_v4 = std::mem::zeroed();
        let rc = proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut usage).cast());
        assert_eq!(rc, 0);
        usage
    };
    (usage.ri_phys_footprint as f64 / 1e6, usage.ri_lifetime_max_phys_footprint as f64 / 1e6)
}

/// Runs in a process of its own (see `run`): types every sentence and prints the measures and the texts.
#[test]
#[ignore = "run by the other tests"]
fn child() {
    let options = RuntimeOptions {
        device: DeviceMode::Cpu,
        lm_quant: if std::env::var_os("TEST_Q8").is_some() { QuantMode::Q8_0 } else { QuantMode::F16 },
        ..RuntimeOptions::default()
    };
    let start = std::time::Instant::now();
    let mut rt = GgmlRuntime::open(&model().unwrap(), options).unwrap();
    println!("\n@open_ms\t{}", start.elapsed().as_secs_f64() * 1e3);
    println!("@backend\t{}", rt.backend_summary());
    let (now, peak) = footprint();
    println!("@opened\t{now}\n@open_peak\t{peak}");
    let mut times = Vec::new();
    for line in include_str!("data/nano_live.tsv").lines().skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        rt.reset_live_window();
        let mut text = String::new();
        for (at, c) in fields[1].char_indices() {
            let start = std::time::Instant::now();
            let found = rt.convert_live(fields[0], &fields[1][..at + c.len_utf8()], 1).unwrap();
            times.push(start.elapsed().as_secs_f64() * 1e3);
            text = found[0].text.clone();
        }
        println!("@text\t{text}");
    }
    times.sort_by(f64::total_cmp);
    println!("@p50\t{}\n@p95\t{}", times[times.len() / 2], times[times.len() * 95 / 100]);
    let (now, peak) = footprint();
    println!("@typed\t{now}\n@peak\t{peak}");
}

struct Run {
    out: String,
}

impl Run {
    fn all(&self, key: &str) -> Vec<&str> {
        self.out.lines().filter_map(|l| l.strip_prefix('@')?.strip_prefix(key)?.strip_prefix('\t')).collect()
    }
    fn mb(&self, key: &str) -> f64 {
        self.all(key)[0].parse().unwrap()
    }
}

fn run(env: &[(&str, &str)]) -> Run {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["child", "--exact", "--ignored", "--nocapture"])
        .envs(env.iter().copied())
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let run = Run { out: String::from_utf8(out.stdout).unwrap() };
    for key in ["backend", "open_ms", "opened", "open_peak", "typed", "peak", "p50", "p95"] {
        println!("{env:?} {key}: {}", run.all(key)[0]);
    }
    run
}

fn expected(column: usize) -> Vec<&'static str> {
    include_str!("data/nano_live.tsv").lines().skip(1).map(|l| l.split('\t').nth(column).unwrap()).collect()
}

#[test]
fn default_path_stays_small_and_keeps_its_results() {
    if model().is_none() {
        return;
    }
    let run = run(&[]);
    let column = if run.all("backend")[0].contains("sme2") { 2 } else { 3 };
    assert_eq!(run.all("text"), expected(column));
    assert!(run.mb("open_peak") <= 60.0, "{} MB while opening", run.mb("open_peak"));
    assert!(run.mb("typed") <= 70.0, "{} MB after typing", run.mb("typed"));
    assert!(run.mb("peak") <= 72.0, "{} MB at the peak", run.mb("peak"));
}

#[test]
fn path_without_sme2_keeps_its_results() {
    if model().is_none() {
        return;
    }
    let run = run(&[("MITSUME_GGML_NO_SME2", "1")]);
    assert!(!run.all("backend")[0].contains("sme2"), "{}", run.all("backend")[0]);
    assert_eq!(run.all("text"), expected(3));
}

#[test]
fn int8_path_without_sme2_stays_small() {
    if model().is_none() {
        return;
    }
    let run = run(&[("MITSUME_GGML_NO_SME2", "1"), ("TEST_Q8", "1")]);
    assert!(!run.all("backend")[0].contains("sme2"), "{}", run.all("backend")[0]);
    assert!(run.mb("open_peak") <= 60.0, "{} MB while opening", run.mb("open_peak"));
    assert!(run.mb("typed") <= 75.0, "{} MB after typing", run.mb("typed"));
    assert!(run.mb("peak") <= 80.0, "{} MB at the peak", run.mb("peak"));
}
