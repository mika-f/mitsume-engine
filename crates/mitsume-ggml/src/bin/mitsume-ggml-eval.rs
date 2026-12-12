use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use mitsume_core::PrefixWindowConfig;
use mitsume_ggml::{DeviceMode, GgmlRuntime, QuantMode, RuntimeOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct AjimeeItem {
    input: String,
    #[serde(default)]
    context_text: Option<String>,
    expected_output: Vec<String>,
}

fn levenshtein(a: &[char], b: &[char]) -> usize {
    let (m, n) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn dag_reaches_any(edges: &[(usize, usize, String)], reading_len: usize, targets: &[String]) -> bool {
    if reading_len == 0 || edges.is_empty() {
        return false;
    }
    let mut by_start: Vec<Vec<(usize, &str)>> = vec![Vec::new(); reading_len + 1];
    for (s, e, surf) in edges {
        if *s < *e && *e <= reading_len {
            by_start[*s].push((*e, surf.as_str()));
        }
    }
    for target in targets {
        let mut reach: Vec<HashSet<usize>> = vec![HashSet::new(); reading_len + 1];
        reach[0].insert(0);
        for pos in 0..reading_len {
            if reach[pos].is_empty() {
                continue;
            }
            let offsets: Vec<usize> = reach[pos].iter().copied().collect();
            for &(end, surf) in &by_start[pos] {
                for &off in &offsets {
                    if target[off..].starts_with(surf) {
                        reach[end].insert(off + surf.len());
                    }
                }
            }
        }
        if reach[reading_len].contains(&target.len()) {
            return true;
        }
    }
    false
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn print_usage() {
    eprintln!(
        "\
Usage: mitsume-ggml-eval --resources DIR --ajimee FILE [OPTIONS]

Required:
  --resources DIR         Model directory containing config.json, model.safetensors, vocab.json, lexicon.dict
  --ajimee FILE           AJIMEE-format JSON evaluation dataset

Runtime options:
  --device auto|cpu|gpu   Inference device (default: auto)
  --quant MODE            LM quantization: f16, q8_0 (default), q6_k, q5_k, q4_k, q4_1, q4_0
  --threads N             CPU worker threads (default: auto)
  --extra-dict FILE       Load an additional user/domain dictionary (.mdict or TSV/SKK; repeatable)
  --pool K                Number of top candidates to return (default: 5)
  --limit N               Evaluate only the first N items
  --min-len N             Filter items with reading length < N characters
  --timing-breakdown      Print per-stage engine timing breakdown to stderr

Ablation options:
  --no-lm                 Disable CharLM rescoring (Pruner-only baseline)
  --no-rev                Disable reverse CharLM scoring
  --rw FLOAT              Override reverse CharLM weight
  --rc FLOAT              Override reverse context weight
  --pruner-weight FLOAT   Override additive Pruner weight in DAG fusion
  --rev-gate FLOAT        Override Tier-2 reverse early-exit gate
  --verify-gate FLOAT     Override Tier-3 exact Prefix-Trie verification gate

Live-typing benchmark options:
  --live-typing           Simulate incremental character-by-character typing
  --step N                Characters appended per live-typing step (default: 1)
  --no-promote            Disable O(1) prefix-window promotion in live-typing mode
  --show-diffs            Print mispredicted items to stderr
  --trigger-len N         Prefix-window activation threshold (chars)
  --keep-tail N           Active tail length retained after promotion (chars)
  --min-crf FLOAT         Minimum CRF marginal for clause promotion
  --consensus-gap FLOAT   Minimum top-1/top-2 gap for clause promotion
  --stable-steps N        Consecutive stable steps before promotion
  --far-distance N        Minimum distance from cursor for promotion"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg_val = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);

    if has_flag("-h") || has_flag("--help") {
        print_usage();
        return;
    }

    let Some(res_dir) = arg_val("--resources") else {
        print_usage();
        std::process::exit(2);
    };
    let Some(aj_path) = arg_val("--ajimee") else {
        eprintln!("error: --ajimee FILE is required\n");
        print_usage();
        std::process::exit(2);
    };

    let mut opts = RuntimeOptions::default();
    if let Some(d) = arg_val("--device") {
        opts.device = match d.as_str() {
            "cpu" => DeviceMode::Cpu,
            "gpu" => DeviceMode::Gpu,
            _ => DeviceMode::Auto,
        };
    }
    if let Some(q) = arg_val("--quant") {
        opts.lm_quant = match q.as_str() {
            "q4_0" => QuantMode::Q4_0,
            "q4_1" => QuantMode::Q4_1,
            "q4_k" => QuantMode::Q4K,
            "q5_k" => QuantMode::Q5K,
            "q6_k" => QuantMode::Q6K,
            "q8_0" => QuantMode::Q8_0,
            "f16" => QuantMode::F16,
            other => {
                eprintln!("unknown --quant {other}, using q8_0");
                QuantMode::Q8_0
            }
        };
    }
    if let Some(t) = arg_val("--threads") {
        opts.n_threads = t.parse().unwrap_or(0);
    }
    if has_flag("--no-lm") {
        opts.use_lm = false;
    }
    if has_flag("--no-rev") {
        opts.use_rev = false;
    }
    if let Some(v) = arg_val("--rw") {
        if let Ok(x) = v.parse() {
            opts.rw = Some(x);
        }
    }
    if let Some(v) = arg_val("--rc") {
        if let Ok(x) = v.parse() {
            opts.rc = Some(x);
        }
    }
    if let Some(v) = arg_val("--pruner-weight") {
        if let Ok(x) = v.parse() {
            opts.pruner_weight = Some(x);
        }
    }
    if let Some(v) = arg_val("--rev-gate") {
        if let Ok(x) = v.parse() {
            opts.rev_gate = Some(x);
        }
    }
    if let Some(v) = arg_val("--verify-gate") {
        opts.verify_gate = v.parse().unwrap_or(opts.verify_gate);
    }
    if let Some(v) = arg_val("--exact-pruner-weight") {
        if let Ok(x) = v.parse() {
            opts.exact_pruner_weight = Some(x);
        }
    }
    let pool: usize = arg_val("--pool").and_then(|s| s.parse().ok()).unwrap_or(5);
    let limit_items: Option<usize> = arg_val("--limit").and_then(|s| s.parse().ok());
    let live_typing = has_flag("--live-typing");
    let no_promote = has_flag("--no-promote");
    let show_diffs = has_flag("--show-diffs");
    let timing_breakdown = has_flag("--timing-breakdown");
    let min_len: usize = arg_val("--min-len").and_then(|s| s.parse().ok()).unwrap_or(0);
    let type_step: usize = arg_val("--step").and_then(|s| s.parse().ok()).unwrap_or(1).max(1);

    let mut pw_cfg = PrefixWindowConfig::default();
    if let Some(v) = arg_val("--trigger-len").and_then(|s| s.parse().ok()) {
        pw_cfg.trigger_len = v;
    }
    if let Some(v) = arg_val("--keep-tail").and_then(|s| s.parse().ok()) {
        pw_cfg.keep_tail_len = v;
    }
    if let Some(v) = arg_val("--min-crf").and_then(|s| s.parse().ok()) {
        pw_cfg.min_crf_marginal = v;
    }
    if let Some(v) = arg_val("--consensus-gap").and_then(|s| s.parse().ok()) {
        pw_cfg.consensus_gap = v;
    }
    if let Some(v) = arg_val("--stable-steps").and_then(|s| s.parse().ok()) {
        pw_cfg.min_stable_steps = v;
    }
    if let Some(v) = arg_val("--far-distance").and_then(|s| s.parse().ok()) {
        pw_cfg.far_distance = v;
    }

    let t_open = Instant::now();
    let mut rt = GgmlRuntime::open(&PathBuf::from(&res_dir), opts).expect("open GgmlRuntime");
    rt.prefix_window.set_config(pw_cfg);
    let mut extra_idx = 0usize;
    for w in args.windows(2) {
        if w[0] == "--extra-dict" {
            let p = PathBuf::from(&w[1]);
            let (entries, readings) = rt
                .add_extra_dict(format!("extra_{extra_idx}"), &p)
                .unwrap_or_else(|e| panic!("load extra dict {}: {e}", p.display()));
            eprintln!("loaded extra dict {}: {} entries ({} readings)", p.display(), entries, readings);
            extra_idx += 1;
        }
    }
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let mut items: Vec<AjimeeItem> =
        serde_json::from_str(&std::fs::read_to_string(&aj_path).expect("read ajimee")).expect("parse ajimee");
    if min_len > 0 {
        items.retain(|it| it.input.chars().count() >= min_len);
    }
    if let Some(lim) = limit_items {
        items.truncate(lim);
    }

    if live_typing {
        let bucket_names = ["1-20", "21-40", "41-60", "61-80", "81-120"];
        let bucket_idx = |len: usize| -> usize {
            if len <= 20 {
                0
            } else if len <= 40 {
                1
            } else if len <= 60 {
                2
            } else if len <= 80 {
                3
            } else {
                4
            }
        };
        let mut bucket_total: [Vec<f64>; 5] = Default::default();
        let mut bucket_pruner: [Vec<f64>; 5] = Default::default();
        let mut bucket_lm: [Vec<f64>; 5] = Default::default();
        let mut all_steps_total: Vec<f64> = Vec::new();
        let mut final_total: Vec<f64> = Vec::new();
        let mut correct = 0usize;
        let mut oracle = 0usize;
        let mut cer_sum = 0.0f64;
        let mut total_keystrokes = 0usize;
        let mut max_active_len = 0usize;

        // Warm up once so caches/JIT/thread-pool are hot
        if let Some(first) = items.first() {
            let ctx = first.context_text.as_deref().unwrap_or("");
            let _ = rt.convert(ctx, &first.input, pool);
            rt.clear_cache();
        }
        let promo_before = rt.prefix_window.total_promotions();

        for (idx, item) in items.iter().enumerate() {
            let ctx = item.context_text.as_deref().unwrap_or("");
            rt.clear_cache();
            if !ctx.is_empty() {
                rt.prefill_context(ctx);
            }
            let char_bounds: Vec<usize> = item
                .input
                .char_indices()
                .map(|(b, _)| b)
                .chain(std::iter::once(item.input.len()))
                .collect();
            let rlen = char_bounds.len() - 1;
            let mut k = type_step.min(rlen);
            let last_cands = loop {
                let prefix = &item.input[..char_bounds[k]];
                let cands = if no_promote {
                    rt.convert(ctx, prefix, pool).expect("convert").0
                } else {
                    rt.convert_live(ctx, prefix, pool).expect("convert_live")
                };
                let tot_ms = rt.last_timing.total.as_secs_f64() * 1000.0;
                let pr_ms = rt.last_timing.pruner.as_secs_f64() * 1000.0;
                let lm_ms = (rt.last_timing.lm_fwd + rt.last_timing.lm_rev + rt.last_timing.lm_fuse)
                    .as_secs_f64()
                    * 1000.0;
                let bi = bucket_idx(k);
                bucket_total[bi].push(tot_ms);
                bucket_pruner[bi].push(pr_ms);
                bucket_lm[bi].push(lm_ms);
                all_steps_total.push(tot_ms);
                total_keystrokes += 1;
                let act_len = k.saturating_sub(rt.prefix_window.promoted_reading().chars().count());
                if act_len > max_active_len {
                    max_active_len = act_len;
                }
                if k == rlen {
                    final_total.push(tot_ms);
                    break cands;
                }
                k = (k + type_step).min(rlen);
            };

            let out = last_cands.first().map(|c| c.text.as_str()).unwrap_or("");
            let is_ok = item.expected_output.iter().any(|e| e == out);
            if is_ok {
                correct += 1;
            } else if show_diffs {
                eprintln!(
                    "[MISS #{idx} len={rlen} prom={}] got={out} | exp={:?}",
                    rt.prefix_window.clauses().len(),
                    item.expected_output
                );
            }
            if last_cands
                .iter()
                .any(|c| item.expected_output.iter().any(|e| e == &c.text))
            {
                oracle += 1;
            }
            let out_chars: Vec<char> = out.chars().collect();
            let best_cer = item
                .expected_output
                .iter()
                .map(|e| {
                    let ec: Vec<char> = e.chars().collect();
                    levenshtein(&ec, &out_chars) as f64 / ec.len().max(1) as f64
                })
                .fold(1.0f64, f64::min);
            cer_sum += best_cer;
        }

        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        all_steps_total.sort_by(|a, b| a.total_cmp(b));
        final_total.sort_by(|a, b| a.total_cmp(b));
        let mut buckets_json = serde_json::Map::new();
        for i in 0..5 {
            if bucket_total[i].is_empty() {
                continue;
            }
            let mut s = bucket_total[i].clone();
            s.sort_by(|a, b| a.total_cmp(b));
            buckets_json.insert(
                bucket_names[i].to_string(),
                serde_json::json!({
                    "steps": s.len(),
                    "mean": (mean(&s) * 100.0).round() / 100.0,
                    "p50": (percentile(&s, 0.50) * 100.0).round() / 100.0,
                    "p95": (percentile(&s, 0.95) * 100.0).round() / 100.0,
                    "pruner_mean": (mean(&bucket_pruner[i]) * 100.0).round() / 100.0,
                    "lm_mean": (mean(&bucket_lm[i]) * 100.0).round() / 100.0,
                }),
            );
        }
        let n = items.len().max(1) as f64;
        println!(
            "{}",
            serde_json::json!({
                "mode": if no_promote { "live-typing-baseline" } else { "live-typing-prefix-window" },
                "model": rt.model_name,
                "backend": rt.backend_summary(),
                "items": items.len(),
                "keystrokes": total_keystrokes,
                "promotions": rt.prefix_window.total_promotions() - promo_before,
                "max_active_len": max_active_len,
                "acc@1": correct as f64 / n,
                "oracle@K": oracle as f64 / n,
                "cer": ((cer_sum / n) * 10000.0).round() / 10000.0,
                "ms_all_steps": {
                    "mean": (mean(&all_steps_total) * 100.0).round() / 100.0,
                    "p50": (percentile(&all_steps_total, 0.50) * 100.0).round() / 100.0,
                    "p95": (percentile(&all_steps_total, 0.95) * 100.0).round() / 100.0,
                },
                "ms_final_step": {
                    "mean": (mean(&final_total) * 100.0).round() / 100.0,
                    "p50": (percentile(&final_total, 0.50) * 100.0).round() / 100.0,
                    "p95": (percentile(&final_total, 0.95) * 100.0).round() / 100.0,
                },
                "by_preedit_len": buckets_json,
            })
        );
        return;
    }

    let mut correct = 0usize;
    let mut oracle = 0usize;
    let mut dag_oracle = 0usize;
    let mut cer_sum = 0.0f64;
    let mut total_dag_edges = 0usize;
    let mut total_chars = 0usize;
    let mut warm_total = Vec::with_capacity(items.len());
    let mut warm_pruner = Vec::with_capacity(items.len());
    let mut warm_fwd = Vec::with_capacity(items.len());
    let mut warm_rev = Vec::with_capacity(items.len());
    let mut eng_lat = 0.0f64;
    let mut eng_inp = 0.0f64;
    let mut eng_low = 0.0f64;
    let mut eng_mrg = 0.0f64;
    let mut eng_upp = 0.0f64;
    let mut eng_src = 0.0f64;

    for pass in 0..2 {
        for item in &items {
            let ctx = item.context_text.as_deref().unwrap_or("");
            let (cands, conv) = rt.convert(ctx, &item.input, pool).expect("convert");
            if pass == 0 {
                let rlen = item.input.chars().count();
                total_chars += rlen;
                let dag_edges: Vec<(usize, usize, String)> = conv
                    .pruned_dag()
                    .map(|d| {
                        d.edges
                            .iter()
                            .map(|&e| {
                                let (s, t, surf) = conv.edge_info(e);
                                (s, t, surf.to_string())
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                total_dag_edges += dag_edges.len();
                if dag_reaches_any(&dag_edges, rlen, &item.expected_output) {
                    dag_oracle += 1;
                }
                let out = cands.first().map(|c| c.text.as_str()).unwrap_or("");
                if item.expected_output.iter().any(|e| e == out) {
                    correct += 1;
                }
                if cands.iter().any(|c| item.expected_output.iter().any(|e| e == &c.text)) {
                    oracle += 1;
                }
                let out_chars: Vec<char> = out.chars().collect();
                let best_cer = item
                    .expected_output
                    .iter()
                    .map(|e| {
                        let ec: Vec<char> = e.chars().collect();
                        levenshtein(&ec, &out_chars) as f64 / ec.len().max(1) as f64
                    })
                    .fold(1.0f64, f64::min);
                cer_sum += best_cer;
            } else {
                warm_total.push(rt.last_timing.total.as_secs_f64() * 1000.0);
                warm_pruner.push(rt.last_timing.pruner.as_secs_f64() * 1000.0);
                warm_fwd.push(rt.last_timing.lm_fwd.as_secs_f64() * 1000.0);
                warm_rev.push(rt.last_timing.lm_rev.as_secs_f64() * 1000.0);
                let et = rt.engine_last_timing();
                eng_lat += et.lattice.as_secs_f64() * 1000.0;
                eng_inp += et.inputs.as_secs_f64() * 1000.0;
                eng_low += et.pruner_lower.as_secs_f64() * 1000.0;
                eng_mrg += et.marginals.as_secs_f64() * 1000.0;
                eng_upp += et.pruner_upper.as_secs_f64() * 1000.0;
                eng_src += et.search.as_secs_f64() * 1000.0;
            }
        }
    }

    warm_total.sort_by(|a, b| a.total_cmp(b));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let n = items.len().max(1) as f64;
    println!(
        "{}",
        serde_json::json!({
            "model": rt.model_name,
            "backend": rt.backend_summary(),
            "open_ms": (open_ms * 10.0).round() / 10.0,
            "items": items.len(),
            "acc@1": correct as f64 / n,
            "oracle@K": oracle as f64 / n,
            "dag_oracle": dag_oracle as f64 / n,
            "avg_dag_epc": ((total_dag_edges as f64 / total_chars.max(1) as f64) * 1000.0).round() / 1000.0,
            "cer": ((cer_sum / n) * 10000.0).round() / 10000.0,
            "ms_warm": {
                "total_mean": (mean(&warm_total) * 100.0).round() / 100.0,
                "total_p50": (percentile(&warm_total, 0.50) * 100.0).round() / 100.0,
                "total_p95": (percentile(&warm_total, 0.95) * 100.0).round() / 100.0,
                "pruner_mean": (mean(&warm_pruner) * 100.0).round() / 100.0,
                "lm_fwd_mean": (mean(&warm_fwd) * 100.0).round() / 100.0,
                "lm_rev_mean": (mean(&warm_rev) * 100.0).round() / 100.0,
            }
        })
    );
    if timing_breakdown {
        eprintln!(
            "=== ENGINE_TIMING_MEAN (ms) === lattice={:.3} inputs={:.3} lower={:.3} marginals={:.3} upper={:.3} search={:.3}",
            eng_lat / n, eng_inp / n, eng_low / n, eng_mrg / n, eng_upp / n, eng_src / n
        );
    }
}
