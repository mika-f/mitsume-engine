# Rust API Guide

`mitsume-ggml` exposes the complete, batteries-included `mitsume-v1` inference runtime (`GgmlRuntime`) on top of `mitsume-core`. It runs the full pipeline — unified dictionary lattice, self-conditioned CRF Pruner, decoupled-temperature homophone-safe DAG pruning, 3-tier bidirectional CharLM fusion, and `O(1)` live-typing prefix-window promotion.

## 1. Adding Dependencies

Add `mitsume-ggml` (and optionally `mitsume-core` for personalization types) to your `Cargo.toml`:

```toml
[dependencies]
mitsume-ggml = { git = "https://github.com/sizumita/mitsume-engine" }
mitsume-core = { git = "https://github.com/sizumita/mitsume-engine" }
```

Cargo fetches the `third_party/ggml` submodule automatically. Building still needs CMake and a C++17 compiler (see [Getting Started](getting-started.md#1-prerequisites)).

The API may still change between commits, so pin one with `rev`. Give both crates the same `rev`; otherwise Cargo builds two copies of `mitsume-core` whose types do not match:

```toml
mitsume-ggml = { git = "https://github.com/sizumita/mitsume-engine", rev = "<commit>" }
mitsume-core = { git = "https://github.com/sizumita/mitsume-engine", rev = "<commit>" }
```

To enable CUDA or Vulkan on Linux/Windows, pass crate features:

```toml
mitsume-ggml = { git = "https://github.com/sizumita/mitsume-engine", features = ["cuda"] }
# or features = ["vulkan"]
```

To work against a local checkout instead, replace `git` with `path = "path/to/mitsume-engine/crates/mitsume-ggml"` (and `crates/mitsume-core`).

## 2. Opening a Model and Running Conversion

```rust
use std::path::Path;
use mitsume_ggml::{DeviceMode, GgmlRuntime, QuantMode, RuntimeOptions};

fn main() -> Result<(), String> {
    let mut opts = RuntimeOptions::default();
    opts.device = DeviceMode::Cpu;      // Auto | Cpu | Gpu
    opts.lm_quant = QuantMode::Q8_0;    // F16 | Q8_0 | Q6K | Q5K | Q4K | Q4_1 | Q4_0
    opts.n_threads = 0;                 // 0 = auto-detect performance/physical cores

    let mut rt = GgmlRuntime::open(Path::new("./models/mitsume-v1-xsmall"), opts)?;
    println!("Loaded {} ({})", rt.model_name, rt.backend_summary());

    let context = "ラーメンを食べるには";
    let reading = "はしがひつようだ。"; // Hiragana input

    let (candidates, _conv) = rt.convert(context, reading, 5)?;
    for (i, c) in candidates.iter().enumerate() {
        println!("#{}: {} (score={:.3}, user={}, english={})", i + 1, c.text, c.score, c.user, c.english);
    }

    println!(
        "Timing: total={:.2}ms (pruner={:.2}ms, fwd={:.2}ms, rev={:.2}ms, fuse={:.2}ms)",
        rt.last_timing.total.as_secs_f64() * 1e3,
        rt.last_timing.pruner.as_secs_f64() * 1e3,
        rt.last_timing.lm_fwd.as_secs_f64() * 1e3,
        rt.last_timing.lm_rev.as_secs_f64() * 1e3,
        rt.last_timing.lm_fuse.as_secs_f64() * 1e3,
    );
    Ok(())
}
```

### `RuntimeOptions` Reference

| Field | Type | Default | Description |
|---|---|---|---|
| `device` | `DeviceMode` | `DeviceMode::Auto` | `Auto` (GPU if available, else CPU), `Cpu`, or `Gpu`. |
| `lm_quant` | `QuantMode` | `QuantMode::Q8_0` | On-load CharLM quantization (`F16`, `Q8_0`, `Q6K`, `Q5K`, `Q4K`, `Q4_1`, `Q4_0`). Direct CPU SIMD kernels use INT8/BF16 automatically when active. |
| `n_threads` | `i32` | `0` | Worker thread count (`0` = auto, also overridable via `MITSUME_GGML_THREADS`). |
| `use_lm` | `bool` | `true` | Enable 3-tier bidirectional CharLM fusion (`false` = Pruner-only). |
| `use_rev` | `bool` | `true` | Enable reverse CharLM rescoring (Tier 2 + Tier 3). |
| `rw` / `rc` / `pruner_weight` / `rev_gate` | `Option<f32>` | `None` | Optional overrides for fusion weights and Tier-2 gate. When `None`, reads tuned defaults from the model's `config.json`. |
| `verify_gate` / `prior_weight` / `finalist_gap` | `f32` | `ThreeTierConfig::default()` | Tier-3 exact Prefix-Trie verification thresholds. |

## 3. Pre-Filling Left Context (Optional Latency Optimization)

When the user focuses an editor or moves the cursor to a new document position (before typing the first kana), you can pre-compute the forward CharLM prefix KV cache for the preceding text (up to `max_context = 120` characters):

```rust
rt.prefill_context("きょうはいいてんきなので、");
// Subsequent rt.convert / rt.convert_live calls with the same context reuse the cached KV states.
```

Call `rt.clear_cache()` whenever you want to explicitly drop cached KV states and live-window state.

## 4. Live-Typing Conversion (`O(1)` Prefix-Window Promotion)

For real-time live conversion (calling the engine on every keystroke as the user types a long uncommitted sentence), use `convert_live` instead of `convert`:

```rust
let context = "";
for prefix in ["きょう", "きょうは", "きょうはいいてんきなのでこうえんをさんぽする"] {
    let candidates = rt.convert_live(context, prefix, 5)?;
    if let Some(top) = candidates.first() {
        println!("{} -> {}", prefix, top.text);
    }
}

// Always reset when the user commits, cancels, or moves the cursor:
rt.reset_live_window();
```

How `convert_live` works:
- Once the uncommitted reading exceeds `PrefixWindowConfig::trigger_len`, leading clauses far from the cursor that pass all safety gates (high CRF marginal, top-1/top-2 consensus gap, multi-step stability) are automatically promoted into `effective_context`, keeping per-keystroke latency bounded (`O(1)`) regardless of total preedit length.
- If the user hits Backspace, edits earlier text, or changes `context`, `PrefixWindow` automatically rolls back to the exact divergence boundary.
- You can customize thresholds via `rt.prefix_window.set_config(PrefixWindowConfig { .. })`.

## 5. Interactive Segment Editing (Bunsetsu / Clause Re-Selection & Resizing)

`rt.convert(...)` returns both `Vec<Candidate>` and a `Conversion` handle retaining the lattice and neural potentials. All segment edits reuse the existing CRF scores **without re-running the neural Pruner**:

```rust
let (candidates, mut conv) = rt.convert("", "わたしのなまえはなかのです", 5)?;

// 1. Start segment-by-segment editing from candidate #0
let segs = conv.split(0).map_err(|e| e.to_string())?;
println!("Segments: {:?}", segs.iter().map(|s| &s.text).collect::<Vec<_>>());

// 2. Get alternative candidates for segment 2 (k = 0 returns all of them)
let alt = rt.engine.segment_candidates(&mut conv, 2, 10).map_err(|e| e.to_string())?;
if alt.len() > 1 {
    conv.choose(2, 1).map_err(|e| e.to_string())?;
}

// 3. Or get candidates spanning segments 1..=2 together (covers full-span words & all splits)
let span_alt = rt.engine.span_candidates(&mut conv, 1, 2, 10).map_err(|e| e.to_string())?;
if !span_alt.is_empty() {
    conv.choose_span(1, 2, 0).map_err(|e| e.to_string())?;
}

// 4. Resize segment 0 by +1 or -1 reading characters and reconvert the tail
let resized = rt.engine.resize(&mut conv, 0, 1).map_err(|e| e.to_string())?;
if resized {
    println!("After resize: {:?}", conv.segments());
}
```

`segment_candidates` and `span_candidates` also offer what the lattice lacks for the whole span: the emoji and other signs it names (`すし`: 🍣, `やじるし`: →, `Candidate.sign`), the first twenty right after the candidates at the front and the others (a symbol's, all of them) after the other full-span candidates, and the single kanji read so (`ぼう`: 望), after all of these and before the partial ones; see [Single Kanji](dictionaries-and-personalization.md#6-single-kanji) and [Emoji and Other Signs](dictionaries-and-personalization.md#7-emoji-and-other-signs). `Engine::has_signs` tells whether a span has any. Such a candidate always has an empty `path`: choosing it gives the segment an edge, not the candidate.

## 6. Dictionaries, Writer Style, and Commit History

### User Lexicon & Extra Dictionaries

```rust
use std::path::Path;
use mitsume_core::user_lexicon::{Entry, Kind, UserLexicon};

// Personal user dictionary (in-memory or TSV file)
let mut user = UserLexicon::new();
user.add(Entry {
    reading: "みつめ".into(),
    surface: "Mitsume".into(),
    kind: Kind::Product,
    count: 0,
    last_selected: None,
}).map_err(|e| e.to_string())?;
rt.set_user_lexicon(user);

// Large-scale file-based extra dictionary (.mdict zero-copy mmap, Mozc TSV, SKK, etc.)
let (entries, readings) = rt.add_extra_dict("medical", Path::new("./dicts/medical.mdict"))?;
println!("Loaded extra dict: {entries} entries / {readings} readings");

// Unload later by ID
rt.remove_extra_dict("medical");
```

### Writer Style Preferences (4 Axes)

```rust
use mitsume_core::style::{Style, ARABIC, HALF, KANJI, UNSET};

rt.set_style(Style {
    numerals: ARABIC,      // 3人 / 2024年 (or KANJI / UNSET)
    alnum_width: HALF,     // A1 (or FULL / UNSET)
    symbol_width: UNSET,   // Leave to model
    native_counts: KANJI,  // 一つ / 二人 (or ARABIC / UNSET)
});
```

### Recording Commits (History Learning)

```rust
// 1. Confirmed commit history (decode-time score bonus, persisted via History::save/load)
let committed = conv.committed(None).map_err(|e| e.to_string())?;
rt.engine.commit(conv.reading(), &committed, None).map_err(|e| e.to_string())?;

// 2. Neural Pruner input history features (reading, surface pairs of committed sentence)
rt.record_input(&[("きょう", "今日"), ("は", "は"), ("はれ", "晴れ")]);
```

See [Dictionaries & Personalization](dictionaries-and-personalization.md) for file formats and `.mdict` compilation details.

## 7. Thread Safety & Concurrency

- `GgmlRuntime` and `Engine<B>` implement `Send`, so an instance can be moved to a dedicated worker thread (recommended for IME hosts so UI threads never block).
- A single instance must be accessed from **one thread at a time** (wrap in a single worker queue or `Mutex`).
- `Conversion` handles must be used only with the `Engine` that created them.
