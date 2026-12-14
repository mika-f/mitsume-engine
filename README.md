# mitsume-engine

`mitsume-engine` is the core inference and decoding engine for **`mitsume-v1`**, a neural Japanese kana-kanji conversion (IME) engine designed for low-latency, fully on-device execution across macOS, Linux, and Windows.

![AJIMEE Bench Accuracy vs. Model Size](assets/ajimee_bench_pareto.png)

![AJIMEE Bench Accuracy vs. Intel CPU Latency](assets/ajimee_bench_latency_intel.png)

## Architecture Overview

`mitsume-v1` decouples lattice pruning from autoregressive language modeling so high conversion accuracy can be achieved within ~10 ms on consumer CPUs:

1. **Unified Dictionary Lattice (`mitsume-core`)**
   - Combines Mozc and Sudachi lexicons into a compact memory-mapped binary (`lexicon.dict`), augmented with rendaku rules, numeric/width variants, user-registered custom words, zero-copy extra dictionaries (`.mdict`), and romaji-typed English words.
   - Applies a learned edge-cap priority order per reading position to bound lattice size without losing recall.
2. **Self-Conditioned Semi-Markov CRF Pruner**
   - Scores every lattice edge (unary potentials + low-rank transition factors) using a two-pass self-conditioned Transformer encoder with an intermediate CRF marginal feedback loop and structural EdgeStack attention.
   - Supports per-edge writer style preferences (4 axes: numerals, alphanumeric width, symbol width, native counters) and recent input history features (7 columns) without retraining or latency overhead when inactive.
3. **Decoupled-Temperature Homophone-Safe DAG Pruning**
   - Computes exact forward-backward marginals at a softened pruning temperature ($T_{\text{prune}} = 1.25$) while preserving exact $T_{\text{attn}} = 1.0$ marginals for downstream LM attention, protecting competing same-span homophones so rare contextual candidates remain reachable.
4. **Three-Tier Bidirectional CharLM Fusion (`lm_plan`)**
   - **Tier 1 (Forward DAG-CharLM)**: Scores the entire pruned DAG in a single KV-cached Transformer pass with log-marginal soft-bias attention and incremental live-typing DAG-prefix KV reuse.
   - **Tier 2 (Reverse DAG-CharLM)**: Conditionally evaluates right-to-left character log-probabilities when Tier-1 posterior margin is uncertain, fused via exact additive Semi-Markov CRF dynamic programming over the pruned DAG.
   - **Tier 3 (Exact Prefix-Trie Verification)**: Resolves remaining close top-K ties using exact causal Prefix-Trie forward/reverse CharLM passes (with lossless reuse of exact-ancestor DAG KV states).
5. **$O(1)$ Sliding Prefix-Window Promotion (`prefix_window`)**
   - During long-sentence live typing, promotes settled high-marginal leading clauses into the cached left context so per-keystroke latency stays bounded regardless of sentence length.

## Model Family (`mitsume-v1`)

| Model | Total Params | FP16 Size | AJIMEE Bench (Acc@1) | CER | M4 CPU p50 | Intel CPU p50 (F16C) | Pre-Quantized MLX Variant |
|---|---:|---:|---:|---:|---:|---:|---|
| [`mitsume-v1-nano`](https://huggingface.co/sizumita/mitsume-v1-nano) | 9.95M | 18.8 MB | **90.0%** | 1.22% | **6.8 ms** | **8.1 ms** | — *(already 18.8 MB FP16)* |
| [`mitsume-v1-xsmall`](https://huggingface.co/sizumita/mitsume-v1-xsmall) | 27.6M | 50.9 MB | **90.0%** *(89.0% FP16)* | 1.33% | **10.7 ms** | **13.7 ms** | [`mitsume-v1-xsmall-mlx`](https://huggingface.co/sizumita/mitsume-v1-xsmall-mlx) (INT8, 34.0 MB, 89.0%) |
| [`mitsume-v1-small`](https://huggingface.co/sizumita/mitsume-v1-small) | 47.7M | 83.5 MB | **91.0%** *(90.5% FP16)* | 1.09% | **18.3 ms** | **21.9 ms** | [`mitsume-v1-small-mlx`](https://huggingface.co/sizumita/mitsume-v1-small-mlx) (INT8, 55.4 MB, 90.5%) |
| [`mitsume-v1-medium`](https://huggingface.co/sizumita/mitsume-v1-medium) | 252.5M | 422.5 MB | **95.5%** | 0.49% | **33.5 ms** | **41.3 ms** | [`mitsume-v1-medium-mlx`](https://huggingface.co/sizumita/mitsume-v1-medium-mlx) (INT4, 189.6 MB, 95.0%) |

*Benchmarked on the 200-item [AJIMEE Bench](https://github.com/azooKey/AJIMEE-Bench) (`JWTD_v2/v1`) using exact sentence-level Top-1 match (`Acc@1`, without NFKC). Intel CPU p50 measured on Intel Core Ultra 7 265F (8 threads, lossless F16C AVX2+FMA matching Apple Metal FP16). Browse all releases in the [Mitsume v1 Hugging Face Collection](https://huggingface.co/collections/sizumita/mitsume-v1-6b1ca3bedfee51678d8102e6).*

## Documentation

Full usage guides live in [`docs/`](docs/README.md):

- **[Getting Started](docs/getting-started.md)** — Prerequisites, building with CPU / Metal / CUDA / Vulkan, downloading models from Hugging Face, and smoke testing
- **[Rust API Guide](docs/rust-api.md)** — `GgmlRuntime`, one-shot & `O(1)` live-typing conversion, context KV prefill, interactive segment editing, and thread safety
- **[C FFI & Apple Integration](docs/c-ffi-and-apple.md)** — Embedding via the cross-platform `mitsume-ggml` C API (Windows TSF / Linux fcitx5 & IBus) or building a custom backend (e.g. Apple MLX) via `mitsume-ffi` & `MitsumeEngineFFI.xcframework`
- **[Dictionaries & Personalization](docs/dictionaries-and-personalization.md)** — User lexicon TSV, zero-copy `.mdict` extra dictionaries (Mozc / Google / ATOK / SKK), 4-axis writer style, commit/input history, and offline `mitsume-tools` builders
- **[CLI & Benchmarking](docs/cli-and-benchmarking.md)** — `mitsume-ggml-eval` flag reference, AJIMEE JSON format, live-typing simulation, and ablation options

## Workspace Layout

| Crate | Description |
|---|---|
| [`crates/mitsume-core`](crates/mitsume-core) | Platform-independent conversion core: dictionary, lattice construction, CRF K-best search, self-conditioning, DAG pruning, 3-tier LM planning, prefix-window promotion, segment editing, user lexicon, extra dictionaries, style & history |
| [`crates/mitsume-ffi`](crates/mitsume-ffi) | Stable C ABI (`crates/mitsume-ffi/include/mitsume.h`) for Swift/Objective-C/C++ hosts and Apple `MitsumeEngineFFI.xcframework` |
| [`crates/mitsume-ggml`](crates/mitsume-ggml) | Cross-platform native neural runtime built on `ggml` + direct SIMD CPU kernels (Apple M4+ SME2 BF16 via KleidiAI, x86-64 AVX-512 VNNI / AVX-VNNI / AVX2+FMA INT8, ARM64 NEON, plus Metal / CUDA / Vulkan) and `mitsume-ggml-eval` CLI |
| [`crates/mitsume-tools`](crates/mitsume-tools) | Offline builders: `mitsume-dict` (`lexicon.dict`), `mitsume-english` (`english.dat`), and `mitsume-single-kanji` and `mitsume-signs` (the tables of single kanji and of emoji and other signs compiled into `mitsume-core`) |

## Build & Test

Ensure submodules (`third_party/ggml`) are initialized:

```bash
git submodule update --init --recursive
```

Run the full workspace test suite:

```bash
cargo test --workspace --release
```

Build the Apple `MitsumeEngineFFI.xcframework`:

```bash
./scripts/build-apple.sh
```

### GPU Backends (`mitsume-ggml`)

Metal is enabled automatically on macOS (disable with `MITSUME_GGML_METAL=0`). On Linux/Windows, enable CUDA or Vulkan via Cargo features or environment variables:

```bash
# CUDA
cargo build --release -p mitsume-ggml --features cuda
# Vulkan
cargo build --release -p mitsume-ggml --features vulkan
```

## Benchmark Evaluation

Build and run `mitsume-ggml-eval` against an AJIMEE-format JSON benchmark file:

```bash
cargo build --release -p mitsume-ggml --bin mitsume-ggml-eval

# Standard sentence conversion benchmark (CPU)
./target/release/mitsume-ggml-eval \
  --resources /path/to/mitsume-v1-medium \
  --ajimee /path/to/ajimee.json \
  --device cpu

# Live-typing benchmark with O(1) prefix-window promotion
./target/release/mitsume-ggml-eval \
  --resources /path/to/mitsume-v1-xsmall \
  --ajimee /path/to/ajimee.json \
  --device cpu \
  --live-typing
```

Run `./target/release/mitsume-ggml-eval --help` for all runtime, ablation, and live-typing flags.

## Environment Variables

| Variable | Description |
|---|---|
| `MITSUME_GGML_THREADS` | Override CPU worker thread count (default: auto-detected performance cores / physical cores, capped at 8) |
| `MITSUME_GGML_LOG` | Set to enable verbose internal `ggml` backend logs (default: errors only) |
| `MITSUME_GGML_METAL` / `CUDA` / `VULKAN` | Build-time backend toggles (`1` / `0`) |
| `MITSUME_TEST_MODELS_DIR` | Optional directory containing `mitsume-v1-*` model bundles to enable model integration tests in `mitsume-ggml` |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

`crates/mitsume-core/data/single_kanji.tsv`, which is compiled into the engine, is from Mozc and under its BSD 3-Clause license: reproduce [its notice](crates/mitsume-core/data/single_kanji.LICENSE) with any binary you distribute.

`crates/mitsume-core/data/signs.tsv` and `emoji_versions.tsv`, also compiled in, are made from the Japanese annotations of Unicode CLDR and Unicode's list of emoji, under the Unicode License v3: reproduce [their notice](crates/mitsume-core/data/signs.LICENSE) as well.
