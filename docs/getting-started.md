# Getting Started

This guide walks through building `mitsume-engine`, downloading a `mitsume-v1` model bundle, and verifying inference on your machine.

## 1. Prerequisites

- **Rust** (stable toolchain, Rust 2021 edition)
- **CMake >= 3.18** and a **C11 / C++17** compiler (Xcode Command Line Tools on macOS, GCC/Clang on Linux, MSVC/Clang on Windows)
- **Ninja** (optional, automatically used by `mitsume-ggml/build.rs` when installed for faster builds)
- **Git** with submodule support (`third_party/ggml`)
- Optional GPU toolkits:
  - **macOS**: Metal & Accelerate are enabled automatically via Xcode Command Line Tools.
  - **Linux / Windows (NVIDIA)**: CUDA Toolkit (`nvcc`, `cudart`, `cublas`).
  - **Linux / Windows (cross-vendor GPU)**: Vulkan SDK (`libvulkan` / `vulkan-1`).

## 2. Clone and Build

Initialize the `third_party/ggml` submodule before building:

```bash
git clone --recursive https://github.com/sizumita/mitsume-engine.git
cd mitsume-engine
```

If you cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

Build the workspace in release mode (always use `--release` when benchmarking or running inference — debug builds disable SIMD optimizations and are orders of magnitude slower):

```bash
cargo build --release --workspace
```

### Selecting GPU Backends at Build Time

| Platform / Backend | Build Command |
|---|---|
| macOS (CPU SME2/NEON + Metal) | `cargo build --release -p mitsume-ggml` *(Metal enabled by default)* |
| macOS (CPU-only, disable Metal) | `MITSUME_GGML_METAL=0 cargo build --release -p mitsume-ggml` |
| Linux / Windows (CPU AVX2 / AVX-512 / NEON) | `cargo build --release -p mitsume-ggml` |
| Linux / Windows + CUDA | `cargo build --release -p mitsume-ggml --features cuda` *(or `MITSUME_GGML_CUDA=1`)* |
| Linux / Windows + Vulkan | `cargo build --release -p mitsume-ggml --features vulkan` *(or `MITSUME_GGML_VULKAN=1`)* |

> **CPU Acceleration Note**: On Apple Silicon (M4+ SME2 via KleidiAI, M1–M3 NEON/Accelerate) and x86-64 (AVX-512 VNNI / AVX-VNNI / AVX2+FMA), `mitsume-ggml` compiles direct SIMD kernels (`GGML_NATIVE=ON`) for low-latency CPU inference. For `xsmall` and `small`, CPU execution is often as fast as or faster than GPU dispatch due to small per-keystroke batch sizes.

## 3. Download a `mitsume-v1` Model Bundle

Pick a model size from the [Mitsume v1 Collection](https://huggingface.co/collections/sizumita/mitsume-v1-6b1ca3bedfee51678d8102e6):

- **`mitsume-v1-nano`** (9.95M, 18.8 MB, 90.0% AJIMEE Acc@1, ~6.8 ms p50 on M4 CPU / ~8.1 ms on Intel CPU F16C) — ultra-compact sub-10M bundle for mobile/edge and minimal memory footprint.
- **`mitsume-v1-xsmall`** (27.6M, 90.0% AJIMEE Acc@1 / 89.0% FP16, ~10.7 ms p50 on M4 CPU / ~13.7 ms on Intel CPU F16C) — fast bidirectional CharLM for low-latency CPU live typing.
- **`mitsume-v1-small`** (47.7M, 91.0% AJIMEE Acc@1 / 90.5% FP16, ~18.3 ms p50 on M4 CPU / ~21.9 ms on Intel CPU F16C) — balanced accuracy and speed (shared bidirectional CharLM).
- **`mitsume-v1-medium`** (252.5M, 95.5% AJIMEE Acc@1, ~33.5 ms p50 on M4 CPU / ~41.3 ms on Intel CPU F16C) — highest conversion accuracy (separate forward + reverse CharLMs).

Download using the Hugging Face CLI (`hf`):

```bash
hf download sizumita/mitsume-v1-xsmall --local-dir ./models/mitsume-v1-xsmall
```

Or using `git lfs`:

```bash
git lfs install
git clone https://huggingface.co/sizumita/mitsume-v1-xsmall ./models/mitsume-v1-xsmall
```

### FP16 vs. `-mlx` Bundles

| Bundle Type | Examples | Recommended Runtime |
|---|---|---|
| **Standard FP16** | `mitsume-v1-{xsmall,small,medium}` | `mitsume-ggml` (quantizes CharLM weights on load to `q8_0` / `q4_k` / `f16` etc. for maximum accuracy) |
| **Pre-quantized MLX** | `mitsume-v1-{xsmall,small,medium}-mlx` | Apple MLX hosts via `mitsume-ffi`; also natively readable by `mitsume-ggml` if you want a smaller download/disk footprint |

### Model Bundle Directory Layout

Every `mitsume-v1` model directory is self-contained and expects these files:

```text
mitsume-v1-xsmall/
├── config.json          # Unified model architecture, Pruner metadata, and CharLM fusion defaults
├── model.safetensors    # Single weight archive (pruner.*, lm.shared.* or lm.fwd.* / lm.rev.*)
├── vocab.json           # Character vocabulary
├── lexicon.dict         # Memory-mapped unified Mozc + Sudachi dictionary
└── english.dat          # Optional romaji-typed English word lexicon
```

## 4. Quick Smoke Test

Create a tiny 2-item JSON file and run `mitsume-ggml-eval`:

```bash
cat <<'EOF' > /tmp/sample_eval.json
[
  {
    "context_text": "きょうはいいてんきなので、",
    "input": "こうえんをさんぽする",
    "expected_output": ["公園を散歩する"]
  },
  {
    "context_text": "ラーメンを食べるには",
    "input": "はしがひつようだ。",
    "expected_output": ["箸が必要だ。"]
  }
]
EOF

./target/release/mitsume-ggml-eval \
  --resources ./models/mitsume-v1-xsmall \
  --ajimee /tmp/sample_eval.json \
  --device cpu \
  --show-diffs
```

You should see JSON metrics printed to stdout (`"acc@1": 1.0`, latency statistics, and active backend summary).

## 5. Runtime Environment Variables

| Variable | Effect |
|---|---|
| `MITSUME_GGML_THREADS` | Override CPU worker thread count. Default: auto-detected performance / physical cores (capped at 8). |
| `MITSUME_GGML_LOG` | Set to any non-empty value (e.g. `1`) to enable verbose `ggml` backend logs (default: errors only). |
| `MITSUME_TEST_MODELS_DIR` | Path to a directory containing `mitsume-v1-*` subdirectories to enable neural integration tests during `cargo test --workspace --release`. |
| `MITSUME_USER_LEXICON` | *(C FFI `mitsume_engine_open` only)* Auto-load a user lexicon TSV file when opening an engine. |
| `MITSUME_HISTORY` | *(C FFI `mitsume_engine_open` only)* Auto-load a confirmed commit history TSV file when opening an engine. |

## Next Steps

- Embed in Rust: [Rust API Guide](rust-api.md)
- Embed in C / C++ / Swift: [C FFI & Apple Integration](c-ffi-and-apple.md)
- Add custom words, extra dictionaries, or style settings: [Dictionaries & Personalization](dictionaries-and-personalization.md)
- Run full AJIMEE or live-typing benchmarks: [CLI & Benchmarking](cli-and-benchmarking.md)
