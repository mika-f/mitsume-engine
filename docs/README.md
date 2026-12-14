# mitsume-engine Documentation

Welcome to the **`mitsume-engine`** documentation. This guide covers building the engine, downloading `mitsume-v1` models, running kana-kanji conversion from Rust, C/C++, or Swift, customizing dictionaries and writer style, and running benchmarks.

## Which Integration Path Should I Use?

`mitsume-engine` provides two integration layers depending on your target platform and neural backend:

| Goal | Recommended Crate / Interface | Guide |
|---|---|---|
| **Use `mitsume-v1` directly in Rust** (macOS / Linux / Windows, CPU or GPU) | `mitsume-ggml` (`GgmlRuntime`) | [Rust API Guide](rust-api.md) |
| **Embed in C / C++ / Windows TSF / Linux fcitx5 & IBus** with zero extra neural dependencies | `mitsume-ggml` C API (`mitsume_ggml_*`) | [C FFI & Apple Integration](c-ffi-and-apple.md#option-a-cross-platform-ggml-c-api) |
| **Build a macOS / Apple Silicon IME using MLX** (or plug in a custom GPU/NPU runtime) | `mitsume-ffi` (`mitsume.h` / `MitsumeEngineFFI.xcframework`) | [C FFI & Apple Integration](c-ffi-and-apple.md#option-b-custom-neural-backend-via-mitsume-ffi--apple-xcframework) |
| **Run accuracy / latency / live-typing benchmarks** | `mitsume-ggml-eval` CLI | [CLI & Benchmarking](cli-and-benchmarking.md) |
| **Add custom words, huge domain dictionaries, style preferences, or build system dicts** | `mitsume-core` & `mitsume-tools` | [Dictionaries & Personalization](dictionaries-and-personalization.md) |

## Guides

1. **[Getting Started](getting-started.md)** — Prerequisites, cloning with submodules, downloading models from Hugging Face, bundle file layout, backend selection (CPU / Metal / CUDA / Vulkan), and quick smoke test.
2. **[Rust API Guide](rust-api.md)** — Opening models with `GgmlRuntime`, one-shot and `O(1)` live-typing conversion, context KV prefill, interactive segment editing, personalization, and timing diagnostics.
3. **[C FFI & Apple Integration](c-ffi-and-apple.md)** — Embedding via the batteries-included `mitsume-ggml` C API or building a platform-native runtime (such as Apple MLX in Swift) over `mitsume-ffi` and `MitsumeEngineFFI.xcframework`.
4. **[Dictionaries & Personalization](dictionaries-and-personalization.md)** — User lexicon (`.tsv`), zero-copy extra dictionaries (`.mdict` / Mozc / Google / ATOK / SKK), 4-axis writer style, commit/input history, and offline system dictionary builders (`mitsume-dict`, `mitsume-english`, `mitsume-single-kanji`, `mitsume-signs`).
5. **[CLI & Benchmarking](cli-and-benchmarking.md)** — Complete `mitsume-ggml-eval` flag reference, AJIMEE JSON dataset format, live-typing simulation, ablation options, and running the workspace test suite.

## Model Collection

All official `mitsume-v1` models (Apache-2.0) are published in the Hugging Face collection:

- **[Mitsume v1 Collection](https://huggingface.co/collections/sizumita/mitsume-v1-6b1ca3bedfee51678d8102e6)**
  - FP16 bundles: [`mitsume-v1-nano`](https://huggingface.co/sizumita/mitsume-v1-nano) (9.95M, 18.8 MB) · [`mitsume-v1-xsmall`](https://huggingface.co/sizumita/mitsume-v1-xsmall) (27.6M, 50.9 MB) · [`mitsume-v1-small`](https://huggingface.co/sizumita/mitsume-v1-small) (47.7M, 83.5 MB) · [`mitsume-v1-medium`](https://huggingface.co/sizumita/mitsume-v1-medium) (252.5M, 422.5 MB)
  - Pre-quantized MLX bundles: [`mitsume-v1-xsmall-mlx`](https://huggingface.co/sizumita/mitsume-v1-xsmall-mlx) (INT8, 34.0 MB) · [`mitsume-v1-small-mlx`](https://huggingface.co/sizumita/mitsume-v1-small-mlx) (INT8, 55.4 MB) · [`mitsume-v1-medium-mlx`](https://huggingface.co/sizumita/mitsume-v1-medium-mlx) (INT4, 189.6 MB)
