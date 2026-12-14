# C FFI & Apple Integration

`mitsume-engine` exposes two C ABIs for non-Rust hosts:

1. **[Option A: `mitsume-ggml` C API](#option-a-cross-platform-ggml-c-api)** — A self-contained C library (`libmitsume_ggml`) that includes the full `ggml` + SIMD neural runtime. Ideal for **Windows (TSF)**, **Linux (fcitx5 / IBus)**, and C/C++/Python/Go applications that want drop-in conversion with zero external ML dependencies.
2. **[Option B: `mitsume-ffi` (`mitsume.h` & Apple `XCFramework`)](#option-b-custom-neural-backend-via-mitsume-ffi--apple-xcframework)** — A backend-agnostic C ABI (`libmitsume_ffi` / `MitsumeEngineFFI.xcframework`) where the host supplies neural network callbacks (for example, **Apple MLX in Swift** on macOS/iOS) while Rust remains the single source of truth for lattice construction, CRF search, DAG pruning, 3-tier CharLM planning, live-typing window promotion, segment editing, dictionaries, style, and history.

---

## Option A: Cross-Platform `mitsume-ggml` C API

### 1. Build the Library

`crates/mitsume-ggml` builds both static (`libmitsume_ggml.a` / `mitsume_ggml.lib`) and shared (`libmitsume_ggml.dylib` / `.so` / `.dll`) libraries:

```bash
cargo build --release -p mitsume-ggml
# Artifacts: target/release/libmitsume_ggml.{a,dylib,so,dll}
```

Enable CUDA or Vulkan on Linux/Windows with `--features cuda` or `--features vulkan`.

### 2. Exported C Declarations

The `extern "C"` API in `crates/mitsume-ggml/src/ffi.rs` has the following C declarations:

```c
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct GgmlRuntime GgmlRuntime;

typedef struct {
    const char *model_dir;  /* Path to mitsume-v1-* model bundle directory */
    int32_t device_mode;    /* 0 = Auto, 1 = Cpu, 2 = Gpu */
    int32_t lm_quant;       /* -1 = default (Q8_0), 0=Q4_0, 1=Q4_K, 2=Q8_0, 3=F16, 4=Q4_1, 5=Q5_K, 6=Q6_K */
    int32_t n_threads;      /* 0 = auto */
} MitsumeGgmlConfig;

typedef struct {
    char *text;
    float score;
    bool english;
    bool user;
} MitsumeGgmlCandidate;

typedef struct {
    MitsumeGgmlCandidate *items;
    size_t count;
} MitsumeGgmlCandidateList;

GgmlRuntime *mitsume_ggml_open(const MitsumeGgmlConfig *cfg);
void mitsume_ggml_close(GgmlRuntime *rt);

void mitsume_ggml_prefill_context(GgmlRuntime *rt, const char *context);
void mitsume_ggml_clear_cache(GgmlRuntime *rt);
void mitsume_ggml_reset_live(GgmlRuntime *rt);

/* Returns 0 on success, negative on error (-1 null arg, -2 invalid UTF-8, -3 runtime error). */
int32_t mitsume_ggml_convert(GgmlRuntime *rt, const char *context, const char *reading,
                             uint32_t limit, MitsumeGgmlCandidateList *out);

int32_t mitsume_ggml_convert_live(GgmlRuntime *rt, const char *context, const char *reading,
                                  uint32_t limit, MitsumeGgmlCandidateList *out);

void mitsume_ggml_candidate_list_free(MitsumeGgmlCandidateList *list);
```

### 3. Minimal C Example

```c
#include <stdio.h>

int main(void) {
    MitsumeGgmlConfig cfg = {
        .model_dir = "./models/mitsume-v1-xsmall",
        .device_mode = 1,   /* CPU */
        .lm_quant = -1,     /* default Q8_0 */
        .n_threads = 0,     /* auto */
    };
    GgmlRuntime *rt = mitsume_ggml_open(&cfg);
    if (!rt) {
        fprintf(stderr, "Failed to open mitsume model\n");
        return 1;
    }

    MitsumeGgmlCandidateList list = {0};
    if (mitsume_ggml_convert(rt, "ラーメンを食べるには", "はしがひつようだ。", 5, &list) == 0) {
        for (size_t i = 0; i < list.count; ++i) {
            printf("#%zu: %s (%.3f)\n", i + 1, list.items[i].text, list.items[i].score);
        }
        mitsume_ggml_candidate_list_free(&list);
    }

    mitsume_ggml_close(rt);
    return 0;
}
```

For live typing, call `mitsume_ggml_convert_live(...)` on each keystroke and call `mitsume_ggml_reset_live(rt)` on commit or cancel.

---

## Option B: Custom Neural Backend via `mitsume-ffi` & Apple `XCFramework`

Use `crates/mitsume-ffi` when your host runs the Pruner and CharLM in its own framework (for example, **Apple MLX** on Apple Silicon with pre-quantized `mitsume-v1-*-mlx` bundles, or ONNX Runtime / CoreML).

The full C header is [`crates/mitsume-ffi/include/mitsume.h`](../crates/mitsume-ffi/include/mitsume.h).

### 1. Building `MitsumeEngineFFI.xcframework` (macOS Apple Silicon)

```bash
./scripts/build-apple.sh
# Outputs: build/MitsumeEngineFFI.xcframework
```

Add `build/MitsumeEngineFFI.xcframework` as a `.binaryTarget` in your Swift package (`Package.swift`), then `import MitsumeEngineFFI` from Swift.

On Linux/Windows, build the static or dynamic library directly:

```bash
cargo build --release -p mitsume-ffi
# Header: crates/mitsume-ffi/include/mitsume.h
# Library: target/release/libmitsume_ffi.{a,so,dll}
```

### 2. Engine Lifecycle & Callback Architecture

All strings are NUL-terminated UTF-8. Every function returns `MITSUME_OK` (`0`) on success, or a non-zero error code (`MITSUME_ERROR_*`) whose human-readable description is retrieved via `mitsume_last_error_message()`.

1. **Open the engine (`mitsume_engine_open`)**:
   - Pass `MitsumeEngineConfig` (`dictionary_path`, `vocab_path`, optional `english_path`, `beam`, `self_cond`).
   - Pass `MitsumeBackend` containing your Pruner callbacks:
     - `rank`, `bos`, `eos`, `reads_style`, `reads_history`, `release`
     - For self-conditioned Pruners (`mitsume-v1`): supply `inter_bos`, `inter_eos`, `pruner_lower`, and `pruner_upper` (or leave `inter_*` NULL if your backend computes the intermediate CRF internally inside `pruner`).
   - Helper functions in `mitsume.h` keep Pruner preprocessing identical across backends:
     - `mitsume_pruner_surface_lengths`
     - `mitsume_pruner_surface_buckets`
     - `mitsume_pruner_edge_stack_plan`

2. **Run Pruner + Lattice (`mitsume_conversion_open` / `mitsume_conversion_open_keys`)**:
   - Use `mitsume_conversion_open(engine, context, reading, k, &conv, &cands)` for hiragana readings.
   - Use `mitsume_conversion_open_keys(engine, context, keys, chunks, chunk_count, k, &conv, &cands)` when you track romaji composition chunks and want seamless English word / raw-key candidates (`english.dat`).
   - To use a custom UTF-8 romaji table (including non-BMP Unicode such as `𛀆` U+1B006, IVS, emoji, or custom key layouts), call `mitsume_engine_set_romaji_table`, `mitsume_engine_set_romaji_table_tsv`, `mitsume_engine_load_romaji_table`, or `mitsume_engine_reset_romaji_table` (or set `MITSUME_ROMAJI_TABLE` before `mitsume_engine_open`). You can also compose keys directly through the engine's active table with `mitsume_engine_compose_romaji`.

3. **Run 3-Tier Bidirectional CharLM Fusion (`mitsume_conversion_fuse_three_tier`)**:
   - Implement the 4 pure tensor callbacks in `MitsumeLmBackend`:
     - `eval_dag_forward(ctx, const MitsumeForwardDagPlan *plan, float *out_logprobs)`
     - `eval_dag_reverse(ctx, const MitsumeReverseDagPlan *plan, float *out_logprobs)`
     - `eval_exact_forward(ctx, const MitsumeExactForwardPlan *plan, float *out_sums)`
     - `eval_exact_reverse(ctx, const MitsumeExactReversePlan *plan, float *out_rev, float *out_ctx)`
   - Rust handles Early-Exit, DAG-prefix KV reuse planning, Tier-1 Forward DAG, Tier-2 Reverse DAG, Tier-3 Exact Prefix-Trie verification, and exact Semi-Markov CRF fusion.
   - Fill `MitsumeThreeTierConfig` from the model's `config.json` (`lm.shared` / `lm.fwd`). Where it has `exact_pruner_weight` (`mitsume-v1-nano`), set `has_exact_pruner_weight` and `exact_pruner_weight`; where `shared_bidir` is `false`, set `MitsumeLmBackend.has_reverse` to `false`.
   - Keep Rust's KV cache metadata synchronized with your backend via `mitsume_engine_mark_lm_prefix_cached` (after context prefill) and `mitsume_engine_clear_lm_cache` (when clearing KV).

4. **Live-Typing `O(1)` Prefix-Window Promotion**:
   - Before each live conversion, call `mitsume_engine_live_prepare(engine, context, full_reading, &slice)`.
   - Convert `&full_reading[slice.promoted_reading_bytes]` using `slice.effective_context` as the context.
   - Prepend the promoted `slice.clauses[i].surface` strings to the returned candidates.
   - After `mitsume_conversion_fuse_three_tier`, call `mitsume_engine_live_observe(engine, active_reading, conv, &promoted_bytes)`.
   - Free `slice` with `mitsume_live_slice_free(&slice)` and call `mitsume_engine_live_reset(engine)` on commit/cancel.

5. **Interactive Segment Editing & Commits**:
   - `mitsume_conversion_split` — enter segment-editing mode for a chosen candidate.
   - `mitsume_conversion_segment_candidates` / `mitsume_conversion_choose` — re-select a single segment.
   - `mitsume_conversion_span_candidates` / `mitsume_conversion_choose_span` — re-select across multiple adjacent segments.
   - `mitsume_engine_set_emoji` — the newest version of Unicode Emoji the system's font draws, so that no candidate shows as a box; `MitsumeCandidate.sign` marks the emoji and other signs among the candidates, and `mitsume_conversion_has_signs` tells whether a span has any.
   - `mitsume_conversion_resize` — shift a segment boundary by `delta` lattice positions.
   - `mitsume_conversion_commit` + `mitsume_input_history_record` — record confirmed commits into decode-time history and neural input history.

6. **Memory Cleanup**:
   - Every list allocated by `mitsume-ffi` has a matching `*_free` function (`mitsume_candidate_list_free`, `mitsume_segment_list_free`, `mitsume_dag_edge_list_free`, `mitsume_user_entry_list_free`, `mitsume_history_item_list_free`, `mitsume_input_history_item_list_free`, `mitsume_live_slice_free`, `mitsume_chunk_list_free`, `mitsume_order_free`).
   - Always close handles with `mitsume_conversion_close` and `mitsume_engine_close`.

### 3. Threading & Error Handling Rules

- An engine handle (`MitsumeEngine *`) and its `MitsumeConversion *` handles must be used from **one thread at a time**.
- `mitsume_last_error_message()` is thread-local, never returns `NULL`, and remains valid until the next `mitsume_*` call on that thread.
