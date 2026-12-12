# CLI & Benchmarking (`mitsume-ggml-eval`)

`mitsume-ggml-eval` evaluates accuracy, CER, DAG recall, and warm latency of any `mitsume-v1` model bundle against AJIMEE-format JSON datasets — both in full-sentence conversion mode and in keystroke-by-keystroke live-typing mode.

## 1. Build the CLI

```bash
cargo build --release -p mitsume-ggml --bin mitsume-ggml-eval
```

Binary path: `./target/release/mitsume-ggml-eval`

## 2. Dataset Format (AJIMEE JSON)

Input files are JSON arrays of objects:

```json
[
  {
    "context_text": "きょうはいいてんきなので、",
    "input": "こうえんをさんぽする",
    "expected_output": ["公園を散歩する"]
  },
  {
    "input": "にほんごのにゅうりょく",
    "expected_output": ["日本語の入力"]
  }
]
```

- `input` *(required)*: Hiragana reading string.
- `expected_output` *(required)*: Array of acceptable reference conversions (Top-1 exact match succeeds if candidate #1 equals any entry in `expected_output`).
- `context_text` *(optional)*: Left context preceding `input` (up to `max_context = 120` chars used by the forward CharLM).

## 3. Common Benchmark Commands

### Standard Sentence Conversion (CPU)

```bash
./target/release/mitsume-ggml-eval \
  --resources ./models/mitsume-v1-medium \
  --ajimee /path/to/ajimee.json \
  --device cpu \
  --quant q8_0
```

### GPU Benchmark (Metal / CUDA / Vulkan)

```bash
./target/release/mitsume-ggml-eval \
  --resources ./models/mitsume-v1-medium \
  --ajimee /path/to/ajimee.json \
  --device gpu \
  --quant f16
```

### Live-Typing Benchmark (with `O(1)` Prefix-Window Promotion)

Simulates typing each reading incrementally (`--step 1` char at a time) and reports per-keystroke latency percentiles alongside final-sentence accuracy:

```bash
./target/release/mitsume-ggml-eval \
  --resources ./models/mitsume-v1-xsmall \
  --ajimee /path/to/ajimee.json \
  --device cpu \
  --live-typing \
  --step 1
```

To compare against live typing without prefix-window promotion, add `--no-promote`.

### Testing Extra Dictionaries & Timing Breakdown

```bash
./target/release/mitsume-ggml-eval \
  --resources ./models/mitsume-v1-small \
  --ajimee /path/to/domain_eval.json \
  --device cpu \
  --extra-dict ./dicts/domain.mdict \
  --timing-breakdown \
  --show-diffs
```

## 4. Complete Flag Reference

### Required
| Flag | Description |
|---|---|
| `--resources DIR` | Path to a `mitsume-v1-*` model directory (`config.json`, `model.safetensors`, `vocab.json`, `lexicon.dict`). |
| `--ajimee FILE` | Path to an AJIMEE-format JSON evaluation dataset. |

### Runtime Options
| Flag | Default | Description |
|---|---|---|
| `--device auto\|cpu\|gpu` | `auto` | Inference device selection. |
| `--quant MODE` | `q8_0` | CharLM weight quantization: `f16`, `q8_0`, `q6_k`, `q5_k`, `q4_k`, `q4_1`, `q4_0`. |
| `--threads N` | `0` (auto) | CPU worker thread count. |
| `--extra-dict FILE` | — | Load an extra dictionary (`.mdict`, Mozc/Google/ATOK TSV, or SKK); may be passed multiple times. |
| `--pool K` | `5` | Number of top candidates requested per item (used for `oracle@K`). |
| `--limit N` | all | Evaluate only the first `N` items. |
| `--min-len N` | `0` | Skip items whose `input` reading is shorter than `N` characters. |
| `--timing-breakdown` | off | Print detailed per-stage Pruner/lattice timing breakdown to stderr. |
| `--show-diffs` | off | Print mispredicted items (gold vs. top-1) to stderr. |

### Ablation & Fusion Overrides
| Flag | Description |
|---|---|
| `--no-lm` | Disable CharLM rescoring (Pruner-only baseline). |
| `--no-rev` | Disable Tier-2 / Tier-3 reverse CharLM scoring. |
| `--rw FLOAT` | Override reverse CharLM weight. |
| `--rc FLOAT` | Override reverse context weight. |
| `--pruner-weight FLOAT` | Override additive Pruner weight in Semi-Markov CRF DAG fusion. |
| `--rev-gate FLOAT` | Override Tier-2 reverse CharLM early-exit gate. |
| `--verify-gate FLOAT` | Override Tier-3 exact Prefix-Trie verification gate. |

### Live-Typing Options
| Flag | Description |
|---|---|
| `--live-typing` | Enable incremental keystroke-by-keystroke simulation. |
| `--step N` | Characters appended per simulated keystroke (default: `1`). |
| `--no-promote` | Disable `O(1)` prefix-window promotion in live-typing mode. |
| `--trigger-len N` | Override `PrefixWindowConfig::trigger_len` (chars). |
| `--keep-tail N` | Override `PrefixWindowConfig::keep_tail` (chars). |
| `--min-crf FLOAT` | Override `PrefixWindowConfig::min_crf_marginal`. |
| `--consensus-gap FLOAT` | Override `PrefixWindowConfig::min_consensus_gap`. |
| `--stable-steps N` | Override `PrefixWindowConfig::min_stable_steps`. |
| `--far-distance N` | Override `PrefixWindowConfig::min_far_distance`. |

## 5. Interpreting Output JSON

`mitsume-ggml-eval` emits a single JSON summary line to stdout:

```json
{
  "model": "mitsume-v1-xsmall",
  "backend": "pruner(ggml-cpu(4t)+direct(sme2)) | lm.shared(bidir=true, direct-cpu(sme2,bf16))",
  "items": 200,
  "acc@1": 0.90,
  "oracle@K": 0.96,
  "dag_oracle": 0.995,
  "avg_dag_epc": 2.71,
  "cer": 0.0133,
  "open_ms": 145.2,
  "ms_warm": {
    "pruner_mean": 3.12,
    "lm_fwd_mean": 5.44,
    "lm_rev_mean": 2.81,
    "total_mean": 11.48,
    "total_p50": 10.73,
    "total_p95": 24.10
  }
}
```

- **`acc@1`**: Exact sentence-level Top-1 accuracy against `expected_output`.
- **`oracle@K`**: Fraction of items where an acceptable output appears within the top `--pool K` candidates.
- **`dag_oracle`**: Fraction of items where an acceptable output is reachable anywhere in the pruned DAG passed to the CharLM.
- **`avg_dag_epc`**: Average pruned DAG edges per reading character.
- **`cer`**: Character Error Rate (Levenshtein edit distance divided by total reference characters).
- **`open_ms`**: One-time model load time (ms).
- **`ms_warm`**: Warm per-conversion latency breakdown (ms; excludes cold warmup).

## 6. Running the Workspace Test Suite

Run all unit tests (no model files required):

```bash
cargo test --workspace --release
```

To also run neural model integration tests in `mitsume-ggml`, point `MITSUME_TEST_MODELS_DIR` to a parent folder containing `mitsume-v1-xsmall` / `mitsume-v1-medium`:

```bash
MITSUME_TEST_MODELS_DIR=./models cargo test --workspace --release
```
