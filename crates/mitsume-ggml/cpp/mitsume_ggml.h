#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MgPruner MgPruner;
typedef struct MgCharLM MgCharLM;

/// Tensor descriptor pointing into a memory-mapped safetensors payload.
typedef struct MgTensorView {
    const char * name;
    int32_t dtype;      // 0 = F32, 1 = F16, 2 = I8, 3 = U32
    int32_t ndim;
    int64_t shape[4];
    const void * data;
    size_t nbytes;
} MgTensorView;

/// Device selector: 0 = auto (best GPU if compiled, else CPU), 1 = force CPU, 2 = force GPU.
typedef enum MgDeviceMode {
    MG_DEVICE_AUTO = 0,
    MG_DEVICE_CPU = 1,
    MG_DEVICE_GPU = 2,
} MgDeviceMode;

/// LM quantization mode: 0 = Q4_0, 1 = Q4_K, 2 = Q8_0, 3 = F16, 4 = Q4_1, 5 = Q5_K, 6 = Q6_K.
typedef enum MgQuantMode {
    MG_QUANT_Q4_0 = 0,
    MG_QUANT_Q4_K = 1,
    MG_QUANT_Q8_0 = 2,
    MG_QUANT_F16 = 3,
    MG_QUANT_Q4_1 = 4,
    MG_QUANT_Q5_K = 5,
    MG_QUANT_Q6_K = 6,
} MgQuantMode;

/// Pruner configuration (mirrors config.json -> pruner; hashing & edge_stack topology live in Rust mitsume-core).
typedef struct MgPrunerConfig {
    int32_t layers;
    int32_t heads;
    int32_t d_model;
    int32_t rank;
    int32_t max_tokens;
    int32_t inter_layer;
    int32_t self_cond;
    int32_t surface_buckets;
    int32_t has_edge_stack;
    int32_t stack_layers;
    int32_t stack_heads;
    int32_t stack_ffn;
    int32_t style_axes;
    float style_scale;
    int32_t has_history;
    float history_scale;
    int32_t device_mode;
    int32_t n_threads;
} MgPrunerConfig;

/// CharLM configuration (mirrors config.json -> lm.{fwd,rev,shared}).
typedef struct MgCharLMConfig {
    int32_t d_model;
    int32_t layers;
    int32_t heads;
    int32_t kv_heads;
    int32_t ffn;
    int32_t vocab_size;
    int32_t output_vocab_size;
    int32_t max_context;
    int32_t rev_max_context;
    int32_t rev_bos;
    int32_t quant_mode;
    int32_t device_mode;
    int32_t n_threads;
    int32_t layer_map_len;
    int32_t layer_map[64];
    int32_t attn_map_len;
    int32_t attn_map[64];
    int32_t ffn_map_len;
    int32_t ffn_map[64];
} MgCharLMConfig;

// ---------- Pruner API ----------

MgPruner * mg_pruner_create(
    const MgPrunerConfig * cfg,
    const MgTensorView * tensors,
    size_t tensor_count,
    char * err_buf,
    size_t err_cap
);

void mg_pruner_destroy(MgPruner * p);

/// Writes the system's ids of the threads that the CPU kernels share beside the calling one, up to `cap`, and returns
/// how many. Makes the pool if there is none yet. None but on Linux and Android.
int32_t mg_cpu_worker_threads(int32_t * out, int32_t cap);
const char * mg_pruner_backend_name(const MgPruner * p);

/// Runs lower encoder + edge features + optional intermediate head.
/// `surf_lengths [n_unique]` and `word_buckets [n_unique * 2]` are precomputed in Rust `mitsume_core::pruner_plan`.
/// If `out_phi != NULL`, writes intermediate head `phi[E]`, `left[E*rank]`, `right[E*rank]`.
int32_t mg_pruner_lower(
    MgPruner * p,
    const uint32_t * tokens, size_t n_tokens,
    const uint32_t * segments,
    const uint32_t * reading_positions, size_t n_reading,
    const uint32_t * edge_features, size_t n_edges, size_t feat_width,
    const uint32_t * unique_surfaces, size_t n_unique, size_t surf_width,
    const int32_t * surf_lengths,
    const int32_t * word_buckets, // [n_unique * 2] or NULL if !has_word_emb
    const uint32_t * edge_surface_idx,
    const uint8_t * style, size_t style_width,
    const uint8_t * history, size_t history_width,
    float * out_phi, float * out_left, float * out_right
);

/// Runs upper encoder (with optional self-conditioning coverage [n_reading * n_edges]),
/// edge_stack (using precomputed Rust `EdgeStackPlan`: `stack_indices [K]`, `stack_rel [K*K]`, `stack_log_m [K]`),
/// and final head -> `out_phi[E]`, `out_left[E*rank]`, `out_right[E*rank]`.
int32_t mg_pruner_upper(
    MgPruner * p,
    const float * coverage,       // [n_reading * n_edges], NULL if no self-conditioning
    const int32_t * stack_indices,// [stack_k], NULL if no edge_stack
    const uint8_t * stack_rel,    // [stack_k * stack_k], NULL if no edge_stack
    const float * stack_log_m,    // [stack_k], NULL if no edge_stack
    size_t stack_k,
    float * out_phi, float * out_left, float * out_right
);

// ---------- CharLM API ----------

MgCharLM * mg_charlm_create(
    const MgCharLMConfig * cfg,
    const MgTensorView * tensors,
    size_t tensor_count,
    char * err_buf,
    size_t err_cap
);

void mg_charlm_destroy(MgCharLM * lm);
const char * mg_charlm_backend_name(const MgCharLM * lm);
void mg_charlm_clear_cache(MgCharLM * lm);

/// Pre-computes and caches Prefix KV for `[bos, ctx..., sep]`.
int32_t mg_charlm_prefill_prefix(
    MgCharLM * lm,
    const int32_t * prefix_ids, size_t prefix_len
);

/// Runs Forward DAG-LM with Prefix KV cache & Incremental DAG-Prefix KV cache, returning
/// gathered log-probs `out_logprobs[n_queries]` for each `(q_rows[i], q_toks[i])`.
/// `mask_f32` is row-major `[query_M, P + M]` (prefix hit) or `[P + M, P + M]` (uncached fused pass).
int32_t mg_charlm_eval_dag_forward(
    MgCharLM * lm,
    const int32_t * prefix_ids, size_t prefix_len,
    const int32_t * dag_toks, const int32_t * dag_pos, size_t dag_len,
    size_t reuse_tokens,
    const float * mask_f32, size_t mask_rows, size_t mask_cols,
    const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
);

/// Runs Reverse DAG-LM `[T]` (`toks[0] == rev_bos`), returning `out_logprobs[n_queries]`.
int32_t mg_charlm_eval_dag_reverse(
    MgCharLM * lm,
    const int32_t * toks, const int32_t * pos, size_t seq_len,
    const float * mask_f32,
    const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
);

/// Exact batched Forward log-probs reusing Prefix KV cache:
/// `cand_targets` is `[n_cands, max_c]` (right-padded with 0), `cand_keep` is `[n_cands, max_c]` (0/1).
int32_t mg_charlm_exact_forward(
    MgCharLM * lm,
    const int32_t * prefix_ids, size_t prefix_len,
    const int32_t * cand_targets, const float * cand_keep,
    size_t n_cands, size_t max_c,
    float * out_sums
);

/// Exact batched Reverse + Bayesian context log-probs:
/// `inputs`, `targets`, `out_mask`, `ctx_mask` are `[n_cands, T]`.
int32_t mg_charlm_exact_reverse(
    MgCharLM * lm,
    const int32_t * inputs, const int32_t * targets,
    const float * out_mask, const float * ctx_mask,
    size_t n_cands, size_t seq_len,
    float * out_rev, float * out_ctx
);

#ifdef __cplusplus
}
#endif
