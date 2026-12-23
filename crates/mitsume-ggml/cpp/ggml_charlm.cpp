#include "ggml_common.hpp"
#include "direct_charlm_sme2.hpp"
#include <functional>

using namespace mitsume_ggml;

namespace {

struct LMBlockW {
    ggml_tensor * ln1_w = nullptr;
    ggml_tensor * ln1_b = nullptr;
    ggml_tensor * ln2_w = nullptr;
    ggml_tensor * ln2_b = nullptr;
    ggml_tensor * qkv_w = nullptr;     // [D, (H + 2*KV)*hd]
    ggml_tensor * proj_w = nullptr;    // [D, D]
    ggml_tensor * fc_gate_up_w = nullptr; // [D, 2*FFN] stacked gate and up on Metal
    ggml_tensor * fc_gate_w = nullptr; // [D, FFN] separate SwiGLU gate
    ggml_tensor * fc1_w = nullptr;     // [D, FFN] (fc_up for SwiGLU)
    ggml_tensor * fc2_w = nullptr;     // [FFN, D] (fc_down for SwiGLU)
};

} // namespace

struct MgCharLM {
    MgCharLMConfig cfg{};
    BackendRunner runner;
    std::unique_ptr<DirectSme2CharLM> direct_sme2;
    bool pin_attn_cpu = false;

    // Topology is fixed for each builder within one LM; dimensions vary.
    // A DAG without an output projection always takes a fresh allocation plan.
    enum class Plan { Dynamic, Project, Prefill, Incremental, PrefixHit, Full, Reverse, ExactForward };
    Plan previous_plan = Plan::Dynamic;
    void alloc_graph(ggml_cgraph * gf, Plan plan) {
        runner.alloc_graph(gf, plan != Plan::Dynamic && previous_plan == plan);
        previous_plan = plan;
    }

    // Only after compute_graph has synchronized. In the pinned ggml, Metal's
    // shared buffer (MTL0) reports is_host=false too. Private buffers have
    // virtual addresses, so only allow the known shared type on device 0.
    bool readable(const ggml_tensor * t) const {
        return runner.is_cpu || (runner.is_metal && t->buffer &&
            std::strcmp(ggml_backend_buffer_name(t->buffer), "MTL0") == 0);
    }

    ggml_type kv_type = GGML_TYPE_F16;
    size_t kv_elem_bytes = sizeof(ggml_fp16_t);
    ggml_context * weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_context * repack_ctx = nullptr;
    ggml_backend_buffer_t repack_buf = nullptr;

    int32_t emb_rows = 0; // padded vocab rows (e.g. 7552)
    int32_t emb_dim = 0;  // == cfg.d_model unless factorized via emb_proj.weight
    int32_t kv_heads = 0;
    bool use_rmsnorm = false;
    bool is_swiglu = false;
    ggml_tensor * emb_f16 = nullptr;      // [emb_dim, emb_rows] F16 for fast token lookup
    ggml_tensor * emb_proj_in = nullptr;  // [emb_dim, D] optional input projection (emb_dim -> D)
    ggml_tensor * emb_proj_out = nullptr; // [D, emb_dim] optional output projection (D -> emb_dim)
    ggml_tensor * emb_head = nullptr;     // [emb_dim, emb_rows] for vocab projection
    ggml_tensor * norm_w = nullptr;     // [D]
    ggml_tensor * norm_b = nullptr;     // [D]
    std::vector<LMBlockW> blocks;

    // Prefix KV Cache stored as F32 on CPU (zero cast/dequant overhead) or FP16 on GPU (2x less VRAM traffic)
    std::vector<int32_t> cached_prefix_ids;
    std::vector<std::vector<uint8_t>> prefix_k; // [L][H * P * hd * kv_elem_bytes], layout [hd, P, H]
    std::vector<std::vector<uint8_t>> prefix_v; // [L][H * P * hd * kv_elem_bytes], layout [hd, P, H]
    std::vector<float> prefix_last;             // [D] normalized last prefix state

    // Incremental Live-Typing DAG-Prefix KV Cache
    int32_t cached_dag_len = 0;
    std::vector<std::vector<uint8_t>> dag_k; // [L][H * M * hd * kv_elem_bytes], layout [hd, M, H]
    std::vector<std::vector<uint8_t>> dag_v; // [L][H * M * hd * kv_elem_bytes], layout [hd, M, H]
    std::vector<float> dag_norm;             // [M * D]

    ~MgCharLM() {
        if (repack_buf) ggml_backend_buffer_free(repack_buf);
        if (repack_ctx) ggml_free(repack_ctx);
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
    }
};

namespace {

using Plan = MgCharLM::Plan;

/// Deduplicate `q_rows[0..n_queries]` into `unique_rows[0..U]` and `local_rows[0..n_queries]`.
void dedup_query_rows(
    int32_t total_rows,
    const int32_t * q_rows, size_t n_queries,
    std::vector<int32_t> & unique_rows,
    std::vector<int32_t> & local_rows
) {
    std::vector<int32_t> row_map(total_rows, -1);
    unique_rows.clear();
    unique_rows.reserve(n_queries);
    local_rows.resize(n_queries);
    for (size_t i = 0; i < n_queries; ++i) {
        int32_t r = q_rows[i];
        if (row_map[r] < 0) {
            row_map[r] = (int32_t)unique_rows.size();
            unique_rows.push_back(r);
        }
        local_rows[i] = row_map[r];
    }
}

/// Compute exact FP32 log-probs from projected logits `[U, stride_v]` over `0..<output_vocab_size`.
void gather_logprobs_from_logits(
    const float * logits_host, int32_t U, int32_t stride_v, int32_t output_vocab_size,
    const std::vector<int32_t> & local_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
) {
    std::vector<float> lse(U);
    row_logsumexp_f32(logits_host, U, stride_v, output_vocab_size, lse.data());
    for (size_t i = 0; i < n_queries; ++i) {
        int32_t u = local_rows[i];
        int32_t tok = q_toks[i];
        out_logprobs[i] = logits_host[(size_t)u * stride_v + tok] - lse[u];
    }
}

/// Read projected `[U, emb_rows]` logits from ggml tensor and compute exact FP32 log-probs.
void gather_logprobs_from_tensor(
    MgCharLM * lm, ggml_tensor * out_tensor, int32_t U,
    const std::vector<int32_t> & local_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
) {
    if (lm->readable(out_tensor)) {
        gather_logprobs_from_logits((const float *)out_tensor->data, U, lm->emb_rows, lm->cfg.output_vocab_size,
                                    local_rows, q_toks, n_queries, out_logprobs);
    } else {
        std::vector<float> logits_host((size_t)U * lm->emb_rows);
        ggml_backend_tensor_get(out_tensor, logits_host.data(), 0, logits_host.size() * sizeof(float));
        gather_logprobs_from_logits(logits_host.data(), U, lm->emb_rows, lm->cfg.output_vocab_size,
                                    local_rows, q_toks, n_queries, out_logprobs);
    }
}

/// Apply one Transformer block to `x [D, T_q, B]` with optional prefix KV (`pK/pV [hd, P, H]`)
/// and optional incremental DAG KV (`dK/dV [hd, R, H]`), writing `[hd, T_q, H]` K/V to `out_k/out_v`.
ggml_tensor * run_lm_block(
    ggml_context * ctx,
    ggml_tensor * x,
    const LMBlockW & b,
    int32_t heads,
    int32_t kv_heads,
    const BackendRunner & runner,
    ggml_type kv_type,
    BackendRunner * pin_runner,
    ggml_tensor * pos_i32,    // [T_q]
    ggml_tensor * attn_mask,  // [T_kv, T_q] F32 or nullptr
    ggml_tensor * pK,         // [hd, P, KV] kv_type or nullptr
    ggml_tensor * pV,         // [hd, P, KV] kv_type or nullptr
    ggml_tensor * dK,         // [hd, R, KV] kv_type or nullptr
    ggml_tensor * dV,         // [hd, R, KV] kv_type or nullptr
    ggml_tensor ** out_k,
    ggml_tensor ** out_v
) {
    const int64_t D = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    const int64_t hd = D / heads;
    const int64_t kv_dim = (int64_t)kv_heads * hd;
    const bool gpu_f32 = !runner.is_cpu;
    // Metal's NeoX RoPE, matmul and F32->F16 copy kernels all index the
    // outer dimensions using byte strides. The Q/K/V slices are disjoint.
    const bool strided = runner.is_metal && hd >= 32 && hd % 4 == 0;
    const auto pack_if_needed = [&](ggml_tensor * t) { return strided ? t : ggml_cont(ctx, t); };

    ggml_tensor * h = layer_norm(ctx, x, b.ln1_w, b.ln1_b);
    ggml_tensor * qkv = linear(ctx, h, b.qkv_w, nullptr, gpu_f32); // [(H+2*KV)*hd, T, B]
    const size_t nb1 = qkv->nb[1];
    const size_t nb2 = qkv->nb[2];

    const auto rope = [&](ggml_tensor * t) {
        return ggml_rope_ext_inplace(ctx, t, pos_i32, nullptr, (int)hd, GGML_ROPE_TYPE_NEOX,
                                     0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    // The Q and K heads use the same positions and rotation. Rotate all of
    // them in one strided dispatch on Metal, leaving V entirely untouched.
    ggml_tensor * qk = qkv;
    if (strided) {
        qk = rope(ggml_view_4d(ctx, qkv, hd, heads + kv_heads, T, B, hd * sizeof(float), nb1, nb2, 0));
    }
    ggml_tensor * q = ggml_view_4d(ctx, qk, hd, heads, T, B, hd * sizeof(float), nb1, nb2, 0);
    ggml_tensor * k = ggml_view_4d(ctx, qk, hd, kv_heads, T, B, hd * sizeof(float), nb1, nb2, (size_t)D * sizeof(float));
    ggml_tensor * v = ggml_view_4d(ctx, qkv, hd, kv_heads, T, B, hd * sizeof(float), nb1, nb2, (size_t)(D + kv_dim) * sizeof(float));
    if (!strided) {
        q = rope(ggml_cont(ctx, q));
        k = rope(ggml_cont(ctx, k));
    }

    const bool has_kv_cache = (pK != nullptr || dK != nullptr || out_k != nullptr);
    const bool cast_kv_f16 = has_kv_cache && (kv_type == GGML_TYPE_F16);

    // Permute q, k to [hd, T, H/KV, B]
    q = pack_if_needed(ggml_permute(ctx, q, 0, 2, 1, 3));
    k = pack_if_needed(ggml_permute(ctx, k, 0, 2, 1, 3));

    ggml_tensor * k_cur = cast_kv_f16 ? ggml_cast(ctx, k, GGML_TYPE_F16) : k;
    if (out_k) *out_k = k_cur;

    ggml_tensor * k_full = k_cur;
    ggml_tensor * v_t = nullptr;
    if (!has_kv_cache) {
        v_t = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    } else {
        v = pack_if_needed(ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor * v_cur = cast_kv_f16 ? ggml_cast(ctx, v, GGML_TYPE_F16) : v;
        if (out_v) *out_v = v_cur;

        ggml_tensor * v_full = v_cur;
        if (dK && dV) {
            k_full = ggml_concat(ctx, dK, k_full, 1);
            v_full = ggml_concat(ctx, dV, v_full, 1);
        }
        if (pK && pV) {
            ggml_tensor * pk_use = pK;
            ggml_tensor * pv_use = pV;
            if (B > 1) {
                pk_use = ggml_repeat(ctx, pK, ggml_new_tensor_4d(ctx, kv_type, hd, pK->ne[1], kv_heads, B));
                pv_use = ggml_repeat(ctx, pV, ggml_new_tensor_4d(ctx, kv_type, hd, pV->ne[1], kv_heads, B));
            }
            k_full = ggml_concat(ctx, pk_use, k_full, 1);
            v_full = ggml_concat(ctx, pv_use, v_full, 1);
        }
        v_t = ggml_cont(ctx, ggml_transpose(ctx, v_full));
    }

    ggml_tensor * kq = ggml_mul_mat(ctx, k_full, q); // [T_kv, T_q, H, B] F32
    if (gpu_f32) ggml_prec_set_src(kq, GGML_PREC_F32, 1);
    if (pin_runner) pin_runner->pin_to_cpu(kq);
    kq = ggml_soft_max_ext(ctx, kq, attn_mask, 1.0f / std::sqrt((float)hd), 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);  // [hd, T_q, H, B] F32
    if (gpu_f32) ggml_prec_set_src(kqv, GGML_PREC_F32, 1);
    if (pin_runner) pin_runner->pin_to_cpu(kqv);
    kqv = ggml_cont_3d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), D, T, B);

    x = ggml_add(ctx, x, linear(ctx, kqv, b.proj_w, nullptr, gpu_f32));
    ggml_tensor * h2 = layer_norm(ctx, x, b.ln2_w, b.ln2_b);
    ggml_tensor * hid;
    if (b.fc_gate_up_w) {
        auto * gu = linear(ctx, h2, b.fc_gate_up_w, nullptr, gpu_f32);
        const int64_t F = gu->ne[0] / 2;
        auto * gate = ggml_view_3d(ctx, gu, F, T, B, gu->nb[1], gu->nb[2], 0);
        auto * up = ggml_view_3d(ctx, gu, F, T, B, gu->nb[1], gu->nb[2], (size_t)F * sizeof(float));
        // Keep the intermediate rounding: Metal's fused swiglu rounds differently.
        hid = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    } else if (b.fc_gate_w) {
        hid = ggml_mul(ctx, ggml_silu(ctx, linear(ctx, h2, b.fc_gate_w, nullptr, gpu_f32)),
                       linear(ctx, h2, b.fc1_w, nullptr, gpu_f32));
    } else {
        hid = ggml_gelu_erf(ctx, linear(ctx, h2, b.fc1_w, nullptr, gpu_f32));
    }
    ggml_tensor * ffn = linear(ctx, hid, b.fc2_w, nullptr, gpu_f32);
    return ggml_add(ctx, x, ffn);
}

inline ggml_tensor * embed_tokens(ggml_context * ctx, const MgCharLM * lm, ggml_tensor * t_ids) {
    ggml_tensor * x = ggml_get_rows(ctx, lm->emb_f16, t_ids); // [E, ...]
    if (lm->emb_proj_in) {
        x = ggml_mul_mat(ctx, lm->emb_proj_in, x); // [D, ...]
    }
    return x;
}

/// Project hidden states `[D, U]` through `emb_head` -> `[emb_rows, U]`.
inline ggml_tensor * project_vocab(ggml_context * ctx, const MgCharLM * lm, ggml_tensor * h) {
    ggml_tensor * h_head = lm->emb_proj_out ? ggml_mul_mat(ctx, lm->emb_proj_out, h) : h;
    ggml_tensor * logits = ggml_mul_mat(ctx, lm->emb_head, h_head);
    if (!lm->runner.is_cpu) {
        ggml_prec_set_src(logits, GGML_PREC_F32, 1);
    }
    return logits;
}

/// Fallback standalone vocab projection (used only on 100% cached DAG hit where no Transformer graph runs).
void project_and_gather_host(
    MgCharLM * lm,
    const float * states, int32_t total_rows,
    const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
) {
    if (n_queries == 0) return;
    const int32_t D = lm->cfg.d_model;
    std::vector<int32_t> unique_rows, local_rows;
    dedup_query_rows(total_rows, q_rows, n_queries, unique_rows, local_rows);
    const int32_t U = (int32_t)unique_rows.size();
    std::vector<float> u_states((size_t)U * D);
    for (int32_t u = 0; u < U; ++u) {
        std::memcpy(u_states.data() + (size_t)u * D, states + (size_t)unique_rows[u] * D, (size_t)D * sizeof(float));
    }

    ggml_init_params gp{ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_u = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, U);
    ggml_tensor * logits = project_vocab(ctx, lm, t_u); // [emb_rows, U]
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);
    lm->alloc_graph(gf, Plan::Project);
    ggml_backend_tensor_set(t_u, u_states.data(), 0, u_states.size() * sizeof(float));
    lm->runner.compute_graph(gf);

    gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks, n_queries, out_logprobs);
    ggml_free(ctx);
}

/// Slice `[hd, len, H]` from `[hd, total_T, H]` raw byte buffer (offset along dim 1).
void slice_kv_raw(std::vector<uint8_t> & out, const uint8_t * full, int32_t hd, int32_t total_T, int32_t H,
                                  int32_t start_t, int32_t count_t, size_t elem_bytes) {
    const size_t row_bytes = (size_t)hd * elem_bytes;
    out.resize((size_t)H * count_t * row_bytes);
    for (int32_t h = 0; h < H; ++h) {
        const uint8_t * src = full + ((size_t)h * total_T + start_t) * row_bytes;
        uint8_t * dst = out.data() + (size_t)h * count_t * row_bytes;
        std::memcpy(dst, src, (size_t)count_t * row_bytes);
    }
}

/// Concatenate `[hd, a_T, H]` and `[hd, b_T, H]` along dim 1.
std::vector<uint8_t> concat_kv_raw(const uint8_t * a, int32_t stride_a, int32_t a_T,
                                   const uint8_t * b, int32_t b_T,
                                   int32_t hd, int32_t H, size_t elem_bytes) {
    const size_t row_bytes = (size_t)hd * elem_bytes;
    std::vector<uint8_t> out((size_t)H * (a_T + b_T) * row_bytes);
    for (int32_t h = 0; h < H; ++h) {
        uint8_t * dst = out.data() + (size_t)h * (a_T + b_T) * row_bytes;
        std::memcpy(dst, a + (size_t)h * stride_a * row_bytes, (size_t)a_T * row_bytes);
        std::memcpy(dst + (size_t)a_T * row_bytes, b + (size_t)h * b_T * row_bytes, (size_t)b_T * row_bytes);
    }
    return out;
}

} // namespace

extern "C" {

MgCharLM * mg_charlm_create(const MgCharLMConfig * cfg, const MgTensorView * tensors,
                            size_t tensor_count, char * err_buf, size_t err_cap) {
    if (!cfg || !tensors) {
        set_err(err_buf, err_cap, "null arguments");
        return nullptr;
    }
    auto tmap = build_tensor_map(tensors, tensor_count);
    auto get_req = [&](const std::string & name) -> const MgTensorView * {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            set_err(err_buf, err_cap, "charlm missing tensor: " + name);
            return nullptr;
        }
        return &it->second;
    };

    auto * lm = new MgCharLM();
    lm->cfg = *cfg;
    // Auto without a usable GPU is CPU, direct kernels included.
    lm->runner.init_gpu(cfg->device_mode);
    const bool has_gpu = lm->runner.backend != nullptr;
    const bool want_direct_cpu =
        (cfg->device_mode == MG_DEVICE_CPU || (cfg->device_mode == MG_DEVICE_AUTO && !has_gpu)) &&
        (
#ifdef MITSUME_HAVE_SME2_KAI
            has_arm_sme2() ||
#endif
#if defined(__x86_64__) || defined(_M_X64)
            (mitsume_cpu::cpu_features().avx2_fma &&
             (cfg->quant_mode == MG_QUANT_Q8_0 || cfg->quant_mode == MG_QUANT_F16))
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__APPLE__)
            // Only when CPU is asked for: the direct matmuls have no NEON kernels yet, so Auto keeps ggml's.
            (cfg->device_mode == MG_DEVICE_CPU &&
             (cfg->quant_mode == MG_QUANT_Q8_0 || cfg->quant_mode == MG_QUANT_F16))
#else
            false
#endif
        );
    if (want_direct_cpu) {
        auto d = std::make_unique<DirectSme2CharLM>();
        std::string err;
        if (!d->init(*cfg, tmap, err)) {
            set_err(err_buf, err_cap, err);
            delete lm;
            return nullptr;
        }
        lm->runner.name = d->backend_label;
        lm->direct_sme2 = std::move(d);
        return lm;
    }
    lm->runner.init(has_gpu ? cfg->device_mode : MG_DEVICE_CPU, cfg->n_threads, (size_t)cfg->layers * 96 + 128);
    lm->kv_type = lm->runner.is_cpu ? GGML_TYPE_F32 : GGML_TYPE_F16;
    lm->kv_elem_bytes = lm->runner.is_cpu ? sizeof(float) : sizeof(ggml_fp16_t);
    lm->pin_attn_cpu = lm->runner.is_cpu && lm->runner.use_blas;

    const int32_t D = cfg->d_model;
    const ggml_type q_d = pick_lm_quant(cfg->quant_mode, D);
    // Output vocab head: F32 on CPU+BLAS (zero-dequant AMX/BLAS + lossless), F16 everywhere else.
    const ggml_type q_head = (lm->runner.is_cpu && lm->runner.use_blas) ? GGML_TYPE_F32 : GGML_TYPE_F16;

    ggml_backend_buffer_type_t repack_buft = lm->runner.is_cpu ? get_cpu_repack_buft() : nullptr;

    const size_t max_tensors = (size_t)cfg->layers * 12 + 16;
    ggml_init_params wp{ggml_tensor_overhead() * max_tensors, nullptr, true};
    lm->weight_ctx = ggml_init(wp);
    if (repack_buft) {
        lm->repack_ctx = ggml_init(wp);
    }
    size_t n_repacked = 0;

    auto new_2d_matmul_w = [&](ggml_type tp, int64_t ne0, int64_t ne1) -> ggml_tensor * {
        if (repack_buft && lm->repack_ctx && can_cpu_repack(tp, ne1)) {
            ++n_repacked;
            return ggml_new_tensor_2d(lm->repack_ctx, tp, ne0, ne1);
        }
        return ggml_new_tensor_2d(lm->weight_ctx, tp, ne0, ne1);
    };

    // The weights are read twice: here for their shapes and to report what is missing, then, once the buffers are
    // allocated, one group at a time into them. Holding all of them as FP32 in between would double the peak memory.
    std::vector<std::function<void()>> uploads;
    std::string upload_err;
    const MgTensorView * v_nw = get_req("norm.weight");
    if (!v_nw) { delete lm; return nullptr; }

    PageVec<float> emb_f32;
    std::string emb_err;
    if (!load_charlm_emb_f32(tmap, D, emb_f32, lm->emb_rows, lm->emb_dim, emb_err)) {
        set_err(err_buf, err_cap, emb_err);
        delete lm; return nullptr;
    }
    emb_f32 = PageVec<float>(); // `= {}` would keep the memory
    lm->kv_heads = (cfg->kv_heads > 0 ? cfg->kv_heads : cfg->heads);
    if (cfg->heads % lm->kv_heads != 0) {
        set_err(err_buf, err_cap, "charlm heads not divisible by kv_heads");
        delete lm; return nullptr;
    }
    lm->use_rmsnorm = (tmap.find("norm.bias") == tmap.end());
    lm->is_swiglu = (tmap.find("blocks.0.fc_gate.weight") != tmap.end() ||
                     tmap.find("ffns.0.fc_gate.weight") != tmap.end());
    const int32_t E = lm->emb_dim;
    // emb_f16 is consumed by ggml_get_rows -> must stay in standard buffer (never CPU_REPACK).
    lm->emb_f16 = ggml_new_tensor_2d(lm->weight_ctx, GGML_TYPE_F16, E, lm->emb_rows);
    lm->norm_w = ggml_new_tensor_1d(lm->weight_ctx, GGML_TYPE_F32, D);
    if (!lm->use_rmsnorm) {
        const MgTensorView * v_nb = get_req("norm.bias");
        if (!v_nb) { delete lm; return nullptr; }
        lm->norm_b = ggml_new_tensor_1d(lm->weight_ctx, GGML_TYPE_F32, D);
        uploads.emplace_back([=] { upload_tensor_f32(lm->norm_b, view_to_f32(*v_nb).data()); });
    }
    if (E != D) {
        PageVec<float> ep_in;
        std::string ep_err;
        if (!load_matrix_f32(tmap, "emb_proj", (int64_t)D, (int64_t)E, ep_in, ep_err)) {
            set_err(err_buf, err_cap, ep_err);
            delete lm; return nullptr;
        }
        PageVec<float> ep_out((size_t)E * D);
        for (int32_t d = 0; d < D; ++d) {
            for (int32_t e = 0; e < E; ++e) {
                ep_out[(size_t)e * D + d] = ep_in[(size_t)d * E + e];
            }
        }
        lm->emb_proj_in = ggml_new_tensor_2d(lm->weight_ctx, GGML_TYPE_F16, E, D);
        uploads.emplace_back([lm, w = std::move(ep_in)] { upload_tensor_f32(lm->emb_proj_in, w.data()); });
        lm->emb_proj_out = ggml_new_tensor_2d(lm->weight_ctx, GGML_TYPE_F16, D, E);
        uploads.emplace_back([lm, w = std::move(ep_out)] { upload_tensor_f32(lm->emb_proj_out, w.data()); });
    }
    lm->emb_head = new_2d_matmul_w(q_head, E, lm->emb_rows);
    uploads.emplace_back([&, lm] {
        PageVec<float> emb;
        if (!load_charlm_emb_f32(tmap, D, emb, lm->emb_rows, lm->emb_dim, upload_err)) return;
        upload_tensor_f32(lm->emb_f16, emb.data());
        upload_tensor_f32(lm->emb_head, emb.data());
    });
    uploads.emplace_back([=] { upload_tensor_f32(lm->norm_w, view_to_f32(*v_nw).data()); });

    const int32_t F_default = cfg->ffn;
    const int32_t hd = D / cfg->heads;
    const int32_t qkv_out = (cfg->heads + 2 * lm->kv_heads) * hd;
    lm->blocks.resize(cfg->layers);
    struct LayerWeights {
        std::vector<float> ln1w, ln1b, ln2w, ln2b;
        PageVec<float> qkv, proj, fc_gate, fc1, fc2;
        int32_t F = 0;
    };
    const auto load_layer = [&](int i, LayerWeights & w, std::string & err) {
        w.F = F_default;
        return load_charlm_layer_f32(tmap, i, D, qkv_out, F_default,
                                     cfg->layer_map_len > 0 ? cfg->layer_map : nullptr, cfg->layer_map_len,
                                     cfg->attn_map_len > 0 ? cfg->attn_map : nullptr, cfg->attn_map_len,
                                     cfg->ffn_map_len > 0 ? cfg->ffn_map : nullptr, cfg->ffn_map_len,
                                     lm->use_rmsnorm, lm->is_swiglu, w.F,
                                     w.ln1w, w.ln1b, w.ln2w, w.ln2b,
                                     w.qkv, w.proj, w.fc_gate, w.fc1, w.fc2, err);
    };
    for (int i = 0; i < cfg->layers; ++i) {
        auto & blk = lm->blocks[i];
        int32_t F;
        {
            LayerWeights w;
            std::string w_err;
            if (!load_layer(i, w, w_err)) {
                set_err(err_buf, err_cap, w_err);
                delete lm; return nullptr;
            }
            F = w.F;
        }
        const ggml_type q_ffn_layer = pick_lm_quant(cfg->quant_mode, F);
        blk.ln1_w = ggml_new_tensor_1d(lm->weight_ctx, GGML_TYPE_F32, D);
        blk.ln2_w = ggml_new_tensor_1d(lm->weight_ctx, GGML_TYPE_F32, D);
        if (!lm->use_rmsnorm) {
            blk.ln1_b = ggml_new_tensor_1d(lm->weight_ctx, GGML_TYPE_F32, D);
            blk.ln2_b = ggml_new_tensor_1d(lm->weight_ctx, GGML_TYPE_F32, D);
        }
        blk.qkv_w = new_2d_matmul_w(q_d, D, (int64_t)qkv_out);
        blk.proj_w = new_2d_matmul_w(q_d, D, D);
        // Preserve full 64-row MM tiles and the same few-row MMA split-K
        // schedule (both F and 2F are >64 and <2048, so nt=1 and nsg is unchanged).
        if (lm->runner.is_metal && lm->is_swiglu && q_d == GGML_TYPE_F16 &&
            D == 512 && F > 64 && F < 1024 && F % 64 == 0) {
            blk.fc_gate_up_w = new_2d_matmul_w(q_d, D, 2 * F);
        } else {
            if (lm->is_swiglu) blk.fc_gate_w = new_2d_matmul_w(q_d, D, F);
            blk.fc1_w = new_2d_matmul_w(q_d, D, F);
        }
        blk.fc2_w = new_2d_matmul_w(q_ffn_layer, F, D);
        uploads.emplace_back([&, i] {
            LayerWeights w;
            if (!load_layer(i, w, upload_err)) return;
            const auto & b = lm->blocks[i];
            upload_tensor_f32(b.ln1_w, w.ln1w.data());
            upload_tensor_f32(b.ln2_w, w.ln2w.data());
            if (b.ln1_b) upload_tensor_f32(b.ln1_b, w.ln1b.data());
            if (b.ln2_b) upload_tensor_f32(b.ln2_b, w.ln2b.data());
            if (b.fc_gate_up_w) {
                w.fc_gate.insert(w.fc_gate.end(), w.fc1.begin(), w.fc1.end());
                upload_tensor_f32(b.fc_gate_up_w, w.fc_gate.data());
            } else {
                if (b.fc_gate_w) upload_tensor_f32(b.fc_gate_w, w.fc_gate.data());
                upload_tensor_f32(b.fc1_w, w.fc1.data());
            }
            upload_tensor_f32(b.qkv_w, w.qkv.data());
            upload_tensor_f32(b.proj_w, w.proj.data());
            upload_tensor_f32(b.fc2_w, w.fc2.data());
        });
    }

    lm->weight_buf = ggml_backend_alloc_ctx_tensors(lm->weight_ctx, lm->runner.backend);
    if (!lm->weight_buf) {
        set_err(err_buf, err_cap, "failed to allocate ggml charlm weight buffer");
        delete lm; return nullptr;
    }
    if (n_repacked > 0 && repack_buft && lm->repack_ctx) {
        lm->repack_buf = ggml_backend_alloc_ctx_tensors_from_buft(lm->repack_ctx, repack_buft);
        if (!lm->repack_buf) {
            set_err(err_buf, err_cap, "failed to allocate ggml charlm repack buffer");
            delete lm; return nullptr;
        }
        lm->runner.name += "+repack";
    } else if (lm->repack_ctx) {
        ggml_free(lm->repack_ctx);
        lm->repack_ctx = nullptr;
    }
    for (auto & upload : uploads) {
        upload();
        if (!upload_err.empty()) {
            set_err(err_buf, err_cap, upload_err);
            delete lm; return nullptr;
        }
    }
    return lm;
}

void mg_charlm_destroy(MgCharLM * lm) { delete lm; }

const char * mg_charlm_backend_name(const MgCharLM * lm) {
    return lm ? lm->runner.name.c_str() : "none";
}

void mg_charlm_clear_cache(MgCharLM * lm) {
    if (!lm) return;
    if (lm->direct_sme2) {
        lm->direct_sme2->clear_cache();
        return;
    }
    lm->cached_prefix_ids.clear();
    lm->prefix_k.clear();
    lm->prefix_v.clear();
    lm->prefix_last.clear();
    lm->cached_dag_len = 0;
    lm->dag_k.clear();
    lm->dag_v.clear();
    lm->dag_norm.clear();
}

int32_t mg_charlm_prefill_prefix(MgCharLM * lm, const int32_t * prefix_ids, size_t prefix_len) {
    if (!lm || !prefix_ids || prefix_len == 0) return -1;
    if (lm->direct_sme2) {
        return lm->direct_sme2->prefill_prefix(prefix_ids, prefix_len);
    }
    if (lm->cached_prefix_ids.size() == prefix_len &&
        std::memcmp(lm->cached_prefix_ids.data(), prefix_ids, prefix_len * sizeof(int32_t)) == 0) {
        return 0;
    }
    const int32_t P = (int32_t)prefix_len;
    const int32_t D = lm->cfg.d_model;
    const int32_t H = lm->cfg.heads;
    const int32_t hd = D / H;
    const int32_t L = lm->cfg.layers;

    std::vector<int32_t> pos(P);
    for (int32_t i = 0; i < P; ++i) pos[i] = i;
    std::vector<float> mask((size_t)P * P, 0.0f);
    for (int32_t r = 0; r < P; ++r) {
        for (int32_t c = r + 1; c < P; ++c) mask[(size_t)r * P + c] = -INFINITY;
    }

    ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, P, P);
    ggml_tensor * x = embed_tokens(ctx, lm, t_ids); // [D, P]
    std::vector<ggml_tensor *> ks(L), vs(L);
    for (int32_t i = 0; i < L; ++i) {
        x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                         lm->pin_attn_cpu ? &lm->runner : nullptr,
                         t_pos, t_mask, nullptr, nullptr, nullptr, nullptr, &ks[i], &vs[i]);
    }
    ggml_tensor * last_x = ggml_cont(ctx, ggml_view_2d(ctx, x, D, 1, x->nb[1], (size_t)(P - 1) * x->nb[1]));
    ggml_tensor * last_n = layer_norm(ctx, last_x, lm->norm_w, lm->norm_b);

    ggml_set_output(last_n);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 72 + 64, false);
    ggml_build_forward_expand(gf, last_n);
    for (int32_t i = 0; i < L; ++i) {
        ggml_set_output(ks[i]);
        ggml_set_output(vs[i]);
        ggml_build_forward_expand(gf, ks[i]);
        ggml_build_forward_expand(gf, vs[i]);
    }
    lm->alloc_graph(gf, Plan::Prefill);
    ggml_backend_tensor_set(t_ids, prefix_ids, 0, (size_t)P * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, pos.data(), 0, (size_t)P * sizeof(int32_t));
    ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(float));
    lm->runner.compute_graph(gf);

    lm->cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
    lm->prefix_k.resize(L);
    lm->prefix_v.resize(L);
    const size_t kv_bytes = (size_t)lm->kv_heads * P * hd * lm->kv_elem_bytes;
    for (int32_t i = 0; i < L; ++i) {
        lm->prefix_k[i].resize(kv_bytes);
        lm->prefix_v[i].resize(kv_bytes);
        ggml_backend_tensor_get(ks[i], lm->prefix_k[i].data(), 0, kv_bytes);
        ggml_backend_tensor_get(vs[i], lm->prefix_v[i].data(), 0, kv_bytes);
    }
    lm->prefix_last.resize(D);
    ggml_backend_tensor_get(last_n, lm->prefix_last.data(), 0, (size_t)D * sizeof(float));
    lm->cached_dag_len = 0;
    ggml_free(ctx);
    return 0;
}

int32_t mg_charlm_eval_dag_forward(
    MgCharLM * lm,
    const int32_t * prefix_ids, size_t prefix_len,
    const int32_t * dag_toks, const int32_t * dag_pos, size_t dag_len,
    size_t reuse_tokens,
    const float * mask_f32, size_t mask_rows, size_t mask_cols,
    const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
) {
    if (!lm || dag_len == 0) return -1;
    if (lm->direct_sme2) {
        return lm->direct_sme2->eval_dag_forward(
            prefix_ids, prefix_len, dag_toks, dag_pos, dag_len, reuse_tokens,
            mask_f32, mask_rows, mask_cols, q_rows, q_toks, n_queries, out_logprobs);
    }
    const int32_t P = (int32_t)prefix_len;
    const int32_t M = (int32_t)dag_len;
    const int32_t R = (int32_t)reuse_tokens;
    const int32_t D = lm->cfg.d_model;
    const int32_t H = lm->cfg.heads;
    const int32_t hd = D / H;
    const int32_t L = lm->cfg.layers;

    const bool prefix_cached = (lm->cached_prefix_ids.size() == prefix_len &&
                                std::memcmp(lm->cached_prefix_ids.data(), prefix_ids, prefix_len * sizeof(int32_t)) == 0);
    const DagReuse reuse = dag_reuse(prefix_cached, lm->cached_dag_len, P, M, R, mask_rows);
    if (reuse == DagReuse::OutOfStep) return -1;

    std::vector<int32_t> unique_rows, local_rows;
    if (n_queries > 0) {
        dedup_query_rows(1 + M, q_rows, n_queries, unique_rows, local_rows);
    }
    const int32_t U = (int32_t)unique_rows.size();

    if (reuse == DagReuse::All) {
        if (U > 0) {
            std::vector<float> states((size_t)(1 + M) * D);
            std::memcpy(states.data(), lm->prefix_last.data(), (size_t)D * sizeof(float));
            std::memcpy(states.data() + D, lm->dag_norm.data(), (size_t)M * D * sizeof(float));
            project_and_gather_host(lm, states.data(), 1 + M, q_rows, q_toks, n_queries, out_logprobs);
        }
        return 0;
    }

    if (reuse == DagReuse::Tail) {
        const int32_t tailM = M - R;
        ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tailM);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tailM);
        ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)mask_cols, (int64_t)mask_rows);
        ggml_tensor * x = embed_tokens(ctx, lm, t_ids);
        std::vector<ggml_tensor *> pK(L), pV(L), dK(L), dV(L), newK(L), newV(L);
        for (int32_t i = 0; i < L; ++i) {
            pK[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, P, lm->kv_heads);
            pV[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, P, lm->kv_heads);
            dK[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, R, lm->kv_heads);
            dV[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, R, lm->kv_heads);
            x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                             lm->pin_attn_cpu ? &lm->runner : nullptr,
                             t_pos, t_mask, pK[i], pV[i], dK[i], dV[i], &newK[i], &newV[i]);
        }
        ggml_tensor * tail_norm = layer_norm(ctx, x, lm->norm_w, lm->norm_b); // [D, tailM]

        ggml_tensor * t_prev_states = nullptr;
        ggml_tensor * t_urows = nullptr;
        ggml_tensor * logits = nullptr;
        if (U > 0) {
            t_prev_states = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1 + R);
            ggml_tensor * full_states = ggml_concat(ctx, t_prev_states, tail_norm, 1); // [D, 1 + M]
            t_urows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, U);
            logits = project_vocab(ctx, lm, ggml_get_rows(ctx, full_states, t_urows));
            ggml_set_output(logits);
        }

        ggml_set_output(tail_norm);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 80 + 96, false);
        ggml_build_forward_expand(gf, tail_norm);
        if (logits) ggml_build_forward_expand(gf, logits);
        for (int32_t i = 0; i < L; ++i) {
            ggml_set_output(newK[i]);
            ggml_set_output(newV[i]);
            ggml_build_forward_expand(gf, newK[i]);
            ggml_build_forward_expand(gf, newV[i]);
        }
        lm->alloc_graph(gf, logits ? Plan::Incremental : Plan::Dynamic);
        ggml_backend_tensor_set(t_ids, dag_toks + R, 0, (size_t)tailM * sizeof(int32_t));
        ggml_backend_tensor_set(t_pos, dag_pos + R, 0, (size_t)tailM * sizeof(int32_t));
        ggml_backend_tensor_set(t_mask, mask_f32, 0, mask_rows * mask_cols * sizeof(float));
        if (t_prev_states) {
            const size_t row_bytes = (size_t)D * sizeof(float);
            ggml_backend_tensor_set(t_prev_states, lm->prefix_last.data(), 0, row_bytes);
            ggml_backend_tensor_set(t_prev_states, lm->dag_norm.data(), row_bytes, R * row_bytes);
            ggml_backend_tensor_set(t_urows, unique_rows.data(), 0, (size_t)U * sizeof(int32_t));
        }
        for (int32_t i = 0; i < L; ++i) {
            ggml_backend_tensor_set(pK[i], lm->prefix_k[i].data(), 0, lm->prefix_k[i].size());
            ggml_backend_tensor_set(pV[i], lm->prefix_v[i].data(), 0, lm->prefix_v[i].size());
            const size_t head_bytes = (size_t)R * hd * lm->kv_elem_bytes;
            const size_t src_pitch = (size_t)lm->cached_dag_len * hd * lm->kv_elem_bytes;
            ggml_backend_tensor_set_2d(dK[i], lm->dag_k[i].data(), 0, head_bytes, lm->kv_heads, head_bytes, src_pitch);
            ggml_backend_tensor_set_2d(dV[i], lm->dag_v[i].data(), 0, head_bytes, lm->kv_heads, head_bytes, src_pitch);
        }
        lm->runner.compute_graph(gf);

        if (logits) {
            gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks, n_queries, out_logprobs);
        }
        lm->dag_norm.resize((size_t)M * D);
        ggml_backend_tensor_get(tail_norm, lm->dag_norm.data() + (size_t)R * D, 0, (size_t)tailM * D * sizeof(float));
        const size_t tail_kv_bytes = (size_t)lm->kv_heads * tailM * hd * lm->kv_elem_bytes;
        std::vector<uint8_t> tk, tv;
        if (L > 0 && !lm->readable(newK[0])) {
            tk.resize(tail_kv_bytes);
            tv.resize(tail_kv_bytes);
        }
        for (int32_t i = 0; i < L; ++i) {
            const uint8_t * tk_ptr = nullptr;
            const uint8_t * tv_ptr = nullptr;
            if (tk.empty()) {
                tk_ptr = (const uint8_t *)newK[i]->data;
                tv_ptr = (const uint8_t *)newV[i]->data;
            } else {
                ggml_backend_tensor_get(newK[i], tk.data(), 0, tail_kv_bytes);
                ggml_backend_tensor_get(newV[i], tv.data(), 0, tail_kv_bytes);
                tk_ptr = tk.data();
                tv_ptr = tv.data();
            }
            lm->dag_k[i] = concat_kv_raw(lm->dag_k[i].data(), lm->cached_dag_len, R, tk_ptr, tailM, hd, lm->kv_heads, lm->kv_elem_bytes);
            lm->dag_v[i] = concat_kv_raw(lm->dag_v[i].data(), lm->cached_dag_len, R, tv_ptr, tailM, hd, lm->kv_heads, lm->kv_elem_bytes);
        }
        lm->cached_dag_len = M;
        ggml_free(ctx);
        return 0;
    }

    if (reuse == DagReuse::Prefix) {
        ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)mask_cols, (int64_t)mask_rows);
        ggml_tensor * x = embed_tokens(ctx, lm, t_ids);
        std::vector<ggml_tensor *> pK(L), pV(L), newK(L), newV(L);
        for (int32_t i = 0; i < L; ++i) {
            pK[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, P, lm->kv_heads);
            pV[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, P, lm->kv_heads);
            x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                             lm->pin_attn_cpu ? &lm->runner : nullptr,
                             t_pos, t_mask, pK[i], pV[i], nullptr, nullptr, &newK[i], &newV[i]);
        }
        ggml_tensor * dag_n = layer_norm(ctx, x, lm->norm_w, lm->norm_b); // [D, M]

        ggml_tensor * t_plast = nullptr;
        ggml_tensor * t_urows = nullptr;
        ggml_tensor * logits = nullptr;
        if (U > 0) {
            t_plast = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * full_states = ggml_concat(ctx, t_plast, dag_n, 1); // [D, 1 + M]
            t_urows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, U);
            logits = project_vocab(ctx, lm, ggml_get_rows(ctx, full_states, t_urows));
            ggml_set_output(logits);
        }

        ggml_set_output(dag_n);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 72 + 96, false);
        ggml_build_forward_expand(gf, dag_n);
        if (logits) ggml_build_forward_expand(gf, logits);
        for (int32_t i = 0; i < L; ++i) {
            ggml_set_output(newK[i]);
            ggml_set_output(newV[i]);
            ggml_build_forward_expand(gf, newK[i]);
            ggml_build_forward_expand(gf, newV[i]);
        }
        lm->alloc_graph(gf, logits ? Plan::PrefixHit : Plan::Dynamic);
        ggml_backend_tensor_set(t_ids, dag_toks, 0, (size_t)M * sizeof(int32_t));
        ggml_backend_tensor_set(t_pos, dag_pos, 0, (size_t)M * sizeof(int32_t));
        ggml_backend_tensor_set(t_mask, mask_f32, 0, mask_rows * mask_cols * sizeof(float));
        if (t_plast) {
            ggml_backend_tensor_set(t_plast, lm->prefix_last.data(), 0, (size_t)D * sizeof(float));
            ggml_backend_tensor_set(t_urows, unique_rows.data(), 0, (size_t)U * sizeof(int32_t));
        }
        for (int32_t i = 0; i < L; ++i) {
            ggml_backend_tensor_set(pK[i], lm->prefix_k[i].data(), 0, lm->prefix_k[i].size());
            ggml_backend_tensor_set(pV[i], lm->prefix_v[i].data(), 0, lm->prefix_v[i].size());
        }
        lm->runner.compute_graph(gf);

        if (logits) {
            gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks, n_queries, out_logprobs);
        }
        lm->dag_norm.resize((size_t)M * D);
        ggml_backend_tensor_get(dag_n, lm->dag_norm.data(), 0, lm->dag_norm.size() * sizeof(float));
        lm->dag_k.resize(L);
        lm->dag_v.resize(L);
        const size_t dag_kv_bytes = (size_t)lm->kv_heads * M * hd * lm->kv_elem_bytes;
        for (int32_t i = 0; i < L; ++i) {
            lm->dag_k[i].resize(dag_kv_bytes);
            lm->dag_v[i].resize(dag_kv_bytes);
            ggml_backend_tensor_get(newK[i], lm->dag_k[i].data(), 0, dag_kv_bytes);
            ggml_backend_tensor_get(newV[i], lm->dag_v[i].data(), 0, dag_kv_bytes);
        }
        lm->cached_dag_len = M;
        ggml_free(ctx);
        return 0;
    }

    // Fused Single-Pass Uncached Prefix + DAG (`[P + M]`) + fused vocab head in ONE graph!
    const int32_t T = P + M;
    std::vector<int32_t> toks(T);
    std::vector<int32_t> pos(T);
    std::memcpy(toks.data(), prefix_ids, (size_t)P * sizeof(int32_t));
    std::memcpy(toks.data() + P, dag_toks, (size_t)M * sizeof(int32_t));
    for (int32_t p = 0; p < P; ++p) pos[p] = p;
    std::memcpy(pos.data() + P, dag_pos, (size_t)M * sizeof(int32_t));

    ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)mask_cols, (int64_t)mask_rows);
    ggml_tensor * x = embed_tokens(ctx, lm, t_ids);
    std::vector<ggml_tensor *> ks(L), vs(L);
    for (int32_t i = 0; i < L; ++i) {
        x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                         lm->pin_attn_cpu ? &lm->runner : nullptr,
                         t_pos, t_mask, nullptr, nullptr, nullptr, nullptr, &ks[i], &vs[i]);
    }
    ggml_tensor * tail_x = ggml_cont(ctx, ggml_view_2d(ctx, x, D, 1 + M, x->nb[1], (size_t)(P - 1) * x->nb[1]));
    ggml_tensor * tail_norm = layer_norm(ctx, tail_x, lm->norm_w, lm->norm_b); // [D, 1 + M]

    ggml_tensor * t_urows = nullptr;
    ggml_tensor * logits = nullptr;
    if (U > 0) {
        t_urows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, U);
        logits = project_vocab(ctx, lm, ggml_get_rows(ctx, tail_norm, t_urows));
        ggml_set_output(logits);
    }

    ggml_set_output(tail_norm);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 72 + 96, false);
    ggml_build_forward_expand(gf, tail_norm);
    if (logits) ggml_build_forward_expand(gf, logits);
    for (int32_t i = 0; i < L; ++i) {
        ggml_set_output(ks[i]);
        ggml_set_output(vs[i]);
        ggml_build_forward_expand(gf, ks[i]);
        ggml_build_forward_expand(gf, vs[i]);
    }
    lm->alloc_graph(gf, logits ? Plan::Full : Plan::Dynamic);
    ggml_backend_tensor_set(t_ids, toks.data(), 0, (size_t)T * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, pos.data(), 0, (size_t)T * sizeof(int32_t));
    ggml_backend_tensor_set(t_mask, mask_f32, 0, mask_rows * mask_cols * sizeof(float));
    if (t_urows) {
        ggml_backend_tensor_set(t_urows, unique_rows.data(), 0, (size_t)U * sizeof(int32_t));
    }
    lm->runner.compute_graph(gf);

    if (logits) {
        gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks, n_queries, out_logprobs);
    }

    lm->cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
    lm->prefix_last.resize(D);
    lm->dag_norm.resize((size_t)M * D);
    if (lm->readable(tail_norm)) {
        const float * st_ptr = (const float *)tail_norm->data;
        std::memcpy(lm->prefix_last.data(), st_ptr, (size_t)D * sizeof(float));
        std::memcpy(lm->dag_norm.data(), st_ptr + D, (size_t)M * D * sizeof(float));
    } else {
        std::vector<float> states((size_t)(1 + M) * D);
        ggml_backend_tensor_get(tail_norm, states.data(), 0, states.size() * sizeof(float));
        std::memcpy(lm->prefix_last.data(), states.data(), (size_t)D * sizeof(float));
        std::memcpy(lm->dag_norm.data(), states.data() + D, (size_t)M * D * sizeof(float));
    }
    lm->prefix_k.resize(L);
    lm->prefix_v.resize(L);
    lm->dag_k.resize(L);
    lm->dag_v.resize(L);
    const size_t full_kv_bytes = (size_t)lm->kv_heads * T * hd * lm->kv_elem_bytes;
    std::vector<uint8_t> tmp_k, tmp_v;
    if (L > 0 && !lm->readable(ks[0])) {
        tmp_k.resize(full_kv_bytes);
        tmp_v.resize(full_kv_bytes);
    }
    for (int32_t i = 0; i < L; ++i) {
        const uint8_t * kp = nullptr;
        const uint8_t * vp = nullptr;
        if (tmp_k.empty()) {
            kp = (const uint8_t *)ks[i]->data;
            vp = (const uint8_t *)vs[i]->data;
        } else {
            ggml_backend_tensor_get(ks[i], tmp_k.data(), 0, full_kv_bytes);
            ggml_backend_tensor_get(vs[i], tmp_v.data(), 0, full_kv_bytes);
            kp = tmp_k.data();
            vp = tmp_v.data();
        }
        slice_kv_raw(lm->prefix_k[i], kp, hd, T, lm->kv_heads, 0, P, lm->kv_elem_bytes);
        slice_kv_raw(lm->prefix_v[i], vp, hd, T, lm->kv_heads, 0, P, lm->kv_elem_bytes);
        slice_kv_raw(lm->dag_k[i], kp, hd, T, lm->kv_heads, P, M, lm->kv_elem_bytes);
        slice_kv_raw(lm->dag_v[i], vp, hd, T, lm->kv_heads, P, M, lm->kv_elem_bytes);
    }
    lm->cached_dag_len = M;
    ggml_free(ctx);
    return 0;
}

int32_t mg_charlm_eval_dag_reverse(
    MgCharLM * lm,
    const int32_t * toks, const int32_t * pos, size_t seq_len,
    const float * mask_f32,
    const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
    float * out_logprobs
) {
    if (!lm || seq_len == 0) return -1;
    if (n_queries == 0) return 0;
    if (lm->direct_sme2) {
        return lm->direct_sme2->eval_dag_reverse(
            toks, pos, seq_len, mask_f32, q_rows, q_toks, n_queries, out_logprobs);
    }
    const int32_t T = (int32_t)seq_len;
    const int32_t H = lm->cfg.heads;
    const int32_t L = lm->cfg.layers;

    std::vector<int32_t> unique_rows, local_rows;
    dedup_query_rows(T, q_rows, n_queries, unique_rows, local_rows);
    const int32_t U = (int32_t)unique_rows.size();

    ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T);
    ggml_tensor * t_urows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, U);
    ggml_tensor * x = embed_tokens(ctx, lm, t_ids);
    for (int32_t i = 0; i < L; ++i) {
        x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                         lm->pin_attn_cpu ? &lm->runner : nullptr,
                         t_pos, t_mask, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    ggml_tensor * normed = layer_norm(ctx, x, lm->norm_w, lm->norm_b);
    ggml_tensor * logits = project_vocab(ctx, lm, ggml_get_rows(ctx, normed, t_urows));

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 64 + 80, false);
    ggml_build_forward_expand(gf, logits);
    lm->alloc_graph(gf, Plan::Reverse);
    ggml_backend_tensor_set(t_ids, toks, 0, (size_t)T * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, pos, 0, (size_t)T * sizeof(int32_t));
    ggml_backend_tensor_set(t_mask, mask_f32, 0, (size_t)T * T * sizeof(float));
    ggml_backend_tensor_set(t_urows, unique_rows.data(), 0, (size_t)U * sizeof(int32_t));
    lm->runner.compute_graph(gf);

    gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks, n_queries, out_logprobs);
    ggml_free(ctx);
    return 0;
}

int32_t mg_charlm_exact_forward(
    MgCharLM * lm,
    const int32_t * prefix_ids, size_t prefix_len,
    const int32_t * cand_targets, const float * cand_keep,
    size_t n_cands, size_t max_c,
    float * out_sums
) {
    if (!lm || n_cands == 0 || max_c == 0) return -1;
    if (lm->direct_sme2) {
        return lm->direct_sme2->exact_forward(
            prefix_ids, prefix_len, cand_targets, cand_keep, n_cands, max_c, out_sums);
    }
    if (mg_charlm_prefill_prefix(lm, prefix_ids, prefix_len) != 0) return -1;

    const int32_t P = (int32_t)prefix_len;
    const int32_t N = (int32_t)n_cands;
    const int32_t C = (int32_t)max_c;
    const int32_t D = lm->cfg.d_model;
    const int32_t H = lm->cfg.heads;
    const int32_t hd = D / H;
    const int32_t L = lm->cfg.layers;

    // Lossless Prefix-Trie across all N candidates: shared prefixes run once in a single 2D pass (B=1),
    // eliminating prefix-KV repeat copies and multi-batch weight reloads while preserving exact log-probs!
    std::vector<int32_t> trie_toks, trie_pos, trie_parent;
    trie_toks.reserve((size_t)N * C);
    trie_pos.reserve((size_t)N * C);
    trie_parent.reserve((size_t)N * C);
    std::unordered_map<uint64_t, int32_t> trie_map;
    trie_map.reserve((size_t)N * C * 2);

    std::vector<int32_t> q_rows, q_toks, q_cand;
    q_rows.reserve((size_t)N * C);
    q_toks.reserve((size_t)N * C);
    q_cand.reserve((size_t)N * C);

    for (int32_t r = 0; r < N; ++r) {
        out_sums[r] = 0.0f;
        int32_t len_r = 0;
        for (int32_t t = 0; t < C; ++t) {
            if (cand_keep[(size_t)r * C + t] > 0.5f) len_r = t + 1;
        }
        if (len_r == 0) continue;
        // t = 0 is predicted from row 0 (prefix_last)
        q_rows.push_back(0);
        q_toks.push_back(cand_targets[(size_t)r * C + 0]);
        q_cand.push_back(r);

        int32_t parent = -1;
        for (int32_t t = 0; t + 1 < len_r; ++t) {
            int32_t tok = cand_targets[(size_t)r * C + t];
            uint64_t key = ((uint64_t)(uint32_t)(parent + 1) << 32) | (uint32_t)tok;
            auto it = trie_map.find(key);
            int32_t nid;
            if (it != trie_map.end()) {
                nid = it->second;
            } else {
                nid = (int32_t)trie_toks.size();
                trie_map.emplace(key, nid);
                trie_toks.push_back(tok);
                trie_pos.push_back(std::min(P + t, 1023));
                trie_parent.push_back(parent);
            }
            if (cand_keep[(size_t)r * C + (t + 1)] > 0.5f) {
                q_rows.push_back(1 + nid);
                q_toks.push_back(cand_targets[(size_t)r * C + (t + 1)]);
                q_cand.push_back(r);
            }
            parent = nid;
        }
    }
    if (q_rows.empty()) return 0;

    const int32_t M = (int32_t)trie_toks.size();
    if (M == 0) {
        std::vector<float> lp(q_rows.size());
        project_and_gather_host(lm, lm->prefix_last.data(), 1, q_rows.data(), q_toks.data(), q_rows.size(), lp.data());
        for (size_t i = 0; i < q_cand.size(); ++i) out_sums[q_cand[i]] += lp[i];
        return 0;
    }

    std::vector<int32_t> unique_rows, local_rows;
    dedup_query_rows(1 + M, q_rows.data(), q_rows.size(), unique_rows, local_rows);
    const int32_t U = (int32_t)unique_rows.size();

    const int32_t cols = P + M;
    std::vector<float> mask((size_t)M * cols, -INFINITY);
    for (int32_t m = 0; m < M; ++m) {
        float * row = mask.data() + (size_t)m * cols;
        for (int32_t p = 0; p < P; ++p) row[p] = 0.0f;
        int32_t cur = m;
        while (cur >= 0) {
            row[P + cur] = 0.0f;
            cur = trie_parent[cur];
        }
    }

    ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, M);
    ggml_tensor * t_plast = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
    ggml_tensor * t_urows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, U);
    ggml_tensor * x = embed_tokens(ctx, lm, t_ids); // [D, M] (single 2D pass, B=1!)
    std::vector<ggml_tensor *> pK(L), pV(L);
    for (int32_t i = 0; i < L; ++i) {
        pK[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, P, lm->kv_heads);
        pV[i] = ggml_new_tensor_3d(ctx, lm->kv_type, hd, P, lm->kv_heads);
        x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                         lm->pin_attn_cpu ? &lm->runner : nullptr,
                         t_pos, t_mask, pK[i], pV[i], nullptr, nullptr, nullptr, nullptr);
    }
    ggml_tensor * normed = layer_norm(ctx, x, lm->norm_w, lm->norm_b); // [D, M]
    ggml_tensor * all_st = ggml_concat(ctx, t_plast, normed, 1);        // [D, 1 + M]
    ggml_tensor * logits = project_vocab(ctx, lm, ggml_get_rows(ctx, all_st, t_urows));

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 72 + 96, false);
    ggml_build_forward_expand(gf, logits);
    lm->alloc_graph(gf, Plan::ExactForward);
    ggml_backend_tensor_set(t_ids, trie_toks.data(), 0, trie_toks.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, trie_pos.data(), 0, trie_pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(float));
    ggml_backend_tensor_set(t_plast, lm->prefix_last.data(), 0, (size_t)D * sizeof(float));
    ggml_backend_tensor_set(t_urows, unique_rows.data(), 0, (size_t)U * sizeof(int32_t));
    for (int32_t i = 0; i < L; ++i) {
        ggml_backend_tensor_set(pK[i], lm->prefix_k[i].data(), 0, lm->prefix_k[i].size());
        ggml_backend_tensor_set(pV[i], lm->prefix_v[i].data(), 0, lm->prefix_v[i].size());
    }
    lm->runner.compute_graph(gf);

    std::vector<float> lp(q_rows.size());
    gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks.data(), q_rows.size(), lp.data());
    ggml_free(ctx);

    for (size_t i = 0; i < q_cand.size(); ++i) {
        out_sums[q_cand[i]] += lp[i];
    }
    return 0;
}

int32_t mg_charlm_exact_reverse(
    MgCharLM * lm,
    const int32_t * inputs, const int32_t * targets,
    const float * out_mask, const float * ctx_mask,
    size_t n_cands, size_t seq_len,
    float * out_rev, float * out_ctx
) {
    if (!lm || n_cands == 0 || seq_len == 0) return -1;
    if (lm->direct_sme2) {
        return lm->direct_sme2->exact_reverse(
            inputs, targets, out_mask, ctx_mask, n_cands, seq_len, out_rev, out_ctx);
    }
    const int32_t N = (int32_t)n_cands;
    const int32_t T = (int32_t)seq_len;
    const int32_t H = lm->cfg.heads;
    const int32_t L = lm->cfg.layers;

    // Lossless Prefix-Trie across all N reversed sequences: merges rev_bos + common sentence suffixes
    // and runs all candidates in ONE flat 2D pass (B=1), avoiding N-way weight reloads!
    std::vector<int32_t> trie_toks, trie_pos, trie_parent;
    trie_toks.reserve((size_t)N * T);
    trie_pos.reserve((size_t)N * T);
    trie_parent.reserve((size_t)N * T);
    std::unordered_map<uint64_t, int32_t> trie_map;
    trie_map.reserve((size_t)N * T * 2);

    std::vector<int32_t> q_rows, q_toks, q_cand, q_is_ctx;
    q_rows.reserve((size_t)N * T);
    q_toks.reserve((size_t)N * T);
    q_cand.reserve((size_t)N * T);
    q_is_ctx.reserve((size_t)N * T);

    for (int32_t r = 0; r < N; ++r) {
        out_rev[r] = 0.0f;
        out_ctx[r] = 0.0f;
        int32_t len_r = 0;
        for (int32_t t = 0; t < T; ++t) {
            if (out_mask[(size_t)r * T + t] > 0.5f || ctx_mask[(size_t)r * T + t] > 0.5f) {
                len_r = t + 1;
            }
        }
        int32_t parent = -1;
        for (int32_t t = 0; t < len_r; ++t) {
            int32_t tok = inputs[(size_t)r * T + t];
            uint64_t key = ((uint64_t)(uint32_t)(parent + 1) << 32) | (uint32_t)tok;
            auto it = trie_map.find(key);
            int32_t nid;
            if (it != trie_map.end()) {
                nid = it->second;
            } else {
                nid = (int32_t)trie_toks.size();
                trie_map.emplace(key, nid);
                trie_toks.push_back(tok);
                trie_pos.push_back(std::min(t, 1023));
                trie_parent.push_back(parent);
            }
            bool is_o = out_mask[(size_t)r * T + t] > 0.5f;
            bool is_c = ctx_mask[(size_t)r * T + t] > 0.5f;
            if (is_o || is_c) {
                q_rows.push_back(nid);
                q_toks.push_back(targets[(size_t)r * T + t]);
                q_cand.push_back(r);
                q_is_ctx.push_back(is_c ? 1 : 0);
            }
            parent = nid;
        }
    }
    if (q_rows.empty()) return 0;

    const int32_t M = (int32_t)trie_toks.size();
    std::vector<int32_t> unique_rows, local_rows;
    dedup_query_rows(M, q_rows.data(), q_rows.size(), unique_rows, local_rows);
    const int32_t U = (int32_t)unique_rows.size();

    std::vector<float> mask((size_t)M * M, -INFINITY);
    for (int32_t m = 0; m < M; ++m) {
        float * row = mask.data() + (size_t)m * M;
        int32_t cur = m;
        while (cur >= 0) {
            row[cur] = 0.0f;
            cur = trie_parent[cur];
        }
    }

    ggml_init_params gp{ggml_tensor_overhead() * ((size_t)L * 96 + 128) + ggml_graph_overhead_custom((size_t)L * 96 + 128, false), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, M);
    ggml_tensor * t_urows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, U);
    ggml_tensor * x = embed_tokens(ctx, lm, t_ids); // [D, M] (single 2D pass, B=1!)
    for (int32_t i = 0; i < L; ++i) {
        x = run_lm_block(ctx, x, lm->blocks[i], H, lm->kv_heads, lm->runner, lm->kv_type,
                         lm->pin_attn_cpu ? &lm->runner : nullptr,
                         t_pos, t_mask, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    ggml_tensor * normed = layer_norm(ctx, x, lm->norm_w, lm->norm_b);
    ggml_tensor * logits = project_vocab(ctx, lm, ggml_get_rows(ctx, normed, t_urows));

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)L * 64 + 80, false);
    ggml_build_forward_expand(gf, logits);
    lm->alloc_graph(gf, Plan::Reverse);
    ggml_backend_tensor_set(t_ids, trie_toks.data(), 0, trie_toks.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, trie_pos.data(), 0, trie_pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(float));
    ggml_backend_tensor_set(t_urows, unique_rows.data(), 0, (size_t)U * sizeof(int32_t));
    lm->runner.compute_graph(gf);

    std::vector<float> lp(q_rows.size());
    gather_logprobs_from_tensor(lm, logits, U, local_rows, q_toks.data(), q_rows.size(), lp.data());
    ggml_free(ctx);

    for (size_t i = 0; i < q_cand.size(); ++i) {
        if (q_is_ctx[i]) out_ctx[q_cand[i]] += lp[i];
        else out_rev[q_cand[i]] += lp[i];
    }
    return 0;
}

} // extern "C"
