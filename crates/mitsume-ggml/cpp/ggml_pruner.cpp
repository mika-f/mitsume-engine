#include "ggml_common.hpp"

#include <functional>

using namespace mitsume_ggml;

namespace {

struct PrunerLNW {
    ggml_tensor * w = nullptr;
    ggml_tensor * b = nullptr;
};

struct PrunerLinW {
    ggml_tensor * w = nullptr;
    ggml_tensor * b = nullptr;
};

struct PrunerAttnW {
    ggml_tensor * in_w = nullptr;
    ggml_tensor * in_b = nullptr;
    ggml_tensor * out_w = nullptr;
    ggml_tensor * out_b = nullptr;
};

struct PrunerCrossAttnW {
    ggml_tensor * q_w = nullptr;
    ggml_tensor * q_b = nullptr;
    ggml_tensor * kv_w = nullptr;
    ggml_tensor * kv_b = nullptr;
    ggml_tensor * out_w = nullptr;
    ggml_tensor * out_b = nullptr;
};

struct PrunerEncLayerW {
    PrunerLNW norm1, norm2;
    PrunerAttnW attn;
    PrunerLinW fc1, fc2;
};

struct PrunerStackLayerW {
    PrunerLNW norm1, norm2, norm3;
    PrunerAttnW self_attn;
    PrunerCrossAttnW cross_attn;
    PrunerLinW fc1, fc2;
    std::vector<float> rel_emb;     // [heads, 6] row-major
    std::vector<float> marg_scale;  // [heads]
};

struct PrunerScoresW {
    PrunerLNW unary_norm, out_norm;
    PrunerLinW unary_fc1, unary_fc2;
    ggml_tensor * factor_w = nullptr; // [D, 2*rank]
    ggml_tensor * factor_b = nullptr; // [2*rank]
};

} // namespace

struct MgPruner {
    MgPrunerConfig cfg{};
    BackendRunner runner;
    bool direct_cpu = false;
    ggml_context * weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;

    // CPU-resident lookup tables (tiny random gathers -> <0.1ms on CPU, zero GPU VRAM for 65M word_emb!)
    int32_t char_vocab = 0;
    std::vector<float> char_emb;      // [V, D]
    std::vector<float> seg_emb;       // [S, D]
    std::vector<float> pos_emb;       // [max_tokens, D]
    std::vector<float> surf_len_emb;  // [L, D]
    std::vector<float> feat_tables[5];// kind, rank, mcost, scost, len
    int32_t feat_rows[5]{};
    std::vector<std::vector<float>> style_tables;   // [axes][5 * D], pre-scaled
    std::vector<std::vector<float>> history_tables; // [7][rows * D], pre-scaled
    std::vector<int32_t> history_rows;

    // Hashed word embedding (kept mmap'd/host INT8 or F32)
    bool has_word_emb = false;
    bool word_int8 = false;
    int32_t word_dim = 0;
    int32_t word_buckets = 0;
    std::vector<int8_t> word_emb_i8;
    std::vector<float> word_emb_scale;
    std::vector<float> word_emb_f32;

    // Host copies for inline CPU edge_norm & sparse cond_proj (avoids computing cond_proj on ~90% zero-coverage edges!)
    std::vector<float> edge_norm_w_host;
    std::vector<float> edge_norm_b_host;
    std::vector<float> cond_proj_w_host; // [D, D] row-major
    std::vector<float> cond_proj_b_host; // [D]

    // Backend tensors
    PrunerLinW surf_proj;
    ggml_tensor * word_proj_w = nullptr; // [word_dim, D]
    PrunerLinW span_proj, inter_span_proj, cond_proj;
    std::vector<float> span_proj_b_host, inter_span_proj_b_host;
    PrunerLNW enc_norm, edge_norm, inter_norm, inter_edge_norm, stack_mem_norm;
    std::vector<PrunerEncLayerW> enc_layers;
    std::vector<PrunerStackLayerW> stack_layers;
    PrunerScoresW final_scores, inter_scores;

    // Cached lower state for self-conditioned two-pass execution
    size_t last_tokens = 0;
    size_t last_reading = 0;
    size_t last_edges = 0;
    std::vector<uint32_t> last_reading_pos;
    std::vector<int32_t> last_edge_starts;
    std::vector<int32_t> last_edge_ends;
    PageVec<float> lower_x;          // [T, D]
    PageVec<float> lower_edge_feat;  // [E, D]
    // Reusable scratch buffers for zero-allocation direct CPU execution
    PageVec<float> scratch_q;
    PageVec<float> scratch_norm;
    PageVec<float> scratch_hid;
    PageVec<float> scratch_both;
    // An engine runs one conversion at a time. Attention and FFN finish before the
    // next layer, so their temporaries can share capacity across both passes.
    PageVec<float> scratch_qkv, scratch_kv, scratch_ctx, scratch_scores;
    PageVec<float> scratch_surf, scratch_bag, scratch_word, scratch_proj;
    PageVec<float> scratch_reading, scratch_mem, scratch_x, scratch_bias;
    PageVec<float> scratch_psum, scratch_stack, scratch_stack_mem, scratch_stack_norm;
    std::unordered_map<const ggml_tensor *, mitsume_cpu::PackedF32Mat> packed_w;

    ~MgPruner() {
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
    }
};

namespace {

ggml_tensor * run_mha_self(ggml_context * ctx, ggml_tensor * h, const PrunerAttnW & w,
                           int32_t heads, ggml_tensor * bias_mask, bool gpu_f32, bool metal) {
    const int64_t D = h->ne[0];
    const int64_t T = h->ne[1];
    const int64_t hd = D / heads;
    ggml_tensor * qkv = linear(ctx, h, w.in_w, w.in_b, gpu_f32); // [3*D, T]
    const size_t nb1 = qkv->nb[1];
    ggml_tensor * q = ggml_view_3d(ctx, qkv, hd, heads, T, hd * sizeof(float), nb1, 0);
    ggml_tensor * k = ggml_view_3d(ctx, qkv, hd, heads, T, hd * sizeof(float), nb1, (size_t)D * sizeof(float));
    ggml_tensor * v = ggml_view_3d(ctx, qkv, hd, heads, T, hd * sizeof(float), nb1, (size_t)(2 * D) * sizeof(float));
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    if (!metal || hd % 4 != 0) {
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
    }
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [T, hd, H]
    ggml_tensor * kq = ggml_mul_mat(ctx, k, q);           // [T_k, T_q, H]
    if (gpu_f32) ggml_prec_set_src(kq, GGML_PREC_F32, 1);
    kq = ggml_soft_max_ext(ctx, kq, bias_mask, 1.0f / std::sqrt((float)hd), 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);         // [hd, T_q, H]
    if (gpu_f32) ggml_prec_set_src(kqv, GGML_PREC_F32, 1);
    kqv = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), D, T);
    return linear(ctx, kqv, w.out_w, w.out_b, gpu_f32);
}

ggml_tensor * run_mha_cross(ggml_context * ctx, ggml_tensor * q_in, ggml_tensor * mem,
                            const PrunerCrossAttnW & w, int32_t heads, bool gpu_f32, bool metal) {
    const int64_t D = q_in->ne[0];
    const int64_t K = q_in->ne[1];
    const int64_t T = mem->ne[1];
    const int64_t hd = D / heads;
    ggml_tensor * q = linear(ctx, q_in, w.q_w, w.q_b, gpu_f32);     // [D, K]
    ggml_tensor * kv = linear(ctx, mem, w.kv_w, w.kv_b, gpu_f32);   // [2*D, T]
    const size_t nb1_kv = kv->nb[1];
    q = ggml_reshape_3d(ctx, q, hd, heads, K);
    ggml_tensor * k = ggml_view_3d(ctx, kv, hd, heads, T, hd * sizeof(float), nb1_kv, 0);
    ggml_tensor * v = ggml_view_3d(ctx, kv, hd, heads, T, hd * sizeof(float), nb1_kv, (size_t)D * sizeof(float));
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    if (!metal || hd % 4 != 0) {
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
    }
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [T, hd, H]
    ggml_tensor * kq = ggml_mul_mat(ctx, k, q);            // [T, K, H]
    if (gpu_f32) ggml_prec_set_src(kq, GGML_PREC_F32, 1);
    kq = ggml_soft_max_ext(ctx, kq, nullptr, 1.0f / std::sqrt((float)hd), 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);          // [hd, K, H]
    if (gpu_f32) ggml_prec_set_src(kqv, GGML_PREC_F32, 1);
    kqv = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), D, K);
    return linear(ctx, kqv, w.out_w, w.out_b, gpu_f32);
}

ggml_tensor * run_ffn(ggml_context * ctx, ggml_tensor * h, const PrunerLinW & fc1, const PrunerLinW & fc2, bool gpu_f32) {
    return linear(ctx, ggml_gelu_erf(ctx, linear(ctx, h, fc1.w, fc1.b, gpu_f32)), fc2.w, fc2.b, gpu_f32);
}

ggml_tensor * run_encoder_layer(ggml_context * ctx, ggml_tensor * x, const PrunerEncLayerW & layer, int32_t heads, bool gpu_f32, bool metal) {
    ggml_tensor * h1 = layer_norm(ctx, x, layer.norm1.w, layer.norm1.b);
    x = ggml_add(ctx, x, run_mha_self(ctx, h1, layer.attn, heads, nullptr, gpu_f32, metal));
    ggml_tensor * h2 = layer_norm(ctx, x, layer.norm2.w, layer.norm2.b);
    return ggml_add(ctx, x, run_ffn(ctx, h2, layer.fc1, layer.fc2, gpu_f32));
}

/// Computes span + edge_feat [E, D] on CPU from reading_proj [N, 3*D] + bias [D] + edge_feat [E, D]
/// using O(1) prefix-sum span means, parallelized across edges (and optional fused LayerNorm when ln_w/ln_b != nullptr).
void compute_span_plus_feat_cpu(PageVec<float> & psum, const float * reading_proj, int32_t n_reading,
                                const float * bias, const int32_t * starts, const int32_t * ends,
                                const float * edge_feat, int32_t n_edges, int32_t D, float * out,
                                const float * ln_w = nullptr, const float * ln_b = nullptr) {
    // Prefix sums of part-2 (span-mean) vectors: psum[(N+1) * D] -> O(1) span sum for any [lo, hi).
    psum.resize((size_t)(n_reading + 1) * D);
    std::fill_n(psum.data(), D, 0.0f);
    for (int32_t i = 0; i < n_reading; ++i) {
        const float * prev = psum.data() + (size_t)i * D;
        const float * pm = reading_proj + (size_t)i * 3 * D + 2 * D;
        float * cur = psum.data() + (size_t)(i + 1) * D;
        for (int32_t c = 0; c < D; ++c) cur[c] = prev[c] + pm[c];
    }
    const int32_t max_r = std::max(0, n_reading - 1);
    const float * psum_ptr = psum.data();
    parallel_for_chunks(n_edges, 64, [&](int32_t e0, int32_t e1) {
        for (int32_t e = e0; e < e1; ++e) {
            const int32_t s = std::clamp(starts[e], 0, max_r);
            const int32_t t = std::clamp(ends[e] - 1, 0, max_r);
            const int32_t lo = std::max(starts[e], 0);
            const int32_t hi = std::min(ends[e], n_reading);
            const float inv_len = (hi > lo) ? (1.0f / (float)(hi - lo)) : 0.0f;
            const float * p_first = reading_proj + (size_t)s * 3 * D;
            const float * p_last = reading_proj + (size_t)t * 3 * D + D;
            const float * ps_lo = psum_ptr + (size_t)lo * D;
            const float * ps_hi = psum_ptr + (size_t)hi * D;
            const float * ef = edge_feat + (size_t)e * D;
            float * dst = out + (size_t)e * D;
            for (int32_t c = 0; c < D; ++c) {
                dst[c] = p_first[c] + p_last[c] + bias[c] + ef[c] + (ps_hi[c] - ps_lo[c]) * inv_len;
            }
            if (ln_w && ln_b) {
                layernorm_row_f32(dst, D, ln_w, ln_b, dst);
            }
        }
    });
}

void stack_bias(const PrunerStackLayerW & layer, int32_t heads, int32_t K,
                const uint8_t * relations, const float * log_m, float * bias) {
    for (int32_t h = 0; h < heads; ++h) {
        const float ms = layer.marg_scale[h];
        const float * re = layer.rel_emb.data() + (size_t)h * 6;
#if defined(__APPLE__) && defined(__aarch64__)
        // A relation is a byte in 0..5. Look up four float bit patterns
        // together, then override masked pairs (5) with negative infinity.
        const uint8x16x2_t table = {vreinterpretq_u8_f32(vld1q_f32(re)),
                                    vreinterpretq_u8_f32(vdupq_n_f32(re[4]))};
        const uint8x16_t offsets = vreinterpretq_u8_u32(vdupq_n_u32(0x03020100u));
#endif
        for (int32_t i = 0; i < K; ++i) {
            const uint8_t * rel = relations + (size_t)i * K;
            float * row = bias + ((size_t)h * K + i) * K;
            int32_t j = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; j + 4 <= K; j += 4) {
                uint32_t ids;
                std::memcpy(&ids, rel + j, sizeof(ids));
                const auto idx = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(ids)))));
                const auto lanes = vreinterpretq_u8_u32(vmulq_n_u32(idx, 0x04040404));
                const auto b = vreinterpretq_f32_u8(vqtbl2q_u8(table, vaddq_u8(lanes, offsets)));
                const auto v = vfmaq_n_f32(b, vld1q_f32(log_m + j), ms);
                vst1q_f32(row + j, vbslq_f32(vceqq_u32(idx, vdupq_n_u32(5)), vdupq_n_f32(-INFINITY), v));
            }
#endif
            for (; j < K; ++j) {
                row[j] = rel[j] == 5 ? -INFINITY : re[rel[j]] + ms * log_m[j];
            }
        }
    }
}

struct ScoreHead {
    ggml_tensor * unary;
    ggml_tensor * factors;
};

ScoreHead build_score_head(ggml_context * ctx, ggml_tensor * q, const PrunerScoresW & sw) {
    auto * u = run_ffn(ctx, layer_norm(ctx, q, sw.unary_norm.w, sw.unary_norm.b), sw.unary_fc1, sw.unary_fc2, true);
    auto * f = linear(ctx, layer_norm(ctx, q, sw.out_norm.w, sw.out_norm.b), sw.factor_w, sw.factor_b, true);
    ggml_set_output(u);
    ggml_set_output(f);
    return {u, f};
}

ggml_cgraph * score_graph(ggml_context * ctx, const ScoreHead & head) {
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, head.unary);
    ggml_build_forward_expand(gf, head.factors);
    return gf;
}

void read_score_head(MgPruner * p, const ScoreHead & head, int32_t E,
                     float * out_phi, float * out_left, float * out_right) {
    const int32_t R = p->cfg.rank;
    ggml_backend_tensor_get(head.unary, out_phi, 0, (size_t)E * sizeof(float));
    auto & both = p->scratch_both;
    both.resize((size_t)E * 2 * R);
    ggml_backend_tensor_get(head.factors, both.data(), 0, both.size() * sizeof(float));
    for (int32_t e = 0; e < E; ++e) {
        std::memcpy(out_left + (size_t)e * R, both.data() + (size_t)e * 2 * R, (size_t)R * sizeof(float));
        std::memcpy(out_right + (size_t)e * R, both.data() + (size_t)e * 2 * R + R, (size_t)R * sizeof(float));
    }
}

inline void direct_layernorm(const float * x, int32_t rows, int32_t D, const PrunerLNW & ln, float * out) {
    const float * w = (const float *)ln.w->data;
    const float * b = (const float *)ln.b->data;
    parallel_for_chunks(rows, 256, [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            layernorm_row_f32(x + (size_t)r * D, D, w, b, out + (size_t)r * D);
        }
    });
}

inline void direct_linear(const MgPruner * p, const float * x, int32_t M, int32_t K, const ggml_tensor * w,
                          const ggml_tensor * b, float * out, float beta = 0.0f) {
    const int32_t N = (int32_t)w->ne[1];
    const float * bp = b ? (const float *)b->data : nullptr;
#if !defined(__APPLE__)
    if (!p->packed_w.empty()) {
        auto it = p->packed_w.find(w);
        if (it != p->packed_w.end()) {
            it->second.matmul(x, M, bp, beta, out, N);
            return;
        }
    }
#else
    (void)p;
#endif
    mitsume_cpu::cpu_sgemm_nt(M, N, K, 1.0f, x, K, (const float *)w->data, K, beta, out, N);
    if (bp) {
        parallel_for_chunks(M, 128, [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                float * dst = out + (size_t)r * N;
                for (int32_t c = 0; c < N; ++c) dst[c] += bp[c];
            }
        });
    }
}

inline void direct_softmax_rows(float * scores, int32_t rows, int32_t cols) {
#if defined(__x86_64__) || defined(_M_X64)
    if (mitsume_cpu::cpu_features().avx2_fma) {
        for (int32_t r = 0; r < rows; ++r) {
            mitsume_cpu::softmax_row_avx2(scores + (size_t)r * cols, cols);
        }
        return;
    }
#endif
    for (int32_t r = 0; r < rows; ++r) {
        float * row = scores + (size_t)r * cols;
        float m = -INFINITY;
        for (int32_t c = 0; c < cols; ++c) {
            if (row[c] > m) m = row[c];
        }
        if (!std::isfinite(m)) {
            std::memset(row, 0, (size_t)cols * sizeof(float));
            continue;
        }
        float sum = 0.0f;
        int32_t c = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        // The NEON function uses the same polynomial and FMA order as scalar
        // Apple Clang. Keep the scalar reduction order, including the tail.
        for (; c + 4 <= cols; c += 4) {
            const auto v = fast_expf_neg_neon(vsubq_f32(vld1q_f32(row + c), vdupq_n_f32(m)));
            vst1q_f32(row + c, v);
            sum += vgetq_lane_f32(v, 0);
            sum += vgetq_lane_f32(v, 1);
            sum += vgetq_lane_f32(v, 2);
            sum += vgetq_lane_f32(v, 3);
        }
#endif
        for (; c < cols; ++c) {
            float v = fast_expf_neg(row[c] - m);
            row[c] = v;
            sum += v;
        }
        if (sum > 0.0f) {
            float inv = 1.0f / sum;
            for (int32_t c = 0; c < cols; ++c) row[c] *= inv;
        }
    }
}

inline void direct_ffn_buf(const MgPruner * p, const float * x, int32_t M, int32_t D,
                           const PrunerLinW & fc1, const PrunerLinW & fc2,
                           float * out, PageVec<float> & hid, float beta = 0.0f) {
    const int32_t F = (int32_t)fc1.w->ne[1];
    const size_t need = (size_t)M * F;
    if (hid.size() < need) hid.resize(need);
    const float * bp = fc1.b ? (const float *)fc1.b->data : nullptr;
#if !defined(__APPLE__)
    bool used_packed = false;
    if (!p->packed_w.empty()) {
        auto it = p->packed_w.find(fc1.w);
        if (it != p->packed_w.end()) {
            it->second.matmul(x, M, bp, 0.0f, hid.data(), F);
            used_packed = true;
        }
    }
    if (!used_packed) {
        mitsume_cpu::cpu_sgemm_nt(M, F, D, 1.0f, x, D, (const float *)fc1.w->data, D, 0.0f, hid.data(), F);
        if (bp) {
            parallel_for_chunks(M, 256, [&](int32_t r0, int32_t r1) {
                for (int32_t r = r0; r < r1; ++r) {
                    float * row = hid.data() + (size_t)r * F;
                    for (int32_t c = 0; c < F; ++c) row[c] += bp[c];
                }
            });
        }
    }
    parallel_for_chunks(M, 256, [&](int32_t r0, int32_t r1) {
        fast_gelu_erf_f32(hid.data() + (size_t)r0 * F, (size_t)(r1 - r0) * F);
    });
#else
    mitsume_cpu::cpu_sgemm_nt(M, F, D, 1.0f, x, D, (const float *)fc1.w->data, D, 0.0f, hid.data(), F);
    parallel_for_chunks(M, 256, [&](int32_t r0, int32_t r1) {
        if (bp) {
            for (int32_t r = r0; r < r1; ++r) {
                float * row = hid.data() + (size_t)r * F;
                vDSP_vadd(row, 1, bp, 1, row, 1, (vDSP_Length)F);
            }
        }
        fast_gelu_erf_f32(hid.data() + (size_t)r0 * F, (size_t)(r1 - r0) * F);
    });
#endif
    direct_linear(p, hid.data(), M, F, fc2.w, fc2.b, out, beta);
}

inline void direct_ffn(MgPruner * p, const float * x, int32_t M, int32_t D,
                       const PrunerLinW & fc1, const PrunerLinW & fc2,
                       float * out, float beta = 0.0f) {
    direct_ffn_buf(p, x, M, D, fc1, fc2, out, p->scratch_hid, beta);
}

inline void direct_mha_self(MgPruner * p, const float * x, int32_t T, int32_t D, const PrunerAttnW & w,
                            int32_t heads, const float * bias_mask, float * out, float beta = 0.0f) {
    const int32_t hd = D / heads;
    const float scale = 1.0f / std::sqrt((float)hd);
    auto & qkv = p->scratch_qkv;
    qkv.resize((size_t)T * 3 * D);
    direct_linear(p, x, T, D, w.in_w, w.in_b, qkv.data(), 0.0f);

    auto & ctx = p->scratch_ctx;
    ctx.resize((size_t)T * D);
    auto & scores = p->scratch_scores;
    scores.resize((size_t)heads * T * T);
    auto run_h = [&](int32_t h0, int32_t h1) {
        for (int32_t h = h0; h < h1; ++h) {
            const float * Qh = qkv.data() + (size_t)h * hd;
            const float * Kh = qkv.data() + (size_t)D + (size_t)h * hd;
            const float * Vh = qkv.data() + (size_t)2 * D + (size_t)h * hd;
            float * sh = scores.data() + (size_t)h * T * T;
            mitsume_cpu::cpu_sgemm_nt(T, T, hd, scale, Qh, 3 * D, Kh, 3 * D, 0.0f, sh, T);
            if (bias_mask) {
                const float * bh = bias_mask + (size_t)h * T * T;
                for (size_t i = 0; i < (size_t)T * T; ++i) sh[i] += bh[i];
            }
            direct_softmax_rows(sh, T, T);
            mitsume_cpu::cpu_sgemm_nn(T, hd, T, 1.0f, sh, T, Vh, 3 * D, 0.0f, ctx.data() + (size_t)h * hd, D);
        }
    };
#if !defined(__APPLE__)
    if ((int64_t)T * T * hd >= 16384) {
        mitsume_cpu::parallel_for_range(heads, 2, run_h, 1);
    } else
#endif
    {
        run_h(0, heads);
    }
    direct_linear(p, ctx.data(), T, D, w.out_w, w.out_b, out, beta);
}

inline void direct_mha_cross(MgPruner * p, const float * q_in, int32_t K, const float * mem, int32_t T, int32_t D,
                             const PrunerCrossAttnW & w, int32_t heads, float * out, float beta = 0.0f) {
    const int32_t hd = D / heads;
    const float scale = 1.0f / std::sqrt((float)hd);
    auto & Q = p->scratch_qkv;
    Q.resize((size_t)K * D);
    auto & KV = p->scratch_kv;
    KV.resize((size_t)T * 2 * D);
    direct_linear(p, q_in, K, D, w.q_w, w.q_b, Q.data(), 0.0f);
    direct_linear(p, mem, T, D, w.kv_w, w.kv_b, KV.data(), 0.0f);

    auto & ctx = p->scratch_ctx;
    ctx.resize((size_t)K * D);
    auto & scores = p->scratch_scores;
    scores.resize((size_t)heads * K * T);
    auto run_h = [&](int32_t h0, int32_t h1) {
        for (int32_t h = h0; h < h1; ++h) {
            const float * Qh = Q.data() + (size_t)h * hd;
            const float * Kh = KV.data() + (size_t)h * hd;
            const float * Vh = KV.data() + (size_t)D + (size_t)h * hd;
            float * sh = scores.data() + (size_t)h * K * T;
            mitsume_cpu::cpu_sgemm_nt(K, T, hd, scale, Qh, D, Kh, 2 * D, 0.0f, sh, T);
            direct_softmax_rows(sh, K, T);
            mitsume_cpu::cpu_sgemm_nn(K, hd, T, 1.0f, sh, T, Vh, 2 * D, 0.0f, ctx.data() + (size_t)h * hd, D);
        }
    };
#if !defined(__APPLE__)
    if ((int64_t)K * T * hd >= 16384) {
        mitsume_cpu::parallel_for_range(heads, 2, run_h, 1);
    } else
#endif
    {
        run_h(0, heads);
    }
    direct_linear(p, ctx.data(), K, D, w.out_w, w.out_b, out, beta);
}

inline void direct_enc_layer(MgPruner * p, PageVec<float> & x, int32_t T, int32_t D,
                             const PrunerEncLayerW & layer, int32_t heads) {
    auto & norm = p->scratch_norm;
    norm.resize((size_t)T * D);
    direct_layernorm(x.data(), T, D, layer.norm1, norm.data());
    direct_mha_self(p, norm.data(), T, D, layer.attn, heads, nullptr, x.data(), 1.0f);
    direct_layernorm(x.data(), T, D, layer.norm2, norm.data());
    direct_ffn(p, norm.data(), T, D, layer.fc1, layer.fc2, x.data(), 1.0f);
}

inline void direct_scores_head(MgPruner * p, const float * q_in, int32_t E, int32_t D, int32_t R,
                               const PrunerScoresW & sw,
                               float * out_phi, float * out_left, float * out_right) {
    const size_t ed = (size_t)E * D;
    if (p->scratch_norm.size() < ed) p->scratch_norm.resize(ed);
    direct_layernorm(q_in, E, D, sw.unary_norm, p->scratch_norm.data());
    direct_ffn_buf(p, p->scratch_norm.data(), E, D, sw.unary_fc1, sw.unary_fc2, out_phi, p->scratch_hid, 0.0f);

    direct_layernorm(q_in, E, D, sw.out_norm, p->scratch_norm.data());
    const size_t e2r = (size_t)E * 2 * R;
    if (p->scratch_both.size() < e2r) p->scratch_both.resize(e2r);
    direct_linear(p, p->scratch_norm.data(), E, D, sw.factor_w, sw.factor_b, p->scratch_both.data(), 0.0f);
    const float * both = p->scratch_both.data();
    parallel_for_chunks(E, 256, [&](int32_t e0, int32_t e1) {
        for (int32_t e = e0; e < e1; ++e) {
            std::memcpy(out_left + (size_t)e * R, both + (size_t)e * 2 * R, (size_t)R * sizeof(float));
            std::memcpy(out_right + (size_t)e * R, both + (size_t)e * 2 * R + R, (size_t)R * sizeof(float));
        }
    });
}

} // namespace

extern "C" {

MgPruner * mg_pruner_create(const MgPrunerConfig * cfg, const MgTensorView * tensors,
                            size_t tensor_count, char * err_buf, size_t err_cap) {
    if (!cfg || !tensors) {
        set_err(err_buf, err_cap, "null arguments");
        return nullptr;
    }
    auto tmap = build_tensor_map(tensors, tensor_count);
    auto get_req = [&](const std::string & name) -> const MgTensorView * {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            set_err(err_buf, err_cap, "pruner missing tensor: " + name);
            return nullptr;
        }
        return &it->second;
    };

    auto * p = new MgPruner();
    p->cfg = *cfg;
    if (cfg->n_threads > 0) mitsume_cpu::pool_requested_threads() = cfg->n_threads;
    p->runner.init(cfg->device_mode, cfg->n_threads, 2048);

    const int32_t D = cfg->d_model;
    const int32_t R = cfg->rank;

    // 1. Load CPU-side embedding & categorical lookup tables (supports dense or 2-band adaptive char_emb)
    auto it_char = tmap.find("char_emb.weight");
    if (it_char != tmap.end()) {
        p->char_vocab = (int32_t)it_char->second.shape[0];
        p->char_emb = view_to_host(it_char->second);
    } else {
        const MgTensorView * v_ch = get_req("char_emb_head.weight");
        const MgTensorView * v_ct = get_req("char_emb_tail.weight");
        const MgTensorView * v_cp = get_req("char_emb_tail_proj.weight");
        if (!v_ch || !v_ct || !v_cp) { delete p; return nullptr; }
        const int32_t n_head = (int32_t)v_ch->shape[0];
        const int32_t n_tail = (int32_t)v_ct->shape[0];
        const int32_t r_tail = (int32_t)v_ct->shape[1];
        if (v_ch->shape[1] != D || v_cp->shape[0] != D || v_cp->shape[1] != r_tail) {
            set_err(err_buf, err_cap, "pruner bad 2-band char_emb shapes");
            delete p; return nullptr;
        }
        PageVec<float> h_f = view_to_f32(*v_ch);
        PageVec<float> t_f = view_to_f32(*v_ct);
        PageVec<float> p_f = view_to_f32(*v_cp); // [D, r_tail]
        p->char_vocab = n_head + n_tail;
        p->char_emb.resize((size_t)p->char_vocab * D);
        std::memcpy(p->char_emb.data(), h_f.data(), h_f.size() * sizeof(float));
        for (int32_t i = 0; i < n_tail; ++i) {
            const float * ti = t_f.data() + (size_t)i * r_tail;
            float * out = p->char_emb.data() + (size_t)(n_head + i) * D;
            for (int32_t d = 0; d < D; ++d) {
                const float * pd = p_f.data() + (size_t)d * r_tail;
                float acc = 0.0f;
                for (int32_t r = 0; r < r_tail; ++r) acc += ti[r] * pd[r];
                out[d] = acc;
            }
        }
    }
    const MgTensorView * v_seg = get_req("seg_emb.weight");
    const MgTensorView * v_pos = get_req("pos_emb.weight");
    const MgTensorView * v_slen = get_req("surf_len_emb.weight");
    if (!v_seg || !v_pos || !v_slen) { delete p; return nullptr; }
    p->seg_emb = view_to_host(*v_seg);
    p->pos_emb = view_to_host(*v_pos);
    p->surf_len_emb = view_to_host(*v_slen);

    const char * ft_names[5] = {"kind_emb.weight", "rank_emb.weight", "mcost_emb.weight", "scost_emb.weight", "len_emb.weight"};
    for (int i = 0; i < 5; ++i) {
        const MgTensorView * vt = get_req(ft_names[i]);
        if (!vt) { delete p; return nullptr; }
        p->feat_rows[i] = (int32_t)vt->shape[0];
        p->feat_tables[i] = view_to_host(*vt);
    }

    if (cfg->style_axes > 0) {
        p->style_tables.resize(cfg->style_axes);
        for (int a = 0; a < cfg->style_axes; ++a) {
            const MgTensorView * vs = get_req("style_emb_" + std::to_string(a) + ".weight");
            if (!vs) { delete p; return nullptr; }
            p->style_tables[a] = view_to_host(*vs);
            for (float & x : p->style_tables[a]) x *= cfg->style_scale;
        }
    }
    if (cfg->has_history) {
        p->history_tables.resize(7);
        p->history_rows.resize(7);
        for (int c = 0; c < 7; ++c) {
            const MgTensorView * vh = get_req("hist_emb_" + std::to_string(c) + ".weight");
            if (!vh) { delete p; return nullptr; }
            p->history_rows[c] = (int32_t)vh->shape[0];
            p->history_tables[c] = view_to_host(*vh);
            for (float & x : p->history_tables[c]) x *= cfg->history_scale;
        }
    }

    if (cfg->surface_buckets > 0) {
        p->has_word_emb = true;
        p->word_buckets = cfg->surface_buckets;
        auto it_i8 = tmap.find("word_emb.int8");
        auto it_sc = tmap.find("word_emb.scale");
        if (it_i8 != tmap.end() && it_sc != tmap.end()) {
            p->word_int8 = true;
            p->word_dim = (int32_t)it_i8->second.shape[1];
            p->word_emb_i8.resize((size_t)it_i8->second.shape[0] * p->word_dim);
            std::memcpy(p->word_emb_i8.data(), it_i8->second.data, p->word_emb_i8.size());
            p->word_emb_scale = view_to_host(it_sc->second);
        } else {
            const MgTensorView * vw = get_req("word_emb.weight");
            if (!vw) { delete p; return nullptr; }
            p->word_int8 = false;
            p->word_dim = (int32_t)vw->shape[1];
            p->word_emb_f32 = view_to_host(*vw);
        }
    }

    // 2. Allocate ggml backend tensors in FP32 (1.5-10 MB) for exact parity and direct BLAS/AMX/AVX2 GEMM.
    const size_t max_tensors = 512;
    ggml_init_params wp{ggml_tensor_overhead() * max_tensors, nullptr, true};
    p->weight_ctx = ggml_init(wp);

    auto new_pruner_2d = [&](int64_t ne0, int64_t ne1) -> ggml_tensor * {
        return ggml_new_tensor_2d(p->weight_ctx, GGML_TYPE_F32, ne0, ne1);
    };

    // The values are read only when their tensor is filled, one tensor at a time, to keep the peak while loading low.
    // The views outlive this function's uses of them.
    std::vector<std::pair<ggml_tensor *, std::function<PageVec<float>()>>> uploads;
    auto reg_1d = [&](const std::string & name) -> ggml_tensor * {
        const MgTensorView * v = get_req(name);
        if (!v) return nullptr;
        ggml_tensor * t = ggml_new_tensor_1d(p->weight_ctx, GGML_TYPE_F32, v->shape[0]);
        uploads.emplace_back(t, [v] { return view_to_f32(*v); });
        return t;
    };
    auto reg_2d = [&](const std::string & name) -> ggml_tensor * {
        const MgTensorView * v = get_req(name);
        if (!v) return nullptr;
        ggml_tensor * t = new_pruner_2d(v->shape[1], v->shape[0]);
        uploads.emplace_back(t, [v] { return view_to_f32(*v); });
        return t;
    };
    auto reg_ln = [&](const std::string & prefix, PrunerLNW & out) -> bool {
        out.w = reg_1d(prefix + ".weight");
        out.b = reg_1d(prefix + ".bias");
        return out.w && out.b;
    };
    auto reg_lin = [&](const std::string & prefix, PrunerLinW & out) -> bool {
        out.w = reg_2d(prefix + ".weight");
        out.b = reg_1d(prefix + ".bias");
        return out.w && out.b;
    };
    auto reg_attn = [&](const std::string & prefix, PrunerAttnW & out) -> bool {
        out.in_w = reg_2d(prefix + ".in_proj_weight");
        out.in_b = reg_1d(prefix + ".in_proj_bias");
        out.out_w = reg_2d(prefix + ".out_proj.weight");
        out.out_b = reg_1d(prefix + ".out_proj.bias");
        return out.in_w && out.in_b && out.out_w && out.out_b;
    };
    auto reg_cross = [&](const std::string & prefix, PrunerCrossAttnW & out) -> bool {
        const MgTensorView * v_in_w = get_req(prefix + ".in_proj_weight");
        const MgTensorView * v_in_b = get_req(prefix + ".in_proj_bias");
        if (!v_in_w || !v_in_b) return false;
        out.q_w = new_pruner_2d(D, D);
        out.q_b = ggml_new_tensor_1d(p->weight_ctx, GGML_TYPE_F32, D);
        out.kv_w = new_pruner_2d(D, 2 * D);
        out.kv_b = ggml_new_tensor_1d(p->weight_ctx, GGML_TYPE_F32, 2 * D);
        // in_proj is [3*D, D] and its bias [3*D]: the first D rows are q, the others k and v.
        auto head = [](const MgTensorView * v, size_t n) {
            auto full = view_to_f32(*v);
            return PageVec<float>(full.begin(), full.begin() + n);
        };
        auto tail = [](const MgTensorView * v, size_t n) {
            auto full = view_to_f32(*v);
            return PageVec<float>(full.begin() + n, full.end());
        };
        const size_t q_size = (size_t)D * D, q_bias = (size_t)D;
        uploads.emplace_back(out.q_w, [=] { return head(v_in_w, q_size); });
        uploads.emplace_back(out.q_b, [=] { return head(v_in_b, q_bias); });
        uploads.emplace_back(out.kv_w, [=] { return tail(v_in_w, q_size); });
        uploads.emplace_back(out.kv_b, [=] { return tail(v_in_b, q_bias); });
        out.out_w = reg_2d(prefix + ".out_proj.weight");
        out.out_b = reg_1d(prefix + ".out_proj.bias");
        return out.out_w && out.out_b;
    };
    auto reg_span = [&](const std::string & name, PrunerLinW & out, std::vector<float> & host_b) -> bool {
        const MgTensorView * vw = get_req(name + ".weight");
        const MgTensorView * vb = get_req(name + ".bias");
        if (!vw || !vb) return false;
        host_b = view_to_host(*vb);
        out.w = new_pruner_2d(D, 3 * D);
        out.b = ggml_new_tensor_1d(p->weight_ctx, GGML_TYPE_F32, D);
        uploads.emplace_back(out.w, [vw, D] {
            auto w_raw = view_to_f32(*vw); // [D, 3*D]
            PageVec<float> w_re((size_t)3 * D * D);
            for (int32_t part = 0; part < 3; ++part) {
                for (int32_t out_c = 0; out_c < D; ++out_c) {
                    for (int32_t in_c = 0; in_c < D; ++in_c) {
                        w_re[((size_t)part * D + out_c) * D + in_c] =
                            w_raw[(size_t)out_c * 3 * D + (size_t)part * D + in_c];
                    }
                }
            }
            return w_re;
        });
        uploads.emplace_back(out.b, [vb] { return view_to_f32(*vb); });
        return true;
    };
    auto reg_scores = [&](const std::string & pfx, PrunerScoresW & out) -> bool {
        if (!reg_ln(pfx + "unary.0", out.unary_norm) ||
            !reg_lin(pfx + "unary.1", out.unary_fc1) ||
            !reg_lin(pfx + "unary.3", out.unary_fc2) ||
            !reg_ln(pfx + "out_norm", out.out_norm)) return false;
        const MgTensorView * vlw = get_req(pfx + "left.weight");
        const MgTensorView * vlb = get_req(pfx + "left.bias");
        const MgTensorView * vrw = get_req(pfx + "right.weight");
        const MgTensorView * vrb = get_req(pfx + "right.bias");
        if (!vlw || !vlb || !vrw || !vrb) return false;
        auto both = [](const MgTensorView * l, const MgTensorView * r) {
            auto out = view_to_f32(*l), right = view_to_f32(*r);
            out.insert(out.end(), right.begin(), right.end());
            return out;
        };
        out.factor_w = new_pruner_2d(D, 2 * R);
        out.factor_b = ggml_new_tensor_1d(p->weight_ctx, GGML_TYPE_F32, 2 * R);
        uploads.emplace_back(out.factor_w, [=] { return both(vlw, vrw); });
        uploads.emplace_back(out.factor_b, [=] { return both(vlb, vrb); });
        return true;
    };

    if (!reg_lin("surf_proj", p->surf_proj) ||
        !reg_span("span_proj", p->span_proj, p->span_proj_b_host) ||
        !reg_ln("enc_norm", p->enc_norm) ||
        !reg_ln("edge_norm", p->edge_norm) ||
        !reg_scores("", p->final_scores)) {
        delete p; return nullptr;
    }
    p->edge_norm_w_host = view_to_host(*get_req("edge_norm.weight"));
    p->edge_norm_b_host = view_to_host(*get_req("edge_norm.bias"));

    if (p->has_word_emb) {
        p->word_proj_w = reg_2d("word_proj.weight");
        if (!p->word_proj_w) { delete p; return nullptr; }
    }
    if (cfg->self_cond && cfg->inter_layer > 0) {
        if (!reg_ln("inter_norm", p->inter_norm) ||
            !reg_ln("inter_edge_norm", p->inter_edge_norm) ||
            !reg_span("inter_span_proj", p->inter_span_proj, p->inter_span_proj_b_host) ||
            !reg_lin("cond_proj", p->cond_proj) ||
            !reg_scores("inter_", p->inter_scores)) {
            delete p; return nullptr;
        }
        p->cond_proj_w_host = view_to_host(*get_req("cond_proj.weight"));
        p->cond_proj_b_host = view_to_host(*get_req("cond_proj.bias"));
    }
    p->enc_layers.resize(cfg->layers);
    for (int i = 0; i < cfg->layers; ++i) {
        std::string n = "encoder.layers." + std::to_string(i) + ".";
        if (!reg_ln(n + "norm1", p->enc_layers[i].norm1) ||
            !reg_attn(n + "self_attn", p->enc_layers[i].attn) ||
            !reg_ln(n + "norm2", p->enc_layers[i].norm2) ||
            !reg_lin(n + "linear1", p->enc_layers[i].fc1) ||
            !reg_lin(n + "linear2", p->enc_layers[i].fc2)) {
            delete p; return nullptr;
        }
    }
    if (cfg->has_edge_stack) {
        if (!reg_ln("stack.memory_norm", p->stack_mem_norm)) { delete p; return nullptr; }
        p->stack_layers.resize(cfg->stack_layers);
        for (int i = 0; i < cfg->stack_layers; ++i) {
            std::string n = "stack.layers." + std::to_string(i) + ".";
            auto & sl = p->stack_layers[i];
            const MgTensorView * v_rel = get_req(n + "rel_emb");
            const MgTensorView * v_ms = get_req(n + "marg_scale");
            if (!v_rel || !v_ms ||
                !reg_ln(n + "norm1", sl.norm1) ||
                !reg_attn(n + "self_attn", sl.self_attn) ||
                !reg_ln(n + "norm2", sl.norm2) ||
                !reg_cross(n + "cross_attn", sl.cross_attn) ||
                !reg_ln(n + "norm3", sl.norm3) ||
                !reg_lin(n + "linear1", sl.fc1) ||
                !reg_lin(n + "linear2", sl.fc2)) {
                delete p; return nullptr;
            }
            sl.rel_emb = view_to_host(*v_rel);
            sl.marg_scale = view_to_host(*v_ms);
        }
    }

    p->weight_buf = ggml_backend_alloc_ctx_tensors(p->weight_ctx, p->runner.backend);
    if (!p->weight_buf) {
        set_err(err_buf, err_cap, "failed to allocate ggml pruner weight buffer");
        delete p; return nullptr;
    }
    for (auto & kv : uploads) {
        const auto values = kv.second();
        upload_tensor_f32(kv.first, values.data());
    }
    if (p->runner.is_cpu) {
        p->direct_cpu = true;
#if !defined(__APPLE__)
#if defined(__aarch64__) || defined(_M_ARM64)
        const bool packs = true; // For the NEON kernel.
#else
        const bool packs = mitsume_cpu::cpu_features().avx2_fma;
#endif
        if (packs) {
            // Pre-pack all 2D F32 Pruner weights into panels of 16 outputs once at load time (<1ms).
            for (const auto & kv : uploads) {
                ggml_tensor * t = kv.first;
                if (t && t->type == GGML_TYPE_F32 && ggml_n_dims(t) == 2 && t->ne[0] > 0 && t->ne[1] > 0) {
                    mitsume_cpu::PackedF32Mat pm;
                    const auto values = kv.second();
                    pm.pack_nxk_f32(values.data(), (int32_t)t->ne[1], (int32_t)t->ne[0]);
                    p->packed_w.emplace(t, std::move(pm));
                }
            }
#if defined(__aarch64__) || defined(_M_ARM64)
            p->runner.name += "+direct(neon)";
#else
            p->runner.name += "+direct(avx2)";
#endif
        } else {
            p->runner.name += "+direct";
        }
#else
        p->runner.name += "+direct";
#endif
    }
    return p;
}

void mg_pruner_destroy(MgPruner * p) { delete p; }

int32_t mg_cpu_worker_threads(int32_t * out, int32_t cap) {
#if defined(__linux__)
    return mitsume_cpu::global_cpu_pool().worker_ids(out, cap);
#else
    (void)out;
    (void)cap;
    return 0;
#endif
}

const char * mg_pruner_backend_name(const MgPruner * p) {
    return p ? p->runner.name.c_str() : "none";
}

int32_t mg_pruner_lower(
    MgPruner * p,
    const uint32_t * tokens, size_t n_tokens,
    const uint32_t * segments,
    const uint32_t * reading_positions, size_t n_reading,
    const uint32_t * edge_features, size_t n_edges, size_t feat_width,
    const uint32_t * unique_surfaces, size_t n_unique, size_t surf_width,
    const int32_t * surf_lengths,
    const int32_t * word_buckets,
    const uint32_t * edge_surface_idx,
    const uint8_t * style, size_t style_width,
    const uint8_t * history, size_t history_width,
    float * out_phi, float * out_left, float * out_right
) {
    if (!p || n_tokens == 0 || n_edges == 0) return -1;
    const int32_t D = p->cfg.d_model;
    const int32_t T = (int32_t)n_tokens;
    const int32_t N = (int32_t)n_reading;
    const int32_t E = (int32_t)n_edges;
    const int32_t U = (int32_t)n_unique;
    const bool gpu_f32 = !p->runner.is_cpu;

    p->last_tokens = n_tokens;
    p->last_reading = n_reading;
    p->last_edges = n_edges;
    p->last_reading_pos.assign(reading_positions, reading_positions + n_reading);
    p->last_edge_starts.resize(n_edges);
    p->last_edge_ends.resize(n_edges);
    for (size_t e = 0; e < n_edges; ++e) {
        p->last_edge_starts[e] = (int32_t)edge_features[e * feat_width + 0];
        p->last_edge_ends[e] = (int32_t)edge_features[e * feat_width + 1];
    }

    // 1. CPU embedding assembly: token_emb [T, D] + unique surface bags [U, D] + word_hash [U, W]
    auto & tok_emb = p->lower_x;
    tok_emb.resize((size_t)T * D);
    for (int32_t t = 0; t < T; ++t) {
        int32_t cid = std::min((int32_t)tokens[t], p->char_vocab - 1);
        int32_t sid = (int32_t)segments[t];
        int32_t pid = std::min(t, p->cfg.max_tokens - 1);
        const float * ce = p->char_emb.data() + (size_t)cid * D;
        const float * se = p->seg_emb.data() + (size_t)sid * D;
        const float * pe = p->pos_emb.data() + (size_t)pid * D;
        float * dst = tok_emb.data() + (size_t)t * D;
        for (int32_t c = 0; c < D; ++c) dst[c] = ce[c] + se[c] + pe[c];
    }

    auto & surf_bag = p->scratch_bag;
    surf_bag.assign((size_t)U * D, 0.0f);
    auto & word_sum = p->scratch_word;
    if (p->has_word_emb) word_sum.assign((size_t)U * p->word_dim, 0.0f);
    for (int32_t u = 0; u < U; ++u) {
        const uint32_t * srow = unique_surfaces + (size_t)u * surf_width;
        const int32_t cnt = surf_lengths ? surf_lengths[u] : 0;
        float share = cnt > 0 ? (1.0f / (float)cnt) : 0.0f;
        float * dst = surf_bag.data() + (size_t)u * D;
        for (int32_t j = 0; j < cnt; ++j) {
            const float * ce = p->char_emb.data() + (size_t)std::min((int32_t)srow[j], p->char_vocab - 1) * D;
            for (int32_t c = 0; c < D; ++c) dst[c] += share * ce[c];
        }
        const float * le = p->surf_len_emb.data() + (size_t)cnt * D;
        for (int32_t c = 0; c < D; ++c) dst[c] += le[c];

        if (p->has_word_emb && word_buckets) {
            int32_t b0 = word_buckets[(size_t)u * 2 + 0];
            int32_t b1 = word_buckets[(size_t)u * 2 + 1];
            float * wdst = word_sum.data() + (size_t)u * p->word_dim;
            if (p->word_int8) {
                const int8_t * r0 = p->word_emb_i8.data() + (size_t)b0 * p->word_dim;
                const int8_t * r1 = p->word_emb_i8.data() + (size_t)b1 * p->word_dim;
                float s0 = p->word_emb_scale[b0], s1 = p->word_emb_scale[b1];
                for (int32_t c = 0; c < p->word_dim; ++c) wdst[c] = (float)r0[c] * s0 + (float)r1[c] * s1;
            } else {
                const float * r0 = p->word_emb_f32.data() + (size_t)b0 * p->word_dim;
                const float * r1 = p->word_emb_f32.data() + (size_t)b1 * p->word_dim;
                for (int32_t c = 0; c < p->word_dim; ++c) wdst[c] = r0[c] + r1[c];
            }
        }
    }

    // 2. Run lower encoder layers + surface projection (+ fused inter_span_proj when self-conditioned).
    const bool want_inter = (p->cfg.self_cond && p->cfg.inter_layer > 0 && out_phi && out_left && out_right);
    const int32_t n_lower = (p->cfg.self_cond && p->cfg.inter_layer > 0) ? p->cfg.inter_layer : 0;
    auto & surf_out = p->scratch_surf;
    surf_out.resize((size_t)U * D);
    auto & rproj_host = p->scratch_proj;

    if (p->direct_cpu) {
        for (int32_t i = 0; i < n_lower; ++i) {
            direct_enc_layer(p, p->lower_x, T, D, p->enc_layers[i], p->cfg.heads);
        }
        direct_linear(p, surf_bag.data(), U, D, p->surf_proj.w, p->surf_proj.b, surf_out.data(), 0.0f);
        if (p->has_word_emb) {
            direct_linear(p, word_sum.data(), U, p->word_dim, p->word_proj_w, nullptr, surf_out.data(), 1.0f);
        }
        if (want_inter) {
            auto & reading = p->scratch_reading;
            reading.resize((size_t)N * D);
            for (int32_t r = 0; r < N; ++r) {
                uint32_t pos = reading_positions[r];
                std::memcpy(reading.data() + (size_t)r * D, p->lower_x.data() + (size_t)pos * D, (size_t)D * sizeof(float));
            }
            direct_layernorm(reading.data(), N, D, p->inter_norm, reading.data());
            rproj_host.resize((size_t)N * 3 * D);
            direct_linear(p, reading.data(), N, D, p->inter_span_proj.w, nullptr, rproj_host.data(), 0.0f);
        }
    } else
    {
        ggml_init_params gp{ggml_tensor_overhead() * 320 + ggml_graph_overhead(), nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ggml_tensor * x = t_x;
        for (int32_t i = 0; i < n_lower; ++i) {
            x = run_encoder_layer(ctx, x, p->enc_layers[i], p->cfg.heads, gpu_f32, p->runner.is_metal);
        }
        ggml_tensor * t_bag = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, U);
        ggml_tensor * surf = linear(ctx, t_bag, p->surf_proj.w, p->surf_proj.b, gpu_f32);
        ggml_tensor * t_wsum = nullptr;
        if (p->has_word_emb) {
            t_wsum = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p->word_dim, U);
            surf = ggml_add(ctx, surf, linear(ctx, t_wsum, p->word_proj_w, nullptr, gpu_f32));
        }
        ggml_tensor * t_ridx = nullptr;
        ggml_tensor * r_proj = nullptr;
        if (want_inter) {
            t_ridx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
            ggml_tensor * reading = ggml_get_rows(ctx, x, t_ridx);
            ggml_tensor * r_norm = layer_norm(ctx, reading, p->inter_norm.w, p->inter_norm.b);
            r_proj = linear(ctx, r_norm, p->inter_span_proj.w, nullptr, gpu_f32); // [3*D, N]
            ggml_set_output(r_proj);
        }

        ggml_set_output(x);
        ggml_set_output(surf);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, x);
        ggml_build_forward_expand(gf, surf);
        if (r_proj) ggml_build_forward_expand(gf, r_proj);
        p->runner.alloc_graph(gf);
        ggml_backend_tensor_set(t_x, tok_emb.data(), 0, tok_emb.size() * sizeof(float));
        ggml_backend_tensor_set(t_bag, surf_bag.data(), 0, surf_bag.size() * sizeof(float));
        if (t_wsum) ggml_backend_tensor_set(t_wsum, word_sum.data(), 0, word_sum.size() * sizeof(float));
        if (t_ridx) {
            std::vector<int32_t> ridx_i32(reading_positions, reading_positions + N);
            ggml_backend_tensor_set(t_ridx, ridx_i32.data(), 0, ridx_i32.size() * sizeof(int32_t));
        }
        p->runner.compute_graph(gf);

        p->lower_x.resize((size_t)T * D);
        ggml_backend_tensor_get(x, p->lower_x.data(), 0, p->lower_x.size() * sizeof(float));
        ggml_backend_tensor_get(surf, surf_out.data(), 0, surf_out.size() * sizeof(float));
        if (r_proj) {
            rproj_host.resize((size_t)N * 3 * D);
            ggml_backend_tensor_get(r_proj, rproj_host.data(), 0, rproj_host.size() * sizeof(float));
        }
        ggml_free(ctx);
    }

    // 3. Assemble per-edge features [E, D] = surf[surface_idx] + categorical[5] + history[7] + style[axes]
    p->lower_edge_feat.resize((size_t)E * D);
    const int32_t axes = std::min(p->cfg.style_axes, (int32_t)style_width);
    const bool use_style = (style != nullptr && axes > 0);
    const bool use_hist = (history != nullptr && p->cfg.has_history && history_width == 7);
    parallel_for_chunks(E, 64, [&](int32_t e0, int32_t e1) {
        for (int32_t e = e0; e < e1; ++e) {
            float * dst = p->lower_edge_feat.data() + (size_t)e * D;
            const float * sr = surf_out.data() + (size_t)edge_surface_idx[e] * D;
            std::memcpy(dst, sr, (size_t)D * sizeof(float));
            for (int f = 0; f < 5; ++f) {
                int32_t idx = std::min((int32_t)edge_features[(size_t)e * feat_width + 2 + f], p->feat_rows[f] - 1);
                const float * fr = p->feat_tables[f].data() + (size_t)idx * D;
                for (int32_t c = 0; c < D; ++c) dst[c] += fr[c];
            }
            if (use_hist) {
                for (int h = 0; h < 7; ++h) {
                    uint8_t b = history[(size_t)e * 7 + h];
                    if (b != 0) {
                        int32_t idx = std::min((int32_t)b, p->history_rows[h] - 1);
                        const float * hr = p->history_tables[h].data() + (size_t)idx * D;
                        for (int32_t c = 0; c < D; ++c) dst[c] += hr[c];
                    }
                }
            }
            if (use_style) {
                for (int a = 0; a < axes; ++a) {
                    uint8_t b = style[(size_t)e * style_width + a];
                    if (b != 0) {
                        int32_t idx = std::min((int32_t)b, 4);
                        const float * str = p->style_tables[a].data() + (size_t)idx * D;
                        for (int32_t c = 0; c < D; ++c) dst[c] += str[c];
                    }
                }
            }
        }
    });

    // 4. If self-conditioned & intermediate outputs requested: compute inter_head (r_proj already computed in step 2!)
    if (want_inter) {
        if (p->direct_cpu) {
            const size_t ed = (size_t)E * D;
            if (p->scratch_q.size() < ed) p->scratch_q.resize(ed);
            compute_span_plus_feat_cpu(p->scratch_psum, rproj_host.data(), N, p->inter_span_proj_b_host.data(),
                                       p->last_edge_starts.data(), p->last_edge_ends.data(),
                                       p->lower_edge_feat.data(), E, D, p->scratch_q.data(),
                                       (const float *)p->inter_edge_norm.w->data,
                                       (const float *)p->inter_edge_norm.b->data);
            direct_scores_head(p, p->scratch_q.data(), E, D, p->cfg.rank, p->inter_scores, out_phi, out_left, out_right);
        } else
        {
            auto & summed = p->scratch_q;
            summed.resize((size_t)E * D);
            compute_span_plus_feat_cpu(p->scratch_psum, rproj_host.data(), N, p->inter_span_proj_b_host.data(),
                                       p->last_edge_starts.data(), p->last_edge_ends.data(),
                                       p->lower_edge_feat.data(), E, D, summed.data());

            // Fused inter_edge_norm + inter_scores in ONE graph (1 sync instead of 2)
            ggml_init_params sgp{ggml_tensor_overhead() * 96 + ggml_graph_overhead(), nullptr, true};
            ggml_context * sctx = ggml_init(sgp);
            ggml_tensor * t_sum = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, D, E);
            ggml_tensor * q = layer_norm(sctx, t_sum, p->inter_edge_norm.w, p->inter_edge_norm.b);
            auto head = build_score_head(sctx, q, p->inter_scores);
            auto * sgf = score_graph(sctx, head);
            p->runner.alloc_graph(sgf);
            ggml_backend_tensor_set(t_sum, summed.data(), 0, summed.size() * sizeof(float));
            p->runner.compute_graph(sgf);
            read_score_head(p, head, E, out_phi, out_left, out_right);
            ggml_free(sctx);
        }
    }
    return 0;
}

int32_t mg_pruner_upper(
    MgPruner * p,
    const float * coverage,
    const int32_t * stack_indices,
    const uint8_t * stack_rel,
    const float * stack_log_m,
    size_t stack_k,
    float * out_phi, float * out_left, float * out_right
) {
    if (!p || !out_phi || !out_left || !out_right) return -1;
    const int32_t D = p->cfg.d_model;
    const int32_t T = (int32_t)p->last_tokens;
    const int32_t N = (int32_t)p->last_reading;
    const int32_t E = (int32_t)p->last_edges;
    const bool gpu_f32 = !p->runner.is_cpu;

    // 1. Apply self-conditioning feedback into lower_x if coverage is provided.
    //    Linearity identity: sum_e cov[pos, e] * (W_cond @ ef[e] + b_cond)
    //                      = W_cond @ (sum_e cov[pos, e] * ef[e]) + (sum_e cov[pos, e]) * b_cond!
    //    This replaces an [E=1220, D] x [D, D] GEMM with an [N=15, D] x [D, D] GEMM (~80x less compute, 100% exact!).
    auto & x_in = p->scratch_x;
    x_in = p->lower_x;
    if (coverage && !p->cond_proj_w_host.empty()) {
        std::vector<float> agg_ef((size_t)N * D, 0.0f);
        std::vector<float> cov_sum((size_t)N, 0.0f);
        for (int32_t pos = 0; pos < N; ++pos) {
            float * adst = agg_ef.data() + (size_t)pos * D;
            const float * cov_row = coverage + (size_t)pos * E;
            float csum = 0.0f;
            for (int32_t e = 0; e < E; ++e) {
                float m = cov_row[e];
                if (m > 0.0f) {
                    csum += m;
                    const float * ef = p->lower_edge_feat.data() + (size_t)e * D;
                    for (int32_t c = 0; c < D; ++c) adst[c] += m * ef[c];
                }
            }
            cov_sum[pos] = csum;
        }
        std::vector<float> projected((size_t)N * D, 0.0f);
        mitsume_cpu::cpu_sgemm_nt(N, D, D, 1.0f, agg_ef.data(), D, p->cond_proj_w_host.data(), D, 0.0f, projected.data(), D);
        for (int32_t pos = 0; pos < N; ++pos) {
            uint32_t tok = p->last_reading_pos[pos];
            if (tok >= (uint32_t)T) continue;
            float * dst = x_in.data() + (size_t)tok * D;
            const float * prow = projected.data() + (size_t)pos * D;
            const float cs = cov_sum[pos];
            for (int32_t c = 0; c < D; ++c) {
                dst[c] += prow[c] + cs * p->cond_proj_b_host[c];
            }
        }
    }

    // 2. Run upper encoder layers -> enc_norm -> span_proj(reading)
    const int32_t start_layer = (p->cfg.self_cond && p->cfg.inter_layer > 0) ? p->cfg.inter_layer : 0;
    auto & mem_host = p->scratch_mem;
    mem_host.resize((size_t)T * D);
    auto & rproj_host = p->scratch_proj;
    rproj_host.resize((size_t)N * 3 * D);

    if (p->direct_cpu) {
        for (int32_t i = start_layer; i < p->cfg.layers; ++i) {
            direct_enc_layer(p, x_in, T, D, p->enc_layers[i], p->cfg.heads);
        }
        direct_layernorm(x_in.data(), T, D, p->enc_norm, mem_host.data());
        auto & reading = p->scratch_reading;
        reading.resize((size_t)N * D);
        for (int32_t r = 0; r < N; ++r) {
            uint32_t pos = p->last_reading_pos[r];
            std::memcpy(reading.data() + (size_t)r * D, mem_host.data() + (size_t)pos * D, (size_t)D * sizeof(float));
        }
        direct_linear(p, reading.data(), N, D, p->span_proj.w, nullptr, rproj_host.data(), 0.0f);

        // 3. Edge query q0 = edge_norm(span + edge_feat) for ALL E edges (100% lossless!)
        const size_t ed = (size_t)E * D;
        if (p->scratch_q.size() < ed) p->scratch_q.resize(ed);
        float * q0 = p->scratch_q.data();
        compute_span_plus_feat_cpu(p->scratch_psum, rproj_host.data(), N, p->span_proj_b_host.data(),
                                   p->last_edge_starts.data(), p->last_edge_ends.data(),
                                   p->lower_edge_feat.data(), E, D, q0,
                                   p->edge_norm_w_host.data(), p->edge_norm_b_host.data());

        // 4. Edge stack (direct CPU GEMM, zero ggml graph overhead)
        if (p->cfg.has_edge_stack && stack_indices && stack_rel && stack_log_m && stack_k > 0 && E > 0) {
            const int32_t K = (int32_t)stack_k;
            auto & cur = p->scratch_stack;
            cur.resize((size_t)K * D);
            for (int32_t i = 0; i < K; ++i) {
                std::memcpy(cur.data() + (size_t)i * D, q0 + (size_t)stack_indices[i] * D, (size_t)D * sizeof(float));
            }
            auto & mem_n = p->scratch_stack_mem;
            mem_n.resize((size_t)T * D);
            direct_layernorm(mem_host.data(), T, D, p->stack_mem_norm, mem_n.data());

            const int32_t H = p->cfg.stack_heads;
            auto & bias = p->scratch_bias;
            bias.resize((size_t)H * K * K);
            auto & tmp_norm = p->scratch_stack_norm;
            tmp_norm.resize((size_t)K * D);
            for (int32_t l = 0; l < p->cfg.stack_layers; ++l) {
                const auto & sl = p->stack_layers[l];
                stack_bias(sl, H, K, stack_rel, stack_log_m, bias.data());
                direct_layernorm(cur.data(), K, D, sl.norm1, tmp_norm.data());
                direct_mha_self(p, tmp_norm.data(), K, D, sl.self_attn, H, bias.data(), cur.data(), 1.0f);
                direct_layernorm(cur.data(), K, D, sl.norm2, tmp_norm.data());
                direct_mha_cross(p, tmp_norm.data(), K, mem_n.data(), T, D, sl.cross_attn, H, cur.data(), 1.0f);
                direct_layernorm(cur.data(), K, D, sl.norm3, tmp_norm.data());
                direct_ffn(p, tmp_norm.data(), K, D, sl.fc1, sl.fc2, cur.data(), 1.0f);
            }
            for (int32_t i = 0; i < K; ++i) {
                std::memcpy(q0 + (size_t)stack_indices[i] * D, cur.data() + (size_t)i * D, (size_t)D * sizeof(float));
            }
        }

        // 5. Final unary + factor head (all E edges, 100% lossless!)
        direct_scores_head(p, q0, E, D, p->cfg.rank, p->final_scores, out_phi, out_left, out_right);
        return 0;
    }

    ggml_init_params gp{ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * x = t_x;
    for (int32_t i = start_layer; i < p->cfg.layers; ++i) {
        x = run_encoder_layer(ctx, x, p->enc_layers[i], p->cfg.heads, gpu_f32, p->runner.is_metal);
    }
    ggml_tensor * mem = layer_norm(ctx, x, p->enc_norm.w, p->enc_norm.b);
    ggml_tensor * t_ridx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_tensor * reading = ggml_get_rows(ctx, mem, t_ridx);
    ggml_tensor * r_proj = linear(ctx, reading, p->span_proj.w, nullptr, gpu_f32); // [3*D, N]

    ggml_set_output(mem);
    ggml_set_output(r_proj);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mem);
    ggml_build_forward_expand(gf, r_proj);
    p->runner.alloc_graph(gf);
    ggml_backend_tensor_set(t_x, x_in.data(), 0, x_in.size() * sizeof(float));
    std::vector<int32_t> ridx_i32(p->last_reading_pos.begin(), p->last_reading_pos.end());
    ggml_backend_tensor_set(t_ridx, ridx_i32.data(), 0, ridx_i32.size() * sizeof(int32_t));
    p->runner.compute_graph(gf);

    ggml_backend_tensor_get(mem, mem_host.data(), 0, mem_host.size() * sizeof(float));
    ggml_backend_tensor_get(r_proj, rproj_host.data(), 0, rproj_host.size() * sizeof(float));
    ggml_free(ctx);

    // 3. Edge query q0 = edge_norm(span + edge_feat) for ALL E edges (lossless)
    auto & q0 = p->scratch_q;
    q0.resize((size_t)E * D);
    compute_span_plus_feat_cpu(p->scratch_psum, rproj_host.data(), N, p->span_proj_b_host.data(),
                               p->last_edge_starts.data(), p->last_edge_ends.data(),
                               p->lower_edge_feat.data(), E, D, q0.data(),
                               p->edge_norm_w_host.data(), p->edge_norm_b_host.data());

    // 4. Edge stack (using precomputed Rust EdgeStackPlan: indices [K], rel [K*K], log_m [K])
    if (p->cfg.has_edge_stack && stack_indices && stack_rel && stack_log_m && stack_k > 0 && E > 0) {
        const int32_t K = (int32_t)stack_k;
        auto & q_sel = p->scratch_stack;
        if (!p->runner.is_metal) {
            q_sel.resize((size_t)K * D);
            for (int32_t i = 0; i < K; ++i) {
                std::memcpy(q_sel.data() + (size_t)i * D, q0.data() + (size_t)stack_indices[i] * D, (size_t)D * sizeof(float));
            }
        }

        const int32_t H = p->cfg.stack_heads;
        const size_t bias_size = (size_t)H * K * K;
        auto & layer_biases = p->scratch_bias;
        layer_biases.resize(p->cfg.stack_layers * bias_size);
        for (int32_t l = 0; l < p->cfg.stack_layers; ++l) {
            stack_bias(p->stack_layers[l], H, K, stack_rel, stack_log_m, layer_biases.data() + l * bias_size);
        }

        ggml_init_params stp{ggml_tensor_overhead() * (96 * p->cfg.stack_layers + 96) + ggml_graph_overhead(), nullptr, true};
        ggml_context * stctx = ggml_init(stp);
        // EdgeStackPlan selects distinct indices. Keep the full set of edge
        // queries on Metal through gather, stack, scatter and both final heads.
        auto * t_q0 = p->runner.is_metal ? ggml_new_tensor_2d(stctx, GGML_TYPE_F32, D, E) : nullptr;
        auto * t_idx = t_q0 ? ggml_new_tensor_1d(stctx, GGML_TYPE_I32, K) : nullptr;
        auto * t_qsel = t_q0 ? ggml_get_rows(stctx, t_q0, t_idx) : ggml_new_tensor_2d(stctx, GGML_TYPE_F32, D, K);
        ggml_tensor * t_mem = ggml_new_tensor_2d(stctx, GGML_TYPE_F32, D, T);
        ggml_tensor * mem_n = layer_norm(stctx, t_mem, p->stack_mem_norm.w, p->stack_mem_norm.b);
        std::vector<ggml_tensor *> t_biases(p->cfg.stack_layers);
        ggml_tensor * cur = t_qsel;
        for (int32_t l = 0; l < p->cfg.stack_layers; ++l) {
            const auto & sl = p->stack_layers[l];
            t_biases[l] = ggml_new_tensor_3d(stctx, GGML_TYPE_F32, K, K, H);
            ggml_tensor * h1 = layer_norm(stctx, cur, sl.norm1.w, sl.norm1.b);
            cur = ggml_add(stctx, cur, run_mha_self(stctx, h1, sl.self_attn, H, t_biases[l], gpu_f32, p->runner.is_metal));
            ggml_tensor * h2 = layer_norm(stctx, cur, sl.norm2.w, sl.norm2.b);
            cur = ggml_add(stctx, cur, run_mha_cross(stctx, h2, mem_n, sl.cross_attn, H, gpu_f32, p->runner.is_metal));
            ggml_tensor * h3 = layer_norm(stctx, cur, sl.norm3.w, sl.norm3.b);
            cur = ggml_add(stctx, cur, run_ffn(stctx, h3, sl.fc1, sl.fc2, gpu_f32));
        }
        ScoreHead head{};
        ggml_cgraph * stgf;
        if (t_q0) {
            head = build_score_head(stctx, ggml_set_rows(stctx, t_q0, cur, t_idx), p->final_scores);
            stgf = score_graph(stctx, head);
        } else {
            stgf = ggml_new_graph(stctx);
            ggml_build_forward_expand(stgf, cur);
        }
        p->runner.alloc_graph(stgf);
        if (t_q0) {
            ggml_backend_tensor_set(t_q0, q0.data(), 0, q0.size() * sizeof(float));
            ggml_backend_tensor_set(t_idx, stack_indices, 0, (size_t)K * sizeof(int32_t));
        } else {
            ggml_backend_tensor_set(t_qsel, q_sel.data(), 0, q_sel.size() * sizeof(float));
        }
        ggml_backend_tensor_set(t_mem, mem_host.data(), 0, mem_host.size() * sizeof(float));
        for (int32_t l = 0; l < p->cfg.stack_layers; ++l) {
            ggml_backend_tensor_set(t_biases[l], layer_biases.data() + l * bias_size, 0, bias_size * sizeof(float));
        }
        p->runner.compute_graph(stgf);
        if (t_q0) {
            read_score_head(p, head, E, out_phi, out_left, out_right);
            ggml_free(stctx);
            return 0;
        }
        ggml_backend_tensor_get(cur, q_sel.data(), 0, q_sel.size() * sizeof(float));
        ggml_free(stctx);

        for (int32_t i = 0; i < K; ++i) {
            std::memcpy(q0.data() + (size_t)stack_indices[i] * D, q_sel.data() + (size_t)i * D, (size_t)D * sizeof(float));
        }
    }

    // 5. Final unary + factor head
    ggml_init_params hp{ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
    auto * hctx = ggml_init(hp);
    auto * t_q = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, D, E);
    auto head = build_score_head(hctx, t_q, p->final_scores);
    auto * hgf = score_graph(hctx, head);
    p->runner.alloc_graph(hgf);
    ggml_backend_tensor_set(t_q, q0.data(), 0, q0.size() * sizeof(float));
    p->runner.compute_graph(hgf);
    read_score_head(p, head, E, out_phi, out_left, out_right);
    ggml_free(hctx);
    return 0;
}

} // extern "C"
