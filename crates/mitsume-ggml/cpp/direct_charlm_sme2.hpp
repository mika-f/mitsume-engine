#pragma once

#include "ggml_common.hpp"

#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64)) && defined(MITSUME_GGML_USE_KLEIDIAI)
#define MITSUME_HAVE_SME2_KAI 1
#include "kai/ukernels/matmul/matmul_clamp_fp32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa.h"
#include "kai/ukernels/matmul/pack/kai_lhs_pack_bf16p2vlx2_f32_sme2.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme.h"
#endif

#include <cfloat>
#include <unordered_map>

namespace mitsume_ggml {

struct DirectMatScratch {
    std::vector<uint8_t> lhs_sme2;
    mitsume_cpu::AlignedVec<mitsume_cpu::ActBlockQ8> act_q8;
};

struct Sme2PackedWeight {
    enum class Kind { Sme2Bf16, Int8Q8, PackedF16, PackedF32 };
    Kind kind = Kind::PackedF16;
    size_t N = 0;
    size_t K = 0;
#ifdef MITSUME_HAVE_SME2_KAI
    size_t mr = 0, nr = 0, kr = 0, sr = 0;
    std::vector<uint8_t> rhs_packed;
#endif
    mitsume_cpu::PackedInt8Mat int8_mat;
    mitsume_cpu::PackedF16Mat f16_mat;
    mitsume_cpu::PackedF32Mat f32_mat;

    /// Pack a PyTorch row-major `[N, K]` F32 weight matrix into the fastest native CPU format:
    /// - Apple M4+: KleidiAI SME2 BF16 MOPA
    /// - Lossless FP16 (`!use_int8`): pre-packed 6x16 F16 (F16C+AVX2+FMA) or F32 fallback (exact parity with Metal FP16)
    /// - Explicit INT8 (`use_int8`): block-64 symmetric INT8 (AVX-512 VNNI / AVX-VNNI / AVX2+FMA / NEON)
    void pack_nxk_f32(const float * w_nxk, size_t n, size_t k, bool use_sme2 = false, bool use_int8 = false) {
        N = n;
        K = k;
#ifdef MITSUME_HAVE_SME2_KAI
        if (use_sme2) {
            std::vector<float> zero_bias(N, 0.0f);
            kind = Kind::Sme2Bf16;
            mr = kai_get_mr_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa();
            nr = kai_get_nr_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa();
            kr = kai_get_kr_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa();
            sr = kai_get_sr_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa();
            std::vector<float> w_kxn(K * N);
            parallel_for_chunks((int32_t)K, 64, [&](int32_t k0, int32_t k1) {
                for (int32_t c = k0; c < k1; ++c) {
                    float * dst = w_kxn.data() + (size_t)c * N;
                    for (size_t r = 0; r < N; ++r) {
                        dst[r] = w_nxk[r * K + (size_t)c];
                    }
                }
            });
            rhs_packed.resize(kai_get_rhs_packed_size_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme(N, K));
            kai_run_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme(
                1, N, K, nr, kr, sr, N * sizeof(float),
                w_kxn.data(), zero_bias.data(), nullptr, rhs_packed.data(), 0, nullptr);
            return;
        }
#else
        (void)use_sme2;
#endif
        if (use_int8 && K % 64 == 0) {
            kind = Kind::Int8Q8;
            int8_mat.pack_nxk_f32(w_nxk, (int32_t)N, (int32_t)K);
        } else if (mitsume_cpu::cpu_features().f16c) {
            kind = Kind::PackedF16;
            f16_mat.pack_nxk_f32(w_nxk, (int32_t)N, (int32_t)K);
        } else {
            kind = Kind::PackedF32;
            f32_mat.pack_nxk_f32(w_nxk, (int32_t)N, (int32_t)K);
        }
    }

    /// Execute `out [M, N] = x [M, K] @ W^T` (or `out += ...` when `beta == 1.0f` on non-SME2 paths).
    void matmul(const float * x, size_t M, float * out, DirectMatScratch & scratch, float beta = 0.0f) const {
        if (M == 0) return;
#ifdef MITSUME_HAVE_SME2_KAI
        if (kind == Kind::Sme2Bf16) {
            const size_t lsz = kai_get_lhs_packed_size_lhs_pack_bf16p2vlx2_f32_sme2(M, K, mr, kr, sr);
            if (scratch.lhs_sme2.size() < lsz) scratch.lhs_sme2.resize(lsz);
            kai_run_lhs_pack_bf16p2vlx2_f32_sme2(M, K, mr, kr, sr, 0, x, K * sizeof(float), scratch.lhs_sme2.data());
            kai_run_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa(
                M, N, K, scratch.lhs_sme2.data(), rhs_packed.data(), out,
                N * sizeof(float), sizeof(float), -FLT_MAX, FLT_MAX);
            return;
        }
#endif
        if (kind == Kind::Int8Q8) {
            mitsume_cpu::quantize_rows_q8(x, (int32_t)M, (int32_t)K, scratch.act_q8);
            int8_mat.matmul_q8(scratch.act_q8.data(), (int32_t)M, beta, out, (int32_t)N);
        } else if (kind == Kind::PackedF16) {
            f16_mat.matmul(x, (int32_t)M, nullptr, beta, out, (int32_t)N);
        } else {
            f32_mat.matmul(x, (int32_t)M, nullptr, beta, out, (int32_t)N);
        }
    }
};

struct DirectLMBlock {
    int32_t ffn_dim = 0;
    std::vector<float> ln1_w, ln1_b;
    std::vector<float> ln2_w, ln2_b;
    Sme2PackedWeight qkv;
    Sme2PackedWeight proj;
    Sme2PackedWeight fc1;
    Sme2PackedWeight fc2;
};

/// Direct CPU CharLM executor: zero ggml graph/scheduler/barrier/cont-copy overhead,
/// fused LayerNorm + precomputed NeoX RoPE + zero-copy strided Attention + KleidiAI SME2 BF16 / SIMD INT8 GEMM.
struct DirectSme2CharLM {
    MgCharLMConfig cfg{};
    int32_t emb_rows = 0;
    int32_t emb_dim = 0;
    int32_t out_vocab = 0;
    int32_t kv_heads = 0;
    int32_t max_ffn = 0;
    bool use_rmsnorm = false;
    bool is_swiglu = false;
    std::string backend_label;

    std::vector<float> emb_f32;       // [emb_rows, emb_dim]
    std::vector<float> emb_proj_f32;  // [D, emb_dim] when emb_dim != D (empty otherwise)
    std::vector<float> norm_w, norm_b;
    Sme2PackedWeight emb_proj_out;    // [emb_dim, D] when emb_dim != D
    Sme2PackedWeight emb_head;        // [out_vocab, emb_dim]
    std::vector<DirectLMBlock> blocks;

    // Precomputed NeoX RoPE cos/sin tables [1024, hd/2]
    int32_t max_rope_pos = 1024;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    // KV & state caches (layout [H, len, hd] F32)
    std::vector<int32_t> cached_prefix_ids;
    std::vector<std::vector<float>> prefix_k;
    std::vector<std::vector<float>> prefix_v;
    std::vector<float> prefix_last; // [D]

    int32_t cached_dag_len = 0;
    std::vector<std::vector<float>> dag_k;
    std::vector<std::vector<float>> dag_v;
    std::vector<float> dag_norm; // [M, D]
    // Lossless Exact-DAG Trie index: maps ((parent_dag_idx + 1) << 32 | tok) -> dag_idx
    // for every DAG node whose attention mask is 100% identical to exact causal prefix-trie attention.
    std::unordered_map<uint64_t, int32_t> exact_dag_trie;
    std::vector<std::vector<float>> full_k_scratch;
    std::vector<std::vector<float>> full_v_scratch;

    // Reusable scratch buffers (zero per-call malloc/zero-init)
    DirectMatScratch lhs_scratch;
    bool use_sme2 = false;
    std::vector<float> x_buf;
    std::vector<float> norm_buf;
    std::vector<float> qkv_buf;
    std::vector<float> attn_buf;
    std::vector<float> tmp_d_buf;
    std::vector<float> hid_buf;
    std::vector<float> hid2_buf;
    std::vector<float> scores_buf;
    std::vector<float> k_full_buf;
    std::vector<float> v_full_buf;
    std::vector<float> u_states_buf;
    std::vector<float> emb_tmp_buf;
    std::vector<float> u_low_buf;
    std::vector<float> logits_buf;

    bool init(const MgCharLMConfig & c, const TensorMap & tmap, std::string & err) {
        cfg = c;
        const int32_t D = cfg.d_model;
        const int32_t H = cfg.heads;
        const int32_t hd = D / H;
        const int32_t L = cfg.layers;

        // Apple M4+: KleidiAI BF16 SME2 MOPA; Intel/AMD x86_64 & non-SME2 ARM64: lossless F16C/F32 by default,
        // or block-64 INT8 (with lossless output head) when MG_QUANT_Q8_0 is explicitly selected.
#ifdef MITSUME_HAVE_SME2_KAI
        use_sme2 = has_arm_sme2();
#else
        use_sme2 = false;
#endif
        const bool use_int8 = (!use_sme2 && cfg.quant_mode == MG_QUANT_Q8_0);
        if (use_sme2) {
            backend_label = "direct-sme2(bf16)";
        } else if (use_int8) {
            backend_label = std::string("direct-cpu(") + mitsume_cpu::PackedInt8Mat::isa_label() + ",int8)";
        } else if (mitsume_cpu::cpu_features().f16c) {
            backend_label = "direct-cpu(avx2-f16c,f16)";
        } else {
            backend_label = "direct-cpu(f32)";
        }

        auto get_req = [&](const std::string & name) -> const MgTensorView * {
            auto it = tmap.find(name);
            if (it == tmap.end()) {
                err = "charlm missing tensor: " + name;
                return nullptr;
            }
            return &it->second;
        };

        const MgTensorView * v_nw = get_req("norm.weight");
        if (!v_nw) return false;
        if (!load_charlm_emb_f32(tmap, D, emb_f32, emb_rows, emb_dim, err)) return false;

        kv_heads = (cfg.kv_heads > 0 ? cfg.kv_heads : H);
        if (H % kv_heads != 0) {
            err = "charlm heads not divisible by kv_heads";
            return false;
        }
        use_rmsnorm = (tmap.find("norm.bias") == tmap.end());
        is_swiglu = (tmap.find("blocks.0.fc_gate.weight") != tmap.end() ||
                     tmap.find("ffns.0.fc_gate.weight") != tmap.end());

        out_vocab = std::min(emb_rows, cfg.output_vocab_size);
        norm_w = view_to_f32(*v_nw);
        if (!use_rmsnorm) {
            const MgTensorView * v_nb = get_req("norm.bias");
            if (!v_nb) return false;
            norm_b = view_to_f32(*v_nb);
        } else {
            norm_b.clear();
        }

        if (emb_dim != D) {
            if (!load_matrix_f32(tmap, "emb_proj", (int64_t)D, (int64_t)emb_dim, emb_proj_f32, err)) return false;
            std::vector<float> ep_t((size_t)emb_dim * D);
            for (int32_t d = 0; d < D; ++d) {
                for (int32_t e = 0; e < emb_dim; ++e) {
                    ep_t[(size_t)e * D + d] = emb_proj_f32[(size_t)d * emb_dim + e];
                }
            }
            emb_proj_out.pack_nxk_f32(ep_t.data(), (size_t)emb_dim, (size_t)D, use_sme2, false);
        }

        // Precompute RoPE cos/sin table
        const int32_t half = hd / 2;
        rope_cos.resize((size_t)max_rope_pos * half);
        rope_sin.resize((size_t)max_rope_pos * half);
        for (int32_t i = 0; i < half; ++i) {
            double freq = std::pow(10000.0, -2.0 * (double)i / (double)hd);
            for (int32_t p = 0; p < max_rope_pos; ++p) {
                double ang = (double)p * freq;
                rope_cos[(size_t)p * half + i] = (float)std::cos(ang);
                rope_sin[(size_t)p * half + i] = (float)std::sin(ang);
            }
        }

        // Pack all layer weights + output vocab head ([out_vocab, emb_dim], always lossless F16/F32/BF16)
        emb_head.pack_nxk_f32(emb_f32.data(), (size_t)out_vocab, (size_t)emb_dim, use_sme2, false);

        const int32_t F_default = cfg.ffn;
        const int32_t qkv_out = (H + 2 * kv_heads) * hd;
        max_ffn = 0;
        blocks.resize(L);
        for (int32_t l = 0; l < L; ++l) {
            auto & blk = blocks[l];
            std::vector<float> w_qkv, w_prj, w_fc_gate, w_fc1, w_fc2;
            int32_t F = F_default;
            if (!load_charlm_layer_f32(tmap, l, D, qkv_out, F_default,
                                       cfg.layer_map_len > 0 ? cfg.layer_map : nullptr, cfg.layer_map_len,
                                       cfg.attn_map_len > 0 ? cfg.attn_map : nullptr, cfg.attn_map_len,
                                       cfg.ffn_map_len > 0 ? cfg.ffn_map : nullptr, cfg.ffn_map_len,
                                       use_rmsnorm, is_swiglu, F,
                                       blk.ln1_w, blk.ln1_b, blk.ln2_w, blk.ln2_b,
                                       w_qkv, w_prj, w_fc_gate, w_fc1, w_fc2, err)) {
                return false;
            }
            blk.ffn_dim = F;
            if (F > max_ffn) max_ffn = F;
            blk.qkv.pack_nxk_f32(w_qkv.data(), (size_t)qkv_out, (size_t)D, use_sme2, use_int8);
            blk.proj.pack_nxk_f32(w_prj.data(), (size_t)D, (size_t)D, use_sme2, use_int8);
            if (is_swiglu) {
                std::vector<float> w_gu((size_t)(2 * F) * D);
                std::memcpy(w_gu.data(), w_fc_gate.data(), w_fc_gate.size() * sizeof(float));
                std::memcpy(w_gu.data() + w_fc_gate.size(), w_fc1.data(), w_fc1.size() * sizeof(float));
                blk.fc1.pack_nxk_f32(w_gu.data(), (size_t)(2 * F), (size_t)D, use_sme2, use_int8);
            } else {
                blk.fc1.pack_nxk_f32(w_fc1.data(), (size_t)F, (size_t)D, use_sme2, use_int8);
            }
            blk.fc2.pack_nxk_f32(w_fc2.data(), (size_t)D, (size_t)F, use_sme2, use_int8);
        }
        return true;
    }

    void clear_cache() {
        cached_prefix_ids.clear();
        prefix_k.clear();
        prefix_v.clear();
        prefix_last.clear();
        cached_dag_len = 0;
        dag_k.clear();
        dag_v.clear();
        dag_norm.clear();
        exact_dag_trie.clear();
    }

    /// Identify DAG nodes whose attention mask over `[0..P+M)` is 100% identical to exact causal Prefix-Trie
    /// attention (all prefix cols == 0.0, self == 0.0, no fractional log-marginal biases, exact ancestor chain).
    void index_exact_dag_nodes(
        int32_t P, const int32_t * dag_toks, const int32_t * dag_pos, int32_t M,
        const float * mask_f32, int32_t row_offset, int32_t cols
    ) {
        exact_dag_trie.clear();
        if (!mask_f32 || M <= 0 || cols < P + M) return;
        std::vector<int32_t> depth((size_t)M, 0);
        std::vector<int32_t> parent_of((size_t)M, -1);
        std::vector<int32_t> seen_cols;
        seen_cols.reserve(32);
        exact_dag_trie.reserve((size_t)M * 2);

        for (int32_t m = 0; m < M; ++m) {
            const float * mrow = mask_f32 + (size_t)(row_offset + m) * cols;
            bool ok = (mrow[P + m] == 0.0f);
            for (int32_t j = 0; ok && j < P; ++j) {
                if (mrow[j] != 0.0f) ok = false;
            }
            for (int32_t j = P + m + 1; ok && j < P + M; ++j) {
                if (mrow[j] > -1e20f) ok = false;
            }
            if (!ok) continue;

            seen_cols.clear();
            for (int32_t j = 0; j < m; ++j) {
                float mv = mrow[P + j];
                if (mv > -1e20f) {
                    if (mv != 0.0f) {
                        ok = false;
                        break;
                    }
                    seen_cols.push_back(j);
                }
            }
            if (!ok) continue;

            if (seen_cols.empty()) {
                if (dag_pos[m] == std::min(P, 1023)) {
                    depth[m] = 1;
                    parent_of[m] = -1;
                    uint64_t key = ((uint64_t)0 << 32) | (uint32_t)dag_toks[m];
                    exact_dag_trie.emplace(key, m);
                }
            } else {
                int32_t par = seen_cols.back();
                if (depth[par] > 0 && (int32_t)seen_cols.size() == depth[par] &&
                    dag_pos[m] == std::min(P + depth[par], 1023)) {
                    // Verify seen_cols matches exact ancestor chain of `par`
                    int32_t cur = par;
                    bool chain_ok = true;
                    for (int32_t k = (int32_t)seen_cols.size() - 1; k >= 0; --k) {
                        if (seen_cols[(size_t)k] != cur) {
                            chain_ok = false;
                            break;
                        }
                        cur = parent_of[cur];
                    }
                    if (chain_ok && cur == -1) {
                        depth[m] = depth[par] + 1;
                        parent_of[m] = par;
                        uint64_t key = ((uint64_t)(uint32_t)(par + 1) << 32) | (uint32_t)dag_toks[m];
                        exact_dag_trie.emplace(key, m);
                    }
                }
            }
        }
    }

    static inline void rmsnorm_row_f32(const float * x, int32_t D, const float * w, float * out) {
        float ss = 0.0f;
        for (int32_t i = 0; i < D; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / (float)D + 1e-6f);
        for (int32_t i = 0; i < D; ++i) out[i] = x[i] * inv * w[i];
    }

    static inline void add_and_rmsnorm_row_f32(float * x, const float * delta, int32_t D, const float * w, float * out) {
        float ss = 0.0f;
        for (int32_t i = 0; i < D; ++i) {
            float v = x[i] + delta[i];
            x[i] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / (float)D + 1e-6f);
        for (int32_t i = 0; i < D; ++i) out[i] = x[i] * inv * w[i];
    }

    static inline void layernorm_rows(const float * x, int32_t rows, int32_t D,
                                      const float * w, const float * b, float * out) {
        parallel_for_chunks(rows, 256, [&](int32_t r0, int32_t r1) {
            if (b) {
                for (int32_t r = r0; r < r1; ++r) {
                    layernorm_row_f32(x + (size_t)r * D, D, w, b, out + (size_t)r * D);
                }
            } else {
                for (int32_t r = r0; r < r1; ++r) {
                    rmsnorm_row_f32(x + (size_t)r * D, D, w, out + (size_t)r * D);
                }
            }
        });
    }

    inline void apply_rope_neox_inplace(float * vec, int32_t hd, int32_t pos_id) const {
        const int32_t half = hd / 2;
        const int32_t p = std::clamp(pos_id, 0, max_rope_pos - 1);
        const float * cs = rope_cos.data() + (size_t)p * half;
        const float * sn = rope_sin.data() + (size_t)p * half;
#if defined(__aarch64__) || defined(_M_ARM64)
        int32_t i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t x0 = vld1q_f32(vec + i);
            float32x4_t x1 = vld1q_f32(vec + i + half);
            float32x4_t c = vld1q_f32(cs + i);
            float32x4_t s = vld1q_f32(sn + i);
            vst1q_f32(vec + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(vec + i + half, vfmaq_f32(vmulq_f32(x0, s), x1, c));
        }
        for (; i < half; ++i) {
            float x0 = vec[i];
            float x1 = vec[i + half];
            vec[i] = x0 * cs[i] - x1 * sn[i];
            vec[i + half] = x0 * sn[i] + x1 * cs[i];
        }
#elif defined(__x86_64__) || defined(_M_X64)
        if (mitsume_cpu::cpu_features().avx2_fma) {
            mitsume_cpu::apply_rope_neox_avx2(vec, half, cs, sn);
            return;
        }
        for (int32_t i = 0; i < half; ++i) {
            float x0 = vec[i], x1 = vec[i + half];
            vec[i] = x0 * cs[i] - x1 * sn[i];
            vec[i + half] = x0 * sn[i] + x1 * cs[i];
        }
#else
        for (int32_t i = 0; i < half; ++i) {
            float x0 = vec[i], x1 = vec[i + half];
            vec[i] = x0 * cs[i] - x1 * sn[i];
            vec[i + half] = x0 * sn[i] + x1 * cs[i];
        }
#endif
    }

    static inline float exp_sub_max_inplace(float * arr, int32_t n, float m) {
#if defined(__aarch64__) || defined(_M_ARM64)
        float32x4_t vm = vdupq_n_f32(m);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int32_t k = 0;
        for (; k + 4 <= n; k += 4) {
            float32x4_t e = fast_expf_neg_neon(vsubq_f32(vld1q_f32(arr + k), vm));
            vst1q_f32(arr + k, e);
            vsum = vaddq_f32(vsum, e);
        }
        float sum = vaddvq_f32(vsum);
        for (; k < n; ++k) {
            float e = fast_expf_neg(arr[k] - m);
            arr[k] = e;
            sum += e;
        }
        return sum;
#elif defined(__x86_64__) || defined(_M_X64)
        if (mitsume_cpu::cpu_features().avx2_fma) {
            return exp_sub_max_inplace_avx2(arr, n, m);
        }
        float sum = 0.0f;
        for (int32_t k = 0; k < n; ++k) {
            float e = fast_expf_neg(arr[k] - m);
            arr[k] = e;
            sum += e;
        }
        return sum;
#else
        float sum = 0.0f;
        for (int32_t k = 0; k < n; ++k) {
            float e = fast_expf_neg(arr[k] - m);
            arr[k] = e;
            sum += e;
        }
        return sum;
#endif
    }

#if defined(__x86_64__) || defined(_M_X64)
    MITSUME_TARGET_AVX2 static inline float exp_sub_max_inplace_avx2(float * arr, int32_t n, float m) {
        const __m256 vm = _mm256_set1_ps(m);
        __m256 vsum = _mm256_setzero_ps();
        int32_t k = 0;
        for (; k + 8 <= n; k += 8) {
            __m256 e = mitsume_cpu::fast_expf_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(arr + k), vm));
            _mm256_storeu_ps(arr + k, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum = mitsume_cpu::hsum256_ps(vsum);
        for (; k < n; ++k) {
            float e = fast_expf_neg(arr[k] - m);
            arr[k] = e;
            sum += e;
        }
        return sum;
    }
#endif

    static inline void slice_kv_f32(const float * src, int32_t src_len, int32_t H, int32_t hd,
                                    int32_t start_t, int32_t count_t, std::vector<float> & dst) {
        dst.resize((size_t)H * count_t * hd);
        const size_t copy_floats = (size_t)count_t * hd;
        for (int32_t h = 0; h < H; ++h) {
            const float * sh = src + ((size_t)h * src_len + start_t) * hd;
            float * dh = dst.data() + (size_t)h * count_t * hd;
            std::memcpy(dh, sh, copy_floats * sizeof(float));
        }
    }

    static inline void concat_kv_f32(const float * a, int32_t a_len, int32_t a_stride_len,
                                     const float * b, int32_t b_len, int32_t H, int32_t hd,
                                     std::vector<float> & dst) {
        const int32_t tot = a_len + b_len;
        dst.resize((size_t)H * tot * hd);
        for (int32_t h = 0; h < H; ++h) {
            float * dh = dst.data() + (size_t)h * tot * hd;
            std::memcpy(dh, a + (size_t)h * a_stride_len * hd, (size_t)a_len * hd * sizeof(float));
            std::memcpy(dh + (size_t)a_len * hd, b + (size_t)h * b_len * hd, (size_t)b_len * hd * sizeof(float));
        }
    }

    /// Run all `L` Transformer layers in-place on `x_buf [T, D]` with optional KV cache inputs/outputs.
    void run_layers(
        const int32_t * ids, const int32_t * pos, int32_t T,
        const float * mask_f32, // [T, T_kv] or nullptr (causal)
        const std::vector<std::vector<float>> * pK, int32_t P,
        const std::vector<std::vector<float>> * pV,
        const std::vector<std::vector<float>> * dK, int32_t R, int32_t d_stride_len,
        const std::vector<std::vector<float>> * dV,
        std::vector<std::vector<float>> * out_k,
        std::vector<std::vector<float>> * out_v
    ) {
        const int32_t D = cfg.d_model;
        const int32_t H = cfg.heads;
        const int32_t KV = kv_heads;
        const int32_t kv_group = H / KV;
        const int32_t hd = D / H;
        const int32_t qkv_stride = (H + 2 * KV) * hd;
        const int32_t F_max = max_ffn > 0 ? max_ffn : cfg.ffn;
        const int32_t L = cfg.layers;
        const int32_t T_kv = P + R + T;
        const float attn_scale = 1.0f / std::sqrt((float)hd);
        const bool has_kv = (P > 0 || R > 0 || out_k != nullptr);

        // Ensure scratch capacity
        const size_t td = (size_t)T * D;
        if (x_buf.size() < td) x_buf.resize(td);
        if (norm_buf.size() < td) norm_buf.resize(td);
        if (qkv_buf.size() < (size_t)T * qkv_stride) qkv_buf.resize((size_t)T * qkv_stride);
        if (attn_buf.size() < td) attn_buf.resize(td);
        if (tmp_d_buf.size() < td) tmp_d_buf.resize(td);
        if (hid_buf.size() < (size_t)T * F_max) hid_buf.resize((size_t)T * F_max);
        if (is_swiglu && hid2_buf.size() < (size_t)T * 2 * F_max) hid2_buf.resize((size_t)T * 2 * F_max);
        if (scores_buf.size() < (size_t)H * T * T_kv) scores_buf.resize((size_t)H * T * T_kv);
        if (has_kv) {
            const size_t kv_sz = (size_t)KV * T_kv * hd;
            if (k_full_buf.size() < kv_sz) k_full_buf.resize(kv_sz);
            if (v_full_buf.size() < kv_sz) v_full_buf.resize(kv_sz);
        }
        if (out_k && out_v) {
            out_k->resize(L);
            out_v->resize(L);
        }

        // Token embedding lookup (direct copy or factorized emb_dim -> d_model projection)
        if (emb_dim == D) {
            for (int32_t t = 0; t < T; ++t) {
                int32_t tid = std::clamp(ids[t], 0, emb_rows - 1);
                std::memcpy(x_buf.data() + (size_t)t * D, emb_f32.data() + (size_t)tid * D, (size_t)D * sizeof(float));
            }
        } else {
            const size_t te = (size_t)T * emb_dim;
            if (emb_tmp_buf.size() < te) emb_tmp_buf.resize(te);
            for (int32_t t = 0; t < T; ++t) {
                int32_t tid = std::clamp(ids[t], 0, emb_rows - 1);
                std::memcpy(emb_tmp_buf.data() + (size_t)t * emb_dim,
                            emb_f32.data() + (size_t)tid * emb_dim, (size_t)emb_dim * sizeof(float));
            }
            mitsume_cpu::cpu_sgemm_nt(T, D, emb_dim, 1.0f, emb_tmp_buf.data(), emb_dim,
                                      emb_proj_f32.data(), emb_dim, 0.0f, x_buf.data(), D);
        }

        // Pre-index active (finite) mask columns ONCE for all L layers x H heads!
        // DAG & Prefix-Trie attention masks are ~75-85% -INFINITY, so skipping masked cols cuts Softmax work by 5x.
        std::vector<int32_t> mask_row_off;
        std::vector<int32_t> mask_col_idx;
        std::vector<float> mask_col_val;
        bool use_sparse_mask = false;
        if (mask_f32 && T_kv >= 16) {
            mask_row_off.resize((size_t)T + 1, 0);
            mask_col_idx.reserve((size_t)T * T_kv / 3);
            mask_col_val.reserve((size_t)T * T_kv / 3);
            for (int32_t t = 0; t < T; ++t) {
                const float * mrow = mask_f32 + (size_t)t * T_kv;
                for (int32_t j = 0; j < T_kv; ++j) {
                    float mv = mrow[j];
                    if (mv > -1e20f) {
                        mask_col_idx.push_back(j);
                        mask_col_val.push_back(mv);
                    }
                }
                mask_row_off[(size_t)t + 1] = (int32_t)mask_col_idx.size();
            }
            use_sparse_mask = (mask_col_idx.size() * 2 <= (size_t)T * (size_t)T_kv);
        }

        for (int32_t l = 0; l < L; ++l) {
            const auto & blk = blocks[l];

            // 1. LN1 / RMSNorm1 + QKV
            layernorm_rows(x_buf.data(), T, D, blk.ln1_w.data(), blk.ln1_b.empty() ? nullptr : blk.ln1_b.data(), norm_buf.data());
            blk.qkv.matmul(norm_buf.data(), (size_t)T, qkv_buf.data(), lhs_scratch);

            // 2. NeoX RoPE in-place on Q [H] and K [KV]
            for (int32_t t = 0; t < T; ++t) {
                const int32_t p = pos[t];
                float * row = qkv_buf.data() + (size_t)t * qkv_stride;
                for (int32_t h = 0; h < H; ++h) {
                    apply_rope_neox_inplace(row + (size_t)h * hd, hd, p);
                }
                for (int32_t kvh = 0; kvh < KV; ++kvh) {
                    apply_rope_neox_inplace(row + D + (size_t)kvh * hd, hd, p);
                }
            }

            // 3. Multi-Head / Grouped-Query Attention: QK^T -> mask + softmax -> PV
            if (!has_kv) {
                auto run_kq_h = [&](int32_t h0, int32_t h1) {
                    for (int32_t h = h0; h < h1; ++h) {
                        const int32_t kvh = h / kv_group;
                        const float * Qh = qkv_buf.data() + (size_t)h * hd;
                        const float * Kh = qkv_buf.data() + D + (size_t)kvh * hd;
                        float * Sh = scores_buf.data() + (size_t)h * T * T;
                        mitsume_cpu::cpu_sgemm_nt(T, T, hd, attn_scale, Qh, qkv_stride, Kh, qkv_stride, 0.0f, Sh, T);
                    }
                };
#if !defined(__APPLE__)
                if ((int64_t)T * T * hd >= 32768) {
                    mitsume_cpu::parallel_for_range(H, 2, run_kq_h, 1);
                } else
#endif
                {
                    run_kq_h(0, H);
                }
            } else {
                // Assemble contiguous per-KV-head K_full, V_full [KV, T_kv, hd]
                if (out_k && out_v) {
                    (*out_k)[l].resize((size_t)KV * T * hd);
                    (*out_v)[l].resize((size_t)KV * T * hd);
                }
                const size_t kv_cur_off = (size_t)(P + R) * hd;
                if (P > 0 && pK && pV) {
                    for (int32_t kvh = 0; kvh < KV; ++kvh) {
                        std::memcpy(k_full_buf.data() + (size_t)kvh * T_kv * hd, (*pK)[l].data() + (size_t)kvh * P * hd, (size_t)P * hd * sizeof(float));
                        std::memcpy(v_full_buf.data() + (size_t)kvh * T_kv * hd, (*pV)[l].data() + (size_t)kvh * P * hd, (size_t)P * hd * sizeof(float));
                    }
                }
                if (R > 0 && dK && dV) {
                    for (int32_t kvh = 0; kvh < KV; ++kvh) {
                        std::memcpy(k_full_buf.data() + ((size_t)kvh * T_kv + P) * hd, (*dK)[l].data() + (size_t)kvh * d_stride_len * hd, (size_t)R * hd * sizeof(float));
                        std::memcpy(v_full_buf.data() + ((size_t)kvh * T_kv + P) * hd, (*dV)[l].data() + (size_t)kvh * d_stride_len * hd, (size_t)R * hd * sizeof(float));
                    }
                }
                const int32_t kv_dim = KV * hd;
                for (int32_t t = 0; t < T; ++t) {
                    const float * krow = qkv_buf.data() + (size_t)t * qkv_stride + D;
                    const float * vrow = krow + kv_dim;
                    for (int32_t kvh = 0; kvh < KV; ++kvh) {
                        float * kh = k_full_buf.data() + (size_t)kvh * T_kv * hd + kv_cur_off + (size_t)t * hd;
                        float * vh = v_full_buf.data() + (size_t)kvh * T_kv * hd + kv_cur_off + (size_t)t * hd;
                        std::memcpy(kh, krow + (size_t)kvh * hd, (size_t)hd * sizeof(float));
                        std::memcpy(vh, vrow + (size_t)kvh * hd, (size_t)hd * sizeof(float));
                    }
                }
                if (out_k && out_v) {
                    for (int32_t kvh = 0; kvh < KV; ++kvh) {
                        std::memcpy((*out_k)[l].data() + (size_t)kvh * T * hd,
                                    k_full_buf.data() + (size_t)kvh * T_kv * hd + kv_cur_off,
                                    (size_t)T * hd * sizeof(float));
                        std::memcpy((*out_v)[l].data() + (size_t)kvh * T * hd,
                                    v_full_buf.data() + (size_t)kvh * T_kv * hd + kv_cur_off,
                                    (size_t)T * hd * sizeof(float));
                    }
                }
                auto run_kq_kv = [&](int32_t h0, int32_t h1) {
                    for (int32_t h = h0; h < h1; ++h) {
                        const int32_t kvh = h / kv_group;
                        const float * Qh = qkv_buf.data() + (size_t)h * hd;
                        const float * kh = k_full_buf.data() + (size_t)kvh * T_kv * hd;
                        float * Sh = scores_buf.data() + (size_t)h * T * T_kv;
                        mitsume_cpu::cpu_sgemm_nt(T, T_kv, hd, attn_scale, Qh, qkv_stride, kh, hd, 0.0f, Sh, T_kv);
                    }
                };
#if !defined(__APPLE__)
                if ((int64_t)T * T_kv * hd >= 32768) {
                    mitsume_cpu::parallel_for_range(H, 2, run_kq_kv, 1);
                } else
#endif
                {
                    run_kq_kv(0, H);
                }
            }

            // Mask + Softmax across all H * T rows (sparse CSR path skips ~80% -INFINITY DAG entries!)
            const int32_t total_rows = H * T;
            const int32_t kv_base = P + R;
            if (use_sparse_mask) {
                const int32_t * off_ptr = mask_row_off.data();
                const int32_t * col_ptr = mask_col_idx.data();
                const float * val_ptr = mask_col_val.data();
                const size_t total_nnz = (size_t)H * mask_col_idx.size();
                const int32_t min_par = (total_nnz >= 48000) ? 32 : (total_rows + 1);
                parallel_for_chunks(total_rows, min_par, [&](int32_t r0, int32_t r1) {
                    static thread_local std::vector<float> tmp_v;
                    for (int32_t hr = r0; hr < r1; ++hr) {
                        const int32_t t = hr % T;
                        const int32_t a0 = off_ptr[t];
                        const int32_t a1 = off_ptr[t + 1];
                        const int32_t cnt = a1 - a0;
                        float * row = scores_buf.data() + (size_t)hr * T_kv;
                        if (cnt <= 0) {
                            std::memset(row, 0, (size_t)T_kv * sizeof(float));
                            continue;
                        }
                        if ((int32_t)tmp_v.size() < cnt) tmp_v.resize((size_t)cnt);
                        float m = -INFINITY;
                        for (int32_t k = 0; k < cnt; ++k) {
                            float v = row[col_ptr[a0 + k]] + val_ptr[a0 + k];
                            tmp_v[k] = v;
                            if (v > m) m = v;
                        }
                        std::memset(row, 0, (size_t)T_kv * sizeof(float));
                        float sum = exp_sub_max_inplace(tmp_v.data(), cnt, m);
                        if (sum > 0.0f) {
                            float inv = 1.0f / sum;
                            for (int32_t idx = 0; idx < cnt; ++idx) {
                                row[col_ptr[a0 + idx]] = tmp_v[idx] * inv;
                            }
                        }
                    }
                });
            } else {
                const int32_t min_par = ((size_t)total_rows * (size_t)T_kv >= 65536) ? 32 : (total_rows + 1);
                parallel_for_chunks(total_rows, min_par, [&](int32_t r0, int32_t r1) {
                    for (int32_t hr = r0; hr < r1; ++hr) {
                        const int32_t t = hr % T;
                        float * row = scores_buf.data() + (size_t)hr * T_kv;
                        const int32_t limit = mask_f32 ? T_kv : (kv_base + t + 1);
                        float m = -INFINITY;
                        if (mask_f32) {
                            const float * mrow = mask_f32 + (size_t)t * T_kv;
                            for (int32_t j = 0; j < T_kv; ++j) {
                                float v = row[j] + mrow[j];
                                row[j] = v;
                                if (v > m) m = v;
                            }
                        } else {
                            for (int32_t j = 0; j < limit; ++j) {
                                if (row[j] > m) m = row[j];
                            }
                        }
                        if (!std::isfinite(m)) {
                            std::memset(row, 0, (size_t)T_kv * sizeof(float));
                            continue;
                        }
                        float sum = exp_sub_max_inplace(row, limit, m);
                        if (limit < T_kv) {
                            std::memset(row + limit, 0, (size_t)(T_kv - limit) * sizeof(float));
                        }
                        if (sum > 0.0f) {
                            float inv = 1.0f / sum;
                            for (int32_t j = 0; j < limit; ++j) row[j] *= inv;
                        }
                    }
                });
            }

            // PV -> attn_buf [T, D] (zero-copy direct head-strided write!)
            if (!has_kv) {
                const int32_t v_off = D + KV * hd;
                auto run_pv_h = [&](int32_t h0, int32_t h1) {
                    for (int32_t h = h0; h < h1; ++h) {
                        const int32_t kvh = h / kv_group;
                        const float * Sh = scores_buf.data() + (size_t)h * T * T;
                        const float * Vh = qkv_buf.data() + v_off + (size_t)kvh * hd;
                        mitsume_cpu::cpu_sgemm_nn(T, hd, T, 1.0f, Sh, T, Vh, qkv_stride, 0.0f, attn_buf.data() + (size_t)h * hd, D);
                    }
                };
#if !defined(__APPLE__)
                if ((int64_t)T * T * hd >= 32768) {
                    mitsume_cpu::parallel_for_range(H, 2, run_pv_h, 1);
                } else
#endif
                {
                    run_pv_h(0, H);
                }
            } else {
                auto run_pv_kv = [&](int32_t h0, int32_t h1) {
                    for (int32_t h = h0; h < h1; ++h) {
                        const int32_t kvh = h / kv_group;
                        const float * Sh = scores_buf.data() + (size_t)h * T * T_kv;
                        const float * Vh = v_full_buf.data() + (size_t)kvh * T_kv * hd;
                        mitsume_cpu::cpu_sgemm_nn(T, hd, T_kv, 1.0f, Sh, T_kv, Vh, hd, 0.0f, attn_buf.data() + (size_t)h * hd, D);
                    }
                };
#if !defined(__APPLE__)
                if ((int64_t)T * T_kv * hd >= 32768) {
                    mitsume_cpu::parallel_for_range(H, 2, run_pv_kv, 1);
                } else
#endif
                {
                    run_pv_kv(0, H);
                }
            }

            // 4. Out-proj + fused residual add & LN2 / RMSNorm2!
            blk.proj.matmul(attn_buf.data(), (size_t)T, tmp_d_buf.data(), lhs_scratch);
            const float * ln2_b_ptr = blk.ln2_b.empty() ? nullptr : blk.ln2_b.data();
            parallel_for_chunks(T, 256, [&](int32_t t0, int32_t t1) {
                if (ln2_b_ptr) {
                    for (int32_t t = t0; t < t1; ++t) {
                        add_and_layernorm_row_f32(x_buf.data() + (size_t)t * D, tmp_d_buf.data() + (size_t)t * D,
                                                  D, blk.ln2_w.data(), ln2_b_ptr, norm_buf.data() + (size_t)t * D);
                    }
                } else {
                    for (int32_t t = t0; t < t1; ++t) {
                        add_and_rmsnorm_row_f32(x_buf.data() + (size_t)t * D, tmp_d_buf.data() + (size_t)t * D,
                                                D, blk.ln2_w.data(), norm_buf.data() + (size_t)t * D);
                    }
                }
            });

            // 5. FFN: SwiGLU (fused gate+up matmul -> silu(g)*u) or standard GELU(erf), then fc2 + residual add
            const int32_t F = blk.ffn_dim;
            if (is_swiglu) {
                blk.fc1.matmul(norm_buf.data(), (size_t)T, hid2_buf.data(), lhs_scratch);
                auto run_swiglu = [&](int32_t t0, int32_t t1) {
                    for (int32_t t = t0; t < t1; ++t) {
                        const float * g = hid2_buf.data() + (size_t)t * (2 * F);
                        const float * u = g + F;
                        float * out = hid_buf.data() + (size_t)t * F;
                        for (int32_t j = 0; j < F; ++j) {
                            float gv = g[j];
                            out[j] = (gv / (1.0f + std::exp(-gv))) * u[j];
                        }
                    }
                };
                if ((size_t)T * (size_t)F >= 32768) {
                    parallel_for_chunks(T, 16, run_swiglu);
                } else {
                    run_swiglu(0, T);
                }
            } else {
                blk.fc1.matmul(norm_buf.data(), (size_t)T, hid_buf.data(), lhs_scratch);
                if ((size_t)T * (size_t)F >= 32768) {
                    parallel_for_chunks(T, 16, [&](int32_t t0, int32_t t1) {
                        fast_gelu_erf_f32(hid_buf.data() + (size_t)t0 * F, (size_t)(t1 - t0) * F);
                    });
                } else {
                    fast_gelu_erf_f32(hid_buf.data(), (size_t)T * F);
                }
            }
            if (use_sme2) {
                blk.fc2.matmul(hid_buf.data(), (size_t)T, tmp_d_buf.data(), lhs_scratch);
#if defined(__APPLE__)
                vDSP_vadd(x_buf.data(), 1, tmp_d_buf.data(), 1, x_buf.data(), 1, (vDSP_Length)td);
#else
                for (size_t i = 0; i < td; ++i) x_buf[i] += tmp_d_buf[i];
#endif
            } else {
                // Fused residual accumulate directly into x_buf (beta=1.0f -> skips tmp_d_buf write & read!)
                blk.fc2.matmul(hid_buf.data(), (size_t)T, x_buf.data(), lhs_scratch, 1.0f);
            }
        }
    }

    /// Project pre-normalized `u_states [U, D]` via `emb_head` (SME2) and compute exact log-probs.
    void project_and_gather(
        const float * u_states, int32_t U,
        const std::vector<int32_t> & local_rows, const int32_t * q_toks, size_t n_queries,
        float * out_logprobs
    ) {
        if (U == 0 || n_queries == 0) return;
        const size_t need = (size_t)U * out_vocab;
        if (logits_buf.size() < need) logits_buf.resize(need);
        if (emb_dim != cfg.d_model) {
            const size_t ul = (size_t)U * emb_dim;
            if (u_low_buf.size() < ul) u_low_buf.resize(ul);
            emb_proj_out.matmul(u_states, (size_t)U, u_low_buf.data(), lhs_scratch);
            emb_head.matmul(u_low_buf.data(), (size_t)U, logits_buf.data(), lhs_scratch);
        } else {
            emb_head.matmul(u_states, (size_t)U, logits_buf.data(), lhs_scratch);
        }

        std::vector<float> lse((size_t)U);
        row_logsumexp_f32(logits_buf.data(), U, out_vocab, out_vocab, lse.data());
        for (size_t i = 0; i < n_queries; ++i) {
            int32_t lr = local_rows[i];
            int32_t tok = q_toks[i];
            if (lr >= 0 && lr < U && tok >= 0 && tok < out_vocab) {
                out_logprobs[i] = logits_buf[(size_t)lr * out_vocab + tok] - lse[lr];
            } else {
                out_logprobs[i] = -30.0f;
            }
        }
    }

    static void dedup_rows(int32_t total_rows, const int32_t * q_rows, size_t n_queries,
                           std::vector<int32_t> & unique_rows, std::vector<int32_t> & local_rows) {
        std::vector<int32_t> row_to_local((size_t)total_rows, -1);
        unique_rows.clear();
        local_rows.resize(n_queries);
        for (size_t i = 0; i < n_queries; ++i) {
            int32_t r = q_rows[i];
            if (r < 0 || r >= total_rows) {
                local_rows[i] = -1;
                continue;
            }
            int32_t & slot = row_to_local[r];
            if (slot < 0) {
                slot = (int32_t)unique_rows.size();
                unique_rows.push_back(r);
            }
            local_rows[i] = slot;
        }
    }

    int32_t prefill_prefix(const int32_t * prefix_ids, size_t prefix_len) {
        if (!prefix_ids || prefix_len == 0) return -1;
        if (cached_prefix_ids.size() == prefix_len &&
            std::memcmp(cached_prefix_ids.data(), prefix_ids, prefix_len * sizeof(int32_t)) == 0) {
            return 0;
        }
        const int32_t P = (int32_t)prefix_len;
        const int32_t D = cfg.d_model;
        const int32_t H = cfg.heads;
        const int32_t hd = D / H;
        const int32_t L = cfg.layers;

        // Bit-exact incremental prefix KV extension: reuse any matching causal prefix [0..common)
        // (e.g. when a settled clause is promoted into cachedPrefix, only the newly appended tokens run!).
        const int32_t P_old = (int32_t)cached_prefix_ids.size();
        int32_t common = 0;
        if (P_old >= 2 && !prefix_k.empty()) {
            const int32_t max_c = std::min(P_old, P) - 1; // exclude trailing SEP so final token is always freshly normed
            while (common < max_c && cached_prefix_ids[(size_t)common] == prefix_ids[common]) {
                ++common;
            }
        }
        if (common >= 2) {
            const int32_t delta = P - common;
            std::vector<int32_t> pos(delta);
            for (int32_t i = 0; i < delta; ++i) pos[i] = common + i;
            std::vector<std::vector<float>> new_k, new_v;
            run_layers(prefix_ids + common, pos.data(), delta, nullptr,
                       nullptr, 0, nullptr, &prefix_k, common, P_old, &prefix_v,
                       &new_k, &new_v);
            for (int32_t l = 0; l < L; ++l) {
                std::vector<float> cat_k, cat_v;
                concat_kv_f32(prefix_k[l].data(), common, P_old, new_k[l].data(), delta, kv_heads, hd, cat_k);
                concat_kv_f32(prefix_v[l].data(), common, P_old, new_v[l].data(), delta, kv_heads, hd, cat_v);
                prefix_k[l] = std::move(cat_k);
                prefix_v[l] = std::move(cat_v);
            }
            cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
            prefix_last.resize(D);
            layernorm_rows(x_buf.data() + (size_t)(delta - 1) * D, 1, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), prefix_last.data());
            cached_dag_len = 0;
            exact_dag_trie.clear();
            return 0;
        }

        std::vector<int32_t> pos(P);
        for (int32_t i = 0; i < P; ++i) pos[i] = i;

        run_layers(prefix_ids, pos.data(), P, nullptr,
                   nullptr, 0, nullptr, nullptr, 0, 0, nullptr,
                   &prefix_k, &prefix_v);

        cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
        prefix_last.resize(D);
        layernorm_rows(x_buf.data() + (size_t)(P - 1) * D, 1, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), prefix_last.data());
        cached_dag_len = 0;
        exact_dag_trie.clear();
        return 0;
    }

    int32_t eval_dag_forward(
        const int32_t * prefix_ids, size_t prefix_len,
        const int32_t * dag_toks, const int32_t * dag_pos, size_t dag_len,
        size_t reuse_tokens,
        const float * mask_f32, size_t /*mask_rows*/, size_t /*mask_cols*/,
        const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
        float * out_logprobs
    ) {
        if (dag_len == 0) return -1;
        const int32_t P = (int32_t)prefix_len;
        const int32_t M = (int32_t)dag_len;
        const int32_t R = (int32_t)reuse_tokens;
        const int32_t D = cfg.d_model;
        const int32_t H = cfg.heads;
        const int32_t hd = D / H;
        const int32_t L = cfg.layers;

        const bool prefix_hit = (cached_prefix_ids.size() == prefix_len &&
                                 std::memcmp(cached_prefix_ids.data(), prefix_ids, prefix_len * sizeof(int32_t)) == 0);

        std::vector<int32_t> unique_rows, local_rows;
        if (n_queries > 0) {
            dedup_rows(1 + M, q_rows, n_queries, unique_rows, local_rows);
        }
        const int32_t U = (int32_t)unique_rows.size();

        if (prefix_hit && R == M && cached_dag_len == M) {
            if (U > 0) {
                if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
                for (int32_t u = 0; u < U; ++u) {
                    int32_t r = unique_rows[u];
                    const float * src = (r == 0) ? prefix_last.data() : (dag_norm.data() + (size_t)(r - 1) * D);
                    std::memcpy(u_states_buf.data() + (size_t)u * D, src, (size_t)D * sizeof(float));
                }
                project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
            }
            return 0;
        }

        if (prefix_hit && R >= 2 && R < M && cached_dag_len >= R) {
            const int32_t tailM = M - R;
            std::vector<std::vector<float>> new_k, new_v;
            run_layers(dag_toks + R, dag_pos + R, tailM, mask_f32,
                       &prefix_k, P, &prefix_v, &dag_k, R, cached_dag_len, &dag_v,
                       &new_k, &new_v);
            std::vector<float> new_dag_norm((size_t)M * D);
            std::memcpy(new_dag_norm.data(), dag_norm.data(), (size_t)R * D * sizeof(float));
            layernorm_rows(x_buf.data(), tailM, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), new_dag_norm.data() + (size_t)R * D);

            if (U > 0) {
                if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
                for (int32_t u = 0; u < U; ++u) {
                    int32_t r = unique_rows[u];
                    const float * src = (r == 0) ? prefix_last.data() : (new_dag_norm.data() + (size_t)(r - 1) * D);
                    std::memcpy(u_states_buf.data() + (size_t)u * D, src, (size_t)D * sizeof(float));
                }
                project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
            }
            for (int32_t l = 0; l < L; ++l) {
                std::vector<float> cat_k, cat_v;
                concat_kv_f32(dag_k[l].data(), R, cached_dag_len, new_k[l].data(), tailM, kv_heads, hd, cat_k);
                concat_kv_f32(dag_v[l].data(), R, cached_dag_len, new_v[l].data(), tailM, kv_heads, hd, cat_v);
                dag_k[l] = std::move(cat_k);
                dag_v[l] = std::move(cat_v);
            }
            dag_norm = std::move(new_dag_norm);
            cached_dag_len = M;
            exact_dag_trie.clear();
            return 0;
        }

        if (prefix_hit) {
            run_layers(dag_toks, dag_pos, M, mask_f32,
                       &prefix_k, P, &prefix_v, nullptr, 0, 0, nullptr,
                       &dag_k, &dag_v);
            dag_norm.resize((size_t)M * D);
            layernorm_rows(x_buf.data(), M, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), dag_norm.data());

            if (U > 0) {
                if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
                for (int32_t u = 0; u < U; ++u) {
                    int32_t r = unique_rows[u];
                    const float * src = (r == 0) ? prefix_last.data() : (dag_norm.data() + (size_t)(r - 1) * D);
                    std::memcpy(u_states_buf.data() + (size_t)u * D, src, (size_t)D * sizeof(float));
                }
                project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
            }
            cached_dag_len = M;
            index_exact_dag_nodes(P, dag_toks, dag_pos, M, mask_f32, 0, P + M);
            return 0;
        }

        // Fused uncached (or incrementally extended) Prefix + DAG [P + M]
        const int32_t T = P + M;
        std::vector<int32_t> toks(T), pos(T);
        std::memcpy(toks.data(), prefix_ids, (size_t)P * sizeof(int32_t));
        std::memcpy(toks.data() + P, dag_toks, (size_t)M * sizeof(int32_t));
        for (int32_t p = 0; p < P; ++p) pos[p] = p;
        std::memcpy(pos.data() + P, dag_pos, (size_t)M * sizeof(int32_t));

        // Bit-exact incremental prefix KV reuse when new prefix extends previous cached_prefix_ids
        // (e.g. settled-clause promotion into cachedPrefix: only runs delta_prefix + DAG instead of P + M!).
        const int32_t P_old = (int32_t)cached_prefix_ids.size();
        int32_t common = 0;
        if (P_old >= 2 && !prefix_k.empty()) {
            const int32_t max_c = std::min(P_old, P) - 1;
            while (common < max_c && cached_prefix_ids[(size_t)common] == prefix_ids[common]) {
                ++common;
            }
        }

        if (common >= 2) {
            const int32_t T_run = T - common;
            const int32_t P_delta = P - common;
            run_layers(toks.data() + common, pos.data() + common, T_run, mask_f32 + (size_t)common * T,
                       nullptr, 0, nullptr, &prefix_k, common, P_old, &prefix_v,
                       &full_k_scratch, &full_v_scratch);

            prefix_last.resize(D);
            dag_norm.resize((size_t)M * D);
            layernorm_rows(x_buf.data() + (size_t)(P_delta - 1) * D, 1, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), prefix_last.data());
            layernorm_rows(x_buf.data() + (size_t)P_delta * D, M, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), dag_norm.data());

            if (U > 0) {
                if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
                for (int32_t u = 0; u < U; ++u) {
                    int32_t r = unique_rows[u];
                    const float * src = (r == 0) ? prefix_last.data() : (dag_norm.data() + (size_t)(r - 1) * D);
                    std::memcpy(u_states_buf.data() + (size_t)u * D, src, (size_t)D * sizeof(float));
                }
                project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
            }

            cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
            dag_k.resize(L);
            dag_v.resize(L);
            for (int32_t l = 0; l < L; ++l) {
                std::vector<float> new_pk, new_pv, cat_pk, cat_pv;
                slice_kv_f32(full_k_scratch[l].data(), T_run, kv_heads, hd, 0, P_delta, new_pk);
                slice_kv_f32(full_v_scratch[l].data(), T_run, kv_heads, hd, 0, P_delta, new_pv);
                concat_kv_f32(prefix_k[l].data(), common, P_old, new_pk.data(), P_delta, kv_heads, hd, cat_pk);
                concat_kv_f32(prefix_v[l].data(), common, P_old, new_pv.data(), P_delta, kv_heads, hd, cat_pv);
                prefix_k[l] = std::move(cat_pk);
                prefix_v[l] = std::move(cat_pv);
                slice_kv_f32(full_k_scratch[l].data(), T_run, kv_heads, hd, P_delta, M, dag_k[l]);
                slice_kv_f32(full_v_scratch[l].data(), T_run, kv_heads, hd, P_delta, M, dag_v[l]);
            }
            cached_dag_len = M;
            index_exact_dag_nodes(P, dag_toks, dag_pos, M, mask_f32, P, T);
            return 0;
        }

        run_layers(toks.data(), pos.data(), T, mask_f32,
                   nullptr, 0, nullptr, nullptr, 0, 0, nullptr,
                   &full_k_scratch, &full_v_scratch);

        prefix_last.resize(D);
        dag_norm.resize((size_t)M * D);
        layernorm_rows(x_buf.data() + (size_t)(P - 1) * D, 1, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), prefix_last.data());
        layernorm_rows(x_buf.data() + (size_t)P * D, M, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), dag_norm.data());

        if (U > 0) {
            if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
            for (int32_t u = 0; u < U; ++u) {
                int32_t r = unique_rows[u];
                const float * src = (r == 0) ? prefix_last.data() : (dag_norm.data() + (size_t)(r - 1) * D);
                std::memcpy(u_states_buf.data() + (size_t)u * D, src, (size_t)D * sizeof(float));
            }
            project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
        }

        cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
        prefix_k.resize(L);
        prefix_v.resize(L);
        dag_k.resize(L);
        dag_v.resize(L);
        for (int32_t l = 0; l < L; ++l) {
            slice_kv_f32(full_k_scratch[l].data(), T, kv_heads, hd, 0, P, prefix_k[l]);
            slice_kv_f32(full_v_scratch[l].data(), T, kv_heads, hd, 0, P, prefix_v[l]);
            slice_kv_f32(full_k_scratch[l].data(), T, kv_heads, hd, P, M, dag_k[l]);
            slice_kv_f32(full_v_scratch[l].data(), T, kv_heads, hd, P, M, dag_v[l]);
        }
        cached_dag_len = M;
        index_exact_dag_nodes(P, dag_toks, dag_pos, M, mask_f32, P, T);
        return 0;
    }

    int32_t eval_dag_reverse(
        const int32_t * toks, const int32_t * pos, size_t seq_len,
        const float * mask_f32,
        const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
        float * out_logprobs
    ) {
        if (seq_len == 0) return -1;
        if (n_queries == 0) return 0;
        const int32_t T = (int32_t)seq_len;
        const int32_t D = cfg.d_model;

        std::vector<int32_t> unique_rows, local_rows;
        dedup_rows(T, q_rows, n_queries, unique_rows, local_rows);
        const int32_t U = (int32_t)unique_rows.size();

        run_layers(toks, pos, T, mask_f32,
                   nullptr, 0, nullptr, nullptr, 0, 0, nullptr,
                   nullptr, nullptr);
        if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
        for (int32_t u = 0; u < U; ++u) {
            std::memcpy(u_states_buf.data() + (size_t)u * D, x_buf.data() + (size_t)unique_rows[u] * D, (size_t)D * sizeof(float));
        }
        layernorm_rows(u_states_buf.data(), U, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), u_states_buf.data());

        project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
        return 0;
    }

    int32_t exact_forward(
        const int32_t * prefix_ids, size_t prefix_len,
        const int32_t * cand_targets, const float * cand_keep,
        size_t n_cands, size_t max_c,
        float * out_sums
    ) {
        if (n_cands == 0 || max_c == 0) return -1;
        if (prefill_prefix(prefix_ids, prefix_len) != 0) return -1;

        const int32_t P = (int32_t)prefix_len;
        const int32_t N = (int32_t)n_cands;
        const int32_t C = (int32_t)max_c;
        const int32_t D = cfg.d_model;
        const int32_t H = cfg.heads;
        const int32_t hd = D / H;
        const int32_t L = cfg.layers;

        std::vector<int32_t> trie_toks, trie_pos, trie_parent, trie_dag_idx;
        trie_toks.reserve((size_t)N * C);
        trie_pos.reserve((size_t)N * C);
        trie_parent.reserve((size_t)N * C);
        trie_dag_idx.reserve((size_t)N * C);
        std::unordered_map<uint64_t, int32_t> trie_map;
        trie_map.reserve((size_t)N * C * 2);

        std::vector<int32_t> q_rows, q_toks, q_cand;
        q_rows.reserve((size_t)N * C);
        q_toks.reserve((size_t)N * C);
        q_cand.reserve((size_t)N * C);

        const bool can_reuse_dag = !exact_dag_trie.empty() && cached_dag_len > 0;

        for (int32_t r = 0; r < N; ++r) {
            out_sums[r] = 0.0f;
            int32_t len_r = 0;
            for (int32_t t = 0; t < C; ++t) {
                if (cand_keep[(size_t)r * C + t] > 0.5f) len_r = t + 1;
            }
            if (len_r == 0) continue;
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
                    int32_t d_idx = -1;
                    if (can_reuse_dag && (parent == -1 || trie_dag_idx[parent] >= 0)) {
                        int32_t p_dag = (parent == -1) ? -1 : trie_dag_idx[parent];
                        uint64_t dkey = ((uint64_t)(uint32_t)(p_dag + 1) << 32) | (uint32_t)tok;
                        auto dit = exact_dag_trie.find(dkey);
                        if (dit != exact_dag_trie.end()) {
                            d_idx = dit->second;
                        }
                    }
                    trie_dag_idx.push_back(d_idx);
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
        std::vector<int32_t> unique_rows, local_rows;
        dedup_rows(1 + M, q_rows.data(), q_rows.size(), unique_rows, local_rows);
        const int32_t U = (int32_t)unique_rows.size();

        // Partition Trie nodes into reused Exact-DAG nodes (zero Transformer compute!) and new nodes.
        std::vector<int32_t> reused_slot((size_t)M, -1);
        std::vector<int32_t> new_slot((size_t)M, -1);
        std::vector<int32_t> reused_dag_ids;
        std::vector<int32_t> new_toks, new_pos, new_orig_nid;
        reused_dag_ids.reserve(M);
        new_toks.reserve(M);
        new_pos.reserve(M);
        new_orig_nid.reserve(M);
        for (int32_t m = 0; m < M; ++m) {
            if (trie_dag_idx[m] >= 0) {
                reused_slot[m] = (int32_t)reused_dag_ids.size();
                reused_dag_ids.push_back(trie_dag_idx[m]);
            } else {
                new_slot[m] = (int32_t)new_toks.size();
                new_toks.push_back(trie_toks[m]);
                new_pos.push_back(trie_pos[m]);
                new_orig_nid.push_back(m);
            }
        }
        const int32_t R_ex = (int32_t)reused_dag_ids.size();
        const int32_t M_new = (int32_t)new_toks.size();

        if (M_new > 0) {
            std::vector<std::vector<float>> reused_k, reused_v;
            if (R_ex > 0) {
                reused_k.resize(L);
                reused_v.resize(L);
                for (int32_t l = 0; l < L; ++l) {
                    reused_k[l].resize((size_t)kv_heads * R_ex * hd);
                    reused_v[l].resize((size_t)kv_heads * R_ex * hd);
                    for (int32_t kvh = 0; kvh < kv_heads; ++kvh) {
                        const float * dk_h = dag_k[l].data() + (size_t)kvh * cached_dag_len * hd;
                        const float * dv_h = dag_v[l].data() + (size_t)kvh * cached_dag_len * hd;
                        float * rk_h = reused_k[l].data() + (size_t)kvh * R_ex * hd;
                        float * rv_h = reused_v[l].data() + (size_t)kvh * R_ex * hd;
                        for (int32_t ri = 0; ri < R_ex; ++ri) {
                            int32_t d_idx = reused_dag_ids[ri];
                            std::memcpy(rk_h + (size_t)ri * hd, dk_h + (size_t)d_idx * hd, (size_t)hd * sizeof(float));
                            std::memcpy(rv_h + (size_t)ri * hd, dv_h + (size_t)d_idx * hd, (size_t)hd * sizeof(float));
                        }
                    }
                }
            }

            const int32_t cols = P + R_ex + M_new;
            std::vector<float> mask((size_t)M_new * cols, -INFINITY);
            for (int32_t ni = 0; ni < M_new; ++ni) {
                float * row = mask.data() + (size_t)ni * cols;
                for (int32_t p = 0; p < P; ++p) row[p] = 0.0f;
                int32_t cur = new_orig_nid[ni];
                while (cur >= 0) {
                    if (reused_slot[cur] >= 0) {
                        row[P + reused_slot[cur]] = 0.0f;
                    } else {
                        row[P + R_ex + new_slot[cur]] = 0.0f;
                    }
                    cur = trie_parent[cur];
                }
            }
            run_layers(new_toks.data(), new_pos.data(), M_new, mask.data(),
                       &prefix_k, P, &prefix_v,
                       R_ex > 0 ? &reused_k : nullptr, R_ex, R_ex,
                       R_ex > 0 ? &reused_v : nullptr,
                       nullptr, nullptr);
        }
        if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
        for (int32_t u = 0; u < U; ++u) {
            int32_t r = unique_rows[u];
            float * dst = u_states_buf.data() + (size_t)u * D;
            if (r == 0) {
                std::memcpy(dst, prefix_last.data(), (size_t)D * sizeof(float));
            } else {
                int32_t nid = r - 1;
                if (trie_dag_idx[nid] >= 0) {
                    std::memcpy(dst, dag_norm.data() + (size_t)trie_dag_idx[nid] * D, (size_t)D * sizeof(float));
                } else {
                    if (norm_b.empty()) {
                        rmsnorm_row_f32(x_buf.data() + (size_t)new_slot[nid] * D, D, norm_w.data(), dst);
                    } else {
                        layernorm_row_f32(x_buf.data() + (size_t)new_slot[nid] * D, D, norm_w.data(), norm_b.data(), dst);
                    }
                }
            }
        }
        std::vector<float> lp(q_rows.size());
        project_and_gather(u_states_buf.data(), U, local_rows, q_toks.data(), q_rows.size(), lp.data());
        for (size_t i = 0; i < q_cand.size(); ++i) out_sums[q_cand[i]] += lp[i];
        return 0;
    }

    int32_t exact_reverse(
        const int32_t * inputs, const int32_t * targets,
        const float * out_mask, const float * ctx_mask,
        size_t n_cands, size_t seq_len,
        float * out_rev, float * out_ctx
    ) {
        if (n_cands == 0 || seq_len == 0) return -1;
        const int32_t N = (int32_t)n_cands;
        const int32_t T = (int32_t)seq_len;
        const int32_t D = cfg.d_model;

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
            if (len_r == 0) continue;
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
                if (out_mask[(size_t)r * T + t] > 0.5f) {
                    q_rows.push_back(nid);
                    q_toks.push_back(targets[(size_t)r * T + t]);
                    q_cand.push_back(r);
                    q_is_ctx.push_back(0);
                }
                if (ctx_mask[(size_t)r * T + t] > 0.5f) {
                    q_rows.push_back(nid);
                    q_toks.push_back(targets[(size_t)r * T + t]);
                    q_cand.push_back(r);
                    q_is_ctx.push_back(1);
                }
                parent = nid;
            }
        }
        if (q_rows.empty()) return 0;

        const int32_t M = (int32_t)trie_toks.size();
        std::vector<int32_t> unique_rows, local_rows;
        dedup_rows(M, q_rows.data(), q_rows.size(), unique_rows, local_rows);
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

        run_layers(trie_toks.data(), trie_pos.data(), M, mask.data(),
                   nullptr, 0, nullptr, nullptr, 0, 0, nullptr,
                   nullptr, nullptr);
        if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
        for (int32_t u = 0; u < U; ++u) {
            std::memcpy(u_states_buf.data() + (size_t)u * D, x_buf.data() + (size_t)unique_rows[u] * D, (size_t)D * sizeof(float));
        }
        layernorm_rows(u_states_buf.data(), U, D, norm_w.data(), norm_b.empty() ? nullptr : norm_b.data(), u_states_buf.data());

        std::vector<float> lp(q_rows.size());
        project_and_gather(u_states_buf.data(), U, local_rows, q_toks.data(), q_rows.size(), lp.data());
        for (size_t i = 0; i < q_cand.size(); ++i) {
            if (q_is_ctx[i]) out_ctx[q_cand[i]] += lp[i];
            else out_rev[q_cand[i]] += lp[i];
        }
        return 0;
    }
};

} // namespace mitsume_ggml
