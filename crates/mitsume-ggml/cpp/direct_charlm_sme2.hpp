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
    PageVec<uint8_t> lhs_sme2;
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
            PageVec<float> w_kxn(K * N);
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
            // KleidiAI loops over M before N. Bound the RHS working set
            // across M tiles without splitting the K reduction or repacking.
            const size_t panels = std::max<size_t>(1, (1024 * 1024) / (nr * K * sizeof(uint16_t)));
            const size_t nc = M > mr ? panels * nr : N;
            for (size_t j = 0; j < N; j += nc) {
                const size_t off = j == 0 ? 0 :
                    kai_get_rhs_packed_offset_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa(j, K);
                kai_run_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa(
                    M, std::min(nc, N - j), K, scratch.lhs_sme2.data(), rhs_packed.data() + off, out + j,
                    N * sizeof(float), sizeof(float), -FLT_MAX, FLT_MAX);
            }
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
    int32_t attention_owner = 0;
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

    std::vector<ggml_fp16_t> emb_f16; // [emb_rows, emb_dim]: half the size of FP32; only the expanded tail rows are rounded
    std::vector<float> emb_proj_f32;  // [D, emb_dim] when emb_dim != D (empty otherwise)
    std::vector<float> norm_w, norm_b;
    Sme2PackedWeight emb_proj_out;    // [emb_dim, D] when emb_dim != D
    Sme2PackedWeight emb_head;        // [out_vocab, emb_dim]
    std::vector<DirectLMBlock> blocks;

    // Precomputed NeoX RoPE cos/sin tables [1024, hd/2]
    int32_t max_rope_pos = 1024;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    // [prefix | DAG | spare capacity] for each KV head, with a stable
    // stride across keystrokes and no separate prefix/DAG copies.
    struct KVLayer { PageVec<float> k, v; };
    std::vector<KVLayer> kv_cache;
    int32_t kv_stride = 0;
    std::vector<int32_t> cached_prefix_ids;
    std::vector<float> prefix_last; // [D]
    int32_t cached_dag_len = 0;
    std::vector<float> dag_norm; // [M, D]
    // Lossless Exact-DAG Trie index: maps ((parent_dag_idx + 1) << 32 | tok) -> dag_idx
    // for every DAG node whose attention mask is 100% identical to exact causal prefix-trie attention.
    std::unordered_map<uint64_t, int32_t> exact_dag_trie;

    // Reusable scratch buffers (zero per-call malloc/zero-init)
    DirectMatScratch lhs_scratch;
    bool use_sme2 = false;
    PageVec<float> x_buf;
    PageVec<float> norm_buf;
    PageVec<float> qkv_buf;
    PageVec<float> attn_buf;
    PageVec<float> tmp_d_buf;
    PageVec<float> hid_buf;
    PageVec<float> hid2_buf;
    PageVec<float> scores_buf, sparse_buf;
    std::vector<int32_t> mask_row_off, mask_col_idx, mask_prefix;
    std::vector<float> mask_col_val;
    PageVec<float> k_full_buf;
    PageVec<float> v_full_buf;
    PageVec<float> u_states_buf;
    PageVec<float> emb_tmp_buf;
    PageVec<float> u_low_buf;
    PageVec<float> logits_buf, lse_buf;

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
        PageVec<float> emb_f32;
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
        norm_w = view_to_host(*v_nw);
        if (!use_rmsnorm) {
            const MgTensorView * v_nb = get_req("norm.bias");
            if (!v_nb) return false;
            norm_b = view_to_host(*v_nb);
        } else {
            norm_b.clear();
        }

        if (emb_dim != D) {
            PageVec<float> ep;
            if (!load_matrix_f32(tmap, "emb_proj", (int64_t)D, (int64_t)emb_dim, ep, err)) return false;
            emb_proj_f32.assign(ep.begin(), ep.end());
            PageVec<float> ep_t((size_t)emb_dim * D);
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

        // Pack all layer weights + output vocab head ([out_vocab, emb_dim], lossless F16/F32/BF16). On Android the head
        // is INT8 too if the layers are: in FP32 it took half of the time on a Pixel 9a, and AJIMEE-Bench loses nothing.
#if defined(__ANDROID__)
        const bool head_int8 = use_int8;
#else
        const bool head_int8 = false;
#endif
        emb_head.pack_nxk_f32(emb_f32.data(), (size_t)out_vocab, (size_t)emb_dim, use_sme2, head_int8);
        emb_f16.resize(emb_f32.size());
        ggml_fp32_to_fp16_row(emb_f32.data(), emb_f16.data(), (int64_t)emb_f32.size());
        emb_f32 = PageVec<float>(); // `= {}` would keep the memory

        const int32_t F_default = cfg.ffn;
        const int32_t qkv_out = (H + 2 * kv_heads) * hd;
        max_ffn = 0;
        blocks.resize(L);
        const bool mapped_attention = tmap.count("attns.0.qkv.weight") != 0;
        std::unordered_map<int32_t, int32_t> attention_owners;
        for (int32_t l = 0; l < L; ++l) {
            auto & blk = blocks[l];
            PageVec<float> w_qkv, w_prj, w_fc_gate, w_fc1, w_fc2;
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
            // Decoupled layers can use the same attention weights. A
            // layer-specific adapter has already been folded by the loader,
            // so never share either projection when that layer has LoRA.
            blk.attention_owner = l;
            if (mapped_attention && l < cfg.attn_map_len) {
                const std::string layer = "layers." + std::to_string(l) + ".";
                if (!tmap.count(layer + "qkv_a.weight") && !tmap.count(layer + "proj_a.weight")) {
                    blk.attention_owner = attention_owners.emplace(cfg.attn_map[l], l).first->second;
                }
            }
            if (blk.attention_owner == l) {
                blk.qkv.pack_nxk_f32(w_qkv.data(), (size_t)qkv_out, (size_t)D, use_sme2, use_int8);
                blk.proj.pack_nxk_f32(w_prj.data(), (size_t)D, (size_t)D, use_sme2, use_int8);
            }
            if (is_swiglu) {
                PageVec<float> w_gu((size_t)(2 * F) * D);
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
        kv_cache.clear();
        kv_stride = 0;
        prefix_last.clear();
        cached_dag_len = 0;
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

    // Keep each row contiguous. Interleaving rows lets Apple Clang
    // contract the sum of squares into FMAs, changing BF16 projections.
    template<bool Add>
    static inline void rmsnorm_rows(const float * src, const float * delta, float * residual,
                                     int32_t rows, int32_t D, const float * w, float * out) {
        constexpr int batch = 1;
        int32_t r = 0;
        for (; r + batch <= rows; r += batch) {
            float ss[batch] = {};
            for (int32_t i = 0; i < D; ++i) {
                for (int k = 0; k < batch; ++k) {
                    const size_t idx = (size_t)(r + k) * D + i;
                    float x = src[idx];
                    if constexpr (Add) {
                        x += delta[idx];
                        residual[idx] = x;
                    }
                    ss[k] += x * x;
                }
            }
            for (int k = 0; k < batch; ++k) {
                const float inv = 1.0f / std::sqrt(ss[k] / (float)D + 1e-6f);
                const size_t start = (size_t)(r + k) * D;
                const float * x = (Add ? residual : src) + start;
                for (int32_t i = 0; i < D; ++i) out[start + i] = x[i] * inv * w[i];
            }
        }
        for (; r < rows; ++r) {
            const size_t start = (size_t)r * D;
            if constexpr (Add) {
                for (int32_t i = 0; i < D; ++i) residual[start + i] = src[start + i] + delta[start + i];
            }
            rmsnorm_row_f32((Add ? residual : src) + start, D, w, out + start);
        }
    }

    static inline void layernorm_rows(const float * x, int32_t rows, int32_t D,
                                      const float * w, const float * b, float * out) {
        parallel_for_chunks(rows, 256, [&](int32_t r0, int32_t r1) {
            if (b) {
                for (int32_t r = r0; r < r1; ++r) {
                    layernorm_row_f32(x + (size_t)r * D, D, w, b, out + (size_t)r * D);
                }
            } else {
                const size_t start = (size_t)r0 * D;
                rmsnorm_rows<false>(x + start, nullptr, nullptr, r1 - r0, D, w, out + start);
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

    // Preserve the masks and reduction order of exp_sub_max_inplace.
    // The running maximum is independent of lane grouping.
    static inline float add_mask_max(const float * src, const float * mask, float * dst, int32_t n) {
        float m = -INFINITY;
        int32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        float32x4_t mx = vdupq_n_f32(m);
        for (; i + 4 <= n; i += 4) {
            float32x4_t x = vaddq_f32(vld1q_f32(src + i), vld1q_f32(mask + i));
            vst1q_f32(dst + i, x);
            mx = vmaxnmq_f32(mx, x);
        }
        m = vmaxvq_f32(mx);
#elif defined(__x86_64__) || defined(_M_X64)
        if (mitsume_cpu::cpu_features().avx2_fma) return add_mask_max_avx2(src, mask, dst, n);
#endif
        for (; i < n; ++i) {
            float x = src[i] + mask[i];
            dst[i] = x;
            if (x > m) m = x;
        }
        return m;
    }

#if defined(__x86_64__) || defined(_M_X64)
    MITSUME_TARGET_AVX2 static inline float add_mask_max_avx2(
        const float * src, const float * mask, float * dst, int32_t n
    ) {
        __m256 mx = _mm256_set1_ps(-INFINITY);
        int32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 x = _mm256_add_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(mask + i));
            _mm256_storeu_ps(dst + i, x);
            mx = _mm256_max_ps(x, mx);
        }
        float m = mitsume_cpu::hmax256_ps(mx);
        for (; i < n; ++i) {
            float x = src[i] + mask[i];
            dst[i] = x;
            if (x > m) m = x;
        }
        return m;
    }
#endif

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

    // Only growth moves old rows. Move heads from the end so each source
    // survives until copied, even when the old and new ranges overlap.
    void ensure_kv_capacity(int32_t rows, int32_t keep, int32_t hd) {
        if (rows <= kv_stride) return;
        const int32_t stride = ((rows + 15) / 16) * 16;
        kv_cache.resize(cfg.layers);
        for (auto & layer : kv_cache) {
            for (auto * buf : {&layer.k, &layer.v}) {
                buf->resize((size_t)kv_heads * stride * hd);
                if (keep > 0) {
                    for (int32_t h = kv_heads - 1; h > 0; --h) {
                        std::memmove(buf->data() + (size_t)h * stride * hd,
                                     buf->data() + (size_t)h * kv_stride * hd,
                                     (size_t)keep * hd * sizeof(float));
                    }
                }
            }
        }
        kv_stride = stride;
    }

    // Forward appends to the cache after 'keep' rows. Exact verification
    // gathers the prefix and selected DAG rows into private scratch.
    void run_layers(
        const int32_t * ids, const int32_t * pos, int32_t T,
        const float * mask_f32, // [T, T_kv] or nullptr (causal)
        int32_t keep = 0, bool update_cache = false,
        const std::vector<int32_t> * exact_rows = nullptr,
        int32_t unused_prefix = 0
    ) {
        const int32_t D = cfg.d_model;
        const int32_t H = cfg.heads;
        const int32_t KV = kv_heads;
        const int32_t kv_group = H / KV;
        const int32_t hd = D / H;
        const int32_t qkv_stride = (H + 2 * KV) * hd;
        const int32_t F_max = max_ffn > 0 ? max_ffn : cfg.ffn;
        const int32_t L = cfg.layers;
        const int32_t extra = exact_rows ? (int32_t)exact_rows->size() : 0;
        const int32_t kv_base = keep + extra;
        const int32_t T_kv = kv_base + T;
        const float attn_scale = 1.0f / std::sqrt((float)hd);
        const bool has_kv = update_cache || exact_rows != nullptr;
        if (update_cache) ensure_kv_capacity(T_kv, keep, hd);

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
        if (exact_rows) {
            const size_t kv_sz = (size_t)KV * T_kv * hd;
            if (k_full_buf.size() < kv_sz) k_full_buf.resize(kv_sz);
            if (v_full_buf.size() < kv_sz) v_full_buf.resize(kv_sz);
        }

        // Token embedding lookup (direct copy or factorized emb_dim -> d_model projection)
        if (emb_dim == D) {
            for (int32_t t = 0; t < T; ++t) {
                int32_t tid = std::clamp(ids[t], 0, emb_rows - 1);
                ggml_fp16_to_fp32_row(emb_f16.data() + (size_t)tid * D, x_buf.data() + (size_t)t * D, D);
            }
        } else {
            const size_t te = (size_t)T * emb_dim;
            if (emb_tmp_buf.size() < te) emb_tmp_buf.resize(te);
            for (int32_t t = 0; t < T; ++t) {
                int32_t tid = std::clamp(ids[t], 0, emb_rows - 1);
                ggml_fp16_to_fp32_row(emb_f16.data() + (size_t)tid * emb_dim, emb_tmp_buf.data() + (size_t)t * emb_dim, emb_dim);
            }
            mitsume_cpu::cpu_sgemm_nt(T, D, emb_dim, 1.0f, emb_tmp_buf.data(), emb_dim,
                                      emb_proj_f32.data(), emb_dim, 0.0f, x_buf.data(), D);
        }

        // Pre-index active (finite) mask columns ONCE for all L layers x H heads!
        // DAG & Prefix-Trie attention masks are ~75-85% -INFINITY, so skipping masked cols cuts Softmax work by 5x.
        mask_col_idx.clear();
        mask_col_val.clear();
        bool use_sparse_mask = false;
        if (mask_f32 && T_kv >= 16) {
            mask_row_off.resize((size_t)T + 1, 0);
            mask_prefix.resize(T);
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
                const int32_t end = (int32_t)mask_col_idx.size();
                mask_row_off[(size_t)t + 1] = end;
                const int32_t start = mask_row_off[t];
                int32_t prefix = 0;
                while (start + prefix < end && mask_col_idx[start + prefix] == prefix) ++prefix;
                mask_prefix[t] = prefix;
            }
            use_sparse_mask = (mask_col_idx.size() * 2 <= (size_t)T * (size_t)T_kv);
            if (use_sparse_mask && sparse_buf.size() < (size_t)H * T_kv) {
                sparse_buf.resize((size_t)H * T_kv);
            }
        }

        for (int32_t l = 0; l < L; ++l) {
            const auto & blk = blocks[l];
            const auto & attention = blocks[blk.attention_owner];

            // 1. LN1 / RMSNorm1 + QKV
            layernorm_rows(x_buf.data(), T, D, blk.ln1_w.data(), blk.ln1_b.empty() ? nullptr : blk.ln1_b.data(), norm_buf.data());
            attention.qkv.matmul(norm_buf.data(), (size_t)T, qkv_buf.data(), lhs_scratch);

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

            // Write new KV rows straight into their final destination.
            const int32_t stride = update_cache ? kv_stride : T_kv;
            const int32_t kv_dim = KV * hd;
            float * keys = update_cache ? kv_cache[l].k.data() : k_full_buf.data();
            float * vals = update_cache ? kv_cache[l].v.data() : v_full_buf.data();
            if (has_kv) {
                for (int32_t h = 0; h < KV; ++h) {
                    float * kh = keys + (size_t)h * stride * hd;
                    float * vh = vals + (size_t)h * stride * hd;
                    if (exact_rows) {
                        const float * ck = kv_cache[l].k.data() + (size_t)h * kv_stride * hd;
                        const float * cv = kv_cache[l].v.data() + (size_t)h * kv_stride * hd;
                        std::memcpy(kh, ck, (size_t)keep * hd * sizeof(float));
                        std::memcpy(vh, cv, (size_t)keep * hd * sizeof(float));
                        for (int32_t i = 0; i < extra; ++i) {
                            const size_t src = (size_t)(keep + (*exact_rows)[i]) * hd;
                            const size_t dst = (size_t)(keep + i) * hd;
                            std::memcpy(kh + dst, ck + src, (size_t)hd * sizeof(float));
                            std::memcpy(vh + dst, cv + src, (size_t)hd * sizeof(float));
                        }
                    }
                    for (int32_t t = 0; t < T; ++t) {
                        const float * k = qkv_buf.data() + (size_t)t * qkv_stride + D + (size_t)h * hd;
                        const size_t dst = (size_t)(kv_base + t) * hd;
                        std::memcpy(kh + dst, k, (size_t)hd * sizeof(float));
                        std::memcpy(vh + dst, k + kv_dim, (size_t)hd * sizeof(float));
                    }
                }
            }

            // Keep QK, softmax and PV on the same worker, with one barrier
            // and the same reduction order for each independent head.
            auto run_attention = [&](int32_t h0, int32_t h1) {
                for (int32_t h = h0; h < h1; ++h) {
                    const int32_t kvh = h / kv_group;
                    const float * q = qkv_buf.data() + (size_t)h * hd;
                    const float * k = has_kv ? keys + (size_t)kvh * stride * hd
                                             : qkv_buf.data() + D + (size_t)kvh * hd;
                    const float * v = has_kv ? vals + (size_t)kvh * stride * hd : k + kv_dim;
                    const int32_t ld = has_kv ? hd : qkv_stride;
                    float * scores = scores_buf.data() + (size_t)h * T * T_kv;
                    mitsume_cpu::cpu_sgemm_nt(T, T_kv, hd, attn_scale, q, qkv_stride, k, ld, 0.0f, scores, T_kv);
                    if (use_sparse_mask) {
                        const int32_t * off_ptr = mask_row_off.data();
                        const int32_t * col_ptr = mask_col_idx.data();
                        const float * val_ptr = mask_col_val.data();
                        float * tmp_v = sparse_buf.data() + (size_t)h * T_kv;
                        for (int32_t t = 0; t < T; ++t) {
                            float * row = scores + (size_t)t * T_kv;
                            const int32_t a0 = off_ptr[t];
                            const int32_t a1 = off_ptr[t + 1];
                            const int32_t cnt = a1 - a0;
                            if (cnt <= 0) {
                                std::memset(row, 0, (size_t)T_kv * sizeof(float));
                                continue;
                            }
                            const int32_t prefix = mask_prefix[t];
                            float m = add_mask_max(row, val_ptr + a0, tmp_v, prefix);
                            for (int32_t j = prefix; j < cnt; ++j) {
                                float x = row[col_ptr[a0 + j]] + val_ptr[a0 + j];
                                tmp_v[j] = x;
                                if (x > m) m = x;
                            }
                            std::memset(row + prefix, 0, (size_t)(T_kv - prefix) * sizeof(float));
                            float sum = exp_sub_max_inplace(tmp_v, cnt, m);
                            if (sum > 0.0f) {
                                float inv = 1.0f / sum;
                                for (int32_t j = 0; j < prefix; ++j) row[j] = tmp_v[j] * inv;
                                for (int32_t j = prefix; j < cnt; ++j) row[col_ptr[a0 + j]] = tmp_v[j] * inv;
                            } else {
                                std::memset(row, 0, (size_t)prefix * sizeof(float));
                            }
                        }
                    } else {
                        for (int32_t t = 0; t < T; ++t) {
                            float * row = scores + (size_t)t * T_kv;
                            const int32_t limit = mask_f32 ? T_kv : (kv_base + t + 1);
                            float m = -INFINITY;
                            if (mask_f32) {
                                const float * mrow = mask_f32 + (size_t)t * T_kv;
                                m = add_mask_max(row, mrow, row, T_kv);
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
                    }
                    mitsume_cpu::cpu_sgemm_nn(T, hd, T_kv, 1.0f, scores, T_kv, v, ld, 0.0f,
                                              attn_buf.data() + (size_t)h * hd, D);
                }
            };
#if defined(__APPLE__)
            // Accelerate manages its own workers. Avoid simultaneous BLAS
            // calls and the extra GCD barrier between layer projections.
            constexpr bool parallel_heads = false;
#else
            const bool parallel_heads = (int64_t)T * T_kv * hd >= 32768;
#endif
            if (parallel_heads) mitsume_cpu::parallel_for_range(H, 2, run_attention, 1);
            else run_attention(0, H);

            // Once final-layer attention has consumed all prefix K/V, only
            // the last prefix state and the DAG can reach a score. The
            // remaining operations are row-wise. Preserve GELU tail handling
            // for unusual FFN widths that are not SIMD-aligned.
            const int32_t skip = (l == L - 1 && blk.ffn_dim % 16 == 0) ? unused_prefix : 0;
            const int32_t rows = T - skip;
            float * residual = x_buf.data() + (size_t)skip * D;

            // 4. Out-proj + fused residual add & LN2 / RMSNorm2!
            attention.proj.matmul(attn_buf.data() + (size_t)skip * D, (size_t)rows, tmp_d_buf.data(), lhs_scratch);
            const float * ln2_b_ptr = blk.ln2_b.empty() ? nullptr : blk.ln2_b.data();
            parallel_for_chunks(rows, 256, [&](int32_t t0, int32_t t1) {
                if (ln2_b_ptr) {
                    for (int32_t t = t0; t < t1; ++t) {
                        add_and_layernorm_row_f32(residual + (size_t)t * D, tmp_d_buf.data() + (size_t)t * D,
                                                  D, blk.ln2_w.data(), ln2_b_ptr, norm_buf.data() + (size_t)t * D);
                    }
                } else {
                    const size_t start = (size_t)t0 * D;
                    rmsnorm_rows<true>(residual + start, tmp_d_buf.data() + start, residual + start,
                                       t1 - t0, D, blk.ln2_w.data(), norm_buf.data() + start);
                }
            });

            // 5. FFN: SwiGLU (fused gate+up matmul -> silu(g)*u) or standard GELU(erf), then fc2 + residual add
            const int32_t F = blk.ffn_dim;
            if (is_swiglu) {
                blk.fc1.matmul(norm_buf.data(), (size_t)rows, hid2_buf.data(), lhs_scratch);
                auto run_swiglu = [&](int32_t t0, int32_t t1) {
                    for (int32_t t = t0; t < t1; ++t) {
                        const float * g = hid2_buf.data() + (size_t)t * (2 * F);
                        const float * u = g + F;
                        float * out = hid_buf.data() + (size_t)t * F;
#if defined(__x86_64__) || defined(_M_X64)
                        if (mitsume_cpu::cpu_features().avx2_fma) {
                            mitsume_cpu::swiglu_row_avx2(g, u, out, F);
                            continue;
                        }
#endif
                        int32_t j = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
                        // Keep the scalar libm exp for exact rounding. Separate
                        // it from division so adjacent lanes divide in parallel.
                        for (; j + 16 <= F; j += 16) {
                            float denom[16];
                            for (int k = 0; k < 16; ++k) denom[k] = 1.0f + std::exp(-g[j + k]);
                            for (int k = 0; k < 16; ++k) out[j + k] = (g[j + k] / denom[k]) * u[j + k];
                        }
#endif
                        for (; j < F; ++j) {
                            const float gv = g[j];
                            out[j] = (gv / (1.0f + std::exp(-gv))) * u[j];
                        }
                    }
                };
#if defined(__aarch64__) || defined(_M_ARM64)
                if ((size_t)rows * F >= 8192) mitsume_cpu::parallel_for_range(rows, 2, run_swiglu, 4);
#elif defined(__x86_64__) || defined(_M_X64)
                // Even a short exact-trie pass has hundreds of expf calls
                // per row. Let the existing pool split at row boundaries.
                if ((size_t)rows * F >= 2048) mitsume_cpu::parallel_for_range(rows, 2, run_swiglu, 1);
#else
                if ((size_t)rows * F >= 32768) parallel_for_chunks(rows, 16, run_swiglu);
#endif
                else run_swiglu(0, rows);
            } else {
                blk.fc1.matmul(norm_buf.data(), (size_t)rows, hid_buf.data(), lhs_scratch);
                if ((size_t)rows * (size_t)F >= 32768) {
                    parallel_for_chunks(rows, 16, [&](int32_t t0, int32_t t1) {
                        fast_gelu_erf_f32(hid_buf.data() + (size_t)t0 * F, (size_t)(t1 - t0) * F);
                    });
                } else {
                    fast_gelu_erf_f32(hid_buf.data(), (size_t)rows * F);
                }
            }
            if (use_sme2) {
                blk.fc2.matmul(hid_buf.data(), (size_t)rows, tmp_d_buf.data(), lhs_scratch);
#if defined(__APPLE__)
                vDSP_vadd(residual, 1, tmp_d_buf.data(), 1, residual, 1, (vDSP_Length)((size_t)rows * D));
#else
                for (size_t i = 0; i < ((size_t)rows * D); ++i) residual[i] += tmp_d_buf[i];
#endif
            } else {
                // Fused residual accumulate directly into x_buf (beta=1.0f -> skips tmp_d_buf write & read!)
                blk.fc2.matmul(hid_buf.data(), (size_t)rows, residual, lhs_scratch, 1.0f);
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
        const float * low = u_states;
        if (emb_dim != cfg.d_model) {
            const size_t ul = (size_t)U * emb_dim;
            if (u_low_buf.size() < ul) u_low_buf.resize(ul);
            emb_proj_out.matmul(u_states, (size_t)U, u_low_buf.data(), lhs_scratch);
            low = u_low_buf.data();
        }

        // A block of rows at a time: a row is 30 KB of logits, and a long reading asks for hundreds.
        constexpr int32_t ROWS = 64;
        const size_t need = (size_t)std::min(U, ROWS) * out_vocab;
        if (logits_buf.size() < need) logits_buf.resize(need);
        if (lse_buf.size() < (size_t)ROWS) lse_buf.resize(ROWS);
        for (int32_t u0 = 0; u0 < U; u0 += ROWS) {
            const int32_t rows = std::min(ROWS, U - u0);
            emb_head.matmul(low + (size_t)u0 * emb_dim, (size_t)rows, logits_buf.data(), lhs_scratch);
            row_logsumexp_f32(logits_buf.data(), rows, out_vocab, out_vocab, lse_buf.data());
            for (size_t i = 0; i < n_queries; ++i) {
                const int32_t lr = local_rows[i] - u0;
                const int32_t tok = q_toks[i];
                if (lr >= 0 && lr < rows && tok >= 0 && tok < out_vocab) {
                    out_logprobs[i] = logits_buf[(size_t)lr * out_vocab + tok] - lse_buf[lr];
                } else if (u0 == 0 && (local_rows[i] < 0 || local_rows[i] >= U || tok < 0 || tok >= out_vocab)) {
                    out_logprobs[i] = -30.0f;
                }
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

    // Exclude the trailing SEP so at least the final prefix state is fresh.
    int32_t reusable_prefix(const int32_t * ids, int32_t count) const {
        const int32_t limit = std::min(count, (int32_t)cached_prefix_ids.size()) - 1;
        int32_t n = 0;
        while (n < limit && cached_prefix_ids[n] == ids[n]) ++n;
        return n >= 2 ? n : 0;
    }

    int32_t prefill_prefix(const int32_t * prefix_ids, size_t prefix_len) {
        if (!prefix_ids || prefix_len == 0) return -1;
        if (cached_prefix_ids.size() == prefix_len &&
            std::memcmp(cached_prefix_ids.data(), prefix_ids, prefix_len * sizeof(int32_t)) == 0) {
            return 0;
        }
        const int32_t P = (int32_t)prefix_len;
        const int32_t D = cfg.d_model;
        const int32_t common = reusable_prefix(prefix_ids, P);
        const int32_t delta = P - common;
        std::vector<int32_t> pos(delta);
        for (int32_t i = 0; i < delta; ++i) pos[i] = common + i;
        run_layers(prefix_ids + common, pos.data(), delta, nullptr, common, true, nullptr, delta - 1);
        cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
        prefix_last.resize(D);
        layernorm_rows(x_buf.data() + (size_t)(delta - 1) * D, 1, D, norm_w.data(),
                       norm_b.empty() ? nullptr : norm_b.data(), prefix_last.data());
        cached_dag_len = 0;
        exact_dag_trie.clear();
        return 0;
    }

    int32_t eval_dag_forward(
        const int32_t * prefix_ids, size_t prefix_len,
        const int32_t * dag_toks, const int32_t * dag_pos, size_t dag_len,
        size_t reuse_tokens,
        const float * mask_f32, size_t mask_rows, size_t /*mask_cols*/,
        const int32_t * q_rows, const int32_t * q_toks, size_t n_queries,
        float * out_logprobs
    ) {
        if (dag_len == 0) return -1;
        const int32_t P = (int32_t)prefix_len;
        const int32_t M = (int32_t)dag_len;
        const int32_t R = (int32_t)reuse_tokens;
        const int32_t D = cfg.d_model;
        const bool prefix_cached = (cached_prefix_ids.size() == prefix_len &&
                                    std::memcmp(cached_prefix_ids.data(), prefix_ids, prefix_len * sizeof(int32_t)) == 0);
        const DagReuse reuse = dag_reuse(prefix_cached, cached_dag_len, P, M, R, mask_rows);
        if (reuse == DagReuse::OutOfStep) return -1;

        std::vector<int32_t> unique_rows, local_rows;
        if (n_queries > 0) {
            dedup_rows(1 + M, q_rows, n_queries, unique_rows, local_rows);
        }
        const int32_t U = (int32_t)unique_rows.size();

        if (reuse != DagReuse::All) {
            const float * b = norm_b.empty() ? nullptr : norm_b.data();
            dag_norm.resize((size_t)M * D);
            if (reuse != DagReuse::None) {
                const int32_t reused = reuse == DagReuse::Tail ? R : 0;
                run_layers(dag_toks + reused, dag_pos + reused, M - reused, mask_f32, P + reused, true);
                layernorm_rows(x_buf.data(), M - reused, D, norm_w.data(), b,
                               dag_norm.data() + (size_t)reused * D);
                if (reused) {
                    // Only the suffix mask is available in this case.
                    exact_dag_trie.clear();
                } else {
                    index_exact_dag_nodes(P, dag_toks, dag_pos, M, mask_f32, 0, P + M);
                }
            } else {
                const int32_t common = reusable_prefix(prefix_ids, P);
                const int32_t delta = P - common;
                const int32_t T = delta + M;
                std::vector<int32_t> toks(T), pos(T);
                std::memcpy(toks.data(), prefix_ids + common, (size_t)delta * sizeof(int32_t));
                std::memcpy(toks.data() + delta, dag_toks, (size_t)M * sizeof(int32_t));
                for (int32_t p = 0; p < delta; ++p) pos[p] = common + p;
                std::memcpy(pos.data() + delta, dag_pos, (size_t)M * sizeof(int32_t));
                const float * mask = mask_f32 ? mask_f32 + (size_t)common * (P + M) : nullptr;
                run_layers(toks.data(), pos.data(), T, mask, common, true, nullptr, delta - 1);
                cached_prefix_ids.assign(prefix_ids, prefix_ids + P);
                prefix_last.resize(D);
                layernorm_rows(x_buf.data() + (size_t)(delta - 1) * D, 1, D, norm_w.data(), b, prefix_last.data());
                layernorm_rows(x_buf.data() + (size_t)delta * D, M, D, norm_w.data(), b, dag_norm.data());
                index_exact_dag_nodes(P, dag_toks, dag_pos, M, mask_f32, P, P + M);
            }
            cached_dag_len = M;
        }
        if (U > 0) {
            if (u_states_buf.size() < (size_t)U * D) u_states_buf.resize((size_t)U * D);
            for (int32_t u = 0; u < U; ++u) {
                const int32_t r = unique_rows[u];
                const float * src = (r == 0) ? prefix_last.data() : (dag_norm.data() + (size_t)(r - 1) * D);
                std::memcpy(u_states_buf.data() + (size_t)u * D, src, (size_t)D * sizeof(float));
            }
            project_and_gather(u_states_buf.data(), U, local_rows, q_toks, n_queries, out_logprobs);
        }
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

        run_layers(toks, pos, T, mask_f32);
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
            run_layers(new_toks.data(), new_pos.data(), M_new, mask.data(), P, false, &reused_dag_ids);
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

        run_layers(trie_toks.data(), trie_pos.data(), M, mask.data());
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
