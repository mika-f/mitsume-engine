#pragma once

#include "mitsume_ggml.h"
#include "cpu_kernels.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#ifdef MITSUME_GGML_USE_BLAS
#include "ggml-blas.h"
#endif
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define MITSUME_PAGE_VEC_MMAP 1
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mitsume_ggml {

inline void set_err(char * buf, size_t cap, const std::string & msg) {
    if (buf && cap > 0) {
        std::snprintf(buf, cap, "%s", msg.c_str());
    }
}

inline int env_int(const char * key, int fallback) {
    const char * v = std::getenv(key);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}

inline int default_threads(int requested) {
    if (requested > 0) return requested;
    int env_t = env_int("MITSUME_GGML_THREADS", 0);
    if (env_t > 0) return std::min(env_t, 32);
#if defined(__APPLE__)
    // On Apple Silicon (hybrid P+E cores), match performance-core count to avoid E-core barrier stragglers.
    int perf_cores = 0;
    size_t sz = sizeof(perf_cores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &perf_cores, &sz, nullptr, 0) == 0 && perf_cores > 0) {
        return std::min(perf_cores, 8);
    }
#endif
    int hw = (int)std::thread::hardware_concurrency();
    if (hw <= 1) return 1;
    // On hybrid/SMT CPUs, ~half to 8 threads avoids contention on small IME matrices.
    return std::min(std::max(hw / 2, 2), 8);
}

struct SharedThreadpool {
    ggml_threadpool_t raw = nullptr;
    int n_threads = 1;

    explicit SharedThreadpool(int nt) : n_threads(nt) {
        ggml_threadpool_params params = ggml_threadpool_params_default(nt);
        // poll=0 yields P-cores immediately between graphs so GCD/Accelerate stages never contend.
        params.poll = 0;
        raw = ggml_threadpool_new(&params);
    }
    ~SharedThreadpool() {
        if (raw) ggml_threadpool_free(raw);
    }
    SharedThreadpool(const SharedThreadpool &) = delete;
    SharedThreadpool & operator=(const SharedThreadpool &) = delete;
};

inline std::shared_ptr<SharedThreadpool> acquire_cpu_threadpool(int n_threads) {
    if (n_threads <= 1) return nullptr;
    static std::mutex mu;
    static std::unordered_map<int, std::weak_ptr<SharedThreadpool>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto & weak = cache[n_threads];
    auto sp = weak.lock();
    if (!sp) {
        sp = std::make_shared<SharedThreadpool>(n_threads);
        weak = sp;
    }
    return sp;
}

inline void quiet_log_cb(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

/// Manages backend(s), optional BLAS accelerator (Apple Accelerate AMX / OpenBLAS), shared CPU threadpool,
/// and either a single-backend gallocr or a zero-copy host BLAS+CPU scheduler.
struct BackendRunner {
    ggml_backend_t backend = nullptr;
    ggml_backend_t blas_backend = nullptr;
    ggml_gallocr_t gallocr = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::shared_ptr<SharedThreadpool> threadpool;
    std::string name;
    bool is_cpu = false;
    bool is_metal = false;
    bool use_blas = false;

    /// Opens the GPU backend compiled in, if any. `backend` stays null when there is no usable GPU or `device_mode`
    /// forces CPU.
    void init_gpu(int device_mode) {
        static bool log_init = false;
        if (!log_init) {
            if (!std::getenv("MITSUME_GGML_LOG")) {
                ggml_log_set(quiet_log_cb, nullptr);
            }
            log_init = true;
        }
        if (device_mode != MG_DEVICE_CPU) {
#ifdef GGML_USE_CUDA
            if (!backend) {
                backend = ggml_backend_cuda_init(0);
                if (backend) name = "ggml-cuda";
            }
#endif
#ifdef GGML_USE_VULKAN
            if (!backend) {
                backend = ggml_backend_vk_init(0);
                if (backend) name = "ggml-vulkan";
            }
#endif
#ifdef GGML_USE_METAL
            if (!backend) {
                backend = ggml_backend_metal_init();
                if (backend) {
                    is_metal = true;
                    name = "ggml-metal";
                }
            }
#endif
        }
    }

    void init(int device_mode, int n_threads, size_t max_graph_nodes = 4096, bool allow_blas = true) {
        init_gpu(device_mode);
        if (!backend) {
            const int nt = default_threads(n_threads);
            backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(backend, nt);
            threadpool = acquire_cpu_threadpool(nt);
            if (threadpool && threadpool->raw) {
                ggml_backend_cpu_set_threadpool(backend, threadpool->raw);
            }
            is_cpu = true;
            name = "ggml-cpu(" + std::to_string(nt) + "t)";
#ifdef MITSUME_GGML_USE_BLAS
            if (allow_blas) {
                blas_backend = ggml_backend_blas_init();
                if (blas_backend) {
                    ggml_backend_blas_set_n_threads(blas_backend, nt);
                    ggml_backend_t backends[2] = {blas_backend, backend};
                    ggml_backend_buffer_type_t bufts[2] = {
                        ggml_backend_cpu_buffer_type(),
                        ggml_backend_cpu_buffer_type(),
                    };
                    sched = ggml_backend_sched_new(backends, bufts, 2, max_graph_nodes, false, true);
                    if (sched) {
                        use_blas = true;
                        name += "+blas";
                    } else {
                        ggml_backend_free(blas_backend);
                        blas_backend = nullptr;
                    }
                }
            }
#endif
        }
        if (!sched) {
            gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
    }

    std::vector<ggml_tensor *> pinned_cpu_ops;

    void pin_to_cpu(ggml_tensor * t) {
        if (sched && t) pinned_cpu_ops.push_back(t);
    }

    void alloc_graph(ggml_cgraph * gf, bool same_topology = false) {
        if (sched) {
            ggml_backend_sched_reset(sched);
            for (ggml_tensor * t : pinned_cpu_ops) {
                ggml_backend_sched_set_tensor_backend(sched, t, backend);
            }
            // Two host backends (BLAS + CPU) share the same buffer_type, so ggml_backend_sched_alloc_splits
            // cannot detect BLAS<->CPU backend-id flips across dynamic batch sizes (e.g. M crossing 32).
            // Reserving (fast no-op realloc when existing buffer suffices) guarantees valid chunks every time.
            ggml_backend_sched_reserve(sched, gf);
            for (ggml_tensor * t : pinned_cpu_ops) {
                ggml_backend_sched_set_tensor_backend(sched, t, backend);
            }
            pinned_cpu_ops.clear();
            ggml_backend_sched_alloc_graph(sched, gf);
        } else {
            pinned_cpu_ops.clear();
            // A single-buffer gallocr can grow the plan automatically. Its
            // size checks alone cannot distinguish all graphs with equal node
            // counts, so reuse only when the caller guarantees the same layout.
            if (!same_topology) ggml_gallocr_reserve(gallocr, gf);
            ggml_gallocr_alloc_graph(gallocr, gf);
        }
    }

    void compute_graph(ggml_cgraph * gf) {
        if (sched) {
            ggml_backend_sched_graph_compute(sched, gf);
        } else {
            ggml_backend_graph_compute(backend, gf);
        }
    }

    ~BackendRunner() {
        if (sched) ggml_backend_sched_free(sched);
        if (gallocr) ggml_gallocr_free(gallocr);
        if (blas_backend) ggml_backend_free(blas_backend);
        if (backend) ggml_backend_free(backend);
    }
};

/// Runtime check for ARM64 SME2 support (e.g. Apple M4+). `MITSUME_GGML_NO_SME2=1` turns it off, to run what CPUs
/// without it run.
inline bool has_arm_sme2() {
    if (env_int("MITSUME_GGML_NO_SME2", 0) != 0) return false;
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
    int sme2 = 0;
    size_t sz = sizeof(sme2);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &sz, nullptr, 0) == 0 && sme2 != 0) {
        return true;
    }
#endif
    return false;
}

/// What of the cache a forward plan may use. The plan says by its mask what it takes for cached: none for all of the
/// `m` tokens, the last `m - reuse` rows, all `m` rows of the DAG, or the rows of the prefix too for nothing.
enum class DagReuse { None, Prefix, Tail, All, OutOfStep };

inline DagReuse dag_reuse(bool prefix_cached, int32_t cached_dag_len, int32_t p, int32_t m, int32_t reuse, size_t mask_rows) {
    // Also when the ids are cached: the plan may tell contexts apart that have the same ids.
    if (mask_rows == (size_t)(p + m)) return DagReuse::None;
    if (!prefix_cached) return DagReuse::OutOfStep;
    // More may be cached than the plan has: after a deletion the DAG can be the start of the last one.
    if (reuse == m) return cached_dag_len >= m ? DagReuse::All : DagReuse::OutOfStep;
    if (reuse >= 2) return cached_dag_len >= reuse ? DagReuse::Tail : DagReuse::OutOfStep;
    return DagReuse::Prefix;
}

/// Returns ggml's `CPU_REPACK` buffer type if compiled in and available on this CPU.
inline ggml_backend_buffer_type_t get_cpu_repack_buft() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    if (!reg) return nullptr;
    auto fn = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) return nullptr;
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    if (!dev) return nullptr;
    ggml_backend_buffer_type_t * bufts = fn(dev);
    if (!bufts) return nullptr;
    for (size_t i = 0; bufts[i] != nullptr; ++i) {
        const char * name = ggml_backend_buft_name(bufts[i]);
        if (name && std::strcmp(name, "CPU_REPACK") == 0) {
            return bufts[i];
        }
    }
    return nullptr;
}

/// Checks whether a 2D weight tensor `(ne0, ne1)` of `type` has an optimal SIMD kernel in `CPU_REPACK`
/// (mirrors `third_party/ggml/src/ggml-cpu/repack.cpp:ggml_repack_get_optimal_repack_type`).
inline bool can_cpu_repack(ggml_type type, int64_t ne1) {
    if (ne1 <= 0) return false;
    switch (type) {
        case GGML_TYPE_Q4_0:
            if ((ggml_cpu_has_avx2() ||
                 (ggml_cpu_has_sve() && ggml_cpu_has_matmul_int8() && ggml_cpu_get_sve_cnt() == 32)) &&
                (ne1 % 8 == 0)) {
                return true;
            }
            if (ggml_cpu_has_neon() && (ggml_cpu_has_matmul_int8() || ggml_cpu_has_dotprod()) && (ne1 % 4 == 0)) {
                return true;
            }
            if (ggml_cpu_has_vxe() && (ne1 % 4 == 0)) {
                return true;
            }
            return false;
        case GGML_TYPE_Q4_K:
            if (ggml_cpu_has_avx2() && (ne1 % 8 == 0)) return true;
            if (ggml_cpu_has_neon() && (ggml_cpu_has_matmul_int8() || ggml_cpu_has_dotprod()) && (ne1 % 8 == 0)) {
                return true;
            }
            return false;
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            if (ggml_cpu_has_neon() && (ggml_cpu_has_matmul_int8() || ggml_cpu_has_dotprod()) && (ne1 % 8 == 0)) {
                return true;
            }
            return false;
        case GGML_TYPE_Q8_0:
            if (ggml_cpu_has_neon() && (ggml_cpu_has_matmul_int8() || ggml_cpu_has_dotprod()) && (ne1 % 4 == 0)) {
                return true;
            }
            return false;
        default:
            return false;
    }
}

/// Allocator of the buffers that only loading uses and of the scratch buffers that grow. Large ones are mapped on their
/// own, so freeing them gives the pages back at once: malloc keeps large freed blocks dirty, and they would count for
/// the process's whole life (an iOS keyboard extension is killed over that number).
template <class T>
struct PageAllocator {
    using value_type = T;
    static constexpr size_t MIN_MAPPED = 64 * 1024;
    PageAllocator() = default;
    template <class U>
    PageAllocator(const PageAllocator<U> &) {}
    T * allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
#ifdef MITSUME_PAGE_VEC_MMAP
        if (bytes >= MIN_MAPPED) {
            void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            return (T *)p;
        }
#endif
        return (T *)::operator new(bytes);
    }
    void deallocate(T * p, size_t n) {
#ifdef MITSUME_PAGE_VEC_MMAP
        if (n * sizeof(T) >= MIN_MAPPED) {
            munmap(p, n * sizeof(T));
            return;
        }
#endif
        ::operator delete(p);
    }
    template <class U>
    bool operator==(const PageAllocator<U> &) const { return true; }
    template <class U>
    bool operator!=(const PageAllocator<U> &) const { return false; }
};
template <class T>
using PageVec = std::vector<T, PageAllocator<T>>;

/// A tensor (F32 or F16) as a flat row-major FP32 vector, in a buffer for loading only (`view_to_host` for one to keep).
template <class V = PageVec<float>>
inline V view_to_f32(const MgTensorView & v) {
    size_t n = 1;
    for (int i = 0; i < v.ndim; ++i) n *= (size_t)v.shape[i];
    V out(n);
    if (v.dtype == 0) {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == 1) {
        const ggml_fp16_t * src = (const ggml_fp16_t *)v.data;
        ggml_fp16_to_fp32_row(src, out.data(), (int64_t)n);
    } else {
        std::memset(out.data(), 0, n * sizeof(float));
    }
    return out;
}

inline std::vector<float> view_to_host(const MgTensorView & v) {
    return view_to_f32<std::vector<float>>(v);
}

/// Load a 2D row-major `[expected_rows, expected_cols]` weight matrix from `tmap`, supporting both
/// dense F32/F16 (`prefix + ".weight"`) and pre-quantized MLX Affine INT2/INT4/INT8 (`U32` `.weight`
/// plus F16/F32 `.scales` and `.biases`).
inline bool load_matrix_f32(
    const std::unordered_map<std::string, MgTensorView> & tmap,
    const std::string & prefix,
    int64_t expected_rows,
    int64_t expected_cols,
    PageVec<float> & out,
    std::string & err
) {
    const std::string w_name = prefix + ".weight";
    auto it_w = tmap.find(w_name);
    if (it_w == tmap.end()) {
        err = "charlm missing tensor: " + w_name;
        return false;
    }
    const MgTensorView & vw = it_w->second;
    if (vw.ndim != 2 || vw.shape[0] != expected_rows) {
        err = "charlm bad weight shape for " + w_name;
        return false;
    }
    if (vw.dtype == 0 || vw.dtype == 1) {
        if (vw.shape[1] != expected_cols) {
            err = "charlm bad dense weight cols for " + w_name;
            return false;
        }
        out = view_to_f32(vw);
        return true;
    }
    if (vw.dtype == 3) {
        // MLX Affine quantized: weight is U32 [M, K / pack_factor], scales/biases are F16/F32 [M, K / group_size].
        auto it_s = tmap.find(prefix + ".scales");
        auto it_b = tmap.find(prefix + ".biases");
        if (it_s == tmap.end() || it_b == tmap.end()) {
            err = "charlm quantized U32 tensor missing scales/biases: " + prefix;
            return false;
        }
        const MgTensorView & vs = it_s->second;
        const MgTensorView & vb = it_b->second;
        if (vs.ndim != 2 || vb.ndim != 2 ||
            vs.shape[0] != expected_rows || vb.shape[0] != expected_rows ||
            vs.shape[1] != vb.shape[1] || vs.shape[1] <= 0 ||
            (vs.dtype != 0 && vs.dtype != 1) || (vb.dtype != 0 && vb.dtype != 1)) {
            err = "charlm invalid scales/biases for " + prefix;
            return false;
        }
        const int64_t k_packed = vw.shape[1];
        if (k_packed <= 0 || expected_cols % k_packed != 0) {
            err = "charlm bad packed cols for " + w_name;
            return false;
        }
        const int64_t pack_factor = expected_cols / k_packed;
        if (pack_factor != 4 && pack_factor != 8 && pack_factor != 16) {
            err = "charlm unsupported MLX pack_factor=" + std::to_string(pack_factor) + " for " + w_name;
            return false;
        }
        const int bits = (int)(32 / pack_factor);
        const uint32_t mask = (1u << bits) - 1u;
        const int64_t n_groups = vs.shape[1];
        if (expected_cols % n_groups != 0) {
            err = "charlm cols not divisible by scales groups for " + prefix;
            return false;
        }
        const int64_t group_size = expected_cols / n_groups;
        if (vw.nbytes < (size_t)expected_rows * (size_t)k_packed * sizeof(uint32_t)) {
            err = "charlm truncated U32 buffer for " + w_name;
            return false;
        }

        const PageVec<float> scales = view_to_f32(vs);
        const PageVec<float> biases = view_to_f32(vb);
        const uint32_t * w_u32 = (const uint32_t *)vw.data;
        out.resize((size_t)expected_rows * (size_t)expected_cols);

        for (int64_t m = 0; m < expected_rows; ++m) {
            const uint32_t * w_row = w_u32 + (size_t)m * (size_t)k_packed;
            const float * s_row = scales.data() + (size_t)m * (size_t)n_groups;
            const float * b_row = biases.data() + (size_t)m * (size_t)n_groups;
            float * o_row = out.data() + (size_t)m * (size_t)expected_cols;
            for (int64_t kp = 0; kp < k_packed; ++kp) {
                const uint32_t packed = w_row[kp];
                const int64_t k_base = kp * pack_factor;
                for (int p = 0; p < pack_factor; ++p) {
                    const int64_t k = k_base + p;
                    const int64_t g = k / group_size;
                    const uint32_t q = (packed >> (bits * p)) & mask;
                    o_row[k] = (float)q * s_row[g] + b_row[g];
                }
            }
        }
        return true;
    }
    err = "charlm unsupported weight dtype=" + std::to_string(vw.dtype) + " for " + w_name;
    return false;
}

/// Fold optional low-rank LoRA delta `B [rows, r] @ A [r, cols]` into row-major `w [rows, cols]`.
inline bool apply_optional_lora_f32(
    const std::unordered_map<std::string, MgTensorView> & tmap,
    const std::string & layer_prefix,
    const std::string & proj_name,
    int64_t rows,
    int64_t cols,
    PageVec<float> & w,
    std::string & err
) {
    const std::string a_name = layer_prefix + proj_name + "_a.weight";
    const std::string b_name = layer_prefix + proj_name + "_b.weight";
    auto it_a = tmap.find(a_name);
    auto it_b = tmap.find(b_name);
    if (it_a == tmap.end() && it_b == tmap.end()) return true;
    if (it_a == tmap.end() || it_b == tmap.end()) {
        err = "charlm mismatched LoRA pair for " + layer_prefix + proj_name;
        return false;
    }
    const MgTensorView & va = it_a->second;
    const MgTensorView & vb = it_b->second;
    if (va.ndim != 2 || vb.ndim != 2 || va.shape[1] != cols || vb.shape[0] != rows || va.shape[0] != vb.shape[1]) {
        err = "charlm bad LoRA shape for " + layer_prefix + proj_name;
        return false;
    }
    const int64_t r = va.shape[0];
    const PageVec<float> a = view_to_f32(va); // [r, cols]
    const PageVec<float> b = view_to_f32(vb); // [rows, r]
    for (int64_t o = 0; o < rows; ++o) {
        float * w_row = w.data() + (size_t)o * (size_t)cols;
        const float * b_row = b.data() + (size_t)o * (size_t)r;
        for (int64_t k = 0; k < r; ++k) {
            const float bk = b_row[k];
            const float * a_row = a.data() + (size_t)k * (size_t)cols;
            for (int64_t i = 0; i < cols; ++i) {
                w_row[i] += bk * a_row[i];
            }
        }
    }
    return true;
}

/// Load CharLM embedding table into FP32 [emb_rows, emb_dim], supporting BOTH:
/// - Standard or factorized tied embedding (`emb.weight [V, E]`)
/// - 2-Band Adaptive Tied Embedding (`emb_head.weight [C, D]` + `emb_tail.weight [V-C, Td]` + `emb_tail_proj.weight [D, Td]`)
///   expanded once at model load into `[V, D]` so all inference hot paths stay uniform and zero-overhead.
inline bool load_charlm_emb_f32(
    const std::unordered_map<std::string, MgTensorView> & tmap,
    int32_t D,
    PageVec<float> & emb_f32,
    int32_t & emb_rows,
    int32_t & emb_dim,
    std::string & err
) {
    auto it_std = tmap.find("emb.weight");
    if (it_std != tmap.end()) {
        emb_f32 = view_to_f32(it_std->second);
        emb_rows = (int32_t)it_std->second.shape[0];
        emb_dim = (int32_t)it_std->second.shape[1];
        return true;
    }
    auto it_h = tmap.find("emb_head.weight");
    auto it_t = tmap.find("emb_tail.weight");
    auto it_p = tmap.find("emb_tail_proj.weight");
    if (it_h == tmap.end() || it_t == tmap.end() || it_p == tmap.end()) {
        err = "charlm missing emb.weight (or adaptive emb_head/emb_tail/emb_tail_proj)";
        return false;
    }
    const MgTensorView & vh = it_h->second;
    const MgTensorView & vt = it_t->second;
    const MgTensorView & vp = it_p->second;
    if (vh.ndim != 2 || vt.ndim != 2 || vp.ndim != 2 ||
        vh.shape[1] != D || vp.shape[0] != D || vp.shape[1] != vt.shape[1]) {
        err = "charlm bad adaptive embedding shapes";
        return false;
    }
    const int32_t cut = (int32_t)vh.shape[0];
    const int32_t n_tail = (int32_t)vt.shape[0];
    const int32_t td = (int32_t)vt.shape[1];
    const PageVec<float> h_f = view_to_f32(vh);
    const PageVec<float> t_f = view_to_f32(vt);
    const PageVec<float> p_f = view_to_f32(vp); // [D, td]
    emb_rows = cut + n_tail;
    emb_dim = D;
    emb_f32.resize((size_t)emb_rows * (size_t)D);
    std::memcpy(emb_f32.data(), h_f.data(), h_f.size() * sizeof(float));
    // tail_full[r, d] = sum_k t_f[r, k] * p_f[d, k]
    for (int32_t r = 0; r < n_tail; ++r) {
        const float * trow = t_f.data() + (size_t)r * (size_t)td;
        float * out = emb_f32.data() + (size_t)(cut + r) * (size_t)D;
        for (int32_t d = 0; d < D; ++d) {
            const float * prow = p_f.data() + (size_t)d * (size_t)td;
            float acc = 0.0f;
            for (int32_t k = 0; k < td; ++k) acc += trow[k] * prow[k];
            out[d] = acc;
        }
    }
    return true;
}

/// Load one CharLM Transformer layer `l` into FP32 vectors, supporting:
/// - Standard unique layers (`blocks.{l}.*`) & Relaxed Recursive / Sandwich-Loop (`layer_map` + `layers.{l}.*` + LoRA)
/// - LayerNorm (`ln1.bias` present) or RMSNorm (`ln1.bias` absent)
/// - MHA or GQA (`qkv_out = (heads + 2 * kv_heads) * hd`)
/// - GELU FFN (`fc1/fc2`) or SwiGLU FFN (`fc_gate/fc_up/fc_down`, where `w_fc1` receives `fc_up` and `w_fc2` receives `fc_down`)
inline bool load_charlm_layer_f32(
    const std::unordered_map<std::string, MgTensorView> & tmap,
    int32_t l,
    int32_t D,
    int32_t qkv_out,
    int32_t F,
    const int32_t * layer_map,
    int32_t layer_map_len,
    const int32_t * attn_map,
    int32_t attn_map_len,
    const int32_t * ffn_map,
    int32_t ffn_map_len,
    bool use_rmsnorm,
    bool is_swiglu,
    int32_t & out_ffn,
    std::vector<float> & ln1_w,
    std::vector<float> & ln1_b,
    std::vector<float> & ln2_w,
    std::vector<float> & ln2_b,
    PageVec<float> & w_qkv,
    PageVec<float> & w_proj,
    PageVec<float> & w_fc_gate,
    PageVec<float> & w_fc1,
    PageVec<float> & w_fc2,
    std::string & err
) {
    auto get_req = [&](const std::string & name) -> const MgTensorView * {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            err = "charlm missing tensor: " + name;
            return nullptr;
        }
        return &it->second;
    };
    const std::string std_pfx = "blocks." + std::to_string(l) + ".";
    const bool is_decoupled = (tmap.find("attns.0.qkv.weight") != tmap.end());
    const bool is_recursive = (!is_decoupled &&
                               tmap.find(std_pfx + "ln1.weight") == tmap.end() &&
                               tmap.find("layers." + std::to_string(l) + ".ln1.weight") != tmap.end());
    std::string ln_pfx = std_pfx;
    std::string attn_pfx = std_pfx;
    std::string ffn_pfx = std_pfx;
    if (is_decoupled) {
        int32_t n_ua = 0;
        while (tmap.find("attns." + std::to_string(n_ua) + ".qkv.weight") != tmap.end()) ++n_ua;
        int32_t n_uf = 0;
        const std::string f_probe = is_swiglu ? ".fc_gate.weight" : ".fc1.weight";
        while (tmap.find("ffns." + std::to_string(n_uf) + f_probe) != tmap.end()) ++n_uf;
        if (n_ua <= 0 || n_uf <= 0) {
            err = "charlm decoupled model missing attns.0 or ffns.0";
            return false;
        }
        const int32_t ai = (attn_map && l < attn_map_len) ? attn_map[l] : (l % n_ua);
        const int32_t fi = (ffn_map && l < ffn_map_len) ? ffn_map[l] : (l % n_uf);
        ln_pfx = "layers." + std::to_string(l) + ".";
        attn_pfx = "attns." + std::to_string(ai) + ".";
        ffn_pfx = "ffns." + std::to_string(fi) + ".";
    } else if (is_recursive) {
        int32_t n_unique = 0;
        while (tmap.find("blocks." + std::to_string(n_unique) + ".qkv.weight") != tmap.end()) {
            ++n_unique;
        }
        if (n_unique <= 0) {
            err = "charlm recursive model has no blocks.0.qkv.weight";
            return false;
        }
        const int32_t bi = (layer_map && l < layer_map_len) ? layer_map[l] : (l % n_unique);
        ln_pfx = "layers." + std::to_string(l) + ".";
        attn_pfx = "blocks." + std::to_string(bi) + ".";
        ffn_pfx = attn_pfx;
    }
    const MgTensorView * v_ln1w = get_req(ln_pfx + "ln1.weight");
    const MgTensorView * v_ln2w = get_req(ln_pfx + "ln2.weight");
    if (!v_ln1w || !v_ln2w) return false;
    ln1_w = view_to_host(*v_ln1w);
    ln2_w = view_to_host(*v_ln2w);
    if (!use_rmsnorm) {
        const MgTensorView * v_ln1b = get_req(ln_pfx + "ln1.bias");
        const MgTensorView * v_ln2b = get_req(ln_pfx + "ln2.bias");
        if (!v_ln1b || !v_ln2b) return false;
        ln1_b = view_to_host(*v_ln1b);
        ln2_b = view_to_host(*v_ln2b);
    } else {
        ln1_b.clear();
        ln2_b.clear();
    }

    // Resolve actual per-layer FFN width (supports heterogeneous per-layer FFN widths!)
    int32_t F_layer = F;
    const std::string f_key = ffn_pfx + (is_swiglu ? "fc_gate.weight" : "fc1.weight");
    auto it_f = tmap.find(f_key);
    if (it_f != tmap.end() && it_f->second.ndim == 2) {
        F_layer = (int32_t)it_f->second.shape[0];
    }
    out_ffn = F_layer;

    if (!load_matrix_f32(tmap, attn_pfx + "qkv",  (int64_t)qkv_out, D, w_qkv,  err) ||
        !load_matrix_f32(tmap, attn_pfx + "proj", (int64_t)D,       D, w_proj, err)) {
        return false;
    }
    if (is_swiglu) {
        if (!load_matrix_f32(tmap, ffn_pfx + "fc_gate", (int64_t)F_layer, D, w_fc_gate, err) ||
            !load_matrix_f32(tmap, ffn_pfx + "fc_up",   (int64_t)F_layer, D, w_fc1,     err) ||
            !load_matrix_f32(tmap, ffn_pfx + "fc_down", (int64_t)D, F_layer, w_fc2,     err)) {
            return false;
        }
    } else {
        w_fc_gate.clear();
        if (!load_matrix_f32(tmap, ffn_pfx + "fc1", (int64_t)F_layer, D, w_fc1, err) ||
            !load_matrix_f32(tmap, ffn_pfx + "fc2", (int64_t)D, F_layer, w_fc2, err)) {
            return false;
        }
    }
    if (is_recursive || is_decoupled) {
        if (!apply_optional_lora_f32(tmap, ln_pfx, "qkv",  (int64_t)qkv_out, D, w_qkv,  err) ||
            !apply_optional_lora_f32(tmap, ln_pfx, "proj", (int64_t)D,       D, w_proj, err)) {
            return false;
        }
        if (is_swiglu) {
            if (!apply_optional_lora_f32(tmap, ln_pfx, "fc_gate", (int64_t)F_layer, D, w_fc_gate, err) ||
                !apply_optional_lora_f32(tmap, ln_pfx, "fc_up",   (int64_t)F_layer, D, w_fc1,     err) ||
                !apply_optional_lora_f32(tmap, ln_pfx, "fc_down", (int64_t)D, F_layer, w_fc2,     err)) {
                return false;
            }
        } else {
            if (!apply_optional_lora_f32(tmap, ln_pfx, "fc1", (int64_t)F_layer, D, w_fc1, err) ||
                !apply_optional_lora_f32(tmap, ln_pfx, "fc2", (int64_t)D, F_layer, w_fc2, err)) {
                return false;
            }
        }
    }
    return true;
}

/// Upload a 2D/1D float32 weight matrix into a ggml backend tensor (with parallel quantization for large 2D weights).
inline void upload_tensor_f32(ggml_tensor * t, const float * src) {
    const int64_t nrows = ggml_nrows(t);
    const int64_t ncols = t->ne[0];
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src, 0, (size_t)(nrows * ncols) * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        PageVec<ggml_fp16_t> tmp((size_t)(nrows * ncols));
        ggml_fp32_to_fp16_row(src, tmp.data(), nrows * ncols);
        ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
    } else {
        const size_t nbytes = ggml_nbytes(t);
        PageVec<uint8_t> qbuf(nbytes);
        const int n_threads = (nrows >= 256) ? std::min((int)std::thread::hardware_concurrency(), 8) : 1;
        if (n_threads <= 1) {
            ggml_quantize_chunk(t->type, src, qbuf.data(), 0, nrows, ncols, nullptr);
        } else {
            const size_t row_bytes = ggml_row_size(t->type, ncols);
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            int64_t chunk = (nrows + n_threads - 1) / n_threads;
            for (int tid = 0; tid < n_threads; ++tid) {
                int64_t r0 = tid * chunk;
                int64_t r1 = std::min(nrows, r0 + chunk);
                if (r0 >= r1) break;
                workers.emplace_back([=, &qbuf]() {
                    ggml_quantize_chunk(t->type, src + (size_t)r0 * ncols,
                                        qbuf.data() + (size_t)r0 * row_bytes,
                                        0, r1 - r0, ncols, nullptr);
                });
            }
            for (auto & th : workers) th.join();
        }
        ggml_backend_tensor_set(t, qbuf.data(), 0, nbytes);
    }
}

/// Exact LayerNorm(x, w, b, eps=1e-5) over ne[0].
inline ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps = 1e-5f) {
    ggml_tensor * y = b ? ggml_norm(ctx, x, eps) : ggml_rms_norm(ctx, x, 1e-6f);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

/// Linear layer: x [K, ...], weight [K, M] (PyTorch row-major [M, K]), optional bias [M].
/// When `prec_f32` is true (used on GPU backends to match CPU/PyTorch FP32 accumulation), forces FP32 src1/acc.
inline ggml_tensor * linear(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * w,
    ggml_tensor * b = nullptr,
    bool prec_f32 = false
) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (prec_f32) {
        ggml_prec_set_src(y, GGML_PREC_F32, 1);
    }
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

/// High-accuracy fast expf for non-positive inputs `x <= 0` (max rel error < 1.5e-7, auto-vectorizes cleanly).
inline float fast_expf_neg(float x) {
    if (x < -88.0f) return 0.0f;
    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.693145751953125f;
    const float ln2_lo  = 1.428606765330187e-6f;
    float kf = std::nearbyintf(x * inv_ln2);
    int32_t k = (int32_t)kf;
    float r = (x - kf * ln2_hi) - kf * ln2_lo;
    // Degree-5 minimax Taylor polynomial for exp(r)
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

/// Lightweight chunked parallel-for: Apple GCD on macOS, low-latency persistent FastThreadPool on Linux/Windows.
template <typename Fn>
inline void parallel_for_chunks(int32_t n, int32_t min_n, Fn && fn) {
    mitsume_cpu::parallel_for_range(n, min_n, std::forward<Fn>(fn), 16);
}

#if defined(__aarch64__) || defined(_M_ARM64)
/// 4-wide NEON fast expf for `x <= 0` (max rel error < 1.5e-7, branchless, exact 0 for x <= -88).
static inline float32x4_t fast_expf_neg_neon(float32x4_t x) {
    const float32x4_t vmin = vdupq_n_f32(-88.0f);
    const uint32x4_t alive = vcgtq_f32(x, vmin);
    x = vmaxq_f32(x, vmin);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, kf, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, kf, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), r, vdupq_n_f32(0.008333334f));
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t k = vcvtq_s32_f32(kf);
    float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(p, scale)), alive));
}

/// Fast NEON 4-wide LayerNorm over one row `xr[0..D]` -> `yr[0..D]` (supports in-place `xr == yr`).
static inline void layernorm_row_f32(const float * xr, int32_t D, const float * w, const float * b, float * yr) {
    const float inv_d = 1.0f / (float)D;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int32_t c = 0;
    for (; c + 8 <= D; c += 8) {
        s0 = vaddq_f32(s0, vld1q_f32(xr + c));
        s1 = vaddq_f32(s1, vld1q_f32(xr + c + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; c < D; ++c) sum += xr[c];
    const float mean = sum * inv_d;
    const float32x4_t vmean = vdupq_n_f32(mean);

    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    c = 0;
    for (; c + 8 <= D; c += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
    }
    float var = vaddvq_f32(vaddq_f32(v0, v1));
    for (; c < D; ++c) {
        float diff = xr[c] - mean;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    const float32x4_t vis = vdupq_n_f32(inv_std);

    c = 0;
    for (; c + 8 <= D; c += 8) {
        float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vmean), vis);
        float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c + 4), vmean), vis);
        vst1q_f32(yr + c,     vfmaq_f32(vld1q_f32(b + c),     d0, vld1q_f32(w + c)));
        vst1q_f32(yr + c + 4, vfmaq_f32(vld1q_f32(b + c + 4), d1, vld1q_f32(w + c + 4)));
    }
    for (; c < D; ++c) {
        yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
    }
}
/// Fused residual add `xr[c] += add[c]` + NEON 4-wide LayerNorm -> `yr[c]` in one pass over `xr`.
static inline void add_and_layernorm_row_f32(float * xr, const float * add, int32_t D,
                                             const float * w, const float * b, float * yr) {
    const float inv_d = 1.0f / (float)D;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int32_t c = 0;
    for (; c + 8 <= D; c += 8) {
        float32x4_t r0 = vaddq_f32(vld1q_f32(xr + c),     vld1q_f32(add + c));
        float32x4_t r1 = vaddq_f32(vld1q_f32(xr + c + 4), vld1q_f32(add + c + 4));
        vst1q_f32(xr + c,     r0);
        vst1q_f32(xr + c + 4, r1);
        s0 = vaddq_f32(s0, r0);
        s1 = vaddq_f32(s1, r1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; c < D; ++c) {
        float v = xr[c] + add[c];
        xr[c] = v;
        sum += v;
    }
    const float mean = sum * inv_d;
    const float32x4_t vmean = vdupq_n_f32(mean);

    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    c = 0;
    for (; c + 8 <= D; c += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
    }
    float var = vaddvq_f32(vaddq_f32(v0, v1));
    for (; c < D; ++c) {
        float diff = xr[c] - mean;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    const float32x4_t vis = vdupq_n_f32(inv_std);

    c = 0;
    for (; c + 8 <= D; c += 8) {
        float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vmean), vis);
        float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c + 4), vmean), vis);
        vst1q_f32(yr + c,     vfmaq_f32(vld1q_f32(b + c),     d0, vld1q_f32(w + c)));
        vst1q_f32(yr + c + 4, vfmaq_f32(vld1q_f32(b + c + 4), d1, vld1q_f32(w + c + 4)));
    }
    for (; c < D; ++c) {
        yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
    }
}
#elif defined(__x86_64__) || defined(_M_X64)
static inline void layernorm_row_f32(const float * xr, int32_t D, const float * w, const float * b, float * yr) {
    if (mitsume_cpu::cpu_features().avx2_fma) {
        mitsume_cpu::layernorm_row_avx2(xr, D, w, b, yr);
        return;
    }
    const float inv_d = 1.0f / (float)D;
    float sum = 0.0f;
    for (int32_t c = 0; c < D; ++c) sum += xr[c];
    const float mean = sum * inv_d;
    float var = 0.0f;
    for (int32_t c = 0; c < D; ++c) {
        float diff = xr[c] - mean;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    for (int32_t c = 0; c < D; ++c) yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
}
static inline void add_and_layernorm_row_f32(float * xr, const float * add, int32_t D,
                                             const float * w, const float * b, float * yr) {
    if (mitsume_cpu::cpu_features().avx2_fma) {
        mitsume_cpu::add_and_layernorm_row_avx2(xr, add, D, w, b, yr);
        return;
    }
    for (int32_t c = 0; c < D; ++c) xr[c] += add[c];
    layernorm_row_f32(xr, D, w, b, yr);
}
#else
static inline void layernorm_row_f32(const float * xr, int32_t D, const float * w, const float * b, float * yr) {
    const float inv_d = 1.0f / (float)D;
    float sum = 0.0f;
    for (int32_t c = 0; c < D; ++c) sum += xr[c];
    const float mean = sum * inv_d;
    float var = 0.0f;
    for (int32_t c = 0; c < D; ++c) {
        float diff = xr[c] - mean;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    for (int32_t c = 0; c < D; ++c) {
        yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
    }
}
static inline void add_and_layernorm_row_f32(float * xr, const float * add, int32_t D,
                                             const float * w, const float * b, float * yr) {
    for (int32_t c = 0; c < D; ++c) xr[c] += add[c];
    layernorm_row_f32(xr, D, w, b, yr);
}
#endif

/// High-accuracy fast GELU(erf) in-place over `n` floats (A&S 7.1.26, max error < 1.5e-7, NEON 4-wide on ARM64).
inline void fast_gelu_erf_f32(float * data, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    size_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t vis2 = vdupq_n_f32(inv_sqrt2);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vp = vdupq_n_f32(0.3275911f);
    const float32x4_t a1 = vdupq_n_f32(0.254829592f);
    const float32x4_t a2 = vdupq_n_f32(-0.284496736f);
    const float32x4_t a3 = vdupq_n_f32(1.421413741f);
    const float32x4_t a4 = vdupq_n_f32(-1.453152027f);
    const float32x4_t a5 = vdupq_n_f32(1.061405429f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32(data + i);
        float32x4_t x1 = vld1q_f32(data + i + 4);
        float32x4_t z0 = vmulq_f32(x0, vis2);
        float32x4_t z1 = vmulq_f32(x1, vis2);
        float32x4_t az0 = vabsq_f32(z0);
        float32x4_t az1 = vabsq_f32(z1);
        float32x4_t d0 = vfmaq_f32(vone, vp, az0);
        float32x4_t d1 = vfmaq_f32(vone, vp, az1);
        float32x4_t t0 = vrecpeq_f32(d0);
        float32x4_t t1 = vrecpeq_f32(d1);
        t0 = vmulq_f32(vrecpsq_f32(d0, t0), t0);
        t1 = vmulq_f32(vrecpsq_f32(d1, t1), t1);
        t0 = vmulq_f32(vrecpsq_f32(d0, t0), t0);
        t1 = vmulq_f32(vrecpsq_f32(d1, t1), t1);
        float32x4_t p0 = vfmaq_f32(a4, t0, a5);
        float32x4_t p1 = vfmaq_f32(a4, t1, a5);
        p0 = vfmaq_f32(a3, t0, p0);
        p1 = vfmaq_f32(a3, t1, p1);
        p0 = vfmaq_f32(a2, t0, p0);
        p1 = vfmaq_f32(a2, t1, p1);
        p0 = vfmaq_f32(a1, t0, p0);
        p1 = vfmaq_f32(a1, t1, p1);
        p0 = vmulq_f32(t0, p0);
        p1 = vmulq_f32(t1, p1);
        float32x4_t erfc0 = vmulq_f32(p0, fast_expf_neg_neon(vnegq_f32(vmulq_f32(az0, az0))));
        float32x4_t erfc1 = vmulq_f32(p1, fast_expf_neg_neon(vnegq_f32(vmulq_f32(az1, az1))));
        float32x4_t erf0 = vbslq_f32(vcgeq_f32(z0, vzero), vsubq_f32(vone, erfc0), vsubq_f32(erfc0, vone));
        float32x4_t erf1 = vbslq_f32(vcgeq_f32(z1, vzero), vsubq_f32(vone, erfc1), vsubq_f32(erfc1, vone));
        vst1q_f32(data + i,     vmulq_f32(vmulq_f32(vhalf, x0), vaddq_f32(vone, erf0)));
        vst1q_f32(data + i + 4, vmulq_f32(vmulq_f32(vhalf, x1), vaddq_f32(vone, erf1)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(data + i);
        float32x4_t z = vmulq_f32(x, vis2);
        float32x4_t az = vabsq_f32(z);
        float32x4_t denom = vfmaq_f32(vone, vp, az);
        float32x4_t t = vrecpeq_f32(denom);
        t = vmulq_f32(vrecpsq_f32(denom, t), t);
        t = vmulq_f32(vrecpsq_f32(denom, t), t);
        float32x4_t poly = vfmaq_f32(a4, t, a5);
        poly = vfmaq_f32(a3, t, poly);
        poly = vfmaq_f32(a2, t, poly);
        poly = vfmaq_f32(a1, t, poly);
        poly = vmulq_f32(t, poly);
        float32x4_t erfc_az = vmulq_f32(poly, fast_expf_neg_neon(vnegq_f32(vmulq_f32(az, az))));
        uint32x4_t pos_mask = vcgeq_f32(z, vzero);
        float32x4_t erf_z = vbslq_f32(pos_mask, vsubq_f32(vone, erfc_az), vsubq_f32(erfc_az, vone));
        float32x4_t res = vmulq_f32(vmulq_f32(vhalf, x), vaddq_f32(vone, erf_z));
        vst1q_f32(data + i, res);
    }
#elif defined(__x86_64__) || defined(_M_X64)
    if (mitsume_cpu::cpu_features().avx2_fma) {
        mitsume_cpu::fast_gelu_erf_avx2(data, n);
        return;
    }
#endif
    for (; i < n; ++i) {
        float x = data[i];
        float z = x * inv_sqrt2;
        float az = std::fabs(z);
        float t = 1.0f / (1.0f + 0.3275911f * az);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float erfc_az = poly * fast_expf_neg(-az * az);
        float erf_z = (z >= 0.0f) ? (1.0f - erfc_az) : (erfc_az - 1.0f);
        data[i] = 0.5f * x * (1.0f + erf_z);
    }
}

/// Fast, exact FP32 row-wise log-sum-exp over `0 ..< vocab_size` for `U` rows of `stride_v` logits.
/// Fused 2-pass SIMD (NEON on ARM64, AVX2+FMA on x86_64) + multi-thread chunking.
inline void row_logsumexp_f32(const float * logits, int64_t U, int64_t stride_v, int64_t vocab_size, float * out_lse) {
#if defined(__aarch64__) || defined(_M_ARM64)
    auto run_range = [&](int32_t u0, int32_t u1) {
        for (int32_t u = u0; u < u1; ++u) {
            const float * row = logits + (int64_t)u * stride_v;
            int64_t j = 0;
            float32x4_t m0 = vdupq_n_f32(-1e30f), m1 = vdupq_n_f32(-1e30f);
            for (; j + 8 <= vocab_size; j += 8) {
                m0 = vmaxq_f32(m0, vld1q_f32(row + j));
                m1 = vmaxq_f32(m1, vld1q_f32(row + j + 4));
            }
            float m = vmaxvq_f32(vmaxq_f32(m0, m1));
            for (; j < vocab_size; ++j) {
                if (row[j] > m) m = row[j];
            }
            const float32x4_t vm = vdupq_n_f32(m);
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            j = 0;
            for (; j + 8 <= vocab_size; j += 8) {
                s0 = vaddq_f32(s0, fast_expf_neg_neon(vsubq_f32(vld1q_f32(row + j), vm)));
                s1 = vaddq_f32(s1, fast_expf_neg_neon(vsubq_f32(vld1q_f32(row + j + 4), vm)));
            }
            float sum = vaddvq_f32(vaddq_f32(s0, s1));
            for (; j < vocab_size; ++j) {
                sum += fast_expf_neg(row[j] - m);
            }
            out_lse[u] = m + std::log(sum);
        }
    };
    parallel_for_chunks((int32_t)U, (vocab_size >= 1024) ? 16 : ((int32_t)U + 1), run_range);
#elif defined(__x86_64__) || defined(_M_X64)
    if (mitsume_cpu::cpu_features().avx2_fma) {
        mitsume_cpu::parallel_for_range((int32_t)U, (vocab_size >= 1024) ? 8 : ((int32_t)U + 1), [&](int32_t u0, int32_t u1) {
            mitsume_cpu::row_logsumexp_range_avx2(logits, u0, u1, stride_v, vocab_size, out_lse);
        }, 4);
        return;
    }
    for (int64_t u = 0; u < U; ++u) {
        const float * row = logits + u * stride_v;
        float m = -1e30f;
        for (int64_t j = 0; j < vocab_size; ++j) if (row[j] > m) m = row[j];
        float sum = 0.0f;
        for (int64_t j = 0; j < vocab_size; ++j) sum += fast_expf_neg(row[j] - m);
        out_lse[u] = m + std::log(sum);
    }
#else
    for (int64_t u = 0; u < U; ++u) {
        const float * row = logits + u * stride_v;
        float m = -1e30f;
        for (int64_t j = 0; j < vocab_size; ++j) {
            if (row[j] > m) m = row[j];
        }
        float sum = 0.0f;
        for (int64_t j = 0; j < vocab_size; ++j) {
            sum += fast_expf_neg(row[j] - m);
        }
        out_lse[u] = m + std::log(sum);
    }
#endif
}

using TensorMap = std::unordered_map<std::string, MgTensorView>;

inline TensorMap build_tensor_map(const MgTensorView * tensors, size_t count) {
    TensorMap m;
    m.reserve(count * 2);
    for (size_t i = 0; i < count; ++i) {
        m.emplace(tensors[i].name, tensors[i]);
    }
    return m;
}

inline ggml_type pick_lm_quant(int quant_mode, int64_t k_dim) {
    switch (quant_mode) {
        case MG_QUANT_F16:
            return GGML_TYPE_F16;
        case MG_QUANT_Q8_0:
            return (k_dim % 32 == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        case MG_QUANT_Q6_K:
            if (k_dim % 256 == 0) return GGML_TYPE_Q6_K;
            return (k_dim % 32 == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        case MG_QUANT_Q5_K:
            if (k_dim % 256 == 0) return GGML_TYPE_Q5_K;
            return (k_dim % 32 == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        case MG_QUANT_Q4_K:
            if (k_dim % 256 == 0) return GGML_TYPE_Q4_K;
            return (k_dim % 32 == 0) ? GGML_TYPE_Q4_1 : GGML_TYPE_F16;
        case MG_QUANT_Q4_1:
            return (k_dim % 32 == 0) ? GGML_TYPE_Q4_1 : GGML_TYPE_F16;
        case MG_QUANT_Q4_0:
        default:
            return (k_dim % 32 == 0) ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
    }
}

} // namespace mitsume_ggml
