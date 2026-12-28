#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mitsume_cpu {

// ---------- 64-byte aligned buffer ----------

template <typename T>
struct AlignedVec {
    T * ptr = nullptr;
    size_t len = 0;
    size_t cap = 0;

    AlignedVec() = default;
    ~AlignedVec() { release(); }
    AlignedVec(const AlignedVec &) = delete;
    AlignedVec & operator=(const AlignedVec &) = delete;
    AlignedVec(AlignedVec && o) noexcept : ptr(o.ptr), len(o.len), cap(o.cap) {
        o.ptr = nullptr; o.len = 0; o.cap = 0;
    }
    AlignedVec & operator=(AlignedVec && o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr; len = o.len; cap = o.cap;
            o.ptr = nullptr; o.len = 0; o.cap = 0;
        }
        return *this;
    }

    void release() {
        if (ptr) {
#if defined(_MSC_VER)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            len = 0;
            cap = 0;
        }
    }

    void resize(size_t n) {
        if (n > cap) {
            release();
            size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
            if (bytes == 0) bytes = 64;
#if defined(_MSC_VER)
            ptr = (T *)_aligned_malloc(bytes, 64);
#else
            void * mem = nullptr;
            if (posix_memalign(&mem, 64, bytes) == 0) ptr = (T *)mem;
#endif
            cap = ptr ? n : 0;
        }
        len = n;
    }

    T * data() { return ptr; }
    const T * data() const { return ptr; }
    size_t size() const { return len; }
    T & operator[](size_t i) { return ptr[i]; }
    const T & operator[](size_t i) const { return ptr[i]; }
};

// ---------- Runtime x86_64 ISA feature detection ----------

struct CpuFeatures {
    bool avx2_fma = false;
    bool f16c = false;          // F16C half-float <-> float hardware conversion (Intel Ivy Bridge+, AMD Piledriver+)
    bool avx_vnni = false;      // VEX-encoded AVX-VNNI (Intel 12th+/Core Ultra, AMD Zen5)
    bool avx512_vnni = false;   // EVEX-encoded AVX-512F+BW+VL+VNNI (Ice Lake+, AMD Zen4+)
    bool neon_dotprod = false;
    bool neon_i8mm = false;     // SMMLA (Armv8.6). Asked of Linux and Android only.
};

inline const CpuFeatures & cpu_features() {
    static const CpuFeatures f = []() {
        CpuFeatures out{};
#if defined(__x86_64__) || defined(_M_X64)
        auto cpuid = [](int leaf, int subleaf, uint32_t & a, uint32_t & b, uint32_t & c, uint32_t & d) {
#if defined(_MSC_VER)
            int regs[4] = {0, 0, 0, 0};
            __cpuidex(regs, leaf, subleaf);
            a = (uint32_t)regs[0]; b = (uint32_t)regs[1];
            c = (uint32_t)regs[2]; d = (uint32_t)regs[3];
#else
            unsigned int ua = 0, ub = 0, uc = 0, ud = 0;
            __cpuid_count(leaf, subleaf, ua, ub, uc, ud);
            a = ua; b = ub; c = uc; d = ud;
#endif
        };
        auto read_xcr0 = []() -> uint64_t {
#if defined(_MSC_VER)
            return _xgetbv(0);
#else
            uint32_t lo = 0, hi = 0;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            return ((uint64_t)hi << 32) | lo;
#endif
        };
        uint32_t max_leaf = 0, b0 = 0, c0 = 0, d0 = 0;
        cpuid(0, 0, max_leaf, b0, c0, d0);
        if (max_leaf >= 7) {
            uint32_t a1 = 0, b1 = 0, c1 = 0, d1 = 0;
            cpuid(1, 0, a1, b1, c1, d1);
            const bool osxsave = (c1 & (1u << 27)) != 0;
            const bool avx = (c1 & (1u << 28)) != 0;
            const bool f16c = (c1 & (1u << 29)) != 0;
            const bool fma = (c1 & (1u << 12)) != 0;
            if (osxsave && avx) {
                const uint64_t xcr0 = read_xcr0();
                const bool ymm_ok = (xcr0 & 0x6u) == 0x6u;
                const bool zmm_ok = (xcr0 & 0xE6u) == 0xE6u;
                uint32_t a7 = 0, b7 = 0, c7 = 0, d7 = 0;
                cpuid(7, 0, a7, b7, c7, d7);
                const bool avx2 = (b7 & (1u << 5)) != 0;
                if (ymm_ok && avx2 && fma) {
                    out.avx2_fma = true;
                    out.f16c = f16c;
                    if (a7 >= 1) {
                        uint32_t a71 = 0, b71 = 0, c71 = 0, d71 = 0;
                        cpuid(7, 1, a71, b71, c71, d71);
                        out.avx_vnni = (a71 & (1u << 4)) != 0;
                    }
                    if (zmm_ok) {
                        const bool avx512f = (b7 & (1u << 16)) != 0;
                        const bool avx512bw = (b7 & (1u << 30)) != 0;
                        const bool avx512vl = (b7 & (1u << 31)) != 0;
                        const bool avx512vnni = (c7 & (1u << 11)) != 0;
                        out.avx512_vnni = avx512f && avx512bw && avx512vl && avx512vnni;
                    }
                }
            }
        }
#elif defined(__ARM_FEATURE_DOTPROD)
        out.neon_dotprod = true;
#if defined(__aarch64__) && defined(__linux__)
        out.neon_i8mm = (getauxval(AT_HWCAP2) & (1ul << 13)) != 0; // HWCAP2_I8MM
#endif
#endif
        return out;
    }();
    return f;
}

#if defined(__aarch64__) && defined(__clang__) && defined(__ARM_FEATURE_DOTPROD)
#define MITSUME_HAVE_I8MM_TARGET 1
#define MITSUME_TARGET_I8MM __attribute__((target("i8mm")))
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#define MITSUME_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define MITSUME_TARGET_AVX2_F16C __attribute__((target("avx2,fma,f16c")))
#if (defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 11)) || (defined(__clang__) && (__clang_major__ >= 12))
#define MITSUME_HAVE_AVXVNNI_TARGET 1
#define MITSUME_TARGET_AVXVNNI __attribute__((target("avx2,fma,avxvnni")))
#define MITSUME_HAVE_AVX512VNNI_TARGET 1
#define MITSUME_TARGET_AVX512VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")))
#endif
#elif defined(_M_X64)
#define MITSUME_TARGET_AVX2
#define MITSUME_TARGET_AVX2_F16C
#if _MSC_VER >= 1929
#define MITSUME_HAVE_AVXVNNI_TARGET 1
#define MITSUME_TARGET_AVXVNNI
#define MITSUME_HAVE_AVX512VNNI_TARGET 1
#define MITSUME_TARGET_AVX512VNNI
#endif
#endif

// ---------- Low-latency persistent cross-platform threadpool ----------

/// How many threads the options of a model ask for; 0 if they leave it open. The pool is made once in a process, when a
/// kernel first needs it, so only what was asked for by then counts.
inline std::atomic<int> & pool_requested_threads() {
    static std::atomic<int> n{0};
    return n;
}

inline int pool_default_threads() {
    if (const char * v = std::getenv("MITSUME_GGML_THREADS")) {
        int req = std::atoi(v);
        if (req > 0) return std::min(req, 32);
    }
    if (const int req = pool_requested_threads().load(); req > 0) return std::min(req, 32);
    int hw = (int)std::thread::hardware_concurrency();
    if (hw <= 1) return 1;
    // Match P-core / physical core count on modern desktop/laptop CPUs (up to 8 threads for low barrier overhead)
    return std::min(std::max(hw / 2, 2), 8);
}

struct FastThreadPool {
    int n_threads = 1;
    std::vector<std::thread> workers;

    std::mutex dispatch_mu;
    std::mutex mu;
    std::condition_variable cv_work;
    alignas(64) std::atomic<uint64_t> epoch{0};
    std::atomic<int> sleeping{0};
    std::atomic<bool> stop{false};

    void (*fn_ptr)(void *, int32_t, int32_t) = nullptr;
    void * fn_ctx = nullptr;
    int32_t total_n = 0;
    int32_t active_chunks = 0;

    // Completions from other workers must not invalidate the job descriptor or
    // the epoch cache line that idle workers are polling.
    alignas(64) std::atomic<int> remaining{0};

    /// What the system calls the workers. Only on Linux and Android; 0 until a worker has started.
    std::atomic<int32_t> system_ids[32] = {};

    /// Writes the ids of up to `cap` workers and returns how many. Waits for those that are only starting.
    int32_t worker_ids(int32_t * out, int32_t cap) const {
#if defined(__linux__)
        const int32_t n = std::min<int32_t>(n_threads - 1, cap);
        for (int32_t i = 0; i < n; ++i) {
            while ((out[i] = system_ids[i + 1].load(std::memory_order_acquire)) == 0) std::this_thread::yield();
        }
        return n;
#else
        (void)out;
        (void)cap;
        return 0;
#endif
    }

    static inline bool & tls_in_dispatch() {
        static thread_local bool flag = false;
        return flag;
    }

    explicit FastThreadPool(int nt) : n_threads(std::max(1, nt)) {
        workers.reserve((size_t)(n_threads - 1));
        for (int tid = 1; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~FastThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) th.join();
        }
    }

    static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
        __asm__ volatile("yield");
#else
        std::this_thread::yield();
#endif
    }

    void worker_loop(int tid) {
        tls_in_dispatch() = true;
#if defined(__linux__)
        system_ids[tid].store((int32_t)syscall(SYS_gettid), std::memory_order_release);
#endif
        uint64_t seen = 0;
        for (;;) {
            // Active spin (~300us) keeps workers hot across consecutive layer ops within one IME conversion
            // (zero futex/mutex syscalls!), then sleeps at 0% CPU when idle between keystrokes.
            uint64_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int s = 0; s < 16384; ++s) {
                    cpu_relax();
                    cur = epoch.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping.fetch_add(1, std::memory_order_seq_cst);
                cv_work.wait(lk, [&]() {
                    return epoch.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_acquire);
                });
                sleeping.fetch_sub(1, std::memory_order_seq_cst);
                cur = epoch.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen = cur;

            const int32_t chunks = active_chunks;
            if (tid < chunks) {
                const int32_t n = total_n;
                const int32_t per = (n + chunks - 1) / chunks;
                const int32_t i0 = tid * per;
                const int32_t i1 = std::min(n, i0 + per);
                if (i0 < i1) {
                    fn_ptr(fn_ctx, i0, i1);
                }
            }
            remaining.fetch_sub(1, std::memory_order_release);
        }
    }

    void dispatch(int32_t n, int32_t max_chunks, void (*fn)(void *, int32_t, int32_t), void * ctx) {
        const int32_t chunks = std::min<int32_t>({n_threads, max_chunks, n});
        if (chunks <= 1 || tls_in_dispatch()) {
            fn(ctx, 0, n);
            return;
        }
        std::unique_lock<std::mutex> dlk(dispatch_mu, std::try_to_lock);
        if (!dlk.owns_lock()) {
            fn(ctx, 0, n);
            return;
        }
        tls_in_dispatch() = true;
        fn_ptr = fn;
        fn_ctx = ctx;
        total_n = n;
        active_chunks = chunks;
        remaining.store(n_threads - 1, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_all();
        }

        // Main thread executes chunk 0
        const int32_t per = (n + chunks - 1) / chunks;
        const int32_t i1 = std::min(n, per);
        if (i1 > 0) fn(ctx, 0, i1);

        while (remaining.load(std::memory_order_acquire) > 0) {
            cpu_relax();
        }
        tls_in_dispatch() = false;
    }
};

inline FastThreadPool & global_cpu_pool() {
    static FastThreadPool pool(pool_default_threads());
    return pool;
}

template <typename Fn>
inline void parallel_for_range(int32_t n, int32_t min_n, Fn && fn, int32_t min_chunk = 16) {
    if (n < min_n || n <= 1) {
        fn(0, n);
        return;
    }
#if defined(__APPLE__)
    struct Ctx {
        typename std::remove_reference<Fn>::type * fn;
        int32_t n;
        int32_t chunks;
    };
    const int32_t chunks = std::min<int32_t>(4, (n + min_chunk - 1) / min_chunk);
    if (chunks <= 1) {
        fn(0, n);
        return;
    }
    Ctx ctx{&fn, n, chunks};
    dispatch_apply_f((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
        [](void * raw, size_t idx) {
            const auto * c = (const Ctx *)raw;
            int32_t per = (c->n + c->chunks - 1) / c->chunks;
            int32_t i0 = (int32_t)idx * per;
            int32_t i1 = std::min(c->n, i0 + per);
            if (i0 < i1) (*c->fn)(i0, i1);
        });
#else
    auto & pool = global_cpu_pool();
    const int32_t max_chunks = std::max<int32_t>(1, (n + min_chunk - 1) / min_chunk);
    using FnT = typename std::remove_reference<Fn>::type;
    pool.dispatch(n, max_chunks,
        [](void * raw, int32_t i0, int32_t i1) {
            (*static_cast<FnT *>(raw))(i0, i1);
        }, &fn);
#endif
}

// ---------- Fast scalar expf for x <= 0 ----------

inline float fast_expf_neg_scalar(float x) {
    if (x < -88.0f) return 0.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.693145751953125f;
    const float ln2_lo  = 1.428606765330187e-6f;
    float kf = std::nearbyintf(x * inv_ln2);
    int32_t k = (int32_t)kf;
    float r = (x - kf * ln2_hi) - kf * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

// ---------- AVX2+FMA elementwise SIMD kernels ----------

#if defined(__x86_64__) || defined(_M_X64)

MITSUME_TARGET_AVX2 static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

MITSUME_TARGET_AVX2 static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(m);
    m = _mm_max_ps(m, shuf);
    shuf = _mm_movehl_ps(shuf, m);
    m = _mm_max_ss(m, shuf);
    return _mm_cvtss_f32(m);
}

MITSUME_TARGET_AVX2 static inline __m256 fast_expf_neg_avx2(__m256 x) {
    const __m256 vmin = _mm256_set1_ps(-88.0f);
    const __m256 alive = _mm256_cmp_ps(x, vmin, _CMP_GT_OQ);
    x = _mm256_max_ps(x, vmin);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.428606765330187e-6f), r);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(0.008333334f), _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    __m256i k = _mm256_cvtps_epi32(kf);
    __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23);
    __m256 scale = _mm256_castsi256_ps(exp_bits);
    return _mm256_and_ps(_mm256_mul_ps(p, scale), alive);
}

MITSUME_TARGET_AVX2 static inline void layernorm_row_avx2(
    const float * xr, int32_t D, const float * w, const float * b, float * yr
) {
    const float inv_d = 1.0f / (float)D;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int32_t c = 0;
    for (; c + 16 <= D; c += 16) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xr + c));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xr + c + 8));
    }
    for (; c + 8 <= D; c += 8) s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xr + c));
    float sum = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; c < D; ++c) sum += xr[c];
    const float mean = sum * inv_d;
    const __m256 vmean = _mm256_set1_ps(mean);

    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= D; c += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + c + 8), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        v1 = _mm256_fmadd_ps(d1, d1, v1);
    }
    for (; c + 8 <= D; c += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
    }
    float var = hsum256_ps(_mm256_add_ps(v0, v1));
    for (; c < D; ++c) {
        float diff = xr[c] - mean;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    const __m256 vis = _mm256_set1_ps(inv_std);

    c = 0;
    for (; c + 16 <= D; c += 16) {
        __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean), vis);
        __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + c + 8), vmean), vis);
        _mm256_storeu_ps(yr + c,     _mm256_fmadd_ps(d0, _mm256_loadu_ps(w + c),     _mm256_loadu_ps(b + c)));
        _mm256_storeu_ps(yr + c + 8, _mm256_fmadd_ps(d1, _mm256_loadu_ps(w + c + 8), _mm256_loadu_ps(b + c + 8)));
    }
    for (; c + 8 <= D; c += 8) {
        __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean), vis);
        _mm256_storeu_ps(yr + c, _mm256_fmadd_ps(d0, _mm256_loadu_ps(w + c), _mm256_loadu_ps(b + c)));
    }
    for (; c < D; ++c) yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
}

MITSUME_TARGET_AVX2 static inline void add_and_layernorm_row_avx2(
    float * xr, const float * add, int32_t D, const float * w, const float * b, float * yr
) {
    const float inv_d = 1.0f / (float)D;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int32_t c = 0;
    for (; c + 16 <= D; c += 16) {
        __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(xr + c),     _mm256_loadu_ps(add + c));
        __m256 r1 = _mm256_add_ps(_mm256_loadu_ps(xr + c + 8), _mm256_loadu_ps(add + c + 8));
        _mm256_storeu_ps(xr + c, r0);
        _mm256_storeu_ps(xr + c + 8, r1);
        s0 = _mm256_add_ps(s0, r0);
        s1 = _mm256_add_ps(s1, r1);
    }
    for (; c + 8 <= D; c += 8) {
        __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(xr + c), _mm256_loadu_ps(add + c));
        _mm256_storeu_ps(xr + c, r0);
        s0 = _mm256_add_ps(s0, r0);
    }
    float sum = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; c < D; ++c) {
        float v = xr[c] + add[c];
        xr[c] = v;
        sum += v;
    }
    const float mean = sum * inv_d;
    const __m256 vmean = _mm256_set1_ps(mean);

    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= D; c += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + c + 8), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        v1 = _mm256_fmadd_ps(d1, d1, v1);
    }
    for (; c + 8 <= D; c += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
    }
    float var = hsum256_ps(_mm256_add_ps(v0, v1));
    for (; c < D; ++c) {
        float diff = xr[c] - mean;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    const __m256 vis = _mm256_set1_ps(inv_std);

    c = 0;
    for (; c + 16 <= D; c += 16) {
        __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean), vis);
        __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + c + 8), vmean), vis);
        _mm256_storeu_ps(yr + c,     _mm256_fmadd_ps(d0, _mm256_loadu_ps(w + c),     _mm256_loadu_ps(b + c)));
        _mm256_storeu_ps(yr + c + 8, _mm256_fmadd_ps(d1, _mm256_loadu_ps(w + c + 8), _mm256_loadu_ps(b + c + 8)));
    }
    for (; c + 8 <= D; c += 8) {
        __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + c), vmean), vis);
        _mm256_storeu_ps(yr + c, _mm256_fmadd_ps(d0, _mm256_loadu_ps(w + c), _mm256_loadu_ps(b + c)));
    }
    for (; c < D; ++c) yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
}

MITSUME_TARGET_AVX2 static inline void fast_gelu_erf_avx2(float * data, size_t n) {
    const __m256 vis2 = _mm256_set1_ps(0.7071067811865475f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vp = _mm256_set1_ps(0.3275911f);
    const __m256 a1 = _mm256_set1_ps(0.254829592f);
    const __m256 a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 a3 = _mm256_set1_ps(1.421413741f);
    const __m256 a4 = _mm256_set1_ps(-1.453152027f);
    const __m256 a5 = _mm256_set1_ps(1.061405429f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(data + i);
        __m256 z = _mm256_mul_ps(x, vis2);
        __m256 az = _mm256_andnot_ps(sign_mask, z);
        __m256 denom = _mm256_fmadd_ps(vp, az, vone);
        __m256 t = _mm256_div_ps(vone, denom);
        __m256 poly = _mm256_fmadd_ps(t, a5, a4);
        poly = _mm256_fmadd_ps(t, poly, a3);
        poly = _mm256_fmadd_ps(t, poly, a2);
        poly = _mm256_fmadd_ps(t, poly, a1);
        poly = _mm256_mul_ps(t, poly);
        __m256 neg_az2 = _mm256_xor_ps(_mm256_mul_ps(az, az), sign_mask);
        __m256 erfc_az = _mm256_mul_ps(poly, fast_expf_neg_avx2(neg_az2));
        __m256 pos = _mm256_cmp_ps(z, vzero, _CMP_GE_OQ);
        __m256 erf_z = _mm256_blendv_ps(_mm256_sub_ps(erfc_az, vone), _mm256_sub_ps(vone, erfc_az), pos);
        __m256 res = _mm256_mul_ps(_mm256_mul_ps(vhalf, x), _mm256_add_ps(vone, erf_z));
        _mm256_storeu_ps(data + i, res);
    }
    for (; i < n; ++i) {
        float x = data[i];
        float z = x * 0.7071067811865475f;
        float az = std::fabs(z);
        float t = 1.0f / (1.0f + 0.3275911f * az);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float erfc_az = poly * fast_expf_neg_scalar(-az * az);
        float erf_z = (z >= 0.0f) ? (1.0f - erfc_az) : (erfc_az - 1.0f);
        data[i] = 0.5f * x * (1.0f + erf_z);
    }
}

MITSUME_TARGET_AVX2 static inline void row_logsumexp_range_avx2(
    const float * logits, int32_t u0, int32_t u1, int64_t stride_v, int64_t vocab_size, float * out_lse
) {
    for (int32_t u = u0; u < u1; ++u) {
        const float * row = logits + (int64_t)u * stride_v;
        __m256 m0 = _mm256_set1_ps(-1e30f), m1 = _mm256_set1_ps(-1e30f);
        int64_t j = 0;
        for (; j + 16 <= vocab_size; j += 16) {
            m0 = _mm256_max_ps(m0, _mm256_loadu_ps(row + j));
            m1 = _mm256_max_ps(m1, _mm256_loadu_ps(row + j + 8));
        }
        for (; j + 8 <= vocab_size; j += 8) m0 = _mm256_max_ps(m0, _mm256_loadu_ps(row + j));
        float m = hmax256_ps(_mm256_max_ps(m0, m1));
        for (; j < vocab_size; ++j) if (row[j] > m) m = row[j];

        const __m256 vm = _mm256_set1_ps(m);
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        j = 0;
        for (; j + 16 <= vocab_size; j += 16) {
            s0 = _mm256_add_ps(s0, fast_expf_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + j), vm)));
            s1 = _mm256_add_ps(s1, fast_expf_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + j + 8), vm)));
        }
        for (; j + 8 <= vocab_size; j += 8) {
            s0 = _mm256_add_ps(s0, fast_expf_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + j), vm)));
        }
        float sum = hsum256_ps(_mm256_add_ps(s0, s1));
        for (; j < vocab_size; ++j) sum += fast_expf_neg_scalar(row[j] - m);
        out_lse[u] = m + std::log(sum);
    }
}

// Compute the same scalar libm exponential as the fallback. Reload the
// gate after the calls so no vector must be preserved across expf, then
// perform the original add, divide and multiply on eight independent lanes.
MITSUME_TARGET_AVX2 static inline void swiglu_row_avx2(
    const float * gate, const float * up, float * out, int32_t width
) {
    int32_t j = 0;
    for (; j + 8 <= width; j += 8) {
        alignas(32) float expg[8];
        for (int k = 0; k < 8; ++k) expg[k] = std::exp(-gate[j + k]);
        const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_load_ps(expg));
        const __m256 silu = _mm256_div_ps(_mm256_loadu_ps(gate + j), denom);
        _mm256_storeu_ps(out + j, _mm256_mul_ps(silu, _mm256_loadu_ps(up + j)));
    }
    for (; j < width; ++j) {
        const float g = gate[j];
        out[j] = (g / (1.0f + std::exp(-g))) * up[j];
    }
}

MITSUME_TARGET_AVX2 static inline void apply_rope_neox_avx2(
    float * vec, int32_t half, const float * cs, const float * sn
) {
    int32_t i = 0;
    for (; i + 8 <= half; i += 8) {
        __m256 x0 = _mm256_loadu_ps(vec + i);
        __m256 x1 = _mm256_loadu_ps(vec + i + half);
        __m256 c = _mm256_loadu_ps(cs + i);
        __m256 s = _mm256_loadu_ps(sn + i);
        _mm256_storeu_ps(vec + i,        _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
        _mm256_storeu_ps(vec + i + half, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
    }
    for (; i < half; ++i) {
        float x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * cs[i] - x1 * sn[i];
        vec[i + half] = x0 * sn[i] + x1 * cs[i];
    }
}

MITSUME_TARGET_AVX2 static inline void softmax_row_avx2(float * row, int32_t cols) {
    __m256 vm = _mm256_set1_ps(-INFINITY);
    int32_t c = 0;
    for (; c + 8 <= cols; c += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(row + c));
    float m = hmax256_ps(vm);
    for (; c < cols; ++c) if (row[c] > m) m = row[c];
    if (!std::isfinite(m)) {
        std::memset(row, 0, (size_t)cols * sizeof(float));
        return;
    }
    const __m256 vmv = _mm256_set1_ps(m);
    __m256 vs = _mm256_setzero_ps();
    c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m256 e = fast_expf_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + c), vmv));
        _mm256_storeu_ps(row + c, e);
        vs = _mm256_add_ps(vs, e);
    }
    float sum = hsum256_ps(vs);
    for (; c < cols; ++c) {
        float e = fast_expf_neg_scalar(row[c] - m);
        row[c] = e;
        sum += e;
    }
    if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        const __m256 vinv = _mm256_set1_ps(inv);
        c = 0;
        for (; c + 8 <= cols; c += 8) {
            _mm256_storeu_ps(row + c, _mm256_mul_ps(_mm256_loadu_ps(row + c), vinv));
        }
        for (; c < cols; ++c) row[c] *= inv;
    }
}

// ---------- AVX2+FMA F32 SGEMM micro-kernels ----------

// C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N] (unpacked, 4x4 register-tiled for small/medium M, N, K)
MITSUME_TARGET_AVX2 static inline void sgemm_nt_range_avx2(
    int32_t m0, int32_t m1, int32_t N, int32_t K,
    float alpha, const float * A, int32_t lda, const float * B, int32_t ldb,
    float beta, float * C, int32_t ldc
) {
    int32_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        const float * a0 = A + (size_t)(m + 0) * lda;
        const float * a1 = A + (size_t)(m + 1) * lda;
        const float * a2 = A + (size_t)(m + 2) * lda;
        const float * a3 = A + (size_t)(m + 3) * lda;
        float * c0 = C + (size_t)(m + 0) * ldc;
        float * c1 = C + (size_t)(m + 1) * ldc;
        float * c2 = C + (size_t)(m + 2) * ldc;
        float * c3 = C + (size_t)(m + 3) * ldc;
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const float * b0 = B + (size_t)(n + 0) * ldb;
            const float * b1 = B + (size_t)(n + 1) * ldb;
            const float * b2 = B + (size_t)(n + 2) * ldb;
            const float * b3 = B + (size_t)(n + 3) * ldb;
            // Preserve the 4-row boundary and horizontal sum below, but
            // work on two rows at once so the 8 accumulators, 4 B vectors
            // and one A vector all fit in AVX2's 16 registers.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 2
#endif
            for (int r = 0; r < 4; r += 2) {
                const float * ar0 = r == 0 ? a0 : a2;
                const float * ar1 = r == 0 ? a1 : a3;
                float * cr0 = r == 0 ? c0 : c2;
                float * cr1 = r == 0 ? c1 : c3;
                __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(), s02 = _mm256_setzero_ps(), s03 = _mm256_setzero_ps();
                __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(), s12 = _mm256_setzero_ps(), s13 = _mm256_setzero_ps();
                int32_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    __m256 vb0 = _mm256_loadu_ps(b0 + k);
                    __m256 vb1 = _mm256_loadu_ps(b1 + k);
                    __m256 vb2 = _mm256_loadu_ps(b2 + k);
                    __m256 vb3 = _mm256_loadu_ps(b3 + k);
                    __m256 va;
                    va = _mm256_loadu_ps(ar0 + k);
                    s00 = _mm256_fmadd_ps(va, vb0, s00); s01 = _mm256_fmadd_ps(va, vb1, s01);
                    s02 = _mm256_fmadd_ps(va, vb2, s02); s03 = _mm256_fmadd_ps(va, vb3, s03);
                    va = _mm256_loadu_ps(ar1 + k);
                    s10 = _mm256_fmadd_ps(va, vb0, s10); s11 = _mm256_fmadd_ps(va, vb1, s11);
                    s12 = _mm256_fmadd_ps(va, vb2, s12); s13 = _mm256_fmadd_ps(va, vb3, s13);
                }
#define MITSUME_STORE4(cr, r0, r1, r2, r3, ar) do { \
                    __m256 h01 = _mm256_hadd_ps((r0), (r1)); \
                    __m256 h23 = _mm256_hadd_ps((r2), (r3)); \
                    __m256 h0123 = _mm256_hadd_ps(h01, h23); \
                    __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1)); \
                    alignas(16) float tmp[4]; \
                    _mm_store_ps(tmp, v4); \
                    for (int32_t kk = k; kk < K; ++kk) { \
                        float av = (ar)[kk]; \
                        tmp[0] += av * b0[kk]; tmp[1] += av * b1[kk]; \
                        tmp[2] += av * b2[kk]; tmp[3] += av * b3[kk]; \
                    } \
                    if (beta == 0.0f) { \
                        (cr)[n + 0] = alpha * tmp[0]; (cr)[n + 1] = alpha * tmp[1]; \
                        (cr)[n + 2] = alpha * tmp[2]; (cr)[n + 3] = alpha * tmp[3]; \
                    } else { \
                        (cr)[n + 0] = alpha * tmp[0] + beta * (cr)[n + 0]; \
                        (cr)[n + 1] = alpha * tmp[1] + beta * (cr)[n + 1]; \
                        (cr)[n + 2] = alpha * tmp[2] + beta * (cr)[n + 2]; \
                        (cr)[n + 3] = alpha * tmp[3] + beta * (cr)[n + 3]; \
                    } \
                } while (0)
                MITSUME_STORE4(cr0, s00, s01, s02, s03, ar0);
                MITSUME_STORE4(cr1, s10, s11, s12, s13, ar1);
#undef MITSUME_STORE4
            }
        }
        for (; n < N; ++n) {
            const float * bn = B + (size_t)n * ldb;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 vb = _mm256_loadu_ps(bn + k);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vb, s3);
            }
            float t0 = hsum256_ps(s0), t1 = hsum256_ps(s1), t2 = hsum256_ps(s2), t3 = hsum256_ps(s3);
            for (; k < K; ++k) {
                float bv = bn[k];
                t0 += a0[k] * bv; t1 += a1[k] * bv; t2 += a2[k] * bv; t3 += a3[k] * bv;
            }
            c0[n] = (beta == 0.0f) ? alpha * t0 : alpha * t0 + beta * c0[n];
            c1[n] = (beta == 0.0f) ? alpha * t1 : alpha * t1 + beta * c1[n];
            c2[n] = (beta == 0.0f) ? alpha * t2 : alpha * t2 + beta * c2[n];
            c3[n] = (beta == 0.0f) ? alpha * t3 : alpha * t3 + beta * c3[n];
        }
    }
    for (; m < m1; ++m) {
        const float * am = A + (size_t)m * lda;
        float * cm = C + (size_t)m * ldc;
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const float * b0 = B + (size_t)(n + 0) * ldb;
            const float * b1 = B + (size_t)(n + 1) * ldb;
            const float * b2 = B + (size_t)(n + 2) * ldb;
            const float * b3 = B + (size_t)(n + 3) * ldb;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 va = _mm256_loadu_ps(am + k);
                s0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + k), s0);
                s1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + k), s1);
                s2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + k), s2);
                s3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + k), s3);
            }
            float t0 = hsum256_ps(s0), t1 = hsum256_ps(s1), t2 = hsum256_ps(s2), t3 = hsum256_ps(s3);
            for (; k < K; ++k) {
                float av = am[k];
                t0 += av * b0[k]; t1 += av * b1[k]; t2 += av * b2[k]; t3 += av * b3[k];
            }
            if (beta == 0.0f) {
                cm[n + 0] = alpha * t0; cm[n + 1] = alpha * t1; cm[n + 2] = alpha * t2; cm[n + 3] = alpha * t3;
            } else {
                cm[n + 0] = alpha * t0 + beta * cm[n + 0]; cm[n + 1] = alpha * t1 + beta * cm[n + 1];
                cm[n + 2] = alpha * t2 + beta * cm[n + 2]; cm[n + 3] = alpha * t3 + beta * cm[n + 3];
            }
        }
        for (; n < N; ++n) {
            const float * bn = B + (size_t)n * ldb;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), _mm256_loadu_ps(bn + k), s0);
            float t0 = hsum256_ps(s0);
            for (; k < K; ++k) t0 += am[k] * bn[k];
            cm[n] = (beta == 0.0f) ? alpha * t0 : alpha * t0 + beta * cm[n];
        }
    }
}

// C[M, N] = alpha * A[M, K] * B[K, N] + beta * C[M, N] (6x16 AVX2+FMA register-tiled directly on row-major B)
MITSUME_TARGET_AVX2 static inline void sgemm_nn_range_avx2(
    int32_t m0, int32_t m1, int32_t N, int32_t K,
    float alpha, const float * A, int32_t lda, const float * B, int32_t ldb,
    float beta, float * C, int32_t ldc
) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 vbeta = _mm256_set1_ps(beta);
    int32_t m = m0;
    for (; m + 6 <= m1; m += 6) {
        int32_t n = 0;
        for (; n + 16 <= N; n += 16) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
            __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
            for (int32_t k = 0; k < K; ++k) {
                const float * bk = B + (size_t)k * ldb + n;
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 a;
                a = _mm256_broadcast_ss(A + (size_t)(m + 0) * lda + k); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
                a = _mm256_broadcast_ss(A + (size_t)(m + 1) * lda + k); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
                a = _mm256_broadcast_ss(A + (size_t)(m + 2) * lda + k); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
                a = _mm256_broadcast_ss(A + (size_t)(m + 3) * lda + k); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
                a = _mm256_broadcast_ss(A + (size_t)(m + 4) * lda + k); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
                a = _mm256_broadcast_ss(A + (size_t)(m + 5) * lda + k); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
            }
#define MITSUME_STORE16(rr, v0, v1) do { \
                float * dst = C + (size_t)(m + (rr)) * ldc + n; \
                if (beta == 0.0f) { \
                    _mm256_storeu_ps(dst,     _mm256_mul_ps((v0), valpha)); \
                    _mm256_storeu_ps(dst + 8, _mm256_mul_ps((v1), valpha)); \
                } else { \
                    _mm256_storeu_ps(dst,     _mm256_fmadd_ps((v0), valpha, _mm256_mul_ps(vbeta, _mm256_loadu_ps(dst)))); \
                    _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps((v1), valpha, _mm256_mul_ps(vbeta, _mm256_loadu_ps(dst + 8)))); \
                } \
            } while (0)
            MITSUME_STORE16(0, c00, c01); MITSUME_STORE16(1, c10, c11); MITSUME_STORE16(2, c20, c21);
            MITSUME_STORE16(3, c30, c31); MITSUME_STORE16(4, c40, c41); MITSUME_STORE16(5, c50, c51);
#undef MITSUME_STORE16
        }
        for (int32_t rr = 0; rr < 6; ++rr) {
            float * dst = C + (size_t)(m + rr) * ldc;
            const float * ar = A + (size_t)(m + rr) * lda;
            for (int32_t j = n; j < N; ++j) {
                float s = 0.0f;
                for (int32_t k = 0; k < K; ++k) s += ar[k] * B[(size_t)k * ldb + j];
                dst[j] = (beta == 0.0f) ? alpha * s : alpha * s + beta * dst[j];
            }
        }
    }
    for (; m < m1; ++m) {
        const float * ar = A + (size_t)m * lda;
        float * dst = C + (size_t)m * ldc;
        int32_t n = 0;
        for (; n + 16 <= N; n += 16) {
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            for (int32_t k = 0; k < K; ++k) {
                const float * bk = B + (size_t)k * ldb + n;
                __m256 a = _mm256_broadcast_ss(ar + k);
                c0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(bk), c0);
                c1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(bk + 8), c1);
            }
            if (beta == 0.0f) {
                _mm256_storeu_ps(dst + n,     _mm256_mul_ps(c0, valpha));
                _mm256_storeu_ps(dst + n + 8, _mm256_mul_ps(c1, valpha));
            } else {
                _mm256_storeu_ps(dst + n,     _mm256_fmadd_ps(c0, valpha, _mm256_mul_ps(vbeta, _mm256_loadu_ps(dst + n))));
                _mm256_storeu_ps(dst + n + 8, _mm256_fmadd_ps(c1, valpha, _mm256_mul_ps(vbeta, _mm256_loadu_ps(dst + n + 8))));
            }
        }
        for (; n < N; ++n) {
            float s = 0.0f;
            for (int32_t k = 0; k < K; ++k) s += ar[k] * B[(size_t)k * ldb + n];
            dst[n] = (beta == 0.0f) ? alpha * s : alpha * s + beta * dst[n];
        }
    }
}

#endif // __x86_64__

#if defined(__aarch64__) || defined(_M_ARM64)
/// Rows `m0..m1` of `C = alpha * A * B^T + beta * C`: four rows of A with four of B at once, 16 sums in registers.
inline void sgemm_nt_range_neon(
    int32_t m0, int32_t m1, int32_t N, int32_t K,
    float alpha, const float * A, int32_t lda, const float * B, int32_t ldb,
    float beta, float * C, int32_t ldc
) {
    const auto store = [&](int32_t m, int32_t n, float sum) {
        float & dst = C[(size_t)m * ldc + n];
        dst = (beta == 0.0f) ? alpha * sum : alpha * sum + beta * dst;
    };
    const auto block = [&](int32_t m, int32_t n, auto rows, auto cols) {
        constexpr int R = decltype(rows)::value, S = decltype(cols)::value;
        float32x4_t sum[R][S];
        for (int r = 0; r < R; ++r) for (int c = 0; c < S; ++c) sum[r][c] = vdupq_n_f32(0.0f);
        int32_t k = 0;
        for (; k + 4 <= K; k += 4) {
            float32x4_t a[R];
            for (int r = 0; r < R; ++r) a[r] = vld1q_f32(A + (size_t)(m + r) * lda + k);
            for (int c = 0; c < S; ++c) {
                const float32x4_t b = vld1q_f32(B + (size_t)(n + c) * ldb + k);
                for (int r = 0; r < R; ++r) sum[r][c] = vfmaq_f32(sum[r][c], a[r], b);
            }
        }
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < S; ++c) {
                float s = vaddvq_f32(sum[r][c]);
                for (int32_t i = k; i < K; ++i) s += A[(size_t)(m + r) * lda + i] * B[(size_t)(n + c) * ldb + i];
                store(m + r, n + c, s);
            }
        }
    };
    using One = std::integral_constant<int, 1>;
    using Four = std::integral_constant<int, 4>;
    int32_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) block(m, n, Four{}, Four{});
        for (; n < N; ++n) block(m, n, Four{}, One{});
    }
    for (; m < m1; ++m) {
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) block(m, n, One{}, Four{});
        for (; n < N; ++n) block(m, n, One{}, One{});
    }
}

/// Rows `m0..m1` of `C = alpha * A * B + beta * C`: four rows and 16 columns of C at once.
inline void sgemm_nn_range_neon(
    int32_t m0, int32_t m1, int32_t N, int32_t K,
    float alpha, const float * A, int32_t lda, const float * B, int32_t ldb,
    float beta, float * C, int32_t ldc
) {
    const auto wide = [&](int32_t m, int32_t n, auto rows) {
        constexpr int R = decltype(rows)::value;
        float32x4_t sum[R][4];
        for (int r = 0; r < R; ++r) for (int q = 0; q < 4; ++q) sum[r][q] = vdupq_n_f32(0.0f);
        for (int32_t k = 0; k < K; ++k) {
            const float * bk = B + (size_t)k * ldb + n;
            const float32x4_t b0 = vld1q_f32(bk), b1 = vld1q_f32(bk + 4), b2 = vld1q_f32(bk + 8), b3 = vld1q_f32(bk + 12);
            for (int r = 0; r < R; ++r) {
                const float a = A[(size_t)(m + r) * lda + k];
                sum[r][0] = vfmaq_n_f32(sum[r][0], b0, a);
                sum[r][1] = vfmaq_n_f32(sum[r][1], b1, a);
                sum[r][2] = vfmaq_n_f32(sum[r][2], b2, a);
                sum[r][3] = vfmaq_n_f32(sum[r][3], b3, a);
            }
        }
        for (int r = 0; r < R; ++r) {
            float * dst = C + (size_t)(m + r) * ldc + n;
            for (int q = 0; q < 4; ++q) {
                float32x4_t v = vmulq_n_f32(sum[r][q], alpha);
                if (beta != 0.0f) v = vfmaq_n_f32(v, vld1q_f32(dst + q * 4), beta);
                vst1q_f32(dst + q * 4, v);
            }
        }
    };
    const auto narrow = [&](int32_t m, int32_t n) {
        float sum = 0.0f;
        for (int32_t k = 0; k < K; ++k) sum += A[(size_t)m * lda + k] * B[(size_t)k * ldb + n];
        float & dst = C[(size_t)m * ldc + n];
        dst = (beta == 0.0f) ? alpha * sum : alpha * sum + beta * dst;
    };
    int32_t m = m0;
    for (; m < m1; m += (m + 4 <= m1) ? 4 : 1) {
        const bool four = m + 4 <= m1;
        int32_t n = 0;
        for (; n + 16 <= N; n += 16) {
            if (four) wide(m, n, std::integral_constant<int, 4>{});
            else wide(m, n, std::integral_constant<int, 1>{});
        }
        for (; n < N; ++n) for (int32_t r = 0; r < (four ? 4 : 1); ++r) narrow(m + r, n);
    }
}
#endif

// ---------- Portable F32 SGEMM wrappers ----------

inline void cpu_sgemm_nt(
    int32_t M, int32_t N, int32_t K,
    float alpha, const float * A, int32_t lda, const float * B, int32_t ldb,
    float beta, float * C, int32_t ldc
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#elif defined(__x86_64__) || defined(_M_X64)
    if (cpu_features().avx2_fma) {
        const int64_t flops = (int64_t)M * N * K;
        if (flops >= 131072 && M >= 8) {
            parallel_for_range(M, 8, [&](int32_t m0, int32_t m1) {
                sgemm_nt_range_avx2(m0, m1, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            }, 4);
        } else {
            sgemm_nt_range_avx2(0, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        }
        return;
    }
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
            float s = 0.0f;
            const float * am = A + (size_t)m * lda;
            const float * bn = B + (size_t)n * ldb;
            for (int32_t k = 0; k < K; ++k) s += am[k] * bn[k];
            float & dst = C[(size_t)m * ldc + n];
            dst = (beta == 0.0f) ? alpha * s : alpha * s + beta * dst;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    parallel_for_range(M, ((int64_t)M * N * K >= 131072) ? 8 : M + 1, [&](int32_t m0, int32_t m1) {
        sgemm_nt_range_neon(m0, m1, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }, 4);
#else
    parallel_for_range(M, ((int64_t)M * N * K >= 131072) ? 8 : M + 1, [&](int32_t m0, int32_t m1) {
        for (int32_t m = m0; m < m1; ++m) {
            const float * am = A + (size_t)m * lda;
            float * cm = C + (size_t)m * ldc;
            for (int32_t n = 0; n < N; ++n) {
                const float * bn = B + (size_t)n * ldb;
                float s = 0.0f;
                for (int32_t k = 0; k < K; ++k) s += am[k] * bn[k];
                cm[n] = (beta == 0.0f) ? alpha * s : alpha * s + beta * cm[n];
            }
        }
    }, 4);
#endif
}

inline void cpu_sgemm_nn(
    int32_t M, int32_t N, int32_t K,
    float alpha, const float * A, int32_t lda, const float * B, int32_t ldb,
    float beta, float * C, int32_t ldc
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#elif defined(__x86_64__) || defined(_M_X64)
    if (cpu_features().avx2_fma) {
        const int64_t flops = (int64_t)M * N * K;
        if (flops >= 131072 && M >= 12) {
            parallel_for_range(M, 12, [&](int32_t m0, int32_t m1) {
                sgemm_nn_range_avx2(m0, m1, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            }, 6);
        } else {
            sgemm_nn_range_avx2(0, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        }
        return;
    }
    for (int32_t m = 0; m < M; ++m) {
        float * cm = C + (size_t)m * ldc;
        if (beta == 0.0f) std::memset(cm, 0, (size_t)N * sizeof(float));
        else if (beta != 1.0f) for (int32_t n = 0; n < N; ++n) cm[n] *= beta;
        const float * am = A + (size_t)m * lda;
        for (int32_t k = 0; k < K; ++k) {
            float av = alpha * am[k];
            const float * bk = B + (size_t)k * ldb;
            for (int32_t n = 0; n < N; ++n) cm[n] += av * bk[n];
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    parallel_for_range(M, ((int64_t)M * N * K >= 131072) ? 8 : M + 1, [&](int32_t m0, int32_t m1) {
        sgemm_nn_range_neon(m0, m1, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }, 4);
#else
    parallel_for_range(M, ((int64_t)M * N * K >= 131072) ? 8 : M + 1, [&](int32_t m0, int32_t m1) {
        for (int32_t m = m0; m < m1; ++m) {
            float * cm = C + (size_t)m * ldc;
            if (beta == 0.0f) std::memset(cm, 0, (size_t)N * sizeof(float));
            else if (beta != 1.0f) for (int32_t n = 0; n < N; ++n) cm[n] *= beta;
            const float * am = A + (size_t)m * lda;
            for (int32_t k = 0; k < K; ++k) {
                float av = alpha * am[k];
                const float * bk = B + (size_t)k * ldb;
                for (int32_t n = 0; n < N; ++n) cm[n] += av * bk[n];
            }
        }
    }, 4);
#endif
}

#if defined(__x86_64__) || defined(_M_X64)
// Keep bias and residual addition after the complete K reduction. The final
// panel can be short (e.g. the vocabulary has 7459 entries).
MITSUME_TARGET_AVX2 static inline void store_packed_row(
    float * dst, int32_t count, const float * bias, float beta, __m256 lo, __m256 hi
) {
    if (count == 16) {
        if (bias) {
            lo = _mm256_add_ps(lo, _mm256_loadu_ps(bias));
            hi = _mm256_add_ps(hi, _mm256_loadu_ps(bias + 8));
        }
        if (beta != 0.0f) {
            lo = _mm256_add_ps(lo, _mm256_loadu_ps(dst));
            hi = _mm256_add_ps(hi, _mm256_loadu_ps(dst + 8));
        }
        _mm256_storeu_ps(dst, lo);
        _mm256_storeu_ps(dst + 8, hi);
    } else {
        alignas(32) float tmp[16];
        _mm256_store_ps(tmp, lo);
        _mm256_store_ps(tmp + 8, hi);
        for (int32_t c = 0; c < count; ++c) {
            float val = tmp[c] + (bias ? bias[c] : 0.0f);
            dst[c] = (beta != 0.0f) ? (dst[c] + val) : val;
        }
    }
}

#endif // __x86_64__

// Assign whole 6x16 microtiles, never pieces of a reduction. Wide LM weights
// stay partitioned by column, while narrow Pruner matrices also split M.
template <typename Fn>
inline void parallel_packed_tiles(int32_t M, int32_t N, int32_t K, int32_t n_tiles, Fn && fn) {
    const int64_t macs = (int64_t)M * N * K;
    if (macs < 65536 || FastThreadPool::tls_in_dispatch()) {
        fn(0, M, 0, n_tiles);
        return;
    }
    const int32_t nt = global_cpu_pool().n_threads;
    if (nt == 1) {
        fn(0, M, 0, n_tiles);
        return;
    }

    // Keep adjacent panels together, especially when the output rows are
    // not 64-byte aligned. Per-panel work stealing would make neighboring
    // workers bounce the same cache line on every output row.
    if (n_tiles >= 2 * nt || M < 6 * nt) {
        parallel_for_range(n_tiles, 2, [&](int32_t t0, int32_t t1) {
            fn(0, M, t0, t1);
        }, 1);
    } else {
        const int32_t blocks = (M + 5) / 6;
        parallel_for_range(blocks, 2, [&](int32_t b0, int32_t b1) {
            const int32_t m0 = b0 * 6;
            fn(m0, std::min(M, b1 * 6) - m0, 0, n_tiles);
        }, 1);
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)
/// Writes the sums of one row of a tile, `n_cnt` of the 16.
static inline void store_tile_neon(float * dst, int32_t n_cnt, float32x4_t * acc, const float * bias, float beta) {
    if (n_cnt == 16) {
        for (int q = 0; q < 4; ++q) {
            float32x4_t v = acc[q];
            if (bias) v = vaddq_f32(v, vld1q_f32(bias + q * 4));
            if (beta != 0.0f) v = vaddq_f32(v, vld1q_f32(dst + q * 4));
            vst1q_f32(dst + q * 4, v);
        }
        return;
    }
    float tmp[16];
    for (int q = 0; q < 4; ++q) vst1q_f32(tmp + q * 4, acc[q]);
    for (int32_t c = 0; c < n_cnt; ++c) {
        const float val = tmp[c] + (bias ? bias[c] : 0.0f);
        dst[c] = (beta != 0.0f) ? (dst[c] + val) : val;
    }
}
#endif

// ---------- Pre-packed F32 weight matrix (6x16 AVX2+FMA for Pruner / F32 linear layers) ----------

struct PackedF32Mat {
    int32_t N = 0;
    int32_t K = 0;
    int32_t n_tiles = 0; // ceil(N / 16)
    AlignedVec<float> panels; // [n_tiles, K, 16]

    void pack_nxk_f32(const float * w_nxk, int32_t n_rows, int32_t k_cols) {
        N = n_rows;
        K = k_cols;
        n_tiles = (N + 15) / 16;
        panels.resize((size_t)n_tiles * (size_t)K * 16);
        std::memset(panels.data(), 0, panels.size() * sizeof(float));
        for (int32_t t = 0; t < n_tiles; ++t) {
            const int32_t r_base = t * 16;
            const int32_t r_cnt = std::min(16, N - r_base);
            float * dst = panels.data() + (size_t)t * (size_t)K * 16;
            for (int32_t k = 0; k < K; ++k) {
                float * row = dst + (size_t)k * 16;
                for (int32_t r = 0; r < r_cnt; ++r) {
                    row[r] = w_nxk[(size_t)(r_base + r) * K + k];
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
    // A single pass over the panel for each 1..5 row remainder. In
    // particular the 5-row case need not load the weights again for row 5.
    template <int Rows>
    MITSUME_TARGET_AVX2 inline void matmul_tail(
        const float * A, const float * bp, int32_t n_cnt, const float * bias,
        float beta, float * C, int32_t ldc
    ) const {
        // Keep each accumulator named. GCC spills array-based accumulators
        // back to the stack on every K step even when Rows is constant.
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
        __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
        for (int32_t k = 0; k < K; ++k, bp += 16) {
            const __m256 b0 = _mm256_load_ps(bp);
            const __m256 b1 = _mm256_load_ps(bp + 8);
            if constexpr (Rows > 0) {
                const __m256 a = _mm256_broadcast_ss(A + 0 * (size_t)K + k);
                c00 = _mm256_fmadd_ps(a, b0, c00);
                c01 = _mm256_fmadd_ps(a, b1, c01);
            }
            if constexpr (Rows > 1) {
                const __m256 a = _mm256_broadcast_ss(A + 1 * (size_t)K + k);
                c10 = _mm256_fmadd_ps(a, b0, c10);
                c11 = _mm256_fmadd_ps(a, b1, c11);
            }
            if constexpr (Rows > 2) {
                const __m256 a = _mm256_broadcast_ss(A + 2 * (size_t)K + k);
                c20 = _mm256_fmadd_ps(a, b0, c20);
                c21 = _mm256_fmadd_ps(a, b1, c21);
            }
            if constexpr (Rows > 3) {
                const __m256 a = _mm256_broadcast_ss(A + 3 * (size_t)K + k);
                c30 = _mm256_fmadd_ps(a, b0, c30);
                c31 = _mm256_fmadd_ps(a, b1, c31);
            }
            if constexpr (Rows > 4) {
                const __m256 a = _mm256_broadcast_ss(A + 4 * (size_t)K + k);
                c40 = _mm256_fmadd_ps(a, b0, c40);
                c41 = _mm256_fmadd_ps(a, b1, c41);
            }
        }
        if constexpr (Rows > 0) store_packed_row(C + 0 * (size_t)ldc, n_cnt, bias, beta, c00, c01);
        if constexpr (Rows > 1) store_packed_row(C + 1 * (size_t)ldc, n_cnt, bias, beta, c10, c11);
        if constexpr (Rows > 2) store_packed_row(C + 2 * (size_t)ldc, n_cnt, bias, beta, c20, c21);
        if constexpr (Rows > 3) store_packed_row(C + 3 * (size_t)ldc, n_cnt, bias, beta, c30, c31);
        if constexpr (Rows > 4) store_packed_row(C + 4 * (size_t)ldc, n_cnt, bias, beta, c40, c41);
    }

    MITSUME_TARGET_AVX2 void matmul_tiles_avx2(
        const float * A, int32_t M, int32_t t0, int32_t t1,
        const float * bias, float beta, float * C, int32_t ldc
    ) const {
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const float * bp_base = panels.data() + (size_t)t * (size_t)K * 16;

            const float * bias_tile = bias ? bias + n_base : nullptr;
            int32_t m = 0;
            for (; m + 6 <= M; m += 6) {
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
                const float * bp = bp_base;
                const float * a0 = A + (size_t)(m + 0) * K;
                const float * a1 = A + (size_t)(m + 1) * K;
                const float * a2 = A + (size_t)(m + 2) * K;
                const float * a3 = A + (size_t)(m + 3) * K;
                const float * a4 = A + (size_t)(m + 4) * K;
                const float * a5 = A + (size_t)(m + 5) * K;
                for (int32_t k = 0; k < K; ++k, bp += 16) {
                    __m256 b0 = _mm256_load_ps(bp);
                    __m256 b1 = _mm256_load_ps(bp + 8);
                    __m256 a;
                    a = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
                    a = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
                    a = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
                    a = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
                    a = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
                    a = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
                }
                float * dst = C + (size_t)m * ldc + n_base;
                store_packed_row(dst + 0 * (size_t)ldc, n_cnt, bias_tile, beta, c00, c01);
                store_packed_row(dst + 1 * (size_t)ldc, n_cnt, bias_tile, beta, c10, c11);
                store_packed_row(dst + 2 * (size_t)ldc, n_cnt, bias_tile, beta, c20, c21);
                store_packed_row(dst + 3 * (size_t)ldc, n_cnt, bias_tile, beta, c30, c31);
                store_packed_row(dst + 4 * (size_t)ldc, n_cnt, bias_tile, beta, c40, c41);
                store_packed_row(dst + 5 * (size_t)ldc, n_cnt, bias_tile, beta, c50, c51);
            }
            if (m == M) continue;
            const float * tail = A + (size_t)m * K;
            float * dst = C + (size_t)m * ldc + n_base;
            switch (M - m) {
                case 1: matmul_tail<1>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 2: matmul_tail<2>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 3: matmul_tail<3>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 4: matmul_tail<4>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 5: matmul_tail<5>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
            }
        }
    }
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    /// `R` rows at once: 16 of the 32 vector registers hold the sums of four.
    template <int R>
    static inline void matmul_rows_neon(
        const float * a, const float * bp, int32_t K, int32_t n_cnt, const float * bias, float beta,
        float * dst, int32_t ldc
    ) {
        float32x4_t acc[R][4];
        for (int r = 0; r < R; ++r) for (int q = 0; q < 4; ++q) acc[r][q] = vdupq_n_f32(0.0f);
        for (int32_t k = 0; k < K; ++k, bp += 16) {
            const float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4);
            const float32x4_t b2 = vld1q_f32(bp + 8), b3 = vld1q_f32(bp + 12);
            for (int r = 0; r < R; ++r) {
                const float v = a[(size_t)r * K + k];
                acc[r][0] = vfmaq_n_f32(acc[r][0], b0, v);
                acc[r][1] = vfmaq_n_f32(acc[r][1], b1, v);
                acc[r][2] = vfmaq_n_f32(acc[r][2], b2, v);
                acc[r][3] = vfmaq_n_f32(acc[r][3], b3, v);
            }
        }
        for (int r = 0; r < R; ++r) store_tile_neon(dst + (size_t)r * ldc, n_cnt, acc[r], bias, beta);
    }

    void matmul_tiles_neon(
        const float * A, int32_t M, int32_t t0, int32_t t1, const float * bias, float beta, float * C, int32_t ldc
    ) const {
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const float * bp = panels.data() + (size_t)t * (size_t)K * 16;
            const float * b = bias ? bias + n_base : nullptr;
            int32_t m = 0;
            for (; m + 4 <= M; m += 4) {
                matmul_rows_neon<4>(A + (size_t)m * K, bp, K, n_cnt, b, beta, C + (size_t)m * ldc + n_base, ldc);
            }
            for (; m < M; ++m) {
                matmul_rows_neon<1>(A + (size_t)m * K, bp, K, n_cnt, b, beta, C + (size_t)m * ldc + n_base, ldc);
            }
        }
    }
#endif

    void matmul(const float * A, int32_t M, const float * bias, float beta, float * C, int32_t ldc) const {
#if defined(__aarch64__) || defined(_M_ARM64)
        parallel_packed_tiles(M, N, K, n_tiles, [&](int32_t m0, int32_t rows, int32_t t0, int32_t t1) {
            matmul_tiles_neon(A + (size_t)m0 * K, rows, t0, t1, bias, beta, C + (size_t)m0 * ldc, ldc);
        });
        return;
#endif
#if defined(__x86_64__) || defined(_M_X64)
        if (cpu_features().avx2_fma) {
            parallel_packed_tiles(M, N, K, n_tiles, [&](int32_t m0, int32_t rows, int32_t t0, int32_t t1) {
                matmul_tiles_avx2(A + (size_t)m0 * K, rows, t0, t1, bias, beta, C + (size_t)m0 * ldc, ldc);
            });
            return;
        }
#endif
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t t = 0; t < n_tiles; ++t) {
                const int32_t n_base = t * 16;
                const int32_t n_cnt = std::min(16, N - n_base);
                const float * bp = panels.data() + (size_t)t * (size_t)K * 16;
                float acc[16] = {};
                const float * am = A + (size_t)m * K;
                for (int32_t k = 0; k < K; ++k, bp += 16) {
                    float a = am[k];
                    for (int32_t c = 0; c < n_cnt; ++c) acc[c] += a * bp[c];
                }
                float * dst = C + (size_t)m * ldc + n_base;
                for (int32_t c = 0; c < n_cnt; ++c) {
                    float val = acc[c] + (bias ? bias[n_base + c] : 0.0f);
                    dst[c] = (beta != 0.0f) ? (dst[c] + val) : val;
                }
            }
        }
    }
};

// ---------- Pre-packed F16 weight matrix (6x16 F16C+AVX2+FMA: lossless FP16 weights -> FP32 FMA at 2x bandwidth) ----------

inline uint16_t f32_to_ieee_f16_scalar(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        // Round to nearest even
        uint32_t round_bit = 0x1000u;
        if ((mant & round_bit) && ((mant & (round_bit - 1)) || (mant & (round_bit << 1)))) {
            mant += round_bit;
        }
        return (uint16_t)(sign | (mant >> 13));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return (uint16_t)(sign | 0x7E00u); // NaN
        return (uint16_t)(sign | 0x7C00u); // Inf
    }
    uint32_t round_bit = 0x1000u;
    if ((mant & round_bit) && ((mant & (round_bit - 1)) || (mant & (round_bit << 1)))) {
        mant += round_bit;
        if (mant & 0x800000u) {
            mant = 0;
            exp += 1;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

inline float ieee_f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float v = std::ldexp((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

struct PackedF16Mat {
    int32_t N = 0;
    int32_t K = 0;
    int32_t n_tiles = 0; // ceil(N / 16)
    AlignedVec<uint16_t> panels; // [n_tiles, K, 16] IEEE 754 binary16

    void pack_nxk_f32(const float * w_nxk, int32_t n_rows, int32_t k_cols) {
        N = n_rows;
        K = k_cols;
        n_tiles = (N + 15) / 16;
        panels.resize((size_t)n_tiles * (size_t)K * 16);
        std::memset(panels.data(), 0, panels.size() * sizeof(uint16_t));
        for (int32_t t = 0; t < n_tiles; ++t) {
            const int32_t r_base = t * 16;
            const int32_t r_cnt = std::min(16, N - r_base);
            uint16_t * dst = panels.data() + (size_t)t * (size_t)K * 16;
            for (int32_t k = 0; k < K; ++k) {
                uint16_t * row = dst + (size_t)k * 16;
                for (int32_t r = 0; r < r_cnt; ++r) {
                    row[r] = f32_to_ieee_f16_scalar(w_nxk[(size_t)(r_base + r) * K + k]);
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
    // A single pass over the panel for each 1..5 row remainder. In
    // particular the 5-row case need not load the weights again for row 5.
    template <int Rows>
    MITSUME_TARGET_AVX2_F16C inline void matmul_tail(
        const float * A, const uint16_t * bp, int32_t n_cnt, const float * bias,
        float beta, float * C, int32_t ldc
    ) const {
        // Keep each accumulator named. GCC spills array-based accumulators
        // back to the stack on every K step even when Rows is constant.
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
        __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
        for (int32_t k = 0; k < K; ++k, bp += 16) {
            const __m256 b0 = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)bp));
            const __m256 b1 = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(bp + 8)));
            if constexpr (Rows > 0) {
                const __m256 a = _mm256_broadcast_ss(A + 0 * (size_t)K + k);
                c00 = _mm256_fmadd_ps(a, b0, c00);
                c01 = _mm256_fmadd_ps(a, b1, c01);
            }
            if constexpr (Rows > 1) {
                const __m256 a = _mm256_broadcast_ss(A + 1 * (size_t)K + k);
                c10 = _mm256_fmadd_ps(a, b0, c10);
                c11 = _mm256_fmadd_ps(a, b1, c11);
            }
            if constexpr (Rows > 2) {
                const __m256 a = _mm256_broadcast_ss(A + 2 * (size_t)K + k);
                c20 = _mm256_fmadd_ps(a, b0, c20);
                c21 = _mm256_fmadd_ps(a, b1, c21);
            }
            if constexpr (Rows > 3) {
                const __m256 a = _mm256_broadcast_ss(A + 3 * (size_t)K + k);
                c30 = _mm256_fmadd_ps(a, b0, c30);
                c31 = _mm256_fmadd_ps(a, b1, c31);
            }
            if constexpr (Rows > 4) {
                const __m256 a = _mm256_broadcast_ss(A + 4 * (size_t)K + k);
                c40 = _mm256_fmadd_ps(a, b0, c40);
                c41 = _mm256_fmadd_ps(a, b1, c41);
            }
        }
        if constexpr (Rows > 0) store_packed_row(C + 0 * (size_t)ldc, n_cnt, bias, beta, c00, c01);
        if constexpr (Rows > 1) store_packed_row(C + 1 * (size_t)ldc, n_cnt, bias, beta, c10, c11);
        if constexpr (Rows > 2) store_packed_row(C + 2 * (size_t)ldc, n_cnt, bias, beta, c20, c21);
        if constexpr (Rows > 3) store_packed_row(C + 3 * (size_t)ldc, n_cnt, bias, beta, c30, c31);
        if constexpr (Rows > 4) store_packed_row(C + 4 * (size_t)ldc, n_cnt, bias, beta, c40, c41);
    }

    MITSUME_TARGET_AVX2_F16C void matmul_tiles_avx2_f16c(
        const float * A, int32_t M, int32_t t0, int32_t t1,
        const float * bias, float beta, float * C, int32_t ldc
    ) const {
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const uint16_t * bp_base = panels.data() + (size_t)t * (size_t)K * 16;

            const float * bias_tile = bias ? bias + n_base : nullptr;
            int32_t m = 0;
            for (; m + 6 <= M; m += 6) {
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
                const uint16_t * bp = bp_base;
                const float * a0 = A + (size_t)(m + 0) * K;
                const float * a1 = A + (size_t)(m + 1) * K;
                const float * a2 = A + (size_t)(m + 2) * K;
                const float * a3 = A + (size_t)(m + 3) * K;
                const float * a4 = A + (size_t)(m + 4) * K;
                const float * a5 = A + (size_t)(m + 5) * K;
                for (int32_t k = 0; k < K; ++k, bp += 16) {
                    __m256 b0 = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)bp));
                    __m256 b1 = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(bp + 8)));
                    __m256 a;
                    a = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
                    a = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
                    a = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
                    a = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
                    a = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
                    a = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
                }
                float * dst = C + (size_t)m * ldc + n_base;
                store_packed_row(dst + 0 * (size_t)ldc, n_cnt, bias_tile, beta, c00, c01);
                store_packed_row(dst + 1 * (size_t)ldc, n_cnt, bias_tile, beta, c10, c11);
                store_packed_row(dst + 2 * (size_t)ldc, n_cnt, bias_tile, beta, c20, c21);
                store_packed_row(dst + 3 * (size_t)ldc, n_cnt, bias_tile, beta, c30, c31);
                store_packed_row(dst + 4 * (size_t)ldc, n_cnt, bias_tile, beta, c40, c41);
                store_packed_row(dst + 5 * (size_t)ldc, n_cnt, bias_tile, beta, c50, c51);
            }
            if (m == M) continue;
            const float * tail = A + (size_t)m * K;
            float * dst = C + (size_t)m * ldc + n_base;
            switch (M - m) {
                case 1: matmul_tail<1>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 2: matmul_tail<2>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 3: matmul_tail<3>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 4: matmul_tail<4>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
                case 5: matmul_tail<5>(tail, bp_base, n_cnt, bias_tile, beta, dst, ldc); break;
            }
        }
    }
#endif

    void matmul(const float * A, int32_t M, const float * bias, float beta, float * C, int32_t ldc) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (cpu_features().f16c) {
            parallel_packed_tiles(M, N, K, n_tiles, [&](int32_t m0, int32_t rows, int32_t t0, int32_t t1) {
                matmul_tiles_avx2_f16c(A + (size_t)m0 * K, rows, t0, t1, bias, beta, C + (size_t)m0 * ldc, ldc);
            });
            return;
        }
#endif
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t t = 0; t < n_tiles; ++t) {
                const int32_t n_base = t * 16;
                const int32_t n_cnt = std::min(16, N - n_base);
                const uint16_t * bp = panels.data() + (size_t)t * (size_t)K * 16;
                float acc[16] = {};
                const float * am = A + (size_t)m * K;
                for (int32_t k = 0; k < K; ++k, bp += 16) {
                    float a = am[k];
                    for (int32_t c = 0; c < n_cnt; ++c) acc[c] += a * ieee_f16_to_f32_scalar(bp[c]);
                }
                float * dst = C + (size_t)m * ldc + n_base;
                for (int32_t c = 0; c < n_cnt; ++c) {
                    float val = acc[c] + (bias ? bias[n_base + c] : 0.0f);
                    dst[c] = (beta != 0.0f) ? (dst[c] + val) : val;
                }
            }
        }
    }
};

// ---------- Pre-packed Block-64 Outer-Product 6x16 INT8 GEMM (AVX-512 VNNI / AVX-VNNI / AVX2 / NEON) ----------
// Zero hadd_epi32: weights packed as [N/16, K/64] where each 64-element group stores 16 k4-chunks of
// (8 output rows x 4 consecutive int8s) = 32B lo + 32B hi, enabling 12 YMM int32 accumulators (6x16 tile)
// with 192 vpdpbusd MAC ops per single float scale epilogue!

struct alignas(32) Int8Panel16x64 {
    int8_t  q_lo[16 * 32]; // k4 in 0..15: 8 rows (0..7) x 4 consecutive int8s (32B = 1 YMM)
    int8_t  q_hi[16 * 32]; // k4 in 0..15: 8 rows (8..15) x 4 consecutive int8s (32B = 1 YMM)
    float   d[16];         // per-row group-64 scale
    int32_t wsum128[16];   // 128 * sum_{k=0..63} q[r][k] (for unsigned*signed VNNI bias correction)
};

struct alignas(32) ActBlockQ8 {
    int8_t  qs[64];        // symmetric [-127, 127]
    uint8_t qu[64];        // qs[k] + 128 in [1, 255]
    float   d;             // group-64 scale
    float   _pad[7];
};

inline void quantize_rows_q8_scalar(const float * A, int32_t M, int32_t K, ActBlockQ8 * out) {
    const int32_t ng = K / 64;
    for (int32_t m = 0; m < M; ++m) {
        const float * row = A + (size_t)m * K;
        ActBlockQ8 * dst = out + (size_t)m * ng;
        for (int32_t g = 0; g < ng; ++g) {
            const float * x = row + g * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float a = std::fabs(x[i]);
                if (a > amax) amax = a;
            }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst[g].d = d;
            for (int i = 0; i < 64; ++i) {
                int v = (int)std::nearbyintf(x[i] * id);
                v = std::max(-127, std::min(127, v));
                dst[g].qs[i] = (int8_t)v;
                dst[g].qu[i] = (uint8_t)(v + 128);
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
MITSUME_TARGET_AVX2 inline void quantize_rows_q8_avx2(const float * A, int32_t M, int32_t K, ActBlockQ8 * out) {
    const int32_t ng = K / 64;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v128 = _mm256_set1_epi8((char)128);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int32_t m = 0; m < M; ++m) {
        const float * row = A + (size_t)m * K;
        ActBlockQ8 * dst = out + (size_t)m * ng;
        for (int32_t g = 0; g < ng; ++g) {
            const float * x = row + g * 64;
            __m256 x0 = _mm256_loadu_ps(x + 0);
            __m256 x1 = _mm256_loadu_ps(x + 8);
            __m256 x2 = _mm256_loadu_ps(x + 16);
            __m256 x3 = _mm256_loadu_ps(x + 24);
            __m256 x4 = _mm256_loadu_ps(x + 32);
            __m256 x5 = _mm256_loadu_ps(x + 40);
            __m256 x6 = _mm256_loadu_ps(x + 48);
            __m256 x7 = _mm256_loadu_ps(x + 56);
            __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
            __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
            __m256 m45 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x4), _mm256_andnot_ps(sign_mask, x5));
            __m256 m67 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x6), _mm256_andnot_ps(sign_mask, x7));
            float amax = hmax256_ps(_mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67)));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst[g].d = d;
            __m256 vid = _mm256_set1_ps(id);
#define MITSUME_Q32(a_, b_, c_, d_, off_) do { \
                __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps((a_), vid)))); \
                __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps((b_), vid)))); \
                __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps((c_), vid)))); \
                __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps((d_), vid)))); \
                __m256i qs = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3)), perm); \
                _mm256_store_si256((__m256i *)(dst[g].qs + (off_)), qs); \
                _mm256_store_si256((__m256i *)(dst[g].qu + (off_)), _mm256_xor_si256(qs, v128)); \
            } while (0)
            MITSUME_Q32(x0, x1, x2, x3, 0);
            MITSUME_Q32(x4, x5, x6, x7, 32);
#undef MITSUME_Q32
        }
    }
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
/// The same numbers as `quantize_rows_q8_scalar`: FCVTNS rounds as nearbyintf does, halves to even.
inline void quantize_rows_q8_neon(const float * A, int32_t M, int32_t K, ActBlockQ8 * out) {
    const int32_t ng = K / 64;
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t g = 0; g < ng; ++g) {
            const float * x = A + (size_t)m * K + (size_t)g * 64;
            ActBlockQ8 & dst = out[(size_t)m * ng + g];
            float32x4_t top = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 4) top = vmaxq_f32(top, vabsq_f32(vld1q_f32(x + i)));
            const float d = vmaxvq_f32(top) / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst.d = d;
            for (int i = 0; i < 64; i += 16) {
                int16x8_t half[2];
                for (int h = 0; h < 2; ++h) {
                    const float * p = x + i + h * 8;
                    half[h] = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p), id))),
                                           vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p + 4), id))));
                }
                int8x16_t q = vcombine_s8(vqmovn_s16(half[0]), vqmovn_s16(half[1]));
                q = vmaxq_s8(q, vdupq_n_s8(-127));
                vst1q_s8(dst.qs + i, q);
                vst1q_u8(dst.qu + i, veorq_u8(vreinterpretq_u8_s8(q), vdupq_n_u8(0x80))); // + 128
            }
        }
    }
}
#endif

inline void quantize_rows_q8(const float * A, int32_t M, int32_t K, AlignedVec<ActBlockQ8> & out) {
    const int32_t ng = K / 64;
    out.resize((size_t)M * ng);
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_features().avx2_fma) {
        if (M >= 32) {
            parallel_for_range(M, 32, [&](int32_t m0, int32_t m1) {
                quantize_rows_q8_avx2(A + (size_t)m0 * K, m1 - m0, K, out.data() + (size_t)m0 * ng);
            }, 8);
        } else {
            quantize_rows_q8_avx2(A, M, K, out.data());
        }
        return;
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    quantize_rows_q8_neon(A, M, K, out.data());
#else
    quantize_rows_q8_scalar(A, M, K, out.data());
#endif
}

struct PackedInt8Mat {
    int32_t N = 0;
    int32_t K = 0;
    int32_t ng = 0;      // K / 64
    int32_t n_tiles = 0; // ceil(N / 16)
    AlignedVec<Int8Panel16x64> panels; // [n_tiles, ng]
    /// The weights lie in the order of SMMLA, eight of an output in a row and not four. Only its kernel can read them.
    bool for_i8mm = false;

    void pack_nxk_f32(const float * w_nxk, int32_t n_rows, int32_t k_cols) {
        pack_nxk_f32(w_nxk, n_rows, k_cols, cpu_features().neon_i8mm);
    }

    void pack_nxk_f32(const float * w_nxk, int32_t n_rows, int32_t k_cols, bool i8mm) {
#ifndef MITSUME_HAVE_I8MM_TARGET
        i8mm = false;
#endif
        for_i8mm = i8mm;
        N = n_rows;
        K = k_cols;
        ng = K / 64;
        n_tiles = (N + 15) / 16;
        panels.resize((size_t)n_tiles * ng);
        std::memset(panels.data(), 0, panels.size() * sizeof(Int8Panel16x64));
        for (int32_t t = 0; t < n_tiles; ++t) {
            const int32_t r_base = t * 16;
            const int32_t r_cnt = std::min(16, N - r_base);
            Int8Panel16x64 * tp = panels.data() + (size_t)t * ng;
            for (int32_t g = 0; g < ng; ++g) {
                Int8Panel16x64 & p = tp[g];
                for (int32_t r = 0; r < r_cnt; ++r) {
                    const float * src = w_nxk + (size_t)(r_base + r) * K + g * 64;
                    float amax = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                        float a = std::fabs(src[i]);
                        if (a > amax) amax = a;
                    }
                    const float d = amax / 127.0f;
                    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    p.d[r] = d;
                    int32_t sum = 0;
                    int8_t * qbuf = (r < 8) ? p.q_lo : p.q_hi;
                    const int rr = r & 7;
                    for (int k4 = 0; k4 < 16; ++k4) {
                        int8_t * dst4 = qbuf + (i8mm ? (k4 / 2) * 64 + rr * 8 + (k4 % 2) * 4 : k4 * 32 + rr * 4);
                        for (int j = 0; j < 4; ++j) {
                            int v = (int)std::nearbyintf(src[k4 * 4 + j] * id);
                            v = std::max(-127, std::min(127, v));
                            dst4[j] = (int8_t)v;
                            sum += v;
                        }
                    }
                    p.wsum128[r] = sum * 128;
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
    MITSUME_TARGET_AVX2 static inline void store_tile16(
        float * dst, int32_t n_cnt, __m256 lo, __m256 hi, float beta
    ) {
        if (n_cnt == 16) {
            if (beta != 0.0f) {
                lo = _mm256_add_ps(lo, _mm256_loadu_ps(dst));
                hi = _mm256_add_ps(hi, _mm256_loadu_ps(dst + 8));
            }
            _mm256_storeu_ps(dst, lo);
            _mm256_storeu_ps(dst + 8, hi);
        } else {
            alignas(32) float tmp[16];
            _mm256_store_ps(tmp, lo);
            _mm256_store_ps(tmp + 8, hi);
            for (int32_t r = 0; r < n_cnt; ++r) {
                dst[r] = (beta != 0.0f) ? (dst[r] + tmp[r]) : tmp[r];
            }
        }
    }

    // Outer-product 6x16 AVX2+FMA kernel (zero hadd_epi32, zero int16 overflow since |q|<=127)
    MITSUME_TARGET_AVX2 static inline __m256i dp4_avx2(__m256i acc, __m256i a_abs, __m256i a_s, __m256i w, __m256i ones16) {
        return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a_abs, _mm256_sign_epi8(w, a_s)), ones16));
    }

    MITSUME_TARGET_AVX2 void matmul_tiles_avx2(
        const ActBlockQ8 * aq, int32_t M, int32_t t0, int32_t t1, float beta, float * C, int32_t ldc
    ) const {
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const Int8Panel16x64 * tp = panels.data() + (size_t)t * ng;

            int32_t m = 0;
            for (; m + 6 <= M; m += 6) {
                alignas(32) float f_lo[6][8] = {};
                alignas(32) float f_hi[6][8] = {};
                const ActBlockQ8 * a0 = aq + (size_t)(m + 0) * ng;
                const ActBlockQ8 * a1 = aq + (size_t)(m + 1) * ng;
                const ActBlockQ8 * a2 = aq + (size_t)(m + 2) * ng;
                const ActBlockQ8 * a3 = aq + (size_t)(m + 3) * ng;
                const ActBlockQ8 * a4 = aq + (size_t)(m + 4) * ng;
                const ActBlockQ8 * a5 = aq + (size_t)(m + 5) * ng;

                for (int32_t g = 0; g < ng; ++g) {
                    const Int8Panel16x64 & p = tp[g];
                    __m256i i00 = _mm256_setzero_si256(), i01 = _mm256_setzero_si256();
                    __m256i i10 = _mm256_setzero_si256(), i11 = _mm256_setzero_si256();
                    __m256i i20 = _mm256_setzero_si256(), i21 = _mm256_setzero_si256();
                    __m256i i30 = _mm256_setzero_si256(), i31 = _mm256_setzero_si256();
                    __m256i i40 = _mm256_setzero_si256(), i41 = _mm256_setzero_si256();
                    __m256i i50 = _mm256_setzero_si256(), i51 = _mm256_setzero_si256();
                    const int32_t * p0 = (const int32_t *)a0[g].qs;
                    const int32_t * p1 = (const int32_t *)a1[g].qs;
                    const int32_t * p2 = (const int32_t *)a2[g].qs;
                    const int32_t * p3 = (const int32_t *)a3[g].qs;
                    const int32_t * p4 = (const int32_t *)a4[g].qs;
                    const int32_t * p5 = (const int32_t *)a5[g].qs;
                    for (int k4 = 0; k4 < 16; ++k4) {
                        __m256i w0 = _mm256_load_si256((const __m256i *)(p.q_lo + k4 * 32));
                        __m256i w1 = _mm256_load_si256((const __m256i *)(p.q_hi + k4 * 32));
                        __m256i as, aa;
                        as = _mm256_set1_epi32(p0[k4]); aa = _mm256_sign_epi8(as, as); i00 = dp4_avx2(i00, aa, as, w0, ones16); i01 = dp4_avx2(i01, aa, as, w1, ones16);
                        as = _mm256_set1_epi32(p1[k4]); aa = _mm256_sign_epi8(as, as); i10 = dp4_avx2(i10, aa, as, w0, ones16); i11 = dp4_avx2(i11, aa, as, w1, ones16);
                        as = _mm256_set1_epi32(p2[k4]); aa = _mm256_sign_epi8(as, as); i20 = dp4_avx2(i20, aa, as, w0, ones16); i21 = dp4_avx2(i21, aa, as, w1, ones16);
                        as = _mm256_set1_epi32(p3[k4]); aa = _mm256_sign_epi8(as, as); i30 = dp4_avx2(i30, aa, as, w0, ones16); i31 = dp4_avx2(i31, aa, as, w1, ones16);
                        as = _mm256_set1_epi32(p4[k4]); aa = _mm256_sign_epi8(as, as); i40 = dp4_avx2(i40, aa, as, w0, ones16); i41 = dp4_avx2(i41, aa, as, w1, ones16);
                        as = _mm256_set1_epi32(p5[k4]); aa = _mm256_sign_epi8(as, as); i50 = dp4_avx2(i50, aa, as, w0, ones16); i51 = dp4_avx2(i51, aa, as, w1, ones16);
                    }
                    __m256 wd0 = _mm256_load_ps(p.d);
                    __m256 wd1 = _mm256_load_ps(p.d + 8);
#define MITSUME_FLUSH_AVX2(idx_, ii0_, ii1_, da_) do { \
                        __m256 vda = _mm256_set1_ps((da_)); \
                        _mm256_store_ps(f_lo[idx_], _mm256_fmadd_ps(_mm256_cvtepi32_ps(ii0_), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[idx_]))); \
                        _mm256_store_ps(f_hi[idx_], _mm256_fmadd_ps(_mm256_cvtepi32_ps(ii1_), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[idx_]))); \
                    } while (0)
                    MITSUME_FLUSH_AVX2(0, i00, i01, a0[g].d);
                    MITSUME_FLUSH_AVX2(1, i10, i11, a1[g].d);
                    MITSUME_FLUSH_AVX2(2, i20, i21, a2[g].d);
                    MITSUME_FLUSH_AVX2(3, i30, i31, a3[g].d);
                    MITSUME_FLUSH_AVX2(4, i40, i41, a4[g].d);
                    MITSUME_FLUSH_AVX2(5, i50, i51, a5[g].d);
#undef MITSUME_FLUSH_AVX2
                }
                for (int r = 0; r < 6; ++r) {
                    store_tile16(C + (size_t)(m + r) * ldc + n_base, n_cnt, _mm256_load_ps(f_lo[r]), _mm256_load_ps(f_hi[r]), beta);
                }
            }
            for (; m < M; ++m) {
                const ActBlockQ8 * am = aq + (size_t)m * ng;
                __m256 flo = _mm256_setzero_ps(), fhi = _mm256_setzero_ps();
                for (int32_t g = 0; g < ng; ++g) {
                    const Int8Panel16x64 & p = tp[g];
                    __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                    const int32_t * pm = (const int32_t *)am[g].qs;
                    for (int k4 = 0; k4 < 16; ++k4) {
                        __m256i as = _mm256_set1_epi32(pm[k4]);
                        __m256i aa = _mm256_sign_epi8(as, as);
                        i0 = dp4_avx2(i0, aa, as, _mm256_load_si256((const __m256i *)(p.q_lo + k4 * 32)), ones16);
                        i1 = dp4_avx2(i1, aa, as, _mm256_load_si256((const __m256i *)(p.q_hi + k4 * 32)), ones16);
                    }
                    __m256 vda = _mm256_set1_ps(am[g].d);
                    flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_mul_ps(vda, _mm256_load_ps(p.d)), flo);
                    fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_mul_ps(vda, _mm256_load_ps(p.d + 8)), fhi);
                }
                store_tile16(C + (size_t)m * ldc + n_base, n_cnt, flo, fhi, beta);
            }
        }
    }

#define MITSUME_DEFINE_VNNI_MATMUL(FN_NAME, TARGET_ATTR) \
    TARGET_ATTR void FN_NAME( \
        const ActBlockQ8 * aq, int32_t M, int32_t t0, int32_t t1, float beta, float * C, int32_t ldc \
    ) const { \
        for (int32_t t = t0; t < t1; ++t) { \
            const int32_t n_base = t * 16; \
            const int32_t n_cnt = std::min(16, N - n_base); \
            const Int8Panel16x64 * tp = panels.data() + (size_t)t * ng; \
            int32_t m = 0; \
            for (; m + 6 <= M; m += 6) { \
                alignas(32) float f_lo[6][8] = {}; \
                alignas(32) float f_hi[6][8] = {}; \
                const ActBlockQ8 * a0 = aq + (size_t)(m + 0) * ng; \
                const ActBlockQ8 * a1 = aq + (size_t)(m + 1) * ng; \
                const ActBlockQ8 * a2 = aq + (size_t)(m + 2) * ng; \
                const ActBlockQ8 * a3 = aq + (size_t)(m + 3) * ng; \
                const ActBlockQ8 * a4 = aq + (size_t)(m + 4) * ng; \
                const ActBlockQ8 * a5 = aq + (size_t)(m + 5) * ng; \
                for (int32_t g = 0; g < ng; ++g) { \
                    const Int8Panel16x64 & p = tp[g]; \
                    __m256i i00 = _mm256_setzero_si256(), i01 = _mm256_setzero_si256(); \
                    __m256i i10 = _mm256_setzero_si256(), i11 = _mm256_setzero_si256(); \
                    __m256i i20 = _mm256_setzero_si256(), i21 = _mm256_setzero_si256(); \
                    __m256i i30 = _mm256_setzero_si256(), i31 = _mm256_setzero_si256(); \
                    __m256i i40 = _mm256_setzero_si256(), i41 = _mm256_setzero_si256(); \
                    __m256i i50 = _mm256_setzero_si256(), i51 = _mm256_setzero_si256(); \
                    const int32_t * p0 = (const int32_t *)a0[g].qu; \
                    const int32_t * p1 = (const int32_t *)a1[g].qu; \
                    const int32_t * p2 = (const int32_t *)a2[g].qu; \
                    const int32_t * p3 = (const int32_t *)a3[g].qu; \
                    const int32_t * p4 = (const int32_t *)a4[g].qu; \
                    const int32_t * p5 = (const int32_t *)a5[g].qu; \
                    for (int k4 = 0; k4 < 16; ++k4) { \
                        __m256i w0 = _mm256_load_si256((const __m256i *)(p.q_lo + k4 * 32)); \
                        __m256i w1 = _mm256_load_si256((const __m256i *)(p.q_hi + k4 * 32)); \
                        __m256i au; \
                        au = _mm256_set1_epi32(p0[k4]); i00 = _mm256_dpbusd_epi32(i00, au, w0); i01 = _mm256_dpbusd_epi32(i01, au, w1); \
                        au = _mm256_set1_epi32(p1[k4]); i10 = _mm256_dpbusd_epi32(i10, au, w0); i11 = _mm256_dpbusd_epi32(i11, au, w1); \
                        au = _mm256_set1_epi32(p2[k4]); i20 = _mm256_dpbusd_epi32(i20, au, w0); i21 = _mm256_dpbusd_epi32(i21, au, w1); \
                        au = _mm256_set1_epi32(p3[k4]); i30 = _mm256_dpbusd_epi32(i30, au, w0); i31 = _mm256_dpbusd_epi32(i31, au, w1); \
                        au = _mm256_set1_epi32(p4[k4]); i40 = _mm256_dpbusd_epi32(i40, au, w0); i41 = _mm256_dpbusd_epi32(i41, au, w1); \
                        au = _mm256_set1_epi32(p5[k4]); i50 = _mm256_dpbusd_epi32(i50, au, w0); i51 = _mm256_dpbusd_epi32(i51, au, w1); \
                    } \
                    __m256i ws0 = _mm256_load_si256((const __m256i *)p.wsum128); \
                    __m256i ws1 = _mm256_load_si256((const __m256i *)(p.wsum128 + 8)); \
                    __m256 wd0 = _mm256_load_ps(p.d); \
                    __m256 wd1 = _mm256_load_ps(p.d + 8); \
                    __m256 vda; \
                    vda = _mm256_set1_ps(a0[g].d); _mm256_store_ps(f_lo[0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i00, ws0)), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[0]))); _mm256_store_ps(f_hi[0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i01, ws1)), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[0]))); \
                    vda = _mm256_set1_ps(a1[g].d); _mm256_store_ps(f_lo[1], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i10, ws0)), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[1]))); _mm256_store_ps(f_hi[1], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i11, ws1)), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[1]))); \
                    vda = _mm256_set1_ps(a2[g].d); _mm256_store_ps(f_lo[2], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i20, ws0)), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[2]))); _mm256_store_ps(f_hi[2], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i21, ws1)), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[2]))); \
                    vda = _mm256_set1_ps(a3[g].d); _mm256_store_ps(f_lo[3], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i30, ws0)), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[3]))); _mm256_store_ps(f_hi[3], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i31, ws1)), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[3]))); \
                    vda = _mm256_set1_ps(a4[g].d); _mm256_store_ps(f_lo[4], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i40, ws0)), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[4]))); _mm256_store_ps(f_hi[4], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i41, ws1)), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[4]))); \
                    vda = _mm256_set1_ps(a5[g].d); _mm256_store_ps(f_lo[5], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i50, ws0)), _mm256_mul_ps(vda, wd0), _mm256_load_ps(f_lo[5]))); _mm256_store_ps(f_hi[5], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i51, ws1)), _mm256_mul_ps(vda, wd1), _mm256_load_ps(f_hi[5]))); \
                } \
                for (int r = 0; r < 6; ++r) { \
                    store_tile16(C + (size_t)(m + r) * ldc + n_base, n_cnt, _mm256_load_ps(f_lo[r]), _mm256_load_ps(f_hi[r]), beta); \
                } \
            } \
            for (; m < M; ++m) { \
                const ActBlockQ8 * am = aq + (size_t)m * ng; \
                __m256 flo = _mm256_setzero_ps(), fhi = _mm256_setzero_ps(); \
                for (int32_t g = 0; g < ng; ++g) { \
                    const Int8Panel16x64 & p = tp[g]; \
                    __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256(); \
                    const int32_t * pm = (const int32_t *)am[g].qu; \
                    for (int k4 = 0; k4 < 16; ++k4) { \
                        __m256i au = _mm256_set1_epi32(pm[k4]); \
                        i0 = _mm256_dpbusd_epi32(i0, au, _mm256_load_si256((const __m256i *)(p.q_lo + k4 * 32))); \
                        i1 = _mm256_dpbusd_epi32(i1, au, _mm256_load_si256((const __m256i *)(p.q_hi + k4 * 32))); \
                    } \
                    __m256i s0 = _mm256_sub_epi32(i0, _mm256_load_si256((const __m256i *)p.wsum128)); \
                    __m256i s1 = _mm256_sub_epi32(i1, _mm256_load_si256((const __m256i *)(p.wsum128 + 8))); \
                    __m256 vda = _mm256_set1_ps(am[g].d); \
                    flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_mul_ps(vda, _mm256_load_ps(p.d)), flo); \
                    fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_mul_ps(vda, _mm256_load_ps(p.d + 8)), fhi); \
                } \
                store_tile16(C + (size_t)m * ldc + n_base, n_cnt, flo, fhi, beta); \
            } \
        } \
    }

#ifdef MITSUME_HAVE_AVXVNNI_TARGET
    MITSUME_DEFINE_VNNI_MATMUL(matmul_tiles_avxvnni, MITSUME_TARGET_AVXVNNI)
#endif
#ifdef MITSUME_HAVE_AVX512VNNI_TARGET
    MITSUME_DEFINE_VNNI_MATMUL(matmul_tiles_avx512vnni, MITSUME_TARGET_AVX512VNNI)
#endif
#undef MITSUME_DEFINE_VNNI_MATMUL
#endif // __x86_64__

    void matmul_tiles_scalar(
        const ActBlockQ8 * aq, int32_t M, int32_t t0, int32_t t1, float beta, float * C, int32_t ldc
    ) const {
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const Int8Panel16x64 * tp = panels.data() + (size_t)t * ng;
            for (int32_t m = 0; m < M; ++m) {
                const ActBlockQ8 * am = aq + (size_t)m * ng;
                float acc[16] = {};
                for (int32_t g = 0; g < ng; ++g) {
                    const Int8Panel16x64 & p = tp[g];
                    const float da = am[g].d;
                    for (int32_t r = 0; r < n_cnt; ++r) {
                        const int8_t * qbuf = (r < 8) ? p.q_lo : p.q_hi;
                        const int rr = r & 7;
                        int32_t s = 0;
                        for (int k4 = 0; k4 < 16; ++k4) {
                            const int8_t * wr = qbuf + k4 * 32 + rr * 4;
                            const int8_t * ar = am[g].qs + k4 * 4;
                            s += (int32_t)ar[0] * wr[0] + (int32_t)ar[1] * wr[1] + (int32_t)ar[2] * wr[2] + (int32_t)ar[3] * wr[3];
                        }
                        acc[r] += (float)s * (da * p.d[r]);
                    }
                }
                float * dst = C + (size_t)m * ldc + n_base;
                for (int32_t r = 0; r < n_cnt; ++r) {
                    dst[r] = (beta != 0.0f) ? (dst[r] + acc[r]) : acc[r];
                }
            }
        }
    }

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
    /// `R` rows of the input at once. SDOT adds up four products for each of four outputs; the 64 of a group stay far
    /// below what an int32 holds.
    template <int R>
    static inline void matmul_rows_neon(
        const ActBlockQ8 * aq, const Int8Panel16x64 * tp, int32_t ng, int32_t n_cnt, float beta, float * dst, int32_t ldc
    ) {
        float32x4_t acc[R][4];
        for (int r = 0; r < R; ++r) for (int q = 0; q < 4; ++q) acc[r][q] = vdupq_n_f32(0.0f);
        for (int32_t g = 0; g < ng; ++g) {
            const Int8Panel16x64 & p = tp[g];
            int32x4_t sum[R][4];
            for (int r = 0; r < R; ++r) for (int q = 0; q < 4; ++q) sum[r][q] = vdupq_n_s32(0);
            const auto four = [&](int k4, const int8x16_t * a, auto lane) {
                const int8x16_t w0 = vld1q_s8(p.q_lo + k4 * 32), w1 = vld1q_s8(p.q_lo + k4 * 32 + 16);
                const int8x16_t w2 = vld1q_s8(p.q_hi + k4 * 32), w3 = vld1q_s8(p.q_hi + k4 * 32 + 16);
                for (int r = 0; r < R; ++r) {
                    sum[r][0] = vdotq_laneq_s32(sum[r][0], w0, a[r], decltype(lane)::value);
                    sum[r][1] = vdotq_laneq_s32(sum[r][1], w1, a[r], decltype(lane)::value);
                    sum[r][2] = vdotq_laneq_s32(sum[r][2], w2, a[r], decltype(lane)::value);
                    sum[r][3] = vdotq_laneq_s32(sum[r][3], w3, a[r], decltype(lane)::value);
                }
            };
            for (int k4 = 0; k4 < 16; k4 += 4) {
                int8x16_t a[R];
                for (int r = 0; r < R; ++r) a[r] = vld1q_s8(aq[(size_t)r * ng + g].qs + k4 * 4);
                four(k4, a, std::integral_constant<int, 0>{});
                four(k4 + 1, a, std::integral_constant<int, 1>{});
                four(k4 + 2, a, std::integral_constant<int, 2>{});
                four(k4 + 3, a, std::integral_constant<int, 3>{});
            }
            for (int r = 0; r < R; ++r) {
                const float da = aq[(size_t)r * ng + g].d;
                for (int q = 0; q < 4; ++q) {
                    acc[r][q] = vfmaq_f32(acc[r][q], vcvtq_f32_s32(sum[r][q]), vmulq_n_f32(vld1q_f32(p.d + q * 4), da));
                }
            }
        }
        for (int r = 0; r < R; ++r) store_tile_neon(dst + (size_t)r * ldc, n_cnt, acc[r], nullptr, beta);
    }

    void matmul_tiles_neon(
        const ActBlockQ8 * aq, int32_t M, int32_t t0, int32_t t1, float beta, float * C, int32_t ldc
    ) const {
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const Int8Panel16x64 * tp = panels.data() + (size_t)t * ng;
            int32_t m = 0;
            for (; m + 4 <= M; m += 4) {
                matmul_rows_neon<4>(aq + (size_t)m * ng, tp, ng, n_cnt, beta, C + (size_t)m * ldc + n_base, ldc);
            }
            for (; m < M; ++m) {
                matmul_rows_neon<1>(aq + (size_t)m * ng, tp, ng, n_cnt, beta, C + (size_t)m * ldc + n_base, ldc);
            }
        }
    }
#endif

#ifdef MITSUME_HAVE_I8MM_TARGET
    /// `P` pairs of rows at once. SMMLA multiplies the eight inputs of two rows with the weights of two outputs. With
    /// `odd`, the one pair has only its first row.
    template <int P>
    MITSUME_TARGET_I8MM static inline void matmul_pairs_i8mm(
        const ActBlockQ8 * aq, const Int8Panel16x64 * tp, int32_t ng, int32_t n_cnt, float beta, float * dst, int32_t ldc,
        bool odd
    ) {
        float32x4_t acc[2 * P][4];
        for (int r = 0; r < 2 * P; ++r) for (int q = 0; q < 4; ++q) acc[r][q] = vdupq_n_f32(0.0f);
        for (int32_t g = 0; g < ng; ++g) {
            const Int8Panel16x64 & p = tp[g];
            int32x4_t sum[P][8];
            for (int r = 0; r < P; ++r) for (int q = 0; q < 8; ++q) sum[r][q] = vdupq_n_s32(0);
            for (int k8 = 0; k8 < 8; ++k8) {
                int8x16_t a[P];
                for (int r = 0; r < P; ++r) {
                    const int8x8_t first = vld1_s8(aq[(size_t)(2 * r) * ng + g].qs + k8 * 8);
                    a[r] = vcombine_s8(first, odd ? first : vld1_s8(aq[(size_t)(2 * r + 1) * ng + g].qs + k8 * 8));
                }
                for (int q = 0; q < 4; ++q) {
                    const int8x16_t lo = vld1q_s8(p.q_lo + k8 * 64 + q * 16), hi = vld1q_s8(p.q_hi + k8 * 64 + q * 16);
                    for (int r = 0; r < P; ++r) {
                        sum[r][q] = vmmlaq_s32(sum[r][q], a[r], lo);
                        sum[r][q + 4] = vmmlaq_s32(sum[r][q + 4], a[r], hi);
                    }
                }
            }
            for (int r = 0; r < P; ++r) {
                const float d0 = aq[(size_t)(2 * r) * ng + g].d;
                const float d1 = odd ? 0.0f : aq[(size_t)(2 * r + 1) * ng + g].d;
                for (int q = 0; q < 4; ++q) {
                    // Each sum holds two outputs of the first row, then the same two of the second.
                    const int64x2_t x = vreinterpretq_s64_s32(sum[r][2 * q]), y = vreinterpretq_s64_s32(sum[r][2 * q + 1]);
                    const float32x4_t s0 = vcvtq_f32_s32(vreinterpretq_s32_s64(vzip1q_s64(x, y)));
                    const float32x4_t s1 = vcvtq_f32_s32(vreinterpretq_s32_s64(vzip2q_s64(x, y)));
                    const float32x4_t d = vld1q_f32(p.d + q * 4);
                    acc[2 * r][q] = vfmaq_f32(acc[2 * r][q], s0, vmulq_n_f32(d, d0));
                    acc[2 * r + 1][q] = vfmaq_f32(acc[2 * r + 1][q], s1, vmulq_n_f32(d, d1));
                }
            }
        }
        for (int r = 0; r < (odd ? 1 : 2 * P); ++r) store_tile_neon(dst + (size_t)r * ldc, n_cnt, acc[r], nullptr, beta);
    }

    MITSUME_TARGET_I8MM void matmul_tiles_i8mm(
        const ActBlockQ8 * aq, int32_t M, int32_t t0, int32_t t1, float beta, float * C, int32_t ldc
    ) const {
        for (int32_t t = t0; t < t1; ++t) {
            const int32_t n_base = t * 16;
            const int32_t n_cnt = std::min(16, N - n_base);
            const Int8Panel16x64 * tp = panels.data() + (size_t)t * ng;
            int32_t m = 0;
            for (; m + 4 <= M; m += 4) {
                matmul_pairs_i8mm<2>(aq + (size_t)m * ng, tp, ng, n_cnt, beta, C + (size_t)m * ldc + n_base, ldc, false);
            }
            for (; m < M; m += 2) {
                matmul_pairs_i8mm<1>(aq + (size_t)m * ng, tp, ng, n_cnt, beta, C + (size_t)m * ldc + n_base, ldc, m + 1 == M);
            }
        }
    }
#endif

    void matmul_q8(const ActBlockQ8 * aq, int32_t M, float beta, float * C, int32_t ldc) const {
        auto run_tiles = [&](int32_t t0, int32_t t1) {
#if defined(__x86_64__) || defined(_M_X64)
            const auto & feat = cpu_features();
#ifdef MITSUME_HAVE_AVX512VNNI_TARGET
            if (feat.avx512_vnni) {
                matmul_tiles_avx512vnni(aq, M, t0, t1, beta, C, ldc);
                return;
            }
#endif
#ifdef MITSUME_HAVE_AVXVNNI_TARGET
            if (feat.avx_vnni) {
                matmul_tiles_avxvnni(aq, M, t0, t1, beta, C, ldc);
                return;
            }
#endif
            if (feat.avx2_fma) {
                matmul_tiles_avx2(aq, M, t0, t1, beta, C, ldc);
                return;
            }
#endif
#ifdef MITSUME_HAVE_I8MM_TARGET
            if (for_i8mm) {
                matmul_tiles_i8mm(aq, M, t0, t1, beta, C, ldc);
                return;
            }
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
            matmul_tiles_neon(aq, M, t0, t1, beta, C, ldc);
#else
            matmul_tiles_scalar(aq, M, t0, t1, beta, C, ldc);
#endif
        };
        const int64_t work = (int64_t)M * N * K;
        if (work >= 65536 && n_tiles >= 4) {
            parallel_for_range(n_tiles, 4, run_tiles, 1);
        } else {
            run_tiles(0, n_tiles);
        }
    }

    static const char * isa_label() {
#if defined(__x86_64__) || defined(_M_X64)
        const auto & f = cpu_features();
#ifdef MITSUME_HAVE_AVX512VNNI_TARGET
        if (f.avx512_vnni) return "avx512-vnni";
#endif
#ifdef MITSUME_HAVE_AVXVNNI_TARGET
        if (f.avx_vnni) return "avx-vnni";
#endif
        if (f.avx2_fma) return "avx2-fma";
        return "x86-scalar";
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_DOTPROD)
        return cpu_features().neon_i8mm ? "neon-i8mm" : "neon-sdot";
#else
        return "neon-scalar";
#endif
#else
        return "scalar";
#endif
    }
};

} // namespace mitsume_cpu
