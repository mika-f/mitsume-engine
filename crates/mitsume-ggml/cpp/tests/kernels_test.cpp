// The NEON kernels of cpu_kernels.hpp against plain loops. On an ARM Mac:
//
//   clang++ -std=c++17 -O3 -I crates/mitsume-ggml/cpp crates/mitsume-ggml/cpp/tests/kernels_test.cpp \
//     -framework Accelerate -o /tmp/kernels_test && /tmp/kernels_test
//
// For Android with the NDK's aarch64-linux-android35-clang++, -march=armv8.2-a+dotprod+fp16 and
// -static-libstdc++ in place of the framework. Run it with MITSUME_GGML_THREADS=2 as well, to have the work split.
#include "cpu_kernels.hpp"

#include <cstdio>
#if defined(__linux__)
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <random>
#include <vector>

using namespace mitsume_cpu;

static int failures = 0;

static void near(const char * what, const std::vector<float> & got, const std::vector<float> & want, float tolerance) {
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(std::fabs(got[i] - want[i]) <= tolerance)) {
            std::printf("FAILED %s: [%zu] is %g, not %g\n", what, i, got[i], want[i]);
            ++failures;
            return;
        }
    }
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) x = dist(rng);
        return v;
    };
    int cases = 0, i8mm_cases = 0;
#if defined(__APPLE__)
    // The models leave it alone there, but the kernel can be tested.
    int apple = 0;
    size_t size = sizeof apple;
    const bool has_i8mm = sysctlbyname("hw.optional.arm.FEAT_I8MM", &apple, &size, nullptr, 0) == 0 && apple;
#else
    const bool has_i8mm = cpu_features().neon_i8mm;
#endif
    // Tiles are 16 outputs wide and the kernels take several rows at once: sizes on both sides of either.
    for (int32_t N : {1, 15, 16, 17, 40, 256}) {
        for (int32_t K : {64, 128, 320}) {
            for (int32_t M : {1, 2, 3, 4, 5, 8, 23}) {
                const int32_t ldc = N + 3;
                const auto w = random((size_t)N * K), a = random((size_t)M * K), bias = random(N);
                const auto start = random((size_t)M * ldc);
                for (float beta : {0.0f, 1.0f}) {
                    char what[96];
                    // F32, with and without a bias. K may be anything there: one less.
                    for (const float * b : {(const float *)nullptr, bias.data()}) {
                        const int32_t k = K - 1;
                        PackedF32Mat mat;
                        mat.pack_nxk_f32(w.data(), N, k);
                        auto got = start, want = start;
                        for (int32_t m = 0; m < M; ++m) {
                            for (int32_t n = 0; n < N; ++n) {
                                double s = b ? b[n] : 0.0;
                                for (int32_t i = 0; i < k; ++i) s += (double)a[(size_t)m * k + i] * w[(size_t)n * k + i];
                                float & dst = want[(size_t)m * ldc + n];
                                dst = (float)(s + (beta != 0.0f ? dst : 0.0f));
                            }
                        }
                        mat.matmul_tiles_neon(a.data(), M, 0, mat.n_tiles, b, beta, got.data(), ldc);
                        std::snprintf(what, sizeof what, "f32 M=%d N=%d K=%d beta=%g bias=%d", M, N, k, beta, b != nullptr);
                        near(what, got, want, 2e-4f);
                        got = start;
                        mat.matmul(a.data(), M, b, beta, got.data(), ldc);
                        near(what, got, want, 2e-4f);
                        ++cases;
                    }
                    // INT8: the same integers, so nearly the same result as the scalar code.
                    PackedInt8Mat mat;
                    mat.pack_nxk_f32(w.data(), N, K, false);
                    std::vector<ActBlockQ8> plain((size_t)M * (K / 64)), quick(plain.size());
                    std::memset((void *)plain.data(), 0, plain.size() * sizeof(ActBlockQ8));
                    std::memset((void *)quick.data(), 0, quick.size() * sizeof(ActBlockQ8));
                    quantize_rows_q8_scalar(a.data(), M, K, plain.data());
                    quantize_rows_q8_neon(a.data(), M, K, quick.data());
                    if (std::memcmp(plain.data(), quick.data(), plain.size() * sizeof(ActBlockQ8)) != 0) {
                        std::printf("FAILED quantize M=%d K=%d\n", M, K);
                        ++failures;
                    }
                    auto got = start, want = start;
                    mat.matmul_tiles_scalar(plain.data(), M, 0, mat.n_tiles, beta, want.data(), ldc);
                    mat.matmul_tiles_neon(plain.data(), M, 0, mat.n_tiles, beta, got.data(), ldc);
                    std::snprintf(what, sizeof what, "int8 M=%d N=%d K=%d beta=%g", M, N, K, beta);
                    near(what, got, want, 1e-5f);
#ifdef MITSUME_HAVE_I8MM_TARGET
                    // The same integers again, so the very same floats as with SDOT.
                    if (has_i8mm) {
                        PackedInt8Mat pairs;
                        pairs.pack_nxk_f32(w.data(), N, K, true);
                        auto exact = start;
                        pairs.matmul_tiles_i8mm(plain.data(), M, 0, pairs.n_tiles, beta, exact.data(), ldc);
                        std::snprintf(what, sizeof what, "i8mm M=%d N=%d K=%d beta=%g", M, N, K, beta);
                        near(what, exact, got, 0.0f);
                        ++i8mm_cases;
                    }
#endif
                    // And by the way in that the models take.
                    AlignedVec<ActBlockQ8> act;
                    quantize_rows_q8(a.data(), M, K, act);
                    got = start;
                    mat.pack_nxk_f32(w.data(), N, K);
                    mat.matmul_q8(act.data(), M, beta, got.data(), ldc);
                    near(what, got, want, 1e-5f);
                    ++cases;
                }
            }
        }
    }
    // The products of two inputs, whose rows are apart, as those of the heads of an attention are.
    for (int32_t N : {1, 3, 4, 16, 17, 39}) {
        for (int32_t K : {1, 7, 8, 32, 41}) {
            for (int32_t M : {1, 3, 4, 9}) {
                const int32_t lda = K + 5, ldc = N + 2;
                const auto a = random((size_t)M * lda);
                const auto start = random((size_t)M * ldc);
                for (float beta : {0.0f, 1.0f, 0.5f}) {
                    for (bool transposed : {true, false}) {
                        const int32_t ldb = transposed ? K + 4 : N + 4;
                        const auto b = random((size_t)(transposed ? N : K) * ldb);
                        auto got = start, want = start;
                        for (int32_t m = 0; m < M; ++m) {
                            for (int32_t n = 0; n < N; ++n) {
                                double sum = 0.0;
                                for (int32_t k = 0; k < K; ++k) {
                                    sum += (double)a[(size_t)m * lda + k]
                                        * (transposed ? b[(size_t)n * ldb + k] : b[(size_t)k * ldb + n]);
                                }
                                float & dst = want[(size_t)m * ldc + n];
                                dst = (float)(0.7 * sum + beta * dst);
                            }
                        }
                        const auto kernel = transposed ? sgemm_nt_range_neon : sgemm_nn_range_neon;
                        kernel(0, M, N, K, 0.7f, a.data(), lda, b.data(), ldb, beta, got.data(), ldc);
                        char what[96];
                        std::snprintf(what, sizeof what, "%s M=%d N=%d K=%d beta=%g", transposed ? "nt" : "nn", M, N, K, beta);
                        near(what, got, want, 2e-5f);
                        ++cases;
                    }
                }
            }
        }
    }
    // The extremes: all of one sign and size, and nothing at all.
    for (float x : {1.0f, -1.0f, 0.0f}) {
        const std::vector<float> flat(64 * 16, x);
        std::vector<ActBlockQ8> plain(16), quick(16);
        std::memset((void *)plain.data(), 0, plain.size() * sizeof(ActBlockQ8));
        std::memset((void *)quick.data(), 0, quick.size() * sizeof(ActBlockQ8));
        quantize_rows_q8_scalar(flat.data(), 16, 64, plain.data());
        quantize_rows_q8_neon(flat.data(), 16, 64, quick.data());
        if (std::memcmp(plain.data(), quick.data(), plain.size() * sizeof(ActBlockQ8)) != 0) {
            std::printf("FAILED quantize all %g\n", x);
            ++failures;
        }
        PackedInt8Mat mat;
        mat.pack_nxk_f32(flat.data(), 16, 64, false);
        std::vector<float> got(16 * 16), want(16 * 16);
        mat.matmul_tiles_scalar(plain.data(), 16, 0, 1, 0.0f, want.data(), 16);
        mat.matmul_tiles_neon(plain.data(), 16, 0, 1, 0.0f, got.data(), 16);
        near("int8 flat", got, want, 1e-4f);
#ifdef MITSUME_HAVE_I8MM_TARGET
        if (has_i8mm) {
            std::vector<float> exact(16 * 16);
            mat.pack_nxk_f32(flat.data(), 16, 64, true);
            mat.matmul_tiles_i8mm(plain.data(), 16, 0, 1, 0.0f, exact.data(), 16);
            near("i8mm flat", exact, got, 0.0f);
            ++i8mm_cases;
        }
#endif
        ++cases;
    }
#if defined(__linux__)
    // The workers can be named to the system, from the moment there is a pool.
    int32_t ids[32];
    const int32_t n_ids = global_cpu_pool().worker_ids(ids, 32);
    bool right = n_ids == global_cpu_pool().n_threads - 1;
    for (int32_t i = 0; i < n_ids; ++i) {
        char dir[64];
        std::snprintf(dir, sizeof dir, "/proc/self/task/%d", ids[i]);
        right = right && ids[i] != (int32_t)getpid() && access(dir, F_OK) == 0;
        for (int32_t j = 0; j < i; ++j) right = right && ids[i] != ids[j];
    }
    if (!right) {
        std::printf("FAILED worker ids\n");
        ++failures;
    }
#endif
    std::printf("%s: %d cases, %d with i8mm, %d failures\n", failures ? "FAILED" : "ok", cases, i8mm_cases, failures);
    return failures != 0;
}
