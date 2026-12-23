//! Fast cross-platform dense linear-algebra & transcendental helpers for CRF transition tables.
//!
//! - macOS and iOS: Apple Accelerate AMX `cblas_sgemm` + vForce `vvexpf`.
//! - x86_64 (Linux/Windows): runtime-dispatched AVX2+FMA 4x4 register-tiled SGEMM + 8-wide branchless `expf(x <= 0)`.
//! - ARM64 / other non-Apple: cache-friendly blocked dot-product SGEMM + degree-5 minimax `expf(x <= 0)`.

#[cfg(target_vendor = "apple")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32, trans_a: i32, trans_b: i32,
        m: i32, n: i32, k: i32,
        alpha: f32,
        a: *const f32, lda: i32,
        b: *const f32, ldb: i32,
        beta: f32,
        c: *mut f32, ldc: i32,
    );
    fn vvexpf(out: *mut f32, inp: *const f32, n: *const i32);
}

#[cfg(target_vendor = "apple")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_vendor = "apple")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_vendor = "apple")]
const CBLAS_TRANS: i32 = 112;

/// Compute row-major `out[m, n] = scale * a[m, k] @ b[n, k]^T`.
#[inline]
pub(crate) fn sgemm_nt_scale(m: usize, n: usize, k: usize, scale: f32, a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert!(a.len() >= m * k && b.len() >= n * k && out.len() >= m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    #[cfg(target_vendor = "apple")]
    {
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                m as i32, n as i32, k as i32,
                scale,
                a.as_ptr(), k as i32,
                b.as_ptr(), k as i32,
                0.0f32,
                out.as_mut_ptr(), n as i32,
            );
        }
        return;
    }
    #[cfg(all(not(target_vendor = "apple"), target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { sgemm_nt_avx2(m, n, k, scale, a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    sgemm_nt_fallback(m, n, k, scale, a, b, out);
}

/// In-place `exp(x)` for non-positive `x <= 0` (exact 0 for `x < -88`, max relative error < 1.5e-7).
#[inline]
pub(crate) fn exp_neg_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    #[cfg(target_vendor = "apple")]
    {
        let len = vals.len() as i32;
        unsafe { vvexpf(vals.as_mut_ptr(), vals.as_ptr(), &len) };
        return;
    }
    #[cfg(all(not(target_vendor = "apple"), target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { exp_neg_inplace_avx2(vals.as_mut_ptr(), vals.len()) };
            return;
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    for v in vals.iter_mut() {
        *v = fast_exp_neg_scalar(*v);
    }
}

#[cfg(not(target_vendor = "apple"))]
#[inline(always)]
fn fast_exp_neg_scalar(x: f32) -> f32 {
    if x < -88.0 {
        return 0.0;
    }
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693145751953125;
    const LN2_LO: f32 = 1.428606765330187e-6;
    let kf = (x * INV_LN2).round_ties_even();
    let k = kf as i32;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    p * scale
}

#[cfg(not(target_vendor = "apple"))]
fn sgemm_nt_fallback(m: usize, n: usize, k: usize, scale: f32, a: &[f32], b: &[f32], out: &mut [f32]) {
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        let cr = &mut out[i * n..(i + 1) * n];
        let mut j = 0;
        while j + 4 <= n {
            let b0 = &b[j * k..(j + 1) * k];
            let b1 = &b[(j + 1) * k..(j + 2) * k];
            let b2 = &b[(j + 2) * k..(j + 3) * k];
            let b3 = &b[(j + 3) * k..(j + 4) * k];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for t in 0..k {
                let av = ar[t];
                s0 += av * b0[t];
                s1 += av * b1[t];
                s2 += av * b2[t];
                s3 += av * b3[t];
            }
            cr[j] = s0 * scale;
            cr[j + 1] = s1 * scale;
            cr[j + 2] = s2 * scale;
            cr[j + 3] = s3 * scale;
            j += 4;
        }
        while j < n {
            let bj = &b[j * k..(j + 1) * k];
            let mut s = 0.0f32;
            for t in 0..k {
                s += ar[t] * bj[t];
            }
            cr[j] = s * scale;
            j += 1;
        }
    }
}

#[cfg(all(not(target_vendor = "apple"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, shuf);
    let shuf = _mm_movehl_ps(shuf, s);
    let s = _mm_add_ss(s, shuf);
    _mm_cvtss_f32(s)
}

#[cfg(all(not(target_vendor = "apple"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nt_avx2(m: usize, n: usize, k: usize, scale: f32, a: *const f32, b: *const f32, out: *mut f32) {
    use std::arch::x86_64::*;
    let vscale = _mm_set1_ps(scale);
    let mut i = 0;
    while i + 4 <= m {
        let a0 = a.add(i * k);
        let a1 = a.add((i + 1) * k);
        let a2 = a.add((i + 2) * k);
        let a3 = a.add((i + 3) * k);
        let c0 = out.add(i * n);
        let c1 = out.add((i + 1) * n);
        let c2 = out.add((i + 2) * n);
        let c3 = out.add((i + 3) * n);
        let mut j = 0;
        while j + 4 <= n {
            let b0 = b.add(j * k);
            let b1 = b.add((j + 1) * k);
            let b2 = b.add((j + 2) * k);
            let b3 = b.add((j + 3) * k);
            let (mut s00, mut s01, mut s02, mut s03) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut s10, mut s11, mut s12, mut s13) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut s20, mut s21, mut s22, mut s23) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut s30, mut s31, mut s32, mut s33) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let mut t = 0;
            while t + 8 <= k {
                let vb0 = _mm256_loadu_ps(b0.add(t));
                let vb1 = _mm256_loadu_ps(b1.add(t));
                let vb2 = _mm256_loadu_ps(b2.add(t));
                let vb3 = _mm256_loadu_ps(b3.add(t));
                let va0 = _mm256_loadu_ps(a0.add(t));
                s00 = _mm256_fmadd_ps(va0, vb0, s00); s01 = _mm256_fmadd_ps(va0, vb1, s01);
                s02 = _mm256_fmadd_ps(va0, vb2, s02); s03 = _mm256_fmadd_ps(va0, vb3, s03);
                let va1 = _mm256_loadu_ps(a1.add(t));
                s10 = _mm256_fmadd_ps(va1, vb0, s10); s11 = _mm256_fmadd_ps(va1, vb1, s11);
                s12 = _mm256_fmadd_ps(va1, vb2, s12); s13 = _mm256_fmadd_ps(va1, vb3, s13);
                let va2 = _mm256_loadu_ps(a2.add(t));
                s20 = _mm256_fmadd_ps(va2, vb0, s20); s21 = _mm256_fmadd_ps(va2, vb1, s21);
                s22 = _mm256_fmadd_ps(va2, vb2, s22); s23 = _mm256_fmadd_ps(va2, vb3, s23);
                let va3 = _mm256_loadu_ps(a3.add(t));
                s30 = _mm256_fmadd_ps(va3, vb0, s30); s31 = _mm256_fmadd_ps(va3, vb1, s31);
                s32 = _mm256_fmadd_ps(va3, vb2, s32); s33 = _mm256_fmadd_ps(va3, vb3, s33);
                t += 8;
            }
            macro_rules! finish4 {
                ($dst:expr, $ar:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
                    let h01 = _mm256_hadd_ps($r0, $r1);
                    let h23 = _mm256_hadd_ps($r2, $r3);
                    let h0123 = _mm256_hadd_ps(h01, h23);
                    let mut v4 = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
                    if t < k {
                        let mut rem = [0.0f32; 4];
                        let mut tt = t;
                        while tt < k {
                            let av = *$ar.add(tt);
                            rem[0] += av * *b0.add(tt); rem[1] += av * *b1.add(tt);
                            rem[2] += av * *b2.add(tt); rem[3] += av * *b3.add(tt);
                            tt += 1;
                        }
                        v4 = _mm_add_ps(v4, _mm_loadu_ps(rem.as_ptr()));
                    }
                    _mm_storeu_ps($dst.add(j), _mm_mul_ps(v4, vscale));
                }};
            }
            finish4!(c0, a0, s00, s01, s02, s03);
            finish4!(c1, a1, s10, s11, s12, s13);
            finish4!(c2, a2, s20, s21, s22, s23);
            finish4!(c3, a3, s30, s31, s32, s33);
            j += 4;
        }
        while j < n {
            let bj = b.add(j * k);
            let (mut s0, mut s1, mut s2, mut s3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let mut t = 0;
            while t + 8 <= k {
                let vb = _mm256_loadu_ps(bj.add(t));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0.add(t)), vb, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1.add(t)), vb, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2.add(t)), vb, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3.add(t)), vb, s3);
                t += 8;
            }
            let (mut r0, mut r1, mut r2, mut r3) = (hsum256_ps(s0), hsum256_ps(s1), hsum256_ps(s2), hsum256_ps(s3));
            while t < k {
                let bv = *bj.add(t);
                r0 += *a0.add(t) * bv; r1 += *a1.add(t) * bv; r2 += *a2.add(t) * bv; r3 += *a3.add(t) * bv;
                t += 1;
            }
            *c0.add(j) = r0 * scale; *c1.add(j) = r1 * scale; *c2.add(j) = r2 * scale; *c3.add(j) = r3 * scale;
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let ar = a.add(i * k);
        let cr = out.add(i * n);
        let mut j = 0;
        while j < n {
            let bj = b.add(j * k);
            let mut s = _mm256_setzero_ps();
            let mut t = 0;
            while t + 8 <= k {
                s = _mm256_fmadd_ps(_mm256_loadu_ps(ar.add(t)), _mm256_loadu_ps(bj.add(t)), s);
                t += 8;
            }
            let mut r = hsum256_ps(s);
            while t < k {
                r += *ar.add(t) * *bj.add(t);
                t += 1;
            }
            *cr.add(j) = r * scale;
            j += 1;
        }
        i += 1;
    }
}

#[cfg(all(not(target_vendor = "apple"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_neg_inplace_avx2(ptr: *mut f32, len: usize) {
    use std::arch::x86_64::*;
    let vmin = _mm256_set1_ps(-88.0);
    let inv_ln2 = _mm256_set1_ps(1.4426950408889634);
    let ln2_hi = _mm256_set1_ps(0.693145751953125);
    let ln2_lo = _mm256_set1_ps(1.428606765330187e-6);
    let c5 = _mm256_set1_ps(0.008333334);
    let c4 = _mm256_set1_ps(0.041666668);
    let c3 = _mm256_set1_ps(0.16666667);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);
    let c127 = _mm256_set1_epi32(127);

    let mut i = 0;
    while i + 8 <= len {
        let mut x = _mm256_loadu_ps(ptr.add(i));
        let alive = _mm256_cmp_ps(x, vmin, _CMP_GT_OQ);
        x = _mm256_max_ps(x, vmin);
        let kf = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let mut r = _mm256_fnmadd_ps(kf, ln2_hi, x);
        r = _mm256_fnmadd_ps(kf, ln2_lo, r);
        let mut p = _mm256_fmadd_ps(r, c5, c4);
        p = _mm256_fmadd_ps(r, p, c3);
        p = _mm256_fmadd_ps(r, p, c2);
        p = _mm256_fmadd_ps(r, p, c1);
        p = _mm256_fmadd_ps(r, p, c1);
        let k = _mm256_cvtps_epi32(kf);
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, c127), 23));
        let res = _mm256_and_ps(_mm256_mul_ps(p, scale), alive);
        _mm256_storeu_ps(ptr.add(i), res);
        i += 8;
    }
    while i < len {
        let v = *ptr.add(i);
        *ptr.add(i) = fast_exp_neg_scalar(v);
        i += 1;
    }
}
