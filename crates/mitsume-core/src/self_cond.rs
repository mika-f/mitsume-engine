//! Self-conditioning for the Semi-Markov CRF Pruner: an intermediate scoring head evaluates lattice edges
//! from the lower encoder layers, its CRF edge marginals weight each edge's feature embedding, and each
//! reading position receives the marginal-weighted sum over covering edges before the upper layers run.
//! The backend runs in two calls (`Backend::pruner_lower`, `pruner_upper`); between them the engine computes
//! exact forward-backward marginals (`marginals`) and spreads them across reading positions (`coverage`).

use crate::math::{exp_neg_inplace, sgemm_nt_scale};

/// Dot product with 8 independent partial sums (SIMD-friendly; kbest.rs has the same).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// The CRF's edge marginals over a lattice with positions 0..=n: the probability that a path drawn from the CRF uses
/// each edge (edges on no path from 0 to n get 0; the tests check it against the plain forward-backward), computed with each
/// position's transitions exponentiated once (shifted by their maximum) and shared by the forward and backward passes,
/// which become matrix-vector products.
#[allow(clippy::too_many_arguments)]
pub fn marginals(phi: &[f32], lp: &[f32], rp: &[f32], rank: usize, bos: &[f32], eos: &[f32], starts: &[u16],
                 ends: &[u16], n: usize) -> Vec<f32> {
    marginals_with_temp(phi, lp, rp, rank, bos, eos, starts, ends, n, 1.0)
}

/// Exact CRF edge marginals under temperature scaling `P(y) ∝ exp(S(y) / temp)`: `temp = 1.0` is the standard CRF
/// distribution, while `temp > 1.0` (e.g. `T_prune = 1.25`) softens overconfident marginals for homophone-safe DAG
/// pruning without changing the 1-best path or Pruner's scores.
#[allow(clippy::too_many_arguments)]
pub fn marginals_with_temp(phi: &[f32], lp: &[f32], rp: &[f32], rank: usize, bos: &[f32], eos: &[f32], starts: &[u16],
                           ends: &[u16], n: usize, temp: f32) -> Vec<f32> {
    let edges = phi.len();
    let inv_t = if temp > 0.0 && temp.is_finite() { 1.0 / temp as f64 } else { 1.0 };
    let scale = (1.0 / (rank as f64).sqrt()) * inv_t;
    let scale_f32 = scale as f32;
    // edges by start and by end position (counting sort, edge order kept)
    let group = |key: &[u16]| -> (Vec<usize>, Vec<u32>) {
        let mut offsets = vec![0usize; n + 2];
        for &k in key {
            offsets[k as usize + 1] += 1;
        }
        for i in 0..=n {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut order = vec![0u32; key.len()];
        for (e, &k) in key.iter().enumerate() {
            order[fill[k as usize]] = e as u32;
            fill[k as usize] += 1;
        }
        (offsets, order)
    };
    let (start_at, by_start) = group(starts);
    let (end_at, by_end) = group(ends);
    let outgoing = |i: usize| &by_start[start_at[i]..start_at[i + 1]];
    let incoming = |i: usize| &by_end[end_at[i]..end_at[i + 1]];

    // Precompute contiguous flat f32 transition exp-weights across all inner positions using BLAS + vvexpf.
    let mut w_offsets = vec![0usize; n + 2];
    let mut total_w = 0usize;
    for i in 1..n {
        w_offsets[i] = total_w;
        total_w += incoming(i).len() * outgoing(i).len();
    }
    w_offsets[n] = total_w;

    let mut w_buf = vec![0f32; total_w];
    let mut shift = vec![0f64; n + 1];
    let mut a_pack = Vec::<f32>::new();
    let mut b_pack = Vec::<f32>::new();
    for i in 1..n {
        let (inc, out) = (incoming(i), outgoing(i));
        let (ni, no) = (inc.len(), out.len());
        if ni == 0 || no == 0 {
            continue;
        }
        let dst = &mut w_buf[w_offsets[i]..w_offsets[i] + ni * no];
        if ni * no >= 64 && rank > 0 {
            a_pack.clear();
            a_pack.reserve(ni * rank);
            for &p in inc {
                a_pack.extend_from_slice(&lp[p as usize * rank..(p as usize + 1) * rank]);
            }
            b_pack.clear();
            b_pack.reserve(no * rank);
            for &o in out {
                b_pack.extend_from_slice(&rp[o as usize * rank..(o as usize + 1) * rank]);
            }
            sgemm_nt_scale(ni, no, rank, scale_f32, &a_pack, &b_pack, dst);
        } else {
            for (a, &p) in inc.iter().enumerate() {
                let left = &lp[p as usize * rank..(p as usize + 1) * rank];
                let row = &mut dst[a * no..(a + 1) * no];
                for (b, &o) in out.iter().enumerate() {
                    row[b] = dot(left, &rp[o as usize * rank..(o as usize + 1) * rank]) * scale_f32;
                }
            }
        }
        let mut max = f32::NEG_INFINITY;
        for &v in dst.iter() {
            if v > max {
                max = v;
            }
        }
        shift[i] = max as f64;
        for v in dst.iter_mut() {
            *v -= max;
        }
        exp_neg_inplace(dst);
    }

    let finite_max = |values: &mut dyn Iterator<Item = f64>| values.filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    // forward: alpha[e] = phi[e]/T + log sum over the edges p before it of exp(alpha[p] + T[p, e]/T)
    let mut alpha = vec![f64::NEG_INFINITY; edges];
    for &e in outgoing(0) {
        let e = e as usize;
        alpha[e] = phi[e] as f64 * inv_t + dot(&rp[e * rank..(e + 1) * rank], bos) as f64 * scale;
    }
    let mut v = Vec::<f32>::new();
    let mut acc = Vec::<f32>::new();
    for i in 1..n {
        let (inc, out) = (incoming(i), outgoing(i));
        let (ni, no) = (inc.len(), out.len());
        if ni == 0 || no == 0 {
            continue;
        }
        let m = finite_max(&mut inc.iter().map(|&p| alpha[p as usize]));
        if m == f64::NEG_INFINITY {
            continue;
        }
        v.clear();
        v.extend(inc.iter().map(|&p| (alpha[p as usize] - m).exp() as f32));
        let w = &w_buf[w_offsets[i]..w_offsets[i] + ni * no];
        acc.clear();
        acc.resize(no, 0.0f32);
        for (a, &x) in v.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let row = &w[a * no..(a + 1) * no];
            for (dst, &wij) in acc.iter_mut().zip(row) {
                *dst += x * wij;
            }
        }
        for (&o, &sum) in out.iter().zip(&acc) {
            if sum > 0.0 {
                alpha[o as usize] = phi[o as usize] as f64 * inv_t + m + shift[i] + (sum as f64).ln();
            }
        }
    }
    // backward: beta[e] = log sum over the edges o after it of exp(T[e, o]/T + phi[o]/T + beta[o])
    let mut beta = vec![f64::NEG_INFINITY; edges];
    for &e in incoming(n) {
        let e = e as usize;
        beta[e] = dot(&lp[e * rank..(e + 1) * rank], eos) as f64 * scale;
    }
    for i in (1..n).rev() {
        let (inc, out) = (incoming(i), outgoing(i));
        let (ni, no) = (inc.len(), out.len());
        if ni == 0 || no == 0 {
            continue;
        }
        let m = finite_max(&mut out.iter().map(|&o| phi[o as usize] as f64 * inv_t + beta[o as usize]));
        if m == f64::NEG_INFINITY {
            continue;
        }
        v.clear();
        v.extend(out.iter().map(|&o| (phi[o as usize] as f64 * inv_t + beta[o as usize] - m).exp() as f32));
        let w = &w_buf[w_offsets[i]..w_offsets[i] + ni * no];
        for (a, &p) in inc.iter().enumerate() {
            let row = &w[a * no..(a + 1) * no];
            let sum = dot(row, &v) as f64;
            if sum > 0.0 {
                beta[p as usize] = m + shift[i] + sum.ln();
            }
        }
    }
    let ends_n: Vec<f64> = incoming(n).iter().map(|&e| alpha[e as usize] + beta[e as usize]).collect();
    let m = finite_max(&mut ends_n.iter().copied());
    if m == f64::NEG_INFINITY {
        return vec![0.0; edges];
    }
    let log_z = m + ends_n.iter().filter(|x| x.is_finite()).map(|x| (x - m).exp()).sum::<f64>().ln();
    (0..edges).map(|e| (alpha[e] + beta[e] - log_z).exp() as f32).collect()
}

/// The marginals spread over the reading: [positions × edges], row-major, where an edge's marginal stands at every
/// position i with start <= i < end and 0 elsewhere. Times the edges' projected features, it gives each position's
/// feedback (`_feedback` in mitsume: the sum over the edges covering a position of marginal × cond_proj(features)).
pub fn coverage(marginals: &[f32], starts: &[u16], ends: &[u16], positions: usize) -> Vec<f32> {
    let edges = marginals.len();
    let mut out = vec![0f32; positions * edges];
    for e in 0..edges {
        let (start, end) = (starts[e] as usize, (ends[e] as usize).min(positions));
        for i in start..end {
            out[i * edges + e] = marginals[e];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain forward-backward in f64 over every edge pair: the reference for `marginals`.
    #[allow(clippy::too_many_arguments)]
    fn reference_marginals(phi: &[f32], lp: &[f32], rp: &[f32], rank: usize, bos: &[f32], eos: &[f32], starts: &[u16],
                           ends: &[u16], n: usize) -> Vec<f32> {
        let edges = phi.len();
        let scale = 1.0 / (rank as f64).sqrt();
        let row = |m: &[f32], e: usize| -> Vec<f32> { m[e * rank..(e + 1) * rank].to_vec() };
        let trans = |p: usize, e: usize| dot(&lp[p * rank..(p + 1) * rank], &rp[e * rank..(e + 1) * rank]) as f64 * scale;
        let mut by_start = vec![Vec::new(); n + 1];
        let mut by_end = vec![Vec::new(); n + 1];
        for e in 0..edges {
            by_start[starts[e] as usize].push(e);
            by_end[ends[e] as usize].push(e);
        }
        let logsumexp = |values: &mut dyn Iterator<Item = f64>| -> f64 {
            let values: Vec<f64> = values.filter(|v| v.is_finite()).collect();
            let Some(max) = values.iter().copied().reduce(f64::max) else { return f64::NEG_INFINITY };
            max + values.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
        };
        let mut alpha = vec![f64::NEG_INFINITY; edges];
        for pos in 0..n {
            for &e in &by_start[pos] {
                alpha[e] = phi[e] as f64 + if pos == 0 {
                    dot(&row(rp, e), bos) as f64 * scale
                } else {
                    logsumexp(&mut by_end[pos].iter().map(|&p| alpha[p] + trans(p, e)))
                };
            }
        }
        let mut beta = vec![f64::NEG_INFINITY; edges];
        for pos in (1..=n).rev() {
            for &e in &by_end[pos] {
                beta[e] = if pos == n {
                    dot(&row(lp, e), eos) as f64 * scale
                } else {
                    logsumexp(&mut by_start[pos].iter().map(|&o| trans(e, o) + phi[o] as f64 + beta[o]))
                };
            }
        }
        let log_z = logsumexp(&mut by_end[n].iter().map(|&e| alpha[e] + beta[e]));
        (0..edges).map(|e| if log_z.is_finite() { (alpha[e] + beta[e] - log_z).exp() as f32 } else { 0.0 }).collect()
    }

    /// A lattice over 3 positions with rank-2 transitions: the reference's marginals, summing to 1 at every position
    /// over the edges covering it.
    #[test]
    fn marginals_match_and_cover_each_position_once() {
        let starts = [0u16, 0, 1, 1, 2, 0];
        let ends = [1u16, 2, 2, 3, 3, 3];
        let phi = [0.5f32, -0.2, 0.1, 0.3, -0.4, -1.0];
        let lp: Vec<f32> = (0..12).map(|i| ((i * 7 % 5) as f32 - 2.0) * 0.3).collect();
        let rp: Vec<f32> = (0..12).map(|i| ((i * 3 % 4) as f32 - 1.5) * 0.4).collect();
        let (bos, eos) = ([0.2f32, -0.1], [0.3f32, 0.05]);
        let ours = marginals(&phi, &lp, &rp, 2, &bos, &eos, &starts, &ends, 3);
        let reference = reference_marginals(&phi, &lp, &rp, 2, &bos, &eos, &starts, &ends, 3);
        for (a, b) in ours.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-6, "{ours:?} vs {reference:?}");
        }
        let cover = coverage(&ours, &starts, &ends, 3);
        for i in 0..3 {
            let sum: f32 = cover[i * 6..(i + 1) * 6].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "position {i}: {sum}");
        }
        assert_eq!(cover[2 * 6], 0.0, "edge 0 ends at 1");
        assert_eq!(cover[2 * 6 + 5], ours[5], "edge 5 covers 0..3");
    }

    /// Random lattices with large scores, edges no path reaches and edges that reach no end: as the reference's.
    #[test]
    fn marginals_match_on_random_lattices() {
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f32 / (1u64 << 31) as f32
        };
        for trial in 0..50 {
            let n = 2 + trial % 9;
            let (mut starts, mut ends) = (Vec::new(), Vec::new());
            for s in 0..n {
                for len in 1..=3.min(n - s) {
                    if next() < 0.7 || len == 1 {
                        starts.push(s as u16);
                        ends.push((s + len) as u16);
                    }
                }
            }
            // an edge into a dead end: from position 1 to n (fine) and one starting where nothing reaches is
            // impossible here; drop every edge ending at 1 sometimes to leave edges no path reaches
            if trial % 3 == 0 && n > 2 {
                let keep: Vec<bool> = ends.iter().map(|&e| e != 1).collect();
                starts = starts.iter().zip(&keep).filter(|(_, &k)| k).map(|(&s, _)| s).collect();
                ends = ends.iter().copied().filter(|&e| e != 1).collect();
            }
            let edges = starts.len();
            let rank = 4;
            let phi: Vec<f32> = (0..edges).map(|_| (next() - 0.5) * 20.0).collect();
            let lp: Vec<f32> = (0..edges * rank).map(|_| (next() - 0.5) * 6.0).collect();
            let rp: Vec<f32> = (0..edges * rank).map(|_| (next() - 0.5) * 6.0).collect();
            let bos: Vec<f32> = (0..rank).map(|_| next() - 0.5).collect();
            let eos: Vec<f32> = (0..rank).map(|_| next() - 0.5).collect();
            let ours = marginals(&phi, &lp, &rp, rank, &bos, &eos, &starts, &ends, n);
            let reference = reference_marginals(&phi, &lp, &rp, rank, &bos, &eos, &starts, &ends, n);
            for (a, b) in ours.iter().zip(&reference) {
                assert!((a - b).abs() < 1e-5, "trial {trial}: {ours:?} vs {reference:?}");
            }
        }
    }
}
