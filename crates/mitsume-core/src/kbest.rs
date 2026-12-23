//! The CRF's top paths over the lattice: a port of `kbest_paths` in src/eval_kbest.py.
//!
//! Edge scores phi [E], low-rank transition factors lp, rp [E, r] (row-major) and the BOS / EOS vectors come from
//! pruner. The score of a path is the sum of its edges' phi plus <lp(prev), rp(next)> / sqrt(r) for each pair of
//! adjacent edges, <rp(first), bos> / sqrt(r) and <lp(last), eos> / sqrt(r). The state is the last edge, so
//! keeping the best `beam` partial paths per edge gives the exact top `beam` paths.
//!
//! The same search runs over part of the reading (`kbest_span`): with the words around the part fixed, its two ends
//! are scored against them instead of BOS / EOS. That gives the candidates of one segment, or a conversion that must
//! break at a given position.

use std::collections::BinaryHeap;
use std::ops::Range;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::math::{exp_neg_inplace, sgemm_nt_scale};

/// (partial path score, index into the previous edges, rank in that edge's list), as one integer whose order is the
/// heap's: the best score first (in `f32::total_cmp`'s order), and among equal scores the earlier previous edge and
/// rank, as a stable sort of them would (the reference implementation's order: the new English edges tie often, their
/// scores being constants). Integers compare faster than that chain of comparisons.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Entry(u64);

impl Entry {
    /// The widths of the index and the rank in the key.
    const INDEX_BITS: u32 = 20;
    const RANK_BITS: u32 = 12;
    /// The largest beam the key holds.
    const MAX_BEAM: usize = 1 << Self::RANK_BITS;

    fn new(score: f32, i: u32, r: u32) -> Entry {
        debug_assert!(i < 1 << Self::INDEX_BITS && r < 1 << Self::RANK_BITS);
        let bits = score.to_bits();
        let ordered = if bits >> 31 == 1 { !bits } else { bits | 1 << 31 };
        let index = (1 << Self::INDEX_BITS) - 1 - i as u64;
        let rank = (1 << Self::RANK_BITS) - 1 - r as u64;
        Entry((ordered as u64) << 32 | index << Self::RANK_BITS | rank)
    }

    fn score(self) -> f32 {
        let ordered = (self.0 >> 32) as u32;
        f32::from_bits(if ordered >> 31 == 1 { ordered & !(1 << 31) } else { !ordered })
    }

    fn index(self) -> u32 {
        ((1 << Self::INDEX_BITS) - 1 - ((self.0 >> Self::RANK_BITS) & ((1 << Self::INDEX_BITS) - 1))) as u32
    }

    fn rank(self) -> u32 {
        ((1 << Self::RANK_BITS) - 1 - (self.0 & ((1 << Self::RANK_BITS) - 1))) as u32
    }
}

/// The largest beam the searches keep (larger ones are cut to it).
pub const MAX_BEAM: usize = Entry::MAX_BEAM;

/// Dot product with 8 independent partial sums, so the compiler can use SIMD (a plain float sum is sequential).
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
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

/// Independent lanes let the compiler vectorize the max without reassociating any
/// sums. As in the scalar scan, ignore NaNs and keep the first zero on a tie.
pub(crate) fn transition_max(values: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let mut chunks = values.chunks_exact(8);
    for row in &mut chunks {
        for j in 0..8 {
            if row[j] > lanes[j] {
                lanes[j] = row[j];
            }
        }
    }
    let mut best = f32::NEG_INFINITY;
    for &v in lanes.iter().chain(chunks.remainder()) {
        if v > best {
            best = v;
        }
    }
    if best == 0.0 {
        return *values.iter().find(|&&v| v == 0.0).unwrap();
    }
    best
}

/// Counting sort preserves increasing edge indices within each nonempty group.
/// Pass contiguous rows directly to GEMM, packing only the scattered groups.
pub(crate) fn grouped_rows<'a>(data: &'a [f32], group: &[u32], rank: usize, buf: &'a mut Vec<f32>) -> &'a [f32] {
    let first = group[0] as usize;
    if group[group.len() - 1] as usize == first + group.len() - 1 {
        return &data[first * rank..(first + group.len()) * rank];
    }
    buf.clear();
    buf.reserve(group.len() * rank);
    for &e in group {
        let start = e as usize * rank;
        buf.extend_from_slice(&data[start..start + rank]);
    }
    buf
}

#[allow(clippy::too_many_arguments)]
pub fn kbest_paths(phi: &[f32], lp: &[f32], rp: &[f32], rank: usize, bos: &[f32], eos: &[f32], starts: &[u16],
                   ends: &[u16], n: usize, beam: usize) -> Vec<(f32, Vec<u32>)> {
    let span = Span { range: 0..n, first: bos, last: eos, allowed: &|_| true, words: None };
    kbest_span(phi, lp, rp, rank, starts, ends, &span, beam)
}

/// The part of the reading a search covers.
pub struct Span<'a> {
    /// Lattice positions; paths start at `range.start` and end at `range.end`.
    pub range: Range<usize>,
    /// Scores a path's first edge as <rp(first), first>: BOS, or lp of the edge before the span.
    pub first: &'a [f32],
    /// Scores a path's last edge as <lp(last), last>: EOS, or rp of the edge after the span.
    pub last: &'a [f32],
    /// Which edges inside the span a path may use.
    pub allowed: &'a dyn Fn(usize) -> bool,
    /// Edges of which two never follow each other directly (English words), if any.
    pub words: Option<&'a [bool]>,
}

/// The lattice the searches run over: edge potentials, transition factors, and edge positions.
#[derive(Clone, Copy)]
pub struct Potentials<'a> {
    pub phi: &'a [f32],
    pub lp: &'a [f32],
    pub rp: &'a [f32],
    pub rank: usize,
    pub starts: &'a [u16],
    pub ends: &'a [u16],
}

impl Potentials<'_> {
    fn row(&self, e: usize) -> Range<usize> {
        e * self.rank..(e + 1) * self.rank
    }

    fn scale(&self) -> f32 {
        1.0 / (self.rank as f32).sqrt()
    }

    /// The transition score from edge `p` to edge `e`, or None if the span forbids it.
    fn transition(&self, span: &Span, p: usize, e: usize) -> Option<f32> {
        if span.words.is_some_and(|words| words[p] && words[e]) {
            return None;
        }
        Some(dot(&self.lp[self.row(p)], &self.rp[self.row(e)]) * self.scale())
    }
}

/// The forward pass: per edge, the scores of its best `beam` partial paths (best first) and their back pointers, in
/// flat arrays (`beam` slots per edge; no allocation per edge), and the edges inside the span by start and by end
/// position (counting sorts, edge order kept).
struct Forward {
    beam: usize,
    /// How many of each edge's slots hold a partial path.
    count: Vec<u32>,
    scores: Vec<f32>,
    /// (previous edge, its rank) of each slot; (-1, -1) for a path that starts with the edge.
    back: Vec<(i32, i32)>,
    start_at: Vec<u32>,
    by_start: Vec<u32>,
    end_at: Vec<u32>,
    by_end: Vec<u32>,
}

impl Forward {
    /// The scores of edge `e`'s partial paths, best first (empty if none reaches it).
    fn scores(&self, e: usize) -> &[f32] {
        &self.scores[e * self.beam..e * self.beam + self.count[e] as usize]
    }

    /// The edges inside the span starting at `pos`, and ending there.
    fn by_start(&self, pos: usize) -> &[u32] {
        &self.by_start[self.start_at[pos] as usize..self.start_at[pos + 1] as usize]
    }

    fn by_end(&self, pos: usize) -> &[u32] {
        &self.by_end[self.end_at[pos] as usize..self.end_at[pos + 1] as usize]
    }

    fn path(&self, mut e: usize, mut r: usize) -> Vec<u32> {
        let mut path = Vec::new();
        loop {
            path.push(e as u32);
            let (pe, pr) = self.back[e * self.beam + r];
            if pe < 0 {
                break;
            }
            e = pe as usize;
            r = pr as usize;
        }
        path.reverse();
        path
    }
}

/// The transitions of every pair of an edge ending at a position inside the span and one starting there, computed
/// before the search (as `Potentials::transition` does, with `dot`), on several threads when there are many: per
/// position, [the place of p among the edges ending there][the place of o among those starting there].
struct Transitions {
    offsets: Vec<usize>,
    outs: Vec<usize>,
    values: Vec<f32>,
}

impl Transitions {
    /// Pairs from which the transitions are computed on several threads.
    #[cfg(not(target_vendor = "apple"))]
    const PARALLEL_PAIRS: usize = 16_384;
    const THREADS: usize = 4;

    fn new(lattice: &Potentials, pass: &Forward, begin: usize, n: usize) -> Transitions {
        let mut offsets = vec![0usize; n + 2];
        let mut outs = vec![0usize; n + 1];
        for pos in 0..=n {
            let pairs = if pos > begin && pos < n {
                outs[pos] = pass.by_start(pos).len();
                pass.by_end(pos).len() * outs[pos]
            } else {
                0
            };
            offsets[pos + 1] = offsets[pos] + pairs;
        }
        let total = offsets[n + 1];
        let mut values = vec![0f32; total];
        let scale = lattice.scale();
        let rank = lattice.rank;
        let fill = |positions: std::ops::Range<usize>, out: &mut [f32]| {
            let mut k = 0;
            let (mut a_buf, mut b_buf): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
            for pos in positions {
                let (inc, outs_at) = (pass.by_end(pos), pass.by_start(pos));
                let (m, n_out) = (inc.len(), outs_at.len());
                if m == 0 || n_out == 0 {
                    continue;
                }
                let count = m * n_out;
                if count >= 64 && rank > 0 {
                    let a = grouped_rows(lattice.lp, inc, rank, &mut a_buf);
                    let b = grouped_rows(lattice.rp, outs_at, rank, &mut b_buf);
                    sgemm_nt_scale(m, n_out, rank, scale, a, b, &mut out[k..k + count]);
                    k += count;
                    continue;
                }
                for &p in inc {
                    let left = &lattice.lp[lattice.row(p as usize)];
                    for &o in outs_at {
                        out[k] = dot(left, &lattice.rp[lattice.row(o as usize)]) * scale;
                        k += 1;
                    }
                }
            }
        };
        #[cfg(target_vendor = "apple")]
        let parallel_threshold = usize::MAX; // AMX cblas_sgemm on 1 thread beats pthread spawn overhead
        #[cfg(not(target_vendor = "apple"))]
        let parallel_threshold = Self::PARALLEL_PAIRS;
        // On Linux, even asking for the cgroup CPU quota can require file I/O.
        let threads = if total < parallel_threshold {
            1
        } else {
            std::thread::available_parallelism().map_or(1, |t| t.get()).min(Self::THREADS)
        };
        if threads < 2 {
            fill(0..n + 1, &mut values);
        } else {
            // positions in `threads` runs of about as many pairs each
            let mut cuts = vec![0usize];
            for pos in 0..=n {
                if offsets[pos + 1] * threads >= total * cuts.len() && cuts.len() < threads {
                    cuts.push(pos + 1);
                }
            }
            cuts.push(n + 1);
            cuts.dedup();
            std::thread::scope(|scope| {
                let mut rest: &mut [f32] = &mut values;
                for run in cuts.windows(2) {
                    let (from, to) = (run[0], run[1]);
                    let (mine, others) = rest.split_at_mut(offsets[to] - offsets[from]);
                    rest = others;
                    let fill = &fill;
                    scope.spawn(move || fill(from..to, mine));
                }
            });
        }
        Transitions { offsets, outs, values }
    }

    /// The transition from the `a`-th edge ending at `pos` to the `b`-th starting there.
    fn get(&self, pos: usize, a: usize, b: usize) -> f32 {
        self.values[self.offsets[pos] + a * self.outs[pos] + b]
    }

    /// Flat row-major `[inc × out]` transitions at position `pos`.
    fn slice(&self, pos: usize) -> &[f32] {
        &self.values[self.offsets[pos]..self.offsets[pos + 1]]
    }
}

/// `keys` (each edge's position, or None outside the span) grouped by position 0..=n: the offsets and the edges.
fn group(keys: impl Iterator<Item = Option<usize>> + Clone, n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut at = vec![0u32; n + 2];
    for k in keys.clone().flatten() {
        at[k + 1] += 1;
    }
    for i in 0..=n {
        at[i + 1] += at[i];
    }
    let mut fill = at.clone();
    let mut order = vec![0u32; at[n + 1] as usize];
    for (e, k) in keys.enumerate() {
        if let Some(k) = k {
            order[fill[k] as usize] = e as u32;
            fill[k] += 1;
        }
    }
    (at, order)
}

/// A forward pass over a span with its transition table: one conversion's searches share it (`search`, then `paths`
/// and `best_through_in`), so the transitions are computed once.
pub struct Search {
    pass: Forward,
    table: Transitions,
}

/// Apple IME-style structured candidates over a span `[start, end)`.
pub struct SpanCandidates {
    /// Full-span candidates (`start -> end`), best first by CRF score.
    pub full: Vec<(String, f32, Vec<u32>)>,
    /// Prefix edges (`start -> mid`, `mid < end`) paired with their best remainder path (`mid -> end`),
    /// ranked best first by full-span CRF score (`prefix + best remainder`).
    pub prefixes: Vec<(String, f32, u32, Vec<u32>)>,
}

/// The forward pass over `span` keeping `beam` partial paths per edge, with its transitions.
pub fn search(lattice: &Potentials, span: &Span, beam: usize) -> Search {
    forward(lattice, span, beam)
}

impl Search {
    /// The top `beam` paths over the span, best first, with their scores (the span's part of a whole path's score);
    /// `beam` at most the pass's.
    pub fn paths(&self, lattice: &Potentials, span: &Span, beam: usize) -> Vec<(f32, Vec<u32>)> {
        let pass = &self.pass;
        let scale = lattice.scale();
        let mut finals: Vec<(f32, usize, usize)> = Vec::new();
        for &e in pass.by_end(span.range.end) {
            let e = e as usize;
            if pass.scores(e).is_empty() {
                continue;
            }
            let bonus = dot(&lattice.lp[lattice.row(e)], span.last) * scale;
            finals.extend(pass.scores(e).iter().enumerate().map(|(r, &v)| (v + bonus, e, r)));
        }
        finals.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable
        finals.into_iter().take(beam).map(|(score, e, r)| (score, pass.path(e, r))).collect()
    }

    /// Apple IME-style structured candidates over `span` (`[begin, n)`):
    /// - `full`: all full-span single edges (`start == begin && end == n`), plus only high-scoring multi-edge
    ///   full-span paths (preventing combinatorial noise such as 2+2 non-words), sorted best first by CRF score.
    /// - `prefixes`: all reachable prefix edges starting at `begin` and ending at `mid < n`, paired with the best
    ///   remainder path `[mid, n)`, ranked by their full-span CRF score (`prefix + best remainder`) so natural split
    ///   points (e.g. `なる` inside `なるほど`, `ご` inside `ごふじん`) surface first.
    pub fn span_candidates_structured(
        &self,
        lattice: &Potentials,
        surfaces: &[String],
        pass_only: &[bool],
        span: &Span,
    ) -> SpanCandidates {
        let pass = &self.pass;
        let (begin, n) = (span.range.start, span.range.end);
        let scale = lattice.scale();
        let (after, next) = backward_best(pass, &self.table, lattice, span);

        // 1. Collect all full-span single edges (`begin -> n`).
        let mut full_by_text: FxHashMap<String, (f32, Vec<u32>, usize)> = FxHashMap::default();
        let mut order = 0usize;
        let mut single_span_count = 0usize;
        for &e_u32 in pass.by_start(begin) {
            let e = e_u32 as usize;
            if lattice.ends[e] as usize != n {
                continue;
            }
            let (Some(&prefix), Some(rest)) = (pass.scores(e).first(), after[e]) else { continue };
            let score = prefix + rest;
            single_span_count += 1;
            let text = surfaces[e].clone();
            if let Some(entry) = full_by_text.get_mut(&text) {
                if score > entry.0 {
                    entry.0 = score;
                    entry.1 = vec![e_u32];
                }
            } else {
                full_by_text.insert(text, (score, vec![e_u32], order));
                order += 1;
            }
        }

        // 2. Collect top K-best multi-edge full-span paths, tightly gated when single-span words exist.
        let mut finals: Vec<(f32, usize, usize)> = Vec::new();
        for &e in pass.by_end(n) {
            let e = e as usize;
            if pass.scores(e).is_empty() {
                continue;
            }
            let bonus = dot(&lattice.lp[lattice.row(e)], span.last) * scale;
            finals.extend(pass.scores(e).iter().enumerate().map(|(r, &v)| (v + bonus, e, r)));
        }
        finals.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable

        let best_full_score = finals
            .first()
            .map(|x| x.0)
            .into_iter()
            .chain(full_by_text.values().map(|v| v.0))
            .fold(f32::NEG_INFINITY, f32::max);
        let (multi_limit, multi_margin) = if single_span_count > 0 {
            (3usize, 2.5f32)
        } else {
            (10usize, 5.5f32)
        };
        let mut multi_added = 0usize;
        for (score, e, r) in finals {
            let path = pass.path(e, r);
            if path.len() <= 1 {
                continue;
            }
            if multi_added >= multi_limit {
                break;
            }
            if multi_added > 0 && best_full_score.is_finite() && score < best_full_score - multi_margin {
                break;
            }
            if single_span_count > 0 && best_full_score.is_finite() && score < best_full_score - multi_margin {
                break;
            }
            let text: String = path.iter().map(|&x| surfaces[x as usize].as_str()).collect();
            if let Some(entry) = full_by_text.get_mut(&text) {
                if score > entry.0 {
                    entry.0 = score;
                    entry.1 = path;
                }
            } else {
                full_by_text.insert(text, (score, path, order));
                order += 1;
                multi_added += 1;
            }
        }

        // 3. Collect all reachable prefix edges (`begin -> mid`, `mid < n`), paired with their best remainder path.
        let mut prefix_by_text: FxHashMap<String, (f32, u32, Vec<u32>, usize, usize)> = FxHashMap::default();
        if n > begin + 1 {
            let mut p_order = 0usize;
            for &e_u32 in pass.by_start(begin) {
                let e = e_u32 as usize;
                let mid = lattice.ends[e] as usize;
                if mid <= begin || mid >= n || pass_only.get(e).copied().unwrap_or(false) {
                    continue;
                }
                let (Some(&prefix), Some(rest)) = (pass.scores(e).first(), after[e]) else { continue };
                let score = prefix + rest;
                let text = surfaces[e].clone();
                if full_by_text.contains_key(&text) {
                    continue;
                }
                let mut tail = Vec::new();
                let mut x = e;
                while lattice.ends[x] as usize != n {
                    x = next[x];
                    tail.push(x as u32);
                }
                if let Some(entry) = prefix_by_text.get_mut(&text) {
                    if mid > entry.3 || (mid == entry.3 && score > entry.0) {
                        entry.0 = score;
                        entry.1 = e_u32;
                        entry.2 = tail;
                        entry.3 = mid;
                    }
                } else {
                    prefix_by_text.insert(text, (score, e_u32, tail, mid, p_order));
                    p_order += 1;
                }
            }
        }

        let mut full: Vec<(String, f32, Vec<u32>, usize)> = full_by_text
            .into_iter()
            .map(|(text, (score, path, ord))| (text, score, path, ord))
            .collect();
        full.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.3.cmp(&b.3)));

        let mut prefixes: Vec<(String, f32, u32, Vec<u32>, usize, usize)> = prefix_by_text
            .into_iter()
            .map(|(text, (score, edge, tail, mid, ord))| (text, score, edge, tail, mid, ord))
            .collect();
        // Order partial prefix candidates longest reading span first (L-1 -> L-2 -> ... -> 1), and within the same
        // reading length best first by full-span CRF fit (`prefix + best remainder`).
        prefixes.sort_by(|a, b| {
            b.4.cmp(&a.4)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.5.cmp(&b.5))
        });

        SpanCandidates {
            full: full.into_iter().map(|(text, score, path, _)| (text, score, path)).collect(),
            prefixes: prefixes
                .into_iter()
                .map(|(text, score, edge, tail, _, _)| (text, score, edge, tail))
                .collect(),
        }
    }

    /// Exact CRF edge marginals for temperature `temp` reusing this search's precomputed transition table
    /// (`self.table` — zero redundant `dot(lp, rp)` computations!).
    pub fn marginals_with_temp(&self, lattice: &Potentials, span: &Span, temp: f32) -> Vec<f32> {
        let mut w_buf = vec![0.0; self.table.values.len()];
        self.marginals_with_temp_buf(lattice, span, temp, &mut w_buf, &self.transition_maxima())
    }

    fn transition_maxima(&self) -> Vec<f32> {
        self.table.offsets.windows(2).map(|w| {
            if w[0] == w[1] { f32::NEG_INFINITY } else { transition_max(&self.table.values[w[0]..w[1]]) }
        }).collect()
    }

    fn marginals_with_temp_buf(&self, lattice: &Potentials, span: &Span, temp: f32,
                               w_buf: &mut [f32], maxima: &[f32]) -> Vec<f32> {
        let pass = &self.pass;
        let (begin, n) = (span.range.start, span.range.end);
        let edges = lattice.phi.len();
        let inv_t = if temp > 0.0 && temp.is_finite() { 1.0 / temp as f64 } else { 1.0 };
        let inv_t_f32 = inv_t as f32;
        let scale = lattice.scale() as f64 * inv_t;

        // Flat contiguous exp(T / temp - shift) buffer across all inner positions (1 allocation + Accelerate vvexpf).
        let mut shift = vec![0f64; n + 1];
        for i in (begin + 1)..n {
            let off0 = self.table.offsets[i];
            let off1 = self.table.offsets[i + 1];
            if off0 == off1 {
                continue;
            }
            let t = &self.table.values[off0..off1];
            let max = maxima[i] * inv_t_f32;
            shift[i] = max as f64;
            let dst = &mut w_buf[off0..off1];
            for (d, &v) in dst.iter_mut().zip(t) {
                *d = v * inv_t_f32 - max;
            }
            exp_neg_inplace(dst);
        }

        let finite_max = |values: &mut dyn Iterator<Item = f64>| {
            values.filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max)
        };
        let mut alpha = vec![f64::NEG_INFINITY; edges];
        for &e in pass.by_start(begin) {
            let e = e as usize;
            alpha[e] = lattice.phi[e] as f64 * inv_t + dot(&lattice.rp[lattice.row(e)], span.first) as f64 * scale;
        }
        let mut v = Vec::new();
        let mut acc = Vec::new();
        for i in (begin + 1)..n {
            let (off0, off1) = (self.table.offsets[i], self.table.offsets[i + 1]);
            if off0 == off1 {
                continue;
            }
            let (inc, out) = (pass.by_end(i), pass.by_start(i));
            let m = finite_max(&mut inc.iter().map(|&p| alpha[p as usize]));
            if m == f64::NEG_INFINITY {
                continue;
            }
            v.clear();
            v.extend(inc.iter().map(|&p| (alpha[p as usize] - m).exp() as f32));
            let w = &w_buf[off0..off1];
            let n_out = out.len();
            acc.clear();
            acc.resize(n_out, 0f32);
            // Row-major saxpy accumulation: contiguous sequential access over w!
            for (a, &x) in v.iter().enumerate() {
                if x == 0.0 {
                    continue;
                }
                let row = &w[a * n_out..(a + 1) * n_out];
                for (dst, &wij) in acc.iter_mut().zip(row) {
                    *dst += x * wij;
                }
            }
            for (b, &o) in out.iter().enumerate() {
                let sum = acc[b] as f64;
                if sum > 0.0 {
                    alpha[o as usize] = lattice.phi[o as usize] as f64 * inv_t + m + shift[i] + sum.ln();
                }
            }
        }

        let mut beta = vec![f64::NEG_INFINITY; edges];
        for &e in pass.by_end(n) {
            let e = e as usize;
            beta[e] = dot(&lattice.lp[lattice.row(e)], span.last) as f64 * scale;
        }
        for i in ((begin + 1)..n).rev() {
            let (off0, off1) = (self.table.offsets[i], self.table.offsets[i + 1]);
            if off0 == off1 {
                continue;
            }
            let (inc, out) = (pass.by_end(i), pass.by_start(i));
            let m = finite_max(&mut out.iter().map(|&o| lattice.phi[o as usize] as f64 * inv_t + beta[o as usize]));
            if m == f64::NEG_INFINITY {
                continue;
            }
            v.clear();
            v.extend(out.iter().map(|&o| (lattice.phi[o as usize] as f64 * inv_t + beta[o as usize] - m).exp() as f32));
            let w = &w_buf[off0..off1];
            let n_out = out.len();
            for (a, &p) in inc.iter().enumerate() {
                let row = &w[a * n_out..(a + 1) * n_out];
                let sum = dot(row, &v) as f64;
                if sum > 0.0 {
                    beta[p as usize] = m + shift[i] + sum.ln();
                }
            }
        }

        let ends_n: Vec<f64> = pass.by_end(n).iter().map(|&e| alpha[e as usize] + beta[e as usize]).collect();
        let m = finite_max(&mut ends_n.iter().copied());
        if m == f64::NEG_INFINITY {
            return vec![0.0; edges];
        }
        let log_z = m + ends_n.iter().filter(|x| x.is_finite()).map(|x| (x - m).exp()).sum::<f64>().ln();
        (0..edges).map(|e| (alpha[e] + beta[e] - log_z).exp() as f32).collect()
    }

    /// Dual-temperature exact CRF marginals (`T_prune`, `T_attn`) sharing this search's precomputed transitions.
    pub fn dual_marginals(&self, lattice: &Potentials, span: &Span, temp_a: f32, temp_b: f32) -> (Vec<f32>, Vec<f32>) {
        let mut w_buf = vec![0.0; self.table.values.len()];
        let maxima = self.transition_maxima();
        let ma = self.marginals_with_temp_buf(lattice, span, temp_a, &mut w_buf, &maxima);
        let mb = if (temp_a - temp_b).abs() < 1e-4 {
            ma.clone()
        } else {
            self.marginals_with_temp_buf(lattice, span, temp_b, &mut w_buf, &maxima)
        };
        (ma, mb)
    }

    /// Exact Viterbi max-marginal regret for every edge:
    /// `regret[e] = best_total_score - max_{0 -> n path containing e} score(path)` (>= 0.0; inf if unreachable).
    /// Reuses this search's precomputed forward Viterbi scores and transition table (O(E + T), zero exp/ln).
    pub fn max_marginal_regret(&self, lattice: &Potentials, span: &Span) -> Vec<f32> {
        let (begin, n) = (span.range.start, span.range.end);
        let edges = lattice.phi.len();
        let scale = lattice.scale();
        let pass = &self.pass;
        let mut beta = vec![f32::NEG_INFINITY; edges];
        for &e in pass.by_end(n) {
            let e = e as usize;
            if pass.count[e] > 0 {
                beta[e] = dot(&lattice.lp[lattice.row(e)], span.last) * scale;
            }
        }
        let mut out_vals = Vec::<f32>::new();
        for i in ((begin + 1)..n).rev() {
            let (off0, off1) = (self.table.offsets[i], self.table.offsets[i + 1]);
            if off0 == off1 {
                continue;
            }
            let (inc, out) = (pass.by_end(i), pass.by_start(i));
            let n_out = out.len();
            let t = &self.table.values[off0..off1];
            out_vals.clear();
            out_vals.extend(out.iter().map(|&o| {
                let b = beta[o as usize];
                if b.is_finite() { lattice.phi[o as usize] + b } else { f32::NEG_INFINITY }
            }));
            for (a, &p) in inc.iter().enumerate() {
                let pu = p as usize;
                if pass.count[pu] == 0 {
                    continue;
                }
                let row = &t[a * n_out..(a + 1) * n_out];
                let mut best = f32::NEG_INFINITY;
                for (b, &ov) in out_vals.iter().enumerate() {
                    let cand = row[b] + ov;
                    if cand > best {
                        best = cand;
                    }
                }
                beta[pu] = best;
            }
        }
        let mut best_total = f32::NEG_INFINITY;
        for &e in pass.by_end(n) {
            let e = e as usize;
            if pass.count[e] > 0 && beta[e].is_finite() {
                let sc = pass.scores[e * pass.beam] + beta[e];
                if sc > best_total {
                    best_total = sc;
                }
            }
        }
        if !best_total.is_finite() {
            return vec![f32::INFINITY; edges];
        }
        (0..edges)
            .map(|e| {
                if pass.count[e] > 0 && beta[e].is_finite() {
                    (best_total - (pass.scores[e * pass.beam] + beta[e])).max(0.0)
                } else {
                    f32::INFINITY
                }
            })
            .collect()
    }
}

fn forward(lattice: &Potentials, span: &Span, beam: usize) -> Search {
    let beam = beam.min(Entry::MAX_BEAM);
    let (begin, n) = (span.range.start, span.range.end);
    let edges = lattice.phi.len();
    let scale = lattice.scale();
    let inside = |e: usize| {
        let (start, end) = (lattice.starts[e] as usize, lattice.ends[e] as usize);
        start >= begin && end <= n && (span.allowed)(e)
    };
    let (start_at, by_start) = group((0..edges).map(|e| inside(e).then(|| lattice.starts[e] as usize)), n);
    let (end_at, by_end) = group((0..edges).map(|e| inside(e).then(|| lattice.ends[e] as usize)), n);
    let mut pass = Forward {
        beam, count: vec![0; edges], scores: vec![0.0; edges * beam], back: vec![(-1, -1); edges * beam], start_at,
        by_start, end_at, by_end,
    };
    let table = Transitions::new(lattice, &pass, begin, n);
    if beam == 1 {
        // Pure 1-best Viterbi fast path: zero BinaryHeap, contiguous row-major scan over `table.slice(pos)`.
        let mut best_s = Vec::<f32>::new();
        let mut best_p = Vec::<i32>::new();
        for pos in begin..n {
            let (from, to) = (pass.start_at[pos] as usize, pass.start_at[pos + 1] as usize);
            if from == to {
                continue;
            }
            if pos == begin {
                for k in from..to {
                    let e = pass.by_start[k] as usize;
                    pass.scores[e] = lattice.phi[e] + dot(&lattice.rp[lattice.row(e)], span.first) * scale;
                    pass.count[e] = 1;
                }
                continue;
            }
            let n_out = to - from;
            let inc = pass.by_end(pos);
            let outs = &pass.by_start[from..to];
            let t_slice = table.slice(pos);
            best_s.clear();
            best_s.resize(n_out, f32::NEG_INFINITY);
            best_p.clear();
            best_p.resize(n_out, -1);
            if let Some(words) = span.words {
                for (a, &p_u32) in inc.iter().enumerate() {
                    let p = p_u32 as usize;
                    if pass.count[p] == 0 {
                        continue;
                    }
                    let ps = pass.scores[p];
                    let p_word = words[p];
                    let row = &t_slice[a * n_out..(a + 1) * n_out];
                    for b in 0..n_out {
                        let e = outs[b] as usize;
                        if p_word && words[e] {
                            continue;
                        }
                        let cand = ps + row[b];
                        if cand > best_s[b] {
                            best_s[b] = cand;
                            best_p[b] = p as i32;
                        }
                    }
                }
            } else {
                for (a, &p_u32) in inc.iter().enumerate() {
                    let p = p_u32 as usize;
                    if pass.count[p] == 0 {
                        continue;
                    }
                    let ps = pass.scores[p];
                    let row = &t_slice[a * n_out..(a + 1) * n_out];
                    for b in 0..n_out {
                        let cand = ps + row[b];
                        if cand > best_s[b] {
                            best_s[b] = cand;
                            best_p[b] = p as i32;
                        }
                    }
                }
            }
            for b in 0..n_out {
                if best_p[b] >= 0 {
                    let e = outs[b] as usize;
                    pass.scores[e] = best_s[b] + lattice.phi[e];
                    pass.back[e] = (best_p[b], 0);
                    pass.count[e] = 1;
                }
            }
        }
        return Search { pass, table };
    }
    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    let mut prev: Vec<(usize, usize)> = Vec::new();
    let mut trans: Vec<Option<f32>> = Vec::new();
    for pos in begin..n {
        let (from, to) = (pass.start_at[pos] as usize, pass.start_at[pos + 1] as usize);
        if from == to {
            continue;
        }
        if pos == begin {
            for k in from..to {
                let e = pass.by_start[k] as usize;
                pass.scores[e * beam] = lattice.phi[e] + dot(&lattice.rp[lattice.row(e)], span.first) * scale;
                pass.count[e] = 1;
            }
            continue;
        }
        prev.clear();
        prev.extend(pass.by_end(pos).iter().enumerate().map(|(a, &p)| (p as usize, a)).filter(|&(p, _)| pass.count[p] > 0));
        if prev.is_empty() {
            continue;
        }
        // For each outgoing edge, the best `beam` of scores[p][r] + trans[p, e] over every previous edge p and
        // rank r. Each scores[p] is sorted best first, so this is a merge of sorted lists: a heap over the
        // previous edges, popped `beam` times (instead of scoring all prev x beam candidates).
        for k in from..to {
            let e = pass.by_start[k] as usize;
            trans.clear();
            trans.extend(prev.iter().map(|&(p, a)| {
                let forbidden = span.words.is_some_and(|words| words[p] && words[e]);
                (!forbidden).then(|| table.get(pos, a, k - from))
            }));
            // built at once (the order of the pops is the entries' total order, however the heap is built)
            let mut entries = std::mem::take(&mut heap).into_vec();
            entries.clear();
            entries.extend(prev.iter().zip(&trans).enumerate()
                .filter_map(|(i, (&(p, _), t))| t.map(|t| Entry::new(pass.scores[p * beam] + t, i as u32, 0))));
            heap = BinaryHeap::from(entries);
            let mut c = 0;
            while c < beam {
                let Some(entry) = heap.pop() else { break };
                let (s, i, r) = (entry.score(), entry.index(), entry.rank());
                let p = prev[i as usize].0;
                pass.scores[e * beam + c] = s + lattice.phi[e];
                pass.back[e * beam + c] = (p as i32, r as i32);
                c += 1;
                if (r + 1) < pass.count[p] {
                    heap.push(Entry::new(pass.scores[p * beam + r as usize + 1] + trans[i as usize].unwrap(), i, r + 1));
                }
            }
            pass.count[e] = c as u32;
        }
    }
    Search { pass, table }
}

/// The top `beam` paths over `span`, best first, with their scores (the span's part of a whole path's score).
#[allow(clippy::too_many_arguments)]
pub fn kbest_span(phi: &[f32], lp: &[f32], rp: &[f32], rank: usize, starts: &[u16], ends: &[u16], span: &Span,
                  beam: usize) -> Vec<(f32, Vec<u32>)> {
    let lattice = Potentials { phi, lp, rp, rank, starts, ends };
    forward(&lattice, span, beam).paths(&lattice, span, beam)
}

/// For each of `through`, the best path over `span` that uses it (the best partial path to it, then the best way on to
/// the end). Returns up to `count` (score, path) with distinct texts, best first, at most `per_span` (if > 0) through
/// edges with the same start and end. `best_through` in mitsume's src/eval_english.py.
#[allow(clippy::too_many_arguments)]
pub fn best_through(lattice: &Potentials, surfaces: &[String], span: &Span, through: &[usize], count: usize,
                    per_span: usize) -> Vec<(f32, Vec<u32>)> {
    if through.is_empty() || count == 0 {
        return Vec::new();
    }
    best_through_in(&forward(lattice, span, 1), lattice, surfaces, span, through, count, per_span)
}

/// Backward 1-best Viterbi from each edge inside `span` to `span.range.end`:
/// `after[e]` is the best score from the end of `e` to the end of the span (excluding `e` itself), and `next[e]`
/// is the succeeding edge on that path.
fn backward_best(pass: &Forward, table: &Transitions, lattice: &Potentials, span: &Span) -> (Vec<Option<f32>>, Vec<usize>) {
    let n = span.range.end;
    let scale = lattice.scale();
    let edges = lattice.phi.len();
    let mut after: Vec<Option<f32>> = vec![None; edges];
    let mut next: Vec<usize> = vec![usize::MAX; edges];
    for &e in pass.by_end(n) {
        after[e as usize] = Some(dot(&lattice.lp[lattice.row(e as usize)], span.last) * scale);
    }
    for pos in (span.range.start + 1..n).rev() {
        let outgoing = pass.by_start(pos);
        for (a, &e) in pass.by_end(pos).iter().enumerate() {
            let e = e as usize;
            let mut best: Option<(f32, usize)> = None;
            for (b, &o) in outgoing.iter().enumerate() {
                let o = o as usize;
                if span.words.is_some_and(|words| words[e] && words[o]) {
                    continue;
                }
                let Some(rest) = after[o] else { continue };
                let total = table.get(pos, a, b) + (lattice.phi[o] + rest);
                if best.is_none_or(|(b, _)| total > b) {
                    best = Some((total, o)); // the first of equal maxima
                }
            }
            if let Some((total, o)) = best {
                after[e] = Some(total);
                next[e] = o;
            }
        }
    }
    (after, next)
}

/// `best_through` over a forward pass already made (`search`; its best partial path to each edge is the same whatever
/// its beam), with the pass's transitions for the way on to the end.
#[allow(clippy::too_many_arguments)]
pub fn best_through_in(search: &Search, lattice: &Potentials, surfaces: &[String], span: &Span, through: &[usize],
                       count: usize, per_span: usize) -> Vec<(f32, Vec<u32>)> {
    if through.is_empty() || count == 0 {
        return Vec::new();
    }
    let (pass, table) = (&search.pass, &search.table);
    let n = span.range.end;
    let (after, next) = backward_best(pass, table, lattice, span);
    let mut found: Vec<(f32, usize, Vec<u32>)> = Vec::new();
    for &e in through {
        let (Some(&prefix), Some(rest)) = (pass.scores(e).first(), after[e]) else { continue };
        let mut path = pass.path(e, 0);
        let mut x = e;
        while lattice.ends[x] as usize != n {
            x = next[x];
            path.push(x as u32);
        }
        found.push((prefix + rest, e, path));
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable
    let (mut out, mut seen, mut spans) = (Vec::new(), FxHashSet::default(), FxHashMap::default());
    for (score, e, path) in found {
        let text: String = path.iter().map(|&x| surfaces[x as usize].as_str()).collect();
        let key = (lattice.starts[e], lattice.ends[e]);
        let used = spans.get(&key).copied().unwrap_or(0);
        if seen.contains(&text) || (per_span > 0 && used >= per_span) {
            continue;
        }
        seen.insert(text);
        spans.insert(key, used + 1);
        out.push((score, path));
        if out.len() == count {
            break;
        }
    }
    out
}

/// V(p, q) for each (p, q) in `spans`: the best score of a path from position p to q (its edges' scores and the
/// transitions between them; nothing at either end), 0 if there is none, and V(p, p) = 0. A new edge scored V plus a
/// constant is as good as the best reading of the span it replaces. `span_values` in mitsume's src/eval_english.py.
pub fn span_values(lattice: &Potentials, spans: &std::collections::BTreeSet<(usize, usize)>) -> FxHashMap<(usize, usize), f32> {
    let edges = lattice.phi.len();
    let n = lattice.ends.iter().map(|&e| e as usize).max().unwrap_or(0);
    let mut by_start = vec![Vec::new(); n + 1];
    let mut by_end = vec![Vec::new(); n + 1];
    for e in 0..edges {
        by_start[lattice.starts[e] as usize].push(e);
        by_end[lattice.ends[e] as usize].push(e);
    }
    let anything = Span { range: 0..n, first: &[], last: &[], allowed: &|_| true, words: None };
    let mut values = FxHashMap::default();
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for &(p, q) in spans {
        match groups.last_mut() {
            Some((start, ends)) if *start == p => ends.push(q),
            _ => groups.push((p, vec![q])),
        }
    }
    let mut best = vec![f32::NEG_INFINITY; edges];
    for (p, ends) in groups {
        best.fill(f32::NEG_INFINITY);
        for &e in by_start.get(p).into_iter().flatten() {
            best[e] = lattice.phi[e];
        }
        let last = ends.iter().copied().max().unwrap_or(p).min(n);
        for i in p + 1..last {
            for &o in &by_start[i] {
                let reached = by_end[i].iter()
                    .filter(|&&e| best[e] > f32::NEG_INFINITY)
                    .map(|&e| best[e] + lattice.transition(&anything, e, o).unwrap_or(f32::NEG_INFINITY))
                    .fold(f32::NEG_INFINITY, f32::max);
                if reached > f32::NEG_INFINITY {
                    best[o] = best[o].max(reached + lattice.phi[o]);
                }
            }
        }
        for q in ends {
            let v = if q == p || q > n { 0.0 } else { by_end[q].iter().map(|&e| best[e]).fold(f32::NEG_INFINITY, f32::max) };
            values.insert((p, q), if v > f32::NEG_INFINITY { v } else { 0.0 });
        }
    }
    values
}

/// The top `k` distinct output strings (each with the score of its best path), best first.
pub fn top_outputs(paths: &[(f32, Vec<u32>)], surfaces: &[String], k: usize) -> Vec<(String, f32)> {
    top_outputs_with_paths(paths, surfaces, k).into_iter().map(|(text, score, _)| (text, score)).collect()
}

/// The same, with each output's best path.
pub fn top_outputs_with_paths(paths: &[(f32, Vec<u32>)], surfaces: &[String], k: usize) -> Vec<(String, f32, Vec<u32>)> {
    let mut out: Vec<(String, f32, Vec<u32>)> = Vec::new();
    for (score, path) in paths {
        let text: String = path.iter().map(|&e| surfaces[e as usize].as_str()).collect();
        if !out.iter().any(|(t, _, _)| *t == text) {
            out.push((text, *score, path.clone()));
            if out.len() == k {
                break;
            }
        }
    }
    out
}

/// The score of `path` over its span, as `kbest_span` counts it.
pub fn path_score(phi: &[f32], lp: &[f32], rp: &[f32], rank: usize, first: &[f32], last: &[f32], path: &[u32]) -> f32 {
    let (Some(&head), Some(&tail)) = (path.first(), path.last()) else { return 0.0 };
    let scale = 1.0 / (rank as f32).sqrt();
    let row = |e: u32| e as usize * rank..(e as usize + 1) * rank;
    let mut score = dot(&rp[row(head)], first) * scale + dot(&lp[row(tail)], last) * scale;
    for (i, &e) in path.iter().enumerate() {
        score += phi[e as usize];
        if i > 0 {
            score += dot(&lp[row(path[i - 1])], &rp[row(e)]) * scale;
        }
    }
    score
}
