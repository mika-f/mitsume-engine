//! Pruner preprocessing and EdgeStack topology — Single Source of Truth shared by all backends (MLX, ggml, etc.).
//!
//! Pure CPU index/hash/relation computations live here so neural-network backends only execute tensor ops and never
//! drift on hashing, span bounds, Top-K selection, or relation priority rules.

use crate::features::MAX_SURFACE_CHARS;

/// Counts leading non-zero (`!= PAD`) character tokens for each unique surface row `[U][12]`.
pub fn surface_lengths(unique_surfaces: &[[u32; MAX_SURFACE_CHARS]]) -> Vec<i32> {
    unique_surfaces
        .iter()
        .map(|row| row.iter().take_while(|&&id| id != 0).count() as i32)
        .collect()
}

/// Computes the two hashed word-embedding bucket indices `[U * 2]` (row-major `[b0, b1]`) for each unique surface:
/// `(Σ_{j=0..12} id_j * mult_j) mod buckets` in 64-bit signed arithmetic (matching PyTorch `LatticeCRF._surface_table`).
pub fn surface_word_buckets(
    unique_surfaces: &[[u32; MAX_SURFACE_CHARS]],
    word_hash: &[[i64; MAX_SURFACE_CHARS]; 2],
    buckets: i32,
) -> Vec<i32> {
    if buckets <= 0 || unique_surfaces.is_empty() {
        return Vec::new();
    }
    let b = buckets as i64;
    let mut out = Vec::with_capacity(unique_surfaces.len() * 2);
    for row in unique_surfaces {
        let mut h0: i64 = 0;
        let mut h1: i64 = 0;
        for j in 0..MAX_SURFACE_CHARS {
            let id = row[j] as i64;
            h0 = h0.wrapping_add(id.wrapping_mul(word_hash[0][j]));
            h1 = h1.wrapping_add(id.wrapping_mul(word_hash[1][j]));
        }
        out.push((h0 % b) as i32);
        out.push((h1 % b) as i32);
    }
    out
}

/// Extracts per-edge marginals `[E]` from the intermediate CRF's `coverage [N, E]` matrix using each edge's start pos.
pub fn marginals_from_coverage(coverage: &[f32], edge_starts: &[i32]) -> Vec<f32> {
    let e_count = edge_starts.len();
    let mut out = vec![0.0f32; e_count];
    for (e, &s) in edge_starts.iter().enumerate() {
        if s >= 0 {
            let idx = (s as usize) * e_count + e;
            if idx < coverage.len() {
                out[e] = coverage[idx];
            }
        }
    }
    out
}

/// Edge-stack relation codes between query edge `i = [si, ti)` and key edge `j = [sj, tj)`.
pub const REL_SELF: u8 = 0;
pub const REL_PREV_ADJ: u8 = 1; // tj == si
pub const REL_NEXT_ADJ: u8 = 2; // sj == ti
pub const REL_BEFORE: u8 = 3; // tj < si
pub const REL_AFTER: u8 = 4; // sj > ti
pub const REL_OVERLAP: u8 = 5; // overlapping (masked to -inf)

/// Precomputed EdgeStack selection, `[K, K]` relation matrix, and `log(max(m, 1e-6))` values.
#[derive(Debug, Clone)]
pub struct EdgeStackPlan {
    pub k: usize,
    /// Selected top-K edge indices into `[0..E]`.
    pub indices: Vec<i32>,
    /// Row-major `[K, K]` relation code (`REL_*`) for `(query i, key j)`.
    pub rel: Vec<u8>,
    /// `ln(max(marginal[indices[j]], 1e-6))` for each selected edge `j in 0..K`.
    pub log_m: Vec<f32>,
}

impl EdgeStackPlan {
    /// Selects Top-K edges by intermediate CRF marginal and builds the `[K, K]` structural relation matrix
    /// for the Pruner's EdgeStack attention layers.
    pub fn build(
        edge_starts: &[i32],
        edge_ends: &[i32],
        marginals: &[f32],
        n_reading: usize,
        per_char: f64,
        min_keep: usize,
    ) -> Self {
        let e_count = edge_starts.len().min(edge_ends.len()).min(marginals.len());
        if e_count == 0 {
            return Self {
                k: 0,
                indices: Vec::new(),
                rel: Vec::new(),
                log_m: Vec::new(),
            };
        }
        let want = ((n_reading as f64) * per_char).ceil().max(0.0) as usize;
        let want = want.max(min_keep.max(8));
        let k = want.min(e_count).max(1);

        let mut indices: Vec<i32> = (0..e_count as i32).collect();
        if k < e_count {
            indices.select_nth_unstable_by(k - 1, |&a, &b| {
                marginals[b as usize]
                    .total_cmp(&marginals[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            indices.truncate(k);
        }

        let log_m: Vec<f32> = indices
            .iter()
            .map(|&ei| marginals[ei as usize].max(1e-6).ln())
            .collect();

        // Gather selected coordinates once instead of twice per cell. Keeping
        // the diagonal out of the inner loop lets the compiler vectorize it.
        let spans: Vec<_> = indices.iter().map(|&e| (edge_starts[e as usize], edge_ends[e as usize])).collect();
        let mut rel = vec![REL_OVERLAP; k * k];
        for (i, &(si, ti)) in spans.iter().enumerate() {
            let row = &mut rel[i * k..(i + 1) * k];
            for (cell, &(sj, tj)) in row.iter_mut().zip(&spans) {
                *cell = if sj == ti {
                    REL_NEXT_ADJ
                } else if sj > ti {
                    REL_AFTER
                } else if tj == si {
                    REL_PREV_ADJ
                } else if tj < si {
                    REL_BEFORE
                } else {
                    REL_OVERLAP
                };
            }
            row[i] = REL_SELF;
        }

        Self { k, indices, rel, log_m }
    }

    /// Materializes `[heads, K, K]` F32 attention bias mask for one EdgeStack layer (`rel_emb` is `[heads, 6]`,
    /// `marg_scale` is `[heads]`). Compatible with ggml `[K_key, K_query, H]` and PyTorch `[H, K_q, K_k]`.
    pub fn build_layer_bias(&self, rel_emb: &[f32], marg_scale: &[f32], heads: usize) -> Vec<f32> {
        let k = self.k;
        let mut out = vec![0.0f32; heads * k * k];
        for h in 0..heads {
            let re = &rel_emb[h * 6..h * 6 + 6];
            let ms = marg_scale[h];
            let bh = &mut out[h * k * k..(h + 1) * k * k];
            for i in 0..k {
                let rrow = &self.rel[i * k..(i + 1) * k];
                let brow = &mut bh[i * k..(i + 1) * k];
                for j in 0..k {
                    let r = rrow[j];
                    brow[j] = if r == REL_OVERLAP {
                        f32::NEG_INFINITY
                    } else {
                        re[r as usize] + ms * self.log_m[j]
                    };
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_lengths_and_buckets_match_formula() {
        let surfs = [
            [10, 20, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0; MAX_SURFACE_CHARS],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        ];
        assert_eq!(surface_lengths(&surfs), vec![3, 0, 12]);
        let mut wh = [[1i64; MAX_SURFACE_CHARS]; 2];
        wh[1] = [2i64; MAX_SURFACE_CHARS];
        let b = surface_word_buckets(&surfs, &wh, 100);
        assert_eq!(b, vec![60, 20, 0, 0, 78, 56]);
    }

    #[test]
    fn edge_stack_relations_match_spec() {
        // edges: 0=[0,2), 1=[2,4), 2=[5,6), 3=[1,3) (overlaps 0 & 1)
        let starts = [0, 2, 5, 1];
        let ends = [2, 4, 6, 3];
        let margs = [0.8, 0.7, 0.9, 0.5];
        let plan = EdgeStackPlan::build(&starts, &ends, &margs, 6, 3.0, 8);
        assert_eq!(plan.k, 4);
        assert_eq!(plan.indices, vec![0, 1, 2, 3]);
        // Query 0=[0,2): self=0, 1=[2,4) next_adj=2, 2=[5,6) after=4, 3=[1,3) overlap=5
        assert_eq!(&plan.rel[0..4], &[REL_SELF, REL_NEXT_ADJ, REL_AFTER, REL_OVERLAP]);
        // Query 2=[5,6): 0=[0,2) before=3, 1=[2,4) before=3, self=0, 3=[1,3) before=3
        assert_eq!(&plan.rel[8..12], &[REL_BEFORE, REL_BEFORE, REL_SELF, REL_BEFORE]);
        // Query 1=[2,4): 0=[0,2) prev_adj=1, self=0, 2=[5,6) after=4, 3=[1,3) overlap=5
        assert_eq!(&plan.rel[4..8], &[REL_PREV_ADJ, REL_SELF, REL_AFTER, REL_OVERLAP]);
    }
}
