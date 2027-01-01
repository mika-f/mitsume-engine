//! Decoupled-temperature (`T_prune = 1.25`) connected DAG pruning with span-wise Top-K homophone protection
//! (`prune_dag_homophone_safe` in mitsume's `tools/daglm/adaptive_prune.py`).
//!
//! Pruner's 1-best path can be overconfident on a single homophone (e.g. `m = 0.999` on the wrong homophone,
//! squashing the true homophone to `m = 0.0005`). Softening the pruning marginals with `temp = 1.25` and protecting
//! the top `k_hom` competing same-span homophones for every span on the 1-best path keeps the pruned DAG compact
//! (`<= max_epc` edges per reading character) while pushing DAG and candidate-pool Oracle to 99.5–100%.

use rustc_hash::FxHashMap;

/// Configuration for decoupled-temperature homophone-safe DAG pruning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PruneConfig {
    /// Temperature used to soften exact CRF marginals for pruning (`T_prune`).
    /// Does not alter Pruner's scores or 1-best path.
    pub temp: f32,
    /// Marginal probability threshold for keeping general segmentation / alternative edges.
    pub tau: f32,
    /// Exact Viterbi max-marginal regret threshold (nats): every edge lying on a complete `0 -> n` path within
    /// `max_regret` nats of the 1-best path is kept (length-invariant, automatically `0 -> n` connected).
    pub max_regret: f32,
    /// Number of same-span candidates protected per non-hiragana 1-best span (including the 1-best edge itself).
    pub k_hom: usize,
    /// Minimum softened marginal for a competing same-span homophone to be protected (unless within regret bound).
    pub min_hom_m: f32,
    /// Maximum kept edges per reading character (protected 1-best + homophone edges are never dropped).
    pub max_epc: f32,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            temp: 1.35,
            tau: 0.002,
            max_regret: 7.5,
            k_hom: 6,
            min_hom_m: 1e-5,
            max_epc: 2.25,
        }
    }
}

/// The connected pruned DAG over a conversion's lattice (`0..=n`).
#[derive(Debug, Clone, PartialEq)]
pub struct PrunedDag {
    /// Kept lattice edge indices, in ascending edge order, guaranteed `0 -> n` connected.
    pub edges: Vec<u32>,
    /// Softened CRF marginal (`T_prune = 1.25`) of each edge in `edges`, aligned 1-to-1 with `edges`.
    pub marginals: Vec<f32>,
    /// Sharp CRF marginal (`T_attn = 1.0`) of each edge in `edges`, used for Bi-DAG-LM attention soft-bias & pos_map.
    pub attn_marginals: Vec<f32>,
    /// Non-1-best competing same-span homophone edges protected on the 1-best path (subset of `edges`).
    pub protected_homophones: Vec<u32>,
    /// Pruner's 1-best Viterbi path edge indices.
    pub best_path: Vec<u32>,
}

/// Connected marginal pruning + span-wise Top-K homophone protection (`prune_dag_homophone_safe`).
/// `marginals` are softened with `T_prune = 1.25`; `attn_marginals` are sharp (`T_attn = 1.0`) for Bi-DAG-LM attention.
#[allow(clippy::too_many_arguments)]
pub fn prune_dag_homophone_safe(starts: &[u16], ends: &[u16], marginals: &[f32], attn_marginals: &[f32], phi: &[f32],
                                best_path: &[u32], n: usize, config: PruneConfig) -> PrunedDag {
    prune_dag_homophone_safe_with_protected(starts, ends, marginals, attn_marginals, phi, &[], best_path, &[], &[], n, config)
}

fn is_pure_hiragana(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
}

/// Same as `prune_dag_homophone_safe`, additionally protecting every edge in `extra_protected`
/// (e.g., user-dictionary edges and the edges of the best whole-sentence paths through them) so user words
/// are never pruned out of the DAG or disconnected by the `0 -> n` filter.
/// When `surfaces` is non-empty, high-confidence mid-sentence hiragana particles (`attn_marginals >= 0.995`)
/// skip forced homophone expansion so bogus kanji homophones (e.g. の->野/乃) do not bloat the DAG.
#[allow(clippy::too_many_arguments)]
pub fn prune_dag_homophone_safe_with_protected(starts: &[u16], ends: &[u16], marginals: &[f32], attn_marginals: &[f32],
                                               phi: &[f32], regret: &[f32], best_path: &[u32], extra_protected: &[u32],
                                               surfaces: &[String], n: usize, config: PruneConfig) -> PrunedDag {
    let e_count = starts.len();
    if e_count == 0 || n == 0 {
        return PrunedDag {
            edges: Vec::new(),
            marginals: Vec::new(),
            attn_marginals: Vec::new(),
            protected_homophones: Vec::new(),
            best_path: best_path.to_vec(),
        };
    }

    let has_regret = regret.len() == e_count;
    let mut keep = vec![false; e_count];
    let mut protected = vec![false; e_count];
    let mut best_spans: FxHashMap<(u16, u16), Vec<u32>> =
        FxHashMap::with_capacity_and_hasher(best_path.len(), Default::default());
    let mut alternative_spans: FxHashMap<(u16, u16), Vec<usize>> = FxHashMap::default();

    for &bi in best_path {
        let idx = bi as usize;
        if idx < e_count {
            keep[idx] = true;
            protected[idx] = true;
            best_spans.entry((starts[idx], ends[idx])).or_default();
        }
    }
    for &ei in extra_protected {
        let idx = ei as usize;
        if idx < e_count {
            keep[idx] = true;
            protected[idx] = true;
        }
    }

    // 1. Exact max-marginal regret threshold + softened marginal threshold
    //    (rescues alternative segmentations, compound splits, and rare rendaku paths regardless of sentence length).
    for i in 0..e_count {
        if marginals[i] >= config.tau || (has_regret && regret[i] <= config.max_regret) {
            keep[i] = true;
        }
        // Homophone protection below can only change keep for a best span.
        // Group the disjoint alternative spans here to avoid a second hash pass.
        let key = (starts[i], ends[i]);
        if let Some(list) = best_spans.get_mut(&key) {
            list.push(i as u32);
        } else if has_regret && (keep[i] || regret[i] <= 12.0) {
            alternative_spans.entry(key).or_default().push(i);
        }
    }

    // 2. Protect top competing same-span homophones for every span on the 1-best path,
    //    ranked by exact whole-path regret (falling back to marginal / phi).
    let mut protected_homophones = Vec::new();
    let extra_per_span = config.k_hom.saturating_sub(1);
    if extra_per_span > 0 {
        let homophone_eligible = |best_edge: u32, best_phi: f32, edge: u32| {
            if edge == best_edge {
                return false;
            }
            let iu = edge as usize;
            marginals[iu] >= config.min_hom_m
                || (has_regret && regret[iu] <= 14.0)
                || phi[iu] >= best_phi - 12.0
        };
        let homophone_share = |best_attn: f32, cands: &[u32]| {
            let same_span_attn: f32 = cands
                .iter()
                .map(|&i| attn_marginals[i as usize])
                .sum();
            if same_span_attn > 0.0 {
                best_attn / same_span_attn
            } else {
                1.0
            }
        };

        // Spend the deepest protection on the most homophone-uncertain dense span first. Dense backup
        // edges multiply the DAG-LM input size, while most conversions have at most one genuinely
        // uncertain homophone span.
        let mut dense_order = Vec::new();
        for &bi in best_path {
            let bi_usize = bi as usize;
            if bi_usize >= e_count {
                continue;
            }
            let Some(cands) = best_spans.get(&(starts[bi_usize], ends[bi_usize])) else { continue };
            let span_len = ends[bi_usize].saturating_sub(starts[bi_usize]);
            let best_is_hira = surfaces.get(bi_usize).is_some_and(|s| is_pure_hiragana(s));
            if best_is_hira || span_len > 4 || cands.len() < 8 {
                continue;
            }
            let best_attn = attn_marginals[bi_usize];
            let best_phi = phi[bi_usize];
            let eligible = cands
                .iter()
                .filter(|&&edge| homophone_eligible(bi, best_phi, edge))
                .count();
            let share = homophone_share(best_attn, cands);
            // A deep slot is useful only when it can protect more than the shallow pool's
            // eight backups; otherwise leave the slot available for another dense span.
            if share < 0.95 && eligible > 8 {
                dense_order.push((share, bi));
            }
        }
        dense_order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut ranked = Vec::new();
        for &bi in best_path {
            let bi_usize = bi as usize;
            if bi_usize >= e_count {
                continue;
            }
            let Some(cands) = best_spans.get(&(starts[bi_usize], ends[bi_usize])) else { continue };
            if cands.len() <= 1 {
                continue;
            }
            let best_phi = phi[bi_usize];
            let span_len = ends[bi_usize].saturating_sub(starts[bi_usize]);
            let best_attn = attn_marginals[bi_usize];
            let best_homophone_share = homophone_share(best_attn, cands);
            let best_is_hira = surfaces.get(bi_usize).is_some_and(|s| is_pure_hiragana(s));

            // Skip forced homophone expansion ONLY for confident 1-char hiragana particles (e.g. の/は/を/が/に/て).
            // Multi-char hiragana (e.g. よがけ -> 夜駆け) and ALL kanji/katakana/alnum spans stay protected!
            if best_is_hira && span_len == 1 && best_attn >= 0.985 {
                continue;
            }
            ranked.clear();
            ranked.extend(cands
                .iter()
                .copied()
                .filter(|&i| homophone_eligible(bi, best_phi, i)));
            ranked.sort_unstable_by(|&a, &b| {
                let (au, bu) = (a as usize, b as usize);
                if has_regret {
                    regret[au]
                        .total_cmp(&regret[bu])
                        .then_with(|| marginals[bu].total_cmp(&marginals[au]))
                        .then_with(|| a.cmp(&b))
                } else {
                    marginals[bu]
                        .total_cmp(&marginals[au])
                        .then_with(|| phi[bu].total_cmp(&phi[au]))
                        .then_with(|| a.cmp(&b))
                }
            });
            let span_extra = if best_is_hira && best_attn >= 0.99 {
                2.min(extra_per_span)
            } else if best_attn >= 0.99 {
                // Even when Pruner is 99%+ confident on a kanji/katakana/alnum span (e.g. 雲, 化, 管, 打ち),
                // keep top 4 backups (ranked by exact whole-path regret) so true homophones survive.
                4.min(extra_per_span)
            } else if !best_is_hira && span_len <= 4 && cands.len() >= 8 {
                // Dense short homophone spans are the pruning failure mode exact verification cannot
                // repair cheaply later. Protect genuinely uncertain ones deeply enough that the
                // contextual DAG-LM, rather than the context-free pruner, chooses among the plausible
                // spellings. Use the same-span share rather than the raw edge marginal: a low marginal
                // caused by competing segmentation boundaries is not homophone uncertainty. Spans with a
                // dominant same-span spelling only need a shallow backup pool.
                let most_uncertain_dense = dense_order
                    .first()
                    .is_some_and(|&(_, edge)| edge == bi);
                if best_homophone_share < 0.95 && most_uncertain_dense {
                    extra_per_span.max(20)
                } else {
                    extra_per_span.max(8)
                }
            } else {
                extra_per_span
            };
            for (rk, &ci) in ranked.iter().enumerate() {
                let cu = ci as usize;
                let keep_it = if rk < span_extra {
                    true
                } else if best_attn < 0.55 && rk < 18 {
                    // When Pruner is genuinely uncertain (<55% confidence on this 1-best span),
                    // protect all plausible same-span contenders (within regret & marginal bounds).
                    marginals[cu] >= config.tau && (!has_regret || regret[cu] <= config.max_regret)
                } else {
                    false
                };
                if !keep_it {
                    if rk >= span_extra && best_attn >= 0.55 {
                        break;
                    }
                    continue;
                }
                keep[cu] = true;
                if !protected[cu] {
                    protected[cu] = true;
                    protected_homophones.push(ci);
                }
            }
        }
    }

    // 2b. Alternative-span segmentation & homophone protection (when exact regret is available).
    //     For strong non-best spans (alternative segmentations / compound splits):
    //       - protect span-best edge (`span_rank == 0`, `min_r <= 6.5`) so alternative boundaries survive cap;
    //       - protect top competing homophones (`span_rank = 1..=2`, within-span regret <= 6.5) on multi-char
    //         splits (`slen >= 2 && min_r <= 5.5`) so split compounds get homophone protection too;
    //       - on very strong non-best spans (`min_r <= 5.0`), also protect top unary-`phi` contenders
    //         (`m >= tau && regret <= 9.0`) to guard against Pruner transition bias on rare compounds.
    if has_regret {
        for ((s, e), mut list) in alternative_spans {
            list.sort_unstable_by(|&a, &b| {
                regret[a]
                    .total_cmp(&regret[b])
                    .then_with(|| marginals[b].total_cmp(&marginals[a]))
                    .then_with(|| a.cmp(&b))
            });
            let min_r = regret[list[0]];
            let slen = e.saturating_sub(s);
            if min_r <= 6.5 {
                let top0 = list[0];
                keep[top0] = true;
                protected[top0] = true;
            }
            if slen >= 2 && min_r <= 5.5 {
                for &idx in list.iter().skip(1).take(2) {
                    if regret[idx] - min_r <= 6.5 {
                        keep[idx] = true;
                        protected[idx] = true;
                    }
                }
            }
            if min_r <= 5.0 {
                let mut by_phi: Vec<usize> = list
                    .iter()
                    .copied()
                    .filter(|&idx| marginals[idx] >= config.tau && regret[idx] <= 9.0)
                    .collect();
                by_phi.sort_by(|&a, &b| phi[b].total_cmp(&phi[a]).then_with(|| regret[a].total_cmp(&regret[b])));
                for &idx in by_phi.iter().take(5) {
                    keep[idx] = true;
                    protected[idx] = true;
                }
            }
        }
    }

    // 3. Enforce max_epc cap on non-protected edges, ranking by smallest exact whole-path regret.
    let protected_count = protected.iter().filter(|&&p| p).count();
    let keep_count = keep.iter().filter(|&&k| k).count();
    let min_seg_budget = (n / 2).max(6);
    let cap = (protected_count + min_seg_budget).max((config.max_epc * n as f32).round() as usize);
    if keep_count > cap {
        let mut extras: Vec<usize> = (0..e_count).filter(|&i| keep[i] && !protected[i]).collect();
        let allow_extras = cap - protected_count;
        // Only membership matters here. The original index resolves every tie.
        if has_regret {
            extras.select_nth_unstable_by(allow_extras, |&a, &b| regret[a].total_cmp(&regret[b]).then_with(|| a.cmp(&b)));
        } else {
            extras.select_nth_unstable_by(allow_extras, |&a, &b| marginals[b].total_cmp(&marginals[a]).then_with(|| a.cmp(&b)));
        }
        for &drop_idx in extras.iter().skip(allow_extras) {
            keep[drop_idx] = false;
        }
    }

    // 4. Exact 0 -> n connectedness filter.
    let mut by_s = vec![Vec::<usize>::new(); n + 1];
    let mut by_e = vec![Vec::<usize>::new(); n + 1];
    for i in 0..e_count {
        if keep[i] {
            let (s, t) = (starts[i] as usize, ends[i] as usize);
            if s <= n && t <= n {
                by_s[s].push(t);
                by_e[t].push(s);
            }
        }
    }
    let mut fwd = vec![false; n + 1];
    fwd[0] = true;
    for p in 0..n {
        if fwd[p] {
            for &t in &by_s[p] {
                fwd[t] = true;
            }
        }
    }
    let mut bwd = vec![false; n + 1];
    bwd[n] = true;
    for p in (1..=n).rev() {
        if bwd[p] {
            for &s in &by_e[p] {
                bwd[s] = true;
            }
        }
    }

    let capacity = keep_count.min(cap);
    let mut edges = Vec::with_capacity(capacity);
    let mut dag_marginals = Vec::with_capacity(capacity);
    let mut dag_attn_marginals = Vec::with_capacity(capacity);
    for i in 0..e_count {
        if keep[i] {
            let (s, t) = (starts[i] as usize, ends[i] as usize);
            if s <= n && t <= n && fwd[s] && bwd[t] {
                edges.push(i as u32);
                dag_marginals.push(marginals[i]);
                dag_attn_marginals.push(attn_marginals.get(i).copied().unwrap_or(marginals[i]));
            } else {
                keep[i] = false;
            }
        }
    }
    protected_homophones.retain(|&e| keep[e as usize]);

    PrunedDag {
        edges,
        marginals: dag_marginals,
        attn_marginals: dag_attn_marginals,
        protected_homophones,
        best_path: best_path.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::self_cond::{marginals, marginals_with_temp};

    #[test]
    fn decoupled_temperature_softens_marginals_and_sums_to_one() {
        let starts = [0u16, 0, 1, 1];
        let ends = [1u16, 1, 2, 2];
        let phi = [4.0f32, 0.0, 3.0, 0.0];
        let lp = [0.0f32; 8];
        let rp = [0.0f32; 8];
        let bos = [0.0f32; 2];
        let eos = [0.0f32; 2];
        let m1 = marginals(&phi, &lp, &rp, 2, &bos, &eos, &starts, &ends, 2);
        let m1_t = marginals_with_temp(&phi, &lp, &rp, 2, &bos, &eos, &starts, &ends, 2, 1.0);
        let m_soft = marginals_with_temp(&phi, &lp, &rp, 2, &bos, &eos, &starts, &ends, 2, 1.25);
        for (a, b) in m1.iter().zip(&m1_t) {
            assert!((a - b).abs() < 1e-6);
        }
        // Softening lowers the dominant edge and boosts the underdog while summing to 1 per span.
        assert!(m_soft[0] < m1[0] && m_soft[1] > m1[1]);
        assert!((m_soft[0] + m_soft[1] - 1.0).abs() < 1e-5);
        assert!((m_soft[2] + m_soft[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn homophone_safe_pruning_rescues_overconfident_homophone_and_drops_dead_ends() {
        // Span [0, 2): edge 0 (効果, best), edge 1 (硬貨, m=0.0002 < tau=0.005), edge 2 (高価, m=0.0001), edge 3 (降下, very low)
        // Span [2, 3): edge 4 (を, best)
        // Dead-end edge 5 on [0, 1) with no continuation from 1 -> must be dropped by connectedness filter.
        let starts = [0u16, 0, 0, 0, 2, 0];
        let ends = [2u16, 2, 2, 2, 3, 1];
        let marginals = [0.9996f32, 0.0002, 0.0001, 1e-7, 1.0, 0.5];
        let attn = [0.95f32, 0.03, 0.02, 0.0, 1.0, 0.5];
        let phi = [8.0f32, 2.0, 1.5, -10.0, 5.0, 1.0];
        let best_path = [0u32, 4];
        let cfg = PruneConfig { temp: 1.25, tau: 0.002, max_regret: 7.5, k_hom: 4, min_hom_m: 1e-5, max_epc: 2.3 };
        let dag = prune_dag_homophone_safe(&starts, &ends, &marginals, &attn, &phi, &best_path, 3, cfg);
        assert_eq!(dag.edges, vec![0, 1, 2, 4]);
        assert_eq!(dag.protected_homophones, vec![1, 2]);
        assert!(!dag.edges.contains(&3)); // dropped (4th homophone & below min_hom_m/phi_delta)
        assert!(!dag.edges.contains(&5)); // dropped (dead end at pos 1)
    }

    #[test]
    fn dense_short_homophone_spans_are_protected_deeply() {
        // Twenty backups survive on a dense short homophone span; the twenty-first does not.
        let homophones = 22usize;
        let mut starts = vec![0u16; homophones];
        let mut ends = vec![2u16; homophones];
        starts.push(2);
        ends.push(3);
        let mut marginals = vec![0.001f32; homophones];
        let mut attn = vec![0.001f32; homophones];
        let mut phi = vec![-2.0f32; homophones];
        let mut regret: Vec<f32> = (1..=homophones).map(|i| i as f32).collect();
        marginals[0] = 0.9;
        attn[0] = 0.2;
        phi[0] = -1.0;
        regret[0] = 0.0;
        for array in [&mut marginals, &mut attn] {
            array.push(1.0);
        }
        phi.push(-1.0);
        regret.push(0.0);
        let best_path = [0u32, 22];
        let surfaces = vec!["漢".to_string(); homophones + 1];
        let dag = prune_dag_homophone_safe_with_protected(
            &starts,
            &ends,
            &marginals,
            &attn,
            &phi,
            &regret,
            &best_path,
            &[],
            &surfaces,
            3,
            PruneConfig::default(),
        );
        for edge in 1..=20u32 {
            assert!(dag.edges.contains(&edge), "missing homophone {edge}");
        }
        assert!(!dag.edges.contains(&21));
        assert!(dag.edges.contains(&22));
    }

    #[test]
    fn confident_dense_homophone_spans_use_a_shallow_backup_pool() {
        // Confident dense spans keep eight backups rather than expanding the DAG-LM input deeply.
        let homophones = 12usize;
        let mut starts = vec![0u16; homophones];
        let mut ends = vec![2u16; homophones];
        starts.push(2);
        ends.push(3);
        let mut marginals = vec![0.001f32; homophones];
        let mut attn = vec![0.001f32; homophones];
        let mut phi = vec![-2.0f32; homophones];
        let mut regret: Vec<f32> = (1..=homophones).map(|i| i as f32 + 7.5).collect();
        marginals[0] = 0.9;
        attn[0] = 0.98;
        phi[0] = -1.0;
        regret[0] = 0.0;
        for array in [&mut marginals, &mut attn] {
            array.push(1.0);
        }
        phi.push(-1.0);
        regret.push(0.0);
        let best_path = [0u32, 12];
        let surfaces = vec!["漢".to_string(); homophones + 1];
        let dag = prune_dag_homophone_safe_with_protected(
            &starts,
            &ends,
            &marginals,
            &attn,
            &phi,
            &regret,
            &best_path,
            &[],
            &surfaces,
            3,
            PruneConfig::default(),
        );
        for edge in 1..=8u32 {
            assert!(dag.edges.contains(&edge), "missing homophone {edge}");
        }
        assert!(!dag.edges.contains(&9));
        assert!(dag.edges.contains(&12));
    }

    #[test]
    fn deepest_dense_protection_goes_to_the_most_uncertain_span() {
        // Two dense spans are both homophone-uncertain, but only the more uncertain first span gets
        // the deep backup pool; the second stays shallow to bound DAG-LM cost.
        let per_span = 22usize;
        let total = per_span * 2;
        let mut starts = vec![0u16; per_span];
        starts.extend(vec![2u16; per_span]);
        let mut ends = vec![2u16; per_span];
        ends.extend(vec![4u16; per_span]);
        let mut marginals = vec![0.001f32; total];
        let mut attn = vec![0.001f32; total];
        let mut phi = vec![-2.0f32; total];
        let mut regret = vec![0.0f32; total];
        for i in 1..per_span {
            regret[i] = 8.0 + i as f32 * 0.1;
            regret[per_span + i] = 8.0 + i as f32 * 0.1;
        }
        marginals[0] = 0.9;
        marginals[per_span] = 0.9;
        phi[0] = -1.0;
        phi[per_span] = -1.0;
        attn[0] = 0.05;
        attn[per_span] = 0.15;
        let best_path = [0u32, per_span as u32];
        let surfaces = vec!["漢".to_string(); total];
        let dag = prune_dag_homophone_safe_with_protected(
            &starts,
            &ends,
            &marginals,
            &attn,
            &phi,
            &regret,
            &best_path,
            &[],
            &surfaces,
            4,
            PruneConfig::default(),
        );
        for edge in 1..=20u32 {
            assert!(dag.edges.contains(&edge), "missing first-span homophone {edge}");
        }
        assert!(!dag.edges.contains(&21));
        let second_best = per_span as u32;
        for edge in second_best + 1..=second_best + 8 {
            assert!(dag.edges.contains(&edge), "missing second-span homophone {edge}");
        }
        assert!(!dag.edges.contains(&(second_best + 9)));
    }

    #[test]
    fn deep_protection_skips_spans_without_extra_usable_backups() {
        // The first dense span is more uncertain but has only the shallow pool's eight usable backups,
        // so the deep slot passes to the second span where additional backups can actually survive.
        let first_len = 9usize;
        let second_len = 22usize;
        let total = first_len + second_len;
        let mut starts = vec![0u16; first_len];
        starts.extend(vec![2u16; second_len]);
        let mut ends = vec![2u16; first_len];
        ends.extend(vec![4u16; second_len]);
        let mut marginals = vec![0.001f32; total];
        let mut attn = vec![0.001f32; total];
        let mut phi = vec![-2.0f32; total];
        let mut regret = vec![8.0f32; total];
        regret[0] = 0.0;
        regret[first_len] = 0.0;
        marginals[0] = 0.9;
        marginals[first_len] = 0.9;
        phi[0] = -1.0;
        phi[first_len] = -1.0;
        attn[0] = 0.01;
        attn[first_len] = 0.15;
        let best_path = [0u32, first_len as u32];
        let surfaces = vec!["漢".to_string(); total];
        let dag = prune_dag_homophone_safe_with_protected(
            &starts,
            &ends,
            &marginals,
            &attn,
            &phi,
            &regret,
            &best_path,
            &[],
            &surfaces,
            4,
            PruneConfig::default(),
        );
        for edge in 1..=8u32 {
            assert!(dag.edges.contains(&edge), "missing first-span homophone {edge}");
        }
        let second_best = first_len as u32;
        for edge in second_best + 1..=second_best + 20 {
            assert!(dag.edges.contains(&edge), "missing second-span homophone {edge}");
        }
        assert!(!dag.edges.contains(&(second_best + 21)));
    }

    #[test]
    fn alternative_span_protection_rescues_compound_split_and_its_homophone() {
        // 1-best is single edge 0 ([0, 3) 最終日, regret 0.0).
        // Alternative split is [0, 2) + [2, 3): edge 1 (最終, reg 4.9), edge 2 (採集, reg 11.0, within-span 6.1),
        // edge 3 (日, reg 4.9). Even under tight max_epc, the split and competing homophone 採集 must survive.
        let starts = [0u16, 0, 0, 2];
        let ends = [3u16, 2, 2, 3];
        let marginals = [0.97f32, 0.028, 0.0006, 0.027];
        let attn = [0.993f32, 0.007, 0.0001, 0.007];
        let phi = [-1.7f32, -2.6, -5.1, -4.2];
        let regret = [0.0f32, 4.9, 11.0, 4.9];
        let best_path = [0u32];
        let surfaces: Vec<String> = ["最終日", "最終", "採集", "日"].iter().map(|s| s.to_string()).collect();
        let cfg = PruneConfig::default();
        let dag = prune_dag_homophone_safe_with_protected(
            &starts, &ends, &marginals, &attn, &phi, &regret, &best_path, &[], &surfaces, 3, cfg,
        );
        assert_eq!(dag.edges, vec![0, 1, 2, 3]);
    }
}
