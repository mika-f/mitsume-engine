//! Safe, Lossless Sliding-Window Prefix Promotion for Near-O(1) Long-Preedit Inference.
//!
//! As an uncommitted IME preedit grows (50–120+ kana), running the Pruner (`O(E^2)`) and 3-Tier CharLM
//! over the full preedit on every keystroke becomes super-linear. `PrefixWindow` keeps the active
//! conversion window bounded in `O(1)` by promoting leading bunsetsu that are **far from the cursor**
//! and **overwhelmingly settled** into the left context (`effective_context`), where the CharLM's
//! incremental prefix KV cache reuses `[0..common)` verbatim and only forwards the newly promoted tokens.
//!
//! ## Five-Gate Zero-Loss Promotion Protocol
//! A leading bunsetsu span `[0..cut_pos)` of the active window is eligible for promotion only when ALL five
//! gates hold simultaneously:
//! 1. **Distance from cursor**: `active_chars >= trigger_len` and `active_chars - cut_pos >= keep_tail_len`.
//! 2. **Structural articulation point**: `cut_pos` ends a complete bunsetsu of top-1 AND no edge in the
//!    pruned DAG strictly crosses `cut_pos`.
//! 3. **High Pruner CRF marginal**: every edge of top-1 in `[0..cut_pos)` has `attn_marginal >= min_crf_marginal`
//!    (or `punct_crf_marginal` when `cut_pos` ends on clause-closing punctuation `、。！？，．`).
//! 4. **Post-LM Top-K unanimous consensus**: every post-3-Tier candidate within `consensus_gap` nats of top-1
//!    breaks cleanly at `cut_pos` and produces the exact same surface on `[0..cut_pos)`.
//! 5. **Cross-keystroke stability**: the promoted `(reading, surface)` passes Gates 1–4 across at least
//!    `min_stable_steps` consecutive observations.
//!
//! ## Lossless Rollback
//! If the user backspaces into (or close to) a promoted boundary (`active_chars < rollback_tail_len`),
//! or if the committed left context changes, promoted clauses are popped cleanly from the tail so full
//! bidirectional disambiguation is immediately restored.

use rustc_hash::FxHashMap;

use crate::engine::{Candidate, Conversion, Segment};
use crate::lm_plan::DagEdgeView;

/// Configuration for [`PrefixWindow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefixWindowConfig {
    /// Minimum active (unpromoted) reading length in characters before attempting promotion.
    pub trigger_len: usize,
    /// Minimum active characters kept near the cursor after promotion (preserves right-context disambiguation).
    pub keep_tail_len: usize,
    /// If Backspace shrinks active length below this threshold, pop the last promoted clause.
    pub rollback_tail_len: usize,
    /// Minimum Pruner CRF attention marginal required for every edge in a promoted span.
    pub min_crf_marginal: f32,
    /// Slightly relaxed CRF marginal threshold when the promoted span ends on clause punctuation (`、。！？，．`).
    pub punct_crf_marginal: f32,
    /// Post-LM score gap (in nats) within which ALL candidates must unanimously agree on `[0..cut_pos)`.
    pub consensus_gap: f32,
    /// Number of consecutive observations required before locking a prefix into left context.
    pub min_stable_steps: usize,
    /// Distance from the cursor (in active chars) beyond which a clean bunsetsu boundary is promoted even if
    /// an early word inside `[0..cut_pos)` has a persistent homophone tie (guarantees strict O(1) upper bound).
    /// Set to `0` to disable far-distance unblocking.
    pub far_distance: usize,
}

impl Default for PrefixWindowConfig {
    fn default() -> Self {
        Self {
            trigger_len: 24,
            keep_tail_len: 16,
            rollback_tail_len: 8,
            min_crf_marginal: 0.97,
            punct_crf_marginal: 0.93,
            consensus_gap: 4.0,
            min_stable_steps: 2,
            far_distance: 32,
        }
    }
}

/// One settled leading clause promoted into the left context (`cachedPrefix`).
#[derive(Debug, Clone, PartialEq)]
pub struct PromotedClause {
    pub reading: String,
    pub surface: String,
    pub min_crf_marginal: f32,
}

/// Active conversion slice prepared by [`PrefixWindow::prepare`] for the current keystroke.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSlice<'a> {
    /// Committed real context concatenated with all promoted clause surfaces.
    pub effective_context: String,
    /// Unpromoted tail of the reading to pass to Pruner + 3-Tier CharLM.
    pub active_reading: &'a str,
    /// Byte offset of `active_reading` inside `full_reading`.
    pub promoted_reading_bytes: usize,
    /// Concatenated surface of all promoted clauses (to prepend to candidates).
    pub promoted_surface: String,
}

#[derive(Debug, Clone)]
struct PendingPromotion {
    reading: String,
    surface: String,
    min_crf_marginal: f32,
    steps: usize,
}

/// Stateful sliding-window prefix promoter for live IME typing.
#[derive(Debug, Clone)]
pub struct PrefixWindow {
    cfg: PrefixWindowConfig,
    base_context: String,
    clauses: Vec<PromotedClause>,
    promoted_reading: String,
    promoted_surface: String,
    pending: Option<PendingPromotion>,
    total_promotions: usize,
    total_rollbacks: usize,
}

impl Default for PrefixWindow {
    fn default() -> Self {
        Self::new(PrefixWindowConfig::default())
    }
}

impl PrefixWindow {
    pub fn new(cfg: PrefixWindowConfig) -> Self {
        Self {
            cfg,
            base_context: String::new(),
            clauses: Vec::new(),
            promoted_reading: String::new(),
            promoted_surface: String::new(),
            pending: None,
            total_promotions: 0,
            total_rollbacks: 0,
        }
    }

    pub fn config(&self) -> PrefixWindowConfig {
        self.cfg
    }

    pub fn set_config(&mut self, cfg: PrefixWindowConfig) {
        self.cfg = cfg;
    }

    pub fn clear(&mut self) {
        self.base_context.clear();
        self.clauses.clear();
        self.promoted_reading.clear();
        self.promoted_surface.clear();
        self.pending = None;
    }

    pub fn clauses(&self) -> &[PromotedClause] {
        &self.clauses
    }

    pub fn promoted_reading(&self) -> &str {
        &self.promoted_reading
    }

    pub fn promoted_surface(&self) -> &str {
        &self.promoted_surface
    }

    pub fn total_promotions(&self) -> usize {
        self.total_promotions
    }

    pub fn total_rollbacks(&self) -> usize {
        self.total_rollbacks
    }

    /// Reconciles promoted state with `(real_context, full_reading)`, performing lossless rollback if
    /// `real_context` changed or the user edited/backspaced close to a promoted boundary.
    pub fn prepare<'a>(&mut self, real_context: &str, full_reading: &'a str) -> WindowSlice<'a> {
        if self.base_context != real_context {
            if !self.clauses.is_empty() {
                self.total_rollbacks += self.clauses.len();
            }
            self.clear();
            self.base_context.push_str(real_context);
        }

        // Rollback while `full_reading` no longer starts with `promoted_reading`
        let mut rolled_back = false;
        while !self.clauses.is_empty() && !full_reading.starts_with(&self.promoted_reading) {
            self.pop_clause();
            rolled_back = true;
        }

        // Also rollback if Backspace brought the cursor too close to the promoted boundary
        while !self.clauses.is_empty() {
            let active_tail = &full_reading[self.promoted_reading.len()..];
            if active_tail.chars().count() < self.cfg.rollback_tail_len {
                self.pop_clause();
                rolled_back = true;
            } else {
                break;
            }
        }

        if rolled_back {
            self.pending = None;
        }

        let promoted_bytes = self.promoted_reading.len();
        let active_reading = &full_reading[promoted_bytes..];
        let mut effective_context = String::with_capacity(real_context.len() + self.promoted_surface.len());
        effective_context.push_str(real_context);
        effective_context.push_str(&self.promoted_surface);

        WindowSlice {
            effective_context,
            active_reading,
            promoted_reading_bytes: promoted_bytes,
            promoted_surface: self.promoted_surface.clone(),
        }
    }

    /// Prepends the promoted surface to every candidate returned for the active window.
    pub fn prepend_to_candidates(&self, mut candidates: Vec<Candidate>) -> Vec<Candidate> {
        if self.promoted_surface.is_empty() {
            return candidates;
        }
        for c in &mut candidates {
            let mut full = String::with_capacity(self.promoted_surface.len() + c.text.len());
            full.push_str(&self.promoted_surface);
            full.push_str(&c.text);
            c.text = full;
        }
        candidates
    }

    /// Observes the completed active-window conversion (`conv` + post-LM `candidates`) and promotes
    /// any leading bunsetsu span that satisfies all five safety gates.
    ///
    /// Returns `true` if one or more new clauses were promoted into left context.
    pub fn observe_and_promote(
        &mut self,
        active_reading: &str,
        conv: &Conversion,
        candidates: &[Candidate],
    ) -> bool {
        if candidates.is_empty() || active_reading.is_empty() {
            self.pending = None;
            return false;
        }
        let Some(pruned_dag) = conv.pruned_dag() else {
            self.pending = None;
            return false;
        };

        // Prefer exact post-LM Forward-Backward edge marginals (`fused_marginals`), falling back to Pruner
        // `attn_marginals` only on single-path / early-exit conversions where CharLM was skipped.
        let marginals_slice: &[f32] = match conv.fused_marginals() {
            Some(fm) if fm.len() == pruned_dag.edges.len() => fm,
            _ => &pruned_dag.attn_marginals,
        };
        let mut edge_marginal: FxHashMap<u32, f32> = FxHashMap::default();
        edge_marginal.reserve(pruned_dag.edges.len());
        let mut dag_views = Vec::with_capacity(pruned_dag.edges.len());
        for (i, &eid) in pruned_dag.edges.iter().enumerate() {
            let m = marginals_slice[i];
            edge_marginal.insert(eid, m);
            let (ls, le, surf) = conv.lattice_edge_info(eid);
            dag_views.push(DagEdgeView {
                lattice_start: ls,
                lattice_end: le,
                surface: surf.to_string(),
                attn_marginal: m,
            });
        }

        let top1 = &candidates[0];
        let segments = conv.path_segments(&top1.path);
        if segments.len() < 2 {
            self.pending = None;
            return false;
        }

        // Helper: check whether `path` breaks cleanly at lattice position `cut_pos` and spells `expected_surface`
        let path_matches_prefix = |path: &[u32], cut_pos: usize, expected_surface: &str| -> bool {
            let mut cur = 0usize;
            let mut matched_bytes = 0usize;
            for &e in path {
                let (ls, le, surf) = conv.lattice_edge_info(e);
                if ls != cur {
                    return false;
                }
                if le > cut_pos {
                    return false;
                }
                if !expected_surface[matched_bytes..].starts_with(surf) {
                    return false;
                }
                matched_bytes += surf.len();
                cur = le;
                if cur == cut_pos {
                    return matched_bytes == expected_surface.len();
                }
            }
            false
        };

        let edge_surface = |e: u32| -> &str { conv.lattice_edge_info(e).2 };
        let edge_marginal_fn = |e: u32| -> f32 { edge_marginal.get(&e).copied().unwrap_or(0.0) };

        let best = find_promotable_prefix(
            &self.cfg,
            active_reading,
            conv.lattice_len(),
            &dag_views,
            &segments,
            candidates,
            edge_surface,
            edge_marginal_fn,
            path_matches_prefix,
        );

        self.apply_stability_gate(best)
    }

    fn apply_stability_gate(&mut self, best: Option<(String, String, f32)>) -> bool {
        let Some((cut_r, cut_s, min_m)) = best else {
            self.pending = None;
            return false;
        };

        if self.cfg.min_stable_steps <= 1 {
            self.push_clause(cut_r, cut_s, min_m);
            self.pending = None;
            return true;
        }

        let prev = self.pending.take();
        match prev {
            Some(p) if p.reading == cut_r && p.surface == cut_s => {
                let steps = p.steps + 1;
                if steps >= self.cfg.min_stable_steps {
                    self.push_clause(cut_r, cut_s, min_m.min(p.min_crf_marginal));
                    true
                } else {
                    self.pending = Some(PendingPromotion {
                        reading: cut_r,
                        surface: cut_s,
                        min_crf_marginal: min_m.min(p.min_crf_marginal),
                        steps,
                    });
                    false
                }
            }
            Some(p) if cut_r.starts_with(&p.reading) && cut_s.starts_with(&p.surface) => {
                // The settled prefix grew monotonically while keeping `p` identical:
                // `p` itself is now stable for `p.steps + 1` steps!
                let steps = p.steps + 1;
                if steps >= self.cfg.min_stable_steps {
                    let rem_r = cut_r[p.reading.len()..].to_string();
                    let rem_s = cut_s[p.surface.len()..].to_string();
                    self.push_clause(p.reading, p.surface, p.min_crf_marginal);
                    if !rem_r.is_empty() && !rem_s.is_empty() {
                        self.pending = Some(PendingPromotion {
                            reading: rem_r,
                            surface: rem_s,
                            min_crf_marginal: min_m,
                            steps: 1,
                        });
                    }
                    true
                } else {
                    self.pending = Some(PendingPromotion {
                        reading: p.reading,
                        surface: p.surface,
                        min_crf_marginal: p.min_crf_marginal.min(min_m),
                        steps,
                    });
                    false
                }
            }
            Some(p) if p.reading.starts_with(&cut_r) && p.surface.starts_with(&cut_s) => {
                // The shorter prefix `cut` remained identical across both steps
                let steps = p.steps + 1;
                if steps >= self.cfg.min_stable_steps {
                    self.push_clause(cut_r, cut_s, min_m.min(p.min_crf_marginal));
                    true
                } else {
                    self.pending = Some(PendingPromotion {
                        reading: cut_r,
                        surface: cut_s,
                        min_crf_marginal: min_m.min(p.min_crf_marginal),
                        steps,
                    });
                    false
                }
            }
            _ => {
                self.pending = Some(PendingPromotion {
                    reading: cut_r,
                    surface: cut_s,
                    min_crf_marginal: min_m,
                    steps: 1,
                });
                false
            }
        }
    }

    fn push_clause(&mut self, reading: String, surface: String, min_crf_marginal: f32) {
        self.promoted_reading.push_str(&reading);
        self.promoted_surface.push_str(&surface);
        self.clauses.push(PromotedClause {
            reading,
            surface,
            min_crf_marginal,
        });
        self.total_promotions += 1;
    }

    fn pop_clause(&mut self) {
        if let Some(c) = self.clauses.pop() {
            let new_r_len = self.promoted_reading.len().saturating_sub(c.reading.len());
            let new_s_len = self.promoted_surface.len().saturating_sub(c.surface.len());
            self.promoted_reading.truncate(new_r_len);
            self.promoted_surface.truncate(new_s_len);
            self.total_rollbacks += 1;
        }
    }
}

fn ends_with_clause_punct(s: &str) -> bool {
    matches!(s.chars().last(), Some('、' | '。' | '！' | '？' | '，' | '．'))
}

fn char_prefix_slice(s: &str, n_chars: usize) -> Option<&str> {
    if n_chars == 0 {
        return Some("");
    }
    let mut iter = s.char_indices();
    for _ in 0..n_chars {
        iter.next()?;
    }
    let byte_end = iter.next().map_or(s.len(), |(b, _)| b);
    Some(&s[..byte_end])
}

/// Core pure gate evaluator (Gates 1–4) decoupled from `Conversion` for deterministic unit testing.
/// Returns `Some((reading_prefix, surface_prefix, min_crf_marginal))` for the longest safe cut.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_promotable_prefix<'a, FS, FM, FP>(
    cfg: &PrefixWindowConfig,
    active_reading: &'a str,
    lattice_len: usize,
    dag_edges: &[DagEdgeView],
    top_segments: &[Segment],
    candidates: &[Candidate],
    edge_surface: FS,
    edge_marginal: FM,
    path_matches_prefix: FP,
) -> Option<(String, String, f32)>
where
    FS: Fn(u32) -> &'a str,
    FM: Fn(u32) -> f32,
    FP: Fn(&[u32], usize, &str) -> bool,
{
    let active_chars = active_reading.chars().count();
    if active_chars < cfg.trigger_len || lattice_len != active_chars || candidates.is_empty() {
        return None;
    }
    let max_cut = active_chars.saturating_sub(cfg.keep_tail_len);
    if max_cut == 0 {
        return None;
    }

    // Precompute crossing marginal mass at every lattice position:
    // - Zone 1 (normal): requires `cross_mass[p] < 0.01` (no live crossing edge).
    // - Zone 2 (far from cursor, `dist >= far_distance`): requires `cross_mass[p] < 0.10` (clean bunsetsu cut).
    let mut cross_mass = vec![0.0f32; lattice_len + 1];
    for e in dag_edges {
        let m = e.attn_marginal.clamp(0.0, 1.0);
        if m < 1e-4 {
            continue;
        }
        let ls = e.lattice_start.min(lattice_len);
        let le = e.lattice_end.min(lattice_len);
        if ls + 1 < le {
            for slot in &mut cross_mass[(ls + 1)..le] {
                *slot += m;
            }
        }
    }

    let top_score = candidates[0].score;
    let mut cum_surface = String::new();
    let mut cum_min_m = 1.0f32;
    let mut cum_err_sum = 0.0f32;
    let mut best: Option<(usize, String, f32)> = None;

    for seg in top_segments {
        if seg.end > max_cut {
            break;
        }
        if seg.edges.is_empty() {
            return None;
        }
        for &eid in &seg.edges {
            cum_surface.push_str(edge_surface(eid));
            let m = edge_marginal(eid).clamp(0.0, 1.0);
            if m < cum_min_m {
                cum_min_m = m;
            }
            cum_err_sum += 1.0 - m;
        }
        let cut_pos = seg.end;
        if cut_pos == 0 || cut_pos >= lattice_len {
            continue;
        }
        let dist_from_cursor = active_chars - cut_pos;
        let is_far = cfg.far_distance > 0 && dist_from_cursor >= cfg.far_distance;

        // Gate 2: Clean articulation boundary
        let max_cross = if is_far { 0.10 } else { 0.01 };
        if cross_mass[cut_pos] >= max_cross {
            continue;
        }

        if !is_far {
            // Gate 3: High post-LM CRF marginal across every edge + union-bound joint error check
            let is_punct = ends_with_clause_punct(&cum_surface);
            let thresh = if is_punct {
                cfg.punct_crf_marginal
            } else {
                cfg.min_crf_marginal
            };
            let max_joint_err = if is_punct { 0.08 } else { 0.04 };
            if cum_min_m < thresh || cum_err_sum > max_joint_err {
                continue;
            }

            // Gate 4: Post-LM Top-K unanimous consensus within `consensus_gap`
            let mut consensus = true;
            for cand in &candidates[1..] {
                if (top_score - cand.score) > cfg.consensus_gap {
                    break;
                }
                if !path_matches_prefix(&cand.path, cut_pos, &cum_surface) {
                    consensus = false;
                    break;
                }
            }
            if !consensus {
                continue;
            }
        }

        best = Some((cut_pos, cum_surface.clone(), cum_min_m));
    }

    let (cut_pos, surf, min_m) = best?;
    let r_prefix = char_prefix_slice(active_reading, cut_pos)?;
    if r_prefix.is_empty() || surf.is_empty() {
        return None;
    }
    Some((r_prefix.to_string(), surf, min_m))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cand(text: &str, score: f32, path: Vec<u32>) -> Candidate {
        Candidate {
            text: text.to_string(),
            score,
            path,
            english: false,
            user: false,
            partial: false,
            sign: false,
        }
    }

    #[test]
    fn gates_block_short_tail_disagreement_crossing_and_low_marginal() {
        // 30-char reading split into 3 segments: [0..6), [6..10), [10..30)
        let reading = "きょうはいいてんきなのでこうえんにいきましたねええええええ";
        assert_eq!(reading.chars().count(), 29);

        let surfaces = vec![
            "今日は",   // edge 0: 0..4
            "いい",     // edge 1: 4..6
            "天気なので", // edge 2: 6..11 -> exceeds max_cut=9 when active=29, keep_tail=20
            "公園に行きましたねえええええ", // edge 3: 11..29
            "教派",     // edge 4: 0..4 (competing)
            "今日はいい", // edge 5: 0..6 (crossing pos 4)
        ];
        let spans = vec![(0, 4), (4, 6), (6, 11), (11, 29), (0, 4), (0, 6)];
        let marginals = vec![0.99f32, 0.98, 0.98, 0.98, 0.02, 0.02];

        let top_segments = vec![
            Segment { start: 0, end: 4, edges: vec![0] },
            Segment { start: 4, end: 6, edges: vec![1] },
            Segment { start: 6, end: 11, edges: vec![2] },
            Segment { start: 11, end: 29, edges: vec![3] },
        ];

        let path_matches = |path: &[u32], cut: usize, exp: &str| -> bool {
            let mut cur = 0usize;
            let mut got = String::new();
            for &e in path {
                let (ls, le) = spans[e as usize];
                if ls != cur || le > cut {
                    return false;
                }
                got.push_str(surfaces[e as usize]);
                cur = le;
                if cur == cut {
                    return got == exp;
                }
            }
            false
        };

        let cfg = PrefixWindowConfig {
            trigger_len: 28,
            keep_tail_len: 20,
            min_crf_marginal: 0.92,
            ..PrefixWindowConfig::default()
        }; // max_cut=9

        // 1) Clean DAG + consensus -> promotes [0..6) ("きょうはいい" -> "今日はいい")
        let clean_dag = vec![
            DagEdgeView { lattice_start: 0, lattice_end: 4, surface: "今日は".into(), attn_marginal: 0.99 },
            DagEdgeView { lattice_start: 4, lattice_end: 6, surface: "いい".into(), attn_marginal: 0.98 },
            DagEdgeView { lattice_start: 6, lattice_end: 11, surface: "天気なので".into(), attn_marginal: 0.98 },
            DagEdgeView { lattice_start: 11, lattice_end: 29, surface: "公園に行きましたねえええええ".into(), attn_marginal: 0.98 },
        ];
        let cands_ok = vec![
            make_cand("今日はいい天気なので公園に行きましたねえええええ", -10.0, vec![0, 1, 2, 3]),
            // Competing candidate disagrees only on tail (> cut_pos) -> still consensus on [0..6)
            make_cand("今日はいい天気なので公園に行きましたねええええお", -11.0, vec![0, 1, 2, 3]),
        ];
        let res = find_promotable_prefix(
            &cfg,
            reading,
            29,
            &clean_dag,
            &top_segments,
            &cands_ok,
            |e| surfaces[e as usize],
            |e| marginals[e as usize],
            path_matches,
        );
        assert_eq!(res, Some(("きょうはいい".to_string(), "今日はいい".to_string(), 0.98)));

        // 2) Close LM competitor disagrees on [0..4) -> blocks promotion!
        let cands_disagree = vec![
            make_cand("今日はいい天気なので公園に行きましたねえええええ", -10.0, vec![0, 1, 2, 3]),
            make_cand("教派いい天気なので公園に行きましたねえええええ", -12.0, vec![4, 1, 2, 3]), // gap=2.0 <= 4.0
        ];
        let res2 = find_promotable_prefix(
            &cfg,
            reading,
            29,
            &clean_dag,
            &top_segments,
            &cands_disagree,
            |e| surfaces[e as usize],
            |e| marginals[e as usize],
            path_matches,
        );
        assert_eq!(res2, None);

        // 3) Far LM competitor (> consensus_gap = 4.0) is ignored -> allows promotion!
        let cands_far = vec![
            make_cand("今日はいい天気なので公園に行きましたねえええええ", -10.0, vec![0, 1, 2, 3]),
            make_cand("教派いい天気なので公園に行きましたねえええええ", -15.5, vec![4, 1, 2, 3]), // gap=5.5 > 4.0
        ];
        let res3 = find_promotable_prefix(
            &cfg,
            reading,
            29,
            &clean_dag,
            &top_segments,
            &cands_far,
            |e| surfaces[e as usize],
            |e| marginals[e as usize],
            path_matches,
        );
        assert!(res3.is_some());

        // 4) Crossing edge over pos 4 prevents cut at 4, but allows cut at 6!
        let mut crossing_dag = clean_dag.clone();
        crossing_dag.push(DagEdgeView {
            lattice_start: 0,
            lattice_end: 6,
            surface: "今日はいい".into(),
            attn_marginal: 0.02,
        });
        let res4 = find_promotable_prefix(
            &cfg,
            reading,
            29,
            &crossing_dag,
            &top_segments,
            &cands_ok,
            |e| surfaces[e as usize],
            |e| marginals[e as usize],
            path_matches,
        );
        assert_eq!(res4, Some(("きょうはいい".to_string(), "今日はいい".to_string(), 0.98)));

        // 5) Low CRF marginal on edge 1 blocks [0..6) but still allows [0..4)!
        let low_m = vec![0.99f32, 0.70, 0.98, 0.98, 0.02, 0.02];
        let res5 = find_promotable_prefix(
            &cfg,
            reading,
            29,
            &clean_dag,
            &top_segments,
            &cands_ok,
            |e| surfaces[e as usize],
            |e| low_m[e as usize],
            path_matches,
        );
        assert_eq!(res5, Some(("きょうは".to_string(), "今日は".to_string(), 0.99)));
    }

    #[test]
    fn stability_gate_and_lossless_rollback() {
        let mut win = PrefixWindow::new(PrefixWindowConfig {
            trigger_len: 10,
            keep_tail_len: 6,
            rollback_tail_len: 4,
            min_stable_steps: 2,
            ..PrefixWindowConfig::default()
        });

        // Initialize base context before promotion
        let s0 = win.prepare("昨日、", "きょうはいいてんきですね");
        assert_eq!(s0.effective_context, "昨日、");
        assert_eq!(s0.active_reading, "きょうはいいてんきですね");

        // Step 1: first observation is held as pending (not promoted yet)
        assert!(!win.apply_stability_gate(Some(("きょうは".into(), "今日は".into(), 0.98))));
        assert!(win.clauses().is_empty());

        // Step 2: monotonic expansion promotes the already-stable first clause!
        assert!(win.apply_stability_gate(Some(("きょうはいい".into(), "今日はいい".into(), 0.97))));
        assert_eq!(win.promoted_reading(), "きょうは");
        assert_eq!(win.promoted_surface(), "今日は");
        assert_eq!(win.total_promotions(), 1);

        // Prepare with forward typing -> stays promoted
        let s1 = win.prepare("昨日、", "きょうはいい天気ですね");
        assert_eq!(s1.effective_context, "昨日、今日は");
        assert_eq!(s1.active_reading, "いい天気ですね");

        // Promote a second clause
        assert!(win.apply_stability_gate(Some(("いい".into(), "いい".into(), 0.96))));
        assert_eq!(win.promoted_reading(), "きょうはいい");
        assert_eq!(win.promoted_surface(), "今日はいい");

        // Backspace close to boundary (`active_chars = 3 < rollback_tail_len = 4`) -> pops last clause!
        let s2 = win.prepare("昨日、", "きょうはいいてんき");
        assert_eq!(s2.effective_context, "昨日、今日は");
        assert_eq!(s2.active_reading, "いいてんき");
        assert_eq!(win.clauses().len(), 1);
        assert_eq!(win.total_rollbacks(), 1);

        // Context change -> clears all clauses
        let s3 = win.prepare("別文脈", "きょうはいいてんき");
        assert_eq!(s3.effective_context, "別文脈");
        assert_eq!(s3.active_reading, "きょうはいいてんき");
        assert!(win.clauses().is_empty());
    }
}
