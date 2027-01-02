//! CharLM DAG-Trie Planning, Exact Verification Planning, and 3-Tier Orchestration.
//!
//! Single Source of Truth shared by every neural-network backend (Apple Silicon MLX in Swift, cross-platform ggml
//! in C++/Rust). Backends only implement 4 pure tensor-execution callbacks (`LmBackend`) and never duplicate Trie
//! construction, attention mask generation, KV reuse logic, early-exit heuristics, or 3-Tier gating/fusion.

use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;

use crate::engine::{Backend, Candidate, Conversion, Engine};
use crate::error::Result;
use crate::features::{Vocab, BOS, EOS, PAD, SEP};

/// Lightweight view of one pruned-DAG edge passed to the CharLM planner.
#[derive(Debug, Clone)]
pub struct DagEdgeView {
    pub lattice_start: usize,
    pub lattice_end: usize,
    pub surface: String,
    pub attn_marginal: f32,
}

/// Additive Semi-Markov CRF potentials produced by a 1-pass DAG-LM evaluation.
#[derive(Debug, Clone)]
pub struct DagPotentials {
    pub bos: Vec<f32>,
    pub unary: Vec<f32>,
    pub eos: Vec<f32>,
    pub trans_from: Vec<u32>,
    pub trans_to: Vec<u32>,
    pub trans_score: Vec<f32>,
}

impl DagPotentials {
    pub fn empty(edge_count: usize) -> Self {
        Self {
            bos: vec![f32::NEG_INFINITY; edge_count],
            unary: vec![0.0; edge_count],
            eos: vec![f32::NEG_INFINITY; edge_count],
            trans_from: Vec::new(),
            trans_to: Vec::new(),
            trans_score: Vec::new(),
        }
    }

    /// Accumulates `rw * rpot` into `self` in-place.
    pub fn add_reverse(&mut self, rpot: &DagPotentials, rw: f32) {
        let n = self.bos.len().min(rpot.bos.len());
        for i in 0..n {
            if self.bos[i].is_finite() && rpot.bos[i].is_finite() {
                self.bos[i] += rw * rpot.bos[i];
            }
            self.unary[i] += rw * rpot.unary[i];
            if self.eos[i].is_finite() && rpot.eos[i].is_finite() {
                self.eos[i] += rw * rpot.eos[i];
            }
        }
        if self.trans_score.len() == rpot.trans_score.len() {
            for i in 0..self.trans_score.len() {
                self.trans_score[i] += rw * rpot.trans_score[i];
            }
        }
    }
}

/// 3-Tier bidirectional CharLM fusion parameters (identical defaults across MLX and ggml).
#[derive(Debug, Clone, Copy)]
pub struct ThreeTierConfig {
    pub rw: f32,
    pub rc: f32,
    pub pruner_weight: f32,
    pub rev_gate: f32,
    pub verify_gate: f32,
    pub prior_weight: f32,
    /// Optional decoupled Pruner CRF weight used directly in Tier-3 exact reranking
    /// (`F_exact + exact_pruner_weight * P_CRF`) instead of `prior_weight * (F_DAG + pw * P_CRF)`.
    pub exact_pruner_weight: Option<f32>,
    pub finalist_gap: f32,
    pub max_finalists: usize,
}

impl Default for ThreeTierConfig {
    fn default() -> Self {
        Self {
            rw: 0.40,
            rc: 0.75,
            pruner_weight: 0.25,
            rev_gate: 2.5,
            verify_gate: 4.0,
            prior_weight: 0.15,
            exact_pruner_weight: None,
            finalist_gap: 6.0,
            max_finalists: 5,
        }
    }
}

/// Exact verification is dense attention over the candidate prefix trie, so its cost grows with
/// candidates times sentence length. Keep the total exact-verification pool bounded and reserve
/// only a small part of it for full-lattice substitutions.
const VERIFICATION_FINALISTS: usize = 8;
const HOMOPHONE_SUBSTITUTIONS: usize = 3;
const BINARY_SPLIT_SUBSTITUTIONS: usize = 8;
const SUBSTITUTION_SPANS: usize = 5;
const SUBSTITUTION_CRF_GAP: f32 = 8.0;
const SUBSTITUTION_RESERVE: usize = 2;

/// Extracts the last `max_chars` Unicode scalars of `context`.
pub fn tail_context(context: &str, max_chars: usize) -> &str {
    if max_chars == 0 || context.is_empty() {
        return "";
    }
    let total = context.chars().count();
    if total <= max_chars {
        return context;
    }
    let skip = total - max_chars;
    let byte_idx = context.char_indices().nth(skip).map_or(context.len(), |(b, _)| b);
    &context[byte_idx..]
}

/// Encodes `[<bos>] + context + [<sep>]`.
pub fn encode_forward_prefix(vocab: &Vocab, context: &str, max_context: usize) -> (String, Vec<i32>) {
    let slice = tail_context(context, max_context);
    let mut ids = Vec::with_capacity(slice.chars().count() + 2);
    ids.push(BOS as i32);
    for ch in slice.chars() {
        ids.push(vocab.id(ch) as i32);
    }
    ids.push(SEP as i32);
    (slice.to_string(), ids)
}

/// Early-exit check: skips CharLM when the pruned DAG has only 1 path, or a full-span path of `attn_marginal >= 0.992`
/// with no competing Kanji/ASCII-alphanumeric edges.
pub fn can_early_exit(edges: &[DagEdgeView], lattice_len: usize) -> bool {
    if edges.is_empty() || lattice_len == 0 {
        return true;
    }
    let mut out_counts = vec![0usize; lattice_len];
    let mut single_path = true;
    for e in edges {
        if e.lattice_start < lattice_len {
            out_counts[e.lattice_start] += 1;
            if out_counts[e.lattice_start] > 1 {
                single_path = false;
                break;
            }
        }
    }
    if single_path {
        return true;
    }
    let mut reach = vec![false; lattice_len + 1];
    reach[0] = true;
    let mut has_competing_content = false;
    for e in edges {
        if e.attn_marginal >= 0.992 {
            if e.lattice_end <= lattice_len && reach[e.lattice_start] {
                reach[e.lattice_end] = true;
            }
        } else if e.surface.chars().any(|c| {
            let u = c as u32;
            (0x4E00..=0x9FFF).contains(&u) || (c.is_ascii() && u >= 0x30)
        }) {
            has_competing_content = true;
        }
    }
    reach[lattice_len] && !has_competing_content
}

/// Finds the longest leading prefix `[0..cut_pos)` of `edges` where every lattice position is covered by
/// strictly a single unique edge (`cover[p] == 1`) forming a contiguous chain from `0` to `cut_pos`, and
/// `cut_pos < lattice_len`. Returns `(cut_pos, concatenated_surface, edge_indices)`.
///
/// Promoting this prefix into `effective_context` is structurally lossless because every valid path in the
/// pruned DAG must pass through this exact unique edge chain.
pub fn find_unanimous_bridge_prefix(
    edges: &[DagEdgeView],
    lattice_len: usize,
) -> (usize, String, Vec<usize>) {
    if edges.is_empty() || lattice_len <= 1 {
        return (0, String::new(), Vec::new());
    }
    let mut cover = vec![0usize; lattice_len];
    let mut by_start = vec![None; lattice_len];
    for (i, e) in edges.iter().enumerate() {
        if e.lattice_start < e.lattice_end && e.lattice_end <= lattice_len {
            // Multiple starts at this position also make cover[start] > 1.
            by_start[e.lattice_start] = Some(i);
            for c in &mut cover[e.lattice_start..e.lattice_end] {
                *c += 1;
            }
        }
    }
    let mut pos = 0usize;
    let mut surface = String::new();
    let mut chain = Vec::new();
    while pos < lattice_len {
        let Some(ei) = by_start[pos] else { break };
        let e = &edges[ei];
        if e.lattice_end >= lattice_len {
            // Leave at least one active span in the DAG.
            break;
        }
        if cover[e.lattice_start..e.lattice_end].iter().any(|&c| c != 1) {
            break;
        }
        surface.push_str(&e.surface);
        chain.push(ei);
        pos = e.lattice_end;
    }
    if pos == 0 {
        (0, String::new(), Vec::new())
    } else {
        (pos, surface, chain)
    }
}

/// Expected surface character position at each lattice index `0..=lattice_len` using sharp (`T_attn = 1.0`) marginals.
pub fn expected_positions(edges: &[DagEdgeView], lattice_len: usize) -> Vec<f64> {
    let mut pos_map = vec![0.0f64; lattice_len + 1];
    let mut by_end: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); lattice_len + 1];
    for e in edges {
        if e.lattice_end > e.lattice_start && e.lattice_end <= lattice_len {
            by_end[e.lattice_end].push((
                e.lattice_start,
                e.surface.chars().count(),
                (e.attn_marginal as f64).max(1e-6),
            ));
        }
    }
    for p in 1..=lattice_len {
        if !by_end[p].is_empty() {
            let wsum: f64 = by_end[p].iter().map(|x| x.2).sum();
            let acc: f64 = by_end[p].iter().map(|&(s, l, w)| (pos_map[s] + l as f64) * w).sum();
            pos_map[p] = acc / wsum;
        } else {
            pos_map[p] = pos_map[p - 1] + 1.0;
        }
    }
    pos_map
}

// ---------- Forward DAG Trie Plan + Incremental Cache ----------

/// Most trie nodes have a single owner, or owners with the same boundary.
/// Cache their log bias once, keeping edge order for any mixed-boundary sum.
#[derive(Default)]
struct TrieOwners {
    boundary: usize,
    weight: f32,
    log_weight: f32,
    others: Vec<(usize, f32)>,
}

impl TrieOwners {
    fn add(&mut self, boundary: usize, weight: f32, log_weight: f32) {
        if self.weight == 0.0 {
            self.boundary = boundary;
            self.weight = weight;
            self.log_weight = log_weight;
        } else if self.others.is_empty() && self.boundary == boundary {
            self.weight += weight;
            self.log_weight = self.weight.ln();
        } else {
            self.others.push((boundary, weight));
        }
    }

    // Each owner weight has already been clamped to at least eps.
    fn bias(&self, visible: impl Fn(usize) -> bool) -> Option<f32> {
        if self.others.is_empty() {
            return visible(self.boundary).then_some(self.log_weight);
        }
        let mut sum = if visible(self.boundary) { self.weight } else { 0.0 };
        for &(boundary, weight) in &self.others {
            if visible(boundary) {
                sum += weight;
            }
        }
        (sum > 0.0).then(|| sum.ln())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DagEdgeKey {
    start: usize,
    end: usize,
    surface: String,
    quant_log_m: i16,
}

/// Stateful incremental-typing cache tracker (pure metadata; GPU/CPU KV tensors stay inside each backend).
#[derive(Debug, Default, Clone)]
pub struct ForwardDagCache {
    cached_context: Option<String>,
    cached_prefix_len: usize,
    cached_edges: Vec<DagEdgeKey>,
}

impl ForwardDagCache {
    pub fn clear(&mut self) {
        self.cached_context = None;
        self.cached_prefix_len = 0;
        self.cached_edges.clear();
    }

    pub fn mark_prefix_cached(&mut self, ctx_slice: String, prefix_len: usize) {
        if self.cached_context.as_deref() != Some(ctx_slice.as_str()) {
            self.cached_context = Some(ctx_slice);
            self.cached_prefix_len = prefix_len;
            self.cached_edges.clear();
        }
    }
}

/// Complete tensor-level execution plan for 1-pass Forward DAG-LM scoring.
#[derive(Debug, Clone)]
pub struct ForwardDagPlan {
    pub ctx_slice: String,
    pub prefix_hit: bool,
    pub prefix_ids: Vec<i32>,
    pub prefix_len: usize,
    pub dag_toks: Vec<i32>,
    pub dag_pos: Vec<i32>,
    pub reuse_tokens: usize,
    pub mask_rows: usize,
    pub mask_cols: usize,
    pub mask: Vec<f32>,
    pub q_rows: Vec<i32>,
    pub q_toks: Vec<i32>,
    // Scatter metadata for `reduce()`
    edge_count: usize,
    bos_idx: Vec<i32>,
    eos_idx: Vec<i32>,
    unary_ranges: Vec<(usize, usize)>,
    trans_from: Vec<u32>,
    trans_to: Vec<u32>,
    trans_idx: Vec<i32>,
}

impl ForwardDagPlan {
    pub fn build(
        vocab: &Vocab,
        context: &str,
        max_context: usize,
        edges: &[DagEdgeView],
        lattice_len: usize,
        pos_map: &[f64],
        cache: &mut ForwardDagCache,
    ) -> Self {
        let eps = 1e-4f32;
        let e_count = edges.len();
        let (ctx_slice, prefix_ids) = encode_forward_prefix(vocab, context, max_context);
        let p_len = prefix_ids.len();
        let prefix_hit = cache.cached_context.as_deref() == Some(ctx_slice.as_str()) && cache.cached_prefix_len == p_len;

        if e_count == 0 || lattice_len == 0 {
            return Self {
                ctx_slice,
                prefix_hit,
                prefix_ids,
                prefix_len: p_len,
                dag_toks: Vec::new(),
                dag_pos: Vec::new(),
                reuse_tokens: 0,
                mask_rows: 0,
                mask_cols: 0,
                mask: Vec::new(),
                q_rows: Vec::new(),
                q_toks: Vec::new(),
                edge_count: e_count,
                bos_idx: vec![-1; e_count],
                eos_idx: vec![-1; e_count],
                unary_ranges: vec![(0, 0); e_count],
                trans_from: Vec::new(),
                trans_to: Vec::new(),
                trans_idx: Vec::new(),
            };
        }

        // Lossless Prefix-Trie merging
        let mut dag_toks: Vec<i32> = Vec::with_capacity(e_count * 2);
        let mut dag_pos: Vec<i32> = Vec::with_capacity(e_count * 2);
        let mut node_start: Vec<usize> = Vec::with_capacity(e_count * 2);
        let mut node_parent: Vec<i32> = Vec::with_capacity(e_count * 2);
        let mut node_owners = Vec::with_capacity(e_count * 2);
        let mut trie_map = FxHashMap::with_capacity_and_hasher(e_count * 2, Default::default());
        // Every edge path references the trie token array directly.
        let mut path_nodes = Vec::with_capacity(e_count * 2);
        let mut offsets = Vec::with_capacity(e_count + 1);
        let mut by_start: Vec<Vec<usize>> = vec![Vec::new(); lattice_len + 1];
        let mut edge_keys: Vec<DagEdgeKey> = Vec::with_capacity(e_count);
        let mut edge_tok_ends: Vec<usize> = Vec::with_capacity(e_count);

        for (i, edge) in edges.iter().enumerate() {
            offsets.push(path_nodes.len());
            if edge.lattice_start <= lattice_len {
                by_start[edge.lattice_start].push(i);
            }
            let cm = edge.attn_marginal.max(eps);
            let log_cm = cm.ln();
            edge_keys.push(DagEdgeKey {
                start: edge.lattice_start,
                end: edge.lattice_end,
                surface: edge.surface.clone(),
                quant_log_m: (log_cm * 2.0).round() as i16,
            });
            if edge.surface.is_empty() {
                edge_tok_ends.push(dag_toks.len());
                continue;
            }
            let base_pos = p_len + pos_map[edge.lattice_start.min(lattice_len)].round() as usize;
            let mut parent = -1i32;
            for (a, c) in edge.surface.chars().enumerate() {
                let tok = vocab.id(c) as i32;
                let key = (edge.lattice_start, parent, tok);
                let node = *trie_map.entry(key).or_insert_with(|| {
                    let id = dag_toks.len();
                    dag_toks.push(tok);
                    dag_pos.push((base_pos + a).min(1023) as i32);
                    node_start.push(edge.lattice_start);
                    node_parent.push(parent);
                    node_owners.push(TrieOwners::default());
                    id
                });
                node_owners[node].add(edge.lattice_end, cm, log_cm);
                path_nodes.push(node);
                parent = node as i32;
            }
            edge_tok_ends.push(dag_toks.len());
        }
        offsets.push(path_nodes.len());
        let edge_nodes = |i: usize| &path_nodes[offsets[i]..offsets[i + 1]];

        let m_len = dag_toks.len();
        if m_len == 0 {
            return Self {
                ctx_slice,
                prefix_hit,
                prefix_ids,
                prefix_len: p_len,
                dag_toks,
                dag_pos,
                reuse_tokens: 0,
                mask_rows: 0,
                mask_cols: 0,
                mask: Vec::new(),
                q_rows: Vec::new(),
                q_toks: Vec::new(),
                edge_count: e_count,
                bos_idx: vec![-1; e_count],
                eos_idx: vec![-1; e_count],
                unary_ranges: vec![(0, 0); e_count],
                trans_from: Vec::new(),
                trans_to: Vec::new(),
                trans_idx: Vec::new(),
            };
        }

        // Incremental live-typing DAG-prefix KV reuse check
        let mut reuse_tokens = 0usize;
        if prefix_hit && !cache.cached_edges.is_empty() {
            let common = cache.cached_edges.len().min(e_count);
            let mut m = 0;
            while m < common && cache.cached_edges[m] == edge_keys[m] {
                m += 1;
            }
            if m == e_count && cache.cached_edges.len() == e_count {
                reuse_tokens = m_len;
            } else if m > 0 {
                let mut pref_max_end = vec![0usize; m];
                let mut cur_max = 0;
                for i in 0..m {
                    cur_max = cur_max.max(edges[i].lattice_end);
                    pref_max_end[i] = cur_max;
                }
                let mut suf_min = vec![lattice_len; e_count + 1];
                let mut cur_min = lattice_len;
                for i in (0..e_count).rev() {
                    cur_min = cur_min.min(edges[i].lattice_start);
                    suf_min[i] = cur_min;
                }
                let mut prev_suf = vec![usize::MAX; cache.cached_edges.len() + 1];
                let mut p_min = usize::MAX;
                for i in (0..cache.cached_edges.len()).rev() {
                    p_min = p_min.min(cache.cached_edges[i].start);
                    prev_suf[i] = p_min;
                }
                for k in (1..=m).rev() {
                    let cut = pref_max_end[k - 1];
                    if cut <= suf_min[k] && cut <= prev_suf[k] {
                        reuse_tokens = edge_tok_ends[k - 1];
                        break;
                    }
                }
            }
        }

        let fill_trie_fwd = |mask: &mut [f32], q_start: usize, q_end: usize, row_off: usize, col_off: usize, cols: usize| {
            let mut nodes_by_start: Vec<Vec<usize>> = vec![Vec::new(); lattice_len + 1];
            for q in q_start..q_end {
                let ts = node_start[q];
                if ts <= lattice_len {
                    nodes_by_start[ts].push(q);
                }
                let r_off = (row_off + (q - q_start)) * cols;
                let mut cur = q as i32;
                while cur >= 0 {
                    mask[r_off + col_off + cur as usize] = 0.0;
                    cur = node_parent[cur as usize];
                }
            }
            for ts in 0..=lattice_len {
                if nodes_by_start[ts].is_empty() {
                    continue;
                }
                for k in 0..m_len {
                    if let Some(bias) = node_owners[k].bias(|end| end <= ts) {
                        for &q in &nodes_by_start[ts] {
                            mask[(row_off + (q - q_start)) * cols + col_off + k] = bias;
                        }
                    }
                }
            }
        };

        let (mask_rows, mask_cols, mask) = if prefix_hit && reuse_tokens == m_len {
            (0usize, 0usize, Vec::new())
        } else if prefix_hit && reuse_tokens >= 2 && reuse_tokens < m_len {
            let tail_m = m_len - reuse_tokens;
            let cols = p_len + m_len;
            let mut mask = vec![f32::NEG_INFINITY; tail_m * cols];
            for r in 0..tail_m {
                for p in 0..p_len {
                    mask[r * cols + p] = 0.0;
                }
            }
            fill_trie_fwd(&mut mask, reuse_tokens, m_len, 0, p_len, cols);
            (tail_m, cols, mask)
        } else if prefix_hit {
            let cols = p_len + m_len;
            let mut mask = vec![f32::NEG_INFINITY; m_len * cols];
            for r in 0..m_len {
                for p in 0..p_len {
                    mask[r * cols + p] = 0.0;
                }
            }
            fill_trie_fwd(&mut mask, 0, m_len, 0, p_len, cols);
            (m_len, cols, mask)
        } else {
            let t_len = p_len + m_len;
            let mut mask = vec![f32::NEG_INFINITY; t_len * t_len];
            for p in 0..p_len {
                for k in 0..=p {
                    mask[p * t_len + k] = 0.0;
                }
            }
            for r in p_len..t_len {
                for p in 0..p_len {
                    mask[r * t_len + p] = 0.0;
                }
            }
            fill_trie_fwd(&mut mask, 0, m_len, p_len, p_len, t_len);
            (t_len, t_len, mask)
        };

        // Bridge-edge & unique-boundary query skipping (constant additive offsets cancel in path comparison)
        let mut cover = vec![0usize; lattice_len];
        let mut in_deg = vec![0usize; lattice_len + 1];
        let mut out_deg = vec![0usize; lattice_len + 1];
        for e in edges {
            if e.lattice_end > e.lattice_start && e.lattice_end <= lattice_len {
                for p in e.lattice_start..e.lattice_end {
                    cover[p] += 1;
                }
                out_deg[e.lattice_start] += 1;
                in_deg[e.lattice_end] += 1;
            }
        }
        let is_bridge: Vec<bool> = edges
            .iter()
            .map(|e| {
                e.lattice_end > e.lattice_start
                    && e.lattice_end <= lattice_len
                    && cover[e.lattice_start..e.lattice_end].iter().all(|&c| c == 1)
            })
            .collect();

        let mut q_rows: Vec<i32> = Vec::new();
        let mut q_toks: Vec<i32> = Vec::new();
        let mut bos_idx = vec![-1i32; e_count];
        let mut eos_idx = vec![-1i32; e_count];
        let mut unary_ranges = vec![(0usize, 0usize); e_count];
        let mut trans_from: Vec<u32> = Vec::new();
        let mut trans_to: Vec<u32> = Vec::new();
        let mut trans_idx: Vec<i32> = Vec::new();

        for i in 0..e_count {
            let nodes = edge_nodes(i);
            if nodes.is_empty() {
                continue;
            }
            if edges[i].lattice_start == 0 {
                if out_deg[0] > 1 {
                    bos_idx[i] = q_rows.len() as i32;
                    q_rows.push(0);
                    q_toks.push(dag_toks[nodes[0]]);
                } else {
                    bos_idx[i] = -2;
                }
            }
            if nodes.len() > 1 && !is_bridge[i] {
                unary_ranges[i] = (q_rows.len(), nodes.len() - 1);
                for a in 1..nodes.len() {
                    q_rows.push(1 + nodes[a - 1] as i32);
                    q_toks.push(dag_toks[nodes[a]]);
                }
            }
            if edges[i].lattice_end == lattice_len {
                if in_deg[lattice_len] > 1 {
                    eos_idx[i] = q_rows.len() as i32;
                    q_rows.push(1 + *nodes.last().unwrap() as i32);
                    q_toks.push(EOS as i32);
                } else {
                    eos_idx[i] = -2;
                }
            }
        }
        for i in 0..e_count {
            let nodes = edge_nodes(i);
            if nodes.is_empty() || edges[i].lattice_end > lattice_len {
                continue;
            }
            let last_row = 1 + *nodes.last().unwrap() as i32;
            for &j in &by_start[edges[i].lattice_end] {
                if let Some(&first) = edge_nodes(j).first() {
                    trans_from.push(i as u32);
                    trans_to.push(j as u32);
                    if is_bridge[i] && is_bridge[j] {
                        trans_idx.push(-1);
                    } else {
                        trans_idx.push(q_rows.len() as i32);
                        q_rows.push(last_row);
                        q_toks.push(dag_toks[first]);
                    }
                }
            }
        }

        cache.cached_context = Some(ctx_slice.clone());
        cache.cached_prefix_len = p_len;
        cache.cached_edges = edge_keys;

        Self {
            ctx_slice,
            prefix_hit,
            prefix_ids,
            prefix_len: p_len,
            dag_toks,
            dag_pos,
            reuse_tokens,
            mask_rows,
            mask_cols,
            mask,
            q_rows,
            q_toks,
            edge_count: e_count,
            bos_idx,
            eos_idx,
            unary_ranges,
            trans_from,
            trans_to,
            trans_idx,
        }
    }

    pub fn reduce(&self, gathered: &[f32]) -> DagPotentials {
        let mut bos = vec![f32::NEG_INFINITY; self.edge_count];
        let mut unary = vec![0.0f32; self.edge_count];
        let mut eos = vec![f32::NEG_INFINITY; self.edge_count];
        for i in 0..self.edge_count {
            if self.bos_idx[i] >= 0 {
                bos[i] = gathered[self.bos_idx[i] as usize];
            } else if self.bos_idx[i] == -2 {
                bos[i] = 0.0;
            }
            if self.eos_idx[i] >= 0 {
                eos[i] = gathered[self.eos_idx[i] as usize];
            } else if self.eos_idx[i] == -2 {
                eos[i] = 0.0;
            }
            let (st_i, cnt) = self.unary_ranges[i];
            if cnt > 0 {
                unary[i] = gathered[st_i..st_i + cnt].iter().sum();
            }
        }
        let mut trans_score = vec![0.0f32; self.trans_idx.len()];
        for (idx, &qi) in self.trans_idx.iter().enumerate() {
            if qi >= 0 {
                trans_score[idx] = gathered[qi as usize];
            }
        }
        DagPotentials {
            bos,
            unary,
            eos,
            trans_from: self.trans_from.clone(),
            trans_to: self.trans_to.clone(),
            trans_score,
        }
    }
}

// ---------- Reverse DAG Trie Plan ----------

/// Complete tensor-level execution plan for 1-pass Reverse DAG-LM scoring.
#[derive(Debug, Clone)]
pub struct ReverseDagPlan {
    pub toks: Vec<i32>,
    pub pos: Vec<i32>,
    pub mask: Vec<f32>, // [T * T]
    pub q_rows: Vec<i32>,
    pub q_toks: Vec<i32>,
    edge_count: usize,
    bos_idx: Vec<i32>,
    eos_idx: Vec<i32>,
    unary_ranges: Vec<(usize, usize)>,
    trans_from: Vec<u32>,
    trans_to: Vec<u32>,
    trans_idx: Vec<i32>,
}

impl ReverseDagPlan {
    pub fn build(
        vocab: &Vocab,
        rev_bos: i32,
        edges: &[DagEdgeView],
        lattice_len: usize,
        pos_map: &[f64],
    ) -> Self {
        let eps = 1e-4f32;
        let e_count = edges.len();
        if e_count == 0 || lattice_len == 0 {
            return Self {
                toks: Vec::new(),
                pos: Vec::new(),
                mask: Vec::new(),
                q_rows: Vec::new(),
                q_toks: Vec::new(),
                edge_count: e_count,
                bos_idx: vec![-1; e_count],
                eos_idx: vec![-1; e_count],
                unary_ranges: vec![(0, 0); e_count],
                trans_from: Vec::new(),
                trans_to: Vec::new(),
                trans_idx: Vec::new(),
            };
        }

        let total_len = pos_map[lattice_len];
        let mut toks: Vec<i32> = vec![rev_bos];
        let mut pos: Vec<i32> = vec![0];
        let mut node_end: Vec<i32> = vec![-1];
        let mut node_parent: Vec<i32> = vec![-1];
        let mut node_owners = Vec::with_capacity(e_count * 2 + 1);
        node_owners.push(TrieOwners::default()); // reverse BOS
        let mut trie_map = FxHashMap::with_capacity_and_hasher(e_count * 2, Default::default());
        let mut path_nodes = Vec::with_capacity(e_count * 2);
        let mut offsets = Vec::with_capacity(e_count + 1);
        let mut by_start: Vec<Vec<usize>> = vec![Vec::new(); lattice_len + 1];

        for (i, edge) in edges.iter().enumerate() {
            offsets.push(path_nodes.len());
            if edge.lattice_start <= lattice_len {
                by_start[edge.lattice_start].push(i);
            }
            if edge.surface.is_empty() {
                continue;
            }
            let cm = edge.attn_marginal.max(eps);
            let log_cm = cm.ln();
            let base_pos = 1 + (total_len - pos_map[edge.lattice_end.min(lattice_len)]).max(0.0).round() as usize;
            let mut parent = 0i32;
            for (a, c) in edge.surface.chars().rev().enumerate() {
                let tok = vocab.id(c) as i32;
                let key = (edge.lattice_end, parent, tok);
                let node = *trie_map.entry(key).or_insert_with(|| {
                    let id = toks.len();
                    toks.push(tok);
                    pos.push((base_pos + a).min(1023) as i32);
                    node_end.push(edge.lattice_end as i32);
                    node_parent.push(parent);
                    node_owners.push(TrieOwners::default());
                    id
                });
                node_owners[node].add(edge.lattice_start, cm, log_cm);
                path_nodes.push(node);
                parent = node as i32;
            }
        }
        offsets.push(path_nodes.len());
        let edge_nodes = |i: usize| &path_nodes[offsets[i]..offsets[i + 1]];

        let t_len = toks.len();
        if t_len <= 1 {
            return Self {
                toks,
                pos,
                mask: Vec::new(),
                q_rows: Vec::new(),
                q_toks: Vec::new(),
                edge_count: e_count,
                bos_idx: vec![-1; e_count],
                eos_idx: vec![-1; e_count],
                unary_ranges: vec![(0, 0); e_count],
                trans_from: Vec::new(),
                trans_to: Vec::new(),
                trans_idx: Vec::new(),
            };
        }

        let mut mask = vec![f32::NEG_INFINITY; t_len * t_len];
        for r in 0..t_len {
            mask[r * t_len] = 0.0;
        }
        let mut nodes_by_end: Vec<Vec<usize>> = vec![Vec::new(); lattice_len + 1];
        for q in 1..t_len {
            let te = node_end[q] as usize;
            if te <= lattice_len {
                nodes_by_end[te].push(q);
            }
            let mut cur = q as i32;
            while cur > 0 {
                mask[q * t_len + cur as usize] = 0.0;
                cur = node_parent[cur as usize];
            }
        }
        for te in 0..=lattice_len {
            if nodes_by_end[te].is_empty() {
                continue;
            }
            for k in 1..t_len {
                if let Some(bias) = node_owners[k].bias(|start| start >= te) {
                    for &q in &nodes_by_end[te] {
                        mask[q * t_len + k] = bias;
                    }
                }
            }
        }

        let mut q_rows: Vec<i32> = Vec::new();
        let mut q_toks: Vec<i32> = Vec::new();
        let mut bos_idx = vec![-1i32; e_count];
        let mut eos_idx = vec![-1i32; e_count];
        let mut unary_ranges = vec![(0usize, 0usize); e_count];
        let mut trans_from: Vec<u32> = Vec::new();
        let mut trans_to: Vec<u32> = Vec::new();
        let mut trans_idx: Vec<i32> = Vec::new();

        for i in 0..e_count {
            let nodes = edge_nodes(i);
            if nodes.is_empty() {
                continue;
            }
            if edges[i].lattice_end == lattice_len {
                eos_idx[i] = q_rows.len() as i32;
                q_rows.push(0);
                q_toks.push(toks[nodes[0]]);
            }
            if nodes.len() > 1 {
                unary_ranges[i] = (q_rows.len(), nodes.len() - 1);
                for a in 1..nodes.len() {
                    q_rows.push(nodes[a - 1] as i32);
                    q_toks.push(toks[nodes[a]]);
                }
            }
            if edges[i].lattice_start == 0 {
                bos_idx[i] = q_rows.len() as i32;
                q_rows.push(*nodes.last().unwrap() as i32);
                q_toks.push(SEP as i32);
            }
        }
        for i in 0..e_count {
            let nodes = edge_nodes(i);
            if nodes.is_empty() || edges[i].lattice_end > lattice_len {
                continue;
            }
            let target_tok = toks[nodes[0]];
            for &j in &by_start[edges[i].lattice_end] {
                if let Some(&last_j) = edge_nodes(j).last() {
                    trans_from.push(i as u32);
                    trans_to.push(j as u32);
                    trans_idx.push(q_rows.len() as i32);
                    q_rows.push(last_j as i32);
                    q_toks.push(target_tok);
                }
            }
        }

        Self {
            toks,
            pos,
            mask,
            q_rows,
            q_toks,
            edge_count: e_count,
            bos_idx,
            eos_idx,
            unary_ranges,
            trans_from,
            trans_to,
            trans_idx,
        }
    }

    pub fn reduce(&self, gathered: &[f32]) -> DagPotentials {
        let mut bos = vec![f32::NEG_INFINITY; self.edge_count];
        let mut unary = vec![0.0f32; self.edge_count];
        let mut eos = vec![f32::NEG_INFINITY; self.edge_count];
        for i in 0..self.edge_count {
            if self.bos_idx[i] >= 0 {
                bos[i] = gathered[self.bos_idx[i] as usize];
            }
            if self.eos_idx[i] >= 0 {
                eos[i] = gathered[self.eos_idx[i] as usize];
            }
            let (st_i, cnt) = self.unary_ranges[i];
            if cnt > 0 {
                unary[i] = gathered[st_i..st_i + cnt].iter().sum();
            }
        }
        let trans_score: Vec<f32> = self.trans_idx.iter().map(|&qi| gathered[qi as usize]).collect();
        DagPotentials {
            bos,
            unary,
            eos,
            trans_from: self.trans_from.clone(),
            trans_to: self.trans_to.clone(),
            trans_score,
        }
    }
}

// ---------- Exact Verification Plans ----------

/// Batched exact forward plan: `log p(candidate <eos> | <bos> context <sep>)`.
#[derive(Debug, Clone)]
pub struct ExactForwardPlan {
    pub ctx_slice: String,
    pub prefix_ids: Vec<i32>,
    pub n_cands: usize,
    pub max_c: usize,
    pub targets: Vec<i32>, // [n_cands, max_c]
    pub keep: Vec<f32>,    // [n_cands, max_c]
}

impl ExactForwardPlan {
    pub fn build(vocab: &Vocab, context: &str, max_context: usize, candidates: &[&str]) -> Self {
        let (ctx_slice, prefix_ids) = encode_forward_prefix(vocab, context, max_context);
        let n_cands = candidates.len();
        let max_c = candidates.iter().map(|c| c.chars().count() + 1).max().unwrap_or(0);
        let mut targets = vec![PAD as i32; n_cands * max_c];
        let mut keep = vec![0.0f32; n_cands * max_c];
        for (r, cand) in candidates.iter().enumerate() {
            for (t, tok) in vocab.encode(cand).chain([EOS]).enumerate() {
                targets[r * max_c + t] = tok as i32;
                keep[r * max_c + t] = 1.0;
            }
        }
        Self {
            ctx_slice,
            prefix_ids,
            n_cands,
            max_c,
            targets,
            keep,
        }
    }
}

/// Batched exact reverse + Bayesian context likelihood plan:
/// `[rev_bos] + rev(cand) + [<sep>] (+ rev(ctx) + [<eos>])`.
#[derive(Debug, Clone)]
pub struct ExactReversePlan {
    pub n_cands: usize,
    pub seq_len: usize,
    pub inputs: Vec<i32>,   // [n_cands, seq_len]
    pub targets: Vec<i32>,  // [n_cands, seq_len]
    pub out_mask: Vec<f32>, // [n_cands, seq_len]
    pub ctx_mask: Vec<f32>, // [n_cands, seq_len]
}

impl ExactReversePlan {
    pub fn build(
        vocab: &Vocab,
        context: &str,
        rev_max_context: usize,
        rev_bos: i32,
        candidates: &[&str],
    ) -> Self {
        let ctx_rev: Vec<i32> = if rev_max_context > 0 && !context.is_empty() {
            tail_context(context, rev_max_context)
                .chars()
                .rev()
                .map(|c| vocab.id(c) as i32)
                .collect()
        } else {
            Vec::new()
        };
        let n_cands = candidates.len();
        let ctx_len = if ctx_rev.is_empty() { 0 } else { ctx_rev.len() + 1 };
        let seq_len = candidates.iter().map(|c| c.chars().count() + 1 + ctx_len).max().unwrap_or(0);
        let mut inputs = vec![PAD as i32; n_cands * seq_len];
        let mut targets = vec![PAD as i32; n_cands * seq_len];
        let mut out_mask = vec![0.0f32; n_cands * seq_len];
        let mut ctx_mask = vec![0.0f32; n_cands * seq_len];
        for (r, cand) in candidates.iter().enumerate() {
            let start = r * seq_len;
            let mut end = start;
            for tok in cand.chars().rev().map(|c| vocab.id(c)).chain([SEP]) {
                targets[end] = tok as i32;
                end += 1;
            }
            out_mask[start..end].fill(1.0);
            if ctx_len > 0 {
                targets[end..end + ctx_rev.len()].copy_from_slice(&ctx_rev);
                targets[end + ctx_rev.len()] = EOS as i32;
                ctx_mask[end..end + ctx_len].fill(1.0);
                end += ctx_len;
            }
            inputs[start] = rev_bos;
            inputs[start + 1..end].copy_from_slice(&targets[start..end - 1]);
        }
        Self {
            n_cands,
            seq_len,
            inputs,
            targets,
            out_mask,
            ctx_mask,
        }
    }
}

// ---------- Thin Neural-Network Backend Trait & Unified 3-Tier Orchestrator ----------

/// Minimal neural-network executor trait for CharLM (implemented by MLX Swift via C callbacks and by `mitsume-ggml`).
pub trait LmBackend {
    fn max_context(&self) -> usize;
    fn rev_max_context(&self) -> usize;
    fn rev_bos(&self) -> i32;
    fn has_reverse(&self) -> bool;

    /// Evaluates Forward DAG plan and returns gathered log-probabilities `[plan.q_rows.len()]`.
    fn eval_dag_forward(&mut self, plan: &ForwardDagPlan) -> std::result::Result<Vec<f32>, String>;

    /// Evaluates Reverse DAG plan and returns gathered log-probabilities `[plan.q_rows.len()]`.
    fn eval_dag_reverse(&mut self, plan: &ReverseDagPlan) -> std::result::Result<Vec<f32>, String>;

    /// Evaluates Exact Forward plan and returns per-candidate total log-probabilities `[plan.n_cands]`.
    fn eval_exact_forward(&mut self, plan: &ExactForwardPlan) -> std::result::Result<Vec<f32>, String>;

    /// Evaluates Exact Reverse plan and returns `(rev_out [n_cands], rev_ctx [n_cands])`.
    fn eval_exact_reverse(&mut self, plan: &ExactReversePlan) -> std::result::Result<(Vec<f32>, Vec<f32>), String>;
}

/// Output of unified 3-Tier CharLM fusion.
#[derive(Debug, Clone)]
pub struct ThreeTierOutput {
    pub candidates: Vec<Candidate>,
    /// Mapping from each index in `candidates` to its index in `Conversion::candidates()` (for segment editing after
    /// Tier-3 reranking). `None` means identity (`i -> i`).
    pub order: Option<Vec<usize>>,
    /// Number of candidates rescored by exact verification; they are emitted before unverified candidates.
    pub exact_count: usize,
    /// For each candidate in `Conversion::candidates()`, whether `score` is the fused DAG-LM score measured for
    /// that candidate's own path. Injected substitutions and preserved English/user fallback entries use inherited
    /// or ordering placeholder scores, so their entries are false.
    pub fused_score_measured: Vec<bool>,
    pub fwd_time: Duration,
    pub rev_time: Duration,
    pub fuse_time: Duration,
}

/// Runs the exact 3-Tier Bidirectional CharLM pipeline over an opened `Conversion`:
/// - Early-Exit on single-path / high-confidence DAGs
/// - Tier 1: Forward DAG-LM + Exact Semi-Markov CRF Fusion (`rev_gate`)
/// - Tier 2: Selective Reverse DAG-LM + Bidirectional Fusion (`verify_gate`)
/// - Tier 3: Dynamic-Finalist Exact Bidirectional Verification (`finalist_gap`, `prior_weight`, `rc`)
pub fn run_three_tier<B: Backend, L: LmBackend>(
    engine: &Engine<B>,
    conv: &mut Conversion,
    context: &str,
    limit: usize,
    cfg: ThreeTierConfig,
    cache: &mut ForwardDagCache,
    lm: &mut L,
) -> Result<ThreeTierOutput> {
    if conv.candidates().is_empty() {
        return Ok(ThreeTierOutput {
            candidates: Vec::new(),
            order: None,
            exact_count: 0,
            fused_score_measured: Vec::new(),
            fwd_time: Duration::ZERO,
            rev_time: Duration::ZERO,
            fuse_time: Duration::ZERO,
        });
    }

    let lattice_len = conv.lattice_len();
    let mut dag_edges: Vec<DagEdgeView> = match conv.pruned_dag() {
        Some(dag) => dag
            .edges
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                let (ls, le, surf) = conv.lattice_edge_info(e);
                DagEdgeView {
                    lattice_start: ls,
                    lattice_end: le,
                    surface: surf.to_string(),
                    attn_marginal: dag.attn_marginals[i],
                }
            })
            .collect(),
        None => Vec::new(),
    };

    if dag_edges.is_empty() || lattice_len == 0 || can_early_exit(&dag_edges, lattice_len) {
        let mut cands = conv.candidates().to_vec();
        cands.truncate(limit);
        return Ok(ThreeTierOutput {
            candidates: cands,
            order: None,
            exact_count: 0,
            fused_score_measured: vec![false; conv.candidates().len()],
            fwd_time: Duration::ZERO,
            rev_time: Duration::ZERO,
            fuse_time: Duration::ZERO,
        });
    }

    let mut fwd_time = Duration::ZERO;
    let mut rev_time = Duration::ZERO;
    let mut fuse_time = Duration::ZERO;
    let vocab = engine.vocab();

    // Lossless stateless unanimous-bridge prefix promotion:
    // If the leading span [0..cut_pos) of the pruned DAG is a single unique path (cover == 1 everywhere),
    // promote its surface into effective_context so Forward DAG, Reverse DAG, and Tier-3 skip it completely.
    let (bridge_cut, bridge_surface, bridge_chain) = find_unanimous_bridge_prefix(&dag_edges, lattice_len);
    let eff_context_owned: String;
    let eff_context: &str;
    let full_edge_count = dag_edges.len();
    let mut sub_to_full: Vec<usize> = Vec::new();
    let (active_edges, active_len): (&[DagEdgeView], usize) = if bridge_cut > 0 && bridge_cut < lattice_len {
        eff_context_owned = format!("{context}{bridge_surface}");
        eff_context = &eff_context_owned;
        sub_to_full.reserve(dag_edges.len());
        let mut index = 0;
        dag_edges.retain_mut(|e| {
            let keep = e.lattice_start >= bridge_cut && e.lattice_end <= lattice_len;
            if keep {
                e.lattice_start -= bridge_cut;
                e.lattice_end -= bridge_cut;
                sub_to_full.push(index);
            }
            index += 1;
            keep
        });
        (&dag_edges, lattice_len - bridge_cut)
    } else {
        eff_context = context;
        (&dag_edges, lattice_len)
    };

    let lift_potentials = |sub_pot: &DagPotentials| -> DagPotentials {
        let mut full = DagPotentials::empty(full_edge_count);
        if let Some(&first_b) = bridge_chain.first() {
            full.bos[first_b] = 0.0;
        }
        for w in bridge_chain.windows(2) {
            full.trans_from.push(w[0] as u32);
            full.trans_to.push(w[1] as u32);
            full.trans_score.push(0.0);
        }
        let last_b = *bridge_chain.last().unwrap() as u32;
        for (si, &fi) in sub_to_full.iter().enumerate() {
            full.unary[fi] = sub_pot.unary[si];
            full.eos[fi] = sub_pot.eos[si];
            if active_edges[si].lattice_start == 0 && sub_pot.bos[si].is_finite() {
                full.trans_from.push(last_b);
                full.trans_to.push(fi as u32);
                full.trans_score.push(sub_pot.bos[si]);
            }
        }
        for idx in 0..sub_pot.trans_from.len() {
            full.trans_from.push(sub_to_full[sub_pot.trans_from[idx] as usize] as u32);
            full.trans_to.push(sub_to_full[sub_pot.trans_to[idx] as usize] as u32);
            full.trans_score.push(sub_pot.trans_score[idx]);
        }
        full
    };

    let pos_map = expected_positions(active_edges, active_len);

    // Tier 1: Forward DAG-LM
    let t0 = Instant::now();
    let fplan = ForwardDagPlan::build(vocab, eff_context, lm.max_context(), active_edges, active_len, &pos_map, cache);
    let fgathered = if fplan.dag_toks.is_empty() {
        Vec::new()
    } else {
        lm.eval_dag_forward(&fplan).map_err(crate::Error::Backend)?
    };
    let mut sub_pot = if fplan.dag_toks.is_empty() {
        DagPotentials::empty(active_edges.len())
    } else {
        fplan.reduce(&fgathered)
    };
    fwd_time += t0.elapsed();

    // Keep short-sentence K-best narrow and reserve the bounded exact-verification pool for
    // full-lattice substitutions below. Long multi-clause sentences keep the established wider
    // finalist pool: their independent uncertain spans starve a narrow beam before substitution
    // generation ever sees the right spelling.
    // - When there is no left context (`eff_context.is_empty()`), Forward LM scores the sentence start blind, so we
    //   slightly elevate Reverse LM weight to `max(cfg.rw, 0.55)` for balanced bidirectional disambiguation.
    let is_long = active_len >= 20;
    let eff_max_finalists = if is_long { cfg.max_finalists.max(12) } else { cfg.max_finalists };
    let verification_finalists = eff_max_finalists.max(VERIFICATION_FINALISTS);
    let eff_finalist_gap = if is_long { cfg.finalist_gap.max(8.0) } else { cfg.finalist_gap };
    let eff_rw: f32 = if eff_context.is_empty() && cfg.rw > 0.0 {
        cfg.rw.max(0.55)
    } else {
        cfg.rw
    };

    let k_fuse = limit.max(eff_max_finalists.max(5));
    let has_rev = lm.has_reverse() && eff_rw != 0.0;
    let has_exact = cfg.verify_gate > 0.0;

    let run_fuse = |conv: &mut Conversion, pot: &DagPotentials, fuse_time: &mut Duration| -> Result<(Vec<Candidate>, Vec<bool>)> {
        let lifted = (bridge_cut > 0 && bridge_cut < lattice_len).then(|| lift_potentials(pot));
        let pot = lifted.as_ref().unwrap_or(pot);
        let tf = Instant::now();
        let res = engine.fuse_dag_lm_with_provenance(
            conv,
            &pot.bos,
            &pot.unary,
            &pot.eos,
            &pot.trans_from,
            &pot.trans_to,
            &pot.trans_score,
            cfg.pruner_weight,
            k_fuse,
        )?;
        *fuse_time += tf.elapsed();
        Ok(res)
    };

    let run_tier3 = |conv: &mut Conversion,
                     mut bi_fused: Vec<Candidate>,
                     mut fused_score_measured: Vec<bool>,
                     fwd_time: &mut Duration,
                     rev_time: &mut Duration,
                     lm: &mut L|
     -> Result<(Vec<Candidate>, Option<Vec<usize>>, usize, Vec<bool>)> {
        if bi_fused.len() < 2 || bi_fused[0].user {
            bi_fused.truncate(limit);
            return Ok((bi_fused, None, 0, fused_score_measured));
        }
        let cap_n = bi_fused.len().min(eff_max_finalists.max(2));
        let top_score = bi_fused[0].score;
        let mut n = 2usize;
        while n < cap_n && (top_score - bi_fused[n].score) <= eff_finalist_gap {
            n += 1;
        }
        // Candidate-reach augmentation: exact verification cannot choose a spelling that K-best never reaches,
        // and pruning can be overconfident on dense homophone spans. Build a bounded pool of full-lattice
        // substitutions around the best fused path: same-span homophones plus binary resegmentations of a span
        // (for example a long noun hiding particle+noun or compound+noun boundaries). Rank those substitutions
        // by the exact semi-Markov CRF score of the whole resulting sentence, then verify the best of them with
        // the character LM. This relaxes pruning only where verification can still reject the alternative.
        if !bi_fused[0].path.is_empty() {
            let top_path = &bi_fused[0].path;
            let top_crf = engine.crf_path_score(conv, top_path);
            let lattice_len = conv.lattice_len();
            let edge_count = conv.lattice_edge_count();
            let mut by_start: Vec<Vec<(usize, u32)>> = vec![Vec::new(); lattice_len + 1];
            for edge in 0..edge_count as u32 {
                let (s, e, _) = conv.lattice_edge_info(edge);
                if s <= lattice_len && e <= lattice_len {
                    by_start[s].push((e, edge));
                }
            }

            fn substituted_path(top_path: &[u32], replacements: &[(usize, Vec<u32>)]) -> Vec<u32> {
                let mut p = top_path.to_vec();
                let mut ordered: Vec<(usize, &[u32])> = replacements
                    .iter()
                    .map(|(at, repl)| (*at, repl.as_slice()))
                    .collect();
                ordered.sort_by(|a, b| b.0.cmp(&a.0));
                for (at, repl) in ordered {
                    p.splice(at..=at, repl.iter().copied());
                }
                p
            }

            fn valid_injected_path(conv: &Conversion, p: &[u32]) -> bool {
                if conv.words().is_some_and(|words| {
                    p.windows(2)
                        .any(|pair| words[pair[0] as usize] && words[pair[1] as usize])
                }) {
                    return false;
                }
                !conv.path_needs_bracket_rewrite(p)
            }

            fn inject_path(
                conv: &Conversion,
                existing: &FxHashMap<String, Candidate>,
                already_verified: &std::collections::HashSet<String>,
                seen: &mut std::collections::HashSet<String>,
                injected: &mut Vec<Candidate>,
                top_score: f32,
                p: Vec<u32>,
            ) {
                if !valid_injected_path(conv, &p) {
                    return;
                }
                let mut txt = String::new();
                for &e in &p {
                    txt.push_str(conv.lattice_edge_info(e).2);
                }
                if already_verified.contains(&txt) {
                    return;
                }
                if seen.insert(txt.clone()) {
                    let has_user_edge = p
                        .iter()
                        .any(|&e| conv.user_edges().get(e as usize).copied().unwrap_or(false));
                    let has_word_edge = conv.words().is_some_and(|words| {
                        p.iter().any(|&e| words.get(e as usize).copied().unwrap_or(false))
                    });
                    let mut candidate = existing.get(&txt).cloned().unwrap_or(Candidate {
                        text: txt,
                        score: top_score - 1.0,
                        path: Vec::new(),
                        user: false,
                        english: false,
                        partial: false,
                        sign: false,
                    });
                    candidate.user |= has_user_edge;
                    candidate.english |= has_word_edge;
                    candidate.path = p;
                    injected.push(candidate);
                }
            }

            let mut span_options: Vec<(usize, Vec<(f32, Vec<u32>)>)> = Vec::new();
            for (p_idx, &best_e) in top_path.iter().enumerate() {
                let (bs, be, best_surface) = conv.lattice_edge_info(best_e);
                if bs >= be || be > lattice_len {
                    continue;
                }
                // One-kana particles attract endless bogus homophones; pruning already refuses to expand them.
                if be - bs == 1
                    && best_surface
                        .chars()
                        .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
                {
                    continue;
                }
                let mut substitutions: Vec<(f32, Vec<u32>)> = Vec::new();

                // Same-span homophones. Exact verification only needs a shallow backup pool for
                // spellings crowded out of K-best; deep dense-span expansion in the pruned DAG is
                // too expensive in live conversion.
                let mut homophones: Vec<(f32, u32)> = Vec::new();
                for &(end, edge) in &by_start[bs] {
                    if end == be && edge != best_e {
                        homophones.push((conv.lattice_edge_score(edge), edge));
                    }
                }
                homophones.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                homophones.truncate(HOMOPHONE_SUBSTITUTIONS);
                for (_, edge) in homophones {
                    let score = engine.crf_substituted_edge_score(
                        conv,
                        top_crf,
                        top_path,
                        p_idx,
                        &[edge],
                    );
                    if top_crf - score <= SUBSTITUTION_CRF_GAP {
                        substitutions.push((score, vec![edge]));
                    }
                }

                // Binary resegmentations. Long homophone spans often conceal a productive two-part boundary;
                // keep only the locally plausible few before scoring them as whole sentences.
                if be - bs >= 2 {
                    let mut splits: Vec<(f32, Vec<u32>)> = Vec::new();
                    for cut in (bs + 1)..be {
                        for &(a_end, a) in &by_start[bs] {
                            if a_end != cut {
                                continue;
                            }
                            for &(b_end, b) in &by_start[cut] {
                                if b_end == be {
                                    let local =
                                        conv.lattice_edge_score(a) + conv.lattice_edge_score(b);
                                    splits.push((local, vec![a, b]));
                                }
                            }
                        }
                    }
                    splits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    splits.truncate(BINARY_SPLIT_SUBSTITUTIONS);
                    for (_, repl) in splits {
                        let score = engine.crf_substituted_edge_score(
                            conv,
                            top_crf,
                            top_path,
                            p_idx,
                            &repl,
                        );
                        // Resegmentations pay a structural CRF penalty even when contextually right,
                        // so they get a wider allowance than same-span homophones; wholly implausible
                        // splits still stay out of the small exact-verification reserve.
                        if top_crf - score <= SUBSTITUTION_CRF_GAP * 2.0 {
                            substitutions.push((score, repl));
                        }
                    }
                }

                substitutions.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                if !substitutions.is_empty() {
                    span_options.push((p_idx, substitutions));
                }
            }

            if !span_options.is_empty() {
                // A wide long-sentence K-best can otherwise consume the bounded exact-verification
                // pool, leaving no room for the reach this pass exists to add. Keep the pool capped at
                // `verification_finalists`, but reserve a small part of it when substitutions are available.
                let fused_n = n;
                let already_verified: std::collections::HashSet<String> =
                    bi_fused[..fused_n].iter().map(|c| c.text.clone()).collect();
                n = n.min(verification_finalists.saturating_sub(SUBSTITUTION_RESERVE).max(2));
                let mut seen: std::collections::HashSet<String> =
                    bi_fused[..n].iter().map(|c| c.text.clone()).collect();
                let existing: FxHashMap<String, Candidate> = bi_fused
                    .iter()
                    .map(|c| (c.text.clone(), c.clone()))
                    .collect();
                let mut injected: Vec<Candidate> = Vec::new();
                let budget = verification_finalists
                    .saturating_sub(n)
                    .min(SUBSTITUTION_RESERVE);

                span_options.sort_by(|a, b| b.1[0].0.total_cmp(&a.1[0].0));
                span_options.truncate(SUBSTITUTION_SPANS);

                // Single substitutions first, globally by whole-sentence CRF score: one wrong span is the common
                // case, and this keeps backup homophones and competing segmentations in contention
                // without a per-span quota.
                let mut all: Vec<(f32, usize, Vec<u32>)> = Vec::new();
                for (p_idx, substitutions) in &span_options {
                    for (score, repl) in substitutions {
                        all.push((*score, *p_idx, repl.clone()));
                    }
                }
                all.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                for (_, p_idx, repl) in all {
                    if injected.len() >= budget {
                        break;
                    }
                    let p = substituted_path(top_path, &[(p_idx, repl)]);
                    inject_path(conv, &existing, &already_verified, &mut seen, &mut injected, top_score, p);
                }

                // Only after the single substitutions, combine the best alternative of independent uncertain spans.
                let m = span_options.len();
                for mask in 1usize..(1usize << m) {
                    if injected.len() >= budget {
                        break;
                    }
                    if mask.count_ones() < 2 {
                        continue;
                    }
                    let mut replacements = Vec::new();
                    for bit in 0..m {
                        if (mask & (1 << bit)) != 0 {
                            replacements
                                .push((span_options[bit].0, span_options[bit].1[0].1.clone()));
                        }
                    }
                    let p = substituted_path(top_path, &replacements);
                    inject_path(conv, &existing, &already_verified, &mut seen, &mut injected, top_score, p);
                }

                if !injected.is_empty() {
                    // K-best spellings past the finalists move down, and no spelling appears twice.
                    // If fewer substitutions survive validation than the reserve, refill the exact
                    // pool with the next fused spellings rather than leaving verification slots empty.
                    let tail = bi_fused.split_off(n);
                    let tail_measured = fused_score_measured.split_off(n);
                    let mut kept_tail = Vec::with_capacity(tail.len());
                    let mut kept_tail_measured = Vec::with_capacity(tail.len());
                    for (candidate, measured) in tail.into_iter().zip(tail_measured) {
                        if !seen.contains(&candidate.text) {
                            kept_tail.push(candidate);
                            kept_tail_measured.push(measured);
                        }
                    }
                    let refill = verification_finalists
                        .saturating_sub(n + injected.len())
                        .min(fused_n - n)
                        .min(kept_tail.len());
                    let refill_measured: Vec<_> = kept_tail_measured.drain(..refill).collect();
                    let refill: Vec<_> = kept_tail.drain(..refill).collect();
                    let injected_len = injected.len();
                    bi_fused.extend(injected);
                    fused_score_measured.extend(std::iter::repeat(false).take(injected_len));
                    bi_fused.extend(refill);
                    fused_score_measured.extend(refill_measured);
                    n = bi_fused.len();
                    bi_fused.extend(kept_tail);
                    fused_score_measured.extend(kept_tail_measured);
                    // They are the conversion's candidates too: the caller splits and edits them by `order`.
                    conv.set_candidates(bi_fused.clone());
                } else {
                    n = fused_n;
                }
            }
        }
        let all_have_bridge = !bridge_surface.is_empty()
            && bi_fused[..n].iter().all(|c| c.text.starts_with(bridge_surface.as_str()));
        let (t3_ctx, texts): (&str, Vec<&str>) = if all_have_bridge {
            let strip = bridge_surface.len();
            (eff_context, bi_fused[..n].iter().map(|c| &c.text[strip..]).collect())
        } else {
            (context, bi_fused[..n].iter().map(|c| c.text.as_str()).collect())
        };

        let tef = Instant::now();
        let ef_plan = ExactForwardPlan::build(vocab, t3_ctx, lm.max_context(), &texts);
        let fwd_lp = lm.eval_exact_forward(&ef_plan).map_err(crate::Error::Backend)?;
        *fwd_time += tef.elapsed();

        let mut rev_out = vec![0.0f32; n];
        let mut rev_ctx = vec![0.0f32; n];
        if lm.has_reverse() && (eff_rw != 0.0 || cfg.rc != 0.0) {
            let ter = Instant::now();
            let er_plan = ExactReversePlan::build(vocab, t3_ctx, lm.rev_max_context(), lm.rev_bos(), &texts);
            if er_plan.seq_len > 0 {
                let (ro, rc) = lm.eval_exact_reverse(&er_plan).map_err(crate::Error::Backend)?;
                rev_out = ro;
                rev_ctx = rc;
            }
            *rev_time += ter.elapsed();
        }

        let base_prior = bi_fused[0].score;
        let mut scored: Vec<(usize, f32)> = (0..n)
            .map(|i| {
                let preserved = engine.path_preserved_bonus(conv, &bi_fused[i].path);
                let (prior_term, bonus_restore) = if let Some(epw) = cfg.exact_pruner_weight {
                    let pt = if epw == 0.0 || bi_fused[i].path.is_empty() {
                        0.0
                    } else {
                        epw * engine.crf_path_score(conv, &bi_fused[i].path)
                    };
                    (pt, (1.0 - epw).max(0.0) * preserved)
                } else {
                    (cfg.prior_weight * (bi_fused[i].score - base_prior), (1.0 - cfg.prior_weight).max(0.0) * preserved)
                };
                let sc = fwd_lp[i] + eff_rw * rev_out[i] + cfg.rc * rev_ctx[i] + prior_term + bonus_restore;
                (i, sc)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut out = Vec::with_capacity(bi_fused.len());
        let mut order = Vec::with_capacity(bi_fused.len());
        for (idx, sc) in scored {
            let mut c = bi_fused[idx].clone();
            c.score = sc;
            out.push(c);
            order.push(idx);
        }
        if bi_fused.len() > n {
            let floor = out.last().map_or(0.0, |c| c.score) - 1.0;
            for (off, rem) in bi_fused[n..].iter().enumerate() {
                let mut c = rem.clone();
                c.score = floor - off as f32 * 0.01;
                out.push(c);
                order.push(n + off);
            }
        }
        out.truncate(limit);
        order.truncate(limit);
        let exact_count = n.min(out.len());
        Ok((out, Some(order), exact_count, fused_score_measured))
    };

    let (candidates, order, exact_count, fused_score_measured) = if has_rev && cfg.rev_gate.is_finite() {
        let (fwd_fused, fwd_measured) = run_fuse(conv, &sub_pot, &mut fuse_time)?;
        let fwd_margin = if fwd_fused.len() >= 2 {
            fwd_fused[0].score - fwd_fused[1].score
        } else {
            f32::INFINITY
        };
        if fwd_margin < cfg.rev_gate {
            // Tier 2: Reverse DAG-LM
            let tr = Instant::now();
            let rplan = ReverseDagPlan::build(vocab, lm.rev_bos(), active_edges, active_len, &pos_map);
            let rpot = if rplan.toks.len() <= 1 {
                DagPotentials::empty(active_edges.len())
            } else {
                let rgathered = lm.eval_dag_reverse(&rplan).map_err(crate::Error::Backend)?;
                rplan.reduce(&rgathered)
            };
            rev_time += tr.elapsed();
            sub_pot.add_reverse(&rpot, eff_rw);

            let (bi_fused, bi_measured) = run_fuse(conv, &sub_pot, &mut fuse_time)?;
            let bi_margin = if bi_fused.len() >= 2 {
                bi_fused[0].score - bi_fused[1].score
            } else {
                f32::INFINITY
            };
            if has_exact && bi_margin < cfg.verify_gate {
                run_tier3(conv, bi_fused, bi_measured, &mut fwd_time, &mut rev_time, lm)?
            } else {
                let mut out = bi_fused;
                out.truncate(limit);
                (out, None, 0, bi_measured)
            }
        } else {
            let mut out = fwd_fused;
            out.truncate(limit);
            (out, None, 0, fwd_measured)
        }
    } else {
        if has_rev {
            let tr = Instant::now();
            let rplan = ReverseDagPlan::build(vocab, lm.rev_bos(), active_edges, active_len, &pos_map);
            let rpot = if rplan.toks.len() <= 1 {
                DagPotentials::empty(active_edges.len())
            } else {
                let rgathered = lm.eval_dag_reverse(&rplan).map_err(crate::Error::Backend)?;
                rplan.reduce(&rgathered)
            };
            rev_time += tr.elapsed();
            sub_pot.add_reverse(&rpot, eff_rw);
        }
        let (bi_fused, bi_measured) = run_fuse(conv, &sub_pot, &mut fuse_time)?;
        let bi_margin = if bi_fused.len() >= 2 {
            bi_fused[0].score - bi_fused[1].score
        } else {
            f32::INFINITY
        };
        if has_exact && bi_margin < cfg.verify_gate {
            run_tier3(conv, bi_fused, bi_measured, &mut fwd_time, &mut rev_time, lm)?
        } else {
            let mut out = bi_fused;
            out.truncate(limit);
            (out, None, 0, bi_measured)
        }
    };

    Ok(ThreeTierOutput {
        candidates,
        order,
        exact_count,
        fused_score_measured,
        fwd_time,
        rev_time,
        fuse_time,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::{for_tests, Dictionary};
    use crate::engine::EngineConfig;
    use crate::features::{Inputs, EDGE_FEATURES};
    use crate::lexicon::{Lexicon, KIND_DICT};

    /// Dictionary words score their length less 1 (less 0.5 per rank), other edges -1; no transitions.
    struct FakePruner;

    impl Backend for FakePruner {
        fn rank(&self) -> usize {
            1
        }
        fn bos(&self) -> &[f32] {
            &[0.0]
        }
        fn eos(&self) -> &[f32] {
            &[0.0]
        }
        fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32])
            -> std::result::Result<(), String> {
            for (e, f) in inputs.feats.iter().enumerate() {
                let [start, end, kinds, rank, ..]: [i32; EDGE_FEATURES] = *f;
                phi[e] = if kinds as u8 & KIND_DICT != 0 { (end - start) as f32 - 1.0 - 0.5 * rank as f32 } else { -1.0 };
            }
            left.fill(0.0);
            right.fill(0.0);
            Ok(())
        }
    }

    /// Over the DAG, a bigram model under which 漢字 goes with 変換 and 感じ with 返還 only, and kana are unlikely; on
    /// whole candidates, one that likes 感じ変換 best.
    struct FakeLm {
        vocab: Vocab,
    }

    impl LmBackend for FakeLm {
        fn max_context(&self) -> usize {
            120
        }
        fn rev_max_context(&self) -> usize {
            0
        }
        fn rev_bos(&self) -> i32 {
            0
        }
        fn has_reverse(&self) -> bool {
            false
        }
        fn eval_dag_forward(&mut self, plan: &ForwardDagPlan) -> std::result::Result<Vec<f32>, String> {
            let id = |c: char| self.vocab.id(c) as i32;
            let score = |row: i32, next: i32| {
                let previous = if row == 0 { -1 } else { plan.dag_toks[row as usize - 1] };
                let apart = [(id('字'), id('返')), (id('じ'), id('変'))].contains(&(previous, next));
                let word = next == EOS as i32 || "漢字感変換返還".chars().any(|c| id(c) == next)
                    || (previous, next) == (id('感'), id('じ'));
                if apart || !word { -20.0 } else { 0.0 }
            };
            Ok(plan.q_rows.iter().zip(&plan.q_toks).map(|(&row, &next)| score(row, next)).collect())
        }
        fn eval_dag_reverse(&mut self, _plan: &ReverseDagPlan) -> std::result::Result<Vec<f32>, String> {
            unreachable!()
        }
        fn eval_exact_forward(&mut self, plan: &ExactForwardPlan) -> std::result::Result<Vec<f32>, String> {
            let liked = ['じ', '変'].map(|c| self.vocab.id(c) as i32);
            Ok(plan.targets.chunks(plan.max_c).map(|c| 10.0 * c.windows(2).filter(|w| *w == liked).count() as f32).collect())
        }
        fn eval_exact_reverse(&mut self, _plan: &ExactReversePlan) -> std::result::Result<(Vec<f32>, Vec<f32>), String> {
            unreachable!()
        }
    }

    /// The spellings a long reading's exact verification puts together itself (here 感じ変換, which the K-best leaves
    /// far behind) are the conversion's like the others: each candidate splits into segments that spell it, and none
    /// is there twice.
    #[test]
    fn every_candidate_of_a_long_reading_splits_into_its_own_segments() {
        let entries: &[(&str, &[(&str, i32)])] =
            &[("かんじ", &[("漢字", 1000), ("感じ", 2000)]), ("へんかん", &[("変換", 1000), ("返還", 2000)])];
        let vocab = || Vocab::from_chars(&"かんじへ漢字感変換返還缶事".chars().map(String::from).collect::<Vec<_>>());
        let lexicon = Lexicon::new(Dictionary::from_bytes(for_tests(entries)).unwrap());
        let mut engine = Engine::new(lexicon, vocab(), FakePruner, EngineConfig::default()).unwrap();
        for limit in [5, 20, 1000] {
            let mut conversion = engine.open("", &"かんじへんかん".repeat(3), limit).unwrap();
            let fused = run_three_tier(&engine, &mut conversion, "", limit, ThreeTierConfig::default(),
                                       &mut ForwardDagCache::default(), &mut FakeLm { vocab: vocab() }).unwrap();
            assert!(fused.candidates[0].text.contains("感じ変換"), "{:?}", fused.candidates[0].text);
            assert!(fused.exact_count <= fused.candidates.len(), "limit {limit}: exact count past returned candidates");
            assert_eq!(fused.fused_score_measured.len(), conversion.candidates().len(), "limit {limit}");
            let texts: std::collections::HashSet<&str> = fused.candidates.iter().map(|c| c.text.as_str()).collect();
            assert_eq!(texts.len(), fused.candidates.len(), "limit {limit}: a spelling is there twice");
            for (i, candidate) in fused.candidates.iter().enumerate() {
                let index = fused.order.as_ref().map_or(i, |order| order[i]);
                let segments = conversion.candidate_segments(index)
                    .unwrap_or_else(|e| panic!("limit {limit}, candidate {i} of {}: {e}", fused.candidates.len()));
                let spelled: String = segments.iter().map(|s| conversion.text(&s.edges)).collect();
                assert_eq!(spelled, candidate.text, "limit {limit}, candidate {i}");
            }
        }
    }

    #[test]
    fn early_exit_and_expected_positions() {
        let single = vec![
            DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "漢字".into(), attn_marginal: 0.99 },
            DagEdgeView { lattice_start: 2, lattice_end: 4, surface: "変換".into(), attn_marginal: 0.99 },
        ];
        assert!(can_early_exit(&single, 4));
        let pos = expected_positions(&single, 4);
        assert_eq!(pos, vec![0.0, 1.0, 2.0, 3.0, 4.0]);

        let competing = vec![
            DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "漢字".into(), attn_marginal: 0.995 },
            DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "感じ".into(), attn_marginal: 0.005 },
        ];
        assert!(!can_early_exit(&competing, 2));
    }

    #[test]
    fn forward_and_reverse_plans_merge_prefix_trie() {
        let chars: Vec<String> = "かんじ漢字感缶".chars().map(String::from).collect();
        let vocab = Vocab::from_chars(&chars);
        let edges = vec![
            DagEdgeView { lattice_start: 0, lattice_end: 3, surface: "漢字".into(), attn_marginal: 0.6 },
            DagEdgeView { lattice_start: 0, lattice_end: 3, surface: "感じ".into(), attn_marginal: 0.4 },
        ];
        let pos = expected_positions(&edges, 3);
        let mut cache = ForwardDagCache::default();
        let fplan = ForwardDagPlan::build(&vocab, "か", 120, &edges, 3, &pos, &mut cache);
        assert_eq!(fplan.prefix_len, 3); // BOS + か + SEP
        assert_eq!(fplan.dag_toks.len(), 4); // 漢, 字, 感, じ
        assert!(!fplan.prefix_hit);
        assert_eq!(fplan.reuse_tokens, 0);

        // Exact cache hit on identical DAG
        let fplan2 = ForwardDagPlan::build(&vocab, "か", 120, &edges, 3, &pos, &mut cache);
        assert!(fplan2.prefix_hit);
        assert_eq!(fplan2.reuse_tokens, 4);
        assert!(fplan2.mask.is_empty());

        let rplan = ReverseDagPlan::build(&vocab, 7459, &edges, 3, &pos);
        assert_eq!(rplan.toks[0], 7459);
        assert_eq!(rplan.toks.len(), 5); // rev_bos + 字, 漢, じ, 感
    }

    #[test]
    fn shared_trie_bias_counts_only_visible_owners() {
        let vocab = Vocab::from_chars(&"abcdef".chars().map(String::from).collect::<Vec<_>>());
        let edges = [(0, 2, "ab", 0.2), (0, 2, "ac", 0.3), (0, 3, "ad", 0.4),
                     (2, 4, "e", 0.5), (3, 4, "f", 0.5)]
            .map(|(lattice_start, lattice_end, text, attn_marginal)| DagEdgeView {
                lattice_start, lattice_end, surface: text.into(), attn_marginal,
            });
        let mut cache = ForwardDagCache::default();
        let plan = ForwardDagPlan::build(&vocab, "", 120, &edges, 4, &expected_positions(&edges, 4), &mut cache);
        let p = plan.prefix_len;
        assert_eq!(plan.dag_toks, vec![5, 6, 7, 8, 9, 10]);
        assert_eq!(plan.mask[(p + 4) * plan.mask_cols + p], (0.2f32 + 0.3).ln());
        assert_eq!(plan.mask[(p + 5) * plan.mask_cols + p], (0.2f32 + 0.3 + 0.4).ln());
    }

    #[test]
    fn exact_plans_preserve_padding_empty_candidates_and_context_boundaries() {
        let vocab = Vocab::from_chars(&["漢".into(), "字".into()]);
        let candidates = ["漢字", ""];
        let f = ExactForwardPlan::build(&vocab, "", 120, &candidates);
        assert_eq!(f.targets, [5, 6, 4, 4, 0, 0]);
        assert_eq!(f.keep, [1., 1., 1., 1., 0., 0.]);
        let r = ExactReversePlan::build(&vocab, "字漢", 1, 7, &candidates);
        assert_eq!(r.inputs, [7, 6, 5, 3, 5, 7, 3, 5, 0, 0]);
        assert_eq!(r.targets, [6, 5, 3, 5, 4, 3, 5, 4, 0, 0]);
        assert_eq!(r.out_mask, [1., 1., 1., 0., 0., 1., 0., 0., 0., 0.]);
        assert_eq!(r.ctx_mask, [0., 0., 0., 1., 1., 0., 1., 1., 0., 0.]);
        let r = ExactReversePlan::build(&vocab, "", 1, 7, &[""]);
        assert_eq!(r.inputs, [7]);
        assert_eq!(r.targets, [3]);
        assert_eq!(ExactReversePlan::build(&vocab, "漢", 1, 7, &[]).seq_len, 0);
    }

    #[test]
    fn unanimous_bridge_prefix_stops_before_branch_or_overlap() {
        let edges = vec![
            DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "今日".into(), attn_marginal: 0.99 },
            DagEdgeView { lattice_start: 2, lattice_end: 3, surface: "は".into(), attn_marginal: 0.99 },
            DagEdgeView { lattice_start: 3, lattice_end: 6, surface: "漢字".into(), attn_marginal: 0.6 },
            DagEdgeView { lattice_start: 3, lattice_end: 6, surface: "感じ".into(), attn_marginal: 0.4 },
        ];
        let (cut, surf, chain) = find_unanimous_bridge_prefix(&edges, 6);
        assert_eq!(cut, 3);
        assert_eq!(surf, "今日は");
        assert_eq!(chain, vec![0, 1]);

        // An edge overlapping position 2 prevents promoting "は"
        let mut overlapped = edges.clone();
        overlapped.push(DagEdgeView { lattice_start: 2, lattice_end: 6, surface: "は漢字".into(), attn_marginal: 0.1 });
        let (cut2, surf2, chain2) = find_unanimous_bridge_prefix(&overlapped, 6);
        assert_eq!(cut2, 2);
        assert_eq!(surf2, "今日");
        assert_eq!(chain2, vec![0]);

        // All-unique lattice stops before consuming the entire lattice (leaves tail active)
        let single = vec![
            DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "今日".into(), attn_marginal: 0.99 },
            DagEdgeView { lattice_start: 2, lattice_end: 4, surface: "天気".into(), attn_marginal: 0.99 },
        ];
        let (cut3, surf3, chain3) = find_unanimous_bridge_prefix(&single, 4);
        assert_eq!(cut3, 2);
        assert_eq!(surf3, "今日");
        assert_eq!(chain3, vec![0]);
    }
}
