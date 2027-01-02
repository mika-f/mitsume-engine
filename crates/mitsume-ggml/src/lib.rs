pub mod config;
pub mod ffi;

use std::ffi::{CStr, CString};
use std::path::Path;
use std::time::{Duration, Instant};

use mitsume_core::engine::{Backend, Candidate, Conversion, Engine, EngineConfig};
use mitsume_core::english::EnglishLexicon;
use mitsume_core::features::{Inputs, Vocab, BOS, EDGE_FEATURES, MAX_SURFACE_CHARS};
use mitsume_core::input_history;
use mitsume_core::lexicon::Lexicon;
use mitsume_core::lm_plan::{
    encode_forward_prefix, run_three_tier, ExactForwardPlan, ExactReversePlan, ForwardDagCache, ForwardDagPlan,
    LmBackend, ReverseDagPlan, ThreeTierConfig,
};
use mitsume_core::prefix_window::PrefixWindow;
use mitsume_core::pruner_plan::{marginals_from_coverage, surface_lengths, surface_word_buckets, EdgeStackPlan};
use mitsume_core::style::Style;
use mitsume_core::user_lexicon;

use crate::config::{CharLmConfigJson, ModelConfig, PrunerConfigJson, SafetensorsFile};

// ---------- Raw C FFI to cpp/mitsume_ggml.h ----------

#[repr(C)]
struct MgPruner {
    _unused: [u8; 0],
}
#[repr(C)]
struct MgCharLM {
    _unused: [u8; 0],
}

#[repr(C)]
struct MgTensorView {
    name: *const libc::c_char,
    dtype: i32,
    ndim: i32,
    shape: [i64; 4],
    data: *const libc::c_void,
    nbytes: usize,
}

#[repr(C)]
struct MgPrunerConfig {
    layers: i32,
    heads: i32,
    d_model: i32,
    rank: i32,
    max_tokens: i32,
    inter_layer: i32,
    self_cond: i32,
    surface_buckets: i32,
    has_edge_stack: i32,
    stack_layers: i32,
    stack_heads: i32,
    stack_ffn: i32,
    style_axes: i32,
    style_scale: f32,
    has_history: i32,
    history_scale: f32,
    device_mode: i32,
    n_threads: i32,
}

#[repr(C)]
struct MgCharLMConfig {
    d_model: i32,
    layers: i32,
    heads: i32,
    kv_heads: i32,
    ffn: i32,
    vocab_size: i32,
    output_vocab_size: i32,
    max_context: i32,
    rev_max_context: i32,
    rev_bos: i32,
    quant_mode: i32,
    device_mode: i32,
    n_threads: i32,
    layer_map_len: i32,
    layer_map: [i32; 64],
    attn_map_len: i32,
    attn_map: [i32; 64],
    ffn_map_len: i32,
    ffn_map: [i32; 64],
}

extern "C" {
    fn mg_pruner_create(
        cfg: *const MgPrunerConfig,
        tensors: *const MgTensorView,
        tensor_count: usize,
        err_buf: *mut libc::c_char,
        err_cap: usize,
    ) -> *mut MgPruner;
    fn mg_pruner_destroy(p: *mut MgPruner);
    fn mg_cpu_worker_threads(out: *mut i32, cap: i32) -> i32;
    fn mg_pruner_backend_name(p: *const MgPruner) -> *const libc::c_char;
    fn mg_pruner_lower(
        p: *mut MgPruner,
        tokens: *const u32,
        n_tokens: usize,
        segments: *const u32,
        reading_positions: *const u32,
        n_reading: usize,
        edge_features: *const u32,
        n_edges: usize,
        feat_width: usize,
        unique_surfaces: *const u32,
        n_unique: usize,
        surf_width: usize,
        surf_lengths: *const i32,
        word_buckets: *const i32,
        edge_surface_idx: *const u32,
        style: *const u8,
        style_width: usize,
        history: *const u8,
        history_width: usize,
        out_phi: *mut f32,
        out_left: *mut f32,
        out_right: *mut f32,
    ) -> i32;
    fn mg_pruner_upper(
        p: *mut MgPruner,
        coverage: *const f32,
        stack_indices: *const i32,
        stack_rel: *const u8,
        stack_log_m: *const f32,
        stack_k: usize,
        out_phi: *mut f32,
        out_left: *mut f32,
        out_right: *mut f32,
    ) -> i32;

    fn mg_charlm_create(
        cfg: *const MgCharLMConfig,
        tensors: *const MgTensorView,
        tensor_count: usize,
        err_buf: *mut libc::c_char,
        err_cap: usize,
    ) -> *mut MgCharLM;
    fn mg_charlm_destroy(lm: *mut MgCharLM);
    fn mg_charlm_backend_name(lm: *const MgCharLM) -> *const libc::c_char;
    fn mg_charlm_clear_cache(lm: *mut MgCharLM);
    fn mg_charlm_prefill_prefix(lm: *mut MgCharLM, prefix_ids: *const i32, prefix_len: usize) -> i32;
    fn mg_charlm_eval_dag_forward(
        lm: *mut MgCharLM,
        prefix_ids: *const i32,
        prefix_len: usize,
        dag_toks: *const i32,
        dag_pos: *const i32,
        dag_len: usize,
        reuse_tokens: usize,
        mask_f32: *const f32,
        mask_rows: usize,
        mask_cols: usize,
        q_rows: *const i32,
        q_toks: *const i32,
        n_queries: usize,
        out_logprobs: *mut f32,
    ) -> i32;
    fn mg_charlm_eval_dag_reverse(
        lm: *mut MgCharLM,
        toks: *const i32,
        pos: *const i32,
        seq_len: usize,
        mask_f32: *const f32,
        q_rows: *const i32,
        q_toks: *const i32,
        n_queries: usize,
        out_logprobs: *mut f32,
    ) -> i32;
    fn mg_charlm_exact_forward(
        lm: *mut MgCharLM,
        prefix_ids: *const i32,
        prefix_len: usize,
        cand_targets: *const i32,
        cand_keep: *const f32,
        n_cands: usize,
        max_c: usize,
        out_sums: *mut f32,
    ) -> i32;
    fn mg_charlm_exact_reverse(
        lm: *mut MgCharLM,
        inputs: *const i32,
        targets: *const i32,
        out_mask: *const f32,
        ctx_mask: *const f32,
        n_cands: usize,
        seq_len: usize,
        out_rev: *mut f32,
        out_ctx: *mut f32,
    ) -> i32;
}

// ---------- Public Configuration ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Auto = 0,
    Cpu = 1,
    Gpu = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Q4_0 = 0,
    Q4K = 1,
    Q8_0 = 2,
    F16 = 3,
    Q4_1 = 4,
    Q5K = 5,
    Q6K = 6,
}

#[derive(Debug, Clone)]
pub struct RuntimeOptions {
    pub device: DeviceMode,
    pub lm_quant: QuantMode,
    /// 0 leaves it open. Outside Apple's systems the CPU kernels of all models in the process share one pool. It is made
    /// when it is first used, and keeps the number asked for last by then.
    pub n_threads: i32,
    pub use_lm: bool,
    pub use_rev: bool,
    /// Optional explicit overrides; when `None`, values from `config.json` (or `ThreeTierConfig::default()`) are used.
    pub rw: Option<f32>,
    pub rc: Option<f32>,
    pub pruner_weight: Option<f32>,
    pub rev_gate: Option<f32>,
    pub verify_gate: f32,
    pub prior_weight: f32,
    pub exact_pruner_weight: Option<f32>,
    pub finalist_gap: f32,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        let tt = ThreeTierConfig::default();
        Self {
            device: DeviceMode::Auto,
            lm_quant: QuantMode::F16,
            n_threads: 0,
            use_lm: true,
            use_rev: true,
            rw: None,
            rc: None,
            pruner_weight: None,
            rev_gate: None,
            verify_gate: tt.verify_gate,
            prior_weight: tt.prior_weight,
            exact_pruner_weight: tt.exact_pruner_weight,
            finalist_gap: tt.finalist_gap,
        }
    }
}

fn collect_prefixed_views(
    st: &SafetensorsFile,
    prefix: &str,
) -> (Vec<CString>, Vec<MgTensorView>) {
    let mut names = Vec::new();
    let mut views = Vec::new();
    for (k, entry) in &st.entries {
        if let Some(sub) = k.strip_prefix(prefix) {
            let cs = CString::new(sub).unwrap();
            let mut shape = [1i64; 4];
            for (i, &d) in entry.shape.iter().take(4).enumerate() {
                shape[i] = d;
            }
            views.push(MgTensorView {
                name: cs.as_ptr(),
                dtype: entry.dtype,
                ndim: entry.shape.len() as i32,
                shape,
                data: st.mmap[entry.start..entry.end].as_ptr() as *const libc::c_void,
                nbytes: entry.end - entry.start,
            });
            names.push(cs);
        }
    }
    (names, views)
}

// ---------- GgmlPruner (implements mitsume_core::Backend) ----------

pub struct GgmlPruner {
    raw: *mut MgPruner,
    rank: usize,
    bos: Vec<f32>,
    eos: Vec<f32>,
    inter_bos: Vec<f32>,
    inter_eos: Vec<f32>,
    self_cond: bool,
    reads_style: bool,
    reads_history: bool,
    surface_buckets: i32,
    word_hash: Option<[[i64; MAX_SURFACE_CHARS]; 2]>,
    has_edge_stack: bool,
    stack_per_char: f64,
    stack_min_keep: usize,
    last_edge_starts: Vec<i32>,
    last_edge_ends: Vec<i32>,
    last_n_reading: usize,
}

unsafe impl Send for GgmlPruner {}

/// The system's ids of the threads that the CPU kernels share beside the one that converts, to tell the system about
/// them. To be asked after a conversion: it makes the pool if there is none yet. None but on Linux and Android.
pub fn cpu_worker_threads() -> Vec<i32> {
    let mut ids = [0i32; 32];
    // SAFETY: the call writes at most as many ids as there is room for.
    let n = unsafe { mg_cpu_worker_threads(ids.as_mut_ptr(), ids.len() as i32) };
    ids[..n as usize].to_vec()
}

impl Drop for GgmlPruner {
    fn drop(&mut self) {
        unsafe { mg_pruner_destroy(self.raw) };
    }
}

impl GgmlPruner {
    pub fn from_bundle(
        cfg: &PrunerConfigJson,
        st: &SafetensorsFile,
        device: DeviceMode,
        n_threads: i32,
    ) -> Result<Self, String> {
        let word_hash = cfg.word_hash.as_ref().and_then(|wh| {
            if wh.len() == 2 && wh[0].len() == MAX_SURFACE_CHARS && wh[1].len() == MAX_SURFACE_CHARS {
                let mut arr = [[0i64; MAX_SURFACE_CHARS]; 2];
                arr[0].copy_from_slice(&wh[0]);
                arr[1].copy_from_slice(&wh[1]);
                Some(arr)
            } else {
                None
            }
        });
        let head = cfg.head.as_ref();
        let has_stack = head.is_some_and(|h| h.kind == "edge_stack");
        let self_cond = cfg.self_cond.unwrap_or(false) && cfg.inter_layer.unwrap_or(0) > 0;
        let surface_buckets = cfg.surface_buckets.unwrap_or(0);
        let c_cfg = MgPrunerConfig {
            layers: cfg.layers,
            heads: cfg.heads,
            d_model: cfg.d_model,
            rank: cfg.rank,
            max_tokens: cfg.max_tokens,
            inter_layer: cfg.inter_layer.unwrap_or(0),
            self_cond: i32::from(self_cond),
            surface_buckets,
            has_edge_stack: i32::from(has_stack),
            stack_layers: head.map_or(0, |h| h.layers),
            stack_heads: head.map_or(0, |h| h.heads),
            stack_ffn: head.map_or(0, |h| h.ffn),
            style_axes: cfg.style.as_ref().map_or(0, |s| s.axes.unwrap_or(3)),
            style_scale: cfg.style.as_ref().map_or(1.0, |s| s.scale),
            has_history: i32::from(cfg.history.is_some()),
            history_scale: cfg.history.as_ref().map_or(1.0, |h| h.scale),
            device_mode: device as i32,
            n_threads,
        };
        let (_names, views) = collect_prefixed_views(st, "pruner.");
        let mut err = [0u8; 512];
        let raw = unsafe {
            mg_pruner_create(
                &c_cfg,
                views.as_ptr(),
                views.len(),
                err.as_mut_ptr() as *mut libc::c_char,
                err.len(),
            )
        };
        if raw.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr() as *const libc::c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }
        Ok(Self {
            raw,
            rank: cfg.rank as usize,
            bos: cfg.bos.clone(),
            eos: cfg.eos.clone(),
            inter_bos: cfg.inter_bos.clone().unwrap_or_default(),
            inter_eos: cfg.inter_eos.clone().unwrap_or_default(),
            self_cond,
            reads_style: cfg.style.is_some(),
            reads_history: cfg.history.is_some(),
            surface_buckets,
            word_hash,
            has_edge_stack: has_stack,
            stack_per_char: head.map_or(3.0, |h| h.per_char),
            stack_min_keep: head.and_then(|h| h.min_keep).unwrap_or(8).max(0) as usize,
            last_edge_starts: Vec::new(),
            last_edge_ends: Vec::new(),
            last_n_reading: 0,
        })
    }

    pub fn backend_name(&self) -> String {
        unsafe { CStr::from_ptr(mg_pruner_backend_name(self.raw)) }
            .to_string_lossy()
            .into_owned()
    }

    fn call_lower(
        &mut self,
        inputs: &Inputs,
        out_phi: *mut f32,
        out_left: *mut f32,
        out_right: *mut f32,
    ) -> Result<(), String> {
        let segs: Vec<u32> = inputs.types.iter().map(|&b| b as u32).collect();
        let e_count = inputs.feats.len();
        let mut feats_u32 = Vec::with_capacity(e_count * EDGE_FEATURES);
        self.last_edge_starts.clear();
        self.last_edge_ends.clear();
        self.last_edge_starts.reserve(e_count);
        self.last_edge_ends.reserve(e_count);
        for f in &inputs.feats {
            self.last_edge_starts.push(f[0]);
            self.last_edge_ends.push(f[1]);
            for &v in f {
                feats_u32.push(v.max(0) as u32);
            }
        }
        self.last_n_reading = inputs.read_tok.len();

        // Precompute surface lengths & hashed word buckets in Rust (mitsume_core::pruner_plan)
        let surf_lens = surface_lengths(&inputs.surf_unique);
        let word_buckets = match (self.surface_buckets > 0, &self.word_hash) {
            (true, Some(wh)) => surface_word_buckets(&inputs.surf_unique, wh, self.surface_buckets),
            _ => Vec::new(),
        };
        let uniq_flat: Vec<u32> = inputs.surf_unique.iter().flat_map(|r| r.iter().copied()).collect();
        let (style_ptr, style_w) = if inputs.style.is_empty() || e_count == 0 {
            (std::ptr::null(), 0)
        } else {
            (inputs.style.as_ptr(), inputs.style.len() / e_count)
        };
        let (hist_ptr, hist_w) = if inputs.history.is_empty() || e_count == 0 {
            (std::ptr::null(), 0)
        } else {
            (inputs.history.as_ptr(), inputs.history.len() / e_count)
        };
        let rc = unsafe {
            mg_pruner_lower(
                self.raw,
                inputs.tokens.as_ptr(),
                inputs.tokens.len(),
                segs.as_ptr(),
                inputs.read_tok.as_ptr(),
                inputs.read_tok.len(),
                feats_u32.as_ptr(),
                e_count,
                EDGE_FEATURES,
                uniq_flat.as_ptr(),
                inputs.surf_unique.len(),
                MAX_SURFACE_CHARS,
                surf_lens.as_ptr(),
                if word_buckets.is_empty() { std::ptr::null() } else { word_buckets.as_ptr() },
                inputs.surf_index.as_ptr(),
                style_ptr,
                style_w,
                hist_ptr,
                hist_w,
                out_phi,
                out_left,
                out_right,
            )
        };
        if rc != 0 {
            return Err("ggml pruner_lower failed".into());
        }
        Ok(())
    }
}

impl Backend for GgmlPruner {
    fn rank(&self) -> usize {
        self.rank
    }
    fn bos(&self) -> &[f32] {
        &self.bos
    }
    fn eos(&self) -> &[f32] {
        &self.eos
    }
    fn self_conditioned(&self) -> bool {
        self.self_cond
    }
    fn inter_bos(&self) -> &[f32] {
        &self.inter_bos
    }
    fn inter_eos(&self) -> &[f32] {
        &self.inter_eos
    }
    fn reads_style(&self) -> bool {
        self.reads_style
    }
    fn reads_history(&self) -> bool {
        self.reads_history
    }
    fn pruner(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        self.call_lower(inputs, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())?;
        let rc = unsafe {
            mg_pruner_upper(
                self.raw,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                phi.as_mut_ptr(),
                left.as_mut_ptr(),
                right.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err("ggml pruner failed".into());
        }
        Ok(())
    }
    fn pruner_lower(&mut self, inputs: &Inputs, phi: &mut [f32], left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        self.call_lower(inputs, phi.as_mut_ptr(), left.as_mut_ptr(), right.as_mut_ptr())
    }
    fn pruner_upper(&mut self, coverage: &[f32], phi: &mut [f32], left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        let plan = if self.has_edge_stack {
            let margs = marginals_from_coverage(coverage, &self.last_edge_starts);
            Some(EdgeStackPlan::build(
                &self.last_edge_starts,
                &self.last_edge_ends,
                &margs,
                self.last_n_reading,
                self.stack_per_char,
                self.stack_min_keep,
            ))
        } else {
            None
        };
        let (idx_p, rel_p, lm_p, k) = match &plan {
            Some(p) if p.k > 0 => (p.indices.as_ptr(), p.rel.as_ptr(), p.log_m.as_ptr(), p.k),
            _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0),
        };
        let rc = unsafe {
            mg_pruner_upper(
                self.raw,
                coverage.as_ptr(),
                idx_p,
                rel_p,
                lm_p,
                k,
                phi.as_mut_ptr(),
                left.as_mut_ptr(),
                right.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err("ggml pruner_upper failed".into());
        }
        Ok(())
    }
}

// ---------- Thin GgmlCharLM Executor ----------

pub struct GgmlCharLM {
    raw: *mut MgCharLM,
    max_context: usize,
    rev_max_context: usize,
    rev_bos: i32,
}

unsafe impl Send for GgmlCharLM {}

impl Drop for GgmlCharLM {
    fn drop(&mut self) {
        unsafe { mg_charlm_destroy(self.raw) };
    }
}

impl GgmlCharLM {
    pub fn from_bundle(
        cfg: &CharLmConfigJson,
        prefix: &str,
        st: &SafetensorsFile,
        output_vocab_size: i32,
        quant: QuantMode,
        device: DeviceMode,
        n_threads: i32,
    ) -> Result<Self, String> {
        let rev_bos = cfg.rev_bos.unwrap_or(BOS as i32);
        let rev_max_context = cfg.rev_max_context.unwrap_or(cfg.max_context);
        let kv_heads = cfg.kv_heads.unwrap_or(cfg.heads);
        let mut layer_map = [0i32; 64];
        let mut layer_map_len = 0i32;
        if let Some(lm) = &cfg.layer_map {
            let n = lm.len().min(64);
            for i in 0..n {
                layer_map[i] = lm[i];
            }
            layer_map_len = n as i32;
        }
        let mut attn_map = [0i32; 64];
        let mut attn_map_len = 0i32;
        if let Some(am) = &cfg.attn_map {
            let n = am.len().min(64);
            for i in 0..n {
                attn_map[i] = am[i];
            }
            attn_map_len = n as i32;
        }
        let mut ffn_map = [0i32; 64];
        let mut ffn_map_len = 0i32;
        if let Some(fm) = &cfg.ffn_map {
            let n = fm.len().min(64);
            for i in 0..n {
                ffn_map[i] = fm[i];
            }
            ffn_map_len = n as i32;
        }
        let c_cfg = MgCharLMConfig {
            d_model: cfg.d_model,
            layers: cfg.layers,
            heads: cfg.heads,
            kv_heads,
            ffn: cfg.ffn,
            vocab_size: cfg.vocab_size,
            output_vocab_size,
            max_context: cfg.max_context,
            rev_max_context,
            rev_bos,
            quant_mode: quant as i32,
            device_mode: device as i32,
            n_threads,
            layer_map_len,
            layer_map,
            attn_map_len,
            attn_map,
            ffn_map_len,
            ffn_map,
        };
        let (_names, views) = collect_prefixed_views(st, prefix);
        let mut err = [0u8; 512];
        let raw = unsafe {
            mg_charlm_create(
                &c_cfg,
                views.as_ptr(),
                views.len(),
                err.as_mut_ptr() as *mut libc::c_char,
                err.len(),
            )
        };
        if raw.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr() as *const libc::c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }
        Ok(Self {
            raw,
            max_context: cfg.max_context as usize,
            rev_max_context: rev_max_context as usize,
            rev_bos,
        })
    }

    pub fn backend_name(&self) -> String {
        unsafe { CStr::from_ptr(mg_charlm_backend_name(self.raw)) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn clear_cache(&mut self) {
        unsafe { mg_charlm_clear_cache(self.raw) };
    }

    pub fn prefill_prefix(&mut self, prefix_ids: &[i32]) {
        if !prefix_ids.is_empty() {
            unsafe { mg_charlm_prefill_prefix(self.raw, prefix_ids.as_ptr(), prefix_ids.len()) };
        }
    }

    fn eval_dag_fwd(&mut self, plan: &ForwardDagPlan) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; plan.q_rows.len()];
        let rc = unsafe {
            mg_charlm_eval_dag_forward(
                self.raw,
                plan.prefix_ids.as_ptr(),
                plan.prefix_len,
                plan.dag_toks.as_ptr(),
                plan.dag_pos.as_ptr(),
                plan.dag_toks.len(),
                plan.reuse_tokens,
                if plan.mask.is_empty() { std::ptr::null() } else { plan.mask.as_ptr() },
                plan.mask_rows,
                plan.mask_cols,
                plan.q_rows.as_ptr(),
                plan.q_toks.as_ptr(),
                plan.q_rows.len(),
                out.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(out) } else { Err("ggml eval_dag_forward failed".into()) }
    }

    fn eval_dag_rev(&self, plan: &ReverseDagPlan) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; plan.q_rows.len()];
        let rc = unsafe {
            mg_charlm_eval_dag_reverse(
                self.raw,
                plan.toks.as_ptr(),
                plan.pos.as_ptr(),
                plan.toks.len(),
                plan.mask.as_ptr(),
                plan.q_rows.as_ptr(),
                plan.q_toks.as_ptr(),
                plan.q_rows.len(),
                out.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(out) } else { Err("ggml eval_dag_reverse failed".into()) }
    }

    fn eval_exact_fwd(&mut self, plan: &ExactForwardPlan) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; plan.n_cands];
        let rc = unsafe {
            mg_charlm_exact_forward(
                self.raw,
                plan.prefix_ids.as_ptr(),
                plan.prefix_ids.len(),
                plan.targets.as_ptr(),
                plan.keep.as_ptr(),
                plan.n_cands,
                plan.max_c,
                out.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(out) } else { Err("ggml eval_exact_forward failed".into()) }
    }

    fn eval_exact_rev(&self, plan: &ExactReversePlan) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut out_rev = vec![0.0f32; plan.n_cands];
        let mut out_ctx = vec![0.0f32; plan.n_cands];
        let rc = unsafe {
            mg_charlm_exact_reverse(
                self.raw,
                plan.inputs.as_ptr(),
                plan.targets.as_ptr(),
                plan.out_mask.as_ptr(),
                plan.ctx_mask.as_ptr(),
                plan.n_cands,
                plan.seq_len,
                out_rev.as_mut_ptr(),
                out_ctx.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok((out_rev, out_ctx)) } else { Err("ggml eval_exact_reverse failed".into()) }
    }
}

// ---------- LmHolder implementing mitsume_core::LmBackend ----------

enum LmHolder {
    None,
    Shared(GgmlCharLM, bool),
    Split { fwd: GgmlCharLM, rev: Option<GgmlCharLM> },
}

impl LmBackend for LmHolder {
    fn max_context(&self) -> usize {
        match self {
            LmHolder::Shared(m, _) => m.max_context,
            LmHolder::Split { fwd, .. } => fwd.max_context,
            LmHolder::None => 0,
        }
    }
    fn rev_max_context(&self) -> usize {
        match self {
            LmHolder::Shared(m, _) => m.rev_max_context,
            LmHolder::Split { rev: Some(r), .. } => r.rev_max_context,
            _ => 0,
        }
    }
    fn rev_bos(&self) -> i32 {
        match self {
            LmHolder::Shared(m, _) => m.rev_bos,
            LmHolder::Split { rev: Some(r), .. } => r.rev_bos,
            _ => BOS as i32,
        }
    }
    fn has_reverse(&self) -> bool {
        match self {
            LmHolder::Shared(_, use_rev) => *use_rev,
            LmHolder::Split { rev, .. } => rev.is_some(),
            LmHolder::None => false,
        }
    }
    fn eval_dag_forward(&mut self, plan: &ForwardDagPlan) -> Result<Vec<f32>, String> {
        match self {
            LmHolder::Shared(m, _) => m.eval_dag_fwd(plan),
            LmHolder::Split { fwd, .. } => fwd.eval_dag_fwd(plan),
            LmHolder::None => Err("no LM loaded".into()),
        }
    }
    fn eval_dag_reverse(&mut self, plan: &ReverseDagPlan) -> Result<Vec<f32>, String> {
        match self {
            LmHolder::Shared(m, _) => m.eval_dag_rev(plan),
            LmHolder::Split { rev: Some(r), .. } => r.eval_dag_rev(plan),
            _ => Err("no reverse LM loaded".into()),
        }
    }
    fn eval_exact_forward(&mut self, plan: &ExactForwardPlan) -> Result<Vec<f32>, String> {
        match self {
            LmHolder::Shared(m, _) => m.eval_exact_fwd(plan),
            LmHolder::Split { fwd, .. } => fwd.eval_exact_fwd(plan),
            LmHolder::None => Err("no LM loaded".into()),
        }
    }
    fn eval_exact_reverse(&mut self, plan: &ExactReversePlan) -> Result<(Vec<f32>, Vec<f32>), String> {
        match self {
            LmHolder::Shared(m, true) => m.eval_exact_rev(plan),
            LmHolder::Split { rev: Some(r), .. } => r.eval_exact_rev(plan),
            _ => Ok((vec![0.0; plan.n_cands], vec![0.0; plan.n_cands])),
        }
    }
}

// ---------- GgmlRuntime (uses mitsume_core::run_three_tier — 100% shared with MLX!) ----------

#[derive(Debug, Clone, Default)]
pub struct RuntimeTiming {
    pub pruner: Duration,
    pub lm_fwd: Duration,
    pub lm_rev: Duration,
    pub lm_fuse: Duration,
    pub total: Duration,
}

/// Conversion output together with the three-tier metadata needed to interpret candidate scores.
pub struct DetailedConversion {
    pub candidates: Vec<Candidate>,
    pub conversion: Conversion,
    /// Mapping from output candidates to `conversion.candidates()` after exact reranking.
    pub order: Option<Vec<usize>>,
    /// Number of candidates rescored by exact verification; they are emitted before unverified candidates.
    pub exact_count: usize,
    /// Whether each pre-rerank candidate in `conversion.candidates()` has a fused DAG-LM score measured for that
    /// candidate's own path. Injected substitutions and preserved English/user fallback entries are false.
    pub fused_score_measured: Vec<bool>,
}

pub struct GgmlRuntime {
    pub model_name: String,
    pub engine: Engine<GgmlPruner>,
    lm: LmHolder,
    lm_cache: ForwardDagCache,
    pub prefix_window: PrefixWindow,
    pub opts: RuntimeOptions,
    pub last_timing: RuntimeTiming,
}

impl GgmlRuntime {
    pub fn open(dir: &Path, opts: RuntimeOptions) -> Result<Self, String> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        let cfg: ModelConfig = serde_json::from_str(&cfg_text)
            .map_err(|e| format!("parse config.json: {e}"))?;
        let st = SafetensorsFile::open(&dir.join("model.safetensors"))?;

        let vocab_path = dir.join("vocab.json");
        let vocab_chars: Vec<String> = serde_json::from_str(
            &std::fs::read_to_string(&vocab_path).map_err(|e| format!("read vocab.json: {e}"))?,
        )
        .map_err(|e| format!("parse vocab.json: {e}"))?;
        let output_vocab_size = (vocab_chars.len() + 5) as i32;
        let vocab_for_engine = Vocab::load(&vocab_path).map_err(|e| e.to_string())?;

        let lexicon = Lexicon::open(&dir.join("lexicon.dict")).map_err(|e| e.to_string())?;
        let pruner = GgmlPruner::from_bundle(&cfg.pruner, &st, opts.device, opts.n_threads)?;

        let mut opts = opts;
        let tt = ThreeTierConfig::default();
        let lm = if opts.use_lm {
            if let Some(lm_sec) = &cfg.lm {
                if let Some(sc) = &lm_sec.shared {
                    if opts.rw.is_none() { opts.rw = sc.weight; }
                    if opts.rc.is_none() { opts.rc = sc.rev_ctx_weight; }
                    if opts.pruner_weight.is_none() { opts.pruner_weight = sc.crf_weight; }
                    if opts.exact_pruner_weight.is_none() { opts.exact_pruner_weight = sc.exact_pruner_weight; }
                    if opts.rev_gate.is_none() { opts.rev_gate = sc.gate; }
                    let m = GgmlCharLM::from_bundle(
                        sc, "lm.shared.", &st, output_vocab_size,
                        opts.lm_quant, opts.device, opts.n_threads,
                    )?;
                    LmHolder::Shared(m, opts.use_rev && sc.shared_bidir.unwrap_or(true))
                } else if let Some(fc) = &lm_sec.fwd {
                    if opts.pruner_weight.is_none() { opts.pruner_weight = fc.crf_weight; }
                    if opts.exact_pruner_weight.is_none() { opts.exact_pruner_weight = fc.exact_pruner_weight; }
                    let fwd = GgmlCharLM::from_bundle(
                        fc, "lm.fwd.", &st, output_vocab_size,
                        opts.lm_quant, opts.device, opts.n_threads,
                    )?;
                    let rev = if opts.use_rev {
                        if let Some(rc) = &lm_sec.rev {
                            Some(GgmlCharLM::from_bundle(
                                rc, "lm.rev.", &st, output_vocab_size,
                                opts.lm_quant, opts.device, opts.n_threads,
                            )?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    LmHolder::Split { fwd, rev }
                } else {
                    LmHolder::None
                }
            } else {
                LmHolder::None
            }
        } else {
            LmHolder::None
        };
        if opts.rw.is_none() { opts.rw = Some(tt.rw); }
        if opts.rc.is_none() { opts.rc = Some(tt.rc); }
        if opts.pruner_weight.is_none() { opts.pruner_weight = Some(tt.pruner_weight); }
        if opts.rev_gate.is_none() { opts.rev_gate = Some(tt.rev_gate); }

        let mut ecfg = EngineConfig::default();
        ecfg.beam = if matches!(lm, LmHolder::None) { 16 } else { 1 };
        let mut engine = Engine::new(lexicon, vocab_for_engine, pruner, ecfg).map_err(|e| e.to_string())?;
        let eng_path = dir.join("english.dat");
        if eng_path.exists() {
            if let Ok(eng) = EnglishLexicon::open(&eng_path) {
                engine.set_english(eng);
            }
        }

        Ok(Self {
            model_name: cfg.model,
            engine,
            lm,
            lm_cache: ForwardDagCache::default(),
            prefix_window: PrefixWindow::default(),
            opts,
            last_timing: RuntimeTiming::default(),
        })
    }

    pub fn backend_summary(&self) -> String {
        let pb = self.engine.backend().backend_name();
        let fmt_lm = |m: &GgmlCharLM| {
            let bn = m.backend_name();
            if bn.starts_with("direct-") {
                bn
            } else {
                format!("{:?}, {}", self.opts.lm_quant, bn)
            }
        };
        let lb = match &self.lm {
            LmHolder::None => "pruner-only".to_string(),
            LmHolder::Shared(m, rev) => format!("lm.shared(bidir={}, {})", rev, fmt_lm(m)),
            LmHolder::Split { fwd, rev } => format!(
                "lm.fwd({}) + lm.rev({})",
                fmt_lm(fwd),
                rev.as_ref().map_or("off".to_string(), |r| r.backend_name())
            ),
        };
        format!("pruner({}) | {}", pb, lb)
    }

    pub fn engine_last_timing(&self) -> mitsume_core::Timing {
        self.engine.last_timing()
    }

    pub fn clear_cache(&mut self) {
        self.prefix_window.clear();
        self.clear_lm_cache();
    }

    /// Forgets what the language model has cached, on both sides. The live window stays: it holds text.
    fn clear_lm_cache(&mut self) {
        self.lm_cache.clear();
        match &mut self.lm {
            LmHolder::None => {}
            LmHolder::Shared(m, _) => m.clear_cache(),
            LmHolder::Split { fwd, rev } => {
                fwd.clear_cache();
                if let Some(r) = rev {
                    r.clear_cache();
                }
            }
        }
    }

    /// Loads or replaces an extra dictionary file under `id` (zero-copy mmap for `.mdict`).
    pub fn add_extra_dict(&mut self, id: impl Into<String>, path: &Path) -> Result<(usize, usize), String> {
        let counts = self.engine.add_extra_dict(id, path).map_err(|e| e.to_string())?;
        self.clear_cache();
        Ok(counts)
    }

    /// Removes the extra dictionary registered under `id`.
    pub fn remove_extra_dict(&mut self, id: &str) -> bool {
        let removed = self.engine.remove_extra_dict(id);
        if removed {
            self.clear_cache();
        }
        removed
    }

    /// Unloads all extra dictionaries.
    pub fn clear_extra_dicts(&mut self) {
        self.engine.clear_extra_dicts();
        self.clear_cache();
    }

    pub fn extra_dict_count(&self) -> usize {
        self.engine.extra_dict_count()
    }

    pub fn prefill_context(&mut self, context: &str) {
        let max_ctx = self.lm.max_context();
        if max_ctx == 0 {
            return;
        }
        let (slice, ids) = encode_forward_prefix(self.engine.vocab(), context, max_ctx);
        match &mut self.lm {
            LmHolder::None => {}
            LmHolder::Shared(m, _) => m.prefill_prefix(&ids),
            LmHolder::Split { fwd, .. } => fwd.prefill_prefix(&ids),
        }
        self.lm_cache.mark_prefix_cached(slice, ids.len());
    }

    pub fn set_style(&mut self, style: Style) {
        self.engine.set_style(style);
    }

    pub fn set_user_lexicon(&mut self, user: user_lexicon::UserLexicon) {
        self.engine.set_user_lexicon(user);
        self.clear_cache();
    }

    pub fn record_input(&mut self, segments: &[(&str, &str)]) -> bool {
        self.engine.record_input(segments)
    }

    pub fn set_history_items(&mut self, items: Option<Vec<input_history::Item>>) {
        self.engine.set_history_items(items);
    }

    pub fn convert(&mut self, context: &str, reading: &str, limit: usize) -> Result<(Vec<Candidate>, Conversion), String> {
        let detailed = self.convert_detailed(context, reading, limit)?;
        Ok((detailed.candidates, detailed.conversion))
    }

    pub fn convert_detailed(&mut self, context: &str, reading: &str, limit: usize) -> Result<DetailedConversion, String> {
        let t_total = Instant::now();
        let mut conv = self.engine.open(context, reading, limit).map_err(|e| e.to_string())?;
        let pruner_dur = t_total.elapsed();

        if matches!(self.lm, LmHolder::None) || conv.candidates().is_empty() {
            let cands = conv.candidates().to_vec();
            self.last_timing = RuntimeTiming {
                pruner: pruner_dur,
                lm_fwd: Duration::ZERO,
                lm_rev: Duration::ZERO,
                lm_fuse: Duration::ZERO,
                total: t_total.elapsed(),
            };
            let fused_score_measured = vec![false; conv.candidates().len()];
            return Ok(DetailedConversion {
                candidates: cands,
                conversion: conv,
                order: None,
                exact_count: 0,
                fused_score_measured,
            });
        }

        let tt = ThreeTierConfig::default();
        let tt_cfg = ThreeTierConfig {
            rw: self.opts.rw.unwrap_or(tt.rw),
            rc: self.opts.rc.unwrap_or(tt.rc),
            pruner_weight: self.opts.pruner_weight.unwrap_or(tt.pruner_weight),
            rev_gate: self.opts.rev_gate.unwrap_or(tt.rev_gate),
            verify_gate: self.opts.verify_gate,
            prior_weight: self.opts.prior_weight,
            exact_pruner_weight: self.opts.exact_pruner_weight,
            finalist_gap: self.opts.finalist_gap,
            max_finalists: 5,
        };
        let mut out = run_three_tier(&self.engine, &mut conv, context, limit, tt_cfg, &mut self.lm_cache, &mut self.lm);
        if out.is_err() {
            // The plan may have been out of step with what the model has cached: once more, with nothing cached.
            self.clear_lm_cache();
            conv = self.engine.open(context, reading, limit).map_err(|e| e.to_string())?;
            out = run_three_tier(&self.engine, &mut conv, context, limit, tt_cfg, &mut self.lm_cache, &mut self.lm);
        }
        let out = out.map_err(|e| e.to_string())?;

        self.last_timing = RuntimeTiming {
            pruner: pruner_dur,
            lm_fwd: out.fwd_time,
            lm_rev: out.rev_time,
            lm_fuse: out.fuse_time,
            total: t_total.elapsed(),
        };
        Ok(DetailedConversion {
            candidates: out.candidates,
            conversion: conv,
            order: out.order,
            exact_count: out.exact_count,
            fused_score_measured: out.fused_score_measured,
        })
    }

    /// Resets the sliding-window prefix promoter (call on commit / cancel / cursor jump).
    pub fn reset_live_window(&mut self) {
        self.prefix_window.clear();
    }

    /// Live-typing conversion with safe sliding-window prefix promotion for near-O(1) long-preedit latency.
    ///
    /// Automatically promotes settled, high-confidence leading bunsetsu far from the cursor into `effective_context`
    /// (where the CharLM incrementally extends its cached prefix KV) and rolls back cleanly on Backspace or edits.
    pub fn convert_live(&mut self, context: &str, reading: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let slice = self.prefix_window.prepare(context, reading);
        let eff_ctx = slice.effective_context.clone();
        let active_reading = slice.active_reading;
        if active_reading.is_empty() {
            self.last_timing = RuntimeTiming::default();
            if self.prefix_window.promoted_surface().is_empty() {
                return Ok(Vec::new());
            }
            return Ok(vec![Candidate {
                text: self.prefix_window.promoted_surface().to_string(),
                score: 0.0,
                path: Vec::new(),
                english: false,
                user: false,
                partial: false,
                sign: false,
            }]);
        }

        let (active_cands, conv) = self.convert(&eff_ctx, active_reading, limit)?;
        let full_cands = self.prefix_window.prepend_to_candidates(active_cands.clone());
        self.prefix_window
            .observe_and_promote(active_reading, &conv, &active_cands);
        Ok(full_cands)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn test_model_dir(name: &str) -> Option<PathBuf> {
        let root = std::env::var_os("MITSUME_TEST_MODELS_DIR")?;
        let dir = PathBuf::from(root).join(name);
        dir.join("model.safetensors").exists().then_some(dir)
    }

    /// The language model of `MITSUME_NANO_MODEL`, with the kernels for SME2 or without them.
    fn nano(sme2: bool) -> Option<(GgmlCharLM, Vocab)> {
        let dir = PathBuf::from(std::env::var_os("MITSUME_NANO_MODEL")?);
        let text = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
        let cfg: ModelConfig = serde_json::from_str(&text("config.json")).unwrap();
        let chars: Vec<String> = serde_json::from_str(&text("vocab.json")).unwrap();
        let st = SafetensorsFile::open(&dir.join("model.safetensors")).unwrap();
        let shared = cfg.lm.as_ref().unwrap().shared.as_ref().unwrap();
        static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: only the tests that hold the lock read or write it.
        unsafe { std::env::set_var("MITSUME_GGML_NO_SME2", if sme2 { "0" } else { "1" }) };
        let out = (chars.len() + 5) as i32;
        let lm = GgmlCharLM::from_bundle(shared, "lm.shared.", &st, out, QuantMode::Q8_0, DeviceMode::Cpu, 0).unwrap();
        Some((lm, Vocab::load(&dir.join("vocab.json")).unwrap()))
    }

    fn edge(start: usize, end: usize, surface: &str, attn_marginal: f32) -> mitsume_core::DagEdgeView {
        mitsume_core::DagEdgeView { lattice_start: start, lattice_end: end, surface: surface.into(), attn_marginal }
    }

    fn plan(lm: &GgmlCharLM, vocab: &Vocab, ctx: &str, edges: &[mitsume_core::DagEdgeView], len: usize, cache: &mut ForwardDagCache) -> ForwardDagPlan {
        let positions = mitsume_core::expected_positions(edges, len);
        ForwardDagPlan::build(vocab, ctx, lm.max_context, edges, len, &positions, cache)
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-2, "off by {worst}: {got:?} instead of {want:?}");
    }

    /// Deleting the last kana can leave exactly the first edges of the lattice before it. The plan then reuses all it
    /// needs and has no mask, while the model has cached more than that.
    #[test]
    fn a_lattice_that_is_the_start_of_the_last_one_is_reused() {
        for sme2 in [true, false] {
            let Some((mut lm, vocab)) = nano(sme2) else { return };
            let ctx = "昨日の夜、ラーメンを食べるには";
            let long = [edge(0, 2, "橋", 0.4), edge(0, 2, "箸", 0.6), edge(2, 3, "が", 0.6), edge(2, 3, "蛾", 0.4)];
            let mut cache = ForwardDagCache::default();
            let first = plan(&lm, &vocab, ctx, &long, 3, &mut cache);
            lm.eval_dag_fwd(&first).unwrap();
            let short = plan(&lm, &vocab, ctx, &long[..2], 2, &mut cache);
            assert_eq!((short.reuse_tokens, short.mask.len()), (short.dag_toks.len(), 0));
            let reused = lm.eval_dag_fwd(&short).unwrap();
            // Typing on from there again.
            let again = plan(&lm, &vocab, ctx, &long, 3, &mut cache);
            let after = lm.eval_dag_fwd(&again).unwrap();

            let mut fresh = |edges: &[mitsume_core::DagEdgeView], len| {
                lm.clear_cache();
                let plan = plan(&lm, &vocab, ctx, edges, len, &mut ForwardDagCache::default());
                lm.eval_dag_fwd(&plan).unwrap()
            };
            assert_close(&reused, &fresh(&long[..2], 2));
            assert_close(&after, &fresh(&long, 3));
        }
    }

    /// What the model has cached is lost behind the plan's back: the conversion goes on, whole.
    #[test]
    fn a_conversion_recovers_from_a_lost_cache() {
        let Some(dir) = std::env::var_os("MITSUME_NANO_MODEL") else { return };
        let options = RuntimeOptions { device: DeviceMode::Cpu, ..RuntimeOptions::default() };
        let mut rt = GgmlRuntime::open(Path::new(&dir), options).unwrap();
        let reading: Vec<char> = "あしたのかいぎはなんじからですかしりょうをおくっておいてくださいよろしくおねがいします".chars().collect();
        let mut type_all = |lose: bool| {
            rt.clear_cache();
            let mut text = String::new();
            for end in 1..=reading.len() {
                let typed: String = reading[..end].iter().collect();
                if lose {
                    // The same reading once more plans to reuse everything.
                    rt.convert_live("", &typed, 1).unwrap();
                    let LmHolder::Shared(lm, _) = &mut rt.lm else { unreachable!() };
                    lm.clear_cache();
                }
                text = rt.convert_live("", &typed, 1).unwrap()[0].text.clone();
            }
            text
        };
        let want = type_all(false);
        assert!(want.contains("会議"), "{want}");
        assert_eq!(type_all(true), want);
    }

    /// Two contexts of characters the model does not know are the same to it, but not to the plan.
    #[test]
    fn a_plan_for_another_context_with_the_same_ids_is_masked_right() {
        for sme2 in [true, false] {
            let Some((mut lm, vocab)) = nano(sme2) else { return };
            let edges = [edge(0, 2, "橋", 0.4), edge(0, 2, "箸", 0.6), edge(2, 3, "が", 0.6), edge(2, 3, "蛾", 0.4)];
            let mut cache = ForwardDagCache::default();
            let first = plan(&lm, &vocab, "🦀", &edges, 3, &mut cache);
            let want = lm.eval_dag_fwd(&first).unwrap();
            let second = plan(&lm, &vocab, "🐙", &edges, 3, &mut cache);
            assert_eq!(first.prefix_ids, second.prefix_ids);
            assert_close(&lm.eval_dag_fwd(&second).unwrap(), &want);
        }
    }

    /// A plan that assumes what the model no longer has cached is an error, not the end of the process.
    #[test]
    fn a_plan_out_of_step_with_the_cache_is_an_error() {
        for sme2 in [true, false] {
            let Some((mut lm, vocab)) = nano(sme2) else { return };
            let edges = [edge(0, 2, "橋", 0.4), edge(0, 2, "箸", 0.6), edge(2, 3, "が", 0.6), edge(2, 3, "蛾", 0.4)];
            let mut cache = ForwardDagCache::default();
            let first = plan(&lm, &vocab, "前", &edges, 3, &mut cache);
            lm.eval_dag_fwd(&first).unwrap();
            lm.clear_cache();
            let all = plan(&lm, &vocab, "前", &edges, 3, &mut cache);
            assert!(lm.eval_dag_fwd(&all).is_err());
            let tail = [edge(0, 2, "橋", 0.4), edge(0, 2, "箸", 0.6), edge(2, 3, "を", 0.6), edge(2, 3, "尾", 0.4)];
            let part = plan(&lm, &vocab, "前", &tail, 3, &mut cache);
            assert!(part.reuse_tokens >= 2 && part.reuse_tokens < part.dag_toks.len());
            assert!(lm.eval_dag_fwd(&part).is_err());
        }
    }

    #[test]
    fn exact_batch_matches_single() {
        let Some(dir) = test_model_dir("mitsume-v1-medium") else {
            return;
        };
        let cfg: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let st = SafetensorsFile::open(&dir.join("model.safetensors")).unwrap();
        let vocab = Vocab::load(&dir.join("vocab.json")).unwrap();
        let vocab_chars: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json")).unwrap()).unwrap();
        let out_v = (vocab_chars.len() + 5) as i32;
        let lm_sec = cfg.lm.as_ref().unwrap();

        let mut fwd = GgmlCharLM::from_bundle(lm_sec.fwd.as_ref().unwrap(), "lm.fwd.", &st, out_v, QuantMode::F16, DeviceMode::Gpu, 0).unwrap();
        let rev = GgmlCharLM::from_bundle(lm_sec.rev.as_ref().unwrap(), "lm.rev.", &st, out_v, QuantMode::F16, DeviceMode::Gpu, 0).unwrap();

        let ctx = "ラーメンを食べるには";
        let cands = ["橋が必要だ。", "箸が必要だ。"];
        let p_batch = ExactForwardPlan::build(&vocab, ctx, fwd.max_context, &cands);
        let lp_batch = fwd.eval_exact_fwd(&p_batch).unwrap();
        let p0 = ExactForwardPlan::build(&vocab, ctx, fwd.max_context, &[cands[0]]);
        let p1 = ExactForwardPlan::build(&vocab, ctx, fwd.max_context, &[cands[1]]);
        let lp0 = fwd.eval_exact_fwd(&p0).unwrap()[0];
        let lp1 = fwd.eval_exact_fwd(&p1).unwrap()[0];
        eprintln!("EXACT_FWD batch={lp_batch:?} single=[{lp0}, {lp1}]");

        let r_batch = ExactReversePlan::build(&vocab, ctx, rev.rev_max_context, rev.rev_bos, &cands);
        let (ro_b, rc_b) = rev.eval_exact_rev(&r_batch).unwrap();
        let r0 = ExactReversePlan::build(&vocab, ctx, rev.rev_max_context, rev.rev_bos, &[cands[0]]);
        let r1 = ExactReversePlan::build(&vocab, ctx, rev.rev_max_context, rev.rev_bos, &[cands[1]]);
        let (ro0, rc0) = rev.eval_exact_rev(&r0).unwrap();
        let (ro1, rc1) = rev.eval_exact_rev(&r1).unwrap();
        eprintln!("EXACT_REV out batch={ro_b:?} single=[{}, {}]", ro0[0], ro1[0]);
        eprintln!("EXACT_REV ctx batch={rc_b:?} single=[{}, {}]", rc0[0], rc1[0]);

        assert!((lp_batch[0] - lp0).abs() < 1e-2, "fwd[0] mismatch: {} vs {}", lp_batch[0], lp0);
        assert!((lp_batch[1] - lp1).abs() < 1e-2, "fwd[1] mismatch: {} vs {}", lp_batch[1], lp1);
        assert!((ro_b[0] - ro0[0]).abs() < 1e-2, "rev_out[0] mismatch: {} vs {}", ro_b[0], ro0[0]);
        assert!((ro_b[1] - ro1[0]).abs() < 1e-2, "rev_out[1] mismatch: {} vs {}", ro_b[1], ro1[0]);
        assert!((rc_b[0] - rc0[0]).abs() < 1e-2, "rev_ctx[0] mismatch: {} vs {}", rc_b[0], rc0[0]);
        assert!((rc_b[1] - rc1[0]).abs() < 1e-2, "rev_ctx[1] mismatch: {} vs {}", rc_b[1], rc1[0]);
    }

    #[test]
    fn exact_batch_matches_single_cpu() {
        let Some(dir) = test_model_dir("mitsume-v1-xsmall") else {
            return;
        };
        let cfg: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let st = SafetensorsFile::open(&dir.join("model.safetensors")).unwrap();
        let vocab = Vocab::load(&dir.join("vocab.json")).unwrap();
        let vocab_chars: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json")).unwrap()).unwrap();
        let out_v = (vocab_chars.len() + 5) as i32;
        let sc = cfg.lm.as_ref().unwrap().shared.as_ref().unwrap();

        let mut lm = GgmlCharLM::from_bundle(sc, "lm.shared.", &st, out_v, QuantMode::Q8_0, DeviceMode::Cpu, 0).unwrap();
        let ctx = "ラーメンを食べるには";
        let cands = ["橋が必要だ。", "箸が必要だ。"];
        let p_batch = ExactForwardPlan::build(&vocab, ctx, lm.max_context, &cands);
        let lp_batch = lm.eval_exact_fwd(&p_batch).unwrap();
        let p0 = ExactForwardPlan::build(&vocab, ctx, lm.max_context, &[cands[0]]);
        let p1 = ExactForwardPlan::build(&vocab, ctx, lm.max_context, &[cands[1]]);
        let lp0 = lm.eval_exact_fwd(&p0).unwrap()[0];
        let lp1 = lm.eval_exact_fwd(&p1).unwrap()[0];
        assert!((lp_batch[0] - lp0).abs() < 1e-2, "cpu fwd[0] mismatch: {} vs {}", lp_batch[0], lp0);
        assert!((lp_batch[1] - lp1).abs() < 1e-2, "cpu fwd[1] mismatch: {} vs {}", lp_batch[1], lp1);

        let r_batch = ExactReversePlan::build(&vocab, ctx, lm.rev_max_context, lm.rev_bos, &cands);
        let (ro_b, rc_b) = lm.eval_exact_rev(&r_batch).unwrap();
        let r0 = ExactReversePlan::build(&vocab, ctx, lm.rev_max_context, lm.rev_bos, &[cands[0]]);
        let r1 = ExactReversePlan::build(&vocab, ctx, lm.rev_max_context, lm.rev_bos, &[cands[1]]);
        let (ro0, rc0) = lm.eval_exact_rev(&r0).unwrap();
        let (ro1, rc1) = lm.eval_exact_rev(&r1).unwrap();
        assert!((ro_b[0] - ro0[0]).abs() < 1e-2, "cpu rev_out[0] mismatch: {} vs {}", ro_b[0], ro0[0]);
        assert!((ro_b[1] - ro1[0]).abs() < 1e-2, "cpu rev_out[1] mismatch: {} vs {}", ro_b[1], ro1[0]);
        assert!((rc_b[0] - rc0[0]).abs() < 1e-2, "cpu rev_ctx[0] mismatch: {} vs {}", rc_b[0], rc0[0]);
        assert!((rc_b[1] - rc1[0]).abs() < 1e-2, "cpu rev_ctx[1] mismatch: {} vs {}", rc_b[1], rc1[0]);
    }

    /// Without a usable GPU, `Auto` runs the same CPU kernels as `Cpu`. (Not on ARM64 other than Apple's, where the
    /// direct matmuls have no NEON kernels and `Auto` keeps ggml's.)
    #[test]
    #[cfg(any(target_arch = "x86_64", target_vendor = "apple"))]
    fn auto_without_gpu_uses_the_cpu_kernels() {
        let Some(dir) = test_model_dir("mitsume-v1-nano") else {
            return;
        };
        let cfg: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let st = SafetensorsFile::open(&dir.join("model.safetensors")).unwrap();
        let sc = cfg.lm.as_ref().unwrap().shared.as_ref().unwrap();
        for quant in [QuantMode::F16, QuantMode::Q8_0] {
            let backend = |device| {
                GgmlCharLM::from_bundle(sc, "lm.shared.", &st, sc.vocab_size, quant, device, 0).unwrap().backend_name()
            };
            let auto = backend(DeviceMode::Auto);
            if ["ggml-metal", "ggml-cuda", "ggml-vulkan"].contains(&auto.as_str()) {
                return;
            }
            assert_eq!(auto, backend(DeviceMode::Cpu), "{quant:?}");
        }
    }

    #[test]
    fn mlx_quantized_model_matches_fp16() {
        let (Some(dir_fp16), Some(dir_mlx)) = (
            test_model_dir("mitsume-v1-xsmall"),
            test_model_dir("mitsume-v1-xsmall-mlx"),
        ) else {
            return;
        };
        let cfg_fp16: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir_fp16.join("config.json")).unwrap()).unwrap();
        let cfg_mlx: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir_mlx.join("config.json")).unwrap()).unwrap();
        let st_fp16 = SafetensorsFile::open(&dir_fp16.join("model.safetensors")).unwrap();
        let st_mlx = SafetensorsFile::open(&dir_mlx.join("model.safetensors")).unwrap();
        let vocab = Vocab::load(&dir_fp16.join("vocab.json")).unwrap();
        let vocab_chars: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir_fp16.join("vocab.json")).unwrap()).unwrap();
        let out_v = (vocab_chars.len() + 5) as i32;
        let sc_fp16 = cfg_fp16.lm.as_ref().unwrap().shared.as_ref().unwrap();
        let sc_mlx = cfg_mlx.lm.as_ref().unwrap().shared.as_ref().unwrap();

        let mut lm_fp16 = GgmlCharLM::from_bundle(sc_fp16, "lm.shared.", &st_fp16, out_v, QuantMode::Q8_0, DeviceMode::Cpu, 0).unwrap();
        let mut lm_mlx = GgmlCharLM::from_bundle(sc_mlx, "lm.shared.", &st_mlx, out_v, QuantMode::Q8_0, DeviceMode::Cpu, 0).unwrap();

        let ctx = "ラーメンを食べるには";
        let cands = ["橋が必要だ。", "箸が必要だ。"];
        let plan = ExactForwardPlan::build(&vocab, ctx, lm_fp16.max_context, &cands);
        let lp_fp16 = lm_fp16.eval_exact_fwd(&plan).unwrap();
        let lp_mlx = lm_mlx.eval_exact_fwd(&plan).unwrap();
        assert!(lp_mlx[1] > lp_mlx[0] + 2.0, "mlx model should strongly prefer 箸 over 橋: {lp_mlx:?}");
        assert!((lp_mlx[0] - lp_fp16[0]).abs() < 0.5, "mlx[0] vs fp16[0]: {} vs {}", lp_mlx[0], lp_fp16[0]);
        assert!((lp_mlx[1] - lp_fp16[1]).abs() < 0.5, "mlx[1] vs fp16[1]: {} vs {}", lp_mlx[1], lp_fp16[1]);
    }

    #[test]
    fn incremental_prefix_kv_extension_matches_fresh() {
        let Some(dir) = test_model_dir("mitsume-v1-xsmall") else {
            return;
        };
        let cfg: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let st = SafetensorsFile::open(&dir.join("model.safetensors")).unwrap();
        let vocab = Vocab::load(&dir.join("vocab.json")).unwrap();
        let vocab_chars: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json")).unwrap()).unwrap();
        let out_v = (vocab_chars.len() + 5) as i32;
        let sc = cfg.lm.as_ref().unwrap().shared.as_ref().unwrap();

        let mut lm = GgmlCharLM::from_bundle(sc, "lm.shared.", &st, out_v, QuantMode::Q8_0, DeviceMode::Cpu, 0).unwrap();
        let ctx1 = "昨日の夜、ラーメンを食べるには";
        let ctx2 = "昨日の夜、ラーメンを食べるには新しい";

        // 1. Test eval_dag_fwd incremental prefix extension vs fresh uncached
        let edges = vec![
            mitsume_core::DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "橋".into(), attn_marginal: 0.4 },
            mitsume_core::DagEdgeView { lattice_start: 0, lattice_end: 2, surface: "箸".into(), attn_marginal: 0.6 },
            mitsume_core::DagEdgeView { lattice_start: 2, lattice_end: 3, surface: "が".into(), attn_marginal: 0.99 },
        ];
        let pos_map = mitsume_core::expected_positions(&edges, 3);
        let mut cache = ForwardDagCache::default();
        let p1 = ForwardDagPlan::build(&vocab, ctx1, lm.max_context, &edges, 3, &pos_map, &mut cache);
        let _ = lm.eval_dag_fwd(&p1).unwrap();
        let p2_ext = ForwardDagPlan::build(&vocab, ctx2, lm.max_context, &edges, 3, &pos_map, &mut cache);
        let lp_ext = lm.eval_dag_fwd(&p2_ext).unwrap();

        lm.clear_cache();
        cache.clear();
        let p2_fresh = ForwardDagPlan::build(&vocab, ctx2, lm.max_context, &edges, 3, &pos_map, &mut cache);
        let lp_fresh = lm.eval_dag_fwd(&p2_fresh).unwrap();
        assert_eq!(lp_ext.len(), lp_fresh.len());
        let max_diff = lp_ext
            .iter()
            .zip(lp_fresh.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-2, "incremental DAG prefix extension max diff = {max_diff}");

        // 2. Test prefill_prefix incremental extension + eval_exact_fwd vs fresh
        lm.clear_cache();
        let (_, ids1) = encode_forward_prefix(&vocab, ctx1, lm.max_context);
        let (_, ids2) = encode_forward_prefix(&vocab, ctx2, lm.max_context);
        lm.prefill_prefix(&ids1);
        lm.prefill_prefix(&ids2);
        let cands = ["橋が必要だ。", "箸が必要だ。"];
        let ep = ExactForwardPlan::build(&vocab, ctx2, lm.max_context, &cands);
        let ep_ext = lm.eval_exact_fwd(&ep).unwrap();

        lm.clear_cache();
        let ep_fresh = lm.eval_exact_fwd(&ep).unwrap();
        for i in 0..cands.len() {
            assert!(
                (ep_ext[i] - ep_fresh[i]).abs() < 0.05,
                "prefill_prefix ext[{i}] mismatch: {} vs {}",
                ep_ext[i],
                ep_fresh[i]
            );
        }
    }
}
