use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub model: String,
    pub pruner: PrunerConfigJson,
    pub lm: Option<LmSectionJson>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LmSectionJson {
    pub shared: Option<CharLmConfigJson>,
    pub fwd: Option<CharLmConfigJson>,
    pub rev: Option<CharLmConfigJson>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerConfigJson {
    pub layers: i32,
    pub heads: i32,
    pub d_model: i32,
    pub rank: i32,
    pub max_tokens: i32,
    pub bos: Vec<f32>,
    pub eos: Vec<f32>,
    pub inter_layer: Option<i32>,
    pub self_cond: Option<bool>,
    pub inter_bos: Option<Vec<f32>>,
    pub inter_eos: Option<Vec<f32>>,
    pub surface_buckets: Option<i32>,
    pub word_hash: Option<Vec<Vec<i64>>>,
    pub head: Option<PrunerHeadJson>,
    pub style: Option<PrunerStyleJson>,
    pub history: Option<PrunerHistoryJson>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerHeadJson {
    #[serde(rename = "type")]
    pub kind: String,
    pub layers: i32,
    pub heads: i32,
    pub ffn: i32,
    pub per_char: f64,
    pub min_keep: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerStyleJson {
    pub scale: f32,
    pub axes: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerHistoryJson {
    pub scale: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CharLmConfigJson {
    pub name: Option<String>,
    pub d_model: i32,
    pub layers: i32,
    pub heads: i32,
    pub kv_heads: Option<i32>,
    #[serde(default)]
    pub ffn: i32,
    pub vocab_size: i32,
    pub max_context: i32,
    pub rev_max_context: Option<i32>,
    pub rev_bos: Option<i32>,
    pub weight: Option<f32>,
    pub rev_ctx_weight: Option<f32>,
    pub crf_weight: Option<f32>,
    pub exact_pruner_weight: Option<f32>,
    pub gate: Option<f32>,
    pub layer_map: Option<Vec<i32>>,
    pub attn_map: Option<Vec<i32>>,
    pub ffn_map: Option<Vec<i32>>,
    pub shared_bidir: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct SafetensorEntry {
    pub dtype: i32, // 0=F32, 1=F16, 2=I8, 3=U32
    pub shape: Vec<i64>,
    pub start: usize,
    pub end: usize,
}

pub struct SafetensorsFile {
    pub mmap: Mmap,
    pub data_offset: usize,
    pub entries: HashMap<String, SafetensorEntry>,
}

#[derive(Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<i64>,
    data_offsets: [usize; 2],
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        if mmap.len() < 8 {
            return Err(format!("{}: truncated safetensors header", path.display()));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8 + header_len;
        if data_offset > mmap.len() {
            return Err(format!("{}: invalid safetensors header length", path.display()));
        }
        let header_val: serde_json::Value = serde_json::from_slice(&mmap[8..data_offset])
            .map_err(|e| format!("{}: parse header: {e}", path.display()))?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| format!("{}: header not JSON object", path.display()))?;
        let mut entries = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let info: RawTensorInfo = serde_json::from_value(v.clone())
                .map_err(|e| format!("{}: tensor {k}: {e}", path.display()))?;
            let dtype = match info.dtype.as_str() {
                "F32" => 0,
                "F16" => 1,
                "I8" => 2,
                "U32" => 3,
                other => return Err(format!("{}: unsupported dtype {other} for {k}", path.display())),
            };
            entries.insert(
                k.clone(),
                SafetensorEntry {
                    dtype,
                    shape: info.shape,
                    start: data_offset + info.data_offsets[0],
                    end: data_offset + info.data_offsets[1],
                },
            );
        }
        Ok(Self { mmap, data_offset, entries })
    }
}
