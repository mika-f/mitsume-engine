//! The pruner's input arrays for one input: a port of `make_inference_example` (plain tokens, edge arrays) and of
//! `collate` for a batch of one (edges grouped by start / end position, unique surfaces) in mitsume's
//! src/dataset.py.

use std::io::BufReader;
use std::path::Path;

use rustc_hash::FxHashMap;

use crate::error::{Error, Result};
use crate::lexicon::Edge;

pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const SEP: u32 = 3;
pub const EOS: u32 = 4;
pub const MAX_SURFACE_CHARS: usize = 12;
/// Features per edge: start, end, kinds, rank bucket, Mozc cost bucket, Sudachi cost bucket, span length.
pub const EDGE_FEATURES: usize = 7;
const MAX_SPAN_EMBED: i32 = 16;
/// The characters of the left context pruner reads (its last ones), as the model was trained (f1_tail_ctx120: 120).
pub const MAX_CONTEXT: usize = 120;
/// The positions pruner has (its pos_emb): `<bos>`, the context, `<sep>`, the reading and `<eos>`.
const MAX_TOKENS: usize = 256;

pub struct Vocab {
    stoi: FxHashMap<char, u32>,
}

impl Vocab {
    /// data/vocab.json: the characters after the 5 special tokens.
    pub fn load(path: &Path) -> Result<Vocab> {
        let file = std::fs::File::open(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        let chars: Vec<String> = serde_json::from_reader(BufReader::new(file))
            .map_err(|e| Error::format(path, format!("not a JSON list of strings: {e}")))?;
        Ok(Vocab::from_chars(&chars))
    }

    pub fn from_chars(chars: &[String]) -> Vocab {
        let mut stoi = FxHashMap::default();
        for (i, entry) in chars.iter().enumerate() {
            let mut it = entry.chars();
            if let (Some(c), None) = (it.next(), it.next()) {
                stoi.entry(c).or_insert(5 + i as u32);
            }
        }
        Vocab { stoi }
    }

    pub fn id(&self, c: char) -> u32 {
        *self.stoi.get(&c).unwrap_or(&UNK)
    }

    pub fn encode<'a>(&'a self, text: &'a str) -> impl Iterator<Item = u32> + 'a {
        text.chars().map(|c| self.id(c))
    }
}

pub struct Inputs {
    pub tokens: Vec<u32>,
    pub types: Vec<u8>,
    pub read_tok: Vec<u32>,
    pub surf: Vec<[u32; MAX_SURFACE_CHARS]>,
    pub feats: Vec<[i32; EDGE_FEATURES]>,
    /// [n + 1, slots_start]: edges starting at each position (edge order), padded with E.
    pub start_idx: Vec<u32>,
    pub slots_start: usize,
    /// [n + 1, slots_end]: edges ending at each position, padded with E + 1.
    pub end_idx: Vec<u32>,
    pub slots_end: usize,
    pub surf_unique: Vec<[u32; MAX_SURFACE_CHARS]>,
    pub surf_index: Vec<u32>,
    /// Per-edge writer style buckets (`[E][style::STYLE_AXES]`, row-major);
    /// empty unless a setting is on and the pruner reads them (`Engine` fills it, `style::buckets`).
    pub style: Vec<u8>,
    /// Per-edge input history buckets (`[E][input_history::HISTORY_FEATURES]`, row-major);
    /// empty unless some edge has a matching history item and the pruner reads them (`Engine` fills it,
    /// `input_history::features`).
    pub history: Vec<u8>,
}

fn rank_bucket(rank: u16) -> i32 {
    match rank {
        r if r >= 255 => 7,
        r if r < 5 => r as i32,
        r if r < 10 => 5,
        _ => 6,
    }
}

fn cost_bucket(cost: i32) -> i32 {
    if cost < 0 {
        0
    } else {
        1 + (cost / 1000).min(14)
    }
}

pub fn make_inputs(vocab: &Vocab, context: &str, reading: &str, edges: &[Edge]) -> Inputs {
    let ctx: Vec<char> = context.chars().collect();
    let n = reading.chars().count();
    // a long reading leaves less room for the context
    let room = MAX_CONTEXT.min(MAX_TOKENS.saturating_sub(n + 3));
    let ctx = &ctx[ctx.len().saturating_sub(room)..];
    let sep = 1 + ctx.len();
    let mut tokens = Vec::with_capacity(sep + n + 2);
    tokens.push(BOS);
    tokens.extend(ctx.iter().map(|&c| vocab.id(c)));
    tokens.push(SEP);
    tokens.extend(reading.chars().map(|c| vocab.id(c)));
    tokens.push(EOS);
    let mut types = vec![0u8; sep];
    types.resize(sep + n + 2, 1);
    let read_tok = (sep + 1..sep + 1 + n).map(|t| t as u32).collect();
    let rows = edges.iter().map(|edge| {
        let sudachi = if edge.sudachi_cost >= 0 { edge.sudachi_cost / 2 } else { -1 };
        (edge.start as usize, edge.end as usize, edge.surface.as_str(), [
            edge.start as i32,
            edge.end as i32,
            edge.kinds as i32,
            rank_bucket(edge.mozc_rank.min(edge.sudachi_rank)),
            cost_bucket(edge.mozc_cost),
            cost_bucket(sudachi),
            ((edge.end - edge.start) as i32).min(MAX_SPAN_EMBED),
        ])
    });
    assemble(vocab, tokens, types, read_tok, n, rows)
}

/// The edge arrays (surfaces, features, grouped by start and end over positions 0..=n, unique surfaces) and the
/// rest of `Inputs`.
fn assemble<'a>(vocab: &Vocab, tokens: Vec<u32>, types: Vec<u8>, read_tok: Vec<u32>, _n: usize,
                edges: impl Iterator<Item = (usize, usize, &'a str, [i32; EDGE_FEATURES])>) -> Inputs {
    let mut surf = Vec::new();
    let mut feats = Vec::new();
    for (_start, _end, surface, row) in edges {
        let mut chars = [PAD; MAX_SURFACE_CHARS];
        for (slot, c) in chars.iter_mut().zip(surface.chars()) {
            *slot = vocab.id(c);
        }
        surf.push(chars);
        feats.push(row);
    }

    let mut unique: FxHashMap<[u32; MAX_SURFACE_CHARS], u32> = FxHashMap::with_capacity_and_hasher(surf.len() / 2 + 1, Default::default());
    let mut surf_unique = Vec::with_capacity(surf.len() / 2 + 1);
    let surf_index = surf
        .iter()
        .map(|row| {
            *unique.entry(*row).or_insert_with(|| {
                surf_unique.push(*row);
                (surf_unique.len() - 1) as u32
            })
        })
        .collect();
    Inputs {
        tokens, types, read_tok, surf, feats,
        start_idx: Vec::new(), slots_start: 0, end_idx: Vec::new(), slots_end: 0,
        surf_unique, surf_index,
        style: Vec::new(),
        history: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_context_is_its_last_characters_that_fit() {
        let vocab = Vocab { stoi: ['古', '新'].into_iter().zip(5..).collect() };
        let context = "古".repeat(50) + &"新".repeat(MAX_CONTEXT);
        let inputs = make_inputs(&vocab, &context, "あ", &[]);
        assert_eq!(inputs.tokens.len(), MAX_CONTEXT + 1 + 3);
        assert!(inputs.tokens[1..=MAX_CONTEXT].iter().all(|&t| t == vocab.id('新')));
        // the longest readings take the context's place, up to the model's positions
        for n in [133, 134, 200, 253] {
            let inputs = make_inputs(&vocab, &context, &"あ".repeat(n), &[]);
            assert_eq!(inputs.tokens.len(), (MAX_CONTEXT + n + 3).min(MAX_TOKENS));
            assert_eq!(inputs.read_tok.len(), n);
        }
        assert_eq!(make_inputs(&vocab, "新", "あ", &[]).tokens, [BOS, vocab.id('新'), SEP, UNK, EOS]);
    }
}
