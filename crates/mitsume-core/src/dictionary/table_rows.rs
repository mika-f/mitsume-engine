//! Optional surface-embedding table index: maps each dictionary surface string to its row in an external
//! surface vector table. Stored as optional sections at the end of the dictionary file, after the surfaces blob
//! (padded to a multiple of 4):
//!
//! | section | contents |
//! |---|---|
//! | rows [S] u32 | the table row of each surface id (`u32::MAX`: not in the table) |
//! | slots [H] u32 | a hash index of the surfaces: surface id + 1, or 0 for an empty slot (H a power of two) |
//!
//! Header field 8 holds H (0: no table rows), field 9 the table's row count. The reference looks every edge up by its
//! surface string (exactly, rule-made edges too), so the index is by string: FNV-1a (64 bits) of the UTF-8 bytes,
//! probed linearly. Files without the sections (field 8 is 0, as in every older file) open as before.

use rustc_hash::FxHashMap;

use super::Dictionary;
use crate::error::{Error, Result};

/// Where the sections are in the file.
#[derive(Clone, Copy)]
pub(super) struct TableRows {
    pub(super) rows: usize,
    pub(super) slots: usize,
    pub(super) mask: usize,
    /// The table's row count.
    pub(super) count: usize,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

impl Dictionary {
    fn surface_bytes(&self, id: usize) -> &[u8] {
        let (start, end) = self.offsets_at(self.surface_offsets, id);
        self.slice(&self.surfaces_blob, start, end)
    }

    /// The row count of the surface table this dictionary was given rows for (`with_table_rows`), if any.
    pub fn table_row_count(&self) -> Option<usize> {
        self.table.map(|t| t.count)
    }

    /// The surface table's row of `surface` (an exact match of the string), if the dictionary has table rows and the
    /// surface is in the table.
    pub fn table_row(&self, surface: &str) -> Option<u32> {
        let table = self.table?;
        let mut slot = fnv1a(surface.as_bytes()) as usize & table.mask;
        // a damaged file may have no empty slot: at most one pass over them
        for _ in 0..=table.mask {
            let value = self.u32_at(table.slots, slot);
            if value == 0 {
                return None;
            }
            let id = value - 1;
            if id < self.surface_count && self.surface_bytes(id) == surface.as_bytes() {
                let row = self.u32_at(table.rows, id);
                return (row < table.count).then_some(row as u32);
            }
            slot = (slot + 1) & table.mask;
        }
        None
    }

    /// Rebuilds the dictionary binary with rows mapped from `table` (one surface string per row) in place of any
    /// previous surface table. Also returns how many dictionary surfaces the table lacks and how many table surfaces
    /// the dictionary lacks.
    pub fn with_table_rows<'a>(&self, table: impl IntoIterator<Item = &'a str>) -> Result<(Vec<u8>, usize, usize)> {
        let mut row_of: FxHashMap<&[u8], u32> = FxHashMap::default();
        let mut count = 0usize;
        for surface in table {
            row_of.entry(surface.as_bytes()).or_insert(count as u32);
            count += 1;
        }
        if count >= u32::MAX as usize {
            return Err(Error::InvalidArgument(format!("a table of {count} rows")));
        }
        let surfaces = self.surface_count;
        let slots = (surfaces + surfaces / 2).next_power_of_two().max(2);
        let mut rows = vec![u32::MAX; surfaces];
        let mut index = vec![0u32; slots];
        let mut found = 0;
        for (id, row) in rows.iter_mut().enumerate() {
            let bytes = self.surface_bytes(id);
            if let Some(&r) = row_of.get(bytes) {
                *row = r;
                found += 1;
            }
            let mut slot = fnv1a(bytes) as usize & (slots - 1);
            while index[slot] != 0 {
                slot = (slot + 1) & (slots - 1);
            }
            index[slot] = id as u32 + 1;
        }
        let mut out = self.bytes[..self.surfaces_blob.end].to_vec();
        out[8 + 4 * 8..8 + 4 * 9].copy_from_slice(&(slots as u32).to_le_bytes());
        out[8 + 4 * 9..8 + 4 * 10].copy_from_slice(&(count as u32).to_le_bytes());
        out.resize(out.len().next_multiple_of(4), 0);
        out.reserve(4 * (surfaces + slots));
        rows.iter().chain(&index).for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        Ok((out, surfaces - found, count - found))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{for_tests, Dictionary};

    #[test]
    fn surfaces_find_their_table_rows() {
        let dictionary = Dictionary::from_bytes(for_tests(&[
            ("かんじ", &[("漢字", 1000), ("感じ", 2000)]),
            ("かん", &[("缶", 1000), ("感じ", 3000)]),
        ]))
        .unwrap();
        assert_eq!(dictionary.table_row_count(), None);
        assert_eq!(dictionary.table_row("漢字"), None);
        let (bytes, lacking, extra) = dictionary.with_table_rows(["ノ", "感じ", "漢字", "ア"]).unwrap();
        assert_eq!((lacking, extra), (1, 2), "缶 is not in the table; ノ and ア are not in the dictionary");
        let with = Dictionary::from_bytes(bytes).unwrap();
        assert_eq!(with.table_row_count(), Some(4));
        assert_eq!(with.table_row("漢字"), Some(2));
        assert_eq!(with.table_row("感じ"), Some(1));
        assert_eq!(with.table_row("缶"), None, "in the dictionary, not in the table");
        assert_eq!(with.table_row("ノ"), None, "only dictionary surfaces are indexed");
        assert_eq!(with.table_row(""), None);
        // the rest of the dictionary reads as before
        let i = with.lookup("かんじ").unwrap();
        assert_eq!(with.mozc(i).collect::<Vec<_>>(), [("漢字", 1000), ("感じ", 2000)]);
        // rows given again replace the old ones
        let (again, _, _) = with.with_table_rows(["缶"]).unwrap();
        let again = Dictionary::from_bytes(again).unwrap();
        assert_eq!((again.table_row("缶"), again.table_row("漢字")), (Some(0), None));
    }
}
