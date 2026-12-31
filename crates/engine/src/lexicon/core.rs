use super::binary as lexbin;
use super::binary::digits;
use super::startup::CoreSliceOrTemp;
use super::{
    CoreStartupView, Ent, Error, KeyIds, ManualSet, OwnedBytes, Reading, VariantRow, WordBuf, be64_prefix, key_at,
    key_at_cached, le32, le64, read_word_buf_from_block_file, reading_at, reading_at_cached, search, search_range,
};
use crate::block_cache;
use std::collections::{HashMap, HashSet};

/// A core's tables as the builder makes them (layout in docs/spec/lexicon-and-packs.md §1.3): syllables are interned ids; readings are sorted
/// id sequences with contiguous entry ranges; words live in one string pool. `Core::from_parts` writes them into one `SJLX0001` image
/// (docs/spec/lexicon-binary.md) and reads the core from it; `Core::to_parts` decodes them back.
pub(crate) struct CoreParts {
    pub(crate) max_len: usize,
    pub(crate) syl_ids: HashMap<String, u32>,
    pub(crate) syl_names: Vec<String>,
    pub(crate) key_pool: Vec<u32>,
    pub(crate) readings: Vec<Reading>,
    pub(crate) ents: Vec<Ent>,
    pub(crate) words: String,
    /// Entry positions of each distinct word's by_word winner, sorted by word bytes.
    pub(crate) by_word: Vec<u32>,
    /// The overlay rows tagged `manual`, as parsed.
    pub(crate) manual: ManualSet,
    /// The variant-order rows (docs/spec/decoder.md §2.3) the lexicon was built with, each with its reading index, in the table's row order
    /// (the order `lm.rs` applies them and `variant_rows` lists them); empty without a table.
    pub(crate) variants: Vec<(usize, VariantRow)>,
    /// The colloquial rows (overlay rows tagged `tone3::COLLOQ_TAG`; docs/spec/decoder.md §8.7), kept apart from everything above: their readings sorted like
    /// `readings` (keys in `key_pool`, entries in `ents[main_ents..]`), and the syllables only they use, numbered after `syl_names`. Nothing but
    /// `colloq_range` finds them, so a lexicon read without it is the lexicon without these rows (the switch off, `Engine::set_tone3`).
    pub(crate) colloq: Vec<Reading>,
    pub(crate) colloq_syls: HashMap<String, u32>,
    pub(crate) main_ents: usize,
    /// Bit `wi` is set when the `wi`-th word of `by_word` came in through overlay-add.tsv or an enabled pack and mcbpmf-data.txt lacks it
    /// (`is_overlay_only`; the colloquial term's k, docs/spec/semantic-rerank.md §4). Sandhi, names and `--extra-overlay` rows do not set it.
    /// A core is built from the always-on files, so only overlay-add.tsv rows (and the packs' rows of a lexicon parsed from one text) set it here.
    pub(crate) overlay_bits: Vec<u64>,
    /// The words of that kind that sit in no `by_word` entry: colloquial-tagged rows the lexicon dropped (their word does not have one
    /// character per syllable). Sorted; empty for the shipped data.
    pub(crate) overlay_extra: Box<[Box<str>]>,
    /// Length of the string pool after the base rows (the rows before the overlay): an entry whose string starts below it is a base row.
    pub(crate) base_pool: u32,
    /// The digit table's eight sections (`digits::DigitTable::sections`), all empty for none: what `lexbin build` adds from `digits.tsv`. The
    /// lexicon's own text gives none (the engine reads `digits.tsv` itself on the text route).
    pub(crate) digits: [Vec<u8>; digits::NSEC],
    pub(crate) curated_bits: Vec<u64>,
    pub(crate) pred_excl: Vec<(u32, u32)>,
    pub(crate) base_mass: Vec<lexbin::derived::BaseMassRow>,
}

/// The bytes a core reads its large tables from: one `SJLX0001` image (docs/spec/lexicon-binary.md), built in memory from the text
/// (`Core::from_parts`), read on demand through the global `BlockCache` from `lexicon-core.sjlx` (`lexbin::open`, memory first), or that
/// file kept mapped (`OwnedBytes::Map`, speed first; docs/spec/c-abi.md §5.6).
pub(crate) enum CoreBytes {
    Owned(OwnedBytes),
    Cached(block_cache::BlockFile),
}

/// Where a table read in place sits in the image: its first byte and how many elements it has.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Tab {
    pub(crate) off: usize,
    pub(crate) n: usize,
}

/// The always-on lexicon, read-only and shared (`CoreParts` is what it holds). The large tables (`readings`, `ents`, the string pool `words`,
/// `by_word`, `colloq`, `overlay_bits`, the key pool) stay in the image and each element is decoded little-endian where it is read; the syllable
/// tables and the small tables are decoded to the heap when the core is made (docs/spec/lexicon-binary.md §5).
pub(crate) struct Core {
    pub(crate) bytes: CoreBytes,
    pub(crate) max_len: usize,
    pub(crate) syl_ids: HashMap<String, u32>,
    pub(crate) syl_names: Vec<String>,
    pub(crate) key_pool: Tab,
    pub(crate) readings: Tab,
    pub(crate) ents: Tab,
    pub(crate) words: Tab,
    pub(crate) by_word: Tab,
    pub(crate) manual: ManualSet,
    pub(crate) variants: Vec<(usize, VariantRow)>,
    pub(crate) colloq: Tab,
    pub(crate) colloq_syls: HashMap<String, u32>,
    pub(crate) main_ents: usize,
    pub(crate) overlay_bits: Tab,
    pub(crate) overlay_extra: Box<[Box<str>]>,
    pub(crate) base_pool: u32,
    /// Where the digit table's eight sections sit in the image (docs/spec/lexicon-binary.md §4.4); all empty for an image without a table.
    /// `digits::DigitTable::of_core` reads them in place.
    pub(crate) digits: digits::Secs,
    pub(crate) curated_bits: Tab,
    pub(crate) pred_excl: Tab,
    pub(crate) base_mass: Tab,
    /// The digit table's `Head` computed once during `CoreView::validate` (`digits::check`), cached so `DigitTable::of_core` needs no
    /// second scan of `SEC_W`/`SEC_P_INNER` on the sealed mapping.
    pub(crate) digits_head: Option<digits::Head>,
    /// Built only for a core read through `BlockCache`.
    pub(crate) digits_fences: Option<digits::DigitFences>,
    /// The image's header fields that are not tables (docs/spec/lexicon-binary.md §2).
    pub(crate) meta: lexbin::Meta,
    /// Content SHA-256 captured from the `lexicon-core.sjlx` header during `lexbin::open`; `None` for in-memory (`CoreBytes::Owned`) cores.
    pub(crate) image_hash: Option<[u8; 32]>,
    /// L1-resident directory (`syl_names.len() + 1` entries, ~5.7 KiB): `first_syl_off[s]..first_syl_off[s + 1]`
    /// is the exact contiguous range in `SEG_READINGS` whose first syllable ID is `s`.
    pub(crate) first_syl_off: Box<[u32]>,
    /// L1-resident fence keys (`by_word.n.div_ceil(256)` entries, ~12–16 KiB): right-zero-padded big-endian
    /// first 8 bytes of every 256th word in `SEG_BY_WORD` (populated only when `words` has no NUL byte).
    pub(crate) by_word_fence: Box<[u64]>,
}

impl CoreParts {
    pub(crate) fn key_of(&self, r: &Reading) -> &[u32] {
        &self.key_pool[r.key_off as usize..(r.key_off + r.key_len) as usize]
    }
    pub(crate) fn ids(&self, syls: &[String]) -> Vec<u32> {
        syls.iter().map(|s| self.syl_ids.get(s).copied().unwrap_or(u32::MAX)).collect()
    }
    pub(crate) fn find(&self, ids: &[u32]) -> Option<usize> {
        self.readings.binary_search_by(|r| self.key_of(r).cmp(ids)).ok()
    }
}

impl Core {
    /// The core of `parts`, its tables written into one in-memory image (the text route; no file, no hash checked). The tables are consumed
    /// while the image is written (`encode_unhashed`). Text past a cap that `lexbin::decode` counts (or an image past `MAX_FILE`, `LexiconCap(Size)`
    /// from `container`) is an error. The text route never runs `Core::validate`: the invariants only it checks (a reading of over 64
    /// syllables, a syllable name over 32 bytes or with a control character) are enforced by `lexbin build` and by loading a file.
    pub(crate) fn from_parts(parts: CoreParts) -> Result<Core, Error> {
        let max_len = parts.max_len;
        let image = lexbin::encode_unhashed(parts, &lexbin::Meta::default());
        let mut core = lexbin::decode(CoreBytes::Owned(image.into_boxed_slice().into())).map_err(Error::LexiconCap)?;
        core.build_lookup_dirs_owned();
        debug_assert_eq!(core.max_len, max_len, "the decoded max_len is the builder's");
        Ok(core)
    }
    pub(crate) const BY_WORD_STRIDE: usize = 256;

    /// Build `first_syl_off` and `by_word_fence` when backed by `CoreBytes::Owned`.
    fn build_lookup_dirs_owned(&mut self) {
        let (fso, bwf) = match &self.bytes {
            CoreBytes::Owned(b) => self.compute_lookup_dirs(b),
            CoreBytes::Cached(_) => return,
        };
        self.first_syl_off = fso;
        self.by_word_fence = bwf;
    }

    /// Build tiny L1-resident directory arrays (`first_syl_off` ~5.7 KiB, `by_word_fence` ~12–16 KiB)
    /// over already-validated image bytes `b` so `Core::find` and `Core::word_index` narrow every
    /// binary search to 1–2 contiguous 4 KiB blocks instead of spanning the whole file.
    pub(crate) fn build_lookup_dirs(&mut self, b: &[u8]) {
        let (fso, bwf) = self.compute_lookup_dirs(b);
        self.first_syl_off = fso;
        self.by_word_fence = bwf;
    }

    pub(crate) fn compute_lookup_dirs(&self, b: &[u8]) -> (Box<[u32]>, Box<[u64]>) {
        // 1) `first_syl_off`: `first_syl_off[s]..first_syl_off[s + 1]` is the contiguous range of
        //    `SEG_READINGS` whose first syllable ID is `s`.
        let s = self.syl_names.len();
        let first_syl_off = if s > 0 && self.readings.n > 0 && self.readings.n <= u32::MAX as usize {
            let mut dir = vec![0u32; s + 1];
            let mut cur = 0usize;
            let mut prev_s0 = 0usize;
            let mut ok = true;
            for i in 0..self.readings.n {
                let r = reading_at(b, self.readings, i);
                if r.key_len == 0
                    || (r.key_off as usize).checked_add(r.key_len as usize).is_none_or(|e| e > self.key_pool.n)
                {
                    ok = false;
                    break;
                }
                let s0 = le32(b, self.key_pool.off + (r.key_off as usize) * 4) as usize;
                if s0 >= s || (i > 0 && s0 < prev_s0) {
                    ok = false;
                    break;
                }
                while cur <= s0 {
                    dir[cur] = i as u32;
                    cur += 1;
                }
                prev_s0 = s0;
            }
            if ok {
                while cur <= s {
                    dir[cur] = self.readings.n as u32;
                    cur += 1;
                }
                dir.into_boxed_slice()
            } else {
                Box::new([])
            }
        } else {
            Box::new([])
        };

        // 2) `by_word_fence`: right-zero-padded big-endian first 8 bytes of every 256th word in
        //    `SEG_BY_WORD`. Monotonicity requires no word in `words` to contain `0u8`.
        let nw = self.by_word.n;
        let words_slice = b.get(self.words.off..self.words.off + self.words.n);
        let by_word_fence = if nw > 0 && words_slice.is_some_and(|ws| !ws.contains(&0u8)) {
            let nf = nw.div_ceil(Self::BY_WORD_STRIDE);
            let mut fence = Vec::with_capacity(nf);
            let mut prev = 0u64;
            let mut ok = true;
            for k in 0..nf {
                let idx = k * Self::BY_WORD_STRIDE;
                let p = le32(b, self.by_word.off + idx * 4) as usize;
                if p >= self.ents.n {
                    ok = false;
                    break;
                }
                let at = self.ents.off + p * 16;
                let off = le32(b, at) as usize;
                let len = le32(b, at + 4) as usize;
                let Some(end) = off.checked_add(len) else {
                    ok = false;
                    break;
                };
                if end > self.words.n {
                    ok = false;
                    break;
                }
                let wbytes = &b[self.words.off + off..self.words.off + end];
                let f = be64_prefix(wbytes);
                if k > 0 && f < prev {
                    ok = false;
                    break;
                }
                prev = f;
                fence.push(f);
            }
            if ok { fence.into_boxed_slice() } else { Box::new([]) }
        } else {
            Box::new([])
        };
        (first_syl_off, by_word_fence)
    }

    // Sweep a separate view so validation does not populate the long-lived mapping or block cache.
    pub(crate) fn startup_view(&self) -> CoreStartupView<'_> {
        let bytes = match &self.bytes {
            CoreBytes::Owned(OwnedBytes::Map(m)) => m.temp_map().ok().map(CoreSliceOrTemp::Temp),
            CoreBytes::Owned(OwnedBytes::Heap(b)) => Some(CoreSliceOrTemp::Borrowed(b)),
            CoreBytes::Cached(bf) => bf.temp_map().map(CoreSliceOrTemp::Temp),
        };
        CoreStartupView { core: self, bytes }
    }
    /// Whether the image is backed by a `lexicon-core.sjlx` file (`lexicon: source=mmap`) rather than built from the text in memory.
    pub(crate) fn is_mapped(&self) -> bool {
        // Speed first keeps the file mapped (`OwnedBytes::Map`): backed by the file too.
        matches!(self.bytes, CoreBytes::Cached(_) | CoreBytes::Owned(OwnedBytes::Map(_)))
    }
    /// Whether the image is read on demand through `BlockFile`/`BlockCache` (no persistent `mmap` VMA).
    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        matches!(self.bytes, CoreBytes::Cached(_))
    }
    pub(crate) fn n_readings(&self) -> usize {
        self.readings.n
    }
    pub(crate) fn n_ents(&self) -> usize {
        self.ents.n
    }
    pub(crate) fn n_words(&self) -> usize {
        self.by_word.n
    }
    pub(crate) fn n_colloq(&self) -> usize {
        self.colloq.n
    }
    pub(crate) fn pool_len(&self) -> usize {
        self.words.n
    }
    #[inline]
    fn reading_in(&self, t: Tab, i: usize) -> Reading {
        match &self.bytes {
            CoreBytes::Owned(b) => reading_at(b, t, i),
            CoreBytes::Cached(bf) => reading_at_cached(bf, t, i),
        }
    }
    #[inline]
    pub(crate) fn reading(&self, i: usize) -> Reading {
        self.reading_in(self.readings, i)
    }
    #[inline]
    pub(crate) fn colloq_reading(&self, i: usize) -> Reading {
        self.reading_in(self.colloq, i)
    }
    #[inline]
    pub(crate) fn ent(&self, p: usize) -> Ent {
        match &self.bytes {
            CoreBytes::Owned(b) => {
                let at = self.ents.off + p * 16;
                Ent { off: le32(b, at), len: le32(b, at + 4), score: f64::from_bits(le64(b, at + 8)) }
            }
            CoreBytes::Cached(bf) => {
                if p >= self.ents.n {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                let at = p
                    .checked_mul(16)
                    .and_then(|d| self.ents.off.checked_add(d))
                    .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                let raw = bf.read_array::<16>(at);
                Ent {
                    off: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    len: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                    score: f64::from_bits(u64::from_le_bytes([
                        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
                    ])),
                }
            }
        }
    }
    #[inline]
    pub(crate) fn by_word_at(&self, i: usize) -> u32 {
        match &self.bytes {
            CoreBytes::Owned(b) => le32(b, self.by_word.off + i * 4),
            CoreBytes::Cached(bf) => {
                if i >= self.by_word.n {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                let at = i
                    .checked_mul(4)
                    .and_then(|d| self.by_word.off.checked_add(d))
                    .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                bf.read_u32_le(at)
            }
        }
    }
    /// The string of the pool at (`off`, `len`), checked as UTF-8; fails closed with `IO_PANIC_MSG` on cached images.
    #[inline]
    pub(crate) fn pool_str(&self, off: u32, len: u32) -> WordBuf<'_> {
        match &self.bytes {
            CoreBytes::Owned(b) => {
                let (off, len) = (off as usize, len as usize);
                if off.checked_add(len).is_none_or(|end| end > self.words.n) {
                    return WordBuf::Borrowed("");
                }
                let slice = b.get(self.words.off + off..self.words.off + off + len).unwrap_or(&[]);
                WordBuf::Borrowed(std::str::from_utf8(slice).unwrap_or(""))
            }
            CoreBytes::Cached(bf) => {
                read_word_buf_from_block_file(bf, self.words.off, self.words.n, off, len, lexbin::MAX_WORD_BYTES)
            }
        }
    }
    #[inline]
    pub(crate) fn cmp_pool_bytes(&self, off: u32, len: u32, target: &[u8]) -> std::cmp::Ordering {
        match &self.bytes {
            CoreBytes::Owned(b) => {
                let (off, len) = (off as usize, len as usize);
                let slice = if off.checked_add(len).is_none_or(|end| end > self.words.n) {
                    &[][..]
                } else {
                    b.get(self.words.off + off..self.words.off + off + len).unwrap_or(&[])
                };
                slice.cmp(target)
            }
            CoreBytes::Cached(bf) => {
                let (off, len) = (off as usize, len as usize);
                let end = off.checked_add(len).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                if len > lexbin::MAX_WORD_BYTES || end > self.words.n {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                let abs = self.words.off.checked_add(off).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                bf.cmp_bytes_at(abs, len, target)
            }
        }
    }
    #[inline]
    fn cmp_word_bytes(&self, p: usize, target: &[u8]) -> std::cmp::Ordering {
        let e = self.ent(p);
        self.cmp_pool_bytes(e.off, e.len, target)
    }
    #[inline]
    pub(crate) fn word(&self, p: usize) -> WordBuf<'_> {
        let e = self.ent(p);
        self.pool_str(e.off, e.len)
    }
    /// The key of `r`, read in place from the image's key pool; fails closed on cached images.
    #[inline]
    pub(crate) fn key_of(&self, r: &Reading) -> KeyIds<'_> {
        match &self.bytes {
            CoreBytes::Owned(b) => key_at(b, self.key_pool, r),
            CoreBytes::Cached(bf) => key_at_cached(bf, self.key_pool, r),
        }
    }
    pub(crate) fn ids(&self, syls: &[String]) -> Vec<u32> {
        syls.iter().map(|s| self.syl_ids.get(s).copied().unwrap_or(u32::MAX)).collect()
    }
    pub(crate) fn find(&self, ids: &[u32]) -> Option<usize> {
        if ids.is_empty() {
            return None;
        }
        if !self.first_syl_off.is_empty() {
            let s0 = ids[0] as usize;
            if s0 >= self.syl_names.len() {
                return None;
            }
            let lo = self.first_syl_off[s0] as usize;
            let hi = self.first_syl_off[s0 + 1] as usize;
            return search_range(lo, hi, |i| self.key_of(&self.reading(i)).cmp_ids(ids)).ok();
        }
        search(self.readings.n, |i| self.key_of(&self.reading(i)).cmp_ids(ids)).ok()
    }
    #[inline]
    fn range_in_tab(&self, tab: Tab, r: usize, total_ents: usize) -> std::ops::Range<usize> {
        match &self.bytes {
            CoreBytes::Owned(b) => {
                let start = reading_at(b, tab, r).start as usize;
                let end = if r + 1 < tab.n { reading_at(b, tab, r + 1).start as usize } else { total_ents };
                start..end
            }
            CoreBytes::Cached(bf) => {
                if r >= tab.n {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                let (start, end) = if r + 1 < tab.n {
                    // Single 16-byte BlockCache read covers `r.start` (bytes 0..4) and `(r+1).start` (bytes 12..16).
                    let at = r
                        .checked_mul(12)
                        .and_then(|d| d.checked_add(8))
                        .and_then(|d| tab.off.checked_add(d))
                        .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                    let raw = bf.read_array::<16>(at);
                    let s = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
                    let e = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
                    (s, e)
                } else {
                    let at = r
                        .checked_mul(12)
                        .and_then(|d| d.checked_add(8))
                        .and_then(|d| tab.off.checked_add(d))
                        .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                    (bf.read_u32_le(at) as usize, total_ents)
                };
                if start > end || end > total_ents {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                start..end
            }
        }
    }
    pub(crate) fn range(&self, r: usize) -> std::ops::Range<usize> {
        self.range_in_tab(self.readings, r, self.main_ents)
    }
    /// The entry range of colloquial reading `i`.
    pub(crate) fn colloq_range_of(&self, i: usize) -> std::ops::Range<usize> {
        self.range_in_tab(self.colloq, i, self.ents.n)
    }
    /// The `by_word` index of `w`.
    pub(crate) fn word_index(&self, w: &str) -> Result<usize, usize> {
        let bytes = w.as_bytes();
        if !self.by_word_fence.is_empty() && !bytes.contains(&0u8) {
            let key = be64_prefix(bytes);
            let lo = self.by_word_fence.partition_point(|&f| f < key).saturating_sub(1) * Self::BY_WORD_STRIDE;
            let hi = (self.by_word_fence.partition_point(|&f| f <= key) * Self::BY_WORD_STRIDE).min(self.by_word.n);
            return search_range(lo, hi, |i| self.cmp_word_bytes(self.by_word_at(i) as usize, bytes));
        }
        search(self.by_word.n, |i| self.cmp_word_bytes(self.by_word_at(i) as usize, bytes))
    }
    fn winner(&self, w: &str) -> Option<usize> {
        self.word_index(w).ok().map(|i| self.by_word_at(i) as usize)
    }
    pub(crate) fn overlay_bit(&self, wi: usize) -> bool {
        match &self.bytes {
            CoreBytes::Owned(b) => le64(b, self.overlay_bits.off + wi / 64 * 8) >> (wi % 64) & 1 == 1,
            CoreBytes::Cached(bf) => {
                let word_idx = wi / 64;
                if word_idx >= self.overlay_bits.n {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                let at = word_idx
                    .checked_mul(8)
                    .and_then(|d| self.overlay_bits.off.checked_add(d))
                    .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                (bf.read_u64_le(at) >> (wi % 64)) & 1 == 1
            }
        }
    }
    /// Bulk scan of main readings for entries whose word is in `wanted`. Uses chunked `read_direct_exact_at`
    /// on `CoreBytes::Cached` (filtering by byte length before reading words) so `BlockCache` stays unpolluted (`SEC-3A-08`).
    pub(crate) fn scan_main_readings_for_words<'w>(
        &self,
        wanted: &HashSet<&'w str>,
        mut on_hit: impl FnMut(usize, usize, Ent, &'w str),
    ) {
        if wanted.is_empty() || self.readings.n == 0 || self.main_ents == 0 {
            return;
        }
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut len_mask = 0u64;
        let mut has_gt64 = false;
        for &w in wanted {
            let l = w.len();
            min_len = min_len.min(l);
            max_len = max_len.max(l);
            if l > 0 && l <= 64 {
                len_mask |= 1u64 << (l - 1);
            } else if l > 64 {
                has_gt64 = true;
            }
        }
        let len_may_match = |l: usize| -> bool {
            if l < min_len || l > max_len {
                return false;
            }
            if l == 0 {
                true
            } else if l <= 64 {
                (len_mask >> (l - 1)) & 1 == 1
            } else {
                has_gt64
            }
        };
        match &self.bytes {
            CoreBytes::Owned(_) => {
                for r in 0..self.readings.n {
                    for p in self.range(r) {
                        let e = self.ent(p);
                        if len_may_match(e.len as usize) {
                            let wbuf = self.pool_str(e.off, e.len);
                            if let Some(&w) = wanted.get(&*wbuf) {
                                on_hit(r, p, e, w);
                            }
                        }
                    }
                }
            }
            CoreBytes::Cached(bf) => {
                const R_CHUNK: usize = 512;
                const E_CHUNK: usize = 4096;
                let mut r_buf = vec![0u8; R_CHUNK * 12];
                let mut r_base = 0usize;
                let mut r_cnt = 0usize;
                let mut e_buf = vec![0u8; E_CHUNK * 16];
                let mut e_base = 0usize;
                let mut e_cnt = 0usize;
                let mut w_buf = [0u8; lexbin::MAX_WORD_BYTES];

                let mut read_r_start = |idx: usize| -> usize {
                    if idx >= self.readings.n {
                        panic!("{}", block_cache::IO_PANIC_MSG);
                    }
                    if idx < r_base || idx >= r_base + r_cnt {
                        r_base = idx;
                        r_cnt = (self.readings.n - r_base).min(R_CHUNK);
                        let off = r_base
                            .checked_mul(12)
                            .and_then(|d| self.readings.off.checked_add(d))
                            .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                        let bytes = r_cnt.checked_mul(12).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                        bf.read_direct_exact_at(off, &mut r_buf[..bytes]);
                    }
                    let local = (idx - r_base) * 12;
                    u32::from_le_bytes([r_buf[local + 8], r_buf[local + 9], r_buf[local + 10], r_buf[local + 11]])
                        as usize
                };

                let mut next_start = read_r_start(0);
                for r in 0..self.readings.n {
                    let start = next_start;
                    let end = if r + 1 < self.readings.n {
                        next_start = read_r_start(r + 1);
                        next_start
                    } else {
                        self.main_ents
                    };
                    if start > end || end > self.main_ents || end > self.ents.n {
                        panic!("{}", block_cache::IO_PANIC_MSG);
                    }
                    for p in start..end {
                        if p < e_base || p >= e_base + e_cnt {
                            e_base = p;
                            e_cnt = (self.main_ents - e_base).min(E_CHUNK);
                            let off = e_base
                                .checked_mul(16)
                                .and_then(|d| self.ents.off.checked_add(d))
                                .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                            let bytes =
                                e_cnt.checked_mul(16).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                            bf.read_direct_exact_at(off, &mut e_buf[..bytes]);
                        }
                        let local = (p - e_base) * 16;
                        let e = Ent {
                            off: u32::from_le_bytes([
                                e_buf[local],
                                e_buf[local + 1],
                                e_buf[local + 2],
                                e_buf[local + 3],
                            ]),
                            len: u32::from_le_bytes([
                                e_buf[local + 4],
                                e_buf[local + 5],
                                e_buf[local + 6],
                                e_buf[local + 7],
                            ]),
                            score: f64::from_bits(u64::from_le_bytes([
                                e_buf[local + 8],
                                e_buf[local + 9],
                                e_buf[local + 10],
                                e_buf[local + 11],
                                e_buf[local + 12],
                                e_buf[local + 13],
                                e_buf[local + 14],
                                e_buf[local + 15],
                            ])),
                        };
                        let elen = e.len as usize;
                        if elen > lexbin::MAX_WORD_BYTES {
                            panic!("{}", block_cache::IO_PANIC_MSG);
                        }
                        if len_may_match(elen) {
                            let wend = (e.off as usize)
                                .checked_add(elen)
                                .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                            if wend > self.words.n {
                                panic!("{}", block_cache::IO_PANIC_MSG);
                            }
                            let abs = self
                                .words
                                .off
                                .checked_add(e.off as usize)
                                .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                            bf.read_direct_exact_at(abs, &mut w_buf[..elen]);
                            let s = std::str::from_utf8(&w_buf[..elen])
                                .unwrap_or_else(|_| panic!("{}", block_cache::IO_PANIC_MSG));
                            if let Some(&w) = wanted.get(s) {
                                on_hit(r, p, e, w);
                            }
                        }
                    }
                }
            }
        }
    }
    /// Whether a base row (a row of the first text, before any overlay) has `w`. The scan over the entries (a word whose winning row is an overlay
    /// row may still have a base row) is the rare path: it is taken for a word a pack and the core both have.
    pub(crate) fn in_base(&self, w: &str) -> bool {
        match self.winner(w) {
            None => false,
            Some(p) if self.ent(p).off < self.base_pool => true,
            Some(_) => match &self.bytes {
                CoreBytes::Owned(_) => (0..self.main_ents).map(|p| self.ent(p)).any(|e| {
                    e.off < self.base_pool
                        && e.len as usize == w.len()
                        && self.cmp_pool_bytes(e.off, e.len, w.as_bytes()).is_eq()
                }),
                CoreBytes::Cached(bf) => {
                    const E_CHUNK: usize = 4096;
                    let wlen = w.len();
                    if wlen > lexbin::MAX_WORD_BYTES {
                        return false;
                    }
                    let mut e_buf = vec![0u8; E_CHUNK * 16];
                    let mut w_buf = [0u8; lexbin::MAX_WORD_BYTES];
                    let mut p = 0usize;
                    while p < self.main_ents {
                        let cnt = (self.main_ents - p).min(E_CHUNK);
                        if p + cnt > self.ents.n {
                            panic!("{}", block_cache::IO_PANIC_MSG);
                        }
                        let off = p
                            .checked_mul(16)
                            .and_then(|d| self.ents.off.checked_add(d))
                            .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                        let bytes = cnt.checked_mul(16).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                        bf.read_direct_exact_at(off, &mut e_buf[..bytes]);
                        for i in 0..cnt {
                            let local = i * 16;
                            let eoff = u32::from_le_bytes([
                                e_buf[local],
                                e_buf[local + 1],
                                e_buf[local + 2],
                                e_buf[local + 3],
                            ]);
                            let elen = u32::from_le_bytes([
                                e_buf[local + 4],
                                e_buf[local + 5],
                                e_buf[local + 6],
                                e_buf[local + 7],
                            ]) as usize;
                            if eoff < self.base_pool && elen == wlen {
                                let wend = (eoff as usize)
                                    .checked_add(elen)
                                    .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                                if wend > self.words.n {
                                    panic!("{}", block_cache::IO_PANIC_MSG);
                                }
                                let abs = self
                                    .words
                                    .off
                                    .checked_add(eoff as usize)
                                    .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
                                bf.read_direct_exact_at(abs, &mut w_buf[..elen]);
                                if &w_buf[..elen] == w.as_bytes() {
                                    return true;
                                }
                            }
                        }
                        p += cnt;
                    }
                    false
                }
            },
        }
    }
    /// `Lexicon::is_overlay_only` for the core alone.
    pub(crate) fn is_overlay_only(&self, w: &str) -> bool {
        match self.word_index(w) {
            Ok(wi) => self.overlay_bit(wi),
            Err(_) => self.overlay_extra.binary_search_by(|x| (**x).cmp(w)).is_ok(),
        }
    }
}
