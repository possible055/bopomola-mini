// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0) for Mini's prediction exclusions and capped scores.
use crate::Lexicon;
use crate::lm::{LmStartupView, UNSEEN_OVERLAY_PENALTY};
use std::collections::HashSet;

/// What `CappedCore::capped` asks of a word (see there).
pub(super) struct WordFlags {
    pub(super) overlay: bool,
    pub(super) pack: bool,
    pub(super) forced: bool,
    pub(super) generated: bool,
}

/// The overlay words of the capping as bits of the core's word index (`Lexicon::find_wix` of the lexicon's core view; `Engine::install_lm` builds it from
/// overlay-add.tsv and names-add.tsv by `feed_line`; the packs' words are the layer's, not in it): `bits` for the words of the main entries, `extra` for a
/// word that only a colloquial row has (no index; the shipped data has none), which is all `with_packs` could see of it.
pub struct CapMask {
    pub(crate) bits: Vec<u64>,
    pub(crate) extra: HashSet<String>,
    pub(crate) curated_bits: Vec<u64>,
    pub(crate) curated_extra: HashSet<String>,
    /// The `(wix, reading)` pairs of the `REFILL_TAG` rows, in file order (`PredExcl::new` sorts them).
    pub(crate) pred_excl: Vec<(u32, u32)>,
}

impl CapMask {
    pub(crate) fn new(lex: &Lexicon) -> CapMask {
        let n = lex.core_word_count().div_ceil(64);
        CapMask {
            bits: vec![0; n],
            extra: HashSet::new(),
            curated_bits: vec![0; n],
            curated_extra: HashSet::new(),
            pred_excl: Vec::new(),
        }
    }

    /// One row of an overlay file (line end removed): the word of its second column is an overlay word. `colloq` holds the words of the colloquial rows,
    /// the only entries a word with no index can name; any other word with no index names no entry and is not kept.
    /// When `curated_all` is true (`names-add.tsv`) or column 4 is `"slang"` (`overlay-add.tsv`), the word is also recorded in `curated_bits` / `curated_extra`.
    #[cfg(test)]
    pub(crate) fn feed_line<S: std::borrow::Borrow<str> + Eq + std::hash::Hash>(
        &mut self,
        lex: &Lexicon,
        colloq: &HashSet<S>,
        line: &str,
        curated_all: bool,
    ) {
        let lv = lex.startup_view();
        self.feed_line_view(&lv, colloq, line, curated_all);
    }

    pub(crate) fn feed_line_view<S: std::borrow::Borrow<str> + Eq + std::hash::Hash>(
        &mut self,
        lex: &crate::LexStartupView<'_>,
        colloq: &HashSet<S>,
        line: &str,
        curated_all: bool,
    ) {
        if line.trim().is_empty() || line.starts_with('#') {
            return;
        }
        let mut cols = line.split('\t');
        let rd = cols.next().unwrap_or("");
        let Some(w) = cols.next() else { return };
        let tag = cols.nth(1);
        let curated = curated_all || tag == Some("slang");
        if tag == Some(REFILL_TAG) {
            self.pred_excl.extend(pred_excl_pair(lex, rd, w));
        }
        // A refill row (`is_refill`) sets no overlay bit (and clears none another row set); the anti-split mask below is decided as for any row,
        // the same as `feed_curated_line_view` on the mapped path.
        if !is_refill(tag) {
            match lex.find_wix(w) {
                Some(i) => self.bits[i as usize >> 6] |= 1 << (i & 63),
                None if colloq.contains(w) => {
                    self.extra.insert(w.to_string());
                }
                None => {}
            }
        }
        if curated {
            match lex.core_word_index(w).ok().map(|i| i as u32) {
                Some(i) => self.curated_bits[i as usize >> 6] |= 1 << (i & 63),
                None if colloq.contains(w) => {
                    self.curated_extra.insert(w.to_string());
                }
                None => {}
            }
        }
    }

    /// Curated-only line streaming for mapped `load_capped_core` and `load_curated_mask`: skips `core_word_index` on non-`slang` rows
    /// and builds `colloq` lazily only if a curated word misses `core_word_index`.
    pub(crate) fn feed_curated_line_view(
        &mut self,
        lex: &crate::LexStartupView<'_>,
        colloq: &mut Option<HashSet<String>>,
        line: &str,
        curated_all: bool,
    ) {
        if line.trim().is_empty() || line.starts_with('#') {
            return;
        }
        let mut cols = line.split('\t');
        let rd = cols.next().unwrap_or("");
        let Some(w) = cols.next() else { return };
        let tag = cols.nth(1);
        // The prediction exclusions are this scan's too (the mapped path reads no other copy of the files), so before the early return.
        if tag == Some(REFILL_TAG) {
            self.pred_excl.extend(pred_excl_pair(lex, rd, w));
        }
        if !curated_all && tag != Some("slang") {
            return;
        }
        match lex.core_word_index(w).ok().map(|i| i as u32) {
            Some(i) => self.curated_bits[i as usize >> 6] |= 1 << (i & 63),
            None => {
                let set = colloq
                    .get_or_insert_with(|| lex.colloq_ranges().flatten().map(|p| lex.word(p).to_string()).collect());
                if set.contains(w) {
                    self.curated_extra.insert(w.to_string());
                }
            }
        }
    }
}

/// Column 4 of a pack row that the pack builder marks as forced (docs/spec/decoder.md §2.5): the word is unknown to the
/// model when decoding and keeps the pack's score. Other pack rows are capped as in main.
pub const PACK_OOV_TAG: &str = "acg-oov";

/// An overlay word's score capped at its corpus frequency, or lowered by the unseen penalty when the model never saw it.
/// `ceil` (`with_packs_ceil`, evaluation only): for a never-seen word of a generated overlay source the count it may at most be scored as.
pub(super) fn capped_score_with_count(total: u64, score: f64, c: u64, ceil: Option<f64>) -> f64 {
    if c != 0 {
        score.min((c as f64 / total as f64).log10())
    } else {
        let s = score - UNSEEN_OVERLAY_PENALTY;
        ceil.map_or(s, |k| s.min((k / total as f64).log10()))
    }
}

pub(super) fn capped_score(sv: &LmStartupView<'_>, score: f64, w: &str, ceil: Option<f64>) -> f64 {
    capped_score_with_count(sv.lm.total(), score, sv.count(w), ceil)
}

/// Column 4 of the overlay rows built from title lists and dictionary headwords without any usage count (tools/build_overlay.py:
/// wiki titles and the dictionary supplement). Only their words take the unseen ceiling; hand-kept rows (manual, slang), the names layer
/// and the packs carry a deliberate bonus and keep today's rule.
pub const GENERATED_OVERLAY_TAGS: [&str; 3] = ["wikt", "zhwiki", "萌典補詞"];

/// Best first, the one order both the decoder's entries and `readings` sort by (stable, NaN as equal).
pub(super) fn desc(a: f64, b: f64) -> std::cmp::Ordering {
    b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
}

/// The score the less-typed spelling of a variant-order row may not pass: the best score of `more` in `list`, minus `VARIANT_GAP`.
pub(super) fn variant_limit<W: std::borrow::Borrow<str>>(list: impl Iterator<Item = (W, f64)>, more: &str) -> f64 {
    list.filter(|(w, _)| w.borrow() == more).map(|(_, s)| s).fold(f64::NEG_INFINITY, f64::max) - crate::VARIANT_GAP
}

pub(super) fn bit(bits: &[u64], p: usize) -> bool {
    bits[p / 64] >> (p % 64) & 1 == 1
}

pub(super) fn col(text: &str, k: usize) -> impl Iterator<Item = &str> {
    text.lines().filter_map(move |l| l.split('\t').nth(k))
}

/// Column 4 of an overlay or names row that adds a reading to a word the lexicon already holds (`data/lexicon/reading-refill.tsv`,
/// docs/spec/lexicon-and-packs.md §1.4, §2.15): the row does not make its word an overlay word, so the word's other readings keep their
/// scores and the row itself is not capped either.
/// A `REFILL_TAG` row adds a reading to a character or word the lexicon already holds (a primary or secondary character reading, or a
/// multi-character twin): the decoder and the homophone window list it, the zhuyin prediction list does not (`PredExcl`).
pub const REFILL_TAG: &str = "refill";

/// Column 4 of a refill row for a character the lexicon did not hold: capped like a `REFILL_TAG` row, predicted like any other row.
pub const REFILL_PRED_TAG: &str = "refill-pred";

/// Whether column 4 is one of the two refill tags (neither makes its word an overlay word).
pub(crate) fn is_refill(tag: Option<&str>) -> bool {
    matches!(tag, Some(REFILL_TAG | REFILL_PRED_TAG))
}

/// The overlay words of an overlay text: column 2 of every row except the refill rows (`feed_line_view` skips them the same way).
pub(super) fn capping_words(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter(|l| !is_refill(l.split('\t').nth(3))).filter_map(|l| l.split('\t').nth(1))
}

/// The `(wix, reading)` of a `REFILL_TAG` row's word and its `-`-joined reading in `lex` (a core view): `None` when the lexicon has not got
/// that entry (then nothing is predicted from it anyway).
fn pred_excl_pair(lex: &crate::LexStartupView<'_>, rd: &str, w: &str) -> Option<(u32, u32)> {
    let ids: Option<Vec<u32>> = rd.split('-').map(|s| lex.lex().syl_id(s)).collect();
    Some((lex.find_wix(w)?, lex.find(&ids?)? as u32))
}

/// The readings the zhuyin prediction list leaves out (docs/spec/prediction.md §2.6): the `(wix, reading)` of every `REFILL_TAG` row of the
/// always-on overlay and the names layer, `reading` the lexicon's reading index. Kept in memory beside the capped core, out of
/// `predidx-core.sjpi` and `cap_bits_bytes`; the index keeps every entry, `predict::tiered` skips these before it dedupes by word.
#[derive(Default, Debug, PartialEq)]
pub(crate) struct PredExcl {
    /// One bit per word index that has at least one pair: the scan tests it before it looks the reading up.
    wix_bits: Vec<u64>,
    pairs: Vec<(u32, u32)>,
}

impl PredExcl {
    pub(crate) fn new(mut pairs: Vec<(u32, u32)>) -> PredExcl {
        pairs.sort_unstable();
        pairs.dedup();
        let mut wix_bits = vec![0u64; pairs.last().map_or(0, |p| p.0 as usize / 64 + 1)];
        for &(w, _) in &pairs {
            wix_bits[w as usize / 64] |= 1 << (w % 64);
        }
        PredExcl { wix_bits, pairs }
    }

    pub(super) fn from_text(lex: &crate::LexStartupView<'_>, text: &str) -> PredExcl {
        PredExcl::new(
            text.lines()
                .filter_map(|l| {
                    let c: Vec<&str> = l.splitn(5, '\t').collect();
                    (c.len() >= 4 && c[3] == REFILL_TAG).then(|| pred_excl_pair(lex, c[0], c[1])).flatten()
                })
                .collect(),
        )
    }

    /// SHA-256 of the pairs, ascending, each number little-endian.
    pub(crate) fn sha256(&self) -> [u8; 32] {
        crate::storage::sha256::sha256(
            &self.pairs.iter().flat_map(|p| [p.0.to_le_bytes(), p.1.to_le_bytes()]).flatten().collect::<Vec<u8>>(),
        )
    }

    /// Whether word `wix` has a left-out reading (one bit test).
    #[inline]
    pub(crate) fn has_word(&self, wix: u32) -> bool {
        self.wix_bits.get(wix as usize / 64).is_some_and(|&b| b >> (wix % 64) & 1 == 1)
    }

    /// The words with a left-out reading, ascending.
    pub(crate) fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.pairs.chunk_by(|a, b| a.0 == b.0).map(|c| c[0].0)
    }

    #[inline]
    pub(crate) fn contains(&self, wix: u32, reading: u32) -> bool {
        self.has_word(wix) && self.pairs.binary_search(&(wix, reading)).is_ok()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.pairs.len()
    }
}

/// The words of the rows tagged `PACK_OOV_TAG`.
pub(super) fn forced_words(rows: &str) -> HashSet<&str> {
    rows.lines().filter(|l| l.split('\t').nth(3) == Some(PACK_OOV_TAG)).filter_map(|l| l.split('\t').nth(1)).collect()
}

/// The words of the rows whose column 4 is one of `GENERATED_OVERLAY_TAGS` (the unseen ceiling's words).
pub(super) fn generated_words(overlay: &str) -> HashSet<&str> {
    overlay
        .lines()
        .filter(|l| l.split('\t').nth(3).is_some_and(|t| GENERATED_OVERLAY_TAGS.contains(&t)))
        .filter_map(|l| l.split('\t').nth(1))
        .collect()
}

/// What `cap_part` writes beside the capped entries of one part (the core's or the layer's): one bit per entry of the part. `overlay`: its word is an
/// overlay word. `pack` (empty unless a pack word can be exempt or forced): its score is not main's capped score (a forced pack word, or an exempt pack
/// word the model never saw), so `main_list` can redo main's capping. `ceil` (empty without the unseen ceiling): its word is in a generated overlay row.
#[derive(Default)]
pub(super) struct PartBits {
    pub(super) overlay: Vec<u64>,
    pub(super) pack: Vec<u64>,
    pub(super) ceil: Vec<u64>,
}

impl PartBits {
    pub(super) fn new(entries: usize, pack: bool, ceil: bool) -> PartBits {
        let bits = entries.div_ceil(64);
        PartBits {
            overlay: vec![0; bits],
            pack: vec![0; if pack { bits } else { 0 }],
            ceil: vec![0; if ceil { bits } else { 0 }],
        }
    }
}
