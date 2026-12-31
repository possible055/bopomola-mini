// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0) for Mini's mapped capped entries and index construction.
use super::lexicon::main_list_with_view;
use super::mask::{
    CapMask, PartBits, PredExcl, WordFlags, capped_score_with_count, capping_words, col, desc, forced_words,
    generated_words, variant_limit,
};
use super::weights::Demote;
use crate::Lexicon;
use crate::lm::Lm;
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

/// The capped entries of a lexicon's core (cap_overlay in lm.py): the part of `CappedLexicon` that does not depend on the enabled packs when the
/// lexicon keeps them in a layer, so engines that differ only in their packs share one (`Arc`). It also holds the core's part of the prediction
/// index, built on first use.
pub struct CappedCore {
    /// The core's part of the V3 prediction index, with the identity of the model that built it.
    pub(super) index: OnceLock<Arc<crate::predict::IndexCore>>,
    /// The core's part of the digits layer's legal tails (`CappedLexicon::legal`), built on first use.
    pub(super) legal: OnceLock<Arc<crate::digits::Legal>>,
    pub(in crate::lm) ents: CappedEnts,
    /// Demotion resolved once per entry: `(position in ents, delta)` sorted by position; empty without a table.
    pub(super) deltas: Vec<(usize, f64)>,
    /// Per row of the demotion table: it names a core entry.
    pub(super) found: Vec<bool>,
    /// One bit per core entry position whose word is in the capping overlay.
    pub(in crate::lm) overlay_bits: Vec<u64>,
    /// Only for a core that was parsed with pack rows in it (no layer): one bit per entry position whose score is not main's capped score (a
    /// forced pack word, or a pack word the model never saw), so `readings` can redo main's capping; empty otherwise.
    pub(in crate::lm) pack_bits: Vec<u64>,
    /// Only for such a core: its forced pack words, as `CappedLexicon::packs`.
    pub(super) packs: Vec<(u32, u32)>,
    /// The unseen ceiling (`with_packs_ceil`; the layer's part uses this one): the count, and one bit per core entry position whose word is in a generated
    /// overlay row (kept beside `overlay_bits` so `main_list` redoes the same capping). `None` and empty without it: today's scores.
    pub(super) unseen_ceil: Option<f64>,
    pub(super) ceil_bits: Vec<u64>,
    /// Curated anti-split word bits over `base.core_find_wix` (`names-add.tsv` + `overlay-add.tsv` `slang` rows).
    /// Deliberately excluded from `cap_bits_bytes` (`SJPI0001` binding invariant).
    pub(super) curated_bits: Vec<u64>,
    /// Curated words with no core word index (`colloq_ranges` only). Excluded from `cap_bits_bytes`.
    pub(super) curated_extra: HashSet<String>,
    /// The readings the zhuyin prediction list leaves out (`PredExcl`), shared with every `predict::Index` built over this core.
    pub(in crate::lm) pred_excl: Arc<PredExcl>,
    image_hash: Option<[u8; 32]>,
    pub(super) built_for: (u64, usize, usize),
}

/// The prediction index binds these three tagged, length-prefixed vectors in order.
pub(crate) fn cap_bits_bytes(overlay: &[u64], pack: &[u64], ceil: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(27 + (overlay.len() + pack.len() + ceil.len()) * 8);
    for (tag, bits) in [(1u8, overlay), (2, pack), (3, ceil)] {
        out.push(tag);
        out.extend_from_slice(&(bits.len() as u64).to_le_bytes());
        bits.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    }
    out
}

/// The bytes of one capped entry in `predidx-core.sjpi`, laid out like an entry of `lexicon-core.sjlx`: `off`, `len` (u32), then the bits of
/// the score (f64), little-endian.
pub(crate) const CAPPED_ENT_BYTES: usize = 16;

#[inline]
pub(crate) fn capped_ent_from_le(b: &[u8; CAPPED_ENT_BYTES]) -> crate::Ent {
    crate::Ent { off: crate::le32(b, 0), len: crate::le32(b, 4), score: f64::from_bits(crate::le64(b, 8)) }
}

/// The capped entries of the lexicon's core, one per entry position: built on the heap (`CappedCore::capped`), or the `capped_ents` section
/// of a mapped `predidx-core.sjpi`, each entry decoded little-endian where it is read (no `unsafe`, no reinterpreted slice), like
/// `predict::Ents`. The mapped arm holds the image and takes its slice at every access.
pub(crate) enum CappedEnts {
    Built(Vec<crate::Ent>),
    Mapped { image: Arc<crate::predidx::Image>, off: usize, n: usize },
}

impl Default for CappedEnts {
    fn default() -> CappedEnts {
        CappedEnts::Built(Vec::new())
    }
}

impl CappedEnts {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            CappedEnts::Built(v) => v.len(),
            CappedEnts::Mapped { n, .. } => *n,
        }
    }
    /// The entry at position `p`; panics past the end, like a slice.
    #[inline]
    pub(crate) fn get(&self, p: usize) -> crate::Ent {
        self.get_with_map(p, None)
    }
    /// `get`, read from a transient `TempMapped` (`temp_map`) when supplied.
    #[inline]
    pub(crate) fn get_with_map(&self, p: usize, tmp: Option<&crate::mmap::TempMapped>) -> crate::Ent {
        match self {
            CappedEnts::Built(v) => v[p],
            CappedEnts::Mapped { image, off, n } => {
                assert!(p < *n, "capped entry index out of bounds");
                let at = off + p * CAPPED_ENT_BYTES;
                let b: [u8; CAPPED_ENT_BYTES] = match tmp {
                    Some(t) => t[at..at + CAPPED_ENT_BYTES].try_into().unwrap(),
                    None => image.read_array::<CAPPED_ENT_BYTES>(at),
                };
                capped_ent_from_le(&b)
            }
        }
    }
    pub(crate) fn temp_map(&self) -> Option<crate::mmap::TempMapped> {
        match self {
            CappedEnts::Built(_) => None,
            CappedEnts::Mapped { image, .. } => image.temp_map(),
        }
    }
    /// The entries at the positions `range`, in order.
    #[cfg(test)]
    pub(crate) fn to_vec(&self, range: std::ops::Range<usize>) -> Vec<crate::Ent> {
        self.to_vec_with_map(range, None)
    }

    /// The entries at the positions `range`, in order, using a transient `TempMapped` when supplied.
    pub(crate) fn to_vec_with_map(
        &self,
        range: std::ops::Range<usize>,
        tmp: Option<&crate::mmap::TempMapped>,
    ) -> Vec<crate::Ent> {
        match self {
            CappedEnts::Built(v) => v[range].to_vec(),
            CappedEnts::Mapped { image, off, n } => {
                assert!(range.start <= range.end && range.end <= *n, "capped entry range out of bounds");
                let count = range.len();
                if count == 0 {
                    return Vec::new();
                }
                let start = off + range.start * CAPPED_ENT_BYTES;
                let end = start + count * CAPPED_ENT_BYTES;
                if let Some(t) = tmp {
                    return t[start..end].as_chunks::<CAPPED_ENT_BYTES>().0.iter().map(capped_ent_from_le).collect();
                }
                if let Some(b) = image.mapped_bytes() {
                    return b[start..end].as_chunks::<CAPPED_ENT_BYTES>().0.iter().map(capped_ent_from_le).collect();
                }
                let mut buf = vec![0u8; count * CAPPED_ENT_BYTES];
                image.read_exact_at(start, &mut buf);
                buf.as_chunks::<CAPPED_ENT_BYTES>().0.iter().map(capped_ent_from_le).collect()
            }
        }
    }
}

/// The cap, the re-sort and the variant-order step of the entries in `ranges` (entry position ranges of `base`, one per reading) on `ents` (their
/// file-score entries, laid out so that position `p` of the lexicon is `ents[p - shift]`). `class(i, word)` says of the entry at `ents[i]` which
/// `WordFlags` its word has: an overlay word, a word of the exempt packs (kept at the pack's score when the model never saw it), a forced word, a
/// generated one (the unseen ceiling). `owns(r)` says whether the variant-order rows of reading `r` are this part's. Sets `bits` and returns the
/// forced words found.
#[allow(clippy::too_many_arguments)]
pub(super) fn cap_part(
    base: &crate::LexStartupView<'_>,
    ranges: impl Iterator<Item = std::ops::Range<usize>>,
    owns: impl Fn(usize) -> bool,
    ents: &mut [crate::Ent],
    shift: usize,
    class: impl Fn(usize, &str) -> WordFlags,
    unseen_ceil: Option<f64>,
    bits: &mut PartBits,
    lm: &Lm,
) -> Vec<(u32, u32)> {
    let sv = lm.startup_view();
    let total = lm.total();
    let mut packs = Vec::new();
    for range in ranges {
        let range = range.start - shift..range.end - shift;
        for i in range.clone() {
            let e = &mut ents[i];
            let w = base.str_at(e.off, e.len);
            let WordFlags { overlay: over, pack: in_pack, forced: in_forced, generated } = class(i, &w);
            let count = if over && !in_forced { Some(sv.count(&w)) } else { None };
            let unseen_pack = !in_forced && over && in_pack && count == Some(0);
            bits.overlay[i / 64] |= (over as u64) << (i % 64);
            if !bits.pack.is_empty() {
                bits.pack[i / 64] |= ((in_forced || unseen_pack) as u64) << (i % 64);
            }
            let ceil = unseen_ceil.filter(|_| generated);
            if ceil.is_some() && !bits.ceil.is_empty() {
                bits.ceil[i / 64] |= 1 << (i % 64);
            }
            if in_forced {
                packs.push((e.off, e.len));
            } else if over && !unseen_pack {
                e.score = capped_score_with_count(total, e.score, count.unwrap(), ceil);
            }
        }
        ents[range].sort_by(|a, b| desc(a.score, b.score));
    }
    // Variant order again, on the capped scores (docs/spec/decoder.md §2.3): the cap may have put a common spelling that is an
    // overlay word under the one people type less.
    for (r, v) in base.lex().variants().iter().filter(|(r, _)| owns(*r)) {
        let range = base.range(*r);
        let range = range.start - shift..range.end - shift;
        let word_of = |e: &crate::Ent| base.str_at(e.off, e.len);
        let limit = variant_limit(ents[range.clone()].iter().map(|e| (word_of(e), e.score)), &v.more);
        for e in &mut ents[range.clone()] {
            if word_of(e) == v.less {
                e.score = e.score.min(limit);
            }
        }
        ents[range].sort_by(|a, b| desc(a.score, b.score));
    }
    packs
}

pub(super) fn sort_packs(base: &crate::LexStartupView<'_>, packs: &mut Vec<(u32, u32)>) {
    packs.sort_by(|a, b| base.str_at(a.0, a.1).cmp(&base.str_at(b.0, b.1)));
    packs.dedup_by(|a, b| base.str_at(a.0, a.1) == base.str_at(b.0, b.1));
}

impl CappedCore {
    /// The core's part of the prediction index, built from this capped core; an error as `IndexCore::new`.
    pub(crate) fn try_index_core(
        &self,
        base: Arc<Lexicon>,
        lm: &Lm,
    ) -> Result<crate::predict::IndexCore, crate::predidx::PredidxError> {
        let ce_tmp = self.ents.temp_map();
        crate::predict::IndexCore::new(
            base,
            |lv, sv, r| main_list_with_view(lv, self, ce_tmp.as_ref(), None, r, sv),
            lm,
        )
    }

    /// `try_index_core` where the index is first asked for. No file is there (development, evaluation, tests): data past the format's limits
    /// stops the load, as the build of the file refuses it.
    pub(crate) fn index_core(&self, base: Arc<Lexicon>, lm: &Lm) -> crate::predict::IndexCore {
        self.try_index_core(base, lm)
            .unwrap_or_else(|_| panic!("the lexicon or the model does not fit the prediction index"))
    }

    /// Puts a core part of the prediction index that was read from a mapped file where `predict_index` would build one (`predidx::load`, on
    /// the capped core it has just put together from the same file). False when there is one already (it is kept).
    pub(crate) fn set_index(&self, index: crate::predict::IndexCore) -> bool {
        self.index.set(Arc::new(index)).is_ok()
    }

    /// Where the core part of the prediction index came from: `mmap` (read on demand from a file-backed `predidx-core.sjpi`
    /// via `BlockFile` + `BlockCache`, `engine::load_capped_core`; `"mmap"` label preserved for CLI/eval/test compatibility) or `text`
    /// (built, or not built yet).
    pub fn index_source(&self) -> &'static str {
        self.index().map_or("text", |i| i.source())
    }

    /// The core part of the prediction index, when it is there already.
    pub(crate) fn index(&self) -> Option<&Arc<crate::predict::IndexCore>> {
        self.index.get()
    }

    /// The two tables `predidx-core.sjpi` holds of a capped core, for `predidx::encode`: the capped entries and the overlay bits. Only the
    /// engine's capped core is written (`with_word_masks`): no pack row and no unseen ceiling, so the other fields are empty.
    pub(crate) fn tables(&self) -> (&CappedEnts, &[u64]) {
        assert!(
            self.unseen_ceil.is_none()
                && self.pack_bits.is_empty()
                && self.ceil_bits.is_empty()
                && self.packs.is_empty(),
            "only a capped core without pack rows and without an unseen ceiling is written"
        );
        (&self.ents, &self.overlay_bits)
    }

    /// Where the capped entries came from: `mmap` (the `capped_ents` section of a file-backed `predidx-core.sjpi`,
    /// `engine::load_capped_core`; `"mmap"` label preserved for CLI/eval/test compatibility) or `text` (capped at load time).
    pub fn source(&self) -> &'static str {
        if matches!(self.ents, CappedEnts::Mapped { .. }) { "mmap" } else { "text" }
    }

    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        matches!(&self.ents, CappedEnts::Mapped { image, .. } if image.is_block_cached())
    }

    /// `predidx-core.sjpi`'s backing, as `Lm::file_backings` gives it (`None`: built, no file).
    #[cfg(test)]
    pub(crate) fn image_whole_mapped(&self) -> Option<bool> {
        match &self.ents {
            CappedEnts::Mapped { image, .. } => image.whole_mapped(),
            CappedEnts::Built(_) => None,
        }
    }

    /// Resolves `demote` over borrowed little-endian `capped_ents` bytes (over `TempMapped` before unmapping into `BlockFile`).
    pub(crate) fn resolve_demote_le(
        base: &crate::LexStartupView<'_>,
        ents: &[[u8; CAPPED_ENT_BYTES]],
        demote: Option<&Demote>,
    ) -> (Vec<(usize, f64)>, Vec<bool>) {
        assert!(
            !base.lex().has_layer() && ents.len() == base.core_ents(),
            "the capped core is the lexicon's core view's"
        );
        match demote {
            Some(d) => d.resolve(
                base,
                |p| {
                    let e = capped_ent_from_le(&ents[p]);
                    base.str_at(e.off, e.len)
                },
                0..ents.len(),
                false,
            ),
            None => (Vec::new(), Vec::new()),
        }
    }

    /// The capped core over the two tables of a `predidx-core.sjpi` that `predidx::load` / `predidx::open` has checked against `base`
    /// (the lexicon's core view) and bound to `lm`, with `deltas`/`found` already resolved before unmapping `TempMapped`.
    pub(crate) fn from_mapped_resolved(
        base: &Lexicon,
        ents: CappedEnts,
        overlay_bits: Vec<u64>,
        deltas: Vec<(usize, f64)>,
        found: Vec<bool>,
        lm: &Lm,
    ) -> CappedCore {
        assert!(!base.has_layer() && ents.len() == base.core_ents(), "the capped core is the lexicon's core view's");
        CappedCore {
            index: OnceLock::new(),
            legal: OnceLock::new(),
            ents,
            deltas,
            found,
            overlay_bits,
            pack_bits: Vec::new(),
            packs: Vec::new(),
            unseen_ceil: None,
            ceil_bits: Vec::new(),
            curated_bits: Vec::new(),
            curated_extra: HashSet::new(),
            pred_excl: Arc::default(),
            image_hash: None,
            built_for: lm.identity(),
        }
    }

    pub(crate) fn set_curated(&mut self, cap: &CapMask) {
        self.curated_bits = cap.curated_bits.clone();
        self.curated_extra = cap.curated_extra.clone();
        self.pred_excl = Arc::new(PredExcl::new(cap.pred_excl.clone()));
    }

    pub(crate) fn image_hash(&self) -> Option<[u8; 32]> {
        self.image_hash
    }
    pub(crate) fn set_image_hash(&mut self, hash: [u8; 32]) {
        self.image_hash = Some(hash);
    }

    /// The readings the zhuyin prediction list leaves out.
    pub(crate) fn pred_excl(&self) -> &Arc<PredExcl> {
        &self.pred_excl
    }

    #[cfg(test)]
    pub(crate) fn serialized_cap_bits(&self) -> Vec<u8> {
        cap_bits_bytes(&self.overlay_bits, &self.pack_bits, &self.ceil_bits)
    }

    /// The core of `base` (which has no layer) capped: every word of `overlay`'s second column at its corpus frequency, the rows of `pack_text`
    /// (only when the core itself was parsed with pack rows) by their tag, as `CappedLexicon::with_packs_ceil` says. A row of the demotion table that
    /// names no entry is `found[i] == false`.
    pub fn build(
        base: &Lexicon,
        overlay: &str,
        pack_text: &str,
        lm: &Lm,
        demote: Option<&Demote>,
        unseen_ceil: Option<f64>,
    ) -> CappedCore {
        Self::build_with_curated(base, overlay, pack_text, lm, demote, unseen_ceil, None)
    }

    pub(crate) fn build_with_curated(
        base: &Lexicon,
        overlay: &str,
        pack_text: &str,
        lm: &Lm,
        demote: Option<&Demote>,
        unseen_ceil: Option<f64>,
        curated: Option<&CapMask>,
    ) -> CappedCore {
        let generated: HashSet<&str> = if unseen_ceil.is_some() { generated_words(overlay) } else { HashSet::new() };
        let words: HashSet<&str> = capping_words(overlay).collect();
        let pack: HashSet<&str> = col(pack_text, 1).collect();
        let forced = forced_words(pack_text);
        let flags = |w: &str| WordFlags {
            overlay: words.contains(w),
            pack: pack.contains(w),
            forced: forced.contains(w),
            generated: generated.contains(w),
        };
        let mut core = Self::capped(base, lm, demote, unseen_ceil, !pack.is_empty(), flags, curated);
        // From the text itself, the files the caller handed over (a `curated` mask streamed from the data folder may name other files).
        core.pred_excl = Arc::new(PredExcl::from_text(&base.startup_view(), overlay));
        core
    }

    /// `build` for the engine (`Engine::install_lm`), with the overlay words as bits of the core's own word index instead of text, so neither the 21 MB
    /// overlay text nor the sets built from it exist: `cap` holds the words of overlay-add.tsv and names-add.tsv (`CapMask`). The core has no pack
    /// word: the packs' rows are the layer's (`CappedLexicon::layered`). The result equals `build` on the text of those files and no pack rows,
    /// field by field (the unseen ceiling is the evaluation CLI's alone, so it is off here).
    pub(crate) fn with_word_masks(base: &Lexicon, cap: &CapMask, lm: &Lm, demote: Option<&Demote>) -> CappedCore {
        let lv = base.startup_view();
        let flags = |w: &str| {
            let overlay = match lv.find_wix(w) {
                Some(i) => cap.bits[i as usize >> 6] >> (i & 63) & 1 == 1,
                // A word with no index is a colloquial-row word that only the files name.
                None => cap.extra.contains(w),
            };
            WordFlags { overlay, pack: false, forced: false, generated: false }
        };
        Self::capped_view(&lv, lm, demote, None, false, flags, Some(cap))
    }

    /// The one capping both constructors share: `flags` says, per word, whether it is an overlay word, a pack word of an enabled `PACK_OOV` pack,
    /// forced, or a generated one (the unseen ceiling); `has_pack` is whether there is any pack word (`pack` bits are kept only then).
    fn capped(
        base: &Lexicon,
        lm: &Lm,
        demote: Option<&Demote>,
        unseen_ceil: Option<f64>,
        has_pack: bool,
        flags: impl Fn(&str) -> WordFlags,
        curated: Option<&CapMask>,
    ) -> CappedCore {
        let lv = base.startup_view();
        Self::capped_view(&lv, lm, demote, unseen_ceil, has_pack, flags, curated)
    }

    fn capped_view(
        lv: &crate::LexStartupView<'_>,
        lm: &Lm,
        demote: Option<&Demote>,
        unseen_ceil: Option<f64>,
        has_pack: bool,
        flags: impl Fn(&str) -> WordFlags,
        curated: Option<&CapMask>,
    ) -> CappedCore {
        assert!(!lv.lex().has_layer(), "the capped core is built on the lexicon's core view");
        let mut ents: Vec<crate::Ent> = (0..lv.core_ents()).map(|p| lv.core_ent(p)).collect();
        let mut bits = PartBits::new(ents.len(), has_pack, unseen_ceil.is_some());
        // The colloquial rows' words are capped like any other (their ranges follow the readings').
        let ranges = (0..lv.n_readings()).map(|r| lv.range(r)).chain(lv.colloq_ranges());
        let mut packs = cap_part(lv, ranges, |_| true, &mut ents, 0, |_, w| flags(w), unseen_ceil, &mut bits, lm);
        sort_packs(lv, &mut packs);
        let (deltas, found) = match demote {
            Some(d) => d.resolve(lv, |p| lv.str_at(ents[p].off, ents[p].len), 0..ents.len(), false),
            None => (Vec::new(), Vec::new()),
        };
        CappedCore {
            index: OnceLock::new(),
            legal: OnceLock::new(),
            ents: CappedEnts::Built(ents),
            deltas,
            found,
            overlay_bits: bits.overlay,
            pack_bits: bits.pack,
            packs,
            unseen_ceil,
            ceil_bits: bits.ceil,
            curated_bits: curated.map_or_else(Vec::new, |c| c.curated_bits.clone()),
            curated_extra: curated.map_or_else(HashSet::new, |c| c.curated_extra.clone()),
            pred_excl: Arc::new(curated.map_or_else(PredExcl::default, |c| PredExcl::new(c.pred_excl.clone()))),
            image_hash: None,
            built_for: lm.identity(),
        }
    }

    /// Whether every row of the demotion table named an entry of the core.
    pub(super) fn all_found(&self) -> bool {
        self.found.iter().all(|&f| f)
    }

    /// Whether `o` is this capped core field by field (scores bit for bit; the prediction index and the legal tails, built on first use,
    /// aside): the first field that differs.
    #[cfg(test)]
    pub(crate) fn same_as(&self, o: &CappedCore) -> Result<(), String> {
        fn eq<T: PartialEq>(name: &str, a: T, b: T) -> Result<(), String> {
            if a == b { Ok(()) } else { Err(name.to_string()) }
        }
        let bits = |c: &CappedCore| c.deltas.iter().map(|&(p, d)| (p, d.to_bits())).collect::<Vec<_>>();
        eq("ents.len", self.ents.len(), o.ents.len())?;
        for p in 0..self.ents.len() {
            let (a, b) = (self.ents.get(p), o.ents.get(p));
            eq("ents", (a.off, a.len, a.score.to_bits()), (b.off, b.len, b.score.to_bits()))
                .map_err(|e| format!("{e}[{p}]"))?;
        }
        eq("overlay_bits", &self.overlay_bits, &o.overlay_bits)?;
        eq("deltas", bits(self), bits(o))?;
        eq("found", &self.found, &o.found)?;
        eq("built_for", self.built_for, o.built_for)?;
        eq("packs", &self.packs, &o.packs)?;
        eq("pack_bits", &self.pack_bits, &o.pack_bits)?;
        eq("ceil_bits", &self.ceil_bits, &o.ceil_bits)?;
        eq("unseen_ceil", self.unseen_ceil.map(f64::to_bits), o.unseen_ceil.map(f64::to_bits))
    }
}
