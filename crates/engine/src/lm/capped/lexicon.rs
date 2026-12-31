// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0) for Mini's pack capping, scoring and digit tables.
use super::core::{CAPPED_ENT_BYTES, CappedCore, CappedEnts, cap_part, capped_ent_from_le, sort_packs};
use super::mask::{
    CapMask, PartBits, PredExcl, WordFlags, bit, capped_score, capping_words, col, desc, forced_words, generated_words,
    variant_limit,
};
use super::one_syllable::OneSyllable;
use super::weights::{Demote, WORD_BOOST, WordBoost};
use crate::Lexicon;
use crate::learn::is_han;
use crate::lm::{Lm, LmStartupView};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

#[derive(Default)]
pub(super) struct CappedLayer {
    ents: CappedEnts,
    /// `(entry position in the lexicon's numbering, delta)`, sorted.
    pub(super) deltas: Vec<(usize, f64)>,
    /// One bit per layer entry (before capping): its word is in the capping overlay / its score is not main's capped score.
    pub(super) overlay_bits: Vec<u64>,
    pub(super) pack_bits: Vec<u64>,
    /// One bit per layer entry: its word is in a generated overlay row (the unseen ceiling; empty without one).
    pub(super) ceil_bits: Vec<u64>,
}

/// The lexicon as decoding sees it: same readings and string pool as the original (shared), with the
/// overlay cap applied to scores and every reading re-sorted (cap_overlay in lm.py). Decoding only;
/// syllable generation and candidate lists keep using the original lexicon.
pub struct CappedLexicon {
    /// V3 prediction index, built on first use, with the identity of the model that built it. It shares the capped core's part (`IndexCore`).
    pub(in crate::lm) index: OnceLock<(crate::predict::Index, (u64, usize, usize))>,
    pub(in crate::lm) base: Arc<Lexicon>,
    pub(in crate::lm) core: Arc<CappedCore>,
    pub(super) layer: CappedLayer,
    /// The forced pack words (docs/spec/decoder.md §2.5: pack rows tagged `PACK_OOV_TAG`): `(off, len)` into
    /// the lexicon's string pool, one per distinct string, sorted by the string's bytes. Empty without a pack (the lexicon then behaves exactly as before).
    pub(in crate::lm) packs: Vec<(u32, u32)>,
    pack_words: Box<[Box<str>]>,
    /// `Lm::identity` of the model the lexicon was capped with: `readings` must get the same one.
    pub(in crate::lm) built_for: (u64, usize, usize),
    /// The reading term (docs/spec/decoder.md §5, `with_reading`): while `reading_active` the decoder adds it to the path score of every
    /// single-character word that learning did not lift. `None` for a lexicon built without it (unit tests, `CappedLexicon::new`), whose arithmetic is then untouched.
    pub(in crate::lm) reading: Option<Arc<crate::reading::ReadingDecode>>,
    pub(crate) v2: bool,
    pub(super) one_syllable: Option<OneSyllable>,
    /// Evaluation switch (`set_reading_active`, `Engine::set_reading_decode`, the CLIs' `--no-reading-decode`): off, the decoder ignores `reading`.
    /// Atomic because the capped lexicon is shared (`Arc`) and the switch is flipped on a loaded model.
    pub(in crate::lm) reading_active: std::sync::atomic::AtomicBool,
    /// The word-boost table (docs/spec/decoder.md §4.8, `with_word_boost`): the entry positions (this lexicon's numbering, sorted) of its rows,
    /// the summary-line marks of the files it was read from (`WordBoost::marks`), and the sorted deduplicated boosted word strings.
    /// `None` for a lexicon built without the table, whose arithmetic is then untouched.
    pub(in crate::lm) boost: Option<(Vec<usize>, Vec<String>, Vec<String>)>,
    /// Evaluation switch (`set_word_boost`; the CLIs' `--no-word-boost`): off, the decoder ignores `boost`. Atomic like `reading_active`.
    pub(in crate::lm) boost_on: std::sync::atomic::AtomicBool,
    /// The bits of the value one use of a table row adds (`WORD_BOOST`, or the CLIs' evaluation-only `--word-boost V`).
    pub(in crate::lm) boost_value: std::sync::atomic::AtomicU64,
}

impl CappedLexicon {
    pub(in crate::lm) fn per_key(&self, len: usize) -> usize {
        if self.v2 && len == 1 { 20 } else { crate::PER_KEY }
    }

    pub(crate) fn learn_eps(&self) -> f64 {
        if self.v2 { 10.0 } else { crate::lm::LEARN_EPS }
    }

    /// Gives the decoder the reading term (docs/spec/decoder.md §5): `rd` is built by `engine::load_reading_decode` from this lexicon's
    /// merged `Lexicon` and the data directory, the one function the engine, the evaluation CLI and the replay all call. It is active from here
    /// (`set_reading_active` switches it).
    /// `rd` is shared, not copied: an engine built from another's loaded parts reuses the same table (`Engine::new_shared`).
    pub fn with_reading(mut self, rd: impl Into<Arc<crate::reading::ReadingDecode>>) -> CappedLexicon {
        self.reading = Some(rd.into());
        self.one_syllable = None;
        self
    }

    /// The reading table this lexicon decodes with, for an engine that shares it.
    pub fn reading_table(&self) -> Option<&Arc<crate::reading::ReadingDecode>> {
        self.reading.as_ref()
    }

    /// The summary-line tag of the table the decoder adds (`ReadingDecode::tag`), `None` without one or while it is switched off.
    pub fn reading_tag(&self) -> Option<String> {
        self.reading
            .as_ref()
            .filter(|_| self.reading_active.load(std::sync::atomic::Ordering::Relaxed))
            .map(|rd| rd.tag())
    }

    /// Whether the decoder adds the reading term from the next decode on (default on once `with_reading` gave one; nothing to switch without it).
    pub fn set_reading_active(&self, on: bool) {
        self.reading_active.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Gives the decoder the word-boost table (docs/spec/decoder.md §4.8): every entry of this lexicon whose (lexicon reading, word) is a row
    /// of `wb` gains the boost value on each decoder path that uses it. `wb` comes from `engine::load_word_boost`, the one function the engine
    /// and the evaluation CLI call. Active from here at `WORD_BOOST` (`set_word_boost` switches it and changes the value). A row whose
    /// (reading, word) this lexicon lacks marks nothing.
    pub fn with_word_boost(mut self, wb: &WordBoost) -> CappedLexicon {
        let lv = self.base.startup_view();
        let ce_tmp = self.cent_maps();
        let word_at = |p: usize| {
            let e = self.cent_with_map(p, Some(&ce_tmp));
            lv.str_at(e.off, e.len)
        };
        let mut pos: Vec<usize> = Vec::new();
        let mut words: Vec<String> = Vec::with_capacity(wb.rows.len());
        for (syls, word) in &wb.rows {
            if let Some(r) = lv.find(&self.base.ids(syls)) {
                pos.extend(lv.range(r).filter(|&p| word_at(p) == word));
            }
            words.push(word.clone());
        }
        drop(lv);
        pos.sort_unstable();
        pos.dedup();
        words.sort_unstable();
        words.dedup();
        self.boost = Some((pos, wb.marks.clone(), words));
        self
    }

    /// Evaluation switch and value (the CLIs' `--no-word-boost` and `--word-boost V`; the engine passes `true` and `WORD_BOOST`): whether the
    /// decoder adds the boost from the next decode on, and how much one use of a row adds. Nothing to switch without `with_word_boost`.
    pub fn set_word_boost(&self, on: bool, value: f64) {
        self.boost_on.store(on, std::sync::atomic::Ordering::Relaxed);
        self.boost_value.store(value.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// The summary-line tag of the table the decoder uses: `+wb:<first 8 hex of word-boost.tsv's SHA-256>` and `+pb:<pack>:<first 8 hex of the
    /// pack table's SHA-256>` for each pack table, in that order; `:b<V>` ends the first of them when the value is not `WORD_BOOST`.
    /// `None` without a table or while it is switched off.
    pub fn word_boost_tag(&self) -> Option<String> {
        let (_, marks, _) = self.boost.as_ref().filter(|_| self.boost_on.load(std::sync::atomic::Ordering::Relaxed))?;
        let v = f64::from_bits(self.boost_value.load(std::sync::atomic::Ordering::Relaxed));
        Some(
            marks
                .iter()
                .enumerate()
                .map(|(i, m)| if i == 0 && v != WORD_BOOST { format!("+{m}:b{v}") } else { format!("+{m}") })
                .collect(),
        )
    }

    /// The boosted entry positions and the value for one decode: `None` without a table, with it switched off, or at value 0 (the
    /// arithmetic is then exactly that of a lexicon without the table).
    pub(in crate::lm) fn boost_now(&self) -> Option<(&[usize], f64)> {
        let (pos, _, _) = self.boost.as_ref().filter(|_| self.boost_on.load(std::sync::atomic::Ordering::Relaxed))?;
        let v = f64::from_bits(self.boost_value.load(std::sync::atomic::Ordering::Relaxed));
        (v != 0.0 && !pos.is_empty()).then_some((pos.as_slice(), v))
    }

    /// Whether `word` belongs to the curated anti-split set (`GAMMA_SPLIT`, docs/spec/semantic-rerank.md):
    /// `names-add.tsv` (unless omitted via `--no-names`), `overlay-add.tsv` `slang` rows,
    /// enabled pack words (`ROW_PACK`), or active `word-boost` words.
    pub fn is_curated(&self, word: &str) -> bool {
        match self.base.core_find_wix(word) {
            Some(wix) => {
                let i = wix as usize;
                if self.core.curated_bits.get(i / 64).is_some_and(|&w| (w >> (i % 64)) & 1 != 0) {
                    return true;
                }
            }
            None => {
                if self.core.curated_extra.contains(word) {
                    return true;
                }
            }
        }
        if self.base.is_pack_word(word) {
            return true;
        }
        if self.boost_on.load(std::sync::atomic::Ordering::Relaxed)
            && f64::from_bits(self.boost_value.load(std::sync::atomic::Ordering::Relaxed)) != 0.0
            && let Some((_, _, ws)) = &self.boost
            && ws.binary_search_by(|w| w.as_str().cmp(word)).is_ok()
        {
            return true;
        }
        false
    }

    /// The readings the zhuyin prediction list leaves out (the capped core's).
    pub(crate) fn pred_excl(&self) -> &Arc<PredExcl> {
        self.core.pred_excl()
    }

    /// Whether `word` is a forced pack word (a pack row tagged `PACK_OOV_TAG`, docs/spec/decoder.md §2.5).
    pub fn is_pack(&self, word: &str) -> bool {
        self.pack_words.binary_search_by(|w| (**w).cmp(word)).is_ok()
    }

    /// The model id the decoder scores `word` with: `None` (unknown) for a forced pack word, whose score then comes from the
    /// pack alone; `Lm::word_id` for every other word, unforced pack words included. The decoder (`decode*`, the start word) and `total_score` resolve their word ids
    /// here; prediction, `history()`, the digits layer and 常談 still use the string, unchanged by design (docs/spec/decoder.md §2.5).
    pub fn model_id(&self, lm: &Lm, word: &str) -> Option<u32> {
        if self.is_pack(word) { None } else { lm.word_id(word) }
    }

    /// The prediction index (V3), built from this lexicon and `lm` the first time (hundreds of ms, tens of MB, for the core's part, which
    /// every capped lexicon on the same `CappedCore` shares; the layer's part is small). Later calls must pass the same model (checked in debug
    /// builds by `Lm::identity`); the index holds its word ids.
    pub fn predict_index(&self, lm: &Lm) -> &crate::predict::Index {
        let (idx, built_for) = self.index.get_or_init(|| {
            let core = self.core.index.get_or_init(|| Arc::new(self.index_core(lm))).clone();
            (crate::predict::Index::over(core, self, lm), lm.identity())
        });
        debug_assert!(
            *built_for == lm.identity() && self.core.built_for == lm.identity(),
            "the prediction index was built for another model"
        );
        idx
    }

    /// Whether everything made of the packs' layer is the same in `o`, which has the same capped core: the lexicon's layer, its capped entries, its part of
    /// the prediction index (scores and sums bit for bit). The first table that differs.
    pub(crate) fn same_layer(&self, o: &CappedLexicon, lm: &Lm) -> Result<(), String> {
        fn eq<T: PartialEq>(name: &str, a: T, b: T) -> Result<(), String> {
            if a == b { Ok(()) } else { Err(name.to_string()) }
        }
        if self.base.has_layer() || o.base.has_layer() {
            crate::packimg::same_lexicon_layer(&self.base, &o.base)?;
        }
        let ents = |c: &CappedLexicon| {
            (0..c.layer.ents.len())
                .map(|q| c.layer.ents.get(q))
                .map(|e| (e.off, e.len, e.score.to_bits()))
                .collect::<Vec<_>>()
        };
        eq("capped layer ents", ents(self), ents(o))?;
        let deltas = |c: &CappedLexicon| c.layer.deltas.iter().map(|&(p, d)| (p, d.to_bits())).collect::<Vec<_>>();
        eq("capped layer deltas", deltas(self), deltas(o))?;
        eq("capped layer overlay_bits", &self.layer.overlay_bits, &o.layer.overlay_bits)?;
        eq("capped layer pack_bits", &self.layer.pack_bits, &o.layer.pack_bits)?;
        eq("capped layer ceil_bits", &self.layer.ceil_bits, &o.layer.ceil_bits)?;
        eq("packs", &self.packs, &o.packs)?;
        eq("pack_words", &self.pack_words, &o.pack_words)?;
        self.predict_index(lm).same_layer(o.predict_index(lm))
    }

    /// The sections of `packs-default.sjpk` that hold the capped layer (`packimg::encode`).
    pub(crate) fn write_pack_image(&self, out: &mut crate::packimg::Out) {
        use crate::packimg as f;
        let l = &self.layer;
        out.ents(f::CAPPED_ENTS, (0..l.ents.len()).map(|q| l.ents.get(q)));
        out.u64s(f::CAPPED_OVERLAY_BITS, l.overlay_bits.iter().copied());
        out.u64s(f::CAPPED_PACK_BITS, l.pack_bits.iter().copied());
        out.u32s(f::FORCED, self.packs.iter().flat_map(|p| [p.0, p.1]));
    }

    /// `layered` with the capped layer and its part of the prediction index read from the image `base`'s layer is in (`packimg::load_model`, which has
    /// checked the container and the binding): every structural rule of docs/spec/pack-layer-binary.md §4 on them, then the same lexicon `layered` gives.
    pub(crate) fn from_pack_image(
        base: Arc<Lexicon>,
        core: Arc<CappedCore>,
        lm: &Lm,
        demote: &Demote,
        pack: &Arc<crate::packimg::PackImage>,
        s: &crate::packimg::Sections<'_>,
    ) -> Result<CappedLexicon, crate::packimg::PackImgError> {
        use crate::packimg::{self as f, PackImgError as E};
        assert!(core.built_for == lm.identity(), "the capped core belongs to this model");
        if core.unseen_ceil.is_some() {
            return Err(E::UnseenCeil);
        }
        let index = core.index().ok_or(E::PredidxNotMapped)?.clone();
        let lv = base.startup_view();
        let n = lv.layer_len();
        if s.len(f::CAPPED_ENTS) != n {
            return Err(E::CappedEnts);
        }
        // Per reading the lexicon's own strings, each as often, best first: the cap only re-sorts within a reading.
        let capped = s.bytes(f::CAPPED_ENTS).as_chunks::<CAPPED_ENT_BYTES>().0;
        let (mut got, mut want) = (Vec::<(u32, u32)>::new(), Vec::<(u32, u32)>::new());
        for r in base.layer_readings() {
            let range = lv.range(r);
            let mut best = f64::INFINITY;
            got.clear();
            want.clear();
            let start = range.start - lv.core_ents();
            for (i, raw) in capped[start..range.end - lv.core_ents()].iter().enumerate() {
                let (e, file) = (capped_ent_from_le(raw), lv.layer_ent(start + i));
                if !e.score.is_finite() || e.score > best {
                    return Err(E::CappedEnts);
                }
                best = e.score;
                got.push((e.off, e.len));
                want.push((file.off, file.len));
            }
            if got != want {
                got.sort_unstable();
                want.sort_unstable();
                if got != want {
                    return Err(E::CappedEnts);
                }
            }
        }
        let bits = |i: usize| s.bits(i, n, n.div_ceil(64), E::CappedBits);
        let (overlay_bits, pack_bits) = (bits(f::CAPPED_OVERLAY_BITS)?, bits(f::CAPPED_PACK_BITS)?);
        // The forced words: one entry's string each, ascending, none left out.
        let mut forced: HashMap<(u32, u32), String> = HashMap::new();
        for q in 0..n {
            let e = lv.layer_ent(q);
            let forced_row = if lv.layer_src(q) == u32::MAX {
                lv.layer_cap_class(q, "").1
            } else {
                lv.layer_cap_class(q, &lv.str_at(e.off, e.len)).1
            } & crate::ROW_FORCED
                != 0;
            if forced_row {
                forced.entry((e.off, e.len)).or_insert_with(|| lv.str_at(e.off, e.len).into_string());
            }
        }
        let packs: Vec<(u32, u32)> =
            s.bytes(f::FORCED).as_chunks::<8>().0.iter().map(|x| (crate::le32(x, 0), crate::le32(x, 4))).collect();
        let named: Vec<&String> = packs.iter().map(|p| forced.get(p).ok_or(E::Forced)).collect::<Result<_, _>>()?;
        if named.windows(2).any(|w| w[0] >= w[1]) || named.len() != forced.values().collect::<HashSet<_>>().len() {
            return Err(E::Forced);
        }
        let shift = lv.core_ents();
        let (deltas, found) = demote.resolve(
            &lv,
            |p| {
                let e = capped_ent_from_le(&capped[p - shift]);
                lv.str_at(e.off, e.len)
            },
            shift..shift + n,
            true,
        );
        if core.found.len() != found.len() || !core.found.iter().zip(&found).all(|(a, b)| *a || *b) {
            return Err(E::Demote);
        }
        drop(lv);
        let (off, n) = pack.tab(f::CAPPED_ENTS);
        let layer = CappedLayer {
            ents: CappedEnts::Mapped { image: pack.image.clone(), off, n },
            deltas,
            overlay_bits,
            pack_bits,
            ceil_bits: Vec::new(),
        };
        let capped = Self::over(base, core, layer, packs, lm);
        let index = crate::predict::Index::from_pack_image(index, &capped, lm, pack, s)?;
        let fresh = capped.index.set((index, lm.identity())).is_ok();
        debug_assert!(fresh, "a capped lexicon just made has no index yet");
        Ok(capped)
    }

    /// Whether the capped layer is read from `packs-default.sjpk` rather than built here.
    pub(crate) fn layer_is_mapped(&self) -> bool {
        matches!(self.layer.ents, CappedEnts::Mapped { .. })
    }

    /// The core's part of the prediction index, built from the capped core.
    pub(crate) fn index_core(&self, lm: &Lm) -> crate::predict::IndexCore {
        self.core.index_core(Arc::new(self.base.core_view()), lm)
    }

    /// The constructor without packs (`with_packs` is the one with them). `overlay` is the text of overlay-add.tsv; every word in its second
    /// column (whether the entry came from the base or the overlay) is capped at its corpus frequency.
    pub fn new(base: Arc<Lexicon>, overlay: &str, lm: &Lm, demote: Option<&Demote>) -> Option<CappedLexicon> {
        Self::with_packs(base, overlay, "", lm, demote)
    }

    /// `new` with the rows of the enabled optional packs (`pack_text`, the same rows `overlay` also holds, `--extra-overlay` rows
    /// not among them; docs/spec/decoder.md §2.5): the words of rows tagged `PACK_OOV_TAG` keep the pack's score (no cap,
    /// no unseen penalty) and score as unknown to the model (`model_id`); the other pack words are capped as in main, except that a word
    /// the model never saw keeps the pack's score instead of losing `UNSEEN_OVERLAY_PENALTY`. An empty `pack_text` is `new`.
    /// A lexicon with a layer gets its core capped here and the layer by `layered` (an engine that has a capped core already calls that).
    pub fn with_packs(
        base: Arc<Lexicon>,
        overlay: &str,
        pack_text: &str,
        lm: &Lm,
        demote: Option<&Demote>,
    ) -> Option<CappedLexicon> {
        Self::with_packs_ceil(base, overlay, pack_text, lm, demote, None)
    }

    /// `with_packs` with the unseen ceiling (evaluation only, `shanjie-eval --unseen-ceiling K`; the engine passes `None`): a word of a
    /// generated overlay row (`GENERATED_OVERLAY_TAGS`) that the model never saw is scored `min(score − UNSEEN_OVERLAY_PENALTY, log10(K / N))`,
    /// so with K < 1 it sits below every word the corpus saw once. The flat score of those rows minus the penalty is otherwise the score of
    /// a word seen about 4 (2 characters) to 15 (4 characters) times. `None` is `with_packs`, bit for bit. On a lexicon with a layer the ceiling
    /// is applied to the core's part and to the layer's part alike.
    pub fn with_packs_ceil(
        base: Arc<Lexicon>,
        overlay: &str,
        pack_text: &str,
        lm: &Lm,
        demote: Option<&Demote>,
        unseen_ceil: Option<f64>,
    ) -> Option<CappedLexicon> {
        Self::with_packs_ceil_curated(base, overlay, pack_text, lm, demote, unseen_ceil, None)
    }

    /// `with_packs_ceil` with an optional pre-streamed `CapMask` supplying `curated_bits` / `curated_extra` for `is_curated`.
    pub fn with_packs_ceil_curated(
        base: Arc<Lexicon>,
        overlay: &str,
        pack_text: &str,
        lm: &Lm,
        demote: Option<&Demote>,
        unseen_ceil: Option<f64>,
        curated: Option<&CapMask>,
    ) -> Option<CappedLexicon> {
        if base.has_layer() {
            let core = Arc::new(CappedCore::build_with_curated(
                &base.core_view(),
                overlay,
                "",
                lm,
                demote,
                unseen_ceil,
                curated,
            ));
            return Self::layered_from_text(base, core, overlay, pack_text, lm, demote);
        }
        let core = CappedCore::build_with_curated(&base, overlay, pack_text, lm, demote, unseen_ceil, curated);
        if !core.all_found() {
            return None;
        }
        let packs = core.packs.clone();
        Some(Self::over(base, Arc::new(core), CappedLayer::default(), packs, lm))
    }

    /// The capped lexicon of `base` over a capped core that is already built (`core`: of the same lexicon core and the same model, capped with
    /// the always-on overlay): only the layer's readings are capped here, from what the layer itself knows of its rows (`Lexicon::with_layer_exempt`:
    /// every row's word is an overlay word; which words are the exempt packs' and which are forced). What the engine calls: it keeps no pack text.
    /// `None` when a row of the demotion table names no entry.
    pub fn layered(
        base: Arc<Lexicon>,
        core: Arc<CappedCore>,
        lm: &Lm,
        demote: Option<&Demote>,
    ) -> Option<CappedLexicon> {
        let lv = base.startup_view();
        let class = |i: usize, w: &str| {
            let ((row_word, f), src) = (lv.layer_cap_class(i, w), lv.layer_src(i));
            WordFlags {
                overlay: row_word || (src != u32::MAX && bit(&core.overlay_bits, src as usize)),
                pack: f & crate::ROW_EXEMPT != 0,
                forced: f & crate::ROW_FORCED != 0,
                generated: false,
            }
        };
        let (layer, packs) = Self::cap_layer(&base, &core, class, base.has_layer(), lm, demote)?;
        drop(lv);
        Some(Self::over(base, core, layer, packs, lm))
    }

    /// `layered` from texts, for `with_packs_ceil` (the evaluation CLI and the tests, which hand the texts over): `layer_text` holds the layer's rows
    /// (more rows do no harm: their second column is the set of overlay words the core's bits do not cover), `pack_rows` the rows of the packs
    /// treated by their tag.
    fn layered_from_text(
        base: Arc<Lexicon>,
        core: Arc<CappedCore>,
        layer_text: &str,
        pack_rows: &str,
        lm: &Lm,
        demote: Option<&Demote>,
    ) -> Option<CappedLexicon> {
        let lv = base.startup_view();
        let words: HashSet<&str> = capping_words(layer_text).collect();
        let pack: HashSet<&str> = col(pack_rows, 1).collect();
        let forced = forced_words(pack_rows);
        let generated: HashSet<&str> =
            if core.unseen_ceil.is_some() { generated_words(layer_text) } else { HashSet::new() };
        let class = |i: usize, w: &str| {
            let src = lv.layer_src(i);
            let copy = src != u32::MAX;
            WordFlags {
                overlay: (copy && bit(&core.overlay_bits, src as usize)) || words.contains(w),
                pack: pack.contains(w),
                forced: forced.contains(w),
                generated: (copy && !core.ceil_bits.is_empty() && bit(&core.ceil_bits, src as usize))
                    || generated.contains(w),
            }
        };
        let (layer, packs) = Self::cap_layer(&base, &core, class, !pack.is_empty(), lm, demote)?;
        drop(lv);
        Some(Self::over(base, core, layer, packs, lm))
    }

    fn over(
        base: Arc<Lexicon>,
        core: Arc<CappedCore>,
        layer: CappedLayer,
        packs: Vec<(u32, u32)>,
        lm: &Lm,
    ) -> CappedLexicon {
        // Through the load's view: a sweep of the load leaves the block cache alone.
        let pack_words = {
            let view = base.startup_view();
            packs.iter().map(|&(off, len)| Box::from(view.str_at(off, len).as_str())).collect()
        };
        CappedLexicon {
            index: OnceLock::new(),
            built_for: lm.identity(),
            base,
            core,
            layer,
            packs,
            pack_words,
            reading: None,
            v2: lm.embedded_index(),
            one_syllable: None,
            reading_active: std::sync::atomic::AtomicBool::new(true),
            boost: None,
            boost_on: std::sync::atomic::AtomicBool::new(true),
            boost_value: std::sync::atomic::AtomicU64::new(WORD_BOOST.to_bits()),
        }
    }

    /// The layer's readings capped (`class` as `cap_part` takes it; `has_pack`: whether any word can be exempt or forced), its demotions
    /// resolved, and the forced words. `None` when a row of the demotion table names no entry of the core or the layer.
    fn cap_layer(
        base: &Lexicon,
        core: &CappedCore,
        class: impl Fn(usize, &str) -> WordFlags,
        has_pack: bool,
        lm: &Lm,
        demote: Option<&Demote>,
    ) -> Option<(CappedLayer, Vec<(u32, u32)>)> {
        assert!(
            core.built_for == lm.identity() && core.pack_bits.is_empty(),
            "the capped core belongs to this model and holds no pack row"
        );
        let lv = base.startup_view();
        let n = lv.core_ents();
        let mut ents: Vec<crate::Ent> = (0..lv.layer_len()).map(|i| lv.layer_ent(i)).collect();
        let mut bits = PartBits::new(ents.len(), has_pack, core.unseen_ceil.is_some());
        let readings: Vec<usize> = base.layer_readings().collect();
        let mut packs = cap_part(
            &lv,
            readings.iter().map(|&r| lv.range(r)),
            |r| base.in_layer(r),
            &mut ents,
            n,
            class,
            core.unseen_ceil,
            &mut bits,
            lm,
        );
        sort_packs(&lv, &mut packs);
        let deltas = match demote {
            Some(d) => {
                let (deltas, found) =
                    d.resolve(&lv, |p| lv.str_at(ents[p - n].off, ents[p - n].len), n..n + ents.len(), true);
                if core.found.len() != found.len() || !core.found.iter().zip(&found).all(|(a, b)| *a || *b) {
                    return None;
                }
                deltas
            }
            None => Vec::new(),
        };
        Some((
            CappedLayer {
                ents: CappedEnts::Built(ents),
                deltas,
                overlay_bits: bits.overlay,
                pack_bits: bits.pack,
                ceil_bits: bits.ceil,
            },
            packs,
        ))
    }

    /// The legal tails of the digits layer (docs/spec/english-mixed.md §7.1) over this lexicon's readings: the core's part is built once per capped
    /// core and shared, the layer's readings that hold a syllable without a Han entry in the core are added over it.
    pub fn legal(&self, lm: &Lm) -> crate::digits::Legal {
        let sv = lm.startup_view();
        let core = self.core.legal.get_or_init(|| {
            let cv = self.base.core_view();
            let lv = cv.startup_view();
            let ce_tmp = self.core.ents.temp_map();
            let strs = |r: usize| -> (Vec<&str>, Vec<(crate::WordBuf<'_>, f64)>) {
                (
                    lv.key_of(r).iter().map(|i| cv.syl_names()[i as usize].as_str()).collect(),
                    main_list_with_view(&lv, &self.core, ce_tmp.as_ref(), None, r, &sv)
                        .into_iter()
                        .map(|e| (lv.str_at(e.off, e.len), e.score))
                        .collect(),
                )
            };
            // A reading adds nothing once each of its syllables has a Han entry, so most lists are never built.
            let mut han = vec![false; cv.syl_names().len()];
            let readings = (0..lv.n_readings()).filter_map(|r| {
                let key = lv.key_of(r);
                if key.iter().all(|i| han[i as usize]) {
                    return None;
                }
                let reading = strs(r);
                if reading.1.iter().any(|(w, _)| w.chars().any(is_han)) {
                    key.iter().for_each(|i| han[i as usize] = true);
                }
                Some(reading)
            });
            Arc::new(crate::digits::Legal::new(readings))
        });
        let lv = self.base.startup_view();
        let ce_tmp = self.core.ents.temp_map();
        let han: Vec<bool> = self.base.syl_names().iter().map(|s| core.has_han_syllable(s)).collect();
        let layer = self
            .base
            .layer_readings()
            .filter(|&r| !lv.key_of(r).iter().all(|i| han[i as usize]))
            .map(|r| self.reading_strs_view(&lv, ce_tmp.as_ref(), r, &sv));
        crate::digits::Legal::over(core.clone(), layer)
    }

    /// The capped core, for an engine that shares it (`layered`).
    pub fn core(&self) -> &Arc<CappedCore> {
        &self.core
    }

    /// The capped entry at a position of the lexicon's numbering (a value: the core's may be read from a mapped file).
    #[inline]
    pub(in crate::lm) fn cent(&self, p: usize) -> crate::Ent {
        self.cent_with_map(p, None)
    }

    /// Transient mappings of the capped entries of the core and of the layer, for `cent_with_map` in a sweep at load.
    pub(super) fn cent_maps(&self) -> [Option<crate::mmap::TempMapped>; 2] {
        [self.core.ents.temp_map(), self.layer.ents.temp_map()]
    }

    /// `cent`, read from `cent_maps` when supplied.
    #[inline]
    pub(super) fn cent_with_map(&self, p: usize, maps: Option<&[Option<crate::mmap::TempMapped>; 2]>) -> crate::Ent {
        let n = self.core.ents.len();
        let (ents, p, part) = if p < n { (&self.core.ents, p, 0) } else { (&self.layer.ents, p - n, 1) };
        ents.get_with_map(p, maps.and_then(|m| m[part].as_ref()))
    }

    /// Top capped entry score of reading `r` (0.0 if empty).
    pub(crate) fn reading_best(&self, r: usize) -> f64 {
        let range = self.base.range(r);
        if range.is_empty() { 0.0 } else { self.cent(range.start).score }
    }

    /// Capped `(word, score)` at entry position `p`.
    #[inline]
    pub(crate) fn cent_entry(&self, p: usize) -> (crate::WordBuf<'_>, f64) {
        let e = self.cent(p);
        (self.word_of(&e), e.score)
    }

    /// Demotion deltas of the entries at positions `range` (usually none): `(position, delta)`.
    pub(in crate::lm) fn deltas_in(&self, range: &std::ops::Range<usize>) -> &[(usize, f64)] {
        let deltas = if range.start < self.core.ents.len() { &self.core.deltas } else { &self.layer.deltas };
        let lo = deltas.partition_point(|&(p, _)| p < range.start);
        let hi = deltas.partition_point(|&(p, _)| p < range.end);
        &deltas[lo..hi]
    }

    /// Highest capped score of `word` under the reading `key` together with that entry's demotion delta
    /// (0.0 when the table has none; callers apply the on/off flag).
    pub fn best_lp_delta(&self, key: &[String], word: &str) -> Option<(f64, f64)> {
        self.best_lp_delta_with(key, word, false)
    }

    /// `best_lp_delta` with the colloquial rows of `key` too when `colloq` (the switch on; docs/spec/decoder.md §8.7).
    pub fn best_lp_delta_with(&self, key: &[String], word: &str, colloq: bool) -> Option<(f64, f64)> {
        self.best_entry_with(key, word, colloq).map(|(_, lp, delta)| (lp, delta))
    }

    pub(in crate::lm) fn best_entry_with(&self, key: &[String], word: &str, colloq: bool) -> Option<(usize, f64, f64)> {
        let main = self.base.find(&self.base.ids(key)).map(|r| self.base.range(r));
        let other = if colloq { self.base.colloq_range(key) } else { None };
        let mut best = None;
        for range in main.into_iter().chain(other) {
            for p in range.clone() {
                let e = self.cent(p);
                if best.is_some_and(|(_, score, _)| e.score <= score) {
                    break;
                }
                if self.word_of(&e) == word {
                    let delta = self.deltas_in(&range).iter().find(|&&(q, _)| q == p).map_or(0.0, |x| x.1);
                    best = Some((p, e.score, delta));
                    break;
                }
            }
        }
        best
    }

    pub fn base(&self) -> &Arc<Lexicon> {
        &self.base
    }

    pub(in crate::lm) fn word_of(&self, e: &crate::Ent) -> crate::WordBuf<'_> {
        self.base.str_at(e.off, e.len)
    }

    /// Capped (word, score) list of one reading, best first; empty when the reading is unknown.
    pub fn entries(&self, key: &[String]) -> Vec<(crate::WordBuf<'_>, f64)> {
        match self.base.find(&self.base.ids(key)) {
            Some(r) => self.base.range(r).map(|p| self.cent(p)).map(|e| (self.word_of(&e), e.score)).collect(),
            None => Vec::new(),
        }
    }

    /// Every reading with its capped (word, score) list, best first (build-time use, allocates). Pack words are capped here like any
    /// overlay word: the digits layer reads this, and the prediction index reads the same lists through `main_list`; both are unchanged by the pack. A reading that holds a
    /// pack word is rebuilt here the way `new` without the exemption orders it (base order, pack words capped with `lm`, the model the
    /// lexicon was built with, then a stable sort), so the engine keeps no second copy of those lists. The core's readings come first (in
    /// their order), then the readings only the layer has.
    pub fn readings<'s, 'm>(
        &'s self,
        lm: &'m Lm,
    ) -> impl Iterator<Item = (Vec<&'s str>, Vec<(crate::WordBuf<'s>, f64)>)> + use<'s, 'm> {
        debug_assert!(self.built_for == lm.identity(), "readings() needs the model the lexicon was capped with");
        let lv = self.base.startup_view();
        let ce_tmp = self.cent_maps();
        let sv = lm.startup_view();
        (0..self.base.n_readings()).map(move |r| self.reading_strs_view(&lv, ce_tmp[0].as_ref(), r, &sv))
    }

    fn reading_strs_view(
        &self,
        lv: &crate::LexStartupView<'_>,
        ce_tmp: Option<&crate::mmap::TempMapped>,
        r: usize,
        sv: &LmStartupView<'_>,
    ) -> (Vec<&str>, Vec<(crate::WordBuf<'_>, f64)>) {
        let key = lv.key_of(r).iter().map(|i| self.base.syl_names()[i as usize].as_str()).collect();
        (
            key,
            main_list_with_view(lv, &self.core, ce_tmp, Some(&self.layer), r, sv)
                .into_iter()
                .map(|e| (crate::WordBuf::from_str_owned(&lv.str_at(e.off, e.len)), e.score))
                .collect(),
        )
    }

    /// Reading `r`'s entries as main caps them (`readings`), using the caller's views of the lexicon and the model.
    pub(crate) fn main_list_with_view(
        &self,
        lv: &crate::LexStartupView<'_>,
        r: usize,
        sv: &LmStartupView<'_>,
    ) -> Vec<crate::Ent> {
        main_list_with_view(lv, &self.core, None, Some(&self.layer), r, sv)
    }

    /// Highest capped score of `word` under the reading `key` (duplicate entries: the maximum).
    pub fn best_lp(&self, key: &[String], word: &str) -> Option<f64> {
        self.best_lp_with(key, word, false)
    }

    /// `best_lp` with the colloquial rows of `key` too when `colloq` (the switch on).
    pub fn best_lp_with(&self, key: &[String], word: &str, colloq: bool) -> Option<f64> {
        self.best_lp_delta_with(key, word, colloq).map(|x| x.0)
    }
}

/// Reading `r` of `base` with main's cap (every overlay word capped, a pack word like any other), best first, the variant-order rows applied.
/// `layer` is the capped layer of `base` (`None`: `base` has none).
pub(super) fn main_list_with_view(
    base: &crate::LexStartupView<'_>,
    core: &CappedCore,
    ce_tmp: Option<&crate::mmap::TempMapped>,
    layer: Option<&CappedLayer>,
    r: usize,
    sv: &LmStartupView<'_>,
) -> Vec<crate::Ent> {
    let (range, n) = (base.range(r), core.ents.len());
    // The part the reading's entries are in: its capped entries, its file-score entries, its bit vectors, and where its positions start.
    let in_layer = layer.is_some() && range.start >= n;
    let (overlay_bits, pack_bits, ceil_bits, shift) = match layer {
        Some(l) if in_layer => (&l.overlay_bits, &l.pack_bits, &l.ceil_bits, n),
        _ => (&core.overlay_bits, &core.pack_bits, &core.ceil_bits, 0),
    };
    // The file-score entry at a position of the part: the layer's own list, or the core's image, one entry at a time.
    let file = |p: usize| if in_layer { base.layer_ent(p) } else { base.core_ent(p) };
    let range = range.start - shift..range.end - shift;
    // The bits are set per position; the capped entries permute positions only within a reading, so `range` covers the same bits.
    let mut list: Vec<crate::Ent> = if !pack_bits.is_empty() && range.clone().any(|p| bit(pack_bits, p)) {
        let mut l: Vec<crate::Ent> = range
            .map(|p| {
                let b = file(p);
                crate::Ent {
                    score: if bit(overlay_bits, p) {
                        capped_score(
                            sv,
                            b.score,
                            &base.str_at(b.off, b.len),
                            core.unseen_ceil.filter(|_| bit(ceil_bits, p)),
                        )
                    } else {
                        b.score
                    },
                    ..b
                }
            })
            .collect();
        l.sort_by(|a, b| desc(a.score, b.score));
        l
    } else {
        match layer {
            Some(l) if in_layer => l.ents.to_vec_with_map(range, base.layer.as_ref()),
            _ => core.ents.to_vec_with_map(range, ce_tmp),
        }
    };
    let word_of = |e: &crate::Ent| base.str_at(e.off, e.len);
    for (_, v) in base.lex().variants().iter().filter(|(vr, _)| *vr == r) {
        let limit = variant_limit(list.iter().map(|e| (word_of(e), e.score)), &v.more);
        list.iter_mut().filter(|e| word_of(e) == v.less).for_each(|e| e.score = e.score.min(limit));
        list.sort_by(|a, b| desc(a.score, b.score));
    }
    list
}
