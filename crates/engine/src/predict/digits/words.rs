use crate::lexicon::binary::digits::{DigitTable, ShardedWords};
use crate::lm::{Lm, Scoring};
use crate::predict::index::{Ent, Hit, Index};
use crate::predict::query::{known_row, tiered_in};
use crate::predict::{Mode, Unit};
use crate::{Lexicon, WordBuf};
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

/// What the row of the digit context needs of a word when no syllable is unfinished: its best entry (`lex.by_word` of the baseline).
#[derive(Clone)]
pub struct DigitWord {
    lp: f64,
    /// The reading's sort key (`Index::rk`).
    rk: u64,
    wlen: u32,
    wid: Option<u32>,
    reading: Vec<String>,
    /// The word's dense id (`Ent::wix`).
    wix: u32,
}

/// Packed fixed-size row inside `CompactDigitWords` (H2, `SEC-3A-05`): zero per-word heap allocations,
/// full `u64` `rk` preserved, syllable IDs stored as `u32` slice in `syl_pool`.
#[derive(Clone, Copy)]
pub(in crate::predict) struct CompactDigitRow {
    lp: f64,
    rk: u64,
    word_off: u32,
    syl_off: u32,
    wlen: u32,
    wid: u32,
    wix: u32,
    word_len: u16,
    syl_len: u16,
}

/// Compact sorted-array table replacing `HashMap<String, DigitWord>` for the core / full-index word set (H2, `SEC-3A-05`).
/// Keeps its owning `Arc<Lexicon>` so syllable names resolve safely for both core-only and pack-layered builds.
/// Text-lexicon words exceeding the compact `u16` length/syllable bounds (or `u32` pool offsets) spill into
/// `overflow` (sorted by word bytes; empty / 0 heap bytes on all shipped data).
pub(in crate::predict) struct CompactDigitWords {
    lex: Arc<Lexicon>,
    word_arena: Box<str>,
    syl_pool: Box<[u32]>,
    pub(in crate::predict) entries: Box<[CompactDigitRow]>,
    pub(in crate::predict) overflow: Box<[(Box<str>, DigitWord)]>,
}

impl CompactDigitWords {
    #[inline]
    fn word_of(&self, r: &CompactDigitRow) -> &str {
        let off = r.word_off as usize;
        &self.word_arena[off..off + r.word_len as usize]
    }

    #[inline]
    fn get(&self, w: &str) -> Option<&CompactDigitRow> {
        let wb = w.as_bytes();
        self.entries.binary_search_by(|r| self.word_of(r).as_bytes().cmp(wb)).ok().map(|i| &self.entries[i])
    }

    #[inline]
    fn get_overflow(&self, w: &str) -> Option<&DigitWord> {
        if self.overflow.is_empty() {
            return None;
        }
        let wb = w.as_bytes();
        self.overflow.binary_search_by(|(ow, _)| ow.as_bytes().cmp(wb)).ok().map(|i| &self.overflow[i].1)
    }

    #[inline]
    fn get_ref(&self, w: &str) -> Option<DigitWordRef<'_>> {
        if let Some(r) = self.get(w) {
            return Some(DigitWordRef::Core(self, r));
        }
        self.get_overflow(w).map(DigitWordRef::Layer)
    }

    fn reading_of(&self, r: &CompactDigitRow) -> Vec<String> {
        let names = self.lex.syl_names();
        let off = r.syl_off as usize;
        self.syl_pool[off..off + r.syl_len as usize].iter().map(|&s| names[s as usize].clone()).collect()
    }
}

#[derive(Clone, Copy)]
pub(in crate::predict) enum DigitWordRef<'a> {
    Core(&'a CompactDigitWords, &'a CompactDigitRow),
    Layer(&'a DigitWord),
}

impl<'a> DigitWordRef<'a> {
    #[inline]
    pub(in crate::predict) fn lp(&self) -> f64 {
        match self {
            DigitWordRef::Core(_, r) => r.lp,
            DigitWordRef::Layer(d) => d.lp,
        }
    }
    #[inline]
    pub(in crate::predict) fn rk(&self) -> u64 {
        match self {
            DigitWordRef::Core(_, r) => r.rk,
            DigitWordRef::Layer(d) => d.rk,
        }
    }
    #[inline]
    pub(in crate::predict) fn wlen(&self) -> u32 {
        match self {
            DigitWordRef::Core(_, r) => r.wlen,
            DigitWordRef::Layer(d) => d.wlen,
        }
    }
    #[inline]
    pub(in crate::predict) fn wid(&self) -> Option<u32> {
        match self {
            DigitWordRef::Core(_, r) => (r.wid != u32::MAX).then_some(r.wid),
            DigitWordRef::Layer(d) => d.wid,
        }
    }
    #[inline]
    pub(in crate::predict) fn wix(&self) -> u32 {
        match self {
            DigitWordRef::Core(_, r) => r.wix,
            DigitWordRef::Layer(d) => d.wix,
        }
    }
    pub(in crate::predict) fn reading(&self) -> Vec<String> {
        match self {
            DigitWordRef::Core(c, r) => c.reading_of(r),
            DigitWordRef::Layer(d) => d.reading.clone(),
        }
    }
}

/// The best entry of each word of a set (docs/spec/english-mixed.md §7.6), built once per index and table: the core part's (shared by every
/// index over the same core) and, over it, the words whose best entry the layer changes.
pub struct DigitWords {
    pub(in crate::predict) core: Arc<CompactDigitWords>,
    layer: HashMap<String, DigitWord>,
}

impl DigitWords {
    pub(in crate::predict) fn get(&self, w: &str) -> Option<DigitWordRef<'_>> {
        if let Some(d) = self.layer.get(w) {
            return Some(DigitWordRef::Layer(d));
        }
        self.core.get_ref(w)
    }

    /// The dense id (`Ent::wix`) of a word of the set that the lexicon has.
    pub(crate) fn wix(&self, w: &str) -> Option<u32> {
        self.get(w).map(|d| d.wix())
    }

    /// Every word with its best entry (score bits, word length, model id, reading), sorted by word: what a check compares two builds by.
    #[doc(hidden)]
    pub fn rows(&self) -> Vec<(String, u64, u32, Option<u32>, Vec<String>)> {
        let mut out: Vec<_> = Vec::with_capacity(self.core.entries.len() + self.core.overflow.len() + self.layer.len());
        for r in self.core.entries.iter() {
            let w = self.core.word_of(r);
            if !self.layer.contains_key(w) {
                out.push((
                    w.to_string(),
                    r.lp.to_bits(),
                    r.wlen,
                    (r.wid != u32::MAX).then_some(r.wid),
                    self.core.reading_of(r),
                ));
            }
        }
        for (w, d) in self.core.overflow.iter() {
            if !self.layer.contains_key(w.as_ref()) {
                out.push((w.to_string(), d.lp.to_bits(), d.wlen, d.wid, d.reading.clone()));
            }
        }
        for (w, d) in &self.layer {
            out.push((w.clone(), d.lp.to_bits(), d.wlen, d.wid, d.reading.clone()));
        }
        out.sort();
        out
    }
}

impl Index {
    fn digit_word(&self, h: Hit) -> DigitWord {
        DigitWord {
            lp: h.0.lp,
            rk: self.rk(h),
            wlen: h.0.wlen,
            wid: (h.0.wid != u32::MAX).then_some(h.0.wid),
            reading: self.reading_names(h),
            wix: h.0.wix,
        }
    }

    /// The first entry in the index order (highest score, then word length, reading, word) of every word in `words` that has one.
    pub fn digit_words<S: Borrow<str> + Eq + Hash>(&self, words: &HashSet<S>) -> DigitWords {
        let mut seen_wix: HashSet<u32> = HashSet::new();
        let mut word_arena = String::new();
        let mut syl_pool: Vec<u32> = Vec::new();
        let mut entries: Vec<CompactDigitRow> = Vec::new();
        let mut overflow: Vec<(Box<str>, DigitWord)> = Vec::new();
        let lv = self.lex.startup_view();
        let rd_view = self.core.rd_to_lex.startup_view();
        let names = self.lex.syl_names();
        for h in self.all() {
            if seen_wix.contains(&h.0.wix) {
                continue;
            }
            let w = lv.word_by_wix(h.0.wix);
            if words.contains(w.as_str()) {
                seen_wix.insert(h.0.wix);
                let r = if h.1 {
                    self.layer.as_ref().unwrap().rd_to_lex[h.0.rd as usize] as usize
                } else {
                    rd_view.get(h.0.rd as usize) as usize
                };
                let syl_ids = lv.reading_syl_ids(r);
                let syl_cnt = syl_ids.len();
                if let (Ok(word_off), Ok(word_len), Ok(syl_off), Ok(syl_len)) = (
                    u32::try_from(word_arena.len()),
                    u16::try_from(w.len()),
                    u32::try_from(syl_pool.len()),
                    u16::try_from(syl_cnt),
                ) {
                    word_arena.push_str(&w);
                    syl_pool.extend(syl_ids.iter());
                    entries.push(CompactDigitRow {
                        lp: h.0.lp,
                        rk: self.rk(h),
                        word_off,
                        syl_off,
                        wlen: h.0.wlen,
                        wid: h.0.wid,
                        wix: h.0.wix,
                        word_len,
                        syl_len,
                    });
                } else {
                    let reading: Vec<String> = syl_ids.iter().map(|s| names[s as usize].clone()).collect();
                    overflow.push((
                        w.as_str().into(),
                        DigitWord {
                            lp: h.0.lp,
                            rk: self.rk(h),
                            wlen: h.0.wlen,
                            wid: (h.0.wid != u32::MAX).then_some(h.0.wid),
                            reading,
                            wix: h.0.wix,
                        },
                    ));
                }
            }
        }
        drop(rd_view);
        drop(lv);
        entries.sort_unstable_by(|a, b| {
            let wa = &word_arena[a.word_off as usize..a.word_off as usize + a.word_len as usize];
            let wb = &word_arena[b.word_off as usize..b.word_off as usize + b.word_len as usize];
            wa.as_bytes().cmp(wb.as_bytes())
        });
        overflow.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let core = Arc::new(CompactDigitWords {
            lex: self.lex.clone(),
            word_arena: word_arena.into_boxed_str(),
            syl_pool: syl_pool.into_boxed_slice(),
            entries: entries.into_boxed_slice(),
            overflow: overflow.into_boxed_slice(),
        });
        DigitWords { core, layer: HashMap::new() }
    }

    /// `digit_words`, with the core part's answer kept on the shared core part per word set (its size and an order-free hash of its words), so
    /// an index that differs only in its layer scans the layer's entries alone.
    pub fn digit_words_shared<S: Borrow<str> + Eq + Hash>(&self, words: &HashSet<S>) -> DigitWords {
        self.digit_words_shared_with(words.len(), words.iter().map(Borrow::borrow), |w| words.contains(w))
    }

    /// `digit_words_shared` for a sharded word set: computes the exact same order-free cache key as `digit_words_shared`.
    pub(crate) fn digit_words_shared_sharded(&self, words: &ShardedWords) -> DigitWords {
        self.digit_words_shared_with(words.len(), words.iter(), |w| words.contains(w))
    }

    pub(in crate::predict) fn digit_words_shared_with<'a>(
        &self,
        len: usize,
        iter: impl Iterator<Item = &'a str> + Clone,
        contains: impl Fn(&str) -> bool,
    ) -> DigitWords {
        use std::hash::Hasher;
        let mix = iter.clone().fold((0u64, 0u64), |(x, sum), w| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            w.hash(&mut h);
            let v = h.finish();
            (x ^ v, sum.wrapping_add(v))
        });
        let key = (len, mix.0, mix.1);
        let cpart = &self.core;
        let lock_words = || match self.core.words.lock() {
            Ok(g) => g,
            Err(p) => {
                let g = p.into_inner();
                self.core.words.clear_poison();
                g
            }
        };
        let core = {
            // SEC-BC-03 / SEC-3A-05: drop `self.core.words` lock before scanning `cpart.ents` so a runtime
            // `BlockFile` I/O panic cannot poison the cache mutex or nest locks across `BlockCache`.
            let hit = {
                let cache = lock_words();
                cache.iter().find(|(k, _)| *k == key).map(|(_, m)| m.clone())
            };
            match hit {
                Some(m) => m,
                None => {
                    let mut word_arena = String::new();
                    let mut syl_pool: Vec<u32> = Vec::new();
                    let mut entries: Vec<CompactDigitRow> = Vec::new();
                    let mut overflow: Vec<(Box<str>, DigitWord)> = Vec::new();
                    let clv = cpart.base.startup_view();
                    let rd_view = cpart.rd_to_lex.startup_view();
                    let names = cpart.base.syl_names();
                    // One bit per core word still looked for: the first entry of a word is its best, so a hit clears the bit.
                    let mut wanted = vec![0u64; cpart.base.core_word_count().div_ceil(64)];
                    for i in iter.filter_map(|w| clv.find_wix(w)) {
                        wanted[i as usize / 64] |= 1 << (i % 64);
                    }
                    for e in cpart.ents.startup(rd_view.mapping()).iter() {
                        let (at, mask) = (e.wix as usize / 64, 1 << (e.wix % 64));
                        if wanted[at] & mask != 0 {
                            wanted[at] &= !mask;
                            let w = clv.word_by_wix(e.wix);
                            debug_assert!(contains(&w), "a wanted word is found by its number");
                            let syl_ids = clv.reading_syl_ids(rd_view.get(e.rd as usize) as usize);
                            let syl_cnt = syl_ids.len();
                            let rk = (e.rd as u64) << 32 | u32::MAX as u64;
                            if let (Ok(word_off), Ok(word_len), Ok(syl_off), Ok(syl_len)) = (
                                u32::try_from(word_arena.len()),
                                u16::try_from(w.len()),
                                u32::try_from(syl_pool.len()),
                                u16::try_from(syl_cnt),
                            ) {
                                word_arena.push_str(&w);
                                syl_pool.extend(syl_ids.iter());
                                entries.push(CompactDigitRow {
                                    lp: e.lp,
                                    rk,
                                    word_off,
                                    syl_off,
                                    wlen: e.wlen,
                                    wid: e.wid,
                                    wix: e.wix,
                                    word_len,
                                    syl_len,
                                });
                            } else {
                                let reading: Vec<String> = syl_ids.iter().map(|s| names[s as usize].clone()).collect();
                                overflow.push((
                                    w.as_str().into(),
                                    DigitWord {
                                        lp: e.lp,
                                        rk,
                                        wlen: e.wlen,
                                        wid: (e.wid != u32::MAX).then_some(e.wid),
                                        reading,
                                        wix: e.wix,
                                    },
                                ));
                            }
                        }
                    }
                    drop(rd_view);
                    drop(clv);
                    entries.sort_unstable_by(|a, b| {
                        let wa = &word_arena[a.word_off as usize..a.word_off as usize + a.word_len as usize];
                        let wb = &word_arena[b.word_off as usize..b.word_off as usize + b.word_len as usize];
                        wa.as_bytes().cmp(wb.as_bytes())
                    });
                    overflow.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                    let m = Arc::new(CompactDigitWords {
                        lex: cpart.base.clone(),
                        word_arena: word_arena.into_boxed_str(),
                        syl_pool: syl_pool.into_boxed_slice(),
                        entries: entries.into_boxed_slice(),
                        overflow: overflow.into_boxed_slice(),
                    });
                    let mut cache = lock_words();
                    match cache.iter().find(|(k, _)| *k == key) {
                        Some((_, existing)) => existing.clone(),
                        None => {
                            cache.push((key, m.clone()));
                            m
                        }
                    }
                }
            }
        };
        let mut layer: HashMap<String, DigitWord> = HashMap::new();
        if let Some(l) = &self.layer {
            let dead = |rk: u64| l.dead[(rk >> 32) as usize / 64] >> ((rk >> 32) % 64) & 1 == 1;
            let better = |a: &DigitWord, b: &DigitWord| {
                b.lp.partial_cmp(&a.lp).unwrap_or(Ordering::Equal).then(a.wlen.cmp(&b.wlen)).then(a.rk.cmp(&b.rk))
                    == Ordering::Less
            };
            let better_ref = |a: DigitWordRef<'_>, b: &DigitWord| {
                b.lp.partial_cmp(&a.lp()).unwrap_or(Ordering::Equal).then(a.wlen().cmp(&b.wlen)).then(a.rk().cmp(&b.rk))
                    == Ordering::Less
            };
            // A word whose core answer sits in a replaced reading: the core's next entry of it has to be looked for.
            let mut again: HashMap<WordBuf<'_>, DigitWord> = HashMap::new();
            let lex = self.lex.startup_view();
            for &e in &l.ents {
                let (h, w) = (Hit(e, true), lex.word_by_wix(e.wix));
                if !contains(&w) || layer.contains_key(w.as_str()) || again.contains_key(w.as_str()) {
                    continue;
                }
                let mine = self.digit_word(h);
                match core.get_ref(&w) {
                    Some(c) if dead(c.rk()) => {
                        again.insert(w, mine);
                    }
                    Some(c) if better_ref(c, &mine) => {}
                    _ => {
                        layer.insert(w.to_string(), mine);
                    }
                }
            }
            if !again.is_empty() {
                let mut found: HashSet<WordBuf<'_>> = HashSet::new();
                // The words looked for, by number: `wix` is equal for equal words over both parts and each of these words is the core's
                // (it has a core answer), so a core entry's word is one of them exactly when its number is. The walk over every core entry
                // then compares numbers; the word is read only for a hit.
                let mut wanted: Vec<u32> = again.values().map(|d| d.wix).collect();
                wanted.sort_unstable();
                let wanted = |e: &Ent| {
                    let hit = wanted.binary_search(&e.wix).is_ok();
                    debug_assert!(
                        hit || !again.contains_key(cpart.word(e).as_str()),
                        "a wanted word is found by its number"
                    );
                    hit
                };
                let view = cpart.rd_to_lex.startup_view();
                let entries = cpart.ents.startup(view.mapping());
                for e in entries.iter().filter(|e| wanted(e) && l.dead[e.rd as usize / 64] >> (e.rd % 64) & 1 == 0) {
                    let w = lex.word_by_wix(e.wix);
                    if let (Some(mine), false) = (again.get(w.as_str()), found.contains(w.as_str())) {
                        found.insert(w.clone());
                        let c = self.digit_word(Hit(e, false));
                        layer.insert(w.to_string(), if better(&c, mine) { c } else { mine.clone() });
                    }
                }
                for (w, mine) in again {
                    layer.entry(w.to_string()).or_insert(mine);
                }
            }
        }
        DigitWords { core, layer }
    }
}

/// The prediction row after digits (docs/spec/english-mixed.md §7.6): (word, score, reading), best first, at most `limit`. `v` is the run's history word,
/// `cfg` the profile's scoring (`Lm::scoring`: its lambda and Kneser-Ney beta; a plain lambda keeps the side file's beta). With units (an unfinished syllable): the candidates of `predict` (compatibility, buckets, dedupe, order),
/// scored `lam * log10 P(w | v, D) + (1 - lam) * lp`, the successor layer (N(v,D->w) > 0 or N(D->w) > 0) first. Without units: the words of
/// the successor layer that the lexicon has, scored `log10 P(w | v, D)` alone, ordered the same way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_digits_capped(
    idx: &Index,
    lm: &Lm,
    table: &DigitTable,
    words: &DigitWords,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    limit: usize,
    max_chars: Option<usize>,
    cancel: Option<(&AtomicU64, u64)>,
) -> Vec<(String, f64, Vec<String>)> {
    let cfg = cfg.into();
    if units.is_empty() {
        let rows = table.successors(v).filter_map(|w| {
            let info = words.get(&w)?;
            Some((table.p_w_given_vd(&w, v, lm.unigram_back(cfg, info.wid(), info.lp())).log10(), w, info))
        });
        return known_row(rows, limit);
    }
    let classify = |h: Hit, max_tier: usize| {
        let (e, word) = (h.0, idx.hword(h));
        let tier = !table.is_successor(v, &word) as usize;
        if tier > max_tier {
            return None;
        }
        let p = table.p_w_given_vd(&word, v, lm.unigram_back(cfg, (e.wid != u32::MAX).then_some(e.wid), e.lp));
        Some((tier, if p > 0.0 { cfg.lam * p.log10() + (1.0 - cfg.lam) * e.lp } else { f64::NEG_INFINITY }))
    };
    tiered_in(idx, units, Mode::P, limit, max_chars, cancel, |_, _| true, classify)
        .into_iter()
        .map(|(h, s, _)| (idx.hword(h).to_string(), s, idx.reading_names(h)))
        .collect()
}
