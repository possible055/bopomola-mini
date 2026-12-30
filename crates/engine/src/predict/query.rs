use crate::WordBuf;
use crate::english_next::Followers;
use crate::lm::{CappedLexicon, Lm, PredCtx, Scoring};
use crate::predict::digits::{DigitWordRef, DigitWords};
use crate::predict::index::{Ent, Hit, Index, Merge, Pos, U32View};
use crate::predict::{Mode, Unit, compat_in, compat_prefix};
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};

const SEEN_STAMP_CAP: usize = 1_048_576;

struct SeenStamp {
    stamps: Vec<(u32, u32)>,
    epoch: u32,
    overflow: HashSet<u32>,
}

impl SeenStamp {
    fn new() -> Self {
        Self { stamps: Vec::new(), epoch: 0, overflow: HashSet::new() }
    }

    fn begin(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill((0, 0));
            self.epoch = 1;
        }
        self.overflow.clear();
    }

    #[inline]
    fn insert(&mut self, wix: u32) -> bool {
        let i = wix as usize;
        if i >= SEEN_STAMP_CAP {
            return self.overflow.insert(wix);
        }
        let block = i / 32;
        if block >= self.stamps.len() {
            self.stamps.resize((block + 1).next_power_of_two(), (0, 0));
        }
        let (stamp, bits) = &mut self.stamps[block];
        if *stamp != self.epoch {
            *stamp = self.epoch;
            *bits = 0;
        }
        let bit = 1 << (i % 32);
        let new = *bits & bit == 0;
        *bits |= bit;
        new
    }
}

static SEEN_POOL: Mutex<Option<SeenStamp>> = Mutex::new(None);
static SEEN_DROP_ON_RETURN: AtomicBool = AtomicBool::new(false);

struct SeenLoan {
    inner: Option<SeenStamp>,
}

impl SeenLoan {
    fn borrow() -> Self {
        let mut s = match SEEN_POOL.try_lock() {
            Ok(mut g) => g.take().unwrap_or_else(SeenStamp::new),
            Err(std::sync::TryLockError::Poisoned(p)) => {
                SEEN_POOL.clear_poison();
                p.into_inner().take().unwrap_or_else(SeenStamp::new)
            }
            Err(std::sync::TryLockError::WouldBlock) => SeenStamp::new(),
        };
        s.begin();
        Self { inner: Some(s) }
    }

    #[inline]
    fn insert(&mut self, wix: u32) -> bool {
        self.inner.as_mut().unwrap().insert(wix)
    }
}

impl Drop for SeenLoan {
    fn drop(&mut self) {
        if let Some(s) = self.inner.take() {
            if SEEN_DROP_ON_RETURN.swap(false, AtomicOrdering::SeqCst) {
                return;
            }
            match SEEN_POOL.try_lock() {
                Ok(mut g) if g.is_none() => *g = Some(s),
                Err(std::sync::TryLockError::Poisoned(p)) => {
                    SEEN_POOL.clear_poison();
                    let mut g = p.into_inner();
                    if g.is_none() {
                        *g = Some(s);
                    }
                }
                _ => {}
            }
        }
    }
}

pub(crate) fn trim_seen_pool() {
    SEEN_DROP_ON_RETURN.store(true, AtomicOrdering::SeqCst);
    match SEEN_POOL.try_lock() {
        Ok(mut g) => *g = None,
        Err(std::sync::TryLockError::Poisoned(p)) => {
            SEEN_POOL.clear_poison();
            *p.into_inner() = None;
        }
        Err(std::sync::TryLockError::WouldBlock) => {}
    }
}

/// Candidates of `units` in order S, at most `limit`: (word, score, is a successor of `v`, reading). The reading is the
/// syllable texts of the compatible reading that reached the word's `lp_max` (the one the order uses). `v` is the history word
/// (`lm::history`, maybe `<s>`). Tier one holds the words listed after `v`, tier two the rest; each tier is ordered by
/// (-score, word length, reading, word), where the reading is the smallest compatible one reaching the word's best
/// compatible score. That score (`lp_max`) is the first compatible entry of the word in bucket order.
#[cfg(test)]
pub fn predict(
    idx: &Index,
    lm: &Lm,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    mode: Mode,
    limit: usize,
) -> Vec<(String, f64, bool, Vec<String>)> {
    predict_capped(idx, lm, cfg, v, units, mode, limit, None)
}

/// `predict` with an optional upper bound `max_chars` on candidate word length (in Unicode scalar values), skipped during
/// the bucket scan before `limit` applies (docs/spec/prediction.md §3.3, §6).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_capped(
    idx: &Index,
    lm: &Lm,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    mode: Mode,
    limit: usize,
    max_chars: Option<usize>,
) -> Vec<(String, f64, bool, Vec<String>)> {
    predict_capped_in(idx, lm, cfg, v, units, mode, limit, max_chars, None, None).0
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_capped_in(
    idx: &Index,
    lm: &Lm,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    mode: Mode,
    limit: usize,
    max_chars: Option<usize>,
    cached_ctx: Option<&PredCtx>,
    cancel: Option<(&AtomicU64, u64)>,
) -> (Vec<(String, f64, bool, Vec<String>)>, Option<PredCtx>) {
    if limit == 0 || units.is_empty() {
        return (Vec::new(), None);
    }
    let cfg = cfg.into();
    let pctx = std::cell::OnceCell::new();
    let get_pctx = || match cached_ctx {
        Some(c) => c,
        None => pctx.get_or_init(|| lm.pred_ctx(v)),
    };
    let pre_filter = |Hit(e, _): Hit, max_tier: usize| -> bool {
        if max_tier > 0 {
            return true;
        }
        e.wid != u32::MAX && get_pctx().find_succ(lm, e.wid).is_some()
    };
    let classify = |Hit(e, _): Hit, max_tier: usize| {
        let pctx = get_pctx();
        let wid = (e.wid != u32::MAX).then_some(e.wid);
        let found = wid.and_then(|w| pctx.find_succ(lm, w));
        let tier = usize::from(found.is_none());
        if tier > max_tier {
            return None;
        }
        Some((tier, pctx.word_by_id_found(lm, cfg, wid, found, e.lp)))
    };
    let out = tiered_in(idx, units, mode, limit, max_chars, cancel, pre_filter, classify)
        .into_iter()
        .map(|(h, s, t)| (idx.hword(h).to_string(), s, t == 0, idx.reading_names(h)))
        .collect();
    (out, pctx.into_inner())
}

const PREDICT_CHAIN_MIN_TOT: f64 = 10.0;
const PREDICT_CHAIN_PREFILTER: usize = 64;

/// Zero-key next-word prediction after selecting a Chinese word (`PRED-CHAIN-2`, docs/spec/prediction.md §3.4):
/// prefilters `PlainCtx::seen()` with a Top-64 raw-count min-heap, scores via `Index::primary_wid_entry`,
/// `CappedLexicon::best_lp_delta`, `demote`, and `Lm::word3_in`, and resolves canonical readings for the final `limit` hits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_next_word(
    idx: &Index,
    lm: &Lm,
    capped: &CappedLexicon,
    cfg: Scoring,
    demote: bool,
    u: Option<&str>,
    v: &str,
    limit: usize,
) -> Vec<(String, f64, Vec<String>)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    if limit == 0 {
        return Vec::new();
    }
    let ctx = lm.context_of(v);
    let pc = lm.plain_ctx(ctx);
    if pc.tot < PREDICT_CHAIN_MIN_TOT {
        return Vec::new();
    }
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(PREDICT_CHAIN_PREFILTER + 1);
    for (wid, count) in pc.seen() {
        if heap.len() < PREDICT_CHAIN_PREFILTER {
            heap.push(Reverse((count, wid)));
        } else if let Some(&Reverse(min)) = heap.peek()
            && (count, wid) > min
        {
            heap.pop();
            heap.push(Reverse((count, wid)));
        }
    }
    let uid = u.and_then(|s| lm.word_id(s));
    let vid = lm.word_id(v);
    let mut memo = crate::trigram::TriMemo::default();
    let mut scored: Vec<(f64, String, Vec<String>)> = Vec::with_capacity(heap.len());
    for Reverse((_, wid)) in heap {
        let Some((word, _, fallback_reading)) = idx.primary_wid_entry(wid) else { continue };
        if word.is_empty() || !word.chars().all(crate::learn::is_han) {
            continue;
        }
        let Some((lp, delta)) = capped.best_lp_delta(&fallback_reading, &word) else { continue };
        let score = lm.word3_in(&mut memo, cfg, uid, vid, Some(wid), lp) - if demote { delta } else { 0.0 };
        scored.push((score, word, fallback_reading));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(limit);
    let base = capped.base();
    scored
        .into_iter()
        .map(|(score, word, fallback_reading)| {
            let reading = base.word_info(&word).map_or(fallback_reading, |(syls, _)| syls);
            (word, score, reading)
        })
        .collect()
}

/// The words compatible with `units` (prefix reading, also the abbreviation reading in `Mode::PA`, or in `Mode::PT` only the toned reading with
/// one unit per syllable), one entry per word in bucket order,
/// split into tiers by `classify` (tier, score) from the entry (its word, `Index::hword`, is a walk into the lexicon that only a `classify`
/// that needs it pays), each tier ordered by (-score, word length, reading, word) and cut to `limit`, the tiers
/// in order, at most `limit` in all: (entry, score, tier). When `max_chars` is `Some(mc)`, words longer than `mc` characters are skipped
/// during the scan before `limit`. Shared by `predict`, `predict_digits` and `predict_english`.
#[allow(clippy::too_many_arguments)]
pub(in crate::predict) fn tiered_in(
    idx: &Index,
    units: &[Unit],
    mode: Mode,
    limit: usize,
    max_chars: Option<usize>,
    cancel: Option<(&AtomicU64, u64)>,
    pre_filter: impl Fn(Hit, usize) -> bool,
    mut classify: impl FnMut(Hit, usize) -> Option<(usize, f64)>,
) -> Vec<(Hit, f64, usize)> {
    if limit == 0 {
        return Vec::new();
    }
    let Some(mut bucket) = idx.bucket(units, mode) else { return Vec::new() };
    let mut seen = SeenLoan::borrow();
    // A tier keeps each word's score and the place of its entry, not the entry: a bucket lists tens of thousands of words.
    let mut tiers: [Vec<(f64, Pos)>; 3] = Default::default();
    let mut max_tier = 2usize;
    let core_mapped = idx.core.ents.is_mapped();
    // Every entry in `idx.bucket(&units[0].chars)` has first syllable starting with `units[0].chars`,
    // so a single unfinished unit in `Mode::P`/`Mode::PA` is unconditionally compatible without reading `rd_to_lex`.
    let bucket_always_compat = mode != Mode::PT && units.len() == 1 && !units[0].done;
    let syl = |s: u32| idx.syl(s);
    // A long bucket is read ahead (`Ahead`) with the compatibility of its core readings; the same length checks as the scan's below, which
    // come before `pre_filter` (whose answer depends on the scan's order).
    let core_matched = bucket.core_matched();
    let mut ahead = (!bucket_always_compat && !core_matched && bucket.use_stream).then(Ahead::new);
    let keep = |e: &Ent| {
        let w = e.wlen as usize;
        !(max_chars.is_some_and(|mc| w > mc)
            || (core_mapped && if mode == Mode::PT { w != units.len() } else { w < units.len() }))
    };
    let mut step = 0usize;
    loop {
        if step & 511 == 0 && cancel.is_some_and(|(live, g)| live.load(AtomicOrdering::Relaxed) != g) {
            return Vec::new();
        }
        step = step.wrapping_add(1);
        let (p, h) = match ahead.as_mut() {
            Some(a) => match a.next(&mut bucket, idx, units, mode, keep) {
                Some(x) => x,
                None => break,
            },
            None => match bucket.next_pos() {
                Some(p) => (p, bucket.hit_scan(p)),
                None => break,
            },
        };
        let e = &h.0;
        if max_chars.is_some_and(|mc| e.wlen as usize > mc) {
            continue;
        }
        if !h.1 && core_mapped {
            if mode == Mode::PT {
                if e.wlen as usize != units.len() {
                    continue;
                }
            } else if (e.wlen as usize) < units.len() {
                continue;
            }
        }
        if !pre_filter(h, max_tier) {
            continue;
        }
        let pre = ahead.as_ref().and_then(|a| a.get(&h));
        let ok = if bucket_always_compat || (core_matched && !h.1) {
            true
        } else if let Some((ok, _)) = pre {
            ok
        } else {
            compat_in(units, mode, &bucket.syl_ids(&h), syl)
        };
        // Before the dedupe: a left-out reading must not take the word's place from one of its other readings (docs/spec/prediction.md §2.6).
        let excluded = |bucket: &Merge<'_>| match pre {
            Some((_, r)) => idx.excl.has_word(e.wix) && idx.excl.contains(e.wix, r),
            None => bucket.excluded(&h),
        };
        if ok
            && !excluded(&bucket)
            && seen.insert(e.wix)
            && let Some((t, s)) = classify(h, max_tier)
        {
            tiers[t].push((s, p));
            if t == 0 && tiers[0].len() >= limit {
                max_tier = 0;
            } else if t <= 1 && max_tier > 1 && tiers[0].len() + tiers[1].len() >= limit {
                max_tier = 1;
            }
        }
    }
    let mut out: Vec<(Hit, f64, usize)> = Vec::new();
    for (t, tier) in tiers.iter_mut().enumerate() {
        // Equal in score, word length and reading: the word's bytes (the `wix` order is the byte order inside the core's part only).
        let order = |a: &(f64, Pos), b: &(f64, Pos)| {
            b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then_with(|| {
                let (x, y) = (bucket.hit(a.1), bucket.hit(b.1));
                x.0.wlen
                    .cmp(&y.0.wlen)
                    .then_with(|| idx.rk(x).cmp(&idx.rk(y)))
                    .then_with(|| if !x.1 && !y.1 { x.0.wix.cmp(&y.0.wix) } else { idx.hword(x).cmp(&idx.hword(y)) })
            })
        };
        if tier.len() > limit && limit > 0 {
            tier.select_nth_unstable_by(limit - 1, order);
            tier.truncate(limit);
        }
        tier.sort_by(order);
        out.extend(tier.iter().map(|&(s, p)| (bucket.hit(p), s, t)));
    }
    out.truncate(limit);
    out
}

/// Whether each reading of the core's part among a stretch of a bucket scan's entries is compatible with `units` (and the reading's lexicon
/// index), worked out for the whole stretch in reading order before the scan goes through it (PERKEY-LOOKUP-1 §1.2). The scan visits its entries
/// by score, so their readings come in no order and reading each one's key through the shared cache costs three lookups per entry; sorted, the
/// readings, their `rd_to_lex` and their keys are runs of neighbouring values, read through a few block copies. Compatibility depends on the
/// reading alone, so the scan's results are unchanged.
struct CoreCompat {
    /// The core part's reading numbers, ascending, distinct.
    rds: Vec<u32>,
    ok: Vec<bool>,
    lex_r: Vec<u32>,
}

/// Block copies `CoreCompat::of` reads through (4 × 4 KiB): the reads run in order through `rd_to_lex`, then through the readings and their keys.
const COMPAT_BLOCKS: usize = 4;

/// Entries a bucket scan reads ahead before going through them (`Ahead`): 2,048 × 40 bytes = 80 KiB, dropped with the scan. Long enough that
/// a stretch's readings share their blocks, short enough to stay a small transient buffer (a bucket holds up to tens of thousands of entries).
const SCAN_AHEAD: usize = 2048;

impl CoreCompat {
    /// The readings of `ents` (core part), or `None` when the core's part is not read through the shared cache.
    fn of<'e>(idx: &Index, units: &[Unit], mode: Mode, ents: impl Iterator<Item = &'e Ent>) -> Option<CoreCompat> {
        let U32View::Cached { file, off, n } = idx.core.rd_to_lex.all() else { return None };
        let mut rds: Vec<u32> = ents.map(|e| e.rd).collect();
        rds.sort_unstable();
        rds.dedup();
        let mut lb = crate::block_cache::LocalBlocks::new(COMPAT_BLOCKS);
        let mut by_lex: Vec<(u32, u32)> = rds
            .iter()
            .enumerate()
            .map(|(i, &rd)| {
                assert!((rd as usize) < n, "u32 index out of bounds");
                (lb.read_u32_le(file, off + rd as usize * 4), i as u32)
            })
            .collect();
        by_lex.sort_unstable();
        let keys = idx.lex.keys();
        let (mut ok, mut lex_r) = (vec![false; rds.len()], vec![0u32; rds.len()]);
        for (r, i) in by_lex {
            ok[i as usize] = compat_in(units, mode, &keys.key_of_local(&mut lb, r as usize), |s| idx.syl(s));
            lex_r[i as usize] = r;
        }
        Some(CoreCompat { rds, ok, lex_r })
    }

    /// (compatible, lexicon index) of the core part's reading `rd`; `None` for a reading the stretch left out.
    #[inline]
    fn get(&self, rd: u32) -> Option<(bool, u32)> {
        self.rds.binary_search(&rd).ok().map(|i| (self.ok[i], self.lex_r[i]))
    }
}

/// A bucket scan's entries read ahead `SCAN_AHEAD` at a time, each stretch with the `CoreCompat` of the core entries `keep` lets through (at
/// least those the scan checks; a reading left out is read the scan's own way). Every entry is read once, as the scan alone would read it.
struct Ahead {
    buf: Vec<(Pos, Hit)>,
    at: usize,
    compat: Option<CoreCompat>,
}

impl Ahead {
    fn new() -> Ahead {
        Ahead { buf: Vec::new(), at: 0, compat: None }
    }

    /// The scan's next entry, and the compatibility of its stretch.
    fn next(
        &mut self,
        b: &mut Merge<'_>,
        idx: &Index,
        units: &[Unit],
        mode: Mode,
        keep: impl Fn(&Ent) -> bool,
    ) -> Option<(Pos, Hit)> {
        if self.at == self.buf.len() {
            self.buf.clear();
            self.at = 0;
            while self.buf.len() < SCAN_AHEAD {
                let Some(p) = b.next_pos() else { break };
                let h = b.hit_scan(p);
                self.buf.push((p, h));
            }
            if self.buf.is_empty() {
                return None;
            }
            self.compat = CoreCompat::of(
                idx,
                units,
                mode,
                self.buf.iter().filter(|(_, h)| !h.1 && keep(&h.0)).map(|(_, h)| &h.0),
            );
        }
        self.at += 1;
        Some(self.buf[self.at - 1])
    }

    /// (compatible, lexicon index) of a core entry's reading, from its stretch.
    #[inline]
    fn get(&self, h: &Hit) -> Option<(bool, u32)> {
        if h.1 { None } else { self.compat.as_ref().and_then(|c| c.get(h.0.rd)) }
    }
}

/// The words compatible (prefix reading) with `units`, one entry per word in bucket order: (word, score, model id). The first compatible
/// entry of a word is its best, so the score is the word's best compatible lp (predict3.reference of the Python baseline).
pub fn compat_words<'i>(idx: &'i Index, units: &[Unit]) -> Vec<(WordBuf<'i>, f64, Option<u32>)> {
    let Some(mut bucket) = idx.bucket(units, Mode::P) else { return Vec::new() };
    let core_matched = bucket.core_matched();
    let mut ahead = (!core_matched && bucket.use_stream).then(Ahead::new);
    let mut seen = SeenLoan::borrow();
    let mut out = Vec::new();
    loop {
        let h = match ahead.as_mut() {
            Some(a) => match a.next(&mut bucket, idx, units, Mode::P, |_| true) {
                Some(x) => x.1,
                None => break,
            },
            None => match bucket.next() {
                Some(h) => h,
                None => break,
            },
        };
        let ok = ahead.as_ref().and_then(|a| a.get(&h)).map(|x| x.0);
        if ((core_matched && !h.1) || ok.unwrap_or_else(|| compat_prefix(units, &bucket.syl_ids(&h), |s| idx.syl(s))))
            && seen.insert(h.0.wix)
        {
            out.push((idx.hword(h), h.0.lp, (h.0.wid != u32::MAX).then_some(h.0.wid)));
        }
    }
    out
}

/// The words of a set that the lexicon has, ordered by (-score, word length, reading, word), at most `limit`: (word, score, reading).
pub(in crate::predict) fn known_row<'a, W: Borrow<str>>(
    rows: impl Iterator<Item = (f64, W, DigitWordRef<'a>)>,
    limit: usize,
) -> Vec<(String, f64, Vec<String>)> {
    let mut rows: Vec<_> = rows.collect();
    rows.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then(a.2.wlen().cmp(&b.2.wlen()))
            .then(a.2.rk().cmp(&b.2.rk()))
            .then(a.1.borrow().cmp(b.1.borrow()))
    });
    rows.truncate(limit);
    rows.into_iter().map(|(s, w, info)| (w.borrow().to_string(), s, info.reading())).collect()
}

/// The prediction row behind an English word (docs/spec/english-mixed.md §8): (word, score, reading), best first, at most `limit`. `f` is the
/// word's row of the table, `v` the history word of the text before (`<s>` after English). With units: the words of `f` that are
/// compatible come first, scored `lam * log10 P(w | e) + (1 - lam) * lp`; then the other compatible words as `predict` orders them
/// (successors of `v` first). Without units: the words of `f` that the lexicon has, scored `log10 P(w | e)`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_english_capped(
    idx: &Index,
    lm: &Lm,
    f: &Followers,
    words: &DigitWords,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    mode: Mode,
    limit: usize,
    max_chars: Option<usize>,
) -> Vec<(String, f64, Vec<String>)> {
    predict_english_capped_in(idx, lm, f, words, cfg, v, units, mode, limit, max_chars, None, None).0
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_english_capped_in(
    idx: &Index,
    lm: &Lm,
    f: &Followers,
    words: &DigitWords,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    mode: Mode,
    limit: usize,
    max_chars: Option<usize>,
    cached_ctx: Option<&PredCtx>,
    cancel: Option<(&AtomicU64, u64)>,
) -> (Vec<(String, f64, Vec<String>)>, Option<PredCtx>) {
    let cfg = cfg.into();
    if units.is_empty() {
        let rows = f.words().filter_map(|w| {
            let info = words.get(w)?;
            Some((f.p_w_given_e(w, lm.unigram_back(cfg, info.wid(), info.lp())).log10(), w, info))
        });
        return (known_row(rows, limit), None);
    }
    if limit == 0 {
        return (Vec::new(), None);
    }
    let pctx = std::cell::OnceCell::new();
    let get_pctx = || match cached_ctx {
        Some(c) => c,
        None => pctx.get_or_init(|| lm.pred_ctx(v)),
    };
    let classify = |h: Hit, max_tier: usize| {
        let (e, word) = (h.0, idx.hword(h));
        let wid = (e.wid != u32::MAX).then_some(e.wid);
        if f.contains(&word) {
            Some((0, cfg.lam * f.p_w_given_e(&word, lm.unigram_back(cfg, wid, e.lp)).log10() + (1.0 - cfg.lam) * e.lp))
        } else {
            let pctx = get_pctx();
            let found = wid.and_then(|w| pctx.find_succ(lm, w));
            let tier = 1 + usize::from(found.is_none());
            if tier > max_tier {
                return None;
            }
            Some((tier, pctx.word_by_id_found(lm, cfg, wid, found, e.lp)))
        }
    };
    let out = tiered_in(idx, units, mode, limit, max_chars, cancel, |_, _| true, classify)
        .into_iter()
        .map(|(h, s, _)| (idx.hword(h).to_string(), s, idx.reading_names(h)))
        .collect();
    (out, pctx.into_inner())
}
