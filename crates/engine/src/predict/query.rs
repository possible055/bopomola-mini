// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use super::{
    Borrow, CappedLexicon, DigitTable, DigitWordRef, DigitWords, Followers, HashSet, Hit, Index, Lm, Mode, Ordering,
    ScanCancel, ScanScratch, Scoring, Unit, WordBuf, pow10, run,
};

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

#[cfg(test)]
/// `predict` with an optional upper bound `max_chars` on candidate word length (in Unicode scalar values), skipped during
/// the query before `limit` applies (docs/spec/prediction.md §3.3, §6).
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
    let mut scratch = ScanScratch::default();
    predict_capped_with_scratch(idx, lm, cfg, v, units, mode, limit, max_chars, &mut scratch)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_capped_with_scratch(
    idx: &Index,
    lm: &Lm,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    mode: Mode,
    limit: usize,
    max_chars: Option<usize>,
    scratch: &mut ScanScratch<'_>,
) -> Vec<(String, f64, bool, Vec<String>)> {
    if limit == 0 || units.is_empty() || scratch.cancel.is_stale() {
        return Vec::new();
    }
    let q = Query { units, mode, limit, max_chars, cancel: scratch.cancel };
    row_general(idx, lm, cfg.into(), v, &q, scratch)
        .into_iter()
        .map(|(h, s, t)| (idx.hword(h).to_string(), s, t == 0, idx.reading_names(h)))
        .collect()
}

pub(super) struct Query<'q> {
    pub(super) units: &'q [Unit],
    pub(super) mode: Mode,
    pub(super) limit: usize,
    /// Longer words are left out before `limit` applies.
    pub(super) max_chars: Option<usize>,
    pub(super) cancel: ScanCancel<'q>,
}

pub(super) type Row = Vec<(Hit, f64, usize)>;

pub(crate) type AfterTables<'a> = (&'a crate::digits::DigitSums, &'a run::AfterDigits);

fn row_general(idx: &Index, lm: &Lm, cfg: Scoring, v: &str, q: &Query<'_>, scratch: &mut ScanScratch<'_>) -> Row {
    idx.row_run(lm, cfg, v, q, &mut scratch.run).unwrap_or_else(|| {
        scratch.prepare_context(v);
        by_entry(idx, q, scratch, score_general(lm, cfg, v, &scratch.fallback))
    })
}

pub(super) fn score_general<'a>(
    lm: &'a Lm,
    cfg: Scoring,
    v: &'a str,
    cache: &'a std::cell::OnceCell<crate::lm::PredCtx>,
) -> impl FnMut(Hit, usize) -> Option<(usize, f64)> + 'a {
    move |Hit(e, _), last| {
        let pctx = cache.get_or_init(|| lm.pred_ctx(v));
        let wid = (e.wid != u32::MAX).then_some(e.wid);
        let found = wid.and_then(|w| pctx.find_succ(lm, w));
        let tier = usize::from(found.is_none());
        (tier <= last).then(|| (tier, pctx.word_by_id_found(lm, cfg, wid, found, e.lp)))
    }
}

#[allow(clippy::too_many_arguments)]
fn row_digits(
    idx: &Index,
    lm: &Lm,
    table: &DigitTable,
    after: Option<AfterTables<'_>>,
    cfg: Scoring,
    v: &str,
    q: &Query<'_>,
    scratch: &mut ScanScratch<'_>,
) -> Row {
    let run = after.and_then(|(sums, a)| idx.row_digits_run(lm, table, sums, a, cfg, v, q, &mut scratch.run));
    run.unwrap_or_else(|| by_entry(idx, q, scratch, score_digits(idx, lm, table, cfg, v)))
}

fn score_digits<'a>(
    idx: &'a Index,
    lm: &'a Lm,
    table: &'a DigitTable,
    cfg: Scoring,
    v: &'a str,
) -> impl FnMut(Hit, usize) -> Option<(usize, f64)> + 'a {
    move |h, last| {
        let (e, word) = (h.0, idx.hword(h));
        let tier = usize::from(!table.is_successor(v, &word));
        if tier > last {
            return None;
        }
        let p = table.p_w_given_vd(&word, v, lm.unigram_back(cfg, idx.hwid(h), e.lp));
        Some((tier, if p > 0.0 { cfg.lam * p.log10() + (1.0 - cfg.lam) * e.lp } else { f64::NEG_INFINITY }))
    }
}

/// The row right after digits, before any symbol: the successor layer's words the lexicon has. No length limit applies.
fn row_digits_bare(
    lm: &Lm,
    table: &DigitTable,
    after: Option<AfterTables<'_>>,
    words: &DigitWords,
    cfg: Scoring,
    v: &str,
    q: &Query<'_>,
) -> Vec<(String, f64, Vec<String>)> {
    if let Some(row) = after.and_then(|(sums, a)| a.bare_row(lm, table, sums, words, cfg, v, q)) {
        return row;
    }
    let rows = q.cancel.scan(table.successors(v)).filter_map(|w| {
        let info = words.get(&w)?;
        Some((table.p_w_given_vd(&w, v, lm.unigram_back(cfg, info.wid(), info.lp())).log10(), w, info))
    });
    known_row(rows, q)
}

#[allow(clippy::too_many_arguments)]
fn row_english(
    idx: &Index,
    lm: &Lm,
    f: &Followers,
    words: &DigitWords,
    cfg: Scoring,
    v: &str,
    q: &Query<'_>,
    scratch: &mut ScanScratch<'_>,
) -> Row {
    idx.row_english_run(lm, f, words, cfg, v, q, &mut scratch.run).unwrap_or_else(|| {
        scratch.prepare_context(v);
        by_entry(idx, q, scratch, score_english(idx, lm, f, cfg, v, &scratch.fallback))
    })
}

fn score_english<'a>(
    idx: &'a Index,
    lm: &'a Lm,
    f: &'a Followers,
    cfg: Scoring,
    v: &'a str,
    cache: &'a std::cell::OnceCell<crate::lm::PredCtx>,
) -> impl FnMut(Hit, usize) -> Option<(usize, f64)> + 'a {
    let mut after_v = score_general(lm, cfg, v, cache);
    move |h, last| {
        let (e, word) = (h.0, idx.hword(h));
        if f.contains(&word) {
            return Some((
                0,
                cfg.lam * f.p_w_given_e(&word, lm.unigram_back(cfg, idx.hwid(h), e.lp)).log10()
                    + (1.0 - cfg.lam) * e.lp,
            ));
        }
        let (tier, s) = after_v(h, last.checked_sub(1)?)?;
        Some((1 + tier, s))
    }
}

/// The row right behind an English word, before any symbol: the words of its row `f` that the lexicon has.
fn row_english_bare(
    lm: &Lm,
    f: &Followers,
    words: &DigitWords,
    cfg: Scoring,
    q: &Query<'_>,
) -> Vec<(String, f64, Vec<String>)> {
    let rows = q.cancel.scan(f.words()).filter_map(|w| {
        let info = words.get(w)?;
        Some((f.p_w_given_e(w, lm.unigram_back(cfg, info.wid(), info.lp())).log10(), w, info))
    });
    known_row(rows, q)
}

const PREDICT_CHAIN_MIN_TOT: f64 = 10.0;
const PREDICT_CHAIN_PREFILTER: usize = 64;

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
    scratch: &ScanScratch<'_>,
) -> Vec<(String, f64, Vec<String>)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    if limit == 0 {
        return Vec::new();
    }
    let ctx = lm.context_of(v);
    let scores = lm.scores(cfg, ctx);
    if scores.ctx.tot < PREDICT_CHAIN_MIN_TOT {
        return Vec::new();
    }
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(PREDICT_CHAIN_PREFILTER + 1);
    for (wid, count) in scratch.cancel.scan(scores.ctx.seen()) {
        if heap.len() < PREDICT_CHAIN_PREFILTER {
            heap.push(Reverse((count, wid)));
        } else if let Some(&Reverse(min)) = heap.peek()
            && (count, wid) > min
        {
            heap.pop();
            heap.push(Reverse((count, wid)));
        }
    }
    if scratch.cancel.is_stale() {
        return Vec::new();
    }
    let after = lm.word_after(cfg, u.and_then(|s| lm.word_id(s)), lm.word_id(v));
    let mut run = run::RunScratch::default();
    let mut scored: Vec<(f64, String, Vec<String>)> = Vec::with_capacity(heap.len());
    for Reverse((count, wid)) in heap {
        // The edges of the row start at `</s>`, which is no word.
        let Some((h, side)) = idx.best_entry(wid, &mut run) else { continue };
        let (word, fallback_reading) = (idx.hword(h).to_string(), idx.reading_names(h));
        if word.is_empty() || !word.chars().all(crate::learn::is_han) {
            continue;
        }
        let Some((lp, delta)) = capped.best_lp_delta(&fallback_reading, &word) else { continue };
        let score =
            scores.term(after(wid, scores.seen(count, &side, pow10(lp))), lp) - if demote { delta } else { 0.0 };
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

fn by_entry(
    idx: &Index,
    q: &Query<'_>,
    scratch: &ScanScratch<'_>,
    mut classify: impl FnMut(Hit, usize) -> Option<(usize, f64)>,
) -> Row {
    if q.limit == 0 {
        return Vec::new();
    }
    let mut tiers: [Vec<(f64, Hit)>; 3] = Default::default();
    let (mut seen, mut last) = (HashSet::new(), 2);
    for h in q.cancel.scan(idx.entries(q.units, q.mode, scratch)) {
        // Before the dedupe: a left-out reading must not take the word's place from one of its other readings (docs/spec/prediction.md §2.6).
        if q.max_chars.is_some_and(|most| h.0.wlen as usize > most) || idx.left_out(h) || !seen.insert(h.0.wix) {
            continue;
        }
        if let Some((t, s)) = classify(h, last) {
            tiers[t].push((s, h));
            if t == 0 && tiers[0].len() >= q.limit {
                last = 0;
            } else if t <= 1 && last > 1 && tiers[0].len() + tiers[1].len() >= q.limit {
                last = 1;
            }
        }
    }
    if q.cancel.is_stale() {
        return Vec::new();
    }
    let word = |h: Hit| idx.hword(h);
    let mut out: Row = Vec::new();
    for (t, mut tier) in tiers.into_iter().enumerate() {
        let order = |a: &(f64, Hit), b: &(f64, Hit)| idx.tier_order(&word, *a, *b);
        if tier.len() > q.limit {
            tier.select_nth_unstable_by(q.limit - 1, order);
            tier.truncate(q.limit);
        }
        tier.sort_by(order);
        out.extend(tier.into_iter().map(|(s, h)| (h, s, t)));
    }
    out.truncate(q.limit);
    out
}

pub fn compat_words<'i>(idx: &'i Index, units: &[Unit]) -> Vec<(WordBuf<'i>, f64, Option<u32>)> {
    let mut seen = HashSet::new();
    let first = idx.entries(units, Mode::P, &ScanScratch::default()).into_iter().filter(|h| seen.insert(h.0.wix));
    first.map(|h| (idx.hword(h), idx.hlp(h), idx.hwid(h))).collect()
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_digits_capped_with_scratch(
    idx: &Index,
    lm: &Lm,
    table: &DigitTable,
    after: Option<AfterTables<'_>>,
    words: &DigitWords,
    cfg: impl Into<Scoring>,
    v: &str,
    units: &[Unit],
    limit: usize,
    max_chars: Option<usize>,
    scratch: &mut ScanScratch<'_>,
) -> Vec<(String, f64, Vec<String>)> {
    if limit == 0 || scratch.cancel.is_stale() {
        return Vec::new();
    }
    let cfg = cfg.into();
    let q = Query { units, mode: Mode::P, limit, max_chars, cancel: scratch.cancel };
    if units.is_empty() {
        return row_digits_bare(lm, table, after, words, cfg, v, &q);
    }
    row_digits(idx, lm, table, after, cfg, v, &q, scratch)
        .into_iter()
        .map(|(h, s, _)| (idx.hword(h).to_string(), s, idx.reading_names(h)))
        .collect()
}

/// The order of a bare row: (-score, word length, reading, word).
pub(super) fn known_order(a: (f64, &str, &DigitWordRef<'_>), b: (f64, &str, &DigitWordRef<'_>)) -> Ordering {
    b.0.partial_cmp(&a.0)
        .unwrap_or(Ordering::Equal)
        .then(a.2.wlen().cmp(&b.2.wlen()))
        .then(a.2.rk().cmp(&b.2.rk()))
        .then(a.1.cmp(b.1))
}

/// The words of a set that the lexicon has, ordered by (-score, word length, reading, word), at most `limit`: (word, score, reading).
fn known_row<'a, W: Borrow<str>>(
    rows: impl Iterator<Item = (f64, W, DigitWordRef<'a>)>,
    q: &Query<'_>,
) -> Vec<(String, f64, Vec<String>)> {
    let mut rows: Vec<_> = rows.collect();
    if q.cancel.is_stale() {
        return Vec::new();
    }
    rows.sort_by(|a, b| known_order((a.0, a.1.borrow(), &a.2), (b.0, b.1.borrow(), &b.2)));
    rows.truncate(q.limit);
    rows.into_iter().map(|(s, w, info)| (w.borrow().to_string(), s, info.reading())).collect()
}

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
    let mut scratch = ScanScratch::default();
    predict_english_capped_with_scratch(idx, lm, f, words, cfg, v, units, mode, limit, max_chars, &mut scratch)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_english_capped_with_scratch(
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
    scratch: &mut ScanScratch<'_>,
) -> Vec<(String, f64, Vec<String>)> {
    if limit == 0 || scratch.cancel.is_stale() {
        return Vec::new();
    }
    let cfg = cfg.into();
    let q = Query { units, mode, limit, max_chars, cancel: scratch.cancel };
    if units.is_empty() {
        return row_english_bare(lm, f, words, cfg, &q);
    }
    row_english(idx, lm, f, words, cfg, v, &q, scratch)
        .into_iter()
        .map(|(h, s, _)| (idx.hword(h).to_string(), s, idx.reading_names(h)))
        .collect()
}
