use super::beam::decode_segment_impl;
use super::{DecodedWord, End, Learn, Scored, Sinit};
use crate::Error;
use crate::learn::{Level, NEXT_PREFIX, context_key, is_single, record_key};
use crate::lm::{CappedLexicon, Ctx, Lm, Profile, Scoring, pow10};
use crate::trigram::{TriCtx, TriMemo};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Pattern decoding (docs/spec/pinyin.md §2): at most this many lexicon readings a span of pattern units is looked up under.
pub const PATTERN_READINGS: usize = 16;

/// Pattern decoding (docs/spec/pinyin.md §2): at most this many words are tried per span, across all of its matching readings.
pub const PATTERN_WORDS: usize = 48;

/// Pattern decoding (docs/spec/pinyin.md §2): of a span's `PATTERN_WORDS`, at most this many come from readings with a larger `Unit::AnyOf`
/// penalty than the span's least penalized reading (typo alternatives, longer syllables for an unfinished one); keeps the beam's work
/// near that of exact input.
pub const PATTERN_WORDS_PENALIZED: usize = 4;

/// Pattern decoding (docs/spec/pinyin.md §2): log10 penalty per `Unit::Abbr` in a word's span.
pub const DELTA_ABBR: f64 = 0.0;

/// Decodes pattern input (`crate::pattern::Unit`: toneless syllables and initial-only abbreviations) in one pass of the beam decoder:
/// each span of `1..=MAX_PATTERN_LEN` units is read through the matching lexicon readings from `index` (`CappedLexicon::pattern_sources`),
/// scored by the same n-gram, learning, demotion, word-boost and reading-term rules as `decode_segment_fuzzy`. Returns the n-best paths
/// (one per surface), best first, or `Err(Error::NoPath { len })` when nothing covers the segment or `index` does not match `lex`.
#[allow(clippy::too_many_arguments)]
pub fn decode_segment_pattern<'a>(
    lex: &'a CappedLexicon,
    index: &crate::pattern::PatternIndex,
    units: &[crate::pattern::Unit],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
) -> Result<Vec<Scored<'a>>, Error> {
    Ok(decode_segment_pattern_flagged(lex, index, units, lm, scoring, start, end, beam, learn, demote)?
        .into_iter()
        .map(|(s, _, _)| s)
        .collect())
}

/// `decode_segment_pattern`, also returning whether each path received a learned boost (`bool`, for semantic-rerank learning guard)
/// and each word's winning toned Bopomofo lexicon reading (`Vec<Vec<String>>`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_segment_pattern_flagged<'a>(
    lex: &'a CappedLexicon,
    index: &crate::pattern::PatternIndex,
    units: &[crate::pattern::Unit],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
) -> Result<Vec<(Scored<'a>, bool, Vec<Vec<String>>)>, Error> {
    let base = &*lex.base;
    let syl_names = base.syl_names();
    Ok(decode_segment_impl(
        lex,
        &[],
        lm,
        scoring,
        start,
        end,
        beam,
        learn,
        demote,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        None,
        None,
        Some((index, units)),
        None,
    )?
    .into_iter()
    .map(|(scored, boosted, r_idxs)| {
        let readings = r_idxs
            .into_iter()
            .map(|r| base.key_of(r).iter().map(|id| syl_names[id as usize].clone()).collect())
            .collect();
        (scored, boosted, readings)
    })
    .collect())
}

#[derive(PartialEq, Eq)]
struct PatternCacheTag {
    capped_ptr: usize,
    lex_ptr: usize,
    lm_ptr: usize,
    lam_bits: u64,
    profile: Option<Profile>,
    demote: bool,
    boost: Option<(usize, usize, u64)>,
    reading_active: bool,
    learn_present: bool,
    learn_ptr: usize,
    learn_gen: u64,
    today: i64,
    eps_global_bits: u64,
    start: String,
    before_tail: String,
    beam: usize,
}

struct CachedPatternEntry {
    pos: usize,
    extra: bool,
    lp0: f64,
    wid: Option<u32>,
    pb0: f64,
    delta: f64,
    rd_term: f64,
}

struct CachedPatternSource {
    reading_idx: usize,
    names: Option<Vec<String>>,
    best: f64,
    entries: Vec<CachedPatternEntry>,
}

struct CachedPatternHyp {
    score: f64,
    surface: String,
    words: Vec<(usize, f64, f64, usize, usize)>,
    prev: Option<u32>,
    last: Option<u32>,
    boosted: bool,
}

/// Composition-scoped span & `Unit`-prefix DP cache for `Layout::Pinyin` (`End::Eos`, `Sinit::Off`).
/// Cleared on composition end or any setting/learner mutation; also self-invalidates on `PatternCacheTag` mismatch.
#[derive(Default)]
pub(crate) struct PatternDecodeCache {
    tag: Option<PatternCacheTag>,
    spans: HashMap<Vec<crate::pattern::UnitKey>, Vec<CachedPatternSource>>,
    dp: HashMap<Vec<crate::pattern::UnitKey>, Vec<CachedPatternHyp>>,
}

impl PatternDecodeCache {
    pub(crate) fn clear(&mut self) {
        self.tag = None;
        self.spans.clear();
        self.dp.clear();
    }
}

/// Composition-cached equivalent of `decode_segment_pattern_flagged(..., End::Eos, ...)` (with `Sinit::Off`):
/// mathematically identical to `decode_segment_pattern_flagged`, reusing resolved spans across sibling segmentations
/// and prefix DP columns across consecutive keystrokes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_segment_pattern_cached<'a>(
    lex: &'a CappedLexicon,
    index: &crate::pattern::PatternIndex,
    units: &[crate::pattern::Unit],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
    cache: &mut PatternDecodeCache,
) -> Result<Vec<(Scored<'a>, bool, Vec<Vec<String>>)>, Error> {
    let n = units.len();
    if n == 0 || !index.matches_lexicon(&lex.base) {
        return Err(Error::NoPath { len: n });
    }
    if learn.is_some_and(|l| l.sinit != Sinit::Off) {
        return decode_segment_pattern_flagged(lex, index, units, lm, scoring, start, End::Eos, beam, learn, demote);
    }
    let cfg: Scoring = scoring.into();
    let lam = cfg.lam;
    let tri_on = lm.tri_table(cfg).is_some();
    let boost = lex.boost_now();
    let base = &*lex.base;
    let reading_active = lex.reading.is_some() && lex.reading_active.load(std::sync::atomic::Ordering::Relaxed);
    let reading = lex.reading.as_ref().filter(|_| reading_active);
    let before_tail: String = {
        let t: Vec<char> = learn.map_or("", |l| l.before).chars().rev().take(crate::learn::MAX_CONTEXT).collect();
        t.into_iter().rev().collect()
    };
    let tag = PatternCacheTag {
        capped_ptr: (lex as *const CappedLexicon) as usize,
        lex_ptr: Arc::as_ptr(&lex.base) as usize,
        lm_ptr: (lm as *const Lm) as usize,
        lam_bits: lam.to_bits(),
        profile: cfg.profile,
        demote,
        boost: boost.map(|(s, v)| (s.as_ptr() as usize, s.len(), v.to_bits())),
        reading_active,
        learn_present: learn.is_some(),
        learn_ptr: learn.map_or(0, |l| (l.learner as *const _) as usize),
        learn_gen: learn.map_or(0, |l| l.learner.generation()),
        today: learn.map_or(0, |l| l.today),
        eps_global_bits: learn.map_or(0, |l| l.eps_global.to_bits()),
        start: start.to_string(),
        before_tail: before_tail.clone(),
        beam,
    };
    if cache.tag.as_ref() != Some(&tag) {
        cache.spans.clear();
        cache.dp.clear();
        cache.tag = Some(tag);
    }
    if cache.dp.len() > 512 {
        cache.dp.clear();
    }
    if cache.spans.len() > 1024 {
        cache.spans.clear();
    }

    let unit_keys: Vec<crate::pattern::UnitKey> = units.iter().map(crate::pattern::UnitKey::of).collect();
    let mut memo = TriMemo::default();
    let start_id = lex.model_id(lm, start);
    let start_prev = if start == "<s>" { start_id } else { None };

    // Longest prefix of `unit_keys` whose DP column is already cached.
    let mut lcp = n;
    while lcp > 0 && !cache.dp.contains_key(&unit_keys[..lcp]) {
        lcp -= 1;
    }

    let max_l = base.max_len.min(crate::pattern::MAX_PATTERN_LEN);

    enum CandSlot {
        One(usize),
        Many(Vec<usize>),
    }
    impl CandSlot {
        #[inline]
        fn find(&self, cand: &[WorkHyp<'_>], tri_on: bool, start: &str, before: &str, word: &str) -> Option<usize> {
            let matches = |q: usize| {
                let ws = &cand[q].words;
                let w_last = ws.last().map_or("", |x| x.1.as_str());
                let w_before =
                    if tri_on { if ws.len() >= 2 { ws[ws.len() - 2].1.as_str() } else { start } } else { "" };
                w_before == before && w_last == word
            };
            match self {
                Self::One(q) => matches(*q).then_some(*q),
                Self::Many(v) => v.iter().copied().find(|&q| matches(q)),
            }
        }
        #[inline]
        fn push(&mut self, q: usize) {
            match self {
                Self::One(p) => *self = Self::Many(vec![*p, q]),
                Self::Many(v) => v.push(q),
            }
        }
    }

    // Active DP columns needed for `i = lcp + 1 ..= n`: restore only columns `min_keep..=lcp` from `cache.dp`.
    struct WorkHyp<'a> {
        score: f64,
        surface: String,
        words: Vec<(usize, crate::WordBuf<'a>, f64, f64, usize, usize)>,
        prev: Option<u32>,
        last: Option<u32>,
        ctx: Ctx,
        tri: Option<TriCtx>,
        boosted: bool,
    }

    let materialize = |cached: &[CachedPatternHyp], memo: &mut TriMemo| -> Vec<WorkHyp<'a>> {
        cached
            .iter()
            .map(|ch| {
                let words = ch
                    .words
                    .iter()
                    .map(|&(pos, lp, delta, len, r)| (pos, lex.cent_entry(pos).0, lp, delta, len, r))
                    .collect();
                WorkHyp {
                    score: ch.score,
                    surface: ch.surface.clone(),
                    words,
                    prev: ch.prev,
                    last: ch.last,
                    ctx: lm.ctx_of(ch.last),
                    tri: lm.tri_of(cfg, ch.prev, ch.last, memo),
                    boosted: ch.boosted,
                }
            })
            .collect()
    };

    let last: Vec<WorkHyp<'a>> = if lcp == n {
        materialize(&cache.dp[&unit_keys[..n]], &mut memo)
    } else {
        let mut hyps: Vec<Vec<WorkHyp<'a>>> = (0..=n).map(|_| Vec::new()).collect();
        let min_keep = (lcp + 1).saturating_sub(max_l);
        if min_keep == 0 {
            hyps[0].push(WorkHyp {
                score: 0.0,
                surface: String::new(),
                words: Vec::new(),
                prev: start_prev,
                last: start_id,
                ctx: lm.ctx_of(start_id),
                tri: lm.tri_of(cfg, start_prev, start_id, &mut memo),
                boosted: false,
            });
        }
        for j in min_keep.max(1)..=lcp {
            if let Some(col) = cache.dp.get(&unit_keys[..j]) {
                hyps[j] = materialize(col, &mut memo);
            }
        }

        let mut scratch = String::new();
        for i in (lcp + 1)..=n {
            let mut cand: Vec<WorkHyp<'a>> = Vec::new();
            let mut idx: HashMap<String, CandSlot> = HashMap::new();
            let mut top: Vec<(usize, f64)> = Vec::with_capacity(beam.min(64) + 1);
            let mut floor = f64::NEG_INFINITY;
            for l in 1..=max_l.min(i) {
                if hyps[i - l].is_empty() {
                    continue;
                }
                let span_key = &unit_keys[i - l..i];
                if !cache.spans.contains_key(span_key) {
                    let raw = lex.pattern_sources(index, &units[i - l..i], learn, demote);
                    let mut prepared = Vec::with_capacity(raw.len());
                    for src in raw {
                        let Some(range) = src.range else { continue };
                        let reading_idx = src.reading_idx.expect("pattern source carries reading_idx");
                        let reading_best = if range.is_empty() { 0.0 } else { lex.cent(range.start).score };
                        let best = src.span_best.map_or(reading_best, |sb| sb.max(reading_best));
                        let dl = if demote { lex.deltas_in(&range) } else { &[] };
                        let span_names = src.names.as_deref().unwrap_or(&[]);
                        let mut entries = Vec::with_capacity(src.picked.len() + src.extra_picked.len());
                        for (p, extra) in
                            src.picked.iter().map(|&p| (p, false)).chain(src.extra_picked.iter().map(|&p| (p, true)))
                        {
                            let (word, lp0) = lex.cent_entry(p);
                            let wid = lex.model_id_at(lm, Some(p), &word);
                            let pb0 = pow10(lp0);
                            let mut delta = dl.iter().find(|&&(q, _)| q == p).map_or(0.0, |x| x.1) + src.pen;
                            if let Some((pos, v)) = boost
                                && pos.binary_search(&p).is_ok()
                            {
                                delta -= v;
                            }
                            let rd_term = match (reading, l) {
                                (Some(rd), 1) if !span_names.is_empty() => lex.term_at(rd, p, &span_names[0], &word),
                                _ => 0.0,
                            };
                            entries.push(CachedPatternEntry { pos: p, extra, lp0, wid, pb0, delta, rd_term });
                        }
                        prepared.push(CachedPatternSource { reading_idx, names: learn.and(src.names), best, entries });
                    }
                    cache.spans.insert(span_key.to_vec(), prepared);
                }
                let sources = &cache.spans[span_key];
                for src in sources {
                    let learned = match (learn, src.names.as_deref()) {
                        (Some(ln), Some(sp)) if ln.learner.has_reading(sp) => Some((ln, sp)),
                        _ => None,
                    };
                    let hits_of: Vec<usize>;
                    let mut hits: Vec<(Level, Vec<(&str, f64)>, bool)> = Vec::new();
                    if let Some((ln, span)) = learned {
                        let mut by_ctx: HashMap<String, usize> = HashMap::new();
                        hits_of = hyps[i - l]
                            .iter()
                            .map(|h| {
                                let key = record_key(context_key(&format!("{before_tail}{}", h.surface)), None);
                                *by_ctx.entry(key).or_insert_with_key(|k| {
                                    let (lv, ws) = ln.learner.lookup(k, span, ln.today);
                                    let sentence_start = k.starts_with(NEXT_PREFIX);
                                    hits.push((lv, ws, sentence_start));
                                    hits.len() - 1
                                })
                            })
                            .collect();
                    } else {
                        hits_of = Vec::new();
                    }
                    for ent in &src.entries {
                        let word = lex.cent_entry(ent.pos).0;
                        let (wid, lp0, pb0, delta, rd_term) = (ent.wid, ent.lp0, ent.pb0, ent.delta, ent.rd_term);
                        for (hi, h) in hyps[i - l].iter().enumerate() {
                            let (mut lp, mut pb, mut was_boosted) = (lp0, pb0, false);
                            if let Some((ln, _)) = learned {
                                let (lv, ws, sentence_start) = &hits[hits_of[hi]];
                                let rule10 = *sentence_start && is_single(&word);
                                let r10_hit = rule10 && ws.iter().any(|(w, _)| *w == word);
                                let eps = if *lv == Level::Global { ln.eps_global } else { lex.learn_eps() };
                                match ws.iter().find(|(w, _)| *w == word) {
                                    _ if r10_hit => {
                                        if ent.extra {
                                            continue;
                                        }
                                    }
                                    Some(&(_, w)) if eps > 0.0 => {
                                        let boosted = src.best + eps * (w / (w + 1.0));
                                        if boosted > lp {
                                            lp = boosted;
                                            pb = pow10(lp);
                                            was_boosted = true;
                                        }
                                    }
                                    _ if ent.extra => continue,
                                    _ => {}
                                }
                            }
                            let prob = if was_boosted {
                                lm.prob_learned(h.ctx, wid, pb)
                            } else {
                                lm.prob_tri(cfg, h.tri, h.ctx, wid, pb)
                            };
                            let term = lm.decode_word_term(lam, prob, lp);
                            let sc = h.score + (term - delta) + if was_boosted { 0.0 } else { rd_term };
                            if beam > 0 && sc < floor {
                                continue;
                            }
                            let before = if tri_on { h.words.last().map_or(start, |w| w.1.as_str()) } else { "" };
                            scratch.clear();
                            scratch.push_str(&h.surface);
                            scratch.push_str(&word);
                            let found =
                                idx.get(scratch.as_str()).and_then(|s| s.find(&cand, tri_on, start, before, &word));
                            match found {
                                Some(q) if sc.partial_cmp(&cand[q].score) != Some(std::cmp::Ordering::Greater) => {}
                                found => {
                                    let mut words = h.words.clone();
                                    words.push((ent.pos, word.clone(), lp, delta, l, src.reading_idx));
                                    let surface = scratch.clone();
                                    let slot_idx = match found {
                                        Some(q) => q,
                                        None => {
                                            let q = cand.len();
                                            match idx.get_mut(scratch.as_str()) {
                                                Some(slot) => slot.push(q),
                                                None => {
                                                    idx.insert(surface.clone(), CandSlot::One(q));
                                                }
                                            }
                                            q
                                        }
                                    };
                                    let nh = WorkHyp {
                                        score: sc,
                                        surface,
                                        words,
                                        prev: h.last,
                                        last: wid,
                                        ctx: lm.ctx_of(None),
                                        tri: None,
                                        boosted: h.boosted || was_boosted,
                                    };
                                    match found {
                                        Some(q) => cand[q] = nh,
                                        None => cand.push(nh),
                                    }
                                    if beam > 0 {
                                        if let Some(slot) = top.iter_mut().find(|(q, _)| *q == slot_idx) {
                                            slot.1 = sc;
                                            if top.len() == beam {
                                                floor = top.iter().map(|&(_, s)| s).fold(f64::INFINITY, f64::min);
                                            }
                                        } else if top.len() < beam {
                                            top.push((slot_idx, sc));
                                            if top.len() == beam {
                                                floor = top.iter().map(|&(_, s)| s).fold(f64::INFINITY, f64::min);
                                            }
                                        } else if let Some((min_pos, &(_, min_sc))) =
                                            top.iter().enumerate().min_by(|a, b| a.1.1.total_cmp(&b.1.1))
                                            && sc > min_sc
                                        {
                                            top[min_pos] = (slot_idx, sc);
                                            floor = top.iter().map(|&(_, s)| s).fold(f64::INFINITY, f64::min);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cand.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            cand.truncate(beam);
            for h in &mut cand {
                h.ctx = lm.ctx_of(h.last);
                h.tri = lm.tri_of(cfg, h.prev, h.last, &mut memo);
            }
            let cached_col: Vec<CachedPatternHyp> = cand
                .iter()
                .map(|h| CachedPatternHyp {
                    score: h.score,
                    surface: h.surface.clone(),
                    words: h.words.iter().map(|(pos, _, lp, delta, len, r)| (*pos, *lp, *delta, *len, *r)).collect(),
                    prev: h.prev,
                    last: h.last,
                    boosted: h.boosted,
                })
                .collect();
            cache.dp.insert(unit_keys[..i].to_vec(), cached_col);
            hyps[i] = cand;
        }
        std::mem::take(&mut hyps[n])
    };

    let syl_names = base.syl_names();
    let mut out: Vec<(f64, Vec<DecodedWord<'a>>, String, bool, Vec<usize>)> = last
        .into_iter()
        .map(|h| {
            let tri = if start != "<s>" && h.words.len() == 1 { None } else { h.tri };
            let term = lm.decode_eos_term(lam, lm.prob_tri(cfg, tri, h.ctx, Some(1), lm.p_eos), false);
            let mut ws: Vec<DecodedWord<'a>> = Vec::with_capacity(h.words.len());
            let mut rs: Vec<usize> = Vec::with_capacity(h.words.len());
            for (_, w, lp, delta, len, r) in h.words {
                ws.push((w, lp, delta, len, false, None, false));
                rs.push(r);
            }
            (h.score + term, ws, h.surface, h.boosted, rs)
        })
        .collect();
    if out.is_empty() {
        return Err(Error::NoPath { len: n });
    }
    out.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen: HashSet<String> = HashSet::new();
    Ok(out
        .into_iter()
        .filter_map(|(sc, ws, s, boosted, rs)| {
            seen.insert(s).then(|| {
                let readings = rs
                    .into_iter()
                    .map(|r| base.key_of(r).iter().map(|id| syl_names[id as usize].clone()).collect())
                    .collect();
                ((sc, ws), boosted, readings)
            })
        })
        .collect())
}
