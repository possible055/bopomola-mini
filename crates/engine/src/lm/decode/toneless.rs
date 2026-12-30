use super::history::{RECUR_BETA, RecurGrams};
use super::toneless_span::{DecodedTonelessWord, ScoredToneless, flypy_sstart_layer, toneless_span_items};
use super::{DecodedWord, End, Learn, Sinit, SinitLayer, TonelessMixedEdges};
use crate::Error;
use crate::learn::{Level, NEWWORD_MAX, NEXT_PREFIX, context_key, is_single, record_key};
use crate::lm::{CappedLexicon, Ctx, Lm, Profile, Scoring, pow10};
use crate::trigram::{TriCtx, TriMemo};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Where a cached word can be read again, by its position there.
#[derive(Clone, Copy)]
enum WordAt {
    Lexicon(usize),
    User(usize),
}

struct TonelessHyp<'a> {
    score: f64,
    surface: String,
    /// `None`: a learned new word or a mixed word, which is not cached.
    words: Vec<(DecodedWord<'a>, Option<WordAt>, Arc<[String]>)>,
    prev: Option<u32>,
    last: Option<u32>,
    ctx: Ctx,
    tri: Option<TriCtx>,
}

/// Composition-scoped prefix DP cache for toneless Double Pinyin (`decode_segment_toneless`).
/// Holds user input/candidate strings: never derives `Debug` (R2).
#[derive(PartialEq, Eq)]
struct TonelessCacheTag {
    capped_ptr: usize,
    lex_ptr: usize,
    lm_ptr: usize,
    scheme_gen: u64,
    lam_bits: u64,
    profile: Option<Profile>,
    start: String,
    beam: usize,
    demote: bool,
    boost: Option<(usize, usize, u64)>,
    reading_active: bool,
    fuzzy: u32,
    delta_sound_bits: u64,
    recur: Option<(usize, u64)>,
    colloq: bool,
    learn_present: bool,
    before_tail: String,
    learn_today: i64,
    learn_eps_bits: u64,
    learn_gen: u64,
    /// 0 without words of the user.
    user_gen: u64,
    sinit: Sinit,
}

/// `(at, lp, delta, syllables, sound, sinit_mark, reading)`
type CachedTonelessWord = (WordAt, f64, f64, usize, bool, Option<(f64, f64)>, Arc<[String]>);

struct CachedTonelessHyp {
    score: f64,
    surface: String,
    words: Vec<CachedTonelessWord>,
    prev: Option<u32>,
    last: Option<u32>,
    ctx: Ctx,
    tri: Option<TriCtx>,
}

#[derive(Default)]
pub(crate) struct TonelessDecodeCache {
    tag: Option<TonelessCacheTag>,
    after: Option<String>,
    /// Full `FlySeg` sequence from the last cached decode (`len == old_n >= cols.len()`).
    segs: Vec<crate::flypy::FlySeg>,
    /// Cached DP columns `1..=cols.len()` (index `c` holds column `c + 1`).
    cols: Vec<Vec<CachedTonelessHyp>>,
    /// Per-column lookahead depth (`0` or `3`) into `segs[col..]` / `after` when sentence-start learning ran.
    lookahead: Vec<u8>,
}

impl TonelessDecodeCache {
    pub(crate) fn clear(&mut self) {
        self.tag = None;
        self.after = None;
        self.segs.clear();
        self.cols.clear();
        self.lookahead.clear();
    }
}

/// Sentence / segment LM beam decoder for toneless Double Pinyin (`segs` must be complete `Full` segments).
/// Mirrors `decode_segment_fuzzy`: `Demote`, `WordBoost`, `ReadingDecode`, `RecurGrams`, `Sinit`, `FUZZY_SOUND` (bits 0..=3),
/// `colloq`, and `Learner` (across any toned reading of a toneless span).
#[allow(clippy::too_many_arguments)]
pub fn decode_segment_toneless<'a>(
    lex: &'a CappedLexicon,
    segs: &[crate::flypy::FlySeg],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
    fuzzy: u32,
    delta_sound: f64,
    recur: Option<&RecurGrams>,
    colloq: bool,
    mixed: Option<TonelessMixedEdges<'_, 'a>>,
) -> Result<Vec<ScoredToneless<'a>>, Error> {
    decode_segment_toneless_impl(
        lex,
        segs,
        lm,
        scoring,
        start,
        end,
        beam,
        learn,
        demote,
        fuzzy,
        delta_sound,
        recur,
        colloq,
        mixed,
        None,
    )
}

/// Lossless composition-cached equivalent of `decode_segment_toneless`: reuses DP prefix columns across
/// incremental keystrokes (including odd-key no-op refreshes and `NoPath` prefix retries) and returns
/// bit-for-bit identical scores, paths, and readings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_segment_toneless_cached<'a>(
    lex: &'a CappedLexicon,
    segs: &[crate::flypy::FlySeg],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
    fuzzy: u32,
    delta_sound: f64,
    recur: Option<&RecurGrams>,
    recur_gen: u64,
    scheme_gen: u64,
    colloq: bool,
    mixed: Option<TonelessMixedEdges<'_, 'a>>,
    cache: &mut TonelessDecodeCache,
) -> Result<Vec<ScoredToneless<'a>>, Error> {
    decode_segment_toneless_impl(
        lex,
        segs,
        lm,
        scoring,
        start,
        end,
        beam,
        learn,
        demote,
        fuzzy,
        delta_sound,
        recur,
        colloq,
        mixed,
        Some((cache, recur_gen, scheme_gen)),
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_segment_toneless_impl<'a>(
    lex: &'a CappedLexicon,
    segs: &[crate::flypy::FlySeg],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
    fuzzy: u32,
    delta_sound: f64,
    recur: Option<&RecurGrams>,
    colloq: bool,
    mixed: Option<TonelessMixedEdges<'_, 'a>>,
    mut toneless_cache: Option<(&mut TonelessDecodeCache, u64, u64)>,
) -> Result<Vec<ScoredToneless<'a>>, Error> {
    let recur = recur.filter(|r| !r.is_empty());
    let boost = lex.boost_now();
    let base = &*lex.base;
    let tl = base.toneless();
    let fresh_on = learn.filter(|ln| ln.learner.has_new_words());
    let mut fresh_entries: Vec<(&[String], &str, f64)> =
        fresh_on.map(|ln| ln.learner.new_word_entries(ln.today, true)).unwrap_or_default();
    let base_max = tl.max_len(colloq);
    let max_l = if fresh_on.is_some() { base_max.max(NEWWORD_MAX) } else { base_max };
    let user = learn.and_then(Learn::user);
    let max_l = user.map_or(max_l, |u| max_l.max(u.words.max_len()));
    if let Some(u) = user {
        fresh_entries.retain(|&(reading, word, _)| !u.words.has(reading, word));
    }
    let cfg: Scoring = scoring.into();
    let lam = cfg.lam;
    let tri_on = lm.tri_table(cfg).is_some();
    let mut memo = TriMemo::default();
    let n = segs.len();
    let reading_active = lex.reading.is_some() && lex.reading_active.load(std::sync::atomic::Ordering::Relaxed);
    let reading = lex.reading.as_ref().filter(|_| reading_active);
    let start_id = lex.model_id(lm, start);
    let start_prev = if start == "<s>" { start_id } else { None };
    let before_tail: String = {
        let t: Vec<char> = learn.map_or("", |l| l.before).chars().rev().take(crate::learn::MAX_CONTEXT).collect();
        t.into_iter().rev().collect()
    };

    let mut hyps: Vec<Vec<TonelessHyp<'a>>> = (0..=n).map(|_| Vec::new()).collect();
    hyps[0].push(TonelessHyp {
        score: 0.0,
        surface: String::new(),
        words: Vec::new(),
        prev: start_prev,
        last: start_id,
        ctx: lm.ctx_of(start_id),
        tri: lm.tri_of(cfg, start_prev, start_id, &mut memo),
    });

    let use_tcache = mixed.is_none() && toneless_cache.is_some();
    let mut reuse_k = 0usize;
    let mut tcache_open = use_tcache;
    if use_tcache && let Some((cache, recur_gen, scheme_gen)) = toneless_cache.as_mut() {
        let recur_gen = *recur_gen;
        let scheme_gen = *scheme_gen;
        let tag = TonelessCacheTag {
            capped_ptr: lex as *const CappedLexicon as usize,
            lex_ptr: Arc::as_ptr(&lex.base) as usize,
            lm_ptr: lm as *const Lm as usize,
            scheme_gen,
            lam_bits: lam.to_bits(),
            profile: cfg.profile,
            start: start.to_string(),
            beam,
            demote,
            boost: boost.map(|(p, v)| (p.as_ptr() as usize, p.len(), v.to_bits())),
            reading_active,
            fuzzy,
            delta_sound_bits: delta_sound.to_bits(),
            recur: recur.map(|r| (r.len(), recur_gen)),
            colloq,
            learn_present: learn.is_some(),
            before_tail: before_tail.clone(),
            learn_today: learn.map_or(0, |l| l.today),
            learn_eps_bits: learn.map_or(0, |l| l.eps_global.to_bits()),
            learn_gen: learn.map_or(0, |l| l.learner.generation()),
            user_gen: user.map_or(0, |u| u.words.generation()),
            sinit: learn.map_or(Sinit::Off, |l| l.sinit),
        };
        let cur_after = learn.and_then(|l| l.after);
        if cache.tag.as_ref() == Some(&tag) {
            let old_n = cache.segs.len();
            let mut k = 0usize;
            let lim = old_n.min(n);
            while k < lim && cache.segs[k] == segs[k] {
                k += 1;
            }
            let after_same = cache.after.as_deref() == cur_after;
            let max_col = k.min(cache.cols.len()).min(cache.lookahead.len());
            let mut safe_k = 0usize;
            while safe_k < max_col {
                let col = safe_k + 1;
                let d = cache.lookahead[safe_k] as usize;
                let ok = (0..d).all(|off| {
                    let p = col + off;
                    p < k || (p >= old_n && p >= n && after_same)
                });
                if ok {
                    safe_k = col;
                } else {
                    break;
                }
            }
            reuse_k = safe_k;
            if reuse_k > 0 {
                let start_col = if reuse_k == n { n } else { (reuse_k + 1).saturating_sub(max_l) }.max(1);
                if start_col <= reuse_k {
                    let mine = user.map_or(&[][..], |u| u.words.entries());
                    for (dst_slot, src_col) in
                        hyps[start_col..=reuse_k].iter_mut().zip(&cache.cols[start_col - 1..reuse_k])
                    {
                        let mut dst = Vec::with_capacity(src_col.len());
                        for ch in src_col {
                            let mut words = Vec::with_capacity(ch.words.len());
                            for (at, lp, delta, l, sound, sinit_mark, r_arc) in &ch.words {
                                let w = match *at {
                                    WordAt::Lexicon(pos) => lex.word_of(&lex.cent(pos)),
                                    WordAt::User(i) => crate::WordBuf::Borrowed(&mine[i].word),
                                };
                                words.push((
                                    (w, *lp, *delta, *l, *sound, *sinit_mark, false),
                                    Some(*at),
                                    Arc::clone(r_arc),
                                ));
                            }
                            dst.push(TonelessHyp {
                                score: ch.score,
                                surface: ch.surface.clone(),
                                words,
                                prev: ch.prev,
                                last: ch.last,
                                ctx: ch.ctx,
                                tri: ch.tri,
                            });
                        }
                        *dst_slot = dst;
                    }
                }
            }
            cache.cols.truncate(reuse_k);
            cache.lookahead.truncate(reuse_k);
            cache.after = cur_after.map(str::to_string);
        } else {
            cache.clear();
            cache.tag = Some(tag);
            cache.after = cur_after.map(str::to_string);
        }
    }

    struct Extension<'h, 'w> {
        score: f64,
        parent: &'h TonelessHyp<'w>,
        word: (DecodedWord<'w>, Option<WordAt>, Arc<[String]>),
        last: Option<u32>,
    }

    enum TCandSlot {
        One(usize),
        Many(Vec<usize>),
    }
    impl TCandSlot {
        #[inline]
        fn find(
            &self,
            cand: &[Extension<'_, '_>],
            tri_on: bool,
            start: &str,
            before: &str,
            word: &str,
        ) -> Option<usize> {
            let matches = |q: usize| {
                let ext = &cand[q];
                let w_before = if tri_on { ext.parent.words.last().map_or(start, |w| (w.0).0.as_str()) } else { "" };
                w_before == before && (ext.word.0).0.as_str() == word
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

    let mut scratch = String::new();
    for i in (reuse_k + 1)..=n {
        let mut col_lookahead: u8 = 0;
        let mut cand: Vec<Extension<'_, 'a>> = Vec::new();
        let mut idx: HashMap<String, TCandSlot> = HashMap::new();
        for l in 1..=max_l.min(i) {
            if hyps[i - l].is_empty() {
                continue;
            }
            let span_segs = &segs[i - l..i];
            let items = toneless_span_items(
                lex,
                tl.span_body_combos(span_segs),
                span_segs,
                l,
                learn.map(|ln| ln.learner),
                &fresh_entries,
                &user.map_or_else(Vec::new, |u| u.tried(span_segs)),
                fuzzy,
                delta_sound,
                colloq,
                Some(lex.per_key(l) * 2),
            );
            if items.is_empty() {
                continue;
            }
            for item in items {
                let p = item.pos;
                let dl = if demote && p.is_some() { lex.deltas_in(&item.range) } else { &[] };
                let (wid, pb0) = (lex.model_id_at(lm, p, &item.word), pow10(item.lp0));
                let mut base_term = lm.beam_term(cfg, wid, item.lp0, pb0);
                let (in_word, first) = recur.map_or((0, None), |r| (r.hits(&item.word), item.word.chars().next()));
                let delta = item.demoted(dl) + item.pen;
                let delta = match (boost, p) {
                    (Some((pos, v)), Some(q)) if pos.binary_search(&q).is_ok() => delta - v,
                    _ => delta,
                };
                let rd_term = match (reading, p, l) {
                    (Some(rd), Some(p), 1) => lex.term_at(rd, p, &item.r_span[0], &item.word),
                    _ => 0.0,
                };
                let at = p.map(WordAt::Lexicon).or(item.user.map(WordAt::User));
                let has_read_learn = learn.filter(|ln| at.is_some() && ln.learner.has_reading(&item.r_span));
                let segs_after = &segs[i..];
                let mut r_arc: Option<Arc<[String]>> = None;

                for h in &hyps[i - l] {
                    let (mut lp, mut pb, mut was_boosted, mut sinit_mark) = (item.lp0, pb0, item.raised, None);
                    if let Some(ln) = has_read_learn {
                        let ctx_key = context_key(&format!("{before_tail}{}", h.surface));
                        if ctx_key == crate::learn::SENTINEL {
                            col_lookahead = 3;
                            let sstart_ctxs = ln.learner.sentence_start_contexts(&item.r_span);
                            let mut coarse_hits: Vec<(&str, f64)> = Vec::new();
                            let mut fine_hits: Vec<(&str, f64)> = Vec::new();
                            let mut best_lv = Level::Global;
                            if i == n {
                                let k = record_key(ctx_key, ln.after);
                                let (lv, ws) = ln.learner.lookup(&k, &item.r_span, ln.today);
                                best_lv = lv;
                                coarse_hits = ws;
                            } else {
                                for k in sstart_ctxs {
                                    let rest = &k[NEXT_PREFIX.len()..];
                                    match flypy_sstart_layer(rest, segs_after, ln.after) {
                                        Some(SinitLayer::Coarse) => {
                                            let (lv, ws) = ln.learner.lookup(k, &item.r_span, ln.today);
                                            if lv == Level::Exact {
                                                best_lv = Level::Exact;
                                                coarse_hits.extend(ws);
                                            }
                                        }
                                        Some(SinitLayer::Mid | SinitLayer::Fine) if l == 1 && is_single(&item.word) => {
                                            let (lv, ws) = ln.learner.lookup(k, &item.r_span, ln.today);
                                            if lv == Level::Exact {
                                                fine_hits.extend(ws);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if coarse_hits.is_empty() {
                                    let (lv, ws) = ln.learner.lookup(crate::learn::GLOBAL, &item.r_span, ln.today);
                                    best_lv = lv;
                                    coarse_hits = ws;
                                }
                            }
                            let rule10 = is_single(&item.word);
                            let r10_hit = rule10
                                && (coarse_hits.iter().any(|(w, _)| *w == item.word)
                                    || fine_hits.iter().any(|(w, _)| *w == item.word));
                            let eps = if best_lv == Level::Global { ln.eps_global } else { lex.learn_eps() };
                            match coarse_hits.iter().filter(|(w, _)| *w == item.word).max_by(|a, b| a.1.total_cmp(&b.1))
                            {
                                _ if r10_hit && ln.sinit == Sinit::Off => {
                                    if item.extra {
                                        continue;
                                    }
                                }
                                _ if r10_hit && ln.sinit == Sinit::Lift => {
                                    if item.best > lp {
                                        lp = item.best;
                                        pb = pow10(lp);
                                    }
                                    sinit_mark = Some((item.lp0, 0.0));
                                }
                                Some(&(_, w)) if eps > 0.0 => {
                                    let boosted = item.best + eps * (w / (w + 1.0));
                                    if boosted > lp {
                                        lp = boosted;
                                        pb = pow10(lp);
                                        was_boosted = true;
                                    }
                                }
                                _ if item.extra => continue,
                                _ => {}
                            }
                        } else {
                            let (lv, ws) = ln.learner.lookup(&ctx_key, &item.r_span, ln.today);
                            let eps = if lv == Level::Global { ln.eps_global } else { lex.learn_eps() };
                            match ws.iter().find(|(w, _)| *w == item.word) {
                                Some(&(_, w)) if eps > 0.0 => {
                                    let boosted = item.best + eps * (w / (w + 1.0));
                                    if boosted > lp {
                                        lp = boosted;
                                        pb = pow10(lp);
                                        was_boosted = true;
                                    }
                                }
                                _ if item.extra => continue,
                                _ => {}
                            }
                        }
                    } else if item.extra {
                        continue;
                    }

                    let term = if was_boosted {
                        lm.decode_word_term(lam, lm.prob_learned(h.ctx, wid, pb), lp)
                    } else if lp == item.lp0 {
                        base_term(h.prev, h.tri, h.ctx)
                    } else {
                        lm.decode_word_term(lam, lm.prob_tri(cfg, h.tri, h.ctx, wid, pb), lp)
                    };
                    if let Some(m) = sinit_mark.as_mut()
                        && lp > item.lp0
                    {
                        m.1 = term - base_term(h.prev, h.tri, h.ctx);
                    }
                    let delta = match (recur, first, h.surface.chars().next_back()) {
                        (Some(r), Some(f), Some(last_ch)) => {
                            delta - RECUR_BETA * (in_word + usize::from(r.pairs.contains(&(last_ch, f)))) as f64
                        }
                        (Some(_), ..) => delta - RECUR_BETA * in_word as f64,
                        _ => delta,
                    };
                    let sc = h.score + (term - delta) + if was_boosted { 0.0 } else { rd_term };
                    let before = if tri_on { h.words.last().map_or(start, |w| (w.0).0.as_str()) } else { "" };
                    scratch.clear();
                    scratch.push_str(&h.surface);
                    scratch.push_str(&item.word);
                    let found =
                        idx.get(scratch.as_str()).and_then(|s| s.find(&cand, tri_on, start, before, &item.word));
                    match found {
                        Some(q) if sc.partial_cmp(&cand[q].score) != Some(std::cmp::Ordering::Greater) => {}
                        found => {
                            let arc = r_arc.get_or_insert_with(|| Arc::<[String]>::from(item.r_span.as_slice()));
                            if found.is_none() {
                                let q = cand.len();
                                match idx.get_mut(scratch.as_str()) {
                                    Some(slot) => slot.push(q),
                                    None => {
                                        idx.insert(scratch.clone(), TCandSlot::One(q));
                                    }
                                }
                            }
                            let nh = Extension {
                                score: sc,
                                parent: h,
                                word: (
                                    (item.word.clone(), lp, delta, l, item.sound, sinit_mark, false),
                                    at,
                                    Arc::clone(arc),
                                ),
                                last: wid,
                            };
                            match found {
                                Some(q) => cand[q] = nh,
                                None => cand.push(nh),
                            }
                        }
                    }
                }
            }
        }
        for &(_, han, r_span) in mixed.iter().flat_map(|m| m.0).filter(|e| e.0 == i) {
            let Some(s) = cand
                .iter()
                .filter(|h| !h.parent.words.first().unwrap_or(&h.word).0.6)
                .map(|h| h.score)
                .max_by(f64::total_cmp)
            else {
                continue;
            };
            let sc = s + mixed.map_or(0.0, |m| m.1);
            let nh = Extension {
                score: sc,
                parent: &hyps[0][0],
                word: (
                    (crate::WordBuf::Borrowed(han), sc, 0.0, i, false, None, true),
                    None,
                    Arc::<[String]>::from(r_span),
                ),
                last: lex.model_id(lm, han),
            };
            let before = if tri_on { start } else { "" };
            match idx.get(han).and_then(|s| s.find(&cand, tri_on, start, before, han)) {
                Some(q) if sc.partial_cmp(&cand[q].score) != Some(std::cmp::Ordering::Greater) => {}
                Some(q) => cand[q] = nh,
                None => {
                    let q = cand.len();
                    match idx.get_mut(han) {
                        Some(slot) => slot.push(q),
                        None => {
                            idx.insert(han.to_string(), TCandSlot::One(q));
                        }
                    }
                    cand.push(nh);
                }
            }
        }
        let cand: Vec<_> = super::beam_indices(&cand, beam, |e| e.score)
            .into_iter()
            .map(|i| {
                let ext = &cand[i];
                let mut words = Vec::with_capacity(ext.parent.words.len() + 1);
                words.extend_from_slice(&ext.parent.words);
                let surface = [ext.parent.surface.as_str(), ext.word.0.0.as_str()].concat();
                words.push(ext.word.clone());
                let prev = ext.parent.last;
                TonelessHyp {
                    score: ext.score,
                    surface,
                    words,
                    prev,
                    last: ext.last,
                    ctx: lm.ctx_of(ext.last),
                    tri: lm.tri_of(cfg, prev, ext.last, &mut memo),
                }
            })
            .collect();
        if tcache_open && let Some((cache, _, _)) = toneless_cache.as_mut() {
            let all_kept = cand.iter().all(|h| h.words.iter().all(|(_, at, _)| at.is_some()));
            if all_kept {
                let cached_col: Vec<CachedTonelessHyp> = cand
                    .iter()
                    .map(|h| CachedTonelessHyp {
                        score: h.score,
                        surface: h.surface.clone(),
                        words: h
                            .words
                            .iter()
                            .map(|((_, lp, delta, l, sound, sinit_mark, _), at, r_arc)| {
                                (at.unwrap(), *lp, *delta, *l, *sound, *sinit_mark, Arc::clone(r_arc))
                            })
                            .collect(),
                        prev: h.prev,
                        last: h.last,
                        ctx: h.ctx,
                        tri: h.tri,
                    })
                    .collect();
                cache.cols.push(cached_col);
                cache.lookahead.push(col_lookahead);
            } else {
                tcache_open = false;
            }
        }
        hyps[i] = cand;
    }
    if use_tcache && let Some((cache, _, _)) = toneless_cache.as_mut() {
        cache.segs.clear();
        cache.segs.extend_from_slice(segs);
    }

    let last = std::mem::take(&mut hyps[n]);
    let closing = match end {
        End::Eos => None,
        End::Next { word, lp, delta } => Some((lex.model_id(lm, word), pow10(lp), lp, delta)),
    };
    let mut out: Vec<(f64, Vec<DecodedTonelessWord<'a>>, String)> = last
        .into_iter()
        .map(|h| {
            let tri = if start != "<s>" && h.words.len() == 1 { None } else { h.tri };
            let term = match closing {
                None => lm.decode_eos_term(
                    lam,
                    lm.prob_tri(cfg, tri, h.ctx, Some(1), lm.p_eos),
                    mixed.is_some_and(|m| !m.0.is_empty()),
                ),
                Some((wid, pb, lp, delta)) => {
                    lm.decode_word_term(lam, lm.prob_tri(cfg, tri, h.ctx, wid, pb), lp) - delta
                }
            };
            let words = h.words.into_iter().map(|(dw, _, r_arc)| (dw, r_arc.to_vec())).collect();
            (h.score + term, words, h.surface)
        })
        .collect();
    if out.is_empty() {
        return Err(Error::NoPath { len: n });
    }
    out.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen: HashSet<String> = HashSet::new();
    Ok(out.into_iter().filter_map(|(sc, ws, s)| seen.insert(s).then_some((sc, ws))).collect())
}
