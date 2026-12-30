use super::history::{RECUR_BETA, RecurGrams};
use super::zhuyin::{CachedWordRef, CachedZhuyinHyp, ZhuyinCacheTag, ZhuyinDecodeCache};
use super::{DecodedWord, End, Hyp, Learn, MixedEdges, Scored, Sinit, decode_segment_fuzzy};
use crate::Error;
use crate::learn::{
    Learner, Level, NEWWORD_MAX, NEWWORD_MIN, NEXT_PREFIX, context_key, fine_key, is_single, mid_key, newword_score,
    record_key,
};
use crate::lm::{CappedLexicon, Lm, Profile, Scoring, pow10};
use crate::trigram::TriMemo;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_segment_impl<'a>(
    lex: &'a CappedLexicon,
    syls: &[String],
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
    tone3: Option<(&[crate::tone3::Pos], f64)>,
    mixed: Option<MixedEdges<'_, 'a>>,
    pattern: Option<(&crate::pattern::PatternIndex, &[crate::pattern::Unit])>,
    mut zhuyin_cache: Option<(&mut ZhuyinDecodeCache, u64)>,
) -> Result<Vec<(Scored<'a>, bool, Vec<usize>)>, Error> {
    let recur = recur.filter(|r| !r.is_empty());
    let boost = lex.boost_now();
    let base = &*lex.base;
    // New words are 2..=NEWWORD_MAX syllables and their reading may be no lexicon reading at all.
    let fresh_on = learn.filter(|ln| ln.learner.has_new_words());
    let max_l = if fresh_on.is_some() { base.max_len.max(NEWWORD_MAX) } else { base.max_len };
    let user = learn.and_then(Learn::user).filter(|_| pattern.is_none());
    let max_l = user.map_or(max_l, |u| max_l.max(u.words.max_len()));
    let cfg: Scoring = scoring.into();
    let lam = cfg.lam;
    let tri_on = lm.tri_table(cfg).is_some();
    let mut memo = TriMemo::default();
    let n = pattern.map_or(syls.len(), |(_, u)| u.len());
    let ids = if pattern.is_some() { Vec::new() } else { base.ids(syls) };
    let reading_active = lex.reading_active.load(std::sync::atomic::Ordering::Relaxed);
    let reading = lex.reading.as_ref().filter(|_| reading_active);
    let start_id = lex.model_id(lm, start);
    let start_prev = if start == "<s>" { start_id } else { None };
    let before_tail: String = {
        let t: Vec<char> = learn.map_or("", |l| l.before).chars().rev().take(crate::learn::MAX_CONTEXT).collect();
        t.into_iter().rev().collect()
    };
    let mut hyps: Vec<Vec<Hyp<'a>>> = (0..=n).map(|_| Vec::new()).collect();
    hyps[0].push(Hyp {
        score: 0.0,
        surface: String::new(),
        words: Vec::new(),
        word_pos: Vec::new(),
        word_readings: Vec::new(),
        prev: start_prev,
        last: start_id,
        ctx: lm.ctx_of(start_id),
        tri: lm.tri_of(cfg, start_prev, start_id, &mut memo),
        boosted: false,
    });

    // Lossless Zhuyin prefix DP cache: active only when pattern & mixed are absent.
    let use_zcache = pattern.is_none() && mixed.is_none() && zhuyin_cache.is_some();
    let mut reuse_k = 0usize;
    let mut zcache_open = use_zcache;
    if use_zcache && let Some((cache, recur_gen)) = zhuyin_cache.as_mut() {
        let recur_gen = *recur_gen;
        let tag = ZhuyinCacheTag {
            capped_ptr: lex as *const CappedLexicon as usize,
            lex_ptr: Arc::as_ptr(&lex.base) as usize,
            lm_ptr: lm as *const Lm as usize,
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
            tone3_delta_bits: tone3.map(|(_, d)| d.to_bits()),
            neutral_delta_bits: crate::tone3::neutral_delta().to_bits(),
            learn_present: learn.is_some(),
            learn_ptr: learn.map_or(0, |l| l.learner as *const Learner as usize),
            before_tail: before_tail.clone(),
            learn_today: learn.map_or(0, |l| l.today),
            learn_eps_bits: learn.map_or(0, |l| l.eps_global.to_bits()),
            learn_gen: learn.map_or(0, |l| l.learner.generation()),
            user_gen: user.map_or(0, |u| u.words.generation()),
            sinit: learn.map_or(Sinit::Off, |l| l.sinit),
        };
        let cur_after = learn.and_then(|l| l.after);
        if cache.tag.as_ref() == Some(&tag) {
            let t3_slice = tone3.map(|(t, _)| t);
            let old_n = cache.syls.len();
            let mut k = 0usize;
            let lim = old_n.min(n);
            while k < lim {
                let t3_k = t3_slice.and_then(|t| t.get(k).copied());
                if cache.syls[k].0 == syls[k] && cache.syls[k].1 == t3_k {
                    k += 1;
                } else {
                    break;
                }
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
            // Only columns within `max_l` of the first recomputed column (or final column `n`) can ever be read.
            if reuse_k > 0 {
                let start_col = if reuse_k == n { n } else { (reuse_k + 1).saturating_sub(max_l) }.max(1);
                if start_col <= reuse_k {
                    let mut all_resolved = true;
                    let mut fresh_cache: HashMap<(usize, usize), Vec<(&'a str, f64)>> = HashMap::new();
                    'restore: for (col_idx, src_col) in (start_col..=reuse_k).zip(&cache.cols[start_col - 1..reuse_k]) {
                        let mut dst = Vec::with_capacity(src_col.len());
                        for ch in src_col {
                            let mut words = Vec::with_capacity(ch.words.len());
                            let mut word_pos = Vec::with_capacity(ch.words.len());
                            for (wref, lp, delta, l, sound, sinit_mark) in &ch.words {
                                match wref {
                                    CachedWordRef::Lex(pos) => {
                                        let w = lex.word_of(&lex.cent(*pos));
                                        words.push((w, *lp, *delta, *l, *sound, *sinit_mark, false));
                                        word_pos.push(Some(*pos));
                                    }
                                    CachedWordRef::Fresh { start, word } => {
                                        let Some(ln) = learn else {
                                            all_resolved = false;
                                            break 'restore;
                                        };
                                        let Some(span) = syls.get(*start..*start + *l) else {
                                            all_resolved = false;
                                            break 'restore;
                                        };
                                        let list = fresh_cache
                                            .entry((*start, *l))
                                            .or_insert_with(|| ln.learner.new_words(span, ln.today));
                                        let new = list.iter().map(|&(w, _)| w).find(|w| w == word);
                                        let added = || user?.words.words(span).find(|w| w == word);
                                        let Some(w) = new.or_else(added) else {
                                            all_resolved = false;
                                            break 'restore;
                                        };
                                        words.push((
                                            crate::WordBuf::Borrowed(w),
                                            *lp,
                                            *delta,
                                            *l,
                                            *sound,
                                            *sinit_mark,
                                            false,
                                        ));
                                        word_pos.push(None);
                                    }
                                }
                            }
                            dst.push(Hyp {
                                score: ch.score,
                                surface: ch.surface.clone(),
                                words,
                                word_pos,
                                word_readings: Vec::new(),
                                prev: ch.prev,
                                last: ch.last,
                                ctx: ch.ctx,
                                tri: ch.tri,
                                boosted: ch.boosted,
                            });
                        }
                        hyps[col_idx] = dst;
                    }
                    if !all_resolved {
                        for slot in &mut hyps[1..=reuse_k] {
                            slot.clear();
                        }
                        reuse_k = 0;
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
        parent: &'h Hyp<'w>,
        word: DecodedWord<'w>,
        pos: Option<usize>,
        reading: Option<usize>,
        last: Option<u32>,
        boosted: bool,
    }

    enum CandSlot {
        One(usize),
        Many(Vec<usize>),
    }
    impl CandSlot {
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
                let w_before = if tri_on { ext.parent.words.last().map_or(start, |w| w.0.as_str()) } else { "" };
                w_before == before && ext.word.0.as_str() == word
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
        // One path per (surface, before, last word): keyed by `surface` so lookups probe with `&str` (zero String alloc).
        let mut idx: HashMap<String, CandSlot> = HashMap::new();
        // Exact beam-th best score among distinct slots currently in `cand`: any score strictly `< floor` cannot enter top `beam`.
        // Disabled on columns with `mixed` edges so an ordinary hypothesis later replaced by a mixed edge preserves its first-seen slot order.
        let has_mixed_i = mixed.is_some_and(|m| m.0.iter().any(|e| e.0 == i));
        let mut top: Vec<(usize, f64)> = Vec::with_capacity(beam.min(64) + 1);
        let mut floor = f64::NEG_INFINITY;
        for l in 1..=max_l.min(i) {
            if pattern.is_some() && l > crate::pattern::MAX_PATTERN_LEN {
                continue;
            }
            if hyps[i - l].is_empty() {
                continue;
            }
            let t3 = tone3.and_then(|(t, d)| Some((t.get(i - l..i)?, d)));
            // The words of the user under the typed reading: those the lexicon has are lifted there (with whether that raises them), the others
            // are tried after its entries.
            let (mut lifted, mut added, mut user_best) = (Vec::new(), Vec::new(), None::<f64>);
            for (w, lp) in user.map_or_else(Vec::new, |u| u.of_reading(&syls[i - l..i])) {
                match lex.best_lp_with(&syls[i - l..i], w, tone3.is_some()) {
                    Some(own) => lifted.push((w, lp, lp > own)),
                    None => added.push((w, lp)),
                }
                user_best = Some(user_best.map_or(lp, |b| b.max(lp)));
            }
            let sources = match pattern {
                Some((index, units)) => lex.pattern_sources(index, &units[i - l..i], learn, demote),
                None => lex.sources(&ids[i - l..i], &syls[i - l..i], fuzzy, delta_sound, t3),
            };
            for src in sources {
                debug_assert!(
                    pattern.is_none() || src.names.is_some(),
                    "pattern sources must carry their lexicon reading"
                );
                let found = src.range.clone();
                // A tolerant source is learned under its lexicon reading (docs/spec/decoder.md §6.2): a pick of its word was recorded there.
                let span = src.names.as_deref().unwrap_or_else(|| &syls[i - l..i]);
                // New words of this span the lexicon lacks under it (docs/spec/learning.md §8.4), tried after the lexicon's entries.
                let fresh: Vec<(&'a str, f64)> = match fresh_on {
                    Some(ln) if src.names.is_none() && !src.colloq && (NEWWORD_MIN..=NEWWORD_MAX).contains(&l) => ln
                        .learner
                        .new_words(span, ln.today)
                        .into_iter()
                        .filter(|(w, _)| found.is_none() || !base.has(span, w))
                        .filter(|(w, _)| !added.iter().any(|a| a.0 == *w))
                        .map(|(w, wt)| (w, newword_score(wt)))
                        .collect(),
                    _ => Vec::new(),
                };
                let typed = src.names.is_none();
                let added: &[(&'a str, f64)] = if typed && !src.colloq { &added } else { &[] };
                let lifted: &[(&'a str, f64, bool)] = if typed { &lifted } else { &[] };
                if found.is_none() && fresh.is_empty() && added.is_empty() {
                    continue;
                }
                let learned = learn.filter(|ln| (found.is_some() || !added.is_empty()) && ln.learner.has_reading(span));
                let range = found.clone().unwrap_or(0..0);
                let reading_best = if range.is_empty() { 0.0 } else { lex.cent(range.start).score };
                let best = src.span_best.map_or(reading_best, |sb| sb.max(reading_best));
                // A pick in some context goes above every word of the reading, so also above those of the user.
                let best = match user_best.filter(|_| typed) {
                    Some(u) if range.is_empty() => u,
                    Some(u) => best.max(u),
                    None => best,
                };
                let dl = if demote { lex.deltas_in(&range) } else { &[] };
                // Entries to try: the top entries, plus learned words ranked below it (`extra`: only
                // usable on a path whose context has a learned record for them). A tolerant source has its chosen words and no
                // extras (ponytail: a learned word ranked below its cutoff is not reached through a tolerant reading);
                // pattern sources carry their learned extras in `src.extra_picked`.
                let per_key = lex.per_key(l);
                let mut entries: Vec<(usize, bool)> = match src.names {
                    None => range.clone().take(per_key).map(|p| (p, false)).collect(),
                    Some(_) => src
                        .picked
                        .iter()
                        .map(|&p| (p, false))
                        .chain(src.extra_picked.iter().map(|&p| (p, true)))
                        .collect(),
                };
                if !lifted.is_empty() {
                    let below = range
                        .clone()
                        .skip(per_key)
                        .filter(|&p| lifted.iter().any(|x| lex.word_of(&lex.cent(p)) == x.0));
                    entries.extend(below.map(|p| (p, false)));
                }
                if let (Some(ln), None) = (learned, &src.names) {
                    let words = ln.learner.words_of(span);
                    let mut seen: HashSet<crate::WordBuf<'_>> =
                        entries.iter().map(|&(p, _)| lex.word_of(&lex.cent(p))).collect();
                    for p in range.clone().skip(per_key) {
                        let w = lex.word_of(&lex.cent(p));
                        if words.binary_search(&w.as_str()).is_ok() && seen.insert(w) {
                            entries.push((p, true));
                        }
                    }
                }
                // Each hypothesis's learned hits depend only on its context key, not on the entry: look
                // them up once per hypothesis (shared by key) before trying the entries.
                let hits_of: Vec<usize>;
                // The flag: the key is a sentence-start key (`^>` plus the next syllable), where only rule 10 records of a single character exist.
                // The last: the records of the mid key (`^>` plus the next two syllables of the segment) and of the fine key (the next three, or two and `$`
                // when the segment ends the composition; docs/spec/learning.md §7.1) for a one-syllable span at sentence start; empty otherwise. Which layer a stretch uses
                // is the engine's job (`sinit_chars`); here either one is a rule 10 hit.
                let mut hits: Vec<(Level, Vec<(&str, f64)>, bool, Vec<(&str, f64)>)> = Vec::new();
                if let Some(ln) = learned {
                    let mut by_ctx: HashMap<String, usize> = HashMap::new();
                    // Sentence-start key: at sentence start the key also holds the syllable after the word.
                    let next = if pattern.is_some() { None } else { syls.get(i).map(String::as_str).or(ln.after) };
                    hits_of = hyps[i - l]
                        .iter()
                        .map(|h| {
                            let key = record_key(context_key(&format!("{before_tail}{}", h.surface)), next);
                            *by_ctx.entry(key).or_insert_with_key(|k| {
                                let (lv, ws) = ln.learner.lookup(k, span, ln.today);
                                let sentence_start = k.starts_with(NEXT_PREFIX);
                                if sentence_start {
                                    col_lookahead = col_lookahead.max(if l == 1 { 3 } else { 1 });
                                }
                                let (s1, s2, s3) = if pattern.is_some() {
                                    (None, None, None)
                                } else {
                                    // The third syllable is the segment's, or the one right of it when the segment ends there (`None`: the composition ends).
                                    let s3 =
                                        if i + 2 < syls.len() { syls.get(i + 2).map(String::as_str) } else { ln.after };
                                    (syls.get(i).map(String::as_str), syls.get(i + 1).map(String::as_str), s3)
                                };
                                let fine: Vec<_> = [mid_key(s1, s2), fine_key(s1, s2, s3)]
                                    .into_iter()
                                    .flatten()
                                    .filter(|_| sentence_start && l == 1)
                                    .map(|fk| ln.learner.lookup(&fk, span, ln.today))
                                    .filter(|(lv, _)| *lv == Level::Exact)
                                    .flat_map(|(_, ws)| ws)
                                    .collect();
                                hits.push((lv, ws, sentence_start, fine));
                                hits.len() - 1
                            })
                        })
                        .collect();
                } else {
                    hits_of = Vec::new();
                }
                // Lexicon entries (`Some(position)`), then the words of the user it lacks (`own`), then the new words (`None`: no demotion, and
                // no learned boost for the new words).
                let items = entries
                    .into_iter()
                    .map(|(p, extra)| (p, extra, lex.cent(p)))
                    .map(|(p, extra, e)| (Some(p), extra, lex.word_of(&e), e.score, false));
                let added = added.iter().map(|&(w, lp)| (None, false, crate::WordBuf::Borrowed(w), lp, true));
                let fresh = fresh.iter().map(|&(w, lp)| (None, false, crate::WordBuf::Borrowed(w), lp, false));
                for (p, extra, word, lp0, own) in items.chain(added).chain(fresh) {
                    let lift = p.and_then(|_| lifted.iter().find(|x| word == x.0));
                    let raised = lift.is_some_and(|x| x.2);
                    let lp0 = lift.filter(|x| x.2).map_or(lp0, |x| x.1);
                    let (wid, pb0) = (lex.model_id_at(lm, p, &word), pow10(lp0));
                    let mut base_term = lm.beam_term(cfg, wid, lp0, pb0);
                    // Context recurrence (docs/spec/decoder.md §4.6): the pairs inside the word, once per word.
                    let (in_word, first) = recur.map_or((0, None), |r| (r.hits(&word), word.chars().next()));
                    // The tolerance penalty rides in the delta (subtracted from the word's term, kept in the path), so that
                    // `Engine::total_score` and the rerank job see the score the decoder used.
                    let demoted = p.and_then(|p| dl.iter().find(|&&(q, _)| q == p)).map_or(0.0, |x| x.1);
                    let delta = if lift.is_some() { demoted.min(0.0) } else { demoted } + src.pen;
                    // The word boost (docs/spec/decoder.md §4.8) rides in the delta as a negative part too, once per use of the entry: the entry is the one
                    // under its lexicon reading (`p`, the typed reading's or a tolerant source's), so a path that reaches a table row through a fuzzy,
                    // adjacent-key or sandhi reading gains it as well. A new word (`p` is `None`) and a colloquial row (another position) never do.
                    let delta = match (boost, p) {
                        (Some((pos, v)), Some(p)) if pos.binary_search(&p).is_ok() => delta - v,
                        _ => delta,
                    };
                    // A single-character word of a lexicon entry adds its reading term to the path score, so the beam prunes on it (docs/spec/decoder.md §5).
                    // The reading is the one the entry is under (`span`: the typed syllable, or a tolerant source's lexicon reading). A word learning
                    // lifted (`was_boosted`) does not take it: a reading the user taught must stand.
                    let rd_term = match (reading, p, l) {
                        (Some(rd), Some(p), 1) => lex.term_at(rd, p, &span[0], &word),
                        _ => 0.0,
                    };
                    for (hi, h) in hyps[i - l].iter().enumerate() {
                        // A raised entry is scored as a learned one: `Engine::total_score` tells both by a score above the entry's own.
                        let (mut lp, mut pb, mut was_boosted, mut sinit_mark) = (lp0, pb0, raised, None);
                        if let Some(ln) = learned.filter(|_| p.is_some() || own) {
                            let (lv, ws, sentence_start, fine) = &hits[hits_of[hi]];
                            // Rule 10 (SINIT): a single character under a sentence-start key, the coarse or the fine one.
                            let rule10 = *sentence_start && is_single(&word);
                            let r10_hit =
                                rule10 && (ws.iter().any(|(w, _)| *w == word) || fine.iter().any(|(w, _)| *w == word));
                            let eps = if *lv == Level::Global { ln.eps_global } else { lex.learn_eps() };
                            // eps 0 switches the level off, for `extra` entries too: `best + 0` would
                            // still lift a word to a tie with the top.
                            match ws.iter().find(|(w, _)| *w == word) {
                                // A rule 10 record is not looked at at all when `Sinit::Off`: the entry is scored as if it had no record.
                                _ if r10_hit && ln.sinit == Sinit::Off => {
                                    if extra {
                                        continue;
                                    }
                                }
                                // A job runs: only the way into the pool (docs/spec/learning.md §7.2), the preference is the job's.
                                _ if r10_hit && ln.sinit == Sinit::Lift => {
                                    if best > lp {
                                        lp = best;
                                        pb = pow10(lp);
                                    }
                                    sinit_mark = Some((lp0, 0.0));
                                }
                                Some(&(_, w)) if eps > 0.0 => {
                                    let boosted = best + eps * (w / (w + 1.0));
                                    if boosted > lp {
                                        lp = boosted;
                                        pb = pow10(lp);
                                        was_boosted = true;
                                    }
                                }
                                _ if extra => continue,
                                _ => {}
                            }
                        }
                        // docs/spec/decoder.md §3.3 (the learned-boost exception): a boosted entry skips the Kneser-Ney substitution (its boosted pb would be replaced
                        // by N'/sum(N') and the boost would shrink to the (1 - lam) * lp part); every other entry is scored as before.
                        let term = if was_boosted {
                            lm.decode_word_term(lam, lm.prob_learned(h.ctx, wid, pb), lp)
                        } else if lp == lp0 {
                            base_term(h.prev, h.tri, h.ctx)
                        } else {
                            lm.decode_word_term(lam, lm.prob_tri(cfg, h.tri, h.ctx, wid, pb), lp)
                        };
                        // A lifted word: what the lift added to its term, against the same word unlifted (lp0 and the probability from its pb), the
                        // only thing that separates the path's score from its `Sinit::Off` score.
                        if let Some(m) = sinit_mark.as_mut()
                            && lp > lp0
                        {
                            m.1 = term - base_term(h.prev, h.tri, h.ctx);
                        }
                        // The reading term (R1) rides on every path of every `Sinit` mode, a lifted word included (`was_boosted` is set only by a learned boost):
                        // it is the same in the lifted and the unlifted score, so the marker's gain above is the whole difference.
                        // The recurrence gain rides in the delta as a negative part, like the tolerance penalty above (`Engine::total_score` and the rerank
                        // job read the delta), so the path score, `total_score` and the pool's n-gram scores all hold it. Pairs inside the word and
                        // across the boundary with the hypothesis's text (none for the first word of the segment).
                        let delta = match (recur, first, h.surface.chars().next_back()) {
                            (Some(r), Some(f), Some(l)) => {
                                delta - RECUR_BETA * (in_word + usize::from(r.pairs.contains(&(l, f)))) as f64
                            }
                            (Some(_), ..) => delta - RECUR_BETA * in_word as f64,
                            _ => delta,
                        };
                        let sc = h.score + (term - delta) + if was_boosted { 0.0 } else { rd_term };
                        if beam > 0 && !has_mixed_i && sc < floor {
                            continue;
                        }
                        let before = if tri_on { h.words.last().map_or(start, |w| w.0.as_str()) } else { "" };
                        scratch.clear();
                        scratch.push_str(&h.surface);
                        scratch.push_str(&word);
                        let found = idx.get(scratch.as_str()).and_then(|s| s.find(&cand, tri_on, start, before, &word));
                        match found {
                            Some(q) if sc.partial_cmp(&cand[q].score) != Some(std::cmp::Ordering::Greater) => {}
                            found => {
                                let slot_idx = match found {
                                    Some(q) => q,
                                    None => {
                                        let q = cand.len();
                                        match idx.get_mut(scratch.as_str()) {
                                            Some(slot) => slot.push(q),
                                            None => {
                                                idx.insert(scratch.clone(), CandSlot::One(q));
                                            }
                                        }
                                        q
                                    }
                                };
                                let nh = Extension {
                                    score: sc,
                                    parent: h,
                                    word: (word.clone(), lp, delta, l, src.sound, sinit_mark, false),
                                    pos: p,
                                    reading: src.reading_idx,
                                    last: wid,
                                    boosted: h.boosted || was_boosted,
                                };
                                match found {
                                    Some(q) => cand[q] = nh,
                                    None => cand.push(nh),
                                }
                                if beam > 0 && !has_mixed_i {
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
        // docs/spec/decoder.md §4.7: the edge of a mixed word whose Han part covers the first `i` syllables. It leaves the start state and scores the best
        // ordinary path over those syllables (no path that took a shorter edge) plus the bonus; nothing else is added to it. The next word sees the Han part
        // as the last word (unknown to the model unless it is one model word) and the start word before it. It has the merge key of the same word reached
        // the ordinary way and, scoring higher, takes its place.
        for &(_, han) in mixed.iter().flat_map(|m| m.0).filter(|e| e.0 == i) {
            let Some(s) = cand
                .iter()
                .filter(|h| !h.parent.words.first().unwrap_or(&h.word).6)
                .map(|h| h.score)
                .max_by(f64::total_cmp)
            else {
                continue;
            };
            let sc = s + mixed.map_or(0.0, |m| m.1);
            let nh = Extension {
                score: sc,
                parent: &hyps[0][0],
                word: (crate::WordBuf::Borrowed(han), sc, 0.0, i, false, None, true),
                pos: None,
                reading: None,
                last: lex.model_id(lm, han),
                boosted: false,
            };
            match idx.get(han).and_then(|s| s.find(&cand, tri_on, start, if tri_on { start } else { "" }, han)) {
                Some(q) => cand[q] = nh,
                None => cand.push(nh),
            }
        }
        let cand: Vec<_> = super::beam_indices(&cand, beam, |e| e.score)
            .into_iter()
            .map(|i| {
                let ext = &cand[i];
                let parent = ext.parent;
                let mut words = Vec::with_capacity(parent.words.len() + 1);
                words.extend_from_slice(&parent.words);
                let surface = [parent.surface.as_str(), ext.word.0.as_str()].concat();
                words.push(ext.word.clone());
                let mut word_pos = Vec::new();
                if zcache_open {
                    word_pos.reserve_exact(parent.word_pos.len() + 1);
                    word_pos.extend_from_slice(&parent.word_pos);
                    word_pos.push(ext.pos);
                }
                let mut word_readings = Vec::new();
                if let Some(reading) = ext.reading {
                    word_readings.reserve_exact(parent.word_readings.len() + 1);
                    word_readings.extend_from_slice(&parent.word_readings);
                    word_readings.push(reading);
                }
                Hyp {
                    score: ext.score,
                    surface,
                    words,
                    word_pos,
                    word_readings,
                    prev: parent.last,
                    last: ext.last,
                    ctx: lm.ctx_of(ext.last),
                    tri: lm.tri_of(cfg, parent.last, ext.last, &mut memo),
                    boosted: ext.boosted,
                }
            })
            .collect();
        if zcache_open && let Some((cache, _)) = zhuyin_cache.as_mut() {
            let all_trackable = cand.iter().all(|h| h.word_pos.len() == h.words.len());
            if all_trackable {
                let cached_col: Vec<CachedZhuyinHyp> = cand
                    .iter()
                    .map(|h| {
                        let mut start = 0usize;
                        let words = h
                            .words
                            .iter()
                            .zip(h.word_pos.iter())
                            .map(|((w, lp, delta, l, sound, sinit_mark, _), pos)| {
                                let wref = match *pos {
                                    Some(p) => CachedWordRef::Lex(p),
                                    None => CachedWordRef::Fresh { start, word: w.to_string() },
                                };
                                start += *l;
                                (wref, *lp, *delta, *l, *sound, *sinit_mark)
                            })
                            .collect();
                        CachedZhuyinHyp {
                            score: h.score,
                            surface: h.surface.clone(),
                            words,
                            prev: h.prev,
                            last: h.last,
                            ctx: h.ctx,
                            tri: h.tri,
                            boosted: h.boosted,
                        }
                    })
                    .collect();
                cache.cols.push(cached_col);
                cache.lookahead.push(col_lookahead);
            } else {
                zcache_open = false;
            }
        }
        hyps[i] = cand;
    }
    if use_zcache && let Some((cache, _)) = zhuyin_cache.as_mut() {
        let t3_slice = tone3.map(|(t, _)| t);
        cache.syls.clear();
        cache.syls.extend(syls.iter().enumerate().map(|(j, s)| (s.clone(), t3_slice.and_then(|t| t.get(j).copied()))));
    }
    let last = std::mem::take(&mut hyps[n]);
    let closing = match end {
        End::Eos => None,
        End::Next { word, lp, delta } => Some((lex.model_id(lm, word), pow10(lp), lp, delta)),
    };
    let mut out: Vec<(f64, Vec<DecodedWord<'a>>, String, bool, Vec<usize>)> = last
        .into_iter()
        .map(|h| {
            // (b') a one-word segment from an unknown start closes without the table.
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
            (h.score + term, h.words, h.surface, h.boosted, h.word_readings)
        })
        .collect();
    if out.is_empty() {
        return Err(Error::NoPath { len: n });
    }
    out.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    // The n-best has distinct surfaces: keep each surface's best path (docs/spec/decoder.md §4.4).
    let mut seen: HashSet<String> = HashSet::new();
    Ok(out
        .into_iter()
        .filter_map(|(sc, ws, s, boosted, wr)| seen.insert(s).then_some(((sc, ws), boosted, wr)))
        .collect())
}

/// lm.decode: whole sentence, beam `beam` (the reference uses `BEAM_S1`).
pub fn decode(
    lex: &CappedLexicon,
    syls: &[String],
    lm: &Lm,
    profile: Profile,
    beam: usize,
) -> Result<Vec<(f64, Vec<String>)>, Error> {
    decode_from(lex, syls, lm, profile, beam, "<s>", true)
}

/// `decode` with the first word conditioned on `start` (lm.py `decode(..., start=)`) and the demotion
/// table on or off (`demote`).
pub fn decode_from(
    lex: &CappedLexicon,
    syls: &[String],
    lm: &Lm,
    profile: Profile,
    beam: usize,
    start: &str,
    demote: bool,
) -> Result<Vec<(f64, Vec<String>)>, Error> {
    Ok(decode_from_fuzzy_scored(lex, syls, lm, profile, beam, start, demote, 0, crate::fuzzy::DELTA_SOUND, None, None)?
        .into_iter()
        .map(|(s, ws)| (s, ws.into_iter().map(|(w, ..)| w.to_string()).collect()))
        .collect())
}

/// `decode_from` with the fuzzy flags of `decode_segment_fuzzy` (the evaluation CLI's `--fuzzy`) and its fuzzy-sound penalty `delta_sound`
/// (the CLI's evaluation-only `--fuzzy-delta-sound`; `fuzzy::DELTA_SOUND` by default), and the paths as the decoder has them, fuzzy-word
/// markers included (what `rerank_pool` reads). `tone3`: the position table of `syls` (`tone3::positions`) and the sandhi penalty (`tone3::DELTA_TONE3`
/// unless the CLI's evaluation-only option changes it), `None` for the switch off (docs/spec/decoder.md §6.6).
#[allow(clippy::too_many_arguments)]
pub fn decode_from_fuzzy_scored<'a>(
    lex: &'a CappedLexicon,
    syls: &[String],
    lm: &Lm,
    profile: Profile,
    beam: usize,
    start: &str,
    demote: bool,
    fuzzy: u32,
    delta_sound: f64,
    recur: Option<&RecurGrams>,
    tone3: Option<(&[crate::tone3::Pos], f64)>,
) -> Result<Vec<Scored<'a>>, Error> {
    decode_segment_fuzzy(
        lex,
        syls,
        lm,
        lm.scoring(profile),
        start,
        End::Eos,
        beam,
        None,
        demote,
        fuzzy,
        delta_sound,
        recur,
        tone3,
        None,
    )
}
