use super::lexicon::CappedLexicon;
use super::mask::desc;
use crate::PER_KEY;
use crate::lm::decode::{DELTA_ABBR, Learn, PATTERN_READINGS, PATTERN_WORDS, PATTERN_WORDS_PENALIZED, Source};
use crate::lm::{Lm, Scoring, pow10};
use crate::trigram::TriMemo;
use std::collections::{HashMap, HashSet};

impl CappedLexicon {
    /// The readings the words of one span are looked up under: the typed reading, then (a span with an unknown syllable, or the
    /// sound pairs in `fuzzy` on) the tolerant ones: words of a reading with one syllable replaced, not already words of the typed
    /// reading, each word at its best score, the best `PER_KEY` over all of them (the research's `tolerant_entries`).
    ///
    /// Then the sandhi source (docs/spec/decoder.md §6.6) when `tone3` holds the span's slice of the position table with a replacement in it: the words of the
    /// span's sandhi readings (`Lexicon::tone3_pick`), at most `PER_KEY` per reading and `PER_KEY` over all of them, counted apart from the fuzzy ones, each
    /// `delta` lower once. They are no fuzzy words (`sound` false).
    pub(in crate::lm) fn sources(
        &self,
        ids: &[u32],
        span: &[String],
        fuzzy: u32,
        delta_sound: f64,
        tone3: Option<(&[crate::tone3::Pos], f64)>,
    ) -> Vec<Source> {
        let base = &*self.base;
        let exact = base.find(ids);
        let mut out = vec![Source {
            range: exact.map(|r| base.range(r)),
            colloq: false,
            pen: 0.0,
            names: None,
            sound: false,
            picked: Vec::new(),
            extra_picked: Vec::new(),
            span_best: None,
            reading_idx: None,
        }];
        let entry = |p: usize| {
            let e = self.cent(p);
            (self.word_of(&e), e.score)
        };
        let mut put = |readings: Vec<(usize, Vec<u32>)>,
                       words: Vec<(crate::WordBuf<'_>, f64, usize, usize)>,
                       pen: f64,
                       sound: bool| {
            for (a, (r, k)) in readings.iter().enumerate() {
                let picked: Vec<usize> = words.iter().filter(|w| w.3 == a).map(|w| w.2).collect();
                if !picked.is_empty() {
                    let names = k.iter().map(|&i| base.syl_names()[i as usize].clone()).collect();
                    out.push(Source {
                        range: Some(base.range(*r)),
                        colloq: false,
                        pen,
                        names: Some(names),
                        sound,
                        picked,
                        extra_picked: Vec::new(),
                        span_best: None,
                        reading_idx: None,
                    });
                }
            }
        };
        if fuzzy & crate::fuzzy::FUZZY_SOUND != 0 || ids.contains(&u32::MAX) {
            let unknown = ids.contains(&u32::MAX);
            // docs/spec/decoder.md §6.3: bit 5 alone reads an unknown syllable through the one-symbol table only (its own penalty, and
            // the larger cap for one syllable alone); without bit 5 only through the adjacent table (every flags value before bit 5); both bits: the
            // adjacent table first, then (below) the one-symbol readings it does not hold.
            let one_only = fuzzy & crate::fuzzy::FUZZY_ONE_SYM != 0 && fuzzy & crate::fuzzy::FUZZY_ADJACENT == 0;
            let pen = match (unknown, one_only) {
                (false, _) => delta_sound,
                (true, false) => crate::fuzzy::DELTA_ADJACENT,
                (true, true) => crate::fuzzy::DELTA_ONE_SYM,
            };
            let one_total = if ids.len() == 1 { crate::fuzzy::ONE_SYM_SINGLE_TOTAL } else { PER_KEY };
            let t3_span = tone3.map_or(&[][..], |t| t.0);
            // The words and the readings are chosen by the one function the candidate window uses too (`Lexicon::tolerant_pick`), here with the
            // capped scores and the cap per key.
            // An unaccepted syllable of the sandhi table has no adjacent reading (docs/spec/decoder.md §6.6): it is read through the sandhi source only.
            let (readings, words) = base.tolerant_pick(
                ids,
                span,
                fuzzy,
                t3_span,
                PER_KEY,
                if one_only && unknown { one_total } else { PER_KEY },
                entry,
            );
            let taken: HashSet<crate::WordBuf<'_>> = words.iter().map(|w| w.0.clone()).collect();
            put(readings, words, pen, !unknown);
            let (readings, words) =
                base.tolerant_pick_extra(ids, span, fuzzy, t3_span, PER_KEY, one_total, entry, &taken);
            put(readings, words, crate::fuzzy::DELTA_ONE_SYM, false);
        }
        if let Some((t3, delta)) = tone3 {
            let (readings, words) = base.tone3_pick(ids, t3, PER_KEY, PER_KEY, entry);
            let taken: HashSet<crate::WordBuf<'_>> = words.iter().map(|w| w.0.clone()).collect();
            put(readings, words, delta, false);
            // K: the one-syllable words of a neutral syllable's alternatives, those not read under Xˇ above; then the neutral source for the longer
            // spans. Both take `DELTA_NEUTRAL` once, and neither is a fuzzy word.
            let neutral = crate::tone3::neutral_delta();
            let (readings, words) = base.single_pick(ids, t3, PER_KEY, PER_KEY, entry, &taken);
            put(readings, words, neutral, false);
            let (readings, words) = base.neutral_pick(ids, t3, PER_KEY, PER_KEY, entry);
            put(readings, words, neutral, false);
            // The colloquial rows of the typed reading: with the switch on they are entries of it (their penalty is in the row's score).
            if let Some(range) = base.colloq_range(span) {
                out.push(Source {
                    range: Some(range),
                    colloq: true,
                    pen: 0.0,
                    names: None,
                    sound: false,
                    picked: Vec::new(),
                    extra_picked: Vec::new(),
                    span_best: None,
                    reading_idx: None,
                });
            }
        }
        out
    }

    /// Pattern decoding (`decode_segment_pattern`): up to `PATTERN_READINGS` matching readings from `index`, taking the top
    /// capped entries from each, keeping every Pareto-undominated entry per word on `(lp0, -demote + boost - rpen + rd_term)` so
    /// demotion, word boost and reading terms cannot be hidden by raw-score dedup before beam scoring, ranked by effective static score,
    /// at most `PATTERN_WORDS_PENALIZED` from readings penalized more than the least penalized one, cut to `PATTERN_WORDS`, plus learned
    /// extras via `Learner::matching_readings`. Returns empty when `index` was not built from `self.base`.
    pub(in crate::lm) fn pattern_sources(
        &self,
        index: &crate::pattern::PatternIndex,
        units: &[crate::pattern::Unit],
        learn: Option<&Learn<'_>>,
        demote: bool,
    ) -> Vec<Source> {
        let base = &*self.base;
        if !index.matches_lexicon(base) {
            return Vec::new();
        }
        let base_readings = index.matching_scored(base, units, PATTERN_READINGS);
        let learner = learn.map(|l| l.learner).filter(|l| !l.is_empty());
        let mut learned_extra: Vec<(usize, f64)> = Vec::new();
        if let Some(learner) = learner {
            let keys = index.pattern_keys(units);
            if !keys.is_empty() {
                for (syls, rpen) in learner.matching_readings(&keys, units) {
                    let ids = base.ids(&syls);
                    let Some(r) = base.find(&ids) else { continue };
                    if !base_readings.iter().any(|&(br, _)| br == r) && !learned_extra.iter().any(|&(lr, _)| lr == r) {
                        learned_extra.push((r, rpen));
                    }
                }
            }
        }
        if base_readings.is_empty() && learned_extra.is_empty() {
            return Vec::new();
        }
        let boost = self.boost_now();
        let reading = self.reading.as_ref().filter(|_| self.reading_active.load(std::sync::atomic::Ordering::Relaxed));
        let syl_names = base.syl_names();
        // Per word, keep all Pareto-undominated `(eff, lp0, offset, p, a, w, has_learned)` across readings: an entry dominates
        // another of the same word only when neither reading has a learning record (so `prob_learned` vs `prob_tri` branches
        // cannot be discarded before context-dependent scoring) and both `lp0` and `offset = -demote + boost - rpen + rd_term`
        // are at least as large. Inline `One(idx)` avoids per-word heap allocations in the common single-reading case.
        enum WordSlot {
            One(usize),
            Many(Vec<usize>),
        }
        let mut pool: Vec<(f64, f64, f64, usize, usize, crate::WordBuf<'_>, bool, bool)> = Vec::new();
        let mut kept: HashMap<crate::WordBuf<'_>, WordSlot> = HashMap::new();
        for (a, &(r, rpen)) in base_readings.iter().enumerate() {
            let range = base.range(r);
            let dl = if demote { self.deltas_in(&range) } else { &[] };
            let first_syl = (units.len() == 1 && reading.is_some())
                .then(|| base.key_of(r).first().map(|id| syl_names[id as usize].as_str()))
                .flatten();
            let has_learned = learner.is_some_and(|l| {
                let key: Vec<String> = base.key_of(r).iter().map(|id| syl_names[id as usize].clone()).collect();
                l.has_reading(&key)
            });
            for p in range.take(self.per_key(units.len())) {
                let e = self.cent(p);
                let w = self.word_of(&e);
                let lp0 = e.score;
                let mut offset = -rpen;
                offset -= dl.iter().find(|&&(q, _)| q == p).map_or(0.0, |x| x.1);
                if let Some((pos, v)) = boost
                    && pos.binary_search(&p).is_ok()
                {
                    offset += v;
                }
                if let (Some(rd), Some(syl)) = (reading, first_syl) {
                    offset += self.term_at(rd, p, syl, &w);
                }
                let eff = lp0 + offset;
                match kept.get_mut(w.as_str()) {
                    Some(WordSlot::One(idx)) => {
                        let (_, e_lp, e_off, _, _, _, e_learned, _) = pool[*idx];
                        if !e_learned && !has_learned && e_lp >= lp0 && e_off >= offset {
                            continue;
                        }
                        if !e_learned && !has_learned && lp0 >= e_lp && offset >= e_off {
                            pool[*idx] = (eff, lp0, offset, p, a, w, has_learned, true);
                        } else {
                            let old = *idx;
                            let ni = pool.len();
                            pool.push((eff, lp0, offset, p, a, w.clone(), has_learned, true));
                            kept.insert(w, WordSlot::Many(vec![old, ni]));
                        }
                    }
                    Some(WordSlot::Many(list)) => {
                        if !has_learned
                            && list.iter().any(|&i| {
                                let (_, e_lp, e_off, _, _, _, e_learned, _) = pool[i];
                                !e_learned && e_lp >= lp0 && e_off >= offset
                            })
                        {
                            continue;
                        }
                        if !has_learned {
                            list.retain(|&i| {
                                let (_, e_lp, e_off, _, _, _, e_learned, _) = pool[i];
                                if !e_learned && lp0 >= e_lp && offset >= e_off {
                                    pool[i].7 = false;
                                    false
                                } else {
                                    true
                                }
                            });
                        }
                        let ni = pool.len();
                        pool.push((eff, lp0, offset, p, a, w, has_learned, true));
                        list.push(ni);
                    }
                    None => {
                        let ni = pool.len();
                        pool.push((eff, lp0, offset, p, a, w.clone(), has_learned, true));
                        kept.insert(w, WordSlot::One(ni));
                    }
                }
            }
        }
        let mut entries: Vec<(f64, usize, usize, crate::WordBuf<'_>)> =
            pool.into_iter().filter_map(|(eff, _, _, p, a, w, _, alive)| alive.then_some((eff, p, a, w))).collect();
        entries.sort_by(|a, b| desc(a.0, b.0));
        let least = base_readings.iter().map(|&(_, p)| p).fold(f64::INFINITY, f64::min);
        // Count `PATTERN_WORDS_PENALIZED` and `PATTERN_WORDS` per distinct word so multiple Pareto readings
        // of the same word share one word quota without evicting other words.
        let mut accepted: HashSet<crate::WordBuf<'_>> = HashSet::new();
        let mut penalized_words = 0usize;
        let mut words: Vec<(f64, usize, usize)> = Vec::new();
        for (eff, p, a, w) in entries {
            if accepted.contains(w.as_str()) {
                words.push((eff, p, a));
                continue;
            }
            if accepted.len() >= PATTERN_WORDS {
                continue;
            }
            if base_readings[a].1 > least {
                if penalized_words >= PATTERN_WORDS_PENALIZED {
                    continue;
                }
                penalized_words += 1;
            }
            accepted.insert(w);
            words.push((eff, p, a));
        }
        let abbrs = units.iter().filter(|u| matches!(u, crate::pattern::Unit::Abbr(_))).count();
        let pen = DELTA_ABBR * abbrs as f64;
        let span_best_for = |rpen: f64| -> Option<f64> {
            learner?;
            base_readings
                .iter()
                .filter(|&&(_, p)| p <= rpen)
                .map(|&(r, _)| self.cent(base.range(r).start).score)
                .reduce(f64::max)
        };
        let extra_for = |r: usize, names: &[String], picked: &[usize]| -> Vec<usize> {
            let Some(learner) = learner else { return Vec::new() };
            if !learner.has_reading(names) {
                return Vec::new();
            }
            let lwords = learner.words_of(names);
            if lwords.is_empty() {
                return Vec::new();
            }
            let mut seen: HashSet<crate::WordBuf<'_>> = picked.iter().map(|&p| self.word_of(&self.cent(p))).collect();
            let mut extra = Vec::new();
            for p in base.range(r) {
                let w = self.word_of(&self.cent(p));
                if lwords.binary_search(&w.as_str()).is_ok() && seen.insert(w) {
                    extra.push(p);
                }
            }
            extra
        };
        let mut out = Vec::new();
        for (a, &(r, rpen)) in base_readings.iter().enumerate() {
            let picked: Vec<usize> = words.iter().filter(|w| w.2 == a).map(|w| w.1).collect();
            if picked.is_empty() && learner.is_none() {
                continue;
            }
            let names: Vec<String> = base.key_of(r).iter().map(|i| syl_names[i as usize].clone()).collect();
            let extra_picked = extra_for(r, &names, &picked);
            if !picked.is_empty() || !extra_picked.is_empty() {
                out.push(Source {
                    range: Some(base.range(r)),
                    colloq: false,
                    pen: pen + rpen,
                    names: Some(names),
                    sound: false,
                    picked,
                    extra_picked,
                    span_best: span_best_for(rpen),
                    reading_idx: Some(r),
                });
            }
        }
        for (r, rpen) in learned_extra {
            let names: Vec<String> = base.key_of(r).iter().map(|i| syl_names[i as usize].clone()).collect();
            let extra_picked = extra_for(r, &names, &[]);
            if !extra_picked.is_empty() {
                out.push(Source {
                    range: Some(base.range(r)),
                    colloq: false,
                    pen: pen + rpen,
                    names: Some(names),
                    sound: false,
                    picked: Vec::new(),
                    extra_picked,
                    span_best: span_best_for(rpen),
                    reading_idx: Some(r),
                });
            }
        }
        out
    }
}

impl Lm {
    /// Pure LM log10 probability of a decoded word sequence given `start` (no EOS, no lambda blend, no penalties),
    /// in the same scale as `AutoTable::lp_e` for Flypy valid-pair English promotion.
    pub(crate) fn path_lp(&self, lex: &CappedLexicon, cfg: Scoring, start: &str, words: &[(&str, f64)]) -> f64 {
        let mut memo = TriMemo::default();
        let mut last_id = lex.model_id(self, start);
        let mut prev_id = if start == "<s>" { last_id } else { None };
        let mut total = 0.0f64;
        for &(w, lp) in words {
            let wid = lex.model_id(self, w);
            let ctx = self.ctx_of(last_id);
            let tri = self.tri_of(cfg, prev_id, last_id, &mut memo);
            let p = self.prob_tri(cfg, tri, ctx, wid, pow10(lp));
            total += p.log10();
            prev_id = last_id;
            last_id = wid;
        }
        total
    }
}
