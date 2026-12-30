use super::history::history;
use super::{DecodedWord, Scored, SinitLayer};
use crate::PER_KEY;
use crate::learn::{Learner, Level, NEWWORD_MAX, NEWWORD_MIN, is_single, newword_score};
use crate::lm::{CappedLexicon, Ctx, Lm, Scoring, pow10};
use crate::trigram::{TriCtx, TriMemo};
use crate::user_words::{Typed, same_sound};
use std::collections::{HashMap, HashSet};

/// One word of a decoded toneless Flypy path: standard `DecodedWord<'a>` metadata paired with
/// the toned lexicon reading under which it was decoded (for learning, forgetting, and reading score).
pub type DecodedTonelessWord<'a> = (DecodedWord<'a>, Vec<String>);

/// A decoded toneless Flypy path: total score and its words with toned readings.
pub type ScoredToneless<'a> = (f64, Vec<DecodedTonelessWord<'a>>);

/// Drops per-word readings so a toneless n-best list can pass directly into `rerank_pool` and `rerank`.
pub fn toneless_to_scored<'a>(paths: &[ScoredToneless<'a>]) -> Vec<Scored<'a>> {
    paths.iter().map(|(sc, ws)| (*sc, ws.iter().map(|(w, _)| w.clone()).collect())).collect()
}

pub(in crate::lm) struct TonelessItem<'a> {
    pub(in crate::lm) pos: Option<usize>,
    pub(in crate::lm) extra: bool,
    pub(in crate::lm) pen: f64,
    pub(in crate::lm) sound: bool,
    /// A word of the user, by its position in their list. In the lexicon (`pos`) or not, such a word is not demoted, and picking it counts.
    pub(in crate::lm) user: Option<usize>,
    /// `lp0` is above the score of the lexicon's entry (never without one).
    pub(in crate::lm) raised: bool,
    pub(in crate::lm) word: crate::WordBuf<'a>,
    pub(in crate::lm) lp0: f64,
    pub(in crate::lm) best: f64,
    pub(in crate::lm) r_span: Vec<String>,
    pub(in crate::lm) range: std::ops::Range<usize>,
}

impl TonelessItem<'_> {
    /// What the demotion table takes from its entry.
    pub(in crate::lm) fn demoted(&self, deltas: &[(usize, f64)]) -> f64 {
        let d = self.pos.and_then(|q| deltas.iter().find(|&&(x, _)| x == q)).map_or(0.0, |x| x.1);
        if self.user.is_some() { d.min(0.0) } else { d }
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::lm) fn toneless_span_items<'a, 'f>(
    lex: &'a CappedLexicon,
    combos: Vec<Vec<u32>>,
    span_segs: &[crate::flypy::FlySeg],
    l: usize,
    learn: Option<&Learner>,
    fresh_entries: &[(&[String], &'f str, f64)],
    mine: &[Typed<'f>],
    fuzzy: u32,
    delta_sound: f64,
    colloq: bool,
    cap_exact: Option<usize>,
) -> Vec<TonelessItem<'f>>
where
    'a: 'f,
{
    let base = &*lex.base;
    let tl = base.toneless();
    let sound_mask = fuzzy & crate::fuzzy::FUZZY_SOUND;
    let mut out: Vec<TonelessItem<'f>> = Vec::new();
    let mut exact_words: HashSet<crate::WordBuf<'f>> = HashSet::new();
    // The words of the user that were typed: those the lexicon has under the same tones are lifted there (with whether that raises them), the
    // others are items of their own. As in the Zhuyin decoder.
    let (mut lifted, mut added) = (Vec::new(), Vec::new());
    for t in mine {
        match lex.best_lp_with(t.reading, t.word, colloq) {
            Some(own) => lifted.push((t, t.score > own)),
            None => added.push(t),
        }
    }
    let sounds = |r: &[String], combo: &[u32]| {
        r.iter().zip(combo).all(|(s, &b)| tl.body_id(crate::flypy::strip_tone(s)) == Some(b))
    };
    let lift = |word: &str, r: &[String]| lifted.iter().find(|x| x.0.word == word && x.0.reading == r);
    let mut bests: Vec<f64> = Vec::new();

    for combo in &combos {
        let sids = tl.find_exact(combo);
        let mut best = f64::NEG_INFINITY;
        let mut any_non_colloq = false;
        let mut raw_exact: Vec<(usize, Vec<String>, std::ops::Range<usize>, bool)> = Vec::new();

        for &sid in sids {
            if sid.is_colloq() && !colloq {
                continue;
            }
            let (r_span, range) = if sid.is_colloq() {
                base.colloq_entry(sid.id())
            } else {
                (base.reading_key_names(sid.id()), base.range(sid.id()))
            };
            if !range.is_empty() && !sid.is_colloq() {
                best = best.max(lex.cent(range.start).score);
                any_non_colloq = true;
            }
            raw_exact.push((sid.id(), r_span, range, sid.is_colloq()));
        }
        if !any_non_colloq {
            best = raw_exact
                .iter()
                .filter(|(_, _, r, _)| !r.is_empty())
                .map(|(_, _, r, _)| lex.cent(r.start).score)
                .max_by(f64::total_cmp)
                .unwrap_or(0.0);
        }
        // A pick in some context goes above every word it was picked from, which without tones are those of all readings that sound the same.
        best = match mine.iter().filter(|t| sounds(t.reading, combo)).map(|t| t.score).reduce(f64::max) {
            Some(u) if raw_exact.is_empty() => u,
            Some(u) => best.max(u),
            None => best,
        };
        bests.push(best);

        let mut pooled: Vec<(usize, f64, Vec<String>, std::ops::Range<usize>, bool)> = Vec::new();
        for (_, r_span, range, is_colloq) in &raw_exact {
            if *is_colloq {
                continue;
            }
            let r_iter =
                if cap_exact.is_some() { range.clone().take(lex.per_key(l)) } else { range.clone().take(usize::MAX) };
            for p in r_iter {
                pooled.push((p, lex.cent(p).score, r_span.clone(), range.clone(), false));
            }
        }
        pooled.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(cap) = cap_exact {
            pooled.truncate(cap);
        }
        for (_, r_span, range, is_colloq) in &raw_exact {
            if !*is_colloq {
                continue;
            }
            for p in range.clone().take(PER_KEY) {
                pooled.push((p, lex.cent(p).score, r_span.clone(), range.clone(), true));
            }
        }
        // The lifted ones below the limits.
        for (_, r_span, range, is_colloq) in raw_exact.iter().filter(|x| lifted.iter().any(|t| t.0.reading == x.1)) {
            for p in range.clone().filter(|&p| lift(&lex.word_of(&lex.cent(p)), r_span).is_some()) {
                if !pooled.iter().any(|x| x.0 == p) {
                    pooled.push((p, lex.cent(p).score, r_span.clone(), range.clone(), *is_colloq));
                }
            }
        }

        let mut seen_pair: HashSet<(crate::WordBuf<'f>, Vec<String>)> = HashSet::new();
        for (p, lp0, r_span, range, is_colloq) in pooled {
            let word = lex.word_of(&lex.cent(p));
            if seen_pair.insert((word.clone(), r_span.clone())) {
                if !is_colloq {
                    exact_words.insert(word.clone());
                }
                let lift = lift(&word, &r_span);
                out.push(TonelessItem {
                    pos: Some(p),
                    extra: false,
                    pen: 0.0,
                    sound: false,
                    user: lift.map(|x| x.0.at),
                    raised: lift.is_some_and(|x| x.1),
                    word,
                    lp0: lift.filter(|x| x.1).map_or(lp0, |x| x.0.score),
                    best,
                    r_span,
                    range,
                });
            }
        }

        if let Some(ln) = learn {
            for (_, r_span, range, is_colloq) in &raw_exact {
                if *is_colloq || !ln.has_reading(r_span) {
                    continue;
                }
                let words = ln.words_of(r_span);
                for p in range.clone() {
                    let e = lex.cent(p);
                    let w = lex.word_of(&e);
                    if words.binary_search(&w.as_str()).is_ok() && seen_pair.insert((w.clone(), r_span.clone())) {
                        exact_words.insert(w.clone());
                        out.push(TonelessItem {
                            pos: Some(p),
                            extra: true,
                            pen: 0.0,
                            sound: false,
                            user: None,
                            raised: false,
                            word: w,
                            lp0: e.score,
                            best,
                            r_span: r_span.clone(),
                            range: range.clone(),
                        });
                    }
                }
            }
        }
    }

    for t in added {
        let of_combo = combos.iter().zip(&bests).find(|(c, _)| sounds(t.reading, c)).map(|(_, &b)| b);
        // `combos` can lack a sound that no word of the lexicon has.
        let best = of_combo.unwrap_or_else(|| {
            mine.iter().filter(|m| same_sound(m.reading, t.reading)).map(|m| m.score).fold(t.score, f64::max)
        });
        out.push(TonelessItem {
            pos: None,
            extra: false,
            pen: 0.0,
            sound: false,
            user: Some(t.at),
            raised: false,
            word: crate::WordBuf::Borrowed(t.word),
            lp0: t.score,
            best,
            r_span: t.reading.to_vec(),
            range: 0..0,
        });
    }
    // Of words that score the same, the user's go first, the one added last before the others.
    if !mine.is_empty() {
        out.sort_by_key(|i| std::cmp::Reverse(i.user));
    }

    if (NEWWORD_MIN..=NEWWORD_MAX).contains(&l) {
        for &(reading, word, wt) in fresh_entries {
            if crate::flypy::reading_matches_segs(reading, span_segs) && !base.has_with(reading, word, colloq) {
                out.push(TonelessItem {
                    pos: None,
                    extra: false,
                    pen: 0.0,
                    sound: false,
                    user: None,
                    raised: false,
                    word: crate::WordBuf::Borrowed(word),
                    lp0: newword_score(wt),
                    best: 0.0,
                    r_span: reading.to_vec(),
                    range: 0..0,
                });
            }
        }
    }

    if sound_mask != 0 {
        let mut f_best: HashMap<crate::WordBuf<'f>, (usize, f64, Vec<String>, std::ops::Range<usize>)> = HashMap::new();
        for fcombo in tl.span_fuzzy_indexed(span_segs, sound_mask) {
            for &sid in tl.find_exact(&fcombo) {
                if sid.is_colloq() {
                    continue;
                }
                let (r_span, range) = (base.reading_key_names(sid.id()), base.range(sid.id()));
                let r_iter = match cap_exact {
                    Some(_) => range.clone().take(PER_KEY),
                    None => range.clone().take(usize::MAX),
                };
                for p in r_iter {
                    let e = lex.cent(p);
                    let w = lex.word_of(&e);
                    if exact_words.contains(w.as_str()) {
                        continue;
                    }
                    let lp0 = e.score;
                    let replace = f_best.get(w.as_str()).is_none_or(|e| lp0 > e.1);
                    if replace {
                        f_best.insert(w, (p, lp0, r_span.clone(), range.clone()));
                    }
                }
            }
        }
        let mut fuzzy_list: Vec<_> = f_best.into_iter().collect();
        fuzzy_list.sort_by(|a, b| b.1.1.total_cmp(&a.1.1).then_with(|| a.0.cmp(&b.0)));
        if let Some(cap) = cap_exact {
            fuzzy_list.truncate(cap);
        }
        for (word, (p, lp0, r_span, range)) in fuzzy_list {
            let r_best = if range.is_empty() { 0.0 } else { lex.cent(range.start).score };
            out.push(TonelessItem {
                pos: Some(p),
                extra: false,
                pen: delta_sound,
                sound: true,
                user: None,
                raised: false,
                word,
                lp0,
                best: r_best,
                r_span,
                range,
            });
        }
    }
    out
}

pub(crate) fn flypy_sstart_layer(
    rest: &str,
    segs_after: &[crate::flypy::FlySeg],
    after: Option<&str>,
) -> Option<SinitLayer> {
    let parts: Vec<&str> = rest.split(crate::learn::FINE_SEP).collect();
    let match_part = |idx: usize, p: &str| -> bool {
        if let Some(seg) = segs_after.get(idx) {
            seg.bodies().contains(&crate::flypy::strip_tone(p))
        } else if idx == segs_after.len() {
            match (after, p) {
                (None, "$") => true,
                (Some(a), p) => a == p,
                _ => false,
            }
        } else {
            false
        }
    };
    match parts.as_slice() {
        [s1] if match_part(0, s1) => Some(SinitLayer::Coarse),
        [s1, s2] if match_part(0, s1) && match_part(1, s2) => Some(SinitLayer::Mid),
        [s1, s2, s3] if match_part(0, s1) && match_part(1, s2) && match_part(2, s3) => Some(SinitLayer::Fine),
        _ => None,
    }
}

pub(in crate::lm) struct TonelessScore {
    pub(in crate::lm) score: f64,
    pub(in crate::lm) learned_weight: f64,
    pub(in crate::lm) was_boosted: bool,
}

#[derive(Clone, Copy)]
pub(in crate::lm) struct TonelessScoreCfg<'a> {
    pub(in crate::lm) boost: Option<(&'a [usize], f64)>,
    pub(in crate::lm) reading: Option<&'a crate::reading::ReadingDecode>,
    pub(in crate::lm) learner: Option<(&'a Learner, i64, f64)>,
    pub(in crate::lm) hist_key: &'a str,
    pub(in crate::lm) learn_ctx: &'a str,
    pub(in crate::lm) demote: bool,
    pub(in crate::lm) allow_sstart_multi: bool,
}

pub(in crate::lm) fn lookup_learned(
    scfg: &TonelessScoreCfg<'_>,
    reading: &[String],
    word: &str,
) -> Option<(Level, f64)> {
    let (ln, today, _) = scfg.learner?;
    let sstart_ok = scfg.allow_sstart_multi && !is_single(word);
    if (scfg.hist_key == crate::learn::SENTINEL && !sstart_ok) || !ln.has_reading(reading) {
        return None;
    }
    let (lv, ws) = ln.lookup(scfg.learn_ctx, reading, today);
    ws.iter().find(|(w, _)| *w == word).map(|&(_, wt)| (lv, wt))
}

pub(in crate::lm) struct TonelessScoreEnv<'a> {
    pub(in crate::lm) capped: &'a CappedLexicon,
    pub(in crate::lm) lm: &'a Lm,
    pub(in crate::lm) scoring: Scoring,
    pub(in crate::lm) tri: Option<TriCtx>,
    pub(in crate::lm) ctx: Ctx,
    pub(in crate::lm) scfg: TonelessScoreCfg<'a>,
}

impl<'a> TonelessScoreEnv<'a> {
    pub(in crate::lm) fn new(
        capped: &'a CappedLexicon,
        lm: &'a Lm,
        scoring: Scoring,
        before: &str,
        scfg: TonelessScoreCfg<'a>,
        memo: &mut TriMemo,
    ) -> Self {
        let start = if scfg.hist_key == crate::learn::SENTINEL { "" } else { scfg.hist_key };
        let hist = history(start, lm);
        let ctx_id = capped.model_id(lm, hist);
        let ctx = lm.ctx_of(ctx_id);
        let prev_char = before.chars().rev().nth(1);
        let mut prev_buf = [0u8; 4];
        let prev_id = if before.chars().count() >= 2 {
            prev_char.and_then(|c| capped.model_id(lm, c.encode_utf8(&mut prev_buf)))
        } else {
            None
        };
        let tri = lm.tri_of(scoring, prev_id, ctx_id, memo);
        Self { capped, lm, scoring, tri, ctx, scfg }
    }

    pub(in crate::lm) fn from_ctx(
        capped: &'a CappedLexicon,
        lm: &'a Lm,
        scoring: Scoring,
        ctx: Ctx,
        tri: Option<TriCtx>,
        scfg: TonelessScoreCfg<'a>,
    ) -> Self {
        Self { capped, lm, scoring, tri, ctx, scfg }
    }

    pub(in crate::lm) fn learned_weight(&self, reading: &[String], word: &str) -> f64 {
        match lookup_learned(&self.scfg, reading, word) {
            Some((Level::Global, _)) | None => 0.0,
            Some((_, wt)) => wt,
        }
    }

    pub(in crate::lm) fn score(&self, item: &TonelessItem<'_>) -> TonelessScore {
        let p = item.pos;
        let dl = if self.scfg.demote && p.is_some() { self.capped.deltas_in(&item.range) } else { &[] };
        let delta = item.demoted(dl) + item.pen;
        let delta = match (self.scfg.boost, p) {
            (Some((pos, v)), Some(q)) if pos.binary_search(&q).is_ok() => delta - v,
            _ => delta,
        };
        let mut lp = item.lp0;
        let mut was_boosted = item.raised;
        let mut learned_weight = 0.0;
        if let (Some((_, _, eps_g)), Some((lv, w))) =
            (self.scfg.learner, lookup_learned(&self.scfg, &item.r_span, &item.word))
        {
            if lv != Level::Global {
                learned_weight = w;
            }
            if p.is_some() || item.user.is_some() {
                let eps = if lv == Level::Global { eps_g } else { self.capped.learn_eps() };
                if eps > 0.0 {
                    let b = item.best + eps * (w / (w + 1.0));
                    if b > lp {
                        lp = b;
                        was_boosted = true;
                    }
                }
            }
        }
        let pb = pow10(lp);
        let wid = self.capped.model_id_at(self.lm, p, &item.word);
        let prob = if was_boosted {
            self.lm.prob_learned(self.ctx, wid, pb)
        } else {
            self.lm.prob_tri(self.scoring, self.tri, self.ctx, wid, pb)
        };
        let rd_term = match (self.scfg.reading, p, item.r_span.len()) {
            (Some(rd), Some(p), 1) if !was_boosted => self.capped.term_at(rd, p, &item.r_span[0], &item.word),
            _ => 0.0,
        };
        TonelessScore {
            score: self.lm.decode_word_term(self.scoring.lam, prob, lp) - delta + rd_term,
            learned_weight,
            was_boosted,
        }
    }
}

pub(in crate::lm) fn cmp_bg_hit(
    a: &(f64, u32, crate::predict::Hit),
    b: &(f64, u32, crate::predict::Hit),
) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

pub(in crate::lm) fn top_k_sorted<T>(items: &mut Vec<T>, k: usize, mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) {
    if k > 0 && items.len() > k {
        items.select_nth_unstable_by(k - 1, &mut cmp);
        items.truncate(k);
    }
    items.sort_by(cmp);
}

pub(in crate::lm) fn newword_toneless_item<'a>(r_span: &[String], word: &'a str, wt: f64) -> TonelessItem<'a> {
    TonelessItem {
        pos: None,
        extra: false,
        pen: 0.0,
        sound: false,
        user: None,
        raised: false,
        word: crate::WordBuf::Borrowed(word),
        lp0: newword_score(wt),
        best: 0.0,
        r_span: r_span.to_vec(),
        range: 0..0,
    }
}
