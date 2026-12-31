// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0).
use super::scoring::FlypyCompEnv;
use crate::PER_KEY;
use crate::learn::{context_key, is_single, record_key};
use crate::lm::decode::{TonelessScoreEnv, newword_toneless_item, toneless_span_items, top_k_sorted};
use crate::lm::pow10;
use crate::predict::run::{RunScratch, Spot};
use std::collections::HashMap;

fn cmp_bg_spot(a: &(f64, u32, Spot), b: &(f64, u32, Spot)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

impl<'a> FlypyCompEnv<'a> {
    pub(super) fn scan_prefix_buckets(
        &self,
        prefixes: &[Vec<u32>],
        cap: usize,
        exact_trailing: bool,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        let mut pool: Vec<(f64, usize, crate::flypy::TonelessSourceId)> = Vec::new();
        for prefix in prefixes {
            for (bkey, sids) in self.tl.prefix_ranges(prefix) {
                if bkey.len() <= prefix.len() {
                    continue;
                }
                for &sid in sids {
                    if sid.is_colloq() && !self.colloq {
                        continue;
                    }
                    let range = self.base.source_range(sid);
                    if !range.is_empty() {
                        for p in range.take(4) {
                            pool.push((self.capped.cent(p).score, p, sid));
                        }
                    }
                }
            }
        }
        top_k_sorted(&mut pool, cap, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, p, sid) in pool {
            let r_span = self.base.source_reading(sid);
            let range = self.base.source_range(sid);
            let (ts, w) = self.score_lex_entry(p, r_span.clone(), range);
            self.upsert(
                map,
                crate::flypy::FlypyCompletion {
                    word: w,
                    span_len: r_span.len(),
                    reading: r_span,
                    score: ts.score,
                    learned_weight: ts.learned_weight,
                    learned_new: false,
                    exact_trailing,
                    is_lexicon_word: true,
                },
            );
        }
    }

    pub(super) fn collect_trailing_exact(
        &self,
        segs: &[crate::flypy::FlySeg],
        tail_key: char,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        let n = segs.len();
        let exact_combos = self.tl.span_trailing_exact_combos(segs, tail_key, self.fkb);
        let items = toneless_span_items(
            self.capped,
            exact_combos,
            segs,
            n + 1,
            self.scfg0.learner.map(|x| x.0),
            &[],
            &self.user.map_or_else(Vec::new, |u| u.with_tail(segs, tail_key, self.tl, self.fkb)),
            0,
            crate::fuzzy::DELTA_SOUND,
            self.colloq,
            Some(PER_KEY),
        );
        for it in &items {
            let ts = self.env0.score(it);
            if it.extra && !ts.was_boosted {
                continue;
            }
            self.upsert(
                map,
                crate::flypy::FlypyCompletion {
                    word: it.word.to_string(),
                    span_len: n + 1,
                    reading: it.r_span.clone(),
                    score: ts.score,
                    learned_weight: ts.learned_weight,
                    learned_new: false,
                    exact_trailing: true,
                    is_lexicon_word: true,
                },
            );
        }
        self.collect_new_words(segs, Some(tail_key), true, map);
    }

    pub(super) fn collect_tail_lexicon(
        &self,
        segs: &[crate::flypy::FlySeg],
        tail_key: char,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        let n = segs.len();
        if self.decoded.len() < 2 || self.tail_start == 0 || self.tail_start >= n {
            return;
        }
        let tail_segs = &segs[self.tail_start..];
        let tail_before = format!("{}{}", self.before, self.tail_prefix_text);
        let tail_hist_key = context_key(&tail_before);
        let tail_learn_ctx = record_key(tail_hist_key.clone(), None);
        let mut scfg_tail = self.scfg0;
        scfg_tail.hist_key = &tail_hist_key;
        scfg_tail.learn_ctx = &tail_learn_ctx;
        let env_tail =
            TonelessScoreEnv::from_ctx(self.capped, self.lm, self.scoring, self.tail_ctx, self.tail_tri, scfg_tail);

        let tail_combos = self.tl.span_trailing_exact_combos(tail_segs, tail_key, self.fkb);
        let tail_items = toneless_span_items(
            self.capped,
            tail_combos,
            tail_segs,
            tail_segs.len() + 1,
            self.scfg0.learner.map(|x| x.0),
            &[],
            &self.user.map_or_else(Vec::new, |u| u.with_tail(tail_segs, tail_key, self.tl, self.fkb)),
            0,
            crate::fuzzy::DELTA_SOUND,
            self.colloq,
            Some(PER_KEY),
        );
        let mut tail_cands = Vec::new();
        for it in &tail_items {
            let ts_tail = env_tail.score(it);
            let mut full_reading = self.tail_prefix_reading.clone();
            full_reading.extend(it.r_span.iter().cloned());
            let full_word = format!("{}{}", self.tail_prefix_text, it.word);
            let full_lw = self.env0.learned_weight(&full_reading, &full_word);
            if it.extra && !ts_tail.was_boosted && full_lw == 0.0 {
                continue;
            }
            tail_cands.push(crate::flypy::FlypyCompletion {
                word: full_word,
                span_len: full_reading.len(),
                reading: full_reading,
                score: self.tail_prefix_score + ts_tail.score,
                learned_weight: full_lw,
                learned_new: false,
                exact_trailing: true,
                is_lexicon_word: true,
            });
        }
        for &(reading_nw, word, wt) in self.new_words {
            if wt >= crate::learn::ACTIVE
                && self.tl.reading_matches_segs_and_tail(reading_nw, tail_segs, tail_key, self.fkb)
                && !self.base.has_with(reading_nw, word, self.colloq)
            {
                let ts_tail = env_tail.score(&newword_toneless_item(reading_nw, word, wt));
                let mut full_reading = self.tail_prefix_reading.clone();
                full_reading.extend(reading_nw.iter().cloned());
                let full_word = format!("{}{word}", self.tail_prefix_text);
                let full_lw = self.env0.learned_weight(&full_reading, &full_word);
                tail_cands.push(crate::flypy::FlypyCompletion {
                    word: full_word,
                    span_len: full_reading.len(),
                    reading: full_reading,
                    score: self.tail_prefix_score + ts_tail.score,
                    learned_weight: full_lw,
                    learned_new: false,
                    exact_trailing: true,
                    is_lexicon_word: true,
                });
            }
        }
        tail_cands.sort_by(crate::flypy::FlypyCompletion::cmp_rank);
        for c in tail_cands.into_iter().take(4) {
            self.upsert(map, c);
        }
    }

    pub(super) fn collect_bigram_continuations(
        &self,
        min_len: usize,
        max_len: usize,
        allowed_bodies: Option<&[u32]>,
        single_cap: usize,
        multi_cap: usize,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        if self.cur_ctx.idx.is_none() || (single_cap == 0 && multi_cap == 0) {
            return;
        }
        let scores = self.lm.scores(self.scoring, self.cur_ctx);
        let mut scratch = RunScratch::default();
        let mut single_hits = Vec::new();
        let mut multi_hits = Vec::new();
        let mut push_hit = |wid: u32, sc: f64, hit: Spot| {
            if hit.len == 1 {
                if single_cap > 0 {
                    single_hits.push((sc, wid, hit));
                }
            } else if multi_cap > 0 {
                multi_hits.push((sc, wid, hit));
            }
        };
        if let Some(bodies) = allowed_bodies {
            self.idx.seen_under(
                &scores,
                bodies,
                min_len..=max_len,
                |s| self.tl.syl_body(s),
                &mut scratch,
                |wid, _, sc, spot| push_hit(wid, sc, spot),
            );
        } else {
            const PREFILTER_CAP: usize = 512;
            let mut seen_top = Vec::with_capacity(PREFILTER_CAP * 2);
            let rank = |a: &(u32, u32), b: &(u32, u32)| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0));
            let mut floor = 0;
            for (wid, count) in scores.ctx.seen() {
                if wid < 2 || count <= floor {
                    continue;
                }
                seen_top.push((wid, count));
                if seen_top.len() == PREFILTER_CAP * 2 {
                    let (_, last, _) = seen_top.select_nth_unstable_by(PREFILTER_CAP - 1, rank);
                    // Equal counts later in the row lose the tie on the ascending word id.
                    floor = last.1;
                    seen_top.truncate(PREFILTER_CAP);
                }
            }
            if seen_top.len() > PREFILTER_CAP {
                seen_top.select_nth_unstable_by(PREFILTER_CAP - 1, rank);
                seen_top.truncate(PREFILTER_CAP);
            }
            for (wid, k) in seen_top {
                if let Some((sc, hit)) = self.idx.continuation(&scores, wid, k, &(min_len..=max_len), &mut scratch) {
                    push_hit(wid, sc, hit);
                }
            }
        }
        top_k_sorted(&mut single_hits, single_cap, cmp_bg_spot);
        top_k_sorted(&mut multi_hits, multi_cap, cmp_bg_spot);
        for (_, wid, spot) in single_hits.into_iter().chain(multi_hits) {
            let hit = self.idx.hit_of(&spot);
            let w_next = self.idx.hword(hit);
            let r_next = self.idx.reading_names(hit);
            let exact_trailing = allowed_bodies.is_some() && r_next.len() == 1;
            let comp = self.score_continuation(&w_next, &r_next, self.idx.hlp(hit), Some(wid), exact_trailing);
            self.upsert(map, comp);
        }
    }

    pub(super) fn collect_single_syl_ctx_recall(
        &self,
        first_bodies: &[u32],
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        if self.scfg0.hist_key == crate::learn::SENTINEL || self.env0.ctx.idx.is_none() {
            return;
        }
        let scores = self.lm.scores(self.scoring, self.env0.ctx);
        let mut ctx_hits = Vec::new();
        self.idx.seen_under(
            &scores,
            first_bodies,
            2..=self.base.max_len,
            |s| self.tl.syl_body(s),
            &mut RunScratch::default(),
            |wid, _, sc, hit| ctx_hits.push((sc, wid, hit)),
        );
        top_k_sorted(&mut ctx_hits, 16, cmp_bg_spot);
        for (_, _, spot) in ctx_hits {
            let hit = self.idx.hit_of(&spot);
            let w_next = self.idx.hword(hit);
            let r_next = self.idx.reading_names(hit);
            if let Some(rid) = self.base.find(&self.base.ids(&r_next)) {
                let range = self.base.range(rid);
                if let Some(p) = range.clone().find(|&p| self.capped.word_of(&self.capped.cent(p)) == w_next) {
                    let (ts, w) = self.score_lex_entry(p, r_next.clone(), range);
                    self.upsert(
                        map,
                        crate::flypy::FlypyCompletion {
                            word: w,
                            span_len: r_next.len(),
                            reading: r_next,
                            score: ts.score,
                            learned_weight: ts.learned_weight,
                            learned_new: false,
                            exact_trailing: false,
                            is_lexicon_word: true,
                        },
                    );
                }
            }
        }
    }

    pub(super) fn collect_new_words(
        &self,
        segs: &[crate::flypy::FlySeg],
        tail_key: Option<char>,
        exact_trailing: bool,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        for &(reading_nw, word, wt) in self.new_words {
            if wt < crate::learn::ACTIVE {
                continue;
            }
            let matched = if exact_trailing {
                tail_key.is_some_and(|tk| self.tl.reading_matches_segs_and_tail(reading_nw, segs, tk, self.fkb))
            } else {
                self.tl.reading_has_prefix_segs(reading_nw, segs, tail_key, self.fkb)
            };
            if matched && !self.base.has_with(reading_nw, word, self.colloq) {
                let ts = self.env0.score(&newword_toneless_item(reading_nw, word, wt));
                self.upsert(
                    map,
                    crate::flypy::FlypyCompletion {
                        word: word.to_string(),
                        span_len: reading_nw.len(),
                        reading: reading_nw.to_vec(),
                        score: ts.score,
                        learned_weight: ts.learned_weight,
                        learned_new: true,
                        exact_trailing,
                        is_lexicon_word: true,
                    },
                );
            }
        }
    }

    /// The longer words of the user that start with what was typed.
    pub(super) fn collect_user_words(
        &self,
        segs: &[crate::flypy::FlySeg],
        tail_key: Option<char>,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        for t in self.user.map_or_else(Vec::new, |u| u.longer(segs, tail_key, self.tl, self.fkb)) {
            let ts = match self.lexicon_entry(t.reading, t.word) {
                Some((p, range)) => self.score_lex_entry(p, t.reading.to_vec(), range).0,
                None => self.score_user_word(&t),
            };
            self.upsert(
                map,
                crate::flypy::FlypyCompletion {
                    word: t.word.to_string(),
                    span_len: t.reading.len(),
                    reading: t.reading.to_vec(),
                    score: ts.score,
                    learned_weight: ts.learned_weight,
                    learned_new: false,
                    exact_trailing: false,
                    is_lexicon_word: true,
                },
            );
        }
    }

    pub(super) fn recall_learned(
        &self,
        segs: &[crate::flypy::FlySeg],
        trailing_key: Option<char>,
        predict_on: bool,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
    ) {
        let Some((ln, today, _)) = self.scfg0.learner else { return };
        if ln.is_empty() {
            return;
        }
        let n = segs.len();
        let flat_decoded_reading: Vec<&str> =
            self.decoded.iter().flat_map(|d| d.reading.iter().map(String::as_str)).collect();
        let mut lw_cache: HashMap<&[String], Vec<(&str, f64)>> = HashMap::new();
        for r in ln.context_records(self.scfg0.learn_ctx) {
            if self.scfg0.hist_key == crate::learn::SENTINEL && is_single(&r.word) {
                continue;
            }
            if crate::learn::decayed(r, today) < crate::learn::ACTIVE {
                continue;
            }
            let matches_reading = match trailing_key {
                Some(tk) => {
                    self.tl.reading_matches_segs_and_tail(&r.reading, segs, tk, self.fkb)
                        || (predict_on && self.tl.reading_has_prefix_segs(&r.reading, segs, Some(tk), self.fkb))
                }
                None => predict_on && self.tl.reading_has_prefix_segs(&r.reading, segs, None, self.fkb),
            };
            if !matches_reading {
                continue;
            }
            let lw = lw_cache
                .entry(r.reading.as_slice())
                .or_insert_with(|| {
                    if (self.scfg0.hist_key == crate::learn::SENTINEL && !self.scfg0.allow_sstart_multi)
                        || !ln.has_reading(&r.reading)
                    {
                        Vec::new()
                    } else {
                        let (lv, ws) = ln.lookup(self.scfg0.learn_ctx, &r.reading, today);
                        if lv == crate::learn::Level::Global { Vec::new() } else { ws }
                    }
                })
                .iter()
                .find(|(w, _)| *w == r.word)
                .map_or(0.0, |&(_, wt)| wt);
            if lw <= 0.0 || map.get(&r.word).is_some_and(|e| e.learned_weight >= lw) {
                continue;
            }
            let exact_tr = trailing_key.is_some() && r.reading.len() == n + 1;
            let entry = self.lexicon_entry(&r.reading, &r.word);
            let mut inserted = entry.is_some();
            if let Some((p, range)) = entry {
                let (ts, _) = self.score_lex_entry(p, r.reading.clone(), range);
                self.upsert(
                    map,
                    crate::flypy::FlypyCompletion {
                        word: r.word.clone(),
                        span_len: r.reading.len(),
                        reading: r.reading.clone(),
                        score: ts.score,
                        learned_weight: lw,
                        learned_new: false,
                        exact_trailing: exact_tr,
                        is_lexicon_word: true,
                    },
                );
            }
            if !inserted
                && r.word.starts_with(&self.decoded_text)
                && r.reading.len() > n
                && r.reading[..n].iter().map(String::as_str).eq(flat_decoded_reading.iter().copied())
            {
                let w_next = &r.word[self.decoded_text.len()..];
                let r_next = &r.reading[n..];
                if let Some((lp, _)) = self.capped.best_lp_delta_with(r_next, w_next, self.colloq) {
                    let wid = self.capped.model_id(self.lm, w_next);
                    let mut comp = self.score_continuation(w_next, r_next, lp, wid, exact_tr);
                    comp.learned_weight = lw;
                    self.upsert(map, comp);
                    inserted = true;
                }
            }
            if !inserted
                && self.decoded.len() >= 2
                && self.tail_start > 0
                && self.tail_start < n
                && r.word.starts_with(&self.tail_prefix_text)
                && r.reading.len() > self.tail_start
                && r.reading[..self.tail_start]
                    .iter()
                    .map(String::as_str)
                    .eq(self.tail_prefix_reading.iter().map(String::as_str))
            {
                let w_tail = &r.word[self.tail_prefix_text.len()..];
                let r_tail = &r.reading[self.tail_start..];
                if let Some((lp, delta)) = self.capped.best_lp_delta_with(r_tail, w_tail, self.colloq) {
                    let wid = self.capped.model_id(self.lm, w_tail);
                    let prob = self.lm.prob_tri(self.scoring, self.tail_tri, self.tail_ctx, wid, pow10(lp));
                    let rd_term = match (self.scfg0.reading, r_tail.len()) {
                        (Some(rd), 1) => rd.term(self.base, &r_tail[0], w_tail),
                        _ => 0.0,
                    };
                    let tail_sc = self.lm.decode_word_term(self.scoring.lam, prob, lp)
                        - (if self.scfg0.demote { delta } else { 0.0 })
                        + rd_term;
                    self.upsert(
                        map,
                        crate::flypy::FlypyCompletion {
                            word: r.word.clone(),
                            span_len: r.reading.len(),
                            reading: r.reading.clone(),
                            score: self.tail_prefix_score + tail_sc,
                            learned_weight: lw,
                            learned_new: false,
                            exact_trailing: exact_tr,
                            is_lexicon_word: true,
                        },
                    );
                }
            }
        }
    }
}
