use crate::lm::decode::{TonelessItem, TonelessScore, TonelessScoreCfg, TonelessScoreEnv, history};
use crate::lm::{CappedLexicon, Ctx, Lm, Profile, Scoring, pow10};
use crate::trigram::{TriCtx, TriMemo};
use crate::user_words::{Typed, User};
use std::collections::HashMap;

pub(super) struct FlypyCompEnv<'a> {
    pub(super) capped: &'a CappedLexicon,
    pub(super) base: &'a crate::Lexicon,
    pub(super) tl: &'a crate::flypy::TonelessIndex,
    pub(super) fkb: &'a crate::flypy::FirstKeyBodies,
    pub(super) idx: &'a crate::predict::Index,
    pub(super) lm: &'a Lm,
    pub(super) scoring: Scoring,
    pub(super) before: &'a str,
    pub(super) colloq: bool,
    pub(super) decoded: &'a [crate::flypy::FlypyDecodedSlice<'a>],
    pub(super) decoded_text: String,
    pub(super) new_words: &'a [(&'a [String], &'a str, f64)],
    pub(super) user: Option<User<'a>>,
    pub(super) scfg0: TonelessScoreCfg<'a>,
    pub(super) env0: TonelessScoreEnv<'a>,
    pub(super) cur_ctx: Ctx,
    pub(super) cur_tri: Option<TriCtx>,
    pub(super) decoded_prefix_score: f64,
    pub(super) tail_ctx: Ctx,
    pub(super) tail_tri: Option<TriCtx>,
    pub(super) tail_prefix_score: f64,
    pub(super) tail_start: usize,
    pub(super) tail_prefix_text: String,
    pub(super) tail_prefix_reading: Vec<String>,
}

impl<'a> FlypyCompEnv<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        capped: &'a CappedLexicon,
        fkb: &'a crate::flypy::FirstKeyBodies,
        lm: &'a Lm,
        profile: Profile,
        before: &'a str,
        hist_key: &str,
        scfg0: TonelessScoreCfg<'a>,
        decoded: &'a [crate::flypy::FlypyDecodedSlice<'a>],
        decoded_text: String,
        colloq: bool,
        new_words: &'a [(&'a [String], &'a str, f64)],
        user: Option<User<'a>>,
    ) -> Self {
        let base = &*capped.base;
        let tl = base.toneless();
        let idx = capped.predict_index(lm);
        let scoring = lm.scoring(profile);
        let lam = scoring.lam;
        let start = if hist_key == crate::learn::SENTINEL { "" } else { hist_key };
        let hist = history(start, lm);
        let mut memo = TriMemo::default();

        let start_id = capped.model_id(lm, hist);
        let mut prev_id = (hist == "<s>").then_some(start_id).flatten();
        let mut last_id = start_id;
        let mut cur_ctx = lm.ctx_of(last_id);
        let mut cur_tri = lm.tri_of(scoring, prev_id, last_id, &mut memo);
        let mut tail_ctx = cur_ctx;
        let mut tail_tri = cur_tri;
        let mut running = 0.0;
        let mut tail_prefix_score = 0.0;
        let k_words = decoded.len();
        for (i, d) in decoded.iter().enumerate() {
            if i + 1 == k_words {
                tail_ctx = cur_ctx;
                tail_tri = cur_tri;
                tail_prefix_score = running;
            }
            let wid = capped.model_id(lm, d.word);
            let prob = lm.prob_tri(scoring, cur_tri, cur_ctx, wid, pow10(d.lp));
            let rd_term = match (scfg0.reading, d.reading.len()) {
                (Some(rd), 1) => rd.term(base, &d.reading[0], d.word),
                _ => 0.0,
            };
            running += lm.decode_word_term(lam, prob, d.lp) - d.delta + rd_term;
            prev_id = last_id;
            last_id = wid;
            cur_ctx = lm.ctx_of(last_id);
            cur_tri = lm.tri_of(scoring, prev_id, last_id, &mut memo);
        }

        let env0 = TonelessScoreEnv::new(capped, lm, scoring, before, scfg0, &mut memo);
        let n_dec: usize = decoded.iter().map(|d| d.span_len).sum();
        let (tail_start, tail_prefix_text, tail_prefix_reading) = if k_words >= 2 {
            let last_span = decoded[k_words - 1].span_len;
            (
                n_dec.saturating_sub(last_span),
                decoded[..k_words - 1].iter().map(|d| d.word).collect(),
                decoded[..k_words - 1].iter().flat_map(|d| d.reading.iter().cloned()).collect(),
            )
        } else {
            (n_dec, String::new(), Vec::new())
        };

        Self {
            capped,
            base,
            tl,
            fkb,
            idx,
            lm,
            scoring,
            before,
            colloq,
            decoded,
            decoded_text,
            new_words,
            user,
            scfg0,
            env0,
            cur_ctx,
            cur_tri,
            decoded_prefix_score: running,
            tail_ctx,
            tail_tri,
            tail_prefix_score,
            tail_start,
            tail_prefix_text,
            tail_prefix_reading,
        }
    }

    pub(super) fn upsert(
        &self,
        map: &mut HashMap<String, crate::flypy::FlypyCompletion>,
        item: crate::flypy::FlypyCompletion,
    ) {
        if item.word == self.decoded_text || item.word.is_empty() {
            return;
        }
        match map.get_mut(&item.word) {
            Some(existing) => {
                existing.exact_trailing |= item.exact_trailing;
                if item.learned_weight > existing.learned_weight {
                    existing.learned_weight = item.learned_weight;
                }
                let replace_meta = (item.is_lexicon_word && !existing.is_lexicon_word)
                    || (item.is_lexicon_word == existing.is_lexicon_word && item.score > existing.score);
                if replace_meta {
                    existing.span_len = item.span_len;
                    existing.reading = item.reading;
                    existing.score = item.score;
                    existing.learned_new = item.learned_new;
                    existing.is_lexicon_word = item.is_lexicon_word;
                }
            }
            None => {
                map.insert(item.word.clone(), item);
            }
        }
    }

    pub(super) fn boost_delta_of(&self, r_next: &[String], w_next: &str) -> f64 {
        let Some((pos, v)) = self.scfg0.boost else { return 0.0 };
        let Some(rid) = self.base.find(&self.base.ids(r_next)) else { return 0.0 };
        let range = self.base.range(rid);
        let start = pos.partition_point(|&p| p < range.start);
        for &p in pos[start..].iter().take_while(|&&p| p < range.end) {
            if self.capped.word_of(&self.capped.cent(p)) == w_next {
                return v;
            }
        }
        0.0
    }

    pub(super) fn score_lex_entry(
        &self,
        pos: usize,
        r_span: Vec<String>,
        range: std::ops::Range<usize>,
    ) -> (TonelessScore, String) {
        let e = self.capped.cent(pos);
        let w = self.capped.word_of(&e).to_string();
        let r_best = self.capped.cent(range.start).score;
        let own = self.user.filter(|u| u.words.has(&r_span, &w)).map(|u| u.score_of(&r_span, &w));
        let raised = own.filter(|&lp| self.capped.best_lp_with(&r_span, &w, self.colloq).is_none_or(|row| lp > row));
        // The base of a pick is the one of the decoder, or the word would score less as a completion than typed in full.
        let user_best = self.user.and_then(|u| u.best(&r_span));
        let sc = self.env0.score(&TonelessItem {
            pos: Some(pos),
            extra: false,
            pen: 0.0,
            sound: false,
            user: own.map(|_| 0),
            raised: raised.is_some(),
            word: crate::WordBuf::Borrowed(&w),
            lp0: raised.unwrap_or(e.score),
            best: user_best.map_or(r_best, |u| r_best.max(u)),
            r_span,
            range,
        });
        (sc, w)
    }

    /// A word of the user that the lexicon lacks.
    pub(super) fn score_user_word(&self, typed: &Typed<'_>) -> TonelessScore {
        self.env0.score(&TonelessItem {
            pos: None,
            extra: false,
            pen: 0.0,
            sound: false,
            user: Some(typed.at),
            raised: false,
            word: crate::WordBuf::Borrowed(typed.word),
            lp0: typed.score,
            best: self.user.and_then(|u| u.best(typed.reading)).unwrap_or(typed.score),
            r_span: typed.reading.to_vec(),
            range: 0..0,
        })
    }

    /// Where the lexicon has `word` under `reading`: in its own entries, or in the colloquial ones when they count.
    pub(super) fn lexicon_entry(&self, reading: &[String], word: &str) -> Option<(usize, std::ops::Range<usize>)> {
        let main_range = self.base.find(&self.base.ids(reading)).map(|rid| self.base.range(rid));
        let colloq_range = self.base.colloq_range(reading).filter(|_| self.colloq);
        main_range.into_iter().chain(colloq_range).find_map(|range| {
            let p = range.clone().find(|&p| self.capped.word_of(&self.capped.cent(p)) == word)?;
            Some((p, range))
        })
    }

    pub(super) fn score_continuation(
        &self,
        w_next: &str,
        r_next: &[String],
        hit_lp: f64,
        wid: Option<u32>,
        exact_trailing: bool,
    ) -> crate::flypy::FlypyCompletion {
        let entry = if self.scfg0.demote { self.capped.best_entry_with(r_next, w_next, self.colloq) } else { None };
        let (lp, delta) = entry.map_or((hit_lp, 0.0), |(_, lp, delta)| (lp, delta));
        let d = delta - self.boost_delta_of(r_next, w_next);
        let prob = self.lm.prob_tri(self.scoring, self.cur_tri, self.cur_ctx, wid, pow10(lp));
        let rd_term = match (self.scfg0.reading, r_next.len(), entry) {
            (Some(rd), 1, Some((p, _, _))) => self.capped.term_at(rd, p, &r_next[0], w_next),
            (Some(rd), 1, None) => rd.term(self.base, &r_next[0], w_next),
            _ => 0.0,
        };
        let total_score =
            self.decoded_prefix_score + self.lm.decode_word_term(self.scoring.lam, prob, lp) - d + rd_term;
        let full_word = format!("{}{w_next}", self.decoded_text);
        let mut full_reading: Vec<String> = self.decoded.iter().flat_map(|x| x.reading.iter().cloned()).collect();
        full_reading.extend(r_next.iter().cloned());
        let lw = self.env0.learned_weight(&full_reading, &full_word);
        crate::flypy::FlypyCompletion {
            word: full_word,
            span_len: full_reading.len(),
            reading: full_reading,
            score: total_score,
            learned_weight: lw,
            learned_new: false,
            exact_trailing,
            is_lexicon_word: false,
        }
    }
}
