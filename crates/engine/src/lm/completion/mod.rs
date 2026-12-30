mod scoring;
mod search;

use crate::learn::{Learner, NEWWORD_MAX, context_key, record_key};
use crate::lm::decode::{TonelessScoreCfg, TonelessScoreEnv, toneless_span_items};
use crate::lm::{CappedLexicon, Lm, Profile};
use crate::trigram::TriMemo;
use crate::user_words::User;
use scoring::FlypyCompEnv;
use std::collections::{HashMap, HashSet};

impl CappedLexicon {
    /// LM-ranked candidate items for Double Pinyin prefix spans (`l = n..=1`), or single-key incomplete candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn toneless_candidates(
        &self,
        segs: &[crate::flypy::FlySeg],
        incomplete_key: Option<char>,
        fkb: &crate::flypy::FirstKeyBodies,
        lm: &Lm,
        profile: Profile,
        before: &str,
        learner: Option<(&Learner, i64, f64)>,
        demote: bool,
        fuzzy: u32,
        delta_sound: f64,
        colloq: bool,
        new_words: &[(&[String], &str, f64)],
        user: Option<User<'_>>,
    ) -> Vec<crate::flypy::TonelessCand> {
        let base = &*self.base;
        let tl = base.toneless();
        let scoring = lm.scoring(profile);
        let boost = self.boost_now();
        let reading =
            self.reading.as_deref().filter(|_| self.reading_active.load(std::sync::atomic::Ordering::Relaxed));
        let hist_key = context_key(before);
        let mut memo = TriMemo::default();
        let scfg = TonelessScoreCfg {
            boost,
            reading,
            learner,
            hist_key: &hist_key,
            learn_ctx: &hist_key,
            demote,
            allow_sstart_multi: false,
        };
        let env = TonelessScoreEnv::new(self, lm, scoring, before, scfg, &mut memo);

        let mut out = Vec::new();
        let mut seen: HashSet<(String, usize)> = HashSet::new();

        if let Some(key) = incomplete_key {
            let combos: Vec<Vec<u32>> = fkb.get(key).iter().map(|&id| vec![id]).collect();
            let items = toneless_span_items(self, combos, &[], 1, None, &[], &[], 0, delta_sound, colloq, None);
            let mut scored: Vec<(crate::flypy::TonelessCand, bool)> = items
                .iter()
                .map(|it| {
                    let sc = env.score(it).score;
                    (
                        crate::flypy::TonelessCand {
                            word: it.word.to_string(),
                            span_len: 1,
                            reading: it.r_span.clone(),
                            score: sc,
                            learned_new: false,
                        },
                        it.sound,
                    )
                })
                .collect();
            scored.sort_by(|a, b| b.0.score.total_cmp(&a.0.score));
            for (c, _) in scored {
                if seen.insert((c.word.clone(), c.span_len)) {
                    out.push(c);
                }
            }
            return out;
        }

        let n = segs.len();
        let max_span = tl.max_len(colloq).max(NEWWORD_MAX).max(user.map_or(0, |u| u.words.max_len())).min(n);
        for l in (1..=max_span).rev() {
            let span_segs = &segs[..l];
            let items = toneless_span_items(
                self,
                tl.span_body_combos(span_segs),
                span_segs,
                l,
                learner.map(|x| x.0),
                new_words,
                &user.map_or_else(Vec::new, |u| u.listed(span_segs)),
                fuzzy,
                delta_sound,
                colloq,
                None,
            );
            if items.is_empty() {
                continue;
            }
            let mut scored: Vec<(crate::flypy::TonelessCand, bool)> = items
                .iter()
                .map(|it| {
                    let sc = env.score(it).score;
                    (
                        crate::flypy::TonelessCand {
                            word: it.word.to_string(),
                            span_len: l,
                            reading: it.r_span.clone(),
                            score: sc,
                            learned_new: it.pos.is_none() && it.user.is_none(),
                        },
                        it.sound,
                    )
                })
                .collect();
            // Exact items sorted first, fuzzy-sound rescue items after exact items (within same span).
            scored.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.score.total_cmp(&a.0.score)));
            for (c, _) in scored {
                if seen.insert((c.word.clone(), c.span_len)) {
                    out.push(c);
                }
            }
        }
        out
    }

    /// Computes trailing-key (`trailing_key == Some(_)`) and phrase-prefix (`predict_on == true`)
    /// completions for Double Pinyin (`Layout::Flypy`).
    #[allow(clippy::too_many_arguments)]
    pub fn flypy_completions(
        &self,
        segs: &[crate::flypy::FlySeg],
        trailing_key: Option<char>,
        fkb: &crate::flypy::FirstKeyBodies,
        decoded: &[crate::flypy::FlypyDecodedSlice<'_>],
        lm: &Lm,
        profile: Profile,
        before: &str,
        learner: Option<(&Learner, i64, f64)>,
        demote: bool,
        colloq: bool,
        new_words: &[(&[String], &str, f64)],
        user: Option<User<'_>>,
        predict_on: bool,
    ) -> Vec<crate::flypy::FlypyCompletion> {
        let n = segs.len();
        if n == 0
            || decoded.is_empty()
            || decoded.iter().any(|d| d.reading.is_empty())
            || (trailing_key.is_none() && !predict_on)
        {
            return Vec::new();
        }
        let decoded_text: String = decoded.iter().map(|d| d.word).collect();
        if decoded_text.is_empty() {
            return Vec::new();
        }

        let hist_key = context_key(before);
        let learn_ctx = record_key(hist_key.clone(), None);
        let boost = self.boost_now();
        let reading =
            self.reading.as_deref().filter(|_| self.reading_active.load(std::sync::atomic::Ordering::Relaxed));
        let scfg0 = TonelessScoreCfg {
            boost,
            reading,
            learner,
            hist_key: &hist_key,
            learn_ctx: &learn_ctx,
            demote,
            allow_sstart_multi: true,
        };
        let env = FlypyCompEnv::new(
            self,
            fkb,
            lm,
            profile,
            before,
            &hist_key,
            scfg0,
            decoded,
            decoded_text,
            colloq,
            new_words,
            user,
        );
        let mut by_word: HashMap<String, crate::flypy::FlypyCompletion> = HashMap::new();

        if let Some(tail_key) = trailing_key {
            env.collect_trailing_exact(segs, tail_key, &mut by_word);
            env.collect_tail_lexicon(segs, tail_key, &mut by_word);
            let tail_bodies = env.fkb.get(tail_key);
            if !tail_bodies.is_empty() {
                let max_next_len = if predict_on && n <= 6 { (8 - n).max(1) } else { 1 };
                env.collect_bigram_continuations(1, max_next_len, Some(tail_bodies), 16, 12, &mut by_word);
            }
            if predict_on {
                let pcombos = env.tl.span_trailing_prefix_combos(segs, tail_key, env.fkb);
                env.scan_prefix_buckets(&pcombos, 32, false, &mut by_word);
                env.collect_new_words(segs, Some(tail_key), false, &mut by_word);
                env.collect_user_words(segs, Some(tail_key), &mut by_word);
            }
        } else {
            let pcombos = env.tl.span_prefix_combos(segs);
            env.scan_prefix_buckets(&pcombos, 64, false, &mut by_word);
            if n == 1 && !pcombos.is_empty() {
                let mut first_bodies: Vec<u32> = pcombos.iter().filter_map(|c| c.first().copied()).collect();
                first_bodies.sort_unstable();
                first_bodies.dedup();
                env.collect_single_syl_ctx_recall(&first_bodies, &mut by_word);
            }
            env.collect_new_words(segs, None, false, &mut by_word);
            env.collect_user_words(segs, None, &mut by_word);
            if n <= 4 {
                let max_next_len = (6 - n).max(2);
                env.collect_bigram_continuations(2, max_next_len, None, 0, 8, &mut by_word);
            }
        }

        env.recall_learned(segs, trailing_key, predict_on, &mut by_word);
        by_word.into_values().collect()
    }
}
