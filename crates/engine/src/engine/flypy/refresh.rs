use super::state::{FlypyCandMeta, FlypyCandView, FlypyDecodedWord, trailing_completion_key};
use crate::assets::stretch_broken_curated;
use crate::colloquial;
use crate::engine::candidates::Cands;
use crate::engine::composition::PathWord;
use crate::engine::jobs::{RerankJob, Stretch, Swap, pool_lists, sinit_b_toneless, sinit_swap_toneless, touches};
use crate::engine::user_words::{keeps, placed_of_toneless, used};
use crate::engine::{Engine, EngineError, Output};
use crate::learn::{SENTINEL, context_key, last_chars};
use crate::lm::{
    End, Learn, ScoredToneless, Sinit, decode_segment_toneless, decode_segment_toneless_cached, history,
    rerank_pool_among, toneless_to_scored,
};
use crate::tinylm::TOPK;
use crate::{BEAM_S1, decode_beam_toneless};
use std::collections::HashSet;

impl Engine {
    pub(in crate::engine) fn refresh_flypy(&mut self) -> Result<(), EngineError> {
        self.refresh_flypy_inner(false)
    }

    pub(in crate::engine) fn refresh_flypy_preserving_selection(&mut self) -> Result<Output, EngineError> {
        let prev =
            self.cands.as_ref().and_then(|c| c.list.get(c.sel).cloned().map(|item| (item, c.expanded, c.top, c.first)));
        if let Err(e) = self.refresh_flypy() {
            self.clear_all();
            return Err(e);
        }
        if let (Some((prev_item, expanded, top, first)), Some(mut next)) = (prev, self.cands.take()) {
            if let Some(pos) = next.list.iter().position(|item| item == &prev_item) {
                next.sel = pos;
                next.expanded = expanded;
                next.top = top;
                next.first = first;
            }
            self.cands = Some(next.reclamped());
        }
        self.handled()
    }

    pub(in crate::engine) fn refresh_flypy_inner(&mut self, preserve_open_cands: bool) -> Result<(), EngineError> {
        // When an in-place settings change recalculates while the user moved or expanded the
        // candidate list, keep the open list and highlight intact so host/TIP UI does not desync.
        if preserve_open_cands && self.cands.as_ref().is_some_and(|c| c.sel != 0 || c.first != 0 || c.expanded) {
            self.invalidate();
            return Ok(());
        }
        self.invalidate();
        self.decodes += 1;
        self.path.clear();
        self.unigram_spans.clear();
        self.flypy.decoded.clear();
        self.flypy.promoted_mixed = None;
        self.flypy.trailing_raw.clear();
        self.flypy.preedit_unconfirmed.clear();
        self.flypy.cand_meta.clear();
        self.flypy.rerank_readings.clear();
        self.cands = None;
        self.flypy_restore_last_en_own();

        if self.flypy.raw_buf.is_empty() {
            return Ok(());
        }

        let segs = crate::flypy::segment_with(&self.shuangpin_scheme, &self.flypy.raw_buf);
        let n = crate::flypy::valid_prefix_len(&segs);
        let decode_n = self.flypy_trailing_en_split(&segs, n).unwrap_or(n);

        let incomplete_key = if n == 0 && segs.len() == 1 {
            let fkb = self.flypy_first_key_bodies();
            trailing_completion_key(&segs[0], &fkb)
        } else {
            None
        };

        let fuzzy = self.effective_fuzzy();
        let colloq = self.colloq_on();
        let today = if self.learning_read && !self.learner.is_empty() { self.today() } else { 0 };
        let mixed_table = self.mixed.clone();
        let mixed_en = self.flypy_mixed_english();
        let mut decoded_text = String::new();
        let mut consumed_segs = 0usize;

        if n == 0 {
            self.flypy_cache.clear();
        }
        if n > 0 {
            if let Some(st) = self.lm.clone() {
                let before_confirmed = format!("{}{}", self.left, self.flypy.confirmed_text());
                let cfg = st.lm.scoring(self.profile);
                let ctx_k = context_key(&before_confirmed);
                let prev = if ctx_k == crate::learn::SENTINEL { "<s>" } else { history(&ctx_k, &st.lm) };
                let user = used(&self.user_words);
                let learner = if self.learning_read { &self.learner } else { &self.no_learner };
                let learn = (!learner.is_empty() || user.is_some()).then_some(Learn {
                    learner,
                    before: &before_confirmed,
                    after: None,
                    today,
                    eps_global: self.eps_global,
                    sinit: Sinit::Off,
                    user,
                });
                let mut decoded_n = decode_n;
                let mut best_opt = None;
                let mut winning_mixed: Vec<(usize, &str, &[String])> = Vec::new();
                while decoded_n > 0 {
                    let mixed_rows: Vec<(usize, &str, &[String])> = mixed_table
                        .as_ref()
                        .zip(mixed_en.as_deref())
                        .map(|(table, en)| {
                            table
                                .match_toneless(en, &segs[..decoded_n], false)
                                .into_iter()
                                .filter(|m| {
                                    st.capped.best_lp_delta(m.reading, m.han_part).is_some()
                                        || m.han_part.chars().zip(m.reading.iter()).all(|(c, s)| {
                                            self.lex.has(std::slice::from_ref(s), c.encode_utf8(&mut [0; 4]))
                                        })
                                })
                                .map(|m| (m.syl_count, m.han_part, m.reading))
                                .collect()
                        })
                        .unwrap_or_default();
                    let mixed_edges = (!mixed_rows.is_empty()).then_some((mixed_rows.as_slice(), self.mixed_bonus));
                    match decode_segment_toneless_cached(
                        &st.capped,
                        &segs[..decoded_n],
                        &st.lm,
                        cfg,
                        prev,
                        End::Eos,
                        BEAM_S1,
                        learn.as_ref(),
                        self.demote,
                        fuzzy,
                        crate::fuzzy::DELTA_SOUND,
                        self.recur_on.then_some(&self.recur),
                        self.recur_gen,
                        self.shuangpin_scheme.generation(),
                        colloq,
                        mixed_edges,
                        &mut self.flypy_cache,
                    ) {
                        Ok(b) => {
                            best_opt = Some(b);
                            winning_mixed = mixed_rows;
                            break;
                        }
                        Err(crate::Error::NoPath { .. }) => {
                            decoded_n -= 1;
                        }
                        Err(_) => return Err(EngineError::Internal),
                    }
                }

                if let Some(mut best) = best_opt {
                    consumed_segs = decoded_n;
                    for ((w, lp, delta, l, _, sinit, mixed), r_span) in &best[0].1 {
                        decoded_text.push_str(w);
                        self.path.push(PathWord {
                            word: (*w).to_string(),
                            lp: *lp,
                            sinit: sinit.is_some(),
                            is_punct: false,
                            delta: *delta,
                            syllables: *l,
                            mixed: *mixed,
                        });
                        self.flypy.decoded.push(FlypyDecodedWord {
                            word: (*w).to_string(),
                            span_len: *l,
                            reading: r_span.clone(),
                            is_mixed: *mixed,
                        });
                    }
                    Self::flypy_sync_mixed_casing_parts(
                        self.english,
                        self.mixed.as_deref(),
                        &self.flypy.decoded,
                        &mut self.flypy.confirmed,
                    );
                    let confirmed = self.flypy.confirmed_text();
                    let before_confirmed_synced = format!("{}{confirmed}", self.left);

                    // Semantic rerank job for free Flypy segments (`decoded_n >= 2`).
                    if self.jobs_on()
                        && decoded_n >= 2
                        && best.len() >= 2
                        && let Some(model) = &self.tinylm
                    {
                        let scored = toneless_to_scored(&best);
                        let own = if user.is_some() {
                            self.own_words(placed_of_toneless(&best[0].1), &[])
                        } else {
                            Vec::new()
                        };
                        let pool = rerank_pool_among(&scored, TOPK, |i| keeps(&own, || placed_of_toneless(&best[i].1)));
                        self.fuzzy_skips += usize::from(pool.is_none());
                        let pool = pool.filter(|p| p.len() >= 2);
                        let guarded = pool.is_some()
                            && self.learn_guard
                            && best[0].1.iter().any(|((w, lp, .., mixed), r_span)| {
                                let row = st.capped.best_lp_with(r_span, w, colloq);
                                !*mixed
                                    && !r_span.iter().any(|s| !self.lex.has_syllable(s))
                                    && self.untaught_lp(r_span, w, row, today).is_none_or(|b| *lp > b)
                            });
                        self.guard_skips += usize::from(guarded);
                        if let Some(mut pool) = pool.filter(|_| !guarded) {
                            let (sinit_layer, sinit_chars) =
                                self.sinit_chars_flypy(&segs[..decoded_n], &before_confirmed_synced, today);
                            if let (Some(ln), false) = (learn.as_ref(), sinit_chars.is_empty()) {
                                self.sinit.stretches += 1;
                                let lift = Learn { sinit: Sinit::Lift, ..*ln };
                                let lifted_mixed =
                                    (!winning_mixed.is_empty()).then_some((winning_mixed.as_slice(), self.mixed_bonus));
                                let mut lifted = decode_segment_toneless(
                                    &st.capped,
                                    &segs[..decoded_n],
                                    &st.lm,
                                    cfg,
                                    prev,
                                    End::Eos,
                                    BEAM_S1,
                                    Some(&lift),
                                    self.demote,
                                    fuzzy,
                                    crate::fuzzy::DELTA_SOUND,
                                    self.recur_on.then_some(&self.recur),
                                    colloq,
                                    lifted_mixed,
                                )
                                .map_err(|_| EngineError::Internal)?;
                                lifted.retain(|p| keeps(&own, || placed_of_toneless(&p.1)));
                                match sinit_swap_toneless(&mut best, &lifted, &mut pool, &sinit_chars) {
                                    Swap::Missing => self.sinit.missing += 1,
                                    Swap::In => self.sinit.swaps += 1,
                                    Swap::Kept => {}
                                }
                            }
                            let top_toneless: Vec<&ScoredToneless<'_>> = pool.iter().map(|&i| &best[i]).collect();
                            let texts: Vec<String> = top_toneless
                                .iter()
                                .map(|(_, ws)| ws.iter().map(|((w, ..), _)| w.as_str()).collect())
                                .collect();
                            let cands_ref: Vec<&str> = texts.iter().map(String::as_str).collect();
                            let ng: Vec<f64> = top_toneless.iter().map(|(sc, _)| *sc).collect();
                            let best0_syls: Vec<String> =
                                best[0].1.iter().flat_map(|(_, r)| r.iter().cloned()).collect();
                            let best0_t3 = crate::tone3::positions(&best0_syls, &self.lex, false);
                            let used = || {
                                self.lex.path_readings(
                                    &best0_syls,
                                    best[0].1.iter().map(|((w, _, _, l, ..), _)| (w.as_str(), *l)),
                                    &best0_t3,
                                )
                            };
                            let pool_recur = self.pool_recur_on && self.recur_on && !self.recur.is_empty();
                            let taken = best[0]
                                .1
                                .first()
                                .filter(|((_, _, _, _, _, _, mixed), _)| *mixed)
                                .map(|((w, ..), _)| w.as_str());
                            let alone = decoded_n == segs.len() && !touches(confirmed.trim_end().chars().last());
                            let (masked, bonus, order) = pool_lists(
                                &cands_ref,
                                &ng,
                                used,
                                (&self.lex.manual, alone),
                                pool_recur.then_some(&self.recur),
                                taken,
                            );
                            self.flypy.rerank_readings = top_toneless
                                .iter()
                                .map(|(_, ws)| {
                                    ws.iter()
                                        .map(|((w, _, _, l, .., mixed), r)| (w.to_string(), *l, r.clone(), *mixed))
                                        .collect()
                                })
                                .collect();
                            let paths = top_toneless
                                .iter()
                                .map(|(_, ws)| {
                                    ws.iter()
                                        .map(|((w, lp, delta, l, _, sinit, mixed), _)| {
                                            (w.to_string(), *lp, *delta, *l, sinit.is_some(), *mixed)
                                        })
                                        .collect()
                                })
                                .collect();
                            let raw_left = if model.left_len().is_some() {
                                format!("{}{confirmed}", self.left_full)
                            } else {
                                before_confirmed_synced
                            };
                            let job_left = match model.left_len() {
                                Some(l) => last_chars(&raw_left, l),
                                None => {
                                    let ck = context_key(&raw_left);
                                    if ck == SENTINEL { String::new() } else { ck }
                                }
                            };
                            let params = model.params(self.profile, self.rerank_level);
                            let colloquial =
                                self.colloquial.clone().filter(|_| colloquial::applies(self.profile, model));
                            let b = top_toneless.iter().map(|(_, ws)| sinit_b_toneless(ws, &sinit_chars)).collect();
                            let word_paths: Vec<Vec<&str>> = top_toneless
                                .iter()
                                .map(|(_, ws)| ws.iter().map(|((w, ..), _)| w.as_str()).collect())
                                .collect();
                            let broken_curated = stretch_broken_curated(&word_paths, &order, &st.capped);
                            let stretches = vec![Stretch {
                                at: 0,
                                paths,
                                ng,
                                bonus,
                                order,
                                masked,
                                broken_curated,
                                b,
                                layer: sinit_layer,
                                shown: 0,
                                gap: String::new(),
                                omit_eos: !winning_mixed.is_empty(),
                            }];
                            self.rerank_job = Some(RerankJob {
                                generation: self.generation,
                                model: model.clone(),
                                params,
                                colloquial,
                                level: self.rerank_level,
                                eps_sinit: self.eps_sinit,
                                external_left_bytes: job_left.len().saturating_sub(confirmed.len()),
                                left: job_left,
                                stretches,
                                pending: crate::tinylm::RerankPending::new(model),
                            });
                        }
                    }

                    let view = FlypyCandView {
                        vertical: self.cand_vertical,
                        ms: self.key_scheme == 1,
                        win_expand: self.vertical_expand,
                    };
                    let zh_words: Vec<(&str, f64)> =
                        best[0].1.iter().map(|((w, lp, ..), _)| (w.as_str(), *lp)).collect();
                    let zh_lm_lp = st.lm.path_lp(&st.capped, cfg, prev, &zh_words);
                    let promo = self.rebuild_flypy_cands(&segs, decoded_n, &decoded_text, Some((prev, zh_lm_lp)), view);
                    if let Some((word, new_consumed)) = self.flypy_apply_cand_promo(promo, segs.len()) {
                        self.invalidate();
                        decoded_text = word;
                        consumed_segs = new_consumed;
                    }
                }
            } else {
                let mut decoded_n = decode_n;
                let mut best_words: Option<Vec<(String, usize, Vec<String>, bool)>> = None;
                while decoded_n > 0 {
                    if let Some((table, en)) = mixed_table.as_ref().zip(mixed_en.as_deref())
                        && let Some(m) = table.match_toneless(en, &segs[..decoded_n], false).first().copied()
                    {
                        if m.syl_count == decoded_n {
                            best_words = Some(vec![(m.han_part.to_string(), m.syl_count, m.reading.to_vec(), true)]);
                            break;
                        }
                        if let Ok(rest) =
                            decode_beam_toneless(&self.lex, &segs[m.syl_count..decoded_n], BEAM_S1, colloq, fuzzy)
                        {
                            let mut words = vec![(m.han_part.to_string(), m.syl_count, m.reading.to_vec(), true)];
                            words.extend(rest[0].1.iter().map(|(w, l, r, _)| (w.clone(), *l, r.clone(), false)));
                            best_words = Some(words);
                            break;
                        }
                    }
                    match decode_beam_toneless(&self.lex, &segs[..decoded_n], BEAM_S1, colloq, fuzzy) {
                        Ok(b) => {
                            best_words =
                                Some(b[0].1.iter().map(|(w, l, r, _)| (w.clone(), *l, r.clone(), false)).collect());
                            break;
                        }
                        Err(crate::Error::NoPath { .. }) => {
                            decoded_n -= 1;
                        }
                        Err(_) => return Err(EngineError::Internal),
                    }
                }
                if let Some(words) = best_words {
                    consumed_segs = decoded_n;
                    for (w, l, r_span, is_mixed) in words {
                        decoded_text.push_str(&w);
                        self.flypy.decoded.push(FlypyDecodedWord { word: w, span_len: l, reading: r_span, is_mixed });
                    }
                    self.flypy_sync_mixed_casing();
                    let view = FlypyCandView {
                        vertical: self.cand_vertical,
                        ms: self.key_scheme == 1,
                        win_expand: self.vertical_expand,
                    };
                    let promo = self.rebuild_flypy_cands(&segs, decoded_n, &decoded_text, None, view);
                    if let Some((word, new_consumed)) = self.flypy_apply_cand_promo(promo, segs.len()) {
                        self.invalidate();
                        decoded_text = word;
                        consumed_segs = new_consumed;
                    }
                }
            }
        } else if let Some(key) = incomplete_key {
            let before_confirmed = format!("{}{}", self.left, self.flypy.confirmed_text());
            let mut list: Vec<(String, usize)> = Vec::new();
            let mut meta: Vec<FlypyCandMeta> = Vec::new();
            let fkb = self.flypy_first_key_bodies();
            let cands = if let Some(st) = self.lm.clone() {
                st.capped.toneless_candidates(
                    &[],
                    Some(key),
                    &fkb,
                    &st.lm,
                    self.profile,
                    &before_confirmed,
                    self.learning_read.then_some((&self.learner, today, self.eps_global)),
                    self.demote,
                    0,
                    crate::fuzzy::DELTA_SOUND,
                    colloq,
                    &[],
                    None,
                )
            } else {
                self.lex.toneless_candidates(&[], Some(key), &fkb, colloq, 0, &[])
            };
            for c in cands {
                list.push((c.word, c.span_len));
                meta.push(FlypyCandMeta {
                    reading: c.reading,
                    span_len: 1,
                    key_len: 1,
                    is_new: false,
                    is_whole_sentence: false,
                    is_single_key: true,
                    is_completion: false,
                    is_english: false,
                    en_verbatim: false,
                    keep_prefix_mixed: false,
                });
            }
            if !list.is_empty() {
                self.flypy.cand_meta = meta;
                self.cands = Some(Cands::new(list, self.cand_vertical, self.key_scheme == 1, self.vertical_expand));
            }
        }

        let mut promoted_zero_preedit: Option<String> = None;
        if consumed_segs == 0 && incomplete_key.is_none() && self.cands.is_none() {
            let (promote_mixed, raw_mixed_items) = self.flypy_raw_mixed_items(&segs, 0, None, false);
            let (_, en_items) = self.flypy_raw_english_items(&segs, 0);
            if !raw_mixed_items.is_empty() || !en_items.is_empty() {
                let en_key_len = self.flypy.raw_buf.len();
                let mut list = Vec::new();
                let mut meta = Vec::new();
                let mut seen_cand: HashSet<String> = HashSet::new();
                if promote_mixed {
                    if let Some((word, key_len)) = raw_mixed_items.first() {
                        self.flypy.promoted_mixed = Some((word.clone(), *key_len));
                        promoted_zero_preedit =
                            Some(format!("{word}{}", self.flypy.raw_buf.get(*key_len..).unwrap_or("")));
                    }
                    Self::push_flypy_mixed_cands(&raw_mixed_items, &mut seen_cand, &mut list, &mut meta);
                    Self::push_flypy_en_cands(&en_items, en_key_len, Some(&mut seen_cand), &mut list, &mut meta);
                } else {
                    Self::push_flypy_en_cands(&en_items, en_key_len, Some(&mut seen_cand), &mut list, &mut meta);
                    Self::push_flypy_mixed_cands(&raw_mixed_items, &mut seen_cand, &mut list, &mut meta);
                }
                if !list.is_empty() {
                    self.flypy.cand_meta = meta;
                    self.cands = Some(Cands::new(list, self.cand_vertical, self.key_scheme == 1, self.vertical_expand));
                }
            }
        }

        for seg in &segs[consumed_segs..] {
            seg.push_raw_to(&mut self.flypy.trailing_raw);
        }
        self.flypy.preedit_unconfirmed =
            promoted_zero_preedit.unwrap_or_else(|| format!("{decoded_text}{}", self.flypy.trailing_raw));
        Ok(())
    }
}
