use super::state::{
    trailing_completion_key, FlypyCandMeta, FlypyCandPromo, FlypyCandView, FLYPY_PRED_CAP,
    FLYPY_SINGLE_WORD_PROTECT_LP, FLYPY_TRAILING_CAP, FLYPY_TRAILING_HEAD,
};
use crate::engine::candidates::Cands;
use crate::engine::Engine;
use crate::learn::{context_key, is_single, Level, SENTINEL};
use crate::lm::SinitLayer;
use std::collections::HashSet;

impl Engine {
    pub(in crate::engine) fn rebuild_flypy_cands(
        &mut self,
        segs: &[crate::flypy::FlySeg],
        decoded_n: usize,
        decoded_text: &str,
        lm_en_cmp: Option<(&str, f64)>,
        view: FlypyCandView,
    ) -> FlypyCandPromo {
        self.flypy.cand_meta.clear();
        self.cands = None;
        if decoded_n == 0 {
            return FlypyCandPromo::None;
        }
        let fkb = self.flypy_first_key_bodies();
        let fuzzy = self.effective_fuzzy();
        let colloq = self.colloq_on();
        let today = if self.learning_read && !self.learner.is_empty() { self.today() } else { 0 };
        let new_words = if self.learning_read && self.learner.has_new_words() {
            self.learner.new_word_entries(today, false)
        } else {
            Vec::new()
        };
        // Completion paths only surface active new words (decayed weight >= ACTIVE),
        // while exact_cands retains decaying entries on full readings so Cmd+Backspace can still forget them.
        let active_new_words: Vec<(&[String], &str, f64)> =
            new_words.iter().copied().filter(|&(_, _, wt)| wt >= crate::learn::ACTIVE).collect();
        let before_confirmed = format!("{}{}", self.left, self.flypy.confirmed_text());

        let mut list: Vec<(String, usize)> = Vec::new();
        let mut meta: Vec<FlypyCandMeta> = Vec::new();
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        let is_single_lex = self.flypy.decoded.len() == 1;
        let single_reading = if is_single_lex { self.flypy.decoded[0].reading.clone() } else { Vec::new() };
        let top_is_mixed = is_single_lex && self.flypy.decoded[0].is_mixed;
        let top_is_new = is_single_lex
            && !top_is_mixed
            && !single_reading.is_empty()
            && !self.in_lexicon(&single_reading, decoded_text)
            && self.learner.new_word_day(&single_reading, decoded_text).is_some();

        let valid_n = crate::flypy::valid_prefix_len(segs);
        let trailing_key = if decoded_n == valid_n && segs.len() == decoded_n + 1 {
            trailing_completion_key(&segs[decoded_n], &fkb)
        } else {
            None
        };
        let pred_active = self.predict_on && !self.cand_len_cap && self.lm.is_some();
        let decoded_info: Vec<crate::flypy::FlypyDecodedSlice<'_>> = self
            .flypy
            .decoded
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let (lp, delta) = self.path.get(i).map_or((0.0, 0.0), |p| (p.lp, p.delta));
                crate::flypy::FlypyDecodedSlice {
                    word: d.word.as_str(),
                    span_len: d.span_len,
                    reading: d.reading.as_slice(),
                    lp,
                    delta,
                }
            })
            .collect();

        let exact_cands = if let Some(st) = self.lm.clone() {
            st.capped.toneless_candidates(
                &segs[..decoded_n],
                None,
                &fkb,
                &st.lm,
                self.profile,
                &before_confirmed,
                self.learning_read.then_some((&self.learner, today, self.eps_global)),
                self.demote,
                fuzzy,
                crate::fuzzy::DELTA_SOUND,
                colloq,
                &new_words,
            )
        } else {
            self.lex.toneless_candidates(&segs[..decoded_n], trailing_key, &fkb, colloq, fuzzy, &new_words)
        };

        let mut best_trailing_comp_score: Option<f64> = None;
        if let Some(tail_key) = trailing_key {
            let completions: Vec<crate::flypy::FlypyCompletion> = if let Some(st) = self.lm.clone() {
                st.capped.flypy_completions(
                    &segs[..decoded_n],
                    Some(tail_key),
                    &fkb,
                    &decoded_info,
                    &st.lm,
                    self.profile,
                    &before_confirmed,
                    self.learning_read.then_some((&self.learner, today, self.eps_global)),
                    self.demote,
                    colloq,
                    &active_new_words,
                    pred_active,
                )
            } else {
                self.lex.flypy_trailing_completions(
                    &segs[..decoded_n],
                    tail_key,
                    &fkb,
                    &decoded_info,
                    &exact_cands,
                    colloq,
                    &active_new_words,
                )
            };

            let has_lex_exact = completions.iter().any(|c| c.exact_trailing && c.is_lexicon_word);
            best_trailing_comp_score = completions.iter().map(|c| c.score).reduce(f64::max);
            let (mut exact_t, mut long_t): (Vec<_>, Vec<_>) = completions.into_iter().partition(|c| c.exact_trailing);
            exact_t.sort_by(crate::flypy::FlypyCompletion::cmp_rank);
            long_t.sort_by(crate::flypy::FlypyCompletion::cmp_rank);

            let mut ordered_completions: Vec<crate::flypy::FlypyCompletion> = if !pred_active || long_t.is_empty() {
                exact_t
            } else if has_lex_exact {
                let mut merged = Vec::new();
                let mut rest_exact = Vec::new();
                let mut taken_exact = 0usize;
                for c in exact_t {
                    if c.learned_weight > 0.0 || taken_exact < FLYPY_TRAILING_HEAD {
                        if c.learned_weight == 0.0 {
                            taken_exact += 1;
                        }
                        merged.push(c);
                    } else {
                        rest_exact.push(c);
                    }
                }
                let mut taken_long = 0usize;
                for c in long_t {
                    if c.learned_weight > 0.0 {
                        merged.push(c);
                    } else if taken_long < FLYPY_PRED_CAP {
                        taken_long += 1;
                        merged.push(c);
                    }
                }
                merged.extend(rest_exact);
                merged
            } else {
                let mut merged = exact_t;
                merged.extend(long_t);
                merged.sort_by(crate::flypy::FlypyCompletion::cmp_rank);
                merged
            };
            ordered_completions.truncate(FLYPY_TRAILING_CAP);

            for c in ordered_completions {
                if !seen.insert((c.word.clone(), c.span_len)) {
                    continue;
                }
                list.push((c.word, c.span_len));
                meta.push(FlypyCandMeta {
                    reading: c.reading,
                    span_len: c.span_len,
                    key_len: 2 * decoded_n + 1,
                    is_new: c.learned_new,
                    is_whole_sentence: false,
                    is_single_key: false,
                    is_completion: true,
                    is_english: false,
                    en_verbatim: false,
                    keep_prefix_mixed: false,
                });
            }
        }

        if seen.insert((decoded_text.to_string(), decoded_n)) {
            list.push((decoded_text.to_string(), decoded_n));
            meta.push(FlypyCandMeta {
                reading: single_reading,
                span_len: decoded_n,
                key_len: 2 * decoded_n,
                is_new: top_is_new,
                is_whole_sentence: !is_single_lex,
                is_single_key: false,
                is_completion: false,
                is_english: false,
                en_verbatim: false,
                keep_prefix_mixed: false,
            });
        }

        if trailing_key.is_none() && decoded_n == segs.len() && pred_active {
            if let Some(st) = self.lm.clone() {
                let mut completions = st.capped.flypy_completions(
                    &segs[..decoded_n],
                    None,
                    &fkb,
                    &decoded_info,
                    &st.lm,
                    self.profile,
                    &before_confirmed,
                    self.learning_read.then_some((&self.learner, today, self.eps_global)),
                    self.demote,
                    colloq,
                    &active_new_words,
                    true,
                );
                completions.sort_by(crate::flypy::FlypyCompletion::cmp_rank);
                let mut unlearned = 0usize;
                for c in completions {
                    if c.word == decoded_text && c.span_len == decoded_n {
                        continue;
                    }
                    if c.learned_weight == 0.0 {
                        if unlearned >= FLYPY_PRED_CAP {
                            continue;
                        }
                        unlearned += 1;
                    }
                    if !seen.insert((c.word.clone(), c.span_len)) {
                        continue;
                    }
                    list.push((c.word, c.span_len));
                    meta.push(FlypyCandMeta {
                        reading: c.reading,
                        span_len: c.span_len,
                        key_len: 2 * decoded_n,
                        is_new: c.learned_new,
                        is_whole_sentence: false,
                        is_single_key: false,
                        is_completion: true,
                        is_english: false,
                        en_verbatim: false,
                        keep_prefix_mixed: false,
                    });
                }
            }
        }

        let has_full_exact_cand = exact_cands.iter().any(|c| c.span_len == decoded_n && !c.learned_new);
        for c in exact_cands {
            if c.span_len > decoded_n || (c.word == decoded_text && c.span_len == decoded_n) {
                continue;
            }
            if !seen.insert((c.word.clone(), c.span_len)) {
                continue;
            }
            list.push((c.word, c.span_len));
            meta.push(FlypyCandMeta {
                reading: c.reading,
                span_len: c.span_len,
                key_len: 2 * c.span_len,
                is_new: c.learned_new,
                is_whole_sentence: false,
                is_single_key: false,
                is_completion: false,
                is_english: false,
                en_verbatim: false,
                keep_prefix_mixed: false,
            });
        }
        let (mut promote_en, en_items) = self.flypy_raw_english_items(segs, decoded_n);
        let has_raw = segs.iter().any(|s| matches!(s, crate::flypy::FlySeg::Raw { .. }));
        if !promote_en
            && !en_items.is_empty()
            && self.auto_on
            && !has_raw
            && decoded_n >= 2
            && !self.flypy.decoded.iter().any(|d| d.is_mixed)
        {
            if let (Some((ctx, lp_zh)), Some(table)) = (lm_en_cmp, &self.auto_table) {
                let protected_single = self.flypy.decoded.len() == 1 && lp_zh >= FLYPY_SINGLE_WORD_PROTECT_LP;
                if !protected_single && table.has(&self.flypy.raw_buf) {
                    let lp_e = table.lp_e(ctx, &self.flypy.raw_buf);
                    let zh_floor = best_trailing_comp_score.map_or(lp_zh, |s| lp_zh.max(s));
                    if lp_e.is_finite() && lp_e > zh_floor {
                        promote_en = true;
                    }
                }
            }
        }

        let has_full_lex_word = is_single_lex || (!has_raw && trailing_key.is_none() && has_full_exact_cand);
        let (promote_mixed, raw_mixed_items) =
            self.flypy_raw_mixed_items(segs, decoded_n, trailing_key, has_full_lex_word);

        let mut trailing_en_matched = false;
        let mut tail_list: Vec<(String, usize)> = Vec::new();
        let mut tail_meta: Vec<FlypyCandMeta> = Vec::new();
        if self.english && !promote_en && !promote_mixed && decoded_n >= 1 && has_raw {
            if let Some(tail) = self.flypy.raw_buf.get(2 * decoded_n..) {
                let (tail_ok, tail_official, tail_in_auto) = self.flypy_english_match(tail);
                let tail_mixed: Vec<String> = self
                    .mixed
                    .as_deref()
                    .map(|t| {
                        t.match_flypy_raw(&self.shuangpin_scheme, tail)
                            .into_iter()
                            .filter(|m| m.en_len >= 2 && m.key_len == tail.len())
                            .map(|m| m.writing.to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                if tail_ok || !tail_mixed.is_empty() {
                    let prefix_mixed = self.flypy.decoded.first().is_some_and(|d| d.is_mixed);
                    let key_len = self.flypy.raw_buf.len();
                    let mut seen_tail = HashSet::new();
                    let mut push_combined = |w: &str, is_english: bool, verbatim: bool| {
                        if seen_tail.insert(w.to_string()) {
                            tail_list.push((format!("{decoded_text}{w}"), 0));
                            tail_meta.push(FlypyCandMeta {
                                reading: Vec::new(),
                                span_len: 0,
                                key_len,
                                is_new: false,
                                is_whole_sentence: false,
                                is_single_key: false,
                                is_completion: false,
                                is_english,
                                en_verbatim: verbatim,
                                keep_prefix_mixed: prefix_mixed,
                            });
                        }
                    };
                    if tail_official.is_some() || tail_in_auto || !tail_mixed.is_empty() {
                        trailing_en_matched = true;
                        for w in &tail_mixed {
                            push_combined(w, false, false);
                        }
                        if let Some(w) = tail_official {
                            push_combined(w, true, false);
                        }
                        if tail_official.is_some() || tail_in_auto {
                            push_combined(tail, true, true);
                        }
                    } else if self.predict_on
                        && self.en_complete
                        && segs[decoded_n..].iter().any(|s| matches!(s, crate::flypy::FlySeg::Raw { .. }))
                    {
                        let tail_owned = tail.to_string();
                        const RAW_TAIL_COMPLETE_CAP: usize = 3;
                        for word in self.flypy_en_completions(&tail_owned, RAW_TAIL_COMPLETE_CAP) {
                            push_combined(&word, true, false);
                        }
                    }
                }
            }
        }

        if !trailing_en_matched && !en_items.is_empty() {
            let insert_at = if promote_en { 0 } else { 1.min(list.len()) };
            let key_len = self.flypy.raw_buf.len();
            let mut en_list = Vec::with_capacity(en_items.len());
            let mut en_meta = Vec::with_capacity(en_items.len());
            Self::push_flypy_en_cands(&en_items, key_len, None, &mut en_list, &mut en_meta);
            list.splice(insert_at..insert_at, en_list);
            meta.splice(insert_at..insert_at, en_meta);
        }
        let mut promo_mixed: Option<(String, usize)> = None;
        if !trailing_en_matched && !promote_en && !raw_mixed_items.is_empty() {
            let insert_at = if promote_mixed { 0 } else { 1.min(list.len()) };
            let mut mixed_list = Vec::with_capacity(raw_mixed_items.len());
            let mut mixed_meta = Vec::with_capacity(raw_mixed_items.len());
            let mut cand_words: HashSet<String> = list.iter().map(|(w, _)| w.clone()).collect();
            Self::push_flypy_mixed_cands(&raw_mixed_items, &mut cand_words, &mut mixed_list, &mut mixed_meta);
            if promote_mixed {
                if let Some(((word, _), cm)) = mixed_list.first().zip(mixed_meta.first()) {
                    if cm.key_len == self.flypy.raw_buf.len() {
                        promo_mixed = Some((word.clone(), cm.key_len));
                    }
                }
            }
            list.splice(insert_at..insert_at, mixed_list);
            meta.splice(insert_at..insert_at, mixed_meta);
        }
        if !tail_list.is_empty() {
            let insert_at = if trailing_en_matched { 0 } else { 1.min(list.len()) };
            list.splice(insert_at..insert_at, tail_list);
            meta.splice(insert_at..insert_at, tail_meta);
        }
        self.flypy.cand_meta = meta;
        self.cands = Some(Cands::new(list, view.vertical, view.ms, view.win_expand));
        if promote_en {
            FlypyCandPromo::RawKeys
        } else if let Some((word, key_len)) = promo_mixed {
            FlypyCandPromo::Mixed(word, key_len)
        } else {
            FlypyCandPromo::None
        }
    }

    pub(in crate::engine) fn sinit_chars_flypy(
        &self,
        segs: &[crate::flypy::FlySeg],
        before: &str,
        today: i64,
    ) -> (SinitLayer, Vec<(char, f64)>) {
        if !self.learning_read || self.learner.is_empty() || segs.len() < 2 || context_key(before) != SENTINEL {
            return (SinitLayer::Coarse, Vec::new());
        }
        let colloq = self.colloq_on();
        let tl = self.lex.toneless();
        let mut first_readings: Vec<Vec<String>> = Vec::new();
        let mut seen_r: HashSet<Vec<String>> = HashSet::new();
        for &body in segs[0].bodies() {
            let Some(bid) = tl.body_id(body) else { continue };
            for &sid in tl.find_exact(&[bid]) {
                if sid.is_colloq() && !colloq {
                    continue;
                }
                let r = if sid.is_colloq() {
                    self.lex.colloq_entry(sid.id()).0
                } else {
                    self.lex.reading_key_names(sid.id())
                };
                if r.len() == 1 && seen_r.insert(r.clone()) {
                    first_readings.push(r);
                }
            }
        }
        if first_readings.is_empty() {
            return (SinitLayer::Coarse, Vec::new());
        }

        let mut fine: std::collections::BTreeMap<char, f64> = std::collections::BTreeMap::new();
        let mut mid: std::collections::BTreeMap<char, f64> = std::collections::BTreeMap::new();
        let mut coarse: std::collections::BTreeMap<char, f64> = std::collections::BTreeMap::new();
        let segs_after = &segs[1..];
        let insert_hits = |map: &mut std::collections::BTreeMap<char, f64>, key: &str, first: &[String]| {
            let (level, hits) = self.learner.lookup(key, first, today);
            if level != Level::Exact {
                return;
            }
            for (w, wt) in hits {
                if is_single(w) {
                    if let Some(c) = w.chars().next() {
                        let b = wt / (wt + 1.0);
                        map.entry(c).and_modify(|e| *e = e.max(b)).or_insert(b);
                    }
                }
            }
        };

        for first_r in &first_readings {
            for k in self.learner.sentence_start_contexts(first_r) {
                let Some(rest) = k.strip_prefix(crate::learn::NEXT_PREFIX) else { continue };
                match crate::lm::flypy_sstart_layer(rest, segs_after, None) {
                    Some(SinitLayer::Fine) if segs.len() >= 3 => insert_hits(&mut fine, k, first_r),
                    Some(SinitLayer::Mid) if segs.len() >= 3 => insert_hits(&mut mid, k, first_r),
                    Some(SinitLayer::Coarse) => insert_hits(&mut coarse, k, first_r),
                    _ => {}
                }
            }
        }

        for (layer, map) in [(SinitLayer::Fine, fine), (SinitLayer::Mid, mid), (SinitLayer::Coarse, coarse)] {
            if !map.is_empty() {
                return (layer, map.into_iter().collect());
            }
        }
        (SinitLayer::Coarse, Vec::new())
    }
}
