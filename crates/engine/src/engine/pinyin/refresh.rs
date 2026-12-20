use super::state::{PinyinState, PrefixCacheTag, SentenceData, PINYIN_K, PINYIN_WORDS};
use crate::colloquial;
use crate::engine::composition::PathWord;
use crate::engine::jobs::{JobWord, RerankJob, Stretch};
use crate::engine::Engine;
use crate::language::pattern::{Unit, MAX_PATTERN_LEN};
use crate::language::pinyin::frontend::{normalize, piece_byte_spans, DecodedPath, Frontend, PrefixWordReading};
use crate::learn::{context_key, last_chars, SENTINEL};
use crate::lm::{PatternDecodeCache, SinitLayer};
use crate::pattern::UnitKey;
use crate::tinylm::TOPK;
use std::collections::HashSet;
use std::sync::Arc;

impl Engine {
    /// Eagerly builds `PatternIndex` and `Frontend` at LM load time so keystroke #1 pays no cold build stall.
    pub(in crate::engine) fn warm_pinyin(&mut self) {
        let Some(index) = self.pattern_index() else { return };
        let keep = self.pinyin.front.as_ref().is_some_and(|(i, _)| Arc::ptr_eq(i, &index));
        if !keep {
            let front = Frontend::new(&index, PINYIN_K, false);
            self.pinyin.front = Some((index, front));
        }
    }

    /// Decodes the letters with pure n-gram (`Frontend` with `rerank: false`): stores up to `TOPK` (8)
    /// distinct non-empty sentences in `st.rerank_pool` and up to `PINYIN_WORDS` prefix words in
    /// `st.prefix_words`, builds `st.cands`, sets `self.path`, and enqueues an asynchronous `RerankJob`
    /// when `self.jobs_on()`, `rerank_pool.len() >= 2`, and the learning guard does not hold top-1.
    pub(in crate::engine) fn pinyin_refresh(&mut self, st: &mut PinyinState) {
        let was_open = !st.cands.is_empty();
        self.invalidate();
        self.path.clear();
        st.rerank_pool.clear();
        st.prefix_words.clear();
        st.cands.clear();
        st.sel = 0;
        if st.letters.is_empty() {
            st.cand_vertical = false;
            st.cand_ms = false;
            return;
        }
        let Some(index) = self.pattern_index() else {
            st.cand_vertical = false;
            st.cand_ms = false;
            return;
        };
        let front = match st.front.take() {
            Some((i, f)) if Arc::ptr_eq(&i, &index) => f,
            _ => Frontend::new(&index, PINYIN_K, false),
        };
        let norm = normalize(&st.letters);
        let ranked = front.ranked_norm(&index, &norm);

        let mut pool_scores: Vec<f64> = Vec::new();
        let mut top_boosted = false;
        let mut seen: HashSet<String> = HashSet::new();
        for d in self.decode_paths_from_ranked_cached(&front, &norm, &ranked, &mut st.decode_cache) {
            if st.rerank_pool.len() >= TOPK {
                break;
            }
            if d.text.is_empty() || !seen.insert(d.text.clone()) {
                continue;
            }
            if st.rerank_pool.is_empty() {
                top_boosted = d.boosted;
            }
            pool_scores.push(d.score);
            st.rerank_pool.push((d.text, SentenceData { words: d.words, byte_spans: d.byte_spans }));
        }

        if let Some((pieces, units)) = ranked.first() {
            let k = MAX_PATTERN_LEN.min(units.len());
            let p_keys: Vec<UnitKey> = units[..k].iter().map(UnitKey::of).collect();
            let p_spans = piece_byte_spans(&norm, &pieces[..k]);
            let p_tag = PrefixCacheTag {
                capped_ptr: self.lm.as_ref().map_or(0, |s| Arc::as_ptr(&s.capped) as usize),
                left: self.left.clone(),
                today: self.today(),
                eps_global_bits: self.eps_global.to_bits(),
                learning_read: self.learning_read,
                learner_empty: self.learner.is_empty(),
            };
            let cached = st
                .prefix_cache
                .as_ref()
                .filter(|(ct, ck, cs, _)| *ct == p_tag && *ck == p_keys && *cs == p_spans)
                .map(|(_, _, _, words)| words.clone());
            st.prefix_words = match cached {
                Some(words) => words,
                None => {
                    let words = self.prefix_words_from_best(&norm, pieces, units, PINYIN_WORDS);
                    st.prefix_cache = Some((p_tag, p_keys, p_spans, words.clone()));
                    words
                }
            };
        }
        st.front = Some((index, front));
        st.rebuild_cands();
        if st.cands.is_empty() {
            st.cand_vertical = false;
            st.cand_ms = false;
        } else if !was_open {
            st.cand_vertical = self.cand_vertical;
            st.cand_ms = self.key_scheme == 1;
        }

        // Populate `self.path` from `rerank_pool[0]` so `RerankJob` `holds` and `apply_rerank` work identically.
        if let Some((_, first_data)) = st.rerank_pool.first() {
            self.path = first_data
                .words
                .iter()
                .map(|pw| PathWord {
                    word: pw.word.clone(),
                    lp: pw.lp,
                    sinit: false,
                    is_punct: false,
                    delta: pw.delta,
                    syllables: pw.syllables,
                    mixed: false,
                })
                .collect();
        }

        // Enqueue asynchronous TinyLM rerank job when enabled and pool has >= 2 candidates.
        if self.jobs_on() && st.rerank_pool.len() >= 2 {
            if self.learn_guard && top_boosted {
                self.guard_skips += 1;
            } else if let Some(model) = self.tinylm.clone() {
                let n = st.rerank_pool.len();
                let paths: Vec<Vec<JobWord>> = st
                    .rerank_pool
                    .iter()
                    .map(|(_, data)| {
                        data.words
                            .iter()
                            .map(|pw| (pw.word.clone(), pw.lp, pw.delta, pw.syllables, false, false))
                            .collect()
                    })
                    .collect();
                let raw_left = format!("{}{}", st.base_full, st.picked);
                let job_left = match model.left_len() {
                    Some(l) => last_chars(&raw_left, l),
                    None => {
                        let ck = context_key(&raw_left);
                        if ck == SENTINEL {
                            String::new()
                        } else {
                            ck
                        }
                    }
                };
                let params = model.params(self.profile, self.rerank_level);
                let colloquial = self.colloquial.clone().filter(|_| colloquial::applies(self.profile, &model));
                let word_paths: Vec<Vec<&str>> = st
                    .rerank_pool
                    .iter()
                    .map(|(_, data)| data.words.iter().map(|pw| pw.word.as_str()).collect())
                    .collect();
                let broken_curated = self
                    .lm
                    .as_ref()
                    .map(|lm_st| crate::assets::stretch_broken_curated(&word_paths, &[], &lm_st.capped))
                    .unwrap_or_else(|| vec![0; n]);
                let stretches = vec![Stretch {
                    at: 0,
                    paths,
                    ng: pool_scores,
                    bonus: vec![0.0; n],
                    order: Vec::new(),
                    masked: vec![false; n],
                    broken_curated,
                    b: vec![0.0; n],
                    layer: SinitLayer::default(),
                    shown: 0,
                    gap: String::new(),
                }];
                // PROP-3AB-RERANK-PRED: no job for a confident no-op stretch (no `RerankPending`, the row may use the model).
                if crate::engine::jobs::stretch_is_confident_noop(
                    &stretches[0],
                    &model,
                    params,
                    colloquial.as_deref(),
                    self.rerank_level,
                ) {
                    return;
                }
                self.rerank_job = Some(RerankJob {
                    generation: self.generation,
                    pending: crate::tinylm::RerankPending::new(&model),
                    model,
                    params,
                    colloquial,
                    level: self.rerank_level,
                    eps_sinit: self.eps_sinit,
                    left: job_left,
                    stretches,
                    pool: self.rerank_pool,
                });
            }
        }
    }

    pub(in crate::engine) fn decode_paths_from_ranked_cached(
        &mut self,
        front: &Frontend,
        norm: &str,
        ranked: &[(Vec<String>, Vec<Unit>)],
        cache: &mut PatternDecodeCache,
    ) -> Vec<DecodedPath> {
        let mut pool: Vec<DecodedPath> = Vec::new();
        for (pieces, units) in ranked {
            let Ok(paths) = self.decode_pattern_paths_cached(units, front.k, cache) else {
                continue;
            };
            let byte_spans = piece_byte_spans(norm, pieces);
            for p in paths {
                pool.push(DecodedPath {
                    score: p.score,
                    text: p.text,
                    words: p.words,
                    byte_spans: byte_spans.clone(),
                    boosted: p.boosted,
                });
            }
        }
        pool.sort_by(|a, b| {
            b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then_with(|| b.boosted.cmp(&a.boosted))
        });
        let mut seen: HashSet<String> = HashSet::new();
        pool.retain(|p| seen.insert(p.text.clone()));
        if front.rerank && !(self.learn_guard_on() && pool.first().is_some_and(|p| p.boosted)) {
            let cands: Vec<(String, f64)> = pool.iter().map(|p| (p.text.clone(), p.score)).collect();
            if let Some(idx) = self.rerank_pattern(&cands) {
                if idx < pool.len() {
                    pool[..=idx].rotate_right(1);
                }
            }
        }
        pool
    }

    pub(in crate::engine) fn prefix_words_from_best(
        &mut self,
        norm: &str,
        pieces: &[String],
        units: &[Unit],
        max: usize,
    ) -> Vec<PrefixWordReading> {
        let byte_spans = piece_byte_spans(norm, pieces);
        let mut out: Vec<PrefixWordReading> = Vec::new();
        for n in (1..=MAX_PATTERN_LEN.min(units.len())).rev() {
            let words = self.pattern_words_with_readings(&units[..n], max);
            if words.is_empty() {
                continue;
            }
            let letters = byte_spans[n - 1].1;
            for (word, _score, reading) in words {
                if out.len() >= max {
                    return out;
                }
                if out.iter().any(|w| w.word == word) {
                    continue;
                }
                out.push(PrefixWordReading { word, letters, reading });
            }
        }
        out
    }
}

/// Byte offset inside a single separator-free `tail` run where an unfinished trailing syllable starts,
/// or `Some(0)` if the run cannot be segmented at all, or `None` if every piece in the run is finished.
pub(in crate::engine) fn unfinished_tail_cut(
    tail: &str,
    is_syl: &dyn Fn(&str) -> bool,
    is_tail: &dyn Fn(&str) -> bool,
) -> Option<usize> {
    match crate::pinyin::segment::segmentations_tail(tail, is_syl, is_tail, 1).into_iter().next() {
        Some(pieces) => pieces
            .last()
            .filter(|last| !is_syl(last))
            .and_then(|_| piece_byte_spans(tail, &pieces).last().map(|&(start, _)| start)),
        None => Some(0),
    }
}
