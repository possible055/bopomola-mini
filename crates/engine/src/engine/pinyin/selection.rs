use super::refresh::unfinished_tail_cut;
use super::state::{Cand, Cover, PendingStep, PinyinState, SentenceData, PINYIN_K};
use crate::engine::zhuyin::PunctPopup;
use crate::engine::{Engine, Output, ResetMode, PAGE_SIZE};
use crate::language::pinyin::frontend::{normalize, piece_byte_spans, Frontend};
use crate::learn::{context_key, record_key};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

impl Engine {
    /// Picks candidate `i` (an index into the whole list); `None` when there is none.
    pub(in crate::engine) fn pinyin_pick(&mut self, st: &mut PinyinState, i: usize) -> Option<(bool, String)> {
        let top_sentence = match st.cands.first() {
            Some(Cand { cover: Cover::Sentence(data), .. }) => Some(data.clone()),
            _ => None,
        };
        let c = st.cands.get(i)?.clone();
        match c.cover {
            Cover::Sentence(picked_data) => {
                if i > 0 && self.learning {
                    if let Some(top_data) = top_sentence {
                        let base_before = format!("{}{}", st.base, st.picked);
                        let top_spans = top_data.spans();
                        let picked_spans = picked_data.spans();
                        let mut teaches = Vec::new();
                        let mut halves = Vec::new();
                        for &(bs, be, word, reading, ref pref) in &picked_spans {
                            if top_spans.iter().any(|&(tbs, tbe, tw, _, _)| tbs == bs && tbe == be && tw == word) {
                                continue;
                            }
                            if !reading.is_empty() {
                                let before = format!("{base_before}{pref}");
                                let ctx = record_key(context_key(&before), None);
                                teaches.push((ctx, reading.to_vec(), word.to_string()));
                            }
                        }
                        for &(bs, be, word, reading, ref pref) in &top_spans {
                            if picked_spans.iter().any(|&(pbs, pbe, pw, _, _)| pbs == bs && pbe == be && pw == word) {
                                continue;
                            }
                            if !reading.is_empty() {
                                let before = format!("{base_before}{pref}");
                                let ctx = record_key(context_key(&before), None);
                                halves.push((ctx, reading.to_vec(), word.to_string()));
                            }
                        }
                        if !teaches.is_empty() || !halves.is_empty() {
                            st.pending.push(PendingStep { picked_end: usize::MAX, teaches, halves });
                        }
                    }
                }
                let text = format!("{}{}", st.picked, c.text);
                self.pinyin_learn_commit(st);
                self.pinyin_done(st);
                Some((true, text))
            }
            Cover::Word { letters, reading } => {
                let same_as_top = top_sentence
                    .as_ref()
                    .and_then(SentenceData::first_word)
                    .is_some_and(|(b_end, w, _)| w == c.text && b_end == letters);
                if !same_as_top && self.learning {
                    let before = format!("{}{}", st.base, st.picked);
                    let ctx = record_key(context_key(&before), None);
                    let mut halves = Vec::new();
                    if let Some(ref top_data) = top_sentence {
                        if let Some((_, tw, t_reading)) = top_data.first_word() {
                            if !t_reading.is_empty() {
                                halves.push((ctx.clone(), t_reading.to_vec(), tw.to_string()));
                            }
                        }
                    }
                    let picked_end = st.picked.chars().count() + c.text.chars().count();
                    st.pending.push(PendingStep { picked_end, teaches: vec![(ctx, reading, c.text.clone())], halves });
                }
                st.picked_word_starts.push(st.picked.len());
                st.picked.push_str(&c.text);
                st.clear_cache();
                let rest = st.letters.get(letters..).unwrap_or("").trim_start_matches('\'').to_string();
                st.letters = rest;
                if st.letters.is_empty() {
                    let text = std::mem::take(&mut st.picked);
                    self.pinyin_learn_commit(st);
                    self.pinyin_done(st);
                    Some((true, text))
                } else {
                    let ctx = format!("{}{}", st.base, st.picked);
                    self.set_left_context(&ctx);
                    self.left_fresh = false;
                    self.pinyin_refresh(st);
                    Some((true, String::new()))
                }
            }
        }
    }

    /// Commits queued pinyin learning steps into `self.learner` and persists them (inside `catch_unwind`
    /// so a persistence failure or panic never loses committed text).
    pub(in crate::engine) fn pinyin_learn_commit(&mut self, st: &mut PinyinState) {
        let steps = std::mem::take(&mut st.pending);
        if steps.is_empty() || !self.learning || self.paused {
            return;
        }
        let today = self.today();
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if std::mem::take(&mut self.learn_panic) {
                panic!("injected learning panic");
            }
            let mut touched = Vec::new();
            for step in &steps {
                for (ctx, reading, word) in &step.halves {
                    touched.extend(self.learner.halve(ctx, reading, word, today));
                }
                for (ctx, reading, word) in &step.teaches {
                    touched.extend(self.learner.teach(ctx, reading, word, "", today));
                }
            }
            if !touched.is_empty() || self.must_rewrite {
                self.persist(&touched);
            }
        }));
    }

    /// The composition ends (committed or dropped): clear it, invalidate any pending rerank job,
    /// clear `self.path` and left text.
    pub(in crate::engine) fn pinyin_done(&mut self, st: &mut PinyinState) {
        st.clear();
        self.punct_popup = None;
        self.invalidate();
        self.path.clear();
        self.clear_left();
        self.paused = false;
    }

    /// `pick` in `Layout::Pinyin`: `index` is a position in the last output's `candidates` (the page of the highlighted one).
    /// `None` when it is outside that page (state unchanged).
    pub(in crate::engine) fn pinyin_click(&mut self, index: usize) -> Option<Output> {
        let first = self.pinyin.sel / PAGE_SIZE * PAGE_SIZE;
        if index >= PAGE_SIZE || first + index >= self.pinyin.cands.len() {
            return None;
        }
        Some(self.with_pinyin(|e, st| e.pinyin_pick(st, first + index).expect("checked above")))
    }

    /// `page` in `Layout::Pinyin`: `delta` -1 or 1 moves to the previous or next page (the highlight to its first candidate);
    /// not handled without candidates. Caller (`Engine::page`) already validated `delta == -1 || delta == 1`.
    pub(in crate::engine) fn pinyin_page(&mut self, delta: i32) -> Output {
        self.with_pinyin(|_, st| {
            if st.cands.is_empty() {
                return (false, String::new());
            }
            if delta < 0 {
                st.sel = (st.sel / PAGE_SIZE * PAGE_SIZE).saturating_sub(PAGE_SIZE);
            } else {
                pinyin_next_page(st);
            }
            (true, String::new())
        })
    }

    /// What `ResetMode::CommitFinished` (mode 2) commits: drops the trailing unfinished pinyin syllable
    /// (when the last piece of the best segmentation is a partial tail, or when the trailing run cannot
    /// form any complete syllable/abbreviation) and commits the remaining picked text + finished letters.
    pub(in crate::engine) fn pinyin_finished_text(&mut self, st: &mut PinyinState) -> String {
        if st.letters.is_empty() {
            return st.picked.clone();
        }
        let finished_letters: &str = if let Some(index) = self.pattern_index() {
            let front = match st.front.take() {
                Some((i, f)) if Arc::ptr_eq(&i, &index) => f,
                _ => Frontend::new(&index, PINYIN_K, false),
            };
            let norm = normalize(&st.letters);
            let ranked = front.ranked_norm(&index, &norm);
            let cut_end = if let Some((pieces, _)) = ranked.first() {
                if let Some(last) = pieces.last() {
                    if !front.is_finished_piece(&index, last) {
                        let spans = piece_byte_spans(&st.letters, pieces);
                        spans.last().map(|&(start, _)| start)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                // Whole string failed to segment (e.g. an invalid prefix before `'`): segment the trailing run independently.
                let last_sep = st.letters.rfind('\'').map_or(0, |p| p + 1);
                let tail = &st.letters[last_sep..];
                if tail.is_empty() {
                    None
                } else {
                    let is_syl = |p: &str| front.is_finished_piece(&index, p);
                    let is_tail = |p: &str| front.is_tail_piece(&index, p);
                    unfinished_tail_cut(tail, &is_syl, &is_tail).map(|off| last_sep + off)
                }
            };
            st.front = Some((index, front));
            match cut_end {
                Some(end) => st.letters[..end].trim_end_matches('\''),
                None => st.letters.as_str(),
            }
        } else {
            // Lexicon-only (no PatternIndex): segment with the static pinyin syllable inventory so finished syllables stay intact.
            static SYLS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
            let inv = SYLS.get_or_init(crate::pinyin::zhuyin::syllables);
            let is_syl = |p: &str| {
                crate::pinyin::zhuyin::to_zhuyin(p).is_some() || crate::pinyin::abbr::abbr_symbols(p).is_some()
            };
            let is_tail = |p: &str| is_syl(p) || inv.iter().any(|s| s.starts_with(p));
            let cut_end = match crate::pinyin::segment::segmentations_tail(&st.letters, &is_syl, &is_tail, 1)
                .into_iter()
                .next()
            {
                Some(pieces) => pieces
                    .last()
                    .filter(|last| !is_syl(last))
                    .and_then(|_| piece_byte_spans(&st.letters, &pieces).last().map(|&(start, _)| start)),
                None => {
                    let last_sep = st.letters.rfind('\'').map_or(0, |p| p + 1);
                    let tail = &st.letters[last_sep..];
                    if tail.is_empty() {
                        None
                    } else {
                        unfinished_tail_cut(tail, &is_syl, &is_tail).map(|off| last_sep + off)
                    }
                }
            };
            match cut_end {
                Some(end) => st.letters[..end].trim_end_matches('\''),
                None => st.letters.as_str(),
            }
        };
        format!("{}{}", st.picked, finished_letters)
    }

    /// `reset` in `Layout::Pinyin`: `Commit` (mode 0) commits the picked text and all raw letters (what Enter sends),
    /// `Discard` (mode 1) commits nothing, and `CommitFinished` (mode 2) drops a trailing unfinished pinyin syllable
    /// before committing the remaining picked text and raw letters; the composition is cleared either way.
    pub(in crate::engine) fn pinyin_reset(&mut self, mode: ResetMode) -> Output {
        self.with_pinyin(|e, st| {
            let text = match mode {
                ResetMode::Commit => format!(
                    "{}{}",
                    Self::pinyin_raw_text(st),
                    e.punct_popup.as_ref().map_or("", PunctPopup::preedit_suffix)
                ),
                ResetMode::Discard => String::new(),
                ResetMode::CommitFinished => e.pinyin_finished_text(st),
            };
            e.pinyin_done(st);
            (true, text)
        })
    }
}

/// Moves the highlight to the first candidate of the next page, if there is one.
pub(in crate::engine) fn pinyin_next_page(st: &mut PinyinState) {
    let next = (st.sel / PAGE_SIZE + 1) * PAGE_SIZE;
    if next < st.cands.len() {
        st.sel = next;
    }
}
