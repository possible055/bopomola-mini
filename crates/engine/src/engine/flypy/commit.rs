use super::state::FlypyConfirmed;
use crate::engine::{Engine, EngineError, Output};
use crate::learn::{
    context_key, is_han, record_key, NEWWORD_BREAK, NEWWORD_DIGITS, NEWWORD_MAX, NEWWORD_MIN, PUNCT_PREFIX, SENTINEL,
};
use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};

impl Engine {
    pub(in crate::engine) fn flypy_choose(&mut self, index: usize) -> Result<Output, EngineError> {
        let Some((word, _)) = self.cands.as_ref().and_then(|c| c.list.get(index).cloned()) else {
            return self.handled();
        };
        let Some(meta) = self.flypy.cand_meta.get(index) else {
            return self.handled();
        };
        let reading = meta.reading.clone();
        let span_len = meta.span_len;
        let key_len = meta.key_len.min(self.flypy.raw_buf.len());
        let is_new = meta.is_new;
        let is_whole_sentence = meta.is_whole_sentence;
        let is_single_key = meta.is_single_key;
        let is_completion = meta.is_completion;
        let is_english = meta.is_english;
        let en_verbatim = meta.en_verbatim;
        let keep_prefix_mixed = meta.keep_prefix_mixed;

        if !keep_prefix_mixed {
            self.flypy_restore_last_en_own();
        }

        if is_english {
            let raw: String = self.flypy.raw_buf.drain(..key_len).collect();
            self.flypy.confirmed.push(FlypyConfirmed::english(word, raw, en_verbatim));
        } else {
            // Top unpicked word over `span_len` on screen before this pick (only for real lexicon words when learning is on).
            let displaced = if !self.learning || is_whole_sentence || is_single_key || is_new || reading.is_empty() {
                None
            } else if is_completion {
                let first_zh_idx = self.flypy.cand_meta.iter().position(|m| !m.is_english).unwrap_or(0);
                (index != first_zh_idx).then(String::new)
            } else if self.in_lexicon(&reading, &word) {
                let shown_prefix: String = self.flypy.decoded_text().chars().take(span_len).collect();
                (shown_prefix.chars().count() == span_len && shown_prefix != word).then_some(shown_prefix)
            } else {
                None
            };

            // Any learned new word on the decoded path overlapping `0..span_len` that this pick displaces.
            let mut displaced_new: Vec<(Vec<String>, String)> = Vec::new();
            if self.learning && self.learner.has_new_words() && !is_whole_sentence && !is_single_key && !is_completion {
                let mut pos = 0usize;
                for d in &self.flypy.decoded {
                    if pos < span_len
                        && !(pos == 0 && d.span_len == span_len && d.word == word)
                        && !d.reading.is_empty()
                        && self.learner.new_word_day(&d.reading, &d.word).is_some()
                        && !self.in_lexicon(&d.reading, &d.word)
                    {
                        let entry = (d.reading.clone(), d.word.clone());
                        if !displaced_new.contains(&entry) {
                            displaced_new.push(entry);
                        }
                    }
                    pos += d.span_len;
                    if pos >= span_len {
                        break;
                    }
                }
            }

            let decoded_parts = if is_whole_sentence { std::mem::take(&mut self.flypy.decoded) } else { Vec::new() };

            let first_word_and_reading = if !decoded_parts.is_empty() {
                decoded_parts.first().map(|d| (d.word.clone(), d.reading.clone()))
            } else {
                Some((word.clone(), reading.clone()))
            };
            if let Some((fw, fr)) = first_word_and_reading {
                Self::flypy_sync_mixed_prefix(
                    self.english,
                    self.mixed.as_deref(),
                    &mut self.flypy.confirmed,
                    &fr,
                    Some(fw.as_str()),
                );
            }

            let raw: String = self.flypy.raw_buf.drain(..key_len).collect();
            self.flypy.confirmed.push(FlypyConfirmed {
                word,
                reading,
                raw,
                displaced,
                is_new,
                is_single_key,
                decoded_parts,
                displaced_new,
                is_english: false,
                is_ascii_symbol: false,
                en_verbatim: false,
                en_own: None,
                en_mixed_learn: None,
            });
        }

        if self.flypy.raw_buf.is_empty() {
            let commit = self.flypy.confirmed_text();
            self.flypy.decoded.clear();
            self.learn_flypy_commit();
            self.clear_all();
            return Ok(self.view(true, commit));
        }

        self.refresh_flypy()?;
        self.handled()
    }

    pub(in crate::engine) fn flypy_new_word_spans(&self) -> Vec<(Vec<String>, String)> {
        let mut flat: Vec<(&str, &[String], bool)> = Vec::new();
        for c in &self.flypy.confirmed {
            if !c.decoded_parts.is_empty() {
                for d in &c.decoded_parts {
                    flat.push((d.word.as_str(), d.reading.as_slice(), false));
                }
            } else {
                let repicked = !c.is_single_key
                    && !c.is_new
                    && c.reading.len() == 1
                    && c.word.chars().count() == 1
                    && c.displaced.as_ref().is_some_and(|d| !d.is_empty() && d != &c.word);
                flat.push((c.word.as_str(), c.reading.as_slice(), repicked));
            }
        }
        for d in &self.flypy.decoded {
            flat.push((d.word.as_str(), d.reading.as_slice(), false));
        }
        if !flat.iter().any(|(_, _, p)| *p) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut run: Vec<(&str, char, bool)> = Vec::new();
        let mut flush = |run: &mut Vec<(&str, char, bool)>| {
            let take = std::mem::take(run);
            if (NEWWORD_MIN..=NEWWORD_MAX).contains(&take.len())
                && take.iter().any(|(_, _, p)| *p)
                && !take.iter().all(|(_, c, _)| NEWWORD_DIGITS.contains(*c))
            {
                let reading: Vec<String> = take.iter().map(|(s, _, _)| (*s).to_string()).collect();
                let word: String = take.iter().map(|(_, c, _)| *c).collect();
                if !self.in_lexicon(&reading, &word) && self.room_for_new_word(&reading) {
                    out.push((reading, word));
                    for (a, b) in (0..take.len()).flat_map(|a| (a + NEWWORD_MIN..=take.len()).map(move |b| (a, b))) {
                        let sub = &take[a..b];
                        if !self.subspans
                            || sub.len() == take.len()
                            || !sub.iter().any(|(_, _, p)| *p)
                            || sub.iter().all(|(_, c, _)| NEWWORD_DIGITS.contains(*c))
                        {
                            continue;
                        }
                        let r: Vec<String> = sub.iter().map(|(s, _, _)| (*s).to_string()).collect();
                        if self.lex.entries_with(&r, self.colloq_on()).is_empty() {
                            out.push((r, sub.iter().map(|(_, c, _)| *c).collect()));
                        }
                    }
                }
            }
        };
        for (w, r, repicked) in flat {
            let mut cs = w.chars();
            match (cs.next(), cs.next(), r) {
                (Some(c), None, [syl]) if !syl.starts_with(PUNCT_PREFIX) && is_han(c) && !NEWWORD_BREAK.contains(c) => {
                    run.push((syl.as_str(), c, repicked));
                }
                _ => flush(&mut run),
            }
        }
        flush(&mut run);
        let mut seen = HashSet::new();
        out.retain(|x| seen.insert(x.clone()));
        out
    }

    pub(in crate::engine) fn flypy_new_word_uses(&self, today: i64) -> Vec<(Vec<String>, String)> {
        if !self.learner.has_new_words() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut check = |w: &str, r: &[String]| {
            let n = w.chars().count();
            if (NEWWORD_MIN..=NEWWORD_MAX).contains(&n)
                && r.len() == n
                && !r.iter().any(|s| s.starts_with(PUNCT_PREFIX))
                && self.learner.new_word_day(r, w).is_some_and(|d| d != today)
                && !self.in_lexicon(r, w)
                && seen.insert((r.to_vec(), w.to_string()))
            {
                out.push((r.to_vec(), w.to_string()));
            }
        };
        for c in &self.flypy.confirmed {
            if !c.decoded_parts.is_empty() {
                for d in &c.decoded_parts {
                    check(&d.word, &d.reading);
                }
            } else if !c.is_single_key {
                check(&c.word, &c.reading);
            }
        }
        for d in &self.flypy.decoded {
            check(&d.word, &d.reading);
        }
        out
    }

    pub(in crate::engine) fn learn_flypy_commit(&mut self) {
        if !self.learning {
            return;
        }
        let new_on = self.newword && !self.paused;
        let today = self.today();
        let learns = if new_on { self.flypy_new_word_spans() } else { Vec::new() };
        let halves: Vec<(Vec<String>, String)> = if self.newword {
            self.flypy.confirmed.iter().flat_map(|c| c.displaced_new.iter().cloned()).collect()
        } else {
            Vec::new()
        };
        let uses = if new_on && self.learner.has_new_words() { self.flypy_new_word_uses(today) } else { Vec::new() };
        let has_teach =
            self.flypy.confirmed.iter().any(|c| c.displaced.is_some() && !c.reading.is_empty() && !c.is_single_key);
        let has_en_mixed = self.flypy.confirmed.iter().any(|c| c.en_mixed_learn.is_some());
        if !has_teach
            && !has_en_mixed
            && learns.is_empty()
            && halves.is_empty()
            && uses.is_empty()
            && !(new_on && self.learner.has_new_words())
        {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if std::mem::take(&mut self.learn_panic) {
                panic!("injected learning panic");
            }
            let mut touched = Vec::new();
            let mut before_text = self.left.clone();
            for (i, c) in self.flypy.confirmed.iter().enumerate() {
                if let Some(displaced) = c.displaced.as_ref().filter(|d| *d != &c.word) {
                    if !c.reading.is_empty() && !c.is_single_key {
                        let base_ctx = context_key(&before_text);
                        let next_syl = if base_ctx == SENTINEL {
                            self.flypy
                                .confirmed
                                .get(i + 1)
                                .and_then(|nx| {
                                    nx.reading
                                        .first()
                                        .or_else(|| nx.decoded_parts.first().and_then(|d| d.reading.first()))
                                })
                                .or_else(|| {
                                    (i + 1 == self.flypy.confirmed.len())
                                        .then(|| self.flypy.decoded.first().and_then(|d| d.reading.first()))
                                        .flatten()
                                })
                                .map(String::as_str)
                        } else {
                            None
                        };
                        let ctx = record_key(base_ctx, next_syl);
                        touched.extend(self.learner.teach(&ctx, &c.reading, &c.word, displaced, today));
                    }
                }
                before_text.push_str(&c.word);
            }
            for c in &self.flypy.confirmed {
                if let Some((key, reading, word)) = &c.en_mixed_learn {
                    touched.push(self.learner.teach_en(key, reading, word, today));
                }
            }
            for (reading, word) in &learns {
                touched.push(self.learner.learn_new(reading, word, today));
            }
            for (reading, word) in &halves {
                touched.extend(self.learner.halve_new(reading, word, today));
            }
            for (reading, word) in &uses {
                touched.extend(self.learner.use_new(reading, word, today));
            }
            if !touched.is_empty() || self.must_rewrite {
                self.persist(&touched);
            }
        }));
    }
}
