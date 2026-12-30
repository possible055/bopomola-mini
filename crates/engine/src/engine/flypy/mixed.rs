use super::state::{FlypyConfirmed, FlypyDecodedWord, FlypyRunMixedRow};
use crate::engine::composition::{EN_WORD_KEY, Pred};
use crate::engine::english::{english_table, english_writing};
use crate::engine::{ENGLISH_RUN_MAX, Engine, EngineError, Output, PREDICT_MAX};
use crate::learn::{EN_PREFIX, Learner};
use crate::mixed::MixedTable;
use std::collections::HashSet;

impl Engine {
    /// Matches an open `en_run` shaped `<UPPER><flypy_syllables>` (e.g. `CPvi`, `Kuu`, `Txu`)
    /// against `mixed-words.tsv` (`k == segs.len()`), ordered by `^en:` weight desc, count desc, writing asc.
    pub(in crate::engine) fn flypy_en_run_mixed_rows(
        &self,
        u: &str,
        skip_nopredict: bool,
    ) -> (usize, Vec<FlypyRunMixedRow>) {
        let Some(table) = self.mixed.as_deref() else {
            return (0, Vec::new());
        };
        let up_len = u.bytes().take_while(u8::is_ascii_uppercase).count();
        if !(1..=16).contains(&up_len) || up_len >= u.len() {
            return (0, Vec::new());
        }
        let tail = &u[up_len..];
        if tail.len() < 2 || !tail.len().is_multiple_of(2) || !tail.bytes().all(|b| b.is_ascii_lowercase() || b == b';')
        {
            return (0, Vec::new());
        }
        let segs = crate::flypy::segment_with(&self.shuangpin_scheme, tail);
        if segs.is_empty() || !segs.iter().all(crate::flypy::FlySeg::is_full) {
            return (0, Vec::new());
        }
        let prefix = &u[..up_len];
        let key = format!("{EN_PREFIX}{}", prefix.to_ascii_lowercase());
        let learner = self.read_learner();
        let today = if learner.is_none_or(Learner::is_empty) { 0 } else { self.today() };
        let mut out: Vec<FlypyRunMixedRow> = table
            .match_toneless(prefix, &segs, skip_nopredict)
            .into_iter()
            .filter(|m| m.syl_count == segs.len())
            .map(|m| {
                let weight = learner.map_or(0.0, |l| l.en_weight(&key, m.reading, m.writing, today));
                FlypyRunMixedRow {
                    word: m.writing.to_string(),
                    reading: m.reading.to_vec(),
                    count: m.count,
                    weight,
                    key: key.clone(),
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.weight.total_cmp(&a.weight).then_with(|| b.count.cmp(&a.count)).then_with(|| a.word.cmp(&b.word))
        });
        (up_len, out)
    }

    pub(in crate::engine) fn flypy_run_row(&mut self) -> Vec<Pred> {
        let u = self.flypy.en_run.clone();
        let shift = (1..=ENGLISH_RUN_MAX).contains(&u.len())
            && u.bytes().all(|b| b.is_ascii_alphabetic())
            && u.as_bytes()[0].is_ascii_uppercase();
        if !(shift && self.predict_on && self.english && !self.flypy.en_run_ascii) {
            return Vec::new();
        }
        let start = self.flypy.confirmed.len();
        let (up_len, mixed_matches) = self.flypy_en_run_mixed_rows(&u, true);
        let shown = self.flypy.en_run_shown().into_owned();
        let mut words = self.run_row_for(&u, &shown, start);
        if up_len == 0 || mixed_matches.is_empty() {
            return words;
        }
        let mut rows: Vec<Pred> = mixed_matches
            .into_iter()
            .map(|m| Pred { word: m.word, reading: m.reading, start, weight: m.weight, key: m.key, from_next: false })
            .collect();
        words.retain(|w| !rows.iter().any(|r| r.word == w.word));
        rows.truncate(PREDICT_MAX - words.len().min(3));
        words.truncate(PREDICT_MAX - rows.len());
        rows.extend(words);
        rows
    }

    pub(in crate::engine) fn flypy_push_mixed_split(
        &mut self,
        orig_prefix: String,
        en_part: &str,
        han_part: &str,
        reading: Vec<String>,
        han_raw: String,
        en_mixed_learn: Option<(String, Vec<String>, String)>,
    ) {
        let mut tok = FlypyConfirmed::english(en_part.to_string(), orig_prefix.clone(), false);
        if en_part != orig_prefix {
            tok.en_own = Some(orig_prefix);
        }
        self.flypy.confirmed.push(tok);
        if !han_part.is_empty() {
            self.flypy.confirmed.push(FlypyConfirmed {
                word: han_part.to_string(),
                reading,
                raw: han_raw,
                displaced: None,
                is_new: false,
                is_single_key: false,
                decoded_parts: Vec::new(),
                displaced_new: Vec::new(),
                is_english: false,
                is_ascii_symbol: false,
                en_verbatim: false,
                en_own: None,
                en_mixed_learn,
            });
        }
    }

    pub(in crate::engine) fn flypy_apply_pred(&mut self, p: Pred) -> Result<Output, EngineError> {
        if self.flypy.en_run.is_empty() {
            return self.handled();
        }
        let u = std::mem::take(&mut self.flypy.en_run);
        self.flypy.en_run_ascii = false;
        self.clear_pred();
        if p.key == EN_WORD_KEY {
            self.flypy.confirmed.push(FlypyConfirmed::english(p.word.clone(), p.word, false));
            return self.handled();
        }
        if p.key.starts_with(EN_PREFIX) {
            let en_len = p.key.len().saturating_sub(EN_PREFIX.len()).min(p.word.len());
            if let (Some(en_part), Some(han_part)) = (p.word.get(..en_len), p.word.get(en_len..)) {
                let orig_en = u.get(..en_len).unwrap_or(&u).to_string();
                let en_mixed_learn = self.learning.then(|| (p.key, p.reading.clone(), p.word.clone()));
                let han_raw = u.get(en_len..).unwrap_or("").to_string();
                self.flypy_push_mixed_split(orig_en, en_part, han_part, p.reading, han_raw, en_mixed_learn);
            } else {
                self.flypy.confirmed.push(FlypyConfirmed::english(p.word, u, false));
            }
            return self.handled();
        }
        self.handled()
    }

    pub(in crate::engine) fn flypy_end_run(&mut self) {
        self.clear_pred();
        let raw = self.flypy.take_en_run_shown();
        let verbatim = std::mem::take(&mut self.flypy.en_run_ascii);
        if raw.is_empty() {
            return;
        }
        let word = if verbatim { raw.clone() } else { english_writing(&raw) };
        self.flypy.confirmed.push(FlypyConfirmed::english(word, raw, verbatim));
    }

    pub(in crate::engine) fn flypy_run_push(&mut self, c: char) {
        if self.flypy.en_run.len() == ENGLISH_RUN_MAX {
            self.flypy_end_run();
        }
        self.flypy.en_run_lower = self.flypy.en_run_lower.filter(|&at| at < self.flypy.en_run.len());
        self.flypy.en_run.push(c);
        self.flypy.en_run_ascii |= self.ascii;
    }

    pub(in crate::engine) fn flypy_start_run(&mut self, upper: char) {
        self.flypy_run_push(upper);
        self.flypy.en_run_lower = (self.english_lower_first && !self.ascii).then(|| self.flypy.en_run.len() - 1);
        self.pred_dirty = true;
    }

    pub(in crate::engine) fn flypy_restore_last_en_own(&mut self) {
        if let Some(last) = self.flypy.confirmed.last_mut()
            && let Some(own) = last.en_own.take()
        {
            last.word = own;
        }
    }

    pub(in crate::engine) fn flypy_mixed_english(&self) -> Option<String> {
        if !self.english {
            return None;
        }
        if self.flypy.confirmed.is_empty() {
            return self.mixed_english(0);
        }
        let last = self.flypy.confirmed.last().filter(|c| c.is_english)?;
        let w = last.en_own.as_deref().unwrap_or(&last.word);
        ((1..=16).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_alphanumeric())).then(|| w.to_string())
    }

    pub(in crate::engine) fn flypy_sync_mixed_prefix(
        english: bool,
        mixed: Option<&MixedTable>,
        confirmed: &mut [FlypyConfirmed],
        reading: &[String],
        expected_han: Option<&str>,
    ) {
        if !english {
            return;
        }
        let Some(table) = mixed else { return };
        let Some(last) = confirmed.last_mut().filter(|c| c.is_english) else { return };
        let Some(full) = table.get(&last.word, reading) else { return };
        if let Some(han) = expected_han
            && full.get(last.word.len()..) != Some(han)
        {
            return;
        }
        let Some(prefix) = full.get(..last.word.len()) else { return };
        if prefix != last.word {
            let old = std::mem::replace(&mut last.word, prefix.to_string());
            last.en_own = Some(old);
        }
    }

    pub(in crate::engine) fn flypy_sync_mixed_casing_parts(
        english: bool,
        mixed: Option<&MixedTable>,
        decoded: &[FlypyDecodedWord],
        confirmed: &mut [FlypyConfirmed],
    ) {
        let Some(first) = decoded.first().filter(|d| d.is_mixed) else { return };
        Self::flypy_sync_mixed_prefix(english, mixed, confirmed, &first.reading, None);
    }

    pub(in crate::engine) fn flypy_sync_mixed_casing(&mut self) {
        Self::flypy_sync_mixed_casing_parts(
            self.english,
            self.mixed.as_deref(),
            &self.flypy.decoded,
            &mut self.flypy.confirmed,
        );
    }

    pub(in crate::engine) fn flypy_en_completions(&mut self, prefix: &str, cap: usize) -> Vec<String> {
        let index = self.english_index();
        let mut hits: Vec<(&str, Option<u64>)> = index.completions(prefix).collect();
        let order = |a: &(&str, Option<u64>), b: &(&str, Option<u64>)| b.1.cmp(&a.1).then(a.0.cmp(b.0));
        if cap > 0 && hits.len() > cap {
            hits.select_nth_unstable_by(cap - 1, order);
            hits.truncate(cap);
        }
        hits.sort_by(order);
        hits.into_iter()
            .map(|(w, _)| english_table().get(w).map_or_else(|| w.to_string(), |o| (*o).to_string()))
            .collect()
    }

    /// Classifies a lowercase ASCII slice for Flypy raw-English matching: `(valid_bounds, official_writing, in_auto_table)`.
    pub(in crate::engine) fn flypy_english_match(&self, s: &str) -> (bool, Option<&'static str>, bool) {
        if !(2..=ENGLISH_RUN_MAX).contains(&s.len()) || !s.bytes().all(|b| b.is_ascii_lowercase()) {
            return (false, None, false);
        }
        let official = english_table().get(s).copied();
        let in_auto = s.len() >= 3 && self.auto_table.as_ref().is_some_and(|t| t.has(s));
        (true, official, in_auto)
    }
    pub(in crate::engine) fn flypy_raw_english_items(
        &mut self,
        segs: &[crate::flypy::FlySeg],
        decoded_n: usize,
    ) -> (bool, Vec<(String, bool)>) {
        if !self.english {
            return (false, Vec::new());
        }
        let raw = self.flypy.raw_buf.clone();
        let (ok, official, in_auto) = self.flypy_english_match(&raw);
        if !ok {
            return (false, Vec::new());
        }
        let has_raw = segs.iter().any(|s| matches!(s, crate::flypy::FlySeg::Raw { .. }));
        if !(has_raw || official.is_some() || in_auto) {
            return (false, Vec::new());
        }
        let promote = decoded_n == 0 || (has_raw && (official.is_some() || in_auto));
        let mut items: Vec<(String, bool)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if let Some(w) = official {
            seen.insert(w.to_string());
            items.push((w.to_string(), false));
        }
        if seen.insert(raw.clone()) {
            items.push((raw.clone(), true));
        }
        if decoded_n == 0 && has_raw && self.predict_on && self.en_complete {
            const RAW_EN_COMPLETE_CAP: usize = 5;
            for word in self.flypy_en_completions(&raw, RAW_EN_COMPLETE_CAP) {
                if seen.insert(word.clone()) {
                    items.push((word, false));
                }
            }
        }
        (promote, items)
    }

    pub(in crate::engine) fn flypy_raw_mixed_items(
        &self,
        segs: &[crate::flypy::FlySeg],
        decoded_n: usize,
        trailing_key: Option<char>,
        has_full_lex_word: bool,
    ) -> (bool, Vec<(String, usize)>) {
        if !self.english {
            return (false, Vec::new());
        }
        let Some(table) = self.mixed.as_deref() else {
            return (false, Vec::new());
        };
        let has_raw = segs.iter().any(|s| matches!(s, crate::flypy::FlySeg::Raw { .. }));
        let (whole_ok, whole_off, whole_auto) = self.flypy_english_match(&self.flypy.raw_buf);
        let whole_en_known = whole_ok && (whole_off.is_some() || whole_auto);
        let raw_len = self.flypy.raw_buf.len();
        let hits: Vec<(usize, usize, String)> = table
            .match_flypy_raw(&self.shuangpin_scheme, &self.flypy.raw_buf)
            .into_iter()
            .filter(|m| m.en_len >= 2 || (m.en_len == 1 && has_raw && decoded_n == 0))
            .map(|m| (m.en_len, m.key_len, m.writing.to_string()))
            .collect();
        let Some(&(first_en_len, first_key_len, _)) = hits.first() else {
            return (false, Vec::new());
        };
        let promote = !whole_en_known
            && ((has_raw && decoded_n == 0)
                || (first_en_len >= 2
                    && first_key_len == raw_len
                    && (has_raw || trailing_key.is_some() || !has_full_lex_word)));
        let items = hits.into_iter().map(|(_, key_len, writing)| (writing, key_len)).collect();
        (promote, items)
    }

    /// When a valid Flypy Chinese prefix is followed by raw segments forming an English or mixed word
    /// (e.g. `dcgithub`, `dcrust`, `dcchatgpt`, `vegecpvi`), returns the prefix syllable count `k` (`1..=n`).
    pub(in crate::engine) fn flypy_trailing_en_split(&self, segs: &[crate::flypy::FlySeg], n: usize) -> Option<usize> {
        if !self.english || n == 0 || !segs.iter().any(|s| matches!(s, crate::flypy::FlySeg::Raw { .. })) {
            return None;
        }
        let (whole_ok, whole_off, whole_auto) = self.flypy_english_match(&self.flypy.raw_buf);
        let whole_mixed = self.mixed.as_deref().is_some_and(|t| {
            t.match_flypy_raw(&self.shuangpin_scheme, &self.flypy.raw_buf)
                .iter()
                .any(|m| m.en_len >= 2 && m.key_len == self.flypy.raw_buf.len())
        });
        if (whole_ok && (whole_off.is_some() || whole_auto)) || whole_mixed {
            return None;
        }
        for k in (1..=n).rev() {
            let Some(tail) = self.flypy.raw_buf.get(2 * k..) else { continue };
            let (ok, official, in_auto) = self.flypy_english_match(tail);
            let tail_mixed = self.mixed.as_deref().is_some_and(|t| {
                t.match_flypy_raw(&self.shuangpin_scheme, tail).iter().any(|m| m.en_len >= 2 && m.key_len == tail.len())
            });
            if (ok && (official.is_some() || in_auto)) || tail_mixed {
                return Some(k);
            }
        }
        None
    }
}
