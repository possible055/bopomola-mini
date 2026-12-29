// Adapted from Nanako0129/BopoMola v1.4.0 (Apache-2.0) for Mini's capped layers and startup views.
use super::CappedLexicon;
use crate::lm::Lm;
use crate::reading::ReadingDecode;
use std::collections::HashMap;

const NO_ID: u32 = u32::MAX;

pub(super) struct OneSyllable {
    /// (capped entry start, length, first slot in ids), ordered by entry start.
    ranges: Vec<(u32, u32, u32)>,
    ids: Vec<u32>,
    /// Only slots whose term differs from positive zero.
    terms: Vec<(u32, f64)>,
}

fn only_char(word: &str) -> Option<char> {
    let mut chars = word.chars();
    chars.next().filter(|_| chars.next().is_none())
}

impl OneSyllable {
    fn build(capped: &CappedLexicon, lm: &Lm, rd: &ReadingDecode) -> Self {
        let lv = capped.base.startup_view();
        let mv = lm.startup_view();
        let core = &capped.core.ents;
        let mapped = core.temp_map();
        let model_id = |word: &str| {
            let forced = capped.packs.binary_search_by(|&(off, len)| lv.str_at(off, len).as_str().cmp(word)).is_ok();
            if forced { NO_ID } else { mv.word_id(word).unwrap_or(NO_ID) }
        };
        let mut readings = lv.single_readings();
        readings.sort_unstable_by_key(|(_, range)| range.start);
        let n = readings.iter().map(|(_, range)| range.len()).sum();
        let mut ranges = Vec::with_capacity(readings.len());
        let mut ids = Vec::with_capacity(n);
        let mut chars = Vec::with_capacity(n);
        let mut scores = HashMap::new();
        for (_, range) in &readings {
            ranges.push((range.start as u32, range.len() as u32, ids.len() as u32));
            scores.clear();
            for p in range.clone() {
                let (word, score) = lv.entry(p);
                if let Some(c) = only_char(&word) {
                    scores.entry(c).or_insert(score);
                }
            }

            // The first plain row determines the score, but the decoder sees the capped order.
            let entries;
            let slice = if range.start < core.len() {
                entries = core.to_vec_with_map(range.clone(), mapped.as_ref());
                &entries[..]
            } else {
                &capped.layer.ents[range.start - core.len()..range.end - core.len()]
            };
            for e in slice {
                let word = lv.str_at(e.off, e.len);
                if let Some(c) = only_char(&word) {
                    chars.push((c, ids.len() as u32, scores[&c]));
                    ids.push(NO_ID);
                } else {
                    ids.push(model_id(&word));
                }
            }
        }

        chars.sort_unstable_by_key(|&(c, _, _)| c);
        let mut terms = Vec::new();
        let mut buf = [0; 4];
        for group in chars.chunk_by(|a, b| a.0 == b.0) {
            let word = group[0].0.encode_utf8(&mut buf);
            let best = lv.best_word_score(word);
            let id = model_id(word);
            for &(_, slot, score) in group {
                ids[slot as usize] = id;
                let r = ranges.partition_point(|&(_, _, first)| first <= slot) - 1;
                let syl = &capped.base.syl_names()[readings[r].0 as usize];
                let term = rd.term_of(&capped.base, syl, word, score, best);
                if term.to_bits() != 0 {
                    terms.push((slot, term));
                }
            }
        }
        terms.sort_unstable_by_key(|&(slot, _)| slot);
        terms.shrink_to_fit();
        Self { ranges, ids, terms }
    }

    fn slot(&self, pos: usize) -> Option<u32> {
        let i = self.ranges.partition_point(|&(start, _, _)| start as usize <= pos);
        let &(start, len, first) = self.ranges.get(i.checked_sub(1)?)?;
        let offset = pos - start as usize;
        (offset < len as usize).then(|| first + offset as u32)
    }
}

impl CappedLexicon {
    pub(crate) fn with_one_syllable(mut self, lm: &Lm) -> Self {
        debug_assert_eq!(self.built_for, lm.identity());
        self.one_syllable = self.reading.as_ref().map(|rd| OneSyllable::build(&self, lm, rd));
        self
    }

    pub(in crate::lm) fn term_at(&self, rd: &ReadingDecode, pos: usize, syl: &str, word: &str) -> f64 {
        if let Some(table) = &self.one_syllable
            && let Some(slot) = table.slot(pos)
        {
            return table.terms.binary_search_by_key(&slot, |&(s, _)| s).map_or(0.0, |i| table.terms[i].1);
        }
        rd.term(&self.base, syl, word)
    }

    pub(in crate::lm) fn model_id_at(&self, lm: &Lm, pos: Option<usize>, word: &str) -> Option<u32> {
        if let Some(table) = &self.one_syllable
            && let Some(slot) = pos.and_then(|p| table.slot(p))
        {
            let id = table.ids[slot as usize];
            return (id != NO_ID).then_some(id);
        }
        self.model_id(lm, word)
    }
}
