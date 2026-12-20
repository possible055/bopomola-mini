use super::{Error, Lexicon, Syls, WordBuf};
use crate::{flypy, fuzzy, BEAM, PER_KEY};
use std::collections::{HashMap, HashSet};

pub trait Learner {
    fn bonus(&mut self, _prev: &str, _key: &[String], _word: &str) -> f64 {
        0.0
    }
    fn observe(&mut self, _prev: &str, _syls: &[String], _right: &str) {}
}

pub struct NoLearning;
impl Learner for NoLearning {}

pub struct GlobalBoost<'a> {
    lex: &'a Lexicon,
    top: HashMap<Syls, String>,
}
impl<'a> GlobalBoost<'a> {
    pub fn new(lex: &'a Lexicon) -> Self {
        GlobalBoost { lex, top: HashMap::new() }
    }
}
impl Learner for GlobalBoost<'_> {
    fn bonus(&mut self, _prev: &str, key: &[String], word: &str) -> f64 {
        if self.top.get(key).map(String::as_str) != Some(word) {
            return 0.0;
        }
        self.lex.best_score(key) - self.lex.word_score(key, word) + 0.01
    }
    fn observe(&mut self, _prev: &str, syls: &[String], right: &str) {
        self.top.insert(syls.to_vec(), right.to_string());
    }
}

pub struct ContextKeyed<'a> {
    lex: &'a Lexicon,
    mem: HashMap<(String, Syls), String>,
}
impl<'a> ContextKeyed<'a> {
    pub fn new(lex: &'a Lexicon) -> Self {
        ContextKeyed { lex, mem: HashMap::new() }
    }
}
impl Learner for ContextKeyed<'_> {
    fn bonus(&mut self, prev: &str, key: &[String], word: &str) -> f64 {
        if self.mem.get(&(prev.to_string(), key.to_vec())).map(String::as_str) != Some(word) {
            return 0.0;
        }
        self.lex.best_score(key) - self.lex.word_score(key, word) + 0.01
    }
    fn observe(&mut self, prev: &str, syls: &[String], right: &str) {
        self.mem.insert((prev.to_string(), syls.to_vec()), right.to_string());
    }
}

pub struct Promotion<'a> {
    base: GlobalBoost<'a>,
    count: HashMap<(Syls, String), u32>,
}
impl<'a> Promotion<'a> {
    const TEMP_BONUS: f64 = 0.5;
    const PROMOTE_AT: u32 = 3;
    pub fn new(lex: &'a Lexicon) -> Self {
        Promotion { base: GlobalBoost::new(lex), count: HashMap::new() }
    }
}
impl Learner for Promotion<'_> {
    fn bonus(&mut self, prev: &str, key: &[String], word: &str) -> f64 {
        let c = self.count.get(&(key.to_vec(), word.to_string())).copied().unwrap_or(0);
        if c >= Self::PROMOTE_AT {
            // Side effect kept from the prototype: bonus() itself promotes.
            self.base.top.insert(key.to_vec(), word.to_string());
            return self.base.bonus(prev, key, word);
        }
        if c > 0 {
            Self::TEMP_BONUS
        } else {
            0.0
        }
    }
    fn observe(&mut self, _prev: &str, syls: &[String], right: &str) {
        *self.count.entry((syls.to_vec(), right.to_string())).or_insert(0) += 1;
    }
}

/// Beam N-best, best first. Each hypothesis is (score, words).
pub fn decode(lex: &Lexicon, syls: &[String], learner: &mut dyn Learner) -> Result<Vec<(f64, Vec<String>)>, Error> {
    decode_beam(lex, syls, learner, BEAM)
}

pub fn decode_beam(
    lex: &Lexicon,
    syls: &[String],
    learner: &mut dyn Learner,
    beam: usize,
) -> Result<Vec<(f64, Vec<String>)>, Error> {
    let n = syls.len();
    let ids = lex.ids(syls);
    // hyps[i]: (score, surface, words)
    let mut hyps: Vec<Vec<(f64, String, Vec<String>)>> = vec![Vec::new(); n + 1];
    hyps[0].push((0.0, String::new(), Vec::new()));
    for i in 1..=n {
        // Insertion-ordered map: index by surface, replacement keeps the slot (Python dict).
        let mut cand: Vec<(f64, String, Vec<String>)> = Vec::new();
        let mut idx: HashMap<String, usize> = HashMap::new();
        for l in 1..=lex.max_len.min(i) {
            let key = &syls[i - l..i];
            let Some(r) = lex.find(&ids[i - l..i]) else { continue };
            if hyps[i - l].is_empty() {
                continue;
            }
            for (word, lp) in lex.reading_entries(r).take(PER_KEY) {
                for (s, surf, ws) in &hyps[i - l] {
                    let prev = ws.last().map(String::as_str).unwrap_or("<s>");
                    let sc = (s + lp) + learner.bonus(prev, key, &word);
                    let surface = format!("{surf}{word}");
                    match idx.get(&surface) {
                        Some(&p) if sc.partial_cmp(&cand[p].0) != Some(std::cmp::Ordering::Greater) => {}
                        found => {
                            let mut nw = ws.clone();
                            nw.push(word.to_string());
                            match found {
                                Some(&p) => cand[p] = (sc, surface, nw),
                                None => {
                                    idx.insert(surface.clone(), cand.len());
                                    cand.push((sc, surface, nw));
                                }
                            }
                        }
                    }
                }
            }
        }
        // Stable descending sort == heapq.nlargest tie behavior.
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        cand.truncate(beam);
        hyps[i] = cand;
    }
    let out = std::mem::take(&mut hyps[n]);
    if out.is_empty() {
        return Err(Error::NoPath { len: n });
    }
    Ok(out.into_iter().map(|(s, _, w)| (s, w)).collect())
}

/// Unigram beam decoder over complete Flypy (`Full`) segments (used when no LM is loaded).
/// Each item in a winning path carries `(word, span_len, toned_reading, is_fuzzy_sound)`.
pub fn decode_beam_toneless(
    lex: &Lexicon,
    segs: &[flypy::FlySeg],
    beam: usize,
    colloq: bool,
    fuzzy: u32,
) -> Result<Vec<(f64, Vec<(String, usize, Vec<String>, bool)>)>, Error> {
    let n = segs.len();
    if n == 0 {
        return Err(Error::NoPath { len: 0 });
    }
    let tl = lex.toneless();
    let sound_mask = fuzzy & fuzzy::FUZZY_SOUND;
    let mut hyps: Vec<Vec<(f64, String, Vec<(WordBuf<'_>, usize, flypy::TonelessSourceId, bool)>)>> =
        vec![Vec::new(); n + 1];
    hyps[0].push((0.0, String::new(), Vec::new()));
    let mut scratch = String::new();

    for i in 1..=n {
        let mut cand: Vec<(f64, String, Vec<(WordBuf<'_>, usize, flypy::TonelessSourceId, bool)>)> = Vec::new();
        let mut idx: HashMap<String, usize> = HashMap::new();
        for l in 1..=tl.max_len(colloq).min(i) {
            if hyps[i - l].is_empty() {
                continue;
            }
            let span_segs = &segs[i - l..i];
            let combos = tl.span_body_combos(span_segs);
            let fuzzy_combos = if sound_mask != 0 { tl.span_fuzzy_indexed(span_segs, sound_mask) } else { Vec::new() };
            if combos.is_empty() && fuzzy_combos.is_empty() {
                continue;
            }
            let mut exact_best: HashMap<WordBuf<'_>, (f64, flypy::TonelessSourceId, usize)> = HashMap::new();
            let mut exact_seq = 0usize;
            let norm_zero = |sc: f64| if sc == 0.0 { 0.0 } else { sc };
            let cmp_cand = |a: &(WordBuf<'_>, f64, flypy::TonelessSourceId, bool, usize),
                            b: &(WordBuf<'_>, f64, flypy::TonelessSourceId, bool, usize)| {
                b.1.partial_cmp(&a.1).unwrap_or_else(|| b.1.total_cmp(&a.1)).then_with(|| a.4.cmp(&b.4))
            };

            for combo in &combos {
                for &sid in tl.find_exact(combo) {
                    if sid.is_colloq() && !colloq {
                        continue;
                    }
                    let range = lex.source_range(sid);
                    for p in range.take(PER_KEY) {
                        let word = lex.word(p);
                        let sc = norm_zero(lex.ent(p).score);
                        match exact_best.get_mut(word.as_str()) {
                            Some(entry) => {
                                if sc > entry.0 {
                                    entry.0 = sc;
                                    entry.1 = sid;
                                    entry.2 = exact_seq;
                                    exact_seq += 1;
                                }
                            }
                            None => {
                                exact_best.insert(word, (sc, sid, exact_seq));
                                exact_seq += 1;
                            }
                        }
                    }
                }
            }
            let mut exact_list: Vec<(WordBuf<'_>, f64, flypy::TonelessSourceId, bool, usize)> =
                exact_best.into_iter().map(|(word, (sc, sid, seq))| (word, sc, sid, false, seq)).collect();
            exact_list.sort_by(cmp_cand);
            exact_list.truncate(PER_KEY * 2);
            let exact_words: HashSet<WordBuf<'_>> = exact_list.iter().map(|(w, ..)| w.clone()).collect();

            let mut fuzzy_list: Vec<(WordBuf<'_>, f64, flypy::TonelessSourceId, bool, usize)> = Vec::new();
            if !fuzzy_combos.is_empty() {
                let mut f_best: HashMap<WordBuf<'_>, (f64, flypy::TonelessSourceId, usize)> = HashMap::new();
                for fcombo in &fuzzy_combos {
                    for &sid in tl.find_exact(fcombo) {
                        if sid.is_colloq() {
                            continue;
                        }
                        let range = lex.range(sid.id());
                        for p in range.take(PER_KEY) {
                            let word = lex.word(p);
                            if exact_words.contains(word.as_str()) {
                                continue;
                            }
                            let ent = lex.ent(p);
                            let sc = norm_zero(ent.score - fuzzy::DELTA_SOUND);
                            // Tie order is the winning row's place in the lexicon (the word pool grows in load order),
                            // not the walk order over reading buckets; a score tie between readings keeps the earlier row.
                            let at = ent.off as usize;
                            match f_best.get_mut(word.as_str()) {
                                Some(entry) => {
                                    if sc > entry.0 || (sc == entry.0 && at < entry.2) {
                                        *entry = (sc, sid, at);
                                    }
                                }
                                None => {
                                    f_best.insert(word, (sc, sid, at));
                                }
                            }
                        }
                    }
                }
                fuzzy_list = f_best.into_iter().map(|(word, (sc, sid, seq))| (word, sc, sid, true, seq)).collect();
                fuzzy_list.sort_by(cmp_cand);
                fuzzy_list.truncate(PER_KEY);
            }

            for (word, lp, sid, sound, _) in exact_list.into_iter().chain(fuzzy_list) {
                for (s, surf, ws) in &hyps[i - l] {
                    let sc = s + lp;
                    scratch.clear();
                    scratch.push_str(surf);
                    scratch.push_str(&word);
                    match idx.get(scratch.as_str()) {
                        Some(&p) if sc.partial_cmp(&cand[p].0) != Some(std::cmp::Ordering::Greater) => {}
                        found => {
                            let mut nw = Vec::with_capacity(ws.len() + 1);
                            nw.extend_from_slice(ws);
                            nw.push((word.clone(), l, sid, sound));
                            let surface = scratch.clone();
                            match found {
                                Some(&p) => cand[p] = (sc, surface, nw),
                                None => {
                                    idx.insert(surface.clone(), cand.len());
                                    cand.push((sc, surface, nw));
                                }
                            }
                        }
                    }
                }
            }
        }
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        cand.truncate(beam);
        hyps[i] = cand;
    }
    let out = std::mem::take(&mut hyps[n]);
    if out.is_empty() {
        return Err(Error::NoPath { len: n });
    }
    Ok(out
        .into_iter()
        .map(|(s, _, ws)| {
            (s, ws.into_iter().map(|(w, l, sid, f)| (w.to_string(), l, lex.source_reading(sid), f)).collect())
        })
        .collect())
}

impl Lexicon {
    fn collect_toneless_bucket(
        &self,
        tl: &flypy::TonelessIndex,
        key: &[u32],
        span_len: usize,
        colloq: bool,
        cap: Option<usize>,
        items: &mut Vec<flypy::TonelessCand>,
    ) {
        for &sid in tl.find_exact(key) {
            if sid.is_colloq() && !colloq {
                continue;
            }
            let reading = self.source_reading(sid);
            let range = self.source_range(sid);
            for p in range.take(cap.unwrap_or(usize::MAX)) {
                items.push(flypy::TonelessCand {
                    word: self.word(p).to_string(),
                    span_len,
                    reading: reading.clone(),
                    score: self.ent(p).score,
                    learned_new: false,
                });
            }
        }
    }

    /// Trailing-key completions for Double Pinyin without a loaded language model:
    /// exact `(n + 1)`-syllable lexicon/new-word matches plus multi-word tail-lexicon re-segmentations.
    #[allow(clippy::too_many_arguments)]
    pub fn flypy_trailing_completions(
        &self,
        segs: &[flypy::FlySeg],
        tail_key: char,
        fkb: &flypy::FirstKeyBodies,
        decoded: &[flypy::FlypyDecodedSlice<'_>],
        exact_cands: &[flypy::TonelessCand],
        colloq: bool,
        new_words: &[(&[String], &str, f64)],
    ) -> Vec<flypy::FlypyCompletion> {
        let mut out_comp: Vec<flypy::FlypyCompletion> = exact_cands
            .iter()
            .filter(|c| c.span_len == segs.len() + 1)
            .map(|c| flypy::FlypyCompletion {
                word: c.word.clone(),
                span_len: c.span_len,
                reading: c.reading.clone(),
                score: c.score,
                learned_weight: 0.0,
                learned_new: c.learned_new,
                exact_trailing: true,
                is_lexicon_word: true,
            })
            .collect();
        if decoded.len() < 2 || decoded.iter().any(|d| d.reading.is_empty()) {
            return out_comp;
        }
        let n = segs.len();
        let k = decoded.len();
        let tail_start = n.saturating_sub(decoded[k - 1].span_len);
        if tail_start == 0 || tail_start >= n {
            return out_comp;
        }
        let tail_prefix_text: String = decoded[..k - 1].iter().map(|d| d.word).collect();
        let tail_prefix_reading: Vec<String> =
            decoded[..k - 1].iter().flat_map(|d| d.reading.iter().cloned()).collect();
        let tail_cands = self.toneless_candidates(&segs[tail_start..n], Some(tail_key), fkb, colloq, 0, new_words);
        let target_tail_len = (n - tail_start) + 1;
        for c in tail_cands.into_iter().filter(|c| c.span_len == target_tail_len).take(4) {
            let full_word = format!("{tail_prefix_text}{}", c.word);
            if !out_comp.iter().any(|e| e.word == full_word) {
                let mut full_reading = tail_prefix_reading.clone();
                full_reading.extend(c.reading);
                out_comp.push(flypy::FlypyCompletion {
                    word: full_word,
                    span_len: full_reading.len(),
                    reading: full_reading,
                    score: c.score,
                    learned_weight: 0.0,
                    learned_new: false,
                    exact_trailing: true,
                    is_lexicon_word: true,
                });
            }
        }
        out_comp
    }

    /// Unigram candidate list for Double Pinyin without a loaded LM: longer spans first (`l = n..=1`),
    /// or single-key / trailing `(n + 1)`-syllable matches (`incomplete_key`).
    pub fn toneless_candidates(
        &self,
        segs: &[flypy::FlySeg],
        incomplete_key: Option<char>,
        fkb: &flypy::FirstKeyBodies,
        colloq: bool,
        fuzzy: u32,
        new_words: &[(&[String], &str, f64)],
    ) -> Vec<flypy::TonelessCand> {
        let tl = self.toneless();
        let sound_mask = fuzzy & fuzzy::FUZZY_SOUND;
        let mut out = Vec::new();
        let mut seen: HashSet<(String, usize)> = HashSet::new();

        if let Some(key) = incomplete_key {
            let target_len = segs.len() + 1;
            let mut trailing_items = Vec::new();
            if segs.is_empty() {
                for &bid in fkb.get(key) {
                    self.collect_toneless_bucket(tl, &[bid], 1, colloq, Some(PER_KEY), &mut trailing_items);
                }
            } else {
                if target_len <= tl.max_len(colloq) {
                    for combo in tl.span_trailing_exact_combos(segs, key, fkb) {
                        self.collect_toneless_bucket(
                            tl,
                            &combo,
                            target_len,
                            colloq,
                            Some(PER_KEY),
                            &mut trailing_items,
                        );
                    }
                }
                for &(reading, word, wt) in new_words {
                    if wt >= crate::learn::ACTIVE
                        && tl.reading_matches_segs_and_tail(reading, segs, key, fkb)
                        && !self.has_with(reading, word, colloq)
                    {
                        trailing_items.push(flypy::TonelessCand {
                            word: word.to_string(),
                            span_len: target_len,
                            reading: reading.to_vec(),
                            score: crate::learn::newword_score(wt),
                            learned_new: true,
                        });
                    }
                }
            }
            trailing_items.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            for c in trailing_items {
                if seen.insert((c.word.clone(), c.span_len)) {
                    out.push(c);
                }
            }
            if segs.is_empty() {
                return out;
            }
        }

        let n = segs.len();
        let max_l = tl.max_len(colloq).max(new_words.iter().map(|(r, ..)| r.len()).max().unwrap_or(0));
        for l in (1..=n.min(max_l)).rev() {
            let span_segs = &segs[..l];
            let mut span_items: Vec<flypy::TonelessCand> = Vec::new();
            for combo in &tl.span_body_combos(span_segs) {
                self.collect_toneless_bucket(tl, combo, l, colloq, None, &mut span_items);
            }
            for &(reading, word, wt) in new_words {
                if flypy::reading_matches_segs(reading, span_segs) && !self.has_with(reading, word, colloq) {
                    span_items.push(flypy::TonelessCand {
                        word: word.to_string(),
                        span_len: l,
                        reading: reading.to_vec(),
                        score: crate::learn::newword_score(wt),
                        learned_new: true,
                    });
                }
            }
            if sound_mask != 0 {
                let exact_words: HashSet<&str> = span_items.iter().map(|c| c.word.as_str()).collect();
                let mut f_items = Vec::new();
                for fcombo in tl.span_fuzzy_indexed(span_segs, sound_mask) {
                    for &sid in tl.find_exact(&fcombo) {
                        if sid.is_colloq() {
                            continue;
                        }
                        let mut reading_opt: Option<Vec<String>> = None;
                        for p in self.range(sid.id()) {
                            let w = self.word(p);
                            if !exact_words.contains(w.as_str()) {
                                let reading = reading_opt.get_or_insert_with(|| self.reading_key_names(sid.id()));
                                f_items.push(flypy::TonelessCand {
                                    word: w.to_string(),
                                    span_len: l,
                                    reading: reading.clone(),
                                    score: self.ent(p).score - fuzzy::DELTA_SOUND,
                                    learned_new: false,
                                });
                            }
                        }
                    }
                }
                span_items.extend(f_items);
            }
            span_items.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            for c in span_items {
                if seen.insert((c.word.clone(), c.span_len)) {
                    out.push(c);
                }
            }
        }
        out
    }
}
