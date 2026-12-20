use super::{Lexicon, WordBuf};
use crate::{fuzzy, tone3};
use std::collections::{HashMap, HashSet};

impl Lexicon {
    /// The tolerance tables, built on first use. An adjacent-key alternative must have a one-syllable entry (the interned syllables
    /// include the packs', and a pack word may be the only place a syllable stands): the decoder reads an unknown syllable alone through
    /// its alternatives' one-syllable entries, so an alternative without one could leave a composition no path covers.
    pub(crate) fn tol(&self) -> &fuzzy::Tolerance {
        self.tol.get_or_init(|| {
            let single: HashSet<u32> = self.single_readings().into_iter().map(|(s, _)| s).collect();
            fuzzy::Tolerance::build(self.syl_names(), &single)
        })
    }

    /// Fuzzy sound (bits 0-3 of `flags`): the other lexicon syllables that read as `syl` once the enabled pairs are merged,
    /// sorted by name. Empty for a syllable the lexicon does not have.
    pub fn sound_alts(&self, syl: &str, flags: u32) -> Vec<&str> {
        let Some(id) = self.syl_id(syl) else { return Vec::new() };
        self.tol().sound(id, flags).iter().map(|&i| self.syl_names()[i as usize].as_str()).collect()
    }

    /// Adjacent key: the lexicon syllables that show as `shown` when one key of them is typed as a left/right neighbour in the
    /// same keyboard row (standard layout, composer columns applied), sorted by name.
    pub fn adjacent_alts(&self, shown: &str) -> Vec<&str> {
        self.tol().adjacent(shown).iter().map(|&i| self.syl_names()[i as usize].as_str()).collect()
    }

    /// One symbol (bit 5): the lexicon syllables that show as the unknown `shown` when one symbol of them is replaced by another of its column
    /// (docs/spec/decoder.md §6.2), sorted by name. Empty for a syllable the lexicon has.
    pub fn one_sym_alts(&self, shown: &str) -> Vec<&str> {
        self.tol().one_sym(shown).iter().map(|&i| self.syl_names()[i as usize].as_str()).collect()
    }

    /// The lexicon syllables an unknown syllable `syl` is read through under `flags` (docs/spec/decoder.md §6.3): without bit 5 only
    /// the adjacent-key table (the table of every flags value before bit 5 existed: never `one_sym`); bit 5 alone only the one-symbol table; both bits the
    /// adjacent table first and, with `extra`, the one-symbol syllables the adjacent table does not hold (the second source, a larger penalty).
    fn unknown_alts(&self, syl: &str, flags: u32, extra: bool) -> Vec<u32> {
        let one = flags & fuzzy::FUZZY_ONE_SYM != 0;
        let both = one && flags & fuzzy::FUZZY_ADJACENT != 0;
        if extra {
            let adj = self.tol().adjacent(syl);
            return if both {
                self.tol().one_sym(syl).iter().copied().filter(|a| !adj.contains(a)).collect()
            } else {
                Vec::new()
            };
        }
        if one && !both {
            self.tol().one_sym(syl).to_vec()
        } else {
            self.tol().adjacent(syl).to_vec()
        }
    }

    /// The readings (syllable ids) of the words a span may be tolerantly read as: exactly one syllable replaced. A span with an
    /// unknown syllable (id `u32::MAX`) replaces that syllable by its adjacent alternatives (none when it has two or more
    /// unknown ones); a span of known syllables replaces each syllable by its fuzzy-sound alternatives (`flags` bits 0-3).
    /// Order: position, then alternative name. The exact reading itself is never among them.
    ///
    /// `t3` is the span's slice of the sandhi position table (docs/spec/decoder.md §6.6; empty for none): an unknown syllable the table marks unaccepted (or an
    /// unaccepted tail) was accepted by the sandhi rule, not as a slip, so it has no adjacent reading here, whatever the adjacent bit says: it is read as Xˇ only.
    ///
    /// Bit 5 (docs/spec/decoder.md §6.4): see `unknown_alts`; `extra` asks for the second source of a span read through both bits.
    pub(crate) fn tolerant_readings(
        &self,
        ids: &[u32],
        syls: &[String],
        flags: u32,
        t3: &[tone3::Pos],
        extra: bool,
    ) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut put = |j: usize, alts: &[u32]| {
            for &a in alts {
                let mut r = ids.to_vec();
                r[j] = a;
                out.push(r);
            }
        };
        let unknown: Vec<usize> = (0..ids.len()).filter(|&j| ids[j] == u32::MAX).collect();
        match unknown[..] {
            [j] if t3.get(j).is_some_and(|p| p.unaccepted) => {}
            [j] => put(j, &self.unknown_alts(&syls[j], flags, extra)),
            [] if flags & fuzzy::FUZZY_SOUND != 0 && !extra => {
                (0..ids.len()).for_each(|j| put(j, self.tol().sound(ids[j], flags)))
            }
            _ => {}
        }
        out
    }

    /// The one place the words of a span's tolerant readings are chosen, for the decoder (`CappedLexicon::sources`) and the candidate
    /// window (`tolerant_words`) alike. Returns the tolerant readings that are lexicon readings, as (reading index, syllable ids), and
    /// the words found through them: not words of the typed reading, each at its best score over the readings (an earlier reading wins
    /// a tie), best first, at most `per_reading` taken from each reading's entries (after the typed reading's words are left out) and
    /// `total` kept. A word is (text, score, entry position, index into the readings). `entry` gives an entry position's word and score
    /// (the decoder's capped ones, or the lexicon's own). Nothing is looked up when the flags and the span allow no tolerant reading.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tolerant_pick<'a>(
        &self,
        ids: &[u32],
        syls: &[String],
        flags: u32,
        t3: &[tone3::Pos],
        per_reading: usize,
        total: usize,
        entry: impl Fn(usize) -> (WordBuf<'a>, f64),
    ) -> (Vec<(usize, Vec<u32>)>, Vec<(WordBuf<'a>, f64, usize, usize)>) {
        if flags & fuzzy::FUZZY_SOUND == 0 && !ids.contains(&u32::MAX) {
            return (Vec::new(), Vec::new());
        }
        self.pick(self.tolerant_readings(ids, syls, flags, t3, false), ids, per_reading, total, entry, &HashSet::new())
    }

    /// The second source of a span with an unknown syllable under both bit 4 and bit 5: the words of the one-symbol readings that the adjacent-key
    /// readings do not hold, without the words `taken` (those `tolerant_pick` found). Nothing under any other flags.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tolerant_pick_extra<'a>(
        &self,
        ids: &[u32],
        syls: &[String],
        flags: u32,
        t3: &[tone3::Pos],
        per_reading: usize,
        total: usize,
        entry: impl Fn(usize) -> (WordBuf<'a>, f64),
        taken: &HashSet<WordBuf<'a>>,
    ) -> (Vec<(usize, Vec<u32>)>, Vec<(WordBuf<'a>, f64, usize, usize)>) {
        if !ids.contains(&u32::MAX) || flags & fuzzy::FUZZY_ONE_SYM == 0 || flags & fuzzy::FUZZY_ADJACENT == 0 {
            return (Vec::new(), Vec::new());
        }
        self.pick(self.tolerant_readings(ids, syls, flags, t3, true), ids, per_reading, total, entry, taken)
    }

    /// The sandhi source of a span (docs/spec/decoder.md §6.6): `tolerant_pick` over the readings `tone3::readings` gives for the span's slice `t3` of the
    /// position table, instead of the fuzzy ones. Nothing is looked up when the span has no replacement.
    pub(crate) fn tone3_pick<'a>(
        &self,
        ids: &[u32],
        t3: &[tone3::Pos],
        per_reading: usize,
        total: usize,
        entry: impl Fn(usize) -> (WordBuf<'a>, f64),
    ) -> (Vec<(usize, Vec<u32>)>, Vec<(WordBuf<'a>, f64, usize, usize)>) {
        if !t3.iter().any(|p| p.alt.is_some()) {
            return (Vec::new(), Vec::new());
        }
        self.pick(tone3::readings(ids, t3), ids, per_reading, total, entry, &HashSet::new())
    }

    /// K (docs/spec/decoder.md §6.6): the one-syllable words of a neutral syllable's alternatives (`tone3::singles`), without the words in `taken` (those
    /// `tone3_pick` found under Xˇ, which keep their source and penalty). Nothing for a span of two or more syllables.
    pub(crate) fn single_pick<'a>(
        &self,
        ids: &[u32],
        t3: &[tone3::Pos],
        per_reading: usize,
        total: usize,
        entry: impl Fn(usize) -> (WordBuf<'a>, f64),
        taken: &HashSet<WordBuf<'a>>,
    ) -> (Vec<(usize, Vec<u32>)>, Vec<(WordBuf<'a>, f64, usize, usize)>) {
        let cands = tone3::singles(t3);
        if ids.len() != 1 || cands.is_empty() {
            return (Vec::new(), Vec::new());
        }
        self.pick(cands, ids, per_reading, total, entry, taken)
    }

    /// The neutral source (docs/spec/decoder.md §6.6): the multi-syllable words of `tone3::neutral_readings`, not words of the typed reading.
    pub(crate) fn neutral_pick<'a>(
        &self,
        ids: &[u32],
        t3: &[tone3::Pos],
        per_reading: usize,
        total: usize,
        entry: impl Fn(usize) -> (WordBuf<'a>, f64),
    ) -> (Vec<(usize, Vec<u32>)>, Vec<(WordBuf<'a>, f64, usize, usize)>) {
        let cands = tone3::neutral_readings(ids, t3);
        if cands.is_empty() {
            return (Vec::new(), Vec::new());
        }
        self.pick(cands, ids, per_reading, total, entry, &HashSet::new())
    }

    /// The pick of `tolerant_pick` over the candidate readings `cands` (syllable ids; those that are no lexicon reading are dropped).
    fn pick<'a>(
        &self,
        cands: Vec<Vec<u32>>,
        ids: &[u32],
        per_reading: usize,
        total: usize,
        entry: impl Fn(usize) -> (WordBuf<'a>, f64),
        taken: &HashSet<WordBuf<'a>>,
    ) -> (Vec<(usize, Vec<u32>)>, Vec<(WordBuf<'a>, f64, usize, usize)>) {
        let readings: Vec<(usize, Vec<u32>)> =
            cands.into_iter().filter_map(|k| self.find(&k).map(|r| (r, k))).collect();
        let mut exact: HashSet<WordBuf<'a>> =
            self.find(ids).into_iter().flat_map(|r| self.range(r)).map(|p| entry(p).0).collect();
        exact.extend(taken.iter().cloned());
        let mut best: HashMap<WordBuf<'a>, (f64, usize, usize)> = HashMap::new();
        let mut order: Vec<WordBuf<'a>> = Vec::new();
        for (a, (r, _)) in readings.iter().enumerate() {
            for p in self.range(*r).filter(|&p| !exact.contains(entry(p).0.as_str())).take(per_reading) {
                let (w, sc) = entry(p);
                match best.get(w.as_str()) {
                    Some(&(b, _, _)) if b >= sc => {}
                    Some(_) => {
                        best.insert(w, (sc, p, a));
                    }
                    None => {
                        order.push(w.clone());
                        best.insert(w, (sc, p, a));
                    }
                }
            }
        }
        let mut words: Vec<(WordBuf<'a>, f64, usize, usize)> = order
            .into_iter()
            .map(|w| {
                let (sc, p, a) = best[w.as_str()];
                (w, sc, p, a)
            })
            .collect();
        words.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        words.truncate(total);
        (readings, words)
    }

    /// Fuzzy input, candidate window: the words of the tolerant readings of `key` (see `tolerant_readings`) that are not words of
    /// the typed reading, each at its best score, best first, with the lexicon reading each was found under. The same choice as the
    /// decoder's (`tolerant_pick`), without the decoder's cap per reading: the window lists them all.
    /// The words of the sandhi source (`tone3_pick`, docs/spec/decoder.md §6.6) come after them, those not listed already: `t3` is the position table's slice
    /// for `key` (empty, or all empty positions, adds nothing).
    pub(crate) fn tolerant_words(
        &self,
        key: &[String],
        flags: u32,
        t3: &[tone3::Pos],
    ) -> Vec<(WordBuf<'_>, Vec<String>)> {
        let ids = self.ids(key);
        let entry = |p: usize| self.entry(p);
        let name = |r: &[u32]| r.iter().map(|&i| self.syl_names()[i as usize].clone()).collect::<Vec<String>>();
        let (readings, words) = self.tolerant_pick(&ids, key, flags, t3, usize::MAX, usize::MAX, entry);
        // Both bit 4 and bit 5: the adjacent-key words are listed first, then the one-symbol words they do not hold (docs/spec/decoder.md §6.4).
        let taken: HashSet<WordBuf<'_>> = words.iter().map(|w| w.0.clone()).collect();
        let (extra_readings, extra_words) =
            self.tolerant_pick_extra(&ids, key, flags, t3, usize::MAX, usize::MAX, entry, &taken);
        let mut out: Vec<(WordBuf<'_>, Vec<String>)> =
            words.into_iter().map(|(w, _, _, a)| (w, name(&readings[a].1))).collect();
        out.extend(extra_words.into_iter().map(|(w, _, _, a)| (w, name(&extra_readings[a].1))));
        let (readings, words) = self.tone3_pick(&ids, t3, usize::MAX, usize::MAX, entry);
        let taken: HashSet<WordBuf<'_>> = words.iter().map(|w| w.0.clone()).collect();
        // Then K's one-syllable words and the neutral source's, the order the decoder reads them in.
        for (readings, words) in [
            (readings, words),
            self.single_pick(&ids, t3, usize::MAX, usize::MAX, entry, &taken),
            self.neutral_pick(&ids, t3, usize::MAX, usize::MAX, entry),
        ] {
            for (w, _, _, a) in words {
                if !out.iter().any(|(x, _)| *x == w) {
                    out.push((w, name(&readings[a].1)));
                }
            }
        }
        out
    }

    /// The readings a decoded path used over the typed syllables `syls`: `words` are its (word, syllable count) in order. A word read through an
    /// adjacent-key alternative of an unknown syllable (`tolerant_words`) is given under the lexicon reading it was found under, every other word under
    /// the typed syllables. What `tinylm::manual_mask` matches the manual words against, so a manual word the n-gram's first choice holds through a
    /// tolerated reading is protected too (docs/spec/decoder.md §7). `syls` itself when the words do not cover it.
    ///
    /// `t3` is the position table of `syls` (`tone3::positions`, docs/spec/decoder.md §6.6): a word read through the sandhi source is given under the lexicon
    /// reading it was found under too. An empty `t3` (or all empty positions) is the table of the switch off.
    pub fn path_readings<'a>(
        &self,
        syls: &[String],
        words: impl IntoIterator<Item = (&'a str, usize)>,
        t3: &[tone3::Pos],
    ) -> Vec<String> {
        self.path_readings_with_fuzzy(syls, words, t3, 0)
    }

    /// `path_readings` with the flags the path was decoded under (docs/spec/decoder.md §7): bit 5 reads an unknown syllable through the
    /// one-symbol table, bits 4 and 5 through both. The sound bits (0-3) are masked out, so they never reach the readings (and the manual-word mask).
    pub fn path_readings_with_fuzzy<'a>(
        &self,
        syls: &[String],
        words: impl IntoIterator<Item = (&'a str, usize)>,
        t3: &[tone3::Pos],
        flags: u32,
    ) -> Vec<String> {
        let flags = flags & (fuzzy::FUZZY_ADJACENT | fuzzy::FUZZY_ONE_SYM);
        let mut out: Vec<String> = Vec::with_capacity(syls.len());
        for (w, l) in words {
            let at = out.len();
            let Some(span) = syls.get(at..at + l) else { return syls.to_vec() };
            // `tolerant_words` with the table: the adjacent readings of an unknown syllable that is no unaccepted one, then the sandhi readings.
            let tolerated = self
                .tolerant_words(span, flags, t3.get(at..at + l).unwrap_or(&[]))
                .into_iter()
                .find(|(tw, _)| *tw == w);
            match tolerated {
                Some((_, reading)) => out.extend(reading),
                None => out.extend_from_slice(span),
            }
        }
        if out.len() == syls.len() {
            out
        } else {
            syls.to_vec()
        }
    }

    /// The lexicon reading `word` was found under through the sandhi source of `span` (`t3` its slice of the position table): `None` when the typed reading
    /// has the word, or no sandhi reading of the span has it. The first such reading in subset order.
    pub fn tone3_reading(&self, span: &[String], t3: &[tone3::Pos], word: &str) -> Option<Vec<String>> {
        if self.has(span, word) {
            return None;
        }
        let ids = self.ids(span);
        // The sandhi readings, then K's (a one-syllable span) and the neutral source's, as `tolerant_words` lists them.
        tone3::readings(&ids, t3)
            .into_iter()
            .chain(tone3::singles(t3).into_iter().filter(|_| ids.len() == 1))
            .chain(tone3::neutral_readings(&ids, t3))
            .find(|k| self.find(k).is_some_and(|r| self.range(r).any(|p| self.word(p) == word)))
            .map(|k| k.iter().map(|&i| self.syl_names()[i as usize].clone()).collect())
    }
}
