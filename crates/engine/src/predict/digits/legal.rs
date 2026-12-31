// Adapted from Nanako0129/BopoMola v1.4.0 core/src/digits.rs (Apache-2.0) for Mini's capped lexicon.
use crate::language::layout::Layout;
use crate::learn::is_han;
use crate::lexicon::binary::digits::{DigitTable, SEC_P_INNER, SEC_W, TONE_CHARS};
use crate::lm::Lm;
use crate::predict::{DigitWords, Index, Unit, units_of};
use std::borrow::Borrow;
use std::collections::HashSet;
use std::ops::Range;

const NO_WORD: u32 = u32::MAX;

pub struct DigitSums {
    pub(super) sum_nd: Box<[u64]>,
    w_wix: Box<[u32]>,
    p_wix: Box<[u32]>,
    start_run: Range<usize>,
    pub(super) start_nv: Box<[u64]>,
}

impl DigitSums {
    pub fn build(table: &DigitTable, idx: &Index, words: &DigitWords, lm: &Lm) -> DigitSums {
        idx.start_totals(lm);
        let arena = table.read_arena_direct();
        let units = idx.word_units();
        let wix = |w: &str| words.wix(w).unwrap_or(NO_WORD);
        let mut w_wix = Vec::with_capacity(table.v().n(SEC_W));
        let mut sum_nd = vec![0u64; idx.n_units()];
        let mut at = Vec::new();
        table.for_each_row_with_arena(&arena, SEC_W, |w, cnt| {
            let x = wix(w);
            w_wix.push(x);
            if x != NO_WORD {
                units.of(x, &mut at);
                for &i in &at {
                    sum_nd[i as usize] += cnt;
                }
            }
        });
        let mut p_wix = Vec::with_capacity(table.v().n(SEC_P_INNER));
        let start_run = table.p_run("<s>");
        let mut start_nv = vec![0u64; sum_nd.len()];
        table.for_each_row_with_arena(&arena, SEC_P_INNER, |w, cnt| {
            let (i, x) = (p_wix.len(), wix(w));
            p_wix.push(x);
            if x != NO_WORD && start_run.contains(&i) {
                units.of(x, &mut at);
                for &i in &at {
                    start_nv[i as usize] += cnt;
                }
            }
        });
        DigitSums {
            sum_nd: sum_nd.into(),
            w_wix: w_wix.into(),
            p_wix: p_wix.into(),
            start_run,
            start_nv: start_nv.into(),
        }
    }

    #[inline]
    pub(crate) fn w_wix(&self, i: usize) -> Option<u32> {
        Some(self.w_wix[i]).filter(|&x| x != NO_WORD)
    }

    #[inline]
    pub(crate) fn p_wix(&self, i: usize) -> Option<u32> {
        Some(self.p_wix[i]).filter(|&x| x != NO_WORD)
    }

    pub(crate) fn start_run(&self) -> Range<usize> {
        self.start_run.clone()
    }

    pub(crate) fn w_rows(&self) -> usize {
        self.w_wix.len()
    }

    #[cfg(test)]
    pub fn bytes(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("digits: Σ N(D->w) by unit", size_of_val(&*self.sum_nd)),
            ("digits: wix of the W rows", size_of_val(&*self.w_wix)),
            ("digits: wix of the P rows", size_of_val(&*self.p_wix)),
            ("digits: Σ N(<s>,D->w) by unit", size_of_val(&*self.start_nv)),
        ]
    }
}

fn symbol_of_key(k: char) -> Option<char> {
    Layout::Standard.symbol_of(k).map(|(_, s)| s)
}

/// Mark of a tone key (ˊˇˋ˙) of the standard layout.
pub(super) fn tone_mark_of_key(k: char) -> Option<char> {
    Layout::Standard.key_tone_mark(k)
}

/// The legal-tail test (docs/spec/english-mixed.md §7.1, "切分"), built from the lexicon's readings.
pub struct Legal {
    prefixes: HashSet<String>,
    han: HashSet<String>,
    /// The sets of the lexicon's core, when this one holds only what the layer's readings add (`over`): both sets are unions over the readings,
    /// and a layer only adds entries, so a lookup asks here, then there.
    under: Option<std::sync::Arc<Legal>>,
}

impl Legal {
    /// `readings`: every reading with its (word, score) list, as `CappedLexicon::readings` gives them.
    pub fn new<'a, W: Borrow<str>>(readings: impl Iterator<Item = (Vec<&'a str>, Vec<(W, f64)>)>) -> Legal {
        let (mut prefixes, mut han) = (HashSet::new(), HashSet::new());
        let mut seen: HashSet<&'a str> = HashSet::new();
        for (syls, entries) in readings {
            // The prefixes of a syllable are the same wherever it occurs: work them out the first time only.
            for s in &syls {
                if seen.insert(s) {
                    let bare: Vec<char> = s.chars().filter(|c| !TONE_CHARS.contains(c)).collect();
                    for i in 1..=bare.len() {
                        prefixes.insert(bare[..i].iter().collect::<String>());
                    }
                }
            }
            // A complete syllable must occur in an entry with a Han character (not just the letter word "ㄅ").
            if entries.iter().any(|(w, _)| w.borrow().chars().any(is_han)) {
                for s in &syls {
                    if !han.contains(*s) {
                        han.insert(s.to_string());
                    }
                }
            }
        }
        Legal { prefixes, han, under: None }
    }

    /// The test over `under` (the core's readings) and the layer's `readings`.
    pub fn over<'a, W: Borrow<str>>(
        under: std::sync::Arc<Legal>,
        readings: impl Iterator<Item = (Vec<&'a str>, Vec<(W, f64)>)>,
    ) -> Legal {
        Legal { under: Some(under), ..Legal::new(readings) }
    }

    fn has_prefix(&self, s: &str) -> bool {
        self.prefixes.contains(s) || self.under.as_ref().is_some_and(|u| u.has_prefix(s))
    }

    /// Whether `syl` (with its tone mark, none for tone 1) is a complete syllable of an entry with a Han character.
    pub fn has_han_syllable(&self, syl: &str) -> bool {
        self.han.contains(syl) || self.under.as_ref().is_some_and(|u| u.has_han_syllable(syl))
    }

    /// Keys -> units when they form a legal tail, else `None`. Last key a tone key or Space: a complete syllable that exists in the
    /// lexicon with a Han entry; otherwise symbols only, a prefix of some toneless syllable (this also fixes the initial-medial-final order).
    pub fn tail_units(&self, keys: &[char]) -> Option<Vec<Unit>> {
        let last = *keys.last()?;
        if last == ' ' || tone_mark_of_key(last).is_some() {
            let body = &keys[..keys.len() - 1];
            if body.is_empty() {
                return None;
            }
            let mut s: String = body.iter().map(|&k| symbol_of_key(k)).collect::<Option<String>>()?;
            let mark = tone_mark_of_key(last);
            let mut full = s.clone();
            full.extend(mark);
            if !self.has_han_syllable(&full) {
                return None;
            }
            s.push(mark.unwrap_or(' '));
            return Some(units_of(&s));
        }
        let s: String = keys.iter().map(|&k| symbol_of_key(k)).collect::<Option<String>>()?;
        self.has_prefix(&s).then(|| units_of(&s))
    }
}

impl Legal {
    /// `tail_units` of the tail with its symbol keys in column order (docs/spec/english-mixed.md §7.3): the keys but the last (the closing key) go one to a
    /// column (initial, medial, final), a column asked twice or a key that is no symbol key makes it `None`, then the closing key.
    pub fn tail_units_in_columns(&self, tail: &[char]) -> Option<Vec<Unit>> {
        let (closing, body) = tail.split_last()?;
        let mut cols: [Option<char>; 3] = [None; 3];
        for &k in body {
            let (c, _) = Layout::Standard.symbol_of(k)?;
            if cols[c].replace(k).is_some() {
                return None;
            }
        }
        let sorted: Vec<char> = cols.iter().flatten().chain(std::iter::once(closing)).copied().collect();
        self.tail_units(&sorted)
    }
}
