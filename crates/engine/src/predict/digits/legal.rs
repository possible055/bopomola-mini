use super::lookup::DigitLookup;
use crate::language::layout::Layout;
use crate::learn::is_han;
use crate::lexicon::binary::digits::{DigitTable, SEC_P_INNER, SEC_W, TONE_CHARS};
use crate::predict::digits::words::DigitWords;
use crate::predict::index::Index;
use crate::predict::{Unit, units_of};
use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};

/// A row of the count table whose word the lexicon has no entry of.
const NO_WORD: u32 = u32::MAX;

#[derive(Default)]
pub(super) struct DigitCounts {
    pub(super) nd: u64,
    pub(super) start: u64,
    prefixes: Vec<u32>,
}

/// What the digit-context `lp_z` reads of the count table over the index, built once per index and table (`DigitCache`): for the `W` rows, per
/// prefix, Σ N(D->w) over the words compatible with the prefix (an integer, so its order does not matter); and the `wix` of each `W` and `P`
/// row's word (contract slowkey-1 §1.2).
pub struct DigitSums {
    /// By prefix number (`Index::pid`).
    pub(super) sum_nd: Box<[u64]>,
    pub(super) p_wix: Box<[u32]>,
    pub(super) prefix_words: Box<[Box<[u32]>]>,
    pub(super) start_nv: Box<[u64]>,
    pub(super) start_seen: Box<[[f64; 2]]>,
    pub(super) lookup: DigitLookup,
}

impl DigitSums {
    pub fn build(table: &DigitTable, idx: &Index, words: &DigitWords, lm: &crate::lm::Lm) -> DigitSums {
        let arena = table.read_arena_direct();
        let wix = |w: &str| words.wix(w).unwrap_or(NO_WORD);
        let mut sum_nd = vec![0u64; idx.n_pids()];
        let mut counts = HashMap::new();
        let prefixes = idx.word_prefix_lookup();
        table.for_each_row_with_arena(&arena, SEC_W, |w, cnt| {
            let x = wix(w);
            if x != NO_WORD {
                let pids = prefixes(x);
                for &pid in &pids {
                    sum_nd[pid as usize] += cnt;
                }
                counts.insert(x, DigitCounts { nd: cnt, prefixes: pids, ..Default::default() });
            }
        });
        let mut p_wix = Vec::with_capacity(table.v().n(SEC_P_INNER));
        let start = table.p_run("<s>");
        let mut start_nv = vec![0u64; idx.n_pids()];
        table.for_each_row_with_arena(&arena, SEC_P_INNER, |w, cnt| {
            let x = wix(w);
            if x != NO_WORD {
                let word =
                    counts.entry(x).or_insert_with(|| DigitCounts { prefixes: prefixes(x), ..Default::default() });
                if start.contains(&p_wix.len()) {
                    word.start = cnt;
                    for &pid in &word.prefixes {
                        start_nv[pid as usize] += cnt;
                    }
                }
            }
            p_wix.push(x);
        });
        drop(prefixes);
        let mut start_row = Vec::new();
        let start_seen = if idx.lpz_fast() { idx.sentence_start_sums(lm, &mut start_row) } else { Box::default() };
        let lookup = DigitLookup::build(idx, lm, &counts, &start_row);
        let mut prefix_words = vec![Vec::new(); idx.n_pids()];
        for (wix, word) in counts {
            for pid in word.prefixes {
                prefix_words[pid as usize].push(wix);
            }
        }
        let prefix_words = prefix_words
            .into_iter()
            .map(|mut v| {
                v.sort_unstable();
                v.into_boxed_slice()
            })
            .collect();
        DigitSums {
            sum_nd: sum_nd.into(),
            p_wix: p_wix.into(),
            prefix_words,
            start_nv: start_nv.into(),
            start_seen,
            lookup,
        }
    }

    #[cfg(test)]
    pub fn bytes(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("digits: Σ N(D->w) by prefix", self.sum_nd.len() * 8),
            ("digits: wix of the P rows", self.p_wix.len() * 4),
            (
                "digits: words by prefix",
                size_of_val(&*self.prefix_words) + self.prefix_words.iter().map(|v| size_of_val(&**v)).sum::<usize>(),
            ),
            ("digits: sentence start", self.start_nv.len() * 8 + self.start_seen.len() * 16),
            ("digits: reading lookup", self.lookup.bytes()),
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
