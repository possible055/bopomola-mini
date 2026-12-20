use crate::language::layout::Layout;
use crate::learn::is_han;
use crate::lexicon::binary::digits::{DigitTable, SEC_P_INNER, SEC_W, TONE_CHARS};
use crate::predict::digits::words::DigitWords;
use crate::predict::index::Index;
use crate::predict::{units_of, Unit};
use std::borrow::Borrow;
use std::collections::HashSet;

/// A row of the count table whose word the lexicon has no entry of.
pub(super) const NO_WORD: u32 = u32::MAX;

/// What the digit-context `lp_z` reads of the count table over the index, built once per index and table (`DigitCache`): for the `W` rows, per
/// prefix, Σ N(D->w) over the words compatible with the prefix (an integer, so its order does not matter); and the `wix` of each `W` and `P`
/// row's word (contract slowkey-1 §1.2).
pub struct DigitSums {
    /// By prefix number (`Index::pid`).
    pub(super) sum_nd: Box<[u64]>,
    pub(super) p_wix: Box<[u32]>,
}

impl DigitSums {
    pub fn build(table: &DigitTable, idx: &Index, words: &DigitWords) -> DigitSums {
        let arena = table.read_arena_direct();
        let wix = |w: &str| words.wix(w).unwrap_or(NO_WORD);
        let mut sum_nd = vec![0u64; idx.n_pids()];
        let mut pids = Vec::new();
        table.for_each_row_with_arena(&arena, SEC_W, |w, cnt| {
            let x = wix(w);
            if x != NO_WORD {
                pids.clear();
                idx.word_pids(x, &mut pids);
                for &pid in &pids {
                    sum_nd[pid as usize] += cnt;
                }
            }
        });
        let mut p_wix = Vec::with_capacity(table.v().n(SEC_P_INNER));
        table.for_each_row_with_arena(&arena, SEC_P_INNER, |w, _| {
            p_wix.push(wix(w));
        });
        DigitSums { sum_nd: sum_nd.into(), p_wix: p_wix.into() }
    }

    #[cfg(test)]
    pub fn bytes(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("digits: Σ N(D->w) by prefix", self.sum_nd.len() * 8),
            ("digits: wix of the P rows", self.p_wix.len() * 4),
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

    /// An estimate of the heap bytes of this part's two sets (`core_size` prints them): hashbrown's buckets (the next power of two of
    /// len·8/7, one control byte and one `String` each, plus 16) and the strings' bytes.
    #[cfg(test)]
    pub(crate) fn set_bytes(&self) -> [(&'static str, usize); 2] {
        let bytes = |s: &HashSet<String>| {
            let buckets = if s.is_empty() { 0 } else { (s.capacity() * 8 / 7).next_power_of_two().max(4) };
            buckets * (std::mem::size_of::<String>() + 1) + 16 + s.iter().map(|k| k.capacity()).sum::<usize>()
        };
        [("legal.prefixes (estimate)", bytes(&self.prefixes)), ("legal.han (estimate)", bytes(&self.han))]
    }

    /// `new` as it was written before the syllable cache (each syllable's prefixes and string redone at every reading), kept for the test that builds both ways.
    #[cfg(test)]
    pub(crate) fn new_each<'a, W: Borrow<str>>(readings: impl Iterator<Item = (Vec<&'a str>, Vec<(W, f64)>)>) -> Legal {
        let (mut prefixes, mut han) = (HashSet::new(), HashSet::new());
        for (syls, entries) in readings {
            for s in &syls {
                let bare: Vec<char> = s.chars().filter(|c| !TONE_CHARS.contains(c)).collect();
                for i in 1..=bare.len() {
                    prefixes.insert(bare[..i].iter().collect::<String>());
                }
            }
            if entries.iter().any(|(w, _)| w.borrow().chars().any(is_han)) {
                han.extend(syls.iter().map(|s| s.to_string()));
            }
        }
        Legal { prefixes, han, under: None }
    }

    /// The two sets (tests).
    #[cfg(test)]
    pub(crate) fn sets(&self) -> (&HashSet<String>, &HashSet<String>) {
        (&self.prefixes, &self.han)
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
