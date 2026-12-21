pub mod abbreviation;
pub(crate) mod digits;
pub mod index;
mod lpz;
mod query;
#[cfg(test)]
mod tests;

pub use abbreviation::abbr_cuts;
pub(crate) use digits::predict_digits_capped;
pub use digits::DigitWords;
pub(crate) use index::{
    ent_order, Ent, Ents, EntsView, Hit, Prefixes, PrefixesView, SylTables, U32View, U32s, ENT_BYTES,
};
pub use index::{Index, IndexCore};
pub(crate) use lpz::{LpzCore, PSums};
pub use query::compat_words;
#[cfg(test)]
pub use query::predict;
#[cfg(test)]
pub(crate) use query::{predict_capped, predict_english_capped};
pub(crate) use query::{predict_capped_in, predict_english_capped_in, predict_next_word, trim_seen_pool};

use crate::KeyIds;

/// Items in the prediction row.
pub const PREDICT_MAX: usize = 9;

const TONES: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];

/// Fixed-page `u32` array (262,144 elements = 1.00 MiB per page, exact-sized tail page) backed by
/// `AnonBuf<u32>` (`mmap(MAP_PRIVATE | MAP_ANON)` / `munmap` on Unix) so transient startup scratch
/// buffers bypass system malloc deferred-reclaim rings and return 100% of their pages on drop.
pub(crate) struct PagedU32 {
    pages: Vec<crate::mmap::AnonBuf<u32>>,
    #[cfg(test)]
    len: usize,
}

impl PagedU32 {
    pub(crate) const PAGE_SHIFT: usize = 18;
    pub(crate) const PAGE_LEN: usize = 1 << Self::PAGE_SHIFT;
    const PAGE_MASK: usize = Self::PAGE_LEN - 1;

    pub(crate) fn new(len: usize, fill: u32) -> PagedU32 {
        let mut pages = Vec::with_capacity(len.div_ceil(Self::PAGE_LEN));
        let mut rem = len;
        while rem > 0 {
            let n = rem.min(Self::PAGE_LEN);
            let mut page = crate::mmap::AnonBuf::try_new_zeroed(n).expect("PagedU32 anon mmap");
            if fill != 0 {
                page.fill(fill);
            }
            pages.push(page);
            rem -= n;
        }
        PagedU32 {
            pages,
            #[cfg(test)]
            len,
        }
    }

    pub(crate) fn from_iter_len(len: usize, mut iter: impl Iterator<Item = u32>) -> PagedU32 {
        let mut pages = Vec::with_capacity(len.div_ceil(Self::PAGE_LEN));
        let mut rem = len;
        while rem > 0 {
            let n = rem.min(Self::PAGE_LEN);
            let mut page = crate::mmap::AnonBuf::try_new_zeroed(n).expect("PagedU32 anon mmap");
            for slot in page.as_mut_slice() {
                *slot = iter.next().expect("PagedU32 iterator shorter than len");
            }
            pages.push(page);
            rem -= n;
        }
        debug_assert!(iter.next().is_none(), "PagedU32 iterator longer than len");
        PagedU32 {
            pages,
            #[cfg(test)]
            len,
        }
    }

    #[inline]
    pub(crate) fn get(&self, i: usize) -> u32 {
        self.pages[i >> Self::PAGE_SHIFT][i & Self::PAGE_MASK]
    }

    #[inline]
    pub(crate) fn set(&mut self, i: usize, v: u32) {
        self.pages[i >> Self::PAGE_SHIFT][i & Self::PAGE_MASK] = v;
    }

    #[inline]
    pub(crate) fn add_assign(&mut self, i: usize, d: u32) {
        self.pages[i >> Self::PAGE_SHIFT][i & Self::PAGE_MASK] += d;
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// Fixed-page `f64` array (`131_072` elements = `1.00 MiB` per page, exact-sized tail page) backed
/// by `AnonBuf<f64>` (`mmap(MAP_PRIVATE | MAP_ANON)` / `munmap` on Unix) so transient startup class
/// accumulators bypass system malloc deferred-reclaim rings and return 100% of their pages on drop (`SEC-3A-06`).
pub(in crate::predict) struct PagedF64 {
    pub(in crate::predict) pages: Vec<crate::mmap::AnonBuf<f64>>,
}

impl PagedF64 {
    pub(in crate::predict) const PAGE_SHIFT: usize = 17;
    pub(in crate::predict) const PAGE_LEN: usize = 1 << Self::PAGE_SHIFT;
    const PAGE_MASK: usize = Self::PAGE_LEN - 1;

    pub(in crate::predict) fn new(len: usize) -> PagedF64 {
        let mut pages = Vec::with_capacity(len.div_ceil(Self::PAGE_LEN));
        let mut rem = len;
        while rem > 0 {
            let n = rem.min(Self::PAGE_LEN);
            pages.push(crate::mmap::AnonBuf::try_new_zeroed(n).expect("PagedF64 anon mmap"));
            rem -= n;
        }
        PagedF64 { pages }
    }

    #[inline]
    pub(in crate::predict) fn get(&self, i: usize) -> f64 {
        self.pages[i >> Self::PAGE_SHIFT][i & Self::PAGE_MASK]
    }

    #[inline]
    pub(in crate::predict) fn add_assign(&mut self, i: usize, d: f64) {
        self.pages[i >> Self::PAGE_SHIFT][i & Self::PAGE_MASK] += d;
    }
}

const _: () = assert!(PagedF64::PAGE_LEN * std::mem::size_of::<f64>() == (1 << 20));

/// One typed syllable slot: zhuyin characters, whether a tone key closed it, and that tone (None: first tone).
#[derive(Clone, PartialEq)]
pub struct Unit {
    pub chars: Vec<char>,
    pub done: bool,
    pub tone: Option<char>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Prefix reading only.
    P,
    /// Union of the prefix and the abbreviation reading.
    PA,
    /// Evaluation only (`shanjie-eval --abbr A|B --abbr-tone`), never the engine: the abbreviation reading with tones, as the iOS built-in
    /// Zhuyin takes an initial followed by a tone key (ㄅˋ). Exactly one syllable per unit; each unit's symbols are a prefix of its syllable,
    /// and a finished unit (a tone key, first tone `None`) also needs that tone. No prefix reading (no longer words).
    PT,
}

/// predict.py `units_of`: a tone key (space is the first tone) completes the open unit; the next character opens a new one.
pub fn units_of(keys: &str) -> Vec<Unit> {
    let mut out: Vec<Unit> = Vec::new();
    for k in keys.chars() {
        let open = out.last_mut().filter(|u| !u.done);
        if k == ' ' || TONES.contains(&k) {
            if let Some(u) = open {
                (u.done, u.tone) = (true, (k != ' ').then_some(k));
            }
        } else if let Some(u) = open {
            u.chars.push(k);
        } else {
            out.push(Unit { chars: vec![k], done: false, tone: None });
        }
    }
    out
}

#[derive(PartialEq, Debug)]
pub(crate) struct Syl {
    pub(crate) chars: Vec<char>,
    tone: Option<char>,
}

/// predict.py `parse_syl`; a syllable without zhuyin characters is None.
pub(crate) fn parse_syl(s: &str) -> Option<Syl> {
    let mut chars: Vec<char> = s.chars().collect();
    let tone = if chars.last().is_some_and(|c| TONES.contains(c)) {
        chars.pop()
    } else if chars.first() == Some(&'˙') {
        Some(chars.remove(0))
    } else {
        None
    };
    (!chars.is_empty()).then_some(Syl { chars, tone })
}

/// A completed unit for a typed syllable text such as `ㄋㄧˇ` or `˙ㄅㄚ`; None when it has no zhuyin character.
pub fn unit_of_syllable(s: &str) -> Option<Unit> {
    parse_syl(s).map(|y| Unit { chars: y.chars, done: true, tone: y.tone })
}

fn unit_ok(u: &Unit, s: &Syl) -> bool {
    if u.done {
        s.chars == u.chars && s.tone == u.tone
    } else {
        s.chars.starts_with(&u.chars)
    }
}

/// Whether `predict` in `mode` could return a word read `reading` for `units`: a cheap string test on the first
/// syllable first, then the same compatibility test as the scan (the prefix reading, in `PA` also the abbreviation
/// reading, `compat_prefix` / `compat_abbr`, and in `PT` the toned one-unit-per-syllable reading, `toned_ok` per unit as in `compat_toned`). Never false for a reading
/// `predict` would return.
pub fn reading_matches_in(units: &[Unit], reading: &[String], mode: Mode) -> bool {
    let Some(first) = units.first() else { return false };
    // Runs per learned record and start (up to 50,000 records): compare chars, allocate nothing.
    if reading.len() < units.len()
        || !first.chars.iter().copied().eq(reading[0].trim_start_matches('˙').chars().take(first.chars.len()))
    {
        return false;
    }
    if mode == Mode::PT {
        return reading.len() == units.len()
            && units.iter().zip(reading).all(|(u, y)| parse_syl(y).is_some_and(|s| toned_ok(u, &s)));
    }
    let Some((_, init)) = units.split_last() else { return false };
    let abbr = mode == Mode::PA && reading.len() == units.len() && units.iter().all(|u| !u.done);
    (abbr || init.iter().all(|u| u.done))
        && units.iter().zip(reading).all(|(u, y)| parse_syl(y).is_some_and(|s| unit_ok(u, &s)))
}

/// A syllable's zhuyin characters and tone, looked up by the lexicon's syllable id.
pub(in crate::predict) fn syl_in<'a>(core: &'a [Option<Syl>], layer: &'a [Option<Syl>], s: u32) -> Option<&'a Syl> {
    if (s as usize) < core.len() {
        core[s as usize].as_ref()
    } else {
        layer[s as usize - core.len()].as_ref()
    }
}

/// `syl` is the index's syllable table (`Index::syl`); an index only lists readings without a zhuyin-less syllable, so every slot a reading names is `Some`.
pub(in crate::predict) fn compat_prefix<'a>(
    units: &[Unit],
    syls: &KeyIds<'_>,
    syl: impl Fn(u32) -> Option<&'a Syl>,
) -> bool {
    let Some((_, init)) = units.split_last() else { return false };
    syls.len() >= units.len()
        && init.iter().all(|u| u.done)
        && units.iter().zip(syls.iter()).all(|(u, s)| syl(s).is_some_and(|y| unit_ok(u, y)))
}

fn compat_abbr<'a>(units: &[Unit], syls: &KeyIds<'_>, syl: impl Fn(u32) -> Option<&'a Syl>) -> bool {
    !units.is_empty()
        && syls.len() == units.len()
        && units.iter().all(|u| !u.done)
        && units.iter().zip(syls.iter()).all(|(u, s)| syl(s).is_some_and(|y| unit_ok(u, y)))
}

/// `Mode::PT`: one syllable per unit, the unit's symbols a prefix of it, and a finished unit's tone equal to the syllable's.
fn toned_ok(u: &Unit, s: &Syl) -> bool {
    s.chars.starts_with(&u.chars) && (!u.done || s.tone == u.tone)
}

fn compat_toned<'a>(units: &[Unit], syls: &KeyIds<'_>, syl: impl Fn(u32) -> Option<&'a Syl>) -> bool {
    !units.is_empty()
        && syls.len() == units.len()
        && units.iter().zip(syls.iter()).all(|(u, s)| syl(s).is_some_and(|y| toned_ok(u, y)))
}

/// Whether a reading with syllables `syls` is one `tiered` lists for `units` in `mode`.
pub(in crate::predict) fn compat_in<'a>(
    units: &[Unit],
    mode: Mode,
    syls: &KeyIds<'_>,
    syl: impl Fn(u32) -> Option<&'a Syl> + Copy,
) -> bool {
    if mode == Mode::PT {
        compat_toned(units, syls, syl)
    } else {
        compat_prefix(units, syls, syl) || (mode == Mode::PA && compat_abbr(units, syls, syl))
    }
}
