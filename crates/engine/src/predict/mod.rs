// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use crate::digits::DigitTable;
use crate::english_next::Followers;
use crate::lm::{CappedLexicon, Ctx, Lm, Profile, Scoring, pow10};
use crate::{KeyIds, Lexicon, WordBuf};
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

mod cuts;
pub(crate) mod run;
#[cfg(test)]
pub(crate) mod scan;

const TONES: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];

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
            let mut page = crate::mmap::AnonBuf::try_new_zeroed(n).expect("PagedU32 allocation");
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
            let mut page = crate::mmap::AnonBuf::try_new_zeroed(n).expect("PagedU32 allocation");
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

pub(crate) struct PagedF64 {
    pages: Vec<crate::mmap::AnonBuf<f64>>,
}

impl PagedF64 {
    const PAGE_SHIFT: usize = 17;
    const PAGE_LEN: usize = 1 << Self::PAGE_SHIFT;
    const PAGE_MASK: usize = Self::PAGE_LEN - 1;

    pub(crate) fn new(len: usize) -> PagedF64 {
        let mut pages = Vec::with_capacity(len.div_ceil(Self::PAGE_LEN));
        let mut rem = len;
        while rem > 0 {
            let n = rem.min(Self::PAGE_LEN);
            pages.push(crate::mmap::AnonBuf::try_new_zeroed(n).expect("PagedF64 allocation"));
            rem -= n;
        }
        PagedF64 { pages }
    }

    #[inline]
    pub(crate) fn get(&self, i: usize) -> f64 {
        self.pages[i >> Self::PAGE_SHIFT][i & Self::PAGE_MASK]
    }

    #[inline]
    pub(crate) fn add_assign(&mut self, i: usize, d: f64) {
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
    pub(crate) tone: Option<char>,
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
    if u.done { s.chars == u.chars && s.tone == u.tone } else { s.chars.starts_with(&u.chars) }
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
fn syl_in<'a>(core: &'a [Option<Syl>], layer: &'a [Option<Syl>], s: u32) -> Option<&'a Syl> {
    if (s as usize) < core.len() { core[s as usize].as_ref() } else { layer[s as usize - core.len()].as_ref() }
}

/// `syl` is the index's syllable table (`Index::syl`); an index only lists readings without a zhuyin-less syllable, so every slot a reading names is `Some`.
fn compat_prefix<'a>(units: &[Unit], syls: &KeyIds<'_>, syl: impl Fn(u32) -> Option<&'a Syl>) -> bool {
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

fn compat_in<'a>(units: &[Unit], mode: Mode, syls: &KeyIds<'_>, syl: impl Fn(u32) -> Option<&'a Syl> + Copy) -> bool {
    if mode == Mode::PT {
        compat_toned(units, syls, syl)
    } else {
        compat_prefix(units, syls, syl) || (mode == Mode::PA && compat_abbr(units, syls, syl))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Span {
    Run,
    Each,
    Nothing,
}

impl Span {
    fn of(units: &[Unit], mode: Mode) -> Span {
        let Some((last, init)) = units.split_last().filter(|_| !units[0].chars.is_empty()) else {
            return Span::Nothing;
        };
        if mode == Mode::PT {
            Span::Each
        } else if init.iter().all(|u| u.done) {
            // In `Mode::PA` too: no abbreviation has a finished unit, and one open unit reads the same.
            Span::Run
        } else if mode == Mode::PA && !last.done && init.iter().all(|u| !u.done) {
            Span::Each
        } else {
            Span::Nothing
        }
    }
}

pub(crate) mod digits;
pub mod index;
pub const PREDICT_MAX: usize = 9;

mod abbreviation;
mod lpz;
mod query;

pub(crate) use abbreviation::abbr_cuts;
use digits::words::DigitWordRef;
pub(crate) use digits::words::{CompactDigitWords, DigitWords};
pub(crate) use index::core::{IndexCore, SylTables};
use index::layer::{IndexLayer, LayerSweep, core_rk};
pub(crate) use index::storage::*;
pub(crate) use lpz::{MAX_DIGIT_WORDS_CACHE, PrefixTabHead, StartTotals};
#[cfg(test)]
use query::score_general;
use query::{Query, Row, known_order};
pub(crate) use query::{
    compat_words, predict_capped_with_scratch, predict_digits_capped_with_scratch, predict_english_capped_with_scratch,
    predict_next_word,
};
#[cfg(test)]
pub(crate) use query::{predict, predict_capped, predict_english_capped};

pub struct Index {
    core: Arc<IndexCore>,
    layer: Option<IndexLayer>,
    lex: Arc<Lexicon>,
    excl: Arc<crate::lm::PredExcl>,
    order: run::LayerOrder,
    starts: std::sync::OnceLock<StartTotals>,
}

impl std::ops::Deref for Index {
    type Target = IndexCore;
    fn deref(&self) -> &IndexCore {
        &self.core
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Hit(Ent, bool);

pub(crate) struct IndexStartupView<'a> {
    lex: crate::LexStartupView<'a>,
    rd_to_lex: U32StartupView<'a>,
    layer: Option<LayerSweep<'a>>,
}

#[derive(Clone, Copy, Default)]
struct ScanCancel<'a>(Option<(&'a std::sync::atomic::AtomicU64, u64)>);

impl ScanCancel<'_> {
    fn is_stale(self) -> bool {
        self.0.is_some_and(|(live, g)| live.load(std::sync::atomic::Ordering::Relaxed) != g)
    }

    fn poll(self) -> impl FnMut() -> bool {
        let mut step = 0;
        move || {
            if step == 0 && self.is_stale() {
                return true;
            }
            step = (step + 1) & 511;
            false
        }
    }

    fn scan<I: IntoIterator>(self, entries: I) -> impl Iterator<Item = I::Item> {
        let mut poll = self.poll();
        entries.into_iter().take_while(move |_| !poll())
    }
}

#[derive(Default)]
pub(crate) struct ScanScratch<'a> {
    cancel: ScanCancel<'a>,
    context: String,
    fallback: std::cell::OnceCell<crate::lm::PredCtx>,
    run: run::RunScratch,
    cuts: Vec<cuts::Cut>,
}

impl<'a> ScanScratch<'a> {
    pub(crate) fn for_job(live: &'a std::sync::atomic::AtomicU64, generation: u64) -> Self {
        Self { cancel: ScanCancel(Some((live, generation))), ..Self::default() }
    }

    fn prepare_context(&mut self, v: &str) {
        if self.context != v {
            self.fallback.take();
            self.context.clear();
            self.context.push_str(v);
        }
    }

    pub(crate) fn plan<'q>(&mut self, idx: &Index, queries: impl Iterator<Item = (&'q [Unit], Mode)>) {
        if !self.cancel.is_stale() {
            self.cuts = idx.cuts(queries.filter(|q| Span::of(q.0, q.1) == Span::Each).collect(), self.cancel);
        }
    }
}

impl Index {
    pub(crate) fn same_layer(&self, o: &Index) -> Result<(), String> {
        match (&self.layer, &o.layer) {
            (None, None) => {}
            (Some(a), Some(b)) => a.same_as(b)?,
            _ => return Err("layer".into()),
        }
        if self.excl != o.excl {
            return Err("excl".into());
        }
        self.order.same_as(&o.order)
    }

    pub fn new(lex: &CappedLexicon, lm: &Lm) -> Index {
        Index::over(Arc::new(lex.index_core(lm)), lex, lm)
    }

    pub(crate) fn over(core: Arc<IndexCore>, capped: &CappedLexicon, lm: &Lm) -> Index {
        let layer = capped.base().has_layer().then(|| IndexLayer::new(&core, capped, lm));
        let (lex, excl) = (capped.base().clone(), capped.pred_excl().clone());
        let order = run::LayerOrder::build(&core, layer.as_ref(), &lex, &excl, lm);
        Index { core, layer, lex, excl, order, starts: Default::default() }
    }

    pub fn has_toneless_syllable(&self, chars: &[char]) -> bool {
        self.core.toneless.contains(chars) || self.layer.as_ref().is_some_and(|l| l.toneless.contains(chars))
    }

    #[inline]
    fn syl(&self, s: u32) -> Option<&Syl> {
        syl_in(&self.core.syls, self.layer.as_ref().map_or(&[], |l| &l.syls), s)
    }

    #[inline]
    pub(crate) fn hword(&self, h: Hit) -> WordBuf<'_> {
        self.lex.word_by_wix(h.0.wix)
    }

    #[inline]
    fn lex_reading(&self, h: Hit) -> usize {
        let of = match (&self.layer, h.1) {
            (Some(l), true) => &l.rd_to_lex,
            _ => &self.core.rd_to_lex,
        };
        of.get(h.0.rd as usize) as usize
    }

    #[inline]
    fn hsyl_ids(&self, h: Hit) -> KeyIds<'_> {
        self.lex.reading_syl_ids(self.lex_reading(h))
    }

    #[inline]
    fn hsyl_ids_view<'v>(&self, v: &'v IndexStartupView<'_>, h: Hit) -> KeyIds<'v> {
        let of = match (&v.layer, h.1) {
            (Some(l), true) => &l.rd_to_lex,
            _ => &v.rd_to_lex,
        };
        v.lex.reading_syl_ids(of.get(h.0.rd as usize) as usize)
    }

    pub(crate) fn startup_view(&self) -> IndexStartupView<'_> {
        IndexStartupView {
            lex: self.lex.startup_view(),
            rd_to_lex: self.core.rd_to_lex.startup_view(),
            layer: self.layer.as_ref().map(IndexLayer::sweep),
        }
    }

    pub(crate) fn ents_startup_view(&self) -> EntsStartupView<'_> {
        self.core.ents.startup_view()
    }

    /// The entry's reading as a sort key over both parts: the place among the core's readings first, a layer reading before the core reading
    /// at its place.
    #[inline]
    fn rk(&self, h: Hit) -> u64 {
        match (&self.layer, h.1) {
            (Some(l), true) => l.rk(h.0.rd),
            _ => core_rk(h.0.rd),
        }
    }

    #[inline]
    pub(crate) fn hlp(&self, h: Hit) -> f64 {
        h.0.lp
    }

    #[inline]
    pub(crate) fn hwid(&self, h: Hit) -> Option<u32> {
        (h.0.wid != u32::MAX).then_some(h.0.wid)
    }

    pub(crate) fn reading_names(&self, h: Hit) -> Vec<String> {
        self.names_of(self.hsyl_ids(h))
    }

    fn names_of(&self, ids: KeyIds<'_>) -> Vec<String> {
        ids.iter().map(|s| self.lex.syl_names()[s as usize].clone()).collect()
    }

    pub(crate) fn word_has_multiple_readings(&self, word: &str) -> bool {
        let Some(wix) = self.lex.find_wix(word) else {
            return false;
        };
        let core = self
            .core_of_wix(wix, self.core.order.bytes())
            .map(|pos| self.core.rd_to_lex.get(self.core.ents.get(pos as usize).rd as usize));
        let layer =
            self.layer.iter().flat_map(|l| l.of_wix(wix).map(|i| l.rd_to_lex.get(l.ents.get(i as usize).rd as usize)));
        let mut rds = core.chain(layer);
        let first = rds.next();
        rds.any(|r| Some(r) != first)
    }

    fn in_order<'a>(
        &'a self,
        core: impl Iterator<Item = Ent> + 'a,
        layer: impl Iterator<Item = Ent> + 'a,
    ) -> impl Iterator<Item = Hit> + 'a {
        let (mut core, mut layer) = (core.peekable(), layer.peekable());
        // As inside a part; two entries of different parts never share a reading, so the reading decides before the word.
        let before = move |x: &Ent, y: &Ent| {
            let l = self.layer.as_ref().expect("it has the entry");
            y.lp.partial_cmp(&x.lp)
                .unwrap_or(Ordering::Equal)
                .then(x.wlen.cmp(&y.wlen))
                .then_with(|| core_rk(x.rd).cmp(&l.rk(y.rd)))
                == Ordering::Less
        };
        std::iter::from_fn(move || {
            let of_core = match (core.peek(), layer.peek()) {
                (Some(x), Some(y)) => before(x, y),
                (x, _) => x.is_some(),
            };
            if of_core { core.next().map(|e| Hit(e, false)) } else { layer.next().map(|e| Hit(e, true)) }
        })
    }

    fn all(&self) -> impl Iterator<Item = Hit> + '_ {
        let live = |i: usize| self.layer.as_ref().is_none_or(|l| l.dead_ents[i / 64] >> (i % 64) & 1 == 0);
        self.in_order(
            self.core.ents.iter().enumerate().filter(move |x| live(x.0)).map(|x| x.1),
            self.layer.iter().flat_map(|l| l.ents.iter()),
        )
    }
}

#[cfg(test)]
mod tests;
