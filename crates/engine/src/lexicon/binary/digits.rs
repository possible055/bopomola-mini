// Adapted from Nanako0129/BopoMola v1.4.0 core/src/digits.rs (Apache-2.0) for Mini's binary table views.
use super::LexbinError;
pub(crate) use super::sharded_words::ShardedWords;
use crate::lexicon::{Core, CoreBytes, WordBuf, le32, le64, read_word_buf_from_block_file};
use crate::storage::block_cache::{Fence, StrFence};
use std::borrow::Cow;
use std::collections::HashSet;

/// The alphabet A: the keys that are digits and also Zhuyin keys or tone keys of the standard layout.
pub const ALPHABET: &str = "0123456789./-";
/// A buffer holds at most this many keys (a syllable is three symbols and a tone).
pub const MAX_BUF: usize = 4;
/// C's R2: a pure-Zhuyin split of a closed syllable is scored `theta` higher.
pub const THETA: f64 = 3.0;
/// docs/spec/english-mixed.md §7.3, §15: how much lower (log10) a reading with keys put in column order scores than the same syllable typed in order.
/// The value is the cell the grid of the research repo's experiments/reversal-digits chose (registration and results, 2026-11-14: (7, 4) of ρ in 6..10 by ρs in 4, 6).
/// A run's digit-alphabet keys can rejoin the syllable typed right behind them only at this price: lower and more numbers are eaten, higher and fewer hurried syllables are saved.
pub const RHO: f64 = 7.0;
/// `RHO` for a run that starts with `.` `/` `-` (a decimal point, a slash or a hyphen is a weaker start of a number: with `RHO` alone the hurried `. u 3` at a sentence start stayed `.以`).
pub const RHO_SYM: f64 = 4.0;
/// Penalty (log10) for absorbing a single stray duplicate digit key between two identical syllables (docs/spec/english-mixed.md §7.4, issue #382).
/// Calibrated on the shipping bigram model + digits.tsv: catches rapid same-syllable rollovers (`哈+[8]c8_` 12.17, `哈哈+[8]c8_` 10.91, `來+[9]x96` 11.01, `看+[0]d04` 10.60, `買+[9]a93` 11.50, `嗨+[9]c9_` 15.70) while keeping rare same-syllable measure-word digits (`發+8發` 10.01, `家+8家` 9.83, `台+9台` 5.81, `年+0年` 5.59).
pub const RHO_DUP: f64 = 10.5;
/// Penalty (log10) for A5 compound-word continuation at `d == 0` on a closing column-reordered syllable (docs/spec/english-mixed.md §7.3).
/// ponytail: unreachable today. The engine builds `CompCtx` only when B1 (`digit_reorder_zhuyin_first`) is on, where the penalty is zero, and no other caller passes one; kept for the A5 redesign (GitHub issue #387). The value came from a calibration when A5 was on by default.
pub const RHO_COMP: f64 = 4.5;
/// Maximum `P(D | C)` for A5 compound-word continuation: excludes high-digit-frequency prefixes (e.g. `"第"` 0.887, `"約"` 0.631) so `第+81` and `約+024` stay numbers.
pub const COMP_MAX_PD: f64 = 0.5;
/// Maximum number of trailing Han characters in the preceding context examined by A5 compound-word continuation (2–3 char compounds).
pub const MAX_COMP_PREFIX_CHARS: usize = 2;
/// beta of P(D | C) and gamma of P(w | v, D) (docs/spec/english-mixed.md §7.2, §7.8, written in).
pub(crate) const BETA: f64 = 1.0;
pub(crate) const GAMMA: f64 = 1.0;
/// The `10+` row of `L`.
pub(crate) const LONG: usize = 10;
pub(crate) const TONE_CHARS: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];

pub fn is_alphabet(c: char) -> bool {
    ALPHABET.contains(c)
}

/// The sections of a digit table (docs/spec/lexicon-binary.md §4.4), in their fixed order, with the size of one element. All little-endian.
pub(crate) const NSEC: usize = 8;
/// `t`, `nd`, `l[0..=LONG]`: 13 values of 8 bytes.
pub(crate) const SEC_META: usize = 0;
/// Every key's bytes.
pub(crate) const SEC_ARENA: usize = 1;
/// A key (offset and length in the arena, 4 bytes each) and two counts of 8 bytes.
pub(crate) const SEC_D: usize = 2;
/// `W`, `Q` and `p_inner`: a key and one count.
pub(crate) const SEC_W: usize = 3;
pub(crate) const SEC_Q: usize = 4;
/// A key (`v`), then where its run starts in `p_inner` and how many rows it has (4 bytes each).
pub(crate) const SEC_P_OUTER: usize = 5;
pub(crate) const SEC_P_INNER: usize = 6;
/// A character's scalar value (4 bytes) and its count.
pub(crate) const SEC_C: usize = 7;
pub(crate) const ELEM: [usize; NSEC] = [8, 1, 24, 16, 16, 16, 16, 12];
const META_LEN: usize = 2 + LONG + 1;
/// Where each section sits in the bytes a table reads: (offset, length in bytes).
pub(crate) type Secs = [(usize, usize); NSEC];

/// The count table (docs/spec/english-mixed.md §7.2, §7.8). Absent or malformed means the digit feature is off: `parse` returns `None` and says nothing else.
///
/// The table is the eight sections of docs/spec/lexicon-binary.md §4.4, read in place: built in memory from the text (`parse`), or the digit
/// sections of a mapped `lexicon-core.sjlx` (`of_core`); either way the same bytes for the same `digits.tsv`, and the same code reads them.
/// Every key lives once in the arena; each section is a flat array sorted by key (UTF-8 byte order) and read by binary search. A repeated key
/// keeps its last row, as a map's `insert` did. `P` is `p_outer` (one row per `v`, sorted by `v`) pointing at its run of `p_inner` (sorted by `w`).
pub struct DigitTable {
    pub(crate) img: Img,
    pub(crate) secs: Secs,
    pub(crate) head: Head,
}

/// The bytes a table reads: its own (built from the text), or the image of the lexicon core whose file carries the table.
pub(crate) enum Img {
    Owned(Box<[u8]>),
    Core(std::sync::Arc<Core>),
}

/// The table's values that are not rows: the totals of `T` and `N`, the `L` rows, and the sum of the `C` counts (not stored: summed from the
/// `C` section when the table is made).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Head {
    pub(crate) t: u64,
    pub(crate) nd: u64,
    pub(crate) l: [u64; LONG + 1],
    pub(crate) sum_c: u64,
}

/// A string inside the arena being built (`parse`).
#[derive(Clone, Copy)]
struct Span {
    off: u32,
    len: u16,
}

/// Sort rows by `key` (stable) and keep the last row of each key.
fn last_wins<T, K: Ord>(rows: &mut Vec<T>, key: impl Fn(&T) -> K) {
    rows.sort_by_key(|r| key(r));
    rows.reverse();
    rows.dedup_by(|a, b| key(a) == key(b));
    rows.reverse();
}

fn intern(arena: &mut String, s: &str) -> Option<Span> {
    let len = u16::try_from(s.len()).ok()?;
    let off = u32::try_from(arena.len()).ok()?;
    u32::try_from(arena.len().checked_add(s.len())?).ok()?;
    arena.push_str(s);
    Some(Span { off, len })
}

/// The sections of a table in `b`, read little-endian where they are used: no `unsafe`, no reinterpreted slice. The loader's checks (`check`)
/// and every lookup read through this one view, so a key compares the same way in both (its bytes, `<[u8]>::cmp`).
#[derive(Clone, Copy)]
struct View<'a> {
    b: &'a [u8],
    secs: &'a Secs,
    arena: &'a [u8],
}

impl<'a> View<'a> {
    fn new(b: &'a [u8], secs: &'a Secs) -> View<'a> {
        let (off, len) = secs[SEC_ARENA];
        View { b, secs, arena: b.get(off..).and_then(|r| r.get(..len)).unwrap_or(&[]) }
    }

    /// The number of elements of section `sec`.
    #[inline]
    fn n(self, sec: usize) -> usize {
        self.secs[sec].1 / ELEM[sec]
    }

    #[inline]
    fn at(self, sec: usize, row: usize) -> usize {
        self.secs[sec].0 + row * ELEM[sec]
    }

    /// The key of `row` of a keyed section as the file has it: (offset, length) in the arena.
    #[inline]
    fn span(self, sec: usize, row: usize) -> (u32, u32) {
        let at = self.at(sec, row);
        (le32(self.b, at), le32(self.b, at + 4))
    }

    /// The key's bytes. A span outside the arena reads as empty: `check` refuses such a table before anything looks a key up.
    #[inline]
    fn key(self, sec: usize, row: usize) -> &'a [u8] {
        let (off, len) = self.span(sec, row);
        self.arena.get(off as usize..).and_then(|r| r.get(..len as usize)).unwrap_or(&[])
    }

    /// The `k`-th count after the key of `row`.
    #[inline]
    fn count(self, sec: usize, row: usize, k: usize) -> u64 {
        le64(self.b, self.at(sec, row) + 8 + 8 * k)
    }

    /// The run of `row` of `p_outer`: where it starts in `p_inner` and its length.
    #[inline]
    fn run(self, row: usize) -> (u32, u32) {
        let at = self.at(SEC_P_OUTER, row);
        (le32(self.b, at + 8), le32(self.b, at + 12))
    }

    /// `row` of `C`: the character's scalar value and its count.
    #[inline]
    fn c(self, row: usize) -> (u32, u64) {
        let at = self.at(SEC_C, row);
        (le32(self.b, at), le64(self.b, at + 4))
    }

    /// The values that are not rows, and the conditions on the counts: `t`, `nd` and the sum of the `C` counts above 0 (`DigitCounts`; with no
    /// `C` count `p_ch` is 0/0 and every score NaN), no `L` count for a length of 0 (`DigitCounts`: the text has no such row), and the sums
    /// of the `W`, `L`, `C` and `P` counts each within 64 bits (`DigitOverflow`: `p_len`, `DigitSums::build` and `Scorer::counts` add
    /// parts of them without a check).
    fn head(self) -> Result<Head, LexbinError> {
        fn sum(mut it: impl Iterator<Item = u64>) -> Result<u64, LexbinError> {
            it.try_fold(0u64, |a, x| a.checked_add(x)).ok_or(LexbinError::DigitOverflow)
        }
        let meta = |i: usize| le64(self.b, self.at(SEC_META, i));
        let (t, nd, mut l) = (meta(0), meta(1), [0u64; LONG + 1]);
        for (k, x) in l.iter_mut().enumerate() {
            *x = meta(2 + k);
        }
        sum((0..self.n(SEC_W)).map(|i| self.count(SEC_W, i, 0)))?;
        sum((0..self.n(SEC_P_INNER)).map(|i| self.count(SEC_P_INNER, i, 0)))?;
        sum(l.iter().copied())?;
        let sum_c = sum((0..self.n(SEC_C)).map(|i| self.c(i).1))?;
        if t == 0 || nd == 0 || sum_c == 0 || l[0] != 0 {
            return Err(LexbinError::DigitCounts);
        }
        Ok(Head { t, nd, l, sum_c })
    }
}

/// Every check of a digit table (docs/spec/lexicon-binary.md §4.4) on the sections `secs` of `b`: `Ok(None)` for no table (all eight sections
/// empty), `Ok(Some(head))` for a table every lookup is safe on, else the kind of the first check that failed. The loader runs it on a
/// mapped file every time (`lexbin::Core::validate`), `parse` on what it built from the text, so the two routes accept the same tables.
/// Nothing here panics or allocates on any bytes; O(the sections' length).
pub(crate) fn check(b: &[u8], secs: &Secs) -> Result<Option<Head>, LexbinError> {
    use LexbinError as E;
    if secs
        .iter()
        .zip(ELEM)
        .any(|(&(off, len), elem)| len % elem != 0 || off.checked_add(len).is_none_or(|end| end > b.len()))
    {
        return Err(E::Layout);
    }
    let v = View::new(b, secs);
    // Present or not: the meta section is 13 values or empty, and with it empty so is every other section.
    if v.n(SEC_META) == 0 {
        return if secs.iter().all(|s| s.1 == 0) { Ok(None) } else { Err(E::DigitPresence) };
    }
    if v.n(SEC_META) != META_LEN {
        return Err(E::DigitPresence);
    }
    let Ok(arena) = std::str::from_utf8(v.arena) else { return Err(E::DigitArena) };
    // `parse` interns every key once per row, so the keys' lengths add up to the arena's. Holding a file to that keeps the key scan below and
    // the order checks after it within O(the arena), however many rows point at the same bytes.
    let mut total = 0u64;
    for sec in [SEC_D, SEC_W, SEC_Q, SEC_P_OUTER, SEC_P_INNER] {
        for i in 0..v.n(sec) {
            let (off, len) = v.span(sec, i);
            let end = off as u64 + len as u64;
            total += len as u64;
            if len > u16::MAX as u32
                || end > arena.len() as u64
                || total > arena.len() as u64
                || !arena.is_char_boundary(off as usize)
                || !arena.is_char_boundary(end as usize)
            {
                return Err(E::DigitSpan);
            }
            // The text splits rows at `\n` and fields at `\t`: no key the text can hold has either.
            if v.key(sec, i).iter().any(|&c| c == b'\t' || c == b'\n') {
                return Err(E::DigitKey);
            }
        }
    }
    for sec in [SEC_D, SEC_W, SEC_Q, SEC_P_OUTER] {
        if (1..v.n(sec)).any(|i| v.key(sec, i - 1) >= v.key(sec, i)) {
            return Err(E::DigitOrder);
        }
    }
    // The runs tile `p_inner` in order, none empty (added in 64 bits: a lookup adds a run's start and length); inside a run the rows ascend by `w`.
    let (inner, mut at) = (v.n(SEC_P_INNER) as u64, 0u64);
    for i in 0..v.n(SEC_P_OUTER) {
        let (start, len) = v.run(i);
        if start as u64 != at || len == 0 {
            return Err(E::DigitRuns);
        }
        at += len as u64;
        if at > inner {
            return Err(E::DigitRuns);
        }
        if (start as usize + 1..at as usize).any(|j| v.key(SEC_P_INNER, j - 1) >= v.key(SEC_P_INNER, j)) {
            return Err(E::DigitRunOrder);
        }
    }
    if at != inner {
        return Err(E::DigitRuns);
    }
    let mut prev = None;
    for i in 0..v.n(SEC_C) {
        let (c, _) = v.c(i);
        let Some(ch) = char::from_u32(c) else { return Err(E::DigitChar) };
        if ch == '\t' || ch == '\n' {
            return Err(E::DigitKey);
        }
        if prev.is_some_and(|p| p >= c) {
            return Err(E::DigitChar);
        }
        prev = Some(c);
    }
    v.head().map(Some)
}

pub(crate) struct DigitFences {
    /// `SEC_D..=SEC_P_INNER`.
    keys: [StrFence; SEC_C - SEC_D],
    c: Fence,
}

impl DigitFences {
    /// For sections `check` accepted.
    pub(crate) fn new(b: &[u8], secs: &Secs) -> DigitFences {
        let v = View::new(b, secs);
        let rows = |sec: usize| (0..v.n(sec)).map(move |row| (row as u32, v.at(sec, row), v.key(sec, row)));
        DigitFences {
            keys: std::array::from_fn(|i| StrFence::new(rows(SEC_D + i))),
            c: Fence::new(secs[SEC_C].0, ELEM[SEC_C], v.n(SEC_C), |row| v.c(row).0),
        }
    }
}

impl DigitTable {
    pub fn parse(text: &str) -> Option<DigitTable> {
        let (mut t, mut nd, mut l) = (0u64, 0u64, [0u64; LONG + 1]);
        let (mut d, mut w, mut q, mut p, mut c) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for line in text.split('\n') {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            let num = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok());
            match *f.first()? {
                "T" => t = num(1)?,
                "N" => nd = num(1)?,
                "S" => {
                    num(1)?;
                }
                "D" => d.push((*f.get(1)?, num(2)?, num(3)?)),
                "W" => w.push((*f.get(1)?, num(2)?)),
                "Q" => q.push((*f.get(1)?, num(2)?)),
                "P" => p.push((*f.get(1)?, *f.get(2)?, num(3)?)),
                "L" => {
                    let k = if *f.get(1)? == "10+" {
                        LONG
                    } else {
                        f.get(1)?.parse::<usize>().ok().filter(|k| (1..LONG).contains(k))?
                    };
                    l[k] = num(2)?;
                }
                "C" => {
                    let mut ch = f.get(1)?.chars();
                    let (ch, None) = (ch.next()?, ch.next()) else { return None };
                    c.push((ch, num(2)?));
                }
                _ => return None,
            }
        }
        last_wins(&mut d, |r| r.0);
        last_wins(&mut w, |r| r.0);
        last_wins(&mut q, |r| r.0);
        last_wins(&mut p, |r| (r.0, r.1));
        last_wins(&mut c, |r| r.0);
        // Deduplicated first, so a repeated key never grows the arena.
        let outer = p.iter().enumerate().filter(|(i, r)| *i == 0 || p[i - 1].0 != r.0).map(|(_, r)| r.0.len());
        let bytes = d
            .iter()
            .map(|r| r.0.len())
            .chain(w.iter().map(|r| r.0.len()))
            .chain(q.iter().map(|r| r.0.len()))
            .chain(p.iter().map(|r| r.1.len()))
            .chain(outer)
            .sum();
        let mut arena = String::with_capacity(bytes);
        let d: Vec<(Span, u64, u64)> =
            d.iter().map(|&(k, a, b)| Some((intern(&mut arena, k)?, a, b))).collect::<Option<_>>()?;
        let w: Vec<(Span, u64)> = w.iter().map(|&(k, n)| Some((intern(&mut arena, k)?, n))).collect::<Option<_>>()?;
        let q: Vec<(Span, u64)> = q.iter().map(|&(k, n)| Some((intern(&mut arena, k)?, n))).collect::<Option<_>>()?;
        let (mut p_outer, mut p_inner): (Vec<(Span, u32, u32)>, Vec<(Span, u64)>) =
            (Vec::new(), Vec::with_capacity(p.len()));
        for (i, &(v, x, n)) in p.iter().enumerate() {
            if i == 0 || p[i - 1].0 != v {
                p_outer.push((intern(&mut arena, v)?, u32::try_from(p_inner.len()).ok()?, 0));
            }
            p_inner.push((intern(&mut arena, x)?, n));
            let o = p_outer.last_mut()?;
            o.2 = u32::try_from(p_inner.len()).ok()? - o.1;
        }
        // The sections, one after another, in the layout the lexicon file stores them in.
        let lens = [
            META_LEN * 8,
            arena.len(),
            d.len() * 24,
            w.len() * 16,
            q.len() * 16,
            p_outer.len() * 16,
            p_inner.len() * 16,
            c.len() * 12,
        ];
        let mut img: Vec<u8> = Vec::with_capacity(lens.iter().sum());
        let mut secs: Secs = [(0, 0); NSEC];
        let span = |img: &mut Vec<u8>, sp: Span| {
            img.extend_from_slice(&sp.off.to_le_bytes());
            img.extend_from_slice(&u32::from(sp.len).to_le_bytes());
        };
        let mut begin = |img: &Vec<u8>, i: usize| secs[i] = (img.len(), lens[i]);
        begin(&img, SEC_META);
        [t, nd].iter().chain(&l).for_each(|x| img.extend_from_slice(&x.to_le_bytes()));
        begin(&img, SEC_ARENA);
        img.extend_from_slice(arena.as_bytes());
        drop(arena);
        begin(&img, SEC_D);
        for &(sp, a, b) in &d {
            span(&mut img, sp);
            img.extend_from_slice(&a.to_le_bytes());
            img.extend_from_slice(&b.to_le_bytes());
        }
        for (i, rows) in [(SEC_W, &w), (SEC_Q, &q)] {
            begin(&img, i);
            for &(sp, n) in rows {
                span(&mut img, sp);
                img.extend_from_slice(&n.to_le_bytes());
            }
        }
        begin(&img, SEC_P_OUTER);
        for &(sp, start, len) in &p_outer {
            span(&mut img, sp);
            img.extend_from_slice(&start.to_le_bytes());
            img.extend_from_slice(&len.to_le_bytes());
        }
        begin(&img, SEC_P_INNER);
        for &(sp, n) in &p_inner {
            span(&mut img, sp);
            img.extend_from_slice(&n.to_le_bytes());
        }
        begin(&img, SEC_C);
        for &(ch, n) in &c {
            img.extend_from_slice(&u32::from(ch).to_le_bytes());
            img.extend_from_slice(&n.to_le_bytes());
        }
        // The checks a mapped table passes (`check`): a table of the text is refused for what a file's is (a count sum past 64 bits, `t`, `nd`
        // or the `C` counts 0), so a `digits.tsv` gives a table on both routes or on neither.
        let head = check(&img, &secs).ok()??;
        Some(DigitTable { img: Img::Owned(img.into_boxed_slice()), secs, head })
    }

    /// The table in the digit sections of `core`'s image (a core `lexbin::Core::validate` passed: a mapped `lexicon-core.sjlx`), reusing
    /// the `Head` computed during `CoreView::validate` (`digits::check`) without rescanning `SEC_W`/`SEC_P_INNER`; `None` when the file
    /// carries no table (built without a `digits.tsv`, or with one that does not parse).
    pub(crate) fn of_core(core: std::sync::Arc<Core>) -> Option<DigitTable> {
        let head = core.digits_head?;
        let secs = core.digits;
        Some(DigitTable { img: Img::Core(core), secs, head })
    }

    /// Where the table's bytes are: `mmap` (the digit sections of a mapped `lexicon-core.sjlx`) or `text` (built from `digits.tsv`).
    pub fn source(&self) -> &'static str {
        match &self.img {
            Img::Core(c) if c.is_mapped() => "mmap",
            _ => "text",
        }
    }

    /// The bytes of each of the eight sections, in the file's order (what `lexbin` writes).
    /// Uses `read_direct_exact_at` on `CoreBytes::Cached` so `BlockCache` stays unpolluted (`SEC-3A-08`).
    pub(crate) fn sections(&self) -> [Cow<'_, [u8]>; NSEC] {
        match self.backing() {
            DigitBacking::Slice(b) => {
                self.secs.map(|(off, len)| Cow::Borrowed(b.get(off..).and_then(|r| r.get(..len)).unwrap_or(&[])))
            }
            DigitBacking::Cached(bf) => self.secs.map(|(off, len)| {
                let mut v = vec![0u8; len];
                bf.read_direct_exact_at(off, &mut v);
                Cow::Owned(v)
            }),
        }
    }

    /// Whether `o` is this table element by element: the values that are not rows (the sum of the `C` counts among them), then every
    /// section's rows, each key as the string its span gives and what follows it by value. The first difference.
    #[cfg(test)]
    pub(crate) fn same_as(&self, o: &DigitTable) -> Result<(), String> {
        if self.head != o.head {
            return Err("the values that are not rows".into());
        }
        let (a, b) = (self.v(), o.v());
        for (sec, name) in
            [(SEC_D, "d"), (SEC_W, "w"), (SEC_Q, "q"), (SEC_P_OUTER, "p_outer"), (SEC_P_INNER, "p_inner")]
        {
            if a.n(sec) != b.n(sec) {
                return Err(format!("{name}: the number of rows"));
            }
            // After the key: one or two counts, or a run's start and length.
            let rest =
                |v: DigitView<'_>, i: usize| (v.count(sec, i, 0), if ELEM[sec] == 24 { v.count(sec, i, 1) } else { 0 });
            if let Some(i) = (0..a.n(sec)).find(|&i| a.key_str(sec, i) != b.key_str(sec, i) || rest(a, i) != rest(b, i))
            {
                return Err(format!("{name}[{i}]"));
            }
        }
        if a.n(SEC_C) != b.n(SEC_C) || (0..a.n(SEC_C)).any(|i| a.c(i) != b.c(i)) {
            return Err("c".into());
        }
        Ok(())
    }

    #[inline]
    fn backing(&self) -> DigitBacking<'_> {
        match &self.img {
            Img::Owned(b) => DigitBacking::Slice(b),
            Img::Core(c) => match &c.bytes {
                CoreBytes::Owned(b) => DigitBacking::Slice(b),
                CoreBytes::Cached(bf) => DigitBacking::Cached(bf),
            },
        }
    }

    #[inline]
    pub(crate) fn v(&self) -> DigitView<'_> {
        let fences = match &self.img {
            Img::Core(c) => c.digits_fences.as_ref(),
            Img::Owned(_) => None,
        };
        DigitView { backing: self.backing(), secs: &self.secs, fences }
    }

    /// Reads the UTF-8 key arena directly without touching `BlockCache` (`SEC-3A-08`).
    pub(crate) fn read_arena_direct(&self) -> Cow<'_, str> {
        let (off, len) = self.secs[SEC_ARENA];
        match self.backing() {
            DigitBacking::Slice(b) => Cow::Borrowed(
                b.get(off..).and_then(|r| r.get(..len)).and_then(|s| std::str::from_utf8(s).ok()).unwrap_or(""),
            ),
            DigitBacking::Cached(bf) => {
                let mut v = vec![0u8; len];
                bf.read_direct_exact_at(off, &mut v);
                let s = String::from_utf8(v).unwrap_or_else(|_| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                Cow::Owned(s)
            }
        }
    }

    /// Walks every `(key, count)` row of a single-count section (`SEC_W`, `SEC_Q`, `SEC_P_INNER`) using chunked
    /// `read_direct_exact_at` on `Cached` so `BlockCache` stays unpolluted (`SEC-3A-08`).
    pub(crate) fn for_each_row_with_arena(&self, arena: &str, sec: usize, mut f: impl FnMut(&str, u64)) {
        debug_assert_eq!(ELEM[sec], 16);
        let (sec_off, sec_len) = self.secs[sec];
        let n = sec_len / 16;
        match self.backing() {
            DigitBacking::Slice(b) => {
                for i in 0..n {
                    let at = sec_off + i * 16;
                    let off = le32(b, at) as usize;
                    let len = le32(b, at + 4) as usize;
                    let cnt = le64(b, at + 8);
                    let k = arena.get(off..off.saturating_add(len)).unwrap_or("");
                    f(k, cnt);
                }
            }
            DigitBacking::Cached(bf) => {
                const CHUNK: usize = 4096;
                let mut buf = vec![0u8; CHUNK * 16];
                let mut i = 0usize;
                while i < n {
                    let take = (n - i).min(CHUNK);
                    let off = i
                        .checked_mul(16)
                        .and_then(|d| sec_off.checked_add(d))
                        .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                    let bytes = take.checked_mul(16).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                    bf.read_direct_exact_at(off, &mut buf[..bytes]);
                    for j in 0..take {
                        let a = j * 16;
                        let koff = u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]]) as usize;
                        let klen = u32::from_le_bytes([buf[a + 4], buf[a + 5], buf[a + 6], buf[a + 7]]) as usize;
                        let cnt = u64::from_le_bytes([
                            buf[a + 8],
                            buf[a + 9],
                            buf[a + 10],
                            buf[a + 11],
                            buf[a + 12],
                            buf[a + 13],
                            buf[a + 14],
                            buf[a + 15],
                        ]);
                        let kend =
                            koff.checked_add(klen).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                        if klen > u16::MAX as usize
                            || kend > arena.len()
                            || !arena.is_char_boundary(koff)
                            || !arena.is_char_boundary(kend)
                        {
                            panic!("{}", crate::block_cache::IO_PANIC_MSG);
                        }
                        f(&arena[koff..kend], cnt);
                    }
                    i += take;
                }
            }
        }
    }

    /// The rows of a section of one count (`W`, `Q`, `p_inner`): each key and its count, in the section's order.
    pub(crate) fn rows(&self, sec: usize) -> impl Iterator<Item = (WordBuf<'_>, u64)> + '_ {
        let v = self.v();
        (0..v.n(sec)).map(move |i| (v.key_str(sec, i), v.count(sec, i, 0)))
    }

    /// The count of `key` in a section of one count.
    fn count_of(&self, sec: usize, key: &str) -> Option<u64> {
        let v = self.v();
        v.find(sec, 0..v.n(sec), key.as_bytes()).map(|i| v.count(sec, i, 0))
    }

    pub(crate) fn w_count(&self, w: &str) -> Option<u64> {
        self.count_of(SEC_W, w)
    }

    /// N(v,D->.) of the `Q` row of `v`.
    pub(crate) fn q_count(&self, v: &str) -> Option<u64> {
        self.count_of(SEC_Q, v)
    }

    /// The `P` run of `v`: its rows' positions in `p_inner` (sorted by `w`); empty without a `P` row of `v`.
    pub(crate) fn p_run(&self, v: &str) -> std::ops::Range<usize> {
        let t = self.v();
        match t.find(SEC_P_OUTER, 0..t.n(SEC_P_OUTER), v.as_bytes()) {
            Some(i) => {
                let (start, len) = t.run(i);
                let start = start as usize;
                let end =
                    start.checked_add(len as usize).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                if matches!(t.backing, DigitBacking::Cached(_)) && end > t.n(SEC_P_INNER) {
                    panic!("{}", crate::block_cache::IO_PANIC_MSG);
                }
                start..end
            }
            None => 0..0,
        }
    }

    pub(crate) fn p_count(&self, v: &str, w: &str) -> Option<u64> {
        let t = self.v();
        t.find(SEC_P_INNER, self.p_run(v), w.as_bytes()).map(|i| t.count(SEC_P_INNER, i, 0))
    }

    fn p_d(&self) -> f64 {
        self.head.nd as f64 / self.head.t as f64
    }

    /// (N(C->D) + beta P(D)) / (N(C) + beta); no D row for `ctx`: P(D).
    pub fn p_d_given(&self, ctx: &str) -> f64 {
        let v = self.v();
        match v.find(SEC_D, 0..v.n(SEC_D), ctx.as_bytes()) {
            None => self.p_d(),
            Some(i) => (v.count(SEC_D, i, 0) as f64 + BETA * self.p_d()) / (v.count(SEC_D, i, 1) as f64 + BETA),
        }
    }

    /// P_len(m | ended) = N(L = m) / N(D); not ended: N(L >= m) / N(D); m >= 10 reads the `10+` row either way.
    pub fn p_len(&self, m: usize, ended: bool) -> f64 {
        let (m, l) = (m.min(LONG), &self.head.l);
        let n = if ended || m == LONG { l[m] } else { l[m..].iter().sum() };
        n as f64 / self.head.nd as f64
    }

    pub fn p_ch(&self, ch: char) -> f64 {
        let (v, want) = (self.v(), u32::from(ch));
        let rows = v.fences.map_or(0..v.n(SEC_C), |f| f.c.narrow(0..v.n(SEC_C), want));
        let (mut lo, mut hi, mut n) = (rows.start, rows.end, 0);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (c, k) = v.c(mid);
            match c.cmp(&want) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    n = k;
                    break;
                }
            }
        }
        n as f64 / self.head.sum_c as f64
    }

    #[inline]
    pub(crate) fn p_after(&self, q: Option<u64>, nw: u64, np: u64, pw: f64) -> f64 {
        let base = (nw as f64 + GAMMA * pw) / (self.head.nd as f64 + GAMMA);
        match q {
            None => base,
            Some(q) => (np as f64 + GAMMA * base) / (q as f64 + GAMMA),
        }
    }

    pub(crate) fn after(&self, v: &str) -> (Option<u64>, std::ops::Range<usize>) {
        (self.q_count(v), self.p_run(v))
    }

    pub(crate) fn w_row(&self, i: usize) -> (WordBuf<'_>, u64) {
        (self.v().key_str(SEC_W, i), self.w_row_count(i))
    }

    pub(crate) fn p_row(&self, i: usize) -> (WordBuf<'_>, u64) {
        (self.v().key_str(SEC_P_INNER, i), self.p_row_count(i))
    }

    #[inline]
    pub(crate) fn w_row_count(&self, i: usize) -> u64 {
        self.v().count(SEC_W, i, 0)
    }

    #[inline]
    pub(crate) fn p_row_count(&self, i: usize) -> u64 {
        self.v().count(SEC_P_INNER, i, 0)
    }

    pub(crate) fn each_w_row(&self, f: impl FnMut(&str, u64)) {
        self.for_each_row_with_arena(&self.read_arena_direct(), SEC_W, f);
    }

    pub(crate) fn each_p_row(&self, f: impl FnMut(&str, u64)) {
        self.for_each_row_with_arena(&self.read_arena_direct(), SEC_P_INNER, f);
    }

    /// (N(v,D->w) + gamma P(w | D)) / (N(v,D->.) + gamma); no Q row for `v`: P(w | D); no P row: N(v,D->w) = 0.
    pub fn p_w_given_vd(&self, w: &str, v: &str, pw: f64) -> f64 {
        let (q, nw) = (self.q_count(v), self.w_count(w).unwrap_or(0));
        self.p_after(q, nw, q.and_then(|_| self.p_count(v, w)).unwrap_or(0), pw)
    }

    /// The successor layer of docs/spec/english-mixed.md §7.6: words with N(v,D->w) > 0 or N(D->w) > 0.
    pub fn is_successor(&self, v: &str, w: &str) -> bool {
        self.w_count(w).is_some() || self.p_count(v, w).is_some()
    }

    /// Every word of the layer for `v`, each once (the words of the `W` rows first, then the `P` words of `v` that no `W` row has).
    pub fn successors<'a>(&'a self, v: &'a str) -> impl Iterator<Item = WordBuf<'a>> + 'a {
        let t = self.v();
        let own = self.p_run(v).map(move |i| t.key_str(SEC_P_INNER, i)).filter(|w| self.w_count(w).is_none());
        self.rows(SEC_W).map(|r| r.0).chain(own)
    }

    /// Every word any successor layer can hold (all `W` words and all `P` words): what the word-reading cache is built for.
    /// Reads directly via `read_direct_exact_at` on `Cached` (`SEC-3A-08`).
    pub fn all_words(&self) -> HashSet<String> {
        let arena = self.read_arena_direct();
        let mut out = HashSet::new();
        self.for_each_row_with_arena(&arena, SEC_W, |w, _| {
            if !out.contains(w) {
                out.insert(w.to_owned());
            }
        });
        self.for_each_row_with_arena(&arena, SEC_P_INNER, |w, _| {
            if !out.contains(w) {
                out.insert(w.to_owned());
            }
        });
        out
    }

    /// `all_words` partitioned across 8 shards in one owned arena so the transient set stays well below macOS's 2 MiB
    /// `Malloc Large` threshold and never pollutes `BlockCache` (`SEC-3A-08`).
    pub(crate) fn all_words_sharded(&self) -> ShardedWords {
        let arena = self.read_arena_direct();
        let mut out = ShardedWords::new();
        self.for_each_row_with_arena(&arena, SEC_W, |w, _| {
            out.insert(w);
        });
        self.for_each_row_with_arena(&arena, SEC_P_INNER, |w, _| {
            out.insert(w);
        });
        out
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DigitBacking<'a> {
    Slice(&'a [u8]),
    Cached(&'a crate::block_cache::BlockFile),
}

/// Dual-backing read view for `DigitTable` (`Slice` for in-memory tables, `Cached` for `BlockFile`-backed `lexicon-core.sjlx`).
#[derive(Clone, Copy)]
pub(crate) struct DigitView<'a> {
    backing: DigitBacking<'a>,
    secs: &'a Secs,
    fences: Option<&'a DigitFences>,
}

impl<'a> DigitView<'a> {
    #[inline]
    pub(crate) fn n(self, sec: usize) -> usize {
        self.secs[sec].1 / ELEM[sec]
    }

    #[inline]
    fn row_off(self, sec: usize, row: usize) -> usize {
        if row >= self.n(sec) {
            panic!("{}", crate::block_cache::IO_PANIC_MSG);
        }
        row.checked_mul(ELEM[sec])
            .and_then(|d| self.secs[sec].0.checked_add(d))
            .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG))
    }

    #[inline]
    fn span(self, sec: usize, row: usize) -> (u32, u32) {
        let at = self.row_off(sec, row);
        match self.backing {
            DigitBacking::Slice(b) => (le32(b, at), le32(b, at + 4)),
            DigitBacking::Cached(bf) => {
                let raw = bf.read_array::<8>(at);
                (
                    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                )
            }
        }
    }

    #[inline]
    fn cmp_key(self, sec: usize, row: usize, target: &[u8]) -> std::cmp::Ordering {
        let (off, len) = self.span(sec, row);
        let (arena_off, arena_len) = self.secs[SEC_ARENA];
        match self.backing {
            DigitBacking::Slice(b) => {
                let arena = b.get(arena_off..).and_then(|r| r.get(..arena_len)).unwrap_or(&[]);
                let k = arena.get(off as usize..).and_then(|r| r.get(..len as usize)).unwrap_or(&[]);
                k.cmp(target)
            }
            DigitBacking::Cached(bf) => {
                let (off, len) = (off as usize, len as usize);
                let end = off.checked_add(len).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                if len > u16::MAX as usize || end > arena_len {
                    panic!("{}", crate::block_cache::IO_PANIC_MSG);
                }
                let abs = arena_off.checked_add(off).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                bf.cmp_bytes_at(abs, len, target)
            }
        }
    }

    #[inline]
    pub(crate) fn key_str(self, sec: usize, row: usize) -> WordBuf<'a> {
        let (off, len) = self.span(sec, row);
        let (arena_off, arena_len) = self.secs[SEC_ARENA];
        match self.backing {
            DigitBacking::Slice(b) => {
                let arena = b.get(arena_off..).and_then(|r| r.get(..arena_len)).unwrap_or(&[]);
                let k = arena.get(off as usize..).and_then(|r| r.get(..len as usize)).unwrap_or(&[]);
                WordBuf::Borrowed(std::str::from_utf8(k).unwrap_or(""))
            }
            DigitBacking::Cached(bf) => {
                read_word_buf_from_block_file(bf, arena_off, arena_len, off, len, u16::MAX as usize)
            }
        }
    }

    #[inline]
    fn count(self, sec: usize, row: usize, k: usize) -> u64 {
        let field = 8usize.saturating_add(k.saturating_mul(8));
        if field.checked_add(8).is_none_or(|end| end > ELEM[sec]) {
            panic!("{}", crate::block_cache::IO_PANIC_MSG);
        }
        let at =
            self.row_off(sec, row).checked_add(field).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
        match self.backing {
            DigitBacking::Slice(b) => le64(b, at),
            DigitBacking::Cached(bf) => bf.read_u64_le(at),
        }
    }

    #[inline]
    pub(crate) fn run(self, row: usize) -> (u32, u32) {
        let at = self
            .row_off(SEC_P_OUTER, row)
            .checked_add(8)
            .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
        match self.backing {
            DigitBacking::Slice(b) => (le32(b, at), le32(b, at + 4)),
            DigitBacking::Cached(bf) => {
                let raw = bf.read_array::<8>(at);
                (
                    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                )
            }
        }
    }

    #[inline]
    fn c(self, row: usize) -> (u32, u64) {
        let at = self.row_off(SEC_C, row);
        match self.backing {
            DigitBacking::Slice(b) => (le32(b, at), le64(b, at + 4)),
            DigitBacking::Cached(bf) => {
                let raw = bf.read_array::<12>(at);
                (
                    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    u64::from_le_bytes([raw[4], raw[5], raw[6], raw[7], raw[8], raw[9], raw[10], raw[11]]),
                )
            }
        }
    }

    fn find(self, sec: usize, rows: std::ops::Range<usize>, key: &[u8]) -> Option<usize> {
        let n = self.n(sec);
        if rows.start > rows.end || rows.end > n {
            if matches!(self.backing, DigitBacking::Cached(_)) {
                panic!("{}", crate::block_cache::IO_PANIC_MSG);
            }
            return None;
        }
        let rows = self.fences.map_or(rows.clone(), |f| f.keys[sec - SEC_D].narrow(rows, key));
        let (mut lo, mut hi) = (rows.start, rows.end);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.cmp_key(sec, mid, key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }
}
