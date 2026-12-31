// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predidx/order.rs (Apache-2.0) for Mini.
use super::{Image, PredidxError as E, R};
use crate::block_cache::BLOCK_SIZE;
use crate::lm::{Lm, LmStartupView, SideFields};
use crate::predict::{Ent, EntsView, PagedF64, PrefixTabHead, Syl, U32View, Unit};
use crate::{le32, le64};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) const REC: usize = 0;
pub(crate) const MULTI_OFF: usize = 1;
pub(crate) const MULTI: usize = 2;
pub(crate) const WORD_AT: usize = 3;
pub(crate) const RX: usize = 4;
pub(crate) const UB: usize = 5;
pub(crate) const S2: usize = 6;
pub(crate) const SUM_HEAD: usize = 7;
pub(crate) const SUM_OFF: usize = 8;
pub(crate) const SUM_CLS: usize = 9;
pub(crate) const FC_OFF: usize = 10;
pub(crate) const FC_LIST: usize = 11;
pub(crate) const CHAR_START: usize = 12;
pub(crate) const N_SEC: usize = 13;
pub(crate) const ELEM: [usize; N_SEC] = [26, 4, 12, 4, 4, 4, 2, 56, 4, 10, 4, 2, 4];

const MAX_SIDS: usize = 2047;
const MAX_U16: usize = 65_535;
pub(crate) const LEN_MOST: u32 = 31;
pub(crate) const UB_BLOCK: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct At(pub(crate) u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Found {
    None,
    One(u32),
    Several(u32),
}

impl At {
    pub(crate) const NONE: At = At(u32::MAX);
    const LOW: u32 = (1 << 26) - 1;
    const SEVERAL: u32 = 1 << 31;

    fn new(at: Found, len: u32) -> At {
        let len = len.min(LEN_MOST) << 26;
        match at {
            Found::None => At::NONE,
            Found::One(place) => At(place | len),
            Found::Several(list) => At(list | len | At::SEVERAL),
        }
    }
    #[inline]
    pub(crate) fn find(self) -> Found {
        if self == At::NONE {
            Found::None
        } else if self.0 & At::SEVERAL == 0 {
            Found::One(self.0 & At::LOW)
        } else {
            Found::Several(self.0 & At::LOW)
        }
    }
    #[inline]
    fn len(self) -> u32 {
        self.0 >> 26 & LEN_MOST
    }
    #[inline]
    pub(crate) fn length(self) -> Option<usize> {
        Some(self.len()).filter(|&n| n != LEN_MOST).map(|n| n as usize)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Rec {
    pub(crate) at: At,
    pub(crate) lp: f64,
    pub(crate) side: SideFields,
}

impl Rec {
    fn to_le(self) -> [u8; ELEM[REC]] {
        let mut b = [0; ELEM[REC]];
        b[..4].copy_from_slice(&self.at.0.to_le_bytes());
        b[4..8].copy_from_slice(&self.side.np1.to_le_bytes());
        b[8..10].copy_from_slice(&self.side.class.to_le_bytes());
        b[10..18].copy_from_slice(&self.lp.to_bits().to_le_bytes());
        b[18..].copy_from_slice(&self.side.emit.to_bits().to_le_bytes());
        b
    }
    #[inline]
    pub(crate) fn from_le(b: &[u8; ELEM[REC]]) -> Rec {
        Rec {
            at: At(le32(b, 0)),
            lp: f64::from_bits(le64(b, 10)),
            side: SideFields { np1: le32(b, 4), class: le16(b, 8), emit: f64::from_bits(le64(b, 18)) },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Scale {
    pub(crate) lo: f64,
    pub(crate) step: f64,
}

impl Scale {
    fn of(us: impl Iterator<Item = f64>) -> Scale {
        let (lo, hi) =
            us.filter(|u| u.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), u| (a.min(u), b.max(u)));
        if lo > hi {
            return Scale { lo: 0.0, step: 1.0 };
        }
        Scale { lo, step: ((hi - lo) / 65_000.0).max(1e-9) }
    }
    /// Rounded up, and one more: the roundings of the division and of `value` never make it less than `u`.
    pub(crate) fn code(&self, u: f64) -> u16 {
        // A bound of minus infinity (a score whose probability is 0) becomes 0; there are at most 65,002 codes.
        (((u - self.lo) / self.step).ceil() + 1.0).clamp(0.0, MAX_U16 as f64) as u16
    }
    /// The largest code stands for no bound at all: the entries the scale was made from never have it, a pack's may.
    #[inline]
    pub(crate) fn value(&self, q: u16) -> f64 {
        if q == u16::MAX { f64::INFINITY } else { self.lo + q as f64 * self.step }
    }
}

#[inline]
fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn s2_of(second: Option<u16>, len: u32) -> u16 {
    second.map_or(0, |s| s + 1) | (len.min(LEN_MOST) as u16) << 11
}

#[derive(Clone)]
pub(crate) struct Sections {
    pub(crate) bytes: Vec<u8>,
    pub(crate) at: [(usize, usize); N_SEC],
    pub(crate) scale: [Scale; 2],
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Sids {
    symbols: Box<[char]>,
    keys: Box<[(u32, u32, Option<char>)]>,
    of_syl: Box<[u16]>,
}

const NO_SID: u16 = u16::MAX;

impl Sids {
    fn new(syls: &[Option<Syl>]) -> R<Sids> {
        Sids::of(syls.iter().map(Option::as_ref), MAX_SIDS)
    }
    pub(crate) fn of<'s>(syls: impl Iterator<Item = Option<&'s Syl>> + Clone, most: usize) -> R<Sids> {
        let mut sorted: Vec<(&[char], Option<char>)> = syls.clone().flatten().map(|y| (&y.chars[..], y.tone)).collect();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() > most {
            return Err(E::Limits);
        }
        let mut symbols = Vec::with_capacity(sorted.iter().map(|k| k.0.len()).sum());
        let mut keys = Vec::with_capacity(sorted.len());
        for (chars, tone) in &sorted {
            keys.push((symbols.len() as u32, chars.len() as u32, *tone));
            symbols.extend_from_slice(chars);
        }
        let of_syl = syls
            .map(|y| {
                y.map_or(NO_SID, |y| sorted.binary_search(&(&y.chars, y.tone)).expect("a syllable of the list") as u16)
            })
            .collect();
        Ok(Sids { symbols: symbols.into(), keys: keys.into(), of_syl })
    }
    #[inline]
    pub(crate) fn symbols(&self, sid: usize) -> &[char] {
        let (at, len, _) = self.keys[sid];
        &self.symbols[at as usize..(at + len) as usize]
    }
    #[inline]
    pub(crate) fn tone(&self, sid: usize) -> Option<char> {
        self.keys[sid].2
    }
    #[inline]
    pub(crate) fn of_syllable(&self, s: u32) -> u16 {
        self.of_syl[s as usize]
    }
    fn point(&self, from: usize, below: impl Fn(usize) -> bool) -> usize {
        let (mut a, mut z) = (from, self.len());
        while a < z {
            let m = (a + z) / 2;
            if below(m) {
                a = m + 1;
            } else {
                z = m;
            }
        }
        a
    }
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }
    #[cfg(test)]
    fn bytes(&self) -> usize {
        use std::mem::size_of_val;
        size_of_val(&*self.symbols) + size_of_val(&*self.keys) + size_of_val(&*self.of_syl)
    }
    pub(crate) fn find(&self, chars: &[char], tone: Option<char>) -> Option<usize> {
        let i = self.point(0, |s| (self.symbols(s), self.keys[s].2) < (chars, tone));
        (i < self.len() && (self.symbols(i), self.keys[i].2) == (chars, tone)).then_some(i)
    }
    pub(crate) fn starting(&self, chars: &[char]) -> std::ops::Range<usize> {
        let lo = self.point(0, |s| self.symbols(s) < chars);
        lo..self.point(lo, |s| self.symbols(s).starts_with(chars))
    }
    pub(crate) fn taken_by(&self, u: &Unit) -> std::ops::Range<usize> {
        if u.done { self.find(&u.chars, u.tone).map_or(0..0, |s| s..s + 1) } else { self.starting(&u.chars) }
    }
    pub(crate) fn prefixes(&self, used: impl Fn(usize) -> bool) -> Vec<Vec<char>> {
        let mut out: Vec<Vec<char>> = (0..self.len())
            .filter(|&s| used(s))
            .flat_map(|s| (1..=self.symbols(s).len()).map(move |j| self.symbols(s)[..j].to_vec()))
            .collect();
        out.sort_unstable();
        out.dedup();
        out.shrink_to_fit();
        out
    }
}

pub(crate) struct Bits {
    words: usize,
    bits: Vec<u64>,
}

impl Bits {
    pub(crate) fn new(groups: usize, chars: usize) -> Bits {
        let words = chars.div_ceil(64);
        Bits { words, bits: vec![0; groups * words] }
    }
    #[inline]
    pub(crate) fn set(&mut self, group: usize, c: usize) {
        self.bits[group * self.words + c / 64] |= 1 << (c % 64);
    }
    pub(crate) fn union(&self, groups: std::ops::Range<usize>) -> impl Iterator<Item = u16> + '_ {
        (0..self.words).flat_map(move |k| {
            let mut b = groups.clone().fold(0, |a, g| a | self.bits[g * self.words + k]);
            std::iter::from_fn(move || {
                (b != 0).then(|| {
                    let c = k * 64 + b.trailing_zeros() as usize;
                    b &= b - 1;
                    c as u16
                })
            })
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Src<'a> {
    pub(crate) ents: EntsView<'a>,
    pub(crate) rd_to_lex: U32View<'a>,
    pub(crate) syls: &'a [Option<Syl>],
    pub(crate) base: &'a crate::LexStartupView<'a>,
    pub(crate) lm: &'a Lm,
    pub(crate) sv: &'a LmStartupView<'a>,
}

impl Src<'_> {
    fn seq(&self, sids: &Sids, rd: u32, out: &mut Vec<u16>) {
        out.clear();
        out.extend(
            self.base.reading_syl_ids(self.rd_to_lex.at(rd as usize) as usize).iter().map(|s| sids.of_syl[s as usize]),
        );
    }
}

fn sums(
    src: &Src<'_>,
    first_sid: &[u16],
    anc: &[Vec<u16>],
    np: usize,
    earlier: &Several,
    word: impl Fn(Option<u32>, f64) -> ([f64; 2], Option<(usize, f64)>),
) -> (Vec<PrefixTabHead>, Vec<Vec<(u16, f64)>>) {
    let (ng, k3) = (np + anc.len(), src.lm.class_slots());
    let mut heads = vec![PrefixTabHead::default(); ng];
    let mut dense = PagedF64::new(ng * k3);
    for (pos, e) in src.ents.iter().enumerate() {
        let s = first_sid[pos] as usize;
        let before: Vec<usize> = earlier
            .of(e.wix)
            .iter()
            .take_while(|&&p| p < pos as u32)
            .map(|&p| first_sid[p as usize] as usize)
            .collect();
        if before.contains(&s) {
            // An earlier entry of the word has the same syllable, and with it every prefix.
            continue;
        }
        let (pb, class) = word((e.wid != u32::MAX).then_some(e.wid), e.lp);
        let mut put = |g: usize| heads[g].put(true, pb, class, &mut |cw, x| dense.add_assign(g * k3 + cw, x));
        put(np + s);
        anc[s].iter().filter(|p| !before.iter().any(|&b| anc[b].contains(p))).for_each(|&p| put(p as usize));
    }
    let classes = (0..ng)
        .map(|g| (0..k3).map(|cw| (cw as u16, dense.get(g * k3 + cw))).filter(|c| c.1 != 0.0).collect())
        .collect();
    (heads, classes)
}

struct Several {
    first: Vec<u32>,
    more: HashMap<u32, Vec<u32>>,
}

impl Several {
    fn new(ents: EntsView<'_>, words: usize) -> Several {
        let mut me = Several { first: vec![u32::MAX; words], more: HashMap::new() };
        for (pos, e) in ents.iter().enumerate() {
            let first = &mut me.first[e.wix as usize];
            if *first == u32::MAX {
                *first = pos as u32;
            } else {
                me.more.entry(e.wix).or_insert_with(|| vec![*first]).push(pos as u32);
            }
        }
        me
    }
    fn of(&self, wix: u32) -> &[u32] {
        match self.more.get(&wix) {
            Some(l) => l,
            None if self.first[wix as usize] == u32::MAX => &[],
            None => std::slice::from_ref(&self.first[wix as usize]),
        }
    }
}

fn ancestors(sids: &Sids, prefixes: &[Vec<char>], used: impl Fn(usize) -> bool) -> Vec<Vec<u16>> {
    let number =
        |p: &[char]| prefixes.binary_search_by(|x| x.as_slice().cmp(p)).expect("a prefix of a syllable in use") as u16;
    (0..sids.len())
        .map(|s| (1..=if used(s) { sids.symbols(s).len() } else { 0 }).map(|j| number(&sids.symbols(s)[..j])).collect())
        .collect()
}

pub(crate) fn build(src: &Src<'_>) -> R<Sections> {
    let (n, nw, v) = (src.ents.len(), src.base.core_word_count(), src.lm.vocab_len());
    if n >= At::LOW as usize {
        return Err(E::Limits);
    }
    let sids = Sids::new(src.syls)?;
    // The readings by their syllables: `rank` is the same for two readings of the same syllables.
    let nr = src.rd_to_lex.len();
    let (mut seqs, mut seq_at, mut seq) = (Vec::<u16>::new(), vec![0usize], Vec::new());
    for rd in 0..nr as u32 {
        src.seq(&sids, rd, &mut seq);
        seqs.extend(&seq);
        seq_at.push(seqs.len());
    }
    let seq_of = |rd: u32| &seqs[seq_at[rd as usize]..seq_at[rd as usize + 1]];
    let mut order: Vec<u32> = (0..nr as u32).collect();
    order.sort_by(|&a, &b| seq_of(a).cmp(seq_of(b)));
    let mut rank = vec![0u32; nr];
    for w in order.windows(2) {
        rank[w[1] as usize] = rank[w[0] as usize] + u32::from(seq_of(w[0]) != seq_of(w[1]));
    }
    // The entries of a rank stay in index order.
    let mut next = vec![0u32; nr + 1];
    src.ents.iter().for_each(|e| next[rank[e.rd as usize] as usize + 1] += 1);
    (1..=nr).for_each(|r| next[r] += next[r - 1]);
    let (mut rx, mut place, mut s2, mut first_sid) = (vec![0u32; n], vec![0u32; n], vec![0u16; n], vec![0u16; n]);
    for (pos, e) in src.ents.iter().enumerate() {
        let (q, i) = (seq_of(e.rd), &mut next[rank[e.rd as usize] as usize]);
        (rx[*i as usize], place[pos], s2[*i as usize], first_sid[pos]) =
            (pos as u32, *i, s2_of(q.get(1).copied(), e.wlen), q[0]);
        *i += 1;
    }
    drop((seqs, seq_at, order, rank, next));
    // The words, the lists of those with several entries in the order of the lexicon's words.
    let words = Several::new(src.ents, nw);
    let (mut word_at, mut multi_off, mut multi) = (vec![At::NONE; nw], vec![0u32], Vec::<(u32, f64)>::new());
    let mut at_id = vec![(At::NONE, 0.0); v];
    if src.lm.has_kn() && (0..v).any(|id| src.sv.side_fields(id as u32).np1 == u32::MAX) {
        return Err(E::Limits);
    }
    for wix in 0..nw as u32 {
        let l = words.of(wix);
        let Some(&best) = l.first() else { continue };
        let e = src.ents.get(best as usize);
        let (found, lp) = if l.len() == 1 {
            (Found::One(place[best as usize]), e.lp)
        } else {
            multi.extend(l.iter().map(|&p| (place[p as usize], src.ents.get(p as usize).lp)));
            multi_off.push(multi.len() as u32);
            (Found::Several(multi_off.len() as u32 - 2), 0.0)
        };
        let at = At::new(found, e.wlen);
        word_at[wix as usize] = at;
        if e.wid != u32::MAX {
            at_id[e.wid as usize] = (at, lp);
        }
    }
    // The bounds.
    let pc_most = src.sv.class_most();
    let bounds: Vec<[f64; 2]> = rx
        .iter()
        .map(|&pos| src.ents.get(pos as usize))
        .map(|e| src.sv.unseen_most((e.wid != u32::MAX).then_some(e.wid), e.lp, &pc_most))
        .collect();
    let scale = [0, 1].map(|k| Scale::of(bounds.iter().map(|u| u[k])));
    // The first characters of the model's words, whose ids are in the order of their bytes.
    let (mut char_start, mut group_of, mut last) = (vec![2u32], vec![0u16; v], None);
    for (id, group) in group_of.iter_mut().enumerate().skip(2) {
        let c = src.sv.first_char(id);
        if last.is_some_and(|l| l != c) {
            char_start.push(id as u32);
        }
        last = Some(c);
        *group = u16::try_from(char_start.len() - 1).ok().filter(|&g| (g as usize) < MAX_U16).ok_or(E::Limits)?;
    }
    if last.is_some() {
        char_start.push(v as u32);
    }
    // The groups.
    let mut used = vec![false; sids.len()];
    first_sid.iter().for_each(|&s| used[s as usize] = true);
    let prefixes = sids.prefixes(|s| used[s]);
    let anc = ancestors(&sids, &prefixes, |s| used[s]);
    let mut chars = Bits::new(sids.len(), char_start.len());
    for (e, &s) in src.ents.iter().zip(&first_sid).filter(|(e, _)| e.wid != u32::MAX) {
        chars.set(s as usize, group_of[e.wid as usize] as usize);
    }
    let (heads, classes) = sums(src, &first_sid, &anc, prefixes.len(), &words, |w, lp| {
        (src.sv.unigram_back_both(w, lp), src.sv.class_emit(w))
    });

    let mut out =
        Out { bytes: Vec::with_capacity(v * ELEM[REC] + n * 10 + nw * 4 + (3 << 20)), at: [(0, 0); N_SEC], next: 0 };
    out.section(
        REC,
        at_id
            .iter()
            .enumerate()
            .flat_map(|(id, &(at, lp))| Rec { at, lp, side: src.sv.side_fields(id as u32) }.to_le()),
    );
    out.section(MULTI_OFF, multi_off.iter().flat_map(|x| x.to_le_bytes()));
    out.section(
        MULTI,
        multi.iter().flat_map(|&(place, lp)| place.to_le_bytes().into_iter().chain(lp.to_bits().to_le_bytes())),
    );
    out.section(WORD_AT, word_at.iter().flat_map(|a| a.0.to_le_bytes()));
    out.section(RX, rx.iter().flat_map(|x| x.to_le_bytes()));
    out.section(UB, bounds.iter().flat_map(|u| [0, 1].map(|k| scale[k].code(u[k]).to_le_bytes())).flatten());
    out.section(S2, s2.iter().flat_map(|x| x.to_le_bytes()));
    out.section(SUM_HEAD, heads.iter().flat_map(|h| h.to_le()));
    let ends = |lens: &mut dyn Iterator<Item = usize>| -> Vec<u32> {
        std::iter::once(0)
            .chain(lens.scan(0, |a, l| {
                *a += l as u32;
                Some(*a)
            }))
            .collect()
    };
    out.section(SUM_OFF, ends(&mut classes.iter().map(Vec::len)).iter().flat_map(|x| x.to_le_bytes()));
    out.section(
        SUM_CLS,
        classes.iter().flatten().flat_map(|&(cw, x)| cw.to_le_bytes().into_iter().chain(x.to_bits().to_le_bytes())),
    );
    let lists: Vec<Vec<u16>> = prefixes
        .iter()
        .map(|p| chars.union(sids.starting(p)).collect())
        .chain((0..sids.len()).map(|s| chars.union(s..s + 1).collect()))
        .collect();
    out.section(FC_OFF, ends(&mut lists.iter().map(Vec::len)).iter().flat_map(|x| x.to_le_bytes()));
    out.section(FC_LIST, lists.iter().flatten().flat_map(|x| x.to_le_bytes()));
    out.section(CHAR_START, char_start.iter().flat_map(|x| x.to_le_bytes()));
    Ok(Sections { bytes: out.bytes, at: out.at, scale })
}

struct Out {
    bytes: Vec<u8>,
    at: [(usize, usize); N_SEC],
    next: usize,
}

impl Out {
    fn section(&mut self, i: usize, b: impl Iterator<Item = u8>) {
        assert_eq!(i, self.next, "the sections are written in their order");
        self.next += 1;
        let off = self.bytes.len().next_multiple_of(8);
        self.bytes.resize(off, 0);
        self.bytes.extend(b);
        self.at[i] = (off, self.bytes.len() - off);
    }
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Resident {
    pub(crate) sids: Sids,
    pub(crate) sid_at: Box<[u32]>,
    /// The groups before the syllables', sorted.
    pub(crate) prefixes: Vec<Vec<char>>,
    pub(crate) fc_off: Box<[u32]>,
    pub(crate) fc_list: Box<[u16]>,
    pub(crate) char_start: Box<[u32]>,
    pub(crate) ub_most: Box<[[u16; 2]]>,
    pub(crate) scale: [Scale; 2],
}

impl Resident {
    #[cfg(test)]
    pub(crate) fn field_bytes(&self) -> Vec<(&'static str, usize)> {
        use std::mem::size_of_val;
        vec![
            ("syllables", self.sids.bytes() + size_of_val(&*self.sid_at)),
            ("prefixes", self.prefixes.iter().map(|p| 24 + p.capacity() * 4).sum()),
            (
                "first characters",
                size_of_val(&*self.fc_off) + size_of_val(&*self.fc_list) + size_of_val(&*self.char_start),
            ),
            ("block bounds", size_of_val(&*self.ub_most)),
        ]
    }
}

/// Offsets that start at 0, never fall and end at `end`.
#[path = "order/validate.rs"]
mod validate;
pub(crate) use validate::{check, check_derived};

#[cfg(test)]
#[path = "order/tests.rs"]
pub(super) mod tests;

pub(crate) struct Tables {
    img: Arc<Image>,
    at: [(usize, usize); N_SEC],
    pub(crate) res: Resident,
}

pub(crate) trait Bytes {
    fn arr<const N: usize>(&self, off: usize) -> [u8; N];
}

impl Bytes for Image {
    #[inline]
    fn arr<const N: usize>(&self, off: usize) -> [u8; N] {
        self.read_array::<N>(off)
    }
}

/// The tables for a sweep at load, which must not go through the block cache.
pub(crate) struct LoadView<'a> {
    img: &'a Image,
    map: Option<crate::mmap::TempMapped>,
}

impl Bytes for LoadView<'_> {
    #[inline]
    fn arr<const N: usize>(&self, off: usize) -> [u8; N] {
        match &self.map {
            Some(b) => b[off..off + N].try_into().expect("N bytes"),
            None => self.img.read_array::<N>(off),
        }
    }
}

#[derive(Default)]
pub(crate) struct Window {
    at: usize,
    len: usize,
    last: usize,
    buf: Vec<u8>,
}

impl Window {
    pub(crate) fn reset(&mut self) {
        (self.len, self.last) = (0, 0);
    }
    #[inline]
    fn arr<const N: usize>(&mut self, img: &Image, off: usize) -> [u8; N] {
        if let Some(b) = img.mapped_bytes() {
            return b[off..off + N].try_into().expect("N bytes");
        }
        if off < self.at || off + N > self.at + self.len {
            let block = off / BLOCK_SIZE + 1;
            if block != self.last {
                self.last = block;
                return img.read_array::<N>(off);
            }
            self.fill(img, off, N);
        }
        self.buf[off - self.at..off - self.at + N].try_into().expect("N bytes")
    }
    #[cold]
    #[inline(never)]
    fn fill(&mut self, img: &Image, off: usize, n: usize) {
        let Image::Cached(file) = img else { unreachable!("bytes in memory are read in place") };
        let start = off / BLOCK_SIZE * BLOCK_SIZE;
        let end = (off + n).next_multiple_of(BLOCK_SIZE).min(file.len());
        if self.buf.len() < end - start {
            self.buf.resize(2 * BLOCK_SIZE, 0);
        }
        // Not valid until the bytes are there: a read that fails unwinds from here.
        self.len = 0;
        file.read_exact_at(start, &mut self.buf[..end - start]);
        (self.at, self.len) = (start, end - start);
    }
}

impl Tables {
    pub(crate) fn load_view(&self) -> LoadView<'_> {
        LoadView { img: &self.img, map: self.img.temp_map() }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> &Image {
        &self.img
    }

    #[inline]
    pub(crate) fn rec(&self, w: &mut Window, id: u32) -> Rec {
        Rec::from_le(&w.arr(&self.img, self.at[REC].0 + ELEM[REC] * id as usize))
    }
    #[inline]
    pub(crate) fn rec_in(&self, b: &impl Bytes, id: u32) -> Rec {
        Rec::from_le(&b.arr(self.at[REC].0 + ELEM[REC] * id as usize))
    }

    #[inline]
    pub(crate) fn word_in(&self, b: &impl Bytes, wix: u32) -> At {
        At(u32::from_le_bytes(b.arr(self.at[WORD_AT].0 + 4 * wix as usize)))
    }

    pub(crate) fn several<'b>(&'b self, b: &'b impl Bytes, k: u32) -> impl Iterator<Item = (u32, f64)> + 'b {
        let ends: [u8; 8] = b.arr(self.at[MULTI_OFF].0 + 4 * k as usize);
        (le32(&ends, 0)..le32(&ends, 4)).map(move |j| {
            let x: [u8; ELEM[MULTI]] = b.arr(self.at[MULTI].0 + ELEM[MULTI] * j as usize);
            (le32(&x, 0), f64::from_bits(le64(&x, 4)))
        })
    }

    pub(crate) fn places<'b>(&'b self, b: &'b impl Bytes, at: At) -> impl Iterator<Item = u32> + 'b {
        let (one, k) = match at.find() {
            Found::None => (None, None),
            Found::One(place) => (Some(place), None),
            Found::Several(k) => (None, Some(k)),
        };
        one.into_iter().chain(k.into_iter().flat_map(move |k| self.several(b, k).map(|x| x.0)))
    }

    /// The position in index order of the entry at `place` of the reading order.
    #[inline]
    pub(crate) fn pos_in(&self, b: &impl Bytes, place: u32) -> u32 {
        u32::from_le_bytes(b.arr(self.at[RX].0 + 4 * place as usize))
    }

    #[inline]
    pub(crate) fn second(&self, place: u32) -> u16 {
        u16::from_le_bytes(self.img.read_array(self.at[S2].0 + 2 * place as usize)) & 0x7FF
    }

    #[inline]
    pub(crate) fn length_and_second(&self, w: &mut Window, place: u32) -> (usize, u16) {
        let x = u16::from_le_bytes(w.arr(&self.img, self.at[S2].0 + 2 * place as usize));
        ((x >> 11) as usize, x & 0x7FF)
    }

    #[inline]
    pub(crate) fn bound(&self, w: &mut Window, place: u32, prof: usize) -> u16 {
        u16::from_le_bytes(w.arr(&self.img, self.at[UB].0 + 4 * place as usize + 2 * prof))
    }

    pub(crate) fn group(&self, u: &Unit) -> Option<usize> {
        let r = &self.res;
        if u.done {
            r.sids.find(&u.chars, u.tone).map(|s| r.prefixes.len() + s)
        } else {
            r.prefixes.binary_search_by(|p| p.as_slice().cmp(&u.chars)).ok()
        }
    }

    pub(crate) fn head(&self, group: usize) -> PrefixTabHead {
        PrefixTabHead::from_le(&self.img.read_array(self.at[SUM_HEAD].0 + 56 * group))
    }
    pub(crate) fn classes(&self, group: usize) -> Vec<(u16, f64)> {
        let ends: [u8; 8] = self.img.read_array(self.at[SUM_OFF].0 + 4 * group);
        let (a, z) = (le32(&ends, 0) as usize, le32(&ends, 4) as usize);
        let mut b = vec![0; 10 * (z - a)];
        self.img.read_exact_at(self.at[SUM_CLS].0 + 10 * a, &mut b);
        b.as_chunks::<10>().0.iter().map(|x| (le16(x, 0), f64::from_bits(le64(x, 2)))).collect()
    }

    pub(crate) fn first_chars(&self, u: &Unit) -> &[u16] {
        self.group(u).map_or(&[], |g| self.group_chars(g))
    }
    pub(crate) fn group_chars(&self, group: usize) -> &[u16] {
        let r = &self.res;
        &r.fc_list[r.fc_off[group] as usize..r.fc_off[group + 1] as usize]
    }

    pub(crate) fn new(img: Arc<Image>, at: [(usize, usize); N_SEC], res: Resident) -> Tables {
        Tables { img, at, res }
    }

    pub(crate) fn built(src: &Src<'_>) -> R<Tables> {
        let s = build(src)?;
        let res = check(&s.bytes, &s.at, s.scale, src)?;
        Ok(Tables { img: Arc::new(Image::Owned(s.bytes)), at: s.at, res })
    }

    pub(crate) fn sections(&self) -> Sections {
        let mut out = Out { bytes: Vec::new(), at: [(0, 0); N_SEC], next: 0 };
        for (i, &(off, len)) in self.at.iter().enumerate() {
            let mut b = vec![0; len];
            self.img.read_exact_at(off, &mut b);
            out.section(i, b.into_iter());
        }
        Sections { bytes: out.bytes, at: out.at, scale: self.res.scale }
    }
}
