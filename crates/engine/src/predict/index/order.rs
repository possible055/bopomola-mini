// Adapted from BopoMola v1.4.0 core/src/predidx/order.rs and predict/run.rs (Apache-2.0).
use super::binary::{Image, PredidxError as E, R};
use super::{Ent, EntsView, IndexCore, PrefixesView, U32View, U32s};
use crate::block_cache::LocalBlocks;
use crate::predict::lpz::{LEAF_MULTI, NO_ENT, PrefixTabHead};
use crate::predict::{LpzCore, Syl, Unit};
use crate::{LexStartupView, le32, le64};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::sync::Arc;

pub(super) const RX: usize = 0;
pub(super) const WORD: usize = 1;
pub(super) const MODEL: usize = 2;
pub(super) const CHAIN: usize = 3;
pub(super) const OFF: usize = 4;
pub(super) const CLASS: usize = 5;
pub(super) const HEAD: usize = 6;
pub(super) const COUNT: usize = 7;
pub(super) const WIDTHS: [usize; COUNT] = [4, 1, 1, 10, 4, 10, 56];
pub(super) type Sections = [Vec<u8>; COUNT];

pub(in crate::predict) struct Data {
    image: Arc<Image>,
    off: usize,
    len: usize,
}

impl Default for Data {
    fn default() -> Self {
        Self::built(Vec::new())
    }
}

impl Data {
    pub(in crate::predict) fn built(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        Self { image: Arc::new(Image::Owned(bytes)), off: 0, len }
    }

    pub(in crate::predict) fn resident(&self) -> usize {
        match &*self.image {
            Image::Owned(v) => v.capacity(),
            Image::Cached(_) => 0,
        }
    }

    pub(in crate::predict) fn bytes(&self) -> Cow<'_, [u8]> {
        self.range(0, self.len)
    }

    pub(in crate::predict) fn range(&self, start: usize, end: usize) -> Cow<'_, [u8]> {
        assert!(start <= end && end <= self.len);
        if let Some(bytes) = self.image.bytes() {
            return Cow::Borrowed(&bytes[self.off + start..self.off + end]);
        }
        let mut bytes = vec![0; end - start];
        self.image.read_exact_at(self.off + start, &mut bytes);
        Cow::Owned(bytes)
    }
}

// Zero denotes absence. The other records contain position + 1 in the low bits,
// followed (for model IDs) by the first syllable's prefix ID and a multi-entry bit.
#[derive(Clone, Copy)]
pub(in crate::predict) struct Packing {
    shift: u32,
    word: usize,
    model: usize,
}

impl Default for Packing {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl Packing {
    pub(in crate::predict) fn new(entries: usize, prefixes: usize) -> Self {
        let shift = (usize::BITS - entries.leading_zeros()).max(1);
        let leaf = usize::BITS - prefixes.saturating_sub(1).leading_zeros();
        Self { shift, word: shift.div_ceil(8) as usize, model: (shift + leaf + 1).div_ceil(8) as usize }
    }

    fn record(self, pos: u32, leaf: u16, multi: bool) -> u64 {
        ((u64::from(leaf) * 2 + u64::from(multi)) << self.shift) | (u64::from(pos) + 1)
    }

    pub(in crate::predict) fn pack_words(self, words: &[u32]) -> Data {
        let mut bytes = Vec::with_capacity(words.len() * self.word);
        for pos in words {
            bytes.extend_from_slice(&pos.wrapping_add(1).to_le_bytes()[..self.word]);
        }
        Data::built(bytes)
    }

    pub(in crate::predict) fn pack_model(self, pos: &[u32], leaf: &[u16]) -> Data {
        let mut bytes = Vec::with_capacity(pos.len() * self.model);
        for (&p, &s) in pos.iter().zip(leaf) {
            let record = if p == NO_ENT { 0 } else { self.record(p, s & !LEAF_MULTI, s & LEAF_MULTI != 0) };
            bytes.extend_from_slice(&record.to_le_bytes()[..self.model]);
        }
        Data::built(bytes)
    }
}

fn unpack(record: &[u8]) -> u64 {
    let mut bytes = [0; 8];
    bytes[..record.len()].copy_from_slice(record);
    u64::from_le_bytes(bytes)
}

impl Data {
    fn at_load(&self, width: usize, id: u32, mapping: Option<&[u8]>) -> Option<u64> {
        let Some(b) = mapping else { return self.lookup(width, id, None) };
        if id as usize >= self.len / width {
            return None;
        }
        let off = self.off + id as usize * width;
        Some(unpack(&b[off..off + width])).filter(|&x| x != 0)
    }

    #[inline]
    fn lookup(&self, width: usize, id: u32, local: Option<&mut LocalBlocks>) -> Option<u64> {
        if id as usize >= self.len / width {
            return None;
        }
        let off = self.off + id as usize * width;
        let mut bytes = [0; 8];
        match (&*self.image, local) {
            (Image::Cached(file), Some(blocks)) => blocks.read_exact_at(file, off, &mut bytes[..width]),
            _ => self.image.read_exact_at(off, &mut bytes[..width]),
        }
        Some(u64::from_le_bytes(bytes)).filter(|&x| x != 0)
    }
}

impl LpzCore {
    pub(in crate::predict) fn first_at_load(&self, wix: u32, mapping: Option<&[u8]>) -> Option<u32> {
        self.first_by_wix.at_load(self.packing.word, wix, mapping).map(|v| v as u32 - 1)
    }

    pub(in crate::predict) fn model_at_load(&self, wid: u32, mapping: Option<&[u8]>) -> Option<(u32, u16)> {
        self.by_model.at_load(self.packing.model, wid, mapping).map(|v| self.unpack_model(v))
    }

    #[inline]
    pub(in crate::predict) fn first(&self, wix: u32) -> Option<u32> {
        self.first_by_wix.lookup(self.packing.word, wix, None).map(|v| v as u32 - 1)
    }

    #[inline]
    pub(in crate::predict) fn model(&self, wid: u32) -> Option<(u32, u16)> {
        self.model_in(wid, None)
    }

    #[inline]
    pub(super) fn model_in(&self, wid: u32, local: Option<&mut LocalBlocks>) -> Option<(u32, u16)> {
        let v = self.by_model.lookup(self.packing.model, wid, local)?;
        Some(self.unpack_model(v))
    }

    fn unpack_model(&self, v: u64) -> (u32, u16) {
        let leaf = (v >> self.packing.shift) as u16;
        let pos = (v & ((1 << self.packing.shift) - 1)) as u32 - 1;
        (pos, (leaf >> 1) | ((leaf & 1) << 15))
    }

    pub(super) fn visit_model(&self, mapping: Option<&[u8]>, mut visit: impl FnMut(u32, u32, u16)) {
        let data = &self.by_model;
        let bytes = match mapping {
            Some(b) => Cow::Borrowed(&b[data.off..data.off + data.len]),
            None => data.bytes(),
        };
        for (wid, chunk) in bytes.chunks_exact(self.packing.model).enumerate().skip(2) {
            let v = unpack(chunk);
            if v != 0 {
                let (pos, tag) = self.unpack_model(v);
                visit(wid as u32, pos, tag);
            }
        }
    }
}

pub(super) struct ReadingOrder {
    rx: U32s,
    first: Vec<(u32, usize)>,
}

fn build_rx(idx: &IndexCore) -> Vec<u8> {
    let lv = idx.base.startup_view();
    let mut seq = Vec::new();
    let mut offsets = vec![0];
    for r in idx.rd_to_lex.all().iter() {
        seq.extend(lv.reading_syl_ids(r as usize).iter().map(|s| &idx.syls[s as usize]));
        offsets.push(seq.len());
    }
    let key = |i: usize| &seq[offsets[i]..offsets[i + 1]];
    let mut readings: Vec<usize> = (0..idx.rd_to_lex.len()).collect();
    readings.sort_unstable_by(|&a, &b| key(a).cmp(key(b)));
    let mut ranks = vec![0; readings.len()];
    for pair in readings.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        ranks[b] = ranks[a] + usize::from(key(a) != key(b));
    }
    let mut at = vec![0; readings.len() + 1];
    for e in idx.ents.iter() {
        at[ranks[e.rd as usize] + 1] += 4;
    }
    for i in 1..at.len() {
        at[i] += at[i - 1];
    }
    let mut rx = vec![0; idx.ents.len() * 4];
    for (pos, e) in idx.ents.iter().enumerate() {
        let i = &mut at[ranks[e.rd as usize]];
        rx[*i..*i + 4].copy_from_slice(&(pos as u32).to_le_bytes());
        *i += 4;
    }
    rx
}

impl IndexCore {
    pub(in crate::predict) fn first_runs(&self) -> Option<impl Iterator<Item = (u32, U32View<'_>)>> {
        let order = self.order.as_ref()?;
        Some(order.first.iter().enumerate().map(|(i, &(sid, start))| {
            let end = order.first.get(i + 1).map_or(order.rx.len(), |x| x.1);
            (sid, order.rx.view(start, end - start))
        }))
    }

    pub(super) fn sections(&self) -> Sections {
        let lpz = &self.lpz;
        let mut chain = Vec::with_capacity(lpz.chain.len() * WIDTHS[CHAIN]);
        for (&(a, b), leaf) in lpz.chain.iter().zip(&lpz.chain_leaf) {
            chain.extend(a.to_le_bytes());
            chain.extend(b.to_le_bytes());
            chain.extend(leaf.to_le_bytes());
        }
        let mut heads = Vec::with_capacity(lpz.tabs.len() * WIDTHS[HEAD]);
        for h in &lpz.tabs {
            heads.extend(h.n.to_le_bytes());
            for x in h.all.into_iter().chain(h.nocls).chain(h.cls) {
                heads.extend(x.to_le_bytes());
            }
        }
        [
            build_rx(self),
            lpz.first_by_wix.bytes().into_owned(),
            lpz.by_model.bytes().into_owned(),
            chain,
            lpz.tab_off.iter().flat_map(|x| x.to_le_bytes()).collect(),
            lpz.classes.bytes().into_owned(),
            heads,
        ]
    }

    pub(super) fn run(&self, units: &[Unit]) -> Option<Vec<u32>> {
        let order = self.order.as_ref()?;
        let first = &units[0];
        let start = order.first.binary_search_by(|&(sid, _)| {
            let s = self.syls[sid as usize].as_ref().unwrap();
            (&s.chars, s.tone).cmp(&(&first.chars, first.tone))
        });
        let Ok(start) = start else { return Some(Vec::new()) };
        let mut lo = order.first[start].1;
        let mut hi = order.first.get(start + 1).map_or(order.rx.len(), |x| x.1);
        for (k, unit) in units.iter().enumerate().skip(1) {
            let cmp = |i| {
                let e = self.ents.get(order.rx.get(i) as usize);
                let r = self.rd_to_lex.get(e.rd as usize);
                let Some(id) = self.base.reading_syl_ids(r as usize).iter().nth(k) else {
                    return Ordering::Less;
                };
                let s = self.syls[id as usize].as_ref().unwrap();
                if unit.done {
                    (&s.chars, s.tone).cmp(&(&unit.chars, unit.tone))
                } else if s.chars.starts_with(&unit.chars) {
                    Ordering::Equal
                } else {
                    s.chars.cmp(&unit.chars)
                }
            };
            lo = crate::gallop(lo, hi, |i| cmp(i).is_lt());
            hi = crate::gallop(lo, hi, |i| !cmp(i).is_gt());
            if lo == hi {
                break;
            }
        }
        let mut positions: Vec<u32> = order.rx.view(lo, hi - lo).iter().collect();
        positions.sort_unstable();
        Some(positions)
    }
}

pub(super) struct Checked {
    lpz: LpzCore,
    first: Vec<(u32, usize)>,
    at: [(usize, usize); COUNT],
}

impl Checked {
    pub(super) fn attach(self, image: &Arc<Image>) -> (LpzCore, ReadingOrder) {
        let data = |i: usize| Data { image: image.clone(), off: self.at[i].0, len: self.at[i].1 };
        let rx = U32s::Mapped { image: image.clone(), off: self.at[RX].0, n: self.at[RX].1 / 4 };
        let lpz = LpzCore { by_model: data(MODEL), first_by_wix: data(WORD), classes: data(CLASS), ..self.lpz };
        (lpz, ReadingOrder { rx, first: self.first })
    }
}

pub(super) struct Source<'a> {
    pub(super) ents: EntsView<'a>,
    pub(super) readings: U32View<'a>,
    pub(super) syls: &'a [Option<Syl>],
    pub(super) base: &'a LexStartupView<'a>,
    pub(super) first_syl: &'a [u32],
}

impl Source<'_> {
    fn key(&self, entry: Ent) -> crate::KeyIds<'_> {
        self.base.reading_syl_ids(self.readings.at(entry.rd as usize) as usize)
    }

    fn check_rx(&self, rx: &[u8]) -> R<Vec<(u32, usize)>> {
        if rx.len() / 4 != self.ents.len() {
            return Err(E::ReadingOrder);
        }
        let mut previous: Option<(usize, crate::KeyIds<'_>)> = None;
        let mut first = Vec::new();
        let syl = |s: u32| &self.syls[s as usize];
        for (i, &bytes) in rx.as_chunks::<4>().0.iter().enumerate() {
            let p = u32::from_le_bytes(bytes) as usize;
            if p >= self.ents.len() {
                return Err(E::ReadingOrder);
            }
            let key = self.key(self.ents.get(p));
            if let Some((prev, ref last)) = previous
                && last.iter().map(syl).cmp(key.iter().map(syl)).then(prev.cmp(&p)) != Ordering::Less
            {
                return Err(E::ReadingOrder);
            }
            let sid = key.first().ok_or(E::ReadingOrder)?;
            if first.last().is_none_or(|&(s, _)| syl(s) != syl(sid)) {
                first.push((sid, i));
            }
            previous = Some((p, key));
        }
        Ok(first)
    }

    fn check_words(&self, lpz: &mut LpzCore, words: &[u8], model: &[u8], chain: &[u8]) -> R<()> {
        let n = self.ents.len();
        let pack = Packing::new(n, lpz.ids.len());
        lpz.packing = pack;
        let by_syl: Vec<_> = self.syls.iter().map(|s| s.as_ref().and_then(|s| lpz.ids.get(&s.chars))).collect();
        let leaf = |pos: usize| *by_syl[self.first_syl[pos] as usize].expect("checked prefix") as u16;
        let mut linked = vec![false; n];
        let mut next = vec![false; n];
        if chain.len() / WIDTHS[CHAIN] > n {
            return Err(E::WordChain);
        }
        let mut links = Vec::with_capacity(chain.len() / WIDTHS[CHAIN]);
        let mut leaves = Vec::with_capacity(links.capacity());
        for b in chain.chunks_exact(WIDTHS[CHAIN]) {
            let (p, q) = (le32(b, 0), le32(b, 4));
            let id = u16::from_le_bytes([b[8], b[9]]);
            if p >= q || q as usize >= n || links.last().is_some_and(|&(a, _)| a >= p) || linked[q as usize] {
                return Err(E::WordChain);
            }
            let e = self.ents.get(q as usize);
            if self.ents.get(p as usize).wix != e.wix || leaf(q as usize) != id {
                return Err(E::WordChain);
            }
            linked[q as usize] = true;
            next[p as usize] = true;
            links.push((p, q));
            leaves.push(id);
        }
        let (mut nw, mut nm) = (0, 0);
        for e in self.ents.iter() {
            nw = nw.max(e.wix as usize + 1);
            if e.wid != u32::MAX {
                nm = nm.max(e.wid as usize + 1);
            }
        }
        if nw.checked_mul(pack.word) != Some(words.len()) || nm.checked_mul(pack.model) != Some(model.len()) {
            return Err(E::Lookup);
        }
        let mut model_count = 0;
        for (id, b) in words.chunks_exact(pack.word).enumerate() {
            let encoded = unpack(b) as usize;
            if encoded == 0 {
                continue;
            }
            let pos = encoded - 1;
            if pos >= n || linked[pos] {
                return Err(E::Lookup);
            }
            let e = self.ents.get(pos);
            if e.wix as usize != id {
                return Err(E::Lookup);
            }
            linked[pos] = true;
            if e.wid != u32::MAX {
                model_count += 1;
                let at = e.wid as usize * pack.model;
                let multi = next[pos];
                if unpack(&model[at..at + pack.model]) != pack.record(pos as u32, leaf(pos), multi) {
                    return Err(E::Lookup);
                }
            }
        }
        if linked.contains(&false) || model.chunks_exact(pack.model).filter(|b| unpack(b) != 0).count() != model_count {
            return Err(E::Lookup);
        }
        lpz.chain = links.into_boxed_slice();
        lpz.chain_leaf = leaves.into_boxed_slice();
        Ok(())
    }

    pub(super) fn check(
        &self,
        bytes: &[u8],
        at: [(usize, usize); COUNT],
        prefixes: PrefixesView<'_>,
        slots: usize,
    ) -> R<Checked> {
        let section = |i: usize| &bytes[at[i].0..at[i].0 + at[i].1];
        let first = self.check_rx(section(RX))?;
        let mut lpz = LpzCore::prefixes(prefixes.keys());
        self.check_words(&mut lpz, section(WORD), section(MODEL), section(CHAIN))?;
        let (heads, off, classes) = (section(HEAD), section(OFF), section(CLASS));
        let np = prefixes.len();
        if heads.len() != np * WIDTHS[HEAD] || off.len() != (np + 1) * 4 || le32(off, 0) != 0 {
            return Err(E::Sums);
        }
        let mut tabs = Vec::with_capacity(np);
        let offsets: Box<[u32]> = off.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
        for (i, b) in heads.chunks_exact(WIDTHS[HEAD]).enumerate() {
            let n = le64(b, 0);
            let values = [8, 16, 24, 32, 40, 48].map(|j| f64::from_bits(le64(b, j)));
            if n == 0 || n > prefixes.bucket(i).len() as u64 || values.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(E::Sums);
            }
            let [a, b, c, d, e, f] = values;
            tabs.push(PrefixTabHead { n: n as i64, all: [a, b], nocls: [c, d], cls: [e, f] });
            let (lo, hi) = (offsets[i] as usize, offsets[i + 1] as usize);
            if lo > hi || hi > classes.len() / WIDTHS[CLASS] {
                return Err(E::Sums);
            }
            let mut prev = None;
            for b in classes[lo * 10..hi * 10].chunks_exact(WIDTHS[CLASS]) {
                let cw = u16::from_le_bytes([b[0], b[1]]) as usize;
                let value = f64::from_bits(le64(b, 2));
                if cw >= slots || prev.is_some_and(|p| cw <= p) || !value.is_finite() || value <= 0.0 {
                    return Err(E::Sums);
                }
                prev = Some(cw);
            }
        }
        if offsets[np] as usize != classes.len() / WIDTHS[CLASS] {
            return Err(E::Sums);
        }
        lpz.tabs = tabs.into_boxed_slice();
        lpz.tab_off = offsets;
        lpz.fast = true;
        Ok(Checked { lpz, first, at })
    }
}
