use crate::lm::Lm;
use crate::predict::index::order::{Data, Packing};
use crate::predict::index::{Ent, EntsView, Hit, Index, IndexCore, PrefixesView, U32View};
use crate::predict::{PagedF64, PagedU32, Syl, Unit, syl_in, unit_ok};
use std::collections::HashMap;

pub(in crate::predict) const NO_ENT: u32 = u32::MAX;
pub(in crate::predict) const LEAF_NONE: u16 = 0xFFFF;
pub(in crate::predict) const LEAF_MULTI: u16 = 0x8000;

/// Fixed-size scalar sums over the words of one prefix, for the two profiles `[chat or none, formal]`
/// (the Kneser-Ney beta `Lm::unigram_back` blends with differs).
#[derive(Default, Clone, Copy)]
pub(in crate::predict) struct PrefixTabHead {
    /// Compatible words (signed delta in `LayerLpz`).
    pub(in crate::predict) n: i64,
    /// Σ pb of all the words, added in bucket order.
    pub(in crate::predict) all: [f64; 2],
    /// The same over the words with no class / with a class, each in bucket order.
    pub(in crate::predict) nocls: [f64; 2],
    pub(in crate::predict) cls: [f64; 2],
}

impl PrefixTabHead {
    /// One word joins (`plus`) or leaves the prefix: its `pb` for both profiles and its class term. `e` is the per-class `emit` sum the caller keeps.
    #[inline]
    pub(in crate::predict) fn put(
        &mut self,
        plus: bool,
        pb: [f64; 2],
        class: Option<(usize, f64)>,
        e: &mut impl FnMut(usize, f64),
    ) {
        let s = if plus { 1.0 } else { -1.0 };
        self.n += s as i64;
        for (i, &pbi) in pb.iter().enumerate() {
            self.all[i] += s * pbi;
            match class {
                Some(_) => self.cls[i] += s * pbi,
                None => self.nocls[i] += s * pbi,
            }
        }
        if let Some((cw, em)) = class {
            e(cw, s * em);
        }
    }
}

/// What the core part of the index keeps for `lp_z`: the prefix tables and the lookups of a word's entries by model id and by `wix`.
#[derive(Default)]
pub(crate) struct LpzCore {
    /// Prefix (the characters, as `by_prefix` keys them) -> its number.
    pub(in crate::predict) ids: HashMap<Vec<char>, u32>,
    /// The number of the prefix one character shorter (`NO_ENT` for one character), and the length.
    pub(in crate::predict) parent: Box<[u32]>,
    pub(in crate::predict) depth: Box<[u16]>,
    pub(in crate::predict) tabs: Box<[PrefixTabHead]>,
    pub(in crate::predict) tab_off: Box<[u32]>,
    pub(in crate::predict) classes: Data,
    pub(in crate::predict) packing: Packing,
    pub(in crate::predict) by_model: Data,
    pub(in crate::predict) first_by_wix: Data,
    pub(in crate::predict) chain: Box<[(u32, u32)]>,
    pub(in crate::predict) chain_leaf: Box<[u16]>,
    /// False when the prefixes do not fit the lookups' numbers; `Scorer::lp_z` then sums the whole bucket.
    pub(in crate::predict) fast: bool,
}

impl LpzCore {
    pub(in crate::predict) fn class_slice(&self, pid: usize) -> (Vec<u16>, Vec<f64>) {
        let (Some(&s), Some(&e)) = (self.tab_off.get(pid), self.tab_off.get(pid + 1)) else {
            return Default::default();
        };
        let bytes = self.classes.range(s as usize * 10, e as usize * 10);
        bytes.chunks_exact(10).map(|b| (u16::from_le_bytes([b[0], b[1]]), f64::from_bits(crate::le64(b, 2)))).unzip()
    }

    fn is_prefix(&self, p: u32, leaf: u32) -> bool {
        let (dp, mut dl) = (self.depth[p as usize], self.depth[leaf as usize]);
        if dl < dp {
            return false;
        }
        let mut x = leaf;
        while dl > dp {
            x = self.parent[x as usize];
            dl -= 1;
        }
        x == p
    }

    pub(in crate::predict) fn next(&self, pos: u32) -> Option<u32> {
        self.chain.binary_search_by_key(&pos, |c| c.0).ok().map(|i| self.chain[i].1)
    }

    /// `next`, with the first-syllable leaf of the entry it leads to.
    pub(in crate::predict) fn next_leaf(&self, pos: u32) -> Option<(u32, u32)> {
        self.chain.binary_search_by_key(&pos, |c| c.0).ok().map(|i| (self.chain[i].1, self.chain_leaf[i] as u32))
    }

    pub(in crate::predict) fn prefixes(keys: Vec<Vec<char>>) -> Self {
        let ids: HashMap<Vec<char>, u32> = keys.iter().enumerate().map(|(i, k)| (k.clone(), i as u32)).collect();
        let parent = keys.iter().map(|k| if k.len() > 1 { ids[&k[..k.len() - 1]] } else { NO_ENT }).collect();
        let depth = keys.iter().map(|k| k.len() as u16).collect();
        Self { ids, parent, depth, ..Default::default() }
    }

    pub(crate) fn build_from_with_view(
        base: &crate::LexStartupView<'_>,
        ents: EntsView<'_>,
        syls: &[Option<Syl>],
        rd_to_lex: U32View<'_>,
        by_prefix: PrefixesView<'_>,
        lm: &Lm,
        sv: &crate::lm::LmStartupView<'_>,
    ) -> LpzCore {
        // Sorted, as the table keeps them.
        let keys = by_prefix.keys();
        if keys.len() >= 0x7FFF || ents.len() >= NO_ENT as usize || keys.iter().any(|k| k.len() > 255) {
            return LpzCore::default();
        }
        let np = keys.len();
        let slots = lm.class_slots();
        let Some(total_dense) = np.checked_mul(slots) else {
            return LpzCore::default();
        };
        let mut me = Self::prefixes(keys);
        // The number of an entry's full first syllable (without tone): every prefix of it is a key of `by_prefix`.
        // `keys.len() < 0x7FFF` above guarantees every valid leaf id fits in `u16` (halving `leaf_of` to ~1.08 MiB < 2 MiB).
        const NO_LEAF: u16 = u16::MAX;
        let syl_leaf: Vec<u16> =
            syls.iter().map(|y| y.as_ref().and_then(|y| me.ids.get(&y.chars)).map_or(NO_LEAF, |&i| i as u16)).collect();
        let leaf_of: Vec<u16> = ents
            .iter()
            .map(|e| {
                base.reading_syl_ids(rd_to_lex.at(e.rd as usize) as usize)
                    .first()
                    .map_or(NO_LEAF, |s| syl_leaf[s as usize])
            })
            .collect();
        if leaf_of.contains(&NO_LEAF) {
            return LpzCore::default();
        }
        // By word (`last` is transient and paged at 1 MiB/page so dropping it leaves no `Malloc Large (empty)`).
        let nw = ents.iter().map(|e| e.wix as usize + 1).max().unwrap_or(0);
        let (mut first_by_wix, mut last) = (vec![NO_ENT; nw], PagedU32::new(nw, NO_ENT));
        let mut chain: Vec<(u32, u32)> = Vec::new();
        for (pos, e) in ents.iter().enumerate() {
            let w = e.wix as usize;
            if first_by_wix[w] == NO_ENT {
                first_by_wix[w] = pos as u32;
            } else {
                chain.push((last.get(w), pos as u32));
            }
            last.set(w, pos as u32);
        }
        drop(last);
        chain.sort_unstable_by_key(|c| c.0);
        let chain_leaf: Box<[u16]> = chain.iter().map(|c| leaf_of[c.1 as usize]).collect();
        let nid = ents.iter().filter(|e| e.wid != u32::MAX).map(|e| e.wid as usize + 1).max().unwrap_or(0);
        let (mut leaf_by_wid, mut pos_by_wid) = (vec![LEAF_NONE; nid], vec![NO_ENT; nid]);
        for (pos, e) in ents.iter().enumerate().filter(|(_, e)| e.wid != u32::MAX) {
            let w = e.wid as usize;
            if leaf_by_wid[w] == LEAF_NONE {
                (leaf_by_wid[w], pos_by_wid[w]) = (leaf_of[pos], pos as u32);
            } else {
                leaf_by_wid[w] |= LEAF_MULTI;
            }
        }
        me.packing = Packing::new(ents.len(), np);
        me.first_by_wix = me.packing.pack_words(&first_by_wix);
        me.by_model = me.packing.pack_model(&pos_by_wid, &leaf_by_wid);
        me.chain = chain.into_boxed_slice();
        me.chain_leaf = chain_leaf;
        me.fast = true;
        // The tables: every entry, in index order, is the first of its word in the bucket of each of its prefixes that no earlier entry of the word
        // has, so each prefix's sums come out in bucket order.
        // H1 (`SEC-3A-06`): single `PagedF64` (1 MiB/page) replaces 430 separate `Vec<f64>` allocations; skipped when `slots == 0`.
        let mut tabs: Vec<PrefixTabHead> = vec![PrefixTabHead::default(); np];
        let mut dense = PagedF64::new(total_dense);
        let (mut anc, mut earlier) = (Vec::new(), Vec::new());
        for (pos, e) in ents.iter().enumerate() {
            let leaf = u32::from(leaf_of[pos]);
            earlier.clear();
            let mut q = first_by_wix[e.wix as usize];
            while q != pos as u32 {
                earlier.push(u32::from(leaf_of[q as usize]));
                q = me.next(q).expect("an entry after the first of its word is on the chain");
            }
            anc.clear();
            let mut x = leaf;
            while x != NO_ENT {
                anc.push(x);
                x = me.parent[x as usize];
            }
            let wid = (e.wid != u32::MAX).then_some(e.wid);
            let mut word: Option<([f64; 2], Option<(usize, f64)>)> = None;
            for &pid in anc.iter().rev() {
                if earlier.iter().any(|&l| me.is_prefix(pid, l)) {
                    continue;
                }
                let (pb, class) = *word.get_or_insert_with(|| (sv.unigram_back_both(wid, e.lp), sv.class_emit(wid)));
                let base_idx = (pid as usize) * slots;
                tabs[pid as usize].put(true, pb, class, &mut |cw, v| {
                    if cw < slots {
                        dense.add_assign(base_idx + cw, v);
                    }
                });
            }
        }
        let mut tab_off: Vec<u32> = Vec::with_capacity(np + 1);
        let mut classes = Vec::new();
        tab_off.push(0);
        for pid in 0..np {
            let base_idx = pid * slots;
            for cw in 0..slots {
                let v = dense.get(base_idx + cw);
                if v != 0.0 {
                    classes.extend((cw as u16).to_le_bytes());
                    classes.extend(v.to_le_bytes());
                }
            }
            let Ok(off) = u32::try_from(classes.len() / 10) else {
                return LpzCore::default();
            };
            tab_off.push(off);
        }
        drop(dense);
        me.tabs = tabs.into_boxed_slice();
        me.tab_off = tab_off.into_boxed_slice();
        classes.shrink_to_fit();
        me.classes = Data::built(classes);
        me
    }
}

#[derive(Default)]
struct LayerPositions {
    /// A sorted (id, position) pair uses one slot. High id bits select a bucket; its slots hold the low id bits above the position.
    offsets: Box<[u32]>,
    slots: Box<[u32]>,
    shift: u32,
}

impl LayerPositions {
    fn new(sorted: Vec<(u32, u32)>, entries: usize) -> Self {
        let Some(&(last, _)) = sorted.last() else { return Self::default() };
        let shift = usize::BITS - (entries - 1).leading_zeros();
        let buckets = ((u64::from(last) << shift) >> 32) as usize + 1;
        let mut offsets = Vec::with_capacity(buckets + 1);
        let mut slots = Vec::with_capacity(sorted.len());
        for (id, pos) in sorted {
            let key = u64::from(id) << shift;
            offsets.resize((key >> 32) as usize + 1, slots.len() as u32);
            slots.push(key as u32 | pos);
        }
        offsets.push(slots.len() as u32);
        Self { offsets: offsets.into_boxed_slice(), slots: slots.into_boxed_slice(), shift }
    }

    fn of(&self, id: u32) -> impl Iterator<Item = u32> + '_ {
        let key = u64::from(id) << self.shift;
        let bucket = (key >> 32) as usize;
        let slots = match self.offsets.get(bucket..bucket + 2) {
            Some(&[lo, hi]) => &self.slots[lo as usize..hi as usize],
            _ => &[],
        };
        let first = key as u32;
        let mask = ((1u64 << self.shift) - 1) as u32;
        let lo = slots.partition_point(|&x| x < first);
        slots[lo..].iter().take_while(move |&&x| x & !mask == first).map(move |&x| x & mask)
    }

    fn bytes(&self) -> usize {
        (self.offsets.len() + self.slots.len()) * 4
    }
}

/// The layer's part of the tables: how it changes the core's sums (the words it brings and the words whose core entries it replaces, for every
/// prefix of their entries) and the lookups of its own entries by `wix` and by model id.
#[derive(Default)]
pub(in crate::predict) struct LayerLpz {
    /// `(wix, position)` of every entry of the layer, sorted.
    by_wix: LayerPositions,
    /// `(model id, position)` of the layer's entries that have one, sorted; `wid_bits` has a bit per model id up to the largest.
    by_wid: LayerPositions,
    wid_bits: Vec<u64>,
    /// The prefixes of the layer's syllables the core has no bucket of, numbered after the core's.
    extra: HashMap<Vec<char>, u32>,
    /// Indexed by prefix number (the core's, then `extra`'s), with flat class slices (`delta_off`, `ecw`, `ev`; H4).
    delta: Box<[PrefixTabHead]>,
    delta_off: Box<[u32]>,
    ecw: Box<[u16]>,
    ev: Box<[f64]>,
}

impl LayerLpz {
    #[inline]
    pub(in crate::predict) fn class_slice(&self, pid: usize) -> (&[u16], &[f64]) {
        let (Some(&s), Some(&e)) = (self.delta_off.get(pid), self.delta_off.get(pid + 1)) else {
            return (&[], &[]);
        };
        let (s, e) = (s as usize, e as usize);
        if s > e || e > self.ecw.len() || e > self.ev.len() {
            return (&[], &[]);
        }
        (&self.ecw[s..e], &self.ev[s..e])
    }

    pub(in crate::predict) fn has_wid(&self, wid: u32) -> bool {
        self.wid_bits.get(wid as usize / 64).is_some_and(|b| b >> (wid % 64) & 1 == 1)
    }

    /// The layer's entries (positions) of the word.
    pub(in crate::predict) fn of_wix(&self, wix: u32) -> impl Iterator<Item = u32> + '_ {
        self.by_wix.of(wix)
    }

    pub(in crate::predict) fn of_wid(&self, wid: u32) -> impl Iterator<Item = u32> + '_ {
        self.by_wid.of(wid)
    }

    pub(in crate::predict) fn build(
        core: &IndexCore,
        lex: &crate::LexStartupView<'_>,
        ents: &[Ent],
        syls: &[Option<Syl>],
        rd_to_lex: &[u32],
        dead_ents: &[u64],
        lm: &Lm,
    ) -> LayerLpz {
        let c = &core.lpz;
        if !c.fast {
            return LayerLpz::default();
        }
        let n0 = c.tabs.len() as u32;
        let syl = |s: u32| syl_in(&core.syls, syls, s);
        let chars_of = |e: &Ent| -> &[char] {
            &lex.key_of(rd_to_lex[e.rd as usize] as usize)
                .first()
                .and_then(syl)
                .expect("a listed reading has only zhuyin syllables")
                .chars[..]
        };
        let mut by_wix: Vec<(u32, u32)> = ents.iter().enumerate().map(|(i, e)| (e.wix, i as u32)).collect();
        by_wix.sort_unstable();
        let by_wix = LayerPositions::new(by_wix, ents.len());
        let mut by_wid: Vec<(u32, u32)> =
            ents.iter().enumerate().filter(|(_, e)| e.wid != u32::MAX).map(|(i, e)| (e.wid, i as u32)).collect();
        by_wid.sort_unstable();
        let mut wid_bits = vec![0u64; by_wid.last().map_or(0, |x| x.0 as usize / 64 + 1)];
        for &(w, _) in &by_wid {
            wid_bits[w as usize / 64] |= 1 << (w % 64);
        }
        let by_wid = LayerPositions::new(by_wid, ents.len());
        // The words whose contribution changes: the layer's words and the words of the core entries the layer replaces.
        let rd_view = core.rd_to_lex.startup_view();
        let entries = core.ents.startup(rd_view.mapping());
        let mut affected: Vec<u32> = ents.iter().map(|e| e.wix).collect();
        for (k, &word) in dead_ents.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                affected.push(entries.get(k * 64 + bits.trailing_zeros() as usize).wix);
                bits &= bits - 1;
            }
        }
        affected.sort_unstable();
        affected.dedup();
        let mut extra: HashMap<Vec<char>, u32> = HashMap::new();
        let mut pid_of = |chars: &[char]| -> u32 {
            match c.ids.get(chars) {
                Some(&p) => p,
                None => {
                    let k = extra.len() as u32;
                    *extra.entry(chars.to_vec()).or_insert(n0 + k)
                }
            }
        };
        let sv = lm.startup_view();
        let core_rd_get = |i: usize| rd_view.get(i) as usize;
        let slots = lm.class_slots();
        let mut acc: HashMap<u32, (PrefixTabHead, Vec<f64>)> = HashMap::new();
        let (mut old, mut new): (Vec<(u32, f64)>, Vec<(u32, f64)>) = (Vec::new(), Vec::new());
        let best = |v: &mut Vec<(u32, f64)>, pid: u32, lp: f64| match v.iter_mut().find(|x| x.0 == pid) {
            Some(x) => x.1 = x.1.max(lp),
            None => v.push((pid, lp)),
        };
        for &w in &affected {
            old.clear();
            new.clear();
            let mut wid = None;
            if let Some(f) = c.first_at_load(w, rd_view.mapping()) {
                let mut pos = f;
                loop {
                    let e = &entries.get(pos as usize);
                    wid = wid.or((e.wid != u32::MAX).then_some(e.wid));
                    let dead = dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1;
                    let chars = &lex
                        .reading_syl_ids(core_rd_get(e.rd as usize))
                        .first()
                        .and_then(|s| core.syls[s as usize].as_ref())
                        .expect("a listed reading has only zhuyin syllables")
                        .chars;
                    for j in 1..=chars.len() {
                        let pid =
                            *c.ids.get(&chars[..j]).expect("every prefix of a core entry's first syllable is a bucket");
                        best(&mut old, pid, e.lp);
                        if !dead {
                            best(&mut new, pid, e.lp);
                        }
                    }
                    match c.next(pos) {
                        Some(n) => pos = n,
                        None => break,
                    }
                }
            }
            for i in by_wix.of(w) {
                let e = &ents[i as usize];
                wid = wid.or((e.wid != u32::MAX).then_some(e.wid));
                let chars = chars_of(e);
                for j in 1..=chars.len() {
                    let pid = pid_of(&chars[..j]);
                    best(&mut new, pid, e.lp);
                }
            }
            let mut pids: Vec<u32> = old.iter().chain(&new).map(|x| x.0).collect();
            pids.sort_unstable();
            pids.dedup();
            for pid in pids {
                let (o, n) =
                    (old.iter().find(|x| x.0 == pid).map(|x| x.1), new.iter().find(|x| x.0 == pid).map(|x| x.1));
                if o.map(f64::to_bits) == n.map(f64::to_bits) {
                    continue;
                }
                let (tab, dense) = acc.entry(pid).or_insert_with(|| (PrefixTabHead::default(), vec![0.0; slots]));
                let class = sv.class_emit(wid);
                for (lp, plus) in [o.map(|l| (l, false)), n.map(|l| (l, true))].into_iter().flatten() {
                    tab.put(plus, sv.unigram_back_both(wid, lp), class, &mut |cw, v| {
                        if cw < dense.len() {
                            dense[cw] += v;
                        }
                    });
                }
            }
        }
        let total = n0 as usize + extra.len();
        extra.shrink_to_fit();
        let mut delta: Vec<PrefixTabHead> = vec![PrefixTabHead::default(); total];
        let mut delta_off: Vec<u32> = Vec::with_capacity(total + 1);
        let mut ecw: Vec<u16> = Vec::new();
        let mut ev: Vec<f64> = Vec::new();
        delta_off.push(0);
        for (pid, slot) in delta.iter_mut().enumerate().take(total) {
            if let Some((tab, dense)) = acc.remove(&(pid as u32)) {
                *slot = tab;
                for (cw, v) in dense.into_iter().enumerate() {
                    if v != 0.0 {
                        ecw.push(cw as u16);
                        ev.push(v);
                    }
                }
            }
            delta_off.push(u32::try_from(ecw.len()).expect("LayerLpz class array overflow"));
        }
        LayerLpz {
            by_wix,
            by_wid,
            wid_bits,
            extra,
            delta: delta.into_boxed_slice(),
            delta_off: delta_off.into_boxed_slice(),
            ecw: ecw.into_boxed_slice(),
            ev: ev.into_boxed_slice(),
        }
    }
}

/// What `Index::prefix_sums` hands out: one prefix's sums for one profile, the layer's part already added.
pub(crate) struct PSums<'a> {
    pub all: f64,
    pub nocls: f64,
    pub cls: f64,
    core_e: (Vec<u16>, Vec<f64>),
    layer_e: (&'a [u16], &'a [f64]),
}

impl<'a> PSums<'a> {
    pub(in crate::predict) fn from_unit(head: &PrefixTabHead, prof: usize, classes: (&'a [u16], &'a [f64])) -> Self {
        Self {
            all: head.all[prof],
            nocls: head.nocls[prof],
            cls: head.cls[prof],
            core_e: Default::default(),
            layer_e: classes,
        }
    }

    /// `f(class, Σ emit)` for every class with a non-zero sum, ascending by class.
    pub fn classes(&self, mut f: impl FnMut(usize, f64)) {
        let (mut i, mut j) = (0, 0);
        loop {
            let (a, b) = (self.core_e.0.get(i), self.layer_e.0.get(j));
            let (cw, v) = match (a, b) {
                (None, None) => return,
                (Some(&c), Some(&d)) if c == d => {
                    (i, j) = (i + 1, j + 1);
                    (c, self.core_e.1[i - 1] + self.layer_e.1[j - 1])
                }
                (Some(&c), Some(&d)) if d < c => {
                    j += 1;
                    (d, self.layer_e.1[j - 1])
                }
                (Some(&c), _) => {
                    i += 1;
                    (c, self.core_e.1[i - 1])
                }
                (None, Some(&d)) => {
                    j += 1;
                    (d, self.layer_e.1[j - 1])
                }
            };
            if v != 0.0 {
                f(cw as usize, v);
            }
        }
    }
}

impl Index {
    pub(in crate::predict) fn sentence_start_sums(&self, lm: &Lm, start_row: &mut Vec<(u32, u32)>) -> Box<[[f64; 2]]> {
        let mut sums = vec![[0.0; 2]; self.n_pids()];
        let ctx = lm.plain_ctx(lm.context_of("<s>"));
        let sv = lm.startup_view();
        let (m1, mu) = ctx.mix();
        let pc = ctx.cv.map(|_| (0..lm.class_slots()).map(|c| ctx.pc(c).unwrap()).collect::<Vec<_>>());
        let c = &self.core.lpz;
        let view = self.core.rd_to_lex.startup_view();
        let entries = self.core.ents.startup(view.mapping());
        let lex = self.lex.startup_view();
        let mut best = Vec::<(u32, f64)>::new();
        let keep_row = self.core.first_runs().is_some();
        for (wid, k) in ctx.seen() {
            if keep_row {
                start_row.push((wid, k));
            }
            best.clear();
            let mut add = |pid: u32, lp: f64| {
                if let Some(item) = best.iter_mut().find(|x| x.0 == pid) {
                    item.1 = item.1.max(lp);
                } else {
                    best.push((pid, lp));
                }
            };
            if let Some((mut pos, tag)) = c.model_at_load(wid, view.mapping()) {
                let mut leaf = u32::from(tag & !LEAF_MULTI);
                loop {
                    let i = pos as usize;
                    if !self.layer.as_ref().is_some_and(|l| l.dead_ents[i / 64] >> (i % 64) & 1 != 0) {
                        let lp = entries.get(i).lp;
                        while leaf != NO_ENT {
                            add(leaf, lp);
                            leaf = c.parent[leaf as usize];
                        }
                    }
                    if tag & LEAF_MULTI == 0 {
                        break;
                    }
                    let Some(next) = c.next_leaf(pos) else { break };
                    (pos, leaf) = next;
                }
            }
            if let Some(l) = self.layer.as_ref().filter(|l| l.lpz.has_wid(wid)) {
                for i in l.lpz.of_wid(wid) {
                    let e = l.ents[i as usize];
                    let r = l.rd_to_lex[e.rd as usize];
                    let syl = lex.key_of(r as usize).first().and_then(|s| self.syl(s)).expect("listed syllable");
                    for n in 1..=syl.chars.len() {
                        add(self.pid(&syl.chars[..n]).expect("indexed prefix"), e.lp);
                    }
                }
            }
            let class = pc.as_ref().and_then(|row| sv.class_emit(Some(wid)).map(|(cw, emit)| (row[cw], emit)));
            for &(pid, lp) in &best {
                for (sum, pb) in sums[pid as usize].iter_mut().zip(sv.unigram_back_both(Some(wid), lp)) {
                    let base = class.map_or(pb, |(p, emit)| m1 * pb + mu * p * emit);
                    *sum += ctx.kept(k) + ctx.back * (pb - base);
                }
            }
        }
        sums.into_boxed_slice()
    }

    /// Whether the `lp_z` tables could be built (see `LpzCore::fast`).
    pub(crate) fn lpz_fast(&self) -> bool {
        self.core.lpz.fast
    }

    /// Every prefix that has a bucket (tests).
    #[cfg(test)]
    pub(crate) fn prefixes(&self) -> Vec<Vec<char>> {
        let mut v: Vec<Vec<char>> = self
            .core
            .by_prefix
            .keys()
            .into_iter()
            .chain(self.layer.iter().flat_map(|l| l.by_prefix_keys.keys().cloned()))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// How many prefixes have a number (the core's and the layer's own).
    pub(crate) fn n_pids(&self) -> usize {
        self.core.lpz.tabs.len() + self.layer.as_ref().map_or(0, |l| l.lpz.extra.len())
    }

    pub(crate) fn pid(&self, p: &[char]) -> Option<u32> {
        self.core.lpz.ids.get(p).copied().or_else(|| self.layer.as_ref().and_then(|l| l.lpz.extra.get(p).copied()))
    }

    /// The sums over the words compatible with the unit `p` for profile slot `prof` (0 chat or none, 1 formal); `None` when there is no such word.
    pub(crate) fn prefix_sums(&self, p: &[char], prof: usize) -> Option<PSums<'_>> {
        let pid = self.pid(p)? as usize;
        let t0 = self.core.lpz.tabs.get(pid);
        let d = self.layer.as_ref().and_then(|l| l.lpz.delta.get(pid));
        if t0.map_or(0, |t| t.n) + d.map_or(0, |t| t.n) <= 0 {
            return None;
        }
        let sum = |f: fn(&PrefixTabHead) -> f64| match (t0, d) {
            (Some(a), Some(b)) => f(a) + f(b),
            (Some(a), None) => f(a),
            (None, Some(b)) => f(b),
            (None, None) => 0.0,
        };
        Some(PSums {
            all: if prof == 0 { sum(|t| t.all[0]) } else { sum(|t| t.all[1]) },
            nocls: if prof == 0 { sum(|t| t.nocls[0]) } else { sum(|t| t.nocls[1]) },
            cls: if prof == 0 { sum(|t| t.cls[0]) } else { sum(|t| t.cls[1]) },
            core_e: self.core.lpz.class_slice(pid),
            layer_e: self.layer.as_ref().map_or((&[][..], &[][..]), |l| l.lpz.class_slice(pid)),
        })
    }

    pub(in crate::predict) fn seen_lp(&self, wid: u32, p: &[char], pid: u32, closed: Option<&Unit>) -> Option<f64> {
        let c = &self.core.lpz;
        let matches = |h: Hit| {
            self.hsyl_ids(h)
                .first()
                .and_then(|s| self.syl(s))
                .is_some_and(|s| closed.map_or_else(|| s.chars.starts_with(p), |u| unit_ok(u, s)))
        };
        let mut best = None;
        if pid < c.tabs.len() as u32
            && let Some((mut pos, tag)) = c.model(wid)
        {
            let mut leaf = u32::from(tag & !LEAF_MULTI);
            loop {
                let i = pos as usize;
                let compatible = if closed.is_some() { leaf == pid } else { c.is_prefix(pid, leaf) };
                if compatible && !self.layer.as_ref().is_some_and(|l| l.dead_ents[i / 64] >> (i % 64) & 1 != 0) {
                    let e = self.core.ents.get(i);
                    if closed.is_none() || matches(Hit(e, false)) {
                        best = Some(e.lp);
                        break;
                    }
                }
                if tag & LEAF_MULTI == 0 {
                    break;
                }
                let Some(next) = c.next_leaf(pos) else { break };
                (pos, leaf) = next;
            }
        }
        if let Some(l) = self.layer.as_ref().filter(|l| l.lpz.has_wid(wid))
            && let Some(e) = l.lpz.of_wid(wid).map(|i| l.ents[i as usize]).find(|&e| matches(Hit(e, true)))
        {
            best = Some(best.map_or(e.lp, |b| b.max(e.lp)));
        }
        best
    }

    pub(in crate::predict) fn word_prefix_lookup(&self) -> impl Fn(u32) -> Vec<u32> + '_ {
        let lex = self.lex.startup_view();
        let view = self.core.rd_to_lex.startup_view();
        move |wix| {
            let mut out = Vec::new();
            let mut push = |r: u32| {
                if let Some(y) = lex.key_of(r as usize).first().and_then(|s| self.syl(s)) {
                    for j in 1..=y.chars.len() {
                        if let Some(pid) = self.pid(&y.chars[..j])
                            && !out.contains(&pid)
                        {
                            out.push(pid);
                        }
                    }
                }
            };
            let entries = self.core.ents.startup(view.mapping());
            let mut next = self.core.lpz.first_at_load(wix, view.mapping());
            while let Some(pos) = next {
                let i = pos as usize;
                if !self.layer.as_ref().is_some_and(|l| l.dead_ents[i / 64] >> (i % 64) & 1 != 0) {
                    push(view.get(entries.get(i).rd as usize));
                }
                next = self.core.lpz.next(pos);
            }
            if let Some(l) = &self.layer {
                for i in l.lpz.of_wix(wix) {
                    push(l.rd_to_lex[l.ents[i as usize].rd as usize]);
                }
            }
            out
        }
    }

    /// The resident bytes of what this slice adds, item by item (the memory test of contract slowkey-1 §3.5): the core's part and the layer's.
    #[doc(hidden)]
    pub fn lpz_bytes(&self) -> (Vec<(&'static str, usize)>, Vec<(&'static str, usize)>) {
        let c = &self.core.lpz;
        let keys: usize = c.ids.keys().map(|k| k.capacity() * 4 + 24 + 8).sum();
        let core_tabs_bytes =
            c.tabs.len() * std::mem::size_of::<PrefixTabHead>() + c.tab_off.len() * 4 + c.classes.resident();
        let core = vec![
            ("core: prefix tables (sums, class sums)", core_tabs_bytes + keys + c.parent.len() * 4 + c.depth.len() * 2),
            ("core: by model id, leaf and position of the best entry", c.by_model.resident()),
            ("core: by word, position of the best entry", c.first_by_wix.resident()),
            ("core: by word, chain of further entries", c.chain.len() * 8),
            ("core: by chain link, leaf of the entry it leads to (u16)", c.chain_leaf.len() * 2),
        ];
        let layer = self.layer.as_ref().map_or_else(Vec::new, |l| {
            let l = &l.lpz;
            let delta_bytes = l.delta.len() * std::mem::size_of::<PrefixTabHead>()
                + l.delta_off.len() * 4
                + l.ecw.len() * 2
                + l.ev.len() * 8;
            vec![
                (
                    "layer: prefix tables (differences)",
                    delta_bytes + l.extra.keys().map(|k| k.capacity() * 4 + 24 + 8).sum::<usize>(),
                ),
                ("layer: by word", l.by_wix.bytes()),
                ("layer: by model id", l.by_wid.bytes() + l.wid_bits.capacity() * 8),
            ]
        });
        (core, layer)
    }
}

#[test]
fn layer_positions_keep_wide_offsets_and_distinguish_sparse_ids() {
    let positions = LayerPositions::new(vec![(0, 4), (32_767, 5), (32_768, 0), (32_768, 65_536), (98_304, 7)], 65_537);
    assert!(positions.of(0).eq([4]));
    assert!(positions.of(32_767).eq([5]));
    assert!(positions.of(32_768).eq([0, 65_536]));
    assert!(positions.of(65_536).next().is_none());
    assert!(positions.of(98_304).eq([7]));
    assert!(positions.of(131_072).next().is_none());
}
