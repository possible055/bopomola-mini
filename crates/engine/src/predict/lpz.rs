use crate::lm::Lm;
use crate::predict::index::{Ent, EntsView, Hit, Index, IndexCore, IndexLayer, PrefixesView, U32View};
use crate::predict::{syl_in, PagedF64, PagedU32, Syl};
use std::collections::HashMap;

/// `LpzCore::first_by_wix`, `pos_by_wid`: the word has no entry.
pub(in crate::predict) const NO_ENT: u32 = u32::MAX;
/// `LpzCore::leaf_by_wid`: the word has no entry in the core part / has more than one (the entry of the lookup is its best, the others are on the chain).
pub(in crate::predict) const LEAF_NONE: u16 = 0xFFFF;
pub(in crate::predict) const LEAF_MULTI: u16 = 0x8000;

/// Fixed-size scalar sums over the words of one prefix, for the two profiles `[chat or none, formal]`
/// (the Kneser-Ney beta `Lm::unigram_back` blends with differs). Per-class emit sums are stored in flat
/// `tab_off`/`ecw`/`ev` arrays on `LpzCore` and `LayerLpz` (H1/H4, zero per-prefix heap allocations).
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
    fn put(&mut self, plus: bool, pb: [f64; 2], class: Option<(usize, f64)>, e: &mut impl FnMut(usize, f64)) {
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
    /// Flat per-prefix CSR offsets into `ecw`/`ev` (`len == tabs.len() + 1` when `fast`, empty when `default()`).
    pub(in crate::predict) tab_off: Box<[u32]>,
    pub(in crate::predict) ecw: Box<[u16]>,
    pub(in crate::predict) ev: Box<[f64]>,
    /// By model id (the successor ids of the model's rows are ascending, so a scan reads these in address order): the number of the full first
    /// syllable of the word's best entry (`LEAF_NONE`: no entry), `LEAF_MULTI` set when the word has more entries, and that entry's position.
    pub(in crate::predict) leaf_by_wid: Box<[u16]>,
    pub(in crate::predict) pos_by_wid: Box<[u32]>,
    /// By `wix`: the position of the word's best entry (`NO_ENT`: none); `chain` links the entries of a word with several, `(position, the next
    /// position)` sorted by position (the next entry has the same or a lower score).
    pub(in crate::predict) first_by_wix: Box<[u32]>,
    pub(in crate::predict) chain: Box<[(u32, u32)]>,
    /// By the index of `chain`: the number of the full first syllable of the entry the link leads to (`leaf_by_wid`'s numbering), so walking a
    /// word's chain tests an entry's first syllable without reading its reading (PERKEY-LOOKUP-1 §1.5; 2 bytes a link, about 42 KiB shipped).
    pub(in crate::predict) chain_leaf: Box<[u16]>,
    /// False when the prefixes do not fit the lookups' numbers; `Scorer::lp_z` then sums the whole bucket.
    pub(in crate::predict) fast: bool,
}

impl LpzCore {
    #[inline]
    pub(in crate::predict) fn class_slice(&self, pid: usize) -> (&[u16], &[f64]) {
        let (Some(&s), Some(&e)) = (self.tab_off.get(pid), self.tab_off.get(pid + 1)) else {
            return (&[], &[]);
        };
        let (s, e) = (s as usize, e as usize);
        if s > e || e > self.ecw.len() || e > self.ev.len() {
            return (&[], &[]);
        }
        (&self.ecw[s..e], &self.ev[s..e])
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
    fn next_leaf(&self, pos: u32) -> Option<(u32, u32)> {
        self.chain.binary_search_by_key(&pos, |c| c.0).ok().map(|i| (self.chain[i].1, self.chain_leaf[i] as u32))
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
        let mut ids: HashMap<Vec<char>, u32> = HashMap::with_capacity(np);
        for (i, k) in keys.iter().enumerate() {
            ids.insert(k.clone(), i as u32);
        }
        ids.shrink_to_fit();
        let parent: Box<[u32]> = keys
            .iter()
            .map(|k| if k.len() > 1 { ids.get(&k[..k.len() - 1]).copied().unwrap_or(NO_ENT) } else { NO_ENT })
            .collect();
        let depth: Box<[u16]> = keys.iter().map(|k| k.len() as u16).collect();
        // The number of an entry's full first syllable (without tone): every prefix of it is a key of `by_prefix`.
        // `keys.len() < 0x7FFF` above guarantees every valid leaf id fits in `u16` (halving `leaf_of` to ~1.08 MiB < 2 MiB).
        const NO_LEAF: u16 = u16::MAX;
        let syl_leaf: Vec<u16> =
            syls.iter().map(|y| y.as_ref().and_then(|y| ids.get(&y.chars)).map_or(NO_LEAF, |&i| i as u16)).collect();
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
        let mut me = LpzCore {
            ids,
            parent,
            depth,
            tabs: Box::new([]),
            tab_off: Box::new([]),
            ecw: Box::new([]),
            ev: Box::new([]),
            leaf_by_wid: leaf_by_wid.into_boxed_slice(),
            pos_by_wid: pos_by_wid.into_boxed_slice(),
            first_by_wix: first_by_wix.into_boxed_slice(),
            chain: chain.into_boxed_slice(),
            chain_leaf,
            fast: true,
        };
        // The tables: every entry, in index order, is the first of its word in the bucket of each of its prefixes that no earlier entry of the word
        // has, so each prefix's sums come out in bucket order.
        // H1 (`SEC-3A-06`): single `PagedF64` (1 MiB/page) replaces 430 separate `Vec<f64>` allocations; skipped when `slots == 0`.
        let mut tabs: Vec<PrefixTabHead> = vec![PrefixTabHead::default(); np];
        let mut dense = PagedF64::new(total_dense);
        let (mut anc, mut earlier) = (Vec::new(), Vec::new());
        for (pos, e) in ents.iter().enumerate() {
            let leaf = u32::from(leaf_of[pos]);
            earlier.clear();
            let mut q = me.first_by_wix[e.wix as usize];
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
        let mut ecw: Vec<u16> = Vec::new();
        let mut ev: Vec<f64> = Vec::new();
        tab_off.push(0);
        for pid in 0..np {
            let base_idx = pid * slots;
            for cw in 0..slots {
                let v = dense.get(base_idx + cw);
                if v != 0.0 {
                    ecw.push(cw as u16);
                    ev.push(v);
                }
            }
            let Ok(off) = u32::try_from(ecw.len()) else {
                return LpzCore::default();
            };
            tab_off.push(off);
        }
        drop(dense);
        me.tabs = tabs.into_boxed_slice();
        me.tab_off = tab_off.into_boxed_slice();
        me.ecw = ecw.into_boxed_slice();
        me.ev = ev.into_boxed_slice();
        me
    }
}

/// The layer's part of the tables: how it changes the core's sums (the words it brings and the words whose core entries it replaces, for every
/// prefix of their entries) and the lookups of its own entries by `wix` and by model id.
#[derive(Default)]
pub(in crate::predict) struct LayerLpz {
    /// `(wix, position)` of every entry of the layer, sorted.
    by_wix: Vec<(u32, u32)>,
    /// `(model id, position)` of the layer's entries that have one, sorted; `wid_bits` has a bit per model id up to the largest.
    by_wid: Vec<(u32, u32)>,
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
        let lo = self.by_wix.partition_point(|x| x.0 < wix);
        self.by_wix[lo..].iter().take_while(move |x| x.0 == wix).map(|x| x.1)
    }

    pub(in crate::predict) fn of_wid(&self, wid: u32) -> impl Iterator<Item = u32> + '_ {
        let lo = self.by_wid.partition_point(|x| x.0 < wid);
        self.by_wid[lo..].iter().take_while(move |x| x.0 == wid).map(|x| x.1)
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
        by_wix.shrink_to_fit();
        let mut by_wid: Vec<(u32, u32)> =
            ents.iter().enumerate().filter(|(_, e)| e.wid != u32::MAX).map(|(i, e)| (e.wid, i as u32)).collect();
        by_wid.sort_unstable();
        by_wid.shrink_to_fit();
        let mut wid_bits = vec![0u64; by_wid.last().map_or(0, |x| x.0 as usize / 64 + 1)];
        for &(w, _) in &by_wid {
            wid_bits[w as usize / 64] |= 1 << (w % 64);
        }
        // The words whose contribution changes: the layer's words and the words of the core entries the layer replaces.
        let mut affected: Vec<u32> = ents.iter().map(|e| e.wix).collect();
        for (k, &word) in dead_ents.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                affected.push(core.ents.get(k * 64 + bits.trailing_zeros() as usize).wix);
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
        let rd_view = core.rd_to_lex.startup_view();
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
            if let Some(&f) = c.first_by_wix.get(w as usize).filter(|&&f| f != NO_ENT) {
                let mut pos = f;
                loop {
                    let e = &core.ents.get(pos as usize);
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
            for i in by_wix.partition_point(|x| x.0 < w)..by_wix.len() {
                if by_wix[i].0 != w {
                    break;
                }
                let e = &ents[by_wix[i].1 as usize];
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
    core_e: (&'a [u16], &'a [f64]),
    layer_e: (&'a [u16], &'a [f64]),
}

impl PSums<'_> {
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

    /// Whether the entry's first syllable starts with `p`, and then its score.
    fn first_syllable_lp(&self, h: Hit, p: &[char]) -> Option<f64> {
        self.hsyl_ids(h).first().and_then(|s| self.syl(s)).is_some_and(|y| y.chars.starts_with(p)).then_some(h.0.lp)
    }

    /// `core_lp` for the prefix numbered `pid` (below `tabs.len()`), when it is already known whether the entry at `first` has a first
    /// syllable starting with it (`first_ok`) and whether more entries follow it on the chain (`multi`): the entries after it are tested by the
    /// leaf the chain keeps for them (`LpzCore::chain_leaf`), so no entry's reading is read.
    fn core_lp_from(&self, first: u32, first_ok: bool, multi: bool, pid: u32) -> Option<f64> {
        let c = &self.core.lpz;
        let dead =
            |pos: u32| self.layer.as_ref().is_some_and(|l| l.dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1);
        if !dead(first) && first_ok {
            return Some(self.core.ents.get(first as usize).lp);
        }
        if !multi {
            return None;
        }
        let mut pos = first;
        loop {
            let (next, leaf) = c.next_leaf(pos)?;
            if !dead(next) && c.is_prefix(pid, leaf) {
                return Some(self.core.ents.get(next as usize).lp);
            }
            pos = next;
        }
    }

    /// The best score of the live core entries of the word whose best entry is at `first`, among those whose first syllable starts with `p`.
    fn core_lp(&self, first: u32, p: &[char]) -> Option<f64> {
        let mut pos = first;
        loop {
            let dead = self.layer.as_ref().is_some_and(|l| l.dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1);
            if !dead {
                if let Some(lp) = self.first_syllable_lp(Hit(self.core.ents.get(pos as usize), false), p) {
                    return Some(lp);
                }
            }
            pos = self.core.lpz.next(pos)?;
        }
    }

    fn layer_lp(&self, l: &IndexLayer, poss: impl Iterator<Item = u32>, p: &[char]) -> Option<f64> {
        // The layer's entries are in index order: the first match is the best.
        poss.filter_map(|i| self.first_syllable_lp(Hit(l.ents[i as usize], true), p)).next()
    }

    /// The score `compat_words` gives the word with model id `wid` for the unit `p` (number `pid`): the best of its live entries whose first
    /// syllable starts with `p`; `None` when it has none.
    pub(crate) fn seen_lp(&self, wid: u32, p: &[char], pid: u32) -> Option<f64> {
        let c = &self.core.lpz;
        let mut best = None;
        if let Some(&v) = c.leaf_by_wid.get(wid as usize).filter(|&&v| v != LEAF_NONE) {
            // Without further entries only the best can match, and its leaf says so.
            // The leaf is the first syllable of the word's best entry, so `is_prefix` is `core_lp`'s syllable test for that entry; with one
            // entry nothing follows it on the chain (PERKEY-LOOKUP-1: the entry's `rd_to_lex`, reading and key are not read).
            let leaf_ok = pid < c.tabs.len() as u32 && c.is_prefix(pid, (v & !LEAF_MULTI) as u32);
            if pid < c.tabs.len() as u32 && (v & LEAF_MULTI != 0 || leaf_ok) {
                best = self.core_lp_from(c.pos_by_wid[wid as usize], leaf_ok, v & LEAF_MULTI != 0, pid);
            }
        }
        if let Some(l) = self.layer.as_ref().filter(|l| l.lpz.has_wid(wid)) {
            if let Some(x) = self.layer_lp(l, l.lpz.of_wid(wid), p) {
                best = Some(best.map_or(x, |b: f64| b.max(x)));
            }
        }
        best
    }

    /// Whether the word `wix` has a live entry whose first syllable starts with `p`.
    pub(crate) fn word_compat(&self, wix: u32, p: &[char]) -> bool {
        let core =
            self.core.lpz.first_by_wix.get(wix as usize).filter(|&&f| f != NO_ENT).and_then(|&f| self.core_lp(f, p));
        core.is_some() || self.layer.as_ref().is_some_and(|l| self.layer_lp(l, l.lpz.of_wix(wix), p).is_some())
    }

    /// The numbers of the prefixes the live entries of the word `wix` have (every prefix of the first syllable's characters), each once, pushed to `out`.
    pub(crate) fn word_pids(&self, wix: u32, out: &mut Vec<u32>) {
        let mut push = |this: &Index, h: Hit| {
            if let Some(y) = this.hsyl_ids(h).first().and_then(|s| this.syl(s)) {
                for j in 1..=y.chars.len() {
                    if let Some(pid) = this.pid(&y.chars[..j]) {
                        if !out.contains(&pid) {
                            out.push(pid);
                        }
                    }
                }
            }
        };
        if let Some(&f) = self.core.lpz.first_by_wix.get(wix as usize).filter(|&&f| f != NO_ENT) {
            let mut pos = f;
            loop {
                let dead = self.layer.as_ref().is_some_and(|l| l.dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1);
                if !dead {
                    push(self, Hit(self.core.ents.get(pos as usize), false));
                }
                match self.core.lpz.next(pos) {
                    Some(n) => pos = n,
                    None => break,
                }
            }
        }
        if let Some(l) = &self.layer {
            for i in l.lpz.of_wix(wix) {
                push(self, Hit(l.ents[i as usize], true));
            }
        }
    }

    /// The resident bytes of what this slice adds, item by item (the memory test of contract slowkey-1 §3.5): the core's part and the layer's.
    #[doc(hidden)]
    pub fn lpz_bytes(&self) -> (Vec<(&'static str, usize)>, Vec<(&'static str, usize)>) {
        let c = &self.core.lpz;
        let keys: usize = c.ids.keys().map(|k| k.capacity() * 4 + 24 + 8).sum();
        let core_tabs_bytes = c.tabs.len() * std::mem::size_of::<PrefixTabHead>()
            + c.tab_off.len() * 4
            + c.ecw.len() * 2
            + c.ev.len() * 8;
        let core = vec![
            ("core: prefix tables (sums, class sums)", core_tabs_bytes + keys + c.parent.len() * 4 + c.depth.len() * 2),
            ("core: by model id, leaf of the best entry (u16)", c.leaf_by_wid.len() * 2),
            ("core: by model id, position of the best entry (u32)", c.pos_by_wid.len() * 4),
            ("core: by word, position of the best entry (u32)", c.first_by_wix.len() * 4),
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
                ("layer: by word", l.by_wix.capacity() * 8),
                ("layer: by model id", l.by_wid.capacity() * 8 + l.wid_bits.capacity() * 8),
            ]
        });
        (core, layer)
    }
}
