use crate::block_cache::LocalBlocks;
use crate::flypy::TonelessIndex;
use crate::lm::{CappedLexicon, Lm};
use crate::predict::index::core::{FirstBodyLeafMask, Hit, IndexCore};
use crate::predict::index::storage::{ENT_BYTES, Ent, EntsView, U32View, buckets};
use crate::predict::lpz::{LEAF_MULTI, LayerLpz};
use crate::predict::{Mode, Syl, Unit, parse_syl, syl_in};
use crate::{KeyIds, Lexicon, WordBuf};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

/// The layer's part of the index: the readings whose entries the lexicon's layer holds (the core readings it replaces and its own), the same
/// 24-byte entries, with `wix` in the one numbering over both parts.
pub(in crate::predict) struct IndexLayer {
    pub(in crate::predict) ents: Vec<Ent>,
    /// The syllables only the layer has, from the lexicon's id `core.syls.len()` on.
    pub(in crate::predict) syls: Vec<Option<Syl>>,
    /// Layer reading number (text order among the layer's readings) -> the lexicon's reading index.
    pub(in crate::predict) rd_to_lex: Vec<u32>,
    /// Per layer reading number: how many core reading numbers sort before it (its place among the core's readings).
    pub(in crate::predict) ins: Vec<u32>,
    /// One bit per core reading number: the layer replaces that reading, so the core's entries of it are skipped.
    pub(in crate::predict) dead: Vec<u64>,
    /// The same per core entry (its position in the core part's `ents`): what a scan of a bucket tests, in the order it walks.
    pub(in crate::predict) dead_ents: Vec<u64>,
    /// H4: flattened prefix buckets (`(off, len)` slices into `by_prefix_pos`, replacing 361 separate `Vec<u32>` allocs).
    pub(in crate::predict) by_prefix_keys: HashMap<Vec<char>, (u32, u32)>,
    pub(in crate::predict) by_prefix_pos: Box<[u32]>,
    pub(in crate::predict) toneless: HashSet<Vec<char>>,
    /// The layer's part of the `lp_z` tables and by-word lookups.
    pub(in crate::predict) lpz: LayerLpz,
}

impl IndexLayer {
    #[inline]
    fn bucket_slice(&self, prefix: &[char]) -> Option<&[u32]> {
        let &(off, len) = self.by_prefix_keys.get(prefix)?;
        self.by_prefix_pos.get(off as usize..off as usize + len as usize)
    }

    fn new(core: &IndexCore, capped: &CappedLexicon, lm: &Lm) -> IndexLayer {
        let lex = &**capped.base();
        let lv = lex.startup_view();
        let (ncs, names) = (core.syls.len(), lex.syl_names());
        let syls: Vec<Option<Syl>> = names[ncs..].iter().map(|s| parse_syl(s)).collect();
        let syl = |s: u32| syl_in(&core.syls, &syls, s);
        let by_text = |a: &KeyIds<'_>, b: &KeyIds<'_>| {
            a.iter().map(|s| names[s as usize].as_str()).cmp(b.iter().map(|s| names[s as usize].as_str()))
        };
        let mut kept: Vec<usize> =
            lex.layer_readings().filter(|&r| lv.key_of(r).iter().all(|s| syl(s).is_some())).collect();
        kept.sort_by(|&a, &b| by_text(&lv.key_of(a), &lv.key_of(b)));
        let n_core = core.rd_to_lex.len();
        // Temporarily map `core.rd_to_lex` if file-backed so `gallop` never touches `BlockCache`.
        let rd_view = core.rd_to_lex.startup_view();
        let core_key = |i: usize| lv.reading_syl_ids(rd_view.get(i) as usize);
        let (mut rd_to_lex, mut ents, mut ins, mut dead) =
            (Vec::new(), Vec::new(), Vec::new(), vec![0u64; n_core.div_ceil(64)]);
        let sv = lm.startup_view();
        let mut lo = 0;
        for (rank, &r) in kept.iter().enumerate() {
            // Its place among the core's readings; a core reading with the same text is the one the layer replaces.
            // The layer's readings are in text order, so each place is at or after the last one.
            let k = lv.key_of(r);
            lo = crate::gallop(lo, n_core, |i| by_text(&core_key(i), &k) == Ordering::Less);
            if lo < n_core && by_text(&core_key(lo), &k) == Ordering::Equal {
                dead[lo / 64] |= 1 << (lo % 64);
            }
            ins.push(lo as u32);
            rd_to_lex.push(r as u32);
            for e in capped.main_list_with_view(&lv, r, lm) {
                let word = lv.str_at(e.off, e.len);
                ents.push(Ent {
                    lp: e.score,
                    wid: sv.word_id(&word).unwrap_or(u32::MAX),
                    wix: lv.find_wix(&word).expect("an entry's word"),
                    rd: rank as u32,
                    wlen: word.chars().count() as u32,
                });
            }
        }
        drop(sv);
        // Equal in score, word length and reading: the word's bytes decide (the `wix` of the layer's words is not in byte order against the core's).
        ents.sort_by(|a, b| {
            b.lp.partial_cmp(&a.lp)
                .unwrap_or(Ordering::Equal)
                .then(a.wlen.cmp(&b.wlen))
                .then(a.rd.cmp(&b.rd))
                .then_with(|| lv.word_by_wix(a.wix).cmp(&lv.word_by_wix(b.wix)))
        });
        ents.shrink_to_fit();
        rd_to_lex.shrink_to_fit();
        ins.shrink_to_fit();
        let raw_by_prefix = buckets(&ents, |e| {
            &lv.key_of(rd_to_lex[e.rd as usize] as usize)
                .first()
                .and_then(syl)
                .expect("a listed reading has only zhuyin syllables")
                .chars[..]
        });
        let total_pos: usize = raw_by_prefix.values().map(Vec::len).sum();
        let mut by_prefix_pos = Vec::with_capacity(total_pos);
        let mut by_prefix_keys: HashMap<Vec<char>, (u32, u32)> = HashMap::with_capacity(raw_by_prefix.len());
        for (k, v) in raw_by_prefix {
            let off = u32::try_from(by_prefix_pos.len()).expect("IndexLayer by_prefix_pos overflow");
            let len = u32::try_from(v.len()).expect("IndexLayer by_prefix bucket overflow");
            by_prefix_pos.extend_from_slice(&v);
            by_prefix_keys.insert(k, (off, len));
        }
        by_prefix_keys.shrink_to_fit();
        let by_prefix_pos = by_prefix_pos.into_boxed_slice();
        let mut dead_ents = vec![0u64; core.ents.len().div_ceil(64)];
        for (i, e) in core.ents.startup(rd_view.mapping()).iter().enumerate() {
            dead_ents[i / 64] |= (dead[e.rd as usize / 64] >> (e.rd % 64) & 1) << (i % 64);
        }
        drop(rd_view);
        let mut toneless: HashSet<Vec<char>> = syls.iter().flatten().map(|s| s.chars.clone()).collect();
        toneless.shrink_to_fit();
        let lpz = LayerLpz::build(core, &lv, &ents, &syls, &rd_to_lex, &dead_ents, lm);
        drop(lv);
        IndexLayer { ents, syls, rd_to_lex, ins, dead, dead_ents, by_prefix_keys, by_prefix_pos, toneless, lpz }
    }
}

/// The prediction index of a capped lexicon: the shared core part, the layer's part, and the lexicon (the layered one) whose words and readings
/// both parts read.
pub struct Index {
    pub(in crate::predict) core: Arc<IndexCore>,
    pub(in crate::predict) layer: Option<IndexLayer>,
    pub(in crate::predict) lex: Arc<Lexicon>,
    /// The readings the zhuyin prediction list leaves out (`lm::PredExcl`, the capped core's); `tiered` skips them.
    pub(in crate::predict) excl: Arc<crate::lm::PredExcl>,
    first_ranges: OnceLock<Vec<Vec<(u32, u32)>>>,
}

/// The core part's fields are the index's own for a lexicon without a layer (the tests read them so).
impl std::ops::Deref for Index {
    type Target = IndexCore;
    fn deref(&self) -> &IndexCore {
        &self.core
    }
}

/// Where an entry is: its position in its part's entries and whether the part is the layer's. 8 bytes where a `Hit` is 32: what a scan
/// keeps of every word it lists (`tiered`), the entry being read again from its place where the order needs it.
#[derive(Clone, Copy)]
pub(in crate::predict) struct Pos(pub(in crate::predict) u32, pub(in crate::predict) bool);

/// Entry positions of one part, in index order: a bucket's list, or every position.
enum Positions<'i> {
    List(U32View<'i>),
    Run(Vec<u32>),
    All(usize),
}

impl Positions<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Positions::List(v) => v.len(),
            Positions::Run(v) => v.len(),
            Positions::All(n) => *n,
        }
    }
    #[inline]
    fn at(&self, k: usize) -> usize {
        match self {
            Positions::List(v) => v.at(k) as usize,
            Positions::Run(v) => v[k] as usize,
            Positions::All(_) => k,
        }
    }
}

/// Streaming direct-read sliding window over `EntsView::Cached` for monotonically ascending
/// bucket scans (`Merge`), stack-allocated (zero heap churn per query) and density-adaptive
/// (32 KiB for dense buckets, 4 KiB for sparse buckets) so sequential scans avoid per-entry
/// `BlockCache` locks and never evict hot model blocks.
struct EntWindow {
    start_idx: usize,
    count: usize,
    chunk_ents: usize,
    buf: [u8; Self::MAX_ENTS * ENT_BYTES],
}

impl EntWindow {
    const MAX_ENTS: usize = 1365; // 32,760 bytes (~32 KiB)
    const SPARSE_ENTS: usize = 170; // 4,080 bytes (~4 KiB)

    fn new(bucket_len: usize, total_ents: usize) -> Self {
        let chunk_ents = if bucket_len.saturating_mul(64) >= total_ents { Self::MAX_ENTS } else { Self::SPARSE_ENTS };
        Self::with_chunk(chunk_ents)
    }

    fn with_chunk(chunk_ents: usize) -> Self {
        Self { start_idx: 0, count: 0, chunk_ents, buf: [0u8; Self::MAX_ENTS * ENT_BYTES] }
    }

    #[inline]
    fn get_cached(&self, i: usize) -> Option<Ent> {
        if i >= self.start_idx && i - self.start_idx < self.count {
            let p = (i - self.start_idx) * ENT_BYTES;
            let chunk: &[u8; ENT_BYTES] = self.buf[p..p + ENT_BYTES].try_into().unwrap();
            Some(Ent::from_le(chunk))
        } else {
            None
        }
    }

    fn get_or_refill(&mut self, file: &crate::block_cache::BlockFile, base_off: usize, total: usize, i: usize) -> Ent {
        if let Some(e) = self.get_cached(i) {
            return e;
        }
        assert!(i < total, "entry index out of bounds");
        let take = (total - i).min(self.chunk_ents);
        let bytes = take * ENT_BYTES;
        file.read_direct_exact_at(base_off + i * ENT_BYTES, &mut self.buf[..bytes]);
        self.start_idx = i;
        self.count = take;
        let chunk: &[u8; ENT_BYTES] = self.buf[..ENT_BYTES].try_into().unwrap();
        Ent::from_le(chunk)
    }
}

/// Chunked cursor for sequential `Positions::List(U32View::Cached)` reads inside `Merge`.
struct PosBuf {
    start: usize,
    len: usize,
    buf: [u32; 1024],
}

impl PosBuf {
    fn new() -> Self {
        Self { start: 0, len: 0, buf: [0; 1024] }
    }

    #[inline]
    fn at(&mut self, a: &Positions<'_>, k: usize, direct: bool) -> usize {
        if let Positions::List(U32View::Cached { file, off, n }) = *a {
            if k >= self.start && k - self.start < self.len {
                return self.buf[k - self.start] as usize;
            }
            assert!(k < n, "u32 view index out of bounds");
            let take = (n - k).min(1024);
            let mut raw = [0u8; 1024 * 4];
            if direct {
                file.read_direct_exact_at(off + k * 4, &mut raw[..take * 4]);
            } else {
                file.read_exact_at(off + k * 4, &mut raw[..take * 4]);
            }
            for (dst, c) in self.buf[..take].iter_mut().zip(raw[..take * 4].chunks_exact(4)) {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            self.start = k;
            self.len = take;
            return self.buf[0] as usize;
        }
        a.at(k)
    }
}

struct StreamBuf {
    pos_buf: PosBuf,
    ent_win: EntWindow,
}

impl StreamBuf {
    fn new(bucket_len: usize, total_ents: usize) -> Self {
        Self { pos_buf: PosBuf::new(), ent_win: EntWindow::new(bucket_len, total_ents) }
    }
}

/// The entries of the two parts' position lists in index order: a merge of two sorted runs, the core's entries of a replaced reading left out.
/// The layer's entries are few and the core's many, so the core's run before the layer's next entry is found by a galloping search and
/// then handed out without a comparison.
pub(in crate::predict) struct Merge<'i> {
    idx: &'i Index,
    /// The core's entries, its `rd_to_lex` and the lexicon's keys, each found once for the whole scan.
    ents: EntsView<'i>,
    rds: U32View<'i>,
    keys: crate::Keys<'i>,
    a: Positions<'i>,
    b: Positions<'i>,
    ai: usize,
    bi: usize,
    /// How many of the core's next entries come before the layer's next entry.
    run: usize,
    pub(in crate::predict) use_stream: bool,
    stream: Option<Box<StreamBuf>>,
}

impl<'i> Iterator for Merge<'i> {
    type Item = Hit;
    #[inline]
    fn next(&mut self) -> Option<Hit> {
        self.next_pos().map(|p| self.hit_scan(p))
    }
}

impl<'i> Merge<'i> {
    pub(in crate::predict) fn core_matched(&self) -> bool {
        matches!(self.a, Positions::Run(_))
    }

    fn new(idx: &'i Index, a: Positions<'i>, b: Positions<'i>) -> Merge<'i> {
        let ents = idx.core.ents.view();
        let use_stream = matches!(ents, EntsView::Cached { .. }) && a.len() > 32;
        let stream = use_stream.then(|| Box::new(StreamBuf::new(a.len(), ents.len())));
        Merge {
            idx,
            ents,
            rds: idx.core.rd_to_lex.all(),
            keys: idx.lex.keys(),
            a,
            b,
            ai: 0,
            bi: 0,
            run: 0,
            use_stream,
            stream,
        }
    }

    /// The entry at `p` during the sequential scan (refills the 32 KiB / 4 KiB direct-read window on `Cached`).
    #[inline]
    pub(in crate::predict) fn hit_scan(&mut self, p: Pos) -> Hit {
        match (&self.idx.layer, p.1) {
            (Some(l), true) => Hit(l.ents[p.0 as usize], true),
            _ => {
                if let (Some(sb), EntsView::Cached { file, off, n }) = (self.stream.as_mut(), self.ents) {
                    return Hit(sb.ent_win.get_or_refill(file, off, n, p.0 as usize), false);
                }
                Hit(self.ents.get(p.0 as usize), false)
            }
        }
    }

    /// The entry at `p` (checks the sliding window first, falling back to `EntsView::get` for post-scan sorts).
    #[inline]
    pub(in crate::predict) fn hit(&self, p: Pos) -> Hit {
        match (&self.idx.layer, p.1) {
            (Some(l), true) => Hit(l.ents[p.0 as usize], true),
            _ => {
                if let Some(e) = self.stream.as_ref().and_then(|sb| sb.ent_win.get_cached(p.0 as usize)) {
                    return Hit(e, false);
                }
                Hit(self.ents.get(p.0 as usize), false)
            }
        }
    }

    /// The lexicon's index of the entry's reading (both parts keep the lexicon's numbering of a reading the layer took over).
    #[inline]
    fn lex_r(&self, h: &Hit) -> u32 {
        match (&self.idx.layer, h.1) {
            (Some(l), true) => l.rd_to_lex[h.0.rd as usize],
            _ => self.rds.at(h.0.rd as usize),
        }
    }

    /// The syllable ids of the entry's reading (`Index::hsyl_ids`).
    #[inline]
    pub(in crate::predict) fn syl_ids(&self, h: &Hit) -> KeyIds<'i> {
        self.keys.key_of(self.lex_r(h) as usize)
    }

    /// Whether the zhuyin prediction list leaves the entry out (`lm::PredExcl`): one bit test for every word but the few with such a reading.
    #[inline]
    pub(in crate::predict) fn excluded(&self, h: &Hit) -> bool {
        let x = &self.idx.excl;
        x.has_word(h.0.wix) && x.contains(h.0.wix, self.lex_r(h))
    }

    /// The place of the next entry, in index order (`hit_scan` / `hit` reads the entry).
    pub(in crate::predict) fn next_pos(&mut self) -> Option<Pos> {
        let (idx, ents) = (self.idx, self.ents);
        let Some(l) = &idx.layer else {
            let k = self.ai;
            self.ai += 1;
            return (k < self.a.len()).then(|| {
                let pos = match self.stream.as_mut() {
                    Some(sb) => sb.pos_buf.at(&self.a, k, true),
                    None => self.a.at(k),
                };
                Pos(pos as u32, false)
            });
        };
        if self.use_stream {
            let n = self.a.len();
            let m = self.b.len();
            while self.ai < n {
                let i = self.stream.as_mut().unwrap().pos_buf.at(&self.a, self.ai, true);
                if l.dead_ents[i / 64] >> (i % 64) & 1 == 0 {
                    break;
                }
                self.ai += 1;
            }
            if self.ai >= n {
                if self.bi < m {
                    let yi = self.b.at(self.bi);
                    self.bi += 1;
                    return Some(Pos(yi as u32, true));
                }
                return None;
            }
            let i = self.stream.as_mut().unwrap().pos_buf.at(&self.a, self.ai, true);
            if self.bi >= m {
                self.ai += 1;
                return Some(Pos(i as u32, false));
            }
            let yi = self.b.at(self.bi);
            let y = l.ents[yi];
            let x = self.hit_scan(Pos(i as u32, false)).0;
            let core_before =
                y.lp.partial_cmp(&x.lp)
                    .unwrap_or(Ordering::Equal)
                    .then(x.wlen.cmp(&y.wlen))
                    .then(if x.rd < l.ins[y.rd as usize] { Ordering::Less } else { Ordering::Greater })
                    == Ordering::Less;
            if core_before {
                self.ai += 1;
                return Some(Pos(i as u32, false));
            }
            self.bi += 1;
            return Some(Pos(yi as u32, true));
        }
        loop {
            if self.run == 0 {
                let n = self.a.len();
                if self.bi < self.b.len() {
                    let yi = self.b.at(self.bi);
                    let y = l.ents[yi];
                    // The same order as inside a part; two entries of different parts never share a reading, so the reading decides before the word.
                    let before = |k: usize| {
                        let x = ents.get(self.a.at(k));
                        y.lp.partial_cmp(&x.lp)
                            .unwrap_or(Ordering::Equal)
                            .then(x.wlen.cmp(&y.wlen))
                            .then(if x.rd < l.ins[y.rd as usize] { Ordering::Less } else { Ordering::Greater })
                            == Ordering::Less
                    };
                    // Gallop: `lo` is before the layer's entry, `hi` is not (or is the end); then a binary search between them.
                    let mut end = self.ai;
                    if end < n && before(end) {
                        let (mut lo, mut hi, mut step) = (end, end + 1, 1);
                        while hi < n && before(hi) {
                            lo = hi;
                            step *= 2;
                            hi = (hi + step).min(n);
                        }
                        let (mut left, mut right) = (lo + 1, hi);
                        while left < right {
                            let mid = (left + right) / 2;
                            if before(mid) { left = mid + 1 } else { right = mid }
                        }
                        end = left;
                    }
                    self.run = end - self.ai;
                    if self.run == 0 {
                        self.bi += 1;
                        return Some(Pos(yi as u32, true));
                    }
                } else if self.ai < n {
                    self.run = n - self.ai;
                } else {
                    return None;
                }
            }
            let i = match self.stream.as_mut() {
                Some(sb) => sb.pos_buf.at(&self.a, self.ai, true),
                None => self.a.at(self.ai),
            };
            self.ai += 1;
            self.run -= 1;
            if l.dead_ents[i / 64] >> (i % 64) & 1 == 0 {
                return Some(Pos(i as u32, false));
            }
        }
    }
}

impl Index {
    /// The index of `lex`, built whole (its own core part; `CappedLexicon::predict_index` is the one that shares the core part).
    pub fn new(lex: &CappedLexicon, lm: &Lm) -> Index {
        Index::over(Arc::new(lex.index_core(lm)), lex, lm)
    }

    /// The index of `capped` over the core's part `core` (of the same capped core).
    pub(crate) fn over(core: Arc<IndexCore>, capped: &CappedLexicon, lm: &Lm) -> Index {
        let layer = capped.base().has_layer().then(|| IndexLayer::new(&core, capped, lm));
        Index {
            core,
            layer,
            lex: capped.base().clone(),
            excl: capped.pred_excl().clone(),
            first_ranges: OnceLock::new(),
        }
    }

    /// Whether `chars` equals a syllable in `syls` once its tone is stripped (docs/spec/prediction.md §6).
    pub fn has_toneless_syllable(&self, chars: &[char]) -> bool {
        self.core.toneless.contains(chars) || self.layer.as_ref().is_some_and(|l| l.toneless.contains(chars))
    }

    #[inline]
    pub(in crate::predict) fn syl(&self, s: u32) -> Option<&Syl> {
        syl_in(&self.core.syls, self.layer.as_ref().map_or(&[], |l| &l.syls), s)
    }

    #[inline]
    pub(crate) fn hword(&self, h: Hit) -> WordBuf<'_> {
        self.lex.word_by_wix(h.0.wix)
    }

    /// The syllable ids of the entry's reading.
    #[inline]
    pub(in crate::predict) fn hsyl_ids(&self, h: Hit) -> KeyIds<'_> {
        let r = match (&self.layer, h.1) {
            (Some(l), true) => l.rd_to_lex[h.0.rd as usize],
            _ => self.core.rd_to_lex.get(h.0.rd as usize),
        };
        self.lex.reading_syl_ids(r as usize)
    }

    /// The entry's reading as a sort key over both parts: the place among the core's readings first, a layer reading before the core reading
    /// at its place.
    #[inline]
    pub(in crate::predict) fn rk(&self, h: Hit) -> u64 {
        match (&self.layer, h.1) {
            (Some(l), true) => (l.ins[h.0.rd as usize] as u64) << 32 | h.0.rd as u64,
            _ => (h.0.rd as u64) << 32 | u32::MAX as u64,
        }
    }

    #[inline]
    pub(crate) fn hlp(&self, h: Hit) -> f64 {
        h.0.lp
    }

    #[inline]
    pub(crate) fn hwlen(&self, h: Hit) -> usize {
        h.0.wlen as usize
    }

    pub(crate) fn reading_names(&self, h: Hit) -> Vec<String> {
        self.hsyl_ids(h).iter().map(|s| self.lex.syl_names()[s as usize].clone()).collect()
    }

    pub(crate) fn prepare_successors(&self) {
        self.lex.toneless();
        self.first_body_ranges();
    }

    fn first_body_ranges(&self) -> &[Vec<(u32, u32)>] {
        self.first_ranges.get_or_init(|| {
            let lpz = &self.core.lpz;
            if !lpz.fast {
                return Vec::new();
            }
            let lv = self.lex.startup_view();
            let view = self.core.rd_to_lex.startup_view();
            let entries = self.core.ents.startup(view.mapping());
            let mut by_leaf = vec![Vec::<(u32, u32)>::new(); self.n_pids()];
            let mut recent = vec![None; by_leaf.len()];
            // Model IDs follow UTF-8 order. Keep only the bounds of each first character per reading.
            let mut record = |leaf: usize, ch: char, wid: u32| {
                if recent[leaf].replace(ch) == Some(ch) {
                    let (lo, hi) = by_leaf[leaf].last_mut().unwrap();
                    *lo = (*lo).min(wid);
                    *hi = (*hi).max(wid + 1);
                } else {
                    by_leaf[leaf].push((wid, wid + 1));
                }
            };
            lpz.visit_model(view.mapping(), |wid, mut pos, tag| {
                let ch = lv.word_by_wix(entries.get(pos as usize).wix).chars().next().expect("indexed word");
                record((tag & !LEAF_MULTI) as usize, ch, wid);
                if tag & LEAF_MULTI != 0 {
                    while let Some((next, id)) = lpz.next_leaf(pos) {
                        record(id as usize, ch, wid);
                        pos = next;
                    }
                }
            });
            if let Some(layer) = &self.layer {
                let mut by_id: Vec<_> = layer.ents.iter().filter(|e| (2..u32::MAX).contains(&e.wid)).collect();
                by_id.sort_unstable_by_key(|e| e.wid);
                for &e in by_id {
                    let ch = lv.word_by_wix(e.wix).chars().next().expect("layer word");
                    let r = layer.rd_to_lex[e.rd as usize];
                    let sid = lv.reading_syl_ids(r as usize).first().expect("indexed reading");
                    let id = self.pid(&self.syl(sid).unwrap().chars).unwrap();
                    record(id as usize, ch, e.wid);
                }
            }
            by_leaf
        })
    }

    pub(crate) fn for_matching_successors(
        &self,
        lengths: std::ops::RangeInclusive<usize>,
        tl: &TonelessIndex,
        bodies: &[u32],
        ctx: &crate::lm::PlainCtx<'_>,
        visit: impl FnMut(u32, u32, Hit),
    ) {
        let by_leaf = self.first_body_ranges();
        if by_leaf.is_empty() {
            return;
        }
        let mut mask = FirstBodyLeafMask { words: vec![0; by_leaf.len().div_ceil(64)] };
        let mut ranges = Vec::new();
        for sid in 0..self.lex.syl_names().len() {
            if !tl.syl_body(sid).is_some_and(|b| bodies.binary_search(&b).is_ok()) {
                continue;
            }
            if let Some(id) = self.syl(sid as u32).and_then(|s| self.pid(&s.chars)) {
                let i = id as usize;
                if mask.words[i / 64] & (1 << (i % 64)) == 0 {
                    mask.words[i / 64] |= 1 << (i % 64);
                    ranges.extend_from_slice(&by_leaf[i]);
                }
            }
        }
        ranges.sort_unstable();
        ranges.dedup_by(|next, prev| {
            if next.0 > prev.1 {
                return false;
            }
            prev.1 = prev.1.max(next.1);
            true
        });
        self.for_matching_entries(lengths, tl, Some((bodies, mask)), ctx.seen_in(&ranges), visit);
    }

    /// Visits the best live entry per model ID. Callers rank by score and ID, independent of visit order.
    pub(crate) fn for_matching_entries(
        &self,
        lengths: std::ops::RangeInclusive<usize>,
        tl: &TonelessIndex,
        filter: Option<(&[u32], FirstBodyLeafMask)>,
        row: impl IntoIterator<Item = (u32, u32)>,
        mut visit: impl FnMut(u32, u32, Hit),
    ) {
        let c = &self.core.lpz;
        if !c.fast {
            return;
        }
        let ents = self.core.ents.view();
        let mut local = (filter.is_some() && matches!(ents, EntsView::Cached { .. })).then(|| LocalBlocks::new(1));
        let matches = |h: Hit| -> bool {
            let syls = self.hsyl_ids(h);
            if syls.len() != h.0.wlen as usize {
                return false;
            }
            match &filter {
                Some((bodies, _)) => {
                    syls.first().and_then(|s| tl.syl_body(s as usize)).is_some_and(|b| bodies.binary_search(&b).is_ok())
                }
                None => true,
            }
        };

        let mut pending = Vec::new();
        'successors: for (wid, count) in row {
            if wid < 2 {
                continue;
            }
            let layer = self.layer.as_ref().filter(|l| l.lpz.has_wid(wid));
            let mut best: Option<Hit> = None;
            if let Some((mut pos, v)) = c.model_in(wid, local.as_mut()) {
                let mut leaf = v & !LEAF_MULTI;
                loop {
                    let dead =
                        self.layer.as_ref().is_some_and(|l| l.dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1);
                    if !dead && filter.as_ref().is_none_or(|(_, m)| m.contains(leaf)) {
                        // The validated core stores the full leaf and reading length. Only layer overlaps need
                        // an immediate score comparison; other hits can be read together in file order.
                        if local.is_some() && layer.is_none() {
                            pending.push((pos, count));
                            continue 'successors;
                        }
                        let h = Hit(ents.get(pos as usize), false);
                        if !lengths.contains(&(h.0.wlen as usize)) {
                            break;
                        }
                        if self.core.ents.is_mapped() || matches(h) {
                            best = Some(h);
                            break;
                        }
                    }
                    if v & LEAF_MULTI == 0 {
                        break;
                    }
                    let Some((next, id)) = c.next_leaf(pos) else { break };
                    pos = next;
                    leaf = id as u16;
                }
            }
            if let Some(l) = layer {
                for i in l.lpz.of_wid(wid) {
                    let h = Hit(l.ents[i as usize], true);
                    let wlen = h.0.wlen as usize;
                    if !lengths.contains(&wlen) {
                        break;
                    }
                    if matches(h) {
                        if best.is_none_or(|b| h.0.lp > b.0.lp) {
                            best = Some(h);
                        }
                        break;
                    }
                }
            }
            if let Some(hit) = best {
                visit(wid, count, hit);
            }
        }

        if let EntsView::Cached { file, off, n } = ents {
            // At least four hits per 32 KiB window on average: stream instead of evicting hot model blocks.
            let mut window = (pending.len() >= n.div_ceil(EntWindow::MAX_ENTS / 4)).then(|| {
                pending.sort_unstable();
                Box::new(EntWindow::with_chunk(EntWindow::MAX_ENTS))
            });
            for (pos, count) in pending {
                let e = match &mut window {
                    Some(w) => w.get_or_refill(file, off, n, pos as usize),
                    None => ents.get(pos as usize),
                };
                if lengths.contains(&(e.wlen as usize)) {
                    visit(e.wid, count, Hit(e, false));
                }
            }
        }
    }

    pub(crate) fn primary_wid_entry(&self, wid: u32) -> Option<(String, f64, Vec<String>)> {
        let c = &self.core.lpz;
        if !c.fast {
            return None;
        }
        let mut best: Option<Hit> = None;
        if let Some((mut pos, v)) = c.model(wid) {
            loop {
                let dead = self.layer.as_ref().is_some_and(|l| l.dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1);
                if !dead {
                    best = Some(Hit(self.core.ents.get(pos as usize), false));
                    break;
                }
                if v & LEAF_MULTI == 0 {
                    break;
                }
                match c.next(pos) {
                    Some(n) => pos = n,
                    None => break,
                }
            }
        }
        if let Some(l) = self.layer.as_ref().filter(|l| l.lpz.has_wid(wid))
            && let Some(i) = l.lpz.of_wid(wid).next()
        {
            let h = Hit(l.ents[i as usize], true);
            if best.is_none_or(|b| h.0.lp > b.0.lp) {
                best = Some(h);
            }
        }
        best.map(|h| (self.hword(h).to_string(), h.0.lp, self.reading_names(h)))
    }

    /// Whether `word` has two or more distinct live readings in the index (0 B extra memory).
    pub(crate) fn word_has_multiple_readings(&self, word: &str) -> bool {
        let Some(wix) = self.lex.find_wix(word) else {
            return false;
        };
        let mut first_rd: Option<u32> = None;
        let mut seen_diff = |lex_rd: u32| -> bool {
            match first_rd {
                None => {
                    first_rd = Some(lex_rd);
                    false
                }
                Some(r) => r != lex_rd,
            }
        };
        if let Some(f) = self.core.lpz.first(wix) {
            let mut pos = f;
            loop {
                let dead = self.layer.as_ref().is_some_and(|l| l.dead_ents[pos as usize / 64] >> (pos % 64) & 1 == 1);
                if !dead {
                    let e = self.core.ents.get(pos as usize);
                    if seen_diff(self.core.rd_to_lex.get(e.rd as usize)) {
                        return true;
                    }
                }
                match self.core.lpz.next(pos) {
                    Some(n) => pos = n,
                    None => break,
                }
            }
        }
        if let Some(l) = &self.layer {
            for i in l.lpz.of_wix(wix) {
                let e = l.ents[i as usize];
                if seen_diff(l.rd_to_lex[e.rd as usize]) {
                    return true;
                }
            }
        }
        false
    }

    pub(in crate::predict) fn bucket(&self, units: &[Unit], mode: Mode) -> Option<Merge<'_>> {
        let first = units.first()?;
        let prefix = first.chars.as_slice();
        let run =
            mode != Mode::PT && first.done && !prefix.is_empty() && units[..units.len() - 1].iter().all(|u| u.done);
        let a = if run { self.core.run(units) } else { None };
        let a = match a {
            Some(positions) => Positions::Run(positions),
            None => Positions::List(self.core.by_prefix.get(prefix).unwrap_or(U32View::Native(&[]))),
        };
        let b =
            Positions::List(U32View::Native(self.layer.as_ref().and_then(|l| l.bucket_slice(prefix)).unwrap_or(&[])));
        (a.len() > 0 || b.len() > 0).then(|| Merge::new(self, a, b))
    }

    /// Every entry, in index order.
    pub(in crate::predict) fn all(&self) -> impl Iterator<Item = Hit> + '_ {
        Merge::new(
            self,
            Positions::All(self.core.ents.len()),
            Positions::All(self.layer.as_ref().map_or(0, |l| l.ents.len())),
        )
    }
}
