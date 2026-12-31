// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lib.rs (Apache-2.0) for Mini's mapped startup view.
use super::layer::LayerView;
use super::{
    Core, Ent, KeyIds, Lexicon, Reading, WordBuf, be64_prefix, bit, key_at, le32, le64, reading_at, search,
    search_range,
};
use std::collections::HashSet;

pub(crate) enum CoreSliceOrTemp<'a> {
    Borrowed(&'a [u8]),
    Temp(crate::mmap::TempMapped),
}

impl CoreSliceOrTemp<'_> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            CoreSliceOrTemp::Borrowed(s) => s,
            CoreSliceOrTemp::Temp(t) => t,
        }
    }
}

pub(crate) struct CoreStartupView<'a> {
    pub(crate) core: &'a Core,
    pub(crate) bytes: Option<CoreSliceOrTemp<'a>>,
}

impl<'a> CoreStartupView<'a> {
    #[inline]
    fn slice(&self) -> Option<&[u8]> {
        self.bytes.as_ref().map(CoreSliceOrTemp::as_slice)
    }
    #[inline]
    pub(crate) fn reading(&self, i: usize) -> Reading {
        match self.slice() {
            Some(b) => reading_at(b, self.core.readings, i),
            None => self.core.reading(i),
        }
    }
    #[inline]
    pub(crate) fn ent(&self, p: usize) -> Ent {
        match self.slice() {
            Some(b) => {
                let at = self.core.ents.off + p * 16;
                Ent { off: le32(b, at), len: le32(b, at + 4), score: f64::from_bits(le64(b, at + 8)) }
            }
            None => self.core.ent(p),
        }
    }
    #[inline]
    pub(crate) fn by_word_at(&self, i: usize) -> u32 {
        match self.slice() {
            Some(b) => le32(b, self.core.by_word.off + i * 4),
            None => self.core.by_word_at(i),
        }
    }
    #[inline]
    pub(crate) fn pool_str(&self, off: u32, len: u32) -> WordBuf<'_> {
        match self.slice() {
            Some(b) => {
                let (off, len) = (off as usize, len as usize);
                if off.checked_add(len).is_none_or(|end| end > self.core.words.n) {
                    return WordBuf::Borrowed("");
                }
                let slice = b.get(self.core.words.off + off..self.core.words.off + off + len).unwrap_or(&[]);
                WordBuf::Borrowed(std::str::from_utf8(slice).unwrap_or(""))
            }
            None => self.core.pool_str(off, len),
        }
    }
    #[inline]
    pub(crate) fn cmp_pool_bytes(&self, off: u32, len: u32, target: &[u8]) -> std::cmp::Ordering {
        match self.slice() {
            Some(b) => {
                let (off, len) = (off as usize, len as usize);
                let slice = if off.checked_add(len).is_none_or(|end| end > self.core.words.n) {
                    &[][..]
                } else {
                    b.get(self.core.words.off + off..self.core.words.off + off + len).unwrap_or(&[])
                };
                slice.cmp(target)
            }
            None => self.core.cmp_pool_bytes(off, len, target),
        }
    }
    #[inline]
    pub(crate) fn cmp_word_bytes(&self, p: usize, target: &[u8]) -> std::cmp::Ordering {
        let e = self.ent(p);
        self.cmp_pool_bytes(e.off, e.len, target)
    }
    #[inline]
    pub(crate) fn word(&self, p: usize) -> WordBuf<'_> {
        let e = self.ent(p);
        self.pool_str(e.off, e.len)
    }
    #[inline]
    pub(crate) fn key_of(&self, r: &Reading) -> KeyIds<'_> {
        match self.slice() {
            Some(b) => key_at(b, self.core.key_pool, r),
            None => self.core.key_of(r),
        }
    }
    #[inline]
    pub(crate) fn find(&self, ids: &[u32]) -> Option<usize> {
        if ids.is_empty() {
            return None;
        }
        if !self.core.first_syl_off.is_empty() {
            let s0 = ids[0] as usize;
            if s0 >= self.core.syl_names.len() {
                return None;
            }
            let lo = self.core.first_syl_off[s0] as usize;
            let hi = self.core.first_syl_off[s0 + 1] as usize;
            return search_range(lo, hi, |i| self.key_of(&self.reading(i)).cmp_ids(ids)).ok();
        }
        search(self.core.readings.n, |i| self.key_of(&self.reading(i)).cmp_ids(ids)).ok()
    }
    #[inline]
    pub(crate) fn range(&self, r: usize) -> std::ops::Range<usize> {
        match self.slice() {
            Some(b) => {
                let start = reading_at(b, self.core.readings, r).start as usize;
                let end = if r + 1 < self.core.readings.n {
                    reading_at(b, self.core.readings, r + 1).start as usize
                } else {
                    self.core.main_ents
                };
                start..end
            }
            None => self.core.range(r),
        }
    }
    #[inline]
    pub(crate) fn colloq_range_of(&self, i: usize) -> std::ops::Range<usize> {
        match self.slice() {
            Some(b) => {
                let start = reading_at(b, self.core.colloq, i).start as usize;
                let end = if i + 1 < self.core.colloq.n {
                    reading_at(b, self.core.colloq, i + 1).start as usize
                } else {
                    self.core.ents.n
                };
                start..end
            }
            None => self.core.colloq_range_of(i),
        }
    }
    #[inline]
    pub(crate) fn word_index(&self, w: &str) -> Result<usize, usize> {
        let bytes = w.as_bytes();
        if !self.core.by_word_fence.is_empty() && !bytes.contains(&0u8) {
            let key = be64_prefix(bytes);
            let lo = self.core.by_word_fence.partition_point(|&f| f < key).saturating_sub(1) * Core::BY_WORD_STRIDE;
            let hi = (self.core.by_word_fence.partition_point(|&f| f <= key) * Core::BY_WORD_STRIDE)
                .min(self.core.by_word.n);
            return search_range(lo, hi, |i| self.cmp_word_bytes(self.by_word_at(i) as usize, bytes));
        }
        search(self.core.by_word.n, |i| self.cmp_word_bytes(self.by_word_at(i) as usize, bytes))
    }
    #[inline]
    fn winner(&self, w: &str) -> Option<usize> {
        self.word_index(w).ok().map(|i| self.by_word_at(i) as usize)
    }
    #[inline]
    fn overlay_bit(&self, wi: usize) -> bool {
        match self.slice() {
            Some(b) => le64(b, self.core.overlay_bits.off + wi / 64 * 8) >> (wi % 64) & 1 == 1,
            None => self.core.overlay_bit(wi),
        }
    }
    pub(crate) fn is_overlay_only(&self, w: &str) -> bool {
        match self.word_index(w) {
            Ok(wi) => self.overlay_bit(wi),
            Err(_) => self.core.overlay_extra.binary_search_by(|x| (**x).cmp(w)).is_ok(),
        }
    }
    pub(crate) fn in_base(&self, w: &str) -> bool {
        match self.slice() {
            Some(_) => match self.winner(w) {
                None => false,
                Some(p) if self.ent(p).off < self.core.base_pool => true,
                Some(_) => (0..self.core.main_ents).map(|p| self.ent(p)).any(|e| {
                    e.off < self.core.base_pool
                        && e.len as usize == w.len()
                        && self.cmp_pool_bytes(e.off, e.len, w.as_bytes()).is_eq()
                }),
            },
            None => self.core.in_base(w),
        }
    }
    pub(crate) fn scan_main_readings_for_words<'w>(
        &self,
        wanted: &HashSet<&'w str>,
        mut on_hit: impl FnMut(usize, usize, Ent, &'w str),
    ) {
        if self.slice().is_none() {
            self.core.scan_main_readings_for_words(wanted, on_hit);
            return;
        }
        if wanted.is_empty() || self.core.readings.n == 0 || self.core.main_ents == 0 {
            return;
        }
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut len_mask = 0u64;
        let mut has_gt64 = false;
        for &w in wanted {
            let l = w.len();
            min_len = min_len.min(l);
            max_len = max_len.max(l);
            if l > 0 && l <= 64 {
                len_mask |= 1u64 << (l - 1);
            } else if l > 64 {
                has_gt64 = true;
            }
        }
        for r in 0..self.core.readings.n {
            for p in self.range(r) {
                let e = self.ent(p);
                let l = e.len as usize;
                let may = l >= min_len
                    && l <= max_len
                    && (l == 0 || if l <= 64 { (len_mask >> (l - 1)) & 1 == 1 } else { has_gt64 });
                if may {
                    let wbuf = self.pool_str(e.off, e.len);
                    if let Some(&w) = wanted.get(&*wbuf) {
                        on_hit(r, p, e, w);
                    }
                }
            }
        }
    }
}

/// Non-`Send`, non-`Sync` transient direct view over a `Lexicon` (holding `CoreStartupView<'a>`).
pub(crate) struct LexStartupView<'a> {
    pub(crate) lex: &'a Lexicon,
    pub(crate) core: CoreStartupView<'a>,
    /// A transient mapping of the layer's image, so that a sweep at load fills no `BlockCache` slot; `None` when there is none to map.
    pub(crate) layer: Option<crate::mmap::TempMapped>,
}

impl<'a> LexStartupView<'a> {
    /// The layer, its large tables read through this view.
    #[inline]
    fn lay(&self) -> Option<LayerView<'_>> {
        self.lex.layer.as_ref().map(|l| l.view_with(self.layer.as_deref()))
    }
    /// How many entries the layer holds.
    pub(crate) fn layer_len(&self) -> usize {
        self.lay().map_or(0, LayerView::n_ents)
    }
    /// The layer's entry `i` (file score; each reading best first).
    #[inline]
    pub(crate) fn layer_ent(&self, i: usize) -> Ent {
        self.lay().expect("a layer").ent(i)
    }
    /// The core position the layer's entry `i` copies (`u32::MAX`: a pack row).
    #[inline]
    pub(crate) fn layer_src(&self, i: usize) -> u32 {
        self.lay().expect("a layer").src(i)
    }
    /// Of the layer's entry `i` (`word`), what the cap needs of it: whether its word is a word of a layer row, and the `ROW_*` bits of that word.
    /// A copied core entry gets them only when a layer row has its string.
    pub(crate) fn layer_cap_class(&self, i: usize, word: &str) -> (bool, u8) {
        let l = self.lay().expect("a layer");
        if l.src(i) == u32::MAX { (true, l.flags(i)) } else { l.l.hit.get(word).map_or((false, 0), |&f| (true, f)) }
    }
    #[inline]
    pub(crate) fn lex(&self) -> &'a Lexicon {
        self.lex
    }
    #[inline]
    pub(crate) fn n_readings(&self) -> usize {
        self.lex.n_readings()
    }
    #[inline]
    pub(crate) fn reading_count(&self) -> usize {
        self.lex.reading_count()
    }
    #[inline]
    pub(crate) fn core_ents(&self) -> usize {
        self.lex.core_ents()
    }
    #[inline]
    pub(crate) fn core_word_count(&self) -> usize {
        self.lex.core_word_count()
    }
    #[inline]
    pub(crate) fn core_ent(&self, p: usize) -> Ent {
        self.core.ent(p)
    }
    #[inline]
    pub(crate) fn ent(&self, p: usize) -> Ent {
        let n = self.lex.core.n_ents();
        if p < n { self.core.ent(p) } else { self.lay().expect("a layer entry position").ent(p - n) }
    }
    #[inline]
    pub(crate) fn str_at(&self, off: u32, len: u32) -> WordBuf<'_> {
        if len == 0 {
            return WordBuf::Borrowed("");
        }
        let cw = self.lex.core.pool_len() as u32;
        if off < cw {
            self.core.pool_str(off, len)
        } else {
            self.lay().expect("a layer string offset").str_at(off - cw, len)
        }
    }
    #[inline]
    pub(crate) fn word(&self, p: usize) -> WordBuf<'_> {
        let e = self.ent(p);
        self.str_at(e.off, e.len)
    }
    #[inline]
    pub(crate) fn entry(&self, p: usize) -> (WordBuf<'_>, f64) {
        let e = self.ent(p);
        (self.str_at(e.off, e.len), e.score)
    }
    #[inline]
    pub(crate) fn key_of(&self, r: usize) -> KeyIds<'_> {
        let nr = self.lex.core.n_readings();
        if r < nr { self.core.key_of(&self.core.reading(r)) } else { self.lay().expect("a layer reading").key(r - nr) }
    }
    #[inline]
    pub(crate) fn reading_syl_ids(&self, r: usize) -> KeyIds<'_> {
        self.key_of(r)
    }
    #[inline]
    pub(crate) fn range(&self, r: usize) -> std::ops::Range<usize> {
        let c = &self.lex.core;
        let of_layer = self
            .lay()
            .and_then(|l| if r >= c.n_readings() { Some(l.own_range(r - c.n_readings())) } else { l.over_range(r) });
        of_layer.map_or_else(|| self.core.range(r), |x| c.n_ents() + x.start..c.n_ents() + x.end)
    }
    #[inline]
    pub(crate) fn colloq_ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        (0..self.lex.core.n_colloq()).map(move |i| self.core.colloq_range_of(i))
    }
    #[inline]
    pub(crate) fn core_word_index(&self, w: &str) -> Result<usize, usize> {
        self.core.word_index(w)
    }
    #[inline]
    pub(crate) fn find_wix(&self, w: &str) -> Option<u32> {
        let c = &self.lex.core;
        if let Ok(i) = self.core.word_index(w) {
            return Some(i as u32);
        }
        self.lay()?.word_place(w, |p| self.word(p)).map(|i| (c.n_words() + i) as u32)
    }
    #[inline]
    pub(crate) fn word_by_wix(&self, wix: u32) -> WordBuf<'_> {
        let (c, wix) = (&self.lex.core, wix as usize);
        match self.lay() {
            Some(l) if wix >= c.n_words() => self.word(l.by_word(wix - c.n_words()) as usize),
            _ => self.core.word(self.core.by_word_at(wix) as usize),
        }
    }
    #[inline]
    pub(crate) fn find(&self, ids: &[u32]) -> Option<usize> {
        let c = &self.lex.core;
        if let Some(r) = self.core.find(ids) {
            return Some(r);
        }
        self.lay()?.find(ids).map(|i| c.n_readings() + i)
    }
    #[inline]
    pub(crate) fn winner(&self, w: &str) -> Option<usize> {
        match self.core.word_index(w) {
            Ok(i) => {
                let mine = self
                    .lay()
                    .filter(|l| bit(&l.l.over_words, i))
                    .and_then(|l| Some(l.by_word(l.word_place(w, |p| self.word(p))?)));
                Some(mine.unwrap_or_else(|| self.core.by_word_at(i)) as usize)
            }
            Err(_) => {
                let l = self.lay()?;
                l.word_place(w, |p| self.word(p)).map(|j| l.by_word(j) as usize)
            }
        }
    }
    #[inline]
    pub(crate) fn syllable_score(&self, syl: &str, word: &str) -> Option<f64> {
        let r = self.find(&[self.lex.syl_id(syl)?])?;
        for p in self.range(r) {
            let e = self.ent(p);
            if self.str_at(e.off, e.len).as_str() == word {
                return Some(e.score);
            }
        }
        None
    }
    #[inline]
    pub(crate) fn best_word_score(&self, word: &str) -> Option<f64> {
        self.winner(word).map(|p| self.ent(p).score)
    }
    /// `Lexicon::has` for the rows a load checks (rerank-protect.tsv, demote.tsv).
    pub(crate) fn has(&self, key: &[String], word: &str) -> bool {
        self.find(&self.lex.ids(key)).is_some_and(|r| self.range(r).any(|p| self.word(p) == word))
    }
    /// `Lexicon::has_word`, for the same rows.
    pub(crate) fn has_word(&self, word: &str) -> bool {
        self.winner(word).is_some()
    }
    pub(crate) fn single_readings(&self) -> Vec<(u32, std::ops::Range<usize>)> {
        let c = &self.lex.core;
        let mut out = Vec::new();
        if !c.first_syl_off.is_empty() {
            for s in 0..c.syl_names.len() {
                let lo = c.first_syl_off[s] as usize;
                let hi = c.first_syl_off[s + 1] as usize;
                if lo < hi && self.core.reading(lo).key_len == 1 {
                    out.push((s as u32, self.range(lo)));
                }
            }
            for r in c.n_readings()..self.lex.n_readings() {
                let k = self.key_of(r);
                if k.len() == 1
                    && let Some(s) = k.first()
                {
                    out.push((s, self.range(r)));
                }
            }
        } else {
            for r in 0..self.lex.n_readings() {
                let k = self.key_of(r);
                if k.len() == 1
                    && let Some(s) = k.first()
                {
                    out.push((s, self.range(r)));
                }
            }
        }
        out
    }
}
