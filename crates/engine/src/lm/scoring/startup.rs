use crate::lm::model::{io_panic, IdxTab, Lm, LmLayout, KN_N, NO_CLASS};
use crate::lm::{pow10, Profile, Scoring};
use crate::storage::backing::MappedBytes;

impl Lm {
    /// Transient load-time direct views (`TempMapped` over the same open regular `File` handles,
    /// unmapped immediately on drop) used inside `predidx::open` / `LpzCore::build_from` so one-shot
    /// startup sweeps never populate or fragment the global `BlockCache`.
    pub(crate) fn startup_view(&self) -> LmStartupView<'_> {
        fn map_opt<'a>(m: &'a MappedBytes) -> Option<SliceOrTemp<'a>> {
            if let Some(s) = m.mem_slice() {
                return Some(SliceOrTemp::Borrowed(s));
            }
            let bf = m.block_file()?;
            // Speed first: the file is already mapped whole for the `Lm`'s life.
            if let Some(s) = bf.mapped_slice() {
                return Some(SliceOrTemp::Borrowed(s));
            }
            // SAFETY: `bf` holds the exact validated regular immutable file opened at load time under
            // the caller's no-in-place-mutation contract; `TempMapped` is `!Send + !Sync` and drops
            // before startup returns.
            unsafe { crate::mmap::TempMapped::from_open_file(bf.file_ref(), bf.len()) }.ok().map(SliceOrTemp::Temp)
        }
        let raw = map_opt(&self.raw);
        let voff_img = match &self.layout {
            LmLayout::V1 { voff: IdxTab::Mapped { img, .. }, .. } => map_opt(img),
            _ => None,
        };
        let classes = self.classes.as_ref().and_then(|c| map_opt(&c.raw));
        let kn = self.kn.as_ref().and_then(|k| map_opt(&k.raw));
        LmStartupView { lm: self, raw, voff_img, classes, kn }
    }
}

pub(in crate::lm) enum SliceOrTemp<'a> {
    Borrowed(&'a [u8]),
    Temp(crate::mmap::TempMapped),
}

impl SliceOrTemp<'_> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            SliceOrTemp::Borrowed(s) => s,
            SliceOrTemp::Temp(t) => t,
        }
    }
}

/// Non-`Send`, non-`Sync` load-time view over `Lm`'s underlying files (`TempMapped` dropped before `load_lm` returns).
pub(crate) struct LmStartupView<'a> {
    pub(in crate::lm) lm: &'a Lm,
    pub(in crate::lm) raw: Option<SliceOrTemp<'a>>,
    pub(in crate::lm) voff_img: Option<SliceOrTemp<'a>>,
    pub(in crate::lm) classes: Option<SliceOrTemp<'a>>,
    pub(in crate::lm) kn: Option<SliceOrTemp<'a>>,
}

impl<'a> LmStartupView<'a> {
    /// Returns `(start, end)` byte offsets inside `raw` for vocabulary word `i` (`0 <= i < lm.v`).
    #[inline]
    fn word_range_in_raw(&self, i: usize, raw: Option<&[u8]>) -> (usize, usize) {
        match &self.lm.layout {
            LmLayout::V1 { voff, .. } => {
                let (v0, v1) = match (voff, &self.voff_img) {
                    (IdxTab::Heap(v), _) => (v[i] as usize, v[i + 1] as usize),
                    (IdxTab::Mapped { off, .. }, Some(img)) => {
                        let s = img.as_slice();
                        (crate::le32(s, off + 4 * i) as usize, crate::le32(s, off + 4 * (i + 1)) as usize)
                    }
                    _ => {
                        let (a, b) = voff.get_pair(i);
                        (a as usize, b as usize)
                    }
                };
                (v0 + 2, v1)
            }
            LmLayout::V2 { voff_off, vocab_off, vocab_bytes, .. } => {
                let (v0, v1) = match raw {
                    Some(b) => {
                        let off = voff_off.checked_add(4 * i).unwrap_or_else(|| io_panic());
                        if off.checked_add(8).is_none_or(|e| e > b.len()) {
                            io_panic();
                        }
                        (crate::le32(b, off) as usize, crate::le32(b, off + 4) as usize)
                    }
                    None => {
                        let pair = self.lm.raw.read_u64_le(*voff_off + 4 * i);
                        ((pair as u32) as usize, ((pair >> 32) as u32) as usize)
                    }
                };
                if v0 > v1 || v1 > *vocab_bytes {
                    io_panic();
                }
                let start = vocab_off.checked_add(v0).unwrap_or_else(|| io_panic());
                let end = vocab_off.checked_add(v1).unwrap_or_else(|| io_panic());
                (start, end)
            }
        }
    }

    #[inline]
    pub(crate) fn word_id(&self, w: &str) -> Option<u32> {
        let Some(raw) = self.raw.as_ref().map(SliceOrTemp::as_slice) else {
            return self.lm.word_id(w);
        };
        match w {
            "<s>" => return Some(0),
            "</s>" => return Some(1),
            _ => {}
        }
        let wb = w.as_bytes();
        let (mut lo, mut hi) = (2usize, self.lm.v);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (start, end) = self.word_range_in_raw(mid, Some(raw));
            if end > raw.len() {
                io_panic();
            }
            match raw[start..end].cmp(wb) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid as u32),
            }
        }
        None
    }

    #[inline]
    pub(crate) fn count(&self, w: &str) -> u64 {
        let Some(id) = self.word_id(w) else { return 0 };
        let Some(raw) = self.raw.as_ref().map(SliceOrTemp::as_slice) else {
            return self.lm.uni(id as usize);
        };
        let i = id as usize;
        match &self.lm.layout {
            LmLayout::V1 { uni_off, .. } => crate::le64(raw, *uni_off + 8 * i),
            LmLayout::V2 { uni_low_off, uni_ov_idx_off, uni_ov_val_off, n_ov_uni, .. } => {
                if i >= self.lm.v {
                    io_panic();
                }
                let low = *raw.get(*uni_low_off + i).unwrap_or_else(|| io_panic());
                if low < 255 {
                    low as u64
                } else {
                    let (mut lo, mut hi) = (0usize, *n_ov_uni);
                    let mut found = None;
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        let key = crate::le32(raw, *uni_ov_idx_off + 4 * mid);
                        match key.cmp(&id) {
                            std::cmp::Ordering::Less => lo = mid + 1,
                            std::cmp::Ordering::Greater => hi = mid,
                            std::cmp::Ordering::Equal => {
                                found = Some(mid);
                                break;
                            }
                        }
                    }
                    let pos = found.unwrap_or_else(|| io_panic());
                    let val = crate::le64(raw, *uni_ov_val_off + 8 * pos);
                    if val < 255 {
                        io_panic();
                    }
                    val
                }
            }
        }
    }

    pub(crate) fn word_ids_iter<'s, W: std::borrow::Borrow<str>, I: Iterator<Item = W>>(
        &'s self,
        words: I,
    ) -> StartupWordIds<'s, 'a, I> {
        StartupWordIds { sv: self, words, j: 2, top: Vec::new() }
    }

    #[inline]
    pub(crate) fn unigram_back_both(&self, w: Option<u32>, lp: f64) -> [f64; 2] {
        let (Some(kn), Some(kn_bytes), Some(id)) = (&self.lm.kn, self.kn.as_ref().map(SliceOrTemp::as_slice), w) else {
            return self.lm.unigram_back_both(w, lp);
        };
        if id < 2 {
            let pb = pow10(lp);
            return [pb, pb];
        }
        let pb = pow10(lp);
        let np1 = crate::le32(kn_bytes, KN_N + 4 * id as usize) as u64 + 1;
        // Exact left-to-right IEEE-754 operation order matching `Lm::kn_blend`: `(beta * np1) / total + (1 - beta) * pb`.
        [Profile::Chat, Profile::Formal].map(|p| {
            match self.lm.kn_beta_of(Scoring { lam: p.lambda(), profile: Some(p) }) {
                Some(beta) => beta * np1 as f64 / kn.total as f64 + (1.0 - beta) * pb,
                None => pb,
            }
        })
    }

    #[inline]
    pub(crate) fn class_emit(&self, w: Option<u32>) -> Option<(usize, f64)> {
        let (Some(c), Some(cb), Some(id)) = (&self.lm.classes, self.classes.as_ref().map(SliceOrTemp::as_slice), w)
        else {
            return self.lm.class_emit(w);
        };
        let i = id as usize;
        let cw = u16::from_le_bytes(cb[c.cls_off + 2 * i..c.cls_off + 2 * i + 2].try_into().unwrap());
        (cw != NO_CLASS).then(|| {
            let em = f64::from_le_bytes(cb[c.emit_off + 8 * i..c.emit_off + 8 * i + 8].try_into().unwrap());
            (cw as usize, em)
        })
    }
}

pub(crate) struct StartupWordIds<'s, 'a, I> {
    sv: &'s LmStartupView<'a>,
    words: I,
    j: usize,
    top: Vec<u8>,
}

impl<'s, 'a, W: std::borrow::Borrow<str>, I: Iterator<Item = W>> Iterator for StartupWordIds<'s, 'a, I> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        let w = self.words.next()?;
        let ws = w.borrow();
        let wb = ws.as_bytes();
        if wb < self.top.as_slice() || ws == "<s>" || ws == "</s>" {
            return Some(self.sv.word_id(ws).unwrap_or(u32::MAX));
        }
        self.top.clear();
        self.top.extend_from_slice(wb);
        if self.j >= self.sv.lm.v {
            return Some(u32::MAX);
        }
        let raw = self.sv.raw.as_ref().map(SliceOrTemp::as_slice);
        while self.j < self.sv.lm.v {
            let (start, end) = self.sv.word_range_in_raw(self.j, raw);
            let ord = match raw {
                Some(b) => {
                    if end > b.len() {
                        io_panic();
                    }
                    b[start..end].cmp(wb)
                }
                None => self.sv.lm.raw.cmp_bytes_at(start, end - start, wb),
            };
            match ord {
                std::cmp::Ordering::Less => self.j += 1,
                std::cmp::Ordering::Equal => return Some(self.j as u32),
                std::cmp::Ordering::Greater => return Some(u32::MAX),
            }
        }
        Some(u32::MAX)
    }
}
