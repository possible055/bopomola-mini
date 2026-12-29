use crate::lm::model::{IdxTab, KN_N, Lm, LmLayout, NO_CLASS, io_panic};
use crate::lm::{Profile, Scoring, pow10};
use crate::storage::backing::MappedBytes;

impl Lm {
    pub(crate) fn class_sha256(&self) -> Option<[u8; 32]> {
        self.classes.as_ref().map(|c| c.sha)
    }

    pub(crate) fn scoring_bits(&self) -> [u64; 4] {
        let [chat, formal] = [Profile::Chat, Profile::Formal].map(|p| self.scoring(p));
        let beta = |cfg| self.kn_beta_of(cfg).map_or(0, f64::to_bits);
        [chat.lam.to_bits(), formal.lam.to_bits(), beta(chat), beta(formal)]
    }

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
    fn word_range_in_raw(&self, i: usize) -> (usize, usize) {
        let voff = match &self.lm.layout {
            LmLayout::V1 { voff, .. } => voff,
            LmLayout::V2(v2) => {
                let Some(raw) = self.raw.as_ref() else { return self.lm.word_byte_range(i) };
                return v2.word_range(crate::le64(raw.as_slice(), v2.voff_off + 4 * i));
            }
        };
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
            let (start, end) = self.word_range_in_raw(mid);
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
        match &self.lm.layout {
            LmLayout::V1 { uni_off, .. } => crate::le64(raw, uni_off + 8 * id as usize),
            LmLayout::V2(v2) => {
                let low = raw[v2.uni_low_off + id as usize];
                if low < 255 {
                    return low as u64;
                }
                let indices = &raw[v2.uni_ov_idx_off..v2.uni_ov_val_off];
                let pos = indices
                    .as_chunks::<4>()
                    .0
                    .binary_search_by_key(&id, |&b| u32::from_le_bytes(b))
                    .unwrap_or_else(|_| io_panic());
                let value = crate::le64(raw, v2.uni_ov_val_off + 8 * pos);
                if value < 255 {
                    io_panic();
                }
                value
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
            let (start, end) = self.sv.word_range_in_raw(self.j);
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
