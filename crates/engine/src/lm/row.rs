// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm/row.rs (Apache-2.0).
use super::model::LmLayout;
use super::{PlainCtx, le_u32};
use crate::storage::block_cache::{BLOCK_SIZE, BlockFile};

#[derive(Default)]
pub(crate) struct RowBuf {
    next: Vec<u8>,
    count: Vec<u8>,
}

struct Window<'a> {
    file: &'a BlockFile,
    base: usize,
    deg: usize,
    through: bool,
    at: usize,
    len: usize,
    buf: &'a mut Vec<u8>,
}

const STRETCH: usize = 16_384;

impl Window<'_> {
    fn load(&mut self, i: usize) {
        let off = self.base + 4 * i;
        let block = (BLOCK_SIZE - off % BLOCK_SIZE).div_ceil(4);
        let take = (self.deg - i).min(if self.through { STRETCH } else { block });
        if self.buf.len() < take * 4 {
            self.buf.resize(take * 4, 0);
        }
        if self.through {
            self.file.read_direct_exact_at(off, &mut self.buf[..take * 4]);
        } else {
            self.file.read_exact_at(off, &mut self.buf[..take * 4]);
        }
        (self.at, self.len) = (i, take);
    }

    #[inline]
    fn has(&self, i: usize) -> bool {
        i >= self.at && i - self.at < self.len
    }

    #[inline]
    fn get(&mut self, i: usize) -> u32 {
        if !self.has(i) {
            self.load(i);
        }
        le_u32(self.buf, 4 * (i - self.at))
    }
}

impl PlainCtx<'_> {
    #[inline]
    pub(crate) fn degree(&self) -> usize {
        self.hi - self.lo
    }

    /// Runs are ascending and disjoint. Include zero-count V1 edges to match `PredCtx::find_succ`.
    pub(crate) fn walk(
        &self,
        runs: &[(u32, u32)],
        buf: &mut RowBuf,
        mut stop: impl FnMut() -> bool,
        mut f: impl FnMut(u32, u32),
    ) {
        let (lm, deg) = (self.lm, self.degree());
        if deg == 0 || runs.is_empty() {
            return;
        }
        let (edge_off, cnt_off, fence) = match &lm.layout {
            LmLayout::V1 { nxt_off, cnt_off, fences, .. } => {
                (nxt_off + 4 * self.lo, Some(cnt_off + 4 * self.lo), fences.as_ref().map(|f| &f.nxt))
            }
            LmLayout::V2(v2) => (v2.edges_off + 4 * self.lo, None, v2.fences.as_ref().map(|f| &f.edges)),
        };
        let mask = if cnt_off.is_none() { 0x00ff_ffff } else { u32::MAX };
        let packed_count = |i: usize, edge: u32| {
            let LmLayout::V2(v2) = &lm.layout else { unreachable!("a version 1 row has a count per edge") };
            v2.count(&lm.raw, self.lo + i, (edge >> 24) as u8)
        };
        if let Some(b) = lm.raw.bytes() {
            let edges = &b[edge_off..edge_off + 4 * deg];
            let counts = cnt_off.map(|o| &b[o..o + 4 * deg]);
            let mut i = 0;
            for &(a, z) in runs {
                if stop() {
                    return;
                }
                i = crate::gallop(i, deg, |j| le_u32(edges, 4 * j) & mask < a);
                while i < deg {
                    if stop() {
                        return;
                    }
                    let edge = le_u32(edges, 4 * i);
                    if edge & mask >= z {
                        break;
                    }
                    f(edge & mask, counts.map_or_else(|| packed_count(i, edge), |c| le_u32(c, 4 * i)));
                    i += 1;
                }
                if i == deg {
                    return;
                }
            }
            return;
        }
        let file = lm.raw.block_file().expect("a model is a file or memory");
        let blocks = deg / (BLOCK_SIZE / 4);
        let through = blocks >= 4 && runs.len() >= blocks;
        let mut edges = Window { file, base: edge_off, deg, through, at: 0, len: 0, buf: &mut buf.next };
        let mut counts = Window { file, base: cnt_off.unwrap_or(0), deg, through, at: 0, len: 0, buf: &mut buf.count };
        let mut i = 0;
        for &(a, z) in runs {
            loop {
                if i >= deg || stop() {
                    return;
                }
                if !edges.has(i) {
                    if !through && let Some(fence) = fence {
                        i = fence.narrow(self.lo + i..self.hi, a).start - self.lo;
                        if i >= deg {
                            return;
                        }
                    }
                    edges.load(i);
                }
                let end = edges.at + edges.len;
                if le_u32(edges.buf, 4 * (edges.len - 1)) & mask < a {
                    i = end;
                    continue;
                }
                let (at, b) = (edges.at, &*edges.buf);
                i = crate::gallop(i, end, |j| le_u32(b, 4 * (j - at)) & mask < a);
                break;
            }
            while i < deg {
                if stop() {
                    return;
                }
                let edge = edges.get(i);
                if edge & mask >= z {
                    break;
                }
                let k = if cnt_off.is_some() { counts.get(i) } else { packed_count(i, edge) };
                f(edge & mask, k);
                i += 1;
            }
        }
    }
}
