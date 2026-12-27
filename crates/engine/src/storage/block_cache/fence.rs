use super::BLOCK_SHIFT;
use std::ops::Range;

/// The first key on each 4 KiB page of a table of fixed-width rows, so a search reads the one page that can hold its target instead of a
/// block per step. Keys may ascend only within a run of rows (a context's successors); a search must then stay inside one run.
pub(crate) struct Fence {
    base_off: usize,
    elem: usize,
    keys: Box<[u32]>,
}

impl Fence {
    pub(crate) fn new(base_off: usize, elem: usize, count: usize, key: impl Fn(usize) -> u32) -> Fence {
        let mut fence = Fence { base_off, elem, keys: Box::default() };
        fence.keys = (0..).map(|page| fence.first_row(page)).take_while(|&row| row < count).map(key).collect();
        fence
    }

    #[inline]
    fn first_row(&self, page: usize) -> usize {
        let start = ((self.base_off >> BLOCK_SHIFT) + page) << BLOCK_SHIFT;
        start.saturating_sub(self.base_off).div_ceil(self.elem)
    }

    #[inline]
    fn page_of(&self, row: usize) -> usize {
        ((self.base_off + row * self.elem) >> BLOCK_SHIFT) - (self.base_off >> BLOCK_SHIFT)
    }

    /// The part of `rows` that can hold `target`: rows that start on one page.
    #[inline]
    pub(crate) fn narrow(&self, rows: Range<usize>, target: u32) -> Range<usize> {
        if rows.is_empty() {
            return rows;
        }
        let (first, last) = (self.page_of(rows.start), self.page_of(rows.end - 1));
        if first == last {
            return rows;
        }
        let page = first + self.keys[first + 1..=last].partition_point(|&k| k <= target);
        self.first_row(page).max(rows.start)..self.first_row(page + 1).min(rows.end)
    }
}

/// `Fence` for string keys: the first row of every page that a row starts on, so rows may have any length.
pub(crate) struct StrFence {
    rows: Box<[u32]>,
    keys: Box<[Box<[u8]>]>,
}

impl StrFence {
    /// `rows` gives each row's number, its offset in the file and its key, in file order.
    pub(crate) fn new<'a>(rows: impl Iterator<Item = (u32, usize, &'a [u8])>) -> StrFence {
        let (mut firsts, mut keys, mut page) = (Vec::new(), Vec::new(), None);
        for (row, off, key) in rows {
            let this = Some(off >> BLOCK_SHIFT);
            if page != this {
                page = this;
                firsts.push(row);
                keys.push(Box::from(key));
            }
        }
        StrFence { rows: firsts.into(), keys: keys.into() }
    }

    /// The part of `rows` that can hold `target`: rows that start on one page.
    pub(crate) fn narrow(&self, rows: Range<usize>, target: &[u8]) -> Range<usize> {
        let first = self.rows.partition_point(|&r| r as usize <= rows.start);
        let last = self.rows.partition_point(|&r| (r as usize) < rows.end);
        if first >= last {
            return rows;
        }
        let at = first + self.keys[first..last].partition_point(|k| **k <= *target);
        let start = if at == first { rows.start } else { self.rows[at - 1] as usize };
        let end = if at == last { rows.end } else { self.rows[at] as usize };
        start..end
    }
}
