use super::window::Cands;
use crate::engine::zhuyin::PunctPopup;
use crate::engine::{Engine, EngineError, Key, KeyKind, Layout, Output, GRID_ROWS, PAGE_SIZE, WIN_EXPAND_PAGE};

impl Engine {
    /// Advances or rewinds `c`'s page (`delta` = ±1) according to its vertical/horizontal, expanded, and key-scheme flags (`docs/spec/keys-and-composition.md` §4.1, §4.3).
    pub(in crate::engine) fn page_cands(c: &mut Cands, delta: i32) {
        let total = c.list.len();
        if total == 0 {
            return;
        }
        if c.vertical && c.expanded {
            let last_first = (total - 1) / WIN_EXPAND_PAGE * WIN_EXPAND_PAGE;
            c.first = if delta == 1 {
                if c.first + WIN_EXPAND_PAGE < total {
                    c.first + WIN_EXPAND_PAGE
                } else {
                    0
                }
            } else if c.first >= WIN_EXPAND_PAGE {
                c.first - WIN_EXPAND_PAGE
            } else {
                last_first
            };
            c.sel = c.first;
        } else if c.vertical {
            if c.ms {
                let last_first = (total - 1) / PAGE_SIZE * PAGE_SIZE;
                c.first = if delta == 1 {
                    if c.first + PAGE_SIZE < total {
                        c.first + PAGE_SIZE
                    } else {
                        0
                    }
                } else if c.first >= PAGE_SIZE {
                    c.first - PAGE_SIZE
                } else {
                    last_first
                };
                c.sel = c.first;
            } else {
                let last_first = total.saturating_sub(PAGE_SIZE);
                if delta == 1 && c.first < last_first {
                    c.first = (c.first + PAGE_SIZE).min(last_first);
                    c.sel = c.sel.max(c.first);
                } else if delta == -1 && c.first > 0 {
                    c.first = c.first.saturating_sub(PAGE_SIZE);
                    c.sel = c.first;
                }
            }
        } else if c.expanded {
            if delta == 1 {
                if (c.top + GRID_ROWS) * PAGE_SIZE < total {
                    c.top += GRID_ROWS;
                    c.sel = c.top * PAGE_SIZE;
                }
            } else {
                c.top = c.top.saturating_sub(GRID_ROWS);
                c.sel = c.top * PAGE_SIZE;
            }
        } else {
            let cur_first = c.sel / PAGE_SIZE * PAGE_SIZE;
            c.sel = if delta == 1 {
                if cur_first + PAGE_SIZE < total {
                    cur_first + PAGE_SIZE
                } else {
                    cur_first
                }
            } else {
                cur_first.saturating_sub(PAGE_SIZE)
            };
        }
    }

    /// Cross-orientation page turn for an open candidate window (`delta` is -1 for previous page or 1 for next page; any other value returns `Ok(None)`).
    /// When no candidate window is open (including passive/entered prediction row), state is unchanged and `handled` is `false`.
    pub fn page(&mut self, delta: i32) -> Result<Option<Output>, EngineError> {
        if delta != -1 && delta != 1 {
            return Ok(None);
        }
        match &mut self.punct_popup {
            Some(PunctPopup::Leader { .. }) => return Ok(Some(self.view(false, String::new()))),
            Some(PunctPopup::Window { cands, .. }) => {
                Self::page_cands(cands, delta);
                return Ok(Some(self.view(true, String::new())));
            }
            None => {}
        }
        if self.layout == Layout::Pinyin {
            return Ok(Some(self.pinyin_page(delta)));
        }
        let Some(c) = &mut self.cands else {
            return Ok(Some(self.view(false, String::new())));
        };
        Self::page_cands(c, delta);
        Ok(Some(self.view(true, String::new())))
    }

    /// Updates selection and expansion state inside candidate list `c` for arrow and `Tab` keys (`docs/spec/keys-and-composition.md` §4.1, §4.1.1).
    pub(in crate::engine) fn nav_cands(c: &mut Cands, k: Key) {
        let len = c.list.len();
        if len == 0 {
            return;
        }
        let (sel, first) = (c.sel, c.first);
        if c.vertical && c.expanded {
            let n = (len - first).min(WIN_EXPAND_PAGE);
            let rel = sel - first;
            let last_first = len.saturating_sub(1) / WIN_EXPAND_PAGE * WIN_EXPAND_PAGE;
            match k.kind {
                KeyKind::Down => {
                    c.sel = (sel + 1) % len;
                    c.first = (c.sel / WIN_EXPAND_PAGE) * WIN_EXPAND_PAGE;
                }
                KeyKind::Up => {
                    c.sel = if sel == 0 { len - 1 } else { sel - 1 };
                    c.first = (c.sel / WIN_EXPAND_PAGE) * WIN_EXPAND_PAGE;
                }
                KeyKind::Right => {
                    let row = rel % PAGE_SIZE;
                    if sel + PAGE_SIZE < first + n {
                        c.sel = sel + PAGE_SIZE;
                    } else {
                        let next_first = if first + WIN_EXPAND_PAGE < len { first + WIN_EXPAND_PAGE } else { 0 };
                        let next_n = (len - next_first).min(WIN_EXPAND_PAGE);
                        c.sel = next_first + row.min(next_n - 1);
                        c.first = next_first;
                    }
                }
                KeyKind::Left => {
                    let row = rel % PAGE_SIZE;
                    let col = rel / PAGE_SIZE;
                    if col > 0 {
                        c.sel = sel - PAGE_SIZE;
                    } else {
                        let prev_first = if first >= WIN_EXPAND_PAGE { first - WIN_EXPAND_PAGE } else { last_first };
                        let prev_n = (len - prev_first).min(WIN_EXPAND_PAGE);
                        let last_col = (prev_n - 1) / PAGE_SIZE;
                        c.sel = prev_first + (last_col * PAGE_SIZE + row).min(prev_n - 1);
                        c.first = prev_first;
                    }
                }
                KeyKind::End if c.ms && k.modifiers == 0 => {
                    c.sel = len - 1;
                    c.first = last_first;
                }
                _ => {}
            }
            return;
        }
        if c.vertical {
            match k.kind {
                KeyKind::Tab | KeyKind::Right if c.win_expand && len > PAGE_SIZE => {
                    c.expanded = true;
                    c.first = (c.sel / WIN_EXPAND_PAGE) * WIN_EXPAND_PAGE;
                }
                KeyKind::Down | KeyKind::Right => {
                    c.sel = if c.ms {
                        if sel + 1 < len {
                            sel + 1
                        } else {
                            0
                        }
                    } else {
                        (sel + 1).min(len - 1)
                    };
                    if c.ms {
                        c.first = c.sel / PAGE_SIZE * PAGE_SIZE;
                    } else if c.sel >= first + PAGE_SIZE {
                        c.first = c.sel + 1 - PAGE_SIZE;
                    }
                }
                KeyKind::Up | KeyKind::Left => {
                    c.sel = if c.ms {
                        if sel > 0 {
                            sel - 1
                        } else {
                            len.saturating_sub(1)
                        }
                    } else {
                        sel.saturating_sub(1)
                    };
                    if c.ms {
                        c.first = c.sel / PAGE_SIZE * PAGE_SIZE;
                    } else {
                        c.first = first.min(c.sel);
                    }
                }
                KeyKind::End if c.ms && k.modifiers == 0 => {
                    c.sel = len - 1;
                    c.first = (len - 1) / PAGE_SIZE * PAGE_SIZE;
                }
                _ => {}
            }
            return;
        }
        if c.expanded {
            let cols = PAGE_SIZE;
            let (row, col, last_row) = (sel / cols, sel % cols, (len - 1) / cols);
            let below = ((row + 1) * cols + col).min(len - 1);
            match k.kind {
                KeyKind::Down => c.sel = if row == last_row { sel } else { below },
                KeyKind::Up if row == 0 => {
                    c.expanded = false;
                    c.top = 0;
                }
                KeyKind::Up => c.sel = sel - cols,
                KeyKind::Left => c.sel = sel.saturating_sub(1),
                KeyKind::Right | KeyKind::Tab => c.sel = (sel + 1).min(len - 1),
                _ => {}
            }
            if c.expanded {
                c.scroll();
            }
            return;
        }
        match k.kind {
            KeyKind::Up | KeyKind::Left => c.sel = sel.saturating_sub(1),
            KeyKind::Right | KeyKind::Tab => c.sel = (sel + 1).min(len - 1),
            KeyKind::Down => {
                c.expanded = true;
                c.top = sel / PAGE_SIZE;
            }
            _ => {}
        }
    }

    /// Key scheme 1, rule 15d (docs/spec/keys-and-composition.md §4.1.1): in the window just opened, the first lexicon item whose text is what the composition shows
    /// over its span moves to the front of the lexicon items, the others keep their order, and it is selected. The prediction row's items (none on Windows,
    /// which turns the row off) stay first, and the items tied to the end of the list (a short word's two cases, a digit alternative) and to their positions
    /// (fuzzy readings) keep working: `alt` is renumbered and the tail is never moved.
    pub(in crate::engine) fn shown_first(&mut self) {
        let Some(c) = self.cands.as_ref() else { return };
        let tail = if c.short.is_some() { 2 } else { usize::from(c.dalt.is_some()) };
        let whole_idx = c.rows.len() + usize::from(c.mixed.is_some());
        let has_whole = self.whole_item().is_some_and(|w| c.list.get(whole_idx) == Some(&w));
        // The mixed word (docs/spec/english-mixed.md §5.7) and split-whole English word (§4.3) stay first: the shown word goes right after them.
        let lo = whole_idx + usize::from(has_whole);
        let hi = c.list.len().saturating_sub(tail);
        let found = (lo..hi).find(|&i| {
            let (w, l) = &c.list[i];
            let (s, e) = self.cand_span(c.anchor_start, *l);
            e <= self.syls.len() && s < e && self.span_text(s, e) == *w
        });
        let Some(j) = found else { return };
        let Some(c) = self.cands.as_mut() else { return };
        let item = c.list.remove(j);
        c.list.insert(lo, item);
        c.alt = std::mem::take(&mut c.alt)
            .into_iter()
            .map(|(k, r)| {
                (
                    if k == j {
                        lo
                    } else if (lo..j).contains(&k) {
                        k + 1
                    } else {
                        k
                    },
                    r,
                )
            })
            .collect();
        c.sel = lo;
        c.first = lo / PAGE_SIZE * PAGE_SIZE;
    }
}
