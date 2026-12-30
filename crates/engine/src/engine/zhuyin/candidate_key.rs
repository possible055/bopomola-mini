use crate::engine::{Engine, EngineError, Key, KeyKind, MOD_SHIFT, PAGE_SIZE, WIN_EXPAND_PAGE};

impl Engine {
    /// Rules 3-8 (docs/spec/keys-and-composition.md §4.1, §4.3). `Ok(true)` = consumed; `Ok(false)` = candidates closed, key
    /// continues at rule 9.
    pub(in crate::engine) fn candidate_key(&mut self, k: Key) -> Result<bool, EngineError> {
        if matches!(k.kind, KeyKind::Esc | KeyKind::Backspace)
            && let Some(level) = self.cands.as_ref().and_then(|c| c.symbols)
        {
            self.leave_symbols(level);
            return Ok(true);
        }
        if self.cands.as_ref().is_some_and(|c| c.ms && c.vertical) {
            return self.candidate_key_ms(k);
        }
        let Some(c) = &mut self.cands else { return Ok(false) };
        let (len, sel, cols) = (c.list.len(), c.sel, PAGE_SIZE);
        let digit =
            (matches!(k.kind, KeyKind::Char | KeyKind::Keypad) && k.modifiers == 0 && ('1'..='9').contains(&k.ch))
                .then(|| k.ch as usize - '1' as usize);
        if c.vertical {
            // docs/spec/macos-shell.md §8.6.2: `first` is the first visible row, nine rows (fewer at the end).
            let first = c.first;
            let last_first = len.saturating_sub(PAGE_SIZE); // the first row that still shows the last candidate in the ninth
            match (k.kind, digit) {
                (KeyKind::Char | KeyKind::Keypad, Some(d)) => {
                    if first + d < len {
                        self.choose(first + d)?;
                    }
                }
                (KeyKind::Down | KeyKind::Right | KeyKind::Space, _) => {
                    c.sel = (sel + 1).min(len - 1);
                    if c.sel >= first + PAGE_SIZE {
                        c.first = c.sel + 1 - PAGE_SIZE;
                    }
                }
                (KeyKind::Up | KeyKind::Left, _) => {
                    c.sel = sel.saturating_sub(1);
                    c.first = first.min(c.sel);
                }
                (KeyKind::PageDown, _) if first < last_first => {
                    c.first = (first + PAGE_SIZE).min(last_first);
                    // The selection goes to the new first row but never backwards: when the move was clamped the new first
                    // row can be above the selection (10 items, selection on 8: it stays on 8).
                    c.sel = sel.max(c.first);
                }
                (KeyKind::PageUp, _) if first > 0 => {
                    c.first = first.saturating_sub(PAGE_SIZE);
                    c.sel = c.first;
                }
                (KeyKind::PageDown | KeyKind::PageUp, _) => {}
                (KeyKind::Enter, _) => self.choose(sel)?,
                (KeyKind::Esc | KeyKind::Backspace, _) => self.cands = None,
                _ => {
                    self.cands = None;
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if c.expanded {
            let (row, col, last_row) = (sel / cols, sel % cols, (len - 1) / cols);
            // Next row, same column; a short last row ends at its last candidate.
            let below = ((row + 1) * cols + col).min(len - 1);
            match (k.kind, digit) {
                (KeyKind::Char | KeyKind::Keypad, Some(d)) => {
                    let idx = row * cols + d;
                    if idx < len {
                        self.choose(idx)?;
                    }
                }
                (KeyKind::Down, _) => c.sel = if row == last_row { sel } else { below },
                (KeyKind::Space, _) => c.sel = if row == last_row { col } else { below },
                // Absolute row 0 collapses; any other row moves up, and `scroll` brings the top row
                // up when the selection leaves it (docs/spec/macos-shell.md §8.4).
                (KeyKind::Up, _) if row == 0 => {
                    c.expanded = false;
                    c.top = 0;
                }
                (KeyKind::Up, _) => c.sel = sel - cols,
                (KeyKind::Left, _) => c.sel = sel.saturating_sub(1),
                (KeyKind::Right, _) => c.sel = (sel + 1).min(len - 1),
                (KeyKind::Enter, _) => self.choose(sel)?,
                (KeyKind::Esc | KeyKind::Backspace, _) => self.cands = None,
                _ => {
                    self.cands = None;
                    return Ok(false);
                }
            }
            if let Some(c) = &mut self.cands
                && c.expanded
            {
                c.scroll();
            }
            return Ok(true);
        }
        let page_start = sel / PAGE_SIZE * PAGE_SIZE;
        let next_page = (page_start + PAGE_SIZE < len).then_some(page_start + PAGE_SIZE);
        match (k.kind, digit) {
            (KeyKind::Char | KeyKind::Keypad, Some(d)) => {
                let idx = page_start + d;
                if idx < len {
                    self.choose(idx)?;
                }
            }
            // Left/right move the selection; down
            // expands into the grid, as in the system Zhuyin (docs/spec/keys-and-composition.md §4.3 b-4).
            (KeyKind::Up | KeyKind::Left, _) => c.sel = sel.saturating_sub(1),
            (KeyKind::Right, _) => c.sel = (sel + 1).min(len - 1),
            (KeyKind::Down, _) => {
                c.expanded = true;
                c.top = sel / PAGE_SIZE;
            }
            (KeyKind::Space, _) => c.sel = next_page.unwrap_or(0),
            (KeyKind::Enter, _) => self.choose(sel)?,
            (KeyKind::Esc | KeyKind::Backspace, _) => self.cands = None,
            _ => {
                self.cands = None;
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Key scheme 1's rules 3-8 (docs/spec/keys-and-composition.md §4.1, K12-K17 and K21-K24) for a vertical window that opened under it: the visible range is a whole
    /// page, so `first` stays a multiple of `PAGE_SIZE` and `sel` inside `first..first + PAGE_SIZE`. No key that reaches here closes the window and goes on (rule 8): each is
    /// consumed, and the ones without a row (Backspace, Tab, Right, Left, Home, Delete, a Zhuyin key, Shift+letter) change nothing. Always `Ok(true)`. Under `key_scheme == 1`,
    /// symbol keys (rule 2m) and the 6 `Ctrl+<symbol>` keys (rule 1m) never get here: steps 3 and 7 handle them before `candidate_key_ms` (`Ctrl+\` passes through at rule 1).
    pub(in crate::engine) fn candidate_key_ms(&mut self, k: Key) -> Result<bool, EngineError> {
        let Some(c) = &mut self.cands else { return Ok(false) };
        let (len, sel, first) = (c.list.len(), c.sel, c.first);
        let digit =
            (matches!(k.kind, KeyKind::Char | KeyKind::Keypad) && k.modifiers == 0 && ('1'..='9').contains(&k.ch))
                .then(|| k.ch as usize - '1' as usize);
        if c.expanded {
            let total = len;
            let n = (total - first).min(WIN_EXPAND_PAGE);
            let rel = sel - first;
            let last_first = total.saturating_sub(1) / WIN_EXPAND_PAGE * WIN_EXPAND_PAGE;
            match (k.kind, digit) {
                (KeyKind::Char | KeyKind::Keypad, Some(d)) => {
                    let col = rel / PAGE_SIZE;
                    let idx = first + col * PAGE_SIZE + d;
                    if idx < first + n {
                        self.choose(idx)?;
                    }
                }
                (KeyKind::Down, _) => {
                    c.sel = (sel + 1) % total;
                    c.first = (c.sel / WIN_EXPAND_PAGE) * WIN_EXPAND_PAGE;
                }
                (KeyKind::Up, _) => {
                    c.sel = if sel == 0 { total - 1 } else { sel - 1 };
                    c.first = (c.sel / WIN_EXPAND_PAGE) * WIN_EXPAND_PAGE;
                }
                (KeyKind::Right, _) => {
                    let row = rel % PAGE_SIZE;
                    if sel + PAGE_SIZE < first + n {
                        c.sel = sel + PAGE_SIZE;
                    } else {
                        let next_first = if first + WIN_EXPAND_PAGE < total { first + WIN_EXPAND_PAGE } else { 0 };
                        let next_n = (total - next_first).min(WIN_EXPAND_PAGE);
                        c.sel = next_first + row.min(next_n - 1);
                        c.first = next_first;
                    }
                }
                (KeyKind::Left, _) => {
                    let row = rel % PAGE_SIZE;
                    let col = rel / PAGE_SIZE;
                    if col > 0 {
                        c.sel = sel - PAGE_SIZE;
                    } else {
                        let prev_first = if first >= WIN_EXPAND_PAGE { first - WIN_EXPAND_PAGE } else { last_first };
                        let prev_n = (total - prev_first).min(WIN_EXPAND_PAGE);
                        let last_col = (prev_n - 1) / PAGE_SIZE;
                        c.sel = prev_first + (last_col * PAGE_SIZE + row).min(prev_n - 1);
                        c.first = prev_first;
                    }
                }
                (KeyKind::Space | KeyKind::PageDown, _) => {
                    c.first = if first + WIN_EXPAND_PAGE < total { first + WIN_EXPAND_PAGE } else { 0 };
                    c.sel = c.first;
                }
                (KeyKind::PageUp, _) => {
                    c.first = if first >= WIN_EXPAND_PAGE { first - WIN_EXPAND_PAGE } else { last_first };
                    c.sel = c.first;
                }
                (KeyKind::End, _) => {
                    c.first = last_first;
                    c.sel = total - 1;
                }
                (KeyKind::Enter, _) if k.modifiers & MOD_SHIFT != 0 => self.cands = None,
                (KeyKind::Enter, _) => self.choose(sel)?,
                (KeyKind::Esc, _) => self.cands = None,
                _ => {}
            }
            return Ok(true);
        }
        let last_first = len.saturating_sub(1) / PAGE_SIZE * PAGE_SIZE;
        match (k.kind, digit) {
            (KeyKind::Tab | KeyKind::Right, _) if c.win_expand => {
                if len > PAGE_SIZE {
                    c.expanded = true;
                    c.first = (c.sel / WIN_EXPAND_PAGE) * WIN_EXPAND_PAGE;
                }
            }
            (KeyKind::Char | KeyKind::Keypad, Some(d)) => {
                if first + d < len {
                    self.choose(first + d)?;
                }
            }
            // K16: the next one, across the page; after the last one the first.
            (KeyKind::Down, _) => {
                c.sel = if sel + 1 < len { sel + 1 } else { 0 };
                c.first = c.sel / PAGE_SIZE * PAGE_SIZE;
            }
            // K13: the previous one, across the page; before the first one the last.
            (KeyKind::Up, _) => {
                c.sel = if sel > 0 { sel - 1 } else { len.saturating_sub(1) };
                c.first = c.sel / PAGE_SIZE * PAGE_SIZE;
            }
            // K14: the next page, its first row selected; after the last page the first.
            (KeyKind::Space | KeyKind::PageDown, _) => {
                c.first = if first < last_first { first + PAGE_SIZE } else { 0 };
                c.sel = c.first;
            }
            // K15: the previous page, its first row selected; before the first page the last.
            (KeyKind::PageUp, _) => {
                c.first = if first > 0 { first - PAGE_SIZE } else { last_first };
                c.sel = c.first;
            }
            // K22: the last page, its last row selected.
            (KeyKind::End, _) => {
                c.sel = len.saturating_sub(1);
                c.first = last_first;
            }
            // K23: Shift+Enter closes the window and chooses nothing.
            (KeyKind::Enter, _) if k.modifiers & MOD_SHIFT != 0 => self.cands = None,
            (KeyKind::Enter, _) => self.choose(sel)?,
            (KeyKind::Esc, _) => self.cands = None,
            _ => {}
        }
        Ok(true)
    }
}
