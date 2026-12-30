use super::pages::{KEYPAD, Page, ROWS, SLOTS};
use crate::input::keys::{self, KIND_CHAR, Mods};
use crate::ui::candlayout::{Rect, scale, wheel_step};

/// Left edge of each key row in quarters of a key: the stagger of a keyboard.
const ROW_OFFSET_QUARTERS: [i32; ROWS.len()] = [0, 2, 3, 5];

// In DIPs.
const PAD: i32 = 8;
const TITLE_H: i32 = 30;
const BUTTON: i32 = 24;
const TAB_H: i32 = 28;
const TAB_GAP: i32 = 4;
const SECTION_GAP: i32 = 6;
const CELL: i32 = 34;
const CELL_GAP: i32 = 2;
const HINT_H: i32 = 20;

/// What a key does while the keypad is open.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KeypadKey {
    Left,
    Right,
    Up,
    Down,
    PrevTab,
    NextTab,
    PrevPage,
    NextPage,
    Pin,
    /// Types the symbol of this slot.
    Slot(usize),
    /// Types the highlighted symbol.
    Enter,
    Close,
}

impl KeypadKey {
    /// `None`: the key is not the keypad's. A character key types the same symbol with and without Shift.
    pub fn of(vk: u32, mods: Mods) -> Option<Self> {
        if mods.ctrl || mods.alt || mods.win {
            return None;
        }
        let key = keys::map_key(vk, Mods::default(), false).filter(|k| k.kind == KIND_CHAR);
        if let Some(cap) = key.and_then(|k| char::from_u32(k.ch)) {
            let cap = cap.to_ascii_uppercase();
            let slot = ROWS.iter().flat_map(|row| row.chars()).position(|c| c == cap);
            return if cap == '`' { Some(Self::Pin) } else { slot.map(Self::Slot) };
        }
        match vk {
            0x09 if mods.shift => Some(Self::PrevTab),
            _ if mods.shift => None,
            0x09 => Some(Self::NextTab),
            0x0D => Some(Self::Enter),
            0x1B => Some(Self::Close),
            0x20 | 0x22 => Some(Self::NextPage),
            0x21 => Some(Self::PrevPage),
            0x25 => Some(Self::Left),
            0x26 => Some(Self::Up),
            0x27 => Some(Self::Right),
            0x28 => Some(Self::Down),
            _ => None,
        }
    }
}

/// What the keypad shows.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Nav {
    pub tab: usize,
    pub page: usize,
    /// The highlighted slot, the one Enter types.
    pub sel: usize,
    /// A symbol typed with a key leaves the keypad open, as a click always does.
    pub pinned: bool,
}

/// The first slot of a key row and how many it has.
fn row_span(row: usize) -> (usize, usize) {
    (ROWS[..row].iter().map(|r| r.len()).sum(), ROWS[row].len())
}

/// The row of a slot and the left edge of its key, in quarters of a key.
fn slot_place(slot: usize) -> (usize, i32) {
    let row = (0..ROWS.len()).rev().find(|&r| row_span(r).0 <= slot).unwrap_or(0);
    (row, ROW_OFFSET_QUARTERS[row] + 4 * (slot - row_span(row).0) as i32)
}

impl Nav {
    pub fn page(&self) -> &'static Page {
        &KEYPAD[self.tab].pages[self.page]
    }

    pub fn symbol(&self) -> Option<char> {
        self.page()[self.sel]
    }

    pub fn turn_to(&mut self, tab: usize, page: usize) {
        (self.tab, self.page) = (tab, page);
        self.sel = self.page().iter().position(Option::is_some).unwrap_or(0);
    }

    /// Applies a key that only changes what is shown; whether it did.
    pub fn apply(&mut self, key: KeypadKey) -> bool {
        let before = *self;
        let page = self.page();
        let (tabs, pages) = (KEYPAD.len(), KEYPAD[self.tab].pages.len());
        let row_nearest = |row: usize| {
            let (first, len) = row_span(row);
            let x = slot_place(before.sel).1;
            (first..first + len).filter(|&i| page[i].is_some()).min_by_key(|&i| (slot_place(i).1 - x).abs())
        };
        let to = match key {
            KeypadKey::Left => (1..SLOTS).map(|n| (self.sel + SLOTS - n) % SLOTS).find(|&i| page[i].is_some()),
            KeypadKey::Right => (1..SLOTS).map(|n| (self.sel + n) % SLOTS).find(|&i| page[i].is_some()),
            KeypadKey::Up => (0..slot_place(self.sel).0).rev().find_map(row_nearest),
            KeypadKey::Down => (slot_place(self.sel).0 + 1..ROWS.len()).find_map(row_nearest),
            KeypadKey::NextTab => {
                self.turn_to((self.tab + 1) % tabs, 0);
                None
            }
            KeypadKey::PrevTab => {
                self.turn_to((self.tab + tabs - 1) % tabs, 0);
                None
            }
            KeypadKey::NextPage if pages > 1 => {
                self.turn_to(self.tab, (self.page + 1) % pages);
                None
            }
            KeypadKey::PrevPage if pages > 1 => {
                self.turn_to(self.tab, (self.page + pages - 1) % pages);
                None
            }
            KeypadKey::Pin => {
                self.pinned = !self.pinned;
                None
            }
            _ => None,
        };
        self.sel = to.unwrap_or(self.sel);
        *self != before
    }

    /// Applies one wheel message, stopping at the first and the last page. Returns the next accumulator and whether the page changed.
    pub fn wheel(&mut self, accum: i32, delta: i16) -> (i32, bool) {
        let (accum, step) = wheel_step(accum, delta);
        let last = KEYPAD[self.tab].pages.len() - 1;
        let page = match step {
            Some(1) => (self.page + 1).min(last),
            Some(_) => self.page.saturating_sub(1),
            None => self.page,
        };
        let changed = page != self.page;
        if changed {
            self.turn_to(self.tab, page);
        }
        (accum, changed)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Hit {
    TitleBar,
    Pin,
    Close,
    Tab(usize),
    /// A slot of the page; it may have no symbol.
    Cell(usize),
}

/// The pixel geometry at one DPI.
pub struct Geometry {
    pub w: i32,
    pub h: i32,
    pub dpi: u32,
    pub title_bar: Rect,
    pub title: Rect,
    pub pin: Rect,
    pub close: Rect,
    pub tabs: Vec<Rect>,
    pub cells: Vec<Rect>,
    pub hint: Rect,
}

impl Geometry {
    pub fn new(dpi: u32) -> Self {
        let s = |dip: i32| scale(dip, dpi);
        let border = s(1).max(1);
        let (pad, button, cell, gap) = (s(PAD), s(BUTTON), s(CELL), s(CELL_GAP));
        let row_left = |row: usize| s(ROW_OFFSET_QUARTERS[row] * (CELL + CELL_GAP) / 4);
        let grid_w =
            (0..ROWS.len()).map(|r| row_left(r) + ROWS[r].len() as i32 * (cell + gap) - gap).max().unwrap_or(0);
        let left = border + pad;
        let right = left + grid_w;

        let title_bottom = border + s(TITLE_H);
        let button_top = border + (s(TITLE_H) - button) / 2;
        let close = Rect { left: right - button, top: button_top, right, bottom: button_top + button };
        let pin = Rect { left: close.left - pad / 2 - button, right: close.left - pad / 2, ..close };

        let tab_top = title_bottom + 1 + s(SECTION_GAP);
        let tab_bottom = tab_top + s(TAB_H);
        let tab_gap = s(TAB_GAP);
        // Cut from the whole width, so that rounding leaves no gap at the right.
        let tab_edge = |i: usize| left + (grid_w + tab_gap) * i as i32 / KEYPAD.len() as i32;
        let tabs = (0..KEYPAD.len())
            .map(|i| Rect { left: tab_edge(i), top: tab_top, right: tab_edge(i + 1) - tab_gap, bottom: tab_bottom })
            .collect();

        let grid_top = tab_bottom + s(SECTION_GAP);
        let cells = (0..SLOTS)
            .map(|slot| {
                let row = slot_place(slot).0;
                let left = left + row_left(row) + (slot - row_span(row).0) as i32 * (cell + gap);
                let top = grid_top + row as i32 * (cell + gap);
                Rect { left, top, right: left + cell, bottom: top + cell }
            })
            .collect();
        let hint_top = grid_top + ROWS.len() as i32 * (cell + gap) - gap;
        let hint = Rect { left, top: hint_top, right, bottom: hint_top + s(HINT_H) };

        Self {
            w: right + pad + border,
            h: hint.bottom + pad / 2 + border,
            dpi,
            title_bar: Rect { left: border, top: border, right: pin.left, bottom: title_bottom },
            title: Rect { left, top: border, right: pin.left - pad / 2, bottom: title_bottom },
            pin,
            close,
            tabs,
            cells,
            hint,
        }
    }

    pub fn hit(&self, x: i32, y: i32) -> Option<Hit> {
        let at = |r: &Rect| x >= r.left && x < r.right && y >= r.top && y < r.bottom;
        if at(&self.close) {
            Some(Hit::Close)
        } else if at(&self.pin) {
            Some(Hit::Pin)
        } else if at(&self.title_bar) {
            Some(Hit::TitleBar)
        } else if let Some(tab) = self.tabs.iter().position(at) {
            Some(Hit::Tab(tab))
        } else {
            self.cells.iter().position(at).map(Hit::Cell)
        }
    }
}

/// Moves a `w` x `h` window into `work`.
pub fn clamp(x: i32, y: i32, w: i32, h: i32, work: Rect) -> (i32, i32) {
    let to = |v: i32, size: i32, low: i32, high: i32| v.min(high.saturating_sub(size)).max(low);
    (to(x, w, work.left, work.right), to(y, h, work.top, work.bottom))
}
