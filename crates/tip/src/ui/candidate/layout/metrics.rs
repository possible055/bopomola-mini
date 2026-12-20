use super::HitRegion;

/// A rectangle in physical screen pixels: `right` and `bottom` are exclusive, like `RECT`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Hard upper bound on any DIB / frame width or height in physical pixels (WIN-W8 §1.2, W8-07).
pub const MAX_FRAME_DIM: i32 = 8192;

/// Win32 `WHEEL_DELTA` (120 units per detent).
pub const WHEEL_DELTA: i32 = 120;

const BORDER: i32 = 1;
const PADDING: i32 = 4;
const ROW: i32 = 32;
const BLOCK_H: i32 = 28;
const BAR_W: i32 = 3;
const BAR_H: i32 = 16;
const BLOCK_RADIUS: i32 = 4;
const WINDOW_RADIUS: i32 = 8;
const FOOTER_DIVIDER_H: i32 = 1;
const FOOTER_H: i32 = 28;
const FOOTER_BTN_W: i32 = 24;
const FOOTER_BTN_H: i32 = 22;
const FOOTER_BTN_GAP: i32 = 2;
const FOOTER_MARGIN_X: i32 = 6;
const SCROLL_RAIL_W: i32 = 8;
const SCROLL_DOT_R: i32 = 2;
const SCROLL_DOT_STEP: i32 = 8;
const NUMBER_X: i32 = 12;
const TEXT_X: i32 = 28;
const TEXT_PAD_RIGHT: i32 = 12;
const EXPAND_COL_GAP: i32 = 4;
const EXPAND_NUMBER_X: i32 = 8;
const EXPAND_TEXT_X: i32 = 24;
const EXPAND_TEXT_PAD_RIGHT: i32 = 8;
const FONT_PX: i32 = 14;
const NUMBER_FONT_PX: i32 = 14;
const HORIZ_CELL_PAD_X: i32 = 8;
const HORIZ_NUM_W: i32 = 16;
const HORIZ_NUM_GAP: i32 = 4;
const HORIZ_CELL_GAP: i32 = 4;
const HORIZ_GRID_MIN_COL_W: i32 = 52;
const MIN_W_100: i64 = 142;
const MIN_W_150: i64 = 215;
const EXPAND_MIN_W_100: i64 = 306;
const EXPAND_MIN_W_150: i64 = 461;
const DPI_100: i64 = 96;
const DPI_150: i64 = 144;

/// Discrete user size presets (`0` 標準 100% / `1` 偏大 115% / `2` 特大 130%) applied as an
/// effective-DPI multiplier over the monitor's physical DPI so every box, margin, font, footer,
/// and hit-test region scales proportionally while preset `0` stays bit-for-bit identical to
/// Microsoft Zhuyin (§4.3).
pub const CANDIDATE_SIZE_SCALE_PCT: [u32; 3] = [100, 115, 130];

/// Highest effective DPI accepted by `Metrics`.
pub(super) const MAX_SANE_DPI: u32 = 768;

/// A DPI the code will lay out for: Windows reports 96 (100%) to a few hundred; anything else is a failed query.
pub fn sane_dpi(dpi: u32) -> u32 {
    if (96..=MAX_SANE_DPI).contains(&dpi) {
        dpi
    } else {
        96
    }
}

/// Computes the effective layout DPI for physical monitor `dpi` and user preset `candidate_size`
/// (`0` standard 100%, `1` large 115%, `2` extra-large 130%; any out-of-range value falls back to `0`).
pub fn effective_dpi(dpi: u32, candidate_size: u8) -> u32 {
    let base = sane_dpi(dpi);
    let pct = CANDIDATE_SIZE_SCALE_PCT.get(usize::from(candidate_size)).copied().unwrap_or(100);
    if pct == 100 {
        return base;
    }
    ((u64::from(base) * u64::from(pct) + 50) / 100).min(u64::from(MAX_SANE_DPI)) as u32
}

/// `px` at 100% scaled to `dpi`, rounded half up: 1 → 2, 4 → 6, 28 → 42, 32 → 48 at 150% (§4.3 150% column).
pub fn scale(px: i32, dpi: u32) -> i32 {
    ((i64::from(px) * i64::from(dpi) + 48) / 96) as i32
}

/// Clamps frame dimensions to `[1..=min(work, MAX_FRAME_DIM)]` (W8-07).
pub fn clamp_frame_dim(dim: i32, work_dim: i32) -> i32 {
    let cap = work_dim.clamp(1, MAX_FRAME_DIM);
    dim.clamp(1, cap)
}

/// The sizes of one window at one DPI.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Metrics {
    pub border: i32,
    pub padding: i32,
    pub row: i32,
    pub block_h: i32,
    pub bar_w: i32,
    pub bar_h: i32,
    pub block_radius: i32,
    pub window_radius: i32,
    pub footer_divider_h: i32,
    pub footer_h: i32,
    pub footer_btn_w: i32,
    pub footer_btn_h: i32,
    pub footer_btn_gap: i32,
    pub footer_margin_x: i32,
    pub scroll_rail_w: i32,
    pub scroll_dot_r: i32,
    pub scroll_dot_step: i32,
    pub number_x: i32,
    pub text_x: i32,
    pub text_pad_right: i32,
    pub expand_col_gap: i32,
    pub expand_number_x: i32,
    pub expand_text_x: i32,
    pub expand_text_pad_right: i32,
    pub font_px: i32,
    pub number_font_px: i32,
    pub min_width: i32,
    pub expand_min_width: i32,
    pub horiz_cell_pad_x: i32,
    pub horiz_num_w: i32,
    pub horiz_num_gap: i32,
    pub horiz_cell_gap: i32,
    pub horiz_grid_min_col_w: i32,
}

impl Metrics {
    pub fn new(dpi: u32) -> Self {
        Self::for_size(dpi, 0)
    }

    pub fn for_size(dpi: u32, candidate_size: u8) -> Self {
        let dpi = effective_dpi(dpi, candidate_size);
        let d = i64::from(dpi);
        let min_width = MIN_W_100 + (d - DPI_100) * (MIN_W_150 - MIN_W_100) / (DPI_150 - DPI_100);
        let expand_min_width =
            EXPAND_MIN_W_100 + (d - DPI_100) * (EXPAND_MIN_W_150 - EXPAND_MIN_W_100) / (DPI_150 - DPI_100);
        Self {
            border: scale(BORDER, dpi),
            padding: scale(PADDING, dpi),
            row: scale(ROW, dpi),
            block_h: scale(BLOCK_H, dpi),
            bar_w: scale(BAR_W, dpi),
            bar_h: scale(BAR_H, dpi),
            block_radius: scale(BLOCK_RADIUS, dpi),
            window_radius: scale(WINDOW_RADIUS, dpi),
            footer_divider_h: scale(FOOTER_DIVIDER_H, dpi),
            footer_h: scale(FOOTER_H, dpi),
            footer_btn_w: scale(FOOTER_BTN_W, dpi),
            footer_btn_h: scale(FOOTER_BTN_H, dpi),
            footer_btn_gap: scale(FOOTER_BTN_GAP, dpi),
            footer_margin_x: scale(FOOTER_MARGIN_X, dpi),
            scroll_rail_w: scale(SCROLL_RAIL_W, dpi),
            scroll_dot_r: scale(SCROLL_DOT_R, dpi).max(1),
            scroll_dot_step: scale(SCROLL_DOT_STEP, dpi),
            number_x: scale(NUMBER_X, dpi),
            text_x: scale(TEXT_X, dpi),
            text_pad_right: scale(TEXT_PAD_RIGHT, dpi),
            expand_col_gap: scale(EXPAND_COL_GAP, dpi),
            expand_number_x: scale(EXPAND_NUMBER_X, dpi),
            expand_text_x: scale(EXPAND_TEXT_X, dpi),
            expand_text_pad_right: scale(EXPAND_TEXT_PAD_RIGHT, dpi),
            font_px: scale(FONT_PX, dpi),
            number_font_px: scale(NUMBER_FONT_PX, dpi),
            min_width: min_width as i32,
            expand_min_width: expand_min_width as i32,
            horiz_cell_pad_x: scale(HORIZ_CELL_PAD_X, dpi),
            horiz_num_w: scale(HORIZ_NUM_W, dpi),
            horiz_num_gap: scale(HORIZ_NUM_GAP, dpi),
            horiz_cell_gap: scale(HORIZ_CELL_GAP, dpi),
            horiz_grid_min_col_w: scale(HORIZ_GRID_MIN_COL_W, dpi),
        }
    }

    /// Height without footer (prediction bars: 294 for 9 rows at 100%, 442 at 150%).
    pub fn height(&self, rows: usize) -> i32 {
        let rows = i32::try_from(rows).unwrap_or(i32::MAX);
        self.border.saturating_mul(2).saturating_add(self.padding).saturating_add(self.row.saturating_mul(rows))
    }

    /// Height with divider + footer bar (§4.3: 323 for 9 rows at 100%, 486 at 150%).
    pub fn height_with_footer(&self, rows: usize) -> i32 {
        self.height(rows).saturating_add(self.footer_divider_h).saturating_add(self.footer_h)
    }

    /// The border and padding on one side of the content.
    pub fn inset(&self) -> i32 {
        self.border.saturating_add(self.padding)
    }

    /// The window's width for a widest candidate `text_w` px wide, in a work area `work_w` px wide:
    /// room for the number column, the text and the right margin, not narrower than `min_width`,
    /// not wider than half the work area (and capped at `MAX_FRAME_DIM`).
    pub fn width(&self, text_w: i32, work_w: i32) -> i32 {
        let natural = self
            .inset()
            .saturating_mul(2)
            .saturating_add(self.text_x)
            .saturating_add(text_w.max(0))
            .saturating_add(self.text_pad_right);
        let cap = (work_w / 2).clamp(1, MAX_FRAME_DIM);
        natural.max(self.min_width).min(cap)
    }

    /// The width left for the text of a vertical 1×9 window `width` wide.
    pub fn text_width(&self, width: i32) -> i32 {
        width
            .saturating_sub(self.inset().saturating_mul(2))
            .saturating_sub(self.text_x)
            .saturating_sub(self.text_pad_right)
            .max(0)
    }

    /// The top of row `i`.
    pub fn row_top(&self, i: usize) -> i32 {
        let i = i32::try_from(i).unwrap_or(i32::MAX);
        self.inset().saturating_add(self.row.saturating_mul(i))
    }

    /// The selection block of row `i` in a vertical 1×9 window `width` wide.
    pub fn block(&self, i: usize, width: i32) -> Rect {
        let top = self.row_top(i).saturating_add((self.row - self.block_h) / 2);
        Rect {
            left: self.inset(),
            top,
            right: width.saturating_sub(self.inset()),
            bottom: top.saturating_add(self.block_h),
        }
    }

    /// The height of a horizontal single-row bar: symmetric inset on top and bottom around `block_h`.
    pub fn horiz_height(&self) -> i32 {
        self.inset().saturating_mul(2).saturating_add(self.block_h)
    }

    /// Compact square size for the `"英"` / `"注"` mode hint popup at this DPI (`28 x 28` at 100%).
    pub fn mode_hint_size(&self) -> (i32, i32) {
        let side = self.block_h.clamp(1, MAX_FRAME_DIM);
        (side, side)
    }
}

/// Geometry of a single cell in a horizontal prediction bar (`candidate_vertical == 0`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HorizCell {
    pub block: Rect,
    /// Client X of the label (`⇥` on cell 0 when passive, `1`–`9` on every cell when entered), or `None` for unlabelled passive cells.
    pub label_x: Option<i32>,
    /// Client X where the candidate text begins.
    pub text_x: i32,
    /// Maximum width reserved for the candidate text.
    pub text_w: i32,
}

/// Geometry of one rendered candidate cell across any of the 4 candidate window geometries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GridCell {
    pub block: Rect,
    pub label_x: Option<i32>,
    pub label_w: i32,
    pub label_digit: u8,
    pub text_x: i32,
    pub text_w: i32,
    pub text_top: i32,
    pub text_h: i32,
}

/// Geometry of the footer or inline control strip.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ControlsLayout {
    pub divider: Option<Rect>,
    pub prev: Option<(Rect, bool)>,
    pub next: Option<(Rect, bool)>,
    pub expand: Option<Rect>,
    pub settings: Option<Rect>,
    pub arrows_vertical: bool,
}

/// Right-side multi-page scroll dots indicator geometry.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ScrollDotsLayout {
    /// `(center_x, center_y, radius, is_active)` for each dot (empty when single-page).
    pub dots: Vec<(i32, i32, i32, bool)>,
}

/// Full layout output for any of the 4 candidate window modes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CandLayout {
    pub width: i32,
    pub height: i32,
    pub cells: Vec<GridCell>,
    pub controls: ControlsLayout,
    pub scroll: ScrollDotsLayout,
    pub regions: Vec<HitRegion>,
}
