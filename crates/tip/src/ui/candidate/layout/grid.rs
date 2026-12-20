use super::controls::{build_footer_controls, build_regions, build_scroll_dots};
use super::metrics::{
    clamp_frame_dim, CandLayout, ControlsLayout, GridCell, HorizCell, Metrics, Rect, ScrollDotsLayout, MAX_FRAME_DIM,
};
use super::FooterSpec;

/// Vertical 1×9 candidate window with footer bar & multi-page scroll dots (§4.3: 142×323 at 100%, 215×486 at 150%).
pub fn layout_vertical_cand(
    m: &Metrics,
    count: usize,
    widest_text_w: i32,
    footer: FooterSpec,
    work_w: i32,
    work_h: i32,
) -> CandLayout {
    let count = count.min(9);
    let rail = if footer.multi_page { m.scroll_rail_w } else { 0 };
    let width = clamp_frame_dim(m.width(widest_text_w.saturating_add(rail), work_w), work_w);
    let height = clamp_frame_dim(m.height_with_footer(count), work_h);
    let right_limit = width.saturating_sub(m.inset()).saturating_sub(rail);
    let mut cells = Vec::with_capacity(count);
    for i in 0..count {
        let mut block = m.block(i, width);
        block.right = block.right.min(right_limit).max(block.left);
        let text_w =
            block.right.saturating_sub(block.left).saturating_sub(m.text_x).saturating_sub(m.text_pad_right).max(0);
        cells.push(GridCell {
            block,
            label_x: Some(block.left.saturating_add(m.number_x)),
            label_w: m.text_x.saturating_sub(m.number_x).max(0),
            label_digit: (i + 1) as u8,
            text_x: block.left.saturating_add(m.text_x),
            text_w,
            text_top: m.row_top(i),
            text_h: m.row,
        });
    }
    let divider_y = m.inset().saturating_add(m.row.saturating_mul(count as i32));
    let controls = build_footer_controls(m, width, divider_y, footer);
    let scroll = build_scroll_dots(m, width, m.inset(), divider_y, footer);
    let regions = build_regions(&cells, &controls);
    CandLayout { width, height, cells, controls, scroll, regions }
}

/// Vertical 3×9 expanded candidate window (column-major, up to 27 items, §4.3: 306×323 at 100%, 461×486 at 150%).
pub fn layout_vertical_expand(
    m: &Metrics,
    count: usize,
    selected: Option<usize>,
    widest_text_w: i32,
    footer: FooterSpec,
    work_w: i32,
    work_h: i32,
) -> CandLayout {
    let count = count.min(27);
    let cols = 3usize;
    let rows = count.clamp(1, 9);
    let rail = if footer.multi_page { m.scroll_rail_w } else { 0 };
    let max_win_w = (i64::from(work_w.max(1)) * 3 / 4).max(1).min(i64::from(MAX_FRAME_DIM)) as i32;
    let natural_col_w = m.expand_text_x.saturating_add(widest_text_w.max(0)).saturating_add(m.expand_text_pad_right);
    let natural_w = m
        .inset()
        .saturating_mul(2)
        .saturating_add(rail)
        .saturating_add(natural_col_w.saturating_mul(cols as i32))
        .saturating_add(m.expand_col_gap.saturating_mul((cols - 1) as i32));
    let width = clamp_frame_dim(natural_w.max(m.expand_min_width).min(max_win_w), work_w);
    let height = clamp_frame_dim(m.height_with_footer(rows), work_h);

    let avail = width
        .saturating_sub(m.inset().saturating_mul(2))
        .saturating_sub(rail)
        .saturating_sub(m.expand_col_gap.saturating_mul((cols - 1) as i32))
        .max(cols as i32);
    let col_w = avail / (cols as i32);
    let active_col = selected.map_or(0, |s| s / 9);

    let mut cells = Vec::with_capacity(count);
    for i in 0..count {
        let col = i / 9;
        let row = i % 9;
        let left = m.inset().saturating_add((col as i32).saturating_mul(col_w.saturating_add(m.expand_col_gap)));
        let top = m.row_top(row).saturating_add((m.row - m.block_h) / 2);
        let block = Rect { left, top, right: left.saturating_add(col_w), bottom: top.saturating_add(m.block_h) };
        let show_num = col == active_col;
        let text_w = col_w.saturating_sub(m.expand_text_x).saturating_sub(m.expand_text_pad_right).max(0);
        cells.push(GridCell {
            block,
            label_x: show_num.then(|| left.saturating_add(m.expand_number_x)),
            label_w: m.expand_text_x.saturating_sub(m.expand_number_x).max(0),
            label_digit: (row + 1) as u8,
            text_x: left.saturating_add(m.expand_text_x),
            text_w,
            text_top: m.row_top(row),
            text_h: m.row,
        });
    }
    let divider_y = m.inset().saturating_add(m.row.saturating_mul(rows as i32));
    let controls = build_footer_controls(m, width, divider_y, footer);
    let scroll = build_scroll_dots(m, width, m.inset(), divider_y, footer);
    let regions = build_regions(&cells, &controls);
    CandLayout { width, height, cells, controls, scroll, regions }
}

/// Horizontal 1×9 candidate window (1–9 cells in a row + right-side ◀▶, optional ▼ expand, optional settings gear).
pub fn layout_horizontal_cand(
    m: &Metrics,
    text_widths: &[i32],
    footer: FooterSpec,
    work_w: i32,
    work_h: i32,
) -> CandLayout {
    let count = text_widths.len().min(9);
    let height = clamp_frame_dim(m.horiz_height(), work_h);
    let inset = m.inset();
    let max_win_w = (i64::from(work_w.max(1)) * 3 / 4).max(1).min(i64::from(MAX_FRAME_DIM)) as i32;

    let show_nav = footer.multi_page;
    let btn_count: i32 =
        (if show_nav { 2 } else { 0 }) + i32::from(footer.can_expand) + i32::from(footer.show_settings);
    let controls_w = if btn_count > 0 {
        m.horiz_cell_gap
            .saturating_add(m.footer_divider_h)
            .saturating_add(m.horiz_cell_gap)
            .saturating_add(m.footer_btn_w.saturating_mul(btn_count))
            .saturating_add(m.footer_btn_gap.saturating_mul(btn_count.saturating_sub(1)))
    } else {
        0
    };

    let cell_work_w = max_win_w.saturating_sub(controls_w).max(1);
    let (_, _, hcells) = layout_horizontal_bounded(m, &text_widths[..count], true, cell_work_w);

    let cells_right = hcells.last().map_or(inset, |c| c.block.right);
    let raw_w = cells_right.saturating_add(controls_w).saturating_add(inset);
    let width = clamp_frame_dim(raw_w, work_w);

    let cells: Vec<GridCell> = hcells
        .iter()
        .enumerate()
        .map(|(i, hc)| GridCell {
            block: hc.block,
            label_x: hc.label_x,
            label_w: m.horiz_num_w,
            label_digit: (i + 1) as u8,
            text_x: hc.text_x,
            text_w: hc.text_w,
            text_top: hc.block.top,
            text_h: m.block_h,
        })
        .collect();

    let mut controls = ControlsLayout { arrows_vertical: false, ..Default::default() };
    if btn_count > 0 {
        let div_x = cells_right.saturating_add(m.horiz_cell_gap);
        controls.divider = Some(Rect {
            left: div_x,
            top: inset,
            right: div_x.saturating_add(m.footer_divider_h),
            bottom: height.saturating_sub(inset),
        });
        let btn_top = inset.saturating_add((m.block_h.saturating_sub(m.footer_btn_h)) / 2);
        let btn_bottom = btn_top.saturating_add(m.footer_btn_h);
        let mut bx = div_x.saturating_add(m.footer_divider_h).saturating_add(m.horiz_cell_gap);
        if show_nav {
            let p = Rect { left: bx, top: btn_top, right: bx.saturating_add(m.footer_btn_w), bottom: btn_bottom };
            bx = p.right.saturating_add(m.footer_btn_gap);
            let n = Rect { left: bx, top: btn_top, right: bx.saturating_add(m.footer_btn_w), bottom: btn_bottom };
            bx = n.right.saturating_add(m.footer_btn_gap);
            controls.prev = Some((p, true));
            controls.next = Some((n, true));
        }
        if footer.can_expand {
            let e = Rect { left: bx, top: btn_top, right: bx.saturating_add(m.footer_btn_w), bottom: btn_bottom };
            bx = e.right.saturating_add(m.footer_btn_gap);
            controls.expand = Some(e);
        }
        if footer.show_settings {
            let s = Rect { left: bx, top: btn_top, right: bx.saturating_add(m.footer_btn_w), bottom: btn_bottom };
            controls.settings = Some(s);
        }
    }

    let regions = build_regions(&cells, &controls);
    CandLayout { width, height, cells, controls, scroll: ScrollDotsLayout::default(), regions }
}

/// Horizontal 5×9 expanded candidate grid (row-major, up to 45 items + bottom footer bar with ◀▶ & gear + scroll dots).
pub fn layout_horizontal_expand(
    m: &Metrics,
    text_widths: &[i32],
    selected: Option<usize>,
    footer: FooterSpec,
    work_w: i32,
    work_h: i32,
) -> CandLayout {
    let count = text_widths.len().min(45);
    let cols = 9usize;
    let rows = count.div_ceil(cols).clamp(1, 5);
    let rail = if footer.multi_page { m.scroll_rail_w } else { 0 };
    let max_win_w = (i64::from(work_w.max(1)) * 3 / 4).max(1).min(i64::from(MAX_FRAME_DIM)) as i32;

    let widest = text_widths.iter().take(count).copied().map(|w| w.max(0)).max().unwrap_or(0);
    let label_room = m.horiz_num_w.saturating_add(m.horiz_num_gap);
    let overhead = m.horiz_cell_pad_x.saturating_mul(2).saturating_add(label_room);
    let natural_col_w = overhead.saturating_add(widest).max(m.horiz_grid_min_col_w);
    let gaps = m.horiz_cell_gap.saturating_mul((cols - 1) as i32);
    let natural_w = m
        .inset()
        .saturating_mul(2)
        .saturating_add(rail)
        .saturating_add(gaps)
        .saturating_add(natural_col_w.saturating_mul(cols as i32));
    let width = clamp_frame_dim(natural_w.min(max_win_w), work_w);
    let height = clamp_frame_dim(m.height_with_footer(rows), work_h);

    let avail =
        width.saturating_sub(m.inset().saturating_mul(2)).saturating_sub(rail).saturating_sub(gaps).max(cols as i32);
    let col_w = avail / (cols as i32);
    let active_row = selected.map_or(0, |s| s / 9);

    let mut cells = Vec::with_capacity(count);
    for i in 0..count {
        let row = i / 9;
        let col = i % 9;
        let left = m.inset().saturating_add((col as i32).saturating_mul(col_w.saturating_add(m.horiz_cell_gap)));
        let top = m.row_top(row).saturating_add((m.row - m.block_h) / 2);
        let block = Rect { left, top, right: left.saturating_add(col_w), bottom: top.saturating_add(m.block_h) };
        let show_num = row == active_row;
        let text_x = left.saturating_add(m.horiz_cell_pad_x).saturating_add(label_room);
        let text_w = col_w.saturating_sub(overhead).max(0);
        cells.push(GridCell {
            block,
            label_x: show_num.then(|| left.saturating_add(m.horiz_cell_pad_x)),
            label_w: m.horiz_num_w,
            label_digit: (col + 1) as u8,
            text_x,
            text_w,
            text_top: m.row_top(row),
            text_h: m.row,
        });
    }
    let divider_y = m.inset().saturating_add(m.row.saturating_mul(rows as i32));
    let controls = build_footer_controls(m, width, divider_y, footer);
    let scroll = build_scroll_dots(m, width, m.inset(), divider_y, footer);
    let regions = build_regions(&cells, &controls);
    CandLayout { width, height, cells, controls, scroll, regions }
}

/// Computes `(width, height, cell_blocks)` for a vertical prediction row (`Mode::VerticalPred`, WIN-W2 preserved).
pub fn layout_vertical(m: &Metrics, count: usize, widest_text_w: i32, work_w: i32) -> (i32, i32, Vec<Rect>) {
    let width = clamp_frame_dim(m.width(widest_text_w, work_w), work_w);
    let height = m.height(count).clamp(1, MAX_FRAME_DIM);
    let cells = (0..count).map(|i| m.block(i, width)).collect();
    (width, height, cells)
}

/// Computes `(width, height, cells)` for a horizontal prediction bar (`Mode::HorizontalPred`, WIN-W2 preserved).
/// Passive mode (`entered == false`) reserves label room ONLY on cell 0 (`⇥`); entered mode (`entered == true`)
/// reserves label room (`1`–`9`) on every cell. Total width is bounded by `min(max(1, work_w * 3 / 4), MAX_FRAME_DIM)`.
pub fn layout_horizontal(m: &Metrics, text_widths: &[i32], entered: bool, work_w: i32) -> (i32, i32, Vec<HorizCell>) {
    let max_win_w = (i64::from(work_w.max(1)) * 3 / 4).max(1).min(i64::from(MAX_FRAME_DIM)) as i32;
    layout_horizontal_bounded(m, text_widths, entered, max_win_w)
}

fn layout_horizontal_bounded(
    m: &Metrics,
    text_widths: &[i32],
    entered: bool,
    max_win_w: i32,
) -> (i32, i32, Vec<HorizCell>) {
    let height = m.horiz_height().clamp(1, MAX_FRAME_DIM);
    let count = text_widths.len();
    if count == 0 {
        return (m.min_width.min(max_win_w.max(1)).clamp(1, MAX_FRAME_DIM), height, Vec::new());
    }
    let inset = m.inset();
    let gaps = i32::try_from(count.saturating_sub(1)).unwrap_or(i32::MAX);
    let avail_cells =
        max_win_w.saturating_sub(inset.saturating_mul(2)).saturating_sub(m.horiz_cell_gap.saturating_mul(gaps)).max(0);

    let label_room = m.horiz_num_w.saturating_add(m.horiz_num_gap);
    let cell_overhead = |i: usize| -> i32 {
        let base = m.horiz_cell_pad_x.saturating_mul(2);
        if i == 0 || entered {
            base.saturating_add(label_room)
        } else {
            base
        }
    };
    let total_overhead: i64 = (0..count).map(|i| i64::from(cell_overhead(i))).sum();
    let text_budget = i64::from(avail_cells).saturating_sub(total_overhead).max(0);
    let clamped_tw: Vec<i32> = text_widths.iter().map(|&w| w.max(0)).collect();
    let total_tw: i64 = clamped_tw.iter().map(|&w| i64::from(w)).sum();

    // Water-filling cap when total text exceeds budget so short candidates stay untruncated.
    let cap: i32 = if total_tw <= text_budget {
        i32::MAX
    } else {
        let mut lo = 0i32;
        let mut hi = clamped_tw.iter().copied().max().unwrap_or(0);
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            let sum: i64 = clamped_tw.iter().map(|&w| i64::from(w.min(mid))).sum();
            if sum <= text_budget {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    };

    let mut cells = Vec::with_capacity(count);
    let mut x = inset;
    let top = inset;
    let bottom = inset.saturating_add(m.block_h);
    for (i, &raw_tw) in clamped_tw.iter().enumerate() {
        let has_label = i == 0 || entered;
        let text_w = raw_tw.min(cap);
        let overhead = cell_overhead(i);
        let cell_w = overhead.saturating_add(text_w);
        let label_x = has_label.then(|| x.saturating_add(m.horiz_cell_pad_x));
        let text_x = x.saturating_add(m.horiz_cell_pad_x).saturating_add(if has_label { label_room } else { 0 });
        cells.push(HorizCell {
            block: Rect { left: x, top, right: x.saturating_add(cell_w), bottom },
            label_x,
            text_x,
            text_w,
        });
        x = x.saturating_add(cell_w).saturating_add(m.horiz_cell_gap);
    }
    let width =
        cells.last().map_or(inset.saturating_mul(2), |c| c.block.right.saturating_add(inset)).clamp(1, MAX_FRAME_DIM);
    (width, height, cells)
}
