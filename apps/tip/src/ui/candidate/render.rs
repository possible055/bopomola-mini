use super::layout::{self, CandLayout, FooterSpec, HitRegion, HitTarget, Metrics, Mode, Rect, MAX_FRAME_DIM};
use crate::guard;
use crate::ui::gfx::{self, color, origin, rect_f, rounded, Frame};
use crate::MAX_VISIBLE_ROWS;
use std::cell::RefCell;
use std::sync::Once;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;
use windows::Win32::Graphics::Direct2D::{
    ID2D1DCRenderTarget, ID2D1Factory, ID2D1SolidColorBrush, ID2D1StrokeStyle, D2D1_DRAW_TEXT_OPTIONS,
    D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_ELLIPSE, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
use windows::Win32::Graphics::DirectWrite::{
    IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_METRICS,
    DWRITE_TRIMMING, DWRITE_TRIMMING_GRANULARITY_CHARACTER, DWRITE_WORD_WRAPPING_NO_WRAP,
};

/// Single UTF-16 digit shortcut label (`'1'`..`'9'`) for candidate index `0..9`,
/// or `None` for `idx >= 9` so indices beyond 9 never overflow ASCII into `':'`..`'K'`.
pub(crate) fn candidate_digit_label(idx: usize) -> Option<[u16; 1]> {
    (idx < MAX_VISIBLE_ROWS).then(|| [u16::from(b'1') + idx as u16])
}

/// Bounds a single-column candidate list to at most `MAX_VISIBLE_ROWS` rows and clamps `selected` into `0..count`.
pub(crate) fn visible_bounds(len: usize, selected: usize) -> Option<(usize, usize)> {
    let count = len.min(MAX_VISIBLE_ROWS);
    if count == 0 {
        return None;
    }
    Some((count, selected.min(count - 1)))
}

const TRIM: DWRITE_TRIMMING =
    DWRITE_TRIMMING { granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER, delimiter: 0, delimiterCount: 0 };

/// 24-bit neutral-grey palette of Microsoft Zhuyin measured in §4.3, plus §4.3 footer divider colours (`#EFEBEF` light / `#393C39` dark).
struct Theme {
    window: u32,
    border: u32,
    selected: u32,
    hover: u32,
    bar: u32,
    text: u32,
    number: u32,
    number_selected: u32,
    divider: u32,
    icon: u32,
    icon_disabled: u32,
    dot_inactive: u32,
}

const LIGHT: Theme = Theme {
    window: 0xF9F9F9,
    border: 0xEAEAEA,
    selected: 0xF0F0F0,
    hover: 0xF3F3F3,
    bar: 0x0067C0,
    text: 0x1A1A1A,
    number: 0x5F5F5F,
    number_selected: 0x5B5B5B,
    divider: 0xEFEBEF,
    icon: 0x5F5F5F,
    icon_disabled: 0xBFBFBF,
    dot_inactive: 0xC8C8C8,
};

const DARK: Theme = Theme {
    window: 0x2C2C2C,
    border: 0x1F1F1F,
    selected: 0x383838,
    hover: 0x333333,
    bar: 0x4CC2FF,
    text: 0xFFFFFF,
    number: 0xCFCFCF,
    number_selected: 0xD2D2D2,
    divider: 0x393C39,
    icon: 0xCFCFCF,
    icon_disabled: 0x626262,
    dot_inactive: 0x606060,
};

static PREWARM: Once = Once::new();

/// Started by the first key the TIP eats (once per process, on a background thread). That key went through a connection to the host, so
/// `client::attempted()` is already true and the DLL never unloads (`dll.rs`): the thread cannot outlive the module. Do not call this from a
/// path that runs before a connection was attempted (for example `ActivateEx`).
pub fn prewarm() {
    PREWARM.call_once(|| {
        let _ = std::thread::Builder::new().name("shanjie-cand-warm".into()).spawn(|| {
            guard::run((), warm, || ());
        });
    });
}

fn warm() {
    const SAMPLE: [u16; 5] = [0x7684, 0x4E00, 0x662F, 0x6E2C, 0x8A66];
    let Some((_, dw)) = gfx::factories() else { return };
    let Some(f) = format(&dw, 16) else { return };
    if let Some(l) = layout_text(&dw, &SAMPLE, &f, 1000, 100) {
        let mut tm = DWRITE_TEXT_METRICS::default();
        // SAFETY: live layout and valid out pointer.
        let _ = unsafe { l.GetMetrics(&mut tm) };
    }
}

/// The two text formats of one size pair, made once per UI thread and reused by every update (a format holds no text).
struct Formats {
    text_px: i32,
    number_px: i32,
    text: IDWriteTextFormat,
    number: IDWriteTextFormat,
}

thread_local! {
    static FORMATS: RefCell<Option<Formats>> = const { RefCell::new(None) };
}

fn formats(dw: &IDWriteFactory, m: &Metrics) -> Option<(IDWriteTextFormat, IDWriteTextFormat)> {
    FORMATS.with(|c| {
        let mut c = c.borrow_mut();
        let fresh = c.as_ref().is_none_or(|f| f.text_px != m.font_px || f.number_px != m.number_font_px);
        if fresh {
            *c = Some(Formats {
                text_px: m.font_px,
                number_px: m.number_font_px,
                text: format(dw, m.font_px)?,
                number: format(dw, m.number_font_px)?,
            });
        }
        c.as_ref().map(|f| (f.text.clone(), f.number.clone()))
    })
}

fn format(dw: &IDWriteFactory, px: i32) -> Option<IDWriteTextFormat> {
    // SAFETY: plain DirectWrite calls with live arguments.
    unsafe {
        let f = dw
            .CreateTextFormat(
                gfx::FONT,
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                px.max(1) as f32,
                gfx::LOCALE,
            )
            .ok()?;
        f.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP).ok()?;
        f.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING).ok()?;
        f.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER).ok()?;
        let sign = dw.CreateEllipsisTrimmingSign(&f).ok()?;
        f.SetTrimming(&TRIM, &sign).ok()?;
        Some(f)
    }
}

fn layout_text(
    dw: &IDWriteFactory,
    text: &[u16],
    f: &IDWriteTextFormat,
    max_w: i32,
    max_h: i32,
) -> Option<IDWriteTextLayout> {
    // SAFETY: plain call with live arguments.
    unsafe { dw.CreateTextLayout(text, f, max_w.max(0) as f32, max_h.max(0) as f32).ok() }
}

/// U+21E5 RIGHTWARDS ARROW TO BAR (`⇥`), drawn in slot 0 of a passive prediction row (docs/spec/prediction.md §8).
const TAB_GLYPH: [u16; 1] = [0x21E5];

fn measure_width(l: &IDWriteTextLayout) -> Option<i32> {
    let mut tm = DWRITE_TEXT_METRICS::default();
    // SAFETY: live layout and valid out pointer.
    unsafe { l.GetMetrics(&mut tm) }.ok()?;
    Some(tm.widthIncludingTrailingWhitespace.ceil() as i32)
}

#[derive(Clone, Copy)]
enum ChevronDir {
    Up,
    Down,
    Left,
    Right,
}

/// Draws a DPI-scaled crisp vector chevron (`▲▼◀▶`) centred inside `r`.
///
/// # Safety
/// `rt` is inside an active `BeginDraw`..`EndDraw` block and `brush` belongs to `rt`.
unsafe fn draw_chevron(rt: &ID2D1DCRenderTarget, brush: &ID2D1SolidColorBrush, r: Rect, dir: ChevronDir, stroke: f32) {
    let cx = (r.left + r.right) as f32 * 0.5;
    let cy = (r.top + r.bottom) as f32 * 0.5;
    let half = ((r.right - r.left).min(r.bottom - r.top) as f32 * 0.20).max(2.5);
    let (p0, tip, p1) = match dir {
        ChevronDir::Up => ((cx - half, cy + half * 0.55), (cx, cy - half * 0.55), (cx + half, cy + half * 0.55)),
        ChevronDir::Down => ((cx - half, cy - half * 0.55), (cx, cy + half * 0.55), (cx + half, cy - half * 0.55)),
        ChevronDir::Left => ((cx + half * 0.55, cy - half), (cx - half * 0.55, cy), (cx + half * 0.55, cy + half)),
        ChevronDir::Right => ((cx - half * 0.55, cy - half), (cx + half * 0.55, cy), (cx - half * 0.55, cy + half)),
    };
    // SAFETY: caller contract.
    unsafe {
        rt.DrawLine(origin(p0.0, p0.1), origin(tip.0, tip.1), brush, stroke, None::<&ID2D1StrokeStyle>);
        rt.DrawLine(origin(tip.0, tip.1), origin(p1.0, p1.1), brush, stroke, None::<&ID2D1StrokeStyle>);
    }
}

/// Draws a crisp DPI-scaled expand icon (3 vertical column bars for vertical expand; downward chevron for horizontal).
///
/// # Safety
/// `rt` is inside an active `BeginDraw`..`EndDraw` block and `brush` belongs to `rt`.
unsafe fn draw_expand_icon(
    rt: &ID2D1DCRenderTarget,
    brush: &ID2D1SolidColorBrush,
    r: Rect,
    vertical: bool,
    stroke: f32,
) {
    let cx = (r.left + r.right) as f32 * 0.5;
    let cy = (r.top + r.bottom) as f32 * 0.5;
    let s = ((r.right - r.left).min(r.bottom - r.top) as f32 * 0.24).max(3.0);
    // SAFETY: caller contract.
    unsafe {
        if vertical {
            for dx in [-s * 0.85, 0.0, s * 0.85] {
                rt.DrawLine(
                    origin(cx + dx, cy - s * 0.8),
                    origin(cx + dx, cy + s * 0.8),
                    brush,
                    stroke,
                    None::<&ID2D1StrokeStyle>,
                );
            }
        } else {
            draw_chevron(rt, brush, r, ChevronDir::Down, stroke);
        }
    }
}

/// Draws a crisp DPI-scaled monochrome settings gear icon (circle + 6 radial teeth) without emoji font fallback.
///
/// # Safety
/// `rt` is inside an active `BeginDraw`..`EndDraw` block and `brush` belongs to `rt`.
unsafe fn draw_gear_icon(rt: &ID2D1DCRenderTarget, brush: &ID2D1SolidColorBrush, r: Rect, stroke: f32) {
    let cx = (r.left + r.right) as f32 * 0.5;
    let cy = (r.top + r.bottom) as f32 * 0.5;
    let outer = ((r.right - r.left).min(r.bottom - r.top) as f32 * 0.27).max(3.5);
    let inner = outer * 0.52;
    let ring = D2D1_ELLIPSE { point: origin(cx, cy), radiusX: inner, radiusY: inner };
    // SAFETY: caller contract.
    unsafe {
        rt.DrawEllipse(&ring, brush, stroke, None::<&ID2D1StrokeStyle>);
        const DIRS: [(f32, f32); 6] =
            [(1.0, 0.0), (0.5, 0.866), (-0.5, 0.866), (-1.0, 0.0), (-0.5, -0.866), (0.5, -0.866)];
        for (dx, dy) in DIRS {
            rt.DrawLine(
                origin(cx + dx * inner, cy + dy * inner),
                origin(cx + dx * outer, cy + dy * outer),
                brush,
                stroke,
                None::<&ID2D1StrokeStyle>,
            );
        }
    }
}

struct DrawStyle<'a> {
    d2d: &'a ID2D1Factory,
    dw: &'a IDWriteFactory,
    m: &'a Metrics,
    theme: &'a Theme,
    props: D2D1_RENDER_TARGET_PROPERTIES,
    opts: D2D1_DRAW_TEXT_OPTIONS,
}

pub(super) struct DrawRequest<'a> {
    pub(super) mode: Mode,
    pub(super) items: &'a [Vec<u16>],
    pub(super) selected: Option<usize>,
    pub(super) hover: Option<HitTarget>,
    pub(super) footer: FooterSpec,
    pub(super) light: bool,
    pub(super) work_w: i32,
    pub(super) work_h: i32,
}

/// Draws footer/inline divider, hover highlight on hovered control button, prev/next/expand/settings icons, and scroll dots.
///
/// # Safety
/// `rt` is inside an active `BeginDraw`..`EndDraw` block and `brush` belongs to `rt`.
unsafe fn draw_controls_and_scroll(
    rt: &ID2D1DCRenderTarget,
    brush: &ID2D1SolidColorBrush,
    style: &DrawStyle<'_>,
    mode: Mode,
    layout_data: &CandLayout,
    hover: Option<HitTarget>,
) {
    let (theme, m) = (style.theme, style.m);
    let (controls, scroll) = (&layout_data.controls, &layout_data.scroll);
    let stroke = (m.border as f32 * 1.25).max(1.25);
    // SAFETY: caller contract.
    unsafe {
        if let Some(div) = controls.divider {
            brush.SetColor(&color(theme.divider));
            rt.FillRectangle(&rect_f(div), brush);
        }
        let paint_btn_hover = |target: HitTarget, r: Rect| {
            if hover == Some(target) {
                brush.SetColor(&color(theme.hover));
                rt.FillRoundedRectangle(&rounded(r, m.block_radius), brush);
            }
        };
        if let Some((r, enabled)) = controls.prev {
            if enabled {
                paint_btn_hover(HitTarget::PrevPage, r);
            }
            brush.SetColor(&color(if enabled { theme.icon } else { theme.icon_disabled }));
            draw_chevron(
                rt,
                brush,
                r,
                if controls.arrows_vertical { ChevronDir::Up } else { ChevronDir::Left },
                stroke,
            );
        }
        if let Some((r, enabled)) = controls.next {
            if enabled {
                paint_btn_hover(HitTarget::NextPage, r);
            }
            brush.SetColor(&color(if enabled { theme.icon } else { theme.icon_disabled }));
            draw_chevron(
                rt,
                brush,
                r,
                if controls.arrows_vertical { ChevronDir::Down } else { ChevronDir::Right },
                stroke,
            );
        }
        if let Some(r) = controls.expand {
            paint_btn_hover(HitTarget::Expand, r);
            brush.SetColor(&color(theme.icon));
            draw_expand_icon(rt, brush, r, matches!(mode, Mode::VerticalCand), stroke);
        }
        if let Some(r) = controls.settings {
            paint_btn_hover(HitTarget::Settings, r);
            brush.SetColor(&color(theme.icon));
            draw_gear_icon(rt, brush, r, stroke);
        }
        for &(cx, cy, rad, active) in &scroll.dots {
            brush.SetColor(&color(if active { theme.bar } else { theme.dot_inactive }));
            let e = D2D1_ELLIPSE { point: origin(cx as f32, cy as f32), radiusX: rad as f32, radiusY: rad as f32 };
            rt.FillEllipse(&e, brush);
        }
    }
}

/// Renders one `CandLayout` (any of the 4 candidate window geometries) into a fresh `Frame`.
fn draw_cand_layout(
    style: &DrawStyle<'_>,
    mode: Mode,
    layout_data: &CandLayout,
    layouts: &[IDWriteTextLayout],
    number_format: &IDWriteTextFormat,
    selected: Option<usize>,
    hover: Option<HitTarget>,
) -> Option<Frame> {
    let (d2d, dw, m, theme, opts) = (style.d2d, style.dw, style.m, style.theme, style.opts);
    let frame = Frame::new(layout_data.width, layout_data.height)?;
    // SAFETY: software DC render target bound to `frame.dc` for this function; resources dropped before `frame`.
    unsafe {
        let rt = d2d.CreateDCRenderTarget(&style.props).ok()?;
        rt.BindDC(frame.dc, &RECT { left: 0, top: 0, right: frame.w, bottom: frame.h }).ok()?;
        rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        let brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(&color(theme.border), None).ok()?;
        rt.BeginDraw();
        rt.Clear(Some(&D2D1_COLOR_F::default()));
        let outer = Rect { left: 0, top: 0, right: layout_data.width, bottom: layout_data.height };
        rt.FillRoundedRectangle(&rounded(outer, m.window_radius), &brush);
        brush.SetColor(&color(theme.window));
        let inner = Rect {
            left: m.border,
            top: m.border,
            right: layout_data.width - m.border,
            bottom: layout_data.height - m.border,
        };
        rt.FillRoundedRectangle(&rounded(inner, (m.window_radius - m.border).max(0)), &brush);

        for (i, cell) in layout_data.cells.iter().enumerate() {
            let on = selected == Some(i);
            let hovered = !on && hover == Some(HitTarget::Item(i));
            if on {
                brush.SetColor(&color(theme.selected));
                rt.FillRoundedRectangle(&rounded(cell.block, m.block_radius), &brush);
                let mid = (cell.block.top + cell.block.bottom) / 2;
                let bar = Rect {
                    left: cell.block.left,
                    top: mid - m.bar_h / 2,
                    right: cell.block.left + m.bar_w,
                    bottom: mid - m.bar_h / 2 + m.bar_h,
                };
                brush.SetColor(&color(theme.bar));
                rt.FillRoundedRectangle(&rounded(bar, m.bar_w / 2), &brush);
            } else if hovered {
                brush.SetColor(&color(theme.hover));
                rt.FillRoundedRectangle(&rounded(cell.block, m.block_radius), &brush);
            }
            if let Some(lx) = cell.label_x {
                if let Some(ch) = usize::from(cell.label_digit).checked_sub(1).and_then(candidate_digit_label) {
                    if let Some(n) = layout_text(dw, &ch, number_format, cell.label_w, cell.text_h) {
                        brush.SetColor(&color(if on { theme.number_selected } else { theme.number }));
                        rt.DrawTextLayout(origin(lx as f32, cell.text_top as f32), &n, &brush, opts);
                    }
                }
            }
            if let Some(l) = layouts.get(i) {
                brush.SetColor(&color(theme.text));
                rt.DrawTextLayout(origin(cell.text_x as f32, cell.text_top as f32), l, &brush, opts);
            }
        }
        draw_controls_and_scroll(&rt, &brush, style, mode, layout_data, hover);
        rt.EndDraw(None, None).ok()?;
    }
    Some(frame)
}

/// Draws any of the 6 modes (4 candidate geometries + 2 prediction bar modes) and returns `(frame, hit_regions)`.
pub(super) fn draw_mode(
    d2d: &ID2D1Factory,
    dw: &IDWriteFactory,
    m: &Metrics,
    req: &DrawRequest<'_>,
) -> Option<(Frame, Vec<HitRegion>)> {
    let DrawRequest { mode, items, selected, hover, footer, light, work_w, work_h } = *req;
    let theme = if light { &LIGHT } else { &DARK };
    let (text_format, number_format) = formats(dw, m)?;
    let props = gfx::render_target_props();
    let opts = D2D1_DRAW_TEXT_OPTIONS(D2D1_DRAW_TEXT_OPTIONS_CLIP.0 | D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT.0);
    let style = DrawStyle { d2d, dw, m, theme, props, opts };

    match mode {
        Mode::VerticalCand => {
            let cap = m.text_width((work_w / 2).min(MAX_FRAME_DIM));
            let (count, selected) = match selected {
                Some(sel) => {
                    let (c, s) = visible_bounds(items.len(), sel)?;
                    (c, Some(s))
                }
                None => {
                    let c = items.len().min(MAX_VISIBLE_ROWS);
                    if c == 0 {
                        return None;
                    }
                    (c, None)
                }
            };
            let slice = &items[..count];
            let mut layouts: Vec<IDWriteTextLayout> =
                slice.iter().map(|t| layout_text(dw, t, &text_format, cap, m.row)).collect::<Option<_>>()?;
            let mut widest = 0i32;
            for l in &layouts {
                widest = widest.max(measure_width(l)?);
            }
            let cl = layout::layout_vertical_cand(m, slice.len(), widest, footer, work_w, work_h);
            for (i, cell) in cl.cells.iter().enumerate() {
                layouts[i] = layout_text(dw, &slice[i], &text_format, cell.text_w, cell.text_h)?;
            }
            let frame = draw_cand_layout(&style, mode, &cl, &layouts, &number_format, selected, hover)?;
            Some((frame, cl.regions))
        }
        Mode::VerticalCandExpand => {
            let max_measure = (work_w / 2).max(m.min_width).min(MAX_FRAME_DIM);
            let slice = &items[..items.len().min(27)];
            let mut widest = 0i32;
            for t in slice {
                let l = layout_text(dw, t, &text_format, max_measure, m.row)?;
                widest = widest.max(measure_width(&l)?);
            }
            let cl = layout::layout_vertical_expand(m, slice.len(), selected, widest, footer, work_w, work_h);
            let layouts: Vec<IDWriteTextLayout> = cl
                .cells
                .iter()
                .enumerate()
                .map(|(i, cell)| layout_text(dw, &slice[i], &text_format, cell.text_w, cell.text_h))
                .collect::<Option<_>>()?;
            let frame = draw_cand_layout(&style, mode, &cl, &layouts, &number_format, selected, hover)?;
            Some((frame, cl.regions))
        }
        Mode::HorizontalCand => {
            let max_measure = (work_w / 2).max(m.min_width).min(MAX_FRAME_DIM);
            let (count, selected) = match selected {
                Some(sel) => {
                    let (c, s) = visible_bounds(items.len(), sel)?;
                    (c, Some(s))
                }
                None => {
                    let c = items.len().min(MAX_VISIBLE_ROWS);
                    if c == 0 {
                        return None;
                    }
                    (c, None)
                }
            };
            let slice = &items[..count];
            let mut raw_widths = Vec::with_capacity(slice.len());
            let mut layouts = Vec::with_capacity(slice.len());
            for t in slice {
                let l = layout_text(dw, t, &text_format, max_measure, m.block_h)?;
                raw_widths.push(measure_width(&l)?);
                layouts.push(l);
            }
            let cl = layout::layout_horizontal_cand(m, &raw_widths, footer, work_w, work_h);
            for (i, cell) in cl.cells.iter().enumerate() {
                if raw_widths[i] > cell.text_w {
                    layouts[i] = layout_text(dw, &slice[i], &text_format, cell.text_w, cell.text_h)?;
                }
            }
            let frame = draw_cand_layout(&style, mode, &cl, &layouts, &number_format, selected, hover)?;
            Some((frame, cl.regions))
        }
        Mode::HorizontalCandExpand => {
            let max_measure = (work_w / 2).max(m.min_width).min(MAX_FRAME_DIM);
            let slice = &items[..items.len().min(45)];
            let mut raw_widths = Vec::with_capacity(slice.len());
            for t in slice {
                let l = layout_text(dw, t, &text_format, max_measure, m.row)?;
                raw_widths.push(measure_width(&l)?);
            }
            let cl = layout::layout_horizontal_expand(m, &raw_widths, selected, footer, work_w, work_h);
            let layouts: Vec<IDWriteTextLayout> = cl
                .cells
                .iter()
                .enumerate()
                .map(|(i, cell)| layout_text(dw, &slice[i], &text_format, cell.text_w, cell.text_h))
                .collect::<Option<_>>()?;
            let frame = draw_cand_layout(&style, mode, &cl, &layouts, &number_format, selected, hover)?;
            Some((frame, cl.regions))
        }
        Mode::VerticalPred => {
            let cap = m.text_width((work_w / 2).min(MAX_FRAME_DIM));
            let (count, selected) = match selected {
                Some(sel) => {
                    let (c, s) = visible_bounds(items.len(), sel)?;
                    (c, Some(s))
                }
                None => {
                    let c = items.len().min(MAX_VISIBLE_ROWS);
                    if c == 0 {
                        return None;
                    }
                    (c, None)
                }
            };
            let visible = &items[..count];
            let layouts: Vec<IDWriteTextLayout> =
                visible.iter().map(|t| layout_text(dw, t, &text_format, cap, m.row)).collect::<Option<_>>()?;
            let mut widest = 0i32;
            for l in &layouts {
                widest = widest.max(measure_width(l)?);
            }
            let (width, height, cells) = layout::layout_vertical(m, visible.len(), widest, work_w);
            let frame = Frame::new(width, height)?;
            // SAFETY: software DC render target bound to `frame.dc` for this function.
            unsafe {
                let rt = d2d.CreateDCRenderTarget(&props).ok()?;
                rt.BindDC(frame.dc, &RECT { left: 0, top: 0, right: frame.w, bottom: frame.h }).ok()?;
                rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
                let brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(&color(theme.border), None).ok()?;
                rt.BeginDraw();
                rt.Clear(Some(&D2D1_COLOR_F::default()));
                let outer = Rect { left: 0, top: 0, right: width, bottom: height };
                rt.FillRoundedRectangle(&rounded(outer, m.window_radius), &brush);
                brush.SetColor(&color(theme.window));
                let inner = Rect { left: m.border, top: m.border, right: width - m.border, bottom: height - m.border };
                rt.FillRoundedRectangle(&rounded(inner, (m.window_radius - m.border).max(0)), &brush);
                let passive = selected.is_none();
                for (i, l) in layouts.iter().enumerate() {
                    let block = cells[i];
                    let on = selected == Some(i);
                    let hovered = !on && hover == Some(HitTarget::Item(i));
                    if on {
                        brush.SetColor(&color(theme.selected));
                        rt.FillRoundedRectangle(&rounded(block, m.block_radius), &brush);
                        let mid = (block.top + block.bottom) / 2;
                        let bar = Rect {
                            left: block.left,
                            top: mid - m.bar_h / 2,
                            right: block.left + m.bar_w,
                            bottom: mid - m.bar_h / 2 + m.bar_h,
                        };
                        brush.SetColor(&color(theme.bar));
                        rt.FillRoundedRectangle(&rounded(bar, m.bar_w / 2), &brush);
                    } else if hovered {
                        brush.SetColor(&color(theme.hover));
                        rt.FillRoundedRectangle(&rounded(block, m.block_radius), &brush);
                    }
                    let top = m.row_top(i) as f32;
                    let label: Option<[u16; 1]> =
                        if passive { (i == 0).then_some(TAB_GLYPH) } else { candidate_digit_label(i) };
                    if let Some(ch) = label {
                        if let Some(n) = layout_text(dw, &ch, &number_format, m.text_x - m.number_x, m.row) {
                            brush.SetColor(&color(if on { theme.number_selected } else { theme.number }));
                            rt.DrawTextLayout(origin((block.left + m.number_x) as f32, top), &n, &brush, opts);
                        }
                    }
                    brush.SetColor(&color(theme.text));
                    rt.DrawTextLayout(origin((block.left + m.text_x) as f32, top), l, &brush, opts);
                }
                rt.EndDraw(None, None).ok()?;
            }
            let regions =
                cells.into_iter().enumerate().map(|(i, rect)| HitRegion { rect, target: HitTarget::Item(i) }).collect();
            Some((frame, regions))
        }
        Mode::HorizontalPred => {
            let max_measure = (work_w / 2).max(m.min_width).min(MAX_FRAME_DIM);
            let (count, selected) = match selected {
                Some(sel) => {
                    let (c, s) = visible_bounds(items.len(), sel)?;
                    (c, Some(s))
                }
                None => {
                    let c = items.len().min(MAX_VISIBLE_ROWS);
                    if c == 0 {
                        return None;
                    }
                    (c, None)
                }
            };
            let visible = &items[..count];
            let mut raw_widths = Vec::with_capacity(visible.len());
            let mut layouts = Vec::with_capacity(visible.len());
            for t in visible {
                let l = layout_text(dw, t, &text_format, max_measure, m.block_h)?;
                raw_widths.push(measure_width(&l)?);
                layouts.push(l);
            }
            let entered = selected.is_some();
            let (width, height, hcells) = layout::layout_horizontal(m, &raw_widths, entered, work_w);
            for (i, hc) in hcells.iter().enumerate() {
                if raw_widths[i] > hc.text_w {
                    layouts[i] = layout_text(dw, &visible[i], &text_format, hc.text_w, m.block_h)?;
                }
            }
            let frame = Frame::new(width, height)?;
            // SAFETY: software DC render target bound to `frame.dc` for this function.
            unsafe {
                let rt = d2d.CreateDCRenderTarget(&props).ok()?;
                rt.BindDC(frame.dc, &RECT { left: 0, top: 0, right: frame.w, bottom: frame.h }).ok()?;
                rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
                let brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(&color(theme.border), None).ok()?;
                rt.BeginDraw();
                rt.Clear(Some(&D2D1_COLOR_F::default()));
                let outer = Rect { left: 0, top: 0, right: width, bottom: height };
                rt.FillRoundedRectangle(&rounded(outer, m.window_radius), &brush);
                brush.SetColor(&color(theme.window));
                let inner = Rect { left: m.border, top: m.border, right: width - m.border, bottom: height - m.border };
                rt.FillRoundedRectangle(&rounded(inner, (m.window_radius - m.border).max(0)), &brush);
                for (i, hc) in hcells.iter().enumerate() {
                    let on = selected == Some(i);
                    let hovered = !on && hover == Some(HitTarget::Item(i));
                    if on {
                        brush.SetColor(&color(theme.selected));
                        rt.FillRoundedRectangle(&rounded(hc.block, m.block_radius), &brush);
                        let mid = (hc.block.top + hc.block.bottom) / 2;
                        let bar = Rect {
                            left: hc.block.left,
                            top: mid - m.bar_h / 2,
                            right: hc.block.left + m.bar_w,
                            bottom: mid - m.bar_h / 2 + m.bar_h,
                        };
                        brush.SetColor(&color(theme.bar));
                        rt.FillRoundedRectangle(&rounded(bar, m.bar_w / 2), &brush);
                    } else if hovered {
                        brush.SetColor(&color(theme.hover));
                        rt.FillRoundedRectangle(&rounded(hc.block, m.block_radius), &brush);
                    }
                    let top = hc.block.top as f32;
                    if let Some(lx) = hc.label_x {
                        let label = if entered { candidate_digit_label(i) } else { Some(TAB_GLYPH) };
                        if let Some(ch) = label {
                            if let Some(n) = layout_text(dw, &ch, &number_format, m.horiz_num_w, m.block_h) {
                                brush.SetColor(&color(if on { theme.number_selected } else { theme.number }));
                                rt.DrawTextLayout(origin(lx as f32, top), &n, &brush, opts);
                            }
                        }
                    }
                    brush.SetColor(&color(theme.text));
                    rt.DrawTextLayout(origin(hc.text_x as f32, top), &layouts[i], &brush, opts);
                }
                rt.EndDraw(None, None).ok()?;
            }
            let regions = hcells
                .into_iter()
                .enumerate()
                .map(|(i, c)| HitRegion { rect: c.block, target: HitTarget::Item(i) })
                .collect();
            Some((frame, regions))
        }
    }
}
