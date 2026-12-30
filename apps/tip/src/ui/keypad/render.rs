use super::layout::{Geometry, Hit, Nav};
use super::pages::{KEYPAD, ROWS};
use crate::ui::candlayout::{Rect, scale};
use crate::ui::gfx::{self, Frame, color, origin, rect_f, rounded};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;
use windows::Win32::Graphics::Direct2D::{
    D2D1_DRAW_TEXT_OPTIONS, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, ID2D1DCRenderTarget, ID2D1SolidColorBrush, ID2D1StrokeStyle,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING,
    DWRITE_WORD_WRAPPING_NO_WRAP, IDWriteFactory, IDWriteTextFormat,
};
use windows::core::{PCWSTR, w};

/// Pin glyphs `U+E718` and `U+E77A`.
const ICON_FONT: PCWSTR = w!("Segoe MDL2 Assets");

struct Theme {
    window: u32,
    border: u32,
    divider: u32,
    selected: u32,
    hover: u32,
    accent: u32,
    on_accent: u32,
    text: u32,
    muted: u32,
    /// The cap of a key without a symbol.
    cap_empty: u32,
}

const LIGHT: Theme = Theme {
    window: 0xF9F9F9,
    border: 0xE0E0E0,
    divider: 0xEFEBEF,
    selected: 0xE5F1FB,
    hover: 0xF0F0F0,
    accent: 0x0067C0,
    on_accent: 0xFFFFFF,
    text: 0x1A1A1A,
    muted: 0x5F5F5F,
    cap_empty: 0x949494,
};

const DARK: Theme = Theme {
    window: 0x2C2C2C,
    border: 0x1F1F1F,
    divider: 0x393C39,
    selected: 0x3A4A5A,
    hover: 0x383838,
    accent: 0x4CC2FF,
    on_accent: 0x111111,
    text: 0xFFFFFF,
    muted: 0xCFCFCF,
    cap_empty: 0x828282,
};

struct Canvas {
    rt: ID2D1DCRenderTarget,
    brush: ID2D1SolidColorBrush,
}

impl Canvas {
    fn fill(&self, r: Rect, radius: i32, rgb: u32) {
        // SAFETY: live render target between `BeginDraw` and `EndDraw`.
        unsafe {
            self.brush.SetColor(&color(rgb));
            self.rt.FillRoundedRectangle(&rounded(r, radius), &self.brush);
        }
    }

    fn outline(&self, r: Rect, radius: i32, rgb: u32, width: f32) {
        // SAFETY: as `fill`.
        unsafe {
            self.brush.SetColor(&color(rgb));
            self.rt.DrawRoundedRectangle(&rounded(r, radius), &self.brush, width, None::<&ID2D1StrokeStyle>);
        }
    }

    fn line(&self, from: (f32, f32), to: (f32, f32), rgb: u32, width: f32) {
        // SAFETY: as `fill`.
        unsafe {
            self.brush.SetColor(&color(rgb));
            self.rt.DrawLine(origin(from.0, from.1), origin(to.0, to.1), &self.brush, width, None::<&ID2D1StrokeStyle>);
        }
    }

    fn text(&self, text: &str, format: &IDWriteTextFormat, r: Rect, rgb: u32) {
        let text: Vec<u16> = text.encode_utf16().collect();
        let options =
            D2D1_DRAW_TEXT_OPTIONS(D2D1_DRAW_TEXT_OPTIONS_CLIP.0 | D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT.0);
        // SAFETY: as `fill`; `text` outlives the call.
        unsafe {
            self.brush.SetColor(&color(rgb));
            self.rt.DrawText(&text, format, &rect_f(r), &self.brush, options, Default::default());
        }
    }
}

fn format(dw: &IDWriteFactory, font: PCWSTR, px: i32, centered: bool, bold: bool) -> Option<IDWriteTextFormat> {
    let weight = if bold { DWRITE_FONT_WEIGHT_SEMI_BOLD } else { DWRITE_FONT_WEIGHT_NORMAL };
    let alignment = if centered { DWRITE_TEXT_ALIGNMENT_CENTER } else { DWRITE_TEXT_ALIGNMENT_LEADING };
    // SAFETY: DirectWrite calls with live arguments.
    unsafe {
        let f = dw
            .CreateTextFormat(
                font,
                None,
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                px.max(1) as f32,
                gfx::LOCALE,
            )
            .ok()?;
        f.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP).ok()?;
        f.SetTextAlignment(alignment).ok()?;
        f.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER).ok()?;
        Some(f)
    }
}

fn hint(nav: &Nav) -> String {
    let pin = if nav.pinned { "取消釘住" } else { "釘住" };
    match KEYPAD[nav.tab].pages.len() {
        1 => format!("Tab：換分類　`：{pin}　Esc：關閉"),
        pages => format!("第 {}／{pages} 頁　空白鍵：下一頁　Tab：換分類　`：{pin}", nav.page + 1),
    }
}

pub fn draw(g: &Geometry, nav: &Nav, hover: Option<Hit>) -> Option<Frame> {
    let theme = if gfx::light_theme() { &LIGHT } else { &DARK };
    let (d2d, dw) = gfx::factories()?;
    let s = |dip: i32| scale(dip, g.dpi);
    let label = format(&dw, gfx::FONT, s(12), true, false)?;
    let title = format(&dw, gfx::FONT, s(12), false, true)?;
    let symbol = format(&dw, gfx::FONT, s(17), true, false)?;
    let cap = format(&dw, gfx::FONT, s(9), false, false)?;
    let small = format(&dw, gfx::FONT, s(11), true, false)?;
    let icon = format(&dw, ICON_FONT, s(12), true, false)?;
    let frame = Frame::new(g.w, g.h)?;
    // SAFETY: the software target is bound to `frame.dc` and used within this function only.
    let c = unsafe {
        let rt = d2d.CreateDCRenderTarget(&gfx::render_target_props()).ok()?;
        rt.BindDC(frame.dc, &RECT { left: 0, top: 0, right: g.w, bottom: g.h }).ok()?;
        rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        let brush = rt.CreateSolidColorBrush(&color(theme.border), None).ok()?;
        rt.BeginDraw();
        rt.Clear(Some(&D2D1_COLOR_F::default()));
        Canvas { rt, brush }
    };
    let (border, radius, corner) = (s(1).max(1), s(8), s(4));
    c.fill(Rect { left: 0, top: 0, right: g.w, bottom: g.h }, radius, theme.border);
    let inside = Rect { left: border, top: border, right: g.w - border, bottom: g.h - border };
    c.fill(inside, radius - border, theme.window);

    c.text("標點符號小鍵盤", &title, g.title, theme.text);
    if nav.pinned {
        c.fill(g.pin, corner, theme.accent);
    } else if hover == Some(Hit::Pin) {
        c.fill(g.pin, corner, theme.hover);
    }
    let (glyph, ink) = if nav.pinned { ("\u{E77A}", theme.on_accent) } else { ("\u{E718}", theme.muted) };
    c.text(glyph, &icon, g.pin, ink);
    if hover == Some(Hit::Close) {
        c.fill(g.close, corner, theme.hover);
    }
    let (x, y) = ((g.close.left + g.close.right) as f32 / 2.0, (g.close.top + g.close.bottom) as f32 / 2.0);
    let (arm, width) = ((g.close.right - g.close.left) as f32 * 0.22, g.dpi as f32 / 96.0 * 1.25);
    c.line((x - arm, y - arm), (x + arm, y + arm), theme.muted, width);
    c.line((x + arm, y - arm), (x - arm, y + arm), theme.muted, width);
    let below_title = g.title_bar.bottom as f32 + 0.5;
    c.line((border as f32, below_title), ((g.w - border) as f32, below_title), theme.divider, 1.0);

    for (i, (tab, &r)) in KEYPAD.iter().zip(&g.tabs).enumerate() {
        if i == nav.tab {
            c.fill(r, corner, theme.accent);
        } else if hover == Some(Hit::Tab(i)) {
            c.fill(r, corner, theme.hover);
        }
        c.text(tab.name, &label, r, if i == nav.tab { theme.on_accent } else { theme.text });
    }

    let caps = ROWS.concat();
    let inset = s(6);
    for (slot, (&mark, &r)) in nav.page().iter().zip(&g.cells).enumerate() {
        if mark.is_some() && slot == nav.sel {
            c.fill(r, corner, theme.selected);
            c.outline(r, corner, theme.accent, 1.25);
        } else {
            if mark.is_some() && hover == Some(Hit::Cell(slot)) {
                c.fill(r, corner, theme.hover);
            }
            c.outline(r, corner, theme.divider, 1.0);
        }
        let cap_box = Rect { left: r.left + inset / 2, bottom: r.top + s(9) * 3 / 2, ..r };
        c.text(&caps[slot..=slot], &cap, cap_box, if mark.is_some() { theme.accent } else { theme.cap_empty });
        if let Some(mark) = mark {
            let body = Rect { left: r.left + inset, top: r.top + inset, ..r };
            c.text(mark.encode_utf8(&mut [0; 4]), &symbol, body, theme.text);
        }
    }
    c.text(&hint(nav), &small, g.hint, theme.muted);
    // SAFETY: ends the drawing begun above.
    unsafe { c.rt.EndDraw(None, None) }.ok()?;
    Some(frame)
}
