use crate::ui::gfx;
use windows::core::w;
use windows::Win32::Foundation::{POINT, RECT, TRUE};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Factory, D2D1_DRAW_TEXT_OPTIONS_NONE, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_ROUNDED_RECT,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_CENTER,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    CreateBitmap, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, MonitorFromPoint, SelectObject,
    BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, MONITOR_DEFAULTTOPRIMARY,
};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, GetSystemMetricsForDpi, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, GetSystemMetrics, HICON, ICONINFO, SM_CXSMICON};

/// Taskbar mode icon geometry in 100%-DPI (`SM_CXSMICON` = 16 DIP) coordinates (WIN-LANGBAR-ICON-SIZE Option 1).
const ICON_CANVAS_DIP: f32 = 16.0;
const ICON_FRAME_INSET_DIP: f32 = 0.60;
const ICON_CORNER_RADIUS_DIP: f32 = 2.6;
const ICON_BORDER_STROKE_DIP: f32 = 1.1;
const ICON_FONT_SIZE_DIP: f32 = 12.2;
const ICON_GLYPH_NUDGE_Y_DIP: f32 = -0.35;

/// Scaled pixel geometry for the taskbar mode icon at a concrete `SM_CXSMICON` pixel size.
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug))]
pub(super) struct IconMetrics {
    pub(super) inset: f32,
    pub(super) radius: f32,
    pub(super) stroke: f32,
    pub(super) font_size: f32,
    pub(super) nudge_y: f32,
}

pub(super) fn icon_metrics(size: i32) -> IconMetrics {
    let scale = (size as f32) / ICON_CANVAS_DIP;
    IconMetrics {
        inset: ICON_FRAME_INSET_DIP * scale,
        radius: ICON_CORNER_RADIUS_DIP * scale,
        stroke: ICON_BORDER_STROKE_DIP * scale,
        font_size: ICON_FONT_SIZE_DIP * scale,
        nudge_y: ICON_GLYPH_NUDGE_Y_DIP * scale,
    }
}

/// Static mode glyph for taskbar icon and `GetText`:
/// `"英"` (English, takes precedence), `"簡"` (Chinese + Simplified output), `"解"` (Traditional Chinese).
pub const fn icon_glyph(ascii: bool, simplified: bool) -> &'static str {
    if ascii {
        "英"
    } else if simplified {
        "簡"
    } else {
        "解"
    }
}

/// Cache key for the rendered taskbar icon pixel buffer: `(size, ascii, simplified, light_theme)`.
pub const fn icon_cache_key(size: i32, ascii: bool, simplified: bool, light_theme: bool) -> (i32, bool, bool, bool) {
    (size, ascii, simplified, light_theme)
}

struct DcGuard(HDC);
impl Drop for DcGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: memory DC created by `CreateCompatibleDC`.
            unsafe {
                let _ = DeleteDC(self.0);
            }
        }
    }
}

struct GdiObjGuard(HGDIOBJ);
impl Drop for GdiObjGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: GDI bitmap owned by this guard, not selected into any DC.
            unsafe {
                let _ = DeleteObject(self.0);
            }
        }
    }
}

struct SelectGuard {
    dc: HDC,
    prev: HGDIOBJ,
}
impl Drop for SelectGuard {
    fn drop(&mut self) {
        if !self.dc.is_invalid() && !self.prev.is_invalid() {
            // SAFETY: restores the original bitmap into `self.dc` before deleting our DIBSection.
            unsafe {
                let _ = SelectObject(self.dc, self.prev);
            }
        }
    }
}

/// Taskbar small-icon pixel dimension at the primary monitor's effective DPI (`16` @100%, `24` @150%, `32` @200%).
pub(super) fn icon_pixel_size() -> i32 {
    // SAFETY: read-only monitor / system metrics queries.
    let px = unsafe {
        let mon = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
        let (mut dpi_x, mut dpi_y) = (96u32, 96u32);
        if !mon.is_invalid() && GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y).is_ok() && dpi_x >= 96
        {
            GetSystemMetricsForDpi(SM_CXSMICON, dpi_x)
        } else {
            GetSystemMetrics(SM_CXSMICON)
        }
    };
    px.clamp(16, 64)
}

/// Renders the rounded-square 「解」/「簡」/「英」 taskbar mode icon matching `scripts/make-icon.swift` proportions
/// into a premultiplied BGRA byte buffer (`size * size * 4` bytes). All GDI/D2D resources are released
/// strictly before returning.
pub(super) fn render_icon_bgra(size: i32, ascii: bool, simplified: bool, light_theme: bool) -> Option<Vec<u8>> {
    let byte_len = (size as usize).checked_mul(size as usize)?.checked_mul(4)?;
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: size,
            biHeight: -size,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };

    // SAFETY: RAII guards guarantee `SelectObject` restore, `DeleteObject`, and `DeleteDC` on every exit path.
    unsafe {
        let dc = DcGuard(CreateCompatibleDC(None));
        if dc.0.is_invalid() {
            return None;
        }
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let bmp_raw = CreateDIBSection(Some(dc.0), &bmi, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
        let bmp = GdiObjGuard(HGDIOBJ(bmp_raw.0));
        if bits.is_null() {
            return None;
        }
        let prev = SelectObject(dc.0, bmp.0);
        let _sel = SelectGuard { dc: dc.0, prev };

        // Keep D2D/DWrite COM objects in an inner scope so `ID2D1DCRenderTarget` releases its DC binding
        // BEFORE `SelectGuard` restores the old bitmap and `DeleteObject`/`DeleteDC` run.
        {
            let d2d: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None).ok()?;
            let dw: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).ok()?;
            let props = D2D1_RENDER_TARGET_PROPERTIES {
                r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: 96.0,
                dpiY: 96.0,
                ..Default::default()
            };
            let rt = d2d.CreateDCRenderTarget(&props).ok()?;
            let rc = RECT { left: 0, top: 0, right: size, bottom: size };
            rt.BindDC(dc.0, &rc).ok()?;
            rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);

            let fg = if light_theme {
                D2D1_COLOR_F { r: 0.10, g: 0.10, b: 0.10, a: 1.0 }
            } else {
                D2D1_COLOR_F { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }
            };
            let brush = rt.CreateSolidColorBrush(&fg, None).ok()?;

            let s = size as f32;
            let m = icon_metrics(size);

            let format = dw
                .CreateTextFormat(
                    w!("Microsoft JhengHei UI"),
                    None,
                    DWRITE_FONT_WEIGHT_SEMI_BOLD,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    m.font_size,
                    w!("zh-TW"),
                )
                .ok()?;
            let _ = format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
            let _ = format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            let glyph_w: Vec<u16> = icon_glyph(ascii, simplified).encode_utf16().collect();
            let layout = dw.CreateTextLayout(&glyph_w, &format, s, s).ok()?;

            let rounded = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F { left: m.inset, top: m.inset, right: s - m.inset, bottom: s - m.inset },
                radiusX: m.radius,
                radiusY: m.radius,
            };

            rt.BeginDraw();
            rt.Clear(Some(&D2D1_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }));
            rt.DrawRoundedRectangle(&rounded, &brush, m.stroke, None);
            rt.DrawTextLayout(gfx::origin(0.0, m.nudge_y), &layout, &brush, D2D1_DRAW_TEXT_OPTIONS_NONE);
            rt.EndDraw(None, None).ok()?;
        }

        let pixels = std::slice::from_raw_parts(bits.cast::<u8>(), byte_len).to_vec();
        Some(pixels)
    }
}

/// Creates a fresh caller-owned 32-bpp ARGB `HICON` from premultiplied BGRA pixels and immediately
/// `DeleteObject`s both intermediate `HBITMAP`s (`hbmColor` and `hbmMask`) before returning (WIN-W12 S9).
pub(super) fn create_hicon_from_bgra(size: i32, pixels: &[u8]) -> Option<HICON> {
    if size <= 0 {
        return None;
    }
    let expected = (size as usize).checked_mul(size as usize)?.checked_mul(4)?;
    if pixels.len() != expected {
        return None;
    }
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: size,
            biHeight: -size,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mask_stride = (size as usize).div_ceil(16) * 2;
    let mask_bits = vec![0u8; mask_stride.checked_mul(size as usize)?];
    // SAFETY: RAII `GdiObjGuard` destroys both intermediate HBITMAPs immediately before return (zero GDI leak).
    unsafe {
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let hbm_color: HBITMAP = CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
        let _color_guard = GdiObjGuard(HGDIOBJ(hbm_color.0));
        if bits.is_null() {
            return None;
        }
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast::<u8>(), expected);

        let hbm_mask: HBITMAP = CreateBitmap(size, size, 1, 1, Some(mask_bits.as_ptr().cast()));
        if hbm_mask.is_invalid() {
            return None;
        }
        let _mask_guard = GdiObjGuard(HGDIOBJ(hbm_mask.0));

        let info = ICONINFO { fIcon: TRUE, xHotspot: 0, yHotspot: 0, hbmMask: hbm_mask, hbmColor: hbm_color };
        let icon = CreateIconIndirect(&info).ok()?;
        if icon.is_invalid() {
            return None;
        }
        Some(icon)
    }
}
