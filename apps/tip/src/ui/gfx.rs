//! Shared Direct2D / DirectWrite / layered-Win32 helpers used by both `cand` and `modehint`.
use super::candidate::layout::{MAX_FRAME_DIM, Rect};
use std::ffi::c_void;
use std::sync::atomic::{AtomicI8, Ordering};
use std::sync::{Mutex, PoisonError};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, POINT, RECT, SIZE};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_DEBUG_LEVEL_NONE, D2D1_FACTORY_OPTIONS, D2D1_FACTORY_TYPE_MULTI_THREADED, D2D1_FEATURE_LEVEL_DEFAULT,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT,
    D2D1CreateFactory, ID2D1Factory,
};
use windows::Win32::Graphics::DirectWrite::{DWRITE_FACTORY_TYPE_SHARED, DWriteCreateFactory, IDWriteFactory};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, CreateCompatibleDC,
    CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, HBITMAP, HDC, HGDIOBJ, SelectObject,
};
use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetWindowDpiAwarenessContext,
    SetThreadDpiAwarenessContext,
};
use windows::Win32::UI::Input::KeyboardAndMouse::GetFocus;
use windows::Win32::UI::WindowsAndMessaging::{
    GA_ROOT, GetAncestor, GetWindowRect, GetWindowThreadProcessId, IsWindow, ULW_ALPHA, UpdateLayeredWindow,
};
use windows::core::{PCWSTR, w};

/// System UI font of Traditional Chinese Windows (system collection only).
pub const FONT: PCWSTR = w!("Microsoft JhengHei UI");
pub const LOCALE: PCWSTR = w!("zh-TW");

pub fn color(rgb: u32) -> D2D1_COLOR_F {
    let c = |shift: u32| ((rgb >> shift) & 0xFF) as f32 / 255.0;
    D2D1_COLOR_F { r: c(16), g: c(8), b: c(0), a: 1.0 }
}

pub fn rect_f(r: Rect) -> D2D_RECT_F {
    D2D_RECT_F { left: r.left as f32, top: r.top as f32, right: r.right as f32, bottom: r.bottom as f32 }
}

pub fn rounded(r: Rect, radius: i32) -> D2D1_ROUNDED_RECT {
    D2D1_ROUNDED_RECT { rect: rect_f(r), radiusX: radius.max(0) as f32, radiusY: radius.max(0) as f32 }
}

pub const fn origin(x: f32, y: f32) -> windows_numerics::Vector2 {
    windows_numerics::Vector2 { X: x, Y: y }
}

pub fn render_target_props() -> D2D1_RENDER_TARGET_PROPERTIES {
    D2D1_RENDER_TARGET_PROPERTIES {
        r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        pixelFormat: D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED },
        dpiX: 96.0,
        dpiY: 96.0,
        usage: D2D1_RENDER_TARGET_USAGE_NONE,
        minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
    }
}

/// `AppsUseLightTheme` of `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize`: -1 unread, 0 dark, 1 light.
static LIGHT_THEME: AtomicI8 = AtomicI8::new(-1);

pub fn invalidate_light_theme() {
    LIGHT_THEME.store(-1, Ordering::Relaxed);
}

pub fn light_theme() -> bool {
    match LIGHT_THEME.load(Ordering::Relaxed) {
        -1 => {
            let mut data = 1u32;
            let mut size = std::mem::size_of::<u32>() as u32;
            // SAFETY: `data` and `size` are live locals sized for one DWORD; strings are NUL-terminated literals.
            let rc = unsafe {
                RegGetValueW(
                    HKEY_CURRENT_USER,
                    w!(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"),
                    w!("AppsUseLightTheme"),
                    RRF_RT_REG_DWORD,
                    None,
                    Some((&mut data as *mut u32).cast::<c_void>()),
                    Some(&mut size),
                )
            };
            let light = rc.is_err() || data != 0;
            LIGHT_THEME.store(light as i8, Ordering::Relaxed);
            light
        }
        v => v == 1,
    }
}

const fn utf16<const N: usize>(s: [u8; N]) -> [u16; N] {
    let mut o = [0u16; N];
    let mut i = 0;
    while i < N {
        o[i] = s[i] as u16;
        i += 1;
    }
    o
}

/// Returns `true` iff `WM_SETTINGCHANGE`'s `lparam` points to `"ImmersiveColorSet"`.
pub fn is_immersive_color_set(lparam: LPARAM) -> bool {
    const NAME: [u16; 17] = utf16(*b"ImmersiveColorSet");
    let p = lparam.0 as *const u16;
    if p.is_null() {
        return false;
    }
    for (i, want) in NAME.iter().enumerate() {
        // SAFETY: system passes a NUL-terminated string; mismatch or NUL stops before end.
        if unsafe { *p.add(i) } != *want {
            return false;
        }
    }
    // SAFETY: 17 units matched, so next unit is at least the NUL.
    unsafe { *p.add(NAME.len()) == 0 }
}

/// Returns `true` iff `h` is a live window belonging to the current thread.
pub fn mine(h: HWND) -> bool {
    // SAFETY: plain queries on a handle that may be stale; both calls fail cleanly on one.
    unsafe {
        !h.0.is_null() && IsWindow(Some(h)).as_bool() && GetWindowThreadProcessId(h, None) == GetCurrentThreadId()
    }
}

/// The owner of a popup window: the view's window, else the root of the focus window, each only when it belongs to this thread.
pub fn pick_owner(hint: HWND) -> HWND {
    let root = |h: HWND| -> HWND {
        if h.0.is_null() {
            return HWND::default();
        }
        // SAFETY: plain query.
        let r = unsafe { GetAncestor(h, GA_ROOT) };
        if mine(r) { r } else { HWND::default() }
    };
    let a = root(hint);
    if !a.0.is_null() {
        return a;
    }
    // SAFETY: plain query.
    root(unsafe { GetFocus() })
}

/// Where a text rectangle of `owner`'s app is on the screen: an app that ignores the display scaling gives it unscaled.
/// Called as the app is, outside a `DpiScope`, so that the two outlines of its window tell the scale.
pub fn on_screen(owner: HWND, text: RECT) -> RECT {
    let outline = || {
        let mut r = RECT::default();
        // SAFETY: plain query with a live local; fails without a window.
        unsafe { GetWindowRect(owner, &mut r) }.is_ok().then_some(r).filter(|r| r.right > r.left && r.bottom > r.top)
    };
    let app = outline();
    let _dpi = DpiScope::enter();
    let (Some(app), Some(screen)) = (app, outline()) else { return text };
    let map = |v: i32, (from, from_end): (i32, i32), (to, to_end): (i32, i32)| {
        to + ((i64::from(v) - i64::from(from)) * i64::from(to_end - to) / i64::from(from_end - from)) as i32
    };
    let x = |v| map(v, (app.left, app.right), (screen.left, screen.right));
    let y = |v| map(v, (app.top, app.bottom), (screen.top, screen.bottom));
    RECT { left: x(text.left), top: y(text.top), right: x(text.right), bottom: y(text.bottom) }
}

/// Per-Monitor V2 awareness for this thread while it lives, restoring the previous context on drop.
pub struct DpiScope(DPI_AWARENESS_CONTEXT);

impl DpiScope {
    pub fn enter() -> Self {
        // SAFETY: no preconditions; returns previous context (null on failure).
        Self(unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) })
    }

    /// The awareness of `owner`'s app, for what a message of our own window makes the app answer: such messages run in the window's.
    pub fn of_app(owner: HWND) -> Self {
        // SAFETY: plain query and switch; without a window the context is null and nothing changes.
        Self(unsafe { SetThreadDpiAwarenessContext(GetWindowDpiAwarenessContext(owner)) })
    }
}

impl Drop for DpiScope {
    fn drop(&mut self) {
        if !self.0.0.is_null() {
            // SAFETY: restores the context captured in `enter`.
            unsafe { SetThreadDpiAwarenessContext(self.0) };
        }
    }
}

struct Factories {
    d2d: ID2D1Factory,
    dw: IDWriteFactory,
}

static FACTORIES: Mutex<Option<Factories>> = Mutex::new(None);

/// Shared process-wide Direct2D + DirectWrite factories.
pub fn factories() -> Option<(ID2D1Factory, IDWriteFactory)> {
    let mut g = FACTORIES.lock().unwrap_or_else(PoisonError::into_inner);
    if g.is_none() {
        let opts = D2D1_FACTORY_OPTIONS { debugLevel: D2D1_DEBUG_LEVEL_NONE };
        // SAFETY: plain factory creation; no debug layer in any build.
        let made = unsafe {
            let d2d = D2D1CreateFactory::<ID2D1Factory>(D2D1_FACTORY_TYPE_MULTI_THREADED, Some(&opts)).ok();
            let dw = DWriteCreateFactory::<IDWriteFactory>(DWRITE_FACTORY_TYPE_SHARED).ok();
            d2d.zip(dw)
        };
        *g = made.map(|(d2d, dw)| Factories { d2d, dw });
    }
    g.as_ref().map(|f| (f.d2d.clone(), f.dw.clone()))
}

/// A 32 bpp top-down DIB selected into a memory DC; released on drop. Strictly capped at `1..=MAX_FRAME_DIM` px (W8-07).
pub struct Frame {
    pub dc: HDC,
    bitmap: HBITMAP,
    old: HGDIOBJ,
    pub w: i32,
    pub h: i32,
}

impl Frame {
    pub fn new(w: i32, h: i32) -> Option<Self> {
        if w <= 0 || h <= 0 || w > MAX_FRAME_DIM || h > MAX_FRAME_DIM {
            return None;
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        // SAFETY: memory DC and zeroed DIB section within `1..=MAX_FRAME_DIM`; every failure frees resources.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let mut bits: *mut c_void = std::ptr::null_mut();
            let Ok(bitmap) = CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0) else {
                let _ = DeleteDC(dc);
                return None;
            };
            let old = SelectObject(dc, bitmap.into());
            Some(Self { dc, bitmap, old, w, h })
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        // SAFETY: DC and bitmap created in `new`, released once.
        unsafe {
            SelectObject(self.dc, self.old);
            let _ = DeleteObject(self.bitmap.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

/// Hands `frame` to a layered window at (`x`, `y`).
pub fn present(hwnd: HWND, frame: &Frame, x: i32, y: i32) -> bool {
    let dst = POINT { x, y };
    let size = SIZE { cx: frame.w, cy: frame.h };
    let src = POINT { x: 0, y: 0 };
    let blend = BLENDFUNCTION {
        BlendOp: AC_SRC_OVER as u8,
        BlendFlags: 0,
        SourceConstantAlpha: 255,
        AlphaFormat: AC_SRC_ALPHA as u8,
    };
    // SAFETY: window of this thread and live memory DC.
    unsafe {
        UpdateLayeredWindow(
            hwnd,
            None,
            Some(&dst),
            Some(&size),
            Some(frame.dc),
            Some(&src),
            COLORREF(0),
            Some(&blend),
            ULW_ALPHA,
        )
    }
    .is_ok()
}

/// Replaces a layered window's surface with a 1×1 transparent blank frame without moving it.
pub fn present_blank(hwnd: HWND, blank: &Frame) -> bool {
    let size = SIZE { cx: blank.w, cy: blank.h };
    let src = POINT { x: 0, y: 0 };
    let blend = BLENDFUNCTION {
        BlendOp: AC_SRC_OVER as u8,
        BlendFlags: 0,
        SourceConstantAlpha: 255,
        AlphaFormat: AC_SRC_ALPHA as u8,
    };
    // SAFETY: as `present`, keeping the window where it is.
    unsafe {
        UpdateLayeredWindow(
            hwnd,
            None,
            None,
            Some(&size),
            Some(blank.dc),
            Some(&src),
            COLORREF(0),
            Some(&blend),
            ULW_ALPHA,
        )
    }
    .is_ok()
}
