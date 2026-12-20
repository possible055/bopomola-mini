//! Focusless layered Win32 popup for the temporary ASCII / Zhuyin mode hint (`「中」` / `「英」`, WIN-W3 §1.3).
//!
//! - Uses `WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_LAYERED`.
//! - Renders Shanjie's signature Vermilion Seal（朱紅印章）visual style:
//!   - Chinese (`「中」`, `U+4E2D`): filled vermilion seal with crisp white glyph.
//!   - English (`「英」`, `U+82F1`): hollow 2-DIP vermilion seal frame with warm paper/ink fill and vermilion glyph.
//! - Auto-hides after 1.0 s via `WM_TIMER`.
//! - Never logs any text, never sets a window title, and is completely suppressed on `PASSWORD_OR_PIN`
//!   input scopes, Edit/RichEdit `ES_PASSWORD`, `FAIL_CLOSED` sampling errors, `PASSWORD_MANAGERS`, and `TF_TMAE_SECUREMODE`.
//! - Protected against DLL unload via `modehint::attempted()` in `dll::DllCanUnloadNow()` and cleaned up
//!   via `modehint::destroy()` in `tip::deactivate()`.

use super::candidate::layout::Rect;

/// `'中'` (`U+4E2D`) shown for Chinese mode (`ascii == false`), matching macOS §9.4.
pub const GLYPH_CHINESE: u16 = 0x4E2D;
/// `'英'` (`U+82F1`) shown for English mode (`ascii == true`), matching macOS §9.4.
pub const GLYPH_ENGLISH: u16 = 0x82F1;
/// `'簡'` (`U+7C21`) shown when toggling Simplified Chinese output on (`Ctrl+Alt+G`).
pub const GLYPH_SIMPLIFIED: u16 = 0x7C21;
/// `'繁'` (`U+7E41`) shown when toggling Simplified Chinese output off (`Ctrl+Alt+G`).
pub const GLYPH_TRADITIONAL: u16 = 0x7E41;

/// Shanjie light-theme vermilion seal color (`#B83A2E`, matched to `windows/setup-ui/src/theme.rs`).
pub const SEAL_VERMILION_LIGHT: u32 = 0xB83A2E;
/// Subtle darker vermilion rim (`#9A2F25`) so the filled light seal keeps crisp edge contrast against light surfaces.
pub const SEAL_VERMILION_LIGHT_RIM: u32 = 0x9A2F25;
/// Shanjie dark-theme vermilion seal color (`#D4553F`, matched to `windows/setup-ui/src/theme.rs`).
pub const SEAL_VERMILION_DARK: u32 = 0xD4553F;
/// Warm luminous rim (`#E6735F`) so the filled dark seal separates cleanly from dark backgrounds.
pub const SEAL_VERMILION_DARK_RIM: u32 = 0xE6735F;
/// Crisp white glyph color (`#FFFFFF`) on the filled vermilion Chinese seal.
pub const SEAL_FILLED_FG: u32 = 0xFFFFFF;
/// Warm paper background (`#FFF9F7`) inside the hollow light-theme English seal, avoiding harsh pure white.
pub const SEAL_HOLLOW_BG_LIGHT: u32 = 0xFFF9F7;
/// Warm dark ink background (`#241D1C`) inside the hollow dark-theme English seal.
pub const SEAL_HOLLOW_BG_DARK: u32 = 0x241D1C;
/// 1-DIP border thickness for the filled Chinese seal rim.
pub const SEAL_FILLED_BORDER_DIP: i32 = 1;
/// 2-DIP vermilion frame thickness for the hollow English seal so it stays unmistakable at 100%+ DPI.
pub const SEAL_HOLLOW_BORDER_DIP: i32 = 2;

/// Visual style of the vermilion seal popup for `(ascii, light)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SealStyle {
    pub bg: u32,
    pub border: u32,
    pub fg: u32,
    pub border_dip: i32,
}

/// Returns the UTF-16 code unit for the mode hint glyph (`'英'` when `ascii`, `'中'` otherwise).
pub const fn mode_hint_glyph(ascii: bool) -> u16 {
    if ascii {
        GLYPH_ENGLISH
    } else {
        GLYPH_CHINESE
    }
}

/// Returns the UTF-16 code unit for the Simplified/Traditional output toggle glyph (`'簡'` when `simplified`, `'繁'` otherwise).
pub const fn simplified_hint_glyph(simplified: bool) -> u16 {
    if simplified {
        GLYPH_SIMPLIFIED
    } else {
        GLYPH_TRADITIONAL
    }
}

/// Returns Shanjie's Vermilion Seal style for `(ascii, light)`.
pub const fn seal_style(ascii: bool, light: bool) -> SealStyle {
    match (ascii, light) {
        (false, true) => SealStyle {
            bg: SEAL_VERMILION_LIGHT,
            border: SEAL_VERMILION_LIGHT_RIM,
            fg: SEAL_FILLED_FG,
            border_dip: SEAL_FILLED_BORDER_DIP,
        },
        (false, false) => SealStyle {
            bg: SEAL_VERMILION_DARK,
            border: SEAL_VERMILION_DARK_RIM,
            fg: SEAL_FILLED_FG,
            border_dip: SEAL_FILLED_BORDER_DIP,
        },
        (true, true) => SealStyle {
            bg: SEAL_HOLLOW_BG_LIGHT,
            border: SEAL_VERMILION_LIGHT,
            fg: SEAL_VERMILION_LIGHT,
            border_dip: SEAL_HOLLOW_BORDER_DIP,
        },
        (true, false) => SealStyle {
            bg: SEAL_HOLLOW_BG_DARK,
            border: SEAL_VERMILION_DARK,
            fg: SEAL_VERMILION_DARK,
            border_dip: SEAL_HOLLOW_BORDER_DIP,
        },
    }
}

/// Places the `w x h` mode hint above `anchor` whenever `work` has room above (avoiding overlap with
/// candidate/prediction popups below the caret), falling back below `anchor` near the top edge of `work`.
pub fn place_mode_hint(anchor: Rect, w: i32, h: i32, work: Rect) -> (i32, i32) {
    let above = anchor.top.saturating_sub(h);
    let y = if above >= work.top { above } else { anchor.bottom.min(work.bottom.saturating_sub(h)) }.max(work.top);
    let x = if anchor.left.saturating_add(w) > work.right { work.right.saturating_sub(w) } else { anchor.left };
    (x.max(work.left), y)
}

mod win_impl {
    use super::{mode_hint_glyph, place_mode_hint, seal_style, simplified_hint_glyph};
    use crate::com::dll;
    use crate::guard;
    use crate::input::{appinfo, privacy_gate};
    use crate::tsf::SelGuard;
    use crate::ui::candlayout::{self, Metrics, Rect};
    use crate::ui::gfx::{self, color, origin, rounded, DpiScope, Frame};
    use crate::ui::langbar;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Once;
    use windows::core::{w, BOOL, PCWSTR};
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;
    use windows::Win32::Graphics::Direct2D::{
        ID2D1Factory, ID2D1SolidColorBrush, D2D1_DRAW_TEXT_OPTIONS, D2D1_DRAW_TEXT_OPTIONS_CLIP,
        D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
    };
    use windows::Win32::Graphics::DirectWrite::{
        IDWriteFactory, IDWriteTextFormat, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
        DWRITE_FONT_WEIGHT_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER,
        DWRITE_WORD_WRAPPING_NO_WRAP,
    };
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromRect, MONITORINFO, MONITOR_DEFAULTTONEAREST};
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::TextServices::{ITfComposition, ITfContext, TF_DEFAULT_SELECTION};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, KillTimer, RegisterClassExW, SetTimer, SetWindowPos,
        ShowWindow, HWND_TOPMOST, MA_NOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOREDRAW, SWP_NOSIZE, SWP_NOZORDER,
        SWP_SHOWWINDOW, SW_HIDE, WM_MOUSEACTIVATE, WM_NCDESTROY, WM_SETTINGCHANGE, WM_TIMER, WNDCLASSEXW,
        WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    };

    const CLASS_NAME: PCWSTR = w!("BopoMolaMiniModeHint");
    const HIDE_TIMER: usize = 1;
    const AUTO_HIDE_MS: u32 = 1000;

    /// Target screen position and owner window read inside an edit session.
    pub struct HintTarget {
        pub rect: RECT,
        pub owner: HWND,
    }

    /// Captures the caret/composition rectangle inside an edit session (`comp.is_none()` reads `GetSelection`
    /// and cleanly releases `ManuallyDrop`). Suppresses `GetTextExt` and returns `None` in password/PIN fields,
    /// Win32 Edit/RichEdit `ES_PASSWORD` controls, fail-closed `InputScope` errors, and password-manager processes
    /// (`privacy_gate` + `appinfo`).
    pub fn capture_from_context(ec: u32, ctx: &ITfContext, comp: Option<&ITfComposition>) -> Option<HintTarget> {
        if appinfo::process_info().is_none_or(|i| i.privacy_blocked) {
            return None;
        }
        // SAFETY: live TSF interfaces inside a valid edit session `ec`.
        unsafe {
            let comp_range = comp.and_then(|c| c.GetRange().ok());
            if comp.is_some() && comp_range.is_none() {
                return None;
            }
            if privacy_gate::sample_context(ec, ctx, comp_range.as_ref()).blocks_hint() {
                return None;
            }
            let range = match comp_range {
                Some(r) => r,
                None => {
                    let mut sel = SelGuard::new();
                    let mut fetched = 0u32;
                    if ctx.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel.0, &mut fetched).is_err() || fetched == 0 {
                        return None;
                    }
                    sel.0[0].range.take()?
                }
            };
            let view = ctx.GetActiveView().ok()?;
            let mut rect = RECT::default();
            let mut clipped = BOOL(0);
            view.GetTextExt(ec, &range, &mut rect, &mut clipped).ok()?;
            let owner = view.GetWnd().unwrap_or_default();
            Some(HintTarget { rect, owner })
        }
    }

    struct State {
        hwnd: HWND,
        owner: HWND,
        shown: bool,
    }

    thread_local! {
        static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    static CLASS: Once = Once::new();
    static CLASS_OK: AtomicBool = AtomicBool::new(false);

    /// Returns `true` once the mode hint window class registration has been attempted (guards `DllCanUnloadNow`).
    pub fn attempted() -> bool {
        CLASS.is_completed()
    }

    fn state() -> Option<(HWND, HWND, bool)> {
        STATE.with(|s| s.try_borrow().ok().and_then(|g| g.as_ref().map(|st| (st.hwnd, st.owner, st.shown))))
    }

    fn set_shown(shown: bool) {
        STATE.with(|s| {
            if let Ok(mut g) = s.try_borrow_mut() {
                if let Some(st) = g.as_mut() {
                    st.shown = shown;
                }
            }
        });
    }

    fn register_class() -> bool {
        CLASS.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(wnd_proc),
                hInstance: dll::module().into(),
                lpszClassName: CLASS_NAME,
                ..Default::default()
            };
            // SAFETY: class belongs to this DLL, never unregistered while DLL stays loaded (`attempted()`).
            CLASS_OK.store(unsafe { RegisterClassExW(&wc) } != 0, Ordering::Release);
        });
        CLASS_OK.load(Ordering::Acquire)
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        guard::run(
            LRESULT(0),
            || match msg {
                WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
                WM_NCDESTROY => {
                    STATE.with(|s| {
                        if let Ok(mut g) = s.try_borrow_mut() {
                            if g.as_ref().is_some_and(|st| st.hwnd == hwnd) {
                                *g = None;
                            }
                        }
                    });
                    // SAFETY: default procedure for this window message.
                    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
                }
                WM_SETTINGCHANGE => {
                    if gfx::is_immersive_color_set(lparam) {
                        gfx::invalidate_light_theme();
                        langbar::notify_theme_changed_on_thread();
                    }
                    // SAFETY: default procedure.
                    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
                }
                WM_TIMER if wparam.0 == HIDE_TIMER => {
                    // SAFETY: own timer.
                    unsafe {
                        let _ = KillTimer(Some(hwnd), HIDE_TIMER);
                    }
                    hide_now();
                    LRESULT(0)
                }
                // SAFETY: default procedure.
                _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
            },
            || {},
        )
    }

    fn text_format(dw: &IDWriteFactory, px: i32) -> Option<IDWriteTextFormat> {
        // SAFETY: DirectWrite calls with live arguments.
        unsafe {
            let f = dw
                .CreateTextFormat(
                    gfx::FONT,
                    None,
                    DWRITE_FONT_WEIGHT_BOLD,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    px.max(1) as f32,
                    gfx::LOCALE,
                )
                .ok()?;
            f.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP).ok()?;
            f.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER).ok()?;
            f.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER).ok()?;
            Some(f)
        }
    }

    #[derive(Clone, Copy)]
    enum HintKind {
        Mode { ascii: bool },
        Simplified { simplified: bool },
    }

    fn draw(
        d2d: &ID2D1Factory,
        dw: &IDWriteFactory,
        m: &Metrics,
        dpi: u32,
        kind: HintKind,
        light: bool,
    ) -> Option<Frame> {
        let (style, glyph_u16) = match kind {
            HintKind::Mode { ascii } => (seal_style(ascii, light), mode_hint_glyph(ascii)),
            HintKind::Simplified { simplified } => (seal_style(false, light), simplified_hint_glyph(simplified)),
        };
        let border_px = candlayout::scale(style.border_dip, dpi).max(1);
        let (w, h) = m.mode_hint_size();
        let frame = Frame::new(w, h)?;
        let glyph: [u16; 1] = [glyph_u16];
        let fmt = text_format(dw, m.number_font_px)?;
        let props = gfx::render_target_props();
        // SAFETY: software DC render target bound to `frame.dc` within this function.
        unsafe {
            let layout = dw.CreateTextLayout(&glyph, &fmt, w as f32, h as f32).ok()?;
            let rt = d2d.CreateDCRenderTarget(&props).ok()?;
            rt.BindDC(frame.dc, &RECT { left: 0, top: 0, right: w, bottom: h }).ok()?;
            rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
            let brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(&color(style.border), None).ok()?;
            let opts =
                D2D1_DRAW_TEXT_OPTIONS(D2D1_DRAW_TEXT_OPTIONS_CLIP.0 | D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT.0);
            rt.BeginDraw();
            rt.Clear(Some(&D2D1_COLOR_F::default()));
            let outer = Rect { left: 0, top: 0, right: w, bottom: h };
            rt.FillRoundedRectangle(&rounded(outer, m.window_radius), &brush);
            brush.SetColor(&color(style.bg));
            let inner = Rect { left: border_px, top: border_px, right: w - border_px, bottom: h - border_px };
            rt.FillRoundedRectangle(&rounded(inner, (m.window_radius - border_px).max(0)), &brush);
            brush.SetColor(&color(style.fg));
            rt.DrawTextLayout(origin(0.0, 0.0), &layout, &brush, opts);
            rt.EndDraw(None, None).ok()?;
        }
        Some(frame)
    }

    fn destroy_window() {
        let taken = STATE.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.take()));
        if let Some(st) = taken {
            if gfx::mine(st.hwnd) {
                // SAFETY: window of this thread.
                unsafe {
                    let _ = KillTimer(Some(st.hwnd), HIDE_TIMER);
                    let _ = DestroyWindow(st.hwnd);
                }
            }
        }
    }

    fn ensure_window(owner: HWND, x: i32, y: i32) -> Option<HWND> {
        if let Some((h, o, _)) = state() {
            if gfx::mine(h) && o == owner {
                return Some(h);
            }
            destroy_window();
        }
        if !register_class() {
            return None;
        }
        let ex = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT;
        // SAFETY: window of this DLL's class, empty title (R2), no creation param.
        let hwnd = unsafe {
            CreateWindowExW(
                ex,
                CLASS_NAME,
                PCWSTR::null(),
                WS_POPUP,
                x,
                y,
                1,
                1,
                (!owner.0.is_null()).then_some(owner),
                None,
                Some(dll::module().into()),
                None,
            )
        }
        .ok()?;
        STATE.with(|s| {
            if let Ok(mut g) = s.try_borrow_mut() {
                *g = Some(State { hwnd, owner, shown: false });
            }
        });
        Some(hwnd)
    }

    /// Shows `"英"` (`ascii == true`) or `"中"` (`ascii == false`) near `target`, auto-hiding after 1.0 s.
    pub fn show(target: HintTarget, ascii: bool) {
        if !guard::run(false, || show_inner(target, HintKind::Mode { ascii }), hide_now) {
            hide();
        }
    }

    /// Shows `"簡"` (`simplified == true`) or `"繁"` (`simplified == false`) in filled Vermilion Seal style
    /// near `target`, auto-hiding after 1.0 s (closed API; R2 / S11).
    pub fn show_simplified(target: HintTarget, simplified: bool) {
        if !guard::run(false, || show_inner(target, HintKind::Simplified { simplified }), hide_now) {
            hide();
        }
    }

    fn show_inner(target: HintTarget, kind: HintKind) -> bool {
        if let Some((h, _, _)) = state() {
            if gfx::mine(h) {
                // SAFETY: own window timer.
                unsafe {
                    let _ = KillTimer(Some(h), HIDE_TIMER);
                }
            }
        }
        let _dpi = DpiScope::enter();
        let Some((d2d, dw)) = gfx::factories() else { return false };
        let owner = gfx::pick_owner(target.owner);
        let Some(hwnd) = ensure_window(owner, target.rect.left, target.rect.bottom) else { return false };
        // SAFETY: moves window to target monitor to read DPI and monitor work area.
        let (work, dpi) = unsafe {
            let _ = SetWindowPos(
                hwnd,
                None,
                target.rect.left,
                target.rect.bottom,
                0,
                0,
                SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOREDRAW,
            );
            let mon = MonitorFromRect(&target.rect, MONITOR_DEFAULTTONEAREST);
            let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
            if !GetMonitorInfoW(mon, &mut mi).as_bool() {
                return false;
            }
            (mi.rcWork, GetDpiForWindow(hwnd))
        };
        let work = Rect { left: work.left, top: work.top, right: work.right, bottom: work.bottom };
        let dpi = candlayout::sane_dpi(dpi);
        let m = Metrics::new(dpi);
        let Some(frame) = draw(&d2d, &dw, &m, dpi, kind, gfx::light_theme()) else { return false };
        let anchor =
            Rect { left: target.rect.left, top: target.rect.top, right: target.rect.right, bottom: target.rect.bottom };
        let (x, y) = place_mode_hint(anchor, frame.w, frame.h, work);
        if !gfx::present(hwnd, &frame, x, y) {
            return false;
        }
        let was_shown = state().is_some_and(|(_, _, s)| s);
        if !was_shown {
            // SAFETY: non-activating topmost show.
            unsafe {
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
            set_shown(true);
        }
        // SAFETY: own window timer.
        unsafe {
            let _ = SetTimer(Some(hwnd), HIDE_TIMER, AUTO_HIDE_MS, None);
        }
        true
    }

    /// Hides the mode hint popup if currently visible.
    pub fn hide() {
        guard::run((), hide_now, || {});
    }

    fn hide_now() {
        let Some((h, _, shown)) = state() else { return };
        if !shown || !gfx::mine(h) {
            return;
        }
        set_shown(false);
        // SAFETY: own timer and window.
        unsafe {
            let _ = KillTimer(Some(h), HIDE_TIMER);
        }
        if let Some(blank) = Frame::new(1, 1) {
            let _ = gfx::present_blank(h, &blank);
        }
        // SAFETY: own window.
        unsafe {
            let _ = ShowWindow(h, SW_HIDE);
        }
    }

    /// Stops timers and destroys this thread's mode hint popup on `Deactivate`.
    pub fn destroy() {
        guard::run(
            (),
            || {
                hide_now();
                destroy_window();
            },
            || {},
        );
    }

    /// For `r2_tests`: returns `(hwnd, shown)` if the window currently exists on this thread.
    #[cfg(test)]
    pub fn window_for_test() -> Option<(HWND, bool)> {
        state().map(|(h, _, s)| (h, s))
    }
}

#[cfg(test)]
pub use win_impl::window_for_test;
pub use win_impl::{attempted, capture_from_context, destroy, hide, show, show_simplified, HintTarget};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_hint_glyph_returns_chinese_and_english_chars() {
        assert_eq!(mode_hint_glyph(false), 0x4E2D);
        assert_eq!(char::from_u32(u32::from(mode_hint_glyph(false))), Some('中'));
        assert_eq!(mode_hint_glyph(true), 0x82F1);
        assert_eq!(char::from_u32(u32::from(mode_hint_glyph(true))), Some('英'));
    }

    #[test]
    fn simplified_hint_glyph_returns_simplified_and_traditional_chars() {
        assert_eq!(GLYPH_SIMPLIFIED, 0x7C21);
        assert_eq!(GLYPH_TRADITIONAL, 0x7E41);
        assert_eq!(simplified_hint_glyph(true), GLYPH_SIMPLIFIED);
        assert_eq!(char::from_u32(u32::from(simplified_hint_glyph(true))), Some('簡'));
        assert_eq!(simplified_hint_glyph(false), GLYPH_TRADITIONAL);
        assert_eq!(char::from_u32(u32::from(simplified_hint_glyph(false))), Some('繁'));
        // Distinct from Chinese/English mode glyphs.
        assert_ne!(GLYPH_SIMPLIFIED, GLYPH_CHINESE);
        assert_ne!(GLYPH_SIMPLIFIED, GLYPH_ENGLISH);
        assert_ne!(GLYPH_TRADITIONAL, GLYPH_CHINESE);
        assert_ne!(GLYPH_TRADITIONAL, GLYPH_ENGLISH);
    }

    #[test]
    fn seal_style_vermilion_filled_vs_hollow_across_themes() {
        let zh_light = seal_style(false, true);
        assert_eq!(zh_light, SealStyle { bg: 0xB83A2E, border: 0x9A2F25, fg: 0xFFFFFF, border_dip: 1 });

        let zh_dark = seal_style(false, false);
        assert_eq!(zh_dark, SealStyle { bg: 0xD4553F, border: 0xE6735F, fg: 0xFFFFFF, border_dip: 1 });

        let en_light = seal_style(true, true);
        assert_eq!(en_light, SealStyle { bg: 0xFFF9F7, border: 0xB83A2E, fg: 0xB83A2E, border_dip: 2 });

        let en_dark = seal_style(true, false);
        assert_eq!(en_dark, SealStyle { bg: 0x241D1C, border: 0xD4553F, fg: 0xD4553F, border_dip: 2 });

        // Filled vs hollow styles are distinctly separated in background, foreground, and rim thickness.
        assert_ne!(zh_light.bg, en_light.bg);
        assert_ne!(zh_light.fg, en_light.fg);
        assert_ne!(zh_light.border_dip, en_light.border_dip);
        assert_ne!(zh_dark.bg, en_dark.bg);
        assert_ne!(zh_dark.fg, en_dark.fg);
        assert_ne!(zh_dark.border_dip, en_dark.border_dip);
    }

    #[test]
    fn place_mode_hint_prefers_above_caret_and_clamps_to_work_area() {
        let work = Rect { left: 0, top: 0, right: 1920, bottom: 1040 };
        // Room above caret: places above anchor.top (never overlapping candidate window below anchor.bottom).
        let anchor = Rect { left: 300, top: 200, right: 320, bottom: 220 };
        assert_eq!(place_mode_hint(anchor, 28, 28, work), (300, 172));

        // Near top edge: falls back below anchor.bottom.
        let top_anchor = Rect { left: 300, top: 10, right: 320, bottom: 30 };
        assert_eq!(place_mode_hint(top_anchor, 28, 28, work), (300, 30));

        // Near right edge: clamps horizontally inside work.
        let right_anchor = Rect { left: 1910, top: 200, right: 1915, bottom: 220 };
        assert_eq!(place_mode_hint(right_anchor, 28, 28, work), (1892, 172));
    }
}
