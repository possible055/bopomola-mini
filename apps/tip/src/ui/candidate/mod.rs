mod capture;
pub mod layout;
mod render;
#[cfg(test)]
mod tests;
pub(crate) mod uielem;
#[cfg(test)]
mod uielem_tests;
pub mod visibility;
mod window;

#[cfg(test)]
pub(crate) use capture::{GuiCaret, gui_thread_caret_from_info};
pub use capture::{capture, host_is_browser};
pub use render::prewarm;
pub use window::{attempted, clear_interactive_and_zero_now, is_passive_shown, is_waiting, set_waiting};
#[cfg(test)]
pub use window::{interactive_cache_empty_for_test, window_for_test};

use crate::guard;
use crate::ui::gfx::{self, DpiScope};
use layout::{FooterSpec, Metrics, Mode, Rect};
use render::{DrawRequest, draw_mode};
use std::cell::Cell;
use std::rc::Rc;
use window::{
    HoverSnap, STATE, announce, clear_d2d_state_and_zero_now, destroy_window, ensure_window, hide_d2d_only,
    is_d2d_shown, park_for_dpi, set_shown, state,
};
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::TextServices::{ITfDocumentMgr, ITfUIElementMgr};
use windows::Win32::UI::WindowsAndMessaging::{
    EVENT_OBJECT_IME_CHANGE, EVENT_OBJECT_IME_SHOW, HWND_TOPMOST, SW_HIDE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
    SWP_SHOWWINDOW, SetWindowPos, ShowWindow,
};

thread_local! {
    /// The side the popup last took for the open composition: `true` above the text.
    static ABOVE: Cell<bool> = const { Cell::new(false) };
    /// The keypad covers the popup: it is kept up to date but not on the screen.
    static HELD: Cell<bool> = const { Cell::new(false) };
}

/// Takes the popup off the screen, without ending it, until `release`.
pub fn hold() {
    if !HELD.replace(true)
        && let Some((hwnd, _, true)) = state()
        && gfx::mine(hwnd)
    {
        // SAFETY: this thread's window.
        unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
        }
    }
}

pub fn release() {
    if HELD.replace(false)
        && let Some((hwnd, _, true)) = state()
        && gfx::mine(hwnd)
    {
        put_on_screen(hwnd);
    }
}

fn put_on_screen(hwnd: HWND) {
    // SAFETY: this thread's window; shown without activation (`SWP_NOACTIVATE`).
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
}

/// The composition ended: the next popup chooses its side anew.
pub fn forget_side() {
    ABOVE.set(false);
}

/// One update of the popup window / UILess element, built inside an edit session (`capture`) and presented outside it.
/// Intentionally omits `Debug` and zeroes candidate buffers on `Drop` (R2 / W8-04).
pub struct Show {
    /// Anchor text rectangle from `GetTextExt` (active span's first scalar, falling back to full composition; `None` if unavailable; UILess can still present when `selected.is_some()`).
    pub rect: Option<RECT>,
    /// Window from `ITfContextView::GetWnd` (only used when belonging to this thread).
    pub owner: HWND,
    /// Document manager for `ITfCandidateListUIElement::GetDocumentMgr`.
    pub doc_mgr: Option<ITfDocumentMgr>,
    pub items: Vec<Vec<u16>>,
    /// `None` for passive prediction row (never opens UIElement); `Some(i)` for candidate window or entered prediction row.
    pub selected: Option<usize>,
    pub mode: Mode,
    pub columns: u8,
    pub letters: bool,
    pub candidate_first: u32,
    pub candidate_total: u32,
    pub key_scheme: u8,
    /// User candidate window size preset (`0` standard 100%, `1` large 115%, `2` extra-large 130%).
    pub candidate_size: u8,
    /// Whether the settings gear button is permitted by the caller token (W8-01).
    pub show_settings: bool,
    /// True when `capture` fell back (`CompAnchorCache`, `GetGUIThreadInfo`, or `rect == None`) and needs `OnLayoutChange` retry.
    pub needs_layout_retry: bool,
    /// Precomputed pure UTF-16 anchor `(start, len)` for `OnLayoutChange` -> `ASYNC_READ` re-query (zero text, R2).
    pub anchor_span: Option<(u32, u32)>,
}

impl Drop for Show {
    fn drop(&mut self) {
        for item in &mut self.items {
            uielem::zero_u16_slice(item.as_mut_slice());
        }
        self.needs_layout_retry = false;
        self.anchor_span = None;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CandAction {
    Pick(u32),
    Page(i8),
    Expand {
        vertical: bool,
    },
    Settings,
    /// A symbol of the keypad, put into the composition.
    Symbol(char),
}

pub type ActionCb = Rc<dyn Fn(CandAction)>;

/// Presents `v` through `ITfUIElementMgr` (when `selected.is_some()`) and/or the DLL's D2D popup,
/// strictly outside any edit session (W8-04, W8-07).
pub fn present_ui(mgr: Option<&ITfUIElementMgr>, v: Show, on_action: Option<ActionCb>) -> Option<Show> {
    present_with_result(mgr, v, on_action).0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Presented {
    D2d,
    Tsf,
}

pub(crate) fn present_with_result(
    mgr: Option<&ITfUIElementMgr>,
    v: Show,
    on_action: Option<ActionCb>,
) -> (Option<Show>, Option<Presented>) {
    uielem::bump_hide_gen_and_cancel();
    if let Some(sel) = v.selected {
        match uielem::update_or_begin(mgr, &v.items, sel, v.columns, v.doc_mgr.clone()) {
            uielem::Decision::HostDraws => {
                hide_d2d_only();
                return (None, Some(Presented::Tsf));
            }
            uielem::Decision::Stale => return (None, None),
            uielem::Decision::DrawD2D => {}
        }
    } else {
        uielem::end_active();
    }
    let drawn = show_with_action(&v, on_action);
    let retry = v.needs_layout_retry && (drawn || v.rect.is_none());
    (retry.then_some(v), drawn.then_some(Presented::D2d))
}

/// Draws `v` directly in the D2D popup window without an action callback (used by tests).
#[cfg_attr(not(test), allow(dead_code))]
pub fn show(v: Show) {
    let _ = show_with_action(&v, None);
}

/// Draws `v` and shows/moves the D2D window, registering `on_action` in thread-local `STATE`.
/// Returns `true` iff the frame was drawn and presented.
pub fn show_with_action(v: &Show, on_action: Option<ActionCb>) -> bool {
    uielem::bump_hide_gen_and_cancel();
    let drawn = guard::run(
        false,
        || show_inner(v, on_action),
        || {
            hide_d2d_only();
            uielem::clear_cache_now();
        },
    );
    if !drawn {
        hide_d2d_only();
        uielem::end_active();
    }
    drawn
}

fn show_inner(v: &Show, on_action: Option<ActionCb>) -> bool {
    let Some(v_rect) = v.rect else { return false };
    let owner = gfx::pick_owner(v.owner);
    let v_rect = gfx::on_screen(owner, v_rect);
    let _dpi = DpiScope::enter();
    let Some((d2d, dw)) = gfx::factories() else { return false };
    let Some(hwnd) = ensure_window(owner, v_rect.left, v_rect.bottom) else { return false };
    // SAFETY: plain queries and move of this thread's window.
    let (work, dpi) = unsafe {
        let mon = MonitorFromRect(&v_rect, MONITOR_DEFAULTTONEAREST);
        park_for_dpi(hwnd, v_rect.left, v_rect.bottom, mon);
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        if !GetMonitorInfoW(mon, &mut mi).as_bool() {
            return false;
        }
        (mi.rcWork, GetDpiForWindow(hwnd))
    };
    let work = Rect { left: work.left, top: work.top, right: work.right, bottom: work.bottom };
    let work_w = work.right.saturating_sub(work.left);
    let work_h = work.bottom.saturating_sub(work.top);
    let m = Metrics::for_size(dpi, v.candidate_size);
    let light = gfx::light_theme();
    let footer = FooterSpec::from_parts(v.mode, v.candidate_first, v.candidate_total, v.key_scheme, v.show_settings);
    let req = DrawRequest {
        mode: v.mode,
        items: &v.items,
        selected: v.selected,
        letters: v.letters,
        hover: None,
        footer,
        light,
        work_w,
        work_h,
    };
    let Some((frame, regions)) = draw_mode(&d2d, &dw, &m, &req) else {
        return false;
    };
    let comp = Rect { left: v_rect.left, top: v_rect.top, right: v_rect.right, bottom: v_rect.bottom };
    let (x, y, above) = layout::place(comp, frame.w, frame.h, work, ABOVE.get());
    if !gfx::present(hwnd, &frame, x, y) {
        return false;
    }
    ABOVE.set(above);
    let passive = matches!(v.mode, Mode::VerticalPred | Mode::HorizontalPred) && v.selected.is_none();
    let multi_page = v.mode.is_candidate_window() && footer.multi_page;
    let hover_snap = HoverSnap {
        items: v.items.clone(),
        mode: v.mode,
        letters: v.letters,
        selected: v.selected,
        footer,
        metrics: m,
        light,
        work_w,
        work_h,
        x,
        y,
    };
    STATE.with(|s| {
        if let Ok(mut g) = s.try_borrow_mut()
            && let Some(st) = g.as_mut()
        {
            st.hover_snap = Some(hover_snap);
            st.passive = passive;
            st.waiting = false;
            st.mode = Some(v.mode);
            st.multi_page = multi_page;
            st.regions = regions;
            st.pressed = None;
            st.hover = None;
            st.tracking_leave = false;
            st.wheel_accum = 0;
            st.on_action = on_action;
        }
    });
    let was_shown = state().is_some_and(|(_, _, s)| s);
    if !was_shown {
        if !HELD.get() {
            put_on_screen(hwnd);
        }
        set_shown(true);
    }
    announce(hwnd, if was_shown { EVENT_OBJECT_IME_CHANGE } else { EVENT_OBJECT_IME_SHOW });
    true
}

/// Hides both UILess (`EndUIElement`) and the D2D popup window, zeroing all caches (strictly outside edit sessions).
pub fn hide() {
    guard::run(
        (),
        || {
            uielem::end_active();
            hide_d2d_only();
        },
        || {
            clear_d2d_state_and_zero_now();
            uielem::clear_cache_now();
        },
    )
}

/// Deferred hide for code running INSIDE a TSF edit session (`OnCompositionTerminated`, `PollSession::give_up`).
pub fn hide_later() {
    uielem::bump_hide_gen_and_cancel();
    uielem::clear_cache_now();
    clear_d2d_state_and_zero_now();
    if uielem::has_active() || is_d2d_shown() {
        uielem::schedule_hide_later(hide_d2d_only);
    }
}

/// The text service is deactivated: end UIElement, hide and destroy this thread's window, zeroing all caches.
pub fn destroy() {
    guard::run(
        (),
        || {
            uielem::end_active();
            hide_d2d_only();
            destroy_window();
        },
        || {
            clear_d2d_state_and_zero_now();
            uielem::clear_cache_now();
        },
    )
}
