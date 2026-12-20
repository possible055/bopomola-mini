use super::layout::{self, FooterSpec, HitRegion, HitTarget, Metrics, Mode};
use super::render::{draw_mode, DrawRequest};
use super::{uielem, ActionCb, CandAction};
use crate::com::dll;
use crate::guard;
use crate::ui::gfx::{self, DpiScope, Frame};
use crate::ui::langbar;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Graphics::Gdi::{MonitorFromWindow, HMONITOR, MONITOR_DEFAULTTONEAREST};
use windows::Win32::UI::Accessibility::NotifyWinEvent;
use windows::Win32::UI::Input::KeyboardAndMouse::{TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, IsWindowVisible, RegisterClassExW, SetWindowPos, ShowWindow,
    EVENT_OBJECT_IME_HIDE, MA_NOACTIVATE, OBJID_CLIENT, SWP_NOACTIVATE, SWP_NOREDRAW, SWP_NOSIZE, SWP_NOZORDER,
    SW_HIDE, WM_CANCELMODE, WM_CAPTURECHANGED, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_MOUSEMOVE,
    WM_MOUSEWHEEL, WM_NCDESTROY, WM_SETTINGCHANGE, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};

const WM_MOUSELEAVE: u32 = 0x02A3;
fn class_name() -> PCWSTR {
    static NAME: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    PCWSTR(NAME.get_or_init(|| bopomola_protocol::ids::CANDIDATE_CLASS.encode_utf16().chain([0]).collect()).as_ptr())
}

/// Minimal redraw snapshot for hover highlight while visible. No `Debug`; zeroes every `u16` on clear/drop (W8-04).
pub(super) struct HoverSnap {
    pub(super) items: Vec<Vec<u16>>,
    pub(super) mode: Mode,
    pub(super) selected: Option<usize>,
    pub(super) footer: FooterSpec,
    pub(super) metrics: Metrics,
    pub(super) light: bool,
    pub(super) work_w: i32,
    pub(super) work_h: i32,
    pub(super) x: i32,
    pub(super) y: i32,
}

impl HoverSnap {
    pub(super) fn clear_and_zero(&mut self) {
        for item in &mut self.items {
            uielem::zero_u16_slice(item.as_mut_slice());
            item.clear();
            item.shrink_to_fit();
        }
        self.items.clear();
        self.items.shrink_to_fit();
    }
}

impl Drop for HoverSnap {
    fn drop(&mut self) {
        self.clear_and_zero();
    }
}

pub(super) struct State {
    pub(super) hwnd: HWND,
    pub(super) owner: HWND,
    pub(super) shown: bool,
    pub(super) passive: bool,
    pub(super) waiting: bool,
    pub(super) mode: Option<Mode>,
    pub(super) multi_page: bool,
    pub(super) regions: Vec<HitRegion>,
    pub(super) pressed: Option<HitTarget>,
    pub(super) hover: Option<HitTarget>,
    pub(super) tracking_leave: bool,
    pub(super) wheel_accum: i32,
    pub(super) on_action: Option<ActionCb>,
    pub(super) hover_snap: Option<HoverSnap>,
}

impl State {
    pub(super) fn clear_interactive_and_zero(&mut self) {
        self.passive = false;
        self.waiting = false;
        self.mode = None;
        self.multi_page = false;
        self.regions.clear();
        self.pressed = None;
        self.hover = None;
        self.tracking_leave = false;
        self.wheel_accum = 0;
        self.on_action = None;
        if let Some(mut snap) = self.hover_snap.take() {
            snap.clear_and_zero();
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.clear_interactive_and_zero();
    }
}

thread_local! {
    pub(super) static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    /// Re-entrancy guard preventing nested callback dispatch inside `wnd_proc` (W8-02).
    static DISPATCHING: Cell<bool> = const { Cell::new(false) };
}

struct DispatchGuard;
impl DispatchGuard {
    fn enter() -> Option<Self> {
        DISPATCHING.with(|d| {
            if d.get() {
                None
            } else {
                d.set(true);
                Some(Self)
            }
        })
    }
}
impl Drop for DispatchGuard {
    fn drop(&mut self) {
        DISPATCHING.with(|d| d.set(false));
    }
}

fn dispatch_action(cb: ActionCb, action: CandAction) {
    let Some(_guard) = DispatchGuard::enter() else { return };
    cb(action);
}

static CLASS: Once = Once::new();
static CLASS_OK: AtomicBool = AtomicBool::new(false);

/// The class has been registered (or the attempt failed): the DLL has a window procedure that windows may still use, so it must not unload.
pub fn attempted() -> bool {
    CLASS.is_completed()
}

pub(super) fn state() -> Option<(HWND, HWND, bool)> {
    STATE.with(|s| s.try_borrow().ok().and_then(|g| g.as_ref().map(|st| (st.hwnd, st.owner, st.shown))))
}

pub(super) fn is_d2d_shown() -> bool {
    state().is_some_and(|(_, _, shown)| shown)
}

/// Whether a passive prediction row is currently displayed on this thread.
pub fn is_passive_shown() -> bool {
    STATE.with(|s| s.try_borrow().ok().is_some_and(|g| g.as_ref().is_some_and(|st| st.shown && st.passive)))
}

/// Whether the displayed passive prediction row is currently retained inert (`waiting = true`).
pub fn is_waiting() -> bool {
    STATE.with(|s| s.try_borrow().ok().is_some_and(|g| g.as_ref().is_some_and(|st| st.shown && st.waiting)))
}

/// Marks the currently displayed passive prediction row as inert (`waiting`) or interactive (`!waiting`).
pub fn set_waiting(waiting: bool) {
    STATE.with(|s| {
        if let Ok(mut g) = s.try_borrow_mut() {
            if let Some(st) = g.as_mut() {
                st.waiting = waiting;
                if waiting {
                    st.pressed = None;
                    st.hover = None;
                    st.wheel_accum = 0;
                }
            }
        }
    });
}

pub(super) fn set_shown(shown: bool) {
    STATE.with(|s| {
        if let Ok(mut g) = s.try_borrow_mut() {
            if let Some(st) = g.as_mut() {
                st.shown = shown;
                if !shown {
                    st.passive = false;
                    st.mode = None;
                    st.clear_interactive_and_zero();
                }
            }
        }
    });
}

fn client_xy(lparam: LPARAM) -> (i32, i32) {
    let raw = lparam.0;
    let x = (raw & 0xFFFF) as i16 as i32;
    let y = ((raw >> 16) & 0xFFFF) as i16 as i32;
    (x, y)
}

/// Takes the window out of `STATE` and destroys it (state first: `DestroyWindow` sends `WM_NCDESTROY` to the procedure).
pub(super) fn destroy_window() {
    let taken = STATE.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.take()));
    if let Some(mut st) = taken {
        st.clear_interactive_and_zero();
        if gfx::mine(st.hwnd) {
            // SAFETY: a window of this thread; the procedure runs here.
            unsafe {
                let _ = DestroyWindow(st.hwnd);
            }
        }
    }
}

fn register_class() -> bool {
    CLASS.call_once(|| {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wnd_proc),
            hInstance: dll::module().into(),
            lpszClassName: class_name(),
            cbWndExtra: 0,
            ..Default::default()
        };
        // SAFETY: fully initialised class of this DLL, not global; never unregistered (`attempted()`).
        CLASS_OK.store(unsafe { RegisterClassExW(&wc) } != 0, Ordering::Release);
    });
    CLASS_OK.load(Ordering::Acquire)
}

fn target_to_action(target: HitTarget, mode: Option<Mode>) -> CandAction {
    match target {
        HitTarget::Item(idx) => CandAction::Pick(idx as u32),
        HitTarget::PrevPage => CandAction::Page(-1),
        HitTarget::NextPage => CandAction::Page(1),
        HitTarget::Expand => CandAction::Expand { vertical: matches!(mode, Some(Mode::VerticalCand)) },
        HitTarget::Settings => CandAction::Settings,
    }
}

/// Redraws the currently visible window to reflect an updated `hover` target (only while `shown && !waiting`).
fn redraw_hover() {
    let snap_data = STATE.with(|s| {
        let Ok(g) = s.try_borrow() else { return None };
        let st = g.as_ref()?;
        if !st.shown || st.waiting || !gfx::mine(st.hwnd) {
            return None;
        }
        let snap = st.hover_snap.as_ref()?;
        Some((
            st.hwnd,
            snap.items.clone(),
            snap.mode,
            snap.selected,
            snap.footer,
            snap.metrics,
            snap.light,
            snap.work_w,
            snap.work_h,
            snap.x,
            snap.y,
            st.hover,
        ))
    });
    let Some((hwnd, mut items, mode, selected, footer, m, light, work_w, work_h, x, y, hover)) = snap_data else {
        return;
    };
    let _dpi = DpiScope::enter();
    if let Some((d2d, dw)) = gfx::factories() {
        let req = DrawRequest { mode, items: &items, selected, hover, footer, light, work_w, work_h };
        if let Some((frame, _)) = draw_mode(&d2d, &dw, &m, &req) {
            let _ = gfx::present(hwnd, &frame, x, y);
        }
    }
    for item in &mut items {
        uielem::zero_u16_slice(item.as_mut_slice());
    }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    guard::run(
        LRESULT(0),
        || match msg {
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            WM_MOUSEMOVE => {
                let (x, y) = client_xy(lparam);
                let (need_track, need_redraw) = STATE.with(|s| {
                    let Ok(mut g) = s.try_borrow_mut() else { return (false, false) };
                    let Some(st) = g.as_mut() else { return (false, false) };
                    if st.hwnd != hwnd || !st.shown || st.waiting {
                        return (false, false);
                    }
                    let track = !st.tracking_leave;
                    if track {
                        st.tracking_leave = true;
                    }
                    let next = layout::hit_test_regions(&st.regions, x, y);
                    let changed = next != st.hover;
                    if changed {
                        st.hover = next;
                    }
                    (track, changed)
                });
                if need_track {
                    let mut tme = TRACKMOUSEEVENT {
                        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: hwnd,
                        dwHoverTime: 0,
                    };
                    // SAFETY: valid local `TRACKMOUSEEVENT` for this thread's window.
                    if unsafe { TrackMouseEvent(&mut tme) }.is_err() {
                        STATE.with(|s| {
                            if let Ok(mut g) = s.try_borrow_mut() {
                                if let Some(st) = g.as_mut() {
                                    if st.hwnd == hwnd {
                                        st.tracking_leave = false;
                                    }
                                }
                            }
                        });
                    }
                }
                if need_redraw {
                    redraw_hover();
                }
                LRESULT(0)
            }
            WM_MOUSELEAVE => {
                let need_redraw = STATE.with(|s| {
                    let Ok(mut g) = s.try_borrow_mut() else { return false };
                    let Some(st) = g.as_mut() else { return false };
                    if st.hwnd != hwnd {
                        return false;
                    }
                    st.tracking_leave = false;
                    st.hover.take().is_some() && st.shown && !st.waiting
                });
                if need_redraw {
                    redraw_hover();
                }
                LRESULT(0)
            }
            WM_LBUTTONDOWN => {
                let (x, y) = client_xy(lparam);
                STATE.with(|s| {
                    if let Ok(mut g) = s.try_borrow_mut() {
                        if let Some(st) = g.as_mut() {
                            if st.hwnd == hwnd && st.shown && !st.waiting {
                                st.pressed = layout::hit_test_regions(&st.regions, x, y);
                            } else {
                                st.pressed = None;
                            }
                        }
                    }
                });
                LRESULT(0)
            }
            WM_LBUTTONUP => {
                let (x, y) = client_xy(lparam);
                let hit = STATE.with(|s| {
                    s.try_borrow_mut().ok().and_then(|mut g| {
                        let st = g.as_mut()?;
                        let down = st.pressed.take()?;
                        if st.hwnd == hwnd
                            && st.shown
                            && !st.waiting
                            && layout::hit_test_regions(&st.regions, x, y) == Some(down)
                        {
                            let action = target_to_action(down, st.mode);
                            st.on_action.clone().map(|cb| (cb, action))
                        } else {
                            None
                        }
                    })
                });
                if let Some((cb, action)) = hit {
                    dispatch_action(cb, action);
                }
                LRESULT(0)
            }
            WM_MOUSEWHEEL => {
                let delta_raw = ((wparam.0 >> 16) & 0xFFFF) as u16 as i16;
                let step = STATE.with(|s| {
                    s.try_borrow_mut().ok().and_then(|mut g| {
                        let st = g.as_mut()?;
                        if st.hwnd != hwnd || !st.shown || st.waiting || !st.multi_page {
                            return None;
                        }
                        let (next_accum, page_delta) = layout::wheel_step(st.wheel_accum, delta_raw);
                        st.wheel_accum = next_accum;
                        let d = page_delta?;
                        st.on_action.clone().map(|cb| (cb, CandAction::Page(d)))
                    })
                });
                if let Some((cb, action)) = step {
                    dispatch_action(cb, action);
                }
                LRESULT(0)
            }
            WM_CANCELMODE | WM_CAPTURECHANGED => {
                STATE.with(|s| {
                    if let Ok(mut g) = s.try_borrow_mut() {
                        if let Some(st) = g.as_mut() {
                            if st.hwnd == hwnd {
                                st.pressed = None;
                                st.hover = None;
                                st.tracking_leave = false;
                                st.wheel_accum = 0;
                            }
                        }
                    }
                });
                // SAFETY: default procedure for the message received.
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            WM_NCDESTROY => {
                STATE.with(|s| {
                    if let Ok(mut g) = s.try_borrow_mut() {
                        if g.as_ref().is_some_and(|st| st.hwnd == hwnd) {
                            if let Some(mut st) = g.take() {
                                st.clear_interactive_and_zero();
                            }
                        }
                    }
                });
                // SAFETY: default procedure for the message received.
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            WM_SETTINGCHANGE => {
                if gfx::is_immersive_color_set(lparam) {
                    gfx::invalidate_light_theme();
                    langbar::notify_theme_changed_on_thread();
                }
                // SAFETY: as above.
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            // SAFETY: as above; `WM_GETOBJECT` and everything else take the system's answer.
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        },
        || {
            clear_d2d_state_and_zero_now();
            uielem::clear_cache_now();
        },
    )
}

/// Moves the window to (`x`, `y`) on `mon` before drawing, so `GetDpiForWindow` gives that monitor's DPI.
pub(super) fn park_for_dpi(hwnd: HWND, x: i32, y: i32, mon: HMONITOR) {
    // SAFETY: plain queries and move of this thread's window.
    unsafe {
        if IsWindowVisible(hwnd).as_bool() && MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) == mon {
            return;
        }
        let _ = SetWindowPos(hwnd, None, x, y, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOREDRAW);
    }
}

pub(super) fn announce(hwnd: HWND, event: u32) {
    // SAFETY: plain notification for this thread's window; no text goes with it.
    unsafe { NotifyWinEvent(event, hwnd, OBJID_CLIENT.0, 0) };
}

/// Makes or finds this thread's window for `owner`; one with another owner is destroyed first.
pub(super) fn ensure_window(owner: HWND, x: i32, y: i32) -> Option<HWND> {
    if let Some((h, o, _)) = state() {
        if gfx::mine(h) && o == owner {
            return Some(h);
        }
        destroy_window();
    }
    if !register_class() {
        return None;
    }
    let ex = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_LAYERED;
    // SAFETY: window of this DLL's class, no title (R2), zero `GWLP_USERDATA` / `cbWndExtra` (W8-02).
    let hwnd = unsafe {
        CreateWindowExW(
            ex,
            class_name(),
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
            *g = Some(State {
                hwnd,
                owner,
                shown: false,
                passive: false,
                waiting: false,
                mode: None,
                multi_page: false,
                regions: Vec::new(),
                pressed: None,
                hover: None,
                tracking_leave: false,
                wheel_accum: 0,
                on_action: None,
                hover_snap: None,
            });
        }
    });
    Some(hwnd)
}

/// Synchronously clears and zeroes BOTH the UILess candidate cache and D2D hover/interactive state.
pub fn clear_interactive_and_zero_now() {
    uielem::clear_cache_now();
    clear_d2d_state_and_zero_now();
}

/// Synchronously clears and zeroes D2D hover/interactive state (safe inside edit sessions and panic paths).
pub(super) fn clear_d2d_state_and_zero_now() {
    STATE.with(|s| {
        if let Ok(mut g) = s.try_borrow_mut() {
            if let Some(st) = g.as_mut() {
                st.clear_interactive_and_zero();
            }
        }
    });
}

/// Hides only the D2D layered popup window (and zeroes its hover cache), without touching `uielem`.
pub(super) fn hide_d2d_only() {
    let Some((h, _, shown)) = state() else { return };
    set_shown(false);
    if !shown || !gfx::mine(h) {
        return;
    }
    if let Some(blank) = Frame::new(1, 1) {
        let _ = gfx::present_blank(h, &blank);
    }
    // SAFETY: this thread's window.
    unsafe {
        let _ = ShowWindow(h, SW_HIDE);
    }
    announce(h, EVENT_OBJECT_IME_HIDE);
}

/// For tests: this thread's window, if it exists.
#[cfg(test)]
pub fn window_for_test() -> Option<(HWND, bool)> {
    state().map(|(h, _, s)| (h, s))
}

/// For tests: verifies `HoverSnap` and interactive click/hover regions are empty.
#[cfg(test)]
pub fn interactive_cache_empty_for_test() -> bool {
    STATE.with(|s| {
        s.try_borrow().ok().is_none_or(|g| {
            g.as_ref().is_none_or(|st| {
                st.hover_snap.is_none()
                    && st.regions.is_empty()
                    && st.on_action.is_none()
                    && !st.multi_page
                    && st.mode.is_none()
            })
        })
    })
}
