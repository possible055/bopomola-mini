use super::layout::{Geometry, Hit, KeypadKey, Nav, clamp};
use super::render::draw;
use crate::com::dll;
use crate::guard;
use crate::ui::candidate;
use crate::ui::candlayout::{Rect, place, sane_dpi, scale};
use crate::ui::gfx::{self, DpiScope};
use crate::ui::langbar;
use crate::ui::modehint::HintTarget;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, HMONITOR, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint, MonitorFromRect,
    MonitorFromWindow,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CS_IME, CreateWindowExW, DefWindowProcW, DestroyWindow, GetCursorPos, GetForegroundWindow, HWND_TOPMOST,
    MA_NOACTIVATE, RegisterClassExW, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW,
    SetWindowPos, WM_CANCELMODE, WM_CAPTURECHANGED, WM_DPICHANGED, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEACTIVATE,
    WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_NCDESTROY, WM_SETTINGCHANGE, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows::core::{PCWSTR, w};

const CLASS_NAME: PCWSTR = w!("BopoMolaMiniKeypad");
const WM_MOUSELEAVE: u32 = 0x02A3;

/// What the mouse asked for.
#[derive(Clone, Copy)]
pub enum Action {
    Insert(char),
    Close,
}

pub type ActionCb = Rc<dyn Fn(Action)>;

/// The keypad on the screen: its window lives as long as it is open.
struct State {
    hwnd: HWND,
    owner: HWND,
    at: (i32, i32),
    geometry: Geometry,
    nav: Nav,
    hover: Option<Hit>,
    pressed: Option<Hit>,
    /// While the title bar is dragged: where in the window it was taken.
    drag: Option<(i32, i32)>,
    tracking_leave: bool,
    wheel_accum: i32,
    /// Away while it runs, so that an app that handles messages meanwhile cannot start it again.
    on_action: Option<ActionCb>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    /// Where the user dragged it.
    static DRAGGED_TO: Cell<Option<(i32, i32)>> = const { Cell::new(None) };
}

static CLASS: Once = Once::new();
static CLASS_OK: AtomicBool = AtomicBool::new(false);

/// The window class has been registered: the DLL has a window procedure in use, so it must not unload.
pub fn attempted() -> bool {
    CLASS.is_completed()
}

/// No Win32 call may be made inside `f`: some send messages to the window procedure, which needs the state too.
fn with<T>(f: impl FnOnce(&mut State) -> T) -> Option<T> {
    STATE.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

fn register_class() -> bool {
    CLASS.call_once(|| {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_IME,
            lpfnWndProc: Some(wnd_proc),
            hInstance: dll::module().into(),
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        // SAFETY: fully initialised class of this DLL; never unregistered (`attempted()`).
        CLASS_OK.store(unsafe { RegisterClassExW(&wc) } != 0, Ordering::Release);
    });
    CLASS_OK.load(Ordering::Acquire)
}

fn work_area(monitor: HMONITOR) -> Option<Rect> {
    let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
    // SAFETY: `mi` is a live local of the size it states.
    unsafe { GetMonitorInfoW(monitor, &mut mi) }.as_bool().then_some(Rect {
        left: mi.rcWork.left,
        top: mi.rcWork.top,
        right: mi.rcWork.right,
        bottom: mi.rcWork.bottom,
    })
}

/// Opens the keypad on its first page: where it was last dragged to, else at the text, else in the corner of the screen in use.
pub fn show(near: Option<HintTarget>, on_action: ActionCb) -> bool {
    let shown = guard::run(false, || show_inner(near, on_action), || {});
    if !shown {
        close();
    }
    shown
}

fn show_inner(near: Option<HintTarget>, on_action: ActionCb) -> bool {
    close_now();
    let owner = gfx::pick_owner(near.as_ref().map_or(HWND::default(), |target| target.owner));
    let near = near.map(|target| gfx::on_screen(owner, target.rect));
    let _dpi = DpiScope::enter();
    let dragged_to = DRAGGED_TO.get();
    // SAFETY: plain queries.
    let monitor = unsafe {
        match (dragged_to, &near) {
            (Some((x, y)), _) => MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST),
            (None, Some(text)) => MonitorFromRect(text, MONITOR_DEFAULTTONEAREST),
            (None, None) => MonitorFromWindow(GetForegroundWindow(), MONITOR_DEFAULTTONEAREST),
        }
    };
    let Some(work) = work_area(monitor) else { return false };
    if !register_class() {
        return false;
    }
    // SAFETY: window of this DLL's class, no title (R2); made on the monitor it will be on, for that monitor's DPI.
    let created = unsafe {
        CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_LAYERED,
            CLASS_NAME,
            PCWSTR::null(),
            WS_POPUP,
            work.left,
            work.top,
            1,
            1,
            (!owner.0.is_null()).then_some(owner),
            None,
            Some(dll::module().into()),
            None,
        )
    };
    let Ok(hwnd) = created else { return false };
    // SAFETY: this thread's window.
    let geometry = Geometry::new(sane_dpi(unsafe { GetDpiForWindow(hwnd) }));
    let (w, h) = (geometry.w, geometry.h);
    let (x, y) = match (dragged_to, near) {
        (Some(at), _) => at,
        (None, Some(r)) => {
            let text = Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
            let (x, y, _) = place(text, w, h, work, false);
            (x, y)
        }
        (None, None) => {
            let margin = scale(24, geometry.dpi);
            (work.right - w - margin, work.bottom - h - margin)
        }
    };
    let mut nav = Nav::default();
    nav.turn_to(0, 0);
    STATE.with(|s| {
        *s.borrow_mut() = Some(State {
            hwnd,
            owner,
            at: clamp(x, y, w, h, work),
            geometry,
            nav,
            hover: None,
            pressed: None,
            drag: None,
            tracking_leave: false,
            wheel_accum: 0,
            on_action: Some(on_action),
        });
    });
    if !redraw() {
        return false;
    }
    // SAFETY: this thread's window, shown without activation.
    unsafe {
        SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW)
    }
    .is_ok()
}

fn redraw() -> bool {
    let _dpi = DpiScope::enter();
    let drawn = with(|st| draw(&st.geometry, &st.nav, st.hover).map(|frame| (st.hwnd, st.at, frame))).flatten();
    drawn.is_some_and(|(hwnd, (x, y), frame)| gfx::present(hwnd, &frame, x, y))
}

pub fn close() {
    guard::run((), close_now, || {});
}

fn close_now() {
    let open = STATE.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.take()));
    if let Some(st) = open
        && gfx::mine(st.hwnd)
    {
        // SAFETY: a window of this thread, out of `STATE` before the messages of its destruction.
        unsafe {
            let _ = DestroyWindow(st.hwnd);
        }
    }
}

pub fn is_open() -> bool {
    with(|_| ()).is_some()
}

pub fn is_pinned() -> bool {
    with(|st| st.nav.pinned) == Some(true)
}

/// The symbol a key types: that of its slot, or the highlighted one without a slot.
pub fn symbol(slot: Option<usize>) -> Option<char> {
    with(|st| slot.map_or_else(|| st.nav.symbol(), |i| st.nav.page()[i])).flatten()
}

/// Applies a key that only changes what is shown. `false`: the keypad could not be drawn, so it must close.
pub fn turn(key: KeypadKey) -> bool {
    match with(|st| st.nav.apply(key)) {
        Some(true) => guard::run(false, redraw, || {}),
        Some(false) => true,
        None => false,
    }
}

fn dispatch(action: Action) {
    let Some((on_action, owner)) = with(|st| st.on_action.take().map(|cb| (cb, st.owner))).flatten() else { return };
    let _dpi = DpiScope::of_app(owner);
    on_action(action);
    with(|st| st.on_action = Some(on_action));
}

fn redraw_or_close() {
    if !redraw() {
        dispatch(Action::Close);
    }
}

fn click(hit: Hit) {
    let symbol = with(|st| {
        match hit {
            Hit::Pin => _ = st.nav.apply(KeypadKey::Pin),
            Hit::Tab(tab) => st.nav.turn_to(tab, 0),
            Hit::Cell(slot) if st.nav.page()[slot].is_some() => {
                st.nav.sel = slot;
                return st.nav.symbol();
            }
            Hit::Cell(_) | Hit::TitleBar | Hit::Close => {}
        }
        None
    })
    .flatten();
    if hit == Hit::Close {
        dispatch(Action::Close);
        return;
    }
    redraw_or_close();
    if let Some(symbol) = symbol {
        dispatch(Action::Insert(symbol));
    }
}

fn drag_to_cursor(hwnd: HWND, (grip_x, grip_y): (i32, i32)) {
    let mut cursor = POINT::default();
    // SAFETY: `cursor` is a live local.
    if unsafe { GetCursorPos(&mut cursor) }.is_err() {
        return;
    }
    // SAFETY: plain query.
    let Some(work) = work_area(unsafe { MonitorFromPoint(cursor, MONITOR_DEFAULTTONEAREST) }) else { return };
    let at = with(|st| {
        st.at = clamp(cursor.x - grip_x, cursor.y - grip_y, st.geometry.w, st.geometry.h, work);
        st.at
    });
    let Some((x, y)) = at else { return };
    DRAGGED_TO.set(Some((x, y)));
    // SAFETY: this thread's window; a move to a monitor with another DPI sends `WM_DPICHANGED` here.
    unsafe {
        let _ = SetWindowPos(hwnd, None, x, y, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER);
    }
}

fn mouse_moved(hwnd: HWND, x: i32, y: i32) {
    if let Some(grip) = with(|st| st.drag).flatten() {
        drag_to_cursor(hwnd, grip);
        return;
    }
    let Some((track, changed)) = with(|st| {
        let hover = st.geometry.hit(x, y);
        (!std::mem::replace(&mut st.tracking_leave, true), std::mem::replace(&mut st.hover, hover) != hover)
    }) else {
        return;
    };
    if track {
        let mut leave = TRACKMOUSEEVENT {
            cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
            dwFlags: TME_LEAVE,
            hwndTrack: hwnd,
            dwHoverTime: 0,
        };
        // SAFETY: `leave` is a live local that names this thread's window.
        if unsafe { TrackMouseEvent(&mut leave) }.is_err() {
            with(|st| st.tracking_leave = false);
        }
    }
    if changed {
        redraw_or_close();
    }
}

fn release_mouse() {
    // SAFETY: gives up this thread's capture, which only a drag of the keypad takes.
    unsafe {
        let _ = ReleaseCapture();
    }
}

const fn low_high(v: isize) -> (i32, i32) {
    (v as i16 as i32, (v >> 16) as i16 as i32)
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // SAFETY: default procedure for the message received.
    let default = || unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    guard::run(
        LRESULT(0),
        || {
            match msg {
                WM_MOUSEACTIVATE => return LRESULT(MA_NOACTIVATE as isize),
                WM_LBUTTONDOWN => {
                    let (x, y) = low_high(lparam.0);
                    let hit = with(|st| {
                        st.pressed = st.geometry.hit(x, y);
                        st.drag = (st.pressed == Some(Hit::TitleBar)).then_some((x, y));
                        st.pressed
                    });
                    if hit == Some(Some(Hit::TitleBar)) {
                        // SAFETY: this thread's window.
                        unsafe { SetCapture(hwnd) };
                    }
                }
                WM_MOUSEMOVE => {
                    let (x, y) = low_high(lparam.0);
                    mouse_moved(hwnd, x, y);
                }
                WM_MOUSELEAVE => {
                    let was_over = with(|st| {
                        st.tracking_leave = false;
                        st.hover.take().is_some()
                    });
                    if was_over == Some(true) {
                        redraw_or_close();
                    }
                }
                WM_LBUTTONUP => {
                    let (x, y) = low_high(lparam.0);
                    let hit = with(|st| {
                        let down = st.pressed.take();
                        down.filter(|_| st.drag.is_none() && st.geometry.hit(x, y) == down)
                    });
                    if with(|st| st.drag.take()).flatten().is_some() {
                        release_mouse();
                    }
                    if let Some(hit) = hit.flatten() {
                        click(hit);
                    }
                }
                WM_MOUSEWHEEL => {
                    let (_, delta) = low_high(wparam.0 as isize);
                    let turned = with(|st| {
                        let (accum, turned) = st.nav.wheel(st.wheel_accum, delta as i16);
                        st.wheel_accum = accum;
                        turned
                    });
                    if turned == Some(true) {
                        redraw_or_close();
                    }
                }
                WM_DPICHANGED => {
                    let dpi = sane_dpi((wparam.0 & 0xFFFF) as u32);
                    // SAFETY: plain query on this thread's window.
                    let work = work_area(unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) });
                    let resized = with(|st| {
                        st.geometry = Geometry::new(dpi);
                        if let Some(work) = work {
                            st.at = clamp(st.at.0, st.at.1, st.geometry.w, st.geometry.h, work);
                        }
                    });
                    if resized.is_some() {
                        redraw_or_close();
                    }
                }
                WM_CANCELMODE | WM_CAPTURECHANGED => {
                    let dragged = with(|st| {
                        st.pressed = None;
                        st.drag.take().is_some()
                    });
                    if msg == WM_CANCELMODE && dragged == Some(true) {
                        release_mouse();
                    }
                }
                WM_NCDESTROY => {
                    // Gone with its owner; `close_now` takes the state out first.
                    if STATE.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.take())).is_some() {
                        candidate::release();
                    }
                    return default();
                }
                WM_SETTINGCHANGE => {
                    if gfx::is_immersive_color_set(lparam) {
                        gfx::invalidate_light_theme();
                        langbar::notify_theme_changed_on_thread();
                        redraw_or_close();
                    }
                    return default();
                }
                _ => return default(),
            }
            LRESULT(0)
        },
        || {},
    )
}

/// For `r2_tests`: this thread's window while the keypad is open.
#[cfg(test)]
pub fn window_for_test() -> Option<HWND> {
    with(|st| st.hwnd)
}
