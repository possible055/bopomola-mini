use super::LINK;
use crate::com::{dll, timers};
use crate::guard;
use bopomola_protocol as proto;
use bopomola_winutil::fs::OwnedHandle;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Security::Cryptography::{BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom};
use windows::Win32::System::Threading::{
    CloseThreadpoolWait, CreateThreadpoolWait, OpenEventW, PTP_CALLBACK_INSTANCE, PTP_WAIT,
    SYNCHRONIZATION_SYNCHRONIZE, SetThreadpoolWait, SetThreadpoolWaitEx, WaitForThreadpoolWaitCallbacks,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GCW_ATOM, GetClassWord, HWND_MESSAGE, ISMEX_NOSEND,
    InSendMessageEx, PostMessageW, RegisterClassW, RegisterWindowMessageW, WINDOW_EX_STYLE, WINDOW_STYLE, WM_CLOSE,
    WNDCLASSW,
};
use windows::core::{HSTRING, PCWSTR, w};

const CLASS: PCWSTR = w!("BopoMolaMini.Completion.v1");

fn ready_message() -> u32 {
    static MESSAGE: OnceLock<u32> = OnceLock::new();
    // SAFETY: a fixed, NUL-terminated string, shared only as an identifier.
    *MESSAGE.get_or_init(|| unsafe { RegisterWindowMessageW(CLASS) })
}

pub(super) fn hello() -> Option<u64> {
    let mut bytes = [0u8; 8];
    // SAFETY: the system provider takes a null algorithm handle and a writable buffer.
    unsafe { BCryptGenRandom(None, &mut bytes, BCRYPT_USE_SYSTEM_PREFERRED_RNG) }.ok().ok()?;
    Some((u64::from_le_bytes(bytes) >> 2) | proto::COMPLETION_TAG)
}

struct Signal {
    hwnd: AtomicUsize,
    thread_id: u32,
    class: u16,
    ready: AtomicBool,
}

unsafe extern "system" fn callback(_: PTP_CALLBACK_INSTANCE, data: *mut c_void, _: PTP_WAIT, _: u32) {
    // SAFETY: each one-shot registration owns one Arc until cancelled or delivered.
    let signal = unsafe { Arc::from_raw(data.cast::<Signal>()) };
    let hwnd = signal.hwnd.load(Ordering::Acquire);
    if hwnd == 0 {
        return;
    }
    let mut pid = 0;
    // SAFETY: a callback racing thread exit can observe an invalidated or reused handle.
    let tid =
        unsafe { windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId(HWND(hwnd as _), Some(&mut pid)) };
    if tid != signal.thread_id
        || pid != std::process::id()
        // SAFETY: GetClassWord returns zero for a stale window.
        || unsafe { GetClassWord(HWND(hwnd as _), GCW_ATOM.0) } != signal.class
        || signal.hwnd.load(Ordering::Acquire) != hwnd
    {
        return;
    }
    signal.ready.store(true, Ordering::Release);
    // SAFETY: no data or pointers cross the queue. If posting fails, the next poll reclaims the hint.
    let _ = unsafe { PostMessageW(Some(HWND(hwnd as _)), ready_message(), WPARAM(0), LPARAM(0)) };
}

unsafe extern "system" fn window_proc(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    if msg == WM_CLOSE {
        return LRESULT(0);
    }
    if msg != ready_message() {
        // SAFETY: only original window arguments are forwarded.
        return unsafe { DefWindowProcW(hwnd, msg, w, l) };
    }
    // SAFETY: a completion is always posted, never sent synchronously by another thread.
    if w.0 != 0 || l.0 != 0 || unsafe { InSendMessageEx(None) } != ISMEX_NOSEND {
        return LRESULT(0);
    }
    guard::run(
        (),
        || {
            let generation = LINK
                .try_with(|cell| {
                    let mut slot = cell.try_borrow_mut().ok()?;
                    let wait = slot.as_mut()?.wake.as_mut()?;
                    wait.consume(hwnd)
                })
                .ok()
                .flatten();
            if let Some(generation) = generation {
                timers::poll_ready(generation);
            }
        },
        || {},
    );
    LRESULT(0)
}

pub(super) struct Wait {
    event: OwnedHandle,
    signal: *const Signal,
    wait: PTP_WAIT,
    generation: Option<u64>,
    remaining: u8,
    waiting: Option<u64>,
}

impl Wait {
    pub(super) fn open(pid: u32, hello: u64) -> Option<Self> {
        let name = HSTRING::from(proto::completion_name(pid, hello)?);
        // SAFETY: NUL-terminated local event name; no write or inheritance rights.
        let event = OwnedHandle(unsafe { OpenEventW(SYNCHRONIZATION_SYNCHRONIZE, false, &name) }.ok()?);
        Self::new(event)
    }

    fn new(event: OwnedHandle) -> Option<Self> {
        static REGISTERED: OnceLock<u16> = OnceLock::new();
        let module = dll::module().into();
        let class = *REGISTERED.get_or_init(|| {
            let class = WNDCLASSW {
                hInstance: module,
                lpfnWndProc: Some(window_proc),
                lpszClassName: CLASS,
                ..Default::default()
            };
            // SAFETY: local class, and client::attempted() keeps this DLL loaded.
            unsafe { RegisterClassW(&class) }
        });
        if class == 0 || ready_message() == 0 {
            return None;
        }
        // SAFETY: only the private class above, on the UI thread and not on the desktop.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                CLASS,
                PCWSTR::null(),
                WINDOW_STYLE(0),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                Some(module),
                None,
            )
        }
        .ok()?;
        // SAFETY: this is the STA that created the window.
        let thread_id = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
        let signal = Arc::into_raw(Arc::new(Signal {
            hwnd: AtomicUsize::new(hwnd.0 as usize),
            thread_id,
            class,
            ready: AtomicBool::new(false),
        }));
        // SAFETY: registration does not run until armed with an owned Arc.
        let result = unsafe { CreateThreadpoolWait(Some(callback), Some(signal.cast_mut().cast()), None) };
        let Ok(wait) = result else {
            // SAFETY: no registration occurred; reclaim ownership.
            drop(unsafe { Arc::from_raw(signal) });
            // SAFETY: just created here; no wait was armed.
            let _ = unsafe { DestroyWindow(hwnd) };
            return None;
        };
        Some(Self { event, signal, wait, generation: None, remaining: 0, waiting: None })
    }

    pub(super) fn arm(&mut self, generation: u64) {
        if self.generation != Some(generation) {
            self.generation = Some(generation);
            // Rerank, prediction, and at most one replacement prediction. The timer is always authoritative.
            self.remaining = 3;
            self.cancel();
        } else if self.waiting.is_some() {
            // A timer poll can supersede a posted hint, including one lost to a full queue or reentrancy.
            // SAFETY: this wait owns the signal until Drop; a fired callback releases its own reference.
            if unsafe { &*self.signal }.ready.swap(false, Ordering::Acquire) {
                self.waiting = None;
            }
        }
        if self.waiting.is_some() || self.remaining == 0 {
            return;
        }
        self.remaining -= 1;
        self.waiting = Some(generation);
        // SAFETY: exactly one reference for the callback, reclaimed here on successful cancellation.
        unsafe {
            Arc::increment_strong_count(self.signal);
            SetThreadpoolWait(self.wait, Some(self.event.0), None);
        }
    }

    fn cancel(&mut self) {
        if self.waiting.is_none() {
            return;
        }
        // SAFETY: only a successful cancellation returns the callback's strong reference.
        // Otherwise the callback owns it and its ticket must not be reassigned.
        if unsafe { SetThreadpoolWaitEx(self.wait, None, None, None) }.as_bool() {
            // SAFETY: arm gave this one-shot wait one strong reference.
            unsafe { Arc::decrement_strong_count(self.signal) };
            self.waiting = None;
        }
    }

    fn consume(&mut self, hwnd: HWND) -> Option<u64> {
        // SAFETY: the registration owns its reference until Drop.
        let signal = unsafe { &*self.signal };
        if signal.hwnd.load(Ordering::Relaxed) != hwnd.0 as usize || !signal.ready.swap(false, Ordering::Acquire) {
            return None;
        }
        let ticket = self.waiting.take()?;
        if let Some(next) = self.generation
            && next != ticket
        {
            self.arm(next);
        }
        Some(ticket)
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        // SAFETY: reclaim this wait's original strong reference, not a callback's.
        let signal = unsafe { Arc::from_raw(self.signal) };
        let hwnd = signal.hwnd.swap(0, Ordering::AcqRel);
        let normal_close = LINK.try_with(|_| ()).is_ok();
        self.cancel();
        // SAFETY: disarmed before closing. During TLS teardown do not block under the loader lock;
        // any queued callback owns its Signal independently and Windows destroys the thread's windows.
        unsafe {
            if normal_close {
                WaitForThreadpoolWaitCallbacks(self.wait, false);
            }
            CloseThreadpoolWait(self.wait);
            if normal_close && GetClassWord(HWND(hwnd as _), GCW_ATOM.0) == signal.class {
                let _ = DestroyWindow(HWND(hwnd as _));
            }
        }
    }
}
