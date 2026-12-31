//! Consolidated Win32 UI-thread timers for `TextService` (`SetTimer(None, ...)` / `KillTimer`).
//!
//! All 5 timers share one `thread_local!` table and one guarded `TIMER_TLS_TOUCHED` latch so
//! `dll::DllCanUnloadNow` never unloads the DLL while a thread-local destructor or timer callback
//! may exist, while unarmed disarm paths avoid touching TLS completely.
use super::service::{TextService, TextService_Impl};
use crate::guard;
use crate::link::poll;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{KillTimer, SetTimer, USER_TIMER_MINIMUM};
use windows_core::{ComObject, IUnknownImpl};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum TimerKind {
    Poll = 0,
    Present = 1,
    Inertia = 2,
    LayoutUnadvise = 3,
    NullFocus = 4,
}

const TIMER_COUNT: usize = 5;

impl TimerKind {
    const fn bit(self) -> u8 {
        1u8 << (self as usize)
    }

    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Poll),
            1 => Some(Self::Present),
            2 => Some(Self::Inertia),
            3 => Some(Self::LayoutUnadvise),
            4 => Some(Self::NullFocus),
            _ => None,
        }
    }
}

/// Per-instance armed bitmask so disarm/kill paths never touch `TIMERS` TLS on untouched threads.
#[derive(Default)]
pub(crate) struct ArmedFlags(Cell<u8>);

impl ArmedFlags {
    pub(crate) fn is_armed(&self, kind: TimerKind) -> bool {
        self.0.get() & kind.bit() != 0
    }

    fn set_armed(&self, kind: TimerKind) {
        self.0.set(self.0.get() | kind.bit());
    }

    pub(crate) fn clear_armed(&self, kind: TimerKind) -> bool {
        let cur = self.0.get();
        let bit = kind.bit();
        self.0.set(cur & !bit);
        cur & bit != 0
    }
}

static TIMER_TLS_TOUCHED: AtomicBool = AtomicBool::new(false);

pub(crate) fn attempted() -> bool {
    TIMER_TLS_TOUCHED.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn mark_touched() {
    TIMER_TLS_TOUCHED.store(true, Ordering::Release);
}

type TimerSlot = Option<(usize, ComObject<TextService>)>;

thread_local! {
    static TIMERS: RefCell<[TimerSlot; TIMER_COUNT]> = const { RefCell::new([const { None }; TIMER_COUNT]) };
}

pub(crate) fn poll_ready(generation: u64) {
    let svc = TIMERS
        .try_with(|cell| {
            let slots = cell.try_borrow().ok()?;
            slots[TimerKind::Poll as usize].as_ref().map(|(_, svc)| svc.clone())
        })
        .ok()
        .flatten();
    if let Some(svc) = svc {
        svc.poll_ready(generation);
    }
}

unsafe extern "system" fn timer_proc(_hwnd: HWND, _msg: u32, id: usize, _time: u32) {
    guard::run(
        (),
        || {
            mark_touched();
            let hit = TIMERS
                .try_with(|cell| {
                    let Ok(mut slots) = cell.try_borrow_mut() else { return None };
                    for (idx, slot) in slots.iter_mut().enumerate() {
                        if slot.as_ref().is_some_and(|(tid, _)| *tid == id) {
                            let kind = TimerKind::from_index(idx)?;
                            return match kind {
                                TimerKind::Poll => slot.as_ref().map(|(_, svc)| (kind, svc.clone())),
                                _ => slot.take().map(|(_, svc)| (kind, svc)),
                            };
                        }
                    }
                    None
                })
                .ok()
                .flatten();
            match hit {
                Some((TimerKind::Poll, svc)) => svc.poll_tick(),
                Some((kind, svc)) => {
                    // SAFETY: one-shot timer of this thread.
                    unsafe {
                        let _ = KillTimer(None, id);
                    }
                    let _ = svc.timer_flags().clear_armed(kind);
                    svc.on_oneshot_timer(kind);
                }
                None => {
                    // SAFETY: orphaned timer of this thread.
                    unsafe {
                        let _ = KillTimer(None, id);
                    }
                }
            }
        },
        || {},
    );
}

/// Arms or updates a one-shot UI-thread timer for `kind`; returns `true` iff `SetTimer` succeeded.
pub(crate) fn arm_oneshot(svc: &TextService_Impl, kind: TimerKind, delay_ms: u32) -> bool {
    debug_assert!(!matches!(kind, TimerKind::Poll));
    mark_touched();
    TIMERS
        .try_with(|cell| {
            let Ok(mut slots) = cell.try_borrow_mut() else { return false };
            let slot = &mut slots[kind as usize];
            let existing = slot.as_ref().map_or(0, |(id, _)| *id);
            let delay = delay_ms.max(USER_TIMER_MINIMUM);
            // SAFETY: thread timer (`SetTimer(None, ...)` needs no `HWND`); callback is guarded and DLL stays loaded (`timers::attempted()`).
            let id = unsafe { SetTimer(None, existing, delay, Some(timer_proc)) };
            if id != 0 {
                *slot = Some((id, svc.to_object()));
                svc.timer_flags().set_armed(kind);
                true
            } else {
                false
            }
        })
        .unwrap_or(false)
}

/// Disarms `kind` without touching TLS if not armed; returns whether it was armed.
pub(crate) fn kill(flags: &ArmedFlags, kind: TimerKind) -> bool {
    if !flags.clear_armed(kind) {
        return false;
    }
    mark_touched();
    let _ = TIMERS.try_with(|cell| {
        if let Ok(mut slots) = cell.try_borrow_mut()
            && let Some((id, _)) = slots[kind as usize].take()
        {
            // SAFETY: a thread timer set by this thread.
            unsafe {
                let _ = KillTimer(None, id);
            }
        }
    });
    true
}

/// Starts or stops this thread's repeating poll timer (`poll::TICK_MS`) to match `armed`.
pub(crate) fn sync_poll(svc: &TextService_Impl, armed: bool) {
    let flags = svc.timer_flags();
    if !armed && !flags.is_armed(TimerKind::Poll) {
        return;
    }
    mark_touched();
    let _ = TIMERS.try_with(|cell| {
        let Ok(mut slots) = cell.try_borrow_mut() else { return };
        let slot = &mut slots[TimerKind::Poll as usize];
        if armed && slot.is_none() {
            // SAFETY: a thread timer; its procedure is guarded, and this DLL never unloads (`timers::attempted()`).
            let id = unsafe { SetTimer(None, 0, poll::TICK_MS, Some(timer_proc)) };
            if id != 0 {
                *slot = Some((id, svc.to_object()));
                flags.set_armed(TimerKind::Poll);
            }
        } else if !armed {
            let _ = flags.clear_armed(TimerKind::Poll);
            if let Some((id, _svc)) = slot.take() {
                // SAFETY: a timer this thread set.
                unsafe {
                    let _ = KillTimer(None, id);
                }
            }
        }
    });
}
