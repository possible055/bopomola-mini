use crate::startup::report_failure;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{CreateEventW, SetEvent};

pub(crate) struct Activity {
    start: Instant,
    last_ms: AtomicU64,
    seq: AtomicU64,
    armed: AtomicBool,
    event: Option<OwnedHandle>,
}

impl Activity {
    pub(super) fn new() -> Self {
        // SAFETY: unnamed, initially nonsignaled auto-reset event with default security.
        let event = match unsafe { CreateEventW(None, false, false, None) } {
            // SAFETY: the newly created handle transfers to its sole owner.
            Ok(handle) => Some(unsafe { OwnedHandle::from_raw_handle(handle.0) }),
            Err(_) => {
                report_failure(6, "MemoryTrim", "CreateEventFailed");
                None
            }
        };
        Self {
            start: Instant::now(),
            last_ms: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            armed: AtomicBool::new(false),
            event,
        }
    }

    pub fn seq(&self) -> u64 {
        self.seq.load(Ordering::SeqCst)
    }

    pub fn quiet_ms(&self) -> u64 {
        (self.start.elapsed().as_millis() as u64).saturating_sub(self.last_ms.load(Ordering::Acquire))
    }

    pub fn quiet_secs(&self) -> u64 {
        self.start.elapsed().as_secs().saturating_sub(self.last_ms.load(Ordering::Acquire) / 1000)
    }

    pub fn event(&self) -> Option<HANDLE> {
        self.event.as_ref().map(|event| HANDLE(event.as_raw_handle()))
    }

    pub fn arm(&self, trimmed_seq: u64) -> bool {
        // SeqCst ensures either this recheck observes the input or touch observes the armed waiter.
        self.armed.store(true, Ordering::SeqCst);
        if self.seq() != trimmed_seq {
            self.disarm();
            return false;
        }
        true
    }

    pub fn disarm(&self) {
        self.armed.store(false, Ordering::SeqCst);
    }

    pub(super) fn touch(&self) {
        self.last_ms.fetch_max(self.start.elapsed().as_millis() as u64, Ordering::Release);
        self.seq.fetch_add(1, Ordering::SeqCst);
        if self.armed.load(Ordering::SeqCst)
            && self.armed.swap(false, Ordering::SeqCst)
            && let Some(event) = self.event()
        {
            // SAFETY: the event is owned by this service for the duration of the call.
            if unsafe { SetEvent(event) }.is_err() {
                self.armed.store(true, Ordering::SeqCst);
                report_failure(6, "MemoryTrim", "SetEventFailed");
            }
        }
    }
}

#[test]
fn input_on_either_side_of_arming_prevents_an_indefinite_wait() {
    use windows::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows::Win32::System::Threading::WaitForSingleObject;

    let activity = Activity::new();
    let event = activity.event().expect("activity event");
    // SAFETY: the activity owns the event through each nonblocking check.
    let poll = || unsafe { WaitForSingleObject(event, 0) };
    let trimmed = activity.seq();
    activity.touch();
    assert!(!activity.arm(trimmed));
    assert_eq!(poll(), WAIT_TIMEOUT);

    assert!(activity.arm(activity.seq()));
    activity.touch();
    assert_eq!(poll(), WAIT_OBJECT_0);
    activity.touch();
    assert_eq!(poll(), WAIT_TIMEOUT);
}
