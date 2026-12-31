use bopomola_winutil::fs::{OwnedHandle, OwnedSd};
use bopomola_winutil::token;
use std::sync::{Arc, Mutex, PoisonError};
use windows::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
use windows::Win32::Security::Authorization::{ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1};
use windows::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
use windows::Win32::System::Threading::{CREATE_EVENT, CreateEventExW, EVENT_MODIFY_STATE, SetEvent};
use windows::core::HSTRING;

pub(crate) struct Completion(Mutex<Option<OwnedHandle>>);

impl Completion {
    pub(crate) fn create(pid: Option<u32>, hello: u64) -> Option<Arc<Self>> {
        let name = bopomola_protocol::completion_name(pid?, hello)?;
        let event = create(&HSTRING::from(name))?;
        Some(Arc::new(Self(Mutex::new(Some(event)))))
    }

    pub(crate) fn signal(&self) {
        let mut handle = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(event) = &*handle {
            // SAFETY: the handle remains live until SetEvent returns. Polling stays armed on failure.
            if unsafe { SetEvent(event.0) }.is_err() {
                *handle = None;
            }
        }
    }
}

fn create(name: &HSTRING) -> Option<OwnedHandle> {
    let logon = token::process_logon_sid()?;
    // Only this logon can wait. Deny WRITE_DAC to the owner; only the creating handle can signal.
    let sddl = HSTRING::from(format!("D:P(D;;WD;;;OW)(A;;0x100000;;;{logon})S:(ML;;NRNW;;;ME)"));
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: valid SDDL and writable storage. The descriptor is freed by OwnedSd.
    unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(&sddl, SDDL_REVISION_1, &mut sd, None) }.ok()?;
    let sd = OwnedSd(sd);
    let sa = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0.0,
        bInheritHandle: false.into(),
    };
    // SAFETY: descriptor and NUL-terminated name are live. Reject every existing object.
    unsafe {
        let event = OwnedHandle(CreateEventExW(Some(&sa), name, CREATE_EVENT(0), EVENT_MODIFY_STATE.0).ok()?);
        (GetLastError() != ERROR_ALREADY_EXISTS).then_some(event)
    }
}

#[cfg(test)]
pub(crate) fn test_event() -> (Arc<Completion>, u64, OwnedHandle) {
    use windows::Win32::System::Com::CoCreateGuid;
    use windows::Win32::System::Threading::{OpenEventW, SYNCHRONIZATION_SYNCHRONIZE};

    let pid = std::process::id();
    // SAFETY: no arguments or initialization requirements.
    let hello = ((unsafe { CoCreateGuid() }.unwrap().to_u128() as u64) >> 2) | bopomola_protocol::COMPLETION_TAG;
    let registration = Completion::create(Some(pid), hello).expect("host registration");
    let name = HSTRING::from(bopomola_protocol::completion_name(pid, hello).unwrap());
    // SAFETY: the name lives through the call and the returned handle is owned.
    let event = unsafe { OpenEventW(SYNCHRONIZATION_SYNCHRONIZE, false, &name) }.expect("TIP can wait");
    (registration, hello, OwnedHandle(event))
}

#[test]
fn completion_event_is_wait_only_auto_reset_and_bound_to_one_connection() {
    use windows::Win32::Foundation::{ERROR_ACCESS_DENIED, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows::Win32::System::Threading::{OpenEventW, SYNCHRONIZATION_ACCESS_RIGHTS, WaitForSingleObject};

    let pid = std::process::id();
    let (registration, hello, event) = test_event();
    let other = Completion::create(Some(pid), hello ^ 1).expect("separate connection");
    let job = Arc::downgrade(&registration);
    let name = HSTRING::from(bopomola_protocol::completion_name(pid, hello).unwrap());
    // SAFETY: the event name outlives the calls and each successful open is closed by OwnedHandle.
    let open = |access| unsafe { OpenEventW(access, false, &name) }.map(OwnedHandle);
    for access in [EVENT_MODIFY_STATE, SYNCHRONIZATION_ACCESS_RIGHTS(0x40000)] {
        assert_eq!(open(access).err().expect("no signal or DACL changes").code(), ERROR_ACCESS_DENIED.to_hresult());
    }
    assert!(Completion::create(Some(pid), hello).is_none(), "never adopt an existing event");
    // SAFETY: a non-blocking check of the live wait-only handle.
    let poll = || unsafe { WaitForSingleObject(event.0, 0) };
    other.signal();
    assert_eq!(poll(), WAIT_TIMEOUT);
    job.upgrade().unwrap().signal();
    assert_eq!(poll(), WAIT_OBJECT_0);
    assert_eq!(poll(), WAIT_TIMEOUT);
    drop(registration);
    assert!(job.upgrade().is_none(), "a job cannot keep the connection alive");
    assert_eq!(poll(), WAIT_TIMEOUT);
}
