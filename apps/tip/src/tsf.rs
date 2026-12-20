use std::mem::ManuallyDrop;
use windows::Win32::UI::TextServices::TF_SELECTION;
use windows_core::{IUnknown, Interface};

/// Canonical COM identity integer key via `QueryInterface(IID_IUnknown)` (falls back to raw pointer if QI fails).
#[cfg(windows)]
pub(crate) fn com_identity_key<T: Interface>(obj: &T) -> usize {
    obj.cast::<IUnknown>().map(|u| u.as_raw() as usize).unwrap_or_else(|_| obj.as_raw() as usize)
}

/// Canonical COM object identity comparison via `QueryInterface(IID_IUnknown)` (falls back to raw pointer if QI fails).
#[cfg(windows)]
pub(crate) fn same_com_identity<T: Interface>(a: &T, b: &T) -> bool {
    com_identity_key(a) == com_identity_key(b)
}

/// Ensures the `ManuallyDrop<Option<ITfRange>>` inside a `TF_SELECTION` filled by `GetSelection` is always released.
pub(crate) struct SelGuard(pub [TF_SELECTION; 1]);

impl SelGuard {
    pub(crate) fn new() -> Self {
        Self([TF_SELECTION::default()])
    }
}

impl Drop for SelGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0[0].range` was initialized by `Default` or filled by `GetSelection` and is dropped exactly once here.
        unsafe { ManuallyDrop::drop(&mut self.0[0].range) };
    }
}
