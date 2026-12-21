use crate::tinylm::TinyLmError;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

thread_local! {
    static ACTIVE: RefCell<Option<(Arc<AtomicU64>, u64)>> = const { RefCell::new(None) };
}

pub(crate) fn scope<R>(live: Arc<AtomicU64>, expected: u64, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<(Arc<AtomicU64>, u64)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let prev = self.0.take();
            ACTIVE.with(|c| {
                *c.borrow_mut() = prev;
            });
        }
    }
    let prev = ACTIVE.with(|c| c.borrow_mut().replace((live, expected)));
    let _guard = Guard(prev);
    f()
}

#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.with(|c| c.borrow().is_some())
}

pub(super) fn inherit<R>(f: impl FnOnce() -> R + Send) -> impl FnOnce() -> R + Send {
    let token = ACTIVE.with(|c| c.borrow().clone());
    move || match token {
        Some((live, expected)) => scope(live, expected, f),
        None => f(),
    }
}

#[inline]
pub(crate) fn is_cancelled() -> bool {
    ACTIVE.with(|c| match c.borrow().as_ref() {
        Some((live, expected)) => live.load(Ordering::Acquire) != *expected,
        None => false,
    })
}

#[inline]
pub(crate) fn check() -> Result<(), TinyLmError> {
    if is_cancelled() {
        Err(TinyLmError::Cancelled)
    } else {
        Ok(())
    }
}
