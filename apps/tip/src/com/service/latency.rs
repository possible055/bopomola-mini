use crate::link::client;
use crate::ui::candidate::Presented;
use bopomola_winutil::fs::OwnedHandle;
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;
use windows::Win32::System::Memory::{
    FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, OpenFileMappingW, UnmapViewOfFile,
};
use windows_core::HSTRING;

// Shared with scripts/analyze-trace.py: attachment count, sample count, then (endpoint, elapsed_us) pairs.
const WORDS: usize = 16384;

#[derive(Clone, Copy)]
enum Source {
    Key,
    Poll,
    Recovery,
}

pub(super) struct Latency {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    start: Cell<Option<Instant>>,
    next: Cell<Option<Source>>,
}

impl Latency {
    pub(super) fn open() -> Option<Self> {
        let id = std::env::var("BOPOMOLA_TIP_TRACE").ok()?;
        if id.len() != 32
            || !id.bytes().all(|b| b.is_ascii_hexdigit())
            || !client::allows_left_context()
            || !client::allow_learning_process()
        {
            return None;
        }
        let name = HSTRING::from(format!(r"Local\BopoMolaMini.TipLatency.v1.{id}"));
        // SAFETY: Only open the collector's existing mapping; never inherit the handle or create a file.
        let handle = OwnedHandle(unsafe { OpenFileMappingW(FILE_MAP_WRITE.0, false, &name) }.ok()?);
        Self::map(handle)
    }

    fn map(handle: OwnedHandle) -> Option<Self> {
        // SAFETY: Request the entire fixed-size buffer, not a size supplied by the other process.
        let view = unsafe { MapViewOfFile(handle.0, FILE_MAP_WRITE, 0, 0, WORDS * size_of::<u32>()) };
        if view.Value.is_null() {
            return None;
        }
        let trace = Self { view, start: Cell::new(None), next: Cell::new(None) };
        trace.words()[0].fetch_add(1, Ordering::Relaxed);
        Some(trace)
    }

    fn words(&self) -> &[AtomicU32; WORDS] {
        // SAFETY: The page-aligned read/write view covers WORDS u32s until Drop. Writers use aligned
        // atomics and the collector reads the buffer once the session ends.
        unsafe { &*self.view.Value.cast() }
    }

    pub(super) fn invalidate(&self) {
        self.start.set(None);
        self.next.set(None);
    }

    pub(super) fn key(&self, start: Instant, recovery: bool) {
        self.start.set(Some(start));
        self.next.set(Some(if recovery { Source::Recovery } else { Source::Key }));
    }

    pub(super) fn snapshot(&self) {
        self.next.set(Some(Source::Poll));
    }

    pub(super) fn preedit_changed(&self) {
        self.record(7);
    }

    pub(super) fn presented(&self, endpoint: Presented) {
        let Some(source) = self.next.take() else { return };
        let kind = match (source, endpoint) {
            (Source::Key, Presented::D2d) => 1,
            (Source::Key, Presented::Tsf) => 2,
            (Source::Poll, Presented::D2d) => 3,
            (Source::Poll, Presented::Tsf) => 4,
            (Source::Recovery, Presented::D2d) => 5,
            (Source::Recovery, Presented::Tsf) => 6,
        };
        self.record(kind);
    }

    fn record(&self, kind: u32) {
        let Some(start) = self.start.get() else { return };
        let elapsed = start.elapsed().as_micros().min(u32::MAX as u128) as u32;
        let words = self.words();
        let index = words[1].fetch_add(1, Ordering::Relaxed) as usize;
        if index < (WORDS - 2) / 2 {
            words[2 + index * 2].store(kind, Ordering::Relaxed);
            words[3 + index * 2].store(elapsed, Ordering::Relaxed);
        }
    }
}

impl Drop for Latency {
    fn drop(&mut self) {
        // SAFETY: This instance owns a successful MapViewOfFile, and no references escape it.
        unsafe {
            let _ = UnmapViewOfFile(self.view);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE};
    use windows_core::PCWSTR;

    #[test]
    fn only_current_updates_reach_the_latency_collector_once() {
        // SAFETY: No file or name, a private page-backed buffer with the collector's format.
        let handle =
            unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, 0, 65536, PCWSTR::null()) }
                .unwrap();
        let trace = Latency::map(OwnedHandle(handle)).unwrap();
        trace.key(Instant::now(), false);
        trace.presented(Presented::Tsf);
        trace.presented(Presented::D2d);
        trace.preedit_changed();
        trace.snapshot();
        trace.presented(Presented::D2d);
        trace.snapshot();
        trace.invalidate();
        trace.presented(Presented::D2d);
        trace.preedit_changed();
        trace.key(Instant::now(), true);
        trace.presented(Presented::D2d);
        let words = trace.words();
        assert_eq!(words[1].load(Ordering::Relaxed), 4);
        assert_eq!([2, 4, 6, 8].map(|i| words[i].load(Ordering::Relaxed)), [2, 7, 3, 5]);
    }
}
