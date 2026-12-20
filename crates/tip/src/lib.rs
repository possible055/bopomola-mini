pub mod document;
pub mod input;
pub mod link;
pub mod ui;

mod com;
mod guard;
mod guids;
mod tsf;

pub(crate) use bopomola_winutil::{pipeio, token};
pub use document::layout_retry;
pub use input::{appinfo, cjk_spacing, keys, leftctx, privacy_gate, shift_tap};
pub use ui::candidate::layout as candlayout;
pub use ui::langbar;

// Keep the original public paths without making the pipe client depend on the UI.
pub mod poll {
    pub use crate::link::poll::*;
    pub use crate::ui::candidate::visibility::{
        hides_first_syllable_row, is_browser_exe, single_syllable, BROWSER_EXES,
    };
}

/// Maximum rows shown in the single-column candidate window (digits 1–9).
pub(crate) const MAX_VISIBLE_ROWS: usize = 9;

#[cfg(test)]
pub(crate) static GDI_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod r2_tests;
