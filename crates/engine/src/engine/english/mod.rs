mod auto;
mod index;
mod mixed;
mod replay;
mod run;

pub use auto::AutoEvent;
pub(crate) use index::EnIndex;
pub(in crate::engine) use index::english_table;
pub use index::english_writing;
#[cfg(test)]
pub(in crate::engine) use index::{ENGLISH_FILES, english_table_of};
pub(in crate::engine) use mixed::english_tail;
pub(in crate::engine) use run::{run_as_shown, truncate_previous_ascii_word};
