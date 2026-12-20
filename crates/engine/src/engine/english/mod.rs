mod auto;
mod index;
mod mixed;
mod replay;
mod run;

pub use auto::AutoEvent;
pub(in crate::engine) use index::english_table;
pub use index::english_writing;
pub(crate) use index::EnIndex;
#[cfg(test)]
pub(in crate::engine) use index::{english_table_of, ENGLISH_FILES};
pub(in crate::engine) use mixed::english_tail;
pub(in crate::engine) use run::truncate_previous_ascii_word;
