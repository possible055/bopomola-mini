pub mod api;
pub mod assets;
pub mod engine;
pub mod eval;
pub mod language;
pub mod learn;
pub mod lexicon;
pub mod lm;
pub(crate) mod predict;
pub mod script;
pub(crate) mod storage;
mod symbols;
pub mod tinylm;
pub mod user_words;

pub use language::english::auto::binary as engauto;
pub use language::flypy;
pub use language::zhuyin::{fuzzy, tone3};
pub use learn::store as learn_store;
pub use lexicon::binary as lexbin;
pub(crate) use lexicon::binary::packimg;
pub use lexicon::{
    Error, Learner, Lexicon, ManualSet, NoLearning, OverlayLayer, Syls, VARIANT_GAP, VariantOrder, VariantRow, WordBuf,
    decode, decode_beam, decode_beam_toneless,
};
pub use lm::model::index as lmidx;
pub use predict::index::binary as predidx;
pub use tinylm::rerank::colloquial;

pub(crate) use language::english::{auto as english_auto, mixed, next as english_next};
pub(crate) use language::zhuyin::reading;
pub(crate) use language::{pattern, pinyin};
pub(crate) use lexicon::{
    Builder, Ent, KeyIds, LexStartupView, MANUAL_TAG, ROW_EXEMPT, ROW_FORCED, gallop, le32, le64, overlay_row, search,
};
#[cfg(test)]
pub(crate) use lexicon::{Core, CoreParts, ROW_PACK, Reading};
pub(crate) use lm::model::trigram;
pub(crate) use predict::digits;
pub(crate) use storage::{block_cache, mmap};

pub const BEAM: usize = 32;
pub const PER_KEY: usize = 12;
/// S1 candidate path (docs/spec/decoder.md §4.1): 64 candidates need a beam of at least 64. S0 BEAM stays for `unigram`/golden.
pub const BEAM_S1: usize = 64;
