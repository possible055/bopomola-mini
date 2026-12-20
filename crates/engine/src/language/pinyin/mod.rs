//! Toneless, continuous Hanyu Pinyin input (docs/spec/pinyin.md): the front end that turns a line of pinyin letters into pattern units
//! (`crate::language::pattern::Unit`) the decoder reads through the zhuyin lexicon, and the candidates decoded from them.
//!
//! Adapted from `alstonhsiao/BopoMola-pinyin` by Alston Hsiao (Apache-2.0).
//!
//! Pipeline: `segment` cuts the line into pieces, `zhuyin` maps each complete syllable to toneless Bopomofo, `abbr` reads a bare initial
//! as an abbreviation, `tolerant` adds typo alternatives of complete syllables and the syllables an unfinished last piece may become, and
//! `frontend` hands the units of the best segmentations to `Engine::decode_pattern` and `Engine::pattern_words`. `Layout::Pinyin`
//! (`core/src/engine/pinyin_mode.rs`) drives it key by key with asynchronous TinyLM reranking.
pub mod abbr;
pub mod frontend;
pub mod segment;
pub mod tolerant;
pub mod zhuyin;
