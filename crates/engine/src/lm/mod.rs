// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0).
mod capped;
mod completion;
mod decode;
pub(crate) mod model;
pub(crate) mod row;
mod scoring;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
pub(in crate::lm) use capped::fmt_g;
pub(crate) use capped::{CAPPED_ENT_BYTES, CappedEnts, DEMOTE_EDGE, PredExcl, cap_bits_bytes, capped_ent_from_le};
pub use capped::{
    CapMask, CappedCore, CappedLexicon, Demote, GENERATED_OVERLAY_TAGS, PACK_OOV_TAG, REFILL_PRED_TAG, REFILL_TAG,
    WORD_BOOST, WordBoost, WordBoostRow,
};

pub use decode::{
    DELTA_ABBR, DecodedTonelessWord, DecodedWord, EPS_SINIT_COARSE, EPS_SINIT_FINE, EPS_SINIT_MID, End, LEARN_EPS,
    LEARN_EPS_GLOBAL, Learn, MIXED_BONUS, MixedEdges, PATTERN_READINGS, PATTERN_WORDS, PATTERN_WORDS_PENALIZED,
    POOL_RECUR_GAMMA, POOL_RECUR_MIN_CHARS, RECUR_BETA, RECUR_CHARS, RecurGrams, Scored, ScoredToneless, Sinit,
    SinitLayer, TonelessMixedEdges, decode, decode_from, decode_from_fuzzy_scored, decode_segment,
    decode_segment_fuzzy, decode_segment_learned, decode_segment_pattern, decode_segment_toneless, fuzzy_path, history,
    pool_order, rerank_pool, rerank_pool_among, toneless_to_scored,
};
pub(crate) use decode::{
    PatternDecodeCache, TonelessDecodeCache, ZhuyinDecodeCache, decode_segment_fuzzy_cached,
    decode_segment_pattern_cached, decode_segment_pattern_flagged, decode_segment_toneless_cached, flypy_sstart_layer,
};

pub use model::{Lm, Successors};
#[cfg(test)]
pub(crate) use model::{test_classes, test_tri};

pub use scoring::Ctx;
pub(crate) use scoring::PredCtx;
#[cfg(test)]
pub(crate) use scoring::take_pred_ctx_calls_for_test;
pub(crate) use scoring::{LmStartupView, PlainCtx, Scores, SideFields};

use crate::lmidx::LmIdxError;
use crate::storage::backing::{AssetMode, MapError, StagedBytes};
use model::Kn;
use std::fmt;
use std::path::Path;

pub const LAMBDA_CHAT: f64 = 0.5;
pub const LAMBDA_FORMAL: f64 = 0.7;
/// Words the corpus never saw are pushed down by this much (lm.py UNSEEN_OVERLAY_PENALTY).
pub(in crate::lm) const UNSEEN_OVERLAY_PENALTY: f64 = 1.0;

/// The formal profile's Kneser-Ney beta (docs/spec/models.md §6.2): not the side file's, which
/// is the chat beta. Chat takes the beta the side file records.
pub const FORMAL_KN_BETA: f64 = 0.75;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Chat,
    Formal,
}

impl Profile {
    pub fn lambda(self) -> f64 {
        match self {
            Profile::Chat => LAMBDA_CHAT,
            Profile::Formal => LAMBDA_FORMAL,
        }
    }
    /// ABI code: 0 chat, 1 formal.
    pub fn from_code(code: u32) -> Option<Profile> {
        match code {
            0 => Some(Profile::Chat),
            1 => Some(Profile::Formal),
            _ => None,
        }
    }
}

/// What the decoder and `Engine::total_score` score a word with (docs/spec/decoder.md §3.4, §3.6): lambda and the profile,
/// which picks the trigram table (the profile's, when one is loaded: `Lm::uses_tri`) and the Kneser-Ney beta (`FORMAL_KN_BETA` for
/// formal, the side file's for chat). The Kneser-Ney side file is applied whenever one is loaded. `Lm::scoring` derives it from the
/// profile; a bare lambda (`From<f64>`) has no profile: the bigram with the side file as loaded, which is what every caller scored with
/// before the trigram level existed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scoring {
    pub lam: f64,
    pub profile: Option<Profile>,
}

impl From<f64> for Scoring {
    fn from(lam: f64) -> Scoring {
        Scoring { lam, profile: None }
    }
}

/// The trigram table file beside the model for `profile`.
pub(in crate::lm) fn tri_file(profile: Profile) -> &'static str {
    match profile {
        Profile::Chat => "trigram-chat.sjt3",
        Profile::Formal => "trigram.sjt3",
    }
}

/// `dir/name` beside the model: `None` when the path does not exist; a path that exists (a dangling symlink included) is `Some`,
/// and one that cannot even be examined is an error.
pub(in crate::lm) fn beside(model: &Path, name: &str) -> Result<Option<std::path::PathBuf>, ()> {
    let side = model.with_file_name(name);
    match std::fs::symlink_metadata(&side) {
        Ok(_) => Ok(Some(side)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err(()),
    }
}

/// The Kneser-Ney beta a scoring with `profile` applies: formal `FORMAL_KN_BETA`; chat and a bare lambda the side file's own.
pub(in crate::lm) fn kn_beta(kn: &Kn, profile: Option<Profile>) -> f64 {
    if profile == Some(Profile::Formal) { FORMAL_KN_BETA } else { kn.beta }
}

/// Opens `path` once and maps it temporarily for load-time validation, turning a 0-byte regular file into an empty `Mem`
/// buffer so `parse_staged*` reports `Format` (matching `std::fs::read`), while missing, non-regular, unreadable, or
/// past-`isize::MAX` paths remain `LmError::Io`.
/// With `AssetMode::SpeedFirst` the file is mapped whole and kept mapped (SPEEDFIRST-FULLMAP §1.1).
pub(in crate::lm) fn staged_or_empty(path: &Path, mode: AssetMode) -> Result<StagedBytes, LmError> {
    // SAFETY: callers follow the read-only staging contract (no in-place rewrite or truncation while `TempMapped` is alive, and in speed
    // first while the `Lm` lives; build_lm.py, build_classes.py, kn_cont.py, build_trigram.py and install paths replace files by rename).
    match unsafe { StagedBytes::open_staged_mode(path, None, mode) } {
        Ok(s) => Ok(s),
        Err(MapError::Empty) => Ok(StagedBytes::Mem(Vec::new())),
        Err(MapError::Io | MapError::TooLarge) => Err(LmError::Io),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmError {
    Io,
    Format,
    /// The Kneser-Ney side file (`kn.sjkn`) exists but cannot be read, or does not match the model (docs/spec/decoder.md §3.3).
    KnSide,
    /// The trigram table (`trigram.sjt3`) exists but cannot be read, or does not match the model (docs/spec/decoder.md §3.4).
    TriTable,
    /// The model's index file (`<model>.sjli`, docs/spec/models.md §2.4) is there (or was named) and fails this check of it.
    Index(LmIdxError),
}

impl fmt::Display for LmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LmError::Io => "cannot read language model file",
            LmError::Format => "bad language model file",
            LmError::KnSide => "unreadable or mismatching Kneser-Ney side file (kn.sjkn)",
            LmError::TriTable => "unreadable or mismatching trigram table (trigram.sjt3)",
            LmError::Index(e) => return e.fmt(f),
        })
    }
}

/// Where `Lm::load_indexed` and `Lm::load_indexed_for_profile` take the model's index from (docs/spec/models.md §2.4).
pub enum LmIdxFrom<'a> {
    /// The file beside the model with its name and the extension `sjli`, when there is one (no directory entry of that name: the two
    /// tables are built on the heap, as without this option; a dangling link is a file that fails to open).
    Beside,
    /// This file, which must be there (the evaluation tools' `--lmidx-bin`).
    File(&'a Path),
    /// These bytes (the builder's own check of an image, the tests).
    Image(Vec<u8>),
}

impl std::error::Error for LmError {}

#[inline]
pub(in crate::lm) fn le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}
#[inline]
pub(in crate::lm) fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
#[inline]
pub(in crate::lm) fn le_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
#[inline]
pub(in crate::lm) fn le_f64(b: &[u8], at: usize) -> f64 {
    f64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// Python `10 ** lp` is libm `pow`. With a constant base LLVM rewrites `powf` to `exp10`, which rounds
/// differently in the last bit (seen as 1-ulp score differences), so the base is hidden from the optimizer.
pub(crate) fn pow10(lp: f64) -> f64 {
    std::hint::black_box(10.0f64).powf(lp)
}

pub(in crate::lm) fn word_term(lam: f64, p: f64, lp: f64) -> f64 {
    lam * p.log10() + (1.0 - lam) * lp
}
