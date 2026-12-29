#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) mod cancel;
mod compute;
mod inference;
mod load;
pub mod rerank;
#[cfg(test)]
pub(crate) mod tests;
pub mod trace;
mod weights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RerankThreads {
    Single,
    Dual,
}

pub use inference::RerankPending;
pub use load::TinyLm;
pub(crate) use rerank::fused_scores_and_eligible;
pub use rerank::{GAMMA_SPLIT, Learning, broken_curated_counts, manual_mask, pick, pick_masked, pick_masked_penalized};
pub use trace::TinyLmTraceStats;

#[derive(Clone, Copy, Default)]
pub(crate) struct RerankContext {
    pub(crate) epoch: Option<u64>,
    pub(crate) stretch: Option<(usize, usize)>,
    pub(crate) omit_eos: bool,
}

use std::fmt;
use std::sync::Arc;

pub struct RerankVocabulary(pub(crate) Arc<TinyLm>);

impl RerankVocabulary {
    pub fn contains(&self, ch: char) -> bool {
        (ch == SEP_CHAR && self.0.boundary_k.is_some()) || self.0.ids.get(ch).is_some()
    }
}

pub(in crate::tinylm) const MAGIC: &[u8; 8] = b"SJTL0001";
pub(in crate::tinylm) const HEADER: usize = 100;
pub(in crate::tinylm) const VERSION: u32 = 1;
/// S7c-2c: version 2 is version 1's 100 header bytes (magic and version field changed) plus the chat and formal delta (f64).
pub(in crate::tinylm) const MAGIC_V2: &[u8; 8] = b"SJTL0002";
pub(in crate::tinylm) const HEADER_V2: usize = 116;
pub(in crate::tinylm) const VERSION_V2: u32 = 2;
/// Rerank strength: version 3 is version 2's 116 header bytes (magic and version field changed) plus four (alpha, tau, delta)
/// f64 triples: chat conservative at 116, chat aggressive at 140, formal conservative at 164, formal aggressive at 188.
pub(in crate::tinylm) const MAGIC_V3: &[u8; 8] = b"SJTL0003";
pub(in crate::tinylm) const HEADER_V3: usize = 212;
pub(in crate::tinylm) const VERSION_V3: u32 = 3;
/// docs/spec/models.md §3.5, §8.1: version 4 is version 3's 212 header bytes (magic and version field changed) plus, at 212, the 32-byte
/// SHA-256 of the Kneser-Ney side file (kn.sjkn) alpha, tau and delta were tuned with; all zero = tuned without one. Versions
/// 1 to 3 count as all zero.
pub(in crate::tinylm) const MAGIC_V4: &[u8; 8] = b"SJTL0004";
pub(in crate::tinylm) const HEADER_V4: usize = 244;
pub(in crate::tinylm) const VERSION_V4: u32 = 4;
/// docs/spec/semantic-rerank.md §5.2: version 5 is version 4's 244 header bytes (magic and version field changed) plus, at 244, a u32: the
/// left-context length L in characters the model was trained to read, 1 <= L <= ctx - 2 (out of range: the file is refused).
/// Versions 1 to 4 declare none.
pub(in crate::tinylm) const MAGIC_V5: &[u8; 8] = b"SJTL0005";
pub(in crate::tinylm) const HEADER_V5: usize = 248;
pub(in crate::tinylm) const VERSION_V5: u32 = 5;
/// docs/spec/semantic-rerank.md §2.1, §5.2: version 6 is version 5's 248 header bytes (magic and version field changed) plus, at 248, a u32 of
/// format flags (bit 0: the boundary format; every other bit must be 0) and, at 252, a u32 policy-key threshold K (Han characters,
/// 1 <= K <= ctx - 2 with bit 0 set, else 0). With bit 0 the vocabulary is V - 4 characters, then [SEP] as id V - 1 (not in the code point list).
pub(in crate::tinylm) const MAGIC_V6: &[u8; 8] = b"SJTL0006";
pub(in crate::tinylm) const HEADER_V6: usize = 256;
pub(in crate::tinylm) const VERSION_V6: u32 = 6;
/// Version 7 shares version 6's header and adds `[EOS]` with `flags = 3`; [SEP] is id V - 2 and [EOS] is id V - 1.
pub(in crate::tinylm) const MAGIC_V7: &[u8; 8] = b"SJTL0007";
pub(in crate::tinylm) const HEADER_V7: usize = HEADER_V6;
pub(in crate::tinylm) const VERSION_V7: u32 = 7;
pub(in crate::tinylm) const FLAG_SEP: u32 = 1;
pub(in crate::tinylm) const FLAG_EOS: u32 = 2;
/// The boundary of a key string (`TinyLm::key_for_len`): U+0000 stands for [SEP]; every other non-Han character is merged into it first.
pub(in crate::tinylm) const SEP_CHAR: char = '\0';
/// docs/spec/semantic-rerank.md §2.1: a guard on delta, far above the S7e grid (at most 4).
pub(in crate::tinylm) const MAX_DELTA: f64 = 1000.0;
pub(in crate::tinylm) const PAD: u32 = 0;
pub(in crate::tinylm) const UNK: u32 = 1;
pub(in crate::tinylm) const BOS: u32 = 2;
/// Candidates per forward pass (right-padded with PAD; the causal mask keeps the padding out of the real positions).
pub const BATCH: usize = 8;
/// docs/spec/prediction.md §3.3 step 8: the prediction row keys a start with at most this many characters of the text before it (`key_for_pred`);
/// past it the front is cut by whole `PRED_KEY_STEP`s, so the key keeps its first character for `PRED_KEY_STEP` keys and the row's prefix cache
/// (`PredCache::toks`) stays valid while the text grows.
pub const PRED_KEY_MAX: usize = 55;
/// The step `key_for_pred` cuts the front of a long text by (`PRED_KEY_MAX`).
pub const PRED_KEY_STEP: usize = 16;
/// `shared_prefix_ll`'s fallback to `ll_batch` runs this many sequences or fewer as one batch: the prediction row's 9 items
/// (`predict::PREDICT_MAX`, docs/spec/prediction.md §3.3 step 8) in one pass instead of 8 + 1.
pub(in crate::tinylm) const ONE_PASS_MAX: usize = 9;
/// How many n-best candidates the model reranks (S7a: the first 8).
pub const TOPK: usize = 8;
/// docs/spec/semantic-rerank.md §2.2: the largest `.sjtl` `load` reads. The shipped M model in int8 is about 15 MB.
pub const MAX_FILE: u64 = 64 << 20;
// docs/spec/semantic-rerank.md §2.2: header bounds of the shipped model's order of magnitude, so that the forward pass's allocations are
// bounded too. The M model (S7c-1, docs/spec/semantic-rerank.md) is V 9,717 (9,714 characters + PAD, UNK, BOS), ctx 64, d 384, 6 layers.
pub(in crate::tinylm) const MAX_V: usize = 65_536;
pub(in crate::tinylm) const MAX_CTX: usize = 1_024;
pub(in crate::tinylm) const MAX_D: usize = 2_048;
pub(in crate::tinylm) const MAX_LAYERS: usize = 64;
pub(in crate::tinylm) const LN10: f64 = std::f64::consts::LN_10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TinyLmError {
    Io,
    Format,
    /// The candidate and required special tokens do not fit the context.
    TooLong,
    /// `load_paired`: the file was tuned with another n-gram model (its recorded SHA-256 differs).
    OtherNgram,
    /// `load_paired`: the Kneser-Ney side file of the n-gram model is not the one the file was tuned with (docs/spec/models.md §3.5, §8.1).
    KneserNey(KnPairing),
    Cancelled,
}

/// Which way the Kneser-Ney side file and the `.sjtl` disagree (docs/spec/models.md §3.5, §8.1: each needs another remedy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnPairing {
    /// The side file is loaded, but the `.sjtl` was tuned without one (all-zero hash, or a version 1 to 3 file).
    TunedWithout,
    /// The side file is loaded, and the `.sjtl` was tuned with a different one.
    OtherSideFile,
    /// The side file is not loaded, but the `.sjtl` was tuned with one.
    TunedWith,
}

impl fmt::Display for TinyLmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TinyLmError::Io => "cannot read tiny language model file (.sjtl)",
            TinyLmError::Format => "bad tiny language model file (.sjtl)",
            TinyLmError::TooLong => "candidate does not fit the context of the tiny language model (.sjtl)",
            TinyLmError::OtherNgram => "this .sjtl was tuned with another n-gram model (SHA-256 differs)",
            TinyLmError::KneserNey(KnPairing::TunedWithout) => {
                "the Kneser-Ney side file (kn.sjkn) is loaded, but this .sjtl was tuned without one"
            }
            TinyLmError::KneserNey(KnPairing::OtherSideFile) => {
                "this .sjtl was tuned with another Kneser-Ney side file (the SHA-256 of kn.sjkn differs)"
            }
            TinyLmError::KneserNey(KnPairing::TunedWith) => {
                "this .sjtl was tuned with a Kneser-Ney side file (kn.sjkn), but none is loaded"
            }
            TinyLmError::Cancelled => "tiny language model inference was cancelled",
        })
    }
}
impl std::error::Error for TinyLmError {}

/// Which of a profile's (alpha, tau, delta) the rerank uses (docs/spec/semantic-rerank.md §7). The codes are the C
/// ABI's (`shanjie_engine_set_rerank_level`); a version 1 or 2 file has only the standard one and gives it for every level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RerankLevel {
    Conservative = 0,
    Standard = 1,
    Aggressive = 2,
}

impl RerankLevel {
    pub fn from_code(code: u32) -> Option<RerankLevel> {
        match code {
            0 => Some(RerankLevel::Conservative),
            1 => Some(RerankLevel::Standard),
            2 => Some(RerankLevel::Aggressive),
            _ => None,
        }
    }
}

/// The one check of every (alpha, tau, delta) in the header (docs/spec/semantic-rerank.md §10): alpha finite (a NaN alpha would pick
/// nothing sensible), tau not NaN (it may be infinite: no threshold), delta in [0, `MAX_DELTA`] (the range test also rejects NaN,
/// the infinities and negatives; -0.0 passes and compares as 0 in `pick`).
pub(in crate::tinylm) fn valid_params((alpha, tau, delta): (f64, f64, f64)) -> bool {
    alpha.is_finite() && !tau.is_nan() && (0.0..=MAX_DELTA).contains(&delta)
}

#[cfg(feature = "bench-isa")]
pub use compute::backend::IsaOverride;
pub use compute::backend::{ActiveBackend, Backend, BackendFallback, InferenceBackend};
#[cfg(feature = "bench-isa")]
pub use compute::bench::{BenchDims, BenchLoadError, BenchScratch, LinearOp};
