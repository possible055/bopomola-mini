mod batch;
mod forward;
pub(in crate::tinylm) mod prefix;
mod scratch;

pub use scratch::RerankPending;
pub(in crate::tinylm) use scratch::{
    ensure_len, forget_pred_in, mul_checked, pc, PredCache, Scratch, ScratchLoan, ScratchSlot, WeightScratch,
    WeightScratchLoan, WeightScratchSlot,
};
#[cfg(test)]
pub(in crate::tinylm) use scratch::{forget_pred_in_with_hook, ScratchBuf, ScratchStorage};
