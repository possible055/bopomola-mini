mod batch;
pub(in crate::tinylm) mod dual;
mod forward;
pub(in crate::tinylm) mod prefix;
mod scratch;
mod tree;

#[cfg(test)]
pub(in crate::tinylm) use scratch::forget_pred_in_with_hook;
pub use scratch::RerankPending;
#[cfg(any(test, feature = "bench-isa"))]
pub(in crate::tinylm) use scratch::ScratchBuf;
pub(in crate::tinylm) use scratch::{
    ensure_len, forget_pred_in, mul_checked, pc, PredCache, Scratch, ScratchLoan, ScratchSlot, WeightScratch,
    WeightScratchLoan, WeightScratchSlot, Q8_TILE_ROWS,
};
