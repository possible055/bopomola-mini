mod pred_job;
mod prediction;
mod rerank;
mod sinit;

#[cfg(test)]
pub(in crate::engine) use pred_job::{PCall, PGroup, PHit, PQuery, assemble_chain_row};
pub use pred_job::{PredJob, PredResult, PredTrace};
#[cfg(test)]
pub(in crate::engine) use rerank::Choice;
pub(in crate::engine) use rerank::{JobWord, next_generation};
pub use rerank::{PreviousCandidates, RerankJob, RerankOutcome, RerankResult, RerankTrace, RerankWarmup, StretchTrace};
pub use sinit::SinitStats;
pub(in crate::engine) use sinit::{
    Stretch, Swap, pick_tentative_shown, pool_lists, sinit_b, sinit_b_toneless, sinit_swap, sinit_swap_toneless,
    stretch_is_confident_noop, text_of, touches,
};
