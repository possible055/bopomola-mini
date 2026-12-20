mod pred_job;
mod prediction;
mod rerank;
mod sinit;

#[cfg(test)]
pub(in crate::engine) use pred_job::{assemble_chain_row, PCall, PGroup, PHit, PQuery};
pub use pred_job::{PredJob, PredResult, PredTrace};
#[cfg(test)]
pub(in crate::engine) use rerank::Choice;
pub(in crate::engine) use rerank::{next_generation, JobWord};
pub use rerank::{RerankJob, RerankOutcome, RerankResult, RerankTrace, StretchTrace};
pub use sinit::SinitStats;
pub(in crate::engine) use sinit::{
    pick_tentative_shown, pool_lists, sinit_b, sinit_b_toneless, sinit_swap, sinit_swap_toneless,
    stretch_is_confident_noop, text_of, Stretch, Swap,
};
