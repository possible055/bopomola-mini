mod legal;
mod lookup;
mod scorer;

pub(crate) use crate::lexicon::binary::digits::ShardedWords;
pub use crate::lexicon::binary::digits::{
    DigitTable, MAX_BUF, MAX_COMP_PREFIX_CHARS, RHO, RHO_COMP, RHO_DUP, RHO_SYM, is_alphabet,
};
#[cfg(test)]
pub(crate) use crate::lexicon::binary::digits::{GAMMA, Img, SEC_C, SEC_P_OUTER, SEC_Q, check};

pub(in crate::predict) mod words;
pub use legal::{DigitSums, Legal};
pub use lookup::PlainReuse;
pub use scorer::{CompCtx, Decision, Scorer, lp_z_words};
pub use words::DigitWords;
