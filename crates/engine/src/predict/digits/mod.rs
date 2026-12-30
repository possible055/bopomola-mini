mod legal;
mod lookup;
mod scorer;
mod words;

pub use crate::lexicon::binary::digits::{
    DigitTable, MAX_BUF, MAX_COMP_PREFIX_CHARS, RHO, RHO_COMP, RHO_DUP, RHO_SYM, is_alphabet,
};
#[cfg(test)]
pub(crate) use crate::lexicon::binary::digits::{GAMMA, Img, SEC_C, SEC_P_OUTER, SEC_Q, ShardedWords, check};

pub use legal::{DigitSums, Legal};
#[cfg(test)]
pub(in crate::predict) use scorer::Found;
pub use scorer::{CompCtx, Decision, PlainReuse, Scorer, lp_z_words};
pub use words::DigitWords;
pub(crate) use words::predict_digits_capped;
pub(in crate::predict) use words::{CompactDigitWords, DigitWordRef};
