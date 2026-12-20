mod legal;
mod scorer;
mod words;

#[cfg(test)]
pub(crate) use crate::lexicon::binary::digits::{
    check, Img, ShardedWords, BETA, GAMMA, LONG, SEC_C, SEC_D, SEC_P_INNER, SEC_P_OUTER, SEC_Q, SEC_W,
};
pub use crate::lexicon::binary::digits::{
    is_alphabet, DigitTable, MAX_BUF, MAX_COMP_PREFIX_CHARS, RHO, RHO_COMP, RHO_DUP, RHO_SYM,
};

pub use legal::{DigitSums, Legal};
#[cfg(test)]
pub(in crate::predict) use scorer::Found;
pub use scorer::{lp_z_words, CompCtx, Decision, PlainReuse, Scorer};
pub(crate) use words::predict_digits_capped;
pub use words::DigitWords;
pub(in crate::predict) use words::{CompactDigitWords, DigitWordRef};
