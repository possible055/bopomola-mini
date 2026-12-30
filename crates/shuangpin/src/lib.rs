//! Pure Rust Double Pinyin scheme parser, validator, and built-in schemes.
//!
//! Zero external dependencies so both `bopomola-engine` and `bopomola-settings` share a single
//! clean-room parser without pulling the full IME engine into the settings UI.

mod import;
pub mod keys;
mod pikevm;
pub mod pinyin_table;
mod scheme;
pub mod user_words;

pub use scheme::{
    MAX_BODIES_PER_PAIR, MAX_PAIRS, SCHEME_ID_GB, SCHEME_ID_MICROSOFT, SCHEME_MAX_BYTES, SCHEME_MAX_LINE_BYTES,
    SCHEME_MAX_LINES, SchemeError, ShuangpinScheme,
};

/// Validates raw custom Shuangpin scheme bytes (`INI`, `JSON`, or `Rime` format).
pub fn validate_shuangpin_bytes(bytes: &[u8]) -> Result<(), SchemeError> {
    ShuangpinScheme::from_bytes(bytes).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::{import::rime as import_rime, pikevm};

    #[test]
    fn pikevm_handles_adversarial_redos_patterns_within_step_budget() {
        let input = "aaaaaaaaaaaaaaaa"; // MAX_SYL_BYTES = 16
        let pat1 = format!("{}b", "a?".repeat(31)); // 63 bytes <= 64
        let mut scratch = pikevm::PikeVmScratch::new();
        let mut steps = 0usize;
        let re1 = pikevm::PikeRegex::compile(&pat1, &mut scratch, &mut steps, import_rime::MAX_ALGEBRA_STEPS).unwrap();
        assert!(!re1.is_match(input, &mut scratch, &mut steps, import_rime::MAX_ALGEBRA_STEPS).unwrap());
        assert!(steps <= 10_000, "a?x31+b steps {steps} exceeded linear PikeVM budget");

        let mut steps2 = 0usize;
        let re2 =
            pikevm::PikeRegex::compile("(a|a)*b", &mut scratch, &mut steps2, import_rime::MAX_ALGEBRA_STEPS).unwrap();
        assert!(!re2.is_match(input, &mut scratch, &mut steps2, import_rime::MAX_ALGEBRA_STEPS).unwrap());
        assert!(steps2 <= 2_000, "(a|a)*b steps {steps2} exceeded linear PikeVM budget");
    }
}
