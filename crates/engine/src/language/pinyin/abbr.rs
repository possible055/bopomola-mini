//! Initial-only abbreviations (`xq` for 星期): which first Bopomofo symbols a bare pinyin initial stands for.

/// The first Bopomofo symbols an initial-only pinyin abbreviation stands for, or `None` when `py` is not one.
/// b ㄅ p ㄆ m ㄇ f ㄈ d ㄉ t ㄊ n ㄋ l ㄌ g ㄍ k ㄎ h ㄏ j ㄐ q ㄑ x ㄒ zh ㄓ ch ㄔ sh ㄕ r ㄖ z ㄗ or ㄓ, c ㄘ or ㄔ, s ㄙ or ㄕ (a bare z/c/s also abbreviates zh/ch/sh); y is ㄧ or ㄩ; w is ㄨ.
pub fn abbr_symbols(py: &str) -> Option<Vec<char>> {
    match py {
        "b" => Some(vec!['ㄅ']),
        "p" => Some(vec!['ㄆ']),
        "m" => Some(vec!['ㄇ']),
        "f" => Some(vec!['ㄈ']),
        "d" => Some(vec!['ㄉ']),
        "t" => Some(vec!['ㄊ']),
        "n" => Some(vec!['ㄋ']),
        "l" => Some(vec!['ㄌ']),
        "g" => Some(vec!['ㄍ']),
        "k" => Some(vec!['ㄎ']),
        "h" => Some(vec!['ㄏ']),
        "j" => Some(vec!['ㄐ']),
        "q" => Some(vec!['ㄑ']),
        "x" => Some(vec!['ㄒ']),
        "zh" => Some(vec!['ㄓ']),
        "ch" => Some(vec!['ㄔ']),
        "sh" => Some(vec!['ㄕ']),
        "r" => Some(vec!['ㄖ']),
        "z" => Some(vec!['ㄗ', 'ㄓ']),
        "c" => Some(vec!['ㄘ', 'ㄔ']),
        "s" => Some(vec!['ㄙ', 'ㄕ']),
        "y" => Some(vec!['ㄧ', 'ㄩ']),
        "w" => Some(vec!['ㄨ']),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abbreviations() {
        assert_eq!(abbr_symbols("x"), Some(vec!['ㄒ']));
        assert_eq!(abbr_symbols("zh"), Some(vec!['ㄓ']));
        assert_eq!(abbr_symbols("sh"), Some(vec!['ㄕ']));
        assert_eq!(abbr_symbols("y"), Some(vec!['ㄧ', 'ㄩ']));
        assert_eq!(abbr_symbols("w"), Some(vec!['ㄨ']));
        for py in ["", "a", "xi", "v", "zhi", "hh", "Q"] {
            assert_eq!(abbr_symbols(py), None, "{py:?}");
        }
    }

    #[test]
    fn bare_zcs_cover_retroflex() {
        assert_eq!(abbr_symbols("s"), Some(vec!['ㄙ', 'ㄕ']));
        assert_eq!(abbr_symbols("z"), Some(vec!['ㄗ', 'ㄓ']));
        assert_eq!(abbr_symbols("c"), Some(vec!['ㄘ', 'ㄔ']));
        assert_eq!(abbr_symbols("sh"), Some(vec!['ㄕ']));
    }
}
