//! One Hanyu Pinyin syllable (toneless) to one toneless Bopomofo syllable.
//!
//! Input: lowercase ASCII, `v` (or `ü`) stands for ü. No tone marks or tone digits.
//! Output: the Bopomofo symbols in initial, medial, final order, without a tone mark (the first-tone form), e.g. `"zhuang"` ->
//! `"ㄓㄨㄤ"`. The function may accept a few combinations Mandarin does not use (e.g. `"fong"`): the caller keeps only the syllables the
//! lexicon has, so over-acceptance is harmless; rejecting a real syllable is a bug.

/// The toneless Bopomofo syllable of the pinyin syllable `py`, or `None` when `py` is not a pinyin syllable.
///
/// Rules (standard Hanyu Pinyin):
/// - Initials: b ㄅ p ㄆ m ㄇ f ㄈ d ㄉ t ㄊ n ㄋ l ㄌ g ㄍ k ㄎ h ㄏ j ㄐ q ㄑ x ㄒ zh ㄓ ch ㄔ sh ㄕ r ㄖ z ㄗ c ㄘ s ㄙ (two-letter initials
///   first).
/// - `zhi chi shi ri zi ci si`: the initial alone (`"zhi"` -> `"ㄓ"`, `"si"` -> `"ㄙ"`).
/// - Finals without an initial use y/w spelling: `yi` ㄧ, `ya` ㄧㄚ, `ye` ㄧㄝ, `yao` ㄧㄠ, `you` ㄧㄡ, `yan` ㄧㄢ, `yin` ㄧㄣ, `yang` ㄧㄤ,
///   `ying` ㄧㄥ, `yo` ㄧㄛ, `yu` ㄩ, `yue` ㄩㄝ, `yuan` ㄩㄢ, `yun` ㄩㄣ, `yong` ㄩㄥ, `wu` ㄨ, `wa` ㄨㄚ, `wo` ㄨㄛ, `wai` ㄨㄞ, `wei` ㄨㄟ,
///   `wan` ㄨㄢ, `wen` ㄨㄣ, `wang` ㄨㄤ, `weng` ㄨㄥ; and the bare finals `a` ㄚ, `o` ㄛ, `e` ㄜ, `ai` ㄞ, `ei` ㄟ, `ao` ㄠ, `ou` ㄡ, `an` ㄢ,
///   `en` ㄣ, `ang` ㄤ, `eng` ㄥ, `er` ㄦ.
/// - After j, q, x the `u` is ü: `ju` ㄐㄩ, `que` ㄑㄩㄝ, `xuan` ㄒㄩㄢ, `jun` ㄐㄩㄣ. `jv`/`jü` mean the same.
/// - After n, l: `nv`/`nü` ㄋㄩ, `lve`/`lue`/`lüe` ㄌㄩㄝ; plain `nu` ㄋㄨ, `lu` ㄌㄨ.
/// - Abbreviated finals: `iu` = ㄧㄡ, `ui` = ㄨㄟ, `un` = ㄨㄣ (ㄩㄣ after j, q, x), `ong` = ㄨㄥ, `iong` = ㄩㄥ.
/// - Other finals after an initial: `a` ㄚ, `o` ㄛ, `e` ㄜ, `ai` ㄞ, `ei` ㄟ, `ao` ㄠ, `ou` ㄡ, `an` ㄢ, `en` ㄣ, `ang` ㄤ, `eng` ㄥ, `i` ㄧ,
///   `ia` ㄧㄚ, `ie` ㄧㄝ, `iao` ㄧㄠ, `ian` ㄧㄢ, `in` ㄧㄣ, `iang` ㄧㄤ, `ing` ㄧㄥ, `u` ㄨ, `ua` ㄨㄚ, `uo` ㄨㄛ, `uai` ㄨㄞ, `uan` ㄨㄢ,
///   `uang` ㄨㄤ, `ue`/`ve` ㄩㄝ (only after j q x n l), `v` ㄩ.
/// - `bo po mo fo` are ㄅㄛ ㄆㄛ ㄇㄛ ㄈㄛ.
/// - Anything else (empty string, uppercase, digits, `'`, unknown letters, a lone initial like `"zh"`) is `None`.
pub fn to_zhuyin(py: &str) -> Option<String> {
    if py.is_empty() {
        return None;
    }
    if let Some(z) = ZERO_INITIAL.iter().find_map(|(sp, bopo)| (*sp == py).then_some(*bopo)) {
        return Some(z.to_string());
    }
    let (init, rest) = INITIALS.iter().find_map(|(sp, bopo)| py.strip_prefix(sp).map(|rest| (*bopo, rest)))?;
    if rest.is_empty() {
        return None;
    }
    // `zhi chi shi ri zi ci si`: the initial alone.
    if rest == "i" && matches!(init, 'ㄓ' | 'ㄔ' | 'ㄕ' | 'ㄖ' | 'ㄗ' | 'ㄘ' | 'ㄙ') {
        return Some(init.to_string());
    }
    // `ü` is the same letter as `v`.
    let rest = rest.replace('ü', "v");
    let rest = match init {
        // After j, q, x the written `u` is ü: `ju` -> ㄐㄩ, `jue` -> ㄐㄩㄝ, `xuan` -> ㄒㄩㄢ.
        'ㄐ' | 'ㄑ' | 'ㄒ' if rest.starts_with('u') => format!("v{}", &rest[1..]),
        // After n, l the `ue` of `lue`/`nue` is ü too.
        'ㄋ' | 'ㄌ' if rest == "ue" => "ve".to_string(),
        _ => rest,
    };
    let final_ = FINALS.iter().find_map(|(sp, bopo)| (*sp == rest).then_some(*bopo))?;
    Some(format!("{init}{final_}"))
}

/// Every pinyin spelling `to_zhuyin` accepts (initial + final combinations, the `zhi`-type syllables, the y/w and bare-final syllables;
/// both `u` and `v` spellings of ü after j q x n l), sorted and without duplicates. The caller keeps the ones the lexicon has.
pub fn syllables() -> Vec<String> {
    let mut out: Vec<String> = ZERO_INITIAL.iter().map(|(sp, _)| sp.to_string()).collect();
    for (init, _) in INITIALS {
        for (fin, _) in FINALS {
            out.push(format!("{init}{fin}"));
            if let Some(rest) = fin.strip_prefix('v') {
                out.push(format!("{init}u{rest}"));
            }
        }
    }
    out.retain(|sp| to_zhuyin(sp).is_some());
    out.sort();
    out.dedup();
    out
}

/// The pinyin initial of `py` (`"zh"` for `"zhong"`, `""` for a y/w or bare-final syllable) and the rest.
pub fn split_initial(py: &str) -> (&str, &str) {
    match INITIALS.iter().find(|(sp, _)| py.starts_with(sp)) {
        Some((sp, _)) => py.split_at(sp.len()),
        None => ("", py),
    }
}

/// The consonant initials. The two-letter ones come first so that `zh` is never read as `z` + `h..`.
const INITIALS: [(&str, char); 21] = [
    ("zh", 'ㄓ'),
    ("ch", 'ㄔ'),
    ("sh", 'ㄕ'),
    ("b", 'ㄅ'),
    ("p", 'ㄆ'),
    ("m", 'ㄇ'),
    ("f", 'ㄈ'),
    ("d", 'ㄉ'),
    ("t", 'ㄊ'),
    ("n", 'ㄋ'),
    ("l", 'ㄌ'),
    ("g", 'ㄍ'),
    ("k", 'ㄎ'),
    ("h", 'ㄏ'),
    ("j", 'ㄐ'),
    ("q", 'ㄑ'),
    ("x", 'ㄒ'),
    ("r", 'ㄖ'),
    ("z", 'ㄗ'),
    ("c", 'ㄘ'),
    ("s", 'ㄙ'),
];

/// The final that follows a consonant initial: (pinyin spelling, Bopomofo). `v` is ü.
const FINALS: [(&str, &str); 34] = [
    ("iang", "ㄧㄤ"),
    ("iong", "ㄩㄥ"),
    ("uang", "ㄨㄤ"),
    ("ian", "ㄧㄢ"),
    ("iao", "ㄧㄠ"),
    ("uai", "ㄨㄞ"),
    ("uan", "ㄨㄢ"),
    ("van", "ㄩㄢ"),
    ("ang", "ㄤ"),
    ("eng", "ㄥ"),
    ("ing", "ㄧㄥ"),
    ("ong", "ㄨㄥ"),
    ("ai", "ㄞ"),
    ("ao", "ㄠ"),
    ("ei", "ㄟ"),
    ("ou", "ㄡ"),
    ("an", "ㄢ"),
    ("en", "ㄣ"),
    ("ia", "ㄧㄚ"),
    ("ie", "ㄧㄝ"),
    ("in", "ㄧㄣ"),
    ("iu", "ㄧㄡ"),
    ("ua", "ㄨㄚ"),
    ("ui", "ㄨㄟ"),
    ("uo", "ㄨㄛ"),
    ("un", "ㄨㄣ"),
    ("ve", "ㄩㄝ"),
    ("vn", "ㄩㄣ"),
    ("a", "ㄚ"),
    ("o", "ㄛ"),
    ("e", "ㄜ"),
    ("i", "ㄧ"),
    ("u", "ㄨ"),
    ("v", "ㄩ"),
];

/// The syllables spelled with `y` or `w`, and the bare finals.
const ZERO_INITIAL: [(&str, &str); 36] = [
    ("yi", "ㄧ"),
    ("ya", "ㄧㄚ"),
    ("ye", "ㄧㄝ"),
    ("yao", "ㄧㄠ"),
    ("you", "ㄧㄡ"),
    ("yan", "ㄧㄢ"),
    ("yin", "ㄧㄣ"),
    ("yang", "ㄧㄤ"),
    ("ying", "ㄧㄥ"),
    ("yo", "ㄧㄛ"),
    ("yu", "ㄩ"),
    ("yue", "ㄩㄝ"),
    ("yuan", "ㄩㄢ"),
    ("yun", "ㄩㄣ"),
    ("yong", "ㄩㄥ"),
    ("wu", "ㄨ"),
    ("wa", "ㄨㄚ"),
    ("wo", "ㄨㄛ"),
    ("wai", "ㄨㄞ"),
    ("wei", "ㄨㄟ"),
    ("wan", "ㄨㄢ"),
    ("wen", "ㄨㄣ"),
    ("wang", "ㄨㄤ"),
    ("weng", "ㄨㄥ"),
    ("a", "ㄚ"),
    ("o", "ㄛ"),
    ("e", "ㄜ"),
    ("ai", "ㄞ"),
    ("ei", "ㄟ"),
    ("ao", "ㄠ"),
    ("ou", "ㄡ"),
    ("an", "ㄢ"),
    ("en", "ㄣ"),
    ("ang", "ㄤ"),
    ("eng", "ㄥ"),
    ("er", "ㄦ"),
];

#[cfg(test)]
mod tests {
    use super::to_zhuyin;

    fn z(py: &str) -> Option<String> {
        to_zhuyin(py)
    }

    #[test]
    fn known_syllables() {
        let cases = [
            ("a", "ㄚ"),
            ("o", "ㄛ"),
            ("e", "ㄜ"),
            ("ai", "ㄞ"),
            ("ei", "ㄟ"),
            ("ao", "ㄠ"),
            ("ou", "ㄡ"),
            ("an", "ㄢ"),
            ("en", "ㄣ"),
            ("ang", "ㄤ"),
            ("eng", "ㄥ"),
            ("er", "ㄦ"),
            ("ba", "ㄅㄚ"),
            ("bo", "ㄅㄛ"),
            ("fo", "ㄈㄛ"),
            ("de", "ㄉㄜ"),
            ("le", "ㄌㄜ"),
            ("ge", "ㄍㄜ"),
            ("ni", "ㄋㄧ"),
            ("hao", "ㄏㄠ"),
            ("wo", "ㄨㄛ"),
            ("men", "ㄇㄣ"),
            ("zhi", "ㄓ"),
            ("chi", "ㄔ"),
            ("shi", "ㄕ"),
            ("ri", "ㄖ"),
            ("zi", "ㄗ"),
            ("ci", "ㄘ"),
            ("si", "ㄙ"),
            ("zhe", "ㄓㄜ"),
            ("zhuang", "ㄓㄨㄤ"),
            ("shuang", "ㄕㄨㄤ"),
            ("chuan", "ㄔㄨㄢ"),
            ("ren", "ㄖㄣ"),
            ("yi", "ㄧ"),
            ("ya", "ㄧㄚ"),
            ("ye", "ㄧㄝ"),
            ("yao", "ㄧㄠ"),
            ("you", "ㄧㄡ"),
            ("yan", "ㄧㄢ"),
            ("yin", "ㄧㄣ"),
            ("yang", "ㄧㄤ"),
            ("ying", "ㄧㄥ"),
            ("yu", "ㄩ"),
            ("yue", "ㄩㄝ"),
            ("yuan", "ㄩㄢ"),
            ("yun", "ㄩㄣ"),
            ("yong", "ㄩㄥ"),
            ("wu", "ㄨ"),
            ("wa", "ㄨㄚ"),
            ("wai", "ㄨㄞ"),
            ("wei", "ㄨㄟ"),
            ("wan", "ㄨㄢ"),
            ("wen", "ㄨㄣ"),
            ("wang", "ㄨㄤ"),
            ("weng", "ㄨㄥ"),
            ("ju", "ㄐㄩ"),
            ("qu", "ㄑㄩ"),
            ("xu", "ㄒㄩ"),
            ("jue", "ㄐㄩㄝ"),
            ("que", "ㄑㄩㄝ"),
            ("xuan", "ㄒㄩㄢ"),
            ("jun", "ㄐㄩㄣ"),
            ("jiong", "ㄐㄩㄥ"),
            ("xiong", "ㄒㄩㄥ"),
            ("jv", "ㄐㄩ"),
            ("nv", "ㄋㄩ"),
            ("lv", "ㄌㄩ"),
            ("nü", "ㄋㄩ"),
            ("lve", "ㄌㄩㄝ"),
            ("lue", "ㄌㄩㄝ"),
            ("nue", "ㄋㄩㄝ"),
            ("nu", "ㄋㄨ"),
            ("lu", "ㄌㄨ"),
            ("liu", "ㄌㄧㄡ"),
            ("jiu", "ㄐㄧㄡ"),
            ("gui", "ㄍㄨㄟ"),
            ("dui", "ㄉㄨㄟ"),
            ("lun", "ㄌㄨㄣ"),
            ("zhun", "ㄓㄨㄣ"),
            ("dong", "ㄉㄨㄥ"),
            ("zhong", "ㄓㄨㄥ"),
            ("long", "ㄌㄨㄥ"),
            ("xian", "ㄒㄧㄢ"),
            ("xiang", "ㄒㄧㄤ"),
            ("jia", "ㄐㄧㄚ"),
            ("xie", "ㄒㄧㄝ"),
            ("qiao", "ㄑㄧㄠ"),
            ("lin", "ㄌㄧㄣ"),
            ("ming", "ㄇㄧㄥ"),
            ("hua", "ㄏㄨㄚ"),
            ("guo", "ㄍㄨㄛ"),
            ("kuai", "ㄎㄨㄞ"),
            ("huan", "ㄏㄨㄢ"),
            ("guang", "ㄍㄨㄤ"),
            ("pei", "ㄆㄟ"),
            ("lou", "ㄌㄡ"),
            ("neng", "ㄋㄥ"),
            ("feng", "ㄈㄥ"),
        ];
        for (py, want) in cases {
            assert_eq!(z(py).as_deref(), Some(want), "{py}");
        }
    }

    #[test]
    fn syllable_inventory() {
        let all = super::syllables();
        for py in ["zhong", "zhi", "si", "yuan", "lve", "lue", "jue", "xiong", "er", "a", "zhuang", "nv"] {
            assert!(all.iter().any(|s| s == py), "{py} missing");
        }
        assert!(all.iter().all(|s| to_zhuyin(s).is_some()));
        assert!(!all.iter().any(|s| s == "zh" || s == "jv'"));
        assert!(all.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn initials_split() {
        assert_eq!(super::split_initial("zhong"), ("zh", "ong"));
        assert_eq!(super::split_initial("zong"), ("z", "ong"));
        assert_eq!(super::split_initial("ang"), ("", "ang"));
        assert_eq!(super::split_initial("yuan"), ("", "yuan"));
    }

    #[test]
    fn not_syllables() {
        for py in ["", "zh", "x", "b", "q", "abc", "Ni", "ni3", "xi'an", "zhix", "v", "ng1", "hhh"] {
            assert_eq!(z(py), None, "{py:?}");
        }
    }
}
