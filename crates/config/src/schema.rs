use std::collections::BTreeMap;

pub type AppProfiles = BTreeMap<String, u8>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileMode {
    Chat = 0,
    Formal = 1,
}

impl ProfileMode {
    pub const fn to_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimplifiedContextMode {
    Off = 0,
    Unique = 1,
    Bidirectional = 2,
    Variants = 3,
}

pub use bopomola_protocol::{
    APP_PROFILE_NAME_MAX, CANDIDATE_SIZE_MAX, CTRL_PUNCT_MAX, HALF_PUNCT_ALL_MASK, HALF_PUNCT_DEFAULT_MASK, PACK_ACG,
    PACK_ACGMEME, PACK_ASTRO, PACK_BEAUTY, PACK_IT, PACK_LEGAL, PACK_MEDICAL, PACK_MEME, PACK_QUOTES,
    SPACE_BEHAVIOR_MAX, sanitize_app_profile_name,
};

pub const SUBKEY_APP_PROFILES: &str = "AppProfiles";
pub const VAL_SHUANGPIN_CUSTOM_NAME: &str = "ShuangpinCustomName";
pub const SHUANGPIN_SCHEME_MAX: u8 = 2;
pub const ASSET_MODE_MAX: u8 = 1;

pub const FUZZY_ALL_MASK: u32 = 0x3F;
pub const PACK_ALL_MASK: u32 = 0x1FF;

pub const APP_PROFILES_MAX: usize = 256;

pub const HALF_PUNCT_ITEMS: [(u8, &str); 27] = [
    (21, "`（·）"),
    (0, "~（Shift+` ～）"),
    (1, "!（Shift+1 ！）"),
    (2, "@（Shift+2）"),
    (3, "#（Shift+3）"),
    (4, "$（Shift+4）"),
    (5, "%（Shift+5）"),
    (6, "^（Shift+6）"),
    (7, "&（Shift+7）"),
    (8, "*（Shift+8）"),
    (11, "_（Shift+-）"),
    (12, "+（Shift+= ＋）"),
    (22, "=（＝）"),
    (15, "|（Shift+\\ ｜）"),
    (9, "(（Shift+9 （）"),
    (10, ")（Shift+0 ））"),
    (23, "[（「）"),
    (24, "]（」）"),
    (13, "{（Shift+[ 『）"),
    (14, "}（Shift+] 』）"),
    (26, "'（‘／、）"),
    (17, "\"（Shift+' “／；／＂）"),
    (25, "\\（、／＼）"),
    (18, "<（Shift+, ，／《）"),
    (19, ">（Shift+. 。／》）"),
    (20, "?（Shift+/ ？）"),
    (16, ":（Shift+; ：）"),
];

pub fn clamp_bool(v: Option<u32>, default: bool) -> bool {
    match v {
        Some(0) => false,
        Some(1) => true,
        _ => default,
    }
}

pub fn clamp_enum(v: Option<u32>, max: u8, default: u8) -> u8 {
    match v {
        Some(x) if x <= u32::from(max) => x as u8,
        _ => default,
    }
}

pub fn clamp_win_punct_layout(v: Option<u32>, default: u8) -> u8 {
    match v {
        Some(0) => 0,
        Some(1) => 1,
        Some(3) => 3,
        _ => default,
    }
}

pub fn clamp_half_punct_mask(v: Option<u32>) -> u32 {
    match v {
        Some(x) => x & HALF_PUNCT_ALL_MASK,
        None => HALF_PUNCT_DEFAULT_MASK,
    }
}

pub fn clamp_fuzzy_flags(v: Option<u32>) -> u32 {
    match v {
        Some(x) if x <= FUZZY_ALL_MASK => x,
        _ => 0,
    }
}

pub fn sanitize_app_profiles<I>(raw_profiles: I) -> AppProfiles
where
    I: IntoIterator<Item = (String, u32)>,
{
    let mut app_profiles = BTreeMap::new();
    for (name, val) in raw_profiles {
        if val > 1 {
            continue;
        }
        let Some(clean) = sanitize_app_profile_name(&name) else { continue };
        if !app_profiles.contains_key(&clean) && app_profiles.len() >= APP_PROFILES_MAX {
            continue;
        }
        app_profiles.insert(clean, val as u8);
    }
    app_profiles
}

pub const SHUANGPIN_NAME_MAX_CHARS: usize = 64;
pub const SHUANGPIN_NAME_MAX_BYTES: usize = 128;

fn is_hidden_name_char(c: char) -> bool {
    matches!(
        c as u32,
        0x00..=0x1F | 0x7F | 0x80..=0x9F
            | 0x061C | 0x200E..=0x200F | 0x202A..=0x202E | 0x2066..=0x2069
            | 0x2028..=0x2029
            | 0x200B..=0x200D | 0x2060..=0x2064 | 0xFEFF | 0xE0000..=0xE007F
    )
}

pub fn sanitize_shuangpin_custom_name(raw_basename: &str) -> Option<String> {
    if raw_basename.contains(['\\', '/', ':']) {
        return None;
    }
    let visible: String = raw_basename.chars().filter(|&c| !is_hidden_name_char(c)).collect();
    let trimmed = visible.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return None;
    }
    let mut out = String::new();
    for c in trimmed.chars().take(SHUANGPIN_NAME_MAX_CHARS) {
        if out.len() + c.len_utf8() > SHUANGPIN_NAME_MAX_BYTES {
            break;
        }
        out.push(c);
    }
    let out = out.trim_end();
    (!out.is_empty() && out != "." && out != "..").then(|| out.to_owned())
}

macro_rules! define_settings {
    (
        $(
            $variant:ident, $field:ident, $const_name:ident = $reg_name:literal : $kind:ident $(($arg:expr))? = $default:expr;
        )*
    ) => {
        $( pub const $const_name: &str = $reg_name; )*

        /// Every single-value `REG_DWORD` setting key.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum SettingKey {
            $( $variant, )*
        }

        const SETTING_KEY_COUNT: usize = [ $( define_settings!(@unit $variant) ),* ].len();

        impl SettingKey {
            pub const ALL: [SettingKey; SETTING_KEY_COUNT] = [
                $( Self::$variant, )*
            ];

            pub const fn reg_name(self) -> &'static str {
                match self {
                    $( Self::$variant => $const_name, )*
                }
            }
        }

        /// Sanitizes a raw `u32` value for `key` using the exact same clamping rules as `Settings::from_lookup`.
        pub fn sanitize_value(key: SettingKey, value: u32) -> u32 {
            match key {
                $(
                    SettingKey::$variant => define_settings!(
                        @to_u32 $kind,
                        define_settings!(@clamp $kind $(($arg))?, Some(value), $default)
                    ),
                )*
            }
        }

        /// Validated, clamped settings.
        #[derive(Clone, PartialEq, Eq)]
        pub struct Settings {
            $( pub $field: define_settings!(@ty $kind), )*
            pub app_profiles: AppProfiles,
        }

        impl Default for Settings {
            fn default() -> Self {
                Self {
                    $( $field: $default, )*
                    app_profiles: BTreeMap::new(),
                }
            }
        }

        impl Settings {
            pub fn get(&self, key: SettingKey) -> u32 {
                match key {
                    $( SettingKey::$variant => define_settings!(@to_u32 $kind, self.$field), )*
                }
            }

            pub fn from_lookup<I>(get: impl Fn(&str) -> Option<u32>, raw_profiles: I) -> Self
            where
                I: IntoIterator<Item = (String, u32)>,
            {
                Self {
                    $( $field: define_settings!(@clamp $kind $(($arg))?, get($const_name), $default), )*
                    app_profiles: sanitize_app_profiles(raw_profiles),
                }
            }
        }
    };
    (@unit $x:ident) => { () };
    (@ty bool) => { bool };
    (@ty enum_u8) => { u8 };
    (@ty simplified_context) => { SimplifiedContextMode };
    (@ty punct_layout) => { u8 };
    (@ty half_punct_mask) => { u32 };
    (@ty fuzzy_flags) => { u32 };
    (@ty raw_u32) => { u32 };

    (@to_u32 bool, $v:expr) => { u32::from($v) };
    (@to_u32 enum_u8, $v:expr) => { u32::from($v) };
    (@to_u32 simplified_context, $v:expr) => { $v as u32 };
    (@to_u32 punct_layout, $v:expr) => { u32::from($v) };
    (@to_u32 half_punct_mask, $v:expr) => { $v };
    (@to_u32 fuzzy_flags, $v:expr) => { $v };
    (@to_u32 raw_u32, $v:expr) => { $v };

    (@clamp bool, $opt:expr, $def:expr) => { clamp_bool($opt, $def) };
    (@clamp enum_u8($max:expr), $opt:expr, $def:expr) => { clamp_enum($opt, $max, $def) };
    (@clamp simplified_context, $opt:expr, $def:expr) => {
        match $opt {
            Some(1) => SimplifiedContextMode::Unique,
            Some(2) => SimplifiedContextMode::Bidirectional,
            Some(3) => SimplifiedContextMode::Variants,
            _ => $def,
        }
    };
    (@clamp punct_layout, $opt:expr, $def:expr) => { clamp_win_punct_layout($opt, $def) };
    (@clamp half_punct_mask, $opt:expr, $_def:expr) => { clamp_half_punct_mask($opt) };
    (@clamp fuzzy_flags, $opt:expr, $_def:expr) => { clamp_fuzzy_flags($opt) };
    (@clamp raw_u32, $opt:expr, $def:expr) => { $opt.unwrap_or($def) };
}

define_settings! {
    KeyScheme, key_scheme, VAL_KEY_SCHEME = "KeyScheme" : enum_u8(1) = 1;
    Layout, layout, VAL_LAYOUT = "Layout" : enum_u8(3) = 0;
    PunctLayout, punct_layout, VAL_PUNCT_LAYOUT = "PunctLayout" : punct_layout = 0;
    CtrlPunct, ctrl_punct, VAL_CTRL_PUNCT = "CtrlPunct" : enum_u8(CTRL_PUNCT_MAX) = 0;
    ShiftPunct, shift_punct, VAL_SHIFT_PUNCT = "ShiftPunct" : enum_u8(1) = 0;
    BacktickKey, backtick_key, VAL_BACKTICK_KEY = "BacktickKey" : enum_u8(3) = 0;
    ShiftLetter, shift_letter, VAL_SHIFT_LETTER = "ShiftLetter" : enum_u8(1) = 0;
    SpaceBehavior, space_behavior, VAL_SPACE_BEHAVIOR = "SpaceBehavior" : enum_u8(SPACE_BEHAVIOR_MAX) = 0;
    HalfPunct, half_punct, VAL_HALF_PUNCT = "HalfPunct" : bool = false;
    HalfPunctMask, half_punct_mask, VAL_HALF_PUNCT_MASK = "HalfPunctMask" : half_punct_mask = HALF_PUNCT_DEFAULT_MASK;
    ProfileMode, profile_mode, VAL_PROFILE_MODE = "ProfileMode" : enum_u8(2) = 0;
    ShuangpinScheme, shuangpin_scheme, VAL_SHUANGPIN_SCHEME = "ShuangpinScheme" : enum_u8(SHUANGPIN_SCHEME_MAX) = 0;
    ShuangpinCustomGen, shuangpin_custom_gen, VAL_SHUANGPIN_CUSTOM_GEN = "ShuangpinCustomGen" : raw_u32 = 0;
    UserWordsGen, user_words_gen, VAL_USER_WORDS_GEN = "UserWordsGen" : raw_u32 = 0;

    CandidateForward, candidate_forward, VAL_CANDIDATE_FORWARD = "CandidateForward" : bool = false;
    SelectionKeys, selection_keys, VAL_SELECTION_KEYS = "SelectionKeys" : enum_u8(1) = 0;
    Prediction, prediction, VAL_PREDICTION = "Prediction" : bool = true;
    BrowserFirstSyllable, browser_first_syllable, VAL_BROWSER_FIRST_SYLLABLE = "BrowserFirstSyllable" : bool = false;
    Abbreviation, abbreviation, VAL_ABBREVIATION = "Abbreviation" : bool = false;
    English, english, VAL_ENGLISH = "English" : bool = true;
    EnglishReversalGuard, english_reversal_guard, VAL_ENGLISH_REVERSAL_GUARD = "EnglishReversalGuard" : bool = true;
    EnglishKeyOrder, english_key_order, VAL_ENGLISH_KEY_ORDER = "EnglishKeyOrder" : bool = true;
    EnglishOverwrite, english_overwrite, VAL_ENGLISH_OVERWRITE = "EnglishOverwrite" : bool = false;
    EnglishRawPreedit, english_raw_preedit, VAL_ENGLISH_RAW_PREEDIT = "EnglishRawPreedit" : bool = false;
    EnglishLowerFirst, english_lower_first, VAL_ENGLISH_LOWER_FIRST = "EnglishLowerFirst" : bool = false;
    ShiftToggle, shift_toggle, VAL_SHIFT_TOGGLE = "ShiftToggle" : bool = true;
    ShiftSide, shift_side, VAL_SHIFT_SIDE = "ShiftSide" : enum_u8(2) = 0;
    CjkSpacing, cjk_spacing, VAL_CJK_SPACING = "CjkSpacing" : bool = false;
    SimplifiedOutput, simplified_output, VAL_SIMPLIFIED_OUTPUT = "SimplifiedOutput" : bool = false;
    SimplifiedPhrases, simplified_phrases, VAL_SIMPLIFIED_PHRASES = "SimplifiedPhrases" : bool = false;
    SimplifiedContextMode, simplified_context_mode, VAL_SIMPLIFIED_CONTEXT_MODE = "SimplifiedContextMode" : simplified_context = SimplifiedContextMode::Off;
    DemoteSensitive, demote_sensitive, VAL_DEMOTE_SENSITIVE = "DemoteSensitive" : bool = true;
    Rerank, rerank, VAL_RERANK = "Rerank" : bool = true;
    RerankLevel, rerank_level, VAL_RERANK_LEVEL = "RerankLevel" : enum_u8(2) = 1;

    PackAcg, pack_acg, VAL_PACK_ACG = "PackAcg" : bool = true;
    PackQuotes, pack_quotes, VAL_PACK_QUOTES = "PackQuotes" : bool = false;
    PackIt, pack_it, VAL_PACK_IT = "PackIt" : bool = true;
    PackMeme, pack_meme, VAL_PACK_MEME = "PackMeme" : bool = true;
    PackBeauty, pack_beauty, VAL_PACK_BEAUTY = "PackBeauty" : bool = true;
    PackMedical, pack_medical, VAL_PACK_MEDICAL = "PackMedical" : bool = false;
    PackLegal, pack_legal, VAL_PACK_LEGAL = "PackLegal" : bool = false;
    PackAstro, pack_astro, VAL_PACK_ASTRO = "PackAstro" : bool = false;
    PackAcgmeme, pack_acgmeme, VAL_PACK_ACGMEME = "PackAcgmeme" : bool = false;

    FuzzyFlags, fuzzy_flags, VAL_FUZZY_FLAGS = "FuzzyFlags" : fuzzy_flags = 0;
    Tone3Sandhi, tone3_sandhi, VAL_TONE3_SANDHI = "Tone3Sandhi" : bool = true;

    CandidateVertical, candidate_vertical, VAL_CANDIDATE_VERTICAL = "CandidateVertical" : bool = true;
    CandidateSize, candidate_size, VAL_CANDIDATE_SIZE = "CandidateSize" : enum_u8(CANDIDATE_SIZE_MAX) = 0;
    ModeHint, mode_hint, VAL_MODE_HINT = "ModeHint" : bool = true;

    InferenceBackend, inference_backend, VAL_INFERENCE_BACKEND = "InferenceBackend" : enum_u8(2) = 0;
    RerankThreadMode, rerank_thread_mode, VAL_RERANK_THREAD_MODE = "RerankThreadMode" : enum_u8(1) = 0;
    AssetMode, asset_mode, VAL_ASSET_MODE = "AssetMode" : enum_u8(ASSET_MODE_MAX) = 1;
    DebugTrace, debug_trace, VAL_DEBUG_TRACE = "DebugTrace" : bool = false;
}

impl Settings {
    /// Under the Microsoft key scheme on the Zhuyin layouts, only the Ctrl marks, the full-width Shift marks and the backtick leader type `，`
    /// and `。` by a key of their own.
    pub fn full_marks_unreachable(&self) -> bool {
        const HALF_COMMA_OR_PERIOD: u32 = 1 << 18 | 1 << 19;
        self.key_scheme == 1
            && self.layout <= 1
            && self.ctrl_punct == 2
            && matches!(self.backtick_key, 1 | 3)
            && (self.shift_punct == 0 || self.effective_half_punct_mask() & HALF_COMMA_OR_PERIOD != 0)
    }

    /// A key scheme or layout chosen elsewhere can leave `full_marks_unreachable`: the backtick then follows the key scheme.
    pub fn backtick_in_force(&self) -> u8 {
        if self.full_marks_unreachable() { 0 } else { self.backtick_key }
    }

    pub fn shuangpin_builtin(&self) -> u32 {
        u32::from(self.shuangpin_scheme == 1)
    }

    pub fn affects_shuangpin(&self, other: &Self) -> bool {
        self.shuangpin_scheme != other.shuangpin_scheme
            || (self.shuangpin_scheme == 2
                && other.shuangpin_scheme == 2
                && self.shuangpin_custom_gen != other.shuangpin_custom_gen)
    }

    pub fn packs_mask(&self) -> u32 {
        (u32::from(self.pack_acg) * PACK_ACG)
            | (u32::from(self.pack_quotes) * PACK_QUOTES)
            | (u32::from(self.pack_it) * PACK_IT)
            | (u32::from(self.pack_meme) * PACK_MEME)
            | (u32::from(self.pack_beauty) * PACK_BEAUTY)
            | (u32::from(self.pack_medical) * PACK_MEDICAL)
            | (u32::from(self.pack_legal) * PACK_LEGAL)
            | (u32::from(self.pack_astro) * PACK_ASTRO)
            | (u32::from(self.pack_acgmeme) * PACK_ACGMEME)
    }

    pub fn copy_pack_flags_from(&mut self, other: &Self) {
        self.pack_acg = other.pack_acg;
        self.pack_quotes = other.pack_quotes;
        self.pack_it = other.pack_it;
        self.pack_meme = other.pack_meme;
        self.pack_beauty = other.pack_beauty;
        self.pack_medical = other.pack_medical;
        self.pack_legal = other.pack_legal;
        self.pack_astro = other.pack_astro;
        self.pack_acgmeme = other.pack_acgmeme;
    }

    pub fn effective_half_punct_mask(&self) -> u32 {
        if self.half_punct { self.half_punct_mask & HALF_PUNCT_ALL_MASK } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_setting_key_round_trip() {
        let s = Settings::default();
        assert!(s.prediction);
        assert!(s.mode_hint);
        assert_eq!(s.asset_mode, 1);
        for v in 0..=1 {
            assert_eq!(sanitize_value(SettingKey::AssetMode, v), v);
        }
        assert_eq!(sanitize_value(SettingKey::AssetMode, 2), 1);
        assert_eq!(s.inference_backend, 0);
        assert_eq!(s.rerank_thread_mode, 0);
        assert_eq!(s.simplified_context_mode, SimplifiedContextMode::Off);
        for v in 0..=3 {
            assert_eq!(sanitize_value(SettingKey::SimplifiedContextMode, v), v);
        }
        assert_eq!(sanitize_value(SettingKey::SimplifiedContextMode, 4), 0);
        assert_eq!(sanitize_value(SettingKey::RerankThreadMode, 1), 1);
        assert_eq!(sanitize_value(SettingKey::RerankThreadMode, 2), 0);
        for v in 0..=2 {
            assert_eq!(sanitize_value(SettingKey::InferenceBackend, v), v);
        }
        assert_eq!(sanitize_value(SettingKey::InferenceBackend, 3), 0);
        assert_eq!(s.packs_mask(), 29);
        for k in SettingKey::ALL {
            assert_eq!(sanitize_value(k, s.get(k)), s.get(k), "key {k:?}");
        }
    }
}
