use super::digits::{DRun, Late};
use crate::engine::candidates::Cands;
use crate::engine::composition::Shadow;
use crate::engine::{
    Engine, EngineError, Key, KeyKind, Layout, MOD_CAPSLOCK, MOD_COMMAND, MOD_CONTROL, MOD_OPTION, MOD_SHIFT, Output,
};
use crate::learn::PUNCT_PREFIX;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Shift + key -> punctuation (docs/spec/keys-and-composition.md §8.1). The bracket row follows Apple's Zhuyin
/// (com.apple.inputmethod.TCIM.Zhuyin), measured 2026-10-05 with a key probe that typed each key into
/// its own window: ⇧[ 『, ⇧] 』, ⇧\ ｜, ⇧' “, ⇧= ＋, ⇧` ～.
pub(in crate::engine) const SHIFT_PUNCT: [(char, char); 13] = [
    (',', '，'),
    ('.', '。'),
    ('/', '？'),
    ('1', '！'),
    (';', '：'),
    ('[', '『'),
    (']', '』'),
    ('9', '（'),
    ('0', '）'),
    ('`', '～'),
    ('\\', '｜'),
    ('\'', '“'),
    ('=', '＋'),
];
/// Unshifted key -> punctuation, from the same probe: [ 「, ] 」, \ 、, ' ‘, = ＝, ` ·. Only when the key is
/// neither a Zhuyin nor a tone key in the current layout (Eten uses ' and = for Zhuyin).
pub(in crate::engine) const PLAIN_PUNCT: [(char, char); 6] =
    [('[', '「'), (']', '」'), ('\\', '、'), ('\'', '‘'), ('=', '＝'), ('`', '·')];
/// Punctuation layout 1 (`set_punct_layout`, docs/spec/keys-and-composition.md §8.1): the cells that differ from layout 0, from the McBopomofo lexicon
/// `data/lexicon/mcbpmf-data.txt` (`_punctuation_Standard_<c>`, else `_punctuation_<c>`, first row; `c` the character the US keyboard gives for the key).
/// A key not listed here is layout 0's. The test `punct_layout_1_cells_are_the_lexicon_rows` reads the file.
pub(in crate::engine) const SHIFT_PUNCT_1: [(char, char); 8] =
    [('\'', '；'), ('2', '＠'), ('3', '＃'), ('4', '＄'), ('5', '％'), ('6', '︿'), ('7', '＆'), ('8', '＊')];
pub(in crate::engine) const PLAIN_PUNCT_1: [(char, char); 2] = [('\'', '、'), ('\\', '＼')];
/// Punctuation layout 3 (`set_punct_layout`, docs/spec/keys-and-composition.md §8.1; `Layout::Flypy` and `Layout::Pinyin` under `key_scheme != 1`):
/// every Shift+<symbol> key (21 keys, including two-char `……` U+2026×2 and `——` U+2014×2) and the 5 plain non-comma/period/semicolon/slash marks.
pub(in crate::engine) const SHIFT_PUNCT_3: [(char, &str); 21] = [
    ('`', "～"),
    ('1', "！"),
    ('2', "＠"),
    ('3', "＃"),
    ('4', "＄"),
    ('5', "％"),
    ('6', "……"),
    ('7', "＆"),
    ('8', "＊"),
    ('9', "（"),
    ('0', "）"),
    ('-', "——"),
    ('=', "＋"),
    ('[', "『"),
    (']', "』"),
    ('\\', "｜"),
    (';', "："),
    ('\'', "＂"),
    (',', "《"),
    ('.', "》"),
    ('/', "？"),
];
pub(in crate::engine) const PLAIN_PUNCT_3: [(char, &str); 5] =
    [('`', "·"), ('[', "「"), (']', "」"), ('\\', "、"), ('\'', "、")];

/// Key scheme 1 rule 1m (docs/spec/keys-and-composition.md §4.1.1): the 6 empirically measured Win11 Microsoft Bopomofo
/// `Ctrl+<symbol>` full-width punctuation keys; all other `Ctrl+<key>` (including `Ctrl+\`) pass through.
pub(in crate::engine) const MS_CTRL_PUNCT: [(char, char); 6] =
    [(',', '，'), ('.', '。'), (';', '；'), ('\'', '、'), ('[', '【'), (']', '】')];

/// Key scheme 1 rule 1m (docs/spec/keys-and-composition.md §4.1.1, Win11 25H2 Microsoft Bopomofo empirical measurement 2026-12-07):
/// the 5 full-width `Ctrl+Shift+<symbol>` punctuation keys.
pub(in crate::engine) const MS_CTRL_SHIFT_PUNCT: [(char, char); 5] =
    [('1', '！'), ('/', '？'), (';', '：'), ('[', '｛'), (']', '｝')];

/// Resolves key scheme 1 rule 1m `Ctrl+<symbol>` / `Ctrl+Shift+<symbol>` punctuation (`docs/spec/keys-and-composition.md` §4.1.1).
pub(in crate::engine) fn ms_ctrl_punct_of(ch: char, m: u32) -> Option<char> {
    if m == MOD_CONTROL {
        MS_CTRL_PUNCT.iter().find(|&&(c, _)| c == ch).map(|&(_, p)| p)
    } else if m == (MOD_CONTROL | MOD_SHIFT) {
        MS_CTRL_SHIFT_PUNCT.iter().find(|&&(c, _)| c == ch).map(|&(_, p)| p)
    } else {
        None
    }
}

/// Key scheme 1 rule 2b (docs/spec/keys-and-composition.md §4.1.1, Win11 25H2 Microsoft Bopomofo empirical measurement 2026-12-08):
/// the 21 plain symbol/digit follow-up keys after the backtick (`` ` ``) leader key.
pub(in crate::engine) const MS_BACKTICK_PLAIN: [(char, char); 21] = [
    ('`', '‵'),
    ('1', '１'),
    ('2', '２'),
    ('3', '３'),
    ('4', '４'),
    ('5', '５'),
    ('6', '６'),
    ('7', '７'),
    ('8', '８'),
    ('9', '９'),
    ('0', '０'),
    ('-', '－'),
    ('=', '＝'),
    ('[', '［'),
    (']', '］'),
    ('\\', '＼'),
    (';', '；'),
    ('\'', '、'),
    (',', '，'),
    ('.', '。'),
    ('/', '／'),
];

/// Key scheme 1 rule 2b (docs/spec/keys-and-composition.md §4.1.1, Win11 25H2 Microsoft Bopomofo empirical measurement 2026-12-08):
/// the 21 `Shift+<symbol/digit>` follow-up keys after the backtick (`` ` ``) leader key.
pub(in crate::engine) const MS_BACKTICK_SHIFT: [(char, char); 21] = [
    ('`', '～'),
    ('1', '！'),
    ('2', '＠'),
    ('3', '＃'),
    ('4', '＄'),
    ('5', '％'),
    ('6', '︿'),
    ('7', '＆'),
    ('8', '＊'),
    ('9', '（'),
    ('0', '）'),
    ('-', '＿'),
    ('=', '＋'),
    ('[', '｛'),
    (']', '｝'),
    ('\\', '｜'),
    (';', '：'),
    ('\'', '＂'),
    (',', '＜'),
    ('.', '＞'),
    ('/', '？'),
];

pub(in crate::engine) fn ms_backtick_of(ch: char, m: u32) -> Option<char> {
    if m == 0 {
        MS_BACKTICK_PLAIN.iter().find(|&&(c, _)| c == ch).map(|&(_, p)| p)
    } else if m == MOD_SHIFT {
        MS_BACKTICK_SHIFT.iter().find(|&&(c, _)| c == ch).map(|&(_, p)| p)
    } else {
        None
    }
}

/// All 27 non-Zhuyin symbol keys controlled by `Engine::set_half_punct` (bits 0..=26).
pub const HALF_PUNCT_ALL_MASK: u32 = (1u32 << 27) - 1;
/// Default 14 half-width punctuation keys when partial half-width punctuation is enabled:
/// bits 0..=8 (`~ ! @ # $ % ^ & *`), 11 (`_`), 12 (`+`), 15 (`|`), 21 (`` ` ``), 22 (`=`).
pub const HALF_PUNCT_DEFAULT_MASK: u32 = 0x0060_99FF;

pub(in crate::engine) struct HalfPunctEntry {
    pub(in crate::engine) bit: u32,
    pub(in crate::engine) keycap: char,
    pub(in crate::engine) ascii: char,
    pub(in crate::engine) full0: &'static str,
    pub(in crate::engine) full1: &'static str,
    pub(in crate::engine) full3: &'static str,
    pub(in crate::engine) sec: Option<&'static str>,
    pub(in crate::engine) sec3: Option<&'static str>,
}

pub(in crate::engine) const HALF_PUNCT_SHIFT: [HalfPunctEntry; 21] = [
    HalfPunctEntry { bit: 0, keycap: '`', ascii: '~', full0: "～", full1: "～", full3: "～", sec: None, sec3: None },
    HalfPunctEntry { bit: 1, keycap: '1', ascii: '!', full0: "！", full1: "！", full3: "！", sec: None, sec3: None },
    HalfPunctEntry { bit: 2, keycap: '2', ascii: '@', full0: "＠", full1: "＠", full3: "＠", sec: None, sec3: None },
    HalfPunctEntry { bit: 3, keycap: '3', ascii: '#', full0: "＃", full1: "＃", full3: "＃", sec: None, sec3: None },
    HalfPunctEntry { bit: 4, keycap: '4', ascii: '$', full0: "＄", full1: "＄", full3: "＄", sec: None, sec3: None },
    HalfPunctEntry { bit: 5, keycap: '5', ascii: '%', full0: "％", full1: "％", full3: "％", sec: None, sec3: None },
    HalfPunctEntry {
        bit: 6,
        keycap: '6',
        ascii: '^',
        full0: "＾",
        full1: "︿",
        full3: "……",
        sec: None,
        sec3: Some("＾"),
    },
    HalfPunctEntry { bit: 7, keycap: '7', ascii: '&', full0: "＆", full1: "＆", full3: "＆", sec: None, sec3: None },
    HalfPunctEntry { bit: 8, keycap: '8', ascii: '*', full0: "＊", full1: "＊", full3: "＊", sec: None, sec3: None },
    HalfPunctEntry { bit: 9, keycap: '9', ascii: '(', full0: "（", full1: "（", full3: "（", sec: None, sec3: None },
    HalfPunctEntry {
        bit: 10, keycap: '0', ascii: ')', full0: "）", full1: "）", full3: "）", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 11,
        keycap: '-',
        ascii: '_',
        full0: "＿",
        full1: "＿",
        full3: "——",
        sec: None,
        sec3: Some("＿"),
    },
    HalfPunctEntry {
        bit: 12, keycap: '=', ascii: '+', full0: "＋", full1: "＋", full3: "＋", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 13,
        keycap: '[',
        ascii: '{',
        full0: "『",
        full1: "『",
        full3: "『",
        sec: Some("｛"),
        sec3: Some("｛"),
    },
    HalfPunctEntry {
        bit: 14,
        keycap: ']',
        ascii: '}',
        full0: "』",
        full1: "』",
        full3: "』",
        sec: Some("｝"),
        sec3: Some("｝"),
    },
    HalfPunctEntry {
        bit: 15, keycap: '\\', ascii: '|', full0: "｜", full1: "｜", full3: "｜", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 16, keycap: ';', ascii: ':', full0: "：", full1: "：", full3: "：", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 17, keycap: '\'', ascii: '"', full0: "“", full1: "；", full3: "＂", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 18,
        keycap: ',',
        ascii: '<',
        full0: "，",
        full1: "，",
        full3: "《",
        sec: Some("＜"),
        sec3: Some("＜"),
    },
    HalfPunctEntry {
        bit: 19,
        keycap: '.',
        ascii: '>',
        full0: "。",
        full1: "。",
        full3: "》",
        sec: Some("＞"),
        sec3: Some("＞"),
    },
    HalfPunctEntry {
        bit: 20, keycap: '/', ascii: '?', full0: "？", full1: "？", full3: "？", sec: None, sec3: None
    },
];

pub(in crate::engine) const HALF_PUNCT_PLAIN: [HalfPunctEntry; 6] = [
    HalfPunctEntry {
        bit: 21,
        keycap: '`',
        ascii: '`',
        full0: "·",
        full1: "·",
        full3: "·",
        sec: Some("｀"),
        sec3: Some("｀"),
    },
    HalfPunctEntry {
        bit: 22, keycap: '=', ascii: '=', full0: "＝", full1: "＝", full3: "＝", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 23,
        keycap: '[',
        ascii: '[',
        full0: "「",
        full1: "「",
        full3: "「",
        sec: Some("［"),
        sec3: Some("［"),
    },
    HalfPunctEntry {
        bit: 24,
        keycap: ']',
        ascii: ']',
        full0: "」",
        full1: "」",
        full3: "」",
        sec: Some("］"),
        sec3: Some("］"),
    },
    HalfPunctEntry {
        bit: 25, keycap: '\\', ascii: '\\', full0: "、", full1: "＼", full3: "、", sec: None, sec3: None
    },
    HalfPunctEntry {
        bit: 26, keycap: '\'', ascii: '\'', full0: "‘", full1: "、", full3: "、", sec: None, sec3: None
    },
];
/// Option + key and Option + Shift + key -> the character rule 1o puts into the composition (docs/spec/keys-and-composition.md §8.1), position by position
/// the keys of `OPTION_KEYS`. Apple's Zhuyin, measured 2026-11-20 in a VM (macOS 26.6.2) with HID-level key events, every cell.
pub(in crate::engine) const OPTION_KEYS: &str = "`1234567890-=[]\\;',./";
pub(in crate::engine) const OPTION_PLAIN: &str = "｀１２３４５６７８９０—＝「」、；‘，．／";
pub(in crate::engine) const OPTION_SHIFT: &str = "～！＠＃＄％＾＆＊（）＿＋『』｜：“《》？";

/// Rule 1o's character for the keycap `ch` (as the shell sends it: US, unshifted), or none for a key outside the rule. Letters give the full-width
/// lower-case letter, with Shift the upper-case one (measured for a and u; the other letters follow the same pattern, not measured).
pub(in crate::engine) fn option_char(ch: char, shift: bool) -> Option<char> {
    if ch.is_ascii_lowercase() {
        return char::from_u32(ch as u32 - 'a' as u32 + if shift { 0xFF21 } else { 0xFF41 });
    }
    let i = OPTION_KEYS.chars().position(|c| c == ch)?;
    (if shift { OPTION_SHIFT } else { OPTION_PLAIN }).chars().nth(i)
}

/// docs/spec/keys-and-composition.md §8.3: built-in punctuation alternatives, used until `set_punctuation` succeeds. From
/// data/lexicon/mcbpmf-data.txt (McBopomofo, MIT): ， `_punctuation_Standard_<` lines 1093-1097;
/// 。 `_punctuation_Standard_>` 1098-1103; ： `_punctuation_:` 1044-1045; 「 `_punctuation_{`
/// 2302-2308 and 」 `_punctuation_}` 2313-2319 (`_punctuation_[`/`]` hold only 「」); 、
/// `_punctuation_\\` 1105-1106. The other marks have no alternatives there. 『』 (now Shift+[ / Shift+])
/// and the quotes ‘“ (plain and Shift+') are ours, so a mark without Apple's table still reaches its
/// pair and the closing quotes ’”.
pub(in crate::engine) const DEFAULT_PUNCT: [(char, &[&str]); 10] = [
    ('，', &["〈", "《", "︿", "︽"]),
    ('。', &["．", "〉", "》", "﹀", "︾"]),
    ('：', &["；"]),
    ('「', &["『", "《", "〔", "｛", "〈", "【", "〖"]),
    ('」', &["』", "》", "〕", "｝", "〉", "】", "〗"]),
    ('、', &["＼", "／"]),
    ('『', &["「", "《", "〔", "｛", "〈", "【", "〖"]),
    ('』', &["」", "》", "〕", "｝", "〉", "】", "〗"]),
    ('‘', &["’"]),
    ('“', &["”"]),
];

/// Built-in punctuation alternatives for marks introduced by key scheme 1 (MS Bopomofo)
/// that are not keys of `DEFAULT_PUNCT`. Consulted ONLY when `key_scheme == 1` and
/// `set_punctuation` has not installed a custom table, keeping `key_scheme == 0` untouched.
pub(in crate::engine) const MS_DEFAULT_PUNCT: [(char, &[&str]); 7] = [
    ('【', &["「", "『", "（", "《", "〔", "｛", "〈", "〖"]),
    ('】', &["」", "』", "）", "》", "〕", "｝", "〉", "〗"]),
    ('；', &["："]),
    ('｛', &["（", "「", "『", "【", "《", "〔", "〈"]),
    ('｝', &["）", "」", "』", "】", "》", "〕", "〉"]),
    ('［', &["「", "『", "【", "（", "《", "〔", "｛", "〈"]),
    ('］', &["」", "』", "】", "）", "》", "〕", "｝", "〉"]),
];

pub(in crate::engine) fn ms_default_punct_for(c: char) -> Option<Vec<String>> {
    MS_DEFAULT_PUNCT.iter().find(|&&(k, _)| k == c).map(|&(_, alts)| alts.iter().map(|s| (*s).to_string()).collect())
}
/// docs/spec/keys-and-composition.md §8.3 limits on a table passed to `set_punctuation`.
pub(in crate::engine) const PUNCT_TABLE_MAX_BYTES: usize = 64 * 1024;
pub(in crate::engine) const PUNCT_TABLE_MAX_LINES: usize = 1000;

pub(in crate::engine) fn default_punct() -> HashMap<char, Vec<String>> {
    DEFAULT_PUNCT.iter().map(|(k, v)| (*k, v.iter().map(|s| s.to_string()).collect())).collect()
}

/// Punctuation leader / candidate popup for `Layout::Flypy` and `Layout::Pinyin` (issue #332).
/// Holds user-facing punctuation surfaces; intentionally does not derive `Debug` (R2).
#[allow(clippy::large_enum_variant)] // rarely active popup state stored inline on Engine
pub(in crate::engine) enum PunctPopup {
    /// Backtick leader active, awaiting a follow-up key, `Enter`, `Esc`, or `Backspace`.
    /// `ms` latches whether the leader opened under key scheme 1 (`ms_backtick_of`) or scheme 0/2 (`flypy_punct_with_origin`).
    Leader { ms: bool },
    /// Punctuation candidate window open for `mark` (appended to `preedit`).
    /// `cands.ms` latches the key scheme it opened under.
    Window { mark: String, cands: Cands },
}

impl PunctPopup {
    /// Returns the suffix appended to `preedit` while this popup is active (`docs/spec/keys-and-composition.md` §2.3).
    pub(in crate::engine) fn preedit_suffix(&self) -> &str {
        match self {
            PunctPopup::Leader { .. } => "`",
            PunctPopup::Window { mark, .. } => mark.as_str(),
        }
    }
}

pub(in crate::engine) struct PunctUndo {
    pub(in crate::engine) start: usize,
    pub(in crate::engine) end: usize,
    pend: [Option<char>; 3],
    shadow_key: [Option<Shadow>; 3],
    typed: String,
    pend_dup: u32,
    pend_rev: bool,
    pend_plain: bool,
    drun: Option<DRun>,
    late: Option<Late>,
}

impl Engine {
    /// Clears `self.punct_popup` and commits `[composition] + mark` atomically for Flypy/Pinyin, learning any active Chinese composition (`docs/spec/keys-and-composition.md` §2.3, `docs/spec/pinyin.md` §3.3).
    pub(in crate::engine) fn commit_punct_popup_choice(&mut self, mark: &str) -> Output {
        self.punct_popup = None;
        if self.layout == Layout::Pinyin {
            let mut st = std::mem::take(&mut self.pinyin);
            if st.is_empty() {
                self.clear_left();
                self.pinyin = st;
                return self.pinyin_view(true, mark.to_string());
            }
            let mut text = Self::pinyin_best_text(&st);
            text.push_str(mark);
            self.pinyin_learn_commit(&mut st);
            self.pinyin_done(&mut st);
            self.pinyin = st;
            return self.pinyin_view(true, text);
        }
        if self.flypy.is_empty() {
            self.clear_left();
            return self.view(true, mark.to_string());
        }
        let mut commit = self.shown().0;
        commit.push_str(mark);
        self.learn_flypy_commit();
        self.clear_all();
        self.view(true, commit)
    }

    /// Handles keys while `PunctPopup` (`Leader` or `Window`) is active for `Layout::Flypy` and `Layout::Pinyin` (`docs/spec/keys-and-composition.md` §2.3, `docs/spec/pinyin.md` §3.3).
    pub(in crate::engine) fn dispatch_punct_popup(&mut self, k: Key) -> Result<Output, EngineError> {
        let (is_window, ms, win_vertical) = match &self.punct_popup {
            Some(PunctPopup::Leader { ms }) => (false, *ms, false),
            Some(PunctPopup::Window { cands, .. }) => (true, cands.ms, cands.vertical),
            None => return self.handled(),
        };
        let m = k.modifiers;
        let is_char = k.kind == KeyKind::Char;
        let is_keypad = k.kind == KeyKind::Keypad;

        // PageUp / PageDown work only when a vertical punctuation candidate window is open without modifiers.
        if matches!(k.kind, KeyKind::PageUp | KeyKind::PageDown) {
            if is_window && m == 0 && win_vertical {
                let delta = if k.kind == KeyKind::PageUp { -1 } else { 1 };
                if let Some(PunctPopup::Window { cands, .. }) = &mut self.punct_popup {
                    Self::page_cands(cands, delta);
                }
                return self.handled();
            }
            return self.passthrough(String::new());
        }

        // Cmd+Backspace in an open punctuation window is an eaten no-op (do not touch underlying Chinese candidates).
        if k.kind == KeyKind::Backspace && m & MOD_COMMAND != 0 && is_window {
            return self.handled();
        }

        // Key scheme 1 rule 1m (`ctrl_punct_on`): drop popup and commit composition + mark.
        if self.ctrl_punct_on(ms)
            && is_char
            && !self.ascii
            && let Some(p) = ms_ctrl_punct_of(k.ch, m)
        {
            let mut buf = [0u8; 4];
            return Ok(self.commit_punct_popup_choice(p.encode_utf8(&mut buf)));
        }

        // Rule 1o: Option / Option+Shift full-width keys are eaten without altering popup state.
        if !self.ascii && is_char && m & !MOD_SHIFT == MOD_OPTION && option_char(k.ch, m & MOD_SHIFT != 0).is_some() {
            self.eaten = true;
            self.mark_noop();
            return self.handled();
        }

        // Rule 1w (key_scheme == 0): Option+Backspace cancels the popup while keeping the underlying composition.
        if self.key_scheme == 0 && !ms && k.kind == KeyKind::Backspace && m == MOD_OPTION {
            self.punct_popup = None;
            return self.handled();
        }

        let ctrl_bs = !ms && is_char && k.ch == '\\' && m == MOD_CONTROL;
        // Rule 1: pass through unsupported modifier combinations.
        if m & (MOD_OPTION | MOD_COMMAND | MOD_CAPSLOCK) != 0 || (m & MOD_CONTROL != 0 && !ctrl_bs) {
            return self.passthrough(String::new());
        }

        // Ctrl+\ under scheme 0/2 commits composition + 、 immediately from both Leader and Window.
        if ctrl_bs {
            return Ok(self.commit_punct_popup_choice("、"));
        }

        if !is_window {
            match k.kind {
                KeyKind::Esc | KeyKind::Backspace => {
                    self.punct_popup = None;
                    return self.handled();
                }
                KeyKind::Enter if m == 0 || m == MOD_SHIFT => {
                    return Ok(self.commit_punct_popup_choice("`"));
                }
                KeyKind::Char => {
                    let resolved = if ms {
                        ms_backtick_of(k.ch, m).map(|p| (Cow::Owned(p.to_string()), false))
                    } else {
                        self.flypy_punct_with_origin(k.ch, m, false, false)
                    };
                    if let Some((mark, from_half_punct)) = resolved {
                        let list = self.punct_candidates_for(&mark, from_half_punct, ms, true);
                        if list.len() > 1 {
                            let cands = Cands::new(
                                list.into_iter().map(|s| (s, 1)).collect(),
                                self.cand_vertical,
                                ms,
                                ms && self.vertical_expand,
                            );
                            self.punct_popup = Some(PunctPopup::Window { mark: mark.into_owned(), cands });
                            return self.handled();
                        }
                        return Ok(self.commit_punct_popup_choice(&mark));
                    }
                }
                _ => {}
            }
            return self.handled();
        }

        if (is_char || is_keypad) && m == 0 && ('1'..='9').contains(&k.ch) {
            let d = k.ch as usize - '1' as usize;
            let chosen = match &self.punct_popup {
                Some(PunctPopup::Window { cands, .. }) => cands.digit_index(d).map(|idx| cands.list[idx].0.clone()),
                _ => None,
            };
            if let Some(word) = chosen {
                return Ok(self.commit_punct_popup_choice(&word));
            }
            return self.handled();
        }
        if is_char && m == 0 && (k.ch == '-' || k.ch == '=') {
            let delta = if k.ch == '-' { -1 } else { 1 };
            if let Some(PunctPopup::Window { cands, .. }) = &mut self.punct_popup {
                Self::page_cands(cands, delta);
            }
            return self.handled();
        }
        match k.kind {
            KeyKind::Space if m == 0 => {
                if let Some(PunctPopup::Window { cands, .. }) = &self.punct_popup
                    && let Some((word, _)) = cands.list.get(cands.sel)
                {
                    let word = word.clone();
                    return Ok(self.commit_punct_popup_choice(&word));
                }
            }
            KeyKind::Enter => {
                if m == MOD_SHIFT && ms {
                    self.punct_popup = None;
                    return self.handled();
                }
                if let Some(PunctPopup::Window { cands, .. }) = &self.punct_popup
                    && let Some((word, _)) = cands.list.get(cands.sel)
                {
                    let word = word.clone();
                    return Ok(self.commit_punct_popup_choice(&word));
                }
            }
            KeyKind::Esc | KeyKind::Backspace => {
                self.punct_popup = None;
                return self.handled();
            }
            KeyKind::Up | KeyKind::Down | KeyKind::Left | KeyKind::Right | KeyKind::Tab | KeyKind::End => {
                if let Some(PunctPopup::Window { cands, .. }) = &mut self.punct_popup {
                    Self::nav_cands(cands, k);
                }
                return self.handled();
            }
            _ => {}
        }
        self.handled()
    }

    pub(in crate::engine) fn is_zhuyin_or_tone(&self, ch: char) -> bool {
        self.layout.symbol_of(ch).is_some() || self.layout.tone_of(ch).is_some()
    }

    /// Punctuation layout 3 (docs/spec/keys-and-composition.md §8.1): Pinyin / Shuangpin punctuation keys,
    /// active only under `Layout::Flypy` / `Layout::Pinyin` when `key_scheme != 1`.
    pub(in crate::engine) fn pinyin_punct_layout_with(&self, ms: bool) -> bool {
        self.punct_layout == 3 && !ms && matches!(self.layout, Layout::Flypy | Layout::Pinyin)
    }

    /// Key scheme 1 rule 2m: all 21 Shift+<symbol> keys and 5 plain non-Zhuyin/non-tone symbol keys (`[ ] \ ' =`) produce half-width ASCII.
    /// Plain backtick (`` ` ``) is handled by rule 2b (leader key) instead.
    pub(in crate::engine) fn ms_punct_of(&self, ch: char, m: u32, is_char: bool) -> Option<char> {
        if !is_char {
            return None;
        }
        if m == MOD_SHIFT {
            HALF_PUNCT_SHIFT.iter().find(|e| e.keycap == ch).map(|e| e.ascii)
        } else if m == 0 && ch != '`' && !self.is_zhuyin_or_tone(ch) {
            HALF_PUNCT_PLAIN.iter().find(|e| e.keycap == ch).map(|e| e.ascii)
        } else {
            None
        }
    }

    /// Partial half-width punctuation (`set_half_punct`): returns the half-width ASCII mark when the key's bit is set.
    /// Guarded against the ASCII state and against Zhuyin/tone keys (so ETen's `'` and `=` stay Zhuyin).
    pub(in crate::engine) fn half_punct_of(&self, ch: char, m: u32, is_char: bool) -> Option<char> {
        if self.half_punct_mask == 0 || self.ascii || !is_char {
            return None;
        }
        let table: &[HalfPunctEntry] = if m == MOD_SHIFT {
            &HALF_PUNCT_SHIFT
        } else if m == 0 && !self.is_zhuyin_or_tone(ch) {
            &HALF_PUNCT_PLAIN
        } else {
            return None;
        };
        let entry = table.iter().find(|e| e.keycap == ch)?;
        ((self.half_punct_mask & (1u32 << entry.bit)) != 0).then_some(entry.ascii)
    }

    /// Full-width base (and optional secondary mark) for an ASCII character inserted via `set_half_punct`.
    #[cfg(test)]
    pub(in crate::engine) fn half_punct_full(&self, ch: char) -> Option<(&'static str, Option<&'static str>)> {
        self.half_punct_full_with(ch, self.key_scheme == 1)
    }

    /// Like `half_punct_full`, using the latched `ms` scheme so an open `PunctPopup::Leader` stays consistent across `key_scheme` changes.
    pub(in crate::engine) fn half_punct_full_with(
        &self,
        ch: char,
        ms: bool,
    ) -> Option<(&'static str, Option<&'static str>)> {
        HALF_PUNCT_SHIFT.iter().chain(HALF_PUNCT_PLAIN.iter()).find(|e| e.ascii == ch).map(|e| {
            if self.pinyin_punct_layout_with(ms) {
                (e.full3, e.sec3)
            } else if self.punct_layout == 1 {
                (e.full1, e.sec)
            } else {
                (e.full0, e.sec)
            }
        })
    }

    /// Rule 2's table: the key's cell in punctuation layout 1 (`one`) when that layout is chosen and has the key, else layout 0's (`base`).
    pub(in crate::engine) fn punct_of(&self, one: &[(char, char)], base: &[(char, char)], ch: char) -> Option<char> {
        let find = |t: &[(char, char)]| t.iter().find(|(c, _)| *c == ch).map(|(_, p)| *p);
        (self.punct_layout == 1).then(|| find(one)).flatten().or_else(|| find(base))
    }

    pub(in crate::engine) fn should_preserve_pending(&self) -> bool {
        if !self.shadow_on() || !self.pend_prev.is_empty() || self.pend_tone.is_some() || self.typed.is_empty() {
            return false;
        }
        self.raw_preedit_shown() || self.typed.bytes().all(|b| !b.is_ascii_alphabetic())
    }

    pub(in crate::engine) fn preserve_pending(&mut self) -> Result<String, EngineError> {
        let text = self.typed.clone();
        self.clear_pend();
        if text.is_empty() {
            return Ok(String::new());
        }
        Ok(self.insert_token(format!("{PUNCT_PREFIX}{text}"), Some(text), None)?.commit)
    }

    pub(in crate::engine) fn begin_punct_undo(&mut self) {
        self.punct_insertion = Some(PunctUndo {
            start: self.cursor,
            end: self.cursor,
            pend: self.pend,
            shadow_key: self.shadow_key,
            typed: self.typed.clone(),
            pend_dup: self.pend_dup,
            pend_rev: self.pend_rev,
            pend_plain: self.pend_plain,
            drun: self.drun.clone(),
            late: self.late_in.take(),
        });
    }

    pub(in crate::engine) fn undo_punct_preserve(&mut self, u: PunctUndo) -> Result<(), EngineError> {
        self.cursor = u.start;
        self.remove_syllables(u.start, u.end)?;
        self.pend = u.pend;
        self.shadow_key = u.shadow_key;
        self.typed = u.typed;
        self.pend_dup = u.pend_dup;
        self.pend_rev = u.pend_rev;
        self.pend_plain = u.pend_plain;
        self.d_reuse.new_run();
        self.d_shown = u.drun.as_ref().map_or(0, |r| r.emitted.len() + r.m);
        self.drun = u.drun;
        self.late = u.late;
        self.pred_dirty = true;
        Ok(())
    }

    /// `c` as it is typed now: its full-width form in the full-width state.
    pub(in crate::engine) fn width_of(&self, c: char) -> char {
        match c {
            ' ' if self.fw() => '\u{3000}',
            '!'..='~' if self.fw() => char::from_u32(u32::from(c) + 0xFEE0).unwrap_or(c),
            _ => c,
        }
    }

    /// Key scheme 1's character keys: a unit in what is composed, else sent at once (an unfinished syllable goes).
    pub(in crate::engine) fn type_char(&mut self, c: char) -> Result<Output, EngineError> {
        if !self.syls.is_empty() || self.should_preserve_pending() {
            return self.insert_punct(c);
        }
        self.cands = None;
        self.clear_pend();
        self.clear_left(); // the app's text changes under the cursor, as at a rule 22 pass-through
        Ok(self.view(true, c.to_string()))
    }

    /// Settles the entered row, the English run and the digit run, which a mark ends. Returns what that sent.
    pub(in crate::engine) fn settle_for_mark(&mut self) -> Result<String, EngineError> {
        let mut sent = self.accept_pred_preview()?;
        if !self.run.is_empty() {
            sent.push_str(&self.end_run()?);
        }
        if self.drun.is_some() {
            self.begin_punct_undo();
            sent.push_str(&self.digit_end(false)?.0);
        }
        self.clear_pred();
        Ok(sent)
    }

    /// Puts in a symbol of the shell's keypad: as a mark in a Zhuyin composition, behind the sent text in Shuangpin and Pinyin.
    pub fn insert_symbol(&mut self, symbol: char, allow_learning: bool) -> Result<Output, EngineError> {
        self.set_learning(allow_learning);
        self.turn(|e| {
            let (sent, mut o) = if matches!(e.layout, Layout::Flypy | Layout::Pinyin) {
                let sent = e.accept_pred_preview()?;
                if !e.flypy.en_run.is_empty() {
                    e.flypy_end_run();
                }
                e.clear_pred();
                (sent, e.commit_punct_popup_choice(symbol.encode_utf8(&mut [0; 4])))
            } else {
                (e.settle_for_mark()?, e.type_char(symbol)?)
            };
            o.commit.insert_str(0, &sent);
            Ok(o)
        })
    }

    pub(in crate::engine) fn insert_punct(&mut self, p: char) -> Result<Output, EngineError> {
        self.insert_punct_inner(p, false)
    }

    pub(in crate::engine) fn insert_half_punct(&mut self, p: char) -> Result<Output, EngineError> {
        self.insert_punct_inner(p, true)
    }

    fn insert_punct_inner(&mut self, p: char, from_half_punct: bool) -> Result<Output, EngineError> {
        let sent = if self.should_preserve_pending() {
            self.begin_punct_undo();
            self.preserve_pending()?
        } else {
            self.clear_pend();
            String::new()
        };
        self.cands = None;
        let mut o =
            self.insert_token_inner(format!("{PUNCT_PREFIX}{p}"), Some(p.to_string()), None, from_half_punct)?;
        if let Some(mut u) = self.punct_insertion.take() {
            u.end = self.cursor;
            self.last_punct_undo = Some(u);
        }
        o.commit.insert_str(0, &sent);
        Ok(o)
    }

    /// Collects deduplicated punctuation candidates for `typed` across `half_punct_full`, `CHEWING_DOWN_ROWS`, custom/`DEFAULT_PUNCT`, and scheme-1 `MS_DEFAULT_PUNCT` (`docs/spec/keys-and-composition.md` §8.3).
    /// `strict_single_char` is `true` for the Flypy/Pinyin punctuation popup (so multi-char marks like `……` skip single-char table lookups)
    /// and `false` for existing Zhuyin Down-key lookup on multi-char units (preserving first-char lookup while still skipping multi-char `half_full` bases).
    pub(in crate::engine) fn punct_candidates_for(
        &self,
        typed: &str,
        from_half_punct: bool,
        ms: bool,
        strict_single_char: bool,
    ) -> Vec<String> {
        let single_char = |s: &str| -> Option<char> {
            let mut it = s.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            }
        };
        let half_full = if from_half_punct && !ms {
            single_char(typed).and_then(|c| self.half_punct_full_with(c, ms))
        } else {
            None
        };
        let alts_key = match half_full {
            Some((f, _)) => single_char(f),
            None if strict_single_char => single_char(typed),
            None => typed.chars().next(),
        };
        let alts = alts_key
            .and_then(|c| {
                if ms && c.is_ascii() {
                    return None;
                }
                self.punct
                    .get(&c)
                    .cloned()
                    .or_else(|| (ms && !self.punct_custom).then(|| ms_default_punct_for(c)).flatten())
            })
            .unwrap_or_default();
        let full_items: Vec<String> = half_full
            .into_iter()
            .flat_map(|(f, sec)| std::iter::once(f.to_string()).chain(sec.map(str::to_string)))
            .collect();
        let mut listed = HashSet::new();
        let mut out = Vec::new();
        for w in std::iter::once(typed.to_string()).chain(full_items).chain(alts) {
            if listed.insert(w.clone()) {
                out.push(w);
            }
        }
        out
    }
}
