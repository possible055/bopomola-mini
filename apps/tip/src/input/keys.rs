pub const KIND_CHAR: u32 = 1;
pub const KIND_KEYPAD: u32 = 16;

pub const MOD_SHIFT: u32 = 1;
pub const MOD_CONTROL: u32 = 2;
pub const MOD_CAPS: u32 = 16;

use bopomola_protocol::ClientConfig;
use bopomola_protocol::HALF_PUNCT_ALL_MASK;
/// The `ShanjieKey` the host gets (docs/spec/windows-tip.md §5.3).
pub use bopomola_protocol::Key;

/// Modifier state read by the sink with `GetKeyState`.
#[derive(Clone, Copy, Default)]
pub struct Mods {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub win: bool,
    pub caps: bool,
}

/// `VK_PRIOR` and `VK_NEXT` are absent on purpose: `map_key` adds them only while the candidate window is open (docs/spec/windows-tip.md §3.6).
const SPECIAL: [(u32, u32); 12] = [
    (0x20, 2),  // VK_SPACE
    (0x0D, 3),  // VK_RETURN
    (0x08, 4),  // VK_BACK
    (0x2E, 5),  // VK_DELETE
    (0x1B, 6),  // VK_ESCAPE
    (0x25, 7),  // VK_LEFT
    (0x27, 8),  // VK_RIGHT
    (0x26, 9),  // VK_UP
    (0x28, 10), // VK_DOWN
    (0x24, 11), // VK_HOME
    (0x23, 12), // VK_END
    (0x09, 13), // VK_TAB
];

/// The keycap on a US keyboard without Shift: the standard zhuyin layout is physical, so a fixed table, never `ToUnicode`.
const OEM: [(u32, char); 11] = [
    (0xBA, ';'),  // VK_OEM_1
    (0xBF, '/'),  // VK_OEM_2
    (0xC0, '`'),  // VK_OEM_3
    (0xDB, '['),  // VK_OEM_4
    (0xDC, '\\'), // VK_OEM_5
    (0xDD, ']'),  // VK_OEM_6
    (0xDE, '\''), // VK_OEM_7
    (0xBB, '='),  // VK_OEM_PLUS
    (0xBD, '-'),  // VK_OEM_MINUS
    (0xBC, ','),  // VK_OEM_COMMA
    (0xBE, '.'),  // VK_OEM_PERIOD
];

/// Right-hand numeric keypad character keys (`VK_NUMPAD0..9`, `*`, `+`, `-`, `.`, `/`; `NUMPAD-1`).
pub(super) const KEYPAD: [(u32, char); 15] = [
    (0x60, '0'), // VK_NUMPAD0
    (0x61, '1'), // VK_NUMPAD1
    (0x62, '2'), // VK_NUMPAD2
    (0x63, '3'), // VK_NUMPAD3
    (0x64, '4'), // VK_NUMPAD4
    (0x65, '5'), // VK_NUMPAD5
    (0x66, '6'), // VK_NUMPAD6
    (0x67, '7'), // VK_NUMPAD7
    (0x68, '8'), // VK_NUMPAD8
    (0x69, '9'), // VK_NUMPAD9
    (0x6A, '*'), // VK_MULTIPLY
    (0x6B, '+'), // VK_ADD
    (0x6D, '-'), // VK_SUBTRACT
    (0x6E, '.'), // VK_DECIMAL
    (0x6F, '/'), // VK_DIVIDE
];

const VK_PRIOR: u32 = 0x21;
const VK_NEXT: u32 = 0x22;
/// `VK_G` (`0x47`), used by the unified `Ctrl+Alt+G` Simplified Chinese output toggle hotkey.
pub const VK_G: u32 = 0x47;
/// `PAGE_UP` and `PAGE_DOWN` of shanjie.h.
const KIND_PAGE_UP: u32 = 14;
const KIND_PAGE_DOWN: u32 = 15;

/// True iff `(vk, mods)` is the unified Windows/Linux `Ctrl+Alt+G` shortcut for toggling
/// Simplified Chinese output (`Shift` and `Win` must be clear; `Caps Lock` is ignored).
pub const fn is_simplified_hotkey(vk: u32, mods: Mods) -> bool {
    vk == VK_G && mods.ctrl && mods.alt && !mods.shift && !mods.win
}

/// True iff `(vk, mods)` is `Ctrl+A` (`Shift`, `Alt`, and `Win` must be clear; `Caps Lock` is ignored).
pub const fn is_ctrl_a(vk: u32, mods: Mods) -> bool {
    vk == 0x41 && mods.ctrl && !mods.shift && !mods.alt && !mods.win
}

/// True iff `vk` is a bare `Ctrl` or `Alt` virtual key (`VK_CONTROL`, `VK_LCONTROL`, `VK_RCONTROL`,
/// `VK_MENU`, `VK_LMENU`, `VK_RMENU`).
pub const fn is_ctrl_or_alt_vk(vk: u32) -> bool {
    matches!(vk, 0x11 | 0xA2 | 0xA3 | 0x12 | 0xA4 | 0xA5)
}

/// `None` for a key the core never sees (Alt or Win held, or a key outside the table): the key goes to the app.
/// `page_keys_open`: `out.candidate_vertical == 1 && out.candidate_selected >= 0` (vertical candidate window open).
/// Page Up and Page Down map ONLY then and only with no modifier held: on an entered vertical prediction row
/// (`candidate_vertical == 2`) or a passive prediction row (`candidate_selected == -1`), `page_keys_open` is false so
/// `OnTestKeyDown` returns FALSE and never swallows `VK_PRIOR`/`VK_NEXT` into `VK_PROCESSKEY` (WIN-W2 §1.3).
pub fn map_key(vk: u32, m: Mods, page_keys_open: bool) -> Option<Key> {
    if m.alt || m.win {
        return None;
    }
    let modifiers = (m.shift as u32 * MOD_SHIFT) | (m.ctrl as u32 * MOD_CONTROL) | (m.caps as u32 * MOD_CAPS);
    let (kind, ch) = if let Some(&(_, kind)) = SPECIAL.iter().find(|(v, _)| *v == vk) {
        (kind, 0)
    } else if (vk == VK_PRIOR || vk == VK_NEXT) && page_keys_open && modifiers == 0 {
        (if vk == VK_PRIOR { KIND_PAGE_UP } else { KIND_PAGE_DOWN }, 0)
    } else if let Some(&(_, c)) = KEYPAD.iter().find(|(v, _)| *v == vk) {
        (KIND_KEYPAD, c as u32)
    } else if let Some(&(_, c)) = OEM.iter().find(|(v, _)| *v == vk) {
        (KIND_CHAR, c as u32)
    } else if (0x30..=0x39).contains(&vk) {
        (KIND_CHAR, vk) // '0'..'9' have the VK of their character
    } else if (0x41..=0x5A).contains(&vk) {
        (KIND_CHAR, vk + 0x20) // 'A'..'Z' to 'a'..'z'
    } else {
        return None;
    };
    Some(Key { kind, ch, modifiers })
}

/// True iff Page Up / Page Down should be claimed (`candidate_vertical == 1 && candidate_selected >= 0`).
pub fn page_keys_open(out: &bopomola_protocol::Out) -> bool {
    out.candidate_vertical == 1 && out.candidate_selected >= 0
}

/// The keycaps whose Shift form is a punctuation key of docs/spec/keys-and-composition.md §8.1 (Shift+, gives ，, Shift+1 gives ！, …).
const SHIFT_PUNCT: [char; 13] = [',', '.', '/', '1', ';', '\\', '=', '[', ']', '9', '0', '`', '\''];

/// Key scheme 1 (Win11 Microsoft Bopomofo): the 6 active `Ctrl+<symbol>` keys, 5 active `Ctrl+Shift+<symbol>` keys,
/// and 5 plain symbol keys (`'`, `=` are Zhuyin on ETen; plain `` ` `` enters rule 2b backtick leader so it is eaten).
const MS_CTRL_PUNCT: [char; 6] = [',', '.', ';', '\'', '[', ']'];
const MS_CTRL_SHIFT_PUNCT: [char; 5] = ['1', '/', ';', '[', ']'];
const MS_PLAIN_PUNCT: [char; 5] = ['[', ']', '\\', '\'', '='];

/// Bit positions in `ClientConfig.half_punct_mask` for `MOD_SHIFT` character keys (bits 0..=20 in `shanjie.h` / `core/src/engine.rs`).
const HALF_PUNCT_SHIFT: [(char, u8); 21] = [
    ('`', 0),
    ('1', 1),
    ('2', 2),
    ('3', 3),
    ('4', 4),
    ('5', 5),
    ('6', 6),
    ('7', 7),
    ('8', 8),
    ('9', 9),
    ('0', 10),
    ('-', 11),
    ('=', 12),
    ('[', 13),
    (']', 14),
    ('\\', 15),
    (';', 16),
    ('\'', 17),
    (',', 18),
    ('.', 19),
    ('/', 20),
];

/// `OnTestKeyDown` does not advance the engine, so it can only say "may eat". Any key with `MOD_CAPS`, and any `KIND_KEYPAD` key with `MOD_CONTROL`, is
/// ALWAYS refused here (even with a composition or candidate window open), because `core/src/engine.rs` Rule 1 never handles `MOD_CAPSLOCK` or Ctrl+keypad in
/// any state and leaves the composition untouched; refusing them in `OnTestKeyDown` keeps IMM32/CUAS hosts from swallowing `CapsLock+...` or `Ctrl+Numpad...`
/// (such as browser zoom `Ctrl+` / `Ctrl-` / `Ctrl+0`) as `VK_PROCESSKEY`. Otherwise, with a composition or a candidate window open every mapped key may be
/// eaten. The host tests the idle predicate against the engine in idle_keys_match_the_core.
/// Without one, exactly the keys the core handles with an empty composition under `cfg` (`key_scheme`, `layout`, `punct_layout`,
/// `half_punct_mask`, `english`, `abbreviation`, from this connection's `Welcome` / `T_CONFIG`; this module never reads the registry):
/// - plain (`modifiers == 0`) character keys:
///   - `layout ∈ {2, 3}` (Flypy / Pinyin): `'a'..='z'`, `, . ; /`, and `` ` `` (backtick punctuation leader in both `key_scheme == 0` and `1`),
///     plus (`key_scheme == 0` only) `[` `]` `\` `'`, are eaten while `'0'..='9'`, `'-'`, `'='`, and (in scheme 1) `MS_PLAIN_PUNCT` pass through;
///   - `key_scheme == 0` (Mac, Zhuyin): every mapped key on Standard (`layout == 0`), and every mapped key EXCEPT `'5'` and `'6'` on ETen (`layout == 1`, where
///     `5` and `6` are neither Zhuyin, tone, nor `PLAIN_PUNCT`, so the core passes them through);
///   - `key_scheme == 1` (MS, Zhuyin): passes through `MS_PLAIN_PUNCT` (`[ ] \ ' =`) when not Zhuyin/tone on the layout (ETen keeps `'` `=` as Zhuyin; ETen `5` `6` still pass through); plain `` ` `` enters the rule 2b backtick leader and is eaten on both Zhuyin layouts;
/// - `MOD_SHIFT`:
///   - `Shift+A..Z` when `shift_en_run_on` (`cfg.english && cfg.ascii_on()`) is true (both schemes);
///   - `key_scheme == 1`: all shifted symbols pass through to the app as half-width ASCII (regardless of `half_punct_mask` / `punct_layout`), except
///     on the Zhuyin layouts with `cfg.shift_punct_full` those that have a full-width mark (`SHIFT_PUNCT`, and `'2'..='8'` when `cfg.punct_layout == 1`);
///   - `key_scheme == 0`: any keycap whose bit is set in `cfg.half_punct_mask`, else `SHIFT_PUNCT`, plus `'2'..='8'` when `cfg.punct_layout == 1` (McBopomofo),
///     or all 21 `HALF_PUNCT_SHIFT` keys when `cfg.punct_layout == 3` and `cfg.layout ∈ {2, 3}` (on Zhuyin layouts `0`/`1`, `punct_layout == 3` falls back to `SHIFT_PUNCT`);
/// - `MOD_CONTROL`: `,` `.` `;` `'` `[` `]` where `ctrl_punct_on`, and `\` in scheme 0.
/// - `MOD_CONTROL | MOD_SHIFT`: `1` `/` `;` `[` `]` where `ctrl_punct_on`.
///
/// Everything else the core passes through (rules 1 and 22): Space, Shift+letter when `!shift_en_run_on`, Caps Lock on, other modifiers. Those must be
/// refused here: in an IMM32 host a key `OnTestKeyDown` claims is lost when `OnKeyDown` then lets it go (docs/spec/windows-tip.md §5.4).
pub fn may_eat(cfg: &ClientConfig, composing: bool, window: bool, k: Key) -> bool {
    if k.modifiers & MOD_CAPS != 0 {
        return false;
    }
    if k.kind == KIND_KEYPAD && k.modifiers & MOD_CONTROL != 0 {
        return false;
    }
    if composing || window {
        return true;
    }
    if k.kind != KIND_CHAR {
        return false;
    }
    let Some(ch) = char::from_u32(k.ch) else {
        return false;
    };
    let ms = cfg.key_scheme == 1;
    let eten = cfg.layout == 1;
    let flypy_or_pinyin = matches!(cfg.layout, 2 | 3);
    let shift_en_run_on = cfg.english && cfg.ascii_on();
    let ctrl_punct_on = cfg.ctrl_punct == 1 || (ms && cfg.ctrl_punct == 0);
    match k.modifiers {
        0 => {
            if flypy_or_pinyin {
                return ch.is_ascii_lowercase()
                    || matches!(ch, ',' | '.' | ';' | '/' | '`')
                    || (!ms && matches!(ch, '[' | ']' | '\\' | '\''));
            }
            if eten && (ch == '5' || ch == '6') {
                return false;
            }
            if ms && MS_PLAIN_PUNCT.contains(&ch) {
                return eten && (ch == '\'' || ch == '=');
            }
            true
        }
        MOD_SHIFT => {
            if shift_en_run_on && ch.is_ascii_lowercase() {
                return true;
            }
            let has_mark = SHIFT_PUNCT.contains(&ch) || (cfg.punct_layout == 1 && ('2'..='8').contains(&ch));
            if ms {
                return cfg.shift_punct_full && !flypy_or_pinyin && has_mark;
            }
            if let Some(&(_, bit)) = HALF_PUNCT_SHIFT.iter().find(|(c, _)| *c == ch)
                && ((cfg.half_punct_mask >> u32::from(bit)) & 1 == 1 || (flypy_or_pinyin && cfg.punct_layout == 3))
            {
                return true;
            }
            has_mark
        }
        MOD_CONTROL => (!ms && ch == '\\') || (ctrl_punct_on && MS_CTRL_PUNCT.contains(&ch)),
        m if m == (MOD_CONTROL | MOD_SHIFT) => ctrl_punct_on && MS_CTRL_SHIFT_PUNCT.contains(&ch),
        _ => false,
    }
}

const fn max_eat_cfg(key_scheme: u8) -> ClientConfig {
    ClientConfig {
        config_gen: 0,
        key_scheme,
        layout: 0,
        punct_layout: 1,
        half_punct_mask: HALF_PUNCT_ALL_MASK,
        english: true,
        shift_toggle: false,
        shift_side: 0,
        cjk_spacing: false,
        prediction: false,
        browser_first_syllable: false,
        abbreviation: false,
        candidate_vertical: true,
        profile_mode: 0,
        rerank_levels_mask: 0,
        learning_status_flags: 0,
        demote_sensitive: true,
        rerank: true,
        loaded_packs_mask: 0,
        app_chat_state: 0,
        candidate_size: 0,
        ctrl_punct: 1,
        shift_punct_full: true,
        space_behavior: 0,
        simplified_output: false,
        mode_hint: true,
    }
}

/// `may_eat` with an empty composition for a thread that has no connection yet, so no `Welcome` and no config: only a key that NO valid
/// `(key_scheme, layout, punct_layout, half_punct_mask, english, abbreviation, ctrl_punct, shift_punct_full)` eats is refused without connecting (the caller then connects
/// for any other key, including `Shift+A..Z`, and decides again with the live `ClientConfig` it learns).
pub fn may_eat_either(k: Key) -> bool {
    const MAX_0: ClientConfig = max_eat_cfg(0);
    const MAX_1: ClientConfig = max_eat_cfg(1);
    may_eat(&MAX_0, false, false, k) || may_eat(&MAX_1, false, false, k)
}

/// Maps an unshifted US keycap character to its Shift character (`0x21..=0x7E`).
fn shift_ascii_char(c: char) -> Option<char> {
    Some(match c {
        'a'..='z' => c.to_ascii_uppercase(),
        '1' => '!',
        '2' => '@',
        '3' => '#',
        '4' => '$',
        '5' => '%',
        '6' => '^',
        '7' => '&',
        '8' => '*',
        '9' => '(',
        '0' => ')',
        ';' => ':',
        '/' => '?',
        '`' => '~',
        '[' => '{',
        '\\' => '|',
        ']' => '}',
        '\'' => '"',
        '=' => '+',
        '-' => '_',
        ',' => '<',
        '.' => '>',
        _ => return None,
    })
}

/// Translates a printable ASCII key (without Ctrl/Alt/Win/Caps) when `ascii_mode && composing && ((layout == 0 && !abbreviation) || layout == 2)`
/// into `Key { kind: KIND_CHAR, ch: shifted_ascii, modifiers: 0 }` (matching `core/src/engine.rs:4989` and `shanjie.h:411`).
/// Non-char keys and keys with Ctrl or Caps Lock pass through untouched.
pub fn translate_ascii_composing(k: Key) -> Key {
    if k.kind != KIND_CHAR {
        return k;
    }
    if k.modifiers == 0 && (0x21..=0x7E).contains(&k.ch) {
        return k;
    }
    if k.modifiers == MOD_SHIFT
        && let Some(shifted) = char::from_u32(k.ch).and_then(shift_ascii_char)
    {
        return Key { kind: KIND_CHAR, ch: u32::from(shifted), modifiers: 0 };
    }
    k
}

/// Maps a US physical key + modifiers to the printable ASCII character it produces when
/// passed through to an app (Rule 21 / `composing_before && !out.handled` while `OnTestKeyDown`
/// already claimed the key, docs/spec/windows-tip.md §3.6/§3.7).
pub fn passthrough_ascii(vk: u32, m: Mods) -> Option<char> {
    if m.ctrl || m.alt || m.win {
        return None;
    }
    if (0x41..=0x5A).contains(&vk) {
        let ch = if m.shift ^ m.caps { vk } else { vk + 0x20 };
        return char::from_u32(ch);
    }
    if (0x30..=0x39).contains(&vk) {
        let base = char::from_u32(vk)?;
        return if m.shift { shift_ascii_char(base) } else { Some(base) };
    }
    if let Some(&(_, base)) = OEM.iter().find(|(v, _)| *v == vk) {
        return if m.shift { shift_ascii_char(base) } else { Some(base) };
    }
    if let Some(&(_, c)) = KEYPAD.iter().find(|(v, _)| *v == vk) {
        return if m.shift { None } else { Some(c) };
    }
    if vk == 0x20 {
        return Some(' ');
    }
    None
}

/// Whether the full-width state exists: the Microsoft key habits on the Zhuyin layouts.
pub fn has_full_width(cfg: &ClientConfig) -> bool {
    cfg.key_scheme == 1 && matches!(cfg.layout, 0 | 1)
}

pub const fn is_width_toggle(vk: u32, m: Mods) -> bool {
    vk == 0x20 && m.shift && !(m.ctrl || m.alt || m.win)
}

/// The full-width form of a printable ASCII character or Space.
pub fn full_width(c: char) -> char {
    match c {
        ' ' => '\u{3000}',
        '!'..='~' => char::from_u32(u32::from(c) + 0xFEE0).unwrap_or(c),
        _ => c,
    }
}

/// With nothing composed, whether the shell answers the key without the core: `Shift+Space` switches the width, and in the full-width
/// state it types the keys the core would leave to the app (all of them in English mode). The keypad always stays the app's.
pub fn shell_types(cfg: &ClientConfig, vk: u32, m: Mods, full_width: bool, ascii_mode: impl FnOnce() -> bool) -> bool {
    if !has_full_width(cfg) {
        return false;
    }
    is_width_toggle(vk, m)
        || (full_width
            && !KEYPAD.iter().any(|(v, _)| *v == vk)
            && passthrough_ascii(vk, m).is_some()
            && (ascii_mode()
                || map_key(vk, Mods { caps: false, ..m }, false).is_none_or(|k| !may_eat(cfg, false, false, k))))
}

/// The modifiers the core sees. Chinese mode ignores Caps Lock except where it turns the letter Shift types into a composition to lower case.
pub fn core_mods(vk: u32, m: Mods, ascii_mode: bool, composing: bool, cfg: Option<&ClientConfig>) -> Mods {
    let letter = composing && m.shift && !m.ctrl && (0x41..=0x5A).contains(&vk) && cfg.is_some_and(has_full_width);
    Mods { caps: m.caps && (ascii_mode || letter), ..m }
}

/// Returns `true` for typing keys (printable ASCII letters/digits/symbols without Ctrl/Alt/Win/Caps,
/// or Space without Ctrl/Alt/Win) used by `IdleModeHintTracker` (docs/spec/keys-and-composition.md §9.4).
pub fn is_typing_key(vk: u32, m: Mods) -> bool {
    if m.ctrl || m.alt || m.win {
        return false;
    }
    if vk == 0x20 {
        return true;
    }
    !m.caps && passthrough_ascii(vk, m).is_some()
}
