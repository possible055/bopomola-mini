use super::keys::*;
use bopomola_protocol::{ClientConfig, HALF_PUNCT_ALL_MASK};

fn plain() -> Mods {
    Mods::default()
}
fn key(vk: u32, m: Mods) -> Key {
    map_key(vk, m, false).expect("mapped")
}

#[test]
fn special_keys_map_to_their_kind() {
    let want = [
        (0x20, 2),
        (0x0D, 3),
        (0x08, 4),
        (0x2E, 5),
        (0x1B, 6),
        (0x25, 7),
        (0x27, 8),
        (0x26, 9),
        (0x28, 10),
        (0x24, 11),
        (0x23, 12),
        (0x09, 13),
    ];
    for (vk, kind) in want {
        let k = key(vk, plain());
        assert!(k.kind == kind && k.ch == 0 && k.modifiers == 0, "vk {vk:#x}");
    }
}

#[test]
fn unlisted_keys_are_not_sent() {
    for window in [false, true] {
        for vk in [0x10, 0x11, 0x12, 0x14, 0x70, 0x71, 0x90, 0xE5, 0x00] {
            assert!(map_key(vk, plain(), window).is_none(), "vk {vk:#x}");
        }
    }
}

#[test]
fn keypad_keys_map_to_kind_keypad_and_pass_through_when_empty() {
    let cfg = ClientConfig::default();
    for &(vk, expected) in &KEYPAD {
        let k = map_key(vk, plain(), false).expect("keypad mapped");
        assert!(k.kind == KIND_KEYPAD && k.ch == expected as u32 && k.modifiers == 0, "vk {vk:#x}");
        assert!(!may_eat(&cfg, false, false, k), "empty keypad passes through: vk {vk:#x}");
        assert!(may_eat(&cfg, true, false, k), "composing keypad may be eaten: vk {vk:#x}");
        assert!(may_eat(&cfg, false, true, k), "window keypad may be eaten: vk {vk:#x}");
        let shifted = map_key(vk, Mods { shift: true, ..plain() }, false).expect("shifted keypad");
        assert!(shifted.kind == KIND_KEYPAD && shifted.modifiers == MOD_SHIFT);
        assert!(!may_eat(&cfg, false, false, shifted), "empty shifted keypad passes through: vk {vk:#x}");
        assert!(may_eat(&cfg, true, false, shifted), "composing shifted keypad may be eaten: vk {vk:#x}");
        assert!(may_eat(&cfg, false, true, shifted), "window shifted keypad may be eaten: vk {vk:#x}");
        for m in [Mods { ctrl: true, ..plain() }, Mods { ctrl: true, shift: true, ..plain() }] {
            let ctrl_k = map_key(vk, m, false).expect("ctrl keypad mapped");
            assert!(ctrl_k.kind == KIND_KEYPAD && ctrl_k.modifiers & MOD_CONTROL != 0);
            assert!(!may_eat(&cfg, false, false, ctrl_k), "empty ctrl keypad passes through: vk {vk:#x}");
            assert!(!may_eat(&cfg, true, false, ctrl_k), "composing ctrl keypad passes through: vk {vk:#x}");
            assert!(!may_eat(&cfg, false, true, ctrl_k), "window ctrl keypad passes through: vk {vk:#x}");
        }
        assert!(map_key(vk, Mods { alt: true, ..plain() }, false).is_none());
        assert!(map_key(vk, Mods { win: true, ..plain() }, false).is_none());
    }
}

#[test]
fn page_keys_map_only_with_a_window_open_and_no_modifier() {
    // Window closed: not mapped, so OnTestKeyDown answers FALSE for them even with a composition open.
    for vk in [0x21, 0x22] {
        assert!(map_key(vk, plain(), false).is_none(), "vk {vk:#x} without a window");
    }
    // Window open: kinds 14 and 15, no character.
    let up = map_key(0x21, plain(), true).expect("Page Up");
    let down = map_key(0x22, plain(), true).expect("Page Down");
    assert!(up.kind == 14 && up.ch == 0 && up.modifiers == 0);
    assert!(down.kind == 15 && down.ch == 0 && down.modifiers == 0);
    // Any modifier: not sent (the core would not handle it, shanjie.h), including Caps Lock.
    for vk in [0x21, 0x22] {
        for m in [
            Mods { shift: true, ..plain() },
            Mods { ctrl: true, ..plain() },
            Mods { caps: true, ..plain() },
            Mods { alt: true, ..plain() },
            Mods { win: true, ..plain() },
        ] {
            assert!(map_key(vk, m, true).is_none(), "vk {vk:#x} with a modifier");
        }
    }
    // The window changes nothing else.
    for vk in [0x20, 0x0D, 0x28, 0x31, 0x41] {
        assert!(map_key(vk, plain(), true) == map_key(vk, plain(), false), "vk {vk:#x}");
    }
}

#[test]
fn character_keys_carry_the_unshifted_keycap() {
    for (i, c) in ('0'..='9').enumerate() {
        let k = key(0x30 + i as u32, plain());
        assert!(k.kind == KIND_CHAR && k.ch == c as u32, "digit {c}");
    }
    for (i, c) in ('a'..='z').enumerate() {
        let k = key(0x41 + i as u32, plain());
        assert!(k.kind == KIND_CHAR && k.ch == c as u32, "letter {c}");
    }
    let oem = [
        (0xBA, ';'),
        (0xBB, '='),
        (0xBC, ','),
        (0xBD, '-'),
        (0xBE, '.'),
        (0xBF, '/'),
        (0xC0, '`'),
        (0xDB, '['),
        (0xDC, '\\'),
        (0xDD, ']'),
        (0xDE, '\''),
    ];
    for (vk, c) in oem {
        let k = key(vk, plain());
        assert!(k.kind == KIND_CHAR && k.ch == c as u32, "oem {c}");
    }
    // Shift does not change the character, only bit0.
    let k = key(0xBA, Mods { shift: true, ..plain() });
    assert!(k.ch == ';' as u32 && k.modifiers == MOD_SHIFT);
}

#[test]
fn modifier_bits() {
    let k = key(0x41, Mods { shift: true, ctrl: true, caps: true, ..plain() });
    assert!(k.modifiers == MOD_SHIFT | MOD_CONTROL | MOD_CAPS);
    assert!(key(0x41, Mods { ctrl: true, ..plain() }).modifiers == 2);
    assert!(key(0x41, Mods { caps: true, ..plain() }).modifiers == 16);
}

#[test]
fn alt_and_win_keys_are_not_converted() {
    for vk in [0x41, 0x20, 0x0D, 0x30, 0xBA] {
        assert!(map_key(vk, Mods { alt: true, ..plain() }, false).is_none());
        assert!(map_key(vk, Mods { win: true, ..plain() }, false).is_none());
        assert!(map_key(vk, Mods { alt: true, ctrl: true, ..plain() }, false).is_none(), "AltGr");
    }
}

fn cfg(key_scheme: u8) -> ClientConfig {
    ClientConfig { key_scheme, ..ClientConfig::default() }
}

#[test]
fn on_test_key_down_with_an_empty_composition() {
    let c0 = ClientConfig { english: false, ..cfg(0) };
    let c1 = ClientConfig { english: false, ..cfg(1) };
    let c0_en = cfg(0);
    let c1_en = cfg(1);
    // Plain character keys (Zhuyin, tone, punctuation) and the §8.1 Shift punctuation may be eaten.
    assert!(may_eat(&c0, false, false, key(0x41, plain())));
    assert!(may_eat(&c0, false, false, key(0x31, plain())));
    assert!(may_eat(&c0, false, false, key(0xBC, plain())));
    for vk in [0xBC, 0xBE, 0xBF, 0x31, 0xBA, 0xDC, 0xBB, 0xDB, 0xDD, 0x39, 0x30, 0xC0, 0xDE] {
        assert!(may_eat(&c0, false, false, key(vk, Mods { shift: true, ..plain() })), "Shift+vk {vk:#x}");
    }
    // What the core passes with an empty composition when english_shadow is off goes to the app:
    // Space, Shift+letter, Shift+2..8, Shift+-, and any key with Caps Lock on.
    assert!(!may_eat(&c0, false, false, key(0x20, plain())));
    assert!(!may_eat(&c0, false, false, key(0x41, Mods { shift: true, ..plain() })));
    assert!(!may_eat(&c0, false, false, key(0x32, Mods { shift: true, ..plain() })));
    assert!(!may_eat(&c0, false, false, key(0xBD, Mods { shift: true, ..plain() })));
    assert!(!may_eat(&c0, false, false, key(0x41, Mods { caps: true, ..plain() })));
    assert!(!may_eat(&c0, false, false, key(0x31, Mods { caps: true, ..plain() })));
    // When shift_en_run_on is enabled (English=1 with (Layout=0, Abbreviation=0) or Layout=2), Shift+A..Z is eaten in S0/S1.
    let c_abbr = ClientConfig { abbreviation: true, ..c0_en };
    let c_eten = ClientConfig { layout: 1, ..c0_en };
    let c0_flypy = ClientConfig { layout: 2, ..c0_en };
    let c1_flypy = ClientConfig { key_scheme: 1, layout: 2, abbreviation: true, ..c0_en };
    let c_flypy_off = ClientConfig { english: false, ..c0_flypy };
    let c_pinyin = ClientConfig { layout: 3, ..c0_en };
    for vk in 0x41..=0x5A {
        let k = key(vk, Mods { shift: true, ..plain() });
        assert!(may_eat(&c0_en, false, false, k), "S0 Shift+vk {vk:#x}");
        assert!(may_eat(&c1_en, false, false, k), "S1 Shift+vk {vk:#x}");
        assert!(may_eat(&c0_flypy, false, false, k), "Flypy S0 Shift+vk {vk:#x}");
        assert!(may_eat(&c1_flypy, false, false, k), "Flypy S1 Shift+vk {vk:#x}");
        assert!(!may_eat(&c0, false, false, k), "shadow off S0 Shift+vk {vk:#x}");
        assert!(!may_eat(&c1, false, false, k), "shadow off S1 Shift+vk {vk:#x}");
        assert!(!may_eat(&c_flypy_off, false, false, k), "Flypy english off Shift+vk {vk:#x}");
        assert!(!may_eat(&c_abbr, false, false, k), "abbr on Shift+vk {vk:#x}");
        assert!(!may_eat(&c_eten, false, false, k), "eten on Shift+vk {vk:#x}");
        assert!(!may_eat(&c_pinyin, false, false, k), "pinyin on Shift+vk {vk:#x}");
    }
    // Everything else goes to the app.
    for vk in [0x0D, 0x08, 0x2E, 0x1B, 0x25, 0x27, 0x26, 0x28, 0x24, 0x23, 0x09] {
        assert!(!may_eat(&c0, false, false, key(vk, plain())), "vk {vk:#x}");
    }
    // Ctrl+letter goes to the app; Ctrl+\ may be eaten; Ctrl+Shift+\ may not.
    assert!(!may_eat(&c0, false, false, key(0x41, Mods { ctrl: true, ..plain() })));
    assert!(!may_eat(&c0, false, false, key(0x20, Mods { ctrl: true, ..plain() })));
    assert!(may_eat(&c0, false, false, key(0xDC, Mods { ctrl: true, ..plain() })));
    assert!(!may_eat(&c0, false, false, key(0xDC, Mods { ctrl: true, shift: true, ..plain() })));
}

#[test]
fn on_test_key_down_with_a_composition() {
    let c0 = cfg(0);
    for vk in [0x41, 0x31, 0x20, 0x0D, 0x08, 0x2E, 0x1B, 0x25, 0x27, 0x26, 0x28, 0x24, 0x23, 0x09, 0xBC] {
        assert!(may_eat(&c0, true, false, key(vk, plain())), "vk {vk:#x}");
    }
    assert!(may_eat(&c0, true, false, key(0x41, Mods { ctrl: true, ..plain() })));
}

#[test]
fn on_test_key_down_with_a_window_open() {
    let c0 = cfg(0);
    // The keys of rules 3v-8, with a window open.
    for vk in [0x31, 0x39, 0x28, 0x26, 0x25, 0x27, 0x20, 0x0D, 0x1B, 0x08] {
        assert!(may_eat(&c0, false, true, map_key(vk, plain(), true).unwrap()), "vk {vk:#x}");
    }
    for vk in [0x21, 0x22] {
        assert!(may_eat(&c0, false, true, map_key(vk, plain(), true).unwrap()), "page key {vk:#x}");
    }
}

#[test]
fn on_test_key_down_in_scheme_1_with_an_empty_composition() {
    let c0 = cfg(0);
    let c1 = cfg(1);
    let c1_no_en = ClientConfig { english: false, ..c1 };
    let shift = Mods { shift: true, ..plain() };
    let ctrl = Mods { ctrl: true, ..plain() };
    // In scheme 1, ALL 21 Shift+<symbol> keys pass through in S0 (even with punct_layout=1 or half_punct_mask=ALL);
    // in scheme 0, the 13 SHIFT_PUNCT keys are still eaten.
    let shift_13 = [0xBC, 0xBE, 0xBF, 0x31, 0xBA, 0xDC, 0xBB, 0xDB, 0xDD, 0x39, 0x30, 0xC0, 0xDE];
    for vk in shift_13 {
        assert!(may_eat(&c0, false, false, key(vk, shift)), "scheme 0, Shift+vk {vk:#x}");
        assert!(!may_eat(&c1, false, false, key(vk, shift)), "scheme 1, Shift+vk {vk:#x}");
    }
    for vk in (0x32..=0x38).chain([0xBD]) {
        assert!(!may_eat(&c0, false, false, key(vk, shift)), "scheme 0 baseline, Shift+vk {vk:#x}");
        assert!(!may_eat(&c1, false, false, key(vk, shift)), "scheme 1, Shift+vk {vk:#x}");
    }
    // In scheme 1, the 5 plain non-Zhuyin/non-tone symbol keys ([ ] \ ' =) pass through in S0 on Standard;
    // plain backtick (` = 0xC0) enters the rule 2b backtick leader so it is eaten in BOTH schemes.
    // Plain Zhuyin keys (such as a, 1, ,) remain eaten in both.
    for vk in [0xDB, 0xDD, 0xDC, 0xDE, 0xBB] {
        assert!(may_eat(&c0, false, false, key(vk, plain())), "scheme 0 plain vk {vk:#x} eaten");
        assert!(!may_eat(&c1, false, false, key(vk, plain())), "scheme 1 plain vk {vk:#x} passed through");
    }
    assert!(may_eat(&c0, false, false, key(0xC0, plain())), "scheme 0 plain backtick eaten");
    assert!(may_eat(&c1, false, false, key(0xC0, plain())), "scheme 1 plain backtick eaten (rule 2b leader)");
    let c1_eten = ClientConfig { layout: 1, ..c1 };
    assert!(may_eat(&c1_eten, false, false, key(0xC0, plain())), "scheme 1 ETen plain backtick eaten (rule 2b leader)");
    for vk in [0x41, 0x31, 0xBC, 0xBE, 0xBF, 0xBA, 0xBD] {
        assert!(may_eat(&c1, false, false, key(vk, plain())), "scheme 1 Zhuyin/tone vk {vk:#x} eaten");
    }
    // Ctrl+<symbol>: 6 active MS keys (, . ; ' [ ]) eaten in scheme 1, passed in scheme 0;
    // Ctrl+\ eaten in scheme 0, passed in scheme 1; all other 14 Ctrl keys passed in both.
    for vk in [0xBC, 0xBE, 0xBA, 0xDE, 0xDB, 0xDD] {
        assert!(!may_eat(&c0, false, false, key(vk, ctrl)), "scheme 0 Ctrl+vk {vk:#x} passed");
        assert!(may_eat(&c1, false, false, key(vk, ctrl)), "scheme 1 Ctrl+vk {vk:#x} eaten");
        let want_cs = matches!(vk, 0xBA | 0xDB | 0xDD);
        assert_eq!(
            may_eat(&c1, false, false, key(vk, Mods { ctrl: true, shift: true, ..plain() })),
            want_cs,
            "Ctrl+Shift+vk {vk:#x}"
        );
        assert!(
            !may_eat(&c1, false, false, key(vk, Mods { ctrl: true, caps: true, ..plain() })),
            "Ctrl+Caps+vk {vk:#x}"
        );
    }
    assert!(
        may_eat(&c0, false, false, key(0xDC, ctrl)) && !may_eat(&c1, false, false, key(0xDC, ctrl)),
        "Ctrl+\\ eaten only in scheme 0"
    );
    for vk in (0x30..=0x39).chain([0xBF, 0xC0, 0xBD, 0xBB, 0x41, 0x20]) {
        assert!(!may_eat(&c0, false, false, key(vk, ctrl)), "scheme 0 inactive Ctrl+vk {vk:#x}");
        assert!(!may_eat(&c1, false, false, key(vk, ctrl)), "scheme 1 inactive Ctrl+vk {vk:#x}");
    }
    // Space, Shift+letter (without shadow), Enter and the like passed on.
    assert!(
        !may_eat(&c1_no_en, false, false, key(0x20, plain()))
            && !may_eat(&c1_no_en, false, false, key(0x41, shift))
            && !may_eat(&c1_no_en, false, false, key(0x0D, plain()))
    );
    // A scheme the host never sends is read as 0.
    let c2 = cfg(2);
    assert!(may_eat(&c2, false, false, key(0xBC, shift)) && !may_eat(&c2, false, false, key(0xBC, ctrl)));
}

#[test]
fn a_composition_or_a_window_eats_every_mapped_key_in_both_schemes() {
    for scheme in [0u8, 1] {
        let c = cfg(scheme);
        for vk in [0x41, 0x31, 0x20, 0x0D, 0x08, 0x2E, 0x1B, 0x25, 0x27, 0x26, 0x28, 0x24, 0x23, 0x09, 0xBC] {
            assert!(
                may_eat(&c, true, false, key(vk, plain())) && may_eat(&c, false, true, key(vk, plain())),
                "scheme {scheme} vk {vk:#x}"
            );
        }
        assert!(may_eat(&c, true, false, key(0x41, Mods { shift: true, ..plain() })));
        assert!(may_eat(&c, false, true, key(0xBC, Mods { ctrl: true, ..plain() })));
    }
}

#[test]
fn without_a_connection_only_a_key_no_config_eats_is_refused() {
    let shift = Mods { shift: true, ..plain() };
    let ctrl = Mods { ctrl: true, ..plain() };
    assert!(may_eat_either(key(0x41, plain())));
    assert!(may_eat_either(key(0x35, plain())), "5 eaten on Standard");
    assert!(may_eat_either(key(0x41, shift)), "Shift+A..Z admitted so uncached thread connects to read cfg.english");
    assert!(may_eat_either(key(0xBC, shift)), "eaten in scheme 0 / half_punct");
    for vk in [0xBC, 0xBE, 0xBA, 0xDE, 0xDB, 0xDD] {
        assert!(may_eat_either(key(vk, ctrl)), "Ctrl+vk {vk:#x} eaten in scheme 1");
    }
    assert!(may_eat_either(key(0xDC, ctrl)), "Ctrl+\\ eaten in scheme 0");
    assert!(may_eat_either(key(0xBD, shift)), "Shift+- eaten when half_punct bit 11 set");
    assert!(may_eat_either(key(0x32, shift)), "Shift+2 eaten on McBopomofo / half_punct");
    for k in [
        key(0x20, plain()),
        key(0x0D, plain()),
        key(0x41, ctrl),
        key(0xBF, ctrl),
        key(0xC0, ctrl),
        key(0xBD, ctrl),
        key(0xBB, ctrl),
        key(0x31, ctrl),
        key(0x41, Mods { caps: true, ..plain() }),
    ] {
        assert!(!may_eat_either(k));
    }
}

#[test]
fn eten_punct_layout_and_half_punct_rules() {
    let shift = Mods { shift: true, ..plain() };
    // ETen layout in S0 with no modifiers:
    // - scheme 0: 5 and 6 MUST return false; all other mapped chars (including [ ] \ ' = `) return true.
    // - scheme 1: 5, 6, and non-Zhuyin plain symbols [ ] \ return false; ' (ㄘ), = (ㄦ), and plain ` (rule 2b leader) return true.
    let eten0 = ClientConfig { layout: 1, ..cfg(0) };
    let eten1 = ClientConfig { layout: 1, ..cfg(1) };
    assert!(!may_eat(&eten0, false, false, key(0x35, plain())) && !may_eat(&eten0, false, false, key(0x36, plain())));
    assert!(!may_eat(&eten1, false, false, key(0x35, plain())) && !may_eat(&eten1, false, false, key(0x36, plain())));
    for vk in [0xDB, 0xDD, 0xDC] {
        assert!(may_eat(&eten0, false, false, key(vk, plain())), "ETen scheme 0 plain vk {vk:#x} eaten");
        assert!(!may_eat(&eten1, false, false, key(vk, plain())), "ETen scheme 1 plain vk {vk:#x} passed through");
    }
    for vk in [0xDE, 0xBB, 0xC0] {
        assert!(may_eat(&eten0, false, false, key(vk, plain())), "ETen scheme 0 vk {vk:#x} eaten");
        assert!(may_eat(&eten1, false, false, key(vk, plain())), "ETen scheme 1 vk {vk:#x} eaten");
    }
    for vk in (0x30..=0x39)
        .filter(|&v| v != 0x35 && v != 0x36)
        .chain(0x41..=0x5A)
        .chain([0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xDE])
    {
        assert!(may_eat(&eten1, false, false, key(vk, plain())), "ETen scheme 1 S0 vk {vk:#x} eaten");
    }
    // Under key_scheme == 0 (Mac): McBopomofo punct_layout == 1 adds Shift+2..8; half_punct_mask eats masked keys.
    let mcb0 = ClientConfig { punct_layout: 1, ..cfg(0) };
    for vk in 0x32..=0x38 {
        assert!(!may_eat(&cfg(0), false, false, key(vk, shift)), "Mac Apple Shift+{vk:#x} passed");
        assert!(may_eat(&mcb0, false, false, key(vk, shift)), "Mac McBopomofo Shift+{vk:#x} eaten");
    }
    let hp_def0 = ClientConfig { half_punct_mask: bopomola_protocol::HALF_PUNCT_DEFAULT_MASK, ..cfg(0) };
    for vk in 0x32..=0x38 {
        assert!(may_eat(&hp_def0, false, false, key(vk, shift)), "Mac half_punct default Shift+{vk:#x}");
    }
    assert!(may_eat(&hp_def0, false, false, key(0xBD, shift)), "Mac half_punct default Shift+-");
    // Under key_scheme == 1 (MS): punct_layout and half_punct_mask do NOT apply in S0 (all Shift+<symbol> pass through).
    let ms_all = ClientConfig { punct_layout: 1, half_punct_mask: HALF_PUNCT_ALL_MASK, ..cfg(1) };
    for vk in (0x30..=0x39).chain([0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xC0, 0xDB, 0xDC, 0xDD, 0xDE]) {
        assert!(
            !may_eat(&ms_all, false, false, key(vk, shift)),
            "scheme 1 ignores punct_layout/half_punct for Shift+{vk:#x}"
        );
    }

    // Under key_scheme == 0 + punct_layout == 3:
    // - Flypy (2) / Pinyin (3): all 21 Shift+symbol keys eaten, Shift+A..Z follows english on Flypy (passes on Pinyin or when english=false), plain ,.;/`[]\' eaten, -/= /digits passed.
    // - Standard (0) / ETen (1): falls back to layout 0 (Shift+2..8 and Shift+- pass through when half_punct_mask == 0).
    // - key_scheme == 1 + layout 2/3 + punct_layout == 3: all 21 Shift+symbol keys pass through.
    let sym_vks = [
        0x30u32, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xC0, 0xDB,
        0xDC, 0xDD, 0xDE,
    ];
    for layout in [2u8, 3] {
        let p3 = ClientConfig { layout, punct_layout: 3, ..cfg(0) };
        for &vk in &sym_vks {
            assert!(may_eat(&p3, false, false, key(vk, shift)), "layout {layout} punct_layout=3 Shift+{vk:#x} eaten");
        }
        for vk in 0x41..=0x5A {
            assert_eq!(
                may_eat(&p3, false, false, key(vk, shift)),
                layout == 2,
                "layout {layout} punct_layout=3 Shift+{vk:#x} follows english"
            );
        }
        let p3_no_en = ClientConfig { layout, punct_layout: 3, english: false, ..cfg(0) };
        for vk in 0x41..=0x5A {
            assert!(
                !may_eat(&p3_no_en, false, false, key(vk, shift)),
                "layout {layout} punct_layout=3 english=false Shift+{vk:#x} passes through"
            );
        }
        for vk in [0xBC, 0xBE, 0xBA, 0xBF, 0xC0, 0xDB, 0xDD, 0xDC, 0xDE] {
            assert!(may_eat(&p3, false, false, key(vk, plain())), "layout {layout} punct_layout=3 plain {vk:#x} eaten");
        }
        for vk in [0xBDu32, 0xBB].into_iter().chain(0x30..=0x39) {
            assert!(
                !may_eat(&p3, false, false, key(vk, plain())),
                "layout {layout} punct_layout=3 plain {vk:#x} passes through"
            );
        }
        let ms_p3 = ClientConfig { layout, punct_layout: 3, half_punct_mask: HALF_PUNCT_ALL_MASK, ..cfg(1) };
        for &vk in &sym_vks {
            assert!(
                !may_eat(&ms_p3, false, false, key(vk, shift)),
                "scheme 1 ignores punct_layout=3 for Shift+{vk:#x}"
            );
        }
    }
    for layout in [0u8, 1] {
        let zhuyin_p3 = ClientConfig { layout, punct_layout: 3, half_punct_mask: 0, ..cfg(0) };
        for vk in (0x32u32..=0x38).chain([0xBD]) {
            assert!(
                !may_eat(&zhuyin_p3, false, false, key(vk, shift)),
                "Zhuyin layout {layout} punct_layout=3 falls back to layout 0 for Shift+{vk:#x}"
            );
        }
    }
}

#[test]
fn entered_and_passive_prediction_rows_do_not_claim_page_keys() {
    let base = bopomola_protocol::Out {
        config_gen: 1,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending: false,
        pred_pending: false,
        commit: vec![],
        preedit: vec![0x4F60],
        cursor_utf16: 1,
        candidate_selected: -1,
        candidate_first: 0,
        candidate_total: 2,
        candidate_vertical: 2,
        candidate_columns: 0,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: vec![vec![0x597D], vec![0x5011]],
    };
    // Passive vertical/horizontal prediction rows: page_keys_open is false.
    assert!(!page_keys_open(&base));
    assert!(map_key(0x21, plain(), page_keys_open(&base)).is_none());
    assert!(map_key(0x22, plain(), page_keys_open(&base)).is_none());

    // Entered vertical prediction row (candidate_vertical == 2, candidate_selected == 0): STILL false!
    let entered_v = bopomola_protocol::Out { candidate_selected: 0, ..base.clone() };
    assert!(!page_keys_open(&entered_v));
    assert!(map_key(0x21, plain(), page_keys_open(&entered_v)).is_none());
    assert!(map_key(0x22, plain(), page_keys_open(&entered_v)).is_none());
    // Entered prediction row still maps and eats arrow/digit/enter keys.
    assert!(may_eat(&cfg(1), true, true, map_key(0x28, plain(), page_keys_open(&entered_v)).unwrap()));

    // Normal vertical candidate window (candidate_vertical == 1, candidate_selected == 0): true!
    let win = bopomola_protocol::Out { candidate_vertical: 1, candidate_selected: 0, ..base.clone() };
    assert!(page_keys_open(&win));
    assert!(map_key(0x21, plain(), page_keys_open(&win)).is_some());
    assert!(map_key(0x22, plain(), page_keys_open(&win)).is_some());

    // Vertical 3x9 expanded candidate window (candidate_vertical == 1, candidate_columns == 3): true!
    let win_v3 =
        bopomola_protocol::Out { candidate_vertical: 1, candidate_columns: 3, candidate_selected: 0, ..base.clone() };
    assert!(page_keys_open(&win_v3));
    assert!(map_key(0x21, plain(), page_keys_open(&win_v3)).is_some());
    assert!(map_key(0x22, plain(), page_keys_open(&win_v3)).is_some());

    // Horizontal 1x9 and 5x9 candidate windows (candidate_vertical == 0): MUST be false so PageUp/PageDown pass through!
    for cols in [0u8, 9] {
        let horiz = bopomola_protocol::Out {
            candidate_vertical: 0,
            candidate_columns: cols,
            candidate_selected: 0,
            ..base.clone()
        };
        assert!(!page_keys_open(&horiz), "horizontal candidate window (cols={cols}) must not claim page keys");
        assert!(
            map_key(0x21, plain(), page_keys_open(&horiz)).is_none(),
            "VK_PRIOR passes through on horizontal cols={cols}"
        );
        assert!(
            map_key(0x22, plain(), page_keys_open(&horiz)).is_none(),
            "VK_NEXT passes through on horizontal cols={cols}"
        );
    }
}

#[test]
fn ascii_mode_composing_translates_shifted_printable_ascii_and_preserves_modifiers() {
    let shift = Mods { shift: true, ..plain() };
    assert!(translate_ascii_composing(key(0x41, shift)) == Key { kind: KIND_CHAR, ch: b'A' as u32, modifiers: 0 });
    assert!(translate_ascii_composing(key(0x31, shift)) == Key { kind: KIND_CHAR, ch: b'!' as u32, modifiers: 0 });
    assert!(translate_ascii_composing(key(0x32, shift)) == Key { kind: KIND_CHAR, ch: b'@' as u32, modifiers: 0 });
    assert!(translate_ascii_composing(key(0xBD, shift)) == Key { kind: KIND_CHAR, ch: b'_' as u32, modifiers: 0 });
    assert!(translate_ascii_composing(key(0xBA, shift)) == Key { kind: KIND_CHAR, ch: b':' as u32, modifiers: 0 });
    assert!(translate_ascii_composing(key(0x41, plain())) == Key { kind: KIND_CHAR, ch: b'a' as u32, modifiers: 0 });
    // Ctrl / Caps Lock / non-char keys keep their original modifiers and kind.
    let ctrl_a = key(0x41, Mods { ctrl: true, ..plain() });
    assert_eq!(translate_ascii_composing(ctrl_a).modifiers, MOD_CONTROL);
    let caps_a = key(0x41, Mods { caps: true, ..plain() });
    assert_eq!(translate_ascii_composing(caps_a).modifiers, MOD_CAPS);
    let space = key(0x20, plain());
    assert_eq!(translate_ascii_composing(space).kind, 2);
}

#[test]
fn on_test_key_down_refuses_capslock_even_while_composing_or_window_open() {
    let caps = Mods { caps: true, ..plain() };
    let caps_shift = Mods { caps: true, shift: true, ..plain() };
    for scheme in [0u8, 1] {
        let c = cfg(scheme);
        for (composing, window) in [(false, false), (true, false), (true, true), (false, true)] {
            for vk in [0x41u32, 0x5A, 0x32, 0xBD, 0xBA, 0x20, 0x0D] {
                assert!(
                    !may_eat(&c, composing, window, key(vk, caps)),
                    "scheme={scheme} comp={composing} win={window} Caps+vk {vk:#x}"
                );
                assert!(
                    !may_eat(&c, composing, window, key(vk, caps_shift)),
                    "scheme={scheme} comp={composing} win={window} Caps+Shift+vk {vk:#x}"
                );
            }
        }
    }
}

#[test]
fn passthrough_ascii_maps_us_physical_keys_and_rejects_non_printable_or_system_mods() {
    let shift = Mods { shift: true, ..plain() };
    let caps = Mods { caps: true, ..plain() };
    let caps_shift = Mods { caps: true, shift: true, ..plain() };

    // Letters A..Z: Shift ^ Caps controls case.
    for vk in 0x41..=0x5A {
        let upper = char::from_u32(vk).unwrap();
        let lower = char::from_u32(vk + 0x20).unwrap();
        assert_eq!(passthrough_ascii(vk, plain()), Some(lower), "plain {vk:#x}");
        assert_eq!(passthrough_ascii(vk, shift), Some(upper), "Shift {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps), Some(upper), "CapsLock {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps_shift), Some(lower), "CapsLock+Shift {vk:#x}");
    }

    // Digits 0..9: Shift maps to US symbols; CapsLock does NOT shift digits.
    let shifted_digits = [
        (0x30, '0', ')'),
        (0x31, '1', '!'),
        (0x32, '2', '@'),
        (0x33, '3', '#'),
        (0x34, '4', '$'),
        (0x35, '5', '%'),
        (0x36, '6', '^'),
        (0x37, '7', '&'),
        (0x38, '8', '*'),
        (0x39, '9', '('),
    ];
    for (vk, base, shifted) in shifted_digits {
        assert_eq!(passthrough_ascii(vk, plain()), Some(base), "plain digit {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps), Some(base), "CapsLock digit {vk:#x}");
        assert_eq!(passthrough_ascii(vk, shift), Some(shifted), "Shift digit {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps_shift), Some(shifted), "CapsLock+Shift digit {vk:#x}");
    }

    // All 11 US OEM keys: Shift maps to US shifted symbol; CapsLock does NOT shift OEM.
    let oem_cases = [
        (0xBA, ';', ':'),
        (0xBF, '/', '?'),
        (0xC0, '`', '~'),
        (0xDB, '[', '{'),
        (0xDC, '\\', '|'),
        (0xDD, ']', '}'),
        (0xDE, '\'', '"'),
        (0xBB, '=', '+'),
        (0xBD, '-', '_'),
        (0xBC, ',', '<'),
        (0xBE, '.', '>'),
    ];
    for (vk, base, shifted) in oem_cases {
        assert_eq!(passthrough_ascii(vk, plain()), Some(base), "plain OEM {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps), Some(base), "CapsLock OEM {vk:#x}");
        assert_eq!(passthrough_ascii(vk, shift), Some(shifted), "Shift OEM {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps_shift), Some(shifted), "CapsLock+Shift OEM {vk:#x}");
    }

    // Space (including CapsLock+Space and Shift+Space).
    for m in [plain(), shift, caps, caps_shift] {
        assert_eq!(passthrough_ascii(0x20, m), Some(' '));
    }

    // Ctrl, Alt, Win combinations must always return None.
    for vk in [0x41, 0x32, 0xBD, 0xBA, 0x20] {
        for m in [
            Mods { ctrl: true, ..plain() },
            Mods { ctrl: true, shift: true, ..plain() },
            Mods { alt: true, ..plain() },
            Mods { win: true, ..plain() },
            Mods { ctrl: true, alt: true, ..plain() },
        ] {
            assert_eq!(passthrough_ascii(vk, m), None, "sys mod vk {vk:#x}");
        }
    }

    // Keypad keys (unmodified only; Shift+Numpad acts as navigation on Windows).
    for &(vk, expected) in &KEYPAD {
        assert_eq!(passthrough_ascii(vk, plain()), Some(expected), "plain keypad {vk:#x}");
        assert_eq!(passthrough_ascii(vk, caps), Some(expected), "CapsLock keypad {vk:#x}");
        assert_eq!(passthrough_ascii(vk, shift), None, "Shift keypad {vk:#x}");
        assert_eq!(passthrough_ascii(vk, Mods { ctrl: true, ..plain() }), None, "Ctrl keypad {vk:#x}");
    }

    // Non-printable special, navigation, modifier, and function keys must return None.
    let non_printable = [
        0x0D, // VK_RETURN
        0x1B, // VK_ESCAPE
        0x09, // VK_TAB
        0x08, // VK_BACK
        0x2E, // VK_DELETE
        0x25, 0x26, 0x27, 0x28, // arrows
        0x24, 0x23, // Home, End
        0x21, 0x22, // PageUp, PageDown
        0x10, 0x11, 0x12, 0x14, // Shift, Ctrl, Alt, CapsLock
        0x70, 0x7B, // F1, F12
        0x90, // VK_NUMLOCK
        0xE5, 0x00, // VK_PROCESSKEY, 0
    ];
    for vk in non_printable {
        for m in [plain(), shift, caps] {
            assert_eq!(passthrough_ascii(vk, m), None, "non-printable vk {vk:#x}");
        }
    }
}

#[test]
fn is_typing_key_matches_printable_and_space_and_rejects_shortcuts_and_nav() {
    let plain = plain();
    let shift = Mods { shift: true, ..plain };
    let caps = Mods { caps: true, ..plain };
    let ctrl = Mods { ctrl: true, ..plain };
    let alt = Mods { alt: true, ..plain };
    let win = Mods { win: true, ..plain };

    assert!(is_typing_key(0x41, plain));
    assert!(is_typing_key(0x41, shift));
    assert!(is_typing_key(0x31, plain));
    assert!(is_typing_key(0xBA, plain));
    assert!(is_typing_key(0x20, plain));
    assert!(is_typing_key(0x20, caps));

    assert!(!is_typing_key(0x41, caps));
    assert!(!is_typing_key(0x41, ctrl));
    assert!(!is_typing_key(0x41, alt));
    assert!(!is_typing_key(0x41, win));
    assert!(!is_typing_key(0x20, ctrl));
    assert!(!is_typing_key(0x0D, plain));
    assert!(!is_typing_key(0x1B, plain));
    assert!(!is_typing_key(0x08, plain));
    assert!(!is_typing_key(0x25, plain));
    assert!(!is_typing_key(0x70, plain));
}

#[test]
fn may_eat_ctrl_shift_punct_matches_both_schemes_and_layouts() {
    let cs = Mods { ctrl: true, shift: true, ..plain() };
    let active_vks = [
        0x31u32, // '1' -> ！
        0xBF,    // '/' -> ？
        0xBA,    // ';' -> ：
        0xDB,    // '[' -> ｛
        0xDD,    // ']' -> ｝
    ];
    let inactive_vks = [
        0x30u32, 0x32, 0x39, 0x41, // '0', '2', '9', 'a'
        0xBC, 0xBE, 0xDE, 0xDC, 0xBD, 0xBB, 0xC0, // ',', '.', '\'', '\\', '-', '=', '`'
    ];
    for layout in [0u8, 1, 2, 3] {
        let ms_cfg = ClientConfig { key_scheme: 1, layout, ..ClientConfig::default() };
        let mac_cfg = ClientConfig { key_scheme: 0, layout, ..ClientConfig::default() };
        let mac_cp_cfg = ClientConfig { key_scheme: 0, layout, ctrl_punct: true, ..ClientConfig::default() };
        for vk in active_vks {
            let k = map_key(vk, cs, false).expect("active Ctrl+Shift key maps");
            assert!(may_eat(&ms_cfg, false, false, k), "scheme 1 layout {layout} vk {vk:#x}");
            assert!(!may_eat(&mac_cfg, false, false, k), "scheme 0 layout {layout} vk {vk:#x}");
            assert!(may_eat(&mac_cp_cfg, false, false, k), "scheme 0 ctrl_punct=true layout {layout} vk {vk:#x}");
            assert!(may_eat_either(k), "may_eat_either vk {vk:#x}");
        }
        for vk in inactive_vks {
            let k = map_key(vk, cs, false).expect("inactive Ctrl+Shift key maps");
            assert!(!may_eat(&ms_cfg, false, false, k), "scheme 1 layout {layout} inactive vk {vk:#x}");
            assert!(!may_eat(&mac_cfg, false, false, k), "scheme 0 layout {layout} inactive vk {vk:#x}");
            assert!(
                !may_eat(&mac_cp_cfg, false, false, k),
                "scheme 0 ctrl_punct=true layout {layout} inactive vk {vk:#x}"
            );
            assert!(!may_eat_either(k), "may_eat_either inactive vk {vk:#x}");
        }
    }
}

#[test]
fn may_eat_ctrl_punct_matches_both_schemes_and_layouts() {
    let ctrl = Mods { ctrl: true, ..plain() };
    let ctrl_punct_vks = [
        0xBCu32, // ',' -> ，
        0xBE,    // '.' -> 。
        0xBA,    // ';' -> ；
        0xDE,    // '\'' -> 、
        0xDB,    // '[' -> 【
        0xDD,    // ']' -> 】
    ];
    let backslash_vk = 0xDCu32; // '\\' -> 、 (scheme 0 rule 2)
    let inactive_vks = [0x31u32, 0x41, 0xBF, 0xBD, 0xBB, 0xC0];
    for layout in [0u8, 1, 2, 3] {
        let ms_cfg = ClientConfig { key_scheme: 1, layout, ctrl_punct: false, ..ClientConfig::default() };
        let mac_off = ClientConfig { key_scheme: 0, layout, ctrl_punct: false, ..ClientConfig::default() };
        let mac_on = ClientConfig { key_scheme: 0, layout, ctrl_punct: true, ..ClientConfig::default() };
        for vk in ctrl_punct_vks {
            let k = map_key(vk, ctrl, false).expect("Ctrl+punct key maps");
            assert!(may_eat(&ms_cfg, false, false, k), "scheme 1 layout {layout} vk {vk:#x}");
            assert!(!may_eat(&mac_off, false, false, k), "scheme 0 off layout {layout} vk {vk:#x}");
            assert!(may_eat(&mac_on, false, false, k), "scheme 0 on layout {layout} vk {vk:#x}");
            assert!(may_eat_either(k), "may_eat_either vk {vk:#x}");
        }
        let k_bs = map_key(backslash_vk, ctrl, false).expect("Ctrl+\\ maps");
        assert!(!may_eat(&ms_cfg, false, false, k_bs), "scheme 1 refuses Ctrl+\\");
        assert!(may_eat(&mac_off, false, false, k_bs), "scheme 0 off keeps Ctrl+\\");
        assert!(may_eat(&mac_on, false, false, k_bs), "scheme 0 on keeps Ctrl+\\");
        assert!(may_eat_either(k_bs), "may_eat_either keeps Ctrl+\\");
        for vk in inactive_vks {
            let k = map_key(vk, ctrl, false).expect("inactive Ctrl key maps");
            assert!(!may_eat(&ms_cfg, false, false, k));
            assert!(!may_eat(&mac_off, false, false, k));
            assert!(!may_eat(&mac_on, false, false, k));
            assert!(!may_eat_either(k));
        }
    }
}

#[test]
fn may_eat_backtick_leader_in_flypy_and_pinyin() {
    let p = plain();
    let bt = map_key(0xC0, p, false).expect("plain backtick maps");
    for layout in [2u8, 3] {
        for key_scheme in [0u8, 1] {
            let cfg = ClientConfig { key_scheme, layout, ..ClientConfig::default() };
            assert!(may_eat(&cfg, false, false, bt), "layout {layout} scheme {key_scheme} must eat empty plain `");
        }
        let ms_cfg = ClientConfig { key_scheme: 1, layout, ..ClientConfig::default() };
        let mac_cfg = ClientConfig { key_scheme: 0, layout, ..ClientConfig::default() };
        for vk in [0xDBu32, 0xDD, 0xDC, 0xDE] {
            let k = map_key(vk, p, false).expect("plain symbol maps");
            assert!(!may_eat(&ms_cfg, false, false, k), "layout {layout} scheme 1 refuses empty vk {vk:#x}");
            assert!(may_eat(&mac_cfg, false, false, k), "layout {layout} scheme 0 eats empty vk {vk:#x}");
        }
    }
}

#[test]
fn simplified_hotkey_matches_ctrl_alt_g_and_ignores_caps() {
    let p = plain();
    assert_eq!(VK_G, 0x47);
    assert!(is_simplified_hotkey(VK_G, Mods { ctrl: true, alt: true, ..p }));
    assert!(is_simplified_hotkey(VK_G, Mods { ctrl: true, alt: true, caps: true, ..p }));

    // Extra Shift or Win must NOT match.
    assert!(!is_simplified_hotkey(VK_G, Mods { ctrl: true, alt: true, shift: true, ..p }));
    assert!(!is_simplified_hotkey(VK_G, Mods { ctrl: true, alt: true, win: true, ..p }));
    assert!(!is_simplified_hotkey(VK_G, Mods { ctrl: true, alt: true, shift: true, win: true, ..p }));

    // Missing Ctrl or Alt must NOT match.
    assert!(!is_simplified_hotkey(VK_G, p));
    assert!(!is_simplified_hotkey(VK_G, Mods { ctrl: true, ..p }));
    assert!(!is_simplified_hotkey(VK_G, Mods { alt: true, ..p }));
    assert!(!is_simplified_hotkey(VK_G, Mods { shift: true, ..p }));
    assert!(!is_simplified_hotkey(VK_G, Mods { win: true, ..p }));
    assert!(!is_simplified_hotkey(VK_G, Mods { caps: true, ..p }));

    // Non-G keys with Ctrl+Alt must NOT match.
    let ctrl_alt = Mods { ctrl: true, alt: true, ..p };
    for vk in [0x00u32, 0x20, 0x41, 0x46, 0x48, 0x5A, 0x31, 0xBA] {
        assert!(!is_simplified_hotkey(vk, ctrl_alt), "non-G vk {vk:#x}");
    }
}

#[test]
fn is_ctrl_or_alt_vk_matches_exactly_six_modifier_vks() {
    for vk in [0x11u32, 0xA2, 0xA3, 0x12, 0xA4, 0xA5] {
        assert!(is_ctrl_or_alt_vk(vk), "expected Ctrl/Alt vk {vk:#x}");
    }
    for vk in [0x00u32, 0x10, 0xA0, 0xA1, 0x14, 0x20, 0x47, 0x5B, 0x5C, 0x70] {
        assert!(!is_ctrl_or_alt_vk(vk), "unexpected non-Ctrl/Alt vk {vk:#x}");
    }
}
