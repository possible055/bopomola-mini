use super::{lex_dir, lm_dir, Engine, Key, KeyKind, Layout, ResetMode};
use bopomola_engine::engine::{MOD_CONTROL, MOD_SHIFT};
use std::sync::OnceLock;

pub(super) fn shared_standard_lm() -> &'static bopomola_engine::engine::Shared {
    static SHARED: OnceLock<bopomola_engine::engine::Shared> = OnceLock::new();
    SHARED.get_or_init(|| {
        let mut e = Engine::new(&lex_dir(), Layout::Standard).expect("load lexicon");
        e.load_lm(&lm_dir().join("bigram.sjlm")).expect("load bigram.sjlm");
        e.share().expect("share engine parts")
    })
}

fn engine_ms_lm(english: bool, raw_preedit: bool) -> Engine {
    let mut e = Engine::new_shared(shared_standard_lm(), Layout::Standard, None).expect("new_shared");
    e.set_key_scheme(1).expect("MS Zhuyin key scheme");
    e.set_english(english).expect("set english");
    e.set_english_overwrite(false).expect("overwrite off");
    e.set_english_raw_preedit(raw_preedit).expect("set raw_preedit");
    e
}

fn press_keys(e: &mut Engine, keys: &[Key]) -> (String, String) {
    let mut committed = String::new();
    let mut preedit = String::new();
    for &k in keys {
        let o = e.key(k).expect("key");
        assert!(o.handled, "expected key to be handled");
        committed.push_str(&o.commit);
        preedit = o.preedit;
    }
    (committed, preedit)
}

#[test]
fn symbol_preserves_pending_keys_across_display_modes() {
    for raw in [false, true] {
        let mut e = engine_ms_lm(true, raw);

        let (c, p) = press_keys(&mut e, &[Key::ch('-', 0), Key::ch('.', MOD_SHIFT)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "->"), "-> (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('5', 0), Key::ch('0', 0), Key::ch('5', MOD_SHIFT)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "50%"), "50% (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('1', 0), Key::ch('8', 0), Key::ch(';', MOD_SHIFT)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "18:"), "18: (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch(',', 0), Key::ch('.', MOD_SHIFT)]);
        assert_eq!((c.as_str(), p.as_str()), ("", ",>"), ",> (raw={raw})");
        e.reset(ResetMode::Discard);

        press_keys(&mut e, &[Key::ch('i', 0), Key::ch('p', MOD_SHIFT)]);
        super::type_keys(&mut e, "hone");
        let o = e.key(Key::new(KeyKind::Enter)).expect("Enter");
        assert_eq!(o.commit, "iPhone", "iPhone (raw={raw})");
        assert!(o.preedit.is_empty());

        let (c, p) = press_keys(&mut e, &[Key::ch('s', 0), Key::ch('u', 0), Key::ch('/', MOD_SHIFT)]);
        if raw {
            assert_eq!((c.as_str(), p.as_str()), ("", "su?"), "su? (raw=true)");
        } else {
            assert_eq!((c.as_str(), p.as_str()), ("?", ""), "su? (raw=false)");
        }
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('a', 0), Key::ch('.', MOD_SHIFT), Key::ch('b', 0)]);
        if raw {
            assert_eq!((c.as_str(), p.as_str()), ("", "a>b"), "a>b (raw=true)");
        } else {
            assert_eq!((c.as_str(), p.as_str()), (">", "ㄖ"), "a>b (raw=false)");
        }
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(
            &mut e,
            &[Key::ch('j', 0), Key::ch('i', 0), Key::ch('3', 0), Key::ch('8', 0), Key::ch('=', MOD_SHIFT)],
        );
        assert_eq!((c.as_str(), p.as_str()), ("", "我8+"), "mid 8+ (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('5', 0), Key::keypad('+', 0)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "5+"), "keypad 5+ (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch(',', 0), Key::keypad('+', 0)]);
        assert_eq!((c.as_str(), p.as_str()), ("", ",+"), "keypad ,+ (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('s', 0), Key::ch('u', 0), Key::keypad('+', 0)]);
        if raw {
            assert_eq!((c.as_str(), p.as_str()), ("", "su+"), "keypad su+ (raw=true)");
        } else {
            assert_eq!((c.as_str(), p.as_str()), ("+", ""), "keypad su+ (raw=false)");
        }
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('5', 0), Key::ch(',', MOD_CONTROL)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "5，"), "ctrl punct 5, (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch(',', 0), Key::ch(',', MOD_CONTROL)]);
        assert_eq!((c.as_str(), p.as_str()), ("", ",，"), "ctrl punct ,, (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('s', 0), Key::ch('u', 0), Key::ch(',', MOD_CONTROL)]);
        assert_eq!(c, "");
        assert_eq!(p, if raw { "su，" } else { "，" }, "ctrl punct su, (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('1', 0), Key::ch('`', 0)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "1`"), "backtick 1` (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch(',', 0), Key::ch('`', 0)]);
        assert_eq!((c.as_str(), p.as_str()), ("", ",`"), "backtick ,` (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('s', 0), Key::ch('u', 0), Key::ch('`', 0)]);
        assert_eq!(c, "");
        assert_eq!(p, if raw { "su`" } else { "`" }, "backtick su` (raw={raw})");
        e.reset(ResetMode::Discard);
    }
}

#[test]
fn backspace_after_symbol_restores_pending_and_digit_run() {
    let mut e_raw = engine_ms_lm(true, true);
    let (c, p) = press_keys(
        &mut e_raw,
        &[Key::ch('s', 0), Key::ch('u', 0), Key::ch('/', MOD_SHIFT), Key::new(KeyKind::Backspace), Key::ch('3', 0)],
    );
    assert_eq!((c.as_str(), p.as_str()), ("", "你"), "su?⌫3 restores Zhuyin");
    e_raw.reset(ResetMode::Discard);

    let mut after_close = |undo: bool| {
        e_raw.reset(ResetMode::Discard);
        press_keys(&mut e_raw, &[Key::ch('8', 0), Key::ch('a', 0)]);
        if undo {
            press_keys(&mut e_raw, &[Key::ch('/', MOD_SHIFT), Key::new(KeyKind::Backspace)]);
        }
        let close = e_raw.key(Key::ch('3', 0)).unwrap();
        let enter = e_raw.key(Key::new(KeyKind::Enter)).unwrap();
        (close, enter)
    };
    assert!(after_close(true) == after_close(false), "undo must restore digits eligible to rejoin the syllable");

    let (c, p) = press_keys(
        &mut e_raw,
        &[
            Key::ch('s', 0),
            Key::ch('u', 0),
            Key::ch('/', MOD_SHIFT),
            Key::ch('1', MOD_SHIFT),
            Key::new(KeyKind::Backspace),
            Key::new(KeyKind::Backspace),
        ],
    );
    assert_eq!((c.as_str(), p.as_str()), ("", "su"));
    let after_tone = e_raw.key(Key::ch('3', 0)).expect("3 after su");
    assert_eq!(after_tone.preedit, "su3", "su must remain English token after intervening key");
    e_raw.reset(ResetMode::Discard);

    for raw in [false, true] {
        let mut e = engine_ms_lm(true, raw);

        for len in [30, 31] {
            let prefix = Key::ch(',', MOD_CONTROL);
            press_keys(&mut e, &vec![prefix; len]);
            let (sent, _) = press_keys(&mut e, &[Key::ch('5', 0), Key::ch('5', MOD_SHIFT)]);
            assert_eq!(sent, "，".repeat(len - 29));
            let (sent, text) = press_keys(
                &mut e,
                &[Key::new(KeyKind::Backspace), Key::ch('j', 0), Key::ch('/', 0), Key::new(KeyKind::Space)],
            );
            assert!(sent.is_empty());
            assert_eq!(text, format!("{}中", "，".repeat(29)));
            e.reset(ResetMode::Discard);
        }

        for sym in [Key::ch('5', MOD_SHIFT), Key::keypad('+', 0), Key::ch(',', MOD_CONTROL)] {
            let (c, p) = press_keys(
                &mut e,
                &[
                    Key::ch('5', 0),
                    sym,
                    Key::new(KeyKind::Backspace),
                    Key::ch('j', 0),
                    Key::ch('/', 0),
                    Key::new(KeyKind::Space),
                ],
            );
            assert_eq!((c.as_str(), p.as_str()), ("", "中"), "5+<sym>⌫j/Space restores digit run (raw={raw})");
            e.reset(ResetMode::Discard);
        }

        let (c, p) = press_keys(
            &mut e,
            &[Key::ch(',', 0), Key::ch('.', MOD_SHIFT), Key::new(KeyKind::Backspace), Key::ch('4', 0)],
        );
        assert_eq!((c.as_str(), p.as_str()), ("", "誒"), ",>⌫4 restores pending Zhuyin (raw={raw})");
        e.reset(ResetMode::Discard);

        let (c, p) = press_keys(&mut e, &[Key::ch('1', 0), Key::ch('`', 0), Key::new(KeyKind::Backspace)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "1"), "backtick Backspace keeps digit without restoring drun");
        e.reset(ResetMode::Discard);
    }
}

#[test]
fn symbol_still_drops_pending_when_mixed_english_disabled() {
    let mut e = engine_ms_lm(false, false);

    let (c, p) = press_keys(&mut e, &[Key::ch('-', 0), Key::ch('.', MOD_SHIFT)]);
    assert_eq!((c.as_str(), p.as_str()), (">", ""));
    e.reset(ResetMode::Discard);

    let (c, p) = press_keys(&mut e, &[Key::ch('i', 0), Key::ch('p', MOD_SHIFT)]);
    assert_eq!((c.as_str(), p.as_str()), ("P", ""));
    e.reset(ResetMode::Discard);
}
