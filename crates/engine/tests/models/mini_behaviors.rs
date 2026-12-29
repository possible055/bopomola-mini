use super::{Engine, Key, KeyKind, Layout, ResetMode, lex_dir, lm_dir};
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

        let (c, p) = press_keys(&mut e, &[Key::ch('h', MOD_SHIFT), Key::ch('i', 0), Key::ch(',', MOD_CONTROL)]);
        assert_eq!((c.as_str(), p.as_str()), ("", "Hi，"), "ctrl punct Hi, (raw={raw})");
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

#[test]
fn tab_previews_zhuyin_prediction_keeps_menu_and_chains_on_enter() {
    let mut e = engine_ms_lm(true, false);

    let passive = e.key(Key::ch('y', 0)).expect("type ㄗ");
    assert_eq!(passive.preedit, "ㄗ");
    assert_eq!(passive.selected, None);
    assert!(passive.candidates.len() >= 2, "expected predictions for ㄗ");
    let c0 = passive.candidates[0].clone();
    let c1 = passive.candidates[1].clone();

    let t0 = e.key(Key::new(KeyKind::Tab)).expect("Tab 0");
    assert_eq!((t0.preedit.as_str(), t0.selected), (c0.as_str(), Some(0)));
    assert_eq!(t0.candidates, passive.candidates);

    for direction in [KeyKind::Up, KeyKind::Down] {
        assert!(e.key(Key::new(direction)).unwrap() == t0, "horizontal arrows must not accept a preview");
    }
    assert!(e.set_english(false).unwrap() == passive);
    e.set_english(true).unwrap();
    assert!(e.key(Key::new(KeyKind::Tab)).unwrap() == t0);

    let t1 = e.key(Key::new(KeyKind::Tab)).expect("Tab 1");
    assert_eq!((t1.preedit.as_str(), t1.selected), (c1.as_str(), Some(1)));
    assert_eq!(t1.candidates, passive.candidates);

    let prev = e.key(Key { kind: KeyKind::Tab, ch: '\0', modifiers: MOD_SHIFT }).expect("Shift+Tab to 0");
    assert_eq!((prev.preedit.as_str(), prev.selected), (c0.as_str(), Some(0)));

    let cancelled = e.key(Key::new(KeyKind::Backspace)).expect("Backspace cancels preview");
    assert_eq!((cancelled.preedit.as_str(), cancelled.selected), ("ㄗ", None));
    assert_eq!(cancelled.candidates, passive.candidates);

    let _ = e.key(Key::new(KeyKind::Tab)).expect("re-enter Tab 0");
    let confirmed = e.key(Key::new(KeyKind::Enter)).expect("Enter confirms in composition");
    assert_eq!(confirmed.commit, "");
    assert_eq!(confirmed.preedit, c0);
    assert_eq!(confirmed.selected, None);
    assert!(!confirmed.candidates.is_empty(), "Enter must trigger next-word chain predictions");

    let chain0 = confirmed.candidates[0].clone();
    let chain_tab = e.key(Key::new(KeyKind::Tab)).expect("Tab on chain row");
    assert_eq!(chain_tab.selected, Some(0));
    assert_eq!(chain_tab.preedit, format!("{c0}{chain0}"));

    let cont = e.key(Key::ch('2', 0)).expect("digit 2 picks second chain item directly");
    let chain1 = confirmed.candidates[1].clone();
    assert_eq!(cont.selected, None);
    assert_eq!(cont.preedit, format!("{c0}{chain1}"));
    e.reset(ResetMode::Discard);

    let p_syl = e.key(Key::ch('y', 0)).expect("type ㄗ");
    let first = p_syl.candidates[0].clone();
    let _ = e.key(Key::new(KeyKind::Tab)).expect("Tab preview first");
    let next = e.key(Key::ch('f', 0)).expect("type ㄑ directly after Tab preview");
    assert_eq!(next.selected, None);
    assert_eq!(next.preedit, format!("{first}ㄑ"));

    e.reset(ResetMode::Discard);
    e.key(Key::ch('c', 0)).unwrap();
    let with_english = e.key(Key::ch('j', 0)).unwrap().candidates;
    assert_eq!(with_english[0], "cj");
    assert!(with_english.len() > 1, "expected Chinese predictions behind the English item");
    e.reset(ResetMode::Discard);
    e.set_pred_async(true);
    e.key(Key::ch('c', 0)).unwrap();
    let owed = e.key(Key::ch('j', 0)).unwrap();
    assert!(e.pred_pending());
    assert_eq!(owed.candidates, Vec::<String>::new(), "English must wait for the Chinese predictions");
    let result = e.take_pred_job().unwrap().run();
    assert_eq!(e.apply_pred_job(result).unwrap().unwrap().candidates, with_english);
    e.set_pred_async(false);

    e.reset(ResetMode::Discard);
    e.set_space_behavior(1).unwrap();
    e.key(Key::ch('y', 0)).unwrap();
    e.key(Key::new(KeyKind::Tab)).unwrap();
    let space = e.key(Key::new(KeyKind::Space)).unwrap();
    assert!(space == confirmed, "Space on a preview should pick and chain, not send a trailing space");
    assert_eq!(e.key(Key::new(KeyKind::Enter)).unwrap().commit, c0);
}
