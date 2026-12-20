//! Regression tests for BopoMola Mini behavioral changes.
use bopomola_engine::engine::{Engine, Key, KeyKind, Layout};
use std::path::Path;

fn engine_ms_raw() -> Engine {
    let lex_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon");
    let mut e = Engine::new(&lex_dir, Layout::Standard).expect("load engine");
    e.set_key_scheme(1).expect("MS Zhuyin key scheme");
    e.set_english(true).expect("english mixed on");
    e.set_english_raw_preedit(true).expect("raw preedit on");
    e
}

#[test]
fn enter_commits_unfinished_syllable_directly_without_12m() {
    for (keys, want) in [("1", "1"), (",", ","), ("su", "su")] {
        let mut e = engine_ms_raw();
        for ch in keys.chars() {
            let _ = e.key(Key::ch(ch, 0)).expect("type key");
        }
        let out = e.key(Key::new(KeyKind::Enter)).expect("Enter");
        assert!(out.handled, "Enter handled for {keys:?}");
        assert_eq!(out.commit, want, "Enter commits raw unfinished {keys:?}");
        assert!(out.preedit.is_empty(), "composition cleared after Enter for {keys:?}");
    }
}

#[test]
fn enter_commits_sentence_with_trailing_unfinished_syllable() {
    let mut e = engine_ms_raw();
    // 你 (su3) + trailing unfinished `1`
    for k in [Key::ch('s', 0), Key::ch('u', 0), Key::ch('3', 0), Key::ch('1', 0)] {
        let _ = e.key(k).expect("type key");
    }
    let out = e.key(Key::new(KeyKind::Enter)).expect("Enter");
    assert!(out.handled);
    assert!(out.commit.ends_with('1'), "commit should end with trailing raw '1', got {:?}", out.commit);
    assert!(out.preedit.is_empty());
}

#[test]
fn pending_exact_lowercase_english_at_top_tab_then_enter_fixes_token() {
    let mut e = engine_ms_raw();
    assert!(e.auto_table_loaded(), "english.tsv should load from data/lexicon");

    let out_a = e.key(Key::ch('a', 0)).expect("type a");
    assert!(!out_a.candidates.iter().any(|c| c == "a"), "single letter should not add English candidate");

    let out_ai = e.key(Key::ch('i', 0)).expect("type i");
    assert_eq!(out_ai.candidates.first().map(String::as_str), Some("ai"), "exact lowercase English should sit at top");
    assert_eq!(out_ai.selected, None);

    let out_tab = e.key(Key::new(KeyKind::Tab)).expect("Tab");
    assert_eq!(out_tab.selected, Some(0), "Tab should select first candidate");
    assert_eq!(out_tab.candidates.first().map(String::as_str), Some("ai"));

    let out_enter = e.key(Key::new(KeyKind::Enter)).expect("Enter");
    assert!(out_enter.handled);
    assert_eq!(out_enter.preedit, "ai", "Enter should fix lowercase English token in preedit");
    assert!(out_enter.commit.is_empty(), "fixing token should keep composition open");
    assert!(out_enter.candidates.is_empty());
}

#[test]
fn pending_exact_english_does_not_steal_space_or_tone_close() {
    let mut e = engine_ms_raw();
    assert!(e.auto_table_loaded());
    let _ = e.key(Key::ch('a', 0)).expect("type a");
    let out_ai = e.key(Key::ch('i', 0)).expect("type i");
    assert_eq!(out_ai.candidates.first().map(String::as_str), Some("ai"));

    let out_space = e.key(Key::new(KeyKind::Space)).expect("Space");
    assert!(out_space.handled);
    assert_ne!(out_space.preedit, "ai", "Space without Tab must still close syllable as Chinese");
    assert!(
        out_space.preedit.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
        "expected Han output, got {:?}",
        out_space.preedit
    );
}

#[test]
fn finalized_english_preserves_exact_typed_casing() {
    for (keys, want) in
        [("google", "google"), ("docker", "docker"), ("chatgpt", "chatgpt"), ("macos", "macos"), ("api", "api")]
    {
        let mut e = engine_ms_raw();
        for ch in keys.chars() {
            let _ = e.key(Key::ch(ch, 0)).expect("type key");
        }
        let out_sp = e.key(Key::new(KeyKind::Space)).expect("Space");
        assert_eq!(out_sp.preedit, want, "Space must keep exact lowercase for {keys}");
        let out_ent = e.key(Key::new(KeyKind::Enter)).expect("Enter");
        assert_eq!(out_ent.commit, want, "Enter must commit exact lowercase for {keys}");
    }
}
