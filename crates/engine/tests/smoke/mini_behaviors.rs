use bopomola_engine::engine::{Engine, Key, KeyKind, Layout, ResetMode, MOD_SHIFT};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

fn engine_ms_raw_tiny() -> Engine {
    let mut e = Engine::with_lexicon(super::tiny_lex(), Layout::Standard);
    e.set_key_scheme(1).expect("MS Zhuyin key scheme");
    e.set_english(true).expect("english mixed on");
    e.set_english_raw_preedit(true).expect("raw preedit on");
    e
}

fn with_engine_ms_raw(f: impl FnOnce(&mut Engine)) {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    let mutex = ENGINE.get_or_init(|| {
        let lex_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon");
        let mut e = Engine::new(&lex_dir, Layout::Standard).expect("load engine");
        e.set_key_scheme(1).expect("MS Zhuyin key scheme");
        e.set_english(true).expect("english mixed on");
        e.set_english_raw_preedit(true).expect("raw preedit on");
        Mutex::new(e)
    });
    let mut e = mutex.lock().unwrap_or_else(|p| p.into_inner());
    e.reset(ResetMode::Discard);
    e.set_prediction(true).expect("reset prediction");
    f(&mut e);
    e.reset(ResetMode::Discard);
}

fn type_mixed_case(e: &mut Engine, text: &str) {
    for ch in text.chars() {
        let mods = if ch.is_ascii_uppercase() { MOD_SHIFT } else { 0 };
        let _ = e.key(Key::ch(ch.to_ascii_lowercase(), mods)).expect("type key");
    }
}

#[test]
fn enter_commits_unfinished_syllable_directly_without_12m() {
    let mut e = engine_ms_raw_tiny();
    for (keys, want) in [("1", "1"), (",", ","), ("su", "su")] {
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
    let mut e = engine_ms_raw_tiny();
    let mut before = String::new();
    for k in [Key::ch('s', 0), Key::ch('u', 0), Key::ch('3', 0), Key::ch('1', 0)] {
        before = e.key(k).expect("type key").preedit;
    }
    assert_eq!(before, "你1");
    let out = e.key(Key::new(KeyKind::Enter)).expect("Enter");
    assert!(out.handled);
    assert_eq!(out.commit, before);
    assert!(out.preedit.is_empty());
}

#[test]
fn pending_exact_lowercase_english_at_top_tab_then_enter_fixes_token() {
    with_engine_ms_raw(|e| {
        assert!(e.auto_table_loaded(), "english.tsv should load from data/lexicon");

        for prediction in [true, false] {
            e.set_prediction(prediction).expect("toggle prediction");

            let out_a = e.key(Key::ch('a', 0)).expect("type a");
            assert!(
                !out_a.candidates.iter().any(|c| c == "a"),
                "single letter should not add English candidate (prediction={prediction})"
            );

            let out_ai = e.key(Key::ch('i', 0)).expect("type i");
            assert_eq!(
                out_ai.candidates.first().map(String::as_str),
                Some("ai"),
                "exact lowercase English should sit at top (prediction={prediction})"
            );
            assert_eq!(out_ai.selected, None);

            let out_tab = e.key(Key::new(KeyKind::Tab)).expect("Tab");
            assert_eq!(out_tab.selected, Some(0), "Tab should select first candidate");
            assert_eq!(out_tab.candidates.first().map(String::as_str), Some("ai"));

            let out_enter = e.key(Key::new(KeyKind::Enter)).expect("Enter");
            assert!(out_enter.handled);
            assert_eq!(out_enter.preedit, "ai", "Enter should fix lowercase English token in preedit");
            assert!(out_enter.commit.is_empty(), "fixing token should keep composition open");
            assert!(out_enter.candidates.is_empty());

            e.reset(ResetMode::Discard);
        }
    });
}

#[test]
fn pending_exact_english_does_not_steal_space_or_tone_close() {
    with_engine_ms_raw(|e| {
        assert!(e.auto_table_loaded());

        for close in [Key::new(KeyKind::Space), Key::ch('3', 0)] {
            let _ = e.key(Key::ch('a', 0)).expect("type a");
            let out_ai = e.key(Key::ch('i', 0)).expect("type i");
            assert_eq!(out_ai.candidates.first().map(String::as_str), Some("ai"));

            let out = e.key(close).expect("close syllable");
            assert!(out.handled);
            assert_ne!(out.preedit, "ai", "closing key without Tab must stay Chinese");
            assert!(
                out.preedit.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
                "expected Han output, got {:?}",
                out.preedit
            );
            e.reset(ResetMode::Discard);
        }
    });
}

#[test]
fn finalized_english_preserves_exact_typed_casing() {
    with_engine_ms_raw(|e| {
        assert!(e.auto_table_loaded());

        for typed in ["google", "MacOS", "API"] {
            type_mixed_case(e, typed);
            let out_sp = e.key(Key::new(KeyKind::Space)).expect("Space");
            assert_eq!(out_sp.preedit, typed, "Space must keep exact casing for {typed}");

            if typed == "google" {
                let cands = e.key(Key::new(KeyKind::Down)).expect("open candidates");
                assert!(cands.candidates.iter().any(|c| c == "Google"), "alternate casing Google must be selectable");
                assert!(cands.candidates.iter().any(|c| c == "GOOGLE"), "alternate casing GOOGLE must be selectable");
                let _ = e.key(Key::new(KeyKind::Esc)).expect("close candidates");
            }

            let out_ent = e.key(Key::new(KeyKind::Enter)).expect("Enter");
            assert_eq!(out_ent.commit, typed, "Enter must commit exact casing for {typed}");
            assert!(out_ent.preedit.is_empty());
            e.reset(ResetMode::Discard);
        }
    });
}
