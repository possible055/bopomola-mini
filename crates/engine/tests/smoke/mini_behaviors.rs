use bopomola_engine::engine::{Engine, Key, KeyKind, Layout, MAX_SYLLABLES, MOD_SHIFT, ResetMode};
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
fn space_after_english_ending_in_zhuyin_punctuation_key_types_a_space() {
    let mut e = engine_ms_raw_tiny();
    e.set_english_overwrite(false).expect("overwrite off");
    for typed in ["Hi,", "Hi.", "Hi;", "Hi/", "Hi-", "hello,"] {
        type_mixed_case(&mut e, typed);
        let out = e.key(Key::new(KeyKind::Space)).expect("Space");
        assert_eq!((out.commit.as_str(), out.preedit), ("", format!("{typed} ")), "one Space after {typed:?}");
        let out = e.key(Key::new(KeyKind::Backspace)).expect("Backspace");
        assert_eq!(out.preedit, typed, "Backspace takes only the space after {typed:?}");
        e.reset(ResetMode::Discard);
    }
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
            assert_eq!(out_tab.preedit, "ai", "Tab should immediately preview first candidate in preedit");
            assert_eq!(out_tab.candidates, out_ai.candidates, "Tab should keep prediction menu open");

            let changed = e.set_candidate_length_cap(true).unwrap();
            assert!(changed == out_ai, "a setting change should leave only the passive row");
            e.set_candidate_length_cap(false).unwrap();
            assert!(e.key(Key::new(KeyKind::Tab)).unwrap() == out_tab);

            for cancel in [
                vec![Key::new(KeyKind::Backspace)],
                vec![Key::new(KeyKind::Esc)],
                vec![Key { kind: KeyKind::Tab, ch: '\0', modifiers: MOD_SHIFT }],
            ] {
                let mut reverted = out_tab.clone();
                for k in cancel {
                    reverted = e.key(k).expect("cancel preview");
                }
                assert_eq!(reverted.selected, None, "cancel should exit active prediction selection");
                assert_eq!(reverted.preedit, out_ai.preedit, "cancel should restore pre-Tab preedit");
                assert_eq!(reverted.candidates, out_ai.candidates, "cancel should keep passive row");
                let again = e.key(Key::new(KeyKind::Tab)).expect("re-enter Tab");
                assert_eq!((again.preedit.as_str(), again.selected), ("ai", Some(0)));
            }

            let out_enter = e.key(Key::new(KeyKind::Enter)).expect("Enter");
            assert!(out_enter.handled);
            assert_eq!(out_enter.preedit, "ai", "Enter should fix lowercase English token in preedit");
            assert!(out_enter.commit.is_empty(), "fixing token should keep composition open");
            assert!(out_enter.candidates.is_empty());

            e.reset(ResetMode::Discard);

            let _ = e.key(Key::ch('a', 0)).expect("type a");
            let _ = e.key(Key::ch('i', 0)).expect("type i");
            let _ = e.key(Key::new(KeyKind::Tab)).expect("Tab preview ai");
            let out_cont = e.key(Key::ch('s', 0)).expect("direct follow-up Zhuyin key");
            assert_eq!(out_cont.selected, None, "follow-up key should accept preview and close menu");
            assert_eq!(out_cont.preedit, "ais", "follow-up key should continue after previewed token");

            e.reset(ResetMode::Discard);
        }

        super::type_str(e, "ai");
        e.key(Key::new(KeyKind::Tab)).unwrap();
        let disabled = e.set_english(false).unwrap();
        assert!(disabled.selected.is_none() && disabled.candidates.is_empty());
        e.set_english(true).unwrap();

        let lex_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon");
        let mut fly = Engine::new(&lex_dir, Layout::Flypy).expect("load flypy engine");
        fly.set_english(true).expect("flypy english on");
        fly.set_prediction(true).expect("flypy prediction on");
        type_mixed_case(&mut fly, "Goo");
        let passive = fly.key(Key::ch('d', 0)).expect("type d");
        assert!(passive.candidates.len() >= 2, "expected >=2 English completions for Good...");
        assert_eq!(passive.selected, None);
        let c0 = passive.candidates[0].clone();
        let c1 = passive.candidates[1].clone();

        let t0 = fly.key(Key::new(KeyKind::Tab)).expect("Flypy Tab 0");
        assert_eq!((t0.preedit.as_str(), t0.selected), (c0.as_str(), Some(0)));
        assert_eq!(t0.candidates, passive.candidates);

        let t1 = fly.key(Key::new(KeyKind::Tab)).expect("Flypy Tab 1");
        assert_eq!((t1.preedit.as_str(), t1.selected), (c1.as_str(), Some(1)));
        assert!(fly.key(Key::keypad('+', MOD_SHIFT)).unwrap() == t1, "Shift+Keypad must preserve the preview");

        let back0 = fly.key(Key { kind: KeyKind::Tab, ch: '\0', modifiers: MOD_SHIFT }).expect("Flypy Shift+Tab to 0");
        assert_eq!((back0.preedit.as_str(), back0.selected), (c0.as_str(), Some(0)));

        let bs = fly.key(Key::new(KeyKind::Backspace)).expect("Flypy Backspace cancels preview");
        assert_eq!((bs.preedit.as_str(), bs.selected), ("Good", None));
        assert_eq!(bs.candidates, passive.candidates);

        let _ = fly.key(Key::new(KeyKind::Tab)).expect("Flypy Tab again");
        let w = fly.key(Key::ch('w', 0)).expect("Flypy direct follow-up Shuangpin w");
        let wo = fly.key(Key::ch('o', 0)).expect("Flypy direct follow-up Shuangpin o");
        assert_eq!(w.preedit, format!("{c0}w"));
        assert_ne!(w.candidates, passive.candidates);
        assert!(wo.preedit.starts_with(&c0) && wo.preedit.chars().count() > c0.chars().count());

        fly.reset(ResetMode::Discard);
        let prefix = super::type_str(&mut fly, "ni").preedit;
        type_mixed_case(&mut fly, "Good");
        let preview = fly.key(Key::new(KeyKind::Down)).unwrap();
        assert_eq!(preview.preedit, format!("{prefix}{c0}"));
        assert_eq!(preview.active_span_utf16_start, prefix.encode_utf16().count() as u32);
        assert_eq!(preview.active_span_utf16_len, c0.encode_utf16().count() as u32);
        assert!(fly.key(Key::new(KeyKind::Down)).unwrap() == preview);
        assert_eq!(fly.reset(ResetMode::Commit).commit, preview.preedit);
    });
}

#[test]
fn mixed_prediction_splits_at_the_same_limit_when_typing_through_preview() {
    let mut e = Engine::with_lexicon(super::tiny_lex(), Layout::Standard);
    e.set_english(true).unwrap();
    e.set_english_complete(false);
    assert!(e.set_mixed_words("k\tㄋㄧˇ\tK你\t1"));
    let prefix = "，".repeat(MAX_SYLLABLES - 1);
    for explicit in [true, false] {
        for _ in 1..MAX_SYLLABLES {
            e.key(Key::ch(',', MOD_SHIFT)).unwrap();
        }
        e.key(Key::ch('k', MOD_SHIFT)).unwrap();
        let tab = e.key(Key::new(KeyKind::Tab)).unwrap();
        assert!(tab.commit.is_empty() && tab.preedit == format!("{prefix}K你"));
        let mut commit = String::new();
        if explicit {
            commit = e.key(Key::new(KeyKind::Enter)).unwrap().commit;
        }
        let next = e.key(Key::ch('s', 0)).unwrap();
        commit.push_str(&next.commit);
        assert_eq!(commit, format!("{prefix}K"));
        assert_eq!(next.preedit, "你ㄋ");
        e.reset(ResetMode::Discard);
    }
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
