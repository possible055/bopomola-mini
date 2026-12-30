mod mini_behaviors;

use bopomola_engine::Lexicon;
use bopomola_engine::api::{CandidateConfig, EnglishConfig, KeyConfig, LiveConfig, PunctConfig, ToleranceConfig};
use bopomola_engine::engine::{Engine, Key, KeyKind, Layout, MOD_CONTROL, MOD_SHIFT, Output, PACK_ALL, ResetMode};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::learn::{Learner, NEWWORD, Record};
use bopomola_engine::learn_store::{FILE, HEADER, LearnStore, MAX_BYTES, Opened, PREV, StoreError, TMP};
use bopomola_engine::lm::Profile;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn lex_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon")
}

fn packs_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/packs")
}

pub(crate) fn tiny_lex() -> Arc<Lexicon> {
    Arc::new(
        Lexicon::parse(
            "ㄋㄧˇ 你 -1.0\nㄋㄧˇ 擬 -2.5\nㄏㄠˇ 好 -1.0\nㄏㄠˇ 豪 -3.0\nㄋㄧˇ-ㄏㄠˇ 你好 -0.5\nㄊㄞˊ 台 -1.2\nㄅㄟˇ 北 -1.2\nㄊㄞˊ-ㄅㄟˇ 台北 -0.6\n",
        )
        .unwrap(),
    )
}

fn type_str(e: &mut Engine, keys: &str) -> Output {
    let mut last = None;
    for ch in keys.chars() {
        last = Some(e.key(Key::ch(ch, 0)).unwrap());
    }
    last.expect("non-empty keys")
}

fn default_live() -> LiveConfig {
    LiveConfig {
        keys: KeyConfig { key_scheme: 0, ..KeyConfig::default() },
        punct: PunctConfig { punct_layout: 0, half_punct_mask: 0 },
        candidates: CandidateConfig {
            vertical: false,
            forward: false,
            letters: false,
            prediction: true,
            abbreviation: false,
        },
        english: EnglishConfig {
            enabled: false,
            reversal_guard: true,
            key_order: true,
            overwrite: false,
            raw_preedit: false,
            lower_first: false,
        },
        tolerance: ToleranceConfig { fuzzy: 0, tone3_sandhi: true },
        shuangpin: ShuangpinScheme::builtin(0).unwrap(),
        user_words: Default::default(),
        rerank: None,
        demote_sensitive: true,
        profile: Profile::Chat,
    }
}

#[test]
fn core_composition_candidates_reset_and_scheme_validation() {
    let mut e = Engine::with_lexicon(tiny_lex(), Layout::Standard);
    // Reject removed Chewing scheme 2 and punct layout 2.
    assert!(e.set_key_scheme(2).unwrap().is_none());
    assert!(e.set_punct_layout(2).unwrap().is_none());
    assert!(e.set_key_scheme(1).unwrap().is_some());
    assert!(e.set_punct_layout(1).unwrap().is_some());
    assert!(e.set_punct_layout(3).unwrap().is_some());
    assert!(e.set_key_scheme(0).unwrap().is_some());
    assert!(e.set_punct_layout(0).unwrap().is_some());

    // Compose 你好 (su3 cl3), open candidate window, then test Commit vs Discard reset.
    let composed = type_str(&mut e, "su3cl3");
    assert_eq!(composed.preedit, "你好");

    let down = e.key(Key::new(KeyKind::Down)).unwrap();
    assert!(down.handled);
    assert!(down.candidates.iter().any(|c| c == "你好"));
    assert!(down.candidates.iter().any(|c| c == "好"));

    let committed = e.reset(ResetMode::Commit);
    assert_eq!(committed.commit, "你好");
    assert!(committed.preedit.is_empty());

    type_str(&mut e, "su3");
    let discarded = e.reset(ResetMode::Discard);
    assert!(discarded.commit.is_empty());
    assert!(discarded.preedit.is_empty());
}

#[test]
fn shuangpin_and_pinyin_compose_and_commit() {
    let mut fly = Engine::with_lexicon(tiny_lex(), Layout::Flypy);
    let snap = type_str(&mut fly, "ni");
    assert!(!snap.preedit.is_empty());
    assert!(snap.candidates.iter().any(|c| c == "你"));
    let out = fly.key(Key::new(KeyKind::Space)).unwrap();
    assert!(out.handled);
    assert_eq!(out.commit, "你");
    assert!(out.preedit.is_empty());

    // Without an LM, Pinyin mode still buffers input cleanly and resets on Esc.
    let mut py = Engine::with_lexicon(tiny_lex(), Layout::Pinyin);
    let snap = type_str(&mut py, "nihao");
    assert!(snap.handled);
    assert!(!snap.preedit.is_empty());
    let esc = py.key(Key::new(KeyKind::Esc)).unwrap();
    assert!(esc.handled);
    assert!(esc.preedit.is_empty());
}

#[test]
fn punctuation_layouts_ms_ctrl_backtick_and_keypad() {
    // Scheme 0 layouts 0 vs 1.
    let mut e = Engine::with_lexicon(tiny_lex(), Layout::Standard);
    let o0 = e.key(Key::ch('\'', 0)).unwrap();
    assert_eq!(o0.preedit, "‘");
    e.reset(ResetMode::Discard);
    e.set_punct_layout(1).unwrap();
    let o1 = e.key(Key::ch('\'', 0)).unwrap();
    assert_eq!(o1.preedit, "、");
    e.reset(ResetMode::Discard);

    // Scheme 1: Ctrl+, inserts full-width comma; backtick leader + ',' inserts full-width comma; keypad inside composition inserts digit.
    e.set_key_scheme(1).unwrap();
    let ctrl_comma = e.key(Key::ch(',', MOD_CONTROL)).unwrap();
    assert!(ctrl_comma.handled);
    assert_eq!(ctrl_comma.preedit, "，");

    let kp = e.key(Key::keypad('5', 0)).unwrap();
    assert!(kp.handled);
    assert_eq!(kp.preedit, "，5");

    e.reset(ResetMode::Discard);
    let lead = e.key(Key::ch('`', 0)).unwrap();
    assert!(lead.handled);
    let after = e.key(Key::ch(',', 0)).unwrap();
    assert!(after.handled);
    assert_eq!(after.preedit, "，");

    // Layout 3 on Flypy: Shift+6 -> ……
    let mut py = Engine::with_lexicon(tiny_lex(), Layout::Flypy);
    py.set_punct_layout(3).unwrap();
    let ell = py.key(Key::ch('6', MOD_SHIFT)).unwrap();
    assert_eq!(ell.commit, "……");
}

#[test]
fn abbreviation_settings_without_lm_stay_in_normal_zhuyin_mode() {
    let mut e = Engine::with_lexicon(tiny_lex(), Layout::Standard);
    e.set_prediction(true).unwrap();
    e.set_abbreviation(true).unwrap();
    e.set_pred_async(true);

    let o1 = e.key(Key::ch('s', 0)).unwrap();
    let o2 = e.key(Key::ch('c', 0)).unwrap();
    assert!(o1.handled && o2.handled);
    assert_eq!(o2.preedit, "ㄏ");
    assert!(e.take_pred_job().is_none());

    let after = e.set_abbreviation(false).unwrap();
    assert!(after.handled);
    let esc = e.key(Key::new(KeyKind::Esc)).unwrap();
    assert!(esc.preedit.is_empty());
}

#[test]
fn packs_all_and_protect_tables_load_cleanly() {
    let pdir = packs_dir();
    let _ = Engine::new_with_packs(&lex_dir(), Layout::Standard, Some((&pdir, PACK_ALL))).unwrap();
    assert!(Engine::new_with_packs(&lex_dir(), Layout::Standard, Some((&pdir, 1u32 << 31))).is_err());
}

#[test]
fn api_live_config_apply_and_apply_changes_update_behavior() {
    let mut engine = Engine::with_lexicon(tiny_lex(), Layout::Standard);
    let live0 = default_live();
    engine.apply(&live0).unwrap();
    assert_eq!(engine.key(Key::ch('\'', 0)).unwrap().preedit, "‘");
    engine.reset(ResetMode::Discard);

    let mut live1 = live0.clone();
    live1.punct.punct_layout = 1;
    live1.candidates.prediction = true;
    live1.candidates.vertical = true;
    engine.apply_changes(&live0, &live1).unwrap();
    assert_eq!(engine.key(Key::ch('\'', 0)).unwrap().preedit, "、");
    engine.reset(ResetMode::Discard);

    let mut live2 = live1.clone();
    live2.keys.key_scheme = 1;
    engine.apply_changes(&live1, &live2).unwrap();
    assert_eq!(engine.key(Key::ch(',', MOD_CONTROL)).unwrap().preedit, "，");
    engine.reset(ResetMode::Discard);

    // Removed Chewing scheme 2 is rejected with an error, leaving scheme 1 active.
    let mut bad = live2.clone();
    bad.keys.key_scheme = 2;
    assert!(matches!(engine.apply_changes(&live2, &bad), Err(bopomola_engine::engine::EngineError::Internal)));
    assert_eq!(engine.key(Key::ch(',', MOD_CONTROL)).unwrap().preedit, "，");
}

fn temp_store_dir() -> (PathBuf, PathBuf) {
    static N: AtomicUsize = AtomicUsize::new(0);
    let parent = std::env::temp_dir().join(format!(
        "bopomola-smoke-learn-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = fs::remove_dir_all(&parent);
    fs::create_dir_all(&parent).unwrap();
    let dir = parent.join("store");
    (parent, dir)
}

fn rec(context: &str, reading: &str, word: &str, weight: f64, day: i64) -> Record {
    Record {
        context: context.into(),
        reading: reading.split('-').map(String::from).collect(),
        word: word.into(),
        weight,
        day,
    }
}

fn is_low_integrity_process() -> bool {
    std::process::Command::new("whoami")
        .arg("/groups")
        .output()
        .ok()
        .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("S-1-16-4096"))
}

#[test]
fn learn_and_learn_store_windows_roundtrip_filter_and_recovery() {
    // In-memory Learner indexing & new-word lookup always run regardless of process integrity level.
    let nw = rec(NEWWORD, "ㄅㄛ-ㄆㄛ", "波坡", 1.2, 20_000);
    let learner = Learner::from_records(vec![nw]);
    assert!(learner.has_new_words());
    let found = learner.new_words(&["ㄅㄛ".into(), "ㄆㄛ".into()], 20_000);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].0, "波坡");

    let (parent, dir) = temp_store_dir();

    let plain = parent.join("not-a-dir");
    fs::write(&plain, b"x").unwrap();
    assert_eq!(LearnStore::open(&plain).err(), Some(StoreError::Io));

    // LearnStore enforces S:(ML;;NRNW;;;ME) on Windows; Low-IL sandboxes cannot assign a Medium SACL.
    let (store, records, opened) = match LearnStore::open(&dir) {
        Ok(ok) => ok,
        Err(StoreError::Io) if is_low_integrity_process() => {
            let _ = fs::remove_dir_all(&parent);
            return;
        }
        Err(err) => panic!("LearnStore::open failed at non-Low IL: {err:?}"),
    };
    assert_eq!(opened, Opened::Fresh);
    assert!(records.is_empty());

    // Valid records round-trip; invalid & single-char global records are dropped.
    let good = vec![rec("管把", "ㄅㄚˇ", "把", 1.0, 20_000), rec("", "ㄗㄞˋ-ㄐㄧㄢˋ", "再見", 1.5, 20_001)];
    let mut mixed = good.clone();
    mixed.push(rec("", "ㄗㄞˋ", "再", 1.0, 20_001));
    mixed.push(rec("中文", "ㄅㄚˇ", "bad\tword", 1.0, 20_001));
    store.save(&mixed).unwrap();
    assert!(!dir.join(TMP).exists());
    drop(store);

    let (store, loaded, opened) = LearnStore::open(&dir).unwrap();
    assert_eq!(opened, Opened::Loaded { skipped: 0 });
    assert!(loaded == good);

    let oversized = rec("", "a", &"a".repeat(MAX_BYTES as usize), 1.0, 20_000);
    assert_eq!(store.save(&[oversized]), Err(StoreError::Io));
    assert!(!dir.join(TMP).exists());

    // Append persists incrementally; corrupt lines are skipped on reload; clear removes file.
    let extra = rec("^>$", "ㄐㄧㄣ-ㄊㄧㄢ", "今天", 0.75, 20_002);
    store.append(std::slice::from_ref(&extra)).unwrap();
    drop(store);

    let mut content = fs::read_to_string(dir.join(FILE)).unwrap();
    assert!(content.starts_with(&format!("{HEADER}\n")));
    content.push_str("corrupt-line-without-tabs\n");
    fs::write(dir.join(FILE), content).unwrap();

    let (store, loaded, opened) = LearnStore::open(&dir).unwrap();
    assert_eq!(opened, Opened::Loaded { skipped: 1 });
    assert_eq!(loaded.len(), 3);

    // A line cut inside its date still parses; it must not replace the complete record of the same word.
    let mut content = fs::read_to_string(dir.join(FILE)).unwrap();
    content.push_str("^>$\tㄐㄧㄣ-ㄊㄧㄢ\t今天\t9\t20");
    fs::write(dir.join(FILE), content).unwrap();
    drop(store);
    let (store, loaded, opened) = LearnStore::open(&dir).unwrap();
    assert_eq!(opened, Opened::Loaded { skipped: 2 });
    assert!(loaded.last() == Some(&extra));

    store.keep_previous().unwrap();
    assert!(dir.join(PREV).is_file());

    let alias = parent.join("alias");
    fs::hard_link(dir.join(FILE), &alias).unwrap();
    assert_eq!(store.clear(), Err(StoreError::Io));
    assert!(dir.join(FILE).is_file() && alias.is_file());
    fs::remove_file(alias).unwrap();
    store.clear().unwrap();
    assert!(!dir.join(PREV).exists());
    drop(store);
    let (_, after_clear, opened) = LearnStore::open(&dir).unwrap();
    assert_eq!(opened, Opened::Fresh);
    assert!(after_clear.is_empty());

    let _ = fs::remove_dir_all(&parent);
}
