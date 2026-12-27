mod simplified;

use super::rerank::Owner;
use super::{BackgroundWorker, ConnAuth, InputService, run_job};
use crate::config;
use crate::config::profile::AppIdentity;
use crate::debug_trace::DebugTracer;
use bopomola_config::{MemoryStore, ProfileMode, SettingKey, Settings, SettingsStore};
use bopomola_engine::api::{Assets, BackgroundJob};
use bopomola_engine::engine::{AssetMode, Engine, Key as CoreKey};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_protocol::{
    self as proto, APP_CHAT_CHAT, APP_CHAT_FORMAL, APP_CHAT_HIDDEN, ClientMsg, Key, MenuAction, PollResult, ServerMsg,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Duration;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Fails without the model files: skipping would report every test here as passed without running it.
fn shared_assets() -> Arc<Assets> {
    static ASSETS: OnceLock<Option<Arc<Assets>>> = OnceLock::new();
    ASSETS
        .get_or_init(|| Assets::load(&repo_root(), AssetMode::MemoryFirst).ok())
        .clone()
        .expect("cannot load the model files in data/lm: run scripts/fetch-models.ps1 first")
}

fn ch(c: char) -> Key {
    Key { kind: 1, ch: c as u32, modifiers: 0 }
}

fn key_enter() -> Key {
    Key { kind: 3, ch: 0, modifiers: 0 }
}

fn send_key(svc: &InputService, conn: u64, ctx: u64, key: Key, auth: &ConnAuth) -> proto::Out {
    match svc.handle(conn, ClientMsg::Key { ctx, key, allow_learning: false, left_context: vec![] }, auth) {
        Some(ServerMsg::Out(o)) => o,
        _ => panic!("expected ServerMsg::Out"),
    }
}

fn utf16_to_string(u: &[u16]) -> String {
    String::from_utf16_lossy(u)
}

fn make_service(settings: Settings) -> (InputService, Arc<MemoryStore>) {
    make_service_with(settings, None)
}

fn make_service_with(settings: Settings, learning_dir: Option<PathBuf>) -> (InputService, Arc<MemoryStore>) {
    let store = Arc::new(MemoryStore::new(settings));
    let svc =
        InputService::new(shared_assets(), Arc::clone(&store) as Arc<dyn SettingsStore>, learning_dir, None, None)
            .expect("InputService::new");
    (svc, store)
}

#[test]
fn defaults_match_mini_spec_and_basic_typing_commits_ni() {
    let (svc, _store) = make_service(Settings::default());
    let cfg = svc.client_config();
    assert!(cfg.prediction, "prediction defaults on");
    assert!(cfg.mode_hint, "mode_hint defaults on");

    let auth = ConnAuth::default();
    for c in ['s', 'u', '3'] {
        let out = send_key(&svc, 1, 1, ch(c), &auth);
        assert!(out.ran && !out.core_error && proto::out_ok(&out));
    }
    let committed = send_key(&svc, 1, 1, key_enter(), &auth);
    assert_eq!(utf16_to_string(&committed.commit), "你");
    assert!(committed.preedit.is_empty());
}

#[test]
fn owner_isolation_and_drop_connection() {
    let (svc, _) = make_service(Settings::default());
    let auth = ConnAuth::default();
    let o1 = send_key(&svc, 10, 1, ch('s'), &auth);
    assert!(!o1.took_over);
    assert!(!o1.preedit.is_empty());

    // Another connection takes over.
    let o2 = send_key(&svc, 20, 2, ch('u'), &auth);
    assert!(o2.took_over);

    // Previous owner polling sees Idle.
    match svc.handle(10, ClientMsg::Poll { ctx: 1, snap: 0 }, &auth) {
        Some(ServerMsg::Polled(p)) => assert!(matches!(p.what, PollResult::Idle)),
        _ => panic!("expected Polled::Idle"),
    }

    svc.handle(10, ClientMsg::Reset { ctx: 0 }, &auth);
    assert!(!send_key(&svc, 20, 2, ch('3'), &auth).preedit.is_empty());
    svc.handle(20, ClientMsg::Reset { ctx: 0 }, &auth);
    assert!(send_key(&svc, 20, 2, key_enter(), &auth).commit.is_empty());
    svc.drop_connection(20);
}

#[test]
fn live_settings_change_updates_gen_and_simplified_output() {
    let (svc, store) = make_service(Settings { prediction: false, rerank: false, ..Settings::default() });
    let gen0 = svc.client_config().config_gen;
    store.write(SettingKey::ModeHint, 0).unwrap();
    svc.on_settings_changed();
    let cfg1 = svc.client_config();
    assert!(cfg1.config_gen > gen0);
    assert!(!cfg1.mode_hint);

    store.write(SettingKey::SimplifiedOutput, 1).unwrap();
    svc.on_settings_changed();
    let cfg2 = svc.client_config();
    assert!(cfg2.config_gen > cfg1.config_gen);
    assert!(cfg2.simplified_output);

    let auth = ConnAuth::default();
    let compose = || {
        for c in "ru4u4wu".chars() {
            send_key(&svc, 1, 1, ch(c), &auth);
        }
        let out = send_key(&svc, 1, 1, ch('3'), &auth);
        assert!(utf16_to_string(&out.preedit) == "記憶體");
    };
    let commit = || utf16_to_string(&send_key(&svc, 1, 1, key_enter(), &auth).commit);
    compose();
    assert!(commit() == "记忆体");
    compose();
    store.write(SettingKey::SimplifiedPhrases, 1).unwrap();
    svc.on_settings_changed();
    assert!(svc.client_config() == cfg2);
    assert!(commit() == "内存");
    compose();
    svc.handle_menu_action(MenuAction::ToggleSimplifiedOutput, &auth);
    assert!(commit() == "記憶體");
    assert!(store.load().unwrap().simplified_phrases);
    assert!(svc.trim_memory(true));
    store.write(SettingKey::SimplifiedOutput, 1).unwrap();
    assert!(!svc.client_config().simplified_output);
    svc.handle_menu_action(MenuAction::ToggleSimplifiedOutput, &auth);
    compose();
    assert!(commit() == "内存");
}

#[test]
fn rebuild_while_composing_defers_promotion_until_idle() {
    let (svc, store) = make_service(Settings::default());
    let auth = ConnAuth::default();
    // Start composing on Standard Zhuyin.
    let o = send_key(&svc, 1, 1, ch('s'), &auth);
    assert!(!o.preedit.is_empty());

    // Change Layout to Flypy (triggers rebuild while composing; live layout stays Standard until idle).
    store.write(SettingKey::Layout, 2).unwrap();
    svc.on_settings_changed();
    assert_eq!(svc.client_config().layout, 0, "live layout stays Standard while composing");

    // Release clears composition and promotes the rebuilt engine cleanly.
    assert!(svc.handle(1, ClientMsg::Release { ctx: 1 }, &auth).is_none());
    assert_eq!(svc.client_config().layout, 2, "promoted engine publishes Flypy layout");
    let o2 = send_key(&svc, 1, 1, ch('n'), &auth);
    assert!(o2.ran && !o2.core_error);
}

#[test]
fn app_container_cannot_probe_app_profiles_and_toggle_respects_auth() {
    let (svc, store) = make_service(Settings::default());
    store.set_app_profile("notepad.exe", Some(ProfileMode::Chat)).unwrap();
    svc.on_settings_changed();

    let desktop_auth = ConnAuth {
        may_toggle_app_chat: true,
        is_app_container: false,
        identity: Some(AppIdentity::from_name("notepad.exe")),
        exe_basename: Some("notepad.exe".to_owned()),
        ..ConnAuth::default()
    };
    assert_eq!(svc.client_config_for(&desktop_auth).app_chat_state, APP_CHAT_CHAT);

    let ac_auth = ConnAuth {
        may_toggle_app_chat: false,
        is_app_container: true,
        identity: Some(AppIdentity::from_name("notepad.exe")),
        exe_basename: None,
        ..ConnAuth::default()
    };
    assert_eq!(svc.client_config_for(&ac_auth).app_chat_state, APP_CHAT_HIDDEN);

    // Unauthorized toggle returns Config without changing app_profiles.
    assert!(matches!(
        svc.handle(1, ClientMsg::MenuAction { action: MenuAction::ToggleThisAppChat }, &ac_auth),
        Some(ServerMsg::Config(c)) if c.app_chat_state == APP_CHAT_HIDDEN
    ));
    assert_eq!(store.app_profiles().unwrap().get("notepad.exe"), Some(&0));

    // Caller without menu-action authority is rejected with None (transport disconnects silently).
    let no_menu = ConnAuth { may_menu_action: false, ..desktop_auth.clone() };
    assert!(svc.handle(1, ClientMsg::MenuAction { action: MenuAction::ToggleThisAppChat }, &no_menu).is_none());

    // Authorized toggle flips notepad.exe from Chat (0) -> Formal (1) and returns updated Config.
    assert!(matches!(
        svc.handle(1, ClientMsg::MenuAction { action: MenuAction::ToggleThisAppChat }, &desktop_auth),
        Some(ServerMsg::Config(c)) if c.app_chat_state == APP_CHAT_FORMAL
    ));
    assert_eq!(store.app_profiles().unwrap().get("notepad.exe"), Some(&1));
    assert_eq!(svc.client_config_for(&desktop_auth).app_chat_state, APP_CHAT_FORMAL);
}

#[test]
fn clear_learning_respects_auth_gate() {
    let (svc, _) = make_service(Settings::default());
    let denied = ConnAuth { may_clear_learning: false, ..ConnAuth::default() };
    assert!(svc.handle(1, ClientMsg::ClearLearning, &denied).is_none());

    let allowed = ConnAuth { may_clear_learning: true, ..ConnAuth::default() };
    assert!(matches!(svc.handle(1, ClientMsg::ClearLearning, &allowed), Some(ServerMsg::Cleared { .. })));
}

#[test]
fn idle_keys_match_the_core() {
    use bopomola_engine::api::KeyContext;
    use bopomola_engine::engine::ResetMode;
    use bopomola_mini_tip::keys::{Mods, map_key, may_eat};

    let cx = KeyContext { left_context: None, allow_learning: false };
    for layout in 0..=3 {
        let base_settings = Settings { layout, prediction: false, rerank: false, ..Settings::default() };
        let (build, initial_live, _) =
            config::map_settings(&base_settings, ShuangpinScheme::builtin_microsoft(), Profile::Formal, 0, 0, 0);
        let mut engine = Engine::from_assets(&shared_assets(), &build, &initial_live).unwrap();
        for key_scheme in 0..=1 {
            let settings = Settings { key_scheme, ..base_settings.clone() };
            let (_, live, cfg) =
                config::map_settings(&settings, ShuangpinScheme::builtin_microsoft(), Profile::Formal, 0, 0, 0);
            engine.apply(&live).unwrap();
            for mask in 0..8 {
                let mods = Mods { shift: mask & 1 != 0, ctrl: mask & 2 != 0, caps: mask & 4 != 0, ..Mods::default() };
                for vk in 0..=255 {
                    let Some(key) = map_key(vk, mods, false) else { continue };
                    let out = engine.handle_key(super::to_core_key(key).unwrap(), &cx).unwrap();
                    assert_eq!(
                        may_eat(&cfg, false, false, key),
                        out.handled,
                        "idle: layout={layout}, scheme={key_scheme}, mask={mask}, vk={vk}"
                    );
                    if out.handled {
                        engine.reset(ResetMode::Discard);
                    }
                }
            }
        }
    }
}

#[test]
fn poll_dispatches_prediction_after_rerank_and_replays_until_ack() {
    let settings = Settings::default();
    let (build, live, _) =
        config::map_settings(&settings, ShuangpinScheme::builtin_microsoft(), Profile::Formal, 0, 0, 0);
    let mut reference = Engine::from_assets(&shared_assets(), &build, &live).unwrap();
    let (mut svc, store) = make_service(settings);
    let wait = Duration::from_secs(30);
    let (resume, paused) = mpsc::channel();
    svc.rerank_worker = BackgroundWorker::spawn("test-rerank", Arc::clone(svc.tracer()), move |job| {
        paused.recv_timeout(wait).expect("rerank was not released");
        run_job(job)
    });
    let auth = ConnAuth::default();
    let me = Owner { conn: 1, ctx: 1 };
    for c in ['u', '4'] {
        reference.key(CoreKey::ch(c, 0)).unwrap();
        reference.take_pred_job();
        send_key(&svc, 1, 1, ch(c), &auth);
    }
    let rerank = reference.take_rerank_job().unwrap().run();
    let changed = reference.apply_rerank(rerank).unwrap().unwrap();
    let pred = reference.take_pred_job().unwrap().run();
    let expected = reference.apply_pred_job(pred).unwrap().unwrap();
    assert!(!expected.candidates.is_empty());

    assert!(!svc.pred_worker.wait_until_ready(me, wait));
    let early = svc.handle_poll(me, 0);
    resume.send(()).unwrap();
    assert!(early.pending && early.pred_pending && matches!(early.what, PollResult::Running));
    assert!(!svc.rerank_worker.wait_until_ready(me, wait));
    let first = svc.handle_poll(me, 0);
    let PollResult::Snapshot { snap, out } = first.what else { panic!("missing rerank snapshot") };
    assert!(first.pred_pending && out.pred_pending);
    assert!(out.candidates.is_empty());
    assert!(utf16_to_string(&out.preedit) == changed.preedit);
    assert!(!svc.pred_worker.wait_until_ready(me, wait));
    store.write(SettingKey::SimplifiedOutput, 1).unwrap();
    svc.on_settings_changed();
    let replay = svc.handle_poll(me, 0);
    assert!(matches!(replay.what, PollResult::Snapshot { snap: id, out: repeated } if id == snap && repeated == out));
    store.write(SettingKey::SimplifiedOutput, 0).unwrap();
    svc.on_settings_changed();
    let next = svc.handle_poll(me, snap);
    let PollResult::Snapshot { snap: id, out } = next.what else { panic!("missing prediction snapshot") };
    assert_ne!(id, snap);
    assert!(!out.pred_pending && !next.pred_pending);
    assert!(out.candidates.iter().map(|c| utf16_to_string(c)).eq(expected.candidates));
    let commit = reference.key(super::to_core_key(key_enter()).unwrap()).unwrap().commit;
    assert!(!commit.is_empty());
    assert!(utf16_to_string(&send_key(&svc, 1, 1, key_enter(), &auth).commit) == commit);

    for c in ['u', '4'] {
        send_key(&svc, 1, 1, ch(c), &auth);
    }
    resume.send(()).unwrap();
    assert!(!svc.rerank_worker.wait_until_ready(me, wait));
    let tab = Key { kind: 13, ch: 0, modifiers: 0 };
    let preview = send_key(&svc, 1, 1, tab, &auth);
    assert_eq!(preview.candidate_selected, 0);
    assert!(!preview.pending && !preview.pred_pending);
    assert!(preview.candidates == out.candidates);
}

#[test]
fn wire_special_key_codes_match_engine_key_kind() {
    let (svc, _) = make_service(Settings::default());
    let auth = ConnAuth::default();
    let left = Key { kind: 7, ch: 0, modifiers: 0 };
    let down = Key { kind: 10, ch: 0, modifiers: 0 };
    let keypad_1 = Key { kind: 16, ch: '1' as u32, modifiers: 0 };

    for c in ['s', 'u', '3', 'c', 'l', '3'] {
        let _ = send_key(&svc, 1, 1, ch(c), &auth);
    }
    // Down (10) opens candidate window at the end of composition.
    let cand_out = send_key(&svc, 1, 1, down, &auth);
    assert!(cand_out.candidate_selected >= 0, "Down (kind 10) must open candidate window");
    // Esc closes window, Left (7) moves cursor back by 1 char.
    let _ = send_key(&svc, 1, 1, Key { kind: 6, ch: 0, modifiers: 0 }, &auth);
    let left_out = send_key(&svc, 1, 1, left, &auth);
    assert_eq!(left_out.cursor_utf16, 1, "Left (kind 7) must move cursor left");
    // Keypad (kind 16) is recognized and not dropped.
    let _ = send_key(&svc, 1, 1, keypad_1, &auth);
    // Invalid Unicode scalar for Char and disallowed Keypad char are rejected without mutating composition.
    let bad_char = send_key(&svc, 1, 1, Key { kind: 1, ch: 0xD800, modifiers: 0 }, &auth);
    assert!(!bad_char.handled);
    let bad_kp = send_key(&svc, 1, 1, Key { kind: 16, ch: 'a' as u32, modifiers: 0 }, &auth);
    assert!(!bad_kp.handled);
}

fn send_key_ctx(svc: &InputService, conn: u64, ctx: u64, key: Key, left_context: &str, auth: &ConnAuth) -> proto::Out {
    match svc.handle(
        conn,
        ClientMsg::Key { ctx, key, allow_learning: false, left_context: left_context.encode_utf16().collect() },
        auth,
    ) {
        Some(ServerMsg::Out(o)) => o,
        _ => panic!("expected ServerMsg::Out"),
    }
}

#[test]
fn left_context_preserved_on_subsequent_keys_and_cleared_on_commit_or_denied() {
    let (svc, _) = make_service(Settings::default());
    let auth = ConnAuth { allow_left_context: true, ..ConnAuth::default() };

    // Key 1 carries left context; recur_pairs must become > 0.
    let _ = send_key_ctx(&svc, 1, 1, ch('s'), "今天天氣真好", &auth);
    let (recur1, ready1) = svc.test_recur_and_ready();
    assert!(recur1 > 0, "Key 1 must populate left-context recurrence");
    assert!(!ready1, "unfinished syllable must not set space_commits_ready");

    // Key 2 sends empty left_context (normal TIP behavior); Key 1's context MUST be preserved.
    let _ = send_key_ctx(&svc, 1, 1, ch('u'), "", &auth);
    let (recur2, _) = svc.test_recur_and_ready();
    assert_eq!(recur2, recur1, "Key 2 empty left_context must not wipe Key 1 context");

    // Tone key finishes the syllable: space_commits_ready becomes true.
    let _ = send_key_ctx(&svc, 1, 1, ch('3'), "", &auth);
    let (recur3, ready3) = svc.test_recur_and_ready();
    assert_eq!(recur3, recur1, "Key 3 must still preserve Key 1 context");
    assert!(ready3, "finished syllable at end of preedit with closed window must set space_commits_ready");

    // Enter commits composition and clears left context cleanly (F4 hygiene).
    let committed = send_key_ctx(&svc, 1, 1, key_enter(), "", &auth);
    assert_eq!(utf16_to_string(&committed.commit), "你");
    let (recur_after, ready_after) = svc.test_recur_and_ready();
    assert_eq!(recur_after, 0, "composition end must clear left context");
    assert!(!ready_after);

    // Denied token gate must clear any prior left context even if client sends text.
    let denied = ConnAuth { allow_left_context: false, ..ConnAuth::default() };
    let _ = send_key_ctx(&svc, 1, 2, ch('s'), "今天天氣真好", &denied);
    let (recur_denied, _) = svc.test_recur_and_ready();
    assert_eq!(recur_denied, 0, "disallowed token gate must clear left context");
}

#[test]
fn live_setting_change_keeps_composition_and_rerank_when_prediction_off() {
    let s = Settings { prediction: false, rerank: true, ..Settings::default() };
    let (svc, store) = make_service(s);
    let auth = ConnAuth::default();

    for c in ['s', 'u', '3', 'c', 'l', '3'] {
        let _ = send_key(&svc, 1, 1, ch(c), &auth);
    }
    assert!(svc.test_rerank_pending(1, 1), "premise: typing two syllables queues a rerank job");
    store.write(SettingKey::CandidateVertical, 0).unwrap();
    svc.on_settings_changed();
    assert!(
        svc.test_rerank_pending(1, 1),
        "unrelated live change with prediction=false must not discard pending rerank job"
    );
    let after = send_key(&svc, 1, 1, ch('r'), &auth);
    assert!(utf16_to_string(&after.preedit).starts_with("你好"), "apply_changes must preserve active composition");
    assert!(svc.test_rerank_pending(1, 1), "unfinished syllable must keep the current generation");

    store.write(SettingKey::DemoteSensitive, 0).unwrap();
    svc.on_settings_changed();
    assert!(!svc.test_rerank_pending(1, 1), "demotion off invalidates the old job without a replacement");
    store.write(SettingKey::DemoteSensitive, 1).unwrap();
    svc.on_settings_changed();
    assert!(svc.test_rerank_pending(1, 1), "the refreshed job must be queued before Enter waits");

    store.write(SettingKey::Rerank, 0).unwrap();
    svc.on_settings_changed();
    assert!(!svc.test_rerank_pending(1, 1));
}

fn toggle_acg_pack(svc: &InputService, store: &MemoryStore) {
    store.write(SettingKey::PackAcg, u32::from(!store.load().unwrap().pack_acg)).unwrap();
    svc.on_settings_changed();
}

#[test]
fn rebuild_keeps_the_chat_profile_of_the_app_being_typed_in() {
    let (svc, store) = make_service(Settings::default());
    let line = ConnAuth { identity: Some(AppIdentity::from_name("line.exe")), ..ConnAuth::default() };
    let _ = send_key(&svc, 1, 1, ch('s'), &line);
    let _ = send_key(&svc, 1, 1, key_enter(), &line);
    assert_eq!(svc.test_engine_profile(), Profile::Chat);

    // Idle: the rebuilt engine replaces the old one at once.
    toggle_acg_pack(&svc, &store);
    let _ = send_key(&svc, 1, 1, ch('s'), &line);
    assert_eq!(svc.test_engine_profile(), Profile::Chat, "rebuilt while idle");

    // Composing: the rebuilt engine waits until the composition ends.
    toggle_acg_pack(&svc, &store);
    let _ = send_key(&svc, 1, 1, key_enter(), &line);
    let _ = send_key(&svc, 1, 1, ch('s'), &line);
    assert_eq!(svc.test_engine_profile(), Profile::Chat, "rebuilt while composing");
}

/// A learning directory of its own for one test, removed when the test ends.
struct LearningDir(PathBuf);

impl LearningDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("bopomola-mini-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }

    /// The words on record, in file order; empty without a file.
    fn words(&self) -> Vec<String> {
        let text = std::fs::read_to_string(self.0.join("learning.tsv")).unwrap_or_default();
        text.lines().skip(1).filter_map(|l| l.split('\t').nth(2)).map(str::to_owned).collect()
    }
}

impl Drop for LearningDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn learning_key(svc: &InputService, key: Key, left_context: &str) -> proto::Out {
    let left_context = left_context.encode_utf16().collect();
    match svc.handle(1, ClientMsg::Key { ctx: 1, key, allow_learning: true, left_context }, &ConnAuth::default()) {
        Some(ServerMsg::Out(o)) => o,
        _ => panic!("expected ServerMsg::Out"),
    }
}

/// Types `keys`, picks the third candidate and commits, so the choice is learned. Returns the committed text.
fn teach(svc: &InputService, keys: &str) -> String {
    for (i, c) in keys.chars().enumerate() {
        let _ = learning_key(svc, ch(c), if i == 0 { "今天" } else { "" });
    }
    let _ = learning_key(svc, Key { kind: 10, ch: 0, modifiers: 0 }, "");
    let pick = ClientMsg::Pick { ctx: 1, index: 2, allow_learning: true };
    assert!(matches!(svc.handle(1, pick, &ConnAuth::default()), Some(ServerMsg::Out(_))));
    utf16_to_string(&learning_key(svc, key_enter(), "").commit)
}

#[test]
fn a_low_memory_trim_waits_until_the_composition_ends() {
    let (svc, _) = make_service(Settings::default());
    let auth = ConnAuth::default();
    send_key(&svc, 1, 1, ch('s'), &auth);
    send_key(&svc, 1, 1, ch('u'), &auth);
    assert!(!svc.trim_memory(true), "an open composition keeps its caches");
    assert_eq!(utf16_to_string(&send_key(&svc, 1, 1, ch('3'), &auth).preedit), "你");
    assert_eq!(utf16_to_string(&send_key(&svc, 1, 1, key_enter(), &auth).commit), "你");
    assert!(svc.trim_memory(true));
}

#[test]
fn cleared_learning_stays_cleared_when_a_rebuilt_engine_was_waiting() {
    let dir = LearningDir::new("clear");
    let (svc, store) = make_service_with(Settings::default(), Some(dir.0.clone()));
    let auth = ConnAuth::default();
    let first = teach(&svc, "ji3");
    assert!(dir.words().contains(&first), "{first} is learned: {:?}", dir.words());

    // The rebuilt engine waits for the composition to end; the user clears the learning memory meanwhile.
    let _ = learning_key(&svc, ch('s'), "");
    toggle_acg_pack(&svc, &store);
    assert!(matches!(svc.handle(1, ClientMsg::ClearLearning, &auth), Some(ServerMsg::Cleared { ok: true })));
    assert!(svc.handle(1, ClientMsg::Release { ctx: 1 }, &auth).is_none());

    let second = teach(&svc, "g4");
    assert!(dir.words().contains(&second), "{second} is learned: {:?}", dir.words());
    assert!(!dir.words().contains(&first), "{first} came back after the clear: {:?}", dir.words());
}

#[test]
fn words_learned_while_a_rebuilt_engine_waits_are_kept() {
    let dir = LearningDir::new("waiting");
    let (svc, store) = make_service_with(Settings::default(), Some(dir.0.clone()));

    let _ = learning_key(&svc, ch('j'), "今天");
    toggle_acg_pack(&svc, &store);
    let first = teach(&svc, "i3");
    assert!(dir.words().contains(&first), "{first} is learned: {:?}", dir.words());

    let second = teach(&svc, "g4");
    assert!(dir.words().contains(&second), "{second} is learned: {:?}", dir.words());
    assert!(dir.words().contains(&first), "{first} was lost with the old engine: {:?}", dir.words());
}

#[test]
fn asset_mode_and_backend_wait_for_a_host_restart() {
    let (svc, store) = make_service(Settings::default());
    let before = svc.client_config().config_gen;
    use bopomola_engine::tinylm::RerankThreads;
    assert_eq!(config::rerank_threads(&store.load().unwrap()), RerankThreads::Single);
    store.write(SettingKey::RerankThreadMode, 1).unwrap();
    svc.on_settings_changed();
    assert_eq!(svc.client_config().config_gen, before);
    for backend in 0..=2 {
        store.write(SettingKey::InferenceBackend, backend).unwrap();
        assert_eq!(config::rerank_threads(&store.load().unwrap()), RerankThreads::Dual);
    }
    svc.on_settings_changed();
    assert!(matches!(
        svc.handle(1, ClientMsg::GetBackend, &ConnAuth::default()),
        Some(ServerMsg::Backend {
            active: proto::ActiveBackend::Rust,
            issue: proto::BackendIssue::None,
            threads: proto::ThreadStatus::Single
        })
    ));
    assert!(
        svc.handle(1, ClientMsg::GetBackend, &ConnAuth { may_menu_action: false, ..ConnAuth::default() }).is_none()
    );
    assert_eq!(config::asset_mode_of(0), AssetMode::MemoryFirst);
    assert_eq!(config::asset_mode_of(1), AssetMode::SpeedFirst);
    assert_eq!(config::asset_mode_of(2), AssetMode::SpeedFirst);
    assert_eq!(svc.client_config().config_gen, before);
    for mode in [0, 1] {
        store.write(SettingKey::AssetMode, mode).unwrap();
        svc.on_settings_changed();
        assert_eq!(svc.client_config().config_gen, before, "no engine is rebuilt for a setting it cannot apply");
    }
}

/// A real background job: what the engine hands out after 你好.
fn background_job() -> BackgroundJob {
    let settings = Settings { rerank: true, ..Settings::default() };
    let scheme = ShuangpinScheme::builtin_microsoft();
    let (build, live, _) = config::map_settings(&settings, scheme, Profile::Formal, 0, 0, 0);
    let mut engine = Engine::from_assets(&shared_assets(), &build, &live).expect("engine");
    for c in "su3cl3".chars() {
        let _ = engine.key(CoreKey::ch(c, 0)).expect("type key");
    }
    engine.take_job().expect("a job after two syllables")
}

#[test]
fn a_failed_background_job_does_not_take_the_next_one_with_it() {
    const WAIT: Duration = Duration::from_secs(30);
    let me = Owner { conn: 1, ctx: 1 };
    let (started, on_start) = mpsc::channel();
    let (go, on_go) = mpsc::channel::<()>();
    let fail = AtomicBool::new(true);
    let tracer = Arc::new(DebugTracer::new(None, false));
    let worker = BackgroundWorker::spawn("test-worker", tracer, move |job| {
        let _ = started.send(());
        let _ = on_go.recv_timeout(WAIT);
        assert!(!fail.swap(false, Ordering::SeqCst), "the first job fails");
        run_job(job)
    });

    // The first job is running when the second one replaces it; then the first one fails.
    worker.put(me, background_job());
    on_start.recv_timeout(WAIT).expect("the first job starts");
    worker.put(me, background_job());
    go.send(()).unwrap();
    on_start.recv_timeout(WAIT).expect("the second job still starts");
    go.send(()).unwrap();
    worker.wait_until_ready(me, WAIT);
    assert!(worker.take_done(me).is_some(), "the second job's result is delivered");
    assert!(!worker.pending(me));
}

#[test]
fn a_failed_background_job_ends_without_a_result() {
    let me = Owner { conn: 1, ctx: 1 };
    let tracer = Arc::new(DebugTracer::new(None, false));
    let worker = BackgroundWorker::spawn("test-worker", tracer, |_| panic!("every job fails"));
    worker.put(me, background_job());
    worker.wait_until_ready(me, Duration::from_secs(30));
    assert!(worker.take_done(me).is_none());
    assert!(!worker.pending(me), "nobody keeps waiting for a job that failed");
}

#[test]
fn failed_prediction_does_not_keep_polling_an_owed_row() {
    let (mut svc, _) = make_service(Settings { rerank: false, ..Settings::default() });
    svc.pred_worker = BackgroundWorker::spawn("fail-pred", Arc::clone(svc.tracer()), |_| panic!("prediction failed"));
    let auth = ConnAuth::default();
    let me = Owner { conn: 1, ctx: 1 };
    for c in ['u', '4'] {
        send_key(&svc, 1, 1, ch(c), &auth);
    }
    assert!(!svc.pred_worker.wait_until_ready(me, Duration::from_secs(30)));
    assert!(svc.slot.lock().unwrap().engine.pred_pending());
    let poll = svc.handle_poll(me, 0);
    assert!(!poll.pred_pending && matches!(poll.what, PollResult::Idle));
}

#[test]
fn blocked_password_manager_receives_app_chat_hidden() {
    let (svc, store) = make_service(Settings::default());
    let hello_id = AppIdentity::from_name("1password.exe");

    // Server token/exe resolution must revoke toggle rights for blocked password managers.
    let (exe_basename, may_toggle_app_chat, identity) =
        crate::server::resolve_client_app_chat(true, Some("1password.exe".to_owned()), hello_id);
    assert!(exe_basename.is_none());
    assert!(!may_toggle_app_chat);
    let blocked_auth = ConnAuth { may_toggle_app_chat, identity, exe_basename, ..ConnAuth::default() };
    assert_eq!(svc.client_config_for(&blocked_auth).app_chat_state, APP_CHAT_HIDDEN);

    // Service-level defense in depth: even with `may_toggle_app_chat: true`, missing or blocked `exe_basename`
    // must still resolve to `APP_CHAT_HIDDEN` and ignore `ToggleThisAppChat`.
    let missing_exe_auth =
        ConnAuth { may_toggle_app_chat: true, identity: Some(hello_id), exe_basename: None, ..ConnAuth::default() };
    assert_eq!(svc.client_config_for(&missing_exe_auth).app_chat_state, APP_CHAT_HIDDEN);
    let forged_blocked_auth = ConnAuth {
        may_toggle_app_chat: true,
        identity: Some(hello_id),
        exe_basename: Some("1password.exe".to_owned()),
        ..ConnAuth::default()
    };
    assert_eq!(svc.client_config_for(&forged_blocked_auth).app_chat_state, APP_CHAT_HIDDEN);
    svc.handle(1, ClientMsg::MenuAction { action: MenuAction::ToggleThisAppChat }, &forged_blocked_auth);
    assert!(!store.app_profiles().unwrap().contains_key("1password.exe"));
}

#[test]
fn deferred_rebuild_promotes_on_pick_and_set_ascii_without_clobbering_config_gen() {
    let s = Settings { prediction: false, english: false, ..Settings::default() };
    let (svc, store) = make_service(s);
    let auth = ConnAuth::default();

    // Part 1: compose in Standard, defer Flypy rebuild + live ModeHint change, promote via SetAscii.
    let o = send_key(&svc, 1, 1, ch('s'), &auth);
    assert!(!o.preedit.is_empty());
    store.write(SettingKey::Layout, 2).unwrap();
    store.write(SettingKey::ModeHint, 0).unwrap();
    svc.on_settings_changed();
    let cfg_mid = svc.client_config();
    assert_eq!(cfg_mid.layout, 0, "live layout stays Standard while composing");
    assert!(!cfg_mid.mode_hint, "live setting applies immediately without waiting for rebuild");

    let ascii_out = match svc.handle(1, ClientMsg::SetAscii { ctx: 1, on: true, allow_learning: false }, &auth) {
        Some(ServerMsg::Out(o)) => o,
        _ => panic!("expected ServerMsg::Out"),
    };
    assert!(ascii_out.preedit.is_empty());
    let cfg_flypy = svc.client_config();
    assert_eq!(cfg_flypy.layout, 2, "SetAscii ending composition must promote deferred Flypy engine");
    assert!(!cfg_flypy.mode_hint, "promotion must not clobber newer live settings");
    assert!(cfg_flypy.config_gen > cfg_mid.config_gen, "promotion must advance config_gen monotonically");
    assert_eq!(ascii_out.config_gen, cfg_flypy.config_gen);

    // Part 2: switch back to Chinese in Flypy, compose `ni`, defer Pinyin rebuild, promote via Pick.
    let _ = svc.handle(1, ClientMsg::SetAscii { ctx: 1, on: false, allow_learning: false }, &auth);
    let _ = send_key(&svc, 1, 1, ch('n'), &auth);
    let ni = send_key(&svc, 1, 1, ch('i'), &auth);
    assert!(!ni.candidates.is_empty(), "Flypy `ni` must produce candidates");

    store.write(SettingKey::Layout, 3).unwrap();
    store.write(SettingKey::ModeHint, 1).unwrap();
    svc.on_settings_changed();
    let cfg_mid2 = svc.client_config();
    assert_eq!(cfg_mid2.layout, 2, "live layout stays Flypy while composing");
    assert!(cfg_mid2.mode_hint);
    assert!(cfg_mid2.config_gen > cfg_flypy.config_gen);

    let pick_out = match svc.handle(1, ClientMsg::Pick { ctx: 1, index: 0, allow_learning: false }, &auth) {
        Some(ServerMsg::Out(o)) => o,
        _ => panic!("expected ServerMsg::Out"),
    };
    assert!(pick_out.preedit.is_empty());
    let cfg_pinyin = svc.client_config();
    assert_eq!(cfg_pinyin.layout, 3, "Pick ending composition must promote deferred Pinyin engine");
    assert!(cfg_pinyin.mode_hint, "promotion must preserve newer live settings");
    assert!(cfg_pinyin.config_gen > cfg_mid2.config_gen, "promotion must advance config_gen monotonically");
    assert_eq!(pick_out.config_gen, cfg_pinyin.config_gen);
}

#[test]
fn ascii_mode_resets_when_composition_ends_or_owner_changes() {
    let auth = ConnAuth::default();

    // Case 1: English mixing off + unfinished syllable + SetAscii(true) drops preedit to empty.
    // Subsequent Chinese keys (same owner or another owner) must produce Bopomofo, never stay stuck in ASCII.
    let (svc, _) = make_service(Settings { english: false, prediction: false, ..Settings::default() });
    let o1 = send_key(&svc, 1, 1, ch('j'), &auth);
    assert_eq!(utf16_to_string(&o1.preedit), "ㄨ");
    let sa = match svc.handle(1, ClientMsg::SetAscii { ctx: 1, on: true, allow_learning: false }, &auth) {
        Some(ServerMsg::Out(o)) => o,
        _ => panic!("expected ServerMsg::Out"),
    };
    assert!(sa.preedit.is_empty());
    let next_same = send_key(&svc, 1, 1, ch('j'), &auth);
    assert_eq!(utf16_to_string(&next_same.preedit), "ㄨ", "same owner must not stay stuck in ASCII");
    assert_eq!(next_same.english_run_utf16_len, 0);

    // Case 2: English mixing on + SetAscii(true) while composing, then owner changes (Release / takeover)
    // and then commit via Enter — in both cases the next key must start in Chinese mode.
    let (svc2, _) = make_service(Settings { english: true, prediction: false, ..Settings::default() });
    let _ = send_key(&svc2, 1, 1, ch('s'), &auth);
    let _ = svc2.handle(1, ClientMsg::SetAscii { ctx: 1, on: true, allow_learning: false }, &auth);
    let run = send_key(&svc2, 1, 1, ch('a'), &auth);
    assert!(run.english_run_utf16_len > 0, "active composition stays in ASCII run");
    // Another window takes over without SetAscii(false):
    let other = send_key(&svc2, 2, 2, ch('j'), &auth);
    assert_eq!(utf16_to_string(&other.preedit), "ㄨ", "new owner must reset ASCII mode");
    assert_eq!(other.english_run_utf16_len, 0);
    // Commit an ASCII-mode composition via Enter, then type again:
    let _ = svc2.handle(2, ClientMsg::SetAscii { ctx: 2, on: true, allow_learning: false }, &auth);
    let _ = send_key(&svc2, 2, 2, key_enter(), &auth);
    let after_commit = send_key(&svc2, 2, 2, ch('j'), &auth);
    assert_eq!(utf16_to_string(&after_commit.preedit), "ㄨ", "ASCII mode must reset after Enter ends composition");
    assert_eq!(after_commit.english_run_utf16_len, 0);
}

#[test]
fn debug_trace_records_timeline_jobs_without_input_or_application_names() {
    let dir = std::env::temp_dir().join(format!("bopomola-mini-trace-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = Arc::new(MemoryStore::new(Settings { debug_trace: true, ..Settings::default() }));
    let tracer = Arc::new(DebugTracer::new(Some(dir.clone()), false));
    let settings = store.load().unwrap();
    let svc = InputService::new_with_tracer(shared_assets(), store.clone(), settings, None, None, None, tracer.clone())
        .unwrap();

    let auth = ConnAuth { exe_basename: Some("notepad.exe".to_owned()), ..ConnAuth::default() };
    // Type "你好" (ㄋㄧˇ ㄏㄠˇ -> s u 3 c l 3), wait for background rerank & pred jobs to finish, then Enter.
    for k in [ch('s'), ch('u'), ch('3'), ch('c'), ch('l'), ch('3')] {
        let _ = svc.handle(1, ClientMsg::Key { ctx: 1, key: k, allow_learning: true, left_context: Vec::new() }, &auth);
    }
    let me = Owner { conn: 1, ctx: 1 };
    svc.rerank_worker.wait_until_ready(me, Duration::from_secs(10));
    svc.pred_worker.wait_until_ready(me, Duration::from_secs(10));
    let _ = svc.handle(1, ClientMsg::Poll { ctx: 1, snap: 0 }, &auth);
    let _ = svc.handle(
        1,
        ClientMsg::Key { ctx: 1, key: key_enter(), allow_learning: true, left_context: Vec::new() },
        &auth,
    );

    // Private / password field (allow_learning = false): must record numeric metrics without plaintext.
    let _ =
        svc.handle(1, ClientMsg::Key { ctx: 2, key: ch('j'), allow_learning: false, left_context: Vec::new() }, &auth);
    let _ = svc.handle(
        1,
        ClientMsg::Key { ctx: 2, key: key_enter(), allow_learning: false, left_context: Vec::new() },
        &auth,
    );
    let (started, ready) = mpsc::channel();
    let (resume, gate) = mpsc::channel();
    let worker = BackgroundWorker::spawn_cancellable("trace-cancel", tracer, move |job, live, expected| {
        started.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(10)).unwrap();
        super::run_job_cancellable(job, live, expected)
    });
    worker.put(me, background_job());
    ready.recv_timeout(Duration::from_secs(10)).unwrap();
    worker.discard();
    resume.send(()).unwrap();
    drop(worker);

    // Live toggle OFF flushes and closes the trace file cleanly.
    store.write(SettingKey::DebugTrace, 0).unwrap();
    svc.on_settings_changed();

    let files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
        .collect();
    assert_eq!(files.len(), 1, "expected one rotated jsonl trace file");
    let content = std::fs::read_to_string(&files[0]).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    let start_line = lines.iter().find(|l| l.contains("\"ev\":\"session_start\"")).expect("missing session_start");
    for field in ["\"backend\":", "\"active_isa\":", "\"threads\":"] {
        assert!(start_line.contains(field), "session_start missing {field}");
    }
    assert!(lines.iter().any(|l| l.contains("\"ev\":\"session_end\"")), "missing session_end");
    assert!(lines.iter().any(|l| l.contains("\"ev\":\"key\"") && l.contains("\"preedit_utf16\":1")));
    assert!(!content.contains("notepad.exe"));
    for field in ["app", "key_ch", "key_kind", "modifiers", "left_ctx", "preedit", "commit", "cands_top", "top_words"] {
        assert!(!content.contains(&format!("\"{field}\":")), "unexpected trace field {field}");
    }
    assert!(lines.iter().any(|l| l.contains("\"ev\":\"rerank_job\"") && l.contains("\"outcome\":\"done_kept\"")));
    assert!(lines.iter().any(|l| l.contains("\"outcome\":\"cancelled\"") && l.contains("\"cancel_latency_us\":")));
    assert!(lines.iter().filter(|l| l.contains("\"ev\":\"rerank_job\"")).all(|line| {
        !["\"key\":", "\"shown_text\":", "\"picked_text\":", "\"cands\":"].iter().any(|k| line.contains(k))
    }));
    assert!(lines.iter().any(|l| l.contains("\"ev\":\"pred_job\"")), "missing pred_job");
    let private_key = lines
        .iter()
        .find(|l| l.contains("\"ev\":\"key\"") && l.contains("\"ctx\":2") && l.contains("\"redacted\":true"))
        .expect("missing redacted private key event");
    assert!(!private_key.contains("\"preedit\":"), "redacted key must not include plaintext preedit");
    assert!(!private_key.contains("\"key_ch\":"), "redacted key must omit key_ch");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cancellable_worker_flips_live_token_on_put_and_drop() {
    use super::worker::WorkerOutcome;
    use std::sync::atomic::AtomicUsize;

    const WAIT: Duration = Duration::from_secs(5);
    let me = Owner { conn: 1, ctx: 1 };
    let tracer = Arc::new(DebugTracer::new(None, false));
    let (started_tx, started_rx) = mpsc::channel();
    let cancelled_count = Arc::new(AtomicUsize::new(0));
    let cancelled_bg = Arc::clone(&cancelled_count);
    let seen = Arc::new(AtomicUsize::new(0));
    let seen_bg = Arc::clone(&seen);

    let worker = BackgroundWorker::spawn_cancellable("test-cancel-worker", tracer, move |job, live, expected| {
        let idx = seen_bg.fetch_add(1, Ordering::SeqCst);
        started_tx.send(idx).unwrap();
        if idx == 0 || idx == 2 {
            let deadline = std::time::Instant::now() + WAIT;
            while live.load(Ordering::Acquire) == expected {
                assert!(std::time::Instant::now() < deadline, "live_token never flipped for job {idx}");
                std::thread::sleep(Duration::from_millis(1));
            }
            cancelled_bg.fetch_add(1, Ordering::SeqCst);
            return WorkerOutcome::Cancelled(None);
        }
        WorkerOutcome::Completed(run_job(job))
    });

    let replacement = background_job();
    worker.put(me, background_job());
    assert_eq!(started_rx.recv_timeout(WAIT).unwrap(), 0);
    worker.put(me, replacement);
    assert_eq!(started_rx.recv_timeout(WAIT).unwrap(), 1);
    assert!(!worker.wait_until_ready(me, WAIT));
    assert!(worker.take_done(me).is_some(), "job 1 result must be delivered");
    assert_eq!(cancelled_count.load(Ordering::SeqCst), 1);

    worker.put(me, background_job());
    assert_eq!(started_rx.recv_timeout(WAIT).unwrap(), 2);
    drop(worker);
    assert_eq!(cancelled_count.load(Ordering::SeqCst), 2);
}

#[test]
fn unrelated_settings_reload_does_not_reload_custom_shuangpin_or_clear_composition() {
    use std::sync::atomic::AtomicUsize;

    let loads = Arc::new(AtomicUsize::new(0));
    let loads_bg = Arc::clone(&loads);
    let custom_ini = b"[schema]\nname=Custom\n[initial]\nzh=v\nch=i\nsh=u\n[final]\na=a\no=o\ne=e\ni=i\nu=u\nv=y\nai=l\nei=z\nui=v\nao=k\nou=b\niu=q\nie=x\nve=v\nue=t\ner=r\nan=j\nen=f\nin=n\nun=p\nvn=p\nang=h\neng=g\ning=;\nong=s\nia=w\nua=w\nuo=o\nian=m\nuan=r\nvan=r\niang=d\nuang=d\niong=s\niao=c\nuai=y\n[zero]\no=o\n".to_vec();
    let loader: super::ShuangpinLoader = Arc::new(move || {
        loads_bg.fetch_add(1, Ordering::SeqCst);
        Some(custom_ini.clone())
    });
    let s = Settings { layout: 2, shuangpin_scheme: 2, shuangpin_custom_gen: 1, ..Settings::default() };
    let store = Arc::new(MemoryStore::new(s));
    let svc =
        InputService::new(shared_assets(), Arc::clone(&store) as Arc<dyn SettingsStore>, None, None, Some(loader))
            .unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);

    let auth = ConnAuth::default();
    let before = send_key(&svc, 1, 1, ch('n'), &auth);
    assert!(!before.preedit.is_empty());

    store.write(SettingKey::ModeHint, 0).unwrap();
    svc.on_settings_changed();
    assert_eq!(loads.load(Ordering::SeqCst), 1, "unrelated reload must reuse cached custom scheme");
    let after = send_key(&svc, 1, 1, ch('i'), &auth);
    assert!(!after.took_over && !after.preedit.is_empty(), "active composition must stay intact");

    store.write(SettingKey::ShuangpinCustomGen, 2).unwrap();
    svc.on_settings_changed();
    assert_eq!(loads.load(Ordering::SeqCst), 2, "custom gen bump must reload scheme");

    assert!(!send_key(&svc, 1, 1, ch('n'), &auth).preedit.is_empty());
    store.write(SettingKey::ShuangpinScheme, 1).unwrap();
    store.write(SettingKey::Layout, 3).unwrap();
    svc.on_settings_changed();
    assert_eq!(svc.client_config().layout, 3, "a scheme reset must immediately install the rebuilt engine");
}

#[test]
fn load_failure_preserves_settings_and_skips_writes() {
    use bopomola_config::{AppProfiles, StoreError, WatchHandle};
    use std::sync::atomic::AtomicUsize;

    struct ToggleFailStore {
        inner: MemoryStore,
        fail_load: AtomicBool,
        writes: AtomicUsize,
        profile_writes: AtomicUsize,
    }

    impl SettingsStore for ToggleFailStore {
        fn load(&self) -> Result<Settings, StoreError> {
            if self.fail_load.load(Ordering::SeqCst) { Err(StoreError::AccessDenied) } else { self.inner.load() }
        }

        fn write(&self, key: SettingKey, value: u32) -> Result<(), StoreError> {
            self.writes.fetch_add(1, Ordering::SeqCst);
            self.inner.write(key, value)
        }

        fn app_profiles(&self) -> Result<AppProfiles, StoreError> {
            if self.fail_load.load(Ordering::SeqCst) {
                Err(StoreError::AccessDenied)
            } else {
                self.inner.app_profiles()
            }
        }

        fn set_app_profile(&self, exe: &str, mode: Option<ProfileMode>) -> Result<(), StoreError> {
            self.profile_writes.fetch_add(1, Ordering::SeqCst);
            self.inner.set_app_profile(exe, mode)
        }

        fn watch(&self, on_change: Box<dyn Fn() + Send>) -> WatchHandle {
            self.inner.watch(on_change)
        }
    }

    let mut initial = Settings { prediction: false, mode_hint: false, ..Settings::default() };
    initial.app_profiles.insert("notepad.exe".to_owned(), 0);
    let store = Arc::new(ToggleFailStore {
        inner: MemoryStore::new(initial),
        fail_load: AtomicBool::new(false),
        writes: AtomicUsize::new(0),
        profile_writes: AtomicUsize::new(0),
    });
    let svc =
        InputService::new(shared_assets(), Arc::clone(&store) as Arc<dyn SettingsStore>, None, None, None).unwrap();
    let desktop_auth = ConnAuth {
        may_toggle_app_chat: true,
        identity: Some(AppIdentity::from_name("notepad.exe")),
        exe_basename: Some("notepad.exe".to_owned()),
        ..ConnAuth::default()
    };
    let before = svc.client_config_for(&desktop_auth);
    assert!(!before.prediction && !before.mode_hint && before.app_chat_state == APP_CHAT_CHAT);

    store.fail_load.store(true, Ordering::SeqCst);
    let after_toggle = svc.handle(1, ClientMsg::MenuAction { action: MenuAction::TogglePrediction }, &desktop_auth);
    assert!(matches!(after_toggle, Some(ServerMsg::Config(c)) if c == before));
    svc.handle_menu_action(MenuAction::ToggleThisAppChat, &desktop_auth);
    svc.on_settings_changed();

    assert_eq!(store.writes.load(Ordering::SeqCst), 0);
    assert_eq!(store.profile_writes.load(Ordering::SeqCst), 0);
    assert!(svc.client_config_for(&desktop_auth) == before);
}
