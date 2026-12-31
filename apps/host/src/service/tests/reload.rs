use super::*;
use crate::service::worker::WorkerOutcome;
use crate::service::{UserFiles, run_job_cancellable};
use bopomola_config::{AppProfiles, StoreError, WatchHandle};
use bopomola_engine::user_words::{Entry, UserWords};
use std::sync::atomic::AtomicUsize;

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
    for k in [ch('s'), ch('u'), ch('3'), ch('c'), ch('l'), ch('3')] {
        let _ = svc.handle(
            1,
            ClientMsg::Key {
                ctx: 1,
                shown_snap: 0,
                key: k,
                allow_learning: true,
                full_width: false,
                left_context: Vec::new(),
            },
            &auth,
        );
    }
    let me = Owner { conn: 1, ctx: 1 };
    svc.rerank_worker.wait_until_ready(me, Duration::from_secs(10));
    svc.pred_worker.wait_until_ready(me, Duration::from_secs(10));
    let _ = svc.handle(1, ClientMsg::Poll { ctx: 1, snap: 0 }, &auth);
    let _ = svc.handle(
        1,
        ClientMsg::Key {
            ctx: 1,
            shown_snap: 0,
            key: key_enter(),
            allow_learning: true,
            full_width: false,
            left_context: Vec::new(),
        },
        &auth,
    );

    let _ = svc.handle(
        1,
        ClientMsg::Key {
            ctx: 2,
            shown_snap: 0,
            key: ch('j'),
            allow_learning: false,
            full_width: false,
            left_context: Vec::new(),
        },
        &auth,
    );
    let _ = svc.handle(
        1,
        ClientMsg::Key {
            ctx: 2,
            shown_snap: 0,
            key: key_enter(),
            allow_learning: false,
            full_width: false,
            left_context: Vec::new(),
        },
        &auth,
    );
    let (started, ready) = mpsc::channel();
    let (resume, gate) = mpsc::channel();
    let worker = BackgroundWorker::spawn_cancellable("trace-cancel", tracer, move |job, live, expected| {
        started.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(10)).unwrap();
        run_job_cancellable(job, live, expected)
    });
    worker.put(me, background_job(), Default::default());
    ready.recv_timeout(Duration::from_secs(10)).unwrap();
    worker.discard();
    resume.send(()).unwrap();
    drop(worker);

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
    worker.put(me, background_job(), Default::default());
    assert_eq!(started_rx.recv_timeout(WAIT).unwrap(), 0);
    worker.put(me, replacement, Default::default());
    assert_eq!(started_rx.recv_timeout(WAIT).unwrap(), 1);
    assert!(!worker.wait_until_ready(me, WAIT));
    assert!(worker.take_done(me).is_some(), "job 1 result must be delivered");
    assert_eq!(cancelled_count.load(Ordering::SeqCst), 1);

    worker.put(me, background_job(), Default::default());
    assert_eq!(started_rx.recv_timeout(WAIT).unwrap(), 2);
    drop(worker);
    assert_eq!(cancelled_count.load(Ordering::SeqCst), 2);
}

#[test]
fn user_files_are_read_again_only_when_they_changed() {
    let loads = Arc::new(AtomicUsize::new(0));
    let loads_bg = Arc::clone(&loads);
    let custom_ini = b"[schema]\nname=Custom\n[initial]\nzh=v\nch=i\nsh=u\n[final]\na=a\no=o\ne=e\ni=i\nu=u\nv=y\nai=l\nei=z\nui=v\nao=k\nou=b\niu=q\nie=x\nve=v\nue=t\ner=r\nan=j\nen=f\nin=n\nun=p\nvn=p\nang=h\neng=g\ning=;\nong=s\nia=w\nua=w\nuo=o\nian=m\nuan=r\nvan=r\niang=d\nuang=d\niong=s\niao=c\nuai=y\n[zero]\no=o\n".to_vec();
    let word_reads = Arc::new(AtomicUsize::new(0));
    let word_reads_bg = Arc::clone(&word_reads);
    let files = UserFiles {
        shuangpin: Box::new(move || {
            loads_bg.fetch_add(1, Ordering::SeqCst);
            Some(custom_ini.clone())
        }),
        user_words: Box::new(move || match word_reads_bg.fetch_add(1, Ordering::SeqCst) {
            0 => Ok(UserWords::default()),
            1 => {
                let mut words = UserWords::default();
                words.insert(Entry::new("ㄋㄧˇ ㄋㄧˋ", "妳匿").unwrap()).unwrap();
                Ok(words)
            }
            _ => Err("FileRefused"),
        }),
    };
    let s = Settings { layout: 2, shuangpin_scheme: 2, shuangpin_custom_gen: 1, ..Settings::default() };
    let store = Arc::new(MemoryStore::new(s));
    let svc = InputService::new(shared_assets(), Arc::clone(&store) as Arc<dyn SettingsStore>, None, None, Some(files))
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

    // A program without access to the learned words has the user's own.
    let sandboxed = ConnAuth { may_learn_read: false, may_learn_write: false, ..ConnAuth::default() };
    let offered = |generation: u32| {
        store.write(SettingKey::UserWordsGen, generation).unwrap();
        svc.on_settings_changed();
        let mut shown = Vec::new();
        for c in "nini".chars() {
            shown = send_key(&svc, 2, 1, ch(c), &sandboxed).candidates;
        }
        send_key(&svc, 2, 1, Key { kind: 6, ch: 0, modifiers: 0 }, &sandboxed);
        shown.iter().any(|c| utf16_to_string(c) == "妳匿")
    };
    assert!(!offered(0));
    assert_eq!(word_reads.load(Ordering::SeqCst), 1, "unrelated reload must reuse the words");
    assert!(offered(1));
    assert!(offered(2), "words must stay when the file cannot be read");
    assert_eq!(word_reads.load(Ordering::SeqCst), 3);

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
