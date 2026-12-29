use super::*;
use crate::service::context::context_map;
use bopomola_config::SimplifiedContextMode;
use std::collections::HashMap;

#[test]
fn context_uniqueness_precedes_vocabulary_filtering() {
    let characters = HashMap::from([
        ('發', '发'),
        ('髮', '发'),
        ('寧', '宁'),
        ('記', '记'),
        ('體', '体'),
        ('電', '电'),
        ('習', '习'),
        ('練', 'A'),
        ('B', '练'),
    ]);
    let reverse =
        HashMap::from([('发', '發'), ('记', '記'), ('体', '體'), ('电', '電'), ('习', '學'), ('A', '練'), ('练', 'B')]);
    let knows = |c| "發寧記體体習練B".contains(c);
    let first = context_map(SimplifiedContextMode::Unique, &characters, &reverse, knows);
    assert_eq!(first, HashMap::from([('记', '記'), ('宁', '寧'), ('习', '習')]));
    let unique = context_map(SimplifiedContextMode::Bidirectional, &characters, &reverse, knows);
    assert_eq!(unique, HashMap::from([('记', '記')]));
}

#[test]
fn picking_a_traditional_candidate_only_simplifies_the_commit() {
    let dir = LearningDir::new("simplified-pick");
    let settings = Settings {
        simplified_output: true,
        simplified_phrases: true,
        prediction: false,
        rerank: false,
        ..Settings::default()
    };
    let (svc, _) = make_service_with(settings, Some(dir.0.clone()));
    learning_key(&svc, ch('a'), "记忆");
    learning_key(&svc, ch('8'), "");
    learning_key(&svc, ch('3'), "");
    let window = learning_key(&svc, Key { kind: 10, ch: 0, modifiers: 0 }, "");
    let index = window.candidates.iter().position(|c| utf16_to_string(c) == "碼").expect("traditional choice");
    let pick = ClientMsg::Pick { ctx: 1, shown_snap: 0, index: index as u32, allow_learning: true };
    let Some(ServerMsg::Out(picked)) = svc.handle(1, pick, &ConnAuth::default()) else { panic!("missing pick") };
    assert!(picked.commit.is_empty() && utf16_to_string(&picked.preedit) == "碼");
    let committed = learning_key(&svc, key_enter(), "");
    assert!(utf16_to_string(&committed.commit) == "码");
    assert!(dir.words() == ["碼"]);
    let slot = svc.slot.lock().unwrap();
    assert!(matches!(slot.engine.learner().records(), [record] if record.context == "记忆" && record.word == "碼"));
}

#[test]
fn a_mode_switch_rejects_detached_results_but_keeps_new_work() {
    let (svc, store) = make_service(Settings { prediction: false, simplified_output: true, ..Settings::default() });
    let auth = ConnAuth::default();
    let me = Owner { conn: 1, ctx: 1 };
    send_key_ctx(&svc, 1, 1, ch('u'), "宁馆记忆", &auth);
    send_key(&svc, 1, 1, ch('4'), &auth);
    assert!(!svc.rerank_worker.wait_until_ready(me, Duration::from_secs(30)));
    let detached = svc.rerank_worker.take_done(me).expect("result before slot lock");
    assert!(matches!(&detached, bopomola_engine::api::JobResult::Rerank(r) if r.keys() == ["宁馆记忆"]));
    let cfg = svc.client_config();
    let set_mode = |mode: SimplifiedContextMode| {
        store.write(SettingKey::SimplifiedContextMode, mode as u32).unwrap();
        svc.on_settings_changed();
        assert!(svc.client_config() == cfg);
    };
    set_mode(SimplifiedContextMode::Variants);
    assert!(svc.slot.lock().unwrap().engine.apply_job(detached).unwrap().is_none());
    assert!(matches!(svc.handle_poll(me, 0).what, PollResult::Idle));

    for (mode, expected) in [
        (SimplifiedContextMode::Variants, "宁館記憶"),
        (SimplifiedContextMode::Bidirectional, "宁馆記憶"),
        (SimplifiedContextMode::Unique, "寧馆記憶"),
        (SimplifiedContextMode::Off, "宁馆记忆"),
    ] {
        set_mode(mode);
        for c in "su3".chars() {
            send_key(&svc, 1, 1, ch(c), &auth);
        }
        assert!(!svc.rerank_worker.wait_until_ready(me, Duration::from_secs(30)));
        let done = svc.rerank_worker.take_done(me).expect("context result");
        assert!(matches!(&done, bopomola_engine::api::JobResult::Rerank(r) if r.keys() == [expected]));
    }
    store.write(SettingKey::SimplifiedContextMode, SimplifiedContextMode::Variants as u32).unwrap();
    store.write(SettingKey::Layout, 3).unwrap();
    svc.on_settings_changed();
    assert_eq!(svc.client_config().layout, 0);

    for c in "su3".chars() {
        send_key(&svc, 1, 1, ch(c), &auth);
    }
    assert!(svc.rerank_worker.pending(me));
    store.write(SettingKey::SimplifiedPhrases, 1).unwrap();
    svc.on_settings_changed();
    assert!(svc.rerank_worker.pending(me));
    assert!(!svc.rerank_worker.wait_until_ready(me, Duration::from_secs(30)));
    assert!(
        matches!(svc.rerank_worker.take_done(me), Some(bopomola_engine::api::JobResult::Rerank(r)) if r.keys() == ["宁館記憶"])
    );
    for c in "cl3".chars() {
        send_key(&svc, 1, 1, ch(c), &auth);
    }
    assert!(svc.rerank_worker.pending(me));
    store.write(SettingKey::SimplifiedOutput, 0).unwrap();
    svc.on_settings_changed();
    assert!(!svc.rerank_worker.pending(me));
    store.write(SettingKey::DemoteSensitive, 0).unwrap();
    svc.on_settings_changed();
    store.write(SettingKey::SimplifiedOutput, 1).unwrap();
    store.write(SettingKey::DemoteSensitive, 1).unwrap();
    svc.on_settings_changed();
    assert!(svc.rerank_worker.pending(me));
    let commit = send_key(&svc, 1, 1, key_enter(), &auth);
    assert!(!commit.core_error && !commit.commit.is_empty());
    assert_eq!(svc.client_config().layout, 3);
}
