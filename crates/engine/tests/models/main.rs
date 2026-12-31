mod mini_behaviors;

use bopomola_engine::api::{
    Assets, BuildConfig, CandidateConfig, EnglishConfig, KeyConfig, LiveConfig, PunctConfig, ToleranceConfig,
};
use bopomola_engine::engine::{AssetMode, Engine, Key, KeyKind, Layout, MOD_SHIFT, PACK_ALL, PACK_ASTRO, ResetMode};
use bopomola_engine::flypy::{ShuangpinScheme, strip_tone};
use bopomola_engine::lm::Profile;
use bopomola_engine::tinylm::RerankLevel;
use bopomola_engine::user_words::{Entry, UserWords};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn lm_dir() -> PathBuf {
    root().join("data/lm")
}

fn lex_dir() -> PathBuf {
    root().join("data/lexicon")
}

fn packs_dir() -> PathBuf {
    root().join("data/packs")
}

fn temp_dir(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "bopomola-models-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn type_keys(e: &mut Engine, keys: &str) {
    for ch in keys.chars() {
        let k = if ch == ' ' { Key::new(KeyKind::Space) } else { Key::ch(ch, 0) };
        e.key(k).unwrap();
    }
}

fn shared_mem_assets() -> &'static Arc<Assets> {
    static ASSETS: OnceLock<Arc<Assets>> = OnceLock::new();
    ASSETS.get_or_init(|| Assets::load(&root(), AssetMode::MemoryFirst).unwrap())
}

fn load_full_engine(mode: AssetMode) -> Engine {
    let mut e = if mode == AssetMode::MemoryFirst {
        Engine::new_shared(mini_behaviors::shared_standard_lm(), Layout::Standard, None).unwrap()
    } else {
        let mut e = Engine::new_with_mode(&lex_dir(), Layout::Standard, None, mode).unwrap();
        e.load_lm(&lm_dir().join("bigram.sjlm")).unwrap();
        e
    };
    e.load_tinylm(&lm_dir().join("tinylm.sjtl")).unwrap();
    e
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
fn memory_first_and_speed_first_produce_identical_decode_rerank_and_prediction() {
    let mut mem = load_full_engine(AssetMode::MemoryFirst);
    let mut spd = load_full_engine(AssetMode::SpeedFirst);

    for e in [&mut mem, &mut spd] {
        e.set_rerank(true).unwrap();
        e.set_prediction(true).unwrap();
        e.set_pred_async(true);
        e.set_pred_model(true);
    }

    let script = "rup wu0 wu0 fu45p cl3";
    let (mut last_mem, mut last_spd) = (String::new(), String::new());
    let mut rerank_jobs = 0usize;
    let mut model_scored_preds = 0usize;
    for ch in script.chars() {
        let k = if ch == ' ' { Key::new(KeyKind::Space) } else { Key::ch(ch, 0) };
        let om = mem.key(k).unwrap();
        let os = spd.key(k).unwrap();
        assert_eq!(om.preedit, os.preedit);
        assert_eq!(om.candidates, os.candidates);
        last_mem = om.preedit;
        last_spd = os.preedit;

        match (mem.take_rerank_job(), spd.take_rerank_job()) {
            (Some(jm), Some(js)) => {
                rerank_jobs += 1;
                let rm = jm.run();
                let rs = js.run();
                assert_eq!(rm.picks(), rs.picks());
                match (mem.apply_rerank(rm).unwrap(), spd.apply_rerank(rs).unwrap()) {
                    (Some(am), Some(as_)) => {
                        assert_eq!(am.preedit, as_.preedit);
                        last_mem = am.preedit;
                        last_spd = as_.preedit;
                    }
                    (None, None) => {}
                    (m, s) => {
                        panic!("apply_rerank diverged: mem={} spd={}", m.is_some(), s.is_some())
                    }
                }
            }
            (None, None) => {}
            (m, s) => {
                panic!("take_rerank_job diverged: mem={} spd={}", m.is_some(), s.is_some())
            }
        }
        match (mem.take_pred_job(), spd.take_pred_job()) {
            (Some(pm), Some(ps)) => {
                let rm = pm.run();
                let rs = ps.run();
                assert_eq!(rm.model_scored(), rs.model_scored());
                if rm.model_scored() {
                    model_scored_preds += 1;
                }
                match (mem.apply_pred_job(rm).unwrap(), spd.apply_pred_job(rs).unwrap()) {
                    (Some(am), Some(as_)) => {
                        assert_eq!(am.candidates, as_.candidates);
                    }
                    (None, None) => {}
                    (m, s) => {
                        panic!("apply_pred_job diverged: mem={} spd={}", m.is_some(), s.is_some())
                    }
                }
            }
            (None, None) => {}
            (m, s) => panic!("take_pred_job diverged: mem={} spd={}", m.is_some(), s.is_some()),
        }
    }
    assert!(rerank_jobs > 0, "expected at least one rerank job");
    assert!(model_scored_preds > 0, "expected at least one TinyLM-scored prediction job");
    assert_eq!(last_mem, "今天天氣真好");
    assert_eq!(last_spd, "今天天氣真好");

    let cm = mem.key(Key::new(KeyKind::Enter)).unwrap();
    let cs = spd.key(Key::new(KeyKind::Enter)).unwrap();
    assert_eq!(cm.commit, "今天天氣真好");
    assert_eq!(cs.commit, "今天天氣真好");
    assert!(cm.preedit.is_empty() && cs.preedit.is_empty());
}

#[test]
fn assets_load_install_dir_and_background_rerank_lifecycle() {
    let r = root();
    let assets = shared_mem_assets();
    assert_eq!(assets.install_dir(), r.as_path());
    check_background_rerank(assets);
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
#[ignore = "requires a packaged installation; run by scripts/check-installer.ps1"]
fn installed_onednn_rerank() {
    use bopomola_engine::tinylm::{Backend, InferenceBackend, RerankThreads};

    let dir = PathBuf::from(std::env::var_os("BOPOMOLA_TEST_INSTALL_DIR").expect("missing installation path"));
    let dll = dir.join("dnnl.dll");
    assert!(dll.is_file());
    let supported = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    let expected = if supported { Backend::OneDnn } else { Backend::Plain };
    for mode in [AssetMode::MemoryFirst, AssetMode::SpeedFirst] {
        let assets =
            Assets::load_with_options(&dir, mode, InferenceBackend::OneDnn(&dll), RerankThreads::Single).unwrap();
        assert_eq!(assets.tinylm_backend(), expected, "{mode:?}");
        check_background_rerank(&assets);
        let dual = Assets::load_with_options(&dir, mode, InferenceBackend::OneDnn(&dll), RerankThreads::Dual).unwrap();
        assert_eq!(dual.tinylm_backend(), expected);
        compare_rerank_threads(&assets, &dual);
        println!("Installed TinyLM backend ({mode:?}): {}", assets.tinylm_backend().as_str());
    }
}

#[test]
fn rust_and_int8_rerank_threads_agree() {
    use bopomola_engine::tinylm::{Backend, InferenceBackend, RerankThreads};

    let cache = temp_dir("dual-engine");
    let dll = cache.join("absent.dll");
    for request in [InferenceBackend::Rust, InferenceBackend::Int8 { cache_dir: Some(&cache), fallback_dll: &dll }] {
        let single = if matches!(request, InferenceBackend::Rust) {
            Arc::clone(shared_mem_assets())
        } else {
            Assets::load_with_options(&root(), AssetMode::MemoryFirst, request, RerankThreads::Single).unwrap()
        };
        let dual = Assets::load_with_options(&root(), AssetMode::MemoryFirst, request, RerankThreads::Dual).unwrap();
        assert_eq!(single.backend_status(), dual.backend_status());
        if matches!(request, InferenceBackend::Int8 { .. }) {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                assert_eq!(dual.tinylm_backend(), Backend::Int8);
            }
        } else {
            assert_eq!(dual.tinylm_backend(), Backend::Plain);
        }
        compare_rerank_threads(&single, &dual);
    }
    fs::remove_dir_all(cache).unwrap();
}

fn compare_rerank_threads(single: &Assets, dual: &Assets) {
    use bopomola_engine::api::{is_debug_trace_enabled, set_debug_trace_enabled};
    use bopomola_engine::tinylm::RerankThreads;
    use std::sync::Mutex;

    static TRACE_LOCK: Mutex<()> = Mutex::new(());
    struct TraceGuard(bool);
    impl Drop for TraceGuard {
        fn drop(&mut self) {
            set_debug_trace_enabled(self.0);
        }
    }

    assert_eq!(single.rerank_threads(), Some(RerankThreads::Single));
    assert_eq!(dual.rerank_threads(), Some(RerankThreads::Dual));
    let mut a = rerank_engine(single);
    let mut b = rerank_engine(dual);
    let mut parallel = false;
    let _lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _trace_guard = TraceGuard(is_debug_trace_enabled());
    set_debug_trace_enabled(true);
    for ch in "rup wu0 wu0 fu45p cl3".chars() {
        let key = if ch == ' ' { Key::new(KeyKind::Space) } else { Key::ch(ch, 0) };
        let (ka, kb) = (a.key(key).unwrap(), b.key(key).unwrap());
        assert!(ka.candidates == kb.candidates && ka.preedit == kb.preedit);
        let (ja, jb) = (a.take_rerank_job(), b.take_rerank_job());
        assert_eq!(ja.is_some(), jb.is_some());
        if let (Some(ja), Some(jb)) = (ja, jb) {
            let (ra, rb) = (ja.run(), jb.run());
            assert_eq!(ra.picks(), rb.picks());
            let (ta, tb) = (&ra.trace().unwrap().stretches, &rb.trace().unwrap().stretches);
            assert_eq!(ta.len(), tb.len());
            for (x, y) in ta.iter().zip(tb) {
                assert_eq!(x.winner_pos, y.winner_pos);
                assert_eq!(x.delta.to_bits(), y.delta.to_bits());
                assert_eq!(x.eligible, y.eligible);
                for (l, r) in [(&x.ll, &y.ll), (&x.fused, &y.fused)] {
                    assert_eq!(l.as_ref().map(Vec::len), r.as_ref().map(Vec::len));
                    assert!(l.iter().flatten().zip(r.iter().flatten()).all(|(u, v)| u.to_bits() == v.to_bits()));
                }
                if let Some(t) = &x.tinylm {
                    assert_eq!((t.dual_linear_calls, t.dual_logits_calls), (0, 0));
                }
                if let Some(t) = &y.tinylm {
                    parallel |= t.dual_linear_calls > 0 && t.dual_logits_calls > 0;
                }
            }
            let (oa, ob) = (a.apply_rerank(ra).unwrap(), b.apply_rerank(rb).unwrap());
            assert_eq!(oa.is_some(), ob.is_some());
            if let (Some(x), Some(y)) = (oa, ob) {
                assert!(x.candidates == y.candidates && x.preedit == y.preedit);
            }
        }
    }
    assert!(parallel, "expected two-thread linear and logits products");
    assert!(a.key(Key::new(KeyKind::Enter)).unwrap().commit == b.key(Key::new(KeyKind::Enter)).unwrap().commit);
}

fn rerank_live() -> LiveConfig {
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
        rerank: Some(RerankLevel::Standard),
        demote_sensitive: true,
        profile: Profile::Chat,
    }
}

fn rerank_engine(assets: &Assets) -> Engine {
    Engine::from_assets(assets, &BuildConfig::new(Layout::Standard, 0), &rerank_live()).unwrap()
}

fn check_background_rerank(assets: &Assets) {
    let mut e = rerank_engine(assets);
    type_keys(&mut e, "su3cl3");
    let stale_job = e.take_rerank_job().expect("LiveConfig rerank must produce a background job");

    type_keys(&mut e, "w0 ");
    let stale_res = stale_job.run();
    assert!(e.apply_rerank(stale_res).unwrap().is_none(), "superseded rerank job must not apply");

    let fresh_job = e.take_rerank_job().expect("advancing composition must produce a fresh rerank job");
    let fresh_res = fresh_job.run();
    let applied = e.apply_rerank(fresh_res).unwrap().expect("current rerank job must apply");
    assert!(!applied.preedit.is_empty());

    e.reset(ResetMode::Discard);
    type_keys(&mut e, "su3cl3w0 ");
    let job = e.take_rerank_job().unwrap();
    e.set_english(true).unwrap();
    e.key(Key::ch('k', bopomola_engine::engine::MOD_SHIFT)).unwrap();
    let preview = e.key(Key::new(KeyKind::Tab)).unwrap();
    assert_eq!(preview.selected, Some(0));
    assert!(e.apply_rerank(job.run()).unwrap().is_none());
    let cancelled = e.key(Key::new(KeyKind::Esc)).unwrap();
    assert_eq!(cancelled.preedit, format!("{}K", applied.preedit));
    assert!(e.take_rerank_job().is_none(), "a completed rerank should not run again");
}

#[test]
fn binary_indexes_mmap_matches_text_build() {
    let dir = temp_dir("mmap-equiv");
    let copy_lex = dir.join("lexicon");
    let copy_lm = dir.join("lm");
    fs::create_dir_all(&copy_lex).unwrap();
    fs::create_dir_all(&copy_lm).unwrap();

    for entry in fs::read_dir(lex_dir()).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            let name = p.file_name().unwrap();
            if name != "lexicon-core.sjlx" && name != "predidx-core.sjpi" {
                let dst = copy_lex.join(name);
                fs::hard_link(&p, &dst).or_else(|_| fs::copy(&p, &dst).map(|_| ())).unwrap();
            }
        }
    }
    for name in ["bigram.sjlm", "classes.sjc", "kn.sjkn", "trigram.sjt3"] {
        let p = lm_dir().join(name);
        let dst = copy_lm.join(name);
        fs::hard_link(&p, &dst).or_else(|_| fs::copy(&p, &dst).map(|_| ())).unwrap();
    }

    let mut text_e = Engine::new(&copy_lex, Layout::Standard).unwrap();
    text_e.load_lm(&copy_lm.join("bigram.sjlm")).unwrap();
    assert_eq!(text_e.lexicon_source(), "text");
    assert_eq!(text_e.predidx_source(), "text");
    assert_eq!(text_e.lmidx_source(), "mmap");

    let sjlx_bytes = bopomola_engine::lexbin::build_image(&copy_lex).unwrap();
    bopomola_engine::lexbin::write_atomic(&copy_lex.join("lexicon-core.sjlx"), &sjlx_bytes).unwrap();
    let sjpi_bytes = bopomola_engine::predidx::build_image(&copy_lex, &copy_lm.join("bigram.sjlm")).unwrap();
    bopomola_engine::lexbin::write_atomic(&copy_lex.join("predidx-core.sjpi"), &sjpi_bytes).unwrap();

    let mut mmap_e = Engine::new(&copy_lex, Layout::Standard).unwrap();
    mmap_e.load_lm(&copy_lm.join("bigram.sjlm")).unwrap();
    assert_eq!(mmap_e.lexicon_source(), "mmap");
    assert_eq!(mmap_e.predidx_source(), "mmap");
    assert_eq!(mmap_e.lmidx_source(), "mmap");

    for ch in "su3cl3".chars() {
        let ot = text_e.key(Key::ch(ch, 0)).unwrap();
        let om = mmap_e.key(Key::ch(ch, 0)).unwrap();
        assert_eq!(ot.preedit, om.preedit);
        assert_eq!(ot.candidates, om.candidates);
    }

    drop(mmap_e);
    drop(text_e);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_english_table_loads_from_data_folder_and_handles_missing_or_bad() {
    let shipped = fs::read_to_string(lex_dir().join("english.tsv")).unwrap();
    assert!(shipped.len() <= 6_000_000);

    let dir = temp_dir("auto-english");
    fs::write(dir.join("mcbpmf-data.txt"), "ㄅㄚ 八 -2.0\n").unwrap();
    for name in ["overlay-add", "sandhi-add", "names-add", "variant-order", "rerank-protect", "demote", "std-exempt"] {
        fs::write(dir.join(format!("{name}.tsv")), "").unwrap();
    }

    let build = |d: &Path| {
        let mut e = Engine::new(d, Layout::Standard).unwrap();
        e.set_english(true).unwrap();
        e.set_english_overwrite(false).unwrap();
        e
    };

    assert!(!build(&dir).auto_table_loaded(), "absent english.tsv leaves table unloaded");

    fs::write(dir.join("english.tsv"), "T\t10\nN\t1\nE\tOK\t1\n").unwrap();
    assert!(!build(&dir).auto_table_loaded(), "malformed english.tsv fails softly without error");

    fs::copy(lex_dir().join("english.tsv"), dir.join("english.tsv")).unwrap();
    let mut e = build(&dir);
    assert!(e.auto_table_loaded());
    e.load_lm(&lm_dir().join("bigram.sjlm")).unwrap();
    let shared = e.share().unwrap();
    let e2 = Engine::new_shared(&shared, Layout::Standard, None).unwrap();
    assert!(e2.auto_table_loaded(), "shared engine preserves auto-english table");

    drop(e2);
    drop(shared);
    drop(e);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn packs_layer_and_rerank_protect_load_cleanly() {
    let pdir = packs_dir();
    let mut live = default_live();
    live.rerank = Some(RerankLevel::Standard);
    let mut e = Engine::from_assets(shared_mem_assets(), &BuildConfig::new(Layout::Standard, PACK_ALL), &live).unwrap();

    assert!(Engine::new_with_packs(&lex_dir(), Layout::Standard, Some((&pdir, 1u32 << 31))).is_err());

    let check = |e: &mut Engine, keys: &str, first: &str, expected: &str| {
        type_keys(e, keys);
        assert_eq!(e.current_output().preedit, first);
        let job = e.take_rerank_job().expect("rerank homophones");
        e.apply_rerank(job.run()).unwrap();
        let committed = e.key(Key::new(KeyKind::Enter)).unwrap();
        assert_eq!(committed.commit, expected);
        assert!(committed.preedit.is_empty());
    };
    check(&mut e, "1i zj6", "波幅", "波夫");

    let shared = e.share().unwrap();
    let dir = temp_dir("astro-protect");
    fs::write(dir.join("astro-add.tsv"), "ㄅㄧㄢˋ-ㄌㄧˋ-ㄉㄧㄢˋ\t弁利電\t-0.8\tastro\n").unwrap();
    let check_pack = |expected| {
        let mut e = Engine::new_shared(&shared, Layout::Standard, Some((&dir, PACK_ASTRO))).unwrap();
        e.apply(&live).unwrap();
        check(&mut e, "1u04xu42u04", "弁利電", expected);
    };
    check_pack("便利店");
    fs::write(dir.join("astro-protect.tsv"), "弁利電\tㄅㄧㄢˋ ㄌㄧˋ ㄉㄧㄢˋ\tpin\n").unwrap();
    check_pack("弁利電");

    // A row marked `whole` lets the rerank choose as soon as the word is part of a sentence. `E` opens an English run, `<` deletes it.
    const CASES: [(Layout, &str, bool); 9] = [
        (Layout::Standard, "1u04xu42u04", true),
        (Layout::Standard, "，1u04xu42u04", true),
        (Layout::Standard, "1u04xu42u04，", true),
        (Layout::Standard, "fm41u04xu42u04", false),
        (Layout::Standard, "1u04xu42u04E", false),
        (Layout::Standard, "1u04xu42u04E<", true),
        (Layout::Flypy, "bmlidm", true),
        (Layout::Flypy, "bmlidmq", false),
        (Layout::Flypy, "qubmlidm", false),
    ];
    let holds = |layout, keys: &str| {
        let mut e = Engine::new_shared(&shared, layout, Some((&dir, PACK_ASTRO))).unwrap();
        e.apply(&live).unwrap();
        e.set_english(true).unwrap();
        let mut shown = String::new();
        for c in keys.chars() {
            let key = match c {
                '，' => Key::ch(',', MOD_SHIFT),
                'E' => Key::ch('e', MOD_SHIFT),
                '<' => Key::new(KeyKind::Backspace),
                c => Key::ch(c, 0),
            };
            shown = e.key(key).unwrap().preedit;
            let reranked = e.take_rerank_job().and_then(|job| e.apply_rerank(job.run()).unwrap());
            shown = reranked.map_or(shown, |o| o.preedit);
        }
        assert!(shown.contains("弁利電") || shown.contains("便利店"), "{keys}: {shown}");
        shown.contains("弁利電")
    };
    for (mark, expected) in [("\twhole", None), ("", Some(true))] {
        fs::write(dir.join("astro-protect.tsv"), format!("弁利電\tㄅㄧㄢˋ ㄌㄧˋ ㄉㄧㄢˋ\tpin{mark}\n")).unwrap();
        for (layout, keys, alone) in CASES {
            assert_eq!(holds(layout, keys), expected.unwrap_or(alone), "{keys}{mark}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn pinyin_decode_and_abbreviation_prediction_with_lm() {
    let mut py = Engine::new_shared(mini_behaviors::shared_standard_lm(), Layout::Pinyin, None).unwrap();
    let mut last = None;
    for ch in "nihao".chars() {
        last = Some(py.key(Key::ch(ch, 0)).unwrap());
    }
    let snap = last.unwrap();
    assert!(snap.candidates.iter().any(|c| c == "你好"));
    let out = py.key(Key::new(KeyKind::Enter)).unwrap();
    assert!(out.handled);
    assert_eq!(out.commit, "nihao");
    assert!(out.preedit.is_empty());

    for ch in "nihao".chars() {
        py.key(Key::ch(ch, 0)).unwrap();
    }
    let chosen = py.key(Key::new(KeyKind::Space)).unwrap();
    assert!(chosen.handled);
    assert_eq!(chosen.commit, "你好");
    assert!(chosen.preedit.is_empty());

    let mut abbr = Engine::new_shared(mini_behaviors::shared_standard_lm(), Layout::Standard, None).unwrap();
    abbr.set_prediction(true).unwrap();
    abbr.set_abbreviation(true).unwrap();
    let o1 = abbr.key(Key::ch('s', 0)).unwrap();
    let o2 = abbr.key(Key::ch('c', 0)).unwrap();
    assert!(o1.handled && o2.handled);
    assert_eq!(o2.preedit, "ㄋㄏ");
    assert!(!o2.candidates.is_empty());
    let after = abbr.set_abbreviation(false).unwrap();
    assert!(after.preedit.is_empty());

    abbr.set_abbreviation(true).unwrap();
    abbr.key(Key::ch('s', 0)).unwrap();
    let o3 = abbr.key(Key::ch('c', 0)).unwrap();
    assert_eq!(o3.preedit, "ㄋㄏ");
    let after_pred_off = abbr.set_prediction(false).unwrap();
    assert!(after_pred_off.preedit.is_empty());
    abbr.key(Key::ch('s', 0)).unwrap();
    let o4 = abbr.key(Key::ch('c', 0)).unwrap();
    assert_eq!(o4.preedit, "ㄏ");
    abbr.reset(ResetMode::Discard);
}

fn type_readings(e: &mut Engine, layout: Layout, live: &LiveConfig, readings: &str) {
    e.apply(live).unwrap();
    for syllable in readings.split(' ') {
        let body = strip_tone(syllable);
        if layout == Layout::Flypy {
            let ((a, b), _) = live.shuangpin.iter_pairs().find(|(_, bodies)| bodies.contains(&body)).unwrap();
            type_keys(e, &format!("{a}{b}"));
        } else {
            let tone = syllable[body.len()..].chars().next().map_or(' ', |t| layout.key_of_tone(t).unwrap());
            type_keys(e, &body.chars().map(|c| layout.key_of_symbol(c).unwrap()).chain([tone]).collect::<String>());
        }
    }
}

#[test]
fn user_words_are_typed_in_a_sentence_and_listed_newest_first() {
    let mut words = UserWords::default();
    for word in ["杜毓湛", "度預站"] {
        words.insert(Entry::new("ㄉㄨˋ ㄩˋ ㄓㄢˋ", word).unwrap()).unwrap();
    }
    let without = rerank_live();
    let with = LiveConfig { user_words: Arc::new(words), ..rerank_live() };
    for layout in [Layout::Standard, Layout::Flypy] {
        let mut e = Engine::from_assets(shared_mem_assets(), &BuildConfig::new(layout, 0), &without).unwrap();
        e.set_learning_read(false);
        let mut list = |live: &LiveConfig| {
            type_readings(&mut e, layout, live, "ㄉㄨˋ ㄩˋ ㄓㄢˋ");
            let candidates = e.key(Key::new(KeyKind::Down)).unwrap().candidates;
            e.reset(ResetMode::Discard);
            candidates
        };
        let before = list(&without);
        assert_eq!(list(&with)[..2], ["度預站", "杜毓湛"]);
        assert_eq!(list(&without), before);

        type_readings(&mut e, layout, &with, "ㄨㄛˇ ㄗㄞˋ ㄉㄥˇ ㄉㄨˋ ㄩˋ ㄓㄢˋ ㄏㄨㄟˊ ㄌㄞˊ");
        let job = e.take_rerank_job().expect("the rest of the sentence has other candidates");
        e.apply_rerank(job.run()).unwrap();
        assert_eq!(e.reset(ResetMode::Commit).commit, "我在等度預站回來");
    }
}
