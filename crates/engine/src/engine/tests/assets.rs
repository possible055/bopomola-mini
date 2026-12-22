use crate::OverlayLayer;
use crate::assets::{load_file_name, stream_packs_into_layer};
use crate::engine::*;
use crate::lm::Profile;
use std::path::Path;

#[cfg(test)]
mod map_reads_tests {
    use super::*;

    #[test]
    fn load_lm_clears_predidx_and_lmidx_errors_before_early_return() {
        let dir = std::env::temp_dir().join(format!("shanjie-load-lm-clear-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lex_dir = dir.join("lex");
        let lm_dir = dir.join("lm");
        std::fs::create_dir_all(&lex_dir).unwrap();
        std::fs::create_dir_all(&lm_dir).unwrap();
        for (f, t) in [
            ("mcbpmf-data.txt", "ㄅㄚ 八 -2.0\n"),
            ("overlay-add.tsv", ""),
            ("sandhi-add.tsv", ""),
            ("names-add.tsv", ""),
            ("variant-order.tsv", ""),
            ("rerank-protect.tsv", ""),
            ("demote.tsv", ""),
        ] {
            std::fs::write(lex_dir.join(f), t).unwrap();
        }
        let sjlx = crate::lexbin::build_image(&lex_dir).unwrap();
        crate::lexbin::write_atomic(&lex_dir.join(LEXICON_BIN_FILE), &sjlx).unwrap();
        // Minimal valid bigram.sjlm (V = 3: "<s>", "</s>", "八") and matching classes.sjc.
        let lm_bytes = crate::lm::tests::lm_bytes(&["<s>", "</s>", "八"], &[0, 0, 10], &[]);
        let model_sha = crate::storage::sha256::sha256(&lm_bytes);
        let cls = crate::lm::test_classes(&model_sha, 1, 0.5, &[u16::MAX, u16::MAX, 0], &[1.0; 3], &[0.25; 16]);
        let lm_path = lm_dir.join("bigram.sjlm");
        std::fs::write(&lm_path, lm_bytes).unwrap();
        std::fs::write(lm_dir.join("classes.sjc"), cls).unwrap();

        let mut e = Engine::new(&lex_dir, Layout::Standard).unwrap();
        // 1) Set predidx_error via a corrupt predidx-core.sjpi, then fail early in Lm::load_indexed_for_profile via bad .sjli.
        std::fs::write(lex_dir.join(PREDIDX_BIN_FILE), b"bad").unwrap();
        assert!(e.load_lm(&lm_path).is_err());
        assert_eq!(e.predidx_error(), Some(crate::predidx::PredidxError::Size));
        assert_eq!(e.lmidx_error(), None);

        std::fs::write(lm_dir.join("bigram.sjli"), b"bad").unwrap();
        assert!(e.load_lm(&lm_path).is_err());
        assert_eq!(
            e.predidx_error(),
            None,
            "predidx_error must be cleared before early return in Lm::load_indexed_for_profile"
        );
        assert_eq!(e.lmidx_error(), Some(crate::lmidx::LmIdxError::Size));

        // 2) Fail early on missing model file (LmError::Io, not Index): lmidx_error must be cleared.
        assert!(e.load_lm(&lm_dir.join("missing.sjlm")).is_err());
        assert_eq!(e.predidx_error(), None);
        assert_eq!(e.lmidx_error(), None, "lmidx_error must be cleared before early return on missing model");

        // 3) Re-set predidx_error, then call load_lm on an engine with data_dir == None (early return at top of load_lm).
        let mut e_nodir = Engine::with_lexicon(e.lex.clone(), Layout::Standard);
        e_nodir.predidx_error = Some(crate::predidx::PredidxError::Hash);
        e_nodir.lmidx_error = Some(crate::lmidx::LmIdxError::Magic);
        assert!(e_nodir.load_lm(&lm_path).is_err());
        assert_eq!(e_nodir.predidx_error(), None);
        assert_eq!(e_nodir.lmidx_error(), None);

        // Release `BlockFile` handles (`FILE_SHARE_READ`) before removing the temp dir on Windows.
        drop(e_nodir);
        drop(e);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn load_error_display_omits_parent_directories() {
        let dir = std::env::temp_dir().join(format!("shanjie-loaderr-{}", std::process::id()));
        let parent_marker = "shanjie-secret-parent";
        let nested = dir.join(parent_marker).join("lexicon");
        std::fs::create_dir_all(&nested).unwrap();
        let Err(err_read) = load_lexicon_packs_detailed(&nested, None) else {
            panic!("expected LoadError");
        };
        let s_read = err_read.to_string();
        assert!(
            s_read.contains("mcbpmf-data.txt")
                && !s_read.contains(parent_marker)
                && !s_read.contains(std::path::MAIN_SEPARATOR),
            "{s_read}"
        );

        let err_parse =
            LoadError::Parse { source: LoadSource::DataDirRoot, file: load_file_name(&nested), detail: "bad".into() };
        let s_parse = err_parse.to_string();
        assert!(
            s_parse.contains("lexicon")
                && !s_parse.contains(parent_marker)
                && !s_parse.contains(std::path::MAIN_SEPARATOR),
            "{s_parse}"
        );

        // A `..`-terminated path has `Path::file_name() == None`; fallback must stay pathless.
        let dotdot = nested.join("..");
        let err_dotdot =
            LoadError::Parse { source: LoadSource::DataDirRoot, file: load_file_name(&dotdot), detail: "bad".into() };
        let s_dotdot = err_dotdot.to_string();
        assert!(
            s_dotdot.contains("<dir>")
                && !s_dotdot.contains(parent_marker)
                && !s_dotdot.contains(std::path::MAIN_SEPARATOR),
            "{s_dotdot}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stream_packs_into_layer_matches_read_packs_parts_on_edge_cases() {
        let dir = std::env::temp_dir().join(format!("shanjie-streampack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let core = Lexicon::parse("ㄅㄚ 八 -3.0\nㄇㄚ 媽 -3.0\n").unwrap();
        let compare = |pdir: &Path, mask: u32| {
            let (text, oov_len) = read_packs_split(pdir, mask).unwrap();
            let (oov, rest) = text.split_at(oov_len);
            let rest = rest.strip_prefix('\n').filter(|_| !oov.is_empty() && !oov.ends_with('\n')).unwrap_or(rest);
            let r_ref = core.with_layer_parts(&[(oov, OverlayLayer::PackOov), (rest, OverlayLayer::PackOther)]);
            let r_str = stream_packs_into_layer(&core, pdir, mask).unwrap();
            match (r_ref, r_str) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a.layer_stats(), b.layer_stats(), "mask={mask}");
                    for (r, w) in
                        [("ㄅㄚ-ㄇㄚ", "八媽"), ("ㄅㄚ-ㄅㄚ", "八八"), ("ㄇㄚ-ㄇㄚ", "媽媽"), ("ㄅㄚ-ㄇㄚ", "媽八")]
                    {
                        let key: Vec<String> = r.split('-').map(String::from).collect();
                        assert_eq!(a.entries(&key), b.entries(&key), "entries {r} mask={mask}");
                        assert_eq!(a.is_overlay_only(w), b.is_overlay_only(w), "overlay_only {w} mask={mask}");
                    }
                }
                (Err(ea), Err(eb)) => assert_eq!(ea.to_string(), eb.to_string(), "err mask={mask}"),
                (a, b) => panic!("mismatch mask={mask}: ref={} stream={}", a.is_ok(), b.is_ok()),
            }
        };

        // 1) Multi-pack PACK-DUP across PACK_OOV (acg) and PackOther (it, meme) + joined_lf trailing CR across partitions.
        let p1 = dir.join("case1");
        std::fs::create_dir_all(&p1).unwrap();
        // acg ends with bare '\r' and is the last PackOov file (different partition from it) -> kept as '\r' in both paths.
        std::fs::write(p1.join("acg-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-4.0\tacg-oov\nㄅㄚ-ㄅㄚ\t八八\t-4.5\tacg\n").unwrap();
        // it duplicates (ㄅㄚ-ㄇㄚ, 八媽) from acg (dropped!) and ends with bare '\r' before meme (same PackOther partition -> stripped!).
        std::fs::write(p1.join("it-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-1.0\tit\nㄇㄚ-ㄇㄚ\t媽媽\t-3.5\tit\r").unwrap();
        std::fs::write(p1.join("meme-add.tsv"), "ㄇㄚ-ㄇㄚ\t媽媽\t-2.0\tmeme\nㄅㄚ-ㄇㄚ\t媽八\t-5.0\tmeme\n").unwrap();
        compare(&p1, PACK_ACG | PACK_IT | PACK_MEME);
        compare(&p1, PACK_IT | PACK_MEME);

        // 2) Same-partition trailing CR followed by an empty file (joined_lf strips CR).
        let p2 = dir.join("case2");
        std::fs::create_dir_all(&p2).unwrap();
        std::fs::write(p2.join("it-add.tsv"), "ㄇㄚ-ㄇㄚ\t媽媽\t-3.5\tit\r").unwrap();
        std::fs::write(p2.join("meme-add.tsv"), "").unwrap();
        compare(&p2, PACK_IT | PACK_MEME);

        // 3) Different-partition trailing CR (PackOov -> PackOther) is NOT stripped -> BadOverlayRow in both.
        let p3 = dir.join("case3");
        std::fs::create_dir_all(&p3).unwrap();
        std::fs::write(p3.join("acg-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-4.0\tacg\r").unwrap();
        std::fs::write(p3.join("it-add.tsv"), "ㄇㄚ-ㄇㄚ\t媽媽\t-3.5\tit\n").unwrap();
        compare(&p3, PACK_ACG | PACK_IT);

        // 4) Intra-file OverlayDuplicate still rejected even when the key was also in an earlier pack.
        let p4 = dir.join("case4");
        std::fs::create_dir_all(&p4).unwrap();
        std::fs::write(p4.join("acg-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-4.0\tacg\n").unwrap();
        std::fs::write(p4.join("it-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-3.0\tit\nㄅㄚ-ㄇㄚ\t八媽\t-2.0\tit\n").unwrap();
        compare(&p4, PACK_ACG | PACK_IT);

        // 5) OverlayDuplicate precedes BadOverlayRow.
        let p5 = dir.join("case5");
        std::fs::create_dir_all(&p5).unwrap();
        std::fs::write(p5.join("it-add.tsv"), "ㄇㄚ-ㄇㄚ\t媽媽\t-3.0\tit\nㄇㄚ-ㄇㄚ\t媽媽\t-2.0\tit\nbad row\n")
            .unwrap();
        compare(&p5, PACK_IT);

        // 6) LayerColloqRow rejected with identical 1-based row number and pack_row_site attribution.
        let p6 = dir.join("case6");
        std::fs::create_dir_all(&p6).unwrap();
        std::fs::write(p6.join("acg-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-4.0\tacg\n").unwrap();
        std::fs::write(p6.join("it-add.tsv"), "ㄅㄚ-ㄇㄚ\t八媽\t-3.0\tit\nㄇㄚ-ㄇㄚ\t媽媽\t-3.0\tcolloq\n").unwrap();
        compare(&p6, PACK_ACG | PACK_IT);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// SEC-3A-03: `Engine::trim_memory` releases `BlockCache`, `TinyLm::Scratch`, decode caches,
    /// and rebuildable lazy caches, and shrinks empty idle buffers — while strictly preserving
    /// active composition, `left*`, `recur`, `cands`, `pred`, `learner`, `generation`, `pred_gen`,
    /// pending `rerank_job`/`pred_job`, and active `drun`.
    /// docs/spec/privacy.md §5.2: an emptied left text (`set_left_context("")`) and a cleared one (`clear_left`, as on send, Esc or reset) forget the
    /// prediction row's cache and move the epoch on, so a row job planned before neither scores nor keeps its text; a non-empty left text keeps it.
    #[test]
    fn an_emptied_or_cleared_left_text_forgets_the_rows_cache() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let mut e = Engine::new(&root.join("data/lexicon"), Layout::Standard).unwrap();
        e.load_lm(&root.join("data/lm/bigram.sjlm")).unwrap();
        e.load_tinylm(&root.join("data/lm/tinylm.sjtl")).unwrap();
        let tl = e.tinylm.clone().expect("premise: the model");
        let fill = |tl: &TinyLm| {
            tl.ll_pred(&["天氣", "我們"], &tl.key_for_pred("今天下午我們一起去", 2)).unwrap().unwrap();
            assert!(tl.pred_kept_len() > 0, "premise: the row's cache holds a prefix");
        };
        fill(&tl);
        e.set_left_context("昨天看到的");
        assert!(tl.pred_kept_len() > 0, "a non-empty left text keeps the cache");
        let planned = tl.pred_epoch();
        e.set_left_context("");
        assert_eq!(tl.pred_kept_len(), 0, "an emptied left text forgets the cache");
        assert_ne!(tl.pred_epoch(), planned, "and moves the epoch on");
        fill(&tl);
        e.clear_left();
        assert_eq!(tl.pred_kept_len(), 0, "a cleared left text forgets the cache");
        fill(&tl);
        let planned = tl.pred_epoch();
        drop(e);
        assert_eq!(tl.pred_kept_len(), 0, "a dropped engine leaves nothing in a model it shared");
        assert_ne!(tl.pred_epoch(), planned, "and its row jobs still out do not score");
    }

    #[test]
    fn trim_memory_preserves_composition_context_drun_and_pending_jobs_while_releasing_caches() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let lex_dir = root.join("data/lexicon");
        let lm_dir = root.join("data/lm");
        let mut e = Engine::new(&lex_dir, Layout::Standard).unwrap();
        e.load_lm(&lm_dir.join("bigram.sjlm")).unwrap();
        let tl_path = lm_dir.join("tinylm.sjtl");
        assert!(tl_path.is_file(), "missing model file {}: run scripts/fetch-models.ps1 first", tl_path.display());
        e.load_tinylm(&tl_path).unwrap();
        e.set_rerank(true).unwrap();
        e.set_english(true).unwrap();
        e.set_pred_async(true);

        // 1) Set left context, populate lazy caches (pattern_index, shuangpin_fkb, en_index), and
        //    compose a sentence so zhuyin_caches, cands, generation, pred_gen, rerank_job, pred_job are live.
        e.set_left_context("昨天看到的反映讓人在意，");
        let _ = e.pattern_index();
        assert!(e.pattern_index.is_some(), "premise: pattern_index populated");

        let mut last_preedit = String::new();
        for ch in ['s', 'u', '3', 'c', 'l', '3'] {
            last_preedit = e.key(Key::ch(ch, 0)).unwrap().preedit;
        }
        assert_eq!(last_preedit, "你好", "premise: composing 你好");
        // Type one unfinished symbol to plan an async pred_job while keeping composition active.
        let _ = e.key(Key::ch('s', 0)).unwrap();
        let snap_display = e.display.clone();
        let snap_syls = e.syls.clone();
        let snap_left = e.left.clone();
        let snap_left_full = e.left_full.clone();
        let snap_recur_len = e.recur.len();
        let snap_gen = e.generation;
        let snap_pred_gen = e.pred_gen;
        let snap_has_rerank_job = e.rerank_job.is_some();
        let snap_has_pred_job = e.pred_job.is_some();
        let snap_pred_owed = e.pred_owed;
        assert!(snap_has_rerank_job, "premise: rerank_job queued before trim");
        assert!(snap_has_pred_job, "premise: pred_job queued before trim");

        let t = e.tinylm.as_ref().expect("premise: TinyLm loaded");
        let _ =
            t.rerank(&[-1.0, -2.0], &["你好", "泥好"], "", t.alpha_tau_delta(Profile::Chat), &[], &Default::default());
        assert!(t.has_scratch(), "premise: TinyLm Scratch populated before trim");

        e.trim_memory();

        assert!(e.zhuyin_caches.is_empty(), "zhuyin_caches must be cleared");
        assert!(e.pattern_index.is_none(), "inactive Pinyin pattern_index must be dropped");
        assert!(e.shuangpin_fkb.is_none(), "inactive Flypy shuangpin_fkb must be dropped");
        assert!(e.en_index.is_none(), "en_index must be dropped");
        assert!(!e.tinylm.as_ref().unwrap().has_scratch(), "TinyLm Scratch must be reclaimed by Engine::trim_memory");

        // User state strictly preserved (SEC-3A-03):
        assert_eq!(e.display, snap_display, "display preserved");
        assert_eq!(e.syls, snap_syls, "syls preserved");
        assert_eq!(e.left, snap_left, "left context preserved");
        assert_eq!(e.left_full, snap_left_full, "left_full preserved");
        assert_eq!(e.recur.len(), snap_recur_len, "recur preserved");
        assert_eq!(e.generation, snap_gen, "generation preserved");
        assert_eq!(e.pred_gen, snap_pred_gen, "pred_gen preserved");
        assert_eq!(e.rerank_job.is_some(), snap_has_rerank_job, "rerank_job preserved");
        assert_eq!(e.pred_job.is_some(), snap_has_pred_job, "pred_job preserved");
        assert_eq!(e.pred_owed, snap_pred_owed, "pred_owed preserved");

        // Deleting the unfinished symbol and pressing Enter commits intact composition.
        let _ = e.key(Key::new(KeyKind::Backspace)).unwrap();
        let committed = e.key(Key::new(KeyKind::Enter)).unwrap();
        assert_eq!(committed.commit, "你好", "composition must commit cleanly after trim_memory");

        e.set_pred_async(false);
        let _ = e.key(Key::ch('1', 0)).unwrap();
        let _ = e.key(Key::ch('2', 0)).unwrap();
        let drun_m = e.drun.as_ref().expect("premise: active drun before trim_memory").m;
        e.trim_memory();
        assert!(e.drun.is_some(), "active drun must be preserved across trim_memory");
        assert_eq!(e.drun.as_ref().unwrap().m, drun_m);
        let _ = e.reset(ResetMode::Discard);

        // 3) Idle trim shrinks empty composition buffers without clearing left context or crashing.
        assert!(e.composition_empty());
        e.set_left_context("保存前文");
        e.trim_memory();
        assert_eq!(e.left, "前文", "idle trim_memory must never clear left context");
        assert_eq!(e.left_full, "保存前文", "idle trim_memory must never clear left_full context");
        assert!(e.composition_empty());
        assert_eq!(e.syls.capacity(), 0);
        assert_eq!(e.display.capacity(), 0);
    }
}
