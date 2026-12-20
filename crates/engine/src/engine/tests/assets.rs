use crate::assets::{load_file_name, stream_packs_into_layer};
use crate::engine::*;
use crate::lm::Profile;
use crate::OverlayLayer;
use std::collections::HashMap;
use std::path::Path;

/// ITEM-G2 step 1 (contract item-g-lexicon-mmap §3.3): the bytes of every `Core` field of the shipped core, and whether the engine of
/// `pack_switch_bench memory` (mask 29, the models, the rerank on) has built the fuzzy tables. Prints only.
#[cfg(test)]
mod core_size {
    use super::*;

    fn map_bytes<V>(m: &HashMap<String, V>) -> usize {
        // hashbrown: buckets = next power of two of len·8/7 (at least 4), one control byte each plus 16; the keys' heap bytes.
        let buckets = if m.is_empty() { 0 } else { (m.capacity() * 8 / 7).next_power_of_two().max(4) };
        buckets * (std::mem::size_of::<(String, V)>() + 1) + 16 + m.keys().map(|k| k.capacity()).sum::<usize>()
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "loads the models")]
    fn the_core_fields_of_the_shipped_data() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
        let (dir, packs, lm) = (root.join("data/lexicon"), root.join("data/packs"), root.join("data/lm"));
        let mut e = Engine::new_with_packs(&dir, Layout::Standard, Some((&packs, 29))).unwrap();
        e.load_lm(&lm.join("bigram.sjlm")).unwrap();
        e.load_tinylm(&lm.join("tinylm.sjtl")).unwrap();
        e.load_colloquial(&lm.join("colloquial.sjlm")).unwrap();
        e.set_rerank(true).unwrap();
        let c = &*e.lex.core;
        let names = |v: &[String]| v.len() * 24 + v.iter().map(|s| s.capacity()).sum::<usize>();
        let manual = c
            .manual
            .iter()
            .map(|(w, r)| 48 + w.len() * 4 + r.len() * 24 + r.iter().map(|s| s.len()).sum::<usize>())
            .sum::<usize>();
        let variants = c.variants.len() * std::mem::size_of::<(usize, crate::VariantRow)>()
            + c.variants
                .iter()
                .map(|(_, v)| {
                    v.reading.len() * 24
                        + v.reading.iter().map(|s| s.capacity()).sum::<usize>()
                        + v.less.capacity()
                        + v.more.capacity()
                })
                .sum::<usize>();
        let rows: Vec<(&str, usize, &str)> = vec![
            // len × size_of of the builder's tables (`Reading` 12 B, `Ent` 16 B, exactly allocated: `assert_allocated_exactly`), now the image's sections.
            ("words", c.words.n, "map"),
            ("by_word", c.by_word.n * 4, "map"),
            ("readings", c.readings.n * std::mem::size_of::<crate::Reading>(), "map"),
            ("ents", c.ents.n * std::mem::size_of::<crate::Ent>(), "map"),
            ("colloq", c.colloq.n * std::mem::size_of::<crate::Reading>(), "map"),
            ("overlay_bits", c.overlay_bits.n * 8, "map"),
            ("key_pool", c.key_pool.n * 4, if c.is_mapped() { "map" } else { "heap" }),
            ("syl_names", names(&c.syl_names), "heap"),
            ("syl_ids (estimate)", map_bytes(&c.syl_ids), "heap"),
            ("colloq_syls (estimate)", map_bytes(&c.colloq_syls), "heap"),
            ("manual", manual, "heap"),
            ("variants", variants, "heap"),
            (
                "overlay_extra",
                c.overlay_extra.len() * 16 + c.overlay_extra.iter().map(|s| s.len()).sum::<usize>(),
                "heap",
            ),
        ];
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        for (name, b, kind) in &rows {
            println!("core-size: {name} {b} B {:.2} MiB {kind}", mib(*b));
        }
        let sum = |k: &str| rows.iter().filter(|r| r.2 == k).map(|r| r.1).sum::<usize>();
        println!(
            "core-size: mappable {} B {:.2} MiB, heap {} B {:.2} MiB, all {:.2} MiB",
            sum("map"),
            mib(sum("map")),
            sum("heap"),
            mib(sum("heap")),
            mib(sum("map") + sum("heap"))
        );
        println!("core-size: counts readings {} ents {} main_ents {} by_word {} key_pool {} syl_names {} colloq {} colloq_syls {} words {} manual {} variants {} overlay_extra {} image {}", c.readings.n, c.ents.n, c.main_ents, c.by_word.n, c.key_pool.n, c.syl_names.len(), c.colloq.n, c.colloq_syls.len(), c.words.n, c.manual.len(), c.variants.len(), c.overlay_extra.len(), c.image().len());
        // Invariant 18's self-check: whether every main entry has one character per syllable (then the check holds them to it).
        let one_per =
            (0..c.n_readings()).all(|r| c.range(r).all(|p| c.word(p).chars().count() == c.reading(r).key_len as usize));
        let longest = (0..c.main_ents).map(|p| c.ent(p).len).max().unwrap_or(0);
        println!("core-size: every main entry one character per syllable {one_per}, longest main word {longest} B");
        println!("core-size: tol built on the memory path (mask 29) {}", e.lex.tol.get().is_some());
    }

    /// Types the first 20 typable rows of eval/dev/user-reported.txt, each sent with Enter.
    fn type_20_sentences(e: &mut Engine, root: &std::path::Path) {
        let rows = std::fs::read_to_string(root.join("eval/dev/user-reported.txt")).unwrap();
        let typable = |row: &&str| {
            row.rsplit('|').next().unwrap().chars().all(|c| {
                c == ' ' || Layout::Standard.key_of_symbol(c).is_some() || Layout::Standard.key_of_tone(c).is_some()
            })
        };
        let rows: Vec<&str> = rows.lines().filter(typable).take(20).collect();
        assert_eq!(rows.len(), 20);
        for row in rows {
            for syl in row.rsplit('|').next().unwrap().split(' ') {
                let tone = syl.chars().find(|c| "ˊˇˋ˙".contains(*c));
                for c in syl.chars().filter(|c| !"ˊˇˋ˙".contains(*c)) {
                    e.key(Key::ch(Layout::Standard.key_of_symbol(c).unwrap(), 0)).unwrap();
                }
                e.key(tone.map_or(Key::new(KeyKind::Space), |t| Key::ch(Layout::Standard.key_of_tone(t).unwrap(), 0)))
                    .unwrap();
            }
            e.key(Key::new(KeyKind::Enter)).unwrap();
        }
    }

    /// Step 0 of the capped-core mapping (docs/spec/prediction-index-binary.md §9): the bytes of every field of the capped core of the shipped
    /// data and of the core's part of the digits layer's legal tails after 20 typed sentences, the `CapMask` `load_lm` builds to cap it (built
    /// again here: it is dropped when the cap is done), and how many capped scores are not finite.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "loads the models")]
    fn the_capped_core_fields_of_the_shipped_data() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
        let (dir, packs, lm) = (root.join("data/lexicon"), root.join("data/packs"), root.join("data/lm"));
        let mut e = Engine::new_with_packs(&dir, Layout::Standard, Some((&packs, 29))).unwrap();
        e.load_lm(&lm.join("bigram.sjlm")).unwrap();
        type_20_sentences(&mut e, &root);
        let st = e.lm.as_ref().unwrap();
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        let (rows, n, not_finite) = st.capped.core().field_bytes();
        for (name, b, kind) in &rows {
            println!("capped-core-size: {name} {b} B {:.2} MiB {kind}", mib(*b));
        }
        let cap = stream_capping_word_bits(&e.lex.core_view(), &dir).unwrap();
        let extra = cap.extra.capacity() * 25 + cap.extra.iter().map(|s| s.capacity()).sum::<usize>();
        println!(
            "capped-core-size: CapMask.bits {} B {:.2} MiB heap (load time only)",
            cap.bits.capacity() * 8,
            mib(cap.bits.capacity() * 8)
        );
        println!(
            "capped-core-size: CapMask.extra {extra} B {:.2} MiB heap (load time only; {} words)",
            mib(extra),
            cap.extra.len()
        );
        println!(
            "capped-core-size: counts ents {n} scores not finite {not_finite} (lexicon {}, capped {})",
            e.lexicon_source(),
            e.capped_source()
        );
        assert_eq!(not_finite, 0, "a capped score that is NaN or infinite");
    }

    /// Step 0 of mapping the digit table and the model's two built tables (MAP-3 §1): after 20 typed sentences on the engine of
    /// `pack_switch_bench memory` (mask 29, the models, the rerank on), the bytes of `voff` and `ctx_back` of the main model and of the
    /// colloquial table's, of every section of the digit table and of the English-or-Zhuyin table, and of the English follower table when the
    /// data has one; and how many back-off weights are NaN or infinite (none: the mapped file compares them by their bits).
    #[test]
    #[cfg_attr(debug_assertions, ignore = "loads the models")]
    fn the_digit_table_and_model_index_fields_of_the_shipped_data() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
        let (dir, packs, lm) = (root.join("data/lexicon"), root.join("data/packs"), root.join("data/lm"));
        let mut e = Engine::new_with_packs(&dir, Layout::Standard, Some((&packs, 29))).unwrap();
        e.load_lm(&lm.join("bigram.sjlm")).unwrap();
        e.load_tinylm(&lm.join("tinylm.sjtl")).unwrap();
        e.load_colloquial(&lm.join("colloquial.sjlm")).unwrap();
        e.set_rerank(true).unwrap();
        type_20_sentences(&mut e, &root);
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        let mut not_finite = 0;
        let mut both = 0;
        let models = [
            ("bigram.sjlm", &*e.lm.as_ref().unwrap().lm),
            ("colloquial.sjlm", e.colloquial.as_ref().unwrap().table().lm()),
        ];
        for (file, m) in models {
            let (rows, bad) = m.index_bytes();
            for (name, b) in rows {
                println!("map3-size: {file} {name} {b} B {:.2} MiB heap", mib(b));
            }
            let sum = rows.iter().map(|r| r.1).sum::<usize>();
            println!("map3-size: {file} voff+ctx_back {sum} B {:.2} MiB on the heap (index source {}); ctx_back not finite {bad}", mib(sum), m.index_source());
            not_finite += bad;
            if file == "bigram.sjlm" {
                both += sum;
            }
        }
        let table = |name: &str, rows: Option<(&'static str, Vec<(&'static str, usize, usize)>)>| {
            let Some((kind, rows)) = rows else {
                println!("map3-size: {name} not loaded");
                return 0;
            };
            for (sec, b, n) in &rows {
                println!("map3-size: {name} {sec} {b} B {:.2} MiB {kind} ({n} elements)", mib(*b));
            }
            let sum = rows.iter().map(|r| r.1).sum::<usize>();
            println!("map3-size: {name} all sections {sum} B {:.2} MiB ({kind})", mib(sum));
            sum
        };
        let digits = table(
            "digits.tsv",
            e.digit_table.as_ref().map(|t| (if t.source() == "mmap" { "mmap" } else { "heap" }, t.field_bytes())),
        );
        table("english.tsv", e.auto_table.as_ref().map(|t| ("heap", t.field_bytes())));
        match e.en_table.as_ref().map(|t| t.heap_bytes()) {
            Some((b, words, rows)) => println!(
                "map3-size: english-next.tsv (estimate) {b} B {:.2} MiB heap ({words} English words, {rows} rows)",
                mib(b)
            ),
            None => println!(
                "map3-size: english-next.tsv not loaded (no such file in the data folder: {})",
                !dir.join("english-next.tsv").exists()
            ),
        }
        println!(
            "map3-size: digit table + the main model's voff and ctx_back {} B {:.2} MiB (lexicon {}, capped {})",
            digits + both,
            mib(digits + both),
            e.lexicon_source(),
            e.capped_source()
        );
        assert_eq!(not_finite, 0, "a back-off weight that is NaN or infinite");
    }

    /// Step 0 of the predidx contract: the bytes of every field of the core's part of the prediction index on the shipped data, the `words`
    /// cache after 20 typed sentences, and how many (reading, word) pairs the always-on lexicon holds more than once.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "loads the models")]
    fn the_index_core_fields_of_the_shipped_data() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
        let (dir, packs, lm) = (root.join("data/lexicon"), root.join("data/packs"), root.join("data/lm"));
        let mut e = Engine::new_with_packs(&dir, Layout::Standard, Some((&packs, 29))).unwrap();
        e.load_lm(&lm.join("bigram.sjlm")).unwrap();
        type_20_sentences(&mut e, &root);
        let st = e.lm.as_ref().unwrap();
        let idx = st.capped.predict_index(&st.lm);
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        let fields = idx.field_bytes();
        for (name, b, _) in &fields {
            println!("index-core-size: {name} {b} B {:.2} MiB", mib(*b));
        }
        let mapped: usize =
            fields.iter().filter(|f| ["ents", "rd_to_lex", "by_prefix"].contains(&f.0)).map(|f| f.1).sum();
        let (ents, rds, prefixes, bucket_len) = idx.field_counts();
        println!("index-core-size: ents+rd_to_lex+by_prefix {mapped} B {:.2} MiB; counts ents {ents} rd_to_lex {rds} prefixes {prefixes} bucket positions {bucket_len}", mib(mapped));
        let c = &*e.lex.core;
        let mut dup = 0usize;
        for r in 0..c.n_readings() {
            let mut w: Vec<crate::WordBuf<'_>> = c.range(r).map(|p| c.word(p)).collect();
            let n = w.len();
            w.sort_unstable();
            w.dedup();
            dup += n - w.len();
        }
        println!(
            "index-core-size: (reading, word) pairs listed more than once in the always-on lexicon {dup} (source {})",
            e.lexicon_source()
        );
    }
}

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
        if tl_path.is_file() {
            e.load_tinylm(&tl_path).unwrap();
            e.set_rerank(true).unwrap();
        }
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

        // If TinyLm is present, run one rerank so its Scratch is populated before trim.
        if let Some(t) = &e.tinylm {
            let _ = t.rerank(
                &[-1.0, -2.0],
                &["你好", "泥好"],
                "",
                t.alpha_tau_delta(Profile::Chat),
                &[],
                &Default::default(),
            );
            assert!(t.has_scratch(), "premise: TinyLm Scratch populated before trim");
        }

        e.trim_memory();

        // Caches released:
        assert!(e.zhuyin_caches.is_empty(), "zhuyin_caches must be cleared");
        assert!(e.pattern_index.is_none(), "inactive Pinyin pattern_index must be dropped");
        assert!(e.shuangpin_fkb.is_none(), "inactive Flypy shuangpin_fkb must be dropped");
        assert!(e.en_index.is_none(), "en_index must be dropped");
        if let Some(t) = &e.tinylm {
            assert!(!t.has_scratch(), "TinyLm Scratch must be reclaimed by Engine::trim_memory");
        }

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

        // 2) Active digit run (`drun.is_some()`): `trim_memory` preserves `drun` and commits cleanly.
        e.set_pred_async(false);
        let _ = e.key(Key::ch('1', 0)).unwrap();
        let _ = e.key(Key::ch('2', 0)).unwrap();
        let _ = e.key(Key::ch('u', 0)).unwrap();
        if e.drun.is_some() {
            let drun_m = e.drun.as_ref().unwrap().m;
            e.trim_memory();
            assert!(e.drun.is_some(), "active drun must be preserved across trim_memory");
            assert_eq!(e.drun.as_ref().unwrap().m, drun_m);
        }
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
