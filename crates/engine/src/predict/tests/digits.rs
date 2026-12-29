mod flat_tests {
    use crate::predict::digits::{DigitTable, GAMMA, Img, SEC_C, check};
    use std::collections::HashSet;

    #[test]
    fn repeated_keys_keep_the_last_row() {
        let head = "T\t100\nN\t10\nC\t1\t4\n";
        let t = DigitTable::parse(&format!(
            "{head}C\t1\t6\nD\ta\t1\t2\nD\ta\t3\t4\nW\tx\t5\nW\tx\t7\nQ\tv\t9\nQ\tv\t8\nP\tv\tx\t1\nP\tv\ty\t2\nP\tv\tx\t3\nP\tu\ty\t4\n"
        ))
        .unwrap();
        assert_eq!((t.v().n(SEC_C), t.head.sum_c), (1, 6), "C counted once, last value");
        assert_eq!(t.p_ch('1'), 1.0);
        assert_eq!(t.p_d_given("a").to_bits(), ((3.0 + 0.1) / 5.0f64).to_bits());
        let base = (7.0 + GAMMA * 0.5) / (10.0 + GAMMA);
        let want_p = (3.0 + GAMMA * base) / (8.0 + GAMMA);
        assert_eq!(t.p_w_given_vd("x", "v", 0.5).to_bits(), want_p.to_bits());
        assert_eq!(t.p_count("v", "x"), Some(3), "P repeated (v, w): the last value");
        let mut s: Vec<String> = t.successors("v").map(String::from).collect();
        s.sort();
        assert_eq!(s, ["x", "y"], "no word twice");
        assert_eq!(t.all_words(), HashSet::from(["x".to_string(), "y".to_string()]));
    }

    /// The count sums the lookups add (`W`, `L`, `C`, `P`) must fit 64 bits on the text route as in a mapped file (`check`): past them there
    /// is no table. `D` and `Q` counts are only read one at a time.
    #[test]
    fn count_sums_past_64_bits_give_no_table() {
        let (ok, max) = ("T\t100\nN\t10\nC\t1\t4\n", u64::MAX);
        assert!(DigitTable::parse(&format!("{ok}W\ta\t{max}\nW\tb\t1\n")).is_none(), "the W counts");
        assert!(DigitTable::parse(&format!("{ok}L\t1\t{max}\nL\t2\t1\n")).is_none(), "the L counts");
        assert!(DigitTable::parse(&format!("T\t100\nN\t10\nC\t1\t{max}\nC\t2\t1\n")).is_none(), "the C counts");
        assert!(DigitTable::parse(&format!("{ok}P\tv\ta\t{max}\nP\tu\tb\t1\n")).is_none(), "the P counts");
        for row in ["W\ta", "L\t1", "P\tv\ta"] {
            let t = DigitTable::parse(&format!(
                "{ok}{row}\t{}\n{}\t1\n",
                max - 1,
                row.replace('a', "b").replace("L\t1", "L\t2")
            ))
            .unwrap();
            let b = match &t.img {
                Img::Owned(b) => &b[..],
                Img::Core(_) => unreachable!(),
            };
            assert_eq!(
                check(b, &t.secs),
                Ok(Some(t.head)),
                "{row}: one under the limit is a table, and the one the file's checks pass"
            );
        }
        assert!(
            DigitTable::parse(&format!("{ok}D\ta\t{max}\t{max}\nD\tb\t{max}\t{max}\nQ\ta\t{max}\nQ\tb\t{max}\n"))
                .is_some(),
            "D and Q counts are not summed"
        );
        assert!(
            DigitTable::parse("T\t0\nN\t10\nC\t1\t4\n").is_none()
                && DigitTable::parse("T\t1\nN\t0\nC\t1\t4\n").is_none()
                && DigitTable::parse("T\t1\nN\t1\nC\t1\t0\n").is_none()
        );
    }

    #[test]
    fn crlf_and_big_counts_and_long_keys() {
        let ok = "T\t100\nN\t10\nC\t1\t4\n";
        assert!(DigitTable::parse(ok).is_some());
        assert!(DigitTable::parse("T\t100\r\nN\t10\nC\t1\t4\n").is_none(), "CRLF keeps the CR in the number");
        let big = DigitTable::parse(&format!("T\t100\nN\t10\nC\t1\t4\nW\tx\t{}\n", u64::from(u32::MAX) + 5)).unwrap();
        assert_eq!(big.w_count("x"), Some(u64::from(u32::MAX) + 5));
        let key = |n: usize| "a".repeat(n);
        assert!(DigitTable::parse(&format!("{ok}W\t{}\t1\n", key(u16::MAX as usize))).is_some());
        assert!(DigitTable::parse(&format!("{ok}W\t{}\t1\n", key(u16::MAX as usize + 1))).is_none());
        assert!(DigitTable::parse(&format!("{ok}P\tv\t{}\t1\n", key(u16::MAX as usize + 1))).is_none());
        assert!(
            DigitTable::parse(&format!("T\t1\nN\t1\nC\ta\t{}\nC\tb\t1\n", u64::MAX)).is_none(),
            "sum_c overflow is a None, not a panic"
        );
    }
}

/// Contract slowkey-1 §3: `lp_z` of a tail that is one unfinished unit (the words the context has seen plus the per-prefix totals) against
/// `lp_z_whole` (the sum over the bucket word by word), on the shipped lexicon, model and count table.
mod lpz_tests {
    use crate::engine::{PACK_OOV, capping_overlay, load_lexicon_packs, read_packs_detailed};
    use crate::lm::{CappedLexicon, Demote, Lm, Profile};
    use crate::predict::digits::{DigitSums, DigitTable, Found, PlainReuse, SEC_P_OUTER, SEC_Q, Scorer};
    use crate::predict::{Index, Unit};
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
    }

    struct Env {
        lm: Lm,
        table: DigitTable,
        /// Contexts: every 7th row of `Q`, the 64 words with most `P` rows, common words, and a word the model does not have.
        ctxs: Vec<String>,
        kind_samples: Vec<String>,
    }

    fn env() -> &'static Env {
        static E: OnceLock<Env> = OnceLock::new();
        E.get_or_init(|| {
            let lm = Lm::load(&root().join("data/lm/bigram.sjlm")).unwrap();
            let table =
                DigitTable::parse(&std::fs::read_to_string(root().join("data/lexicon/digits.tsv")).unwrap()).unwrap();
            let mut ctxs: Vec<String> = table.rows(SEC_Q).step_by(7).map(|r| r.0.to_string()).collect();
            let v = table.v();
            let mut by_rows: Vec<(u32, String)> =
                (0..v.n(SEC_P_OUTER)).map(|i| (v.run(i).1, v.key_str(SEC_P_OUTER, i).to_string())).collect();
            by_rows.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            ctxs.extend(by_rows.into_iter().take(64).map(|x| x.1));
            // 8 contexts of each kind of the plain branch the model has (a row without a class is rare).
            let by_kind = lm.test_contexts_by_kind(8);
            let kind_samples: Vec<String> = by_kind.iter().filter_map(|v| v.first().cloned()).collect();
            ctxs.extend(by_kind.into_iter().flatten());
            ctxs.extend(
                [
                    "<s>",
                    "的",
                    "我",
                    "你",
                    "是",
                    "了",
                    "在",
                    "有",
                    "不",
                    "下午",
                    "價格",
                    "比賽用嗎",
                    "\u{1}no-such-word",
                ]
                .map(String::from),
            );
            ctxs.sort();
            ctxs.dedup();
            Env { lm, table, ctxs, kind_samples }
        })
    }

    fn capped(mask: u32) -> CappedLexicon {
        let e = env();
        let (dir, packs) = (root().join("data/lexicon"), root().join("data/packs"));
        let (lex, pack_text) = load_lexicon_packs(&dir, (mask != 0).then_some((packs.as_path(), mask))).unwrap();
        let overlay = capping_overlay(&dir, &pack_text).unwrap();
        let demote = Demote::parse(&std::fs::read_to_string(dir.join("demote.tsv")).unwrap()).unwrap();
        let oov = read_packs_detailed(&packs, mask & PACK_OOV).unwrap();
        CappedLexicon::with_packs(lex, &overlay, &oov, &e.lm, Some(&demote)).unwrap()
    }

    /// The scorer over `capped` for `profile`, handed to `f` with the index.
    fn with_scorer<R>(capped: &CappedLexicon, profile: Profile, f: impl FnOnce(&Scorer, &Index) -> R) -> R {
        let e = env();
        let idx = capped.predict_index(&e.lm);
        let (legal, words) = (capped.legal(&e.lm), idx.digit_words_shared(&e.table.all_words()));
        let sums = DigitSums::build(&e.table, idx, &words, &e.lm);
        f(&Scorer { table: &e.table, lm: &e.lm, idx, legal: &legal, sums: &sums, cfg: e.lm.scoring(profile) }, idx)
    }

    fn unit(p: &[char]) -> [Unit; 1] {
        [Unit { chars: p.to_vec(), done: false, tone: None }]
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }

    #[derive(Default)]
    struct Stats {
        pairs: usize,
        max_diff: f64,
        neg_inf: usize,
        /// Contexts by kind, plain branch: no row, a row without a class, a row with a class; digit branch: no `Q` row, `Q` row without `P` rows, with.
        kinds: [usize; 6],
    }

    fn check(sc: &Scorer, c: &str, digit: bool, p: &[char], st: &mut Stats) {
        let u = unit(p);
        let (a, b) = (sc.lp_z(c, digit, &u), sc.lp_z_whole(c, digit, &u));
        st.pairs += 1;
        if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
            assert_eq!(a.to_bits(), b.to_bits(), "{c:?} {p:?} digit {digit}: {a} vs {b}");
            st.neg_inf += 1;
            return;
        }
        let d = (a - b).abs();
        assert!(d <= 1e-9, "{c:?} {p:?} digit {digit}: {a} vs {b}, differ by {d}");
        st.max_diff = st.max_diff.max(d);
        let k = if digit {
            let (q, run) = (sc.table.q_count(c), sc.table.p_run(c).len());
            3 + match (q, run) {
                (None, _) => 0,
                (Some(_), 0) => 1,
                _ => 2,
            }
        } else {
            let pc = sc.lm.plain_ctx(sc.lm.context_of(c));
            if pc.tot == 0.0 {
                0
            } else if pc.cv.is_none() {
                1
            } else {
                2
            }
        };
        st.kinds[k] += 1;
    }

    /// The 1-character prefixes (all), the slow ones, and every 5th prefix of two and three characters.
    fn panel(idx: &Index) -> Vec<Vec<char>> {
        let all = idx.prefixes();
        let mut out: Vec<Vec<char>> = all.iter().filter(|p| p.len() == 1).cloned().collect();
        out.extend(all.iter().filter(|p| p.len() > 1).step_by(5).cloned());
        out
    }

    fn shared_capped(mask: u32) -> &'static CappedLexicon {
        static C0: OnceLock<CappedLexicon> = OnceLock::new();
        static C29: OnceLock<CappedLexicon> = OnceLock::new();
        match mask {
            0 => C0.get_or_init(|| capped(0)),
            29 => C29.get_or_init(|| capped(29)),
            _ => unreachable!("unsupported shared mask {mask}"),
        }
    }

    fn run(mask: u32, profile: Profile) -> Stats {
        let (e, cap) = (env(), shared_capped(mask));
        with_scorer(cap, profile, |sc, idx| {
            let (panel, all) = (panel(idx), idx.prefixes());
            let mut st = Stats::default();
            for digit in [false, true] {
                for c in e.ctxs.iter().step_by(64).chain(&e.kind_samples) {
                    for p in ["ㄧ", "ㄅ", "ㄉ"] {
                        check(sc, c, digit, &p.chars().collect::<Vec<_>>(), &mut st);
                    }
                }
                for p in &panel {
                    for c in ["<s>", "的", "下午", "\u{1}no-such-word", &e.ctxs[e.ctxs.len() / 2]] {
                        check(sc, c, digit, p, &mut st);
                    }
                }
                let mut rng = Rng(0x5eed_0001 + digit as u64);
                for _ in 0..100 {
                    check(sc, &e.ctxs[rng.next(e.ctxs.len())], digit, &all[rng.next(all.len())], &mut st);
                }
            }
            println!(
                "lp_z split vs whole: mask {mask} {profile:?}: {} pairs, max |diff| {:.3e}, -inf {}, context kinds (plain none/no class/class, digits no Q/Q no P/Q with P) {:?}",
                st.pairs, st.max_diff, st.neg_inf, st.kinds
            );
            st
        })
    }

    fn assert_lp_z_split(mask: u32, profile: Profile) {
        let st = run(mask, profile);
        assert!(st.kinds.iter().all(|&n| n > 0), "every kind of context is covered: {:?}", st.kinds);
    }

    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_core_chat() {
        assert_lp_z_split(0, Profile::Chat);
    }

    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_packs_formal() {
        assert_lp_z_split(29, Profile::Formal);
    }

    /// A prefix with no word (the bucket is not there): minus infinity from both, and the tables say there is nothing.
    #[test]
    fn a_prefix_without_words_is_minus_infinity() {
        with_scorer(shared_capped(29), Profile::Chat, |sc, idx| {
            let p: Vec<char> = "ㄦㄦㄦ".chars().collect();
            assert!(idx.prefix_sums(&p, 0).is_none());
            for digit in [false, true] {
                assert_eq!(sc.lp_z("下午", digit, &unit(&p)), f64::NEG_INFINITY);
                assert_eq!(sc.lp_z_whole("下午", digit, &unit(&p)), f64::NEG_INFINITY);
            }
        });
    }

    /// The seen words of a plain `Found` as (model id, count, score bits); `None` for the other kinds and for no `Found`.
    fn plain_seen_bits(f: &Option<Found<'_>>) -> Option<Vec<(u32, u32, u64)>> {
        match f {
            Some(Found::Plain { seen, .. }) => Some(seen.iter().map(|&(w, k, lp)| (w, k, lp.to_bits())).collect()),
            _ => None,
        }
    }

    /// `split_find` for `p` with and without the kept list: the same words in the same order with the same score bits, and the same `lp_z` bits.
    /// Returns whether the kept list was walked.
    fn same_both_ways(sc: &Scorer, r: &mut PlainReuse, c: &str, p: &[char]) -> bool {
        let before = r.hits;
        let (a, b) = (sc.split_find(c, false, p, None), sc.split_find(c, false, p, Some(&mut *r)));
        assert_eq!(plain_seen_bits(&a), plain_seen_bits(&b), "{c:?} {p:?}: the seen words");
        assert_eq!(sc.split_total(a).to_bits(), sc.split_total(b).to_bits(), "{c:?} {p:?}: lp_z");
        r.hits > before
    }

    /// Contract digits-plain-reuse §3 item 2: 2,000 seeded (context, p1, p2) on the shipped lexicon and model, with no layer and with the four default packs, in both profiles; the
    /// contexts include a sentence start, a context the model does not have and every kind of row. `p2` starts with `p1`, except every 5th triple (no hit then).
    #[test]
    fn the_kept_list_gives_the_walk_of_the_whole_row() {
        let e = env();
        for (mask, profile) in [(0, Profile::Chat), (29, Profile::Chat), (29, Profile::Formal)] {
            with_scorer(shared_capped(mask), profile, |sc, idx| {
                let all = idx.prefixes();
                let longer: Vec<&Vec<char>> = all.iter().filter(|p| p.len() >= 2).collect();
                let (mut rng, mut hits, mut misses, mut longest) = (Rng(0x5eed_0100 + mask as u64), 0, 0, 0);
                for i in 0..200 {
                    let c = if i % 50 == 0 { "<s>" } else { e.ctxs[rng.next(e.ctxs.len())].as_str() };
                    let p2 = longer[rng.next(longer.len())];
                    let p1: Vec<char> = if i % 5 == 4 {
                        all[rng.next(all.len())].iter().take(1).copied().collect()
                    } else {
                        p2[..1].to_vec()
                    };
                    if c == "<s>" {
                        for digit in [false, true] {
                            for p in [p1.as_slice(), p2.as_slice()] {
                                let walk = sc.split_total(sc.split_find(c, digit, p, None));
                                assert_eq!(sc.lp_z(c, digit, &unit(p)).to_bits(), walk.to_bits());
                            }
                        }
                    }
                    let mut r = PlainReuse::default();
                    // p1 builds the list (or has no words and builds nothing); p2 walks it when it can.
                    assert!(!same_both_ways(sc, &mut r, c, &p1) || p1.len() > 1);
                    let hit = same_both_ways(sc, &mut r, c, p2);
                    assert!(!hit || p2.starts_with(&p1), "{c:?} {p1:?} {p2:?}: walked a list of another prefix");
                    if i % 5 != 4 && sc.idx.pid(&p1).is_some() && idx.prefix_sums(&p1, 0).is_some() {
                        assert!(hit, "{c:?} {p1:?} {p2:?}: the list of p1 was not walked");
                    }
                    // A third call on the same list: the list was not changed by the call that walked it.
                    if hit {
                        assert!(same_both_ways(sc, &mut r, c, p2), "{c:?} {p2:?}: the list changed");
                    }
                    longest = longest.max(r.max_kept);
                    (hits, misses) = (hits + hit as usize, misses + !hit as usize);
                }
                println!(
                    "kept list: mask {mask} {profile:?}: {hits} walked the list, {misses} did not, longest list {longest}"
                );
                assert!(hits > 100 && longest > 0);
            });
        }
    }

    /// Contract digits-plain-reuse §1 step 1, what empties the list: another context, the backspace to a unit of length 0 (`clear`), another model, another
    /// lexicon (packs), another profile (`bind`). After each, the next call of a longer prefix walks the whole row, and still gives the same words.
    #[test]
    fn what_empties_the_kept_list() {
        use std::sync::Arc;
        let e = env();
        let (p1, p2): (Vec<char>, Vec<char>) = ("ㄅ".chars().collect(), "ㄅㄧ".chars().collect());
        with_scorer(shared_capped(29), Profile::Chat, |sc, _| {
            let built = |r: &mut PlainReuse| {
                r.clear();
                assert!(!same_both_ways(sc, r, "下午", &p1));
                assert!(r.max_kept > 0);
            };
            let mut r = PlainReuse::default();
            built(&mut r);
            assert!(same_both_ways(sc, &mut r, "下午", &p2), "premise: the list is walked");
            // The context changes.
            for other in ["<s>", "的", "\u{1}no-such-word"] {
                assert!(!same_both_ways(sc, &mut r, other, &p2), "context {other:?}");
            }
            // The backspace to a unit of length 0.
            built(&mut r);
            r.clear();
            assert!(!same_both_ways(sc, &mut r, "下午", &p2), "after clear");
            // A new run: the list of the run before is not walked, the counts start again, and the buffer is the same allocation.
            built(&mut r);
            assert!(same_both_ways(sc, &mut r, "下午", &p2));
            let (cap, at) = (r.kept.capacity(), r.kept.as_ptr());
            r.new_run();
            assert_eq!((r.hits, r.max_kept), (0, 0));
            assert!(!same_both_ways(sc, &mut r, "下午", &p2), "after new_run: the list of the run before");
            assert!(
                !same_both_ways(sc, &mut r, "下午", &p1) && r.kept.capacity() == cap && r.kept.as_ptr() == at,
                "the buffer is kept across runs"
            );
            // The prefix is not longer, or does not start with the kept one.
            built(&mut r);
            for p in [&p1[..], &"ㄉㄧ".chars().collect::<Vec<_>>()[..]] {
                assert!(!same_both_ways(sc, &mut r, "下午", p), "{p:?}");
            }
            assert!(same_both_ways(sc, &mut r, "下午", &p2), "the calls that did not walk the list left it as it was");
            // A prefix of one symbol is always walked over the row and replaces the list (the first symbol of a new unit).
            let (q1, q2): (Vec<char>, Vec<char>) = ("ㄧ".chars().collect(), "ㄧㄠ".chars().collect());
            assert!(!same_both_ways(sc, &mut r, "下午", &q1));
            assert!(!same_both_ways(sc, &mut r, "下午", &p2), "the list of ㄧ replaced the list of ㄅ");
            assert!(same_both_ways(sc, &mut r, "下午", &q2));
            // Another model, another lexicon, another profile: `bind` empties it; the same three bound again leave it.
            let (lm, lex) = (Arc::new(Lm::load(&root().join("data/lm/bigram.sjlm")).unwrap()), Arc::new(capped(29)));
            let (lm2, lex2) = (Arc::new(Lm::load(&root().join("data/lm/bigram.sjlm")).unwrap()), Arc::new(capped(0)));
            built(&mut r);
            r.bind(&lm, &lex, Profile::Chat, true);
            built(&mut r);
            r.bind(&lm, &lex, Profile::Chat, true);
            assert!(same_both_ways(sc, &mut r, "下午", &p2), "bound again to the same: kept");
            for (l, c, pr) in [(&lm2, &lex, Profile::Chat), (&lm, &lex2, Profile::Chat), (&lm, &lex, Profile::Formal)] {
                built(&mut r);
                r.bind(&lm, &lex, Profile::Chat, true);
                built(&mut r);
                r.bind(l, c, pr, true);
                assert!(!same_both_ways(sc, &mut r, "下午", &p2), "model, lexicon or profile changed");
            }
            // The switch off: never built, never walked.
            r.bind(&lm, &lex, Profile::Chat, false);
            assert!(!same_both_ways(sc, &mut r, "下午", &p1) && !same_both_ways(sc, &mut r, "下午", &p2));
            let _ = e;
        });
    }

    /// Contract slowkey-1 §3 item 5: every resident structure this slice adds, itemised and summed, at most 8 MiB.
    #[test]
    fn what_the_tables_keep_resident_is_under_8_mib() {
        const LIMIT: usize = 8 << 20;
        let e = env();
        let (mut core_total, mut digits_core) = (0, 0);
        let mut layers = Vec::new();
        for mask in [0u32, 29, 1] {
            let cap = capped(mask);
            let idx = cap.predict_index(&e.lm);
            let (core, layer) = idx.lpz_bytes();
            let words = idx.digit_words_shared(&e.table.all_words());
            let digits = DigitSums::build(&e.table, idx, &words, &e.lm).bytes();
            let (c, l, d): (usize, usize, usize) =
                (core.iter().map(|x| x.1).sum(), layer.iter().map(|x| x.1).sum(), digits.iter().map(|x| x.1).sum());
            if mask == 0 {
                (core_total, digits_core) = (c, d);
                for (n, b) in core.iter().chain(&digits) {
                    println!("lpz memory: {n}: {b} bytes");
                }
            } else {
                assert_eq!(c, core_total, "the core part is shared by every index over the same core");
                for (n, b) in layer.iter().chain(&digits) {
                    println!("lpz memory: mask {mask}: {n}: {b} bytes");
                }
                layers.push((mask, l, d));
            }
        }
        let (_, l29, d29) = layers[0];
        let shipping = core_total + l29 + d29;
        let sampled: usize = core_total
            + layers[1..].iter().map(|x| x.1).sum::<usize>()
            + layers[1..].iter().map(|x| x.2).max().unwrap_or(0);
        println!(
            "lpz memory: core {core_total} + layer(29) {l29} + digits {d29} = {shipping} bytes ({:.2} MiB); core + pack(1) {sampled} bytes ({:.2} MiB); digits without a layer {digits_core}",
            shipping as f64 / 1048576.0,
            sampled as f64 / 1048576.0
        );
        assert!(shipping <= LIMIT && sampled <= LIMIT, "the tables are over 8 MiB");
    }
}
