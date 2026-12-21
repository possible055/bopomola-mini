mod flat_tests {
    use crate::predict::digits::{
        check, DigitTable, Img, BETA, GAMMA, LONG, SEC_C, SEC_D, SEC_P_INNER, SEC_P_OUTER, SEC_Q, SEC_W,
    };
    use std::collections::{HashMap, HashSet};
    use std::path::Path;

    /// `DigitTable` as it was before the flat arrays (a `HashMap` per section), kept so that the test below can compare the two bit for bit on the shipped table.
    struct DigitTableOracle {
        t: u64,
        nd: u64,
        d: HashMap<String, (u64, u64)>,
        w: HashMap<String, u64>,
        q: HashMap<String, u64>,
        p: HashMap<String, HashMap<String, u64>>,
        l: [u64; LONG + 1],
        c: HashMap<char, u64>,
        sum_c: u64,
    }

    impl DigitTableOracle {
        fn parse(text: &str) -> Option<DigitTableOracle> {
            let mut tb = DigitTableOracle {
                t: 0,
                nd: 0,
                d: HashMap::new(),
                w: HashMap::new(),
                q: HashMap::new(),
                p: HashMap::new(),
                l: [0; LONG + 1],
                c: HashMap::new(),
                sum_c: 0,
            };
            for line in text.split('\n') {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let f: Vec<&str> = line.split('\t').collect();
                let num = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok());
                match *f.first()? {
                    "T" => tb.t = num(1)?,
                    "N" => tb.nd = num(1)?,
                    "S" => {
                        num(1)?;
                    }
                    "D" => {
                        tb.d.insert(f.get(1)?.to_string(), (num(2)?, num(3)?));
                    }
                    "W" => {
                        tb.w.insert(f.get(1)?.to_string(), num(2)?);
                    }
                    "Q" => {
                        tb.q.insert(f.get(1)?.to_string(), num(2)?);
                    }
                    "P" => {
                        tb.p.entry(f.get(1)?.to_string()).or_default().insert(f.get(2)?.to_string(), num(3)?);
                    }
                    "L" => {
                        let k = if *f.get(1)? == "10+" {
                            LONG
                        } else {
                            f.get(1)?.parse::<usize>().ok().filter(|k| (1..LONG).contains(k))?
                        };
                        tb.l[k] = num(2)?;
                    }
                    "C" => {
                        let mut ch = f.get(1)?.chars();
                        let (c, None) = (ch.next()?, ch.next()) else { return None };
                        tb.c.insert(c, num(2)?);
                    }
                    _ => return None,
                }
            }
            tb.sum_c = tb.c.values().sum();
            (tb.t > 0 && tb.nd > 0 && tb.sum_c > 0).then_some(tb)
        }

        fn p_d(&self) -> f64 {
            self.nd as f64 / self.t as f64
        }

        fn p_d_given(&self, ctx: &str) -> f64 {
            match self.d.get(ctx) {
                None => self.p_d(),
                Some(&(a, b)) => (a as f64 + BETA * self.p_d()) / (b as f64 + BETA),
            }
        }

        fn p_len(&self, m: usize, ended: bool) -> f64 {
            let m = m.min(LONG);
            let n = if ended || m == LONG { self.l[m] } else { self.l[m..].iter().sum() };
            n as f64 / self.nd as f64
        }

        fn p_ch(&self, ch: char) -> f64 {
            self.c.get(&ch).copied().unwrap_or(0) as f64 / self.sum_c as f64
        }

        fn p_w_given_d(&self, w: &str, pw: f64) -> f64 {
            (self.w.get(w).copied().unwrap_or(0) as f64 + GAMMA * pw) / (self.nd as f64 + GAMMA)
        }

        fn p_w_given_vd(&self, w: &str, v: &str, pw: f64) -> f64 {
            let base = self.p_w_given_d(w, pw);
            match self.q.get(v) {
                None => base,
                Some(&q) => {
                    (self.p.get(v).and_then(|m| m.get(w)).copied().unwrap_or(0) as f64 + GAMMA * base)
                        / (q as f64 + GAMMA)
                }
            }
        }

        fn is_successor(&self, v: &str, w: &str) -> bool {
            self.w.contains_key(w) || self.p.get(v).is_some_and(|m| m.contains_key(w))
        }

        fn successors<'a>(&'a self, v: &'a str) -> impl Iterator<Item = &'a str> + 'a {
            self.w.keys().map(String::as_str).chain(
                self.p
                    .get(v)
                    .into_iter()
                    .flat_map(|m| m.keys().filter(|w| !self.w.contains_key(*w)).map(String::as_str)),
            )
        }

        fn all_words(&self) -> HashSet<&str> {
            self.w
                .keys()
                .map(String::as_str)
                .chain(self.p.values().flat_map(|m| m.keys().map(String::as_str)))
                .collect()
        }
    }

    fn shipped() -> String {
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon/digits.tsv")).unwrap()
    }

    fn sorted(keys: impl Iterator<Item = String>) -> Vec<String> {
        let mut v: Vec<String> = keys.collect();
        v.sort();
        v
    }

    /// A table's key, the key plus a trailing U+1, and the key without its last character: probes that miss the table by one step.
    fn near(keys: &[String]) -> Vec<String> {
        let mut out = vec![String::new(), "我".to_string()];
        for k in keys {
            let mut cut = k.clone();
            cut.pop();
            out.extend([k.clone(), format!("{k}\u{1}"), cut]);
        }
        out
    }

    /// (b) and (c) over `vs` x `ws`, and every `(v, w)` of the `P` rows. Returns (pairs of `p_w_given_vd` compared, pairs of `is_successor` compared).
    fn cross(new: &DigitTable, old: &DigitTableOracle, vs: &[String], ws: &[String]) -> (usize, usize) {
        let (mut n_pw, mut n_succ) = (0, 0);
        let mut one = |v: &str, w: &str| {
            for pw in [0.01, 1e-9] {
                assert_eq!(
                    new.p_w_given_vd(w, v, pw).to_bits(),
                    old.p_w_given_vd(w, v, pw).to_bits(),
                    "p_w_given_vd {v:?} {w:?} {pw}"
                );
                n_pw += 1;
            }
            assert_eq!(new.is_successor(v, w), old.is_successor(v, w), "is_successor {v:?} {w:?}");
            n_succ += 1;
        };
        for (v, m) in &old.p {
            for w in m.keys() {
                one(v, w);
            }
        }
        for v in vs {
            for w in ws {
                one(v, w);
            }
        }
        (n_pw, n_succ)
    }

    /// V of (b): every 128th `Q` key in file order, the 64 `v` with the most `P` rows, and a `v` with no `Q` row. W of (b): every `W` key, the empty string, and every `W` key with a trailing U+1.
    fn sample(old: &DigitTableOracle, text: &str, full: bool) -> (Vec<String>, Vec<String>) {
        let q_in_order: Vec<String> = text
            .lines()
            .filter_map(|l| l.strip_prefix("Q\t"))
            .map(|r| r.split('\t').next().unwrap().to_string())
            .collect();
        let mut vs: Vec<String> = if full { q_in_order } else { q_in_order.into_iter().step_by(128).collect() };
        let mut by_rows: Vec<(&String, usize)> = old.p.iter().map(|(v, m)| (v, m.len())).collect();
        by_rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        vs.extend(by_rows.iter().take(64).map(|(v, _)| (*v).clone()));
        vs.push("\u{1}no-q-row".to_string());
        vs.sort();
        vs.dedup();
        let wkeys = sorted(old.w.keys().cloned());
        let mut ws = wkeys.clone();
        ws.push(String::new());
        ws.extend(wkeys.iter().map(|w| format!("{w}\u{1}")));
        (vs, ws)
    }

    #[test]
    fn digit_table_flat_equals_hashmap_oracle() {
        let text = shipped();
        let (new, old) = (DigitTable::parse(&text).unwrap(), DigitTableOracle::parse(&text).unwrap());
        let (dkeys, wkeys) = (sorted(old.d.keys().cloned()), sorted(old.w.keys().cloned()));
        // (a) p_d_given
        let mut n_d = 0;
        for k in near(&dkeys) {
            assert_eq!(new.p_d_given(&k).to_bits(), old.p_d_given(&k).to_bits(), "p_d_given {k:?}");
            n_d += 1;
        }
        assert!(n_d >= dkeys.len() && new.v().n(SEC_D) == old.d.len() && new.v().n(SEC_D) == dkeys.len());
        // (b), (c)
        let (vs, ws) = sample(&old, &text, false);
        let (n_pw, n_succ) = cross(&new, &old, &vs, &ws);
        let p_rows: usize = old.p.values().map(|m| m.len()).sum();
        assert!(
            n_pw >= 2 * p_rows
                && n_succ >= p_rows
                && new.v().n(SEC_P_INNER) == p_rows
                && new.v().n(SEC_P_OUTER) == old.p.len()
        );
        assert!(new.v().n(SEC_W) == old.w.len() && new.v().n(SEC_W) == wkeys.len() && new.v().n(SEC_Q) == old.q.len());
        // (d) successors: the same set, each word once
        let mut n_s = 0;
        for v in vs.iter().chain(std::iter::once(&"\u{2}not-a-v".to_string())) {
            let got: Vec<String> = new.successors(v).map(String::from).collect();
            let set: HashSet<&str> = got.iter().map(String::as_str).collect();
            assert_eq!(got.len(), set.len(), "successors of {v:?} repeat a word");
            assert_eq!(set, old.successors(v).collect::<HashSet<_>>(), "successors of {v:?}");
            n_s += 1;
        }
        // (e) all_words
        let (words_new, words_old) = (new.all_words(), old.all_words());
        let words_new_ref: HashSet<&str> = words_new.iter().map(String::as_str).collect();
        assert!(!words_new.is_empty() && words_new_ref == words_old);
        // (f) p_len
        let mut n_len = 0;
        for m in 1..=12 {
            for ended in [false, true] {
                assert_eq!(new.p_len(m, ended).to_bits(), old.p_len(m, ended).to_bits(), "p_len {m} {ended}");
                n_len += 1;
            }
        }
        // (g) p_ch
        let chars: Vec<char> = old.c.keys().copied().chain(['我', 'a', '\0', '\u{10FFFF}']).collect();
        for &c in &chars {
            assert_eq!(new.p_ch(c).to_bits(), old.p_ch(c).to_bits(), "p_ch {c:?}");
        }
        assert!(new.v().n(SEC_C) == old.c.len() && !old.c.is_empty() && n_len == 24 && n_s > 0);
        println!(
            "oracle-compared digits d={n_d} p_w_given_vd={n_pw} is_successor={n_succ} successors={n_s} (V={} W={} P rows={p_rows}) all_words={} p_len={n_len} p_ch={}",
            vs.len(),
            ws.len(),
            words_new.len(),
            chars.len()
        );
    }

    /// (b) and (c) over every `Q` key times every `W` key (and the out-of-table words): about 1.7e8 pairs, release only.
    #[test]
    #[ignore = "release only: cargo test --release -p bopomola-engine --lib -- --ignored digit_table_flat_equals_hashmap_oracle_full"]
    fn digit_table_flat_equals_hashmap_oracle_full() {
        let text = shipped();
        let (new, old) = (DigitTable::parse(&text).unwrap(), DigitTableOracle::parse(&text).unwrap());
        let (vs, ws) = sample(&old, &text, true);
        let (n_pw, n_succ) = cross(&new, &old, &vs, &ws);
        assert!(n_pw > 0 && n_succ > 0);
        println!(
            "oracle-compared digits full p_w_given_vd={n_pw} is_successor={n_succ} (V={} W={})",
            vs.len(),
            ws.len()
        );
    }

    #[test]
    fn repeated_keys_keep_the_last_row() {
        let head = "T\t100\nN\t10\nC\t1\t4\n";
        let t = DigitTable::parse(&format!(
            "{head}C\t1\t6\nD\ta\t1\t2\nD\ta\t3\t4\nW\tx\t5\nW\tx\t7\nQ\tv\t9\nQ\tv\t8\nP\tv\tx\t1\nP\tv\ty\t2\nP\tv\tx\t3\nP\tu\ty\t4\n"
        ))
        .unwrap();
        let o = DigitTableOracle::parse(&format!(
            "{head}C\t1\t6\nD\ta\t1\t2\nD\ta\t3\t4\nW\tx\t5\nW\tx\t7\nQ\tv\t9\nQ\tv\t8\nP\tv\tx\t1\nP\tv\ty\t2\nP\tv\tx\t3\nP\tu\ty\t4\n"
        ))
        .unwrap();
        assert_eq!((t.v().n(SEC_C), t.head.sum_c), (1, 6), "C counted once, last value");
        assert_eq!(t.p_ch('1'), 1.0);
        assert_eq!(t.p_d_given("a").to_bits(), ((3.0 + 0.1) / 5.0f64).to_bits());
        assert_eq!(t.p_w_given_vd("x", "v", 0.5).to_bits(), o.p_w_given_vd("x", "v", 0.5).to_bits());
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
    use crate::engine::{capping_overlay, load_lexicon_packs, read_packs_detailed, PACK_OOV};
    use crate::lm::{CappedLexicon, Demote, Lm, Profile};
    use crate::predict::digits::{DigitSums, DigitTable, Found, PlainReuse, Scorer, SEC_P_OUTER, SEC_Q};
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
            ctxs.extend(lm.test_contexts_by_kind(8).into_iter().flatten());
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
            Env { lm, table, ctxs }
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
        let sums = DigitSums::build(&e.table, idx, &words);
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
        static C31: OnceLock<CappedLexicon> = OnceLock::new();
        match mask {
            0 => C0.get_or_init(|| capped(0)),
            29 => C29.get_or_init(|| capped(29)),
            31 => C31.get_or_init(|| capped(31)),
            _ => unreachable!("unsupported shared mask {mask}"),
        }
    }

    fn run(mask: u32, profile: Profile) -> Stats {
        let (e, cap) = (env(), shared_capped(mask));
        with_scorer(cap, profile, |sc, idx| {
            let (panel, all) = (panel(idx), idx.prefixes());
            let mut st = Stats::default();
            for digit in [false, true] {
                for c in e.ctxs.iter().step_by(32) {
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
                for _ in 0..2000 {
                    check(sc, &e.ctxs[rng.next(e.ctxs.len())], digit, &all[rng.next(all.len())], &mut st);
                }
            }
            println!("lp_z split vs whole: mask {mask} {profile:?}: {} pairs, max |diff| {:.3e}, -inf {}, context kinds (plain none/no class/class, digits no Q/Q no P/Q with P) {:?}", st.pairs, st.max_diff, st.neg_inf, st.kinds);
            st
        })
    }

    fn assert_lp_z_split(mask: u32, profile: Profile) {
        let st = run(mask, profile);
        assert!(st.kinds.iter().all(|&n| n > 0), "every kind of context is covered: {:?}", st.kinds);
    }

    // Split by (mask, profile) so libtest runs the five layers in parallel; the shared prefix keeps `--skip lp_z_split_equals_the_whole_bucket_sum` working.
    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_mask0_chat() {
        assert_lp_z_split(0, Profile::Chat);
    }

    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_mask0_formal() {
        assert_lp_z_split(0, Profile::Formal);
    }

    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_mask29_chat() {
        assert_lp_z_split(29, Profile::Chat);
    }

    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_mask29_formal() {
        assert_lp_z_split(29, Profile::Formal);
    }

    #[test]
    fn lp_z_split_equals_the_whole_bucket_sum_mask31_chat() {
        assert_lp_z_split(31, Profile::Chat);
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
                for i in 0..2000 {
                    let c = if i % 50 == 0 { "<s>" } else { e.ctxs[rng.next(e.ctxs.len())].as_str() };
                    let p2 = longer[rng.next(longer.len())];
                    let p1: Vec<char> = if i % 5 == 4 {
                        all[rng.next(all.len())].iter().take(1).copied().collect()
                    } else {
                        p2[..1].to_vec()
                    };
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
                println!("kept list: mask {mask} {profile:?}: {hits} walked the list, {misses} did not, longest list {longest}");
                assert!(hits > 1000 && longest > 0);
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
        for mask in [0u32, 29, 1, 4, 8, 16] {
            let cap = capped(mask);
            let idx = cap.predict_index(&e.lm);
            let (core, layer) = idx.lpz_bytes();
            let words = idx.digit_words_shared(&e.table.all_words());
            let digits = DigitSums::build(&e.table, idx, &words).bytes();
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
        // An engine holds the core part once, one layer and one count-table part; the sum over the four packs' layers alone is the most any reading adds up to.
        let four: usize = core_total
            + layers[1..].iter().map(|x| x.1).sum::<usize>()
            + layers[1..].iter().map(|x| x.2).max().unwrap_or(0);
        println!("lpz memory: core {core_total} + layer(29) {l29} + digits {d29} = {shipping} bytes ({:.2} MiB); core + the four packs' layers {four} bytes ({:.2} MiB); digits without a layer {digits_core}", shipping as f64 / 1048576.0, four as f64 / 1048576.0);
        assert!(shipping <= LIMIT && four <= LIMIT, "the tables are over 8 MiB");
    }
}
