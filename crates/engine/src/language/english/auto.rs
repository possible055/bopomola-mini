//! English or Zhuyin at the closing key of a syllable (docs/spec/english-mixed.md §16): the count table `english.tsv` and the two scores
//! the engine compares at a decision point. A port of reference/proto/english_score.py (`Table`); Python is the baseline and
//! `core/tests/engine_auto_english.rs` compares `lp_e` bit for bit. Every sum is a plain left-to-right float sum in the order written here.

/// The shipping cell of the grid theta in {1, 2, 3} by kappa in {1, 1.5, 2} by kappa_dup in {0, 3} (docs/spec/english-mixed.md §16.4): the cell
/// the registered rule picked (every cell was feasible; this one has the highest English first-place rate on the tuning probe).
/// The mark of an `E` row's optional fourth field (docs/spec/english-mixed.md §16.5).
pub const NO_PREDICT: &str = "nopredict";
pub const THETA: f64 = 1.0;
pub const KAPPA: f64 = 2.0;
pub const KAPPA_DUP: f64 = 3.0;
/// Not in the grid: a key the reversal guard took out of column order.
pub const KAPPA_REV: f64 = 2.0;
/// beta of P(E | C).
const BETA: f64 = 1.0;
/// An English string is at most this long, and a word the table lacks needs at least `UNSEEN_MIN` letters to be scored by its letters.
pub const MAX_LEN: usize = 32;
pub const UNSEEN_MIN: usize = 5;
/// Add-0.5 over the 26 letters and the end mark.
const TRI_ADD: f64 = 0.5;
const TRI_KINDS: f64 = 27.0;

/// The knobs of the comparison (the CLIs' `--auto-theta`, `--auto-kappa`, `--auto-kappa-dup`); the constants in an engine nothing has set.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    pub theta: f64,
    pub kappa: f64,
    pub kappa_dup: f64,
    pub kappa_rev: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params { theta: THETA, kappa: KAPPA, kappa_dup: KAPPA_DUP, kappa_rev: KAPPA_REV }
    }
}

/// Whether `e` is a string the comparison is made for: `[a-z][a-z0-9]{0,31}`.
pub fn valid(e: &str) -> bool {
    let b = e.as_bytes();
    !b.is_empty()
        && b.len() <= MAX_LEN
        && b[0].is_ascii_lowercase()
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
}

/// The count table (docs/spec/english-mixed.md §16.5). Absent or malformed means the feature is off: `parse` returns `None` and says nothing else.
///
/// Every key lives once in `arena`; each section is a flat array sorted by key and read by binary search (see `DigitTable`). A repeated `D` or `L` row
/// keeps its last value; a repeated `E` or `G` row makes the table malformed.
pub struct AutoTable {
    t: u64,
    n: u64,
    a: u64,
    arena: Box<str>,
    d: Box<[(Span, u64, u64)]>,
    /// (word, count, marked `nopredict`): packed into 16 bytes (`ERow`, H3 / `SEC-3A-09`).
    /// A marked word is left out of the English completions (docs/spec/prediction.md §3.5).
    e: Box<[ERow]>,
    /// G(xyz) and G(xy.), over `^`, the letters and `$`.
    g3: Box<[([u8; 3], u64)]>,
    g2: Box<[([u8; 2], u64)]>,
    /// L(n) for n in UNSEEN_MIN..=MAX_LEN (other indices stay 0) and their sum.
    l: [u64; MAX_LEN + 1],
    sum_l: u64,
}

/// Packed `E` table row (16 bytes, zero alignment padding waste; H3 / `SEC-3A-09`).
#[derive(Clone, Copy)]
struct ERow {
    count: u64,
    off: u32,
    len: u16,
    nopredict: bool,
}

const _: () = assert!(std::mem::size_of::<ERow>() == 16);

impl ERow {
    #[inline]
    fn span(self) -> Span {
        Span { off: self.off, len: self.len }
    }
}

/// A string inside a table's arena.
#[derive(Clone, Copy)]
struct Span {
    off: u32,
    len: u16,
}

fn intern(arena: &mut String, s: &str) -> Option<Span> {
    let len = u16::try_from(s.len()).ok()?;
    let off = u32::try_from(arena.len()).ok()?;
    u32::try_from(arena.len().checked_add(s.len())?).ok()?;
    arena.push_str(s);
    Some(Span { off, len })
}

#[derive(Default)]
struct AutoCounts {
    d_cnt: usize,
    d_bytes: usize,
    e_cnt: usize,
    e_bytes: usize,
    g3_cnt: usize,
}

impl AutoCounts {
    fn feed(&mut self, line: &str) {
        if line.is_empty() || line.starts_with('#') {
            return;
        }
        let mut it = line.split('\t');
        match (it.next(), it.next()) {
            (Some("D"), Some(k)) => {
                self.d_cnt += 1;
                self.d_bytes = self.d_bytes.saturating_add(k.len());
            }
            (Some("E"), Some(k)) => {
                self.e_cnt += 1;
                self.e_bytes = self.e_bytes.saturating_add(k.len());
            }
            (Some("G"), _) => self.g3_cnt += 1,
            _ => {}
        }
    }
}

impl AutoTable {
    /// The heap bytes of each section (`core_size` prints them): the arena, then every array as length × element size; and the row counts.
    #[cfg(test)]
    pub(crate) fn field_bytes(&self) -> Vec<(&'static str, usize, usize)> {
        // The element size from the array itself, so a field whose type changes cannot be counted at its old size.
        use std::mem::size_of_val;
        vec![
            ("arena", self.arena.len(), self.arena.len()),
            ("d", size_of_val(&*self.d), self.d.len()),
            ("e", size_of_val(&*self.e), self.e.len()),
            ("g3", size_of_val(&*self.g3), self.g3.len()),
            ("g2", size_of_val(&*self.g2), self.g2.len()),
        ]
    }

    /// Read `english.tsv` from `path` in two 64 KiB buffered passes so the file text is never held in memory,
    /// matching `parse(&std::fs::read_to_string(path))` on every valid and malformed input (CRLF included).
    pub fn load(path: &std::path::Path) -> Option<AutoTable> {
        use std::io::{BufRead, BufReader, Seek};
        let file = std::fs::File::open(path).ok()?;
        let mut r = BufReader::with_capacity(64 * 1024, file);
        let mut counts = AutoCounts::default();
        let mut line = String::new();
        loop {
            line.clear();
            if r.read_line(&mut line).ok()? == 0 {
                break;
            }
            counts.feed(line.strip_suffix('\n').unwrap_or(&line));
        }
        r.rewind().ok()?;
        AutoTable::parse_stream(counts, |on_line| loop {
            line.clear();
            if r.read_line(&mut line).ok()? == 0 {
                return Some(());
            }
            if !on_line(line.strip_suffix('\n').unwrap_or(&line)) {
                return None;
            }
        })
    }

    pub fn parse(text: &str) -> Option<AutoTable> {
        let mut counts = AutoCounts::default();
        for line in text.split('\n') {
            counts.feed(line);
        }
        AutoTable::parse_stream(counts, |on_line| {
            for line in text.split('\n') {
                if !on_line(line) {
                    return None;
                }
            }
            Some(())
        })
    }

    fn parse_stream(
        counts: AutoCounts,
        drive: impl FnOnce(&mut dyn FnMut(&str) -> bool) -> Option<()>,
    ) -> Option<AutoTable> {
        let (mut t, mut n, mut a, mut l) = (0, 0, 0, [0; MAX_LEN + 1]);
        let mut d_arena = String::with_capacity(counts.d_bytes);
        let mut arena = String::with_capacity(counts.e_bytes.saturating_add(counts.d_bytes));
        let mut d: Vec<(Span, u64, u64)> = Vec::with_capacity(counts.d_cnt);
        let mut e: Vec<ERow> = Vec::with_capacity(counts.e_cnt);
        let mut g3: Vec<([u8; 3], u64)> = Vec::with_capacity(counts.g3_cnt);
        // Digits only: `parse` alone would take a leading `+`, which the Python reader refuses.
        let num =
            |x: Option<&str>| x.filter(|s| s.bytes().all(|b| b.is_ascii_digit())).and_then(|s| s.parse::<u64>().ok());
        let mut parse_line = |line: &str| -> Option<()> {
            if line.is_empty() || line.starts_with('#') {
                return Some(());
            }
            let mut it = line.split('\t');
            let f0 = it.next()?;
            let f1 = it.next();
            let f2 = it.next();
            let f3 = it.next();
            let f4 = it.next();
            match f0 {
                "T" => t = num(f1)?,
                "N" => n = num(f1)?,
                "A" => a = num(f1)?,
                "D" => {
                    let sp = intern(&mut d_arena, f1?)?;
                    d.push((sp, num(f2)?, num(f3)?));
                }
                "E" => {
                    let k = f1?;
                    if !valid(k) {
                        return None;
                    }
                    // An optional fourth field, the mark `nopredict` and nothing else (docs/spec/english-mixed.md §16.5).
                    let marked = match (f3, f4) {
                        (None, _) => false,
                        (Some(m), None) if m == NO_PREDICT => true,
                        _ => return None,
                    };
                    let sp = intern(&mut arena, k)?;
                    e.push(ERow { count: num(f2)?, off: sp.off, len: sp.len, nopredict: marked });
                }
                "G" => {
                    let g: [u8; 3] = f1?.as_bytes().try_into().ok()?;
                    let ok = |c: u8, extra: u8| c.is_ascii_lowercase() || c == extra;
                    if !(ok(g[0], b'^') && ok(g[1], b'^') && ok(g[2], b'$')) {
                        return None;
                    }
                    g3.push((g, num(f2)?));
                }
                "L" => {
                    let k =
                        num(f1).and_then(|v| usize::try_from(v).ok()).filter(|k| (UNSEEN_MIN..=MAX_LEN).contains(k))?;
                    l[k] = num(f2)?;
                }
                _ => return None,
            }
            Some(())
        };
        drive(&mut |line| parse_line(line).is_some())?;
        // A repeated D row: the last one wins. A repeated E or G row: no table.
        d.sort_by(|x, y| {
            let sx = &d_arena[x.0.off as usize..x.0.off as usize + x.0.len as usize];
            let sy = &d_arena[y.0.off as usize..y.0.off as usize + y.0.len as usize];
            sx.cmp(sy)
        });
        d.reverse();
        d.dedup_by(|x, y| {
            let sx = &d_arena[x.0.off as usize..x.0.off as usize + x.0.len as usize];
            let sy = &d_arena[y.0.off as usize..y.0.off as usize + y.0.len as usize];
            sx == sy
        });
        d.reverse();
        for row in &mut d {
            let k = &d_arena[row.0.off as usize..row.0.off as usize + row.0.len as usize];
            row.0 = intern(&mut arena, k)?;
        }
        drop(d_arena);
        // `e` and `g3` reject duplicates below, so unstable in-place sort avoids allocating a merge buffer.
        e.sort_unstable_by(|x, y| {
            let sx = &arena[x.off as usize..x.off as usize + x.len as usize];
            let sy = &arena[y.off as usize..y.off as usize + y.len as usize];
            sx.cmp(sy)
        });
        g3.sort_unstable_by_key(|r| r.0);
        if e.windows(2).any(|w| {
            let s0 = &arena[w[0].off as usize..w[0].off as usize + w[0].len as usize];
            let s1 = &arena[w[1].off as usize..w[1].off as usize + w[1].len as usize];
            s0 == s1
        }) || g3.windows(2).any(|w| w[0].0 == w[1].0)
        {
            return None;
        }
        let mut g2: Vec<([u8; 2], u64)> = Vec::new();
        for &(g, c) in &g3 {
            match g2.last_mut() {
                Some(last) if last.0 == [g[0], g[1]] => last.1 = last.1.checked_add(c)?,
                _ => g2.push(([g[0], g[1]], c)),
            }
        }
        let sum_l = l.iter().try_fold(0u64, |s, &x| s.checked_add(x))?;
        if !(t > 0 && n > 0) {
            return None;
        }
        Some(AutoTable {
            t,
            n,
            a,
            arena: arena.into_boxed_str(),
            d: d.into_boxed_slice(),
            e: e.into_boxed_slice(),
            g3: g3.into_boxed_slice(),
            g2: g2.into_boxed_slice(),
            l,
            sum_l,
        })
    }

    fn s(&self, sp: Span) -> &str {
        &self.arena[sp.off as usize..sp.off as usize + sp.len as usize]
    }

    /// The row of `key` in a section sorted by key.
    fn find<'a, T>(&self, rows: &'a [T], span: impl Fn(&T) -> Span, key: &str) -> Option<&'a T> {
        rows.binary_search_by(|r| self.s(span(r)).cmp(key)).ok().map(|i| &rows[i])
    }

    /// (N(C->E) + beta P(E)) / (N(C) + beta), P(E) = N(E) / T; no D row for `ctx`: P(E).
    pub fn p_e_given(&self, ctx: &str) -> f64 {
        let p = self.n as f64 / self.t as f64;
        match self.find(&self.d, |r| r.0, ctx) {
            None => p,
            Some(&(_, a, b)) => (a as f64 + BETA * p) / (b as f64 + BETA),
        }
    }

    /// log10 P_char(e): log10 P_L(|e|), then the log10 of each of the |e| + 1 trigram probabilities, left to right (`e` is letters only).
    fn lp_char(&self, e: &[u8]) -> f64 {
        let mut lp = ((self.l[e.len()] as f64 + 1.0) / (self.sum_l as f64 + (MAX_LEN - UNSEEN_MIN + 1) as f64)).log10();
        let (mut x, mut y) = (b'^', b'^');
        for &z in e.iter().chain(std::iter::once(&b'$')) {
            let g3 = self.g3.binary_search_by_key(&[x, y, z], |r| r.0).ok().map_or(0, |i| self.g3[i].1) as f64;
            let g2 = self.g2.binary_search_by_key(&[x, y], |r| r.0).ok().map_or(0, |i| self.g2[i].1) as f64;
            lp += ((g3 + TRI_ADD) / (g2 + TRI_ADD * TRI_KINDS)).log10();
            (x, y) = (y, z);
        }
        lp
    }

    /// log10 P(e | E): a word of the table by its count; a word of five or more letters the table lacks by the pruned mass and its letters;
    /// anything else (shorter, or with a digit) is minus infinity.
    pub fn lp_word(&self, e: &str) -> f64 {
        let den = self.n as f64 + self.a as f64;
        if let Some(row) = self.find(&self.e, |r| r.span(), e) {
            return (row.count as f64 / den).log10();
        }
        let b = e.as_bytes();
        if b.len() < UNSEEN_MIN || b.len() > MAX_LEN || !b.iter().all(u8::is_ascii_lowercase) || self.a == 0 {
            return f64::NEG_INFINITY;
        }
        (self.a as f64 / den).log10() + self.lp_char(b)
    }

    /// lpE = log10 P(E | C) + log10 P(e | E).
    pub fn lp_e(&self, ctx: &str, e: &str) -> f64 {
        self.p_e_given(ctx).log10() + self.lp_word(e)
    }

    /// Whether the table has an `E` row for `e` (tools: "not in the table").
    pub fn has(&self, e: &str) -> bool {
        self.find(&self.e, |r| r.span(), e).is_some()
    }

    /// Every `E` row: the word and its count (docs/spec/prediction.md §3.5: the English completions of an open run).
    pub fn words(&self) -> impl Iterator<Item = (&str, u64)> {
        self.e.iter().map(|r| (self.s(r.span()), r.count))
    }

    /// The words marked `nopredict` (docs/spec/prediction.md §3.5: left out of the English completions; typing and the auto decision ignore it).
    pub fn no_predict_words(&self) -> impl Iterator<Item = &str> {
        self.e.iter().filter(|r| r.nopredict).map(|r| self.s(r.span()))
    }
}

/// lpZ of a decision point: the log10 sum of the compatible words' probabilities, plus the reading term of the best of them, minus the
/// penalties of the keys that were replaced, replaced by the same key, and taken out of column order. The subtractions in this order.
pub fn lp_z(sum: f64, term: f64, n_ow: u32, n_dup: u32, n_rev: u32, p: &Params) -> f64 {
    sum + term - p.kappa * n_ow as f64 - p.kappa_dup * n_dup as f64 - p.kappa_rev * n_rev as f64
}

/// English wins only when strictly higher than Zhuyin plus theta.
pub fn takes_english(lp_e: f64, lp_z: f64, p: &Params) -> bool {
    lp_e > lp_z + p.theta
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    const TINY: &str = "# t\nT\t1000\nN\t40\nA\t10\nD\t用\t5\t20\nE\tok\t30\nE\tspeech\t10\nG\t^^s\t2\nG\t^sp\t1\nG\tspe\t1\nG\tee$\t1\nL\t5\t3\nL\t6\t1\n";

    #[test]
    fn the_string_rule() {
        for (e, ok) in [
            ("ok", true),
            ("gta6", true),
            ("a", true),
            ("", false),
            ("6a", false),
            ("Ok", false),
            ("a.b", false),
            (&"a".repeat(32), true),
            (&"a".repeat(33), false),
        ] {
            assert_eq!(valid(e), ok, "{e}");
        }
    }

    #[test]
    fn the_three_cases_of_a_word() {
        let t = AutoTable::parse(TINY).unwrap();
        assert_eq!(t.lp_word("ok"), (30.0f64 / 50.0).log10());
        assert!(
            t.lp_word("spell").is_finite() && t.lp_word("zzzzz").is_finite(),
            "an unseen trigram is still a number"
        );
        assert!(t.lp_word("spell") > t.lp_word("zzzzz"));
        for e in ["zzzz", "abcd9", "ls"] {
            assert_eq!(t.lp_word(e), f64::NEG_INFINITY, "{e}");
        }
        assert_eq!(t.p_e_given("用"), (5.0 + 0.04) / 21.0);
        assert_eq!(t.p_e_given("我"), 0.04);
    }

    #[test]
    fn a_bad_table_is_no_table() {
        for bad in [
            "",
            "T\t0\nN\t1\n",
            "T\t9\nN\t1\nX\t1\n",
            "T\t9\nN\t1\nE\tOk\t1\n",
            "T\t9\nN\t1\nE\tok\t1\nE\tok\t2\n",
            "T\t9\nN\t1\nG\tab\t1\n",
            "T\t9\nN\t1\nL\t4\t1\n",
            "T\t9\nN\t1\nG\ta$b\t1\n",
        ] {
            assert!(AutoTable::parse(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn a_tie_is_zhuyin() {
        let p = Params { theta: 1.0, kappa: 1.0, kappa_dup: 3.0, kappa_rev: 2.0 };
        assert_eq!(lp_z(-2.0, -0.5, 4, 1, 1, &p), -2.0 - 0.5 - 4.0 - 3.0 - 2.0);
        assert!(!takes_english(-1.0, -2.0, &p) && takes_english(-0.9, -2.0, &p));
        assert!(!takes_english(f64::NEG_INFINITY, f64::NEG_INFINITY, &p));
    }

    /// `AutoTable` as it was before the flat arrays (a `HashMap` per section), kept so that the test below can compare the two bit for bit on the shipped table.
    struct AutoTableOracle {
        t: u64,
        n: u64,
        a: u64,
        d: HashMap<String, (u64, u64)>,
        e: HashMap<String, u64>,
        g3: HashMap<[u8; 3], u64>,
        g2: HashMap<[u8; 2], u64>,
        l: [u64; MAX_LEN + 1],
        sum_l: u64,
    }

    impl AutoTableOracle {
        fn parse(text: &str) -> Option<AutoTableOracle> {
            let mut tb = AutoTableOracle {
                t: 0,
                n: 0,
                a: 0,
                d: HashMap::new(),
                e: HashMap::new(),
                g3: HashMap::new(),
                g2: HashMap::new(),
                l: [0; MAX_LEN + 1],
                sum_l: 0,
            };
            for line in text.split('\n') {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let f: Vec<&str> = line.split('\t').collect();
                let num = |i: usize| {
                    f.get(i).filter(|x| x.bytes().all(|b| b.is_ascii_digit())).and_then(|x| x.parse::<u64>().ok())
                };
                match *f.first()? {
                    "T" => tb.t = num(1)?,
                    "N" => tb.n = num(1)?,
                    "A" => tb.a = num(1)?,
                    "D" => {
                        tb.d.insert(f.get(1)?.to_string(), (num(2)?, num(3)?));
                    }
                    "E" => {
                        let e = *f.get(1)?;
                        // The optional fourth field: `nopredict` only (it does not change any score).
                        if !matches!(f.get(3..), Some([]) | None | Some([super::NO_PREDICT])) {
                            return None;
                        }
                        if !valid(e) || tb.e.insert(e.to_string(), num(2)?).is_some() {
                            return None;
                        }
                    }
                    "G" => {
                        let g: [u8; 3] = f.get(1)?.as_bytes().try_into().ok()?;
                        let ok = |c: u8, extra: u8| c.is_ascii_lowercase() || c == extra;
                        if !(ok(g[0], b'^') && ok(g[1], b'^') && ok(g[2], b'$')) || tb.g3.insert(g, num(2)?).is_some() {
                            return None;
                        }
                        *tb.g2.entry([g[0], g[1]]).or_default() += tb.g3[&g];
                    }
                    "L" => {
                        let n = num(1).map(|n| n as usize).filter(|n| (UNSEEN_MIN..=MAX_LEN).contains(n))?;
                        tb.l[n] = num(2)?;
                    }
                    _ => return None,
                }
            }
            tb.sum_l = tb.l.iter().sum();
            (tb.t > 0 && tb.n > 0).then_some(tb)
        }

        fn p_e_given(&self, ctx: &str) -> f64 {
            let p = self.n as f64 / self.t as f64;
            match self.d.get(ctx) {
                None => p,
                Some(&(a, b)) => (a as f64 + BETA * p) / (b as f64 + BETA),
            }
        }

        fn lp_char(&self, e: &[u8]) -> f64 {
            let mut lp =
                ((self.l[e.len()] as f64 + 1.0) / (self.sum_l as f64 + (MAX_LEN - UNSEEN_MIN + 1) as f64)).log10();
            let (mut x, mut y) = (b'^', b'^');
            for &z in e.iter().chain(std::iter::once(&b'$')) {
                let g3 = self.g3.get(&[x, y, z]).copied().unwrap_or(0) as f64;
                let g2 = self.g2.get(&[x, y]).copied().unwrap_or(0) as f64;
                lp += ((g3 + TRI_ADD) / (g2 + TRI_ADD * TRI_KINDS)).log10();
                (x, y) = (y, z);
            }
            lp
        }

        fn lp_word(&self, e: &str) -> f64 {
            let den = self.n as f64 + self.a as f64;
            if let Some(&n) = self.e.get(e) {
                return (n as f64 / den).log10();
            }
            let b = e.as_bytes();
            if b.len() < UNSEEN_MIN || b.len() > MAX_LEN || !b.iter().all(u8::is_ascii_lowercase) || self.a == 0 {
                return f64::NEG_INFINITY;
            }
            (self.a as f64 / den).log10() + self.lp_char(b)
        }

        fn lp_e(&self, ctx: &str, e: &str) -> f64 {
            self.p_e_given(ctx).log10() + self.lp_word(e)
        }
    }

    fn shipped() -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon/english.tsv"))
            .unwrap()
    }

    /// A key, the key plus a trailing U+1, and the key without its last character.
    fn near(keys: &[&str]) -> Vec<String> {
        let mut out = vec![String::new()];
        for k in keys {
            let mut cut = k.to_string();
            cut.pop();
            out.extend([k.to_string(), format!("{k}\u{1}"), cut]);
        }
        out
    }

    #[test]
    fn auto_table_flat_equals_hashmap_oracle() {
        let text = shipped();
        let (new, old) = (AutoTable::parse(&text).unwrap(), AutoTableOracle::parse(&text).unwrap());
        let (mut dkeys, mut ekeys): (Vec<&str>, Vec<&str>) =
            (old.d.keys().map(String::as_str).collect(), old.e.keys().map(String::as_str).collect());
        dkeys.sort();
        ekeys.sort();
        assert!(
            new.d.len() == old.d.len()
                && new.e.len() == old.e.len()
                && new.g3.len() == old.g3.len()
                && new.g2.len() == old.g2.len()
        );
        // (h) p_e_given
        let mut n_h = 0;
        for k in near(&dkeys).iter().chain(&near(&ekeys)) {
            assert_eq!(new.p_e_given(k).to_bits(), old.p_e_given(k).to_bits(), "p_e_given {k:?}");
            n_h += 1;
        }
        // (i) lp_word and (k) has: E keys, E keys + q, E keys minus the last letter, unseen strings of 1 to 33 characters
        let mut strings: Vec<String> =
            ekeys.iter().flat_map(|k| [k.to_string(), format!("{k}q"), k[..k.len() - 1].to_string()]).collect();
        strings.extend(
            (1..=33)
                .flat_map(|n| ["zqxjv", "abcde", "spell", "q"].map(|s| s.chars().cycle().take(n).collect::<String>())),
        );
        let mut n_i = 0;
        for e in &strings {
            assert_eq!(new.lp_word(e).to_bits(), old.lp_word(e).to_bits(), "lp_word {e:?}");
            assert_eq!(new.has(e), old.e.contains_key(e), "has {e:?}");
            n_i += 1;
        }
        // (j) lp_e: every D key x 8 fixed strings
        let fixed = [
            ekeys[0].to_string(),
            ekeys[ekeys.len() - 1].to_string(),
            "zqxjv".to_string(),
            "zqxj".to_string(),
            "gta6".to_string(),
            String::new(),
            "a".repeat(32),
            "a".repeat(33),
        ];
        let mut n_j = 0;
        for c in &dkeys {
            for e in &fixed {
                assert_eq!(new.lp_e(c, e).to_bits(), old.lp_e(c, e).to_bits(), "lp_e {c:?} {e:?}");
                n_j += 1;
            }
        }
        // (l) words
        let got: Vec<(String, u64)> = new.words().map(|(w, n)| (w.to_string(), n)).collect();
        let (got_set, old_set): (HashSet<_>, HashSet<_>) =
            (got.iter().cloned().collect(), old.e.iter().map(|(w, n)| (w.clone(), *n)).collect());
        assert_eq!(got.len(), got_set.len());
        assert_eq!(got_set, old_set);
        assert!(
            !dkeys.is_empty() && !ekeys.is_empty(),
            "the shipped english.tsv has D and E rows: an empty section would make the counts below vacuous"
        );
        assert!(
            n_h >= dkeys.len() + ekeys.len()
                && n_i >= ekeys.len()
                && n_j == dkeys.len() * 8
                && got.len() == old.e.len()
        );
        println!(
            "oracle-compared english p_e_given={n_h} lp_word/has={n_i} lp_e={n_j} words={} (D={} E={} G3={} G2={})",
            got.len(),
            dkeys.len(),
            ekeys.len(),
            new.g3.len(),
            new.g2.len()
        );
    }

    /// docs/spec/english-mixed.md §16.5: an E row's optional fourth field is `nopredict` and nothing else; the mark changes no score.
    #[test]
    fn the_nopredict_mark() {
        let marked = TINY.replace("E\tok\t30\n", "E\tok\t30\tnopredict\n");
        let (plain, t) = (AutoTable::parse(TINY).unwrap(), AutoTable::parse(&marked).unwrap());
        assert_eq!(t.no_predict_words().collect::<Vec<_>>(), ["ok"]);
        assert_eq!(plain.no_predict_words().count(), 0);
        for w in ["ok", "speech", "abcde"] {
            assert_eq!(t.lp_word(w).to_bits(), plain.lp_word(w).to_bits(), "lp_word {w}");
            assert_eq!(t.has(w), plain.has(w));
        }
        assert_eq!(t.words().collect::<Vec<_>>(), plain.words().collect::<Vec<_>>());
        for bad in ["E\tok\t30\tNOPREDICT\n", "E\tok\t30\tx\n", "E\tok\t30\tnopredict\tx\n", "E\tok\t30\t\n"] {
            assert!(AutoTable::parse(&TINY.replace("E\tok\t30\n", bad)).is_none(), "{bad:?} is no table");
        }
    }

    #[test]
    fn repeated_rows_and_limits() {
        let head = "T\t100\nN\t10\nA\t5\n";
        // D and L: the last row wins; E and G repeated: no table.
        let t = AutoTable::parse(&format!(
            "{head}D\ta\t1\t2\nD\ta\t3\t4\nL\t5\t7\nL\t5\t8\nE\tok\t3\nG\t^^s\t2\nG\t^^t\t3\n"
        ))
        .unwrap();
        assert_eq!(t.p_e_given("a").to_bits(), ((3.0 + 0.1) / 5.0f64).to_bits());
        assert_eq!((t.sum_l, t.g2.len(), t.g2[0].1), (8, 1, 5), "G rows of one (x, y) pair add up in `g2`");
        assert!(AutoTable::parse(&format!("{head}E\tok\t1\nE\tok\t2\n")).is_none());
        assert!(AutoTable::parse(&format!("{head}G\t^^s\t1\nG\t^^s\t2\n")).is_none());
        assert!(AutoTable::parse("T\t100\r\nN\t10\n").is_none(), "CRLF keeps the CR in the number");
        let big = AutoTable::parse(&format!("{head}E\tok\t{}\n", u64::from(u32::MAX) + 5)).unwrap();
        assert_eq!(big.words().collect::<Vec<_>>(), [("ok", u64::from(u32::MAX) + 5)]);
        assert!(AutoTable::parse(&format!("{head}L\t5\t{}\n", u64::from(u32::MAX) + 5)).is_some());
        assert!(
            AutoTable::parse(&format!("{head}L\t{}\t1\n", u64::from(u32::MAX) + 5)).is_none(),
            "an L length past u32::MAX is no table"
        );
        assert!(
            AutoTable::parse(&format!("{head}L\t5\t{}\nL\t6\t1\n", u64::MAX)).is_none(),
            "sum_l overflow is a None, not a panic"
        );
        let key = |n: usize| "a".repeat(n);
        assert!(AutoTable::parse(&format!("{head}D\t{}\t1\t1\n", key(u16::MAX as usize))).is_some());
        assert!(AutoTable::parse(&format!("{head}D\t{}\t1\t1\n", key(u16::MAX as usize + 1))).is_none());
    }

    #[test]
    fn load_matches_parse_on_valid_and_edge_cases() {
        let dir = std::env::temp_dir().join(format!("shanjie-auto-load-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let write = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let head = "T\t100\nN\t10\nA\t5\n";
        let valid_text = format!(
            "# comment\n\n{head}D\ta\t1\t2\nD\ta\t3\t4\nD\tb\t2\t5\nL\t5\t7\nL\t5\t8\nE\tok\t3\tnopredict\nE\tchat\t9\nG\t^^s\t2\nG\t^^t\t3\n"
        );
        let p_valid = write("valid.tsv", valid_text.as_bytes());
        let (parsed, loaded) = (AutoTable::parse(&valid_text).unwrap(), AutoTable::load(&p_valid).unwrap());
        assert_eq!(loaded.field_bytes(), parsed.field_bytes());
        assert_eq!(loaded.words().collect::<Vec<_>>(), parsed.words().collect::<Vec<_>>());
        assert_eq!(loaded.no_predict_words().collect::<Vec<_>>(), parsed.no_predict_words().collect::<Vec<_>>());
        for (c, w) in [("a", "ok"), ("b", "chat"), ("z", "abcde")] {
            assert_eq!(loaded.lp_e(c, w).to_bits(), parsed.lp_e(c, w).to_bits());
        }
        // Duplicates, CRLF, missing file, non-UTF-8, and u16::MAX key boundary
        assert!(AutoTable::load(&write("dup-e.tsv", format!("{head}E\tok\t1\nE\tok\t2\n").as_bytes())).is_none());
        assert!(AutoTable::load(&write("dup-g.tsv", format!("{head}G\t^^s\t1\nG\t^^s\t2\n").as_bytes())).is_none());
        assert!(AutoTable::load(&write("crlf.tsv", b"T\t100\r\nN\t10\n")).is_none());
        assert!(AutoTable::load(&write("bad-utf8.tsv", b"T\t100\n\xff\xfe\n")).is_none());
        assert!(AutoTable::load(&dir.join("does-not-exist.tsv")).is_none());
        let kmax = "a".repeat(u16::MAX as usize);
        let kover = "a".repeat(u16::MAX as usize + 1);
        assert!(AutoTable::load(&write("kmax.tsv", format!("{head}D\t{kmax}\t1\t1\n").as_bytes())).is_some());
        assert!(AutoTable::load(&write("kover.tsv", format!("{head}D\t{kover}\t1\t1\n").as_bytes())).is_none());
        // Shipped english.tsv parity
        let shipped = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon/english.tsv");
        if shipped.is_file() {
            let text = std::fs::read_to_string(&shipped).unwrap();
            let (p, l) = (AutoTable::parse(&text).unwrap(), AutoTable::load(&shipped).unwrap());
            assert_eq!(l.field_bytes(), p.field_bytes());
            assert_eq!(l.words().collect::<Vec<_>>(), p.words().collect::<Vec<_>>());
            for (c, w) in [("的", "ok"), ("是", "chatgpt"), ("", "unseenword")] {
                assert_eq!(l.lp_e(c, w).to_bits(), p.lp_e(c, w).to_bits());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SEC-3A-09: `ERow` is packed to 16 bytes, preserves `u64` counts > `u32::MAX` and `nopredict`,
    /// and `field_bytes()` accounts for `e` at 16 bytes/row.
    #[test]
    fn erow_packed_layout_preserves_u64_count_and_nopredict() {
        assert_eq!(std::mem::size_of::<ERow>(), 16);
        let big_count = u64::from(u32::MAX) + 123_456;
        let text = format!("T\t1000\nN\t10\nA\t5\nL\t5\t10\nE\tok\t{big_count}\tnopredict\nE\thi\t42\nG\t^^s\t2\n");
        let t = AutoTable::parse(&text).unwrap();
        assert_eq!(t.words().collect::<Vec<_>>(), [("hi", 42), ("ok", big_count)]);
        assert_eq!(t.no_predict_words().collect::<Vec<_>>(), ["ok"]);
        let e_bytes = t.field_bytes().into_iter().find(|(k, _, _)| *k == "e").unwrap().1;
        assert_eq!(e_bytes, 2 * 16);
    }
}
