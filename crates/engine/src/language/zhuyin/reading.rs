//! Reading decode (docs/spec/decoder.md §5): the n-gram decoder adds a
//! reading term to the path score of every single-character word, `LAMBDA * max(t(r, w), -CAP)`, t being P5's reading term
//! (the reading-channel research's `lex_logp`) with the sandhi exemption and the `floor_mc` floor and the 16 pairs of
//! `data/lexicon/std-exempt.tsv` (R1g, and the only-reading pairs of tools/std_exempt.py's second rule), the registered arm B-f of section R1c. The table is built by `engine::load_reading_decode` from the merged
//! lexicon and the data directory, and handed to the decoder by `CappedLexicon::with_reading`; the engine (`load_lm`), the evaluation CLI and the replay
//! all call that one function. A lexicon built without it decodes as before. Last of all `with_mass` (reading-counts B, variant T3b) lets the
//! multi-character words tell apart the readings of a character whose single-character scores tie.
use crate::storage::sha256::sha256_hex;
use crate::Lexicon;
use std::collections::{HashMap, HashSet};
use std::io::BufRead;

/// Weight of the reading term in the path score (R1 README, R1c: lambda 2.0 of the registered grid, arm B-f; R1d fixes it, no selection).
pub const LAMBDA: f64 = 2.0;
/// Clip of one single-character word's term: at least -CAP (R1 README: c 4, the clip of P5's cell `lex,1.0,4`).
pub const CAP: f64 = 4.0;
/// The score `data/lexicon/mcbpmf-data.txt` gives a single character's secondary reading it has no count for (the reading-decode research's `LEX_FLOOR`).
/// A pair at this score (or at the lexicon's `no_count` mode score below `LEX_FLOOR` when the character has a counted reading) is estimated from the
/// multi-character words instead (`ReadingDecode::new`); the value is not capped there (only the term's `CAP` clips it).
pub const LEX_FLOOR: f64 = -6.8;
/// The English-or-Zhuyin comparison reads a floor pair's `floor_mc` value clipped at `-AUTO_FLOOR_CAP` (`term_for_auto`; docs/spec/english-mixed.md
/// §16.3). The comparison's cell (theta, kappa, kappa_dup, §16.4) was chosen while every floor value was capped at 1.5; the cap went for the decoder's
/// choices (contract floor-mc uncap), and without a new grid the comparison keeps reading the old scale. Without it `o s 3` and `o s 4` (reversed
/// ㄋㄟˇ, ㄋㄟˋ, whose most likely word 那 or 哪 reads them at `LEX_FLOOR`) became the English `os` (OS-REV-1).
pub const AUTO_FLOOR_CAP: f64 = 1.5;
/// The tone-sandhi readings that cost nothing (the research's `SANDHI`): 一 read ㄧˊ or ㄧˋ and 不 read ㄅㄨˊ are the standard readings before the
/// right tones (docs/spec/decoder.md §8.1), not rare ones. Whatever the next syllable: the rule that picks the sandhi tone is not checked.
pub const SANDHI: [(&str, &str); 3] = [("ㄧˊ", "一"), ("ㄧˋ", "一"), ("ㄅㄨˊ", "不")];
/// `with_mass` adopts a mass-estimated t only when it is at most `-MASS_MIN_DEDUCTION` (variant T3b of the reading-counts B research; a smaller
/// deduction is a tie the multi-character words do not settle, so the reading stays at 0).
pub const MASS_MIN_DEDUCTION: f64 = 1.0;
/// Added to both masses of the ratio in `with_mass`, so a reading no multi-character word reads gets a finite (very negative) t.
const MASS_EPS: f64 = 1e-9;
/// The tone marks and the neutral-tone dot: a syllable without them is its initial and final.
const TONE_MARKS: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];

/// Whether `with_mass` adopts the mass-estimated `t`: a deduction of at least `MASS_MIN_DEDUCTION`, the boundary included.
pub(super) fn mass_adopts(t: f64) -> bool {
    t <= -MASS_MIN_DEDUCTION
}

fn is_floor(score: f64) -> bool {
    (score - LEX_FLOOR).abs() < 1e-9
}

/// The no-count score of a lexicon: the score most single-character (reading, char) pairs share (ties: the larger bit pattern, a fixed choice).
fn no_count_score(by_char: &HashMap<char, Vec<(u32, f64)>>) -> Option<f64> {
    let mut pairs: HashMap<u64, usize> = HashMap::new();
    for &(_, s) in by_char.values().flatten() {
        *pairs.entry(s.to_bits()).or_default() += 1;
    }
    pairs.iter().max_by_key(|&(&bits, &n)| (n, bits)).map(|(&bits, _)| f64::from_bits(bits))
}

/// Whether a single-character pair at `score` (for a character whose largest single-character score is `best`) has no corpus reading count and
/// should be estimated from multi-character words (`build_floor_mc`): either at `LEX_FLOOR` (-6.8), or at the lexicon's `no_count` mode score
/// (only when that mode sits below `LEX_FLOOR` and the character has another reading counted above it; characters whose every reading sits at
/// `no_count` stay tied at 0 for `with_mass`).
fn is_floor_pair(score: f64, best: f64, no_count: Option<f64>) -> bool {
    if is_floor(score) {
        return true;
    }
    no_count.is_some_and(|nc| nc < LEX_FLOOR - 1e-9 && (score - nc).abs() < 1e-9 && best > nc + 1e-9)
}

/// The mc table of a lexicon (the research's `floor_mc` over `mc_logp`), for the uncounted single-character floor pairs (`is_floor_pair`), plus
/// the lexicon's `no_count` mode score: M(r, w) = 10^s(r, w) + the mass 10^s of every multi-character word of `base` (the text of
/// `mcbpmf-data.txt` alone, the same rows `Lexicon::parse_with` reads), once per position whose character is w and whose syllable is r;
/// the value is `log10 M(r, w)` minus the largest over w's readings in `lex` (not capped). A (reading, word) that repeats in `base`
/// counts once, at its largest score; the masses add up in the order the pairs first occur in the file, which is the order the research sums in.
/// Keyed by (syllable id, character).
fn build_floor_mc(lex: &Lexicon, base: impl BufRead) -> std::io::Result<(HashMap<(u32, char), f64>, Option<f64>)> {
    // The single-character rows of one-syllable readings, per character (largest score over duplicate rows).
    let lv = lex.startup_view();
    let mut by_char: HashMap<char, Vec<(u32, f64)>> = HashMap::new();
    for (syl, range) in lv.single_readings() {
        for p in range {
            let (w, score) = lv.entry(p);
            let mut cs = w.chars();
            if let (Some(c), None) = (cs.next(), cs.next()) {
                let v = by_char.entry(c).or_default();
                match v.iter_mut().find(|(s, _)| *s == syl) {
                    Some(e) => e.1 = e.1.max(score),
                    None => v.push((syl, score)),
                }
            }
        }
    }
    drop(lv);
    let no_count = no_count_score(&by_char);
    by_char.retain(|_, v| {
        let best = v.iter().map(|&(_, s)| s).fold(f64::NEG_INFINITY, f64::max);
        v.iter().any(|&(_, s)| is_floor_pair(s, best, no_count))
    });
    if by_char.is_empty() {
        // Nothing to count, but the whole file is still read: text that is not UTF-8 is an error here as it is anywhere else.
        for_each_line(base, |_| {})?;
        return Ok((HashMap::new(), no_count));
    }
    let rows = multi_rows_reader(base, |c| by_char.contains_key(&c))?;
    // Per (syllable, character): the plain sum of 10^score in file order, and the same sum kept shifted by its largest score (largest, shifted).
    let none = (0.0, f64::NEG_INFINITY, 0.0);
    let mut extra: HashMap<(u32, char), (f64, f64, f64)> = HashMap::new();
    for (reading, word, score) in rows {
        for (c, syl) in word.chars().zip(reading.split('-')) {
            if let (true, Some(id)) = (by_char.contains_key(&c), lex.syl_id(syl)) {
                let (plain, top, shifted) = extra.entry((id, c)).or_insert(none);
                *plain += 10f64.powf(score);
                if score > *top {
                    *shifted = *shifted * 10f64.powf(*top - score) + 1.0;
                    *top = score;
                } else {
                    *shifted += 10f64.powf(score - *top);
                }
            }
        }
    }
    // log10 M(r, w): the plain sum; only when every 10^s underflows (scores below about -308) the shifted one, so the value stays finite and the
    // table `dump_table` writes still loads.
    let log_mass = |s: f64, (plain, top, shifted): (f64, f64, f64)| {
        let m = (10f64.powf(s) + plain).log10();
        if m.is_finite() {
            return m;
        }
        let t = top.max(s);
        t + (shifted * 10f64.powf(top - t) + 10f64.powf(s - t)).log10()
    };
    let mut out = HashMap::new();
    for (c, readings) in &by_char {
        let best_lex = readings.iter().map(|&(_, s)| s).fold(f64::NEG_INFINITY, f64::max);
        let m: Vec<f64> =
            readings.iter().map(|&(syl, s)| log_mass(s, extra.get(&(syl, *c)).copied().unwrap_or(none))).collect();
        let best = m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (&(syl, s), m) in readings.iter().zip(&m) {
            if is_floor_pair(s, best_lex, no_count) {
                // Saturates only where two finite extremes (about ±1e308) overflow to -inf; every finite difference is kept as is.
                out.insert((syl, *c), (m - best).max(f64::MIN));
            }
        }
    }
    Ok((out, no_count))
}

/// The lines of `r` (line ends `\n` or `\r\n` removed, like `str::lines`), one line buffer reused; a read error, text that is not UTF-8 included, ends it.
pub(crate) fn for_each_line(mut r: impl BufRead, mut on_line: impl FnMut(&str)) -> std::io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            return Ok(());
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        on_line(&line);
    }
}

/// The multi-character rows of `base` (the text of `mcbpmf-data.txt`, read line by line) with at least one character `keep` accepts, one per
/// (reading, word) at its largest score, in first-occurrence order (the rows `Lexicon::parse_with` reads). The callers sum only over the
/// characters they keep, so a row without one adds nothing; leaving it out keeps the load's transient memory to the few rows that count.
/// Sharding the lookup map (16 shards) and chunking the output rows (2048/chunk) keeps every transient allocation well below macOS's 2 MiB
/// `Malloc Large` threshold while preserving exact first-occurrence order and `f64::max` semantics.
pub(super) fn multi_rows_reader(
    base: impl BufRead,
    keep: impl Fn(char) -> bool,
) -> std::io::Result<impl Iterator<Item = (Box<str>, Box<str>, f64)>> {
    const SHARDS: usize = 16;
    const CHUNK: usize = 2048;
    let mut at: [HashMap<Box<str>, usize>; SHARDS] = std::array::from_fn(|_| HashMap::new());
    let mut chunks: Vec<Vec<(Box<str>, Box<str>, f64)>> = Vec::new();
    let mut count = 0usize;
    let mut key_buf = String::new();
    for_each_line(base, |l| {
        if l.starts_with(['#', '_']) {
            return;
        }
        let mut it = l.split_whitespace();
        let (Some(reading), Some(word), Some(score), None) = (it.next(), it.next(), it.next(), it.next()) else {
            return;
        };
        let n = word.chars().count();
        if n < 2 || n != reading.split('-').count() || !word.chars().any(&keep) {
            return;
        }
        let Ok(score) = score.parse::<f64>() else { return };
        // `reading` and `word` come from `split_whitespace`, so neither can contain `'\t'`.
        key_buf.clear();
        key_buf.push_str(reading);
        key_buf.push('\t');
        key_buf.push_str(word);
        let h = key_buf.bytes().fold(0x811c_9dc5u32, |a, b| (a ^ b as u32).wrapping_mul(0x0100_0193));
        let shard = &mut at[(h as usize) & (SHARDS - 1)];
        match shard.get(key_buf.as_str()) {
            Some(&idx) => {
                let row = &mut chunks[idx / CHUNK][idx % CHUNK];
                row.2 = row.2.max(score);
            }
            None => {
                if chunks.last().is_none_or(|c| c.len() == CHUNK) {
                    chunks.push(Vec::with_capacity(CHUNK));
                }
                chunks.last_mut().unwrap().push((Box::from(reading), Box::from(word), score));
                shard.insert(Box::from(key_buf.as_str()), count);
                count += 1;
            }
        }
    })?;
    Ok(chunks.into_iter().flatten())
}

/// The pairs of an exemption list (`ReadingDecode::with_exempt`); `Err` names the first bad line. `Engine::new_shared` calls it alone when it
/// reuses a built table, so a list that went bad since the table was built still fails the load.
pub(crate) fn parse_exempt(text: &str) -> Result<HashSet<(String, char)>, String> {
    let mut exempt = HashSet::new();
    for (i, l) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty() && !l.starts_with('#')) {
        let mut f = l.split('\t');
        let (Some(syl), Some(w), None) = (f.next(), f.next(), f.next()) else {
            return Err(format!("line {}: expected syllable<TAB>character", i + 1));
        };
        let mut cs = w.chars();
        match (cs.next(), cs.next()) {
            (Some(c), None) if !syl.is_empty() => exempt.insert((syl.to_string(), c)),
            _ => return Err(format!("line {}: expected syllable<TAB>character", i + 1)),
        };
    }
    Ok(exempt)
}

/// What the decoder needs for the reading term besides the lexicon: the mc values of the floor pairs. Built once from the lexicon and the text of
/// `mcbpmf-data.txt`, read-only afterwards.
pub struct ReadingDecode {
    floor_mc: HashMap<(u32, char), f64>,
    /// The lexicon's no-count mode score (computed once in `build_floor_mc` and reused by `logp_with` and `with_syllable_norm`).
    no_count: Option<f64>,
    /// (syllable, character) pairs whose term is 0 like a `SANDHI` reading (R1g, `std-exempt.tsv`); empty until `with_exempt`.
    exempt: HashSet<(String, char)>,
    /// First 8 hex of the SHA-256 of the exempt list's text (`with_exempt`), for the summary tag; empty until then.
    exempt_sha8: String,
    /// The mass-estimated t of the pairs `with_mass` adopted (each <= `-MASS_MIN_DEDUCTION`); empty until then. Keyed by (syllable id, character).
    mass: HashMap<(u32, char), f64>,
    /// Whether `with_mass` ran, for the summary tag.
    mass_built: bool,
    /// The syllable normalisation (`with_syllable_norm`): per syllable id, k = the largest t among the syllable's counted single characters, for the
    /// syllables where that k is below 0; `logp` then answers `min(0, t - k)` for every single character of the syllable. Empty until then.
    norm: HashMap<u32, f64>,
    /// Whether `with_syllable_norm` ran, for the summary tag.
    norm_built: bool,
    /// Evaluation only (`with_table`, the CLI's `--reading-table`): replaces the whole of `logp` for the pairs of the lexicon; a pair the table lacks
    /// is 0. Keyed by (syllable id, character). `None` in the engine and in every shipping path.
    table: Option<HashMap<(u32, char), f64>>,
}

impl ReadingDecode {
    pub fn new(lex: &Lexicon, base_text: &str) -> ReadingDecode {
        Self::new_from_reader(lex, base_text.as_bytes()).expect("a byte slice is valid UTF-8 and reads without error")
    }

    /// `new` with the text of `mcbpmf-data.txt` read line by line (`engine::load_reading_decode`), so the 7.5 MB file is never held whole. The
    /// same table, bit for bit; an error of the reader (the file is not UTF-8, an I/O error) is returned, also when no character needs the rows.
    pub fn new_from_reader(lex: &Lexicon, base: impl BufRead) -> std::io::Result<ReadingDecode> {
        let (floor_mc, no_count) = build_floor_mc(lex, base)?;
        Ok(ReadingDecode {
            floor_mc,
            no_count,
            exempt: HashSet::new(),
            exempt_sha8: String::new(),
            mass: HashMap::new(),
            mass_built: false,
            norm: HashMap::new(),
            norm_built: false,
            table: None,
        })
    }

    /// Evaluation only: replaces the built-in t by `text`, one `character TAB reading TAB t` row per line (the format of `dump_table`), t being the value
    /// before the `LAMBDA * max(t, -CAP)` step. A pair of the lexicon the text lacks reads t = 0. A malformed row, a character or reading the lexicon has
    /// no single-character pair for, or a pair twice is an error naming the line.
    pub fn with_table(mut self, lex: &Lexicon, text: &str) -> Result<ReadingDecode, String> {
        let mut table = HashMap::new();
        for (i, l) in text.lines().enumerate() {
            let n = i + 1;
            let bad = || format!("line {n}: not `character TAB reading TAB value`");
            let mut f = l.split('\t');
            let (Some(w), Some(syl), Some(t), None) = (f.next(), f.next(), f.next(), f.next()) else {
                return Err(bad());
            };
            let (mut cs, t) = (w.chars(), t.parse::<f64>().ok().filter(|t| t.is_finite()));
            let (Some(c), None, Some(t)) = (cs.next(), cs.next(), t) else { return Err(bad()) };
            let Some(id) = lex.syl_id(syl).filter(|_| lex.syllable_score(syl, w).is_some()) else {
                return Err(format!("line {n}: the lexicon has no single-character pair {w} {syl}"));
            };
            if table.insert((id, c), t).is_some() {
                return Err(format!("line {n}: the pair is twice in the table"));
            }
        }
        self.table = Some(table);
        Ok(self)
    }

    /// Evaluation only: the table `logp` uses now in the format `with_table` reads: one row per (single character, reading) pair of every character with at
    /// least two single-character readings (the others read t = 0), sorted by character then reading, t in Rust's shortest round-trip float text so
    /// reading it back changes nothing.
    pub fn dump_table(&self, lex: &Lexicon) -> String {
        let mut pairs: Vec<(char, String)> = Vec::new();
        for (syl, range) in lex.single_readings() {
            let syl = &lex.syl_names()[syl as usize];
            for p in range {
                let w = lex.entry(p).0;
                let mut cs = w.chars();
                if let (Some(c), None) = (cs.next(), cs.next()) {
                    pairs.push((c, syl.clone()));
                }
            }
        }
        pairs.sort();
        pairs.dedup();
        let mut readings: HashMap<char, usize> = HashMap::new();
        for (c, _) in &pairs {
            *readings.entry(*c).or_default() += 1;
        }
        pairs
            .iter()
            .filter(|(c, _)| readings[c] >= 2)
            .map(|(c, syl)| format!("{c}\t{syl}\t{:?}\n", self.logp(lex, syl, &c.to_string()).unwrap_or(0.0)))
            .collect()
    }

    /// R1g: the pairs in `text` (`syllable<TAB>character` rows; blank lines and `#` lines skipped) cost 0, whatever the lexicon scores them.
    /// A row that is not a syllable and one character stops the run (`Err`); a pair the lexicon lacks stays harmless (`logp` is `None` for it).
    pub fn with_exempt(mut self, text: &str) -> Result<ReadingDecode, String> {
        self.exempt = parse_exempt(text)?;
        self.exempt_sha8 = sha256_hex(text.as_bytes())[..8].to_string();
        Ok(self)
    }

    /// Reading counts B, variant T3b. A character with at least two single-character readings whose t are all 0 now (so after the exemptions, which is why
    /// this runs after `with_exempt`) and that is a 聲韻字 (at least two of those readings differ once the tone marks are taken away, not only in tone)
    /// gets, for each reading r, t(r) = log10((m(r) + EPS) / (max m + EPS)) where m(r) is the sum of 10^score over the rows of `base_text` (the text
    /// of `mcbpmf-data.txt`) of at least two characters that read the character r at some position, once per (reading, word) at its largest score, summed
    /// in the order the pairs first occur. Only a t <= `-MASS_MIN_DEDUCTION` is adopted; the other readings, a character no such row reads (all m 0),
    /// the exempt pairs and the `SANDHI` readings stay at 0. `logp` then answers the adopted t.
    pub fn with_mass(self, lex: &Lexicon, base_text: &str) -> ReadingDecode {
        self.with_mass_from_reader(lex, base_text.as_bytes())
            .expect("a byte slice is valid UTF-8 and reads without error")
    }

    /// `with_mass` with the text read line by line, as `new_from_reader`; the same masses added in the same order, so the same table bit for bit.
    pub fn with_mass_from_reader(mut self, lex: &Lexicon, base: impl BufRead) -> std::io::Result<ReadingDecode> {
        // The single-character readings per character (syllable ids, first occurrence first).
        let lv = lex.startup_view();
        let mut by_char: HashMap<char, Vec<u32>> = HashMap::new();
        for (syl, range) in lv.single_readings() {
            for p in range {
                let w = lv.entry(p).0;
                let mut cs = w.chars();
                if let (Some(c), None) = (cs.next(), cs.next()) {
                    let v = by_char.entry(c).or_default();
                    if !v.contains(&syl) {
                        v.push(syl);
                    }
                }
            }
        }
        let body =
            |syl: u32| lex.syl_names()[syl as usize].chars().filter(|c| !TONE_MARKS.contains(c)).collect::<String>();
        by_char.retain(|c, v| {
            let c = c.to_string();
            v.len() >= 2
                && v.iter().all(|&s| self.logp_view(&lv, &lex.syl_names()[s as usize], &c) == Some(0.0))
                && v.iter().map(|&s| body(s)).collect::<HashSet<_>>().len() >= 2
        });
        drop(lv);
        let mut m: HashMap<(u32, char), f64> = HashMap::new();
        for (reading, word, score) in multi_rows_reader(base, |c| by_char.contains_key(&c))? {
            for (c, syl) in word.chars().zip(reading.split('-')) {
                if let (true, Some(id)) = (by_char.contains_key(&c), lex.syl_id(syl)) {
                    if by_char[&c].contains(&id) {
                        *m.entry((id, c)).or_insert(0.0) += 10f64.powf(score);
                    }
                }
            }
        }
        for (c, readings) in &by_char {
            let mx = readings.iter().map(|&s| m.get(&(s, *c)).copied().unwrap_or(0.0)).fold(0.0, f64::max);
            if mx == 0.0 {
                continue;
            }
            for &s in readings {
                // A mass that overflows to inf (a score above about 308): inf/inf is the largest mass itself, so t = 0 (not NaN); x/inf saturates
                // like the other t sources instead of giving -inf.
                let ratio = (m.get(&(s, *c)).copied().unwrap_or(0.0) + MASS_EPS) / (mx + MASS_EPS);
                let t = if ratio.is_nan() { 0.0 } else { ratio.log10().max(f64::MIN) };
                let syl = lex.syl_names()[s as usize].as_str();
                let exempt =
                    SANDHI.contains(&(syl, c.to_string().as_str())) || self.exempt.contains(&(syl.to_string(), *c));
                if mass_adopts(t) && !exempt {
                    self.mass.insert((s, *c), t);
                }
            }
        }
        self.mass_built = true;
        Ok(self)
    }

    /// The syllable normalisation (docs/spec/decoder.md §5); runs last, after `with_exempt` and `with_mass`, whose t it reads. The term ranks the single
    /// characters of one typed syllable; a deduction every counted character of the syllable shares tells none of them apart and only makes the
    /// syllable's single characters lose to multi-character words (which pay no term) and to characters without a count. So, per one-syllable reading r:
    /// among the single characters under r whose lexicon score (largest over duplicate rows) is above the lexicon's no-count score (the score most
    /// single-character pairs share), k(r) = the largest t; when k(r) < 0 every single character under r answers `min(0, t - k(r))` from `logp`.
    /// A syllable with an uncharged counted character, or with no counted character, is unchanged.
    pub fn with_syllable_norm(mut self, lex: &Lexicon) -> ReadingDecode {
        self.norm.clear();
        let lv = lex.startup_view();
        let mut by_syl: HashMap<u32, Vec<(char, f64)>> = HashMap::new();
        for (syl, range) in lv.single_readings() {
            let v = by_syl.entry(syl).or_default();
            for p in range {
                let (w, s) = lv.entry(p);
                let mut cs = w.chars();
                if let (Some(c), None) = (cs.next(), cs.next()) {
                    match v.iter_mut().find(|(x, _)| *x == c) {
                        Some(e) => e.1 = e.1.max(s),
                        None => v.push((c, s)),
                    }
                }
            }
        }
        self.norm_built = true;
        let Some(no_count) = self.no_count else { return self };
        for (syl, cs) in &by_syl {
            let name = &lex.syl_names()[*syl as usize];
            let k = cs
                .iter()
                .filter(|&&(_, s)| s > no_count)
                .filter_map(|&(c, _)| self.logp_view(&lv, name, &c.to_string()))
                .fold(f64::NEG_INFINITY, f64::max);
            if k.is_finite() && k < 0.0 {
                self.norm.insert(*syl, k);
            }
        }
        self
    }

    /// The summary-line tag of a run that decodes with this table: `+rd`, then `+rx:<sha8 of the exempt list>` once `with_exempt` gave one, then `+rm`
    /// once `with_mass` ran, then `+rn` once `with_syllable_norm` ran (the CLI and the replay print it at the end of every setting's tag).
    pub fn tag(&self) -> String {
        let rx = if self.exempt_sha8.is_empty() { String::new() } else { format!("+rx:{}", self.exempt_sha8) };
        format!("+rd{rx}{}{}", if self.mass_built { "+rm" } else { "" }, if self.norm_built { "+rn" } else { "" })
    }

    /// log10 P(reading | word) of the single-character word `word` read `syl`, relative to the word's best reading (<= 0): the lexicon's score
    /// minus the word's best score (the research's `lex_logp`), the mc value for an uncounted floor pair (`LEX_FLOOR` or secondary `no_count`),
    /// the mass value for a pair `with_mass` adopted (never an exempt or `SANDHI` pair, which stay 0), and 0 for a `SANDHI` or exempt pair; last, on a
    /// syllable `with_syllable_norm` recorded a k for, `min(0, t - k)`. `floor_cap` clips the mc value of a floor pair where it is read
    /// (`f64::INFINITY`: not clipped; `term_for_auto` passes `AUTO_FLOOR_CAP`). `None` when the
    /// lexicon has no such pair. The scores are the raw lexicon's (largest over duplicate rows), before capping, demotion and learning.
    fn logp_with(
        &self,
        lex: &Lexicon,
        syl: &str,
        word: &str,
        syl_score: impl FnOnce(&str, &str) -> Option<f64>,
        best_score: impl FnOnce(&str) -> Option<f64>,
        floor_cap: f64,
    ) -> Option<f64> {
        if let Some(tb) = &self.table {
            syl_score(syl, word)?;
            let mut cs = word.chars();
            return Some(match (cs.next(), cs.next(), lex.syl_id(syl)) {
                (Some(c), None, Some(id)) => tb.get(&(id, c)).copied().unwrap_or(0.0),
                _ => 0.0,
            });
        }
        let (s, best) = (syl_score(syl, word)?, best_score(word)?);
        // Same saturation as `build_floor_mc`: only an overflow to -inf changes.
        let mut t = (s - best).max(f64::MIN);
        let single = {
            let mut cs = word.chars();
            match (cs.next(), cs.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            }
        };
        if let Some(c) = single {
            if is_floor_pair(s, best, self.no_count) {
                t = lex.syl_id(syl).and_then(|id| self.floor_mc.get(&(id, c))).map(|v| v.max(-floor_cap)).unwrap_or(t);
            }
            if !self.mass.is_empty() {
                t = lex.syl_id(syl).and_then(|id| self.mass.get(&(id, c))).copied().unwrap_or(t);
            }
        }
        if SANDHI.contains(&(syl, word)) || single.is_some_and(|c| self.exempt.contains(&(syl.to_string(), c))) {
            t = 0.0;
        }
        if let Some(k) = single.and_then(|_| lex.syl_id(syl)).and_then(|id| self.norm.get(&id)) {
            t = (t - k).min(0.0);
        }
        Some(t)
    }

    fn logp_view(&self, lv: &crate::LexStartupView<'_>, syl: &str, word: &str) -> Option<f64> {
        self.logp_with(lv.lex(), syl, word, |s, w| lv.syllable_score(s, w), |w| lv.best_word_score(w), f64::INFINITY)
    }

    pub fn logp(&self, lex: &Lexicon, syl: &str, word: &str) -> Option<f64> {
        self.logp_with(lex, syl, word, |s, w| lex.syllable_score(s, w), |w| lex.best_word_score(w), f64::INFINITY)
    }

    /// The term the English-or-Zhuyin comparison reads (docs/spec/english-mixed.md §16.3): `term`, except that a floor pair's `floor_mc` value is
    /// clipped at `-AUTO_FLOOR_CAP` at the step `logp_with` reads it, before the mass rule, the exemptions and the syllable normalisation (whose k
    /// stays as built). With a table read from a file (`with_table`, research only) there is no floor information and it equals `term`.
    pub fn term_for_auto(&self, lex: &Lexicon, syl: &str, word: &str) -> f64 {
        if word.chars().count() != 1 {
            return 0.0;
        }
        self.logp_with(lex, syl, word, |s, w| lex.syllable_score(s, w), |w| lex.best_word_score(w), AUTO_FLOOR_CAP)
            .map_or(0.0, |t| LAMBDA * t.max(-CAP))
    }

    /// The term one single-character word adds to a path: `LAMBDA * max(logp, -CAP)`; 0 for a pair the lexicon lacks and for any word of
    /// more than one character (a one-syllable multi-character entry is not a reading of a character).
    pub fn term(&self, lex: &Lexicon, syl: &str, word: &str) -> f64 {
        if word.chars().count() != 1 {
            return 0.0;
        }
        self.logp(lex, syl, word).map_or(0.0, |t| LAMBDA * t.max(-CAP))
    }
}

/// Tests build the table through `engine::load_reading_decode`, the one function the engine and the CLIs call: a data directory of two files.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// `base` is the text of `mcbpmf-data.txt` (the lexicon is parsed from it, plus `overlay` when given), `exempt` that of `std-exempt.tsv`.
    /// `Err` is the loader's error as a string.
    pub fn try_built(base: &str, overlay: Option<&str>, exempt: &str) -> Result<(Lexicon, ReadingDecode), String> {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "shanjie-reading-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("mcbpmf-data.txt"), base).unwrap();
        std::fs::write(dir.join(crate::engine::READING_EXEMPT_FILE), exempt).unwrap();
        let lex = Lexicon::parse_with(base, overlay).unwrap();
        let rd = crate::engine::load_reading_decode(&lex, &dir).map_err(|e| e.to_string());
        let _ = std::fs::remove_dir_all(&dir);
        rd.map(|rd| (lex, rd))
    }

    pub fn built(base: &str, overlay: Option<&str>, exempt: &str) -> (Lexicon, ReadingDecode) {
        try_built(base, overlay, exempt).unwrap()
    }
}
