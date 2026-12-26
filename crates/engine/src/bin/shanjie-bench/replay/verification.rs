use crate::{json::JsonObj, percentile_f64};
use bopomola_engine::api::RerankTrace;
use bopomola_engine::engine::RerankJob;
use bopomola_engine::eval::{sha256, sha256_hex};
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;

type Digest = [u8; 32];
const REF_MAGIC: &[u8; 8] = b"SJBR0002";

#[derive(Default)]
pub(super) struct Accuracy {
    rows: usize,
    exact_matches: usize,
    char_errors: usize,
    gold_chars: usize,
}

impl Accuracy {
    pub(super) fn observe(&mut self, actual: &str, expected: &str) {
        self.rows += 1;
        self.gold_chars += expected.chars().count();
        if actual == expected {
            self.exact_matches += 1;
        } else {
            self.char_errors += edit_distance(actual, expected);
        }
    }

    pub(super) fn to_json(&self) -> JsonObj {
        JsonObj::new()
            .usize("rows", self.rows)
            .usize("exact_matches", self.exact_matches)
            .f64("exact_rate", self.exact_matches as f64 / self.rows as f64)
            .usize("char_errors", self.char_errors)
            .usize("gold_chars", self.gold_chars)
            .f64("cer", self.char_errors as f64 / self.gold_chars as f64)
    }
}

fn edit_distance(actual: &str, expected: &str) -> usize {
    let expected: Vec<_> = expected.chars().collect();
    let mut row: Vec<_> = (0..=expected.len()).collect();
    for (i, actual) in actual.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &expected) in expected.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (above + 1).min(row[j] + 1).min(diagonal + usize::from(actual != expected));
            diagonal = above;
        }
    }
    row[expected.len()]
}

struct RefStretch {
    span: u32,
    chosen: Digest,
    pool: Digest,
    scores: Vec<(Digest, f64)>,
}

pub(super) struct RefJob {
    event: u32,
    stretches: Vec<RefStretch>,
}

impl RefJob {
    pub(super) fn capture(event: usize, job: &RerankJob, trace: &RerankTrace) -> Result<Self, String> {
        let candidates = job.candidates();
        let order = job.pool_order();
        if candidates.len() != trace.stretches.len() {
            return Err("rerank trace stretch count differs from the job".into());
        }
        let mut stretches = Vec::with_capacity(candidates.len());
        for (span, ((candidates, order), trace)) in candidates.iter().zip(order).zip(&trace.stretches).enumerate() {
            let ids: Vec<_> = candidates.iter().map(|candidate| sha256(candidate.as_bytes())).collect();
            let chosen = *ids.get(trace.pick).ok_or("rerank trace pick is not in the candidate pool")?;
            let mut pool = ids.clone();
            pool.sort_unstable();
            if pool.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err("duplicate candidate in rerank verification pool".into());
            }
            let scores = align_scores(&ids, &order, trace.ll.as_deref().unwrap_or_default())?;
            stretches.push(RefStretch {
                span: u32::try_from(span).map_err(|_| "too many rerank stretches")?,
                chosen,
                pool: sha256(pool.as_flattened()),
                scores,
            });
        }
        Ok(Self { event: u32::try_from(event).map_err(|_| "too many replay events in one row")?, stretches })
    }
}

fn align_scores(ids: &[Digest], order: &[usize], scores: &[f64]) -> Result<Vec<(Digest, f64)>, String> {
    let mut aligned = Vec::with_capacity(scores.len());
    for (index, &score) in scores.iter().enumerate() {
        let path = if order.is_empty() { index } else { *order.get(index).ok_or("missing rerank pool index")? };
        let candidate = *ids.get(path).ok_or("rerank score has no matching candidate")?;
        aligned.push((candidate, score));
    }
    aligned.sort_unstable_by_key(|(candidate, _)| *candidate);
    if aligned.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err("duplicate scored candidate in rerank verification pool".into());
    }
    Ok(aligned)
}

pub(super) struct RefRow {
    pub(super) output: Digest,
    pub(super) commit: Digest,
    pub(super) jobs: Vec<RefJob>,
}

pub(super) struct CandidateCase {
    order: Digest,
    commit: Digest,
}

impl CandidateCase {
    pub(super) fn capture(candidates: &[String], commit: &str) -> Self {
        let mut sequence = Vec::new();
        for candidate in candidates {
            sequence.extend_from_slice(&sha256(candidate.as_bytes()));
        }
        Self { order: sha256(&sequence), commit: sha256(commit.as_bytes()) }
    }
}

pub(super) struct RefSnapshot {
    pub(super) workload: Digest,
    pub(super) rows: Vec<RefRow>,
    pub(super) cases: Vec<CandidateCase>,
}

impl RefSnapshot {
    pub(super) fn write(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        fs::write(path, self.encode()).map_err(|e| format!("write ref-ll {}: {e}", path.display()))
    }

    pub(super) fn read(path: &Path, workload: Digest) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read ref-ll {}: {e}", path.display()))?;
        let snapshot = Self::decode(&bytes).map_err(|e| format!("ref-ll {}: {e}", path.display()))?;
        if snapshot.workload != workload {
            return Err(format!("ref-ll {} uses a different dataset or replay configuration", path.display()));
        }
        Ok(snapshot)
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = REF_MAGIC.to_vec();
        bytes.extend_from_slice(&self.workload);
        put_count(&mut bytes, self.rows.len());
        for row in &self.rows {
            bytes.extend_from_slice(&row.output);
            bytes.extend_from_slice(&row.commit);
            put_count(&mut bytes, row.jobs.len());
            for job in &row.jobs {
                bytes.extend_from_slice(&job.event.to_le_bytes());
                put_count(&mut bytes, job.stretches.len());
                for stretch in &job.stretches {
                    bytes.extend_from_slice(&stretch.span.to_le_bytes());
                    bytes.extend_from_slice(&stretch.chosen);
                    bytes.extend_from_slice(&stretch.pool);
                    put_count(&mut bytes, stretch.scores.len());
                    for (candidate, score) in &stretch.scores {
                        bytes.extend_from_slice(candidate);
                        bytes.extend_from_slice(&score.to_le_bytes());
                    }
                }
            }
        }
        put_count(&mut bytes, self.cases.len());
        for case in &self.cases {
            bytes.extend_from_slice(&case.order);
            bytes.extend_from_slice(&case.commit);
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        if !bytes.starts_with(REF_MAGIC) {
            return Err("unsupported reference format; regenerate with --dump-ll");
        }
        let mut input = Cursor::new(&bytes[REF_MAGIC.len()..]);
        let workload = take(&mut input)?;
        let rows = read_items(&mut input, |input| {
            let output = take(input)?;
            let commit = take(input)?;
            let jobs = read_items(input, |input| {
                let event = read_u32(input)?;
                let stretches = read_items(input, |input| {
                    let span = read_u32(input)?;
                    let chosen = take(input)?;
                    let pool = take(input)?;
                    let scores = read_items(input, |input| Ok((take(input)?, f64::from_le_bytes(take(input)?))))?;
                    if !scores.windows(2).all(|pair| pair[0].0 < pair[1].0) {
                        return Err("unordered or duplicate model candidates");
                    }
                    Ok(RefStretch { span, chosen, pool, scores })
                })?;
                if !stretches.windows(2).all(|pair| pair[0].span < pair[1].span) {
                    return Err("unordered or duplicate rerank spans");
                }
                Ok(RefJob { event, stretches })
            })?;
            if !jobs.windows(2).all(|pair| pair[0].event < pair[1].event) {
                return Err("unordered or duplicate rerank events");
            }
            Ok(RefRow { output, commit, jobs })
        })?;
        let cases = read_items(&mut input, |input| Ok(CandidateCase { order: take(input)?, commit: take(input)? }))?;
        if input.position() != input.get_ref().len() as u64 {
            return Err("trailing bytes in reference");
        }
        Ok(Self { workload, rows, cases })
    }
}

fn put_count(bytes: &mut Vec<u8>, count: usize) {
    bytes.extend_from_slice(&u32::try_from(count).expect("reference count fits in u32").to_le_bytes());
}

fn take<const N: usize>(input: &mut Cursor<&[u8]>) -> Result<[u8; N], &'static str> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes).map_err(|_| "truncated reference")?;
    Ok(bytes)
}

fn read_u32(input: &mut Cursor<&[u8]>) -> Result<u32, &'static str> {
    Ok(u32::from_le_bytes(take(input)?))
}

fn read_items<T>(
    input: &mut Cursor<&[u8]>,
    mut read: impl FnMut(&mut Cursor<&[u8]>) -> Result<T, &'static str>,
) -> Result<Vec<T>, &'static str> {
    let count = read_u32(input)?;
    let mut items = Vec::new();
    for _ in 0..count {
        items.push(read(input)?);
    }
    Ok(items)
}

fn nonfinite(snapshot: &RefSnapshot) -> usize {
    snapshot
        .rows
        .iter()
        .flat_map(|row| &row.jobs)
        .flat_map(|job| &job.stretches)
        .flat_map(|stretch| &stretch.scores)
        .filter(|(_, score)| !score.is_finite())
        .count()
}

#[derive(Default)]
struct Comparison {
    job_mismatches: usize,
    shape_mismatches: usize,
    candidate_set_mismatches: usize,
    pick_diffs: usize,
    commit_diffs: usize,
    candidate_order_diffs: usize,
    candidate_commit_diffs: usize,
    ll_diffs: Vec<f64>,
}

impl Comparison {
    fn compare(cur: &RefSnapshot, base: &RefSnapshot) -> Self {
        let mut comparison = Self::default();
        comparison.shape_mismatches += cur.rows.len().abs_diff(base.rows.len());
        comparison.shape_mismatches += cur.cases.len().abs_diff(base.cases.len());
        for (cur, base) in cur.rows.iter().zip(&base.rows) {
            comparison.commit_diffs += usize::from(cur.commit != base.commit);
            comparison.job_mismatches +=
                compare_by_key(&cur.jobs, &base.jobs, |job| job.event, |cur, base| comparison.job(cur, base));
        }
        for (cur, base) in cur.cases.iter().zip(&base.cases) {
            comparison.candidate_order_diffs += usize::from(cur.order != base.order);
            comparison.candidate_commit_diffs += usize::from(cur.commit != base.commit);
        }
        comparison
    }

    fn job(&mut self, cur: &RefJob, base: &RefJob) {
        self.shape_mismatches += compare_by_key(
            &cur.stretches,
            &base.stretches,
            |stretch| stretch.span,
            |cur, base| self.stretch(cur, base),
        );
    }

    fn stretch(&mut self, cur: &RefStretch, base: &RefStretch) {
        self.pick_diffs += usize::from(cur.chosen != base.chosen);
        let missing = compare_by_key(
            &cur.scores,
            &base.scores,
            |score| score.0,
            |cur, base| {
                if cur.1.is_finite() && base.1.is_finite() {
                    self.ll_diffs.push((cur.1 - base.1).abs());
                }
            },
        );
        self.candidate_set_mismatches += usize::from(cur.pool != base.pool || missing != 0);
    }
}

fn compare_by_key<T, K: Ord>(cur: &[T], base: &[T], key: impl Fn(&T) -> K, mut compare: impl FnMut(&T, &T)) -> usize {
    let mut matches = 0;
    for item in cur {
        if let Ok(i) = base.binary_search_by_key(&key(item), &key) {
            matches += 1;
            compare(item, &base[i]);
        }
    }
    cur.len() + base.len() - 2 * matches
}

pub(super) fn compare_correctness(cur: &RefSnapshot, base: Option<&RefSnapshot>) -> JsonObj {
    let nan_count = nonfinite(cur) + base.map_or(0, nonfinite);
    let output: Vec<_> = cur.rows.iter().flat_map(|row| row.output).collect();
    let commits: Vec<_> = cur.rows.iter().flat_map(|row| row.commit).collect();
    let result = JsonObj::new()
        .usize("nan_count", nan_count)
        .usize("candidate_cases", cur.cases.len())
        .str("output_sha256", &sha256_hex(&output))
        .str("commits_sha256", &sha256_hex(&commits));
    let Some(base) = base else {
        return result.str("status", if nan_count == 0 { "reference" } else { "fail" });
    };

    let mut comparison = Comparison::compare(cur, base);
    comparison.ll_diffs.sort_by(|a, b| a.total_cmp(b));
    let p99 = percentile_f64(&comparison.ll_diffs, 0.99);
    let max = comparison.ll_diffs.last().copied().unwrap_or(0.0);
    let output_exact = cur.rows.iter().map(|row| row.output).eq(base.rows.iter().map(|row| row.output));
    let fail = nan_count != 0
        || !output_exact
        || comparison.shape_mismatches != 0
        || comparison.job_mismatches != 0
        || comparison.candidate_set_mismatches != 0
        || comparison.pick_diffs != 0
        || comparison.commit_diffs != 0
        || comparison.candidate_order_diffs != 0
        || comparison.candidate_commit_diffs != 0;
    let status = if fail {
        "fail"
    } else if max > 1e-4 {
        "review"
    } else {
        "pass"
    };

    result
        .str("status", status)
        .bool("output_exact", output_exact)
        .usize("shape_mismatches", comparison.shape_mismatches)
        .usize("rerank_job_mismatches", comparison.job_mismatches)
        .usize("candidate_set_mismatches", comparison.candidate_set_mismatches)
        .usize("pick_diffs", comparison.pick_diffs)
        .usize("commit_diffs", comparison.commit_diffs)
        .usize("candidate_order_diffs", comparison.candidate_order_diffs)
        .usize("candidate_commit_diffs", comparison.candidate_commit_diffs)
        .usize("compared_lls", comparison.ll_diffs.len())
        .f64_sci("p99_abs_ll_diff", p99)
        .f64_sci("max_abs_ll_diff", max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gold_accuracy_counts_unicode_edits_across_rows() {
        let mut scores = Accuracy::default();
        scores.observe("你好", "你好");
        scores.observe("天氣", "今天天氣");
        scores.observe("上課了", "上班");
        assert_eq!((scores.rows, scores.exact_matches, scores.char_errors, scores.gold_chars), (3, 1, 4, 8));
    }

    #[test]
    fn verification_aligns_reranks_without_hiding_earlier_changes_or_candidate_reordering() {
        let a = [1; 32];
        let b = [2; 32];
        let c = [3; 32];
        let job = |event, ids: &[Digest], order: &[usize], scores: &[f64]| RefJob {
            event,
            stretches: vec![RefStretch {
                span: 0,
                chosen: a,
                pool: [0; 32],
                scores: align_scores(ids, order, scores).unwrap(),
            }],
        };
        let snapshot = |jobs, order| RefSnapshot {
            workload: [0; 32],
            rows: vec![RefRow { output: [0; 32], commit: a, jobs }],
            cases: vec![CandidateCase { order, commit: a }],
        };
        let base = snapshot(vec![job(1, &[a, b], &[1, 0], &[2.0, 1.0]), job(4, &[a], &[], &[1.0])], a);
        let cur =
            snapshot(vec![job(1, &[c, a], &[], &[9.0, 1.5]), job(2, &[a], &[], &[6.0]), job(4, &[a], &[], &[1.0])], b);

        let base = RefSnapshot::decode(&base.encode()).unwrap();
        let compared = Comparison::compare(&cur, &base);
        assert_eq!(compared.ll_diffs, [0.5, 0.0]);
        assert_eq!(compared.job_mismatches, 1);
        assert_eq!(compared.candidate_set_mismatches, 1);
        assert_eq!(compared.candidate_order_diffs, 1);
        assert_eq!((compared.pick_diffs, compared.commit_diffs, compared.candidate_commit_diffs), (0, 0, 0));
    }
}
