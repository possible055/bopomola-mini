use crate::cpu::{ProcMem, process_cpu_ms, sample_mem};
use crate::json::{JsonArr, JsonObj, pretty_json};
use bopomola_engine::eval::{Lenient, sha256};
use bopomola_engine::script::bench_file_sha256;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

pub(crate) fn file_sha256_opt(path: &Path) -> Option<String> {
    bench_file_sha256(path).ok()
}

/// Nearest rank, as in `scripts/analyze-trace.py`: the smallest sample with at least `p` of the samples at or below it.
pub(crate) fn percentile<T: Copy + Default>(sorted: &[T], p: f64) -> T {
    let rank = (sorted.len() as f64 * p).ceil() as usize;
    sorted.get(rank.saturating_sub(1)).copied().unwrap_or_default()
}

pub(crate) fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 { s[mid] } else { 0.5 * (s[mid - 1] + s[mid]) }
}

pub(crate) fn cv_pct(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    if mean <= 0.0 {
        return 0.0;
    }
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() - 1) as f64;
    (var.sqrt() / mean) * 100.0
}

pub(crate) fn write_json_output(out: Option<&Path>, compact_json: &str) -> Result<(), String> {
    let pretty = pretty_json(compact_json);
    if let Some(path) = out {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        fs::write(path, pretty).map_err(|e| format!("write {}: {e}", path.display()))
    } else {
        print!("{pretty}");
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Timings {
    pub(crate) key_us: Vec<u64>,
    pub(crate) rerank_us: Vec<u64>,
    pub(crate) pred_us: Vec<u64>,
    /// Row and key index of each rerank, so runs can be compared job by job.
    pub(crate) rerank_at: Vec<(usize, usize)>,
    pub(crate) pred_at: Vec<(usize, usize, bool)>,
    wall_ms: f64,
    cpu_ms: f64,
}

fn summarize_us(samples: &[u64]) -> JsonObj {
    let mut s = samples.to_vec();
    s.sort_unstable();
    JsonObj::new()
        .usize("count", s.len())
        .u64("p50_us", percentile(&s, 0.50))
        .u64("p90_us", percentile(&s, 0.90))
        .u64("p95_us", percentile(&s, 0.95))
        .u64("p99_us", percentile(&s, 0.99))
        .u64("max_us", s.last().copied().unwrap_or(0))
}

/// The median over the passes of each item. Every pass does the same work in the same order.
fn per_item_us(passes: &[Timings], samples: impl Fn(&Timings) -> &[u64]) -> Vec<u64> {
    let len = passes.first().map_or(0, |p| samples(p).len());
    (0..len)
        .map(|i| {
            let mut vals: Vec<u64> = passes.iter().map(|p| samples(p)[i]).collect();
            vals.sort_unstable();
            percentile(&vals, 0.50)
        })
        .collect()
}

fn same_work(a: &Timings, b: &Timings) -> bool {
    a.rerank_at == b.rerank_at && a.pred_at == b.pred_at && a.key_us.len() == b.key_us.len()
}

/// The total of each pass, with their median and spread under `name`.
fn put_passes(obj: JsonObj, name: &str, passes: &[Timings], value: impl Fn(&Timings) -> f64) -> JsonObj {
    let vals: Vec<f64> = passes.iter().map(value).collect();
    let mut arr = JsonArr::new();
    for &v in &vals {
        arr.push_f64(v);
    }
    obj.obj(name, JsonObj::new().f64("median", median_f64(&vals)).f64("cv_pct", cv_pct(&vals)).arr("passes", arr))
}

/// In a stepped run, each measured pass and the final check start on a line from `matrix`, which takes turns between cells.
pub(crate) fn wait_for_turn(stepped: bool) -> Result<(), String> {
    if !stepped {
        return Ok(());
    }
    println!("ready");
    std::io::stdout().flush().map_err(|e| format!("stdout: {e}"))?;
    match std::io::stdin().read_line(&mut String::new()) {
        Ok(n) if n > 0 => Ok(()),
        _ => Err("the matrix run ended early".into()),
    }
}

/// Runs `pass` `runs` times over the same work.
pub(crate) fn measure_passes(
    runs: usize,
    stepped: bool,
    mut pass: impl FnMut(&mut Timings) -> Result<(), String>,
) -> Result<Vec<Timings>, String> {
    let mut passes: Vec<Timings> = Vec::with_capacity(runs);
    for _ in 0..runs {
        wait_for_turn(stepped)?;
        let mut timings = Timings::default();
        let cpu = process_cpu_ms();
        let start = Instant::now();
        pass(&mut timings)?;
        timings.wall_ms = start.elapsed().as_secs_f64() * 1e3;
        timings.cpu_ms = process_cpu_ms() - cpu;
        if timings.rerank_at.is_empty() {
            return Err("measured pass had no reranking jobs".into());
        }
        if passes.first().is_some_and(|first| !same_work(first, &timings)) {
            return Err("two measured passes did different work".into());
        }
        passes.push(timings);
    }
    Ok(passes)
}

pub(crate) struct Memory {
    after_load: ProcMem,
    peak: ProcMem,
    after_trim: ProcMem,
    #[cfg(windows)]
    after_heap_trim: ProcMem,
    #[cfg(windows)]
    heap_trim_us: u64,
}

impl Memory {
    /// Call right after the measured passes. `trim` releases what the engine can give back.
    pub(crate) fn sample(after_load: ProcMem, trim: impl FnOnce()) -> Result<Self, String> {
        let peak = sample_mem();
        trim();
        let after_trim = sample_mem();
        #[cfg(windows)]
        let heap_trim_us = {
            let start = Instant::now();
            bopomola_winutil::trim_process_heap().map_err(|e| format!("heap trim: {e}"))?;
            start.elapsed().as_micros() as u64
        };
        Ok(Self {
            after_load,
            peak,
            after_trim,
            #[cfg(windows)]
            heap_trim_us,
            #[cfg(windows)]
            after_heap_trim: sample_mem(),
        })
    }
}

pub(crate) fn metrics_json(load_ms: f64, passes: &[Timings], memory: &Memory) -> JsonObj {
    let rerank_us = per_item_us(passes, |p| &p.rerank_us);
    let over_100ms = rerank_us.iter().filter(|&&us| us >= 100_000).count();
    let mut jobs = JsonArr::new();
    if let Some(pass) = passes.first() {
        for (&(row, event), us) in pass.rerank_at.iter().zip(&rerank_us) {
            jobs.push_raw(format!("[{row},{event},{us}]"));
        }
    }
    let total_ms = |us: &[u64]| us.iter().sum::<u64>() as f64 / 1e3;
    let mut metrics = JsonObj::new().f64("load_ms", load_ms);
    if let Some(&first) = passes.first().and_then(|p| p.key_us.first()) {
        metrics = metrics.u64("first_measured_key_us", first);
    }
    #[cfg(windows)]
    let metrics =
        metrics.u64("heap_trim_us", memory.heap_trim_us).obj("mem_after_heap_trim", memory.after_heap_trim.to_json());
    let metrics = put_passes(metrics, "rerank_total_ms", passes, |p| total_ms(&p.rerank_us));
    let metrics = put_passes(metrics, "key_total_ms", passes, |p| total_ms(&p.key_us));
    let metrics = put_passes(metrics, "key_p99_us", passes, |p| {
        let mut keys = p.key_us.clone();
        keys.sort_unstable();
        percentile(&keys, 0.99) as f64
    });
    let metrics = put_passes(metrics, "pred_total_ms", passes, |p| total_ms(&p.pred_us));
    let metrics = put_passes(metrics, "wall_ms", passes, |p| p.wall_ms);
    put_passes(metrics, "cpu_ms", passes, |p| p.cpu_ms)
        .obj("rerank_latency", summarize_us(&rerank_us))
        .obj("key_latency", summarize_us(&per_item_us(passes, |p| &p.key_us)))
        .obj("pred_latency", summarize_us(&per_item_us(passes, |p| &p.pred_us)))
        .usize("rerank_over_100ms", over_100ms)
        .f64("rerank_over_100ms_rate", over_100ms as f64 / rerank_us.len() as f64)
        .usize(
            "pred_model_scored",
            passes.first().map_or(0, |p| p.pred_at.iter().filter(|(_, _, scored)| *scored).count()),
        )
        .obj("mem_after_load", memory.after_load.to_json())
        .obj("mem_after_replay", memory.peak.to_json())
        .obj("mem_peak", memory.peak.to_json())
        .obj("mem_after_trim", memory.after_trim.to_json())
        .arr("rerank_jobs", jobs)
}

/// Scores each sentence against the dataset, and identifies its committed text without storing it.
pub(crate) struct Scores<'a> {
    lenient: Option<&'a Lenient>,
    strict: Accuracy,
    normalized: Accuracy,
    exact_rows: JsonArr,
    commit_ids: JsonArr,
}

impl<'a> Scores<'a> {
    pub(crate) fn new(lenient: Option<&'a Lenient>) -> Self {
        Self {
            lenient,
            strict: Accuracy::default(),
            normalized: Accuracy::default(),
            exact_rows: JsonArr::new(),
            commit_ids: JsonArr::new(),
        }
    }

    pub(crate) fn observe(&mut self, commit: &str, gold: &str) {
        self.strict.observe(commit, gold);
        if let Some(variants) = self.lenient {
            self.normalized.observe(&variants.apply(commit), &variants.apply(gold));
        }
        self.exact_rows.push_raw(u8::from(commit == gold).to_string());
        let [a, b, c, d, ..] = sha256(commit.as_bytes());
        self.commit_ids.push_raw(u32::from_be_bytes([a, b, c, d]).to_string());
    }

    pub(crate) fn into_json(self) -> JsonObj {
        let accuracy = self.strict.to_json();
        let accuracy =
            if self.lenient.is_some() { accuracy.obj("lenient", self.normalized.to_json()) } else { accuracy };
        accuracy.arr("exact_rows", self.exact_rows).arr("commit_ids", self.commit_ids)
    }
}

#[derive(Default)]
pub(crate) struct Accuracy {
    pub(crate) rows: usize,
    pub(crate) exact_matches: usize,
    pub(crate) char_errors: usize,
    pub(crate) gold_chars: usize,
}

impl Accuracy {
    pub(crate) fn observe(&mut self, actual: &str, expected: &str) {
        self.rows += 1;
        self.gold_chars += expected.chars().count();
        if actual == expected {
            self.exact_matches += 1;
        } else {
            self.char_errors += edit_distance(actual, expected);
        }
    }

    pub(crate) fn to_json(&self) -> JsonObj {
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
