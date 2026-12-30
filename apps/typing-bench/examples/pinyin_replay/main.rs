mod metrics;
#[allow(dead_code)]
#[path = "../../../host/src/service/rerank.rs"]
mod rerank_slots;
#[allow(dead_code)]
#[path = "../../../host/src/simplified.rs"]
mod simplified;
mod worker;

use bopomola_engine::api::{
    Assets, BuildConfig, CandidateConfig, EnglishConfig, KeyConfig, KeyContext, LiveConfig, PunctConfig,
    ToleranceConfig,
};
use bopomola_engine::engine::{
    AssetMode, Engine, Key, KeyKind, Layout, PACK_ACG, PACK_BEAUTY, PACK_IT, PACK_MEME, ResetMode,
};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_engine::tinylm::{Backend, InferenceBackend, IsaOverride, RerankLevel, RerankThreads};
use metrics::{edit_distance, micros, rerank_metrics};
use serde_json::{Value, json};
use simplified::SimplifiedConverter;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use worker::Worker;

const USAGE: &str = "pinyin-replay --dataset FILE --backend onednn|int8 --out NEW_FILE \
    [--data DIR] [--opencc-root DIR] [--cache-dir DIR] [--interval-ms 120]\n\
    Dataset header: case_id<TAB>script<TAB>pinyin<TAB>text; script is zh-Hant or zh-Hans. \
    Simplified scoring requires OpenCC tables; INT8 requires --cache-dir.";

struct Options {
    dataset: PathBuf,
    backend: Backend,
    out: PathBuf,
    data: PathBuf,
    opencc_root: PathBuf,
    cache_dir: Option<PathBuf>,
    interval: Duration,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut dataset, mut backend, mut out, mut opencc_root, mut cache_dir) = (None, None, None, None, None);
        let mut data = PathBuf::from("dist");
        let mut interval_ms = 120;
        while let Some(flag) = args.next() {
            let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--dataset" => dataset = Some(PathBuf::from(value)),
                "--backend" => {
                    backend = Some(match value.as_str() {
                        "onednn" => Backend::OneDnn,
                        "int8" => Backend::Int8,
                        _ => return Err("--backend must be onednn or int8".into()),
                    });
                }
                "--out" => out = Some(PathBuf::from(value)),
                "--data" => data = PathBuf::from(value),
                "--opencc-root" => opencc_root = Some(PathBuf::from(value)),
                "--cache-dir" => cache_dir = Some(PathBuf::from(value)),
                "--interval-ms" => {
                    interval_ms = value
                        .parse::<u64>()
                        .ok()
                        .filter(|ms| (1..=10_000).contains(ms))
                        .ok_or("--interval-ms must be 1 to 10000")?;
                }
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        let backend = backend.ok_or("--backend is required")?;
        if backend == Backend::Int8 && cache_dir.is_none() {
            return Err("--cache-dir is required for INT8".into());
        }
        Ok(Self {
            dataset: dataset.ok_or("--dataset is required")?,
            backend,
            out: out.ok_or("--out is required")?,
            opencc_root: opencc_root.unwrap_or_else(|| data.clone()),
            data,
            cache_dir,
            interval: Duration::from_millis(interval_ms),
        })
    }

    fn assets(&self) -> Result<std::sync::Arc<Assets>, String> {
        let dll = self.data.join("dnnl.dll");
        let request = match self.backend {
            Backend::OneDnn => InferenceBackend::OneDnn(&dll),
            Backend::Int8 => {
                let cache = self.cache_dir.as_deref().expect("validated INT8 cache");
                fs::create_dir_all(cache).map_err(|err| format!("create INT8 cache directory: {err}"))?;
                InferenceBackend::Int8 { cache_dir: Some(cache), fallback_dll: &dll }
            }
            Backend::Plain => unreachable!(),
        };
        let assets = Assets::load_with_bench_options(
            &self.data,
            AssetMode::SpeedFirst,
            request,
            IsaOverride::Auto,
            RerankThreads::Single,
        )
        .map_err(|err| format!("load {} without fallback: {err}", self.backend.as_str()))?;
        if assets.tinylm_backend() != self.backend || assets.backend_status().1.is_some() {
            return Err("requested backend did not start".into());
        }
        Ok(assets)
    }
}

struct Case<'a> {
    id: &'a str,
    script: &'a str,
    keys: &'a str,
    reference: &'a str,
}

fn cases(text: &str) -> Result<Vec<Case<'_>>, String> {
    let mut lines = text.strip_prefix('\u{feff}').unwrap_or(text).lines();
    if lines.next() != Some("case_id\tscript\tpinyin\ttext") {
        return Err("dataset has the wrong TSV header".into());
    }
    let mut ids = HashSet::new();
    let rows: Result<Vec<_>, _> = lines
        .enumerate()
        .map(|(index, line)| {
            let mut fields = line.split('\t');
            let error = || format!("invalid dataset row {}", index + 2);
            let id = fields.next().ok_or_else(error)?;
            let script = fields.next().ok_or_else(error)?;
            let keys = fields.next().ok_or_else(error)?;
            let reference = fields.next().ok_or_else(error)?;
            if fields.next().is_some()
                || !(1..=64).contains(&id.len())
                || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                || !ids.insert(id)
                || !matches!(script, "zh-Hant" | "zh-Hans")
                || keys.len() > 48
                || !keys.split('\'').all(|piece| !piece.is_empty() && piece.bytes().all(|b| b.is_ascii_lowercase()))
                || reference.is_empty()
                || reference.chars().any(char::is_control)
            {
                return Err(error());
            }
            Ok(Case { id, script, keys, reference })
        })
        .collect();
    let rows = rows?;
    if rows.is_empty() {
        return Err("dataset has no cases".into());
    }
    Ok(rows)
}

fn engine(assets: &Assets) -> Result<Engine, String> {
    let build = BuildConfig::new(Layout::Pinyin, PACK_ACG | PACK_IT | PACK_MEME | PACK_BEAUTY);
    let live = LiveConfig {
        keys: KeyConfig { key_scheme: 1, ..KeyConfig::default() },
        punct: PunctConfig { punct_layout: 0, half_punct_mask: 0 },
        candidates: CandidateConfig {
            vertical: true,
            forward: false,
            letters: false,
            prediction: false,
            abbreviation: false,
        },
        english: EnglishConfig {
            enabled: true,
            reversal_guard: true,
            key_order: true,
            overwrite: false,
            raw_preedit: false,
            lower_first: false,
        },
        tolerance: ToleranceConfig { fuzzy: 0, tone3_sandhi: true },
        shuangpin: ShuangpinScheme::builtin_microsoft(),
        user_words: Default::default(),
        rerank: Some(RerankLevel::Standard),
        demote_sensitive: true,
        profile: Profile::Chat,
    };
    let mut engine =
        Engine::from_assets(assets, &build, &live).map_err(|err| format!("build Pinyin engine: {err:?}"))?;
    engine.set_learning(false);
    engine.set_learning_read(false);
    Ok(engine)
}

fn replay(
    engine: &mut Engine,
    worker: &Worker,
    case: &Case<'_>,
    interval: Duration,
    converter: Option<&SimplifiedConverter>,
) -> Result<Value, String> {
    engine.reset(ResetMode::Discard);
    let first = Instant::now();
    let mut last = first;
    let mut max_key_late_us = 0;
    for (index, key) in case.keys.char_indices() {
        let due = first + interval * index as u32;
        worker.apply_until(engine, Some(due))?;
        last = Instant::now();
        max_key_late_us = max_key_late_us.max(micros(last.saturating_duration_since(due)));
        let context = KeyContext { left_context: (index == 0).then_some(""), allow_learning: false };
        let out = engine.handle_key(Key::ch(key, 0), &context).map_err(|err| format!("Pinyin input: {err:?}"))?;
        if !out.handled || !out.commit.is_empty() || out.preedit != case.keys[..=index] {
            return Err(format!("case {}: input was not accepted at key {}", case.id, index + 1));
        }
        worker.update(index + 1, engine);
    }
    worker.apply_until(engine, None)?;
    let space = Instant::now();
    let out = engine
        .handle_key(Key::new(KeyKind::Space), &KeyContext { left_context: None, allow_learning: false })
        .map_err(|err| format!("commit: {err:?}"))?;
    let text = if case.script == "zh-Hans" {
        converter.expect("validated Simplified converter").convert(&out.commit)
    } else {
        out.commit
    };
    let end = Instant::now();
    let jobs = worker.finish_case()?;
    Ok(json!({
        "event": "case",
        "case_id": case.id,
        "script": case.script,
        "input_keys": case.keys.len(),
        "reference_chars": case.reference.chars().count(),
        "exact": text == case.reference,
        "character_edits": edit_distance(&text, case.reference),
        "committed": !text.is_empty(),
        "case_elapsed_us": micros(end.duration_since(first)),
        "max_key_late_us": max_key_late_us,
        "last_key_to_ready_us": micros(space.duration_since(last)),
        "space_to_commit_us": (!text.is_empty()).then(|| micros(end.duration_since(space))),
        "rerank": rerank_metrics(&jobs),
    }))
}

fn write_event(out: &mut impl Write, event: &Value) -> Result<(), String> {
    serde_json::to_writer(&mut *out, event).map_err(|err| format!("write replay result: {err}"))?;
    writeln!(out).and_then(|_| out.flush()).map_err(|err| format!("flush replay result: {err}"))
}

fn run() -> Result<(), String> {
    let options = Options::parse(std::env::args().skip(1))?;
    let dataset = fs::read_to_string(&options.dataset).map_err(|err| format!("read dataset: {err}"))?;
    let cases = cases(&dataset)?;
    let converter = if cases.iter().any(|case| case.script == "zh-Hans") {
        Some(SimplifiedConverter::load_from_install_dir(&options.opencc_root).map_err(|err| match err {
            simplified::LoadError::Io => "read Simplified output tables",
            simplified::LoadError::InvalidTable => "validate Simplified output tables",
        })?)
    } else {
        None
    };
    let assets = options.assets()?;
    let mut engine = engine(&assets)?;
    let worker = Worker::spawn()?;
    let file = File::create_new(&options.out).map_err(|err| format!("create result file: {err}"))?;
    let mut out = BufWriter::new(file);
    write_event(
        &mut out,
        &json!({
            "event": "start", "dataset_rows": cases.len(), "backend": options.backend.as_str(),
            "isa": assets.active_isa_name(), "interval_ms": options.interval.as_millis(), "rerank_threads": 1,
            "profile": "chat", "rerank_strength": "standard", "learning": false, "prediction": false,
        }),
    )?;
    let warmup = Case { id: "warmup", script: "zh-Hant", keys: "nihao", reference: "你好" };
    replay(&mut engine, &worker, &warmup, options.interval, None)?;
    for (index, case) in cases.iter().enumerate() {
        let result = replay(&mut engine, &worker, case, options.interval, converter.as_ref())?;
        write_event(&mut out, &result)?;
        if (index + 1) % 10 == 0 || index + 1 == cases.len() {
            eprintln!("{}: {}/{} cases", options.backend.as_str(), index + 1, cases.len());
        }
    }
    write_event(&mut out, &json!({ "event": "end", "scored_rows": cases.len() }))
}

fn main() -> std::process::ExitCode {
    if std::env::args().nth(1).as_deref() == Some("--help") {
        println!("{USAGE}");
        return std::process::ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            std::process::ExitCode::FAILURE
        }
    }
}
