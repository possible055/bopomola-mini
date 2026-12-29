#[allow(dead_code)]
#[path = "../../../crates/engine/src/bin/shanjie-bench/cpu.rs"]
mod cpu;
#[allow(dead_code)]
#[path = "../../../crates/engine/src/bin/shanjie-bench/json.rs"]
mod json;
#[allow(dead_code)]
#[path = "../../../crates/engine/src/bin/shanjie-bench/measure.rs"]
mod measure;

use bopomola_engine::eval::{Lenient, sha256_hex};
use bopomola_engine::script::{self, Row, Script};
use cpu::{AffinitySpec, HostInfo, configure_process, sample_mem};
use json::JsonObj;
use measure::{
    Memory, Scores, Timings, file_sha256_opt, measure_passes, metrics_json, wait_for_turn, write_json_output,
};
use std::path::{Path, PathBuf};
use std::time::Instant;
use upstream::engine::{AssetMode, Engine, Key, KeyKind, Layout, PACK_ACG, PACK_BEAUTY, PACK_IT, PACK_MEME, ResetMode};
use upstream::lm::Profile;
use upstream::tinylm::RerankLevel;

const VERSION: &str = env!("UPSTREAM_VERSION");
const PACKS: u32 = PACK_ACG | PACK_IT | PACK_MEME | PACK_BEAUTY;

fn failed<E>(what: &str) -> impl FnOnce(E) -> String {
    move |_| format!("{what} failed")
}

/// The settings of upstream's Windows host on a new installation, with prediction off as in the Mini cells.
fn load_engine(root: &Path, profile: Profile, mode: AssetMode) -> Result<Engine, String> {
    let data = root.join("data");
    let packs = data.join("packs");
    let mut e = Engine::new_with_mode(&data.join("lexicon"), Layout::Standard, Some((&packs, PACKS)), mode)
        .map_err(failed("engine"))?;
    e.set_profile(profile).map_err(failed("set_profile"))?;
    if e.load_lm(&data.join("lm/bigram.sjlm")).is_err() {
        return Err(format!("load_lm failed: {:?} {:?}", e.predidx_error(), e.lmidx_error()));
    }
    e.load_tinylm(&data.join("lm/tinylm.sjtl")).map_err(failed("load_tinylm"))?;
    e.load_colloquial(&data.join("lm/colloquial.sjlm")).map_err(failed("load_colloquial"))?;
    e.set_pred_async(true);
    e.set_vertical_expand(true).map_err(failed("set_vertical_expand"))?;
    e.set_demote(true).map_err(failed("set_demote"))?;
    e.set_key_scheme(1).map_err(failed("set_key_scheme"))?;
    e.set_candidate_forward(false).map_err(failed("set_candidate_forward"))?;
    e.set_rerank(true).map_err(failed("set_rerank"))?;
    e.set_rerank_level(RerankLevel::Standard).map_err(failed("set_rerank_level"))?;
    e.set_prediction(false).map_err(failed("set_prediction"))?;
    e.set_candidate_vertical(true).map_err(failed("set_candidate_vertical"))?;
    e.set_fuzzy(0).map_err(failed("set_fuzzy"))?;
    e.set_tone3(true).map_err(failed("set_tone3"))?;
    e.set_abbreviation(false).map_err(failed("set_abbreviation"))?;
    e.set_english(true).map_err(failed("set_english"))?;
    e.set_english_reversal_guard(true).map_err(failed("set_english_reversal_guard"))?;
    e.set_english_key_order(true).map_err(failed("set_english_key_order"))?;
    e.set_english_overwrite(false).map_err(failed("set_english_overwrite"))?;
    e.set_english_raw_preedit(false).map_err(failed("set_english_raw_preedit"))?;
    e.set_learning(false);
    Ok(e)
}

struct Sink<'a> {
    timed: Option<(&'a mut Timings, usize)>,
    commit: String,
}

impl Sink<'_> {
    fn key(&mut self, eng: &mut Engine, key: Key) -> Result<(), String> {
        let start = Instant::now();
        let output = eng.key(key).map_err(|e| format!("key: {e:?}"))?;
        if let Some((timings, _)) = &mut self.timed {
            timings.key_us.push(start.elapsed().as_micros() as u64);
        }
        self.commit.push_str(&output.commit);
        Ok(())
    }

    fn rerank(&mut self, eng: &mut Engine, event: usize) -> Result<(), String> {
        let Some(job) = eng.take_rerank_job() else { return Ok(()) };
        let start = Instant::now();
        let result = job.run();
        if let Some((timings, row)) = &mut self.timed {
            timings.rerank_us.push(start.elapsed().as_micros() as u64);
            timings.rerank_at.push((*row, event));
        }
        if let Some(output) = eng.apply_rerank(result).map_err(|e| format!("apply_rerank: {e:?}"))? {
            self.commit.push_str(&output.commit);
        }
        Ok(())
    }
}

/// The same calls in the same order as `commit_row` in shanjie-bench.
fn commit_row(eng: &mut Engine, row: &Row, each: bool, timed: Option<(&mut Timings, usize)>) -> Result<String, String> {
    let mut sink = Sink { timed, commit: String::new() };
    let _ = eng.reset(ResetMode::Discard);
    eng.set_left_context(&row.ctx);
    let keys = script::keys(&row.syls)?;
    let last = keys.len() - 1;
    for (event, key) in keys.into_iter().enumerate() {
        let key =
            if key == ' ' { Key::new(KeyKind::Space) } else { Key { kind: KeyKind::Char, ch: key, modifiers: 0 } };
        sink.key(eng, key)?;
        if each || event == last {
            sink.rerank(eng, event)?;
        }
    }
    sink.key(eng, Key::new(KeyKind::Enter))?;
    Ok(sink.commit)
}

fn run() -> Result<(), String> {
    let mut root = PathBuf::from("build/upstream/kit");
    let mut dataset = PathBuf::from("eval/bench/suite-v1/dev302.txt");
    let mut variants = None;
    let mut sentences = None;
    let mut each = true;
    let mut profile = "chat".to_string();
    let mut asset_mode = "memory".to_string();
    let mut affinity = AffinitySpec::Auto;
    let mut warmup = 1usize;
    let mut runs = 3usize;
    let mut out = None;
    let mut stepped = false;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--data" => root = val()?.into(),
            "--dataset" => dataset = val()?.into(),
            "--variants" => variants = Some(PathBuf::from(val()?)),
            "--sentences" => {
                sentences = match val()?.as_str() {
                    "all" => None,
                    n => Some(n.parse::<usize>().map_err(|_| "bad --sentences")?),
                }
            }
            "--rerank" => {
                each = match val()?.as_str() {
                    "each" => true,
                    "final" => false,
                    other => return Err(format!("invalid --rerank {other:?}")),
                }
            }
            "--profile" => profile = val()?,
            "--asset-mode" => asset_mode = val()?,
            "--affinity" => affinity = AffinitySpec::parse(&val()?)?,
            "--warmup" => warmup = val()?.parse().map_err(|_| "bad --warmup")?,
            "--runs" => runs = val()?.parse().map_err(|_| "bad --runs")?,
            "--out" => out = Some(PathBuf::from(val()?)),
            "--stepped" => stepped = true,
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let engine_profile = match profile.as_str() {
        "chat" => Profile::Chat,
        "formal" => Profile::Formal,
        other => return Err(format!("invalid --profile {other:?}")),
    };
    let mode = match asset_mode.as_str() {
        "memory" => AssetMode::MemoryFirst,
        "speed" => AssetMode::SpeedFirst,
        other => return Err(format!("invalid --asset-mode {other:?}")),
    };
    if stepped && out.is_none() {
        return Err("--stepped needs --out".into());
    }

    let script = Script::load(&dataset, sentences)?;
    if script.layout != bopomola_engine::engine::Layout::Standard {
        return Err("upstream-bench supports only standard Zhuyin datasets".into());
    }
    let host = HostInfo::detect();
    let applied = configure_process(&host, affinity, 1)?;

    let start = Instant::now();
    let mut eng = load_engine(&root, engine_profile, mode)?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let after_load = sample_mem();
    for _ in 0..warmup {
        for row in &script.rows {
            commit_row(&mut eng, row, each, None)?;
        }
    }
    let passes = measure_passes(runs, stepped, |pass| {
        script
            .rows
            .iter()
            .enumerate()
            .try_for_each(|(index, row)| commit_row(&mut eng, row, each, Some((&mut *pass, index))).map(drop))
    })?;
    let memory = Memory::sample(after_load, || eng.trim_memory());
    drop(eng);
    wait_for_turn(stepped)?;

    let variants = variants
        .map(|path| std::fs::read_to_string(&path).map_err(|e| format!("read variants {}: {e}", path.display())))
        .transpose()?;
    let lenient = variants.as_deref().map(Lenient::parse).transpose().map_err(|e| format!("invalid variants: {e}"))?;
    let mut eng = load_engine(&root, engine_profile, mode)?;
    let mut scores = Scores::new(lenient.as_ref());
    for row in &script.rows {
        scores.observe(&commit_row(&mut eng, row, each, None)?, &row.gold);
    }

    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let sha = |rel: &str| file_sha256_opt(&root.join(rel));
    let artifacts = JsonObj::new()
        .opt_str("build_sha256", file_sha256_opt(&exe).as_deref())
        .str("dataset_name", &script.name)
        .str("dataset_sha256", &script.dataset_sha256)
        .usize("dataset_rows", script.dataset_rows)
        .str("script_sha256", &script.sha256)
        .usize("script_rows", script.rows.len())
        .opt_str("variants_sha256", variants.map(|text| sha256_hex(text.as_bytes())).as_deref())
        .opt_str("tinylm_sha256", sha("data/lm/tinylm.sjtl").as_deref())
        .opt_str("bigram_sha256", sha("data/lm/bigram.sjlm").as_deref())
        .opt_str("lexicon_sha256", sha("data/lexicon/lexicon-core.sjlx").as_deref());
    let isa = if host.isa.avx512f {
        "avx512"
    } else if host.isa.avx2 {
        "avx2"
    } else {
        "scalar"
    };
    let config = JsonObj::new()
        .str("layout", "zhuyin")
        .str("script", "zh-Hant")
        .str("learning", "off")
        .str("engine", &format!("upstream {VERSION}"))
        .str("backend", "plain")
        .str("requested_isa", "auto")
        .str("active_isa", isa)
        .opt_str("onednn_max_isa", None)
        .usize("threads", 1)
        .str("asset_mode", &asset_mode)
        .str("profile", &profile)
        .str("packs", "default")
        .str("pred", "off")
        .str("rerank_mode", if each { "each" } else { "final" })
        .bool("interleaved", stepped)
        .obj("affinity", applied.to_json())
        .usize("warmup_runs", warmup)
        .usize("measured_runs", runs);
    let doc = JsonObj::new()
        .u64("schema_version", 3)
        .str("kind", "replay")
        .str("measurement", "untraced-engine")
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .obj("config", config)
        .obj("metrics", metrics_json(load_ms, &passes, &memory))
        .obj("accuracy", scores.into_json())
        .obj("correctness", JsonObj::new().str("status", "not compared"))
        .finish();
    write_json_output(out.as_deref(), &doc)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
