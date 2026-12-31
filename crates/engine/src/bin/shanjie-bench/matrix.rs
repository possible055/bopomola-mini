use crate::cpu::{AffinitySpec, HostInfo};
use crate::json::{JsonArr, JsonObj};
use crate::{
    BackendKind, SCHEMA_VERSION, asset_mode_str, default_data_root, default_dll_path, file_sha256_opt,
    parse_asset_mode, parse_backends, parse_onednn_cap, parse_sentences, parse_threads, threads_count,
    write_json_output,
};
use bopomola_engine::api::Assets;
use bopomola_engine::engine::AssetMode;
use bopomola_engine::tinylm::{IsaOverride, RerankThreads};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

#[derive(Clone, Debug)]
struct BackendIsaCandidate {
    backend: &'static str,
    isa: IsaOverride,
    supported: bool,
    reason: Option<&'static str>,
}

impl BackendIsaCandidate {
    fn onednn(host: &HostInfo, has_dll: bool) -> Self {
        let reason = if !cfg!(all(windows, target_arch = "x86_64")) {
            Some("oneDNN requires Windows x64")
        } else if !(host.isa.avx2 && host.isa.fma) {
            Some("missing avx2+fma")
        } else if !has_dll {
            Some("dnnl.dll not found")
        } else {
            None
        };
        Self { backend: "onednn", isa: IsaOverride::Auto, supported: reason.is_none(), reason }
    }

    fn to_json(&self) -> JsonObj {
        JsonObj::new()
            .str("backend", self.backend)
            .str("isa", self.isa.as_str())
            .bool("supported", self.supported)
            .opt_str("reason", self.reason)
    }
}

fn enumerate_backend_candidates(
    host: &HostInfo,
    has_onednn_dll: bool,
    backends: &[BackendKind],
) -> Vec<BackendIsaCandidate> {
    let f = &host.isa;
    backends
        .iter()
        .map(|&kind| match kind {
            BackendKind::OneDnn => BackendIsaCandidate::onednn(host, has_onednn_dll),
            BackendKind::Plain => {
                BackendIsaCandidate { backend: "plain", isa: IsaOverride::Auto, supported: true, reason: None }
            }
            BackendKind::Int8 => BackendIsaCandidate {
                backend: "int8",
                isa: IsaOverride::Auto,
                supported: f.avx2,
                reason: (!f.avx2).then_some("missing avx2"),
            },
        })
        .collect()
}

fn enumerate_candidates(host: &HostInfo, has_onednn_dll: bool) -> Vec<BackendIsaCandidate> {
    let f = &host.isa;
    vec![
        BackendIsaCandidate { backend: "plain", isa: IsaOverride::PlainScalar, supported: true, reason: None },
        BackendIsaCandidate {
            backend: "plain",
            isa: IsaOverride::PlainAvx2,
            supported: f.avx2,
            reason: (!f.avx2).then_some("missing avx2"),
        },
        BackendIsaCandidate {
            backend: "plain",
            isa: IsaOverride::PlainAvx512,
            supported: f.avx512f,
            reason: (!f.avx512f).then_some("missing avx512f"),
        },
        BackendIsaCandidate::onednn(host, has_onednn_dll),
        BackendIsaCandidate {
            backend: "int8",
            isa: IsaOverride::Int8Avx2,
            supported: f.avx2,
            reason: (!f.avx2).then_some("missing avx2"),
        },
        BackendIsaCandidate {
            backend: "int8",
            isa: IsaOverride::Int8AvxVnni,
            supported: f.avx2 && f.avxvnni,
            reason: (!(f.avx2 && f.avxvnni)).then_some("missing avxvnni"),
        },
        BackendIsaCandidate {
            backend: "int8",
            isa: IsaOverride::Int8Avx512Vnni,
            supported: f.avx2 && f.avx512vnni && f.avx512vl,
            reason: (!(f.avx2 && f.avx512vnni && f.avx512vl)).then_some("missing avx512vnni+avx512vl"),
        },
    ]
}

fn candidates_to_json(cands: &[BackendIsaCandidate]) -> JsonArr {
    let mut arr = JsonArr::new();
    for c in cands {
        arr.push_obj(c.to_json());
    }
    arr
}

pub(crate) fn run_probe(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut dll_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--data" => data_root = PathBuf::from(val()?),
            "--dll" => dll_path = Some(PathBuf::from(val()?)),
            "--out" => out_path = Some(PathBuf::from(val()?)),
            other => return Err(format!("unknown probe option: {other}")),
        }
    }

    let dll_path = dll_path.unwrap_or_else(|| default_dll_path(&data_root));
    let has_dll = dll_path.is_file();
    let host = HostInfo::detect();
    let cands = enumerate_candidates(&host, has_dll);

    let artifacts = JsonObj::new()
        .opt_str("tinylm_sha256", file_sha256_opt(&data_root.join("data/lm/tinylm.sjtl")).as_deref())
        .opt_str("bigram_sha256", file_sha256_opt(&data_root.join("data/lm/bigram.sjlm")).as_deref())
        .opt_str("dnnl_sha256", has_dll.then(|| file_sha256_opt(&dll_path)).flatten().as_deref());

    let doc = JsonObj::new()
        .u64("schema_version", SCHEMA_VERSION)
        .str("kind", "probe")
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .arr("candidates", candidates_to_json(&cands))
        .finish();

    eprintln!(
        "CPU: {} ({} physical / {} logical, hybrid={}, P={}, E={})",
        host.cpu_brand,
        host.physical_cores,
        host.logical_cores,
        host.has_hybrid,
        host.p_core_first_threads.len(),
        host.e_core_first_threads.len()
    );
    eprintln!(
        "ISA: avx2={} fma={} avx512f={} avx512vl={} avx512vnni={} avxvnni={}",
        host.isa.avx2, host.isa.fma, host.isa.avx512f, host.isa.avx512vl, host.isa.avx512vnni, host.isa.avxvnni
    );
    for c in &cands {
        if c.supported {
            eprintln!("  [OK]   {}/{}", c.backend, c.isa.as_str());
        } else {
            eprintln!("  [SKIP] {}/{} ({})", c.backend, c.isa.as_str(), c.reason.unwrap_or("unsupported"));
        }
    }

    write_json_output(out_path.as_deref(), &doc)
}

fn command(exe: &Path, sub_args: &[String], onednn_max_isa: Option<&str>) -> Command {
    let mut cmd = Command::new(exe);
    cmd.args(sub_args).env_remove("DNNL_MAX_CPU_ISA");
    if let Some(isa) = onednn_max_isa {
        cmd.env("ONEDNN_MAX_CPU_ISA", isa);
    } else {
        cmd.env_remove("ONEDNN_MAX_CPU_ISA");
    }
    cmd
}

fn run_child(exe: &Path, sub_args: &[String], onednn_max_isa: Option<&str>) -> Result<(), String> {
    let child = command(exe, sub_args, onednn_max_isa).stdout(Stdio::null()).stderr(Stdio::piped()).spawn();
    wait_child(child.map_err(|e| format!("spawn {}: {e}", exe.display()))?)
}

fn wait_child(child: Child) -> Result<(), String> {
    let out = child.wait_with_output().map_err(|e| format!("wait: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("exit {}: {}", out.status, stderr.trim()));
    }
    Ok(())
}

/// A `replay --stepped` process that is loaded and warm, and runs one pass each time it is given a turn.
struct Cell {
    tag: String,
    out: PathBuf,
    child: Child,
    steps: BufReader<ChildStdout>,
}

impl Cell {
    fn start(exe: &Path, tag: String, out: PathBuf, args: &[String], isa: Option<&str>) -> Result<Self, String> {
        let mut child = command(exe, args, isa)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
        let steps = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        Self { tag, out, child, steps }.wait_ready()
    }

    fn wait_ready(mut self) -> Result<Self, String> {
        let mut line = String::new();
        let read = self.steps.read_line(&mut line).map_err(|e| format!("read step: {e}"))?;
        if read > 0 && line.trim_end() == "ready" {
            return Ok(self);
        }
        wait_child(self.child)?;
        Err("the cell ended before its measured passes".into())
    }

    fn go(&mut self) -> Result<(), String> {
        let stdin = self.child.stdin.as_mut().ok_or("no stdin")?;
        stdin.write_all(b"\n").and_then(|()| stdin.flush()).map_err(|e| format!("start step: {e}"))
    }

    fn pass(mut self) -> Result<Self, String> {
        self.go()?;
        self.wait_ready()
    }

    fn finish(mut self) -> Result<String, String> {
        self.go()?;
        wait_child(self.child)?;
        fs::read_to_string(&self.out).map_err(|e| format!("read {}: {e}", self.out.display()))
    }
}

struct Failures(JsonArr);

impl Failures {
    fn push(&mut self, tag: &str, err: &str) {
        eprintln!("  FAILED {tag}: {err}");
        self.0.push_obj(JsonObj::new().str("tag", tag).str("error", err));
    }
}

fn unique<T: PartialEq>(option: &str, values: &[T]) -> Result<(), String> {
    if values.iter().enumerate().any(|(i, v)| values[..i].contains(v)) {
        return Err(format!("{option} must not contain duplicate values"));
    }
    Ok(())
}

fn sanitize_tag(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c.to_ascii_lowercase() } else { '_' })
        .collect()
}

fn default_dataset(data_root: &Path) -> String {
    let mut candidates = vec![data_root.join("eval/bench/suite-v1/dev302.txt"), data_root.join("datasets/dev302.txt")];
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("eval/bench/suite-v1/dev302.txt"));
    }
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    candidates.push(repo.join("eval/bench/suite-v1/dev302.txt"));
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .map_or_else(|| "builtin-synth".to_string(), |p| p.to_string_lossy().into_owned())
}

pub(crate) fn run_matrix(args: &[String]) -> Result<(), String> {
    let mut suite = "quick".to_string();
    let mut data_root = default_data_root();
    let mut dll_path: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut datasets: Vec<String> = Vec::new();
    let mut variants = None;
    let mut affinities_arg: Option<String> = None;
    let mut threads_arg: Option<String> = None;
    let mut asset_modes = vec![AssetMode::SpeedFirst];
    let mut backends = vec![BackendKind::OneDnn, BackendKind::Plain, BackendKind::Int8];
    let mut onednn_isas: Vec<Option<String>> = vec![None];
    let mut profile = "chat".to_string();
    let mut pred = "off".to_string();
    let mut shuangpin = false;
    let mut warmup_opt: Option<usize> = None;
    let mut runs_opt: Option<usize> = None;
    let mut out_dir = PathBuf::from("build/bench-results");
    let mut skip_micro = false;
    let mut skip_replay = false;
    let mut sentences_opt: Option<Option<usize>> = None;
    let mut rerank = "each".to_string();
    let mut base_exe: Option<PathBuf> = None;
    let mut base_data: Option<PathBuf> = None;
    let mut upstream_exes = Vec::new();
    let mut upstream_modes = vec![AssetMode::MemoryFirst, AssetMode::SpeedFirst];

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--suite" => suite = val()?,
            "--data" => data_root = PathBuf::from(val()?),
            "--dll" => dll_path = Some(PathBuf::from(val()?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val()?)),
            "--dataset" => datasets.push(val()?),
            "--shuangpin" => shuangpin = true,
            "--sentences" => sentences_opt = Some(parse_sentences(&val()?)?),
            "--rerank" => rerank = val()?,
            "--base-exe" => base_exe = Some(PathBuf::from(val()?)),
            "--base-data" => base_data = Some(PathBuf::from(val()?)),
            "--upstream-exe" => upstream_exes.push(PathBuf::from(val()?)),
            "--upstream-modes" => {
                upstream_modes = val()?.split(',').map(parse_asset_mode).collect::<Result<_, _>>()?;
            }
            "--variants" => variants = Some(val()?),
            "--affinity" => affinities_arg = Some(val()?),
            "--threads" => threads_arg = Some(val()?),
            "--asset-mode" => asset_modes = val()?.split(',').map(parse_asset_mode).collect::<Result<_, _>>()?,
            "--backends" => backends = parse_backends(&val()?)?,
            "--onednn-max-isa" => {
                onednn_isas = val()?.split(',').map(parse_onednn_cap).collect::<Result<_, _>>()?;
            }
            "--profile" => profile = val()?,
            "--pred" => pred = val()?,
            "--warmup" => warmup_opt = Some(val()?.parse().map_err(|_| "bad --warmup".to_string())?),
            "--runs" => runs_opt = Some(val()?.parse().map_err(|_| "bad --runs".to_string())?),
            "--out-dir" => out_dir = PathBuf::from(val()?),
            "--skip-micro" => skip_micro = true,
            "--skip-replay" => skip_replay = true,
            other => return Err(format!("unknown matrix option: {other}")),
        }
    }

    if !upstream_exes.is_empty() && pred != "off" && !(shuangpin && pred == "on") {
        return Err("--upstream-exe supports --pred off or --shuangpin --pred on".into());
    }
    if base_data.is_some() && (base_exe.is_none() || skip_replay) {
        return Err("--base-data requires --base-exe with replay enabled".into());
    }

    let (def_runs, def_sentences, def_m_list, all_isas) = match suite.as_str() {
        "quick" => (2usize, 24usize, "1,8,32", false),
        "auto" => (3usize, 100usize, "1,4,8,16,32,64", false),
        "full" => (3usize, 100usize, "1,4,8,16,32,64", true),
        "isa" => (3usize, 24usize, "1,4,7,8,9,10,11,16,32,33,64,65", true),
        other => return Err(format!("invalid --suite {other:?} (expected quick|auto|full|isa)")),
    };
    let warmup = warmup_opt.unwrap_or(1);
    let runs = runs_opt.unwrap_or(def_runs);
    if runs == 0 {
        return Err("--runs must be >= 1".into());
    }
    if skip_micro && skip_replay {
        return Err("cannot skip both micro and replay measurements".into());
    }
    let sentences_opt = sentences_opt.unwrap_or(Some(def_sentences));
    let sentences = sentences_opt.map_or_else(|| "all".to_string(), |n| n.to_string());
    let threads_list: Vec<usize> = threads_arg
        .as_deref()
        .unwrap_or("1,2")
        .split(',')
        .map(|s| parse_threads(s).map(threads_count))
        .collect::<Result<Vec<_>, _>>()?;

    let host = HostInfo::detect();
    let affinities = affinities_arg
        .as_deref()
        .unwrap_or("auto")
        .split(',')
        .map(AffinitySpec::parse)
        .collect::<Result<Vec<_>, _>>()?;
    unique("--threads", &threads_list)?;
    unique("--affinity", &affinities)?;
    unique("--asset-mode", &asset_modes)?;
    unique("--onednn-max-isa", &onednn_isas)?;
    for &affinity in &affinities {
        for &threads in &threads_list {
            affinity.resolve_mask(&host, threads)?;
        }
    }

    if datasets.is_empty() {
        datasets.push(default_dataset(&data_root));
    }
    unique("--upstream-exe", &upstream_exes)?;
    if let Some(base) = &base_data {
        bopomola_engine::script::check_replay_inputs(&data_root, base)?;
    }

    let dll_path = dll_path.unwrap_or_else(|| default_dll_path(&data_root));
    let has_dll = dll_path.is_file();
    let cands = if all_isas {
        enumerate_candidates(&host, has_dll)
            .into_iter()
            .filter(|c| backends.iter().any(|b| b.as_str() == c.backend))
            .collect()
    } else {
        enumerate_backend_candidates(&host, has_dll, &backends)
    };
    let supported: Vec<_> = cands.iter().filter(|c| c.supported).collect();
    for cand in cands.iter().filter(|c| !c.supported) {
        eprintln!("[matrix] SKIP {}/{}: {}", cand.backend, cand.isa.as_str(), cand.reason.unwrap_or("unsupported"));
    }

    let runs_dir = out_dir.join("runs");
    let refs_dir = out_dir.join("refs");
    let int8_cache = cache_dir.unwrap_or_else(|| out_dir.join("cache"));
    fs::create_dir_all(&runs_dir).map_err(|e| format!("mkdir {}: {e}", runs_dir.display()))?;
    fs::create_dir_all(&refs_dir).map_err(|e| format!("mkdir {}: {e}", refs_dir.display()))?;
    fs::create_dir_all(&int8_cache).map_err(|e| format!("mkdir {}: {e}", int8_cache.display()))?;

    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut micro_docs = JsonArr::new();
    let mut replay_docs = JsonArr::new();
    let mut failures = Failures(JsonArr::new());
    if supported.is_empty() {
        failures.push("matrix", "no supported backend/ISA candidates found");
    }

    // Building the cache inside a cell would count towards its load time and peak memory.
    if let Some(cand) = supported.iter().find(|c| c.backend == "int8") {
        eprintln!("[matrix] preparing the int8 cache");
        let request = BackendKind::Int8.to_request(&dll_path, Some(&int8_cache));
        if let Err(err) =
            Assets::load_with_bench_options(&data_root, asset_modes[0], request, cand.isa, RerankThreads::Single)
        {
            failures.push("int8_cache", &err.to_string());
        }
    }

    if !skip_micro {
        for &aff in &affinities {
            for (&th, mode_str) in
                threads_list.iter().flat_map(|th| asset_modes.iter().map(move |&m| (th, asset_mode_str(m))))
            {
                for cand in &supported {
                    let isa_variants: Vec<Option<String>> =
                        if cand.backend == "onednn" { onednn_isas.clone() } else { vec![None] };
                    for od_isa in isa_variants {
                        let od_tag = od_isa.as_deref().unwrap_or("default");
                        let tag = format!(
                            "micro_{}_{}_{}_{}_{}t_{}",
                            cand.backend,
                            sanitize_tag(cand.isa.as_str()),
                            sanitize_tag(od_tag),
                            sanitize_tag(mode_str),
                            th,
                            sanitize_tag(&aff.label())
                        );
                        let out_file = runs_dir.join(format!("{tag}.json"));
                        let sub_args = vec![
                            "micro".to_string(),
                            "--data".to_string(),
                            data_root.to_string_lossy().into_owned(),
                            "--dll".to_string(),
                            dll_path.to_string_lossy().into_owned(),
                            "--cache-dir".to_string(),
                            int8_cache.to_string_lossy().into_owned(),
                            "--backend".to_string(),
                            cand.backend.to_string(),
                            "--isa".to_string(),
                            cand.isa.as_str().to_string(),
                            "--threads".to_string(),
                            th.to_string(),
                            "--asset-mode".to_string(),
                            mode_str.to_string(),
                            "--affinity".to_string(),
                            aff.label(),
                            "--m-list".to_string(),
                            def_m_list.to_string(),
                            "--warmup".to_string(),
                            warmup.to_string(),
                            "--runs".to_string(),
                            runs.to_string(),
                            "--out".to_string(),
                            out_file.to_string_lossy().into_owned(),
                        ];
                        eprintln!("[matrix] {tag}");
                        let result = run_child(&exe, &sub_args, od_isa.as_deref())
                            .and_then(|()| fs::read_to_string(&out_file).map_err(|e| format!("read {tag}: {e}")));
                        match result {
                            Ok(text) => micro_docs.push_raw(text.trim().to_string()),
                            Err(err) => failures.push(&tag, &err),
                        }
                    }
                }
            }
        }
    }

    if !skip_replay && !supported.is_empty() {
        'dataset: for (ds_idx, ds) in datasets.iter().enumerate() {
            let ref_file = refs_dir.join(format!("ref_{ds_idx}.bin")).to_string_lossy().into_owned();
            let replay_args = |root: &Path, options: &[(&str, &str)], out: &Path| {
                let out = out.to_string_lossy();
                let data = root.to_string_lossy();
                let dll = dll_path.to_string_lossy();
                let cache = int8_cache.to_string_lossy();
                let mut args = vec!["replay".to_string()];
                if shuangpin {
                    args.push("--shuangpin".into());
                }
                let common = [
                    ("--data", &*data),
                    ("--dll", &*dll),
                    ("--cache-dir", &*cache),
                    ("--dataset", ds),
                    ("--sentences", &sentences),
                    ("--rerank", &rerank),
                    ("--profile", &profile),
                    ("--pred", &pred),
                    ("--out", &*out),
                ];
                let variants = variants.as_deref().map(|v| ("--variants", v));
                for (name, value) in common.into_iter().chain(variants).chain(options.iter().copied()) {
                    args.extend([name.to_string(), value.to_string()]);
                }
                args
            };

            let mut builds = Vec::new();
            if let Some(base) = &base_exe {
                builds.push((base, "_base", base_data.as_ref().unwrap_or(&data_root)));
            }
            builds.push((&exe, "", &data_root));
            let mut specs = Vec::new();
            for &aff in &affinities {
                for &th in &threads_list {
                    for &mode in &asset_modes {
                        for &cand in &supported {
                            let isa_variants: Vec<Option<String>> =
                                if cand.backend == "onednn" { onednn_isas.clone() } else { vec![None] };
                            for od_isa in isa_variants {
                                let mode = asset_mode_str(mode);
                                specs.extend(builds.iter().map(|&build| (build, aff, th, mode, cand, od_isa.clone())));
                            }
                        }
                    }
                }
            }

            // The first plain 1T cell also writes the reference snapshot, so it starts and is checked first.
            let ref_spec = specs.iter().position(|(_, _, th, _, cand, _)| *th == 1 && cand.backend == "plain");
            if let Some(idx) = ref_spec {
                specs[..=idx].rotate_right(1);
            } else {
                let ref_out = runs_dir.join(format!("ref_{ds_idx}_plain.json"));
                let options = [("--warmup", "0"), ("--runs", "0"), ("--dump-ll", ref_file.as_str())];
                eprintln!("[matrix] generating verify-only reference LL for dataset #{ds_idx} ({ds})");
                if let Err(err) = run_child(&exe, &replay_args(&data_root, &options, &ref_out), None) {
                    failures.push(&format!("ref_{ds_idx}_plain"), &err);
                    continue;
                }
            }

            let mut cells = Vec::new();
            let mut reference_tag = None;
            for (idx, ((binary, suffix, root), aff, th, mode, cand, od_isa)) in specs.iter().enumerate() {
                let is_ref = ref_spec.is_some() && idx == 0;
                let od_tag = od_isa.as_deref().unwrap_or("default");
                let tag = format!(
                    "replay_ds{ds_idx}_{}_{}_{}_{}_{}t_{}{}",
                    cand.backend,
                    sanitize_tag(cand.isa.as_str()),
                    sanitize_tag(od_tag),
                    sanitize_tag(mode),
                    th,
                    sanitize_tag(&aff.label()),
                    suffix
                );
                let out_file = runs_dir.join(format!("{tag}.json"));
                if is_ref {
                    reference_tag = Some(tag.clone());
                }
                let options = [
                    ("--backend", cand.backend),
                    ("--isa", cand.isa.as_str()),
                    ("--threads", &th.to_string()),
                    ("--asset-mode", mode),
                    ("--affinity", &aff.label()),
                    ("--warmup", &warmup.to_string()),
                    ("--runs", &runs.to_string()),
                    (if is_ref { "--dump-ll" } else { "--ref-ll" }, &ref_file),
                ];
                let mut args = replay_args(root, &options, &out_file);
                args.push("--stepped".into());
                eprintln!("[matrix] warming {tag}");
                match Cell::start(binary, tag.clone(), out_file, &args, od_isa.as_deref()) {
                    Ok(cell) => cells.push(cell),
                    Err(err) if is_ref => {
                        failures.push(&tag, &err);
                        continue 'dataset;
                    }
                    Err(err) => failures.push(&tag, &err),
                }
            }

            // Upstream has one backend and its host always uses one thread. A mode given twice measures the noise.
            for (version, exe) in upstream_exes.iter().enumerate() {
                let root = exe.parent().ok_or("upstream executable has no parent")?.to_string_lossy();
                for (idx, &mode) in upstream_modes.iter().enumerate() {
                    for aff in &affinities {
                        let mode = asset_mode_str(mode);
                        let tag = format!(
                            "replay_ds{ds_idx}_upstream{version}_{idx}_{mode}_1t_{}",
                            sanitize_tag(&aff.label())
                        );
                        let out_file = runs_dir.join(format!("{tag}.json"));
                        let out = out_file.to_string_lossy();
                        let mut args = vec!["--stepped".to_string()];
                        if shuangpin {
                            args.extend(["--shuangpin".into(), "--pred".into(), pred.clone()]);
                        }
                        let options = [
                            ("--data", root.as_ref()),
                            ("--dataset", ds.as_str()),
                            ("--sentences", &sentences),
                            ("--rerank", &rerank),
                            ("--profile", &profile),
                            ("--asset-mode", mode),
                            ("--affinity", &aff.label()),
                            ("--warmup", &warmup.to_string()),
                            ("--runs", &runs.to_string()),
                            ("--out", &*out),
                        ];
                        let variants = variants.as_deref().map(|v| ("--variants", v));
                        for (name, value) in options.into_iter().chain(variants) {
                            args.extend([name.to_string(), value.to_string()]);
                        }
                        eprintln!("[matrix] warming {tag}");
                        match Cell::start(exe, tag.clone(), out_file.clone(), &args, None) {
                            Ok(cell) => cells.push(cell),
                            Err(err) => failures.push(&tag, &err),
                        }
                    }
                }
            }

            for round in 0..runs {
                eprintln!("[matrix] pass {}/{runs} of {} cells", round + 1, cells.len());
                let mut turns = std::mem::take(&mut cells);
                if round % 2 == 1 {
                    turns.reverse();
                }
                for cell in turns {
                    let tag = cell.tag.clone();
                    match cell.pass() {
                        Ok(cell) => cells.push(cell),
                        Err(err) => {
                            failures.push(&tag, &err);
                            if reference_tag.as_ref() == Some(&tag) {
                                continue 'dataset;
                            }
                        }
                    }
                }
                if round % 2 == 1 {
                    cells.reverse();
                }
            }

            eprintln!("[matrix] checking results against the reference");
            for cell in cells {
                let tag = cell.tag.clone();
                match cell.finish() {
                    Ok(text) => replay_docs.push_raw(text.trim().to_string()),
                    Err(err) => {
                        failures.push(&tag, &err);
                        if reference_tag.as_ref() == Some(&tag) {
                            continue 'dataset;
                        }
                    }
                }
            }
        }
    }

    let artifacts = JsonObj::new()
        .opt_str("tinylm_sha256", file_sha256_opt(&data_root.join("data/lm/tinylm.sjtl")).as_deref())
        .opt_str("bigram_sha256", file_sha256_opt(&data_root.join("data/lm/bigram.sjlm")).as_deref())
        .opt_str("dnnl_sha256", has_dll.then(|| file_sha256_opt(&dll_path)).flatten().as_deref());

    if micro_docs.is_empty() && replay_docs.is_empty() && failures.0.is_empty() {
        failures.push("matrix", "no measurements completed");
    }
    let failed = !failures.0.is_empty();
    let bundle = JsonObj::new()
        .u64("schema_version", SCHEMA_VERSION)
        .str("kind", "bundle")
        .str("suite", &suite)
        .str("asset_mode", &asset_modes.iter().map(|&m| asset_mode_str(m)).collect::<Vec<_>>().join(","))
        .str("sentences", &sentences)
        .str("rerank_mode", &rerank)
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .arr("candidates", candidates_to_json(&cands))
        .arr("micro_runs", micro_docs)
        .arr("replay_runs", replay_docs)
        .arr("failures", failures.0)
        .finish();

    let bundle_path = out_dir.join(format!("{}-bundle.json", host.cpu_slug()));
    write_json_output(Some(&bundle_path), &bundle)?;
    eprintln!("[matrix] wrote bundle: {}", bundle_path.display());
    if failed {
        return Err("matrix incomplete; see failures in the bundle".into());
    }
    Ok(())
}
