use crate::cpu::{AffinitySpec, HostInfo, candidates_to_json, enumerate_candidates};
use crate::json::{JsonArr, JsonObj};
use crate::{SCHEMA_VERSION, default_data_root, default_dll_path, file_sha256_opt, write_json_output};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn spawn_child(exe: &Path, sub_args: &[String], onednn_max_isa: Option<&str>) -> Result<(), String> {
    let mut cmd = Command::new(exe);
    cmd.args(sub_args);
    if let Some(isa) = onednn_max_isa {
        cmd.env("ONEDNN_MAX_CPU_ISA", isa);
    } else {
        cmd.env_remove("ONEDNN_MAX_CPU_ISA");
    }
    let out = cmd.output().map_err(|e| format!("spawn {}: {e}", exe.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("exit {}: {}", out.status, stderr.trim()));
    }
    Ok(())
}

fn sanitize_tag(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c.to_ascii_lowercase() } else { '_' })
        .collect()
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
    let mut modes_arg: Option<String> = None;
    let mut onednn_isas: Vec<Option<String>> = vec![None];
    let mut profile = "chat".to_string();
    let mut pred = "off".to_string();
    let mut warmup_opt: Option<usize> = None;
    let mut runs_opt: Option<usize> = None;
    let mut out_dir = PathBuf::from("build/bench-results");
    let mut skip_micro = false;
    let mut skip_replay = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--suite" => suite = val()?,
            "--data" => data_root = PathBuf::from(val()?),
            "--dll" => dll_path = Some(PathBuf::from(val()?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val()?)),
            "--dataset" => datasets.push(val()?),
            "--variants" => variants = Some(val()?),
            "--affinity" => affinities_arg = Some(val()?),
            "--threads" => threads_arg = Some(val()?),
            "--asset-modes" => modes_arg = Some(val()?),
            "--onednn-max-isa" => {
                onednn_isas = val()?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| if s.eq_ignore_ascii_case("default") { None } else { Some(s.to_string()) })
                    .collect();
                if onednn_isas.is_empty() {
                    onednn_isas.push(None);
                }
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

    let (def_warmup, def_runs, def_modes, def_m_list) = match suite.as_str() {
        "quick" => (1usize, 2usize, "speed", "1,8,32"),
        "full" => (1usize, 3usize, "speed,memory", "1,4,7,8,9,10,11,16,32,33,64,65"),
        other => return Err(format!("invalid --suite {other:?} (expected quick|full)")),
    };
    let warmup = warmup_opt.unwrap_or(def_warmup);
    let runs = runs_opt.unwrap_or(def_runs);
    let modes: Vec<String> =
        modes_arg.as_deref().unwrap_or(def_modes).split(',').filter(|s| !s.is_empty()).map(String::from).collect();
    let threads_list: Vec<usize> = threads_arg
        .as_deref()
        .unwrap_or("1,2")
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("bad thread count: {s}")))
        .collect::<Result<Vec<_>, _>>()?;

    let host = HostInfo::detect();
    let affinities = affinities_arg
        .as_deref()
        .unwrap_or("auto")
        .split(',')
        .map(AffinitySpec::parse)
        .collect::<Result<Vec<_>, _>>()?;
    for &affinity in &affinities {
        for &threads in &threads_list {
            affinity.resolve_mask(&host, threads)?;
        }
    }

    if datasets.is_empty() {
        let dev302 = data_root.join("eval/bench/suite-v1/dev302.txt");
        if dev302.is_file() {
            datasets.push(dev302.to_string_lossy().into_owned());
        } else {
            datasets.push("builtin-synth".to_string());
        }
    }

    let dll_path = dll_path.unwrap_or_else(|| default_dll_path(&data_root));
    let has_dll = dll_path.is_file();
    let cands = enumerate_candidates(&host, has_dll);
    let supported: Vec<_> = cands.iter().filter(|c| c.supported).collect();
    if supported.is_empty() {
        return Err("no supported backend/ISA candidates found".into());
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
    let mut failures = JsonArr::new();

    if !skip_micro {
        for &aff in &affinities {
            for &th in &threads_list {
                for cand in &supported {
                    let isa_variants: Vec<Option<String>> =
                        if cand.backend == "onednn" { onednn_isas.clone() } else { vec![None] };
                    for od_isa in isa_variants {
                        let od_tag = od_isa.as_deref().unwrap_or("default");
                        let tag = format!(
                            "micro_{}_{}_{}_{}t_{}",
                            cand.backend,
                            sanitize_tag(cand.isa.as_str()),
                            sanitize_tag(od_tag),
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
                            "speed".to_string(),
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
                        match spawn_child(&exe, &sub_args, od_isa.as_deref()) {
                            Ok(()) => {
                                let text = fs::read_to_string(&out_file).map_err(|e| format!("read {tag}: {e}"))?;
                                micro_docs.push_raw(text.trim().to_string());
                            }
                            Err(err) => {
                                eprintln!("  FAILED {tag}: {err}");
                                failures.push_obj(JsonObj::new().str("tag", &tag).str("error", &err));
                            }
                        }
                    }
                }
            }
        }
    }

    if !skip_replay {
        for (ds_idx, ds) in datasets.iter().enumerate() {
            let ref_file = refs_dir.join(format!("ref_{ds_idx}.bin"));
            let ref_out = runs_dir.join(format!("ref_{ds_idx}_plain.json"));
            let mut ref_args = vec![
                "replay".to_string(),
                "--data".to_string(),
                data_root.to_string_lossy().into_owned(),
                "--dll".to_string(),
                dll_path.to_string_lossy().into_owned(),
                "--dataset".to_string(),
                ds.clone(),
                "--profile".to_string(),
                profile.clone(),
                "--pred".to_string(),
                pred.clone(),
                "--backend".to_string(),
                "plain".to_string(),
                "--isa".to_string(),
                "auto".to_string(),
                "--threads".to_string(),
                "1".to_string(),
                "--asset-mode".to_string(),
                "speed".to_string(),
                "--affinity".to_string(),
                "auto".to_string(),
                "--warmup".to_string(),
                "0".to_string(),
                "--runs".to_string(),
                "1".to_string(),
                "--dump-ll".to_string(),
                ref_file.to_string_lossy().into_owned(),
                "--out".to_string(),
                ref_out.to_string_lossy().into_owned(),
            ];
            if let Some(variants) = &variants {
                ref_args.extend(["--variants".to_string(), variants.clone()]);
            }
            eprintln!("[matrix] generating reference LL for dataset #{ds_idx} ({ds})");
            spawn_child(&exe, &ref_args, None)?;

            for &aff in &affinities {
                for mode in &modes {
                    for &th in &threads_list {
                        for cand in &supported {
                            let isa_variants: Vec<Option<String>> =
                                if cand.backend == "onednn" { onednn_isas.clone() } else { vec![None] };
                            for od_isa in isa_variants {
                                let od_tag = od_isa.as_deref().unwrap_or("default");
                                let tag = format!(
                                    "replay_ds{ds_idx}_{}_{}_{}_{}_{}t_{}",
                                    cand.backend,
                                    sanitize_tag(cand.isa.as_str()),
                                    sanitize_tag(od_tag),
                                    sanitize_tag(mode),
                                    th,
                                    sanitize_tag(&aff.label())
                                );
                                let out_file = runs_dir.join(format!("{tag}.json"));
                                let mut sub_args = vec![
                                    "replay".to_string(),
                                    "--data".to_string(),
                                    data_root.to_string_lossy().into_owned(),
                                    "--dll".to_string(),
                                    dll_path.to_string_lossy().into_owned(),
                                    "--cache-dir".to_string(),
                                    int8_cache.to_string_lossy().into_owned(),
                                    "--dataset".to_string(),
                                    ds.clone(),
                                    "--profile".to_string(),
                                    profile.clone(),
                                    "--pred".to_string(),
                                    pred.clone(),
                                    "--backend".to_string(),
                                    cand.backend.to_string(),
                                    "--isa".to_string(),
                                    cand.isa.as_str().to_string(),
                                    "--threads".to_string(),
                                    th.to_string(),
                                    "--asset-mode".to_string(),
                                    mode.clone(),
                                    "--affinity".to_string(),
                                    aff.label(),
                                    "--warmup".to_string(),
                                    warmup.to_string(),
                                    "--runs".to_string(),
                                    runs.to_string(),
                                    "--ref-ll".to_string(),
                                    ref_file.to_string_lossy().into_owned(),
                                    "--out".to_string(),
                                    out_file.to_string_lossy().into_owned(),
                                ];
                                if let Some(variants) = &variants {
                                    sub_args.extend(["--variants".to_string(), variants.clone()]);
                                }
                                eprintln!("[matrix] {tag}");
                                match spawn_child(&exe, &sub_args, od_isa.as_deref()) {
                                    Ok(()) => {
                                        let text =
                                            fs::read_to_string(&out_file).map_err(|e| format!("read {tag}: {e}"))?;
                                        replay_docs.push_raw(text.trim().to_string());
                                    }
                                    Err(err) => {
                                        eprintln!("  FAILED {tag}: {err}");
                                        failures.push_obj(JsonObj::new().str("tag", &tag).str("error", &err));
                                    }
                                }
                            }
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

    let bundle = JsonObj::new()
        .u64("schema_version", SCHEMA_VERSION)
        .str("kind", "bundle")
        .str("suite", &suite)
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .arr("candidates", candidates_to_json(&cands))
        .arr("micro_runs", micro_docs)
        .arr("replay_runs", replay_docs)
        .arr("failures", failures)
        .finish();

    let bundle_path = out_dir.join(format!("{}-bundle.json", host.cpu_slug()));
    write_json_output(Some(&bundle_path), &bundle)?;
    eprintln!("[matrix] wrote bundle: {}", bundle_path.display());
    Ok(())
}
