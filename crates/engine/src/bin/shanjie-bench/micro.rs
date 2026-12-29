use crate::cpu::{AffinitySpec, HostInfo, configure_process, sample_mem};
use crate::json::{JsonArr, JsonObj};
use crate::{
    BackendKind, SCHEMA_VERSION, asset_mode_str, cv_pct, default_data_root, default_dll_path, median_f64,
    parse_asset_mode, parse_isa, parse_threads, threads_count, write_json_output,
};
use bopomola_engine::engine::AssetMode;
use bopomola_engine::script::{bench_data_sha256, bench_file_sha256};
use bopomola_engine::tinylm::{BenchScratch, IsaOverride, LinearOp, RerankThreads, TinyLm};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

struct XorShift64(u64);

impl XorShift64 {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32 / ((1u64 << 24) as f32)) - 0.5
    }

    fn fill(&mut self, buf: &mut [f32]) {
        for v in buf.iter_mut() {
            *v = self.next_f32();
        }
    }
}

struct CaseStats {
    op: String,
    m: usize,
    k: usize,
    n: usize,
    inner_iters: usize,
    run_us: Vec<f64>,
    median_us: f64,
    min_us: f64,
    max_us: f64,
    cv_pct: f64,
    gflops: f64,
    logical_gweights_s: Option<f64>,
}

impl CaseStats {
    fn to_json(&self) -> JsonObj {
        let mut arr = JsonArr::new();
        for &v in &self.run_us {
            arr.push_f64(v);
        }
        let case = JsonObj::new()
            .str("op", &self.op)
            .usize("m", self.m)
            .usize("k", self.k)
            .usize("n", self.n)
            .usize("inner_iters", self.inner_iters)
            .arr("run_us", arr)
            .f64("median_us", self.median_us)
            .f64("min_us", self.min_us)
            .f64("max_us", self.max_us)
            .f64("cv_pct", self.cv_pct)
            .f64("gflops", self.gflops);
        match self.logical_gweights_s {
            Some(rate) => case.f64("logical_gweights_s", rate),
            None => case.raw("logical_gweights_s", "null".into()),
        }
    }
}

fn measure_case(
    op: &str,
    (m, k, n): (usize, usize, usize),
    logical_weights: Option<usize>,
    flops: f64,
    warmup: usize,
    runs: usize,
    mut f: impl FnMut() -> Result<(), String>,
) -> Result<CaseStats, String> {
    for _ in 0..warmup {
        f()?;
    }
    let cal_t0 = Instant::now();
    f()?;
    let one_us = cal_t0.elapsed().as_secs_f64() * 1e6;
    // Target >= 12 ms per measured sample while capping inner loop count for fast ops.
    let inner_iters = if one_us <= 0.0 { 64 } else { ((12_000.0 / one_us).ceil() as usize).clamp(1, 256) };

    let mut run_us = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        for _ in 0..inner_iters {
            f()?;
        }
        let dt_us = (t0.elapsed().as_secs_f64() * 1e6) / (inner_iters as f64);
        run_us.push(dt_us);
    }

    let median_us = median_f64(&run_us);
    let min_us = run_us.iter().copied().fold(f64::INFINITY, f64::min);
    let max_us = run_us.iter().copied().fold(0.0f64, f64::max);
    let cv = cv_pct(&run_us);
    if median_us <= 0.0 {
        return Err(format!("no measurable duration for {op}"));
    }
    let gflops = flops / (median_us * 1e3);
    let logical_gweights_s = logical_weights.map(|count| count as f64 / (median_us * 1e3));

    Ok(CaseStats {
        op: op.to_string(),
        m,
        k,
        n,
        inner_iters,
        run_us,
        median_us,
        min_us,
        max_us,
        cv_pct: cv,
        gflops,
        logical_gweights_s,
    })
}

pub(crate) fn run_micro(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut model_path = None;
    let mut dll_path = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut backend = BackendKind::Plain;
    let mut isa = IsaOverride::Auto;
    let mut threads = RerankThreads::Single;
    let mut asset_mode = AssetMode::SpeedFirst;
    let mut affinity = AffinitySpec::Auto;
    let mut warmup = 2usize;
    let mut runs = 5usize;
    let mut m_list: Vec<usize> = vec![1, 4, 8, 16, 32, 64];
    let mut out_path: Option<PathBuf> = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--data" => data_root = PathBuf::from(val()?),
            "--model" => model_path = Some(PathBuf::from(val()?)),
            "--dll" => dll_path = Some(PathBuf::from(val()?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val()?)),
            "--backend" => backend = BackendKind::parse(&val()?)?,
            "--isa" => isa = parse_isa(&val()?)?,
            "--threads" => threads = parse_threads(&val()?)?,
            "--asset-mode" => asset_mode = parse_asset_mode(&val()?)?,
            "--affinity" => affinity = AffinitySpec::parse(&val()?)?,
            "--warmup" => warmup = val()?.parse().map_err(|_| "bad --warmup".to_string())?,
            "--runs" => runs = val()?.parse().map_err(|_| "bad --runs".to_string())?,
            "--m-list" => {
                let raw = val()?;
                m_list = raw
                    .split(',')
                    .map(|s| s.parse::<usize>().map_err(|_| format!("bad m in --m-list: {s}")))
                    .collect::<Result<Vec<_>, _>>()?;
                if m_list.contains(&0) {
                    return Err("--m-list values must be positive".into());
                }
            }
            "--out" => out_path = Some(PathBuf::from(val()?)),
            other => return Err(format!("unknown micro option: {other}")),
        }
    }

    if runs == 0 {
        return Err("--runs must be >= 1".into());
    }

    let default_model = data_root.join("data/lm/tinylm.sjtl");
    let model_path = model_path.as_deref().unwrap_or(&default_model);
    let dll_path = dll_path.unwrap_or_else(|| default_dll_path(&data_root));
    let onednn_max_isa = backend.onednn_max_isa()?;
    let host = HostInfo::detect();
    let applied_aff = configure_process(&host, affinity, threads_count(threads))?;

    let t_load = Instant::now();
    let request = backend.to_request(&dll_path, cache_dir.as_deref());
    let model = TinyLm::load_standalone_bench(model_path, asset_mode, request, isa, threads)
        .map_err(|e| format!("load tinylm failed for {}/{}: {e}", backend.as_str(), isa.as_str()))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    if model.rerank_threads() != Some(threads) {
        return Err("requested rerank thread count is unavailable".into());
    }
    let mem_after_load = sample_mem();

    let dims = model.bench_dims();
    let max_m = m_list.iter().copied().max().unwrap_or(1);
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    let mut bench_scratch = BenchScratch::new();

    let mut cases = Vec::new();
    for op in [LinearOp::Qkv, LinearOp::Fc1, LinearOp::Fc2] {
        let (k, n) = model.bench_linear_shape(0, op).map_err(|e| format!("shape: {e}"))?;
        let mut a = vec![0.0f32; max_m * k];
        let mut c = vec![0.0f32; max_m * n];
        rng.fill(&mut a);
        for &m in &m_list {
            let a_slice = &a[..m * k];
            let c_slice = &mut c[..m * n];
            let stats = measure_case(
                op.as_str(),
                (m, k, n),
                Some(k * n),
                2.0 * (m as f64) * (k as f64) * (n as f64),
                warmup,
                runs,
                || {
                    c_slice.fill(0.0);
                    model.bench_linear(0, op, m, a_slice, c_slice, &mut bench_scratch).map_err(|e| e.to_string())?;
                    black_box(c_slice.first().copied());
                    Ok(())
                },
            )?;
            cases.push(stats);
        }
    }

    {
        let (k, n) = (dims.d, dims.v);
        let mut a = vec![0.0f32; max_m * k];
        let mut c = vec![0.0f32; max_m * n];
        rng.fill(&mut a);
        for &m in &m_list {
            let a_slice = &a[..m * k];
            let c_slice = &mut c[..m * n];
            let stats = measure_case(
                "logits",
                (m, k, n),
                Some(k * n),
                2.0 * (m as f64) * (k as f64) * (n as f64),
                warmup,
                runs,
                || {
                    model.bench_logits(m, a_slice, c_slice, &mut bench_scratch).map_err(|e| e.to_string())?;
                    black_box(c_slice.first().copied());
                    Ok(())
                },
            )?;
            cases.push(stats);
        }
    }

    if backend != BackendKind::Int8 {
        let (k, n) = model.bench_linear_shape(0, LinearOp::Fc1).map_err(|e| format!("shape: {e}"))?;
        let rows = 128.min(k);
        let mut out = vec![0.0f32; rows * n];
        let stats = measure_case("restore_fc1", (1, rows, n), Some(rows * n), (rows * n) as f64, warmup, runs, || {
            model.bench_restore(0, LinearOp::Fc1, rows, &mut out).map_err(|e| e.to_string())?;
            black_box(out.first().copied());
            Ok(())
        })?;
        cases.push(stats);
    }

    // GELU over m x 4d for representative rerank widths.
    {
        let width = dims.d * 4;
        for &m in &[8usize, 32usize] {
            let len = m * width;
            let mut src = vec![0.0f32; len];
            rng.fill(&mut src);
            let mut x = vec![0.0f32; len];
            let mut u = vec![0.0f32; len];
            let mut t = vec![0.0f32; len];
            let stats = measure_case("gelu", (m, width, width), None, (len as f64) * 8.0, warmup, runs, || {
                x.copy_from_slice(&src);
                model.bench_gelu(&mut x, &mut u, &mut t);
                black_box(x.first().copied());
                Ok(())
            })?;
            cases.push(stats);
        }
    }

    let mem_peak = sample_mem();
    model.trim_memory();
    let mem_after_trim = sample_mem();

    let mut cases_arr = JsonArr::new();
    for c in &cases {
        cases_arr.push_obj(c.to_json());
    }

    let model_sha256 = bench_file_sha256(model_path)?;
    let data_sha256 =
        if model_path == default_model.as_path() { bench_data_sha256(&data_root)? } else { model_sha256.clone() };
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let artifacts = JsonObj::new()
        .str("build_sha256", &bench_file_sha256(&exe)?)
        .str("data_sha256", &data_sha256)
        .str("tinylm_sha256", &model_sha256)
        .opt_str("dnnl_sha256", backend.dll_sha256(&dll_path)?.as_deref())
        .usize("d", dims.d)
        .usize("v", dims.v)
        .usize("ctx", dims.ctx)
        .usize("n_layers", dims.n_layers);

    let config = JsonObj::new()
        .str("backend", backend.as_str())
        .str("requested_isa", isa.as_str())
        .str("active_isa", model.active_isa_name())
        .opt_str("onednn_max_isa", onednn_max_isa.as_deref())
        .usize("threads", threads_count(threads))
        .str("asset_mode", asset_mode_str(asset_mode))
        .obj("affinity", applied_aff.to_json())
        .usize("warmup_runs", warmup)
        .usize("measured_runs", runs);

    let metrics = JsonObj::new()
        .f64("load_ms", load_ms)
        .obj("mem_after_load", mem_after_load.to_json())
        .obj("mem_peak", mem_peak.to_json())
        .obj("mem_after_trim", mem_after_trim.to_json())
        .arr("cases", cases_arr);

    let doc = JsonObj::new()
        .u64("schema_version", SCHEMA_VERSION)
        .str("kind", "micro")
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .obj("config", config)
        .obj("metrics", metrics)
        .finish();

    write_json_output(out_path.as_deref(), &doc)
}
