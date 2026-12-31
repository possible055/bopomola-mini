mod cpu;
mod json;
mod matrix;
mod measure;
mod micro;
mod replay;

use bopomola_engine::engine::AssetMode;
use bopomola_engine::tinylm::{InferenceBackend, IsaOverride, RerankThreads};
use measure::{cv_pct, file_sha256_opt, median_f64, write_json_output};
use std::path::{Path, PathBuf};

pub(crate) const SCHEMA_VERSION: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BackendKind {
    Plain,
    OneDnn,
    Int8,
}

impl BackendKind {
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        match s {
            "plain" | "rust" => Ok(Self::Plain),
            "onednn" => Ok(Self::OneDnn),
            "int8" => Ok(Self::Int8),
            _ => Err(format!("invalid --backend {s:?} (expected plain|onednn|int8)")),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::OneDnn => "onednn",
            Self::Int8 => "int8",
        }
    }

    pub(crate) fn to_request<'a>(self, dll: &'a Path, cache_dir: Option<&'a Path>) -> InferenceBackend<'a> {
        match self {
            Self::Plain => InferenceBackend::Rust,
            Self::OneDnn => InferenceBackend::OneDnn(dll),
            Self::Int8 => InferenceBackend::Int8 { cache_dir, fallback_dll: dll },
        }
    }

    fn onednn_max_isa(self) -> Result<Option<String>, String> {
        if self == Self::OneDnn {
            for name in ["ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"] {
                if let Some(value) = std::env::var_os(name).filter(|v| !v.is_empty()) {
                    return parse_onednn_cap(value.to_str().ok_or_else(|| format!("invalid {name}"))?);
                }
            }
        }
        Ok(None)
    }

    fn dll_sha256(self, dll: &Path) -> Result<Option<String>, String> {
        (self == Self::OneDnn).then(|| bopomola_engine::script::bench_file_sha256(dll)).transpose()
    }
}

fn parse_onednn_cap(value: &str) -> Result<Option<String>, String> {
    let cap = value.to_ascii_uppercase();
    match cap.as_str() {
        "DEFAULT" => Ok(None),
        "AVX2"
        | "AVX2_VNNI"
        | "AVX2_VNNI_2"
        | "AVX512_CORE"
        | "AVX512_CORE_VNNI"
        | "AVX512_CORE_BF16"
        | "AVX512_CORE_FP16"
        | "AVX512_CORE_AMX"
        | "AVX512_CORE_AMX_FP16"
        | "AVX10_1_512"
        | "AVX10_1_512_AMX"
        | "AVX10_1_512_AMX_FP16"
        | "AVX10_2"
        | "AVX10_2_512"
        | "AVX10_2_AMX_2"
        | "AVX10_2_512_AMX_2"
        | "AVX10_2_ACE" => Ok(Some(cap)),
        _ => Err(format!("unsupported oneDNN ISA cap {value:?} (use default or e.g. AVX2, AVX512_CORE)")),
    }
}

pub(crate) fn parse_backends(s: &str) -> Result<Vec<BackendKind>, String> {
    let mut out = Vec::new();
    for item in s.split(',').filter(|part| !part.is_empty()) {
        let kind = BackendKind::parse(item)?;
        if !out.contains(&kind) {
            out.push(kind);
        }
    }
    if out.is_empty() {
        return Err("invalid --backends: must not be empty (expected onednn,rust,int8)".into());
    }
    Ok(out)
}

pub(crate) fn parse_isa(s: &str) -> Result<IsaOverride, String> {
    match s {
        "auto" => Ok(IsaOverride::Auto),
        "scalar" => Ok(IsaOverride::PlainScalar),
        "avx2" => Ok(IsaOverride::PlainAvx2),
        "avx512" | "avx512f" => Ok(IsaOverride::PlainAvx512),
        "avx2-int8" | "int8-avx2" => Ok(IsaOverride::Int8Avx2),
        "avxvnni" | "avx-vnni" => Ok(IsaOverride::Int8AvxVnni),
        "avx512vnni" | "avx512-vnni" => Ok(IsaOverride::Int8Avx512Vnni),
        _ => Err(format!("invalid --isa {s:?} (expected auto|scalar|avx2|avx512|avx2-int8|avxvnni|avx512vnni)")),
    }
}

pub(crate) fn parse_threads(s: &str) -> Result<RerankThreads, String> {
    match s {
        "1" | "1t" | "single" => Ok(RerankThreads::Single),
        "2" | "2t" | "dual" => Ok(RerankThreads::Dual),
        _ => Err(format!("invalid --threads {s:?} (expected 1|2)")),
    }
}

pub(crate) fn threads_count(t: RerankThreads) -> usize {
    match t {
        RerankThreads::Single => 1,
        RerankThreads::Dual => 2,
    }
}

pub(crate) fn parse_asset_mode(s: &str) -> Result<AssetMode, String> {
    match s {
        "speed" | "speed_first" => Ok(AssetMode::SpeedFirst),
        "memory" | "memory_first" => Ok(AssetMode::MemoryFirst),
        _ => Err(format!("invalid --asset-mode {s:?} (expected speed|memory)")),
    }
}

/// `None` takes every row of the dataset.
pub(crate) fn parse_sentences(s: &str) -> Result<Option<usize>, String> {
    match s {
        "all" => Ok(None),
        _ => match s.parse() {
            Ok(n) if n > 0 => Ok(Some(n)),
            _ => Err(format!("invalid --sentences {s:?} (expected all or a positive number)")),
        },
    }
}

pub(crate) fn asset_mode_str(m: AssetMode) -> &'static str {
    match m {
        AssetMode::SpeedFirst => "speed",
        AssetMode::MemoryFirst => "memory",
    }
}

fn has_model_dir(root: &Path) -> bool {
    root.join("data/lm/tinylm.sjtl").is_file()
}

fn has_precompiled_dir(root: &Path) -> bool {
    has_model_dir(root) && root.join("data/lexicon/lexicon-core.sjlx").is_file()
}

pub(crate) fn default_data_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        let dist = cwd.join("dist");
        if has_precompiled_dir(&dist) {
            return dist;
        }
        if has_model_dir(&cwd) {
            return cwd;
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        if has_model_dir(dir) {
            return dir.to_path_buf();
        }
        let dist = dir.join("dist");
        if has_precompiled_dir(&dist) {
            return dist;
        }
    }
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let dist = repo.join("dist");
    if has_precompiled_dir(&dist) { dist } else { repo.to_path_buf() }
}

pub(crate) fn default_dll_path(data_root: &Path) -> PathBuf {
    for rel in ["dnnl.dll", "data/onednn/dnnl.dll", "dist/dnnl.dll"] {
        let p = data_root.join(rel);
        if p.is_file() {
            return p;
        }
    }
    if data_root.file_name().is_some_and(|n| n == "dist")
        && let Some(parent) = data_root.parent()
    {
        let p = parent.join("data/onednn/dnnl.dll");
        if p.is_file() {
            return p;
        }
    }
    data_root.join("data/onednn/dnnl.dll")
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("probe") => matrix::run_probe(&args[1..]),
        Some("micro") => micro::run_micro(&args[1..]),
        Some("replay") => replay::run_replay(&args[1..]),
        Some("matrix") => matrix::run_matrix(&args[1..]),
        _ => Err(
            "usage: shanjie-bench (probe|micro|replay|matrix) [options]\n  probe  [--data DIR] [--dll FILE] [--out FILE]\n  micro  [--model FILE] [--backend plain|onednn|int8] [--isa ...] [--threads 1|2] [--asset-mode speed|memory] [--affinity MODE] [--warmup N] [--runs N] [--out FILE]\n  replay [--data DIR] [--dataset FILE|builtin-synth] [--shuangpin] [--sentences N|all] [--rerank each|final] [--no-rerank-cache] [--variants FILE] [--profile chat|formal] [--backend ...] [--isa ...] [--threads 1|2] [--asset-mode speed|memory] [--pred off|on|model] [--affinity MODE] [--warmup N] [--runs N] [--ref-ll FILE] [--dump-ll FILE] [--out FILE]\n  matrix [--suite quick|auto|full|isa] [--onednn-max-isa default,AVX2] [--data DIR] [--dataset FILE ...] [--shuangpin] [--sentences N|all] [--rerank each|final] [--variants FILE] [--dll FILE] [--backends onednn,rust,int8] [--base-exe FILE [--base-data DIR]] [--upstream-exe FILE] [--upstream-modes memory,speed] [--affinity MODE[,MODE...]] [--threads 1,2] [--asset-mode speed,memory] [--pred off|on|model] [--out-dir DIR]\n\nDefault matrix: --asset-mode speed --threads 1,2 --backends onednn,rust,int8 --pred off --rerank each, with 24 sentences (quick, isa) or 100 (full, auto). Full and isa enumerate supported ISAs. Quick and auto use automatic dispatch.\nCells take turns running one pass each. --base-exe adds the same cells from another build, to compare code changes. Use --base-data with a matching kit root for older prediction and pack indexes; all other inputs must match --data. --upstream-exe adds upstream's engine, built by scripts/upstream-bench.ps1. Compare the total rerank time, CPU time and memory first; percentiles describe the same jobs.\nAffinity modes: auto (default, unpinned), 0xMASK (Windows only), p-core and e-core (supported Intel hybrid CPUs on Windows only)."
                .into(),
        ),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
