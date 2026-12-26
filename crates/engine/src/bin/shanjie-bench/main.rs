mod cpu;
mod json;
mod matrix;
mod micro;
mod replay;

use bopomola_engine::engine::AssetMode;
use bopomola_engine::eval::sha256_hex;
use bopomola_engine::tinylm::{InferenceBackend, IsaOverride, RerankThreads};
use std::fs;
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

pub(crate) fn asset_mode_str(m: AssetMode) -> &'static str {
    match m {
        AssetMode::SpeedFirst => "speed",
        AssetMode::MemoryFirst => "memory",
    }
}

pub(crate) fn default_data_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir()
        && cwd.join("data/lm/tinylm.sjtl").is_file()
    {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && dir.join("data/lm/tinylm.sjtl").is_file()
    {
        return dir.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

pub(crate) fn default_dll_path(data_root: &Path) -> PathBuf {
    for rel in ["dnnl.dll", "data/onednn/dnnl.dll", "dist/dnnl.dll"] {
        let p = data_root.join(rel);
        if p.is_file() {
            return p;
        }
    }
    data_root.join("data/onednn/dnnl.dll")
}

pub(crate) fn file_sha256_opt(path: &Path) -> Option<String> {
    fs::read(path).ok().map(|b| sha256_hex(&b))
}

pub(crate) fn percentile_u64(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64) * p).floor() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn percentile_f64(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64) * p).floor() as usize;
    sorted[idx.min(sorted.len() - 1)]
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
    let pretty = json::pretty_json(compact_json);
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

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("probe") => matrix::run_probe(&args[1..]),
        Some("micro") => micro::run_micro(&args[1..]),
        Some("replay") => replay::run_replay(&args[1..]),
        Some("matrix") => matrix::run_matrix(&args[1..]),
        _ => Err(
            "usage: shanjie-bench (probe|micro|replay|matrix) [options]\n  probe  [--data DIR] [--dll FILE] [--out FILE]\n  micro  [--model FILE] [--backend plain|onednn|int8] [--isa ...] [--threads 1|2] [--asset-mode speed|memory] [--affinity MODE] [--warmup N] [--runs N] [--out FILE]\n  replay [--data DIR] [--dataset FILE|builtin-synth] [--variants FILE] [--profile chat|formal] [--backend ...] [--isa ...] [--threads 1|2] [--asset-mode speed|memory] [--pred off|on|model] [--affinity MODE] [--warmup N] [--runs N] [--ref-ll FILE] [--dump-ll FILE] [--out FILE]\n  matrix [--suite quick|full] [--data DIR] [--dataset FILE ...] [--variants FILE] [--dll FILE] [--affinity MODE[,MODE...]] [--threads 1,2] [--asset-modes speed,memory] [--out-dir DIR]\n\nAffinity modes: auto (default, unpinned), 0xMASK (Windows only), p-core and e-core (supported Intel hybrid CPUs on Windows only)."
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
