use super::onednn::OneDnn;
use crate::tinylm::TinyLm;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Plain,
    OneDnn,
    Int8,
}

impl Backend {
    pub const DEFAULT: Self = Self::Plain;

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::OneDnn => "onednn",
            Self::Int8 => "int8",
        }
    }
}

#[derive(Clone, Copy)]
pub enum InferenceBackend<'a> {
    Rust,
    OneDnn(&'a Path),
    Int8 { cache_dir: Option<&'a Path>, fallback_dll: &'a Path },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendFallback {
    OneDnnUnavailable,
    UnsupportedCpu,
    UnsupportedModel,
    CacheUnavailable,
}

pub(in crate::tinylm) enum Runtime {
    Rust,
    OneDnn(OneDnn),
    #[cfg(target_arch = "x86_64")]
    Int8(super::int8::Packed),
}

impl Runtime {
    pub(in crate::tinylm) fn onednn(&self) -> Option<&OneDnn> {
        match self {
            Self::OneDnn(dll) => Some(dll),
            _ => None,
        }
    }
}

impl TinyLm {
    pub(in crate::tinylm) fn configure_backend(&mut self, request: InferenceBackend<'_>) {
        let dll = match request {
            InferenceBackend::Rust => return,
            InferenceBackend::OneDnn(path) => path,
            InferenceBackend::Int8 { cache_dir, fallback_dll } => {
                #[cfg(target_arch = "x86_64")]
                match super::int8::Packed::load(self, cache_dir) {
                    Ok(weights) => {
                        self.runtime = Runtime::Int8(weights);
                        return;
                    }
                    Err(reason) => self.fallback = Some(reason),
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = cache_dir;
                    self.fallback = Some(BackendFallback::UnsupportedCpu);
                }
                fallback_dll
            }
        };
        match OneDnn::load(dll) {
            Ok(dll) => self.runtime = Runtime::OneDnn(dll),
            Err(reason) => {
                if self.fallback.is_none() {
                    self.fallback = Some(reason);
                }
            }
        }
    }

    pub fn logits_backend(&self) -> Backend {
        match self.runtime {
            Runtime::Rust => Backend::Plain,
            Runtime::OneDnn(_) => Backend::OneDnn,
            #[cfg(target_arch = "x86_64")]
            Runtime::Int8(_) => Backend::Int8,
        }
    }

    pub(crate) fn active_backend(&self) -> ActiveBackend {
        match &self.runtime {
            Runtime::Rust => ActiveBackend::Rust,
            Runtime::OneDnn(_) => ActiveBackend::OneDnn,
            #[cfg(target_arch = "x86_64")]
            Runtime::Int8(weights) => weights.active(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveBackend {
    Rust,
    OneDnn,
    AvxVnni,
    Avx512Vnni,
    Avx2,
}
