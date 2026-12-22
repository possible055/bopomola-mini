use super::kernel::{Kernel, kernel_name, selected_kernel};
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

#[cfg(feature = "bench-isa")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsaOverride {
    Auto,
    PlainScalar,
    PlainAvx2,
    PlainAvx512,
    Int8Avx2,
    Int8AvxVnni,
    Int8Avx512Vnni,
}

#[cfg(feature = "bench-isa")]
impl IsaOverride {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::PlainScalar => "scalar",
            Self::PlainAvx2 => "avx2",
            Self::PlainAvx512 => "avx512",
            Self::Int8Avx2 => "avx2-int8",
            Self::Int8AvxVnni => "avxvnni",
            Self::Int8Avx512Vnni => "avx512vnni",
        }
    }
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

    #[inline]
    pub(in crate::tinylm) fn plain_kernel(&self) -> Kernel {
        #[cfg(feature = "bench-isa")]
        {
            self.plain_kernel
        }
        #[cfg(not(feature = "bench-isa"))]
        {
            selected_kernel()
        }
    }

    pub fn active_isa_name(&self) -> &'static str {
        match &self.runtime {
            Runtime::Rust => kernel_name(self.plain_kernel()),
            Runtime::OneDnn(_) => "onednn",
            #[cfg(target_arch = "x86_64")]
            Runtime::Int8(weights) => weights.name(),
        }
    }

    #[cfg(feature = "bench-isa")]
    pub(in crate::tinylm) fn configure_backend_strict(
        &mut self,
        request: InferenceBackend<'_>,
        isa: IsaOverride,
    ) -> Result<(), BackendFallback> {
        match request {
            InferenceBackend::Rust => {
                let kernel = match isa {
                    IsaOverride::Auto => selected_kernel(),
                    IsaOverride::PlainScalar => Kernel::Scalar,
                    #[cfg(target_arch = "x86_64")]
                    IsaOverride::PlainAvx2 if std::arch::is_x86_feature_detected!("avx2") => Kernel::Avx2,
                    #[cfg(target_arch = "x86_64")]
                    IsaOverride::PlainAvx512 if std::arch::is_x86_feature_detected!("avx512f") => Kernel::Avx512,
                    _ => return Err(BackendFallback::UnsupportedCpu),
                };
                self.plain_kernel = kernel;
                self.runtime = Runtime::Rust;
                self.fallback = None;
                Ok(())
            }
            InferenceBackend::OneDnn(path) => {
                if isa != IsaOverride::Auto {
                    return Err(BackendFallback::UnsupportedCpu);
                }
                let dll = OneDnn::load(path)?;
                self.runtime = Runtime::OneDnn(dll);
                self.fallback = None;
                Ok(())
            }
            InferenceBackend::Int8 { cache_dir, .. } => {
                #[cfg(target_arch = "x86_64")]
                {
                    let req = match isa {
                        IsaOverride::Auto => None,
                        IsaOverride::Int8Avx2 => Some(super::int8::Isa::Avx2),
                        IsaOverride::Int8AvxVnni => Some(super::int8::Isa::AvxVnni),
                        IsaOverride::Int8Avx512Vnni => Some(super::int8::Isa::Avx512),
                        _ => return Err(BackendFallback::UnsupportedCpu),
                    };
                    let weights = super::int8::Packed::load_with_isa(self, cache_dir, req)?;
                    self.runtime = Runtime::Int8(weights);
                    self.fallback = None;
                    Ok(())
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = (cache_dir, isa);
                    Err(BackendFallback::UnsupportedCpu)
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
