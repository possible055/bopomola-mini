use crate::json::{JsonArr, JsonObj};
use bopomola_engine::tinylm::IsaOverride;

#[derive(Clone, Debug)]
pub(crate) struct IsaFlags {
    pub(crate) avx2: bool,
    pub(crate) fma: bool,
    pub(crate) avx512f: bool,
    pub(crate) avx512vl: bool,
    pub(crate) avx512vnni: bool,
    pub(crate) avxvnni: bool,
}

impl IsaFlags {
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                avxvnni: std::arch::is_x86_feature_detected!("avxvnni"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self { avx2: false, fma: false, avx512f: false, avx512vl: false, avx512vnni: false, avxvnni: false }
        }
    }

    pub(crate) fn to_json(&self) -> JsonObj {
        JsonObj::new()
            .bool("avx2", self.avx2)
            .bool("fma", self.fma)
            .bool("avx512f", self.avx512f)
            .bool("avx512vl", self.avx512vl)
            .bool("avx512vnni", self.avx512vnni)
            .bool("avxvnni", self.avxvnni)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CoreInfo {
    pub(crate) mask: u64,
    pub(crate) efficiency_class: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct HostInfo {
    pub(crate) cpu_brand: String,
    pub(crate) arch: &'static str,
    pub(crate) os: &'static str,
    pub(crate) logical_cores: usize,
    pub(crate) physical_cores: usize,
    pub(crate) has_hybrid: bool,
    pub(crate) p_core_first_threads: Vec<u64>,
    pub(crate) e_core_first_threads: Vec<u64>,
    pub(crate) l1d_kb: u32,
    pub(crate) l2_kb: u32,
    pub(crate) l3_kb: u32,
    pub(crate) total_mem_mib: u64,
    pub(crate) isa: IsaFlags,
}

impl HostInfo {
    pub(crate) fn detect() -> Self {
        let isa = IsaFlags::detect();
        let cpu_brand = detect_cpu_brand();
        let topo = detect_topology();
        let (p_first, e_first) = classify_cores(&topo.cores, is_intel_hybrid());
        Self {
            cpu_brand,
            arch: std::env::consts::ARCH,
            os: std::env::consts::OS,
            logical_cores: topo.logical_cores,
            physical_cores: topo.cores.len().max(1),
            has_hybrid: !p_first.is_empty() && !e_first.is_empty(),
            p_core_first_threads: p_first,
            e_core_first_threads: e_first,
            l1d_kb: topo.l1d_kb,
            l2_kb: topo.l2_kb,
            l3_kb: topo.l3_kb,
            total_mem_mib: topo.total_mem_mib,
            isa,
        }
    }

    pub(crate) fn cpu_slug(&self) -> String {
        let mut slug = String::new();
        let mut prev_dash = true;
        for ch in self.cpu_brand.chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                prev_dash = false;
            } else if !prev_dash {
                slug.push('-');
                prev_dash = true;
            }
        }
        let trimmed = slug.trim_matches('-');
        if trimmed.is_empty() { "unknown-cpu".to_string() } else { trimmed.to_string() }
    }

    pub(crate) fn to_json(&self) -> JsonObj {
        let p_mask: u64 = self.p_core_first_threads.iter().copied().fold(0, |a, b| a | b);
        let e_mask: u64 = self.e_core_first_threads.iter().copied().fold(0, |a, b| a | b);
        JsonObj::new()
            .str("cpu_brand", &self.cpu_brand)
            .str("cpu_slug", &self.cpu_slug())
            .str("arch", self.arch)
            .str("os", self.os)
            .usize("logical_cores", self.logical_cores)
            .usize("physical_cores", self.physical_cores)
            .bool("has_hybrid", self.has_hybrid)
            .usize("p_cores", self.p_core_first_threads.len())
            .usize("e_cores", self.e_core_first_threads.len())
            .str("p_core_mask", &format!("0x{p_mask:x}"))
            .str("e_core_mask", &format!("0x{e_mask:x}"))
            .u64("l1d_kb", u64::from(self.l1d_kb))
            .u64("l2_kb", u64::from(self.l2_kb))
            .u64("l3_kb", u64::from(self.l3_kb))
            .u64("total_mem_mib", self.total_mem_mib)
            .obj("isa", self.isa.to_json())
    }
}

fn classify_cores(cores: &[CoreInfo], intel_hybrid: bool) -> (Vec<u64>, Vec<u64>) {
    if !intel_hybrid {
        return (Vec::new(), Vec::new());
    }
    let cores = cores.iter().filter(|core| core.mask != 0);
    let mut classes: Vec<_> = cores.clone().map(|core| core.efficiency_class).collect();
    classes.sort_unstable();
    classes.dedup();
    let [_, p_class] = classes[..] else { return (Vec::new(), Vec::new()) };
    let mut p = Vec::new();
    let mut e = Vec::new();
    for core in cores {
        if core.efficiency_class == p_class {
            p.push(core.mask.isolate_lowest_one());
        } else {
            e.push(core.mask.isolate_lowest_one());
        }
    }
    (p, e)
}

fn is_intel_hybrid() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{__cpuid, __cpuid_count};

        const HYBRID: u32 = 1 << 15;
        let basic = __cpuid(0);
        let vendor = [basic.ebx.to_le_bytes(), basic.edx.to_le_bytes(), basic.ecx.to_le_bytes()].concat();
        basic.eax >= 7 && vendor == b"GenuineIntel" && (__cpuid_count(7, 0).edx & HYBRID) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn detect_cpu_brand() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::__cpuid;
        let ext = __cpuid(0x8000_0000);
        if ext.eax >= 0x8000_0004 {
            let mut bytes = Vec::with_capacity(48);
            for leaf in 0x8000_0002..=0x8000_0004 {
                let r = __cpuid(leaf);
                for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                    bytes.extend_from_slice(&reg.to_le_bytes());
                }
            }
            if let Some(nul) = bytes.iter().position(|&b| b == 0) {
                bytes.truncate(nul);
            }
            let s = String::from_utf8_lossy(&bytes).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    "unknown".to_string()
}

struct Topology {
    logical_cores: usize,
    cores: Vec<CoreInfo>,
    l1d_kb: u32,
    l2_kb: u32,
    l3_kb: u32,
    total_mem_mib: u64,
}

#[cfg(windows)]
fn detect_topology() -> Topology {
    use windows_sys::Win32::System::SystemInformation::{
        CacheData, CacheUnified, GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX, RelationCache,
        RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    const ENTRY_ALIGN: usize = core::mem::align_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
    const _: () = assert!(ENTRY_ALIGN <= core::mem::align_of::<u64>());

    let logical_cores = std::thread::available_parallelism().map_or(1, usize::from);
    // SAFETY: MEMORYSTATUSEX is a plain C struct; dwLength is set before calling GlobalMemoryStatusEx.
    let mut mem =
        MEMORYSTATUSEX { dwLength: core::mem::size_of::<MEMORYSTATUSEX>() as u32, ..unsafe { core::mem::zeroed() } };
    // SAFETY: `mem` has valid dwLength and exclusive mutable reference.
    let total_mem_mib = if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 { mem.ullTotalPhys >> 20 } else { 0 };

    let mut cores = Vec::new();
    let mut needed = 0u32;
    // SAFETY: null buffer queries the required byte length into `needed`.
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, core::ptr::null_mut(), &mut needed);
    }
    if needed > 0 {
        let mut buf = vec![0u64; (needed as usize).div_ceil(8)];
        // SAFETY: `buf` is 8-byte aligned (>= ENTRY_ALIGN) and holds at least `needed` writable bytes.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                buf.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
                &mut needed,
            )
        };
        if ok != 0 {
            let base = buf.as_ptr().cast::<u8>();
            let end = (needed as usize).min(buf.len() * 8);
            let mut off = 0usize;
            while off + 8 <= end && off.is_multiple_of(ENTRY_ALIGN) {
                // SAFETY: `base.add(off)` is aligned to ENTRY_ALIGN and within the initialized `end` bound.
                let ptr = unsafe { base.add(off).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() };
                let size = unsafe { (*ptr).Size } as usize;
                if size == 0 || off + size > end {
                    break;
                }
                if unsafe { (*ptr).Relationship } == RelationProcessorCore {
                    let proc = unsafe { &(*ptr).Anonymous.Processor };
                    let mask = proc.GroupMask[0].Mask as u64;
                    cores.push(CoreInfo { mask, efficiency_class: proc.EfficiencyClass });
                }
                off += size;
            }
        }
    }

    let (mut l1d_kb, mut l2_kb, mut l3_kb) = (0u32, 0u32, 0u32);
    let mut cache_bytes = 0u32;
    // SAFETY: null buffer queries the required byte length into `cache_bytes`.
    unsafe {
        GetLogicalProcessorInformationEx(RelationCache, core::ptr::null_mut(), &mut cache_bytes);
    }
    if cache_bytes > 0 {
        let mut buf = vec![0u64; (cache_bytes as usize).div_ceil(8)];
        // SAFETY: `buf` is 8-byte aligned (>= ENTRY_ALIGN) and holds at least `cache_bytes` writable bytes.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RelationCache,
                buf.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
                &mut cache_bytes,
            )
        };
        if ok != 0 {
            let base = buf.as_ptr().cast::<u8>();
            let end = (cache_bytes as usize).min(buf.len() * 8);
            let mut off = 0usize;
            while off + 8 <= end && off.is_multiple_of(ENTRY_ALIGN) {
                // SAFETY: `base.add(off)` is aligned to ENTRY_ALIGN and within the initialized `end` bound.
                let ptr = unsafe { base.add(off).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() };
                let size = unsafe { (*ptr).Size } as usize;
                if size == 0 || off + size > end {
                    break;
                }
                if unsafe { (*ptr).Relationship } == RelationCache {
                    let c = unsafe { &(*ptr).Anonymous.Cache };
                    let kb = c.CacheSize / 1024;
                    if c.Level == 1 && (c.Type == CacheData || c.Type == CacheUnified) {
                        l1d_kb = l1d_kb.max(kb);
                    } else if c.Level == 2 {
                        l2_kb = l2_kb.max(kb);
                    } else if c.Level == 3 {
                        l3_kb = l3_kb.max(kb);
                    }
                }
                off += size;
            }
        }
    }

    Topology { logical_cores, cores, l1d_kb, l2_kb, l3_kb, total_mem_mib }
}

#[cfg(not(windows))]
fn detect_topology() -> Topology {
    let logical_cores = std::thread::available_parallelism().map_or(1, usize::from);
    Topology { logical_cores, cores: Vec::new(), l1d_kb: 0, l2_kb: 0, l3_kb: 0, total_mem_mib: 0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AffinitySpec {
    Auto,
    PCore,
    ECore,
    Mask(u64),
}

impl AffinitySpec {
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "p-core" => Ok(Self::PCore),
            "e-core" => Ok(Self::ECore),
            hex if hex.starts_with("0x") || hex.starts_with("0X") => {
                let mask = u64::from_str_radix(&hex[2..], 16).map_err(|_| format!("bad affinity mask: {s}"))?;
                if mask == 0 {
                    return Err("affinity mask must be non-zero".into());
                }
                Ok(Self::Mask(mask))
            }
            _ => Err(format!("invalid --affinity {s:?} (expected auto|p-core|e-core|0xMASK)")),
        }
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::PCore => "p-core".to_string(),
            Self::ECore => "e-core".to_string(),
            Self::Mask(m) => format!("0x{m:x}"),
        }
    }

    pub(crate) fn resolve_mask(self, host: &HostInfo, threads: usize) -> Result<Option<u64>, String> {
        if !cfg!(windows) && self != Self::Auto {
            return Err("affinity pinning is only supported on Windows".into());
        }
        let cores = match self {
            Self::Auto => return Ok(None),
            Self::Mask(mask) => return Ok(Some(mask)),
            Self::PCore => &host.p_core_first_threads,
            Self::ECore => &host.e_core_first_threads,
        };
        if !host.has_hybrid {
            return Err(format!(
                "--affinity {} requires an Intel hybrid CPU with distinct P-cores and E-cores; use --affinity auto",
                self.label()
            ));
        }
        if cores.len() < threads {
            return Err(format!("requested {} for {threads} threads, found only {} cores", self.label(), cores.len()));
        }
        Ok(Some(cores.iter().take(threads).copied().fold(0, |mask, core| mask | core)))
    }
}

pub(crate) struct AppliedAffinity {
    pub(crate) spec: String,
    pub(crate) applied_mask: Option<u64>,
    pub(crate) ecoqos_disabled: bool,
}

impl AppliedAffinity {
    pub(crate) fn to_json(&self) -> JsonObj {
        JsonObj::new()
            .str("spec", &self.spec)
            .opt_str("applied_mask", self.applied_mask.map(|m| format!("0x{m:x}")).as_deref())
            .bool("ecoqos_disabled", self.ecoqos_disabled)
    }
}

#[cfg(windows)]
pub(crate) fn configure_process(
    host: &HostInfo,
    spec: AffinitySpec,
    threads: usize,
) -> Result<AppliedAffinity, String> {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, HIGH_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling,
        SetPriorityClass, SetProcessAffinityMask, SetProcessInformation,
    };

    let mask = spec.resolve_mask(host, threads)?;
    let proc = unsafe { GetCurrentProcess() };
    unsafe {
        SetPriorityClass(proc, HIGH_PRIORITY_CLASS);
    }
    let mut throttle = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    let ecoqos_disabled = unsafe {
        SetProcessInformation(
            proc,
            ProcessPowerThrottling,
            (&mut throttle as *mut PROCESS_POWER_THROTTLING_STATE).cast(),
            core::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        ) != 0
    };

    if let Some(m) = mask {
        let ok = unsafe { SetProcessAffinityMask(proc, m as usize) };
        if ok == 0 {
            return Err(format!("SetProcessAffinityMask(0x{m:x}) failed"));
        }
    }

    Ok(AppliedAffinity { spec: spec.label(), applied_mask: mask, ecoqos_disabled })
}

#[cfg(not(windows))]
pub(crate) fn configure_process(
    host: &HostInfo,
    spec: AffinitySpec,
    threads: usize,
) -> Result<AppliedAffinity, String> {
    let mask = spec.resolve_mask(host, threads)?;
    Ok(AppliedAffinity { spec: spec.label(), applied_mask: mask, ecoqos_disabled: false })
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProcMem {
    pub(crate) private_bytes: u64,
    pub(crate) peak_private_bytes: u64,
    pub(crate) working_set_bytes: u64,
    pub(crate) peak_working_set_bytes: u64,
}

impl ProcMem {
    pub(crate) fn to_json(self) -> JsonObj {
        JsonObj::new()
            .u64("private_bytes", self.private_bytes)
            .u64("peak_private_bytes", self.peak_private_bytes)
            .u64("working_set_bytes", self.working_set_bytes)
            .u64("peak_working_set_bytes", self.peak_working_set_bytes)
    }
}

#[cfg(windows)]
pub(crate) fn sample_mem() -> ProcMem {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmemcounters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }
    let mut pmc =
        ProcessMemoryCountersEx { cb: core::mem::size_of::<ProcessMemoryCountersEx>() as u32, ..Default::default() };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok == 0 {
        return ProcMem::default();
    }
    ProcMem {
        private_bytes: pmc.private_usage as u64,
        peak_private_bytes: pmc.peak_pagefile_usage as u64,
        working_set_bytes: pmc.working_set_size as u64,
        peak_working_set_bytes: pmc.peak_working_set_size as u64,
    }
}

#[cfg(not(windows))]
pub(crate) fn sample_mem() -> ProcMem {
    ProcMem::default()
}

#[derive(Clone, Debug)]
pub(crate) struct BackendIsaCandidate {
    pub(crate) backend: &'static str,
    pub(crate) isa: IsaOverride,
    pub(crate) supported: bool,
    pub(crate) reason: Option<&'static str>,
}

impl BackendIsaCandidate {
    pub(crate) fn to_json(&self) -> JsonObj {
        JsonObj::new()
            .str("backend", self.backend)
            .str("isa", self.isa.as_str())
            .bool("supported", self.supported)
            .opt_str("reason", self.reason)
    }
}

pub(crate) fn enumerate_candidates(host: &HostInfo, has_onednn_dll: bool) -> Vec<BackendIsaCandidate> {
    let f = &host.isa;
    let mut out = vec![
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
        BackendIsaCandidate {
            backend: "onednn",
            isa: IsaOverride::Auto,
            supported: has_onednn_dll && f.avx2 && f.fma,
            reason: if !(f.avx2 && f.fma) {
                Some("missing avx2+fma")
            } else if !has_onednn_dll {
                Some("dnnl.dll not found")
            } else {
                None
            },
        },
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
    ];
    let _ = &mut out;
    out
}

pub(crate) fn candidates_to_json(cands: &[BackendIsaCandidate]) -> JsonArr {
    let mut arr = JsonArr::new();
    for c in cands {
        arr.push_obj(c.to_json());
    }
    arr
}

#[cfg(test)]
mod tests {
    use super::{CoreInfo, classify_cores};

    #[test]
    fn core_affinity_requires_an_unambiguous_intel_hybrid_topology() {
        let cores = [
            CoreInfo { mask: 0b11, efficiency_class: 1 },
            CoreInfo { mask: 0b100, efficiency_class: 0 },
            CoreInfo { mask: 0b11000, efficiency_class: 1 },
            CoreInfo { mask: 0b100000, efficiency_class: 2 },
        ];

        assert_eq!(classify_cores(&cores[..3], true), (vec![0b1, 0b1000], vec![0b100]));
        assert_eq!(classify_cores(&cores[..3], false), (vec![], vec![]));
        assert_eq!(classify_cores(&cores[..1], true), (vec![], vec![]));
        assert_eq!(classify_cores(&cores, true), (vec![], vec![]));
    }
}
