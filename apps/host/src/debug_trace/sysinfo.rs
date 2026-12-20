use std::time::{SystemTime, UNIX_EPOCH};
use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
};
use windows::Win32::System::SystemInformation::GetLocalTime;
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetProcessIoCounters,
    GetProcessTimes, GetThreadTimes, IO_COUNTERS,
};

#[derive(Clone, Copy, Default)]
pub struct ProcessResources {
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
    pub private_bytes: u64,
    pub page_faults: u64,
    pub proc_user_us: u64,
    pub proc_kernel_us: u64,
    pub io_read_ops: u64,
    pub io_read_bytes: u64,
    pub io_write_ops: u64,
    pub io_write_bytes: u64,
}

#[derive(Clone, Copy, Default)]
pub struct ThreadCpu {
    pub user_us: u64,
    pub kernel_us: u64,
}

impl ThreadCpu {
    pub fn delta_total_us(self, earlier: ThreadCpu) -> u64 {
        self.user_us.saturating_sub(earlier.user_us) + self.kernel_us.saturating_sub(earlier.kernel_us)
    }
}

fn filetime_to_us(ft: FILETIME) -> u64 {
    let ticks = (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
    ticks / 10
}

pub fn sample_process_resources() -> ProcessResources {
    let mut out = ProcessResources::default();
    // SAFETY: current-process pseudo handle with POD output structs and explicit byte sizes.
    unsafe {
        let h = GetCurrentProcess();
        let mut mem = PROCESS_MEMORY_COUNTERS_EX::default();
        let mem_size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        if K32GetProcessMemoryInfo(
            h,
            (&mut mem as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>(),
            mem_size,
        )
        .as_bool()
        {
            out.working_set_bytes = mem.WorkingSetSize as u64;
            out.peak_working_set_bytes = mem.PeakWorkingSetSize as u64;
            out.private_bytes = mem.PrivateUsage as u64;
            out.page_faults = u64::from(mem.PageFaultCount);
        }
        let (mut cr, mut ex, mut kr, mut us) =
            (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        if GetProcessTimes(h, &mut cr, &mut ex, &mut kr, &mut us).is_ok() {
            out.proc_kernel_us = filetime_to_us(kr);
            out.proc_user_us = filetime_to_us(us);
        }
        let mut io = IO_COUNTERS::default();
        if GetProcessIoCounters(h, &mut io).is_ok() {
            out.io_read_ops = io.ReadOperationCount;
            out.io_read_bytes = io.ReadTransferCount;
            out.io_write_ops = io.WriteOperationCount;
            out.io_write_bytes = io.WriteTransferCount;
        }
    }
    out
}

pub fn sample_thread_cpu() -> ThreadCpu {
    let (mut cr, mut ex, mut kr, mut us) =
        (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    // SAFETY: current-thread pseudo handle with POD output structs.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut cr, &mut ex, &mut kr, &mut us) }.is_ok();
    if ok {
        ThreadCpu { user_us: filetime_to_us(us), kernel_us: filetime_to_us(kr) }
    } else {
        ThreadCpu::default()
    }
}

pub fn current_tid() -> u32 {
    // SAFETY: plain Win32 query with no side effects.
    unsafe { GetCurrentThreadId() }
}

pub fn current_pid() -> u32 {
    // SAFETY: plain Win32 query with no side effects.
    unsafe { GetCurrentProcessId() }
}

pub fn wall_time_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

pub fn local_filename_stamp() -> String {
    // SAFETY: plain Win32 query returning POD `SYSTEMTIME`.
    let st = unsafe { GetLocalTime() };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond)
}
