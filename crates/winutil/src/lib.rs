pub mod fs;
pub mod guard;
pub mod pipeio;
pub mod token;

pub fn trim_process_heap() -> windows_core::Result<()> {
    use windows::Win32::System::Memory::{GetProcessHeap, HeapOptimizeResources, HeapSetInformation};
    use windows::Win32::System::SystemServices::{
        HEAP_OPTIMIZE_RESOURCES_CURRENT_VERSION, HEAP_OPTIMIZE_RESOURCES_INFORMATION,
    };

    let options = HEAP_OPTIMIZE_RESOURCES_INFORMATION { Version: HEAP_OPTIMIZE_RESOURCES_CURRENT_VERSION, Flags: 0 };
    // SAFETY: the default heap lives for the process lifetime. The versioned input is valid throughout the call.
    unsafe {
        HeapSetInformation(
            Some(GetProcessHeap()?),
            HeapOptimizeResources,
            Some(std::ptr::from_ref(&options).cast()),
            size_of_val(&options),
        )
    }
}
