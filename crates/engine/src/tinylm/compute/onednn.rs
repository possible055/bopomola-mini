#[cfg(all(windows, target_arch = "x86_64"))]
mod imp {
    use crate::tinylm::BackendFallback;
    use crate::tinylm::compute::kernel::check_gemm_strided;
    use core::ffi::{c_char, c_int};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };

    type DnnlSgemmFn = unsafe extern "C" fn(
        transa: c_char,
        transb: c_char,
        m: i64,
        n: i64,
        k: i64,
        alpha: f32,
        a: *const f32,
        lda: i64,
        b: *const f32,
        ldb: i64,
        beta: f32,
        c: *mut f32,
        ldc: i64,
    ) -> c_int;

    const DNNL_SUCCESS: c_int = 0;

    pub(in crate::tinylm) struct OneDnn {
        module: HMODULE,
        sgemm: DnnlSgemmFn,
    }

    // SAFETY: `HMODULE` is process-global and `dnnl_sgemm` is thread-safe for distinct output buffers.
    unsafe impl Send for OneDnn {}
    // SAFETY: `HMODULE` is process-global and `dnnl_sgemm` is thread-safe for distinct output buffers.
    unsafe impl Sync for OneDnn {}

    impl Drop for OneDnn {
        fn drop(&mut self) {
            if !self.module.is_null() {
                // SAFETY: `self.module` was returned by `LoadLibraryExW` and is freed exactly once here.
                unsafe {
                    FreeLibrary(self.module);
                }
            }
        }
    }

    fn resolve_regular_file(path: &Path) -> Option<PathBuf> {
        let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().ok()?.join(path) };
        let meta = std::fs::symlink_metadata(&abs).ok()?;
        if !meta.file_type().is_file() {
            return None;
        }
        Some(abs)
    }

    impl OneDnn {
        pub(in crate::tinylm) fn load(dll_path: &Path) -> Result<Self, BackendFallback> {
            if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
                return Err(BackendFallback::UnsupportedCpu);
            }
            let abs = resolve_regular_file(dll_path).ok_or(BackendFallback::OneDnnUnavailable)?;
            let wide: Vec<u16> = abs.as_os_str().encode_wide().chain([0]).collect();
            let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
            // SAFETY: `wide` is NUL-terminated UTF-16; `flags` restricts DLL resolution to the DLL's own directory and System32.
            let module = unsafe { LoadLibraryExW(wide.as_ptr(), core::ptr::null_mut(), flags) };
            if module.is_null() {
                return Err(BackendFallback::OneDnnUnavailable);
            }
            // SAFETY: `module` is a live HMODULE and the symbol name is NUL-terminated ASCII.
            let sym = unsafe { GetProcAddress(module, c"dnnl_sgemm".as_ptr().cast()) };
            let Some(sym) = sym else {
                // SAFETY: `module` was just loaded by `LoadLibraryExW`.
                unsafe {
                    FreeLibrary(module);
                }
                return Err(BackendFallback::OneDnnUnavailable);
            };
            // SAFETY: `dnnl_sgemm` has the exact C ABI signature declared in `oneapi/dnnl/dnnl.h`.
            let sgemm: DnnlSgemmFn = unsafe { core::mem::transmute(sym) };
            let mut out = 1.0f32;
            let (a, b) = (2.0f32, 3.0f32);
            // SAFETY: 1x1x1 valid stack scalars with unit strides.
            let status = unsafe { sgemm(b'N' as c_char, b'N' as c_char, 1, 1, 1, 1.0, &a, 1, &b, 1, 1.0, &mut out, 1) };
            if status != DNNL_SUCCESS || out != 7.0f32 {
                // SAFETY: `module` was loaded by `LoadLibraryExW` and is not wrapped in `OneDnn` yet.
                unsafe {
                    FreeLibrary(module);
                }
                return Err(BackendFallback::OneDnnUnavailable);
            }
            Ok(Self { module, sgemm })
        }

        #[allow(clippy::too_many_arguments)]
        pub(in crate::tinylm) fn sgemm_strided(
            &self,
            a: &[f32],
            a_off: usize,
            a_stride: usize,
            b: &[f32],
            c: &mut [f32],
            c_off: usize,
            c_stride: usize,
            (m, k, n): (usize, usize, usize),
            trans_b: bool,
        ) {
            check_gemm_strided(a, a_off, a_stride, b, c, c_off, c_stride, (m, k, n));
            if m == 0 || n == 0 {
                return;
            }
            if k == 0 {
                if trans_b {
                    for i in 0..m {
                        for cj in &mut c[i * c_stride + c_off..][..n] {
                            *cj += 0.0;
                        }
                    }
                }
                return;
            }
            let ldb = if trans_b { k } else { n };
            let m64 = i64::try_from(m).expect("onednn: m exceeds i64");
            let n64 = i64::try_from(n).expect("onednn: n exceeds i64");
            let k64 = i64::try_from(k).expect("onednn: k exceeds i64");
            let lda64 = i64::try_from(a_stride).expect("onednn: lda exceeds i64");
            let ldb64 = i64::try_from(ldb).expect("onednn: ldb exceeds i64");
            let ldc64 = i64::try_from(c_stride).expect("onednn: ldc exceeds i64");
            let transb = if trans_b { b'T' } else { b'N' } as c_char;
            // SAFETY: `check_gemm_strided` verified that `a[i * a_stride + a_off .. + k]`,
            // `b[..k * n]`, and `c[i * c_stride + c_off .. + n]` are in-bounds for all `0..m`,
            // and `a`, `b` do not alias mutable `c`.
            let status = unsafe {
                (self.sgemm)(
                    b'N' as c_char,
                    transb,
                    m64,
                    n64,
                    k64,
                    1.0,
                    a.as_ptr().add(a_off),
                    lda64,
                    b.as_ptr(),
                    ldb64,
                    1.0,
                    c.as_mut_ptr().add(c_off),
                    ldc64,
                )
            };
            assert_eq!(status, DNNL_SUCCESS, "dnnl_sgemm failed with status {status}");
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod imp {
    use crate::tinylm::BackendFallback;
    use std::path::Path;

    pub(in crate::tinylm) struct OneDnn;

    impl OneDnn {
        pub(in crate::tinylm) fn load(_dll_path: &Path) -> Result<Self, BackendFallback> {
            Err(BackendFallback::UnsupportedCpu)
        }

        #[allow(clippy::too_many_arguments)]
        pub(in crate::tinylm) fn sgemm_strided(
            &self,
            _a: &[f32],
            _a_off: usize,
            _a_stride: usize,
            _b: &[f32],
            _c: &mut [f32],
            _c_off: usize,
            _c_stride: usize,
            _dims: (usize, usize, usize),
            _trans_b: bool,
        ) {
            unreachable!("OneDnn is unavailable on this target")
        }
    }
}

pub(in crate::tinylm) use imp::OneDnn;
