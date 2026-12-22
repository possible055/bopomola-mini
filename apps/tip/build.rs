// Embeds pure-Rust UTF-16LE `VS_VERSION_INFO` into `bopomola_mini_tip.dll` / `bopomola_mini_tip32.dll` on MSVC Windows.
use bopomola_winres::{VersionInfo, env_product_name, env_version, write_version_res};

fn main() {
    println!("cargo:rerun-if-env-changed=SHANJIE_VERSION");
    println!("cargo:rerun-if-env-changed=SHANJIE_PRODUCT_NAME");
    println!("cargo:rerun-if-changed=build.rs");

    let (ver_str, ver_tuple) = env_version();
    let msvc = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|v| v == "windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|v| v == "msvc");
    if msvc {
        let is_x86 = std::env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|v| v == "x86");
        let dll_name = if is_x86 { "bopomola_mini_tip32.dll" } else { "bopomola_mini_tip.dll" };
        println!("cargo:rustc-cdylib-link-arg=/DYNAMICBASE");
        println!("cargo:rustc-cdylib-link-arg=/NXCOMPAT");
        if is_x86 {
            // 32-bit WOW64 hardening and undecorated stdcall COM entry points.
            println!("cargo:rustc-cdylib-link-arg=/SAFESEH");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllGetClassObject=_DllGetClassObject@12,PRIVATE");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllCanUnloadNow=_DllCanUnloadNow@0,PRIVATE");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllRegisterServer=_DllRegisterServer@0,PRIVATE");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllUnregisterServer=_DllUnregisterServer@0,PRIVATE");
        } else {
            println!("cargo:rustc-cdylib-link-arg=/HIGHENTROPYVA");
            println!("cargo:rustc-cdylib-link-arg=/CETCOMPAT");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllGetClassObject,PRIVATE");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllCanUnloadNow,PRIVATE");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllRegisterServer,PRIVATE");
            println!("cargo:rustc-cdylib-link-arg=/EXPORT:DllUnregisterServer,PRIVATE");
        }
        let product_name = env_product_name();
        let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let res = write_version_res(
            &out_dir,
            &VersionInfo {
                version: ver_tuple,
                version_str: &ver_str,
                is_dll: true,
                product_name: &product_name,
                file_description: "善解 Mini 文字服務",
                internal_name: dll_name,
                original_filename: dll_name,
                company_name: "BopoMola Mini",
            },
        );
        println!("cargo:rustc-cdylib-link-arg={}", res.display());
    }
}
