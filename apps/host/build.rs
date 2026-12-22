// Embeds pure-Rust UTF-16LE `VS_VERSION_INFO` and icon into `bopomola-mini-host.exe` on MSVC Windows.
use bopomola_winres::{env_product_name, env_version, write_version_and_icon_res, VersionInfo};

fn main() {
    println!("cargo:rerun-if-env-changed=SHANJIE_VERSION");
    println!("cargo:rerun-if-env-changed=SHANJIE_PRODUCT_NAME");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../assets/shanjie.ico");

    let (ver_str, ver_tuple) = env_version();
    let msvc = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|v| v == "windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|v| v == "msvc");
    if msvc {
        let product_name = env_product_name();
        let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let res = write_version_and_icon_res(
            &out_dir,
            &VersionInfo {
                version: ver_tuple,
                version_str: &ver_str,
                is_dll: false,
                product_name: &product_name,
                file_description: "善解 Mini 常駐程式",
                internal_name: "bopomola-mini-host.exe",
                original_filename: "bopomola-mini-host.exe",
                company_name: "BopoMola Mini",
            },
            include_bytes!("../../assets/shanjie.ico"),
        );
        println!("cargo:rustc-link-arg-bins={}", res.display());
        if std::env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|v| v == "x86_64") {
            println!("cargo:rustc-link-arg-bins=/CETCOMPAT");
        }
    }
}
