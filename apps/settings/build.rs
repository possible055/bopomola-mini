fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=ui/theme.slint");
    println!("cargo:rerun-if-changed=ui/components.slint");
    println!("cargo:rerun-if-changed=ui/sidebar.slint");
    println!("cargo:rerun-if-changed=ui/settings.slint");
    println!("cargo:rerun-if-changed=ui/general.slint");
    println!("cargo:rerun-if-changed=ui/candidates.slint");
    println!("cargo:rerun-if-changed=ui/appearance.slint");
    println!("cargo:rerun-if-changed=ui/learning.slint");
    println!("cargo:rerun-if-changed=ui/user_words.slint");
    println!("cargo:rerun-if-changed=ui/about.slint");
    println!("cargo:rerun-if-env-changed=SHANJIE_VERSION");
    println!("cargo:rerun-if-env-changed=SHANJIE_PRODUCT_NAME");
    println!("cargo:rerun-if-changed=../../assets/shanjie.ico");

    slint_build::compile("ui/settings.slint").expect("compile Slint UI");

    let (ver_str, ver_tuple) = bopomola_winres::env_version();
    println!("cargo:rustc-env=SHANJIE_BUILD_VERSION={ver_str}");
    let msvc = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|v| v == "windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|v| v == "msvc");
    if msvc {
        let product_name = bopomola_winres::env_product_name();
        let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let res = bopomola_winres::write_version_and_icon_res(
            &out_dir,
            &bopomola_winres::VersionInfo {
                version: ver_tuple,
                version_str: &ver_str,
                is_dll: false,
                product_name: &product_name,
                file_description: "善解 Mini 設定",
                internal_name: "bopomola-mini-settings.exe",
                original_filename: "bopomola-mini-settings.exe",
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
