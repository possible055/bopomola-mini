fn main() {
    println!("cargo:rerun-if-env-changed=SHANJIE_VERSION");
    println!("cargo:rerun-if-changed=build.rs");

    let (text, _) = bopomola_winres::env_version();
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let generated = format!("pub const APP_VERSION_STR: &str = \"{text}\";\n");
    std::fs::write(out_dir.join("version.rs"), generated).expect("write version.rs");
}
