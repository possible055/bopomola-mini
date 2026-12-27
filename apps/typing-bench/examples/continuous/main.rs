#[path = "../../../host/src/service/context.rs"]
mod context;
#[path = "../../src/continuous.rs"]
mod continuous;
mod replay;
mod report;
#[path = "../../../host/src/simplified.rs"]
mod simplified;
#[cfg(test)]
mod variants;

use bopomola_config::SimplifiedContextMode;
use bopomola_engine::api::Assets;
use bopomola_engine::engine::{AssetMode, Layout};
use bopomola_engine::lm::Profile;
use bopomola_engine::tinylm::{InferenceBackend, IsaOverride, RerankThreads};
use replay::{Arm, Context, engine};
use serde_json::json;
use simplified::{RegionalPhrases, SimplifiedConverter};
use std::path::Path;

fn main() -> Result<(), &'static str> {
    let mut learning = false;
    let mut repeat = false;
    let mut continuous_only = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--learn" => learning = true,
            "--repeat" => repeat = true,
            "--continuous-only" => continuous_only = true,
            _ => return Err("usage: continuous [--learn] [--repeat] [--continuous-only]"),
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().and_then(Path::parent).ok_or("workspace")?;
    let cache = root.join("target/continuous-int8");
    std::fs::create_dir_all(&cache).map_err(|_| "cache unavailable")?;
    let assets = Assets::load_with_bench_options(
        root,
        AssetMode::SpeedFirst,
        InferenceBackend::Int8 { cache_dir: Some(&cache), fallback_dll: Path::new("") },
        IsaOverride::Int8Avx2,
        RerankThreads::Single,
    )
    .map_err(|_| "AVX2 INT8 or required models unavailable")?;
    let legacy = SimplifiedConverter::from_tables(
        include_str!("../../../../data/opencc/TSPhrases.txt"),
        include_str!("../../../../data/opencc/TSCharacters.txt"),
    )
    .map_err(|_| "legacy converter")?;
    let p1 = SimplifiedConverter::load_from_install_dir(root).map_err(|_| "P1 converter")?;
    let mut p2 = SimplifiedConverter::load_from_install_dir(root).map_err(|_| "P2 converter")?;
    p2.replace_phrases(Some(RegionalPhrases::load_from_install_dir(root).map_err(|_| "regional phrases")?));
    let vocab = engine(&assets, Layout::Standard, Profile::Chat, false)?.rerank_vocabulary().ok_or("vocabulary")?;
    let reverse = simplified::load_st_characters(root).map_err(|_| "ST characters")?;
    let mapping = |mode| context::context_map(mode, &legacy.characters(), &reverse, |ch| vocab.contains(ch));
    let c = mapping(SimplifiedContextMode::Unique);
    let d = mapping(SimplifiedContextMode::Bidirectional);
    let e = mapping(SimplifiedContextMode::Variants);
    if c.is_empty() || d.is_empty() || e.is_empty() {
        return Err("empty context map");
    }
    let arms = [
        Arm { name: "A", converter: None, context_map: None },
        Arm { name: "B", converter: Some(&legacy), context_map: None },
        Arm { name: "C", converter: Some(&legacy), context_map: Some(&c) },
        Arm { name: "D", converter: Some(&legacy), context_map: Some(&d) },
        Arm { name: "E", converter: Some(&legacy), context_map: Some(&e) },
        Arm { name: "P1", converter: Some(&p1), context_map: None },
        Arm { name: "P2", converter: Some(&p2), context_map: None },
        Arm { name: "P1+E", converter: Some(&p1), context_map: Some(&e) },
        Arm { name: "P2+E", converter: Some(&p2), context_map: Some(&e) },
    ];
    let metadata = json!({
        "dataset": "mini-dev", "learning": learning, "repeat": repeat, "isa": assets.active_isa_name(),
        "C_entries": c.len(), "D_entries": d.len(), "E_entries": e.len(), "output_stages_baseline": "B",
    });
    println!("{metadata}");
    for (label, layout) in [
        ("standard", Layout::Standard),
        ("eten", Layout::Eten),
        ("pinyin", Layout::Pinyin),
        ("shuangpin", Layout::Flypy),
    ] {
        let rows = continuous::segments(layout)?;
        for profile in [Profile::Chat, Profile::Formal] {
            let mut eng = engine(&assets, layout, profile, learning)?;
            for context in [Context::Continuous, Context::Traditional, Context::Simplified, Context::Empty] {
                if continuous_only && context != Context::Continuous {
                    break;
                }
                let mut runs = Vec::new();
                for arm in &arms {
                    if learning {
                        eng = engine(&assets, layout, profile, true)?;
                    }
                    let run = replay::run(&mut eng, &rows, arm, context, learning)?;
                    if repeat {
                        let mut second = engine(&assets, layout, profile, learning)?;
                        if replay::run(&mut second, &rows, arm, context, learning)? != run {
                            return Err("replay mismatch");
                        }
                    }
                    runs.push(run);
                }
                report::report(label, profile, context, &rows, &arms, &runs)?;
            }
        }
    }
    Ok(())
}
