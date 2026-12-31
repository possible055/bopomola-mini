use bopomola_engine::engine::{AssetMode, load_capped_core, load_lexicon};
use bopomola_engine::lm::Lm;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_shanjie-eval");

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bopomola-devtool-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_minimal_lexicon_dir(dir: &Path) {
    fs::write(dir.join("mcbpmf-data.txt"), "ㄋㄧˇ 你 -2.0\nㄏㄠˇ 好 -2.0\nㄋㄧˇ-ㄏㄠˇ 你好 -1.5\n").unwrap();
    fs::write(dir.join("overlay-add.tsv"), "").unwrap();
    fs::write(dir.join("sandhi-add.tsv"), "").unwrap();
    fs::write(dir.join("names-add.tsv"), "").unwrap();
    fs::write(dir.join("variant-order.tsv"), "").unwrap();
    fs::write(dir.join("demote.tsv"), "").unwrap();
    fs::write(dir.join("rerank-protect.tsv"), "").unwrap();
    fs::write(dir.join("std-exempt.tsv"), "").unwrap();
}

fn write_minimal_sjlm(path: &Path) {
    let mut b = b"SJLM0001".to_vec();
    // Vocabulary after <s>, </s> must be sorted in UTF-8 byte order (你 < 你好 < 好).
    let words = ["<s>", "</s>", "你", "你好", "好"];
    b.extend((words.len() as u32).to_le_bytes());
    b.extend(20u64.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0.75f64.to_le_bytes());
    for w in words {
        b.extend((w.len() as u16).to_le_bytes());
        b.extend(w.as_bytes());
    }
    for u in [0u64, 0, 8, 6, 6] {
        b.extend(u.to_le_bytes());
    }
    b.extend(2u32.to_le_bytes());
    for c in [0u32, 2] {
        b.extend(c.to_le_bytes());
    }
    for t in [8u64, 6] {
        b.extend(t.to_le_bytes());
    }
    for o in [0u32, 1, 2] {
        b.extend(o.to_le_bytes());
    }
    b.extend(2u32.to_le_bytes());
    for n in [2u32, 4] {
        b.extend(n.to_le_bytes());
    }
    for c in [5u32, 4] {
        b.extend(c.to_le_bytes());
    }
    fs::write(path, &b).unwrap();

    // `Lm::load` requires `classes.sjc` beside the model file.
    let mut cls = b"SJCL0001".to_vec();
    cls.extend(bopomola_engine::eval::sha256(&b));
    cls.extend(1u32.to_le_bytes()); // k = 1 -> k3 = 4
    cls.extend(0.0f64.to_le_bytes()); // mu = 0.0
    cls.extend((words.len() as u32).to_le_bytes());
    for cid in [0xFFFFu16, 0xFFFF, 0, 0, 0] {
        cls.extend(cid.to_le_bytes());
    }
    for emit in [0.0f64, 0.0, 0.5, 0.25, 0.25] {
        cls.extend(emit.to_le_bytes());
    }
    for _ in 0..16 {
        cls.extend(0.25f64.to_le_bytes());
    }
    fs::write(path.with_file_name("classes.sjc"), cls).unwrap();
}

#[test]
fn builds_loadable_lexbin_predidx_and_lmidx_and_rejects_bad_inputs() {
    let dir = scratch_dir("index-build");
    let lex_dir = dir.join("lexicon");
    fs::create_dir_all(&lex_dir).unwrap();
    write_minimal_lexicon_dir(&lex_dir);

    let lm_path = dir.join("tiny.sjlm");
    write_minimal_sjlm(&lm_path);

    let sjlx = lex_dir.join("lexicon-core.sjlx");
    let sjpi = lex_dir.join("predidx-core.sjpi");
    let sjli = dir.join("tiny.sjli");

    let out = Command::new(BIN)
        .args(["lexbin", "build", "--lexicon"])
        .arg(&lex_dir)
        .arg("--out")
        .arg(&sjlx)
        .output()
        .unwrap();
    assert!(out.status.success(), "lexbin build failed: {}", String::from_utf8_lossy(&out.stderr));
    bopomola_engine::lexbin::check_image(&fs::read(&sjlx).unwrap()).unwrap();
    let lex = load_lexicon(&lex_dir).unwrap();
    assert_eq!(lex.core_source(), "mmap");
    assert!(lex.has(&["ㄋㄧˇ".to_string(), "ㄏㄠˇ".to_string()], "你好"));

    let predidx = |out: &Path| {
        Command::new(BIN)
            .args(["predidx", "build", "--lexicon"])
            .arg(&lex_dir)
            .arg("--lm")
            .arg(&lm_path)
            .arg("--out")
            .arg(out)
            .output()
            .unwrap()
    };
    let out = predidx(&sjpi);
    assert!(out.status.success(), "predidx build failed: {}", String::from_utf8_lossy(&out.stderr));
    let without_classes = Lm::load_opts_mode(&lm_path, false, false, &[], AssetMode::MemoryFirst).unwrap();
    assert!(matches!(
        load_capped_core(&lex, &lex_dir, &without_classes, None),
        Err(Some(bopomola_engine::predidx::PredidxError::ClassHash))
    ));
    drop(without_classes);
    let lm = Lm::load(&lm_path).unwrap();
    let capped = load_capped_core(&lex, &lex_dir, &lm, None).unwrap();
    assert_eq!(capped.index_source(), "mmap");
    drop(capped);
    drop(lex);
    drop(lm);

    let out =
        Command::new(BIN).args(["lmidx", "build", "--lm"]).arg(&lm_path).arg("--out").arg(&sjli).output().unwrap();
    assert!(out.status.success(), "lmidx build failed: {}", String::from_utf8_lossy(&out.stderr));
    bopomola_engine::lmidx::check_file(&lm_path, &sjli).unwrap();

    for input in [&lm_path, &sjlx, &dir.join("classes.sjc"), &lex_dir.join("demote.tsv")] {
        let original = fs::read(input).unwrap();
        let out = predidx(input);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("--out must not overwrite an input"));
        assert_eq!(fs::read(input).unwrap(), original);
    }
    let same_path =
        Command::new(BIN).args(["lmidx", "build", "--lm"]).arg(&lm_path).arg("--out").arg(&lm_path).output().unwrap();
    assert!(!same_path.status.success(), "lmidx build must refuse overwriting --lm");

    let bad_sub = Command::new(BIN).args(["lexbin", "bogus"]).output().unwrap();
    assert!(!bad_sub.status.success());

    let missing_dir = Command::new(BIN)
        .args(["lexbin", "build", "--lexicon"])
        .arg(dir.join("does-not-exist"))
        .arg("--out")
        .arg(dir.join("out.sjlx"))
        .output()
        .unwrap();
    assert!(!missing_dir.status.success());

    let _ = fs::remove_dir_all(&dir);
}
