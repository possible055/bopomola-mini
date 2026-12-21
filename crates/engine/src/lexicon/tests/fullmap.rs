use crate::block_cache::{self, BlockFile, LocalBlocks, BLOCK_SIZE};
use crate::engine::{AssetMode, Engine, Key, Layout, LEXICON_BIN_FILE, PREDIDX_BIN_FILE};
use crate::lm::Profile;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("shanjie-fullmap-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn file_backed(path: &Path) -> BlockFile {
    let (f, len) = crate::mmap::open_regular_file(path, None).unwrap();
    BlockFile::from_open_file(Arc::new(f), len)
}

fn whole_mapped(path: &Path) -> BlockFile {
    // SAFETY: a test file nothing rewrites while it is mapped.
    let staged = unsafe { crate::mmap::StagedMapped::open_bounded(path, None) }.unwrap();
    BlockFile::from_mapped(staged.seal())
}

/// The panic message of `f`, or `None` when it returns.
fn panic_of(f: impl FnOnce()) -> Option<String> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    r.err().map(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

/// Every read API on a whole-file mapping returns what it returns on the same file read through `BlockCache`: offsets around the block
/// edges, at the end of the file and across blocks; out of bounds and a length that overflows fail on both, with the same message.
#[test]
fn mapped_and_cached_backings_read_the_same_bytes() {
    // `panic_of` swaps the process-wide panic hook: run alone in a child so no other test's hook is touched.
    if !in_child("lexicon::tests::fullmap::mapped_and_cached_backings_read_the_same_bytes") {
        return;
    }
    let dir = temp_dir("bytes");
    let len = BLOCK_SIZE * 3 + 137;
    let bytes: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(131)) ^ (i >> 5) ^ 0x5A) as u8).collect();
    let path = dir.join("a.bin");
    std::fs::write(&path, &bytes).unwrap();
    let (c, m) = (file_backed(&path), whole_mapped(&path));
    assert!(m.is_mapped() && !c.is_mapped());
    assert_eq!(m.mapped_slice(), Some(&bytes[..]));
    assert_eq!(c.mapped_slice(), None);
    assert_eq!((c.len(), m.len()), (len, len));
    let mut offs = vec![
        0usize,
        1,
        2,
        3,
        len - 9,
        len - 8,
        len - 4,
        len - 3,
        len - 2,
        len - 1,
        len,
        len + 1,
        usize::MAX - 2,
        usize::MAX,
    ];
    for b in 1..=3 {
        offs.extend((BLOCK_SIZE * b).saturating_sub(9)..=BLOCK_SIZE * b + 9);
    }
    let lens = [0usize, 1, 2, 3, 4, 7, 8, 9, 64, BLOCK_SIZE - 1, BLOCK_SIZE, BLOCK_SIZE + 1, 2 * BLOCK_SIZE + 5, len];
    let (mut lc, mut lm) = (LocalBlocks::new(2), LocalBlocks::new(2));
    for &off in &offs {
        for &n in &lens {
            let ok = off.checked_add(n).is_some_and(|e| e <= len);
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let (ra, rb) = (c.try_read_exact_at(off, &mut a), m.try_read_exact_at(off, &mut b));
            assert_eq!((ra.is_ok(), rb.is_ok()), (ok, ok), "try_read_exact_at {off} {n}");
            assert_eq!(a, b, "try_read_exact_at {off} {n}");
            if ok {
                assert_eq!(a, bytes[off..off + n], "try_read_exact_at {off} {n}");
            }
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let (ra, rb) = (c.try_read_direct_exact_at(off, &mut a), m.try_read_direct_exact_at(off, &mut b));
            assert_eq!((ra.is_ok(), rb.is_ok(), a == b), (ok, ok, true), "try_read_direct_exact_at {off} {n}");
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let pa = panic_of(|| c.read_exact_at(off, &mut a));
            let pb = panic_of(|| m.read_exact_at(off, &mut b));
            assert_eq!((pa.is_none(), &pa), (ok, &pb), "read_exact_at {off} {n}");
            assert_eq!(a, b);
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let pa = panic_of(|| c.read_direct_exact_at(off, &mut a));
            let pb = panic_of(|| m.read_direct_exact_at(off, &mut b));
            assert_eq!((pa.is_none(), &pa), (ok, &pb), "read_direct_exact_at {off} {n}");
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let pa = panic_of(|| lc.read_exact_at(&c, off, &mut a));
            let pb = panic_of(|| lm.read_exact_at(&m, off, &mut b));
            assert_eq!((pa.is_none(), &pa, a == b), (ok, &pb, true), "LocalBlocks::read_exact_at {off} {n}");
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let (mut na, mut nb) = (0, 0);
            let pa = panic_of(|| na = c.read_chunk(off, &mut a));
            let pb = panic_of(|| nb = m.read_chunk(off, &mut b));
            assert_eq!((&pa, na, &a), (&pb, nb, &b), "read_chunk {off} {n}");
            if off <= len {
                let t: Vec<u8> = bytes[off.min(len)..(off + n.min(len - off)).min(len)].to_vec();
                for target in [t.clone(), [t.clone(), vec![0]].concat(), vec![0xFF; n.min(9)], Vec::new()] {
                    let ok_cmp = off.checked_add(n).is_some_and(|e| e <= len);
                    let (mut oa, mut ob) = (None, None);
                    let pa = panic_of(|| oa = Some(c.cmp_bytes_at(off, n, &target)));
                    let pb = panic_of(|| ob = Some(m.cmp_bytes_at(off, n, &target)));
                    assert_eq!((&pa, oa), (&pb, ob), "cmp_bytes_at {off} {n} ok={ok_cmp}");
                }
            }
        }
        macro_rules! same {
            ($name:literal, $f:expr) => {{
                let (mut va, mut vb) = (None, None);
                let pa = panic_of(|| va = Some($f(&c)));
                let pb = panic_of(|| vb = Some($f(&m)));
                assert_eq!((&pa, &va), (&pb, &vb), "{} {off}", $name);
            }};
        }
        same!("read_u8", |f: &BlockFile| f.read_u8(off));
        same!("read_u16_le", |f: &BlockFile| f.read_u16_le(off));
        same!("read_u24_le", |f: &BlockFile| f.read_u24_le(off));
        same!("read_u32_le", |f: &BlockFile| f.read_u32_le(off));
        same!("read_u64_le", |f: &BlockFile| f.read_u64_le(off));
        same!("read_f64_le", |f: &BlockFile| f.read_f64_le(off).to_bits());
        same!("read_array<3>", |f: &BlockFile| f.read_array::<3>(off));
        same!("read_array<16>", |f: &BlockFile| f.read_array::<16>(off));
    }
    assert_eq!(c.stream_sha256_hex().unwrap(), m.stream_sha256_hex().unwrap());
    drop((c, m));
    std::fs::remove_dir_all(dir).unwrap();
}

/// `binary_search_*` give the same result on both backings, for keys present, absent, below the first and above the last, with the
/// table across block edges and at the end of the file.
#[allow(dropping_copy_types)]
#[test]
fn binary_searches_agree_on_both_backings() {
    // `panic_of` swaps the process-wide panic hook: run alone in a child (see above).
    if !in_child("lexicon::tests::fullmap::binary_searches_agree_on_both_backings") {
        return;
    }
    let dir = temp_dir("bsearch");
    let n = 3000usize; // 4-byte entries span three blocks; 8-byte ones six
    let keys: Vec<u64> = (0..n as u64).map(|i| i * 7 + 3).collect();
    let mut u24 = Vec::new();
    let mut u32s = Vec::new();
    let mut low24 = Vec::new();
    let mut u64s = Vec::new();
    for (i, &k) in keys.iter().enumerate() {
        u24.extend_from_slice(&(k as u32).to_le_bytes()[..3]);
        u32s.extend_from_slice(&(k as u32).to_le_bytes());
        low24.extend_from_slice(&((k as u32) | ((i as u32 % 251) << 24)).to_le_bytes());
        u64s.extend_from_slice(&(k << 20).to_le_bytes());
    }
    let pad = 11usize; // the tables do not start on a block edge
    let mut targets: Vec<u64> = vec![0, 1, 2, 3, 4, 10, keys[n - 1], keys[n - 1] + 1, keys[n - 1] + 100];
    targets.extend(keys.iter().step_by(97).flat_map(|&k| [k, k + 1, k.saturating_sub(1)]));
    for (name, table) in [("u24", &u24), ("u32", &u32s), ("low24", &low24), ("u64", &u64s)] {
        let path = dir.join(format!("{name}.bin"));
        let mut bytes = vec![0xA5u8; pad];
        bytes.extend_from_slice(table);
        std::fs::write(&path, &bytes).unwrap();
        let (c, m) = (file_backed(&path), whole_mapped(&path));
        for &t in &targets {
            for &cnt in &[n, n - 1, 1, 0] {
                match name {
                    "u24" => assert_eq!(
                        c.binary_search_u24_le(pad, cnt, t as u32),
                        m.binary_search_u24_le(pad, cnt, t as u32),
                        "{name} {t} {cnt}"
                    ),
                    "u32" => assert_eq!(
                        c.binary_search_u32_le(pad, cnt, t as u32),
                        m.binary_search_u32_le(pad, cnt, t as u32),
                        "{name} {t} {cnt}"
                    ),
                    "low24" => assert_eq!(
                        c.binary_search_u32_low24_le(pad, cnt, t as u32),
                        m.binary_search_u32_low24_le(pad, cnt, t as u32),
                        "{name} {t} {cnt}"
                    ),
                    _ => assert_eq!(
                        c.binary_search_u64_le(pad, cnt, t << 20),
                        m.binary_search_u64_le(pad, cnt, t << 20),
                        "{name} {t} {cnt}"
                    ),
                }
            }
        }
        // A table that runs past the end of the file fails the same way on both.
        let over = (bytes.len() - pad) / 3 + 5;
        let pa = panic_of(|| drop(c.binary_search_u24_le(pad, over, u32::MAX >> 8)));
        let pb = panic_of(|| drop(m.binary_search_u24_le(pad, over, u32::MAX >> 8)));
        assert_eq!(pa, pb, "{name}: past the end");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn shipping_lm_files(root: &Path) -> Vec<PathBuf> {
    let names = [
        "bigram.sjlm",
        "classes.sjc",
        "kn.sjkn",
        "trigram.sjt3",
        "trigram-chat.sjt3",
        "tinylm.sjtl",
        "colloquial.sjlm",
    ];
    let v: Vec<PathBuf> = names.iter().map(|n| root.join("data/lm").join(n)).collect();
    for p in &v {
        assert!(p.is_file(), "missing model file {}: run scripts/fetch-models.ps1 first", p.display());
    }
    v
}

/// What the child reports: each file's backing after the run, and the cache's hit and miss increments and resident bytes.
struct CacheUse {
    backings: Vec<(&'static str, Option<bool>)>,
    tinylm_mapped: Option<bool>,
    lexicon_block_cached: bool,
    hits: u64,
    misses: u64,
    resident: usize,
}

/// A data folder with the lexicon files, `lexicon-core.sjlx` and `predidx-core.sjpi`, and a model folder with the shipping model files
/// and `bigram.sjli`, as the App bundles them (scripts/build-app.sh builds the three files); then, with the cache emptied, an engine in
/// `mode` loads the model, the small model and the colloquial table, types a word with the prediction row on, runs the rerank job,
/// switches profile (the other trigram table is opened by `ensure_tri`) and types again.
fn engine_cache_use(mode: AssetMode) -> CacheUse {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let files = shipping_lm_files(&root);
    let dir = temp_dir("engine");
    let (lex, lmd) = (dir.join("lex"), dir.join("lm"));
    std::fs::create_dir_all(&lex).unwrap();
    std::fs::create_dir_all(&lmd).unwrap();
    for entry in std::fs::read_dir(root.join("data/lexicon")).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), lex.join(entry.file_name())).unwrap();
        }
    }
    for f in &files {
        let to = lmd.join(f.file_name().unwrap());
        if std::fs::hard_link(f, &to).is_err() {
            std::fs::copy(f, &to).unwrap();
        }
    }
    let model = lmd.join("bigram.sjlm");
    crate::lexbin::write_atomic(&lex.join(LEXICON_BIN_FILE), &crate::lexbin::build_image(&lex).unwrap()).unwrap();
    crate::lexbin::write_atomic(&lmd.join("bigram.sjli"), &crate::lmidx::build_image(&model).unwrap()).unwrap();
    crate::lexbin::write_atomic(&lex.join(PREDIDX_BIN_FILE), &crate::predidx::build_image(&lex, &model).unwrap())
        .unwrap();

    block_cache::purge_all();
    let (h0, m0) = block_cache::stats();
    let mut e = Engine::new_with_mode(&lex, Layout::Standard, None, mode).unwrap();
    e.set_profile(Profile::Chat).unwrap();
    e.load_lm(&model).unwrap();
    e.load_tinylm(&lmd.join("tinylm.sjtl")).unwrap();
    e.load_colloquial(&lmd.join("colloquial.sjlm")).unwrap();
    assert_eq!(
        (e.lexicon_source(), e.predidx_source(), e.lmidx_source()),
        ("mmap", "mmap", "mmap"),
        "premise: the three built files are read"
    );
    e.set_prediction(true).unwrap();
    let typ = |e: &mut Engine| {
        // 測試: ㄘㄜˋ ㄕˋ
        for c in "ㄘㄜˋㄕˋ".chars() {
            let k = Layout::Standard.key_of_symbol(c).or_else(|| Layout::Standard.key_of_tone(c)).unwrap();
            e.key(Key::ch(k, 0)).unwrap();
        }
        if let Some(job) = e.take_rerank_job() {
            let r = job.run();
            e.apply_rerank(r).unwrap();
        }
    };
    typ(&mut e);
    e.set_profile(Profile::Formal).unwrap();
    typ(&mut e);
    let backings = e.file_backings();
    let tinylm_mapped = e.tinylm_is_mapped();
    let lexicon_block_cached = e.lexicon_is_block_cached();
    let (h1, m1) = block_cache::stats();
    let resident = block_cache::resident_bytes();
    drop(e);
    std::fs::remove_dir_all(dir).unwrap();
    CacheUse { backings, tinylm_mapped, lexicon_block_cached, hits: h1 - h0, misses: m1 - m0, resident }
}

/// Runs `name` alone in a single-threaded child (the cache and its counters are the process's: other tests running in parallel move
/// them), as `cache_hard_cap_holds_above_32mib_scan` does; `true` in the child itself.
fn in_child(name: &str) -> bool {
    if std::env::var_os("SHANJIE_FULLMAP_CHILD").is_some() {
        return true;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1", "--nocapture"])
        .env("SHANJIE_FULLMAP_CHILD", "1")
        .output()
        .expect("spawn the isolated child");
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    assert!(
        out.status.success(),
        "isolated child {name} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    false
}

const FILES: [&str; 8] = [
    "bigram.sjlm",
    "bigram.sjli",
    "classes.sjc",
    "kn.sjkn",
    "trigram.sjt3",
    "trigram-chat.sjt3",
    "predidx-core.sjpi",
    "colloquial.sjlm",
];

fn check_backings(u: &CacheUse, mapped: bool) {
    let got: Vec<&str> = u.backings.iter().map(|(n, _)| *n).collect();
    assert_eq!(got.len(), FILES.len(), "{got:?}");
    for f in FILES {
        assert!(got.contains(&f), "{f} missing from {got:?}");
    }
    for (name, b) in &u.backings {
        assert_eq!(
            *b,
            Some(mapped),
            "{name}: {}",
            if mapped { "a whole-file mapping" } else { "read through BlockCache" }
        );
    }
}

#[test]
fn speed_first_engine_maps_every_file_and_never_uses_the_block_cache() {
    if !in_child("lexicon::tests::fullmap::speed_first_engine_maps_every_file_and_never_uses_the_block_cache") {
        return;
    }
    let u = engine_cache_use(AssetMode::SpeedFirst);
    eprintln!("speed first: hits {} misses {} resident {}", u.hits, u.misses, u.resident);
    check_backings(&u, true);
    assert_eq!(u.tinylm_mapped, Some(true), "speed first keeps tinylm.sjtl mapped");
    assert!(!u.lexicon_block_cached, "speed first keeps lexicon-core.sjlx mapped");
    assert_eq!((u.hits, u.misses, u.resident), (0, 0, 0), "speed first must not touch BlockCache");
}

#[test]
fn memory_first_engine_maps_no_file_and_reads_through_the_block_cache() {
    if !in_child("lexicon::tests::fullmap::memory_first_engine_maps_no_file_and_reads_through_the_block_cache") {
        return;
    }
    let u = engine_cache_use(AssetMode::MemoryFirst);
    eprintln!("memory first: hits {} misses {} resident {}", u.hits, u.misses, u.resident);
    check_backings(&u, false);
    assert_eq!(u.tinylm_mapped, Some(false), "memory first streams tinylm.sjtl");
    assert!(u.lexicon_block_cached, "memory first reads lexicon-core.sjlx through BlockCache");
    assert!(
        u.hits + u.misses > 0 && u.resident > 0,
        "memory first reads through BlockCache: hits {} misses {} resident {}",
        u.hits,
        u.misses,
        u.resident
    );
}

#[test]
fn hybrid_engine_maps_only_tinylm_and_reads_the_rest_through_the_block_cache() {
    if !in_child("lexicon::tests::fullmap::hybrid_engine_maps_only_tinylm_and_reads_the_rest_through_the_block_cache") {
        return;
    }
    let u = engine_cache_use(AssetMode::Hybrid);
    eprintln!("hybrid: hits {} misses {} resident {}", u.hits, u.misses, u.resident);
    check_backings(&u, false);
    assert_eq!(u.tinylm_mapped, Some(true), "hybrid keeps tinylm.sjtl mapped");
    assert!(u.lexicon_block_cached, "hybrid reads lexicon-core.sjlx through BlockCache");
    assert!(
        u.hits + u.misses > 0 && u.resident > 0,
        "hybrid reads non-TinyLM files through BlockCache: hits {} misses {} resident {}",
        u.hits,
        u.misses,
        u.resident
    );
}
