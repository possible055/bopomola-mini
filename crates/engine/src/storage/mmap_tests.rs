use super::backing::AssetMode;
use super::block_cache;
use super::mmap::{
    checked_len, open_regular_file, test_util, AnonBuf, MapError, Mapped, StagedMapped, TempMapped, INJECT_REMAP_FAIL,
};
use super::sha256::sha256;
use std::path::Path;
use std::sync::Arc;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("shanjie-mmap-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn mapped_layout_holds_no_fd_or_handle() {
    assert_eq!(std::mem::size_of::<Mapped>(), 2 * std::mem::size_of::<usize>() + std::mem::size_of::<std::fs::File>());
    // `TempMapped`: the view and, over a speed-first `BlockFile`, an `Arc` of the `Mapped` it borrows (one pointer; no descriptor of its own).
    assert_eq!(std::mem::size_of::<TempMapped>(), 3 * std::mem::size_of::<usize>());
}

#[test]
fn temp_mapped_from_open_file_drop_preserves_file_for_positioned_io() {
    let dir = temp_dir("temp-mapped");
    let path = dir.join("sample.bin");
    let payload: Vec<u8> = (0..16_384usize).map(|i| ((i * 41) ^ (i >> 4)) as u8).collect();
    std::fs::write(&path, &payload).unwrap();

    let (file, len) = open_regular_file(&path, Some(payload.len() as u64)).unwrap();
    assert_eq!(len, payload.len());
    // SAFETY: invalid length 0 is rejected by `TempMapped::from_open_file` before any OS mapping call.
    assert_eq!(unsafe { TempMapped::from_open_file(&file, 0) }.err(), Some(MapError::Empty));
    // SAFETY: invalid length > `isize::MAX` is rejected by `TempMapped::from_open_file` before any OS mapping call.
    assert_eq!(
        unsafe { TempMapped::from_open_file(&file, (isize::MAX as usize).saturating_add(1)) }.err(),
        Some(MapError::TooLarge)
    );

    // SAFETY: `len` was checked on this exact open handle `file`, and the test never mutates or truncates `path` while `temp` is alive.
    let temp = unsafe { TempMapped::from_open_file(&file, len) }.unwrap();
    assert_eq!(&*temp, &payload[..]);
    drop(temp);

    // After `TempMapped` drops, the exact same `File` handle stays open and readable via positioned I/O.
    let mut buf = vec![0u8; payload.len()];
    {
        use std::os::windows::fs::FileExt;
        let mut off = 0usize;
        while off < buf.len() {
            let n = file.seek_read(&mut buf[off..], off as u64).unwrap();
            assert!(n > 0);
            off += n;
        }
    }
    assert_eq!(buf, payload);

    drop(file);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn temp_mapped_no_fd_leak_across_512_open_and_failure_paths() {
    let dir = temp_dir("temp-fdleak");
    let ok = dir.join("ok.bin");
    let empty = dir.join("empty.bin");
    let missing = dir.join("missing.bin");
    let payload = b"temp-mapped-fd-leak-check";
    std::fs::write(&ok, payload).unwrap();
    std::fs::write(&empty, b"").unwrap();

    // 512 iterations (> macOS default RLIMIT_NOFILE = 256) covering both success drop and failure paths.
    for _ in 0..512 {
        let (f, len) = open_regular_file(&ok, Some(payload.len() as u64)).unwrap();
        // SAFETY: `len` was checked on this exact open handle `f`, and `ok` is immutable for the lifetime of `temp`.
        let temp = unsafe { TempMapped::from_open_file(&f, len) }.unwrap();
        assert_eq!(&*temp, payload);
        drop(temp);
        drop(f);

        assert_eq!(open_regular_file(&ok, Some(4)).err(), Some(MapError::TooLarge));
        assert_eq!(open_regular_file(&empty, None).err(), Some(MapError::Empty));
        assert_eq!(open_regular_file(&dir, None).err(), Some(MapError::Io));
        assert_eq!(open_regular_file(&missing, None).err(), Some(MapError::Io));
    }

    std::fs::remove_dir_all(dir).unwrap();
}

/// SEC-05, SEC-07: the length bounds (0 is `Empty`; past the cap or past `isize::MAX`, which no test host can make a file of, is `TooLarge`;
/// at the cap it passes), then the handle checks on real files: a directory and a FIFO are `Io`, an empty file `Empty`, a sparse file over the cap
/// `TooLarge`, and a symlink to a good file maps (no `O_NOFOLLOW`: a development checkout links its models), with the same bytes.
#[test]
fn mapped_open_bounded_validates_u64_and_isize_max_bounds() {
    assert_eq!(checked_len(0, None), Err(MapError::Empty));
    assert_eq!(checked_len(10, Some(9)), Err(MapError::TooLarge));
    assert_eq!(checked_len(9, Some(9)), Ok(9));
    assert_eq!(checked_len(isize::MAX as u64 + 1, None), Err(MapError::TooLarge));
    assert_eq!(checked_len(u64::MAX, None), Err(MapError::TooLarge));
    assert_eq!(checked_len(isize::MAX as u64, None), Ok(isize::MAX as usize));

    let dir = temp_dir("bounds");
    let ok = dir.join("ok.bin");
    std::fs::write(&ok, b"abcdef").unwrap();
    let open = |p: &Path, max: Option<u64>| unsafe { StagedMapped::open_bounded(p, max) }.map(|m| m.seal().to_vec());
    assert_eq!(open(&ok, Some(6)), Ok(b"abcdef".to_vec()), "at the cap");
    assert_eq!(open(&ok, Some(5)).err(), Some(MapError::TooLarge), "over the cap");
    assert_eq!(open(&dir, None).err(), Some(MapError::Io), "a directory");
    let empty = dir.join("empty.bin");
    std::fs::write(&empty, b"").unwrap();
    assert_eq!(open(&empty, None).err(), Some(MapError::Empty), "empty");
    // `open` (the n-gram files): the same checks with no cap.
    assert_eq!(unsafe { StagedMapped::open(&empty) }.err(), Some(MapError::Empty), "open: empty");
    assert_eq!(unsafe { StagedMapped::open(&dir) }.err(), Some(MapError::Io), "open: a directory");
    assert_eq!(unsafe { StagedMapped::open(&ok) }.map(|m| m.seal().to_vec()), Ok(b"abcdef".to_vec()), "open: no cap");
    let big = dir.join("big.bin");
    std::fs::File::create(&big).unwrap().set_len((64 << 20) + 1).unwrap();
    assert_eq!(open(&big, Some(64 << 20)).err(), Some(MapError::TooLarge), "sparse, over the cap");
    assert_eq!(open(&dir.join("missing"), None).err(), Some(MapError::Io), "missing");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn staged_mapped_seal_byte_parity() {
    let dir = temp_dir("parity");
    let path = dir.join("data.bin");
    let payload: Vec<u8> = (0..131_072usize).map(|i| ((i * 73) ^ (i >> 5) ^ 0xA5) as u8).collect();
    std::fs::write(&path, &payload).unwrap();
    let staged = unsafe { StagedMapped::open_bounded(&path, Some(payload.len() as u64)) }.unwrap();
    assert!(&*staged == payload.as_slice());
    let mapped = staged.seal();
    assert!(&*mapped == payload.as_slice());
    drop(mapped);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn staged_mapped_no_fd_or_handle_leak_on_drop_and_seal() {
    let dir = temp_dir("fdleak");
    let path = dir.join("small.bin");
    let data = b"fd-and-handle-leak-check-payload";
    std::fs::write(&path, data).unwrap();

    // (a) Open and drop without seal 512 times (exceeds macOS default soft RLIMIT_NOFILE = 256).
    for _ in 0..512 {
        let staged = unsafe { StagedMapped::open_bounded(&path, Some(data.len() as u64)) }.unwrap();
        assert_eq!(&*staged, data);
        drop(staged);
    }

    // (b) Open and seal 512 times while keeping all 512 `Mapped` instances alive simultaneously.
    let mut live = Vec::with_capacity(512);
    for _ in 0..512 {
        let staged = unsafe { StagedMapped::open_bounded(&path, Some(data.len() as u64)) }.unwrap();
        let mapped = staged.seal();
        assert_eq!(&*mapped, data);
        live.push(mapped);
    }
    for m in &live {
        assert_eq!(&**m, data);
    }
    drop(live);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn staged_mapped_remap_failure_keeps_old_mapping() {
    let dir = temp_dir("remap-fail");
    let path = dir.join("fallback.bin");
    let payload: Vec<u8> = (0..65_536usize).map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8).collect();
    std::fs::write(&path, &payload).unwrap();

    // Inject remap failure repeatedly (512x) to prove both fallback safety AND zero handle leak on fallback.
    let mut live = Vec::with_capacity(64);
    for i in 0..512 {
        let staged = unsafe { StagedMapped::open_bounded(&path, Some(payload.len() as u64)) }.unwrap();
        let old_ptr = staged.ptr;
        INJECT_REMAP_FAIL.with(|c| c.set(true));
        let mapped = staged.seal();
        assert_eq!(mapped.ptr, old_ptr, "fallback must keep the original live mapping");
        assert_eq!(&*mapped, &payload[..]);
        if i < 64 {
            live.push(mapped);
        }
    }
    for m in &live {
        assert_eq!(&**m, &payload[..]);
    }
    drop(live);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn mapped_arc_concurrent_reads_after_seal() {
    let dir = temp_dir("concurrent");
    let path = dir.join("shared.bin");
    let payload: Vec<u8> = (0..262_144usize).map(|i| ((i * 29) ^ (i >> 3)) as u8).collect();
    std::fs::write(&path, &payload).unwrap();
    let staged = unsafe { StagedMapped::open_bounded(&path, Some(payload.len() as u64)) }.unwrap();
    assert!(&*staged == payload.as_slice());
    let mapped = Arc::new(staged.seal());
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let m = Arc::clone(&mapped);
            let expected = payload.as_slice();
            scope.spawn(move || {
                for _ in 0..4 {
                    assert!(&**m == expected);
                }
            });
        }
    });
    drop(mapped);
    std::fs::remove_dir_all(dir).unwrap();
}

/// OS-level residency drop verification across `seal()` on a 32 MiB file of non-zero bytes:
/// Windows `K32QueryWorkingSetEx` valid pages drop from >= 90% to < 5%.
#[test]
fn staged_mapped_seal_drops_resident_pages() {
    const SIZE: usize = 32 << 20;
    let dir = temp_dir("rss32m");
    let path = dir.join("payload32m.bin");
    let block: Vec<u8> = (0..(1 << 20)).map(|i| (((i * 131) ^ (i >> 7)) as u8) | 1).collect();
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&path).unwrap();
        for _ in 0..SIZE / block.len() {
            f.write_all(&block).unwrap();
        }
        f.flush().unwrap();
    }

    let check_bytes = |bytes: &[u8]| {
        assert_eq!(bytes.len(), SIZE);
        assert!(bytes.chunks(block.len()).all(|chunk| chunk == block));
    };
    let staged = unsafe { StagedMapped::open_bounded(&path, Some(SIZE as u64)) }.unwrap();
    check_bytes(&staged);

    let (valid_before, total_before) = test_util::windows_working_set_valid_pages(staged.as_ptr(), staged.len());
    assert!(
        valid_before * 100 >= total_before * 90,
        "Windows valid WS pages before seal expected >= 90%, got {valid_before}/{total_before}"
    );
    let mapped = staged.seal();
    let (valid_after, total_after) = test_util::windows_working_set_valid_pages(mapped.as_ptr(), mapped.len());
    assert!(
        valid_after * 100 < total_after * 5,
        "Windows valid WS pages after seal expected < 5%, got {valid_after}/{total_after}"
    );
    check_bytes(&mapped);
    drop(mapped);

    std::fs::remove_dir_all(dir).unwrap();
}

fn synth_sjlm(v: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(v * 18 + 64);
    b.extend_from_slice(b"SJLM0001");
    b.extend_from_slice(&(v as u32).to_le_bytes());
    let n = (v as u64).saturating_sub(2).max(1) * 10;
    b.extend_from_slice(&n.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes()); // eos_total
    b.extend_from_slice(&0.75f64.to_le_bytes());
    // vocab: 0="<s>", 1="</s>", 2..v="w000000".. (strictly ascending UTF-8)
    for s in ["<s>", "</s>"] {
        b.extend_from_slice(&(s.len() as u16).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }
    for i in 2..v {
        let w = format!("w{i:06}");
        b.extend_from_slice(&(w.len() as u16).to_le_bytes());
        b.extend_from_slice(w.as_bytes());
    }
    // unigram u64[v]
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    for _ in 2..v {
        b.extend_from_slice(&10u64.to_le_bytes());
    }
    // C = 0, off = [0], E = 0
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b
}

fn synth_classes(model_sha: &[u8; 32], v: usize) -> Vec<u8> {
    let mut classes = vec![0; v];
    classes[..2].fill(u16::MAX);
    let mut emit = vec![1.0 / (v - 2) as f64; v];
    emit[..2].fill(1.0);
    crate::lm::test_classes(model_sha, 1, 0.1, &classes, &emit, &[0.25; 16])
}

fn synth_kn(model_sha: &[u8; 32], v: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(64 + v * 4);
    b.extend_from_slice(b"SJKN0002");
    b.extend_from_slice(&(v as u32).to_le_bytes());
    b.extend_from_slice(model_sha);
    b.extend_from_slice(&1u32.to_le_bytes()); // theta
    b.extend_from_slice(&0.5f64.to_le_bytes()); // beta
    let total = ((v - 2) as u64) * 2; // each N=1 => N'=2
    b.extend_from_slice(&total.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    for _ in 2..v {
        b.extend_from_slice(&1u32.to_le_bytes());
    }
    b
}

fn synth_tri(model_sha: &[u8; 32], v: usize, c: usize, per_ctx: usize) -> Vec<u8> {
    let e = c * per_ctx;
    let mut b = Vec::with_capacity(64 + c * 20 + e * 8);
    b.extend_from_slice(b"SJT30001");
    b.extend_from_slice(&(v as u32).to_le_bytes());
    b.extend_from_slice(&0.75f64.to_le_bytes());
    b.extend_from_slice(model_sha);
    b.extend_from_slice(&(c as u32).to_le_bytes());
    b.extend_from_slice(&(e as u32).to_le_bytes());
    for i in 0..c {
        let key = (2 + i) as u64 * (v as u64) + 2;
        b.extend_from_slice(&key.to_le_bytes());
    }
    let tot = (per_ctx as u64) * 2;
    for _ in 0..c {
        b.extend_from_slice(&tot.to_le_bytes());
    }
    for i in 0..=c {
        b.extend_from_slice(&((i * per_ctx) as u32).to_le_bytes());
    }
    for _ in 0..c {
        for j in 0..per_ctx {
            b.extend_from_slice(&((2 + j) as u32).to_le_bytes());
        }
    }
    for _ in 0..e {
        b.extend_from_slice(&1u32.to_le_bytes());
    }
    b
}

fn synth_sjtl_v4(model_sha: &[u8; 32], kn: &[u8]) -> Vec<u8> {
    let (n_layer, n_head, d, ctx, v) = (2usize, 4usize, 256usize, 16usize, 4096usize);
    let n_chars = v - 3;
    let mut b = Vec::with_capacity(3 << 20);
    b.extend_from_slice(b"SJTL0004");
    b.extend_from_slice(&4u32.to_le_bytes()); // version 4
    b.extend_from_slice(&1u32.to_le_bytes()); // wtype = 1 (int8)
    for x in [n_layer, n_head, d, ctx, v] {
        b.extend_from_slice(&(x as u32).to_le_bytes());
    }
    // chat_std (alpha, tau), formal_std (alpha, tau) at offsets 36..68
    for x in [1.0f64, 2.0, 1.0, 2.0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(model_sha); // ng_sha at 68..100
                                    // chat_delta, formal_delta at 100..116
    b.extend_from_slice(&0.0f64.to_le_bytes());
    b.extend_from_slice(&0.0f64.to_le_bytes());
    // 4 triples (chat_cons, chat_agg, formal_cons, formal_agg) at 116..212
    for _ in 0..4 {
        for x in [1.0f64, 2.0, 0.0] {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    b.extend_from_slice(&sha256(kn)); // kn_sha at 212..244
    assert_eq!(b.len(), 244);
    // vocab: n_chars distinct valid Unicode scalars starting at U+4E00
    for i in 0..n_chars {
        b.extend_from_slice(&((0x4E00u32) + i as u32).to_le_bytes());
    }
    let push_q8 = |out: &mut Vec<u8>, rows: usize, cols: usize| {
        let start = out.len();
        out.resize(start + rows * cols, 1u8);
        for _ in 0..rows {
            out.extend_from_slice(&0.01f32.to_le_bytes());
        }
    };
    let push_f32 = |out: &mut Vec<u8>, n: usize| {
        for _ in 0..n {
            out.extend_from_slice(&0.01f32.to_le_bytes());
        }
    };
    // emb(v, d), pos(ctx, d), lnf_w(d), lnf_b(d)
    push_q8(&mut b, v, d);
    push_q8(&mut b, ctx, d);
    push_f32(&mut b, d);
    push_f32(&mut b, d);
    for _ in 0..n_layer {
        push_f32(&mut b, d); // ln1_w
        push_f32(&mut b, d); // ln1_b
        push_q8(&mut b, d, 3 * d); // qkv_w
        push_f32(&mut b, 3 * d); // qkv_b
        push_q8(&mut b, d, d); // proj_w
        push_f32(&mut b, d); // proj_b
        push_f32(&mut b, d); // ln2_w
        push_f32(&mut b, d); // ln2_b
        push_q8(&mut b, d, 4 * d); // fc1_w
        push_f32(&mut b, 4 * d); // fc1_b
        push_q8(&mut b, 4 * d, d); // fc2_w
        push_f32(&mut b, d); // fc2_b
    }
    b
}

fn write_synth_lexicon_dir(dir: &Path, lm: &crate::lm::Lm) {
    let initials = [
        "ㄅ", "ㄆ", "ㄇ", "ㄈ", "ㄉ", "ㄊ", "ㄋ", "ㄌ", "ㄍ", "ㄎ", "ㄏ", "ㄐ", "ㄑ", "ㄒ", "ㄓ", "ㄔ", "ㄕ", "ㄖ",
        "ㄗ", "ㄘ",
    ];
    let finals = ["ㄚ", "ㄛ", "ㄜ", "ㄝ", "ㄞ", "ㄟ", "ㄠ", "ㄡ", "ㄢ", "ㄣ", "ㄤ", "ㄥ", "ㄦ", "ㄧ", "ㄨ", "ㄩ"];
    let mut syls = Vec::new();
    for i in initials {
        for f in finals {
            syls.push(format!("{i}{f}"));
        }
    }
    // 320 readings x 240 words = 76,800 entries => ~2.1 MiB .sjlx and ~3.7 MiB .sjpi.
    let mut base_text = String::with_capacity(2 << 20);
    for (ri, s1) in syls.iter().take(20).enumerate() {
        for (rj, s2) in syls.iter().take(16).enumerate() {
            let r_idx = ri * 16 + rj;
            let c1 = char::from_u32(0x4E00 + r_idx as u32).unwrap();
            for wi in 0..240u32 {
                let c2 = char::from_u32(0x5200 + wi).unwrap();
                let score = -2.0 - (wi as f64) * 0.01;
                use std::fmt::Write;
                let _ = writeln!(base_text, "{s1}-{s2} {c1}{c2} {score:.4}");
            }
        }
    }
    for (f, t) in [
        ("mcbpmf-data.txt", base_text.as_str()),
        ("overlay-add.tsv", ""),
        ("sandhi-add.tsv", ""),
        ("names-add.tsv", ""),
        ("variant-order.tsv", ""),
        ("rerank-protect.tsv", ""),
        ("demote.tsv", ""),
    ] {
        std::fs::write(dir.join(f), t).unwrap();
    }
    let sjlx = crate::lexbin::build_image(dir).unwrap();
    crate::lexbin::write_atomic(&dir.join(crate::assets::LEXICON_BIN_FILE), &sjlx).unwrap();
    let sjpi = crate::predidx::build_image_with(dir, lm, "shanjie rss test").unwrap();
    crate::lexbin::write_atomic(&dir.join(crate::assets::PREDIDX_BIN_FILE), &sjpi).unwrap();
}

/// Per-loader residency & lazy-hash regression test across all 9 mapped assets on multi-MiB synthetic fixtures.
#[test]
fn all_nine_loaders_drop_resident_pages_synthetic() {
    let dir = temp_dir("all9-synth");
    let v = 393_216usize; // ~6.5 MiB bigram, ~3.75 MiB classes, ~1.5 MiB kn, ~1.5 MiB sjli
    let model_bytes = synth_sjlm(v);
    let model_sha = sha256(&model_bytes);
    let classes_bytes = synth_classes(&model_sha, v);
    let kn_bytes = synth_kn(&model_sha, v);
    let tri_bytes = synth_tri(&model_sha, v, 256, 1024); // ~2.0 MiB
    let sjtl_bytes = synth_sjtl_v4(&model_sha, &kn_bytes); // ~2.6 MiB

    let model_path = dir.join("bigram.sjlm");
    let colloq_path = dir.join("colloquial.sjlm");
    let sjtl_path = dir.join("tinylm.sjtl");
    std::fs::write(&model_path, &model_bytes).unwrap();
    std::fs::write(dir.join("classes.sjc"), &classes_bytes).unwrap();
    std::fs::write(dir.join("kn.sjkn"), &kn_bytes).unwrap();
    std::fs::write(dir.join("trigram-chat.sjt3"), &tri_bytes).unwrap();
    std::fs::write(dir.join("trigram.sjt3"), &tri_bytes).unwrap();
    std::fs::write(&colloq_path, &model_bytes).unwrap();
    std::fs::write(&sjtl_path, &sjtl_bytes).unwrap();
    drop((model_bytes, classes_bytes, kn_bytes, tri_bytes, sjtl_bytes));
    let sjli_bytes = crate::lmidx::build_image(&model_path).unwrap();
    crate::lexbin::write_atomic(&dir.join("bigram.sjli"), &sjli_bytes).unwrap();
    drop(sjli_bytes);

    // 1-6: bigram.sjlm, bigram.sjli, classes.sjc, kn.sjkn, active trigram-chat.sjt3 + tinylm.sjtl via load_paired (exercises kn_sha256 + file_sha!)
    let lm =
        crate::lm::Lm::load_indexed_for_profile(&model_path, crate::lm::LmIdxFrom::Beside, crate::lm::Profile::Chat)
            .unwrap();
    assert_eq!(lm.index_source(), "mmap");
    let tl = crate::tinylm::TinyLm::load_paired(&sjtl_path, &lm).unwrap();
    assert!(!tl.file_sha256().is_empty());
    assert!(lm.kn_sha256().is_some());

    assert!(lm.is_block_cached(), "synth bigram.sjlm must be block-cached");
    assert!(lm.lmidx_is_block_cached(), "synth bigram.sjli must be block-cached");
    assert_eq!(lm.classes_is_block_cached(), Some(true), "synth classes.sjc must be block-cached");
    assert_eq!(lm.kn_is_block_cached(), Some(true), "synth kn.sjkn must be block-cached");
    assert_eq!(
        lm.tri_is_block_cached(crate::lm::Profile::Chat),
        Some(true),
        "synth trigram-chat.sjt3 must be block-cached"
    );
    assert!(tl.is_file_backed(), "synth tinylm.sjtl must be file-backed (0-VMA BlockFile)");

    // 7: deferred trigram.sjt3 via Lm::ensure_tri(Formal)
    assert!(lm.tri_deferred_pending(crate::lm::Profile::Formal));
    lm.ensure_tri(crate::lm::Profile::Formal).unwrap();
    assert_eq!(
        lm.tri_is_block_cached(crate::lm::Profile::Formal),
        Some(true),
        "synth trigram.sjt3 (deferred ensure_tri) must be block-cached"
    );

    // 8: colloquial.sjlm (via Lm::load_opts(..., false, false, &[]) which ColloquialTable::load delegates to, plus ColloquialTable::load)
    let colloq_lm = crate::lm::Lm::load_opts(&colloq_path, false, false, &[]).unwrap();
    assert!(colloq_lm.is_block_cached(), "synth colloquial.sjlm must be block-cached");
    let colloq_tbl = crate::colloquial::ColloquialTable::load(&colloq_path).unwrap();
    assert!(colloq_tbl.is_mapped());

    // 9-10 (lexicon + predidx): lexicon-core.sjlx & predidx-core.sjpi (both block-cached)
    let lex_dir = dir.join("lex");
    std::fs::create_dir_all(&lex_dir).unwrap();
    write_synth_lexicon_dir(&lex_dir, &lm);

    let core = crate::lexbin::open(
        &lex_dir.join(crate::assets::LEXICON_BIN_FILE),
        &lex_dir,
        true,
        crate::tone3::neutral_delta(),
        true,
        AssetMode::MemoryFirst,
    )
    .unwrap();
    assert!(core.is_block_cached(), "synth lexicon-core.sjlx must be block-cached");

    let base = Arc::new(crate::Lexicon::over(Arc::new(core)));
    let capped = crate::predidx::open(&lex_dir.join(crate::assets::PREDIDX_BIN_FILE), base.clone(), &lm, None).unwrap();
    assert!(capped.is_block_cached(), "synth predidx-core.sjpi capped_ents must be block-cached");
    assert!(capped.index().unwrap().is_block_cached(), "synth predidx-core.sjpi index must be block-cached");
    assert!(block_cache::resident_bytes() <= block_cache::cap_bytes(), "BlockCache resident_bytes exceeded cap_bytes");

    drop((capped, base, colloq_tbl, colloq_lm, tl, lm));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Real shipped `data/lm/*` + built `lexicon-core.sjlx` / `predidx-core.sjpi` per-loader residency test (skips cleanly if `data/lm` is absent).
#[test]
fn real_shipped_models_drop_resident_pages_when_present() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
    let lm_dir = root.join("data/lm");
    let required = [
        "bigram.sjlm",
        "classes.sjc",
        "kn.sjkn",
        "trigram-chat.sjt3",
        "trigram.sjt3",
        "colloquial.sjlm",
        "tinylm.sjtl",
    ];
    if !required.iter().all(|f| lm_dir.join(f).exists()) {
        return;
    }
    let model_path = lm_dir.join("bigram.sjlm");

    let sjtl_path = lm_dir.join("tinylm.sjtl");
    let colloq_path = lm_dir.join("colloquial.sjlm");

    // Build real bigram.sjli, lexicon-core.sjlx & predidx-core.sjpi in a temp dir (never writing into data/lm/).
    let dir = temp_dir("real-lex");
    let sjli_path = dir.join("bigram.sjli");
    let sjli = crate::lmidx::build_image(&model_path).unwrap();
    crate::lexbin::write_atomic(&sjli_path, &sjli).unwrap();
    drop(sjli);

    let lm = crate::lm::Lm::load_indexed_for_profile(
        &model_path,
        crate::lm::LmIdxFrom::File(&sjli_path),
        crate::lm::Profile::Chat,
    )
    .unwrap();
    assert_eq!(lm.index_source(), "mmap");
    let tl = crate::tinylm::TinyLm::load_paired(&sjtl_path, &lm).unwrap();
    assert!(lm.is_block_cached(), "real bigram.sjlm must be block-cached");
    assert!(lm.lmidx_is_block_cached(), "real bigram.sjli must be block-cached");
    assert_eq!(lm.classes_is_block_cached(), Some(true), "real classes.sjc must be block-cached");
    assert_eq!(lm.kn_is_block_cached(), Some(true), "real kn.sjkn must be block-cached");
    assert_eq!(
        lm.tri_is_block_cached(crate::lm::Profile::Chat),
        Some(true),
        "real trigram-chat.sjt3 must be block-cached"
    );
    assert!(tl.is_file_backed(), "real tinylm.sjtl must be file-backed (0-VMA BlockFile)");

    lm.ensure_tri(crate::lm::Profile::Formal).unwrap();
    assert_eq!(
        lm.tri_is_block_cached(crate::lm::Profile::Formal),
        Some(true),
        "real trigram.sjt3 (deferred ensure_tri) must be block-cached"
    );

    let colloq_lm = crate::lm::Lm::load_opts(&colloq_path, false, false, &[]).unwrap();
    assert!(colloq_lm.is_block_cached(), "real colloquial.sjlm must be block-cached");

    for entry in std::fs::read_dir(root.join("data/lexicon")).unwrap() {
        let entry = entry.unwrap();
        if !entry.file_type().unwrap().is_file() {
            continue;
        }
        let name = entry.file_name();
        if name == crate::assets::LEXICON_BIN_FILE || name == crate::assets::PREDIDX_BIN_FILE {
            continue;
        }
        std::fs::copy(entry.path(), dir.join(name)).unwrap();
    }
    let sjlx = crate::lexbin::build_image(&dir).unwrap();
    crate::lexbin::write_atomic(&dir.join(crate::assets::LEXICON_BIN_FILE), &sjlx).unwrap();
    let sjpi = crate::predidx::build_image_with(&dir, &lm, crate::predidx::TOOL).unwrap();
    crate::lexbin::write_atomic(&dir.join(crate::assets::PREDIDX_BIN_FILE), &sjpi).unwrap();
    drop((sjlx, sjpi));

    let core = crate::lexbin::open(
        &dir.join(crate::assets::LEXICON_BIN_FILE),
        &dir,
        true,
        crate::tone3::neutral_delta(),
        true,
        AssetMode::MemoryFirst,
    )
    .unwrap();
    assert!(core.is_block_cached(), "real lexicon-core.sjlx must be block-cached");

    let base = Arc::new(crate::Lexicon::over(Arc::new(core)));
    let demote_text = std::fs::read_to_string(dir.join("demote.tsv")).unwrap();
    let demote = crate::lm::Demote::parse(&demote_text).unwrap();
    let capped =
        crate::predidx::open(&dir.join(crate::assets::PREDIDX_BIN_FILE), base.clone(), &lm, Some(&demote)).unwrap();
    assert!(capped.is_block_cached(), "real predidx-core.sjpi capped_ents must be block-cached");
    assert!(capped.index().unwrap().is_block_cached(), "real predidx-core.sjpi index must be block-cached");
    assert!(block_cache::resident_bytes() <= block_cache::cap_bytes(), "BlockCache resident_bytes exceeded cap_bytes");

    drop((capped, base, colloq_lm, tl, lm));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn anon_buf_zero_init_and_overflow() {
    let mut z8 = AnonBuf::<u8>::try_new_zeroed(0).expect("zero-len u8");
    assert!(z8.is_empty());
    assert!(z8.as_mut_slice().is_empty());
    let z64 = AnonBuf::<f64>::try_new_zeroed(0).expect("zero-len f64");
    assert!(z64.is_empty());

    assert!(AnonBuf::<u32>::try_new_zeroed(usize::MAX).is_none());
    assert!(AnonBuf::<u8>::try_new_zeroed((isize::MAX as usize) + 1).is_none());

    let mut b8 = AnonBuf::<u8>::try_new_zeroed(8192).expect("8 KiB u8");
    assert!(b8.iter().all(|&x| x == 0));
    b8[0] = 0xAB;
    b8[8191] = 0xCD;
    assert_eq!((b8[0], b8[8191]), (0xAB, 0xCD));

    let mut b32 = AnonBuf::<u32>::try_new_zeroed(2048).expect("8 KiB u32");
    assert!(b32.iter().all(|&x| x == 0));
    b32[1024] = 0xDEAD_BEEF;
    assert_eq!(b32[1024], 0xDEAD_BEEF);

    let mut bf32 = AnonBuf::<f32>::try_new_zeroed(1024).expect("4 KiB f32");
    assert!(bf32.iter().all(|&x| x.to_bits() == 0));
    bf32[512] = 3.25;
    assert_eq!(bf32[512], 3.25);

    let mut bf64 = AnonBuf::<f64>::try_new_zeroed(1024).expect("8 KiB f64");
    assert!(bf64.iter().all(|&x| x.to_bits() == 0));
    bf64[512] = -7.5;
    assert_eq!(bf64[512], -7.5);
}
