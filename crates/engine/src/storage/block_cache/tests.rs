use super::*;
use crate::storage::backing::MappedBytes;
use crate::storage::mmap::open_regular_file;
use crate::storage::sha256::{Sha256, sha256_hex};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("shanjie-bc-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_block_file(path: &std::path::Path) -> BlockFile {
    let (f, len) = open_regular_file(path, None).unwrap();
    BlockFile::from_open_file(Arc::new(f), len)
}

/// PERKEY-LOOKUP-1 §3.1: reads through `LocalBlocks` are the cache's reads, byte for byte, across blocks and the tail, with as few slots
/// as one (every fill evicts) and more slots than blocks, two files side by side in one set of copies; out of bounds panics like the cache.
#[test]
fn local_blocks_read_what_the_cache_reads() {
    let dir = temp_dir("local");
    let len = BLOCK_SIZE * 3 + 137;
    let (pa, pb) = (dir.join("a.bin"), dir.join("b.bin"));
    let payload =
        |salt: usize| -> Vec<u8> { (0..len).map(|i| ((i.wrapping_mul(131 + salt)) ^ (i >> 5) ^ 0x5A) as u8).collect() };
    std::fs::write(&pa, payload(0)).unwrap();
    std::fs::write(&pb, payload(7)).unwrap();
    let (fa, fb) = (open_block_file(&pa), open_block_file(&pb));
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for slots in [1usize, 2, 3, 16] {
        let mut lb = LocalBlocks::new(slots);
        for k in 0..4000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = if k % 3 == 0 { &fb } else { &fa };
            let n = ((x >> 33) as usize) % (2 * BLOCK_SIZE + 20);
            let off = ((x >> 11) as usize) % (len - n + 1);
            let (mut want, mut got) = (vec![0u8; n], vec![0u8; n]);
            f.read_exact_at(off, &mut want);
            lb.read_exact_at(f, off, &mut got);
            assert_eq!(got, want, "slots {slots} off {off} len {n}");
        }
        assert_eq!(lb.read_u32_le(&fa, len - 4), u32::from_le_bytes(payload(0)[len - 4..].try_into().unwrap()));
        assert_eq!(
            lb.read_array::<5>(&fb, BLOCK_SIZE - 2),
            <[u8; 5]>::try_from(&payload(7)[BLOCK_SIZE - 2..BLOCK_SIZE + 3]).unwrap()
        );
        for (off, n) in [(len - 3, 4usize), (len, 1), (usize::MAX - 1, 4)] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut lb = LocalBlocks::new(slots);
                let mut d = vec![0u8; n];
                lb.read_exact_at(&fa, off, &mut d);
            }));
            assert!(r.is_err(), "out of bounds read off {off} len {n} must panic");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cross_block_tail_overflow_and_empty_reads() {
    let dir = temp_dir("bounds");
    let path = dir.join("payload.bin");
    // 3 full blocks + 137-byte tail.
    let len = BLOCK_SIZE * 3 + 137;
    let payload: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(131)) ^ (i >> 5) ^ 0x5A) as u8).collect();
    std::fs::write(&path, &payload).unwrap();
    let bf = open_block_file(&path);
    assert_eq!(bf.len(), len);

    // Straddling 4096 boundary.
    let mut buf = [0u8; 16];
    bf.try_read_exact_at(BLOCK_SIZE - 8, &mut buf).unwrap();
    assert_eq!(&buf, &payload[BLOCK_SIZE - 8..BLOCK_SIZE + 8]);

    // Multi-block span covering blocks 0..3 into tail (4046..12338 <= 12425).
    let mut span = vec![0u8; BLOCK_SIZE * 2 + 100];
    bf.try_read_exact_at(BLOCK_SIZE - 50, &mut span).unwrap();
    assert_eq!(&span, &payload[BLOCK_SIZE - 50..BLOCK_SIZE - 50 + span.len()]);

    // Tail block exact end.
    let mut tail = vec![0u8; 137];
    bf.try_read_exact_at(BLOCK_SIZE * 3, &mut tail).unwrap();
    assert_eq!(&tail, &payload[BLOCK_SIZE * 3..]);

    // Empty reads: allowed at off <= len, rejected at off > len.
    assert_eq!(bf.try_read_exact_at(0, &mut []), Ok(()));
    assert_eq!(bf.try_read_exact_at(len, &mut []), Ok(()));
    assert_eq!(bf.try_read_exact_at(len + 1, &mut []), Err(BlockError::Io));
    assert_eq!(bf.try_read_exact_at(usize::MAX, &mut []), Err(BlockError::Io));

    // Overflow & OOB rejection.
    let mut one = [0u8; 1];
    assert_eq!(bf.try_read_exact_at(len, &mut one), Err(BlockError::Io));
    assert_eq!(bf.try_read_exact_at(usize::MAX, &mut one), Err(BlockError::Io));
    let mut two = [0u8; 2];
    assert_eq!(bf.try_read_exact_at(len - 1, &mut two), Err(BlockError::Io));

    // Primitive readers across boundary.
    for off in [BLOCK_SIZE - 1, BLOCK_SIZE - 2, BLOCK_SIZE - 3, BLOCK_SIZE - 4, BLOCK_SIZE - 7] {
        assert_eq!(bf.read_u8(off), payload[off]);
        assert_eq!(bf.read_u16_le(off), u16::from_le_bytes(payload[off..off + 2].try_into().unwrap()));
        assert_eq!(bf.read_u24_le(off), u32::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], 0]));
        assert_eq!(bf.read_u32_le(off), u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()));
        assert_eq!(bf.read_u64_le(off), u64::from_le_bytes(payload[off..off + 8].try_into().unwrap()));
    }

    // cmp_bytes_at across boundary.
    assert_eq!(bf.cmp_bytes_at(BLOCK_SIZE - 10, 20, &payload[BLOCK_SIZE - 10..BLOCK_SIZE + 10]), Ordering::Equal);
    let mut alt = payload[BLOCK_SIZE - 10..BLOCK_SIZE + 10].to_vec();
    alt[15] = alt[15].wrapping_add(1);
    assert_eq!(bf.cmp_bytes_at(BLOCK_SIZE - 10, 20, &alt), payload[BLOCK_SIZE + 5].cmp(&alt[15]));

    // read_chunk sequential copy-out parity.
    let mut collected = Vec::new();
    let mut off = 0usize;
    let mut chunk = [0u8; 1024];
    while off < bf.len() {
        let n = bf.read_chunk(off, &mut chunk);
        assert!(n > 0);
        collected.extend_from_slice(&chunk[..n]);
        off += n;
    }
    assert_eq!(collected, payload);

    drop(bf);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn eintr_short_read_and_invalid_return_loop() {
    let src: Vec<u8> = (0..100u8).collect();
    let mut out = vec![0u8; 100];
    let mut step = 0usize;
    // Simulates EINTR interspersed with 7-byte short reads.
    read_exact_loop(10, &mut out, |buf, off| {
        step += 1;
        if step % 3 == 1 {
            return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "eintr"));
        }
        let pos = (off - 10) as usize;
        let n = 7.min(buf.len());
        buf[..n].copy_from_slice(&src[pos..pos + n]);
        Ok(n)
    })
    .unwrap();
    assert_eq!(out, src);

    // Unexpected EOF (n == 0) before completion fails closed.
    let mut out2 = [0u8; 16];
    let mut first = true;
    let res = read_exact_loop(0, &mut out2, |buf, _| {
        if first {
            first = false;
            buf[..4].copy_from_slice(&[1, 2, 3, 4]);
            Ok(4)
        } else {
            Ok(0)
        }
    });
    assert_eq!(res, Err(BlockError::Io));

    // Bogus kernel return n > remaining fails closed.
    let mut out3 = [0u8; 8];
    let res = read_exact_loop(0, &mut out3, |buf, _| Ok(buf.len() + 1));
    assert_eq!(res, Err(BlockError::Io));

    // Non-Interrupted I/O error fails closed.
    let res = read_exact_loop(0, &mut out3, |_, _| Err(std::io::Error::other("boom")));
    assert_eq!(res, Err(BlockError::Io));
}

#[test]
fn binary_search_u24_u32_u64_straddling_4096_boundaries() {
    let dir = temp_dir("bsearch");

    // u24: choose base_off so element `hi - 1` straddles 4095..4097 and interior elements straddle too.
    for base_off in [4090usize, 4091, 4092, 4093, 4094, 4095, 0] {
        for n in [0usize, 1, 2, 3, 4, 17, 1500, 3000] {
            let mut data = vec![0xCCu8; base_off];
            let vals: Vec<u32> = (0..n).map(|i| (i as u32) * 3 + 10).collect();
            for &v in &vals {
                data.extend_from_slice(&v.to_le_bytes()[..3]);
            }
            data.extend_from_slice(&[0xDD; 17]);
            let p = dir.join(format!("u24_{base_off}_{n}.bin"));
            std::fs::write(&p, &data).unwrap();
            let bf = open_block_file(&p);
            for (i, &v) in vals.iter().enumerate() {
                assert_eq!(bf.binary_search_u24_le(base_off, n, v), Ok(i));
                assert_eq!(bf.binary_search_u24_le(base_off, n, v - 1), Err(i));
                assert_eq!(bf.binary_search_u24_le(base_off, n, v + 1), Err(i + 1));
            }
            assert_eq!(bf.binary_search_u24_le(base_off, n, 0), Err(0));
            assert_eq!(bf.binary_search_u24_le(base_off, n, 0x00FF_FFFF), Err(n));

            let fence = Fence::new(base_off, 3, n, |i| vals[i]);
            let keys: Vec<[u8; 4]> = vals.iter().map(|v| v.to_be_bytes()).collect();
            let rows = keys.iter().enumerate().map(|(i, k)| (i as u32, base_off + 3 * i, &k[..]));
            let str_fence = StrFence::new(rows);
            let raw = MappedBytes::Cached(bf);
            for run in [0..n, n / 3..n, 0..n / 2, n / 3..n / 2, n / 2..n / 2] {
                for (i, &v) in vals.iter().enumerate() {
                    let want = run.contains(&i).then_some(i);
                    assert_eq!(raw.find_u24(base_off, run.clone(), v, Some(&fence)), want);
                    assert_eq!(raw.find_u24(base_off, run.clone(), v + 1, Some(&fence)), None);
                    let page = str_fence.narrow(run.clone(), &v.to_be_bytes());
                    assert_eq!(page.contains(&i).then_some(i), want);
                    assert!(page.start >= run.start && page.end <= run.end && 3 * page.len() <= BLOCK_SIZE + 2);
                }
            }
        }
    }

    // u32: unaligned base_off so elements (including last element hi - 1) straddle 4095..4098.
    for base_off in [4089usize, 4093, 4094, 4095, 0] {
        for n in [0usize, 1, 2, 3, 1050] {
            let mut data = vec![0xAAu8; base_off];
            let vals: Vec<u32> = (0..n).map(|i| (i as u32) * 5 + 100).collect();
            for &v in &vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let packed_off = data.len();
            for (i, &v) in vals.iter().enumerate() {
                data.extend_from_slice(&(v | u32::from(255 - i as u8) << 24).to_le_bytes());
            }
            data.extend_from_slice(&[0xBB; 11]);
            let p = dir.join(format!("u32_{base_off}_{n}.bin"));
            std::fs::write(&p, &data).unwrap();
            let bf = open_block_file(&p);
            let packed = MappedBytes::Cached(bf.clone());
            for (i, &v) in vals.iter().enumerate() {
                assert_eq!(bf.binary_search_u32_le(base_off, n, v), Ok(i));
                assert_eq!(bf.binary_search_u32_le(base_off, n, v - 1), Err(i));
                assert_eq!(bf.binary_search_u32_le(base_off, n, v + 1), Err(i + 1));
                assert_eq!(packed.binary_search_low24(packed_off, n, v), Ok((i, 255 - i as u8)));
                assert_eq!(packed.binary_search_low24(packed_off, n, v - 1), Err(i));
                assert_eq!(packed.binary_search_low24(packed_off, n, v + 1), Err(i + 1));
            }
            assert_eq!(bf.binary_search_u32_le(base_off, n, 0), Err(0));
            assert_eq!(packed.binary_search_low24(packed_off, n, u32::MAX), Err(n));
        }
    }

    // u64: unaligned base_off so elements (including hi - 1) straddle 4095..4102.
    for base_off in [4085usize, 4089, 4093, 4095, 0] {
        for n in [0usize, 1, 2, 3, 600] {
            let mut data = vec![0x55u8; base_off];
            let vals: Vec<u64> = (0..n).map(|i| (i as u64) * 7 + (1u64 << 40)).collect();
            for &v in &vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            data.extend_from_slice(&[0x66; 9]);
            let p = dir.join(format!("u64_{base_off}_{n}.bin"));
            std::fs::write(&p, &data).unwrap();
            let bf = open_block_file(&p);
            for (i, &v) in vals.iter().enumerate() {
                assert_eq!(bf.binary_search_u64_le(base_off, n, v), Ok(i));
                assert_eq!(bf.binary_search_u64_le(base_off, n, v - 1), Err(i));
                assert_eq!(bf.binary_search_u64_le(base_off, n, v + 1), Err(i + 1));
            }
            assert_eq!(bf.binary_search_u64_le(base_off, n, 0), Err(0));
        }
    }

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn inflated_len_unexpected_eof_fails_closed_without_publishing_block() {
    let dir = temp_dir("inflated");
    let path = dir.join("short.bin");
    let actual_len = BLOCK_SIZE + 123;
    std::fs::write(&path, vec![0x42u8; actual_len]).unwrap();
    let (f, _) = open_regular_file(&path, None).unwrap();
    // Deliberately inflate length by 4096 bytes to force unexpected EOF on block 1 and block 2.
    let bf = BlockFile::from_open_file(Arc::new(f), actual_len + BLOCK_SIZE);

    // Block 0 is completely present on disk -> succeeds.
    assert_eq!(bf.read_u8(0), 0x42);

    // Block 1 expects 4096 bytes (since inflated len > 8192), but disk only has 123 bytes -> Err(BlockError::Io).
    let mut buf = [0x99u8; 16];
    assert_eq!(bf.try_read_exact_at(BLOCK_SIZE, &mut buf), Err(BlockError::Io));
    assert_eq!(buf, [0x99u8; 16], "failed read must not modify caller buffer");

    // Block 1 must NOT have been published into the cache (repeating must still fail closed).
    let key = (bf.file_id, 1u64);
    let h = hash_key(key.0, key.1);
    {
        let g = lock_shard(&global_cache().shards[shard_of(h)].0);
        assert!(g.ht_find(key, h).is_none(), "failed block must never be published into cache");
    }
    assert_eq!(bf.try_read_exact_at(BLOCK_SIZE, &mut buf), Err(BlockError::Io));

    // Block 2 is entirely past actual EOF -> Err(BlockError::Io), also unpublished.
    assert_eq!(bf.try_read_exact_at(BLOCK_SIZE * 2, &mut buf), Err(BlockError::Io));
    let key2 = (bf.file_id, 2u64);
    let h2 = hash_key(key2.0, key2.1);
    {
        let g = lock_shard(&global_cache().shards[shard_of(h2)].0);
        assert!(g.ht_find(key2, h2).is_none(), "past-EOF block must never be published into cache");
    }

    // stream_sha256_hex also fails closed on inflated length.
    assert_eq!(bf.stream_sha256_hex(), Err(BlockError::Io));

    drop(bf);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn windows_file_share_read_rejects_concurrent_write_open() {
    let dir = temp_dir("winshare");
    let path = dir.join("readonly.bin");
    std::fs::write(&path, vec![0x33u8; BLOCK_SIZE]).unwrap();
    let bf = open_block_file(&path);
    assert_eq!(bf.read_u8(0), 0x33);

    // With FILE_SHARE_READ only, opening for writing must be rejected by the OS.
    let write_open = std::fs::OpenOptions::new().write(true).open(&path);
    assert!(write_open.is_err(), "FILE_SHARE_READ must reject concurrent write-open");

    drop(bf);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn concurrent_stress_with_purge_all() {
    let dir = temp_dir("stress");
    let mut files = Vec::new();
    let mut payloads = Vec::new();
    for fidx in 0..4usize {
        let path = dir.join(format!("f{fidx}.bin"));
        let data: Vec<u8> = (0..(BLOCK_SIZE * 32 + 19))
            .map(|i| ((i.wrapping_mul(31 + fidx * 17)) ^ (fidx * 97) ^ (i >> 4)) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();
        files.push(open_block_file(&path));
        payloads.push(Arc::new(data));
    }

    let handles: Vec<_> = (0..8usize)
        .map(|tid| {
            let fs = files.clone();
            let ps = payloads.clone();
            std::thread::spawn(move || {
                for iter in 0..200usize {
                    if tid == 0 && iter % 25 == 0 {
                        purge_all();
                    }
                    let fi = (tid + iter) % fs.len();
                    let off = (iter * 1009 + tid * 313) % (ps[fi].len() - 32);
                    let mut got = [0u8; 32];
                    fs[fi].read_exact_at(off, &mut got);
                    assert_eq!(&got[..], &ps[fi][off..off + 32]);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    drop(files);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn shard_poison_recovery_clears_poison_and_restores_hits() {
    // Run in an isolated single-threaded child so concurrent tests cannot clear the poison or
    // purge the cache between our poison injection and assertion.
    if std::env::var_os("SHANJIE_BC_POISON_CHILD").is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "storage::block_cache::tests::shard_poison_recovery_clears_poison_and_restores_hits",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("SHANJIE_BC_POISON_CHILD", "1")
            .output()
            .expect("spawn isolated poison child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "isolated poison recovery child failed or did not run:\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr),
        );
        return;
    }

    let dir = temp_dir("poison");
    let path = dir.join("p.bin");
    let payload: Vec<u8> = (0..BLOCK_SIZE * 4).map(|i| (i & 0xFF) as u8).collect();
    std::fs::write(&path, &payload).unwrap();
    let bf = open_block_file(&path);

    let target_shard = shard_of(hash_key(bf.file_id, 0));
    let shard_mutex = &global_cache().shards[target_shard].0;

    // Deterministically poison this exact shard once.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = lock_shard(shard_mutex);
        panic!("synthetic shard poison");
    }));
    assert!(shard_mutex.is_poisoned(), "shard mutex should be poisoned before recovery");

    // First read after poison recovers, clears the shard, clears poison, and caches block 0.
    assert_eq!(bf.read_u8(0), payload[0]);
    assert!(!shard_mutex.is_poisoned(), "lock_shard must call clear_poison() to prevent permanent shard-wipe DoS");

    // Second read of block 0 must hit the cache (hits delta >= 1).
    let (hits_before, _) = stats();
    assert_eq!(bf.read_u8(123), payload[123]);
    let (hits_after, _) = stats();
    assert!(
        hits_after > hits_before,
        "second read after poison recovery must record a cache hit (before={hits_before}, after={hits_after})"
    );

    drop(bf);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn single_shard_eviction_stress_knuth_r_integrity() {
    let mut shard = Shard::new();
    let file_id = 999_999u64;
    // Find > 10 * SLOTS_PER_SHARD distinct block_idxs that map to shard 0.
    let count = SLOTS_PER_SHARD * 12;
    let mut blk_ids = Vec::with_capacity(count);
    let mut cand = 0u64;
    while blk_ids.len() < count {
        if shard_of(hash_key(file_id, cand)) == 0 {
            blk_ids.push(cand);
        }
        cand += 1;
    }

    let mut buf = [0u8; BLOCK_SIZE];
    for (step, &bidx) in blk_ids.iter().enumerate() {
        let tag = (bidx & 0xFF) as u8;
        buf.fill(tag);
        buf[0..8].copy_from_slice(&bidx.to_le_bytes());
        let key = (file_id, bidx);
        let h = hash_key(key.0, key.1);
        let slot = shard.insert_or_evict(key, h, &buf, BLOCK_SIZE as u16).expect("insert_or_evict slot");
        assert_eq!(shard.ht_find(key, h), Some(slot));

        // Periodically verify full hash-table and slot invariants:
        // 0 duplicate keys, every occupied slot reachable via ht_find, exact byte accuracy.
        if step % 19 == 0 || step + 1 == count {
            let used = shard.used as usize;
            assert!(used <= SLOTS_PER_SHARD);
            let mut seen_keys = HashSet::with_capacity(used);
            let mut ht_count = 0usize;
            for &entry in &shard.ht {
                if entry != EMPTY {
                    ht_count += 1;
                    assert!((entry as usize) < used);
                }
            }
            assert_eq!(ht_count, used, "ht occupied count must equal used slot count");
            let slab = shard.data.as_deref().unwrap();
            for s in 0..used {
                let k = shard.keys[s];
                assert!(seen_keys.insert(k), "duplicate key {:?} in shard slots", k);
                assert_eq!(
                    shard.ht_find(k, hash_key(k.0, k.1)),
                    Some(s),
                    "slot {s} unreachable after Knuth R deletion"
                );
                let off = s * BLOCK_SIZE;
                assert_eq!(&slab[off..off + 8], &k.1.to_le_bytes(), "corrupted slab bytes in slot {s}");
            }
        }
    }
    assert_eq!(shard.used as usize, SLOTS_PER_SHARD);
}

#[test]
fn streaming_sha256_parity_and_zero_cache_pollution() {
    let dir = temp_dir("sha256");
    // Test exact 64K multiple, partial tail, and multi-MiB.
    for &(tag, len) in &[("exact64k", 65_536usize), ("partial_tail", 65_536 * 2 + 1234), ("multi_mib", (2 << 20) + 777)]
    {
        let path = dir.join(format!("{tag}.bin"));
        let data: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(173)) ^ (i >> 8) ^ 0x3C) as u8).collect();
        let want = sha256_hex(&data);
        std::fs::write(&path, &data).unwrap();
        let bf = open_block_file(&path);

        // Also verify Sha256 directly with odd chunk sizes.
        let mut s = Sha256::new();
        for chunk in data.chunks(37) {
            s.update(chunk);
        }
        assert_eq!(s.finish_hex(), want, "Sha256 chunked parity failed for {tag}");

        let got = bf.stream_sha256_hex().unwrap();
        assert_eq!(got, want, "BlockFile::stream_sha256_hex parity failed for {tag}");
        if let Some(cache) = CACHE.get() {
            for shard in &cache.shards {
                let g = lock_shard(&shard.0);
                for key in &g.keys[..g.used as usize] {
                    assert_ne!(key.0, bf.file_id, "stream_sha256_hex must not populate BlockCache");
                }
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cache_hard_cap_holds_above_32mib_scan() {
    // Run in an isolated single-threaded child so concurrent `concurrent_stress_with_purge_all`
    // cannot purge the global cache between the 33 MiB scan and `resident_bytes()`.
    if std::env::var_os("SHANJIE_BC_HARDCAP_CHILD").is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "storage::block_cache::tests::cache_hard_cap_holds_above_32mib_scan",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("SHANJIE_BC_HARDCAP_CHILD", "1")
            .output()
            .expect("spawn isolated hardcap child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "isolated hardcap child failed or did not run:\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr),
        );
        return;
    }

    let dir = temp_dir("hardcap");
    let path = dir.join("big33m.bin");
    let total = 33usize << 20; // 33 MiB > 32 MiB
    {
        let mut f = File::create(&path).unwrap();
        let chunk: Vec<u8> = (0..(1 << 20)).map(|i| ((i * 53) ^ (i >> 6)) as u8).collect();
        for _ in 0..33 {
            f.write_all(&chunk).unwrap();
        }
        f.flush().unwrap();
    }
    let bf = open_block_file(&path);
    let mut off = 0usize;
    while off < total {
        let _ = bf.read_u8(off);
        off += BLOCK_SIZE;
    }
    let res = resident_bytes();
    let cap = cap_bytes();
    assert!(res > 0 && res <= cap, "resident_bytes ({res}) must be within cap_bytes ({cap})");
    assert_eq!(cap, 8 << 20);

    drop(bf);
    std::fs::remove_dir_all(dir).unwrap();
}
