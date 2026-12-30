use super::validate::{CoreView, container, content_hash, one_str, strings, syls_of};
use super::{
    BASE_POOL_AT, DELTA_AT, ELEM, HASH_AT, LexbinError, MAX_FILE, MAX_KEY_LEN, MAX_MANUAL, MAX_OVERLAY_EXTRA, MAX_SYLS,
    MAX_VARIANTS, MAX_WORD_BYTES, Meta, NAMES_AT, R, REQUIRED_SOURCES, SEG_BASE_MASS, SEG_BY_WORD, SEG_COLLOQ,
    SEG_COLLOQ_NAMES, SEG_CURATED_BITS, SEG_DIGITS, SEG_ENTS, SEG_KEY_POOL, SEG_MAIN_ENTS, SEG_MANUAL,
    SEG_OVERLAY_BITS, SEG_OVERLAY_EXTRA, SEG_PRED_EXCL, SEG_READINGS, SEG_SYL_NAMES, SEG_VARIANTS, SEG_WORDS, SOURCES,
    SOURCES_AT, SRC_PRESENT_AT, TOOL_AT, derived, digits,
};
use crate::lexicon::{
    Core, CoreBytes, CoreParts, Ent, ManualSet, OwnedBytes, Reading, Tab, VariantRow, le32, le64, reading_at,
};
use crate::storage::sha256::sha256;
use std::collections::HashMap;
use std::path::Path;

fn decode_with_bytes(b: &[u8], bytes: CoreBytes) -> R<Core> {
    let segs = container(b)?;
    let sec = |i: usize| &b[segs[i].0..segs[i].0 + segs[i].1];
    let tab = |i: usize| Tab { off: segs[i].0, n: segs[i].1 / ELEM[i] };
    let syl_names = strings(sec(SEG_SYL_NAMES), LexbinError::SylNames, MAX_SYLS, usize::MAX)?;
    let colloq_names = strings(sec(SEG_COLLOQ_NAMES), LexbinError::ColloqSyls, MAX_SYLS - syl_names.len(), usize::MAX)?;
    let syl_ids: HashMap<String, u32> = syl_names.iter().enumerate().map(|(i, n)| (n.clone(), i as u32)).collect();
    let colloq_syls: HashMap<String, u32> =
        colloq_names.iter().enumerate().map(|(i, n)| (n.clone(), (syl_names.len() + i) as u32)).collect();
    // A repeated name leaves the map shorter than the list: `Core::validate` refuses it (invariants 5, 6).
    // The key pool is read in place (`Core::key_of`): nothing of it is copied to the heap.
    let key_pool = tab(SEG_KEY_POOL);
    let readings = tab(SEG_READINGS);
    let max_len = (0..readings.n).map(|i| le32(b, readings.off + i * 12 + 4) as usize).max().unwrap_or(0);
    let manual_strs = strings(sec(SEG_MANUAL), LexbinError::Manual, 2 * MAX_MANUAL, usize::MAX)?;
    if manual_strs.len() % 2 != 0 {
        return Err(LexbinError::Manual);
    }
    let mut manual = ManualSet { words: Vec::with_capacity(manual_strs.len() / 2), ..ManualSet::default() };
    for p in manual_strs.chunks_exact(2) {
        if p[0].chars().count() > MAX_KEY_LEN {
            return Err(LexbinError::Manual);
        }
        manual.words.push((p[0].chars().collect(), syls_of(&p[1], LexbinError::Manual)?));
    }
    let mut variants = Vec::new();
    let vb = sec(SEG_VARIANTS);
    let mut at = 0;
    while at < vb.len() {
        let bad = LexbinError::Variants;
        if variants.len() >= MAX_VARIANTS {
            return Err(bad);
        }
        let ri = vb.get(at..at + 4).map(|_| le32(vb, at) as usize).ok_or(bad)?;
        at += 4;
        let reading = syls_of(&one_str(vb, &mut at, bad, usize::MAX)?, bad)?;
        let less = one_str(vb, &mut at, bad, MAX_WORD_BYTES)?;
        let more = one_str(vb, &mut at, bad, MAX_WORD_BYTES)?;
        variants.push((ri, VariantRow { reading, less, more }));
    }
    let main_ents = usize::try_from(le64(sec(SEG_MAIN_ENTS), 0)).map_err(|_| LexbinError::Readings)?;
    let overlay_extra: Box<[Box<str>]> =
        strings(sec(SEG_OVERLAY_EXTRA), LexbinError::OverlayExtra, MAX_OVERLAY_EXTRA, usize::MAX)?
            .into_iter()
            .map(String::into_boxed_str)
            .collect();
    let meta = Meta {
        tool: std::str::from_utf8(&b[TOOL_AT..TOOL_AT + le32(b, 12) as usize])
            .map_err(|_| LexbinError::Header)?
            .to_string(),
        sources: std::array::from_fn(|i| {
            let at = SOURCES_AT + i * 40;
            (le64(b, at), b[at + 8..at + 40].try_into().unwrap_or([0; 32]))
        }),
        src_present: le64(b, SRC_PRESENT_AT),
        names: le32(b, NAMES_AT) == 1,
        neutral_delta_bits: le64(b, DELTA_AT),
    };
    let base_pool = le32(b, BASE_POOL_AT);
    let (ents, words, by_word, colloq, overlay_bits) =
        (tab(SEG_ENTS), tab(SEG_WORDS), tab(SEG_BY_WORD), tab(SEG_COLLOQ), tab(SEG_OVERLAY_BITS));
    let digits: digits::Secs = std::array::from_fn(|i| segs[SEG_DIGITS + i]);
    let (curated_bits, pred_excl, base_mass) = (tab(SEG_CURATED_BITS), tab(SEG_PRED_EXCL), tab(SEG_BASE_MASS));
    Ok(Core {
        bytes,
        max_len,
        syl_ids,
        syl_names,
        key_pool,
        readings,
        ents,
        words,
        by_word,
        manual,
        variants,
        colloq,
        colloq_syls,
        main_ents,
        overlay_bits,
        overlay_extra,
        base_pool,
        digits,
        curated_bits,
        pred_excl,
        base_mass,
        digits_head: None,
        digits_fences: None,
        meta,
        image_hash: None,
        first_syl_off: Box::new([]),
        by_word_fence: Box::new([]),
    })
}

/// The core of an image: the header and the layout checked (`container`), the heap tables decoded, the large tables located. Neither the hash nor
/// `Core::validate` is run here (`parse` runs both). Nothing here panics on any bytes, and what it allocates is bounded by the caps counted
/// here (`MAX_SYLS`, the row caps of invariants 25-27, the character counts of manual words and the syllable counts of manual and variant readings, `MAX_WORD_BYTES` for variant words): a small constant
/// multiple of the sections' length, never a count read in the image.
pub(crate) fn decode(bytes: CoreBytes) -> R<Core> {
    let mut core = {
        let owned_buf;
        let b: &[u8] = match &bytes {
            CoreBytes::Owned(b) => &b[..],
            CoreBytes::Cached(bf) => {
                let mut v = vec![0u8; bf.len()];
                bf.read_direct_exact_at(0, &mut v);
                owned_buf = v;
                &owned_buf[..]
            }
        };
        decode_with_bytes(b, CoreBytes::Owned(OwnedBytes::Heap(Box::new([]))))?
    };
    core.bytes = bytes;
    Ok(core)
}

/// The loader's order on an image (docs/spec/lexicon-binary.md §4): the header's bounds, the content hash, then every structural check. The
/// hash only guards against damage: the structural checks run whatever it says.
pub(crate) fn parse(bytes: CoreBytes) -> R<Core> {
    {
        let owned_buf;
        let b: &[u8] = match &bytes {
            CoreBytes::Owned(b) => &b[..],
            CoreBytes::Cached(bf) => {
                let mut v = vec![0u8; bf.len()];
                bf.read_direct_exact_at(0, &mut v);
                owned_buf = v;
                &owned_buf[..]
            }
        };
        container(b)?;
        if b[HASH_AT..HASH_AT + 32] != content_hash(b) {
            return Err(LexbinError::Hash);
        }
    }
    let mut core = decode(bytes)?;
    core.validate_mut()?;
    Ok(core)
}

impl Core {
    /// Every check of docs/spec/lexicon-binary.md §4 but the content hash (invariant 4, which `parse` checks before decoding: an image built in
    /// memory from the text has none): invariants 1-3 and 5-38, in that order (28 with the header, in `container`). Runs in the tests on the core built from the text.
    #[cfg(test)]
    pub(crate) fn validate(&self) -> R<()> {
        let img = self.image();
        CoreView { core: self, b: &img }.validate(false).map(|_| ())
    }

    /// Runs `validate` against `self`'s bytes and caches the validated `digits::Head` on `self`.
    fn validate_mut(&mut self) -> R<()> {
        let (head, dirs) = match &self.bytes {
            CoreBytes::Owned(b) => {
                let h = CoreView { core: self, b }.validate(true)?;
                let d = self.compute_lookup_dirs(b);
                (h, d)
            }
            CoreBytes::Cached(bf) => {
                let mut v = vec![0u8; bf.len()];
                bf.read_direct_exact_at(0, &mut v);
                let h = CoreView { core: self, b: &v }.validate(true)?;
                let d = self.compute_lookup_dirs(&v);
                (h, d)
            }
        };
        self.digits_head = head;
        self.first_syl_off = dirs.0;
        self.by_word_fence = dirs.1;
        Ok(())
    }

    /// Runs `validate` against an external slice `b` (used by `lexbin::open` to validate `&TempMapped` before dropping it),
    /// caching the validated `digits::Head` and L1 lookup directories on `self`.
    fn validate_on(&mut self, b: &[u8]) -> R<()> {
        self.digits_head = CoreView { core: self, b }.validate(true)?;
        self.build_lookup_dirs(b);
        Ok(())
    }

    /// The tables of this core, decoded to the heap (`encode` of them and this core's `meta` is its image again).
    /// Reads directly via `read_direct_exact_at` on `CoreBytes::Cached` so `BlockCache` stays unpolluted (`SEC-3A-08`).
    pub(crate) fn to_parts(&self) -> CoreParts {
        match &self.bytes {
            CoreBytes::Owned(b) => {
                let words =
                    String::from_utf8_lossy(b.get(self.words.off..self.words.off + self.words.n).unwrap_or(&[]))
                        .into_owned();
                let (curated_bits, pred_excl, base_mass) = derived::decode_parts(self);
                CoreParts {
                    max_len: self.max_len,
                    syl_ids: self.syl_ids.clone(),
                    syl_names: self.syl_names.clone(),
                    key_pool: (0..self.key_pool.n).map(|i| le32(b, self.key_pool.off + i * 4)).collect(),
                    readings: (0..self.readings.n).map(|i| reading_at(b, self.readings, i)).collect(),
                    ents: (0..self.ents.n)
                        .map(|p| {
                            let at = self.ents.off + p * 16;
                            Ent { off: le32(b, at), len: le32(b, at + 4), score: f64::from_bits(le64(b, at + 8)) }
                        })
                        .collect(),
                    words,
                    by_word: (0..self.by_word.n).map(|i| le32(b, self.by_word.off + i * 4)).collect(),
                    manual: self.manual.clone(),
                    variants: self.variants.clone(),
                    colloq: (0..self.colloq.n).map(|i| reading_at(b, self.colloq, i)).collect(),
                    colloq_syls: self.colloq_syls.clone(),
                    main_ents: self.main_ents,
                    overlay_bits: (0..self.overlay_bits.n).map(|i| le64(b, self.overlay_bits.off + i * 8)).collect(),
                    overlay_extra: self.overlay_extra.clone(),
                    base_pool: self.base_pool,
                    digits: self
                        .digits
                        .map(|(off, len)| b.get(off..).and_then(|r| r.get(..len)).unwrap_or(&[]).to_vec()),
                    curated_bits,
                    pred_excl,
                    base_mass,
                }
            }
            CoreBytes::Cached(bf) => {
                let read_sec = |off: usize, n: usize, elem: usize| -> Vec<u8> {
                    let bytes = n.checked_mul(elem).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                    let mut buf = vec![0u8; bytes];
                    bf.read_direct_exact_at(off, &mut buf);
                    buf
                };
                let words_raw = read_sec(self.words.off, self.words.n, 1);
                let words =
                    String::from_utf8(words_raw).unwrap_or_else(|_| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                let kp_raw = read_sec(self.key_pool.off, self.key_pool.n, 4);
                let key_pool = kp_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let rd_raw = read_sec(self.readings.off, self.readings.n, 12);
                let readings = rd_raw
                    .chunks_exact(12)
                    .map(|c| Reading {
                        key_off: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        key_len: u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        start: u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    })
                    .collect();
                let ent_raw = read_sec(self.ents.off, self.ents.n, 16);
                let ents = ent_raw
                    .chunks_exact(16)
                    .map(|c| Ent {
                        off: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        len: u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        score: f64::from_bits(u64::from_le_bytes([
                            c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
                        ])),
                    })
                    .collect();
                let bw_raw = read_sec(self.by_word.off, self.by_word.n, 4);
                let by_word = bw_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let col_raw = read_sec(self.colloq.off, self.colloq.n, 12);
                let colloq = col_raw
                    .chunks_exact(12)
                    .map(|c| Reading {
                        key_off: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        key_len: u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        start: u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    })
                    .collect();
                let ob_raw = read_sec(self.overlay_bits.off, self.overlay_bits.n, 8);
                let overlay_bits = ob_raw
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect();
                let digits = self.digits.map(|(off, len)| read_sec(off, len, 1));
                let (curated_bits, pred_excl, base_mass) = derived::decode_parts(self);
                CoreParts {
                    max_len: self.max_len,
                    syl_ids: self.syl_ids.clone(),
                    syl_names: self.syl_names.clone(),
                    key_pool,
                    readings,
                    ents,
                    words,
                    by_word,
                    manual: self.manual.clone(),
                    variants: self.variants.clone(),
                    colloq,
                    colloq_syls: self.colloq_syls.clone(),
                    main_ents: self.main_ents,
                    overlay_bits,
                    overlay_extra: self.overlay_extra.clone(),
                    base_pool: self.base_pool,
                    digits,
                    curated_bits,
                    pred_excl,
                    base_mass,
                }
            }
        }
    }

    /// This core's image (`encode` of `to_parts` and `meta`). Reads directly via `read_direct_exact_at` on `CoreBytes::Cached` (`SEC-3A-08`).
    #[cfg(test)]
    pub(crate) fn image(&self) -> std::borrow::Cow<'_, [u8]> {
        match &self.bytes {
            CoreBytes::Owned(b) => std::borrow::Cow::Borrowed(b),
            CoreBytes::Cached(bf) => {
                let mut v = vec![0u8; bf.len()];
                bf.read_direct_exact_at(0, &mut v);
                std::borrow::Cow::Owned(v)
            }
        }
    }
}

pub(crate) enum OpenSource {
    File(std::fs::File, std::fs::Metadata),
    NotFound,
    NotRegular,
    Io(std::io::ErrorKind),
}

pub(crate) fn open_source(path: &Path) -> OpenSource {
    let res = std::fs::File::open(path);
    let f = match res {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return OpenSource::NotFound,
        Err(e) => return OpenSource::Io(e.kind()),
    };
    let meta = match f.metadata() {
        Ok(m) => m,
        Err(e) => return OpenSource::Io(e.kind()),
    };
    if !meta.is_file() {
        return OpenSource::NotRegular;
    }
    OpenSource::File(f, meta)
}

/// The core loaded from `path` (docs/spec/lexicon-binary.md §5), read as `mode` says (docs/spec/c-abi.md §5.6). Both modes open the file
/// once, map it read-only and run the same checks on that mapping (`check_mapped`). Memory first: the mapping is temporary (`TempMapped`),
/// dropped completely after the checks (zero persistent VMA), and the exact same open `File` handle is wrapped in `CoreBytes::Cached(BlockFile)`.
/// Speed first: the checked mapping itself is sealed and kept (`StagedMapped` -> `seal()` -> `Mapped`), so the bytes read for as long as the
/// core lives are the bytes the checks read; nothing is mapped a second time. Any difference is an error: never the text route instead.
pub(crate) fn open(
    path: &Path,
    data_dir: &Path,
    names: bool,
    neutral_delta: f64,
    verify_hashes: bool,
    mode: crate::storage::backing::AssetMode,
) -> R<Core> {
    let map_err = |e| match e {
        crate::mmap::MapError::Io => LexbinError::Io,
        crate::mmap::MapError::Empty | crate::mmap::MapError::TooLarge => LexbinError::Size,
    };
    if mode == crate::storage::backing::AssetMode::SpeedFirst {
        // SAFETY: the file must not be truncated or rewritten in place while the mapping lives (the engine's life in this mode): a page past a
        // new end is a SIGBUS, which is this mode's stated posture (docs/spec/models.md §2.2). The App's copy is replaced with the whole bundle,
        // by rename, and `write_atomic` (the only writer here) renames a new file over it (docs/spec/lexicon-binary.md §6). Every read of the
        // mapped bytes goes through checked indexing (`get`, `le32`/`le64`), so changed contents give wrong scores, never an out-of-bounds read.
        let staged = unsafe { crate::mmap::StagedMapped::open_bounded(path, Some(MAX_FILE)) }.map_err(map_err)?;
        let mut core = check_mapped(&staged, data_dir, names, neutral_delta, verify_hashes)?;
        core.bytes = CoreBytes::Owned(OwnedBytes::Map(staged.seal()));
        return Ok(core);
    }
    let (file, len) = crate::mmap::open_regular_file(path, Some(MAX_FILE)).map_err(map_err)?;
    // SAFETY: the file must not be rewritten in place or truncated while `TempMapped` is alive. The App's copy is replaced with the whole
    // bundle, by rename, and `write_atomic` (the only writer here) renames a new file over it (docs/spec/lexicon-binary.md §6). Everything
    // else is the operator's promise, not something this code can enforce. `temp` is declared strictly after `file` so error-path drop
    // unmaps before closing `file` (`SEC-3A-02`).
    let temp = unsafe { crate::mmap::TempMapped::from_open_file(&file, len) }.map_err(map_err)?;
    let mut core = check_mapped(&temp, data_dir, names, neutral_delta, verify_hashes)?;
    core.digits_fences = Some(digits::DigitFences::new(&temp, &core.digits));
    drop(temp);
    core.bytes = CoreBytes::Cached(crate::block_cache::BlockFile::from_open_file(std::sync::Arc::new(file), len));
    Ok(core)
}

/// The checks of `open` on the mapped image `b`: container, hash, decode, `validate_on`, build settings `names`/`neutral_delta`, source sizes
/// in `data_dir`, and with `verify_hashes` their SHA-256; an optional source `digits.tsv` the header marks absent must not be there
/// (`NotFound`; anything else is `Stale`), one it marks present must be. The core returned has empty placeholder bytes and its image hash set.
fn check_mapped(b: &[u8], data_dir: &Path, names: bool, neutral_delta: f64, verify_hashes: bool) -> R<Core> {
    container(b)?;
    let image_hash: [u8; 32] = b.get(HASH_AT..HASH_AT + 32).and_then(|h| h.try_into().ok()).ok_or(LexbinError::Size)?;
    if image_hash != content_hash(b) {
        return Err(LexbinError::Hash);
    }
    let mut core = decode_with_bytes(b, CoreBytes::Owned(OwnedBytes::Heap(Box::new([]))))?;
    core.validate_on(b)?;
    if core.meta.names != names || core.meta.neutral_delta_bits != neutral_delta.to_bits() {
        return Err(LexbinError::Settings);
    }
    let present = |i: usize| i < REQUIRED_SOURCES || core.meta.src_present >> (i - REQUIRED_SOURCES) & 1 == 1;
    let mut opened: Vec<(usize, &'static str, std::fs::File, u64)> = Vec::with_capacity(SOURCES.len());
    for (i, file) in SOURCES.iter().enumerate() {
        let p = data_dir.join(file);
        if !present(i) {
            if !matches!(std::fs::symlink_metadata(&p), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
                return Err(LexbinError::Stale(file));
            }
            continue;
        }
        let (f, meta) = match open_source(&p) {
            OpenSource::File(f, meta) => (f, meta),
            OpenSource::NotFound if !verify_hashes => continue,
            OpenSource::NotFound | OpenSource::NotRegular | OpenSource::Io(_) => return Err(LexbinError::Stale(file)),
        };
        if meta.len() != core.meta.sources[i].0 {
            return Err(LexbinError::Stale(file));
        }
        if verify_hashes {
            opened.push((i, file, f, meta.len()));
        }
    }
    if verify_hashes {
        use std::io::Read;
        for (i, file, mut f, len) in opened {
            let mut text = Vec::with_capacity(len.min(MAX_FILE) as usize);
            f.read_to_end(&mut text).map_err(|_| LexbinError::Stale(file))?;
            if sha256(&text) != core.meta.sources[i].1 {
                return Err(LexbinError::SourceHash(file));
            }
        }
    }
    core.image_hash = Some(image_hash);
    Ok(core)
}

/// `parse` of `bytes` (a copy): `Ok` when a loader would accept the image (the build settings and source files aside).
pub fn check_image(bytes: &[u8]) -> Result<(), LexbinError> {
    parse(CoreBytes::Owned(OwnedBytes::Heap(bytes.into()))).map(|_| ())
}
