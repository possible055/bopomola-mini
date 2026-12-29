use crate::learn::{SENTINEL, context_key, is_han, last_chars};
use crate::lm::{Lm, Profile};
use crate::mmap::{MapError, TempMapped};
use crate::storage::backing::AssetMode;
use crate::storage::sha256::sha256_hex;
use crate::tinylm::compute::backend::Runtime;
use crate::tinylm::compute::kernel::restore_rows;
#[cfg(feature = "bench-isa")]
use crate::tinylm::compute::kernel::{Kernel, selected_kernel};
use crate::tinylm::inference::dual::Worker;
use crate::tinylm::inference::{ScratchSlot, WeightScratchSlot};
use crate::tinylm::weights::{Layer, Matrix, SjtlBytes, Weights};
use crate::tinylm::{
    BackendFallback, FLAG_EOS, FLAG_SEP, HEADER, HEADER_V2, HEADER_V3, HEADER_V4, HEADER_V5, HEADER_V6, HEADER_V7,
    InferenceBackend, KnPairing, MAGIC, MAGIC_V2, MAGIC_V3, MAGIC_V4, MAGIC_V5, MAGIC_V6, MAGIC_V7, MAX_CTX, MAX_D,
    MAX_FILE, MAX_LAYERS, MAX_V, PRED_KEY_MAX, PRED_KEY_STEP, RerankLevel, SEP_CHAR, TinyLmError, VERSION, VERSION_V2,
    VERSION_V3, VERSION_V4, VERSION_V5, VERSION_V6, VERSION_V7, valid_params,
};
use std::path::Path;

pub(in crate::tinylm) struct CharIdTable {
    han: Box<[u16]>,
    other: Box<[(char, u16)]>,
}

impl CharIdTable {
    const FIRST: usize = 0x4e00;

    fn parse(bytes: &[u8]) -> Result<Self, TinyLmError> {
        let mut han = vec![0; 0xa000 - Self::FIRST];
        let mut other = Vec::new();
        for (i, &raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let c = char::from_u32(u32::from_le_bytes(raw)).ok_or(TinyLmError::Format)?;
            let id = u16::try_from(i + 3).map_err(|_| TinyLmError::Format)?;
            if let Some(slot) = han.get_mut((c as usize).wrapping_sub(Self::FIRST)) {
                if *slot != 0 {
                    return Err(TinyLmError::Format);
                }
                *slot = id;
            } else {
                other.push((c, id));
            }
        }
        other.sort_unstable_by_key(|&(c, _)| c);
        if other.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(TinyLmError::Format);
        }
        Ok(Self { han: han.into_boxed_slice(), other: other.into_boxed_slice() })
    }

    pub(in crate::tinylm) fn get(&self, c: char) -> Option<u32> {
        if let Some(&id) = self.han.get((c as usize).wrapping_sub(Self::FIRST)) {
            return (id != 0).then_some(u32::from(id));
        }
        let i = self.other.binary_search_by_key(&c, |&(ch, _)| ch).ok()?;
        Some(u32::from(self.other[i].1))
    }
}

pub struct TinyLm {
    pub(in crate::tinylm) n_head: usize,
    pub(crate) d: usize,
    pub(in crate::tinylm) ctx: usize,
    /// (alpha, tau, delta) per `RerankLevel` (indexed by its code); version 1 files have delta 0, and version 1 and 2 files repeat
    /// the standard triple for all three levels.
    pub(in crate::tinylm) chat: [(f64, f64, f64); 3],
    pub(in crate::tinylm) formal: [(f64, f64, f64); 3],
    /// A version 3 or 4 file (its own conservative and aggressive triples).
    levels: bool,
    ng_sha: [u8; 32],
    /// SHA-256 (hex) of the file `load_paired` read, made right there from the exact bytes it parsed; empty for a model made by `parse` or
    /// `load`, which the colloquial term never pairs with.
    file_sha: String,
    /// Version 4: the SHA-256 of the side file it was tuned with; `None` for all zero and for versions 1 to 3.
    kn_sha: Option<[u8; 32]>,
    /// Version 5: the declared left-context length L (characters); `None` for versions 1 to 4.
    pub(in crate::tinylm) left_len: Option<usize>,
    /// Policy-key threshold in Han characters for boundary-format models.
    pub(in crate::tinylm) boundary_k: Option<usize>,
    /// Version 7 (`SJTL0007`, flags = 3) appends and scores `[EOS]` on rerank sequences.
    pub(in crate::tinylm) use_eos: bool,
    pub(in crate::tinylm) ids: CharIdTable,
    /// The vocabulary size V (rows of `emb`).
    pub(in crate::tinylm) v: usize,
    pub(in crate::tinylm) emb: Matrix,
    /// ctx x d, restored to f32 at parse (128 KiB for the shipped model).
    pub(in crate::tinylm) pos: Vec<f32>,
    pub(in crate::tinylm) lnf_w: Vec<f32>,
    pub(in crate::tinylm) lnf_b: Vec<f32>,
    pub(in crate::tinylm) layers: Vec<Layer>,
    /// Reusable per-model inference working memory (`docs/spec/semantic-rerank.md` §2.4,
    /// `docs/spec/privacy.md` §5.2). Lazily created on the first scored forward pass;
    /// dropped with the model or reclaimed by `TinyLm::trim_memory`.
    pub(in crate::tinylm) scratch: ScratchSlot,
    /// docs/spec/prediction.md §3.3 step 8: the prediction row's own scratch (`ll_pred`), made on first use; never lent to a rerank job; reclaimed by
    /// `TinyLm::trim_memory` like `scratch`.
    pub(in crate::tinylm) pred_scratch: ScratchSlot,
    /// Reusable per-model weight streaming buffers (static model weights only; `SEC-3B-01`, `SEC-3B-05`).
    /// Reclaimed by `TinyLm::trim_memory` alongside `scratch` and `pred_scratch`.
    pub(in crate::tinylm) weight_scratch: WeightScratchSlot,
    /// docs/spec/prediction.md §3.3 step 8: how many rerank jobs (of every engine sharing this model) are planned, waiting or running (`RerankPending`).
    pub(in crate::tinylm) rerank_pending: std::sync::atomic::AtomicUsize,
    /// docs/spec/privacy.md §5.2: moves on every `forget_pred_prefix`; the row's cache keeps only this epoch's text, and a row job planned in an
    /// earlier one does not run the model.
    pub(in crate::tinylm) pred_epoch: std::sync::atomic::AtomicU64,
    pub(in crate::tinylm) worker: Worker,
    pub(in crate::tinylm) runtime: Runtime,
    #[cfg(feature = "bench-isa")]
    pub(in crate::tinylm) plain_kernel: Kernel,
    pub(crate) fallback: Option<BackendFallback>,
    /// The file the int8 matrices point into; declared last so it outlives nothing that reads it.
    pub(in crate::tinylm) raw: SjtlBytes,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The tensor part of the file, read front to back. `ok` turns false on a non-finite value; the length was checked up front.
struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
    int8: bool,
    ok: bool,
}

impl Cursor<'_> {
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let out: Vec<f32> = self.b[self.at..self.at + 4 * n]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.at += 4 * n;
        self.ok &= out.iter().all(|x| x.is_finite());
        out
    }
    /// The per-row scales of an int8 matrix: finite, and finite times 128 (SEC-08: `i8::MIN` is -128, so a scale near `f32::MAX / 127` that 127
    /// keeps finite would still restore -128 to -inf); every int8 value then restores to a finite f32.
    fn scales(&mut self, rows: usize) -> Vec<f32> {
        let s = self.f32s(rows);
        self.ok &= s.iter().all(|s| (128.0_f32 * s).is_finite());
        s
    }
    /// A 2-D matrix: f32 copied out; int8 left in the file (its offset) with its scales on the heap.
    fn mat(&mut self, rows: usize, cols: usize) -> Matrix {
        let w = if self.int8 {
            let at = self.at;
            self.at += rows * cols;
            let scales = self.scales(rows);
            Weights::Q8 { at, scales }
        } else {
            Weights::F32(self.f32s(rows * cols))
        };
        Matrix { rows, cols, w }
    }
    /// A 2-D matrix restored to f32 on the heap (`pos`): int8 as `(q as i8 as f32) * scale` per row (the f32 product int8check.dequant takes).
    fn dense(&mut self, rows: usize, cols: usize) -> Vec<f32> {
        if !self.int8 {
            return self.f32s(rows * cols);
        }
        let at = self.at;
        self.at += rows * cols;
        let scales = self.scales(rows);
        let mut out = vec![0f32; rows * cols];
        restore_rows(&self.b[at..at + rows * cols], &scales, cols, &mut out);
        out
    }
}

/// The exact length of a file of these sizes (`int8`: wtype 1), in u64 with every step checked: `None` when it does not even fit in 64 bits.
/// u64, not usize, so a 32-bit target cannot wrap a huge header back to a small length that a short file matches (SEC-05); the caller compares
/// it with the file's length as u64.
#[allow(clippy::too_many_arguments)]
pub(in crate::tinylm) fn sjtl_len(
    header: usize,
    n_chars: usize,
    n_layer: usize,
    d: usize,
    ctx: usize,
    v: usize,
    int8: bool,
) -> Option<u64> {
    let u = |x: usize| x as u64;
    let (d, four) = (u(d), 4u64);
    let mat = |r: u64, c: u64| -> Option<u64> {
        let rc = r.checked_mul(c)?;
        if int8 { rc.checked_add(r.checked_mul(four)?) } else { rc.checked_mul(four) }
    };
    let vec = |n: u64| n.checked_mul(four);
    let layer = [
        vec(d.checked_mul(4)?)?,    // ln1_w, ln1_b, ln2_w, ln2_b
        mat(d, d.checked_mul(3)?)?, // qkv_w
        vec(d.checked_mul(3)?)?,    // qkv_b
        mat(d, d)?,                 // proj_w
        vec(d)?,                    // proj_b
        mat(d, d.checked_mul(4)?)?, // fc1_w
        vec(d.checked_mul(4)?)?,    // fc1_b
        mat(d.checked_mul(4)?, d)?, // fc2_w
        vec(d)?,                    // fc2_b
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)?;
    [
        u(header),
        vec(u(n_chars))?,
        mat(u(v), d)?,
        mat(u(ctx), d)?,
        vec(d.checked_mul(2)?)?,
        u(n_layer).checked_mul(layer)?,
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)
}

/// Validated `.sjtl` metadata and 1D/F32 tensors returned by `TinyLm::parse_bytes_only` before
/// binding either `SjtlBytes::File(BlockFile)` (0-VMA) or `SjtlBytes::Mem(Vec<u8>)`.
struct ParsedSjtl {
    n_head: usize,
    d: usize,
    ctx: usize,
    chat: [(f64, f64, f64); 3],
    formal: [(f64, f64, f64); 3],
    levels: bool,
    ng_sha: [u8; 32],
    file_sha: String,
    kn_sha: Option<[u8; 32]>,
    left_len: Option<usize>,
    boundary_k: Option<usize>,
    use_eos: bool,
    ids: CharIdTable,
    v: usize,
    emb: Matrix,
    pos: Vec<f32>,
    lnf_w: Vec<f32>,
    lnf_b: Vec<f32>,
    layers: Vec<Layer>,
}

impl TinyLm {
    pub(in crate::tinylm) fn load_staged(path: &Path, hash_file: bool) -> Result<TinyLm, TinyLmError> {
        let map_err = |e: MapError| match e {
            MapError::Io => TinyLmError::Io,
            MapError::Empty | MapError::TooLarge => TinyLmError::Format,
        };
        let (file, len) = crate::mmap::open_regular_file(path, Some(MAX_FILE)).map_err(map_err)?;
        let parsed = {
            // SAFETY: `file` is an already-opened regular file of checked length `0 < len <= MAX_FILE`;
            // model files are never rewritten in place while loaded (replaced atomically by rename,
            // docs/spec/models.md §2.2). `TempMapped` is `!Send + !Sync` and drops strictly before
            // `file` leaves this function on both `Ok` and `Err` paths.
            let mapped = unsafe { TempMapped::from_open_file(&file, len) }.map_err(map_err)?;
            TinyLm::parse_bytes_only(&mapped, hash_file)?
        };
        let raw = SjtlBytes::File(crate::block_cache::BlockFile::from_open_file(std::sync::Arc::new(file), len));
        Ok(TinyLm::finish_model(parsed, raw))
    }

    pub(in crate::tinylm) fn load_mapped(path: &Path, hash_file: bool) -> Result<TinyLm, TinyLmError> {
        let map_err = |e: MapError| match e {
            MapError::Io => TinyLmError::Io,
            MapError::Empty | MapError::TooLarge => TinyLmError::Format,
        };
        // SAFETY: the file must not be truncated or rewritten in place while the mapping lives (the model's life in this mode): a page past
        // a new end is a SIGBUS, this mode's stated posture (docs/spec/models.md §2.2). Model files are replaced by rename. Every read of the
        // mapped bytes is a checked `get` (`SjtlBytes::read_exact_at`) or a slice of a range `parse_bytes_only` checked against the length.
        let staged = unsafe { crate::mmap::StagedMapped::open_bounded(path, Some(MAX_FILE)) }.map_err(map_err)?;
        let parsed = TinyLm::parse_bytes_only(&staged, hash_file)?;
        Ok(TinyLm::finish_model(parsed, SjtlBytes::Map(staged.seal())))
    }

    /// `load_paired` reading the file as `mode` says (docs/spec/c-abi.md §5.6): memory first streams it (`load_paired`), speed first keeps it
    /// mapped. The checks and the pairing are the same; so are the scores.
    pub fn load_paired_mode(path: &Path, lm: &Lm, mode: AssetMode) -> Result<TinyLm, TinyLmError> {
        Self::load_with_backend(path, lm, mode, InferenceBackend::Rust)
    }

    #[cfg(feature = "bench-isa")]
    pub(crate) fn load_with_bench_backend(
        path: &Path,
        lm: &Lm,
        mode: AssetMode,
        request: InferenceBackend<'_>,
        isa: crate::tinylm::IsaOverride,
    ) -> Result<Self, crate::tinylm::BenchLoadError> {
        let model = match mode {
            AssetMode::MemoryFirst => TinyLm::load_staged(path, true),
            AssetMode::SpeedFirst => TinyLm::load_mapped(path, true),
        }
        .map_err(crate::tinylm::BenchLoadError::Model)?;
        let mut model = TinyLm::pair(model, lm).map_err(crate::tinylm::BenchLoadError::Model)?;
        model.configure_backend_strict(request, isa).map_err(crate::tinylm::BenchLoadError::Backend)?;
        Ok(model)
    }

    #[cfg(feature = "bench-isa")]
    pub fn load_standalone_bench(
        path: &Path,
        mode: AssetMode,
        request: InferenceBackend<'_>,
        isa: crate::tinylm::IsaOverride,
        threads: crate::tinylm::RerankThreads,
    ) -> Result<Self, crate::tinylm::BenchLoadError> {
        let mut model = match mode {
            AssetMode::MemoryFirst => TinyLm::load_staged(path, true),
            AssetMode::SpeedFirst => TinyLm::load_mapped(path, true),
        }
        .map_err(crate::tinylm::BenchLoadError::Model)?;
        model.configure_backend_strict(request, isa).map_err(crate::tinylm::BenchLoadError::Backend)?;
        model.set_rerank_threads(threads);
        Ok(model)
    }

    pub(crate) fn load_with_backend(
        path: &Path,
        lm: &Lm,
        mode: AssetMode,
        request: InferenceBackend<'_>,
    ) -> Result<Self, TinyLmError> {
        let model = match mode {
            AssetMode::MemoryFirst => TinyLm::load_staged(path, true)?,
            AssetMode::SpeedFirst => TinyLm::load_mapped(path, true)?,
        };
        let mut model = TinyLm::pair(model, lm)?;
        model.configure_backend(request);
        Ok(model)
    }

    /// Opens only a regular file of at most `MAX_FILE` bytes, validates via a transient mapping,
    /// unmaps the VMA before returning, and retains a 0-VMA `BlockFile` handle.
    pub fn load(path: &Path) -> Result<TinyLm, TinyLmError> {
        TinyLm::load_staged(path, false)
    }

    /// The one loader of the engine and the evaluation CLI (S7c-2a): `load`'s checks, then the pairing with `lm` — the n-gram
    /// model hash the file records must be `lm`'s, and the Kneser-Ney side file hash it records (docs/spec/models.md §3.5, §8.1: none for
    /// versions 1 to 3 and for an all-zero version 4 field) must be the one `lm` has loaded, all 32 bytes, or none when `lm` has none ("loaded" is about the file beside the model, not whether the formal profile scores with it).
    /// A pairing check only, not an integrity check of the `.sjtl`. `file_sha256` is the hash of exactly the bytes parsed: computed on the
    /// transient mapping strictly before it unmaps (one open, so the file hashed is the file parsed and retained by `BlockFile`, zero persistent VMA).
    pub fn load_paired(path: &Path, lm: &Lm) -> Result<TinyLm, TinyLmError> {
        TinyLm::pair(TinyLm::load_staged(path, true)?, lm)
    }

    /// The pairing checks of `load_paired` on a loaded model.
    fn pair(model: TinyLm, lm: &Lm) -> Result<TinyLm, TinyLmError> {
        if model.ngram_sha256() != lm.sha256() {
            return Err(TinyLmError::OtherNgram);
        }
        match (model.kn_sha, lm.kn_sha256()) {
            (tuned, on) if tuned == on => Ok(model),
            (None, _) => Err(TinyLmError::KneserNey(KnPairing::TunedWithout)),
            (Some(_), None) => Err(TinyLmError::KneserNey(KnPairing::TunedWith)),
            (Some(_), Some(_)) => Err(TinyLmError::KneserNey(KnPairing::OtherSideFile)),
        }
    }

    /// Every check of the format; a bad file is an error, never a partial model. The model keeps a copy of `bytes` (its int8 matrices are read
    /// from there); `load` keeps a 0-VMA `BlockFile` instead.
    pub fn parse(bytes: &[u8]) -> Result<TinyLm, TinyLmError> {
        let parsed = TinyLm::parse_bytes_only(bytes, false)?;
        Ok(TinyLm::finish_model(parsed, SjtlBytes::Mem(bytes.to_vec())))
    }

    fn parse_bytes_only(bytes: &[u8], hash_file: bool) -> Result<ParsedSjtl, TinyLmError> {
        let bad = TinyLmError::Format;
        if bytes.len() < 12 {
            return Err(bad);
        }
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let f64_at = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        // docs/spec/semantic-rerank.md §2.1, docs/spec/models.md §3.5, §8.1: magic and version field together
        // choose, in this one match, the header length (the one length the vocabulary start, the tensor start and `want` use),
        // whether the deltas are there, whether the levels are and whether the side file hash is; the file must hold the whole
        // header before any field past the version is read.
        let version = u32_at(8);
        let (header, deltas, levels, kn) = match (&bytes[..8], version) {
            (m, VERSION) if m == MAGIC => (HEADER, false, false, false),
            (m, VERSION_V2) if m == MAGIC_V2 => (HEADER_V2, true, false, false),
            (m, VERSION_V3) if m == MAGIC_V3 => (HEADER_V3, true, true, false),
            (m, VERSION_V4) if m == MAGIC_V4 => (HEADER_V4, true, true, true),
            (m, VERSION_V5) if m == MAGIC_V5 => (HEADER_V5, true, true, true),
            (m, VERSION_V6) if m == MAGIC_V6 => (HEADER_V6, true, true, true),
            (m, VERSION_V7) if m == MAGIC_V7 => (HEADER_V7, true, true, true),
            _ => return Err(bad),
        };
        if bytes.len() < header {
            return Err(bad);
        }
        let kn_sha: Option<[u8; 32]> = if kn { Some(bytes[HEADER_V3..HEADER_V4].try_into().unwrap()) } else { None };
        let kn_sha = kn_sha.filter(|h| *h != [0; 32]);
        let wtype = u32_at(12);
        let [n_layer, n_head, d, ctx, v] = [16, 20, 24, 28, 32].map(|at| u32_at(at) as usize);
        let (chat_delta, formal_delta) = if deltas { (f64_at(100), f64_at(108)) } else { (0.0, 0.0) };
        let (chat_std, formal_std) = ((f64_at(36), f64_at(44), chat_delta), (f64_at(52), f64_at(60), formal_delta));
        let triple = |at: usize| (f64_at(at), f64_at(at + 8), f64_at(at + 16));
        // [conservative, standard, aggressive], `RerankLevel`'s codes.
        let (chat, formal) = if levels {
            ([triple(116), chat_std, triple(140)], [triple(164), formal_std, triple(188)])
        } else {
            ([chat_std; 3], [formal_std; 3])
        };
        if !chat.iter().chain(&formal).all(|&t| valid_params(t)) {
            return Err(bad);
        }
        if wtype > 1 || n_layer == 0 || n_head == 0 || d == 0 || d % n_head != 0 || ctx < 2 || v < 3 {
            return Err(bad);
        }
        // Bounds of the shipped model's order of magnitude (also keep the length arithmetic far from overflow); the exact file
        // length is checked next.
        if n_layer > MAX_LAYERS || d > MAX_D || ctx > MAX_CTX || v > MAX_V {
            return Err(bad);
        }
        // docs/spec/semantic-rerank.md §5.2: 1 <= L <= ctx - 2 (ctx >= 2 was checked above).
        let left_len = (version >= VERSION_V5).then(|| u32_at(HEADER_V4) as usize);
        if left_len.is_some_and(|l| l == 0 || l > ctx - 2) {
            return Err(bad);
        }
        let use_eos = version == VERSION_V7;
        let boundary_k = if version >= VERSION_V6 {
            let (flags, k) = (u32_at(HEADER_V5), u32_at(HEADER_V5 + 4) as usize);
            let required = if use_eos { FLAG_SEP | FLAG_EOS } else { FLAG_SEP };
            if !use_eos && flags == 0 && k == 0 {
                None
            } else if flags == required && (1..=ctx - 2).contains(&k) {
                Some(k)
            } else {
                return Err(bad);
            }
        } else {
            None
        };
        let specials = 3 + usize::from(boundary_k.is_some()) + usize::from(use_eos);
        if v < specials {
            return Err(bad);
        }
        let n_chars = v - specials;
        let int8 = wtype == 1;
        // SEC-05: the exact length in checked u64; once it equals the file's, every offset below is at most the file length (a slice length,
        // so it fits in usize on any target).
        if sjtl_len(header, n_chars, n_layer, d, ctx, v, int8) != Some(bytes.len() as u64) {
            return Err(bad);
        }
        let ids = CharIdTable::parse(&bytes[header..header + 4 * n_chars])?;
        let mut r = Cursor { b: bytes, at: header + 4 * n_chars, int8, ok: true };
        // The tensor order of export_sjtl.py: emb, pos, lnf_w, lnf_b, then for each layer ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b,
        // ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b (tinylm.LAYER_KEYS). Struct fields evaluate in source order.
        let (emb, pos, lnf_w, lnf_b) = (r.mat(v, d), r.dense(ctx, d), r.f32s(d), r.f32s(d));
        let layers = (0..n_layer)
            .map(|_| Layer {
                ln1_w: r.f32s(d),
                ln1_b: r.f32s(d),
                qkv_w: r.mat(d, 3 * d),
                qkv_b: r.f32s(3 * d),
                proj_w: r.mat(d, d),
                proj_b: r.f32s(d),
                ln2_w: r.f32s(d),
                ln2_b: r.f32s(d),
                fc1_w: r.mat(d, 4 * d),
                fc1_b: r.f32s(4 * d),
                fc2_w: r.mat(4 * d, d),
                fc2_b: r.f32s(d),
            })
            .collect();
        if !r.ok || r.at != bytes.len() {
            return Err(bad);
        }
        let ng_sha = bytes[68..100].try_into().unwrap();
        let file_sha = if hash_file { sha256_hex(bytes) } else { String::new() };
        Ok(ParsedSjtl {
            n_head,
            d,
            ctx,
            chat,
            formal,
            levels,
            ng_sha,
            file_sha,
            kn_sha,
            left_len,
            boundary_k,
            use_eos,
            ids,
            v,
            emb,
            pos,
            lnf_w,
            lnf_b,
            layers,
        })
    }

    fn finish_model(p: ParsedSjtl, raw: SjtlBytes) -> TinyLm {
        TinyLm {
            n_head: p.n_head,
            d: p.d,
            ctx: p.ctx,
            chat: p.chat,
            formal: p.formal,
            levels: p.levels,
            ng_sha: p.ng_sha,
            file_sha: p.file_sha,
            kn_sha: p.kn_sha,
            left_len: p.left_len,
            boundary_k: p.boundary_k,
            use_eos: p.use_eos,
            ids: p.ids,
            v: p.v,
            emb: p.emb,
            pos: p.pos,
            lnf_w: p.lnf_w,
            lnf_b: p.lnf_b,
            layers: p.layers,
            scratch: ScratchSlot::new(),
            pred_scratch: ScratchSlot::new(),
            weight_scratch: WeightScratchSlot::new(),
            rerank_pending: std::sync::atomic::AtomicUsize::new(0),
            pred_epoch: std::sync::atomic::AtomicU64::new(0),
            worker: Worker::Single,
            runtime: Runtime::Rust,
            #[cfg(feature = "bench-isa")]
            plain_kernel: selected_kernel(),
            fallback: None,
            raw,
        }
    }

    /// Whether this model keeps its file mapped (speed first, `load_mode`).
    pub fn is_mapped(&self) -> bool {
        self.raw.mapped().is_some()
    }

    /// Whether this model reads Q8 weight matrices from a 0-VMA `BlockFile` handle (`load` / `load_paired`),
    /// rather than an in-memory `Vec<u8>` (`parse`).
    pub fn is_file_backed(&self) -> bool {
        self.raw.is_file()
    }

    /// Context window in tokens, including special tokens.
    pub fn ctx(&self) -> usize {
        self.ctx
    }

    /// The standard (alpha, tau, delta) tuned for the profile; delta is 0 in a version 1 file.
    pub fn alpha_tau_delta(&self, p: Profile) -> (f64, f64, f64) {
        self.params(p, RerankLevel::Standard)
    }

    /// (alpha, tau, delta) of the profile at `level`; the standard triple for every level of a version 1 or 2 file.
    pub fn params(&self, p: Profile, level: RerankLevel) -> (f64, f64, f64) {
        let by_level = match p {
            Profile::Chat => &self.chat,
            Profile::Formal => &self.formal,
        };
        by_level[level as usize]
    }

    /// Whether the file is version 3 or 4, i.e. has its own conservative and aggressive triples (docs/spec/semantic-rerank.md §7).
    pub fn has_levels(&self) -> bool {
        self.levels
    }

    /// The SHA-256 of the Kneser-Ney side file the parameters were tuned with (version 4); `None` when tuned without one (an
    /// all-zero field, or a version 1 to 3 file).
    pub fn kn_sha256(&self) -> Option<[u8; 32]> {
        self.kn_sha
    }

    /// The left-context length the file declares (version 5, docs/spec/semantic-rerank.md §5.2); `None` for versions 1 to 4, which the
    /// engine keys with `learn::context_key` as before.
    pub fn left_len(&self) -> Option<usize> {
        self.left_len
    }

    /// The key a stretch is scored with, `before` being the text in front of it (the left context, then the display before the
    /// stretch): for a model declaring L (SJTL0005) its last L characters as they are; for versions 1 to 4 `learn::context_key` of it.
    /// Boundary-format models also apply `key_for_len` before scoring.
    pub fn key_for(&self, before: &str) -> String {
        match self.left_len {
            Some(l) => last_chars(before, l),
            None => context_key(before),
        }
    }

    /// The policy-key threshold K for models with the boundary flag.
    pub fn boundary_k(&self) -> Option<usize> {
        self.boundary_k
    }

    pub fn use_eos(&self) -> bool {
        self.use_eos
    }

    pub(in crate::tinylm) fn sep_id(&self) -> Option<u32> {
        self.boundary_k.map(|_| (self.v - 1 - usize::from(self.use_eos)) as u32)
    }

    pub(in crate::tinylm) fn max_rerank_cand_len(&self) -> usize {
        self.ctx - 1 - usize::from(self.use_eos)
    }

    /// The key a stretch is scored with when the longest candidate of its pool has `n` characters (docs/spec/semantic-rerank.md §5.2). Versions
    /// 1 to 5 and a version 6 without the boundary flag ignore `n`: `key_for`. With the boundary flag (the research side's
    /// `keys.policy_key_b(before[-L:], n, K)`): the last L characters of `before`, each run of non-Han characters one `SEP_CHAR`
    /// (a leading one dropped), cut in 16-token steps to fit the longest candidate and special tokens (exactly when less than one step fits); when that holds at
    /// least K Han characters it is the key, else the shipped key (`context_key` of those L characters, `SENTINEL` being empty) cut the same way.
    pub fn key_for_len(&self, before: &str, n: usize) -> String {
        self.boundary_key(before, self.max_rerank_cand_len().saturating_sub(n), PRED_KEY_STEP)
    }

    pub fn key_for_pred_chain(&self, before: &str, n: usize) -> String {
        self.boundary_key(before, (self.ctx - 1).saturating_sub(n), 1)
    }

    fn boundary_key(&self, before: &str, keep: usize, step: usize) -> String {
        let (Some(k), Some(l)) = (self.boundary_k, self.left_len) else { return self.key_for(before) };
        let raw = last_chars(before, l);
        // Anchor the cut to the start of the job, including earlier stretches already outside L.
        let skipped = before.len() - raw.len();
        let skipped = before[..skipped].chars().count() % step;
        let fit = |mut t: Vec<char>| -> Vec<char> {
            let overflow = t.len().saturating_sub(keep);
            let cut = if keep < step || t.len() < step {
                overflow
            } else {
                ((overflow + skipped).div_ceil(step) * step - skipped).min(t.len())
            };
            t.drain(..cut);
            if t.first() == Some(&SEP_CHAR) {
                t.remove(0);
            }
            t
        };
        let mut long: Vec<char> = Vec::new();
        for c in raw.chars() {
            if is_han(c) {
                long.push(c);
            } else if !long.is_empty() && long.last() != Some(&SEP_CHAR) {
                long.push(SEP_CHAR);
            }
        }
        let long = fit(long);
        if long.iter().filter(|&&c| c != SEP_CHAR).count() >= k {
            return long.into_iter().collect();
        }
        let ship = context_key(&raw);
        fit(if ship == SENTINEL { Vec::new() } else { ship.chars().collect() }).into_iter().collect()
    }

    /// docs/spec/prediction.md §3.3 step 8: the key the prediction row scores a start with, `before` being the text before the start: `key_for_pred_chain` of
    /// `before` with its front cut first when it is longer than `PRED_KEY_MAX` characters, by the fewest whole `PRED_KEY_STEP`s that bring it to
    /// `PRED_KEY_MAX` or fewer. The rerank jobs keep `key_for_len` of the whole text.
    pub fn key_for_pred(&self, before: &str, n: usize) -> String {
        let len = before.chars().count();
        let cut = if len > PRED_KEY_MAX { (len - PRED_KEY_MAX).div_ceil(PRED_KEY_STEP) * PRED_KEY_STEP } else { 0 };
        let at = before.char_indices().nth(cut).map_or(before.len(), |(i, _)| i);
        self.key_for_pred_chain(&before[at..], n)
    }

    /// SHA-256 (hex) of the `.sjtl` bytes `load_paired` parsed (empty for `parse` and `load`).
    pub fn file_sha256(&self) -> &str {
        &self.file_sha
    }

    /// SHA-256 (hex) of the n-gram model alpha and tau were tuned with.
    pub fn ngram_sha256(&self) -> String {
        hex(&self.ng_sha)
    }
}
