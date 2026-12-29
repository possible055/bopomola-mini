use super::parse::Rd;
use super::{CLASS_MAGIC, Classes, KN_MAGIC, KN_N, Kn, Lm, NO_CLASS, TriSlot};
use crate::lm::capped::fmt_g;
use crate::lm::{
    LmError, LmIdxFrom, Profile, Scoring, beside, kn_beta, le_f64, le_u16, le_u32, staged_or_empty, tri_file,
};
use crate::lmidx;
use crate::storage::backing::{AssetMode, StagedBytes};
use crate::storage::sha256::sha256;
use crate::trigram::Tri;
use std::path::Path;
use std::sync::OnceLock;

impl Lm {
    pub(crate) fn embedded_index(&self) -> bool {
        matches!(self.layout, super::LmLayout::V2(_))
    }

    fn tri_profile(&self, profile: Profile) -> Profile {
        if self.embedded_index() { Profile::Formal } else { profile }
    }

    /// The model at `path` and the `classes.sjc` beside it (docs/spec/models.md §2.2). A missing or mismatching class
    /// file is an error, never a silent fallback. A `kn.sjkn` beside the model switches the Kneser-Ney term on
    /// (docs/spec/decoder.md §3.3); one that does not match the model is an error too.
    pub fn load(path: &Path) -> Result<Lm, LmError> {
        Lm::load_with(path, true, true)
    }

    /// The model without the class term (`--no-classes`); a `kn.sjkn` beside it is still read.
    pub fn load_without_classes(path: &Path) -> Result<Lm, LmError> {
        Lm::load_with(path, false, true)
    }

    /// `load` with the class file (`classes`) and the Kneser-Ney side file (`kn`) each optional (`--no-classes`, `--no-kn`).
    /// With `kn` on, no `kn.sjkn` path is simply off; one that exists (a dangling symlink included) but cannot be
    /// read or does not match is `KnSide`, never ignored. The trigram tables beside the model (`trigram.sjt3`, `trigram-chat.sjt3`) are read the same way.
    pub fn load_with(path: &Path, classes: bool, kn: bool) -> Result<Lm, LmError> {
        Lm::load_opts(path, classes, kn, &[Profile::Chat, Profile::Formal])
    }

    /// `load_with` with the trigram tables optional too: only the tables of the profiles in `tri` are read (`&[]` for `--no-tri`, one
    /// profile for the CLI, `&[Profile::Chat, Profile::Formal]` for the engine). For such a profile, a table file (`trigram.sjt3`
    /// formal, `trigram-chat.sjt3` chat) that exists (a dangling symlink included) but cannot be read or does not match the model is
    /// `TriTable`; no such path is off.
    ///
    /// The model's index file is never read here (`load_indexed` and `load_indexed_for_profile` are the entries that read it): a `.sjli` beside the model plays no part.
    pub fn load_opts(path: &Path, classes: bool, kn: bool, tri: &[Profile]) -> Result<Lm, LmError> {
        Lm::load_full(path, classes, kn, tri, None, AssetMode::MemoryFirst)
    }

    /// `load` for the engine's main model, with the word offsets and the back-off weights read in place from the model's index file
    /// (`idx`; docs/spec/models.md §2.4) instead of built on the heap. The parse checks every element of the file against the model; a
    /// file that fails anything is `LmError::Index(kind)`, never the heap tables instead.
    pub fn load_indexed(path: &Path, idx: LmIdxFrom<'_>) -> Result<Lm, LmError> {
        Lm::load_full(path, true, true, &[Profile::Chat, Profile::Formal], Some(idx), AssetMode::MemoryFirst)
    }

    /// `load_opts` in load mode `mode` (docs/spec/c-abi.md §5.6): with `AssetMode::SpeedFirst` every file it reads is mapped whole for the
    /// `Lm`'s life (the evaluation CLI's `--asset-mode`, `ColloquialTable::load_mode`). The checks and every value read are the same.
    pub fn load_opts_mode(
        path: &Path,
        classes: bool,
        kn: bool,
        tri: &[Profile],
        mode: AssetMode,
    ) -> Result<Lm, LmError> {
        Lm::load_full(path, classes, kn, tri, None, mode)
    }

    /// `load_indexed` of the model alone (no class file, no Kneser-Ney side file, no trigram table): what checks an index file.
    pub(crate) fn load_plain_indexed(path: &Path, idx: LmIdxFrom<'_>) -> Result<Lm, LmError> {
        Lm::load_full(path, false, false, &[], Some(idx), AssetMode::MemoryFirst)
    }

    fn load_full(
        path: &Path,
        classes: bool,
        kn: bool,
        tri: &[Profile],
        idx: Option<LmIdxFrom<'_>>,
        mode: AssetMode,
    ) -> Result<Lm, LmError> {
        let model = staged_or_empty(path, mode)?;
        let is_v2 = model.starts_with(super::MAGIC_V2);
        let idx = match idx {
            None => None,
            Some(LmIdxFrom::Beside) if is_v2 => None,
            Some(LmIdxFrom::File(_)) | Some(LmIdxFrom::Image(_)) if is_v2 => {
                return Err(LmError::Index(lmidx::LmIdxError::UnsupportedModel));
            }
            Some(LmIdxFrom::Image(b)) => Some(StagedBytes::Mem(b)),
            Some(LmIdxFrom::File(f)) => Some(lmidx::open(f, model.len() as u64, mode).map_err(LmError::Index)?),
            Some(LmIdxFrom::Beside) => {
                let side = path.with_extension(lmidx::EXT);
                if side == path {
                    None
                } else {
                    // `symlink_metadata`: only no entry at all means the heap tables (as for the lexicon file).
                    match std::fs::symlink_metadata(&side) {
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                        _ => Some(lmidx::open(&side, model.len() as u64, mode).map_err(LmError::Index)?),
                    }
                }
            }
        };
        // Parse and seal (or drop on error) the main model and any index first so their staged fd/section handles are released before
        // opening `classes.sjc`, while still checking `classes.sjc`'s open error before unpacking `lm_res` to preserve exact error precedence
        // (e.g. 0-byte model + missing `classes.sjc` -> `LmError::Io`).
        let lm_res = Lm::parse_staged_idx(model, idx);
        let mut lm = if classes {
            let c = staged_or_empty(&path.with_file_name("classes.sjc"), mode)?;
            let mut lm = lm_res?;
            lm.add_classes_staged(c)?;
            lm
        } else {
            lm_res?
        };
        if kn && let Some(side) = beside(path, "kn.sjkn").map_err(|_| LmError::KnSide)? {
            // SAFETY: same read-only staging contract as the model and trigram tables; tools/kn_cont.py and install paths replace by rename.
            let staged = unsafe { StagedBytes::open_staged_mode(&side, None, mode) }.map_err(|_| LmError::KnSide)?;
            lm.add_kn_staged(staged)?;
        }
        let profiles = if is_v2 && !tri.is_empty() { &[Profile::Formal][..] } else { tri };
        for &profile in profiles {
            // Validated via TempMapped then switched to BlockFile + BlockCache (docs/spec/decoder.md §3.5), or speed first kept mapped. The same "exists" test as `beside`.
            if let Some(side) = beside(path, tri_file(profile)).map_err(|_| LmError::TriTable)? {
                // SAFETY: nothing rewrites this file in place while `TempMapped` is alive. The App's Resources and a user's data/lm are
                // replaced only by rename (scripts/install-ime.sh, the installer, the Homebrew cask), and tools/build_trigram.py writes a
                // temp file and renames it onto the target.
                let staged =
                    unsafe { StagedBytes::open_staged_mode(&side, None, mode) }.map_err(|_| LmError::TriTable)?;
                lm.add_tri_staged(profile, staged)?;
            }
        }
        Ok(lm)
    }

    /// SJKN0002 bytes (docs/spec/decoder.md §3.3): magic, V, the model's SHA-256, θ, β, sum of N', N[V]. Checked
    /// (all `KnSide`): magic, V, the hash of the model this `Lm` was parsed from, exact length, β in [0, 1], and the
    /// header sum of N' between the largest N' and the sum of all N' over ids >= 2 (a correct file always is: the sum counts
    /// each variant class once). Turns the Kneser-Ney term on.
    pub fn add_kn(&mut self, side: &[u8]) -> Result<(), LmError> {
        self.add_kn_staged(StagedBytes::Mem(side.to_vec()))
    }

    fn add_kn_staged(&mut self, side: StagedBytes) -> Result<(), LmError> {
        let bad = |_| LmError::KnSide;
        let (theta, beta, total) = {
            let mut r = Rd(&side);
            if r.take(8).map_err(bad)? != KN_MAGIC {
                return Err(LmError::KnSide);
            }
            let v = r.u32().map_err(bad)? as usize;
            let want: String = r.take(32).map_err(bad)?.iter().map(|b| format!("{b:02x}")).collect();
            let (theta, beta, total) = (r.u32().map_err(bad)?, r.f64().map_err(bad)?, r.u64().map_err(bad)?);
            let want_len = v.checked_mul(4).and_then(|n| KN_N.checked_add(n)).ok_or(LmError::KnSide)?;
            if v != self.v || want != self.sha || !(0.0..=1.0).contains(&beta) || side.len() != want_len {
                return Err(LmError::KnSide);
            }
            let (mut max, mut sum) = (0u64, 0u128);
            for id in 2..v {
                let n = le_u32(&side, KN_N + 4 * id) as u64 + 1;
                max = max.max(n);
                sum += n as u128;
            }
            if total == 0 || total < max || total as u128 > sum {
                return Err(LmError::KnSide);
            }
            (theta, beta, total)
        };
        // Eagerly compute SHA-256 before `into_cached()` drops `TempMapped` so `TinyLm::load_paired` -> `kn_sha256()` needs zero runtime I/O.
        let sha = sha256(&side);
        let sha8: String = sha[..4].iter().map(|b| format!("{b:02x}")).collect();
        let kn = Kn { beta, theta, total, raw: side.into_cached(), hashed: (sha, sha8) };
        self.kn = Some(kn);
        Ok(())
    }

    /// The summary-line suffix `+kn:<side file sha8>:θ<θ>:β<β>` (same text as reference/proto/lm_eval.py) with the β `profile` scores
    /// with (`kn_beta`); `None` when the Kneser-Ney term is off. The side file's hash is computed eagerly in `add_kn_staged` before `into_cached()`.
    pub fn kn_tag(&self, profile: Profile) -> Option<String> {
        let k = self.kn.as_ref()?;
        Some(format!("+kn:{}:θ{}:β{}", k.hashed().1, k.theta, fmt_g(self.kn_beta_of(self.scoring(profile))?)))
    }

    /// SHA-256 of the whole side file, from the bytes `add_kn` checked (never read again); `None` when no `kn.sjkn` is
    /// loaded. A version 4 `.sjtl` records this value (docs/spec/models.md §3.5, §8.1; export_sjtl.py `--kn-side` writes
    /// Python's `hashlib.sha256` of the same file), and `TinyLm::load_paired` compares all 32 bytes.
    pub fn kn_sha256(&self) -> Option<[u8; 32]> {
        self.kn.as_ref().map(|k| k.hashed().0)
    }

    /// `load` with `active`'s trigram table mapped and verified immediately, and the other profile's table deferred
    /// until `Lm::ensure_tri` is called (TRIGRAM-SLIM-2A, A0a).
    ///
    /// Retained as a public/test API without `.sjli` index loading; `Engine::load_lm` uses [`Lm::load_indexed_for_profile`].
    pub fn load_for_profile(path: &Path, active: Profile) -> Result<Lm, LmError> {
        Lm::load_lazy(path, true, true, active, None, AssetMode::MemoryFirst)
    }

    /// `load_for_profile` with the model's index file read as `load_indexed` reads it (docs/spec/models.md §2.4): the engine's main model.
    pub fn load_indexed_for_profile(path: &Path, idx: LmIdxFrom<'_>, active: Profile) -> Result<Lm, LmError> {
        Lm::load_indexed_for_profile_mode(path, idx, active, AssetMode::MemoryFirst)
    }

    /// `load_indexed_for_profile` in load mode `mode` (docs/spec/c-abi.md §5.6): with `AssetMode::SpeedFirst` the model, its index file,
    /// classes.sjc, kn.sjkn and both trigram tables (the deferred one too, when `ensure_tri` opens it) are mapped whole for the `Lm`'s
    /// life instead of read through `BlockCache` (SPEEDFIRST-FULLMAP §1.1). The checks and every value read are the same in both modes.
    pub fn load_indexed_for_profile_mode(
        path: &Path,
        idx: LmIdxFrom<'_>,
        active: Profile,
        mode: AssetMode,
    ) -> Result<Lm, LmError> {
        Lm::load_lazy(path, true, true, active, Some(idx), mode)
    }

    /// `load_opts` for a single active profile with the inactive profile deferred (`TriSlot::Deferred`, zero syscalls/mmap until `ensure_tri`).
    #[cfg(test)]
    pub(crate) fn load_opts_lazy(path: &Path, classes: bool, kn: bool, active: Profile) -> Result<Lm, LmError> {
        Lm::load_lazy(path, classes, kn, active, None, AssetMode::MemoryFirst)
    }

    fn load_lazy(
        path: &Path,
        classes: bool,
        kn: bool,
        active: Profile,
        idx: Option<LmIdxFrom<'_>>,
        mode: AssetMode,
    ) -> Result<Lm, LmError> {
        let mut lm = Lm::load_full(path, classes, kn, &[active], idx, mode)?;
        if lm.embedded_index() {
            return Ok(lm);
        }
        let other = match active {
            Profile::Chat => Profile::Formal,
            Profile::Formal => Profile::Chat,
        };
        let slot = TriSlot::Deferred { path: path.with_file_name(tri_file(other)), mode, cell: OnceLock::new() };
        match other {
            Profile::Chat => lm.tri_chat = slot,
            Profile::Formal => lm.tri_formal = slot,
        }
        Ok(lm)
    }

    /// Materialize a deferred trigram table for `profile` (no-op when already loaded or absent).
    /// A missing file (`NotFound`) resolves cleanly to `None` (trigram off for that profile); an existing but corrupt,
    /// mismatched, or dangling-symlink file caches the failure and returns `Err(LmError::TriTable)`.
    pub fn ensure_tri(&self, profile: Profile) -> Result<(), LmError> {
        let slot = match self.tri_profile(profile) {
            Profile::Chat => &self.tri_chat,
            Profile::Formal => &self.tri_formal,
        };
        match slot {
            TriSlot::Loaded(_) => Ok(()),
            TriSlot::Deferred { path, mode, cell } => {
                let res = cell.get_or_init(|| match std::fs::symlink_metadata(path) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(_) => Err(()),
                    Ok(_) => {
                        // SAFETY: same read-only staging contract as `load_opts` (docs/spec/models.md §2.2).
                        let staged = unsafe { StagedBytes::open_staged_mode(path, None, *mode) }.map_err(|_| ())?;
                        let tri = Tri::parse_staged(staged, self.v, &self.sha).map_err(|_| ())?;
                        Ok(Some(tri))
                    }
                });
                match res {
                    Ok(_) => Ok(()),
                    Err(()) => Err(LmError::TriTable),
                }
            }
        }
    }

    /// SJT30001 or SJT30002 bytes (docs/spec/models.md §3.4; layout in core/src/trigram.rs), taken over without a copy (`load_opts` maps the file instead). Checked (all `TriTable`): magic,
    /// V, the hash of the model this `Lm` was parsed from, D, exact length, and all structural/value invariants.
    /// Turns the trigram level on for `profile` (the formal table is `trigram.sjt3`, the chat one `trigram-chat.sjt3`).
    pub fn add_tri_for(&mut self, profile: Profile, table: Vec<u8>) -> Result<(), LmError> {
        self.add_tri_staged(profile, StagedBytes::Mem(table))
    }

    fn add_tri_staged(&mut self, profile: Profile, table: StagedBytes) -> Result<(), LmError> {
        let t = TriSlot::Loaded(Some(Tri::parse_staged(table, self.v, &self.sha)?));
        match self.tri_profile(profile) {
            Profile::Chat => self.tri_chat = t,
            Profile::Formal => self.tri_formal = t,
        }
        Ok(())
    }

    /// The table `profile` scores with; `None` when none is loaded (or still deferred).
    pub(in crate::lm) fn tri_of_profile(&self, profile: Profile) -> Option<&Tri> {
        let slot = match self.tri_profile(profile) {
            Profile::Chat => &self.tri_chat,
            Profile::Formal => &self.tri_formal,
        };
        match slot {
            TriSlot::Loaded(opt) => opt.as_ref(),
            TriSlot::Deferred { cell, .. } => cell.get().and_then(|r| r.as_ref().ok()).and_then(|o| o.as_ref()),
        }
    }

    /// Whether `profile`'s trigram table is currently loaded in memory/mapped (false when absent or still deferred).
    pub fn tri_loaded(&self, profile: Profile) -> bool {
        self.tri_of_profile(profile).is_some()
    }

    /// Whether `profile`'s trigram table is still deferred and has not been opened or mapped yet.
    pub fn tri_deferred_pending(&self, profile: Profile) -> bool {
        let slot = match self.tri_profile(profile) {
            Profile::Chat => &self.tri_chat,
            Profile::Formal => &self.tri_formal,
        };
        matches!(slot, TriSlot::Deferred { cell, .. } if cell.get().is_none())
    }

    /// The table `cfg` scores with: its profile's, when one is loaded (a bare lambda has no profile and no table).
    pub(in crate::lm) fn tri_table(&self, cfg: Scoring) -> Option<&Tri> {
        self.tri_of_profile(cfg.profile?)
    }

    /// Whether `cfg` scores with a trigram table.
    pub fn uses_tri(&self, cfg: Scoring) -> bool {
        self.tri_table(cfg).is_some()
    }

    /// Whether the loaded trigram table of `profile` is a file mapping (`None`: no table). For the tests of `load_opts`.
    #[cfg(test)]
    pub(crate) fn tri_is_mapped(&self, profile: Profile) -> Option<bool> {
        self.tri_of_profile(profile).map(Tri::is_mapped)
    }

    /// The summary-line suffix `+tri:<table sha8>` of `profile`'s table (same text as reference/proto/lm_eval.py); `None` without a
    /// table. The file is hashed on the first call. Whether a profile scores with the table is `uses_tri(scoring(profile))`.
    pub fn tri_tag(&self, profile: Profile) -> Option<&str> {
        self.tri_of_profile(profile).map(Tri::tag)
    }

    /// How `profile` scores a decoded word (docs/spec/decoder.md §3.4, §3.6): the bigram with the side file (β by
    /// `kn_beta`: chat the file's, formal `FORMAL_KN_BETA`), and the trigram level on when the table of that profile is loaded. Only
    /// decoding, `Engine::total_score`, the prediction row (`word_by_id`) and the digit scores (`unigram_back`) take this; the last two use
    /// its lambda and beta, never the table.
    pub fn scoring(&self, profile: Profile) -> Scoring {
        let lam = if self.embedded_index() { 0.75 } else { profile.lambda() };
        Scoring { lam, profile: Some(profile) }
    }

    /// The Kneser-Ney beta `cfg` applies; `None` without a side file.
    pub(in crate::lm) fn kn_beta_of(&self, cfg: Scoring) -> Option<f64> {
        let kn = self.kn.as_ref()?;
        if self.embedded_index() && cfg.profile == Some(Profile::Formal) {
            return Some(1.0);
        }
        Some(kn_beta(kn, cfg.profile))
    }

    /// Model bytes plus classes.sjc bytes: magic, the model's SHA-256, the vocabulary size and the exact length must match.
    pub fn parse_with_classes(model: &[u8], classes: &[u8]) -> Result<Lm, LmError> {
        Lm::parse_staged_with_classes(StagedBytes::Mem(model.to_vec()), StagedBytes::Mem(classes.to_vec()))
    }

    fn parse_staged_with_classes(model: StagedBytes, classes: StagedBytes) -> Result<Lm, LmError> {
        let mut lm = Lm::parse_staged(model)?;
        lm.add_classes_staged(classes)?;
        Ok(lm)
    }

    fn add_classes_staged(&mut self, classes: StagedBytes) -> Result<(), LmError> {
        let (k3, mu, cls_off, emit_off, pc_off) = {
            let total_len = classes.len();
            let mut r = Rd(&classes);
            if r.take(8)? != CLASS_MAGIC {
                return Err(LmError::Format);
            }
            let want: String = r.take(32)?.iter().map(|b| format!("{b:02x}")).collect();
            let (k, mu, v) = (r.u32()? as usize, r.f64()?, r.u32()? as usize);
            if want != self.sha || v != self.v || !(0.0..=1.0).contains(&mu) {
                return Err(LmError::Format);
            }
            let k3 = k.checked_add(3).ok_or(LmError::Format)?;
            let cls_off = total_len - r.0.len();
            let emit_off = cls_off.checked_add(v.checked_mul(2).ok_or(LmError::Format)?).ok_or(LmError::Format)?;
            let pc_off = emit_off.checked_add(v.checked_mul(8).ok_or(LmError::Format)?).ok_or(LmError::Format)?;
            let pc_len = k3.checked_mul(k3).ok_or(LmError::Format)?;
            let want_len = pc_off.checked_add(pc_len.checked_mul(8).ok_or(LmError::Format)?).ok_or(LmError::Format)?;
            if total_len != want_len {
                return Err(LmError::Format);
            }
            // The model hash binds the file to the model, not its numbers: a probability outside [0, 1] or a
            // class id out of range is a malformed file, never a silently wrong ranking.
            let prob_ok = |x: f64| (0.0..=1.0).contains(&x);
            for id in 0..v {
                let cid = le_u16(&classes, cls_off + 2 * id);
                let emit = le_f64(&classes, emit_off + 8 * id);
                if (cid != NO_CLASS && cid as usize >= k3) || !prob_ok(emit) {
                    return Err(LmError::Format);
                }
            }
            for j in 0..pc_len {
                if !prob_ok(le_f64(&classes, pc_off + 8 * j)) {
                    return Err(LmError::Format);
                }
            }
            (k3, mu, cls_off, emit_off, pc_off)
        };
        let sha = sha256(&classes);
        self.classes = Some(Classes { sha, raw: classes.into_cached(), k3, mu, cls_off, emit_off, pc_off });
        Ok(())
    }
}
