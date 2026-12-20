use super::packs::{pack_row_site, read_packs_split, stream_packs_into_layer};
use super::{
    join_overlays, load_file_name, read_file, stream_lines, EngineError, LoadError, LoadSource, LEXICON_BIN,
    LEXICON_BIN_FILE, NAMES_FILE, PACK_FILES, PACK_PROTECT_SUFFIX, PREDIDX_BIN, PREDIDX_BIN_FILE, RERANK_PROTECT_FILE,
    VARIANT_ORDER_FILE,
};
use crate::lm::{CappedLexicon, Demote, Lm};
use crate::storage::backing::AssetMode;
use crate::{Builder, Lexicon, OverlayLayer, VariantOrder};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

/// Base lexicon + overlay from `data_dir` (docs/spec/c-abi.md §8), same as the eval CLI default. The overlay rows are
/// `overlay-add.tsv`, `sandhi-add.tsv` (S2r: MOE-standard 一/不 readings derived from the base, plus rule R6's colloquial 紮 ㄓㄚ), then `names-add.tsv`
/// (the always-on common proper nouns, docs/spec/lexicon-and-packs.md §1.1, §3), in that fixed order; all three are required.
pub fn load_lexicon(data_dir: &Path) -> Result<Arc<Lexicon>, EngineError> {
    load_lexicon_packs(data_dir, None).map(|(lex, _)| lex)
}

/// `load_lexicon` with the rows of `packs` (`(directory, mask)`, see `read_packs_detailed`) after `names-add.tsv`,
/// plus those rows alone (empty with no pack), for `capping_overlay`. `None` or an empty mask: exactly
/// `load_lexicon`. The engine and the evaluation CLI share this.
pub fn load_lexicon_packs(data_dir: &Path, packs: Option<(&Path, u32)>) -> Result<(Arc<Lexicon>, String), EngineError> {
    load_lexicon_packs_detailed(data_dir, packs).map_err(|_| EngineError::LoadFailed)
}

/// `load_lexicon_packs` with the failing file named (the evaluation CLI prints it).
pub fn load_lexicon_packs_detailed(
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
) -> Result<(Arc<Lexicon>, String), LoadError> {
    load_lexicon_extra_detailed(data_dir, packs, None, true)
}

/// `load_lexicon_packs_detailed` plus the evaluation-only `--extra-overlay` file (docs/spec/lexicon-and-packs.md §3.6):
/// its rows join the lexicon after the packs' rows and come back in the returned text, so `capping_overlay` caps them
/// the same way. `None`: exactly `load_lexicon_packs_detailed`. A missing or unreadable file is a load failure naming it.
/// `names` false (the CLI's evaluation-only `--no-names`) leaves `names-add.tsv` out of the lexicon; the engine always passes true.
pub fn load_lexicon_extra_detailed(
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
    extra_file: Option<&Path>,
    names: bool,
) -> Result<(Arc<Lexicon>, String), LoadError> {
    load_lexicon_extra_mode(data_dir, packs, extra_file, names, AssetMode::MemoryFirst)
}

/// `load_lexicon_extra_detailed` reading `lexicon-core.sjlx` as `mode` says (docs/spec/c-abi.md §5.6; the evaluation CLI's `--asset-mode`).
pub fn load_lexicon_extra_mode(
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
    extra_file: Option<&Path>,
    names: bool,
    mode: AssetMode,
) -> Result<(Arc<Lexicon>, String), LoadError> {
    load_lexicon_over(None, data_dir, packs, extra_file, names, mode)
}

/// The capped core of the always-on lexicon `core` (a lexicon without a layer) for the model `lm`, as `load_lm` gets it, the demote table
/// `demote` resolved against it. With a `predidx-core.sjpi` in the data directory (or the `set_predidx_bin` file) the file is mapped and
/// checked in full (`predidx::open`) and the capped core is the file's: its capped entries read in place, its part of the prediction index
/// already in it, and neither overlay-add.tsv nor names-add.tsv read here. A refusal is `Err(Some(kind))`, never a panic and never the route
/// below instead; a lexicon built from the text with such a file there is refused (`LexiconNotMapped`). No such file (as for the lexicon
/// file, no directory entry at all: a dangling link is a file that fails to open): capped here from those two files
/// (`capped_core_streamed`), the prediction index built on first use; a file that cannot be read is `Err(None)`.
/// Public for the engine tests, which build the engine's capped core without an engine.
#[doc(hidden)]
pub fn load_capped_core(
    core: &Lexicon,
    data_dir: &Path,
    lm: &Lm,
    demote: Option<&Demote>,
) -> Result<crate::lm::CappedCore, Option<crate::predidx::PredidxError>> {
    load_capped_core_mode(core, data_dir, lm, demote, AssetMode::MemoryFirst)
}

/// `load_capped_core` in load mode `mode`: with `AssetMode::SpeedFirst` a `predidx-core.sjpi` is mapped whole for the core's life
/// (`predidx::open_mode`, docs/spec/c-abi.md §5.6).
pub(crate) fn load_capped_core_mode(
    core: &Lexicon,
    data_dir: &Path,
    lm: &Lm,
    demote: Option<&Demote>,
    mode: AssetMode,
) -> Result<crate::lm::CappedCore, Option<crate::predidx::PredidxError>> {
    let forced = PREDIDX_BIN.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let path = forced.clone().unwrap_or_else(|| data_dir.join(PREDIDX_BIN_FILE));
    if forced.is_none()
        && matches!(std::fs::symlink_metadata(&path), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
    {
        return capped_core_streamed(core, data_dir, lm, demote).map_err(|_| None);
    }
    let mut mapped = crate::predidx::open_mode(&path, Arc::new(core.core_view()), lm, demote, mode).map_err(Some)?;
    let cap = stream_curated_word_bits(&core.core_view(), data_dir, true).map_err(|_| None)?;
    mapped.set_curated(&cap);
    Ok(mapped)
}

/// The always-on lexicon of `data_dir` (see `load_lexicon_core_text`): mapped from `LEXICON_BIN_FILE` when the data directory has one (or from
/// the `set_lexicon_bin` file), held against this run's settings and the source files (`lexbin::open`, read as `mode` says); otherwise built
/// from the text (the same in both modes).
fn load_lexicon_core(data_dir: &Path, names: bool, mode: AssetMode) -> Result<Lexicon, LoadError> {
    let forced = LEXICON_BIN.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let path = forced.clone().unwrap_or_else(|| data_dir.join(LEXICON_BIN_FILE));
    // `symlink_metadata`: only no entry at all means the text route; a dangling link is a file that fails to open.
    if forced.is_none()
        && matches!(std::fs::symlink_metadata(&path), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
    {
        return load_lexicon_core_text(data_dir, names);
    }
    let source = if forced.is_some() { LoadSource::LexiconBin } else { LoadSource::DataDir };
    let core = crate::lexbin::open(
        &path,
        data_dir,
        names,
        crate::language::zhuyin::tone3::neutral_delta(),
        forced.is_some(),
        mode,
    )
    .map_err(|e| LoadError::Parse { source, file: load_file_name(&path), detail: e.to_string() })?;
    Ok(Lexicon::over(Arc::new(core)))
}

/// The always-on lexicon of `data_dir` built from the text: the base, then `overlay-add.tsv`, `sandhi-add.tsv` and (`names`) `names-add.tsv`, with the
/// variant-order table applied. No pack row and no rerank-protect row: `load_lexicon_over` puts those over it.
pub(crate) fn load_lexicon_core_text(data_dir: &Path, names: bool) -> Result<Lexicon, LoadError> {
    // Layer by layer, one pass: each file is streamed through a 64 KiB buffer line by line into the builder, so no file's whole text (the 21 MB
    // overlay) is ever held. The files are read in the order of the layers (base, overlay, sandhi, names), so a read error names the first
    // unreadable one; a bad base score or overlay row stops the feeding (the builder's own flags) while the reading goes on.
    let mut b = Builder::default();
    stream_lines(data_dir.join("mcbpmf-data.txt"), LoadSource::DataDir, |line| b.feed_base_line(line))?;
    b.finish_base();
    let layers = [
        ("overlay-add.tsv", OverlayLayer::Overlay),
        ("sandhi-add.tsv", OverlayLayer::Sandhi),
        (NAMES_FILE, OverlayLayer::Names),
    ];
    for (file, layer) in layers.into_iter().filter(|&(_, l)| names || l != OverlayLayer::Names) {
        stream_lines(data_dir.join(file), LoadSource::DataDir, |line| b.feed_overlay_line(line, layer))?;
    }
    // Required like the other data files (docs/spec/decoder.md §2.3): missing, malformed, or naming a spelling the lexicon lacks is a load failure.
    let variants =
        VariantOrder::parse(&read_file(data_dir.join(VARIANT_ORDER_FILE), LoadSource::DataDir)?).map_err(|e| {
            LoadError::Parse { source: LoadSource::DataDir, file: VARIANT_ORDER_FILE.into(), detail: e.to_string() }
        })?;
    b.finish(Some(&variants), crate::apply_variant_order).map_err(|e| LoadError::Parse {
        source: LoadSource::DataDirRoot,
        file: load_file_name(data_dir),
        detail: e.to_string(),
    })
}

/// `load_lexicon_extra_mode` over an always-on lexicon that is already loaded (`core`: a lexicon without a layer; `None` reads it): the packs' rows and the
/// evaluation-only extra rows become a layer over it (`Lexicon::with_layer_parts`: the `PACK_OOV` prefix of the pack text as `PackOov` rows, the
/// rest as `PackOther`, the extra file as `Extra`), then the rerank-protect rows and each loaded pack's `<pack>-protect.tsv` are checked against the whole. A colloquial row among the packs'
/// rows fails the load, naming the pack file and the row in it (`pack_row_site`).
fn load_lexicon_over(
    core: Option<&Lexicon>,
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
    extra_file: Option<&Path>,
    names: bool,
    mode: AssetMode,
) -> Result<(Arc<Lexicon>, String), LoadError> {
    let loaded;
    let core = match core {
        Some(c) => c,
        None => {
            loaded = load_lexicon_core(data_dir, names, mode)?;
            &loaded
        }
    };
    let (mut extra, oov_len) = match packs {
        Some((dir, mask)) => read_packs_split(dir, mask)?,
        None => (String::new(), 0),
    };
    let (oov, rest) = extra.split_at(oov_len);
    // `read_packs_split` puts a line break between two files when the first lacks one: if it is the first byte of `rest`, it ends the last `PackOov` line.
    let rest = rest.strip_prefix('\n').filter(|_| !oov.is_empty() && !oov.ends_with('\n')).unwrap_or(rest);
    let extra_rows = match extra_file {
        Some(f) => read_file(f.to_path_buf(), LoadSource::ExtraFile)?,
        None => String::new(),
    };
    let lex = core
        .with_layer_parts(&[
            (oov, OverlayLayer::PackOov),
            (rest, OverlayLayer::PackOther),
            (&extra_rows, OverlayLayer::Extra),
        ])
        .map_err(|e| {
            if let (crate::Error::LayerColloqRow { row }, Some((dir, mask))) = (&e, packs) {
                if let Some((file, k)) = pack_row_site(dir, mask, *row) {
                    return LoadError::Parse {
                        source: LoadSource::PackDir,
                        file: file.into(),
                        detail: format!("{e} (row {k} of this pack file)"),
                    };
                }
            }
            LoadError::Parse { source: LoadSource::DataDirRoot, file: load_file_name(data_dir), detail: e.to_string() }
        })?;
    if !extra_rows.is_empty() {
        extra = join_overlays(extra, &extra_rows);
    }
    // Required too (docs/spec/lexicon-and-packs.md §2.12): the rerank-protect words join the manual mask; missing or malformed is a load failure.
    let lex = apply_rerank_protect(lex, data_dir, packs)?;
    Ok((Arc::new(lex), extra))
}

/// Apply `rerank-protect.tsv` and each loaded pack's optional `<pack>-protect.tsv` onto `lex`.
fn apply_rerank_protect(lex: Lexicon, data_dir: &Path, packs: Option<(&Path, u32)>) -> Result<Lexicon, LoadError> {
    let protect = read_file(data_dir.join(RERANK_PROTECT_FILE), LoadSource::DataDir)?;
    let mut lex = lex.with_protected(&protect).map_err(|detail| LoadError::Parse {
        source: LoadSource::DataDir,
        file: RERANK_PROTECT_FILE.into(),
        detail,
    })?;
    // Each loaded pack's own protect table (`<pack>-protect.tsv`, docs/spec/lexicon-and-packs.md §2.12), in `PACK_FILES` order: optional like
    // `<pack>-boost.tsv`, read only for a pack whose bit is set and whose `-add.tsv` is there, so with the packs off nothing here runs.
    if let Some((pdir, mask)) = packs {
        for (bit, add_file) in PACK_FILES {
            if mask & bit == 0 || !pdir.join(add_file).is_file() {
                continue;
            }
            let path = pdir.join(add_file.replace("-add.tsv", PACK_PROTECT_SUFFIX));
            let text = match read_file(path.clone(), LoadSource::PackDir) {
                Ok(t) => t,
                Err(LoadError::Read { kind: std::io::ErrorKind::NotFound, .. }) => continue,
                Err(e) => return Err(e),
            };
            // The file name and the row only (docs/spec/privacy.md §4): the pack folder is the caller's path.
            let file = add_file.replace("-add.tsv", PACK_PROTECT_SUFFIX);
            lex = lex.with_protected(&text).map_err(|detail| LoadError::Parse {
                source: LoadSource::PackDir,
                file,
                detail,
            })?;
        }
    }
    Ok(lex)
}

/// Engine-only lexicon load (`Engine::build`): streams enabled pack files line by line into `LayerBuilder`
/// without allocating the concatenated `extra` text string that `Engine::build` discards.
pub(crate) fn load_lexicon_engine(
    core: Option<&Lexicon>,
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
    mode: AssetMode,
) -> Result<Arc<Lexicon>, LoadError> {
    let loaded;
    let core = match core {
        Some(c) => c,
        None => {
            loaded = load_lexicon_core(data_dir, true, mode)?;
            &loaded
        }
    };
    let lex_res = match packs {
        Some((dir, mask)) => stream_packs_into_layer(core, dir, mask)?,
        None => Ok(core.core_view()),
    };
    let lex = lex_res.map_err(|e| {
        if let (crate::Error::LayerColloqRow { row }, Some((dir, mask))) = (&e, packs) {
            if let Some((file, k)) = pack_row_site(dir, mask, *row) {
                return LoadError::Parse {
                    source: LoadSource::PackDir,
                    file: file.into(),
                    detail: format!("{e} (row {k} of this pack file)"),
                };
            }
        }
        LoadError::Parse { source: LoadSource::DataDirRoot, file: load_file_name(data_dir), detail: e.to_string() }
    })?;
    let lex = apply_rerank_protect(lex, data_dir, packs)?;
    Ok(Arc::new(lex))
}

/// The text `CappedLexicon::with_packs` takes as its overlay: `overlay-add.tsv` and `names-add.tsv` (read here, as `load_lm` always
/// did for the first), then the packs' rows `load_lexicon_packs` returned (no sandhi rows). Its words are capped at their corpus
/// frequency, except the rows of the `PACK_OOV` packs that `with_packs` takes again as its second text and treats by their tag.
pub fn capping_overlay(data_dir: &Path, layer_rows: &str) -> Result<String, EngineError> {
    capping_overlay_detailed(data_dir, layer_rows).map_err(|_| EngineError::LoadFailed)
}

pub fn capping_overlay_detailed(data_dir: &Path, layer_rows: &str) -> Result<String, LoadError> {
    let overlay = read_file(data_dir.join("overlay-add.tsv"), LoadSource::DataDir)?;
    let overlay = join_overlays(overlay, &read_file(data_dir.join(NAMES_FILE), LoadSource::DataDir)?);
    Ok(if layer_rows.is_empty() { overlay } else { join_overlays(overlay, layer_rows) })
}

/// The words `capping_overlay` would hold (`overlay-add.tsv` then `names-add.tsv`), as a `CapMask` over `lex`'s word index, the files read line by line
/// (line ends removed like `str::lines`) through one reused buffer: the text is never held. The pack words are not in it (`CapMask::or_packs`).
/// A file that is missing or not UTF-8 is a load failure, as in `capping_overlay_detailed`.
pub(crate) fn stream_capping_word_bits(lex: &Lexicon, data_dir: &Path) -> Result<crate::lm::CapMask, EngineError> {
    let lv = lex.startup_view();
    let colloq: HashSet<crate::WordBuf<'_>> = lv.colloq_ranges().flatten().map(|p| lv.word(p)).collect();
    let mut cap = crate::lm::CapMask::new(lex);
    for (file, curated_all) in [("overlay-add.tsv", false), (NAMES_FILE, true)] {
        stream_lines(data_dir.join(file), LoadSource::DataDir, |line| {
            cap.feed_line_view(&lv, &colloq, line, curated_all)
        })
        .map_err(|_| EngineError::LoadFailed)?;
    }
    Ok(cap)
}

/// Curated-only streaming over `overlay-add.tsv` (`slang`) and optionally `names-add.tsv` (`names`), for mapped `load_capped_core` and `load_curated_mask`.
fn stream_curated_word_bits(core: &Lexicon, data_dir: &Path, names: bool) -> Result<crate::lm::CapMask, LoadError> {
    let lv = core.startup_view();
    let mut cap = crate::lm::CapMask::new(core);
    let mut colloq: Option<HashSet<String>> = None;
    let files: &[(&str, bool)] =
        if names { &[("overlay-add.tsv", false), (NAMES_FILE, true)] } else { &[("overlay-add.tsv", false)] };
    for &(file, curated_all) in files {
        stream_lines(data_dir.join(file), LoadSource::DataDir, |line| {
            cap.feed_curated_line_view(&lv, &mut colloq, line, curated_all)
        })?;
    }
    Ok(cap)
}

/// Public CLI helper: build the curated anti-split word mask from `data_dir` (`overlay-add.tsv` `slang` rows and, when `names`, `names-add.tsv`).
pub fn load_curated_mask(lex: &Lexicon, data_dir: &Path, names: bool) -> Result<crate::lm::CapMask, LoadError> {
    if lex.has_layer() {
        stream_curated_word_bits(&lex.core_view(), data_dir, names)
    } else {
        stream_curated_word_bits(lex, data_dir, names)
    }
}

/// Precomputes `broken_curated_counts` in the rerank's `view` order (`order` when non-empty, else decoder order)
/// and scatters the counts back into decoder order so `broken_curated[view[0]] == 0`.
pub(crate) fn stretch_broken_curated<W: AsRef<str>, P: AsRef<[W]>>(
    paths: &[P],
    order: &[usize],
    capped: &CappedLexicon,
) -> Vec<u16> {
    if paths.len() < 2 {
        return vec![0; paths.len()];
    }
    if order.is_empty() {
        return crate::tinylm::broken_curated_counts(paths, |w| capped.is_curated(w));
    }
    let view_paths: Vec<&[W]> = order.iter().filter_map(|&i| paths.get(i).map(AsRef::as_ref)).collect();
    let counts = crate::tinylm::broken_curated_counts(&view_paths, |w| capped.is_curated(w));
    let mut out = vec![0u16; paths.len()];
    for (&idx, &c) in order.iter().zip(&counts) {
        if idx < out.len() {
            out[idx] = c;
        }
    }
    out
}

/// The capped core of `core` (a lexicon without a layer) as `Engine::install_lm` builds it without a `predidx-core.sjpi`
/// (`load_capped_core`), and as `shanjie-eval predidx build` builds the one it writes into that file: the overlay words read from
/// `overlay-add.tsv` and `names-add.tsv` line by line (`stream_capping_word_bits`), the demote table `demote` resolved against it. Public for
/// the tests that compare the mapped capped core with this one.
#[doc(hidden)]
pub fn capped_core_streamed(
    core: &Lexicon,
    data_dir: &Path,
    lm: &Lm,
    demote: Option<&Demote>,
) -> Result<crate::lm::CappedCore, EngineError> {
    let cap = stream_capping_word_bits(core, data_dir)?;
    Ok(crate::lm::CappedCore::with_word_masks(core, &cap, lm, demote))
}
