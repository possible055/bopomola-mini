mod lexicon;
mod packs;
mod tables;

pub use lexicon::{
    capped_core_streamed, capping_overlay, capping_overlay_detailed, load_capped_core, load_curated_mask, load_lexicon,
    load_lexicon_extra_detailed, load_lexicon_extra_mode, load_lexicon_packs, load_lexicon_packs_detailed,
};
pub(crate) use lexicon::{
    load_capped_core_mode, load_lexicon_core_text, load_lexicon_engine, stream_capping_word_bits,
    stream_curated_word_bits, stretch_broken_curated,
};
pub(crate) use packs::stream_packs_into_layer;
pub use packs::{read_packs_detailed, read_packs_split};
pub use tables::{load_digit_table, load_reading_decode, load_word_boost, load_word_boosts};

use std::path::{Path, PathBuf};

/// Pack bits of `Engine::new_with_packs` and `shanjie_engine_new_packs` (docs/spec/lexicon-and-packs.md §4.1, §4.2; `PACK_QUOTES`:
/// docs/spec/lexicon-and-packs.md §7.2, §4.1, §4.2; `PACK_IT`: docs/spec/lexicon-and-packs.md §4.1; `PACK_MEME`: docs/spec/lexicon-and-packs.md §9;
/// `PACK_BEAUTY`: docs/spec/lexicon-and-packs.md §8; `PACK_MEDICAL`, `PACK_LEGAL`, `PACK_ASTRO`, `PACK_ACGMEME`: docs/spec/lexicon-and-packs.md §4.1, §12, §13).
pub const PACK_ACG: u32 = 1;
pub const PACK_QUOTES: u32 = 2;
pub const PACK_IT: u32 = 4;
pub const PACK_MEME: u32 = 8;
pub const PACK_BEAUTY: u32 = 16;
pub const PACK_MEDICAL: u32 = 32;
pub const PACK_LEGAL: u32 = 64;
pub const PACK_ASTRO: u32 = 128;
pub const PACK_ACGMEME: u32 = 256;
pub const PACK_DEFAULT: u32 = PACK_ACG | PACK_IT | PACK_MEME | PACK_BEAUTY;
pub const PACK_ALL: u32 =
    PACK_ACG | PACK_QUOTES | PACK_IT | PACK_MEME | PACK_BEAUTY | PACK_MEDICAL | PACK_LEGAL | PACK_ASTRO | PACK_ACGMEME;
/// The packs whose rows `CappedLexicon::with_packs` reads (docs/spec/decoder.md §2.5): rows tagged `lm::PACK_OOV_TAG` are
/// unknown to the model, scored by the pack alone, not capped; the other rows are capped as overlay words, except that a word the model
/// never saw keeps its pack score. Only the anime pack for now; the quotes pack, the IT pack, the meme pack, the beauty pack, the medical pack, the legal pack, the astrology pack, the anime meme quotes pack and a pack added later are capped like any overlay.
pub const PACK_OOV: u32 = PACK_ACG;
/// A pack's overlay file inside the packs directory, in the order the packs are appended.
pub const PACK_FILES: [(u32, &str); 9] = [
    (PACK_ACG, "acg-add.tsv"),
    (PACK_QUOTES, "quotes-add.tsv"),
    (PACK_IT, "it-add.tsv"),
    (PACK_MEME, "meme-add.tsv"),
    (PACK_BEAUTY, "beauty-add.tsv"),
    (PACK_MEDICAL, "medical-add.tsv"),
    (PACK_LEGAL, "legal-add.tsv"),
    (PACK_ASTRO, "astro-add.tsv"),
    (PACK_ACGMEME, "acgmeme-add.tsv"),
];

/// The always-on names layer (docs/spec/lexicon-and-packs.md §3, §1.1): read after `sandhi-add.tsv` into the lexicon
/// and, like `overlay-add.tsv`, into the capping text. Missing is a load failure, as for `overlay-add.tsv`.
pub const NAMES_FILE: &str = "names-add.tsv";

/// The variant-order table in the data directory (docs/spec/decoder.md §2.3): `reading<TAB>less-typed<TAB>more-typed<TAB>source` rows.
pub const VARIANT_ORDER_FILE: &str = "variant-order.tsv";

/// The precompiled always-on lexicon in the data directory (docs/spec/lexicon-binary.md): optional; when it is there the core is mapped from it
/// instead of built from the text, and a file that fails any check (or is stale) is a load failure, never the text route.
pub const LEXICON_BIN_FILE: &str = "lexicon-core.sjlx";

/// The precompiled core part of the prediction index and capped scores of the always-on lexicon in the data directory
/// (docs/spec/prediction-index-binary.md): optional; when it is there `load_lm` maps it instead of capping the lexicon and building the
/// tables, and a file that fails any check is a load failure, never the build.
pub const PREDIDX_BIN_FILE: &str = crate::predidx::FILE;

/// The rerank-protect list in the data directory (docs/spec/lexicon-and-packs.md §2.12): words the rerank may not take out of the n-gram's
/// first choice, with no score change.
pub const RERANK_PROTECT_FILE: &str = "rerank-protect.tsv";

/// A pack's own protect table beside its `-add.tsv` in the packs directory (`medical-protect.tsv`, …; docs/spec/lexicon-and-packs.md §2.12):
/// the same rows and checks as `RERANK_PROTECT_FILE`, read only while that pack is loaded, optional.
pub const PACK_PROTECT_SUFFIX: &str = "-protect.tsv";

/// The reading-decode exemption list in the data directory (docs/spec/decoder.md §5): `syllable<TAB>character` rows whose term is 0.
pub const READING_EXEMPT_FILE: &str = "std-exempt.tsv";

/// The word-boost table in the data directory (docs/spec/decoder.md §4.8): optional; absent leaves the feature off.
pub const WORD_BOOST_FILE: &str = "word-boost.tsv";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineError {
    /// Data files missing or unparsable (ABI code 3).
    LoadFailed,
    /// Decode failure; the engine has already reset itself (ABI code 4).
    Internal,
}

/// Which input slot a [`LoadError`] came from (pathless, so CLI callers can format the exact path without guessing by basename).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadSource {
    DataDir,
    DataDirRoot,
    PackDir,
    ExtraFile,
    LexiconBin,
}

/// Why a lexicon load failed, for messages: the file name that could not be read and its `ErrorKind`, or the lexicon text
/// that did not parse (`file` is the file or directory name without parent directories, `detail` the `Lexicon` parse error).
/// The C ABI and `EngineError` stay as they were; the plain functions map this to `LoadFailed`.
#[derive(Debug)]
pub enum LoadError {
    Read { source: LoadSource, file: String, kind: std::io::ErrorKind },
    Parse { source: LoadSource, file: String, detail: String },
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Read { file, kind, .. } => write!(f, "cannot read {file} ({kind:?})"),
            LoadError::Parse { file, detail, .. } => write!(f, "cannot parse the lexicon in {file}: {detail}"),
        }
    }
}

/// Evaluation only (`shanjie-eval --lexicon-bin`, `shanjie-replay --lexicon-bin`): the `.sjlx` every lexicon load of this process maps instead
/// of looking in the data directory, its five source files' SHA-256 checked too. `None`: the data directory decides again.
static LEXICON_BIN: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Evaluation only: sets the file of `LEXICON_BIN` (call it before loading the lexicon), like `tone3::set_neutral_delta`.
pub fn set_lexicon_bin(path: Option<PathBuf>) {
    *LEXICON_BIN.lock().unwrap_or_else(|e| e.into_inner()) = path;
}

/// Evaluation only (`shanjie-eval --pred-row-dump --predidx-bin`, `shanjie-replay --predidx-bin`): the `.sjpi` every `load_lm` of this process
/// maps instead of looking in the data directory. `None`: the data directory decides again.
static PREDIDX_BIN: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Evaluation only: sets the file of `PREDIDX_BIN` (call it before `load_lm`), like `set_lexicon_bin`.
pub fn set_predidx_bin(path: Option<PathBuf>) {
    *PREDIDX_BIN.lock().unwrap_or_else(|e| e.into_inner()) = path;
}

/// Evaluation only (`shanjie-eval --pred-row-dump --lmidx-bin`, `shanjie-replay --lmidx-bin`): the model index file (`.sjli`,
/// docs/spec/models.md §2.4) every `load_lm` of this process maps instead of looking beside the model. `None`: the model's folder decides again.
pub(crate) static LMIDX_BIN: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Evaluation only: sets the file of `LMIDX_BIN` (call it before `load_lm`), like `set_predidx_bin`.
pub fn set_lmidx_bin(path: Option<PathBuf>) {
    *LMIDX_BIN.lock().unwrap_or_else(|e| e.into_inner()) = path;
}

pub(crate) fn load_file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "<dir>".into())
}

pub(crate) fn read_file(p: PathBuf, source: LoadSource) -> Result<String, LoadError> {
    std::fs::read_to_string(&p).map_err(|e| LoadError::Read { source, kind: e.kind(), file: load_file_name(&p) })
}

/// The lines of a file (line ends `\n` or `\r\n` removed, like `str::lines`), read through a 64 KiB buffer.
fn stream_lines(path: PathBuf, source: LoadSource, on_line: impl FnMut(&str)) -> Result<(), LoadError> {
    let f = std::fs::File::open(&path).map_err(|e| LoadError::Read {
        source,
        kind: e.kind(),
        file: load_file_name(&path),
    })?;
    crate::language::zhuyin::reading::for_each_line(std::io::BufReader::with_capacity(64 * 1024, f), on_line)
        .map_err(|e| LoadError::Read { source, kind: e.kind(), file: load_file_name(&path) })
}

/// The overlay text the lexicon is parsed with: `overlay-add.tsv` then `sandhi-add.tsv`, with a line
/// break between them even if the first lacks a trailing one. Appends in place
/// with an exact reserve: peak RSS of the engine_lm production replay (2026-10-04) was 373 MB before S2r,
/// 390 MB when the 17 MB overlay-add.tsv was copied, 411 MB when push_str grew it by doubling, 375 MB now.
fn join_overlays(mut overlay: String, sandhi: &str) -> String {
    overlay.reserve_exact(sandhi.len() + 1);
    if !overlay.is_empty() && !overlay.ends_with('\n') {
        overlay.push('\n');
    }
    overlay.push_str(sandhi);
    overlay
}
