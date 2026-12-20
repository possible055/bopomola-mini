use super::{
    load_file_name, read_file, stream_lines, LoadError, LoadSource, NAMES_FILE, PACK_FILES, READING_EXEMPT_FILE,
    WORD_BOOST_FILE,
};
use crate::digits::DigitTable;
use crate::language::zhuyin::reading::ReadingDecode;
use crate::lm::{WordBoost, WordBoostRow};
use crate::storage::sha256::sha256_hex;
use crate::Lexicon;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

/// The tag of the names-layer rows a `school-list` row of the word-boost table may name (docs/spec/lexicon-and-packs.md §3).
const SCHOOL_LIST_TAG: &str = "school-list";

/// The digit table of the lexicon `lex` in `data_dir`, as `Engine::new` gets it (docs/spec/english-mixed.md §7.8). With the always-on lexicon
/// mapped from a `lexicon-core.sjlx` the table is the file's, read in place (docs/spec/lexicon-binary.md §5): `digits.tsv` is not read, and a
/// file built without a table (no `digits.tsv`, or one that does not parse) gives none. Otherwise `digits.tsv` of `data_dir`: a missing or
/// malformed table is no table and says nothing. Public for the engine tests, which give the engine's table to engines made without `Engine::new`.
#[doc(hidden)]
pub fn load_digit_table(lex: &Lexicon, data_dir: &Path) -> Option<Arc<DigitTable>> {
    match lex.core_digit_table() {
        Some(mapped) => mapped.map(Arc::new),
        None => std::fs::read_to_string(data_dir.join(crate::lexbin::DIGITS_FILE))
            .ok()
            .and_then(|t| DigitTable::parse(&t))
            .map(Arc::new),
    }
}

/// The reading table of the decoder (`reading::ReadingDecode`), built from the merged lexicon (`load_lexicon*`'s) and the data directory: the text
/// of `mcbpmf-data.txt` (the rows the mc estimate counts) and `std-exempt.tsv`. The one function the engine (`load_lm`), the evaluation CLI and the
/// replay call. A missing or unreadable file is a read error naming it, a malformed exemption row a parse error: never a silent table without the exemptions.
pub fn load_reading_decode(lex: &Lexicon, data_dir: &Path) -> Result<ReadingDecode, LoadError> {
    // `mcbpmf-data.txt` is read twice, line by line (the table, then the mass step), so its 7.5 MB text is never held; a file that is not UTF-8
    // fails the first read whatever the lexicon holds, as the whole-file read did.
    let base = data_dir.join("mcbpmf-data.txt");
    let open = || {
        std::fs::File::open(&base).map(std::io::BufReader::new).map_err(|e| LoadError::Read {
            source: LoadSource::DataDir,
            kind: e.kind(),
            file: "mcbpmf-data.txt".into(),
        })
    };
    let fail = |e: std::io::Error| LoadError::Read {
        source: LoadSource::DataDir,
        kind: e.kind(),
        file: "mcbpmf-data.txt".into(),
    };
    let rd = ReadingDecode::new_from_reader(lex, open()?).map_err(fail)?;
    let exempt = read_file(data_dir.join(READING_EXEMPT_FILE), LoadSource::DataDir)?;
    let rd = rd.with_exempt(&exempt).map_err(|detail| LoadError::Parse {
        source: LoadSource::DataDir,
        file: READING_EXEMPT_FILE.into(),
        detail,
    })?;
    Ok(rd.with_mass_from_reader(lex, open()?).map_err(fail)?.with_syllable_norm(lex))
}

/// The word-boost table of `data_dir` (docs/spec/decoder.md §4.8), the one function the engine (`Engine::new*`) and the evaluation CLI call.
/// `Ok(None)` when the file is not there (the feature is off, the decoder is the one without it). A file that is there must hold: a row that
/// breaks the format (`WordBoost::parse_rows`), a `base` row whose (reading, word) is a row of neither `mcbpmf-data.txt` nor `overlay-add.tsv`
/// (a `colloq` row does not count), or a `school-list` row whose (reading, word) is not a `school-list` row of `names-add.tsv` is a parse
/// error naming the line; a file that cannot be read is a read error. With `names` false (the CLI's evaluation-only `--no-names`; the engine
/// always passes true) the `school-list` rows are left out unchecked, and the `base` rows are checked and kept as always. The three files
/// are read line by line, only those a row needs (about 45 ms for the shipped base and overlay on the development Mac, measured 2026-12-01;
/// ponytail: it is the read of their 26 MB, a prefilter on the line's start saved 8 ms of it; fold the check into `load_lm`'s own passes
/// over these files if engine creation needs the time back). `reuse`: a table already checked against the same data files (`Shared`); when the file's
/// bytes are the ones it was read from, it is returned and no lexicon file is read.
pub fn load_word_boost(
    data_dir: &Path,
    names: bool,
    reuse: Option<&Arc<WordBoost>>,
) -> Result<Option<Arc<WordBoost>>, LoadError> {
    let path = data_dir.join(WORD_BOOST_FILE);
    let text = match read_file(path.clone(), LoadSource::DataDir) {
        Ok(t) => t,
        Err(LoadError::Read { kind: std::io::ErrorKind::NotFound, .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    let digest = sha256_hex(text.as_bytes());
    if let Some(wb) = reuse.filter(|wb| wb.sha256() == digest) {
        return Ok(Some(wb.clone()));
    }
    let bad = |detail: String| LoadError::Parse { source: LoadSource::DataDir, file: WORD_BOOST_FILE.into(), detail };
    let rows: Vec<WordBoostRow> =
        WordBoost::parse_rows(&text).map_err(bad)?.into_iter().filter(|r| names || !r.school).collect();
    check_word_boost_rows(data_dir, &path, LoadSource::DataDir, &rows)?;
    Ok(Some(Arc::new(WordBoost::from_digest(rows, digest, "wb"))))
}

/// Checks the word-boost rows against the lexicon layers in `data_dir`.
fn check_word_boost_rows(
    data_dir: &Path,
    path: &Path,
    source: LoadSource,
    rows: &[WordBoostRow],
) -> Result<(), LoadError> {
    let bad = |detail: String| LoadError::Parse { source, file: load_file_name(path), detail };
    // (reading with `-` between the syllables, word) of every row of each layer, and which of them a file of its layer held (a key is in one
    // layer only: `parse_rows` refuses it twice).
    let key = |r: &WordBoostRow| (r.syls.join("-"), r.word.clone());
    let keys =
        |school: bool| -> Vec<(String, String)> { rows.iter().filter(|r| r.school == school).map(key).collect() };
    let (want, want_school) = (keys(false), keys(true));
    let mut found: HashSet<(String, String)> = HashSet::new();
    // The table is a few dozen rows: a scan of them per line, an allocation only for a hit.
    let mut hit = |want: &[(String, String)], r: &str, w: &str| {
        if want.iter().any(|(wr, ww)| ww == w && wr == r) {
            found.insert((r.to_string(), w.to_string()));
        }
    };
    if !want.is_empty() {
        // As `Builder::feed_base_line` reads the base (three whitespace-separated fields; `#` and `_` lines are no rows).
        stream_lines(data_dir.join("mcbpmf-data.txt"), LoadSource::DataDir, |line| {
            let mut it = line.split_whitespace();
            if let (Some(r), Some(w), Some(_), None, false) =
                (it.next(), it.next(), it.next(), it.next(), line.starts_with(['#', '_']))
            {
                hit(&want, r, w);
            }
        })?;
        stream_lines(data_dir.join("overlay-add.tsv"), LoadSource::DataDir, |line| {
            let mut it = line.split('\t');
            if let (Some(r), Some(w), Some(_), Some(tag)) = (it.next(), it.next(), it.next(), it.next()) {
                if tag != crate::language::zhuyin::tone3::COLLOQ_TAG {
                    hit(&want, r, w);
                }
            }
        })?;
    }
    if !want_school.is_empty() {
        stream_lines(data_dir.join(NAMES_FILE), LoadSource::DataDir, |line| {
            let mut it = line.split('\t');
            if let (Some(r), Some(w), Some(_), Some(SCHOOL_LIST_TAG)) = (it.next(), it.next(), it.next(), it.next()) {
                hit(&want_school, r, w);
            }
        })?;
    }
    if let Some(r) = rows.iter().find(|r| !found.contains(&key(r))) {
        let why = if r.school {
            "a school-list row whose word under this reading is no school-list row of names-add.tsv"
        } else {
            "a base row whose word under this reading is in neither mcbpmf-data.txt nor overlay-add.tsv"
        };
        return Err(bad(format!("line {}: {why}", r.line)));
    }
    Ok(())
}

/// The word-boost tables of an engine (docs/spec/decoder.md §4.8, docs/spec/lexicon-and-packs.md §2.13): `word-boost.tsv` of `data_dir` (`load_word_boost`;
/// `reuse` as there) and, for each pack of `packs`' mask whose `-add.tsv` is in the packs directory, in `PACK_FILES` order, `<pack>-boost.tsv` of the packs directory (the pack's name is its file's
/// name without `-add.tsv`). A pack table is optional like `word-boost.tsv`; the same format and checks, except that its layer must be `base` and that
/// no (reading, word) may be in it and in `word-boost.tsv` or an earlier pack table (a parse error naming the pack table's file and line). Returns the
/// `word-boost.tsv` table alone (what `Shared` keeps) and all the tables as one (what the decoder gets); the two are the same table without a pack table.
/// Each pack table is checked against the lexicon files with a pass of its own (about 45 ms, as `load_word_boost`'s).
pub fn load_word_boosts(
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
    names: bool,
    reuse: Option<&Arc<WordBoost>>,
) -> Result<(Option<Arc<WordBoost>>, Option<Arc<WordBoost>>), LoadError> {
    let file = load_word_boost(data_dir, names, reuse)?;
    let Some((pdir, mask)) = packs else { return Ok((file.clone(), file)) };
    let mut seen: HashSet<(Vec<String>, String)> = file.iter().flat_map(|wb| wb.rows().iter().cloned()).collect();
    let mut tables: Vec<WordBoost> = Vec::new();
    for (bit, add_file) in PACK_FILES {
        let (name, path) =
            (add_file.trim_end_matches("-add.tsv"), pdir.join(add_file.replace("-add.tsv", "-boost.tsv")));
        // Only a pack that is loaded: its bit in the mask and its `-add.tsv` present (a missing pack file contributes nothing, docs/spec/lexicon-and-packs.md §1.1).
        if mask & bit == 0 || !pdir.join(add_file).is_file() {
            continue;
        }
        let text = match read_file(path.clone(), LoadSource::PackDir) {
            Ok(t) => t,
            Err(LoadError::Read { kind: std::io::ErrorKind::NotFound, .. }) => continue,
            Err(e) => return Err(e),
        };
        let bad =
            |detail: String| LoadError::Parse { source: LoadSource::PackDir, file: load_file_name(&path), detail };
        let rows = WordBoost::parse_rows(&text).map_err(bad)?;
        if let Some(r) = rows.iter().find(|r| r.school) {
            return Err(bad(format!("line {}: a pack's table takes layer base only", r.line)));
        }
        if let Some(r) = rows.iter().find(|r| !seen.insert((r.syls.clone(), r.word.clone()))) {
            return Err(bad(format!(
                "line {}: this word under this reading is in word-boost.tsv or an earlier pack table",
                r.line
            )));
        }
        check_word_boost_rows(data_dir, &path, LoadSource::PackDir, &rows)?;
        tables.push(WordBoost::labeled(rows, &text, &format!("pb:{name}")));
    }
    if tables.is_empty() {
        return Ok((file.clone(), file));
    }
    let all = WordBoost::merged(file.iter().map(|wb| &**wb).chain(&tables));
    Ok((file, Some(Arc::new(all))))
}
