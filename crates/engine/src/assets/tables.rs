use super::{LoadError, LoadSource, PACK_FILES, READING_EXEMPT_FILE, WORD_BOOST_FILE, load_file_name, read_file};
use crate::Lexicon;
use crate::digits::DigitTable;
use crate::language::zhuyin::reading::{ReadingDecode, base_char_mass};
use crate::lm::{WordBoost, WordBoostRow};
use crate::storage::sha256::sha256_hex;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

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

pub fn load_reading_decode(lex: &Lexicon, data_dir: &Path) -> Result<ReadingDecode, LoadError> {
    let mass = match lex.core_base_mass() {
        Some(mass) => mass,
        None => {
            let base = data_dir.join("mcbpmf-data.txt");
            let fail = |e: std::io::Error| LoadError::Read {
                source: LoadSource::DataDir,
                kind: e.kind(),
                file: "mcbpmf-data.txt".into(),
            };
            let reader = std::fs::File::open(&base).map(std::io::BufReader::new).map_err(fail)?;
            base_char_mass(lex, reader).map_err(fail)?
        }
    };
    let rd = ReadingDecode::new_with_mass(lex, &mass);
    let exempt = read_file(data_dir.join(READING_EXEMPT_FILE), LoadSource::DataDir)?;
    let rd = rd.with_exempt(&exempt).map_err(|detail| LoadError::Parse {
        source: LoadSource::DataDir,
        file: READING_EXEMPT_FILE.into(),
        detail,
    })?;
    Ok(rd.with_mass_from(lex, &mass).with_syllable_norm(lex))
}

pub fn load_word_boost(
    lex: &Lexicon,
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
    check_word_boost_rows(lex, &path, LoadSource::DataDir, &rows)?;
    Ok(Some(Arc::new(WordBoost::from_digest(rows, digest, "wb"))))
}

fn check_word_boost_rows(
    lex: &Lexicon,
    path: &Path,
    source: LoadSource,
    rows: &[WordBoostRow],
) -> Result<(), LoadError> {
    let bad = |detail: String| LoadError::Parse { source, file: load_file_name(path), detail };
    let view = lex.core.startup_view();
    for r in rows {
        let ids = lex.core.ids(&r.syls);
        let found = view.find(&ids).is_some_and(|ri| view.range(ri).any(|p| view.word(p) == r.word.as_str()));
        if !found {
            return Err(bad(format!("line {}: word under this reading is not in the core lexicon", r.line)));
        }
    }
    Ok(())
}

pub fn load_word_boosts(
    lex: &Lexicon,
    data_dir: &Path,
    packs: Option<(&Path, u32)>,
    names: bool,
    reuse: Option<&Arc<WordBoost>>,
) -> Result<(Option<Arc<WordBoost>>, Option<Arc<WordBoost>>), LoadError> {
    let file = load_word_boost(lex, data_dir, names, reuse)?;
    let Some((pdir, mask)) = packs else { return Ok((file.clone(), file)) };
    let mut seen: HashSet<(Vec<String>, String)> = file.iter().flat_map(|wb| wb.rows().iter().cloned()).collect();
    let mut tables: Vec<WordBoost> = Vec::new();
    for (bit, add_file) in PACK_FILES {
        let (name, path) =
            (add_file.trim_end_matches("-add.tsv"), pdir.join(add_file.replace("-add.tsv", "-boost.tsv")));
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
        check_word_boost_rows(lex, &path, LoadSource::PackDir, &rows)?;
        tables.push(WordBoost::labeled(rows, &text, &format!("pb:{name}")));
    }
    if tables.is_empty() {
        return Ok((file.clone(), file));
    }
    let all = WordBoost::merged(file.iter().map(|wb| &**wb).chain(&tables));
    Ok((file, Some(Arc::new(all))))
}
