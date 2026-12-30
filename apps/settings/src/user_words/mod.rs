pub(crate) mod reading;

use crate::data_file::{Pinned, StoreErr, pin, replace_in};
use bopomola_config::{VAL_USER_WORDS_GEN, registry as reg};
use bopomola_protocol::ids::IDS;
use bopomola_shuangpin::user_words::{
    Entry, EntryError, FILE_NAME, FileError, InsertError, MAX_BYTES, MAX_PER_READING, MAX_WORDS, UserWords, WORD_MAX,
    WORD_MIN,
};
use bopomola_winutil::fs;
use std::path::Path;
use windows::Win32::System::Registry::{HKEY, KEY_READ, KEY_WRITE};

const TMP_FILE_NAME: &str = "user-words.tsv.tmp";

/// Why the file cannot be edited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Problem {
    Line(usize),
    Header,
    Newer,
    Unreadable,
}

impl Problem {
    pub(crate) fn message(self) -> String {
        match self {
            Self::Line(n) => format!("自訂詞檔案第 {n} 行格式不符，修正或清空後才能編輯。"),
            Self::Header => "自訂詞檔案格式不符，修正或清空後才能編輯。".to_owned(),
            Self::Newer => "自訂詞檔案由較新版本建立，請更新後再編輯。".to_owned(),
            Self::Unreadable => "無法讀取自訂詞檔案。".to_owned(),
        }
    }

    pub(crate) fn can_clear(self) -> bool {
        self != Self::Newer
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditError {
    Insert(InsertError),
    File(Problem),
    Store,
    /// The file is saved, but the host was not told to read it.
    Registry,
}

impl From<StoreErr> for EditError {
    fn from(_: StoreErr) -> Self {
        Self::Store
    }
}

impl EditError {
    pub(crate) fn message(self) -> String {
        match self {
            Self::Insert(InsertError::Duplicate) => "這個詞已在清單中。".to_owned(),
            Self::Insert(InsertError::ReadingFull) => format!("這組注音最多只能加入 {MAX_PER_READING} 個詞。"),
            Self::Insert(InsertError::Full) => format!("自訂詞已達上限（{MAX_WORDS} 個）。"),
            Self::File(problem) => problem.message(),
            Self::Store => "無法儲存，請稍後再試。".to_owned(),
            Self::Registry => "已儲存，但輸入法尚未更新。請重新登入 Windows。".to_owned(),
        }
    }
}

pub(crate) fn entry_message(error: EntryError, reading: &str) -> String {
    match error {
        EntryError::Word => format!("請輸入 {WORD_MIN} 到 {WORD_MAX} 個漢字。"),
        EntryError::Count { chars, syllables } if syllables < chars => {
            format!("有 {chars} 個字，但只有 {syllables} 個音節。")
        }
        EntryError::Count { chars, syllables } => format!("只有 {chars} 個字，但有 {syllables} 個音節。"),
        EntryError::Syllable(i) => {
            let syllable = reading.split(' ').filter(|s| !s.is_empty()).nth(i).unwrap_or_default();
            format!("第 {} 個音節「{syllable}」不正確。", i + 1)
        }
    }
}

/// Whether the word can be added, and what to show while it is typed.
pub(crate) fn check(word: &str, reading: &str) -> (bool, String) {
    let word = word.trim();
    if word.is_empty() || reading.is_empty() {
        return (false, String::new());
    }
    match Entry::new(reading, word) {
        Ok(_) => (true, "詞和注音數量相符。".to_owned()),
        Err(EntryError::Syllable(i))
            if !reading.ends_with(' ') && i + 1 == reading.split(' ').filter(|s| !s.is_empty()).count() =>
        {
            (false, String::new())
        }
        Err(e) => (false, entry_message(e, reading)),
    }
}

/// The words that could be read, with what is wrong with the file.
pub(crate) struct Loaded {
    pub words: UserWords,
    pub problem: Option<Problem>,
}

fn read(dir: &Pinned) -> Loaded {
    let bytes = match dir.read(FILE_NAME, MAX_BYTES) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Loaded { words: UserWords::default(), problem: None },
        Err(StoreErr) => return Loaded { words: UserWords::default(), problem: Some(Problem::Unreadable) },
    };
    match UserWords::parse(&bytes) {
        Ok(parsed) => Loaded { words: parsed.words, problem: parsed.bad_line.map(Problem::Line) },
        Err(e) => Loaded {
            words: UserWords::default(),
            problem: Some(if e == FileError::Newer { Problem::Newer } else { Problem::Header }),
        },
    }
}

fn load_in(local_app_data: &Path, dir_name: &str) -> Loaded {
    match pin(local_app_data, dir_name, false) {
        Ok(Some(dir)) => read(&dir),
        Ok(None) => Loaded { words: UserWords::default(), problem: None },
        Err(StoreErr) => Loaded { words: UserWords::default(), problem: Some(Problem::Unreadable) },
    }
}

fn edit_in(
    local_app_data: &Path,
    dir_name: &str,
    reg_root: HKEY,
    reg_subkey: &str,
    change: impl FnOnce(Loaded) -> Result<UserWords, EditError>,
) -> Result<(), EditError> {
    replace_in(local_app_data, dir_name, FILE_NAME, TMP_FILE_NAME, |dir| {
        change(read(dir)).map(|words| words.to_bytes())
    })?;
    (|| {
        let _key = reg::create_or_open_path_nolink(reg_root, reg_subkey, KEY_READ | KEY_WRITE)?;
        let next = reg::read_settings_under(reg_root, reg_subkey)?.user_words_gen.wrapping_add(1).max(1);
        reg::write_dword_under(reg_root, reg_subkey, VAL_USER_WORDS_GEN, next)
    })()
    .map_err(|_: u32| EditError::Registry)
}

fn edit(change: impl FnOnce(Loaded) -> Result<UserWords, EditError>) -> Result<(), EditError> {
    let base = fs::local_app_data_dir().ok_or(EditError::Store)?;
    let hkcu = reg::open_hkcu(KEY_READ | KEY_WRITE).map_err(|_| EditError::Store)?;
    edit_in(&base, IDS.data_dir, hkcu.0, IDS.settings_key, change)
}

fn intact(loaded: Loaded) -> Result<UserWords, EditError> {
    loaded.problem.map_or(Ok(loaded.words), |p| Err(EditError::File(p)))
}

pub(crate) fn load() -> Loaded {
    match fs::local_app_data_dir() {
        Some(base) => load_in(&base, IDS.data_dir),
        None => Loaded { words: UserWords::default(), problem: Some(Problem::Unreadable) },
    }
}

fn with(loaded: Loaded, entry: Entry) -> Result<UserWords, EditError> {
    let mut words = intact(loaded)?;
    words.insert(entry).map_err(EditError::Insert)?;
    Ok(words)
}

fn cleared(loaded: Loaded) -> Result<UserWords, EditError> {
    match loaded.problem.filter(|p| !p.can_clear()) {
        Some(p) => Err(EditError::File(p)),
        None => Ok(UserWords::default()),
    }
}

/// Adds the word and returns it as stored.
pub(crate) fn add(word: &str, reading: &str) -> Result<String, String> {
    let entry = Entry::new(reading, word.trim()).map_err(|e| entry_message(e, reading))?;
    let word = entry.word.clone();
    edit(|loaded| with(loaded, entry)).map_err(EditError::message)?;
    Ok(word)
}

pub(crate) fn remove(word: &str, reading: &str) -> Result<(), String> {
    let reading: Vec<String> = reading.split(' ').map(String::from).collect();
    edit(|loaded| {
        let mut words = intact(loaded)?;
        words.remove(&reading, word);
        Ok(words)
    })
    .map_err(EditError::message)
}

pub(crate) fn clear() -> Result<(), String> {
    edit(cleared).map_err(EditError::message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shuangpin_store::tests::Fixture;
    use std::os::windows::fs::OpenOptionsExt;

    const DIR: &str = "ShanjieWords";

    #[test]
    fn edits_replace_the_file_and_never_a_broken_or_busy_one() {
        let f = Fixture::new("user-words");
        let edit = |change: &dyn Fn(Loaded) -> Result<UserWords, EditError>| {
            edit_in(&f.base, DIR, f.hkcu.0, &f.reg_rel, change)
        };
        let add = |reading: &str, word: &str| edit(&|l| with(l, Entry::new(reading, word).ok().unwrap()));
        let file = f.base.join(DIR).join(FILE_NAME);
        let text = || std::fs::read_to_string(&file).unwrap();
        let generation = || f.reg_settings().user_words_gen;

        assert!(load_in(&f.base, DIR).problem.is_none(), "no file yet is an empty list");
        assert_eq!(add("ㄌㄧㄣˊ ㄩˋ", "林郁"), Ok(()));
        assert_eq!(add("ㄊㄧㄢ ㄕㄤ˙", "天上"), Ok(()));
        let two = "#shanjie-userwords v1\nㄌㄧㄣˊ ㄩˋ\t林郁\nㄊㄧㄢ ㄕㄤ˙\t天上\n";
        assert_eq!((text().as_str(), generation()), (two, 2));

        assert_eq!(add("ㄌㄧㄣˊ ㄩˋ", "林郁"), Err(EditError::Insert(InsertError::Duplicate)));
        let busy = f.base.join(DIR).join(TMP_FILE_NAME);
        let held =
            std::fs::OpenOptions::new().write(true).create(true).truncate(true).share_mode(0).open(&busy).unwrap();
        assert_eq!(add("ㄨㄛˇ ㄉㄜ˙", "我的"), Err(EditError::Store));
        drop(held);
        assert_eq!((text().as_str(), generation()), (two, 2), "a refused edit changes nothing");

        for (content, problem, clear) in [
            (format!("{two}林郁\n"), Problem::Line(4), Ok(())),
            ("ㄌㄧㄣˊ ㄩˋ\t林郁\n".to_owned(), Problem::Header, Ok(())),
            ("#shanjie-userwords v2\n".to_owned(), Problem::Newer, Err(EditError::File(Problem::Newer))),
        ] {
            std::fs::write(&file, &content).unwrap();
            assert_eq!(load_in(&f.base, DIR).problem, Some(problem));
            assert_eq!(add("ㄨㄛˇ ㄉㄜ˙", "我的"), Err(EditError::File(problem)));
            assert_eq!(text(), content);
            assert_eq!(edit(&cleared), clear);
            assert_eq!(text() == "#shanjie-userwords v1\n", clear.is_ok());
        }
    }
}
