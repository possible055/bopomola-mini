use bopomola_engine::user_words::{FILE_NAME, FileError, MAX_BYTES, UserWords};
use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs::{self, CallerSids};
use std::io::ErrorKind;
use std::path::Path;

/// The custom words of the current user without the lines that are not valid. Without a file the list is empty.
pub fn read() -> Result<UserWords, &'static str> {
    read_in(&fs::local_app_data_dir().ok_or("NoDataDir")?, IDS.data_dir)
}

fn read_in(local_app_data: &Path, dir_name: &str) -> Result<UserWords, &'static str> {
    let sids = CallerSids::current().ok_or("NoCallerSid")?;
    let _base = fs::open_plain_base_dir(local_app_data).ok_or("DirRefused")?;
    let Some((dir, _pin)) =
        fs::open_or_create_pinned_subdir(local_app_data, dir_name, &sids, None).map_err(|_| "DirRefused")?
    else {
        return Ok(UserWords::default());
    };
    let path = dir.join(FILE_NAME);
    let bytes = match super::read_user_file(&path, &sids, MAX_BYTES) {
        Some(bytes) => bytes,
        None if path.symlink_metadata().is_err_and(|e| e.kind() == ErrorKind::NotFound) => {
            return Ok(UserWords::default());
        }
        None => return Err("FileRefused"),
    };
    UserWords::parse(&bytes).map(|parsed| parsed.words).map_err(|e| match e {
        FileError::Newer => "NewerFormat",
        FileError::Invalid => "InvalidFormat",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_file_is_an_error_and_a_missing_one_is_an_empty_list() {
        let base = std::env::temp_dir().join(format!("bopomola-host-user-words-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let read = || read_in(&base, "Words").map(|w| w.entries().iter().map(|e| e.word.clone()).collect::<Vec<_>>());
        assert_eq!(read(), Ok(vec![]), "no folder");
        let dir = base.join("Words");
        std::fs::create_dir(&dir).unwrap();
        assert_eq!(read(), Ok(vec![]), "no file");

        let file = dir.join(FILE_NAME);
        std::fs::write(&file, "#shanjie-userwords v1\nㄌㄧㄣˊ ㄩˋ\t林郁\nbad\n").unwrap();
        assert_eq!(read(), Ok(vec!["林郁".to_owned()]));
        std::fs::hard_link(&file, base.join("elsewhere.tsv")).unwrap();
        assert_eq!(read(), Err("FileRefused"));
        std::fs::remove_file(base.join("elsewhere.tsv")).unwrap();
        std::fs::write(&file, "#shanjie-userwords v2\n").unwrap();
        assert_eq!(read(), Err("NewerFormat"));
        std::fs::remove_dir_all(&base).unwrap();
    }
}
