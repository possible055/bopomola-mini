//! S4 learning file (docs/spec/learning.md §10): `learning.tsv` in the directory the shell
//! passes (`~/Library/Application Support/shanjie/` in the app; a temporary directory in tests).
//!
//! Format: the header `#shanjie-learning v1`, then one record per line, five tab-separated fields:
//! context key (≤ 2 Han characters, `^>` plus a reading, "" for global, or "#" for a new word of new-word B), reading
//! (syllables joined by `-`, as in the lexicon), word, weight, day. A record
//! that would not read back as itself (a tab, newline or control character in a field, a `-` or an
//! empty syllable in the reading, a bad context, weight or day) is never written and is skipped one
//! line at a time on load. A bad context includes the ones docs/spec/learning.md §5.3 retired: a single character
//! under a one-Han key or a synthetic key that is `^>$` or an English/digit class (rule 10 keeps `^>` plus a syllable reading), and every bare "^" (sentence-start records are `^>` plus
//! the next syllable's reading, `^>$` when none follows). When a (context, reading, word) appears on several lines, the last one
//! wins: `append` adds newer versions of records at the end.
//!
//! Directory 0700 with an owner check. Two write paths (the engine picks one, docs/spec/learning.md §10.3):
//! - `save`, the full rewrite: the fixed temporary name `learning.tsv.tmp` (unlink, create_new,
//!   O_NOFOLLOW, mode 0600), write, F_BARRIERFSYNC (F_FULLFSYNC if that fails), rename;
//! - `append`: an existing file only, O_WRONLY|O_APPEND|O_NOFOLLOW|O_NONBLOCK, refused unless fstat
//!   shows a regular file of ours, no group/other bits, one link, at least a header's length, and
//!   room under 16 MB; one write, no fsync; a short write is a failure.
//!
//! Loads open with O_NOFOLLOW|O_NONBLOCK, require a regular file by fstat and cap it at 16 MB. A
//! bad header or an oversized file is renamed to `learning.tsv.corrupt` (0600, one copy). A last line
//! without a newline was cut short: it never replaces a complete record. `keep_previous` copies the file
//! to `learning.tsv.prev` (one copy) before a rewrite that drops much of it. Nothing
//! here logs: no path and no record ever leaves this module except as data.
//!
//! Windows (docs/spec/windows-tip.md §2.5): protected DACL (`TokenUser` + `SYSTEM`), Mandatory
//! Integrity Label `S:(ML;;NRNW;;;ME)`, `FILE_ATTRIBUTE_NOT_CONTENT_INDEXED`, two-step zero-TOCTOU
//! directory pinning (`dir_handle` without `FILE_SHARE_DELETE`) and file load/quarantine via
//! NTFS File-ID-verified `CreateFileW` and `SetFileInformationByHandle` (`FileRenameInfoEx` / `FileDispositionInfoEx`).

mod format;
mod io;
mod security;

pub use format::{CORRUPT, FILE, HEADER, JOURNAL_MAX, MAX_BYTES, Opened, PREV, PREV_MIN, StoreError, TMP};

use security::OwnedHandle;
use std::path::{Path, PathBuf};

pub struct LearnStore {
    dir: PathBuf,
    abs_dir: PathBuf,
    _dir_handle: OwnedHandle,
}

impl LearnStore {
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}
