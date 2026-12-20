use super::{load_file_name, read_file, LoadError, LoadSource, PACK_FILES, PACK_OOV};
use crate::{Lexicon, OverlayLayer};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The enabled packs' overlay rows in `dir`, concatenated; a pack whose file is missing contributes
/// nothing (the engine is then identical to one without packs). An unreadable file is a load failure.
pub fn read_packs_detailed(dir: &Path, mask: u32) -> Result<String, LoadError> {
    read_packs_split(dir, mask).map(|(text, _)| text)
}

/// `read_packs_detailed` and the length of its `PACK_OOV` prefix: the `PACK_OOV` packs are read first, so their rows are
/// `text[..len]`, exactly what `read_packs_detailed(dir, mask & PACK_OOV)` returns (the dedupe below never drops a row of the pack read first).
pub fn read_packs_split(dir: &Path, mask: u32) -> Result<(String, usize), LoadError> {
    read_packs_parts(dir, mask).map(|(text, oov_len, _)| (text, oov_len))
}

/// Shared `PACK-DUP` helpers (`read_packs_parts` and `stream_packs_into_layer`):
/// A row's `"{reading}\t{word}"` slice from its four tab-separated fields, without parsing the score;
/// `None` for a row dedupe leaves alone (not four fields, `colloq`, `manual`).
fn pack_row_key(line: &str) -> Option<&str> {
    let mut it = line.split('\t');
    let (Some(r), Some(w), Some(_), Some(tag), None) = (it.next(), it.next(), it.next(), it.next(), it.next()) else {
        return None;
    };
    (tag != crate::language::zhuyin::tone3::COLLOQ_TAG && tag != crate::MANUAL_TAG)
        .then_some(&line[..r.len() + 1 + w.len()])
}

#[derive(Default)]
struct PackFx(u64);
impl std::hash::Hasher for PackFx {
    fn write(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut a = [0u8; 8];
            a[..c.len()].copy_from_slice(c);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(a)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
type PackFxBuild = std::hash::BuildHasherDefault<PackFx>;

fn pack_word_bit(w: &str) -> usize {
    let x = w.bytes().take(8).fold(w.len() as u64, |x, c| x.wrapping_mul(31).wrapping_add(c as u64));
    ((x ^ (x >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize
}

fn pack_key_shard(k: &str) -> usize {
    use std::hash::Hasher;
    let mut h = PackFx::default();
    h.write(k.as_bytes());
    (h.finish() as usize) & 3
}

/// Stream a pack file line by line through a 64 KiB buffer, matching `str::lines()` on the
/// `read_packs_parts` partition (`strip_final_cr` = whether `joined_lf` inserts `\n` after this file).
fn stream_pack_lines<E>(
    path: &Path,
    strip_final_cr: bool,
    mut on_line: impl FnMut(&str) -> Result<(), E>,
) -> Result<Result<(), E>, LoadError> {
    use std::io::BufRead;
    let f = std::fs::File::open(path).map_err(|e| LoadError::Read {
        source: LoadSource::PackDir,
        kind: e.kind(),
        file: load_file_name(path),
    })?;
    let mut r = std::io::BufReader::with_capacity(64 * 1024, f);
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.read_line(&mut line).map_err(|e| LoadError::Read {
            source: LoadSource::PackDir,
            kind: e.kind(),
            file: load_file_name(path),
        })?;
        if n == 0 {
            return Ok(Ok(()));
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        } else if strip_final_cr && line.ends_with('\r') {
            line.pop();
        }
        if let Err(e) = on_line(&line) {
            return Ok(Err(e));
        }
    }
}

/// Stream enabled pack files in `dir` directly into `core.layer_builder()` with 64 KiB buffered reads
/// and 4-shard `PACK-DUP` dedupe, avoiding >2 MiB whole-file / concatenated pack text allocations.
pub(crate) fn stream_packs_into_layer(
    core: &Lexicon,
    dir: &Path,
    mask: u32,
) -> Result<Result<Lexicon, crate::Error>, LoadError> {
    let mut files: Vec<(bool, PathBuf)> = Vec::new();
    for oov in [true, false] {
        for (bit, name) in PACK_FILES {
            if mask & bit == 0 || (bit & PACK_OOV != 0) != oov {
                continue;
            }
            let p = dir.join(name);
            match std::fs::File::open(&p) {
                Ok(_) => files.push((oov, p)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(LoadError::Read {
                        source: LoadSource::PackDir,
                        kind: e.kind(),
                        file: load_file_name(&p),
                    })
                }
            }
        }
    }
    if files.is_empty() {
        return Ok(Ok(core.core_view()));
    }
    let same_next_oov = |i: usize| files.get(i + 1).is_some_and(|f| f.0 == files[i].0);
    let mut first: [HashMap<Box<str>, usize, PackFxBuild>; 4] = std::array::from_fn(|_| HashMap::default());
    if files.len() > 1 {
        for (i, (_, path)) in files.iter().enumerate().skip(1) {
            let _ = stream_pack_lines::<std::convert::Infallible>(path, same_next_oov(i), |l| {
                if let Some(k) = pack_row_key(l) {
                    let s = &mut first[pack_key_shard(k)];
                    if !s.contains_key(k) {
                        s.insert(Box::from(k), i);
                    }
                }
                Ok(())
            })?;
        }
        if first.iter().any(|s| !s.is_empty()) {
            let mut filter = vec![0u64; 1 << 10];
            for shard in &first {
                for k in shard.keys() {
                    if let Some((_, w)) = k.split_once('\t') {
                        let b = pack_word_bit(w);
                        filter[b >> 6] |= 1 << (b & 63);
                    }
                }
            }
            let _ = stream_pack_lines::<std::convert::Infallible>(&files[0].1, same_next_oov(0), |l| {
                let Some(w) = l.split_once('\t').and_then(|(_, rest)| rest.split_once('\t')).map(|(w, _)| w) else {
                    return Ok(());
                };
                let b = pack_word_bit(w);
                if filter[b >> 6] & (1 << (b & 63)) == 0 {
                    return Ok(());
                }
                if let Some(k) = pack_row_key(l) {
                    if let Some(v) = first[pack_key_shard(k)].get_mut(k) {
                        *v = 0;
                    }
                }
                Ok(())
            })?;
        }
    }
    let first_empty = first.iter().all(HashMap::is_empty);
    let mut builder = core.layer_builder();
    for (i, (oov, path)) in files.iter().enumerate() {
        let layer = if *oov { OverlayLayer::PackOov } else { OverlayLayer::PackOther };
        let strip_cr = same_next_oov(i);
        if i == 0 || first_empty {
            if let Err(e) = stream_pack_lines(path, strip_cr, |line| builder.feed(line, layer))? {
                return Ok(Err(e));
            }
        } else {
            let mut dropped_here: HashSet<Box<str>, PackFxBuild> = HashSet::default();
            if let Err(e) = stream_pack_lines(path, strip_cr, |line| {
                if let Some(k) = pack_row_key(line) {
                    if first[pack_key_shard(k)].get(k).is_some_and(|&f| f < i)
                        && crate::overlay_row(line).is_some()
                        && !dropped_here.contains(k)
                    {
                        dropped_here.insert(Box::from(k));
                        return Ok(());
                    }
                }
                builder.feed(line, layer)
            })? {
                return Ok(Err(e));
            }
        }
    }
    Ok(builder.finish())
}

/// The enabled packs' files in reading order (`PACK_OOV` first, then `PACK_FILES` order), joined, with a row dropped when its (reading, word)
/// is a row of a pack file read earlier (PACK-DUP, docs/spec/lexicon-and-packs.md §1.1): the pack read first keeps its row, so turning on a later
/// pack never changes an earlier pack's rows. Kept as they are, for the layer to refuse as before: a repeat inside one file (`OverlayDuplicate`),
/// a `colloq` row (`LayerColloqRow`), a `manual` row, and a row that does not parse (`BadOverlayRow`); a row is dropped only when the layer's own
/// `overlay_row` parses it. Also returns the dropped rows' numbers (from 1) over the plain join, ascending, for `pack_row_site`. With no row
/// dropped the text is byte for byte the plain join; with one pack file or none no key table is built.
fn read_packs_parts(dir: &Path, mask: u32) -> Result<(String, usize, Vec<usize>), LoadError> {
    let mut files: Vec<(bool, String)> = Vec::new();
    for oov in [true, false] {
        for (bit, name) in PACK_FILES {
            if mask & bit == 0 || (bit & PACK_OOV != 0) != oov {
                continue;
            }
            match read_file(dir.join(name), LoadSource::PackDir) {
                Ok(t) => files.push((oov, t)),
                Err(LoadError::Read { kind: std::io::ErrorKind::NotFound, .. }) => {}
                Err(e) => return Err(e),
            }
        }
    }
    // A row's (reading, word) from its four fields, without parsing the score; None for a row the dedupe leaves alone (not four fields,
    // `colloq`, `manual`). A row whose score does not parse can still give a key here, but such a row fails the whole load in the layer.
    fn key(line: &str) -> Option<(&str, &str)> {
        let mut it = line.split('\t');
        let (Some(r), Some(w), Some(_), Some(tag), None) = (it.next(), it.next(), it.next(), it.next(), it.next())
        else {
            return None;
        };
        (tag != crate::language::zhuyin::tone3::COLLOQ_TAG && tag != crate::MANUAL_TAG).then_some((r, w))
    }
    // Whether the join inserts a `\n` right after `files[i]` inside the same `with_layer_parts` partition (`PackOov` or `PackOther`):
    // only then does a trailing bare `\r` on the file's last line become `\r\n` and get stripped by `str::lines()` in the layer builder.
    let joined_lf = |i: usize| {
        !files[i].1.is_empty() && !files[i].1.ends_with('\n') && files.get(i + 1).is_some_and(|f| f.0 == files[i].0)
    };
    let file_text = |i: usize| {
        if joined_lf(i) {
            files[i].1.strip_suffix('\r').unwrap_or(&files[i].1)
        } else {
            files[i].1.as_str()
        }
    };
    // (reading, word) -> the index of the first file it is a row of, built from the files after the first only. The first file (the largest
    // when the animation pack is on: 45,016 rows against about 3,000 in the rest on 2026-12-10) is looked up against this small table and copied
    // whole, never inserted row by row: inserting every one of its rows into a table that size was most of the dedupe's time.
    // A multiply-rotate hasher for `first` (built and probed per row of every file after the first, plus filter hits of file 0) and `dropped_here`:
    // std's default SipHash was a visible part of the lookup cost.
    #[derive(Default)]
    struct Fx(u64);
    impl std::hash::Hasher for Fx {
        fn write(&mut self, b: &[u8]) {
            for c in b.chunks(8) {
                let mut a = [0u8; 8];
                a[..c.len()].copy_from_slice(c);
                self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(a)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
            }
        }
        fn finish(&self) -> u64 {
            self.0
        }
    }
    type FxBuild = std::hash::BuildHasherDefault<Fx>;
    let mut first: HashMap<(&str, &str), usize, FxBuild> = HashMap::default();
    if files.len() > 1 {
        for i in 1..files.len() {
            for l in file_text(i).lines() {
                if let Some(k) = key(l) {
                    first.entry(k).or_insert(i);
                }
            }
        }
        if !first.is_empty() {
            // A 2^16-bit filter over a cheap hash of the word, from the later files' keys: a first-file row whose word misses it (about 95% of
            // them with 3,000 later keys) is passed over after two tab searches, without splitting the row or hashing the key in full.
            fn word_bit(w: &str) -> usize {
                let x = w.bytes().take(8).fold(w.len() as u64, |x, c| x.wrapping_mul(31).wrapping_add(c as u64));
                ((x ^ (x >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize
            }
            let mut filter = vec![0u64; 1 << 10];
            for &(_, w) in first.keys() {
                let b = word_bit(w);
                filter[b >> 6] |= 1 << (b & 63);
            }
            for l in file_text(0).lines() {
                let Some(w) = l.split_once('\t').and_then(|(_, rest)| rest.split_once('\t')).map(|(w, _)| w) else {
                    continue;
                };
                let b = word_bit(w);
                if filter[b >> 6] & (1 << (b & 63)) == 0 {
                    continue;
                }
                if let Some(v) = key(l).and_then(|k| first.get_mut(&k)) {
                    *v = 0;
                }
            }
        }
    }
    let (mut text, mut oov_len, mut dropped) = (String::new(), 0, Vec::new());
    // Rows counted so far, and the files copied whole whose rows are not counted yet: a row number is needed only when a row is dropped,
    // so the large first file is not scanned for line breaks on every build.
    let (mut row, mut uncounted) = (0, Vec::new());
    for (i, (oov, t)) in files.iter().enumerate() {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        if i == 0 || first.is_empty() {
            text.push_str(t);
            uncounted.push(t.as_str());
        } else {
            // The keys of this file already dropped once: a second row of this file stays for the layer to refuse.
            let mut dropped_here: HashSet<(&str, &str), FxBuild> = HashSet::default();
            let add_lf = joined_lf(i);
            for piece in t.split_inclusive('\n') {
                row += 1;
                // The line as `str::lines` gives it in the layer's partition.
                let line = match piece.strip_suffix('\n') {
                    Some(l) => l.strip_suffix('\r').unwrap_or(l),
                    None if add_lf => piece.strip_suffix('\r').unwrap_or(piece),
                    None => piece,
                };
                if let Some(k) = key(line) {
                    if first.get(&k).is_some_and(|&f| f < i)
                        && crate::overlay_row(line).is_some()
                        && dropped_here.insert(k)
                    {
                        row += uncounted.drain(..).map(|t: &str| t.lines().count()).sum::<usize>();
                        dropped.push(row);
                        continue;
                    }
                }
                text.push_str(piece);
            }
        }
        if *oov && files.get(i + 1).is_none_or(|f| !f.0) {
            oov_len = text.len();
        }
    }
    Ok((text, oov_len, dropped))
}

/// The pack file and the row in it that row `row` (from 1) of the text `read_packs_split` returns is: the files are read in that function's order,
/// so a row's number over the whole text, counted back over the rows the dedupe dropped, counts the lines of the files before it.
pub(super) fn pack_row_site(dir: &Path, mask: u32, row: usize) -> Option<(&'static str, usize)> {
    let (_, _, dropped) = read_packs_parts(dir, mask).ok()?;
    let mut row = row;
    for d in dropped {
        if d <= row {
            row += 1;
        } else {
            break;
        }
    }
    let mut seen = 0;
    for oov in [true, false] {
        for (bit, name) in PACK_FILES {
            if mask & bit == 0 || (bit & PACK_OOV != 0) != oov {
                continue;
            }
            let n = read_file(dir.join(name), LoadSource::PackDir).map_or(0, |t| t.lines().count());
            if row <= seen + n {
                return Some((name, row - seen));
            }
            seen += n;
        }
    }
    None
}
