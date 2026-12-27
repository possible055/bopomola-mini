use super::{AutoTable, MAX_LEN, Rows, UNSEEN_MIN, valid, valid_trigram};
use crate::block_cache::{BLOCK_SIZE, IO_PANIC_MSG, StrFence};
use crate::mmap::open_regular_file;
use crate::storage::backing::{AssetMode, MappedBytes, StagedBytes};
use crate::storage::sha256::{Sha256, sha256, sha256_zeroed};
use crate::{le32, le64};
use std::cmp::Ordering;
use std::io::{ErrorKind, Read};
use std::ops::Range;
use std::path::Path;

const FILE: &str = "english-auto.sjea";
const MAGIC: &[u8; 8] = b"SJEA0001";
const MAX_FILE: usize = 64 * 1024 * 1024;
const HASH: Range<usize> = 56..88;
const DIRECTORY: usize = 384;
const HEADER: usize = 464;
const WIDTHS: [usize; 5] = [1, 24, 16, 16, 16];

type Result<T> = std::result::Result<T, &'static str>;

pub fn build_image(dir: &Path) -> Result<Vec<u8>> {
    let (mut file, len) =
        open_regular_file(&dir.join("english.tsv"), Some(MAX_FILE as u64)).map_err(|_| "cannot open english.tsv")?;
    let mut source = String::with_capacity(len);
    file.read_to_string(&mut source).map_err(|_| "cannot read english.tsv")?;
    let table = AutoTable::parse(&source).ok_or("cannot parse english.tsv")?;
    let rows = table.text_rows();
    let sizes = [rows.arena.len(), rows.d.len() * 24, rows.e.len() * 16, rows.g3.len() * 16, rows.g2.len() * 16];
    let total = HEADER + sizes[0].next_multiple_of(8) + sizes[1..].iter().sum::<usize>();
    if total > MAX_FILE {
        return Err("english-auto.sjea exceeds 64 MiB");
    }
    let mut image = Vec::with_capacity(total);
    image.extend_from_slice(MAGIC);
    image.extend_from_slice(&1u32.to_le_bytes());
    image.extend_from_slice(&[0; 4]);
    image.extend_from_slice(&(source.len() as u64).to_le_bytes());
    image.extend_from_slice(&sha256(source.as_bytes()));
    image.extend_from_slice(&[0; 32]);
    for value in [table.t, table.n, table.a, table.sum_l].into_iter().chain(table.l) {
        image.extend_from_slice(&value.to_le_bytes());
    }
    let mut offset = HEADER;
    for size in sizes {
        image.extend_from_slice(&(offset as u64).to_le_bytes());
        image.extend_from_slice(&(size as u64).to_le_bytes());
        offset += size.next_multiple_of(8);
    }
    for word in &rows.e {
        image.extend_from_slice(rows.s(word.span()).as_bytes());
    }
    let mut context_at = (image.len() - HEADER) as u32;
    for &(span, ..) in &rows.d {
        image.extend_from_slice(rows.s(span).as_bytes());
    }
    image.resize(image.len().next_multiple_of(8), 0);
    for &(span, a, b) in &rows.d {
        image.extend_from_slice(&context_at.to_le_bytes());
        image.extend_from_slice(&span.len.to_le_bytes());
        image.extend_from_slice(&[0; 2]);
        image.extend_from_slice(&a.to_le_bytes());
        image.extend_from_slice(&b.to_le_bytes());
        context_at += u32::from(span.len);
    }
    let mut word_at = 0u32;
    for word in &rows.e {
        image.extend_from_slice(&word.count.to_le_bytes());
        image.extend_from_slice(&word_at.to_le_bytes());
        image.extend_from_slice(&word.len.to_le_bytes());
        image.extend_from_slice(&[u8::from(word.nopredict), 0]);
        word_at += u32::from(word.len);
    }
    let mut gram = |key: &[u8], value: u64| {
        image.extend_from_slice(key);
        image.resize(image.len() + 8 - key.len(), 0);
        image.extend_from_slice(&value.to_le_bytes());
    };
    for (key, value) in &rows.g3 {
        gram(key, *value);
    }
    for (key, value) in &rows.g2 {
        gram(key, *value);
    }
    let digest = sha256(&image);
    image[HASH].copy_from_slice(&digest);
    validate(&image, false)?;
    Ok(image)
}

impl AutoTable {
    pub(crate) fn load_mode(dir: &Path, mode: AssetMode) -> Result<Option<Self>> {
        let path = dir.join(FILE);
        let source = dir.join("english.tsv");
        match path.symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::load(&source)),
            Err(_) => return Err("cannot inspect english-auto.sjea"),
            Ok(_) => {}
        }
        // SAFETY: bundled indexes are read-only for the engine's lifetime and replaced atomically.
        let staged = unsafe { StagedBytes::open_staged_mode(&path, Some(MAX_FILE as u64), mode) }
            .map_err(|_| "cannot open english-auto.sjea")?;
        let index = validate(&staged, mode == AssetMode::MemoryFirst)?;
        check_source(&source, &staged)?;
        Ok(Some(Self {
            t: le64(&staged, 88),
            n: le64(&staged, 96),
            a: le64(&staged, 104),
            sum_l: le64(&staged, 112),
            l: std::array::from_fn(|i| le64(&staged, 120 + 8 * i)),
            rows: Rows::Binary(Box::new(BinaryRows { data: staged.into_cached(), index })),
        }))
    }
}

fn check_source(path: &Path, image: &[u8]) -> Result<()> {
    let (mut file, mut left) = open_regular_file(path, Some(MAX_FILE as u64)).map_err(|_| "cannot open english.tsv")?;
    if left as u64 != le64(image, 16) {
        return Err("english.tsv size mismatch");
    }
    let mut sha = Sha256::new();
    let mut buf = [0; 32 * 1024];
    while left > 0 {
        let n = left.min(buf.len());
        file.read_exact(&mut buf[..n]).map_err(|_| "cannot read english.tsv")?;
        sha.update(&buf[..n]);
        left -= n;
    }
    if sha.finish() != image[24..56] {
        return Err("english.tsv digest mismatch");
    }
    Ok(())
}

struct Index {
    d: Section,
    e: Section,
    g3: Section,
    g2: Section,
    word_bytes: usize,
    arena_len: usize,
}

struct Section {
    offset: usize,
    count: usize,
    width: usize,
    fence: Option<StrFence>,
}

impl Section {
    fn new<'a>(range: Range<usize>, width: usize, paged: bool, key: impl Fn(usize) -> &'a [u8]) -> Self {
        let offset = range.start;
        let count = range.len() / width;
        let fence = paged.then(|| {
            let mut budget = 24 * 1024;
            let pages = offset / BLOCK_SIZE..range.end.div_ceil(BLOCK_SIZE);
            let heads = pages
                .take(1024)
                .map(|page| (page * BLOCK_SIZE).saturating_sub(offset).div_ceil(width))
                .take_while(|&row| row < count)
                .map(|row| {
                    let at = offset + row * width;
                    (row as u32, at, key(at))
                })
                .take_while(|(_, _, bytes)| {
                    if bytes.len() > budget {
                        return false;
                    }
                    budget -= bytes.len();
                    true
                });
            StrFence::new(heads)
        });
        Self { offset, count, width, fence }
    }

    fn find(&self, key: &[u8], compare: impl Fn(usize) -> Ordering) -> Option<usize> {
        let mut range = 0..self.count;
        if let Some(fence) = &self.fence {
            range = fence.narrow(range, key);
        }
        let (mut low, mut high) = (range.start, range.end);
        while low < high {
            let mid = low + (high - low) / 2;
            let at = self.offset + mid * self.width;
            match compare(at) {
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid,
                Ordering::Equal => return Some(at),
            }
        }
        None
    }
}

fn segments(image: &[u8]) -> Result<[Range<usize>; 5]> {
    let mut ranges = [const { 0..0 }; 5];
    let mut end = HEADER;
    for (i, width) in WIDTHS.into_iter().enumerate() {
        let entry = DIRECTORY + i * 16;
        let start = end.next_multiple_of(8);
        let len = le64(image, entry + 8);
        if le64(image, entry) != start as u64
            || len > MAX_FILE as u64
            || !(len as usize).is_multiple_of(width)
            || start + len as usize > image.len()
            || image[end..start].iter().any(|&b| b != 0)
        {
            return Err("invalid segment layout");
        }
        end = start + len as usize;
        ranges[i] = start..end;
    }
    if end != image.len() {
        return Err("trailing bytes");
    }
    Ok(ranges)
}

fn span(record: &[u8]) -> Result<Range<usize>> {
    let start = le32(record, 0) as usize;
    let len = u16::from_le_bytes([record[4], record[5]]) as usize;
    let end = start.checked_add(len).ok_or("span overflow")?;
    Ok(start..end)
}

fn validate(image: &[u8], paged: bool) -> Result<Index> {
    if !(HEADER..=MAX_FILE).contains(&image.len())
        || &image[..8] != MAGIC
        || le32(image, 8) != 1
        || le32(image, 12) != 0
    {
        return Err("invalid SJEA0001 header");
    }
    if sha256_zeroed(image, HASH) != image[HASH] {
        return Err("english-auto.sjea digest mismatch");
    }
    let sum = (UNSEEN_MIN..=MAX_LEN).try_fold(0u64, |s, i| s.checked_add(le64(image, 120 + i * 8)));
    if le64(image, 88) == 0
        || le64(image, 96) == 0
        || sum != Some(le64(image, 112))
        || image[120..120 + UNSEEN_MIN * 8].iter().any(|&b| b != 0)
    {
        return Err("invalid English counts");
    }
    let [arena, d, e, g3, g2] = segments(image)?;
    let arena = std::str::from_utf8(&image[arena]).map_err(|_| "invalid arena UTF-8")?;
    let mut word_bytes = 0;
    let mut remaining = arena.len();
    for (range, width, is_word) in [(e.clone(), 16, true), (d.clone(), 24, false)] {
        let mut prev = None;
        let mut last_offset = 0;
        for row in image[range].chunks_exact(width) {
            let rec = if is_word { &row[8..] } else { row };
            let key = span(rec)?;
            let text = arena.get(key.clone()).ok_or("invalid string span")?;
            remaining = remaining.checked_sub(text.len()).ok_or("span budget exceeded")?;
            if rec[7] != 0 || rec[6] > u8::from(is_word) || prev.is_some_and(|p| p >= text) {
                return Err("invalid or unsorted string record");
            }
            if is_word {
                if !valid(text) || key.start < last_offset {
                    return Err("invalid English word or offset");
                }
                word_bytes += text.len();
                last_offset = key.start;
            }
            prev = Some(text);
        }
    }

    let pairs = image[g2.clone()].chunks_exact(16);
    let mut triples = image[g3.clone()].chunks_exact(16).peekable();
    let mut previous = None;
    for pair in pairs {
        let prefix = &pair[..2];
        if pair[2..8] != [0; 6] || triples.peek().is_none_or(|row| &row[..2] != prefix) {
            return Err("invalid bigram record");
        }
        let mut sum = 0u64;
        while let Some(row) = triples.next_if(|row| &row[..2] == prefix) {
            let key = [row[0], row[1], row[2]];
            if row[3..8] != [0; 5] || !valid_trigram(key) || previous.is_some_and(|p| p >= key) {
                return Err("invalid or unsorted trigram record");
            }
            previous = Some(key);
            sum = sum.checked_add(le64(row, 8)).ok_or("bigram count overflow")?;
        }
        if sum != le64(pair, 8) {
            return Err("inconsistent bigram count");
        }
    }
    if triples.next().is_some() {
        return Err("missing bigram");
    }
    let string_at = |at: usize| &arena.as_bytes()[span(&image[at..]).expect("validated span")];
    Ok(Index {
        d: Section::new(d, 24, paged, string_at),
        e: Section::new(e, 16, paged, |at| string_at(at + 8)),
        g3: Section::new(g3, 16, paged, |at| &image[at..at + 3]),
        g2: Section::new(g2, 16, paged, |at| &image[at..at + 2]),
        word_bytes,
        arena_len: arena.len(),
    })
}

pub(super) struct BinaryRows {
    data: MappedBytes,
    index: Index,
}

impl BinaryRows {
    fn string_row(&self, section: &Section, field: usize, key: &str) -> Option<usize> {
        section.find(key.as_bytes(), |at| {
            let record = self.data.read_u64_le(at + field);
            let offset = record as u32 as usize;
            let len = (record >> 32) as u16 as usize;
            self.data.cmp_bytes_at(HEADER + offset, len, key.as_bytes())
        })
    }

    pub(super) fn word_count(&self, word: &str) -> Option<u64> {
        self.string_row(&self.index.e, 8, word).map(|at| self.data.read_u64_le(at))
    }

    pub(super) fn context(&self, ctx: &str) -> Option<(u64, u64)> {
        let at = self.string_row(&self.index.d, 0, ctx)?;
        Some((self.data.read_u64_le(at + 8), self.data.read_u64_le(at + 16)))
    }

    pub(super) fn grams(&self, key: [u8; 3]) -> (u64, u64) {
        let lookup = |section: &Section, bytes: &[u8]| {
            section
                .find(bytes, |at| self.data.cmp_bytes_at(at, bytes.len(), bytes))
                .map_or(0, |at| self.data.read_u64_le(at + 8))
        };
        (lookup(&self.index.g3, &key), lookup(&self.index.g2, &key[..2]))
    }

    pub(super) fn word_capacity(&self) -> (usize, usize) {
        (self.index.e.count, self.index.word_bytes)
    }

    pub(super) fn for_each_word(&self, mut visit: impl FnMut(&str, u64, bool)) {
        let section = &self.index.e;
        let mut at = section.offset;
        let end = at + section.count * section.width;
        if let Some(image) = self.data.bytes() {
            let arena = &image[HEADER..HEADER + self.index.arena_len];
            for row in image[at..end].chunks_exact(16) {
                let key = span(&row[8..]).expect(IO_PANIC_MSG);
                visit(std::str::from_utf8(&arena[key]).expect(IO_PANIC_MSG), le64(row, 0), row[14] != 0);
            }
            return;
        }

        let file = self.data.block_file().expect(IO_PANIC_MSG);
        let mut rows = [0; 32 * 1024];
        let mut words = [0; 32 * 1024];
        let mut window = 0..0;
        while at < end {
            let n = (end - at).min(rows.len());
            file.read_direct_exact_at(at, &mut rows[..n]);
            for row in rows[..n].chunks_exact(16) {
                let key = span(&row[8..]).expect(IO_PANIC_MSG);
                if key.end > window.end {
                    window = key.start..(key.start + words.len()).min(self.index.arena_len);
                    file.read_direct_exact_at(HEADER + key.start, &mut words[..window.len()]);
                }
                let bytes = &words[key.start - window.start..key.end - window.start];
                visit(std::str::from_utf8(bytes).expect(IO_PANIC_MSG), le64(row, 0), row[14] != 0);
            }
            at += n;
        }
    }
}
