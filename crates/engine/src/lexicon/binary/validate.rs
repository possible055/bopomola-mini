use super::{
    BASE_POOL_AT, DELTA_AT, ELEM, HASH_AT, HEADER_LEN, LexbinError, MAGIC, MAX_FILE, MAX_KEY_LEN, MAX_MANUAL,
    MAX_OVERLAY_EXTRA, MAX_SYL_BYTES, MAX_VARIANTS, NAMES_AT, NSEG, R, REQUIRED_SOURCES, SEG_MAIN_ENTS, SEGS_AT,
    SOURCES, SOURCES_AT, SRC_DIGITS, SRC_PRESENT_AT, SRC_PRESENT_MASK, TOOL_AT, TOOL_MAX, VERSION, derived, digits,
};
use crate::lexicon::layer::bit;
use crate::lexicon::{Core, Ent, KeyIds, Reading, key_at, le32, le64, reading_at, search};
use crate::storage::sha256::sha256_zeroed;

fn align8(x: u64) -> Option<u64> {
    x.checked_add(7).map(|v| v & !7)
}

/// The content hash: SHA-256 of the whole image with its hash field read as zeros.
pub(crate) fn content_hash(b: &[u8]) -> [u8; 32] {
    sha256_zeroed(b, HASH_AT..HASH_AT + 32)
}

/// Invariants 1-3 on an image: the length, the magic and version, the header fields, and the fixed layout. The sections as (offset, length).
pub(crate) fn container(b: &[u8]) -> R<[(usize, usize); NSEG]> {
    // The magic and the version are read before the header's length is asked for: a file of version 1, whose header is shorter, is
    // `Version` however small it is.
    if b.len() < 12 || b.len() as u64 > MAX_FILE {
        return Err(LexbinError::Size);
    }
    if &b[..8] != MAGIC {
        return Err(LexbinError::Magic);
    }
    if le32(b, 8) != VERSION {
        return Err(LexbinError::Version);
    }
    if b.len() < HEADER_LEN {
        return Err(LexbinError::Size);
    }
    let tool_len = le32(b, 12) as usize;
    let delta = f64::from_bits(le64(b, DELTA_AT));
    let header_ok = tool_len <= TOOL_MAX
        && b[TOOL_AT..TOOL_AT + tool_len].iter().all(|c| c.is_ascii_graphic() || *c == b' ')
        && b[TOOL_AT + tool_len..TOOL_AT + TOOL_MAX].iter().all(|&c| c == 0)
        && le32(b, NAMES_AT) <= 1
        && le32(b, NAMES_AT + 4) == 0
        && delta.is_finite()
        && delta >= 0.0
        && le32(b, BASE_POOL_AT + 4) == 0;
    if !header_ok {
        return Err(LexbinError::Header);
    }
    // The optional sources: only the bits this version knows, and a source marked absent has neither a size nor a hash.
    let present = le64(b, SRC_PRESENT_AT);
    let absent_clean = (REQUIRED_SOURCES..SOURCES.len()).all(|i| {
        present >> (i - REQUIRED_SOURCES) & 1 == 1
            || b[SOURCES_AT + i * 40..SOURCES_AT + (i + 1) * 40].iter().all(|&c| c == 0)
    });
    if present & !SRC_PRESENT_MASK != 0 || !absent_clean {
        return Err(LexbinError::SrcPresent);
    }
    let bad = LexbinError::Layout;
    let mut segs = [(0usize, 0usize); NSEG];
    let mut expect = align8(HEADER_LEN as u64).ok_or(bad)?;
    for (i, seg) in segs.iter_mut().enumerate() {
        let (off, len) = (le64(b, SEGS_AT + i * 16), le64(b, SEGS_AT + i * 16 + 8));
        if off != expect || len % ELEM[i] as u64 != 0 {
            return Err(bad);
        }
        let end = off.checked_add(len).ok_or(bad)?;
        let next = if i + 1 == NSEG { end } else { align8(end).ok_or(bad)? };
        if next > b.len() as u64 {
            return Err(bad);
        }
        let (off, len, end, next) = (
            usize::try_from(off).map_err(|_| bad)?,
            usize::try_from(len).map_err(|_| bad)?,
            usize::try_from(end).map_err(|_| bad)?,
            usize::try_from(next).map_err(|_| bad)?,
        );
        if b[end..next].iter().any(|&c| c != 0) {
            return Err(bad);
        }
        *seg = (off, len);
        expect = next as u64;
    }
    if expect != b.len() as u64 || segs[SEG_MAIN_ENTS].1 != 8 {
        return Err(bad);
    }
    Ok(segs)
}

/// One length-prefixed string at `*at` of `b`, at most `max_len` bytes; `*at` moves past it. Anything else (past the end, longer, not UTF-8)
/// is `err`, and nothing is allocated for a string that is refused.
pub(crate) fn one_str(b: &[u8], at: &mut usize, err: LexbinError, max_len: usize) -> R<String> {
    let len = b.get(*at..*at + 4).map(|_| le32(b, *at) as usize).ok_or(err)?;
    let s = b.get(*at + 4..).and_then(|r| r.get(..len)).filter(|_| len <= max_len).ok_or(err)?;
    *at += 4 + len;
    Ok(std::str::from_utf8(s).map_err(|_| err)?.to_string())
}

/// The length-prefixed strings of a section; anything that is not a whole number of them, not UTF-8, more than `max` of them or one longer than
/// `max_len` bytes is `err` (the caps hold before anything is allocated for the strings past them).
pub(crate) fn strings(b: &[u8], err: LexbinError, max: usize, max_len: usize) -> R<Vec<String>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        if out.len() >= max {
            return Err(err);
        }
        out.push(one_str(b, &mut at, err, max_len)?);
    }
    Ok(out)
}

/// A reading string of a manual or variant row split into its syllables: at most `MAX_KEY_LEN` of them (counted before splitting).
pub(crate) fn syls_of(r: &str, err: LexbinError) -> R<Vec<String>> {
    if r.bytes().filter(|&c| c == b'-').count() >= MAX_KEY_LEN {
        return Err(err);
    }
    Ok(r.split('-').map(String::from).collect())
}

/// Whether `n` has the form of a syllable name (invariant 5): nonempty, at most `MAX_SYL_BYTES`, no `-`, no control character.
pub(super) fn name_ok(n: &str) -> bool {
    !n.is_empty() && n.len() <= MAX_SYL_BYTES && !n.contains('-') && !n.chars().any(char::is_control)
}

/// Borrowed view over a `Core` and its image bytes, sharing one validation implementation between `Core::validate` (which reads
/// `self.b()`) and `lexbin::open` (which validates against `&StagedMapped` before calling `staged.seal()`).
pub(crate) struct CoreView<'a> {
    pub(crate) core: &'a Core,
    pub(crate) b: &'a [u8],
}

impl<'a> CoreView<'a> {
    #[inline]
    fn reading(&self, i: usize) -> Reading {
        reading_at(self.b, self.core.readings, i)
    }
    #[inline]
    fn colloq_reading(&self, i: usize) -> Reading {
        reading_at(self.b, self.core.colloq, i)
    }
    #[inline]
    fn ent(&self, p: usize) -> Ent {
        let at = self.core.ents.off + p * 16;
        Ent { off: le32(self.b, at), len: le32(self.b, at + 4), score: f64::from_bits(le64(self.b, at + 8)) }
    }
    #[inline]
    fn by_word_at(&self, i: usize) -> u32 {
        le32(self.b, self.core.by_word.off + i * 4)
    }
    #[inline]
    fn pool_bytes(&self, off: u32, len: u32) -> &'a [u8] {
        let (off, len) = (off as usize, len as usize);
        if off + len > self.core.words.n {
            return &[];
        }
        self.b.get(self.core.words.off + off..self.core.words.off + off + len).unwrap_or(&[])
    }
    #[inline]
    fn pool_str(&self, off: u32, len: u32) -> &'a str {
        std::str::from_utf8(self.pool_bytes(off, len)).unwrap_or("")
    }
    #[inline]
    fn word_bytes(&self, p: usize) -> &'a [u8] {
        let e = self.ent(p);
        self.pool_bytes(e.off, e.len)
    }
    #[inline]
    fn word(&self, p: usize) -> &'a str {
        let e = self.ent(p);
        self.pool_str(e.off, e.len)
    }
    #[inline]
    fn key_of(&self, r: &Reading) -> KeyIds<'a> {
        key_at(self.b, self.core.key_pool, r)
    }
    fn find(&self, ids: &[u32]) -> Option<usize> {
        search(self.core.readings.n, |i| self.key_of(&self.reading(i)).cmp_ids(ids)).ok()
    }
    fn range(&self, r: usize) -> std::ops::Range<usize> {
        let end = if r + 1 < self.core.readings.n { self.reading(r + 1).start as usize } else { self.core.main_ents };
        self.reading(r).start as usize..end
    }
    fn colloq_range_of(&self, i: usize) -> std::ops::Range<usize> {
        let end = if i + 1 < self.core.colloq.n { self.colloq_reading(i + 1).start as usize } else { self.core.ents.n };
        self.colloq_reading(i).start as usize..end
    }
    fn word_index(&self, w: &str) -> Result<usize, usize> {
        search(self.core.by_word.n, |i| self.word_bytes(self.by_word_at(i) as usize).cmp(w.as_bytes()))
    }

    fn all_entries(&self, mut wanted: Vec<(usize, String)>) -> bool {
        wanted.sort_unstable();
        wanted.chunk_by(|a, b| a.0 == b.0).all(|run| {
            let words: std::collections::HashSet<&str> = self.range(run[0].0).map(|p| self.word(p)).collect();
            run.iter().all(|(_, w)| words.contains(w.as_str()))
        })
    }

    fn validate_variants(&self) -> R<()> {
        let bad = Err(LexbinError::Variants);
        let v = &self.core.variants;
        if v.len() > MAX_VARIANTS {
            return bad;
        }
        for (ri, row) in v {
            if *ri >= self.core.readings.n
                || row.less == row.more
                || self.key_of(&self.reading(*ri)).cmp_ids(&self.core.ids(&row.reading)).is_ne()
            {
                return bad;
            }
        }
        if !self.all_entries(v.iter().flat_map(|(ri, r)| [(*ri, r.less.clone()), (*ri, r.more.clone())]).collect()) {
            return bad;
        }
        let mut keys: Vec<(usize, &str)> = v.iter().map(|(ri, r)| (*ri, r.less.as_str())).collect();
        keys.sort_unstable();
        if keys.windows(2).any(|p| p[0] == p[1]) {
            return bad;
        }
        let mut less: Vec<&str> = v.iter().map(|(_, r)| r.less.as_str()).collect();
        less.sort_unstable();
        if v.iter().any(|(_, r)| less.binary_search(&r.more.as_str()).is_ok()) {
            return bad;
        }
        Ok(())
    }

    pub(crate) fn validate(&self, require_derived: bool) -> R<Option<digits::Head>> {
        use LexbinError as E;
        let b = self.b;
        let core = self.core;
        container(b)?;
        // B: syllables.
        let s = core.syl_names.len();
        if s == 0 || !core.syl_names.iter().all(|n| name_ok(n)) || core.syl_ids.len() != s {
            return Err(E::SylNames);
        }
        // A repeated colloquial name makes the map shorter than the section, and the last name's number (S + its index) is then S + c or
        // more: the range check below refuses it.
        let c = core.colloq_syls.len();
        if !core.colloq_syls.keys().all(|n| name_ok(n) && !core.syl_ids.contains_key(n))
            || !core.colloq_syls.values().all(|&i| (i as usize) >= s && (i as usize) < s + c)
        {
            return Err(E::ColloqSyls);
        }
        if (s as u64) + (c as u64) >= u32::MAX as u64 {
            return Err(E::SylCount);
        }
        // C: keys and readings (main readings, then colloquial ones: they tile the key pool in that order).
        let mut key_at_pos: u64 = 0;
        let mut walk = |n: usize, at: &dyn Fn(usize) -> Reading, max_id: usize| -> R<()> {
            let mut prev: Option<Reading> = None;
            for i in 0..n {
                let r = at(i);
                if r.key_len == 0 || r.key_len as usize > MAX_KEY_LEN {
                    return Err(E::KeyLen);
                }
                if r.key_off as u64 != key_at_pos || key_at_pos + r.key_len as u64 > core.key_pool.n as u64 {
                    return Err(E::KeyPool);
                }
                key_at_pos += r.key_len as u64;
                let key = self.key_of(&r);
                if key.iter().any(|k| k as usize >= max_id) {
                    return Err(E::KeyIds);
                }
                if prev.is_some_and(|p| self.key_of(&p) >= key) {
                    return Err(E::KeyOrder);
                }
                prev = Some(r);
            }
            Ok(())
        };
        walk(core.readings.n, &|i| self.reading(i), s)?;
        walk(core.colloq.n, &|i| self.colloq_reading(i), s + c)?;
        if key_at_pos != core.key_pool.n as u64 {
            return Err(E::KeyPool);
        }
        let n = core.ents.n;
        let starts_ok = |cnt: usize, at: &dyn Fn(usize) -> Reading, first: usize, end: usize| {
            cnt > 0
                && at(0).start as usize == first
                && (1..cnt).all(|i| at(i).start > at(i - 1).start)
                && (at(cnt - 1).start as usize) < end
        };
        if core.main_ents > n || !starts_ok(core.readings.n, &|i| self.reading(i), 0, core.main_ents) {
            return Err(E::Readings);
        }
        if if core.colloq.n == 0 {
            core.main_ents != n
        } else {
            !starts_ok(core.colloq.n, &|i| self.colloq_reading(i), core.main_ents, n)
        } {
            return Err(E::Colloq);
        }
        // D: entries and strings.
        let pool = b.get(core.words.off..core.words.off + core.words.n).unwrap_or(&[]);
        let Ok(pool) = std::str::from_utf8(pool) else { return Err(E::PoolUtf8) };
        for p in 0..n {
            let e = self.ent(p);
            let end = e.off as u64 + e.len as u64;
            if e.len == 0
                || end > pool.len() as u64
                || !pool.is_char_boundary(e.off as usize)
                || !pool.is_char_boundary(end as usize)
                || !e.score.is_finite()
            {
                return Err(E::Entry);
            }
        }
        // Invariant 18: one character per syllable, the colloquial rows and (the shipped data's self-check holds for them too) the main entries.
        let ranges = (0..core.readings.n)
            .map(|r| (self.range(r), self.reading(r).key_len))
            .chain((0..core.colloq.n).map(|i| (self.colloq_range_of(i), self.colloq_reading(i).key_len)));
        for (range, klen) in ranges {
            if range.clone().skip(1).any(|p| self.ent(p).score > self.ent(p - 1).score) {
                return Err(E::ScoreOrder);
            }
            if range.into_iter().any(|p| self.word(p).chars().count() != klen as usize) {
                return Err(E::WordLen);
            }
        }
        if core.base_pool as usize > pool.len() {
            return Err(E::BasePool);
        }
        // E: by_word.
        let w = core.by_word.n;
        if (0..w).any(|i| self.by_word_at(i) as usize >= core.main_ents) {
            return Err(E::ByWordRange);
        }
        if (1..w)
            .any(|i| self.word_bytes(self.by_word_at(i - 1) as usize) >= self.word_bytes(self.by_word_at(i) as usize))
        {
            return Err(E::ByWordOrder);
        }
        // The words are strictly ascending, so an entry by_word lists is its own word's winner; only the others are searched for.
        let mut listed = vec![0u64; core.main_ents.div_ceil(64)];
        for p in (0..w).map(|i| self.by_word_at(i) as usize) {
            listed[p / 64] |= 1 << (p % 64);
        }
        for p in (0..core.main_ents).filter(|&p| !bit(&listed, p)) {
            let Ok(i) = self.word_index(self.word(p)) else { return Err(E::ByWordMissing) };
            // The winner: the highest score of the word, a tie going to the row first in the file (the smallest pool offset).
            let (e, x) = (self.ent(p), self.ent(self.by_word_at(i) as usize));
            if e.score > x.score || (e.score == x.score && e.off < x.off) {
                return Err(E::ByWordWinner);
            }
        }
        // F: bits, extra words, variant rows, manual rows.
        if core.overlay_bits.n != w / 64 + 1 || le64(b, core.overlay_bits.off + w / 64 * 8) >> (w % 64) != 0 {
            return Err(E::OverlayBits);
        }
        let x = &core.overlay_extra;
        if x.len() > MAX_OVERLAY_EXTRA
            || x.iter().any(|s| s.is_empty() || self.word_index(s).is_ok())
            || x.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(E::OverlayExtra);
        }
        self.validate_variants()?;
        let m = &core.manual.words;
        if m.len() > MAX_MANUAL {
            return Err(E::Manual);
        }
        let mut wanted = Vec::with_capacity(m.len());
        for (wd, r) in m {
            let ri = self
                .find(&core.ids(r))
                .filter(|_| wd.len() == r.len() && r.iter().all(|s| core.syl_ids.contains_key(s)))
                .ok_or(E::Manual)?;
            wanted.push((ri, wd.iter().collect::<String>()));
        }
        if !self.all_entries(wanted) {
            return Err(E::Manual);
        }
        // G: the digit table (invariants 29-38, `digits::check`), and no table in a file whose `digits.tsv` is marked absent.
        let head = digits::check(b, &core.digits)?;
        if head.is_some() && core.meta.src_present >> (SRC_DIGITS - REQUIRED_SOURCES) & 1 == 0 {
            return Err(E::DigitPresence);
        }
        derived::validate(b, core, require_derived)?;
        Ok(head)
    }
}
