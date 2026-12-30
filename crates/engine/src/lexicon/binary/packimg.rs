use super::decode::{OpenSource, open_source};
use super::{MAX_KEY_LEN, MAX_SYLS, MAX_WORD_BYTES, SOURCES, validate::name_ok};
use crate::assets::{LEXICON_BIN_FILE, LoadError, LoadSource, PACK_DEFAULT, PACK_FILES, stream_packs_into_layer};
use crate::lexicon::layer::{FILTER_BITS, LayerKeys, LayerReading, ROW_EXEMPT, ROW_FORCED, ROW_PACK};
use crate::lexicon::{CoreStartupView, Ent, KeyIds, Layer, Lexicon, WordBuf, bit, gallop, key_hash, le32, le64};
use crate::storage::backing::AssetMode;
use crate::storage::sha256::{Sha256, sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

pub const FILE: &str = "packs-default.sjpk";
// Mini stores just the lexicon layer, not upstream's model-dependent sections.
const MAGIC: &[u8; 8] = b"BMPK0001";
const MAX_FILE: u64 = 32 << 20;

fn default_files() -> impl Iterator<Item = &'static str> {
    PACK_FILES.into_iter().filter(|(bit, _)| bit & PACK_DEFAULT != 0).map(|(_, name)| name)
}

fn sources(dir: &Path) -> Result<[u8; 32], &'static str> {
    let mut sha = Sha256::new();
    let mut buf = vec![0; 64 * 1024];
    for name in default_files() {
        let OpenSource::File(mut file, meta) = open_source(&dir.join(name)) else {
            return Err(name);
        };
        let mut left = meta.len();
        if left > MAX_FILE {
            return Err(name);
        }
        sha.update(&left.to_le_bytes());
        while left != 0 {
            let take = buf.len().min(left as usize);
            file.read_exact(&mut buf[..take]).map_err(|_| name)?;
            sha.update(&buf[..take]);
            left -= take as u64;
        }
        if file.read(&mut buf[..1]).map_err(|_| name)? != 0 {
            return Err(name);
        }
    }
    Ok(sha.finish())
}

pub fn build_image(dir: &Path, packs: &Path, out: &Path) -> Result<Vec<u8>, String> {
    if let Ok(dest) = out.canonicalize() {
        let inputs = SOURCES
            .into_iter()
            .chain([LEXICON_BIN_FILE])
            .map(|f| dir.join(f))
            .chain(default_files().map(|f| packs.join(f)));
        for input in inputs {
            if input.canonicalize().is_ok_and(|p| p == dest) {
                return Err("--out must not overwrite an input".into());
            }
        }
    }
    let core =
        super::open(&dir.join(LEXICON_BIN_FILE), dir, true, crate::tone3::neutral_delta(), true, AssetMode::SpeedFirst)
            .map_err(|e| format!("{LEXICON_BIN_FILE}: {e}"))?;
    let core = Lexicon::over(Arc::new(core));
    let pack_hash = sources(packs).map_err(|name| format!("cannot read {name}"))?;
    let built =
        stream_packs_into_layer(&core, packs, PACK_DEFAULT).map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
    if built.manual() != core.manual() {
        return Err("default packs must not add manual words".into());
    }
    let image = encode(&built, pack_hash)?;
    let loaded = decode(&image, &core, packs)?;
    if built.layer != loaded.layer
        || built.max_len != loaded.max_len
        || built.layer_ents().iter().zip(loaded.layer_ents()).any(|(a, b)| a.score.to_bits() != b.score.to_bits())
    {
        return Err("pack image differs from the source layer".into());
    }
    Ok(image)
}

pub(crate) fn load(core: &Lexicon, dir: &Path, packs: &Path, mask: u32) -> Result<Option<Lexicon>, LoadError> {
    if mask != PACK_DEFAULT || packs != dir.with_file_name("packs") {
        return Ok(None);
    }
    let path = dir.join(FILE);
    if matches!(std::fs::symlink_metadata(&path), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
        return Ok(None);
    }
    let fail =
        |detail: &str| LoadError::Parse { source: LoadSource::DataDir, file: FILE.into(), detail: detail.into() };
    let (file, len) =
        crate::mmap::open_regular_file(&path, Some(MAX_FILE)).map_err(|_| fail("invalid pack image file"))?;
    // SAFETY: the checked, read-only file excludes writers and outlives the temporary view.
    let bytes =
        unsafe { crate::mmap::TempMapped::from_open_file(&file, len) }.map_err(|_| fail("cannot read pack image"))?;
    decode(&bytes, core, packs).map(Some).map_err(fail)
}

fn encode(lex: &Lexicon, pack_hash: [u8; 32]) -> Result<Vec<u8>, &'static str> {
    let l = lex.layer.as_ref().ok_or("empty default packs")?;
    let mut out = MAGIC.to_vec();
    out.extend(PACK_DEFAULT.to_le_bytes());
    out.extend(lex.core_image_hash().ok_or("missing compiled lexicon")?);
    out.extend(pack_hash);
    let names = l.syl_names.iter().skip(lex.core.syl_names.len()).map(String::as_str).collect::<Vec<_>>().join("\n");
    for pool in [names.as_bytes(), l.words.as_bytes()] {
        out.extend((pool.len() as u32).to_le_bytes());
        out.extend(pool);
    }
    let keys = l.key_pool.ids();
    out.extend((keys.len() as u32 * 4).to_le_bytes());
    for id in keys.iter() {
        out.extend(id.to_le_bytes());
    }
    out.extend((l.over.len() as u32).to_le_bytes());
    for &(id, _, count) in &l.over {
        out.extend(id.to_le_bytes());
        out.extend(count.to_le_bytes());
    }
    out.extend((l.readings.len() as u32).to_le_bytes());
    for (i, r) in l.readings.iter().enumerate() {
        out.extend((l.key_of(i).len() as u32).to_le_bytes());
        out.extend(r.start.to_le_bytes());
    }
    out.extend((l.ents.len() as u32).to_le_bytes());
    let view = lex.startup_view();
    for (i, e) in l.ents.iter().enumerate() {
        out.extend(e.off.to_le_bytes());
        out.extend(e.len.to_le_bytes());
        out.extend(e.score.to_le_bytes());
        // Copies identify the core entry; pack rows identify their winner in the layer's word index.
        let pos = if let Some(src) = l.source(i) {
            src as u32
        } else {
            let word = view.word(lex.core_ents() + i);
            l.by_word.binary_search_by(|&p| view.word(p as usize).cmp(&word)).map_err(|_| "missing pack word")? as u32
        };
        out.extend(pos.to_le_bytes());
        out.push(l.flags[i]);
    }
    out.extend((l.by_word.len() as u32).to_le_bytes());
    for (i, &p) in l.by_word.iter().enumerate() {
        out.extend(p.to_le_bytes());
        out.push(u8::from(bit(&l.overlay_bits, i)));
    }
    out.extend(sha256(&out));
    Ok(out)
}

type ResultImg<T> = Result<T, &'static str>;

fn rows<'a, const WIDTH: usize>(bytes: &mut &'a [u8]) -> ResultImg<&'a [[u8; WIDTH]]> {
    let (count, rest) = bytes.split_first_chunk::<4>().ok_or("missing count")?;
    let len = (u32::from_le_bytes(*count) as usize).checked_mul(WIDTH).ok_or("invalid count")?;
    let (table, tail) = rest.split_at_checked(len).ok_or("truncated section")?;
    *bytes = tail;
    Ok(table.as_chunks::<WIDTH>().0)
}

fn decode(image: &[u8], base: &Lexicon, packs: &Path) -> ResultImg<Lexicon> {
    if image.len() as u64 > MAX_FILE || image.len() < 76 + 32 {
        return Err("invalid size");
    }
    let (body, digest) = image.split_at(image.len() - 32);
    if &body[..8] != MAGIC || le32(body, 8) != PACK_DEFAULT {
        return Err("unsupported pack image");
    }
    if sha256(body) != digest {
        return Err("damaged pack image");
    }
    if base.core_image_hash().ok_or("missing compiled lexicon")? != body[12..44] {
        return Err("different core lexicon");
    }
    if sources(packs)? != body[44..76] {
        return Err("different pack sources");
    }
    let mut bytes = &body[76..];
    let names = std::str::from_utf8(rows::<1>(&mut bytes)?.as_flattened()).map_err(|_| "invalid syllables")?;
    let words = std::str::from_utf8(rows::<1>(&mut bytes)?.as_flattened()).map_err(|_| "invalid words")?;
    let (keys, tail) = rows::<1>(&mut bytes)?.as_flattened().as_chunks::<4>();
    let replaced = rows::<8>(&mut bytes)?;
    let fresh = rows::<8>(&mut bytes)?;
    let entries = rows::<21>(&mut bytes)?;
    let winners = rows::<5>(&mut bytes)?;
    if !bytes.is_empty()
        || !tail.is_empty()
        || entries.is_empty()
        || winners.is_empty()
        || winners.len() > entries.len()
    {
        return Err("invalid layout");
    }

    let core = &base.core;
    let mut syl_ids = HashMap::new();
    let mut syl_names = Vec::new();
    if !names.is_empty() {
        syl_names.clone_from(&core.syl_names);
        for name in names.split('\n') {
            if syl_names.len() >= MAX_SYLS
                || !name_ok(name)
                || core.syl_ids.contains_key(name)
                || syl_ids.insert(name.to_owned(), syl_names.len() as u32).is_some()
            {
                return Err("invalid syllable");
            }
            syl_names.push(name.to_owned());
        }
    }
    let mut layer = Layer {
        key_pool: LayerKeys::new(core.syl_names.len() + syl_ids.len(), keys.len()),
        syl_ids,
        syl_names,
        readings: Vec::with_capacity(fresh.len()),
        over: Vec::with_capacity(replaced.len()),
        over_bits: vec![0; core.n_readings().div_ceil(64)],
        ents: Vec::with_capacity(entries.len()),
        src: Vec::with_capacity(entries.len()),
        words: words.to_owned(),
        by_word: Vec::with_capacity(winners.len()),
        overlay_bits: vec![0; winners.len() / 64 + 1],
        pack_bits: vec![0; winners.len() / 64 + 1],
        hit: HashMap::new(),
        flags: Vec::with_capacity(entries.len()),
        single: false,
        over_words: vec![0; core.n_words().div_ceil(64)],
        filter: vec![0; FILTER_BITS / 64],
    };
    let mut lex = base.core_view();
    let cv = core.startup_view();
    let mut at = 0;
    for row in replaced {
        let (r, count) = (le32(row, 0) as usize, le32(row, 4) as usize);
        if r >= core.n_readings()
            || layer.over.last().is_some_and(|o| o.0 as usize >= r)
            || count == 0
            || count > entries.len() - at
        {
            return Err("invalid replacement");
        }
        layer.over.push((r as u32, at as u32, count as u32));
        layer.over_bits[r / 64] |= 1 << (r % 64);
        at += count;
    }
    let mut key_off = 0;
    let mut ids = Vec::new();
    let mut prev = None;
    let mut rp = 0;
    for row in fresh {
        let (len, start) = (le32(row, 0) as usize, le32(row, 4) as usize);
        if !(1..=MAX_KEY_LEN).contains(&len)
            || start >= entries.len()
            || layer.readings.last().map_or(start != at, |r| r.start as usize >= start)
        {
            return Err("invalid reading");
        }
        let key = KeyIds::Slice(keys.get(key_off..key_off + len).ok_or("missing key")?);
        ids.clear();
        ids.extend(key.iter());
        if ids.iter().any(|&id| id as usize >= core.syl_names.len() + layer.syl_ids.len())
            || prev.is_some_and(|p| p >= key)
        {
            return Err("invalid key");
        }
        rp = gallop(rp, core.n_readings(), |r| cv.key_of(&cv.reading(r)).cmp_ids(&ids).is_lt());
        if rp < core.n_readings() && cv.key_of(&cv.reading(rp)).cmp_ids(&ids).is_eq() {
            return Err("duplicate core reading");
        }
        prev = Some(key);
        layer.readings.push(LayerReading { key_off: key_off as u32, start: start as u32 });
        layer.key_pool.extend(&ids);
        key_off += len;
        let h = key_hash(&ids);
        layer.filter[h / 64] |= 1 << (h % 64);
        lex.max_len = lex.max_len.max(len);
    }
    if key_off != keys.len() || fresh.is_empty() && at != entries.len() {
        return Err("incomplete readings");
    }
    decode_entries(&cv, &mut layer, entries)?;
    decode_words(&cv, &mut layer, entries, winners)?;
    layer.src.truncate(at);
    layer.src.shrink_to_fit();
    lex.layer = Some(layer);
    Ok(lex)
}

fn decode_entries(cv: &CoreStartupView<'_>, l: &mut Layer, entries: &[[u8; 21]]) -> ResultImg<()> {
    let replaced = l.over.iter().map(|&(r, start, n)| {
        (cv.range(r as usize), cv.reading(r as usize).key_len, start as usize..(start + n) as usize)
    });
    let fresh = l.readings.iter().enumerate().map(|(i, r)| {
        let next = l.readings.get(i + 1);
        let end = next.map_or(entries.len(), |next| next.start as usize);
        let key_end = next.map_or_else(|| l.key_pool.ids().len() as u32, |next| next.key_off);
        (0..0, key_end - r.key_off, r.start as usize..end)
    });
    let mut seen = Vec::new();
    for (range, key_len, group) in replaced.chain(fresh) {
        seen.clear();
        seen.resize(range.len(), false);
        let mut last = f64::INFINITY;
        for row in &entries[group] {
            let e = Ent { off: le32(row, 0), len: le32(row, 4), score: f64::from_bits(le64(row, 8)) };
            let (pos, flags) = (le32(row, 16), row[20]);
            if !e.score.is_finite() || e.score > last {
                return Err("invalid score order");
            }
            last = e.score;
            let src = if flags == 0 {
                let p = pos as usize;
                if !range.contains(&p) || seen[p - range.start] || cv.ent(p) != e {
                    return Err("invalid core copy");
                }
                seen[p - range.start] = true;
                let i = cv.word_index(&cv.word(p)).map_err(|_| "unknown core word")?;
                l.over_words[i / 64] |= 1 << (i % 64);
                pos
            } else {
                if flags != ROW_PACK && flags != ROW_PACK | ROW_EXEMPT && flags != ROW_PACK | ROW_EXEMPT | ROW_FORCED {
                    return Err("invalid pack flags");
                }
                let off = (e.off as usize).checked_sub(cv.core.pool_len()).ok_or("invalid word offset")?;
                let len = e.len as usize;
                if !(1..=MAX_WORD_BYTES).contains(&len)
                    || off > l.words.len()
                    || l.words.get(off..off + len).is_none_or(|w| w.chars().count() != key_len as usize)
                {
                    return Err("invalid pack word");
                }
                l.single |= key_len == 1;
                u32::MAX
            };
            l.ents.push(e);
            l.src.push(src);
            l.flags.push(flags);
        }
        if seen.contains(&false) {
            return Err("missing core entry");
        }
    }
    Ok(())
}

fn decode_words(cv: &CoreStartupView<'_>, l: &mut Layer, entries: &[[u8; 21]], winners: &[[u8; 5]]) -> ResultImg<()> {
    let n = cv.core.n_ents();
    let cw = cv.core.pool_len();
    let word = |i: usize| {
        let e = &l.ents[i];
        if l.src[i] == u32::MAX {
            let start = e.off as usize - cw;
            WordBuf::Borrowed(&l.words[start..start + e.len as usize])
        } else {
            cv.word(l.src[i] as usize)
        }
    };
    for (j, row) in winners.iter().enumerate() {
        let p = le32(row, 0) as usize;
        if !(n..n + entries.len()).contains(&p) || row[4] > 1 {
            return Err("invalid winner");
        }
        if j > 0 && word(l.by_word[j - 1] as usize - n) >= word(p - n) {
            return Err("invalid word order");
        }
        l.by_word.push(p as u32);
        l.overlay_bits[j / 64] |= (row[4] as u64) << (j % 64);
    }
    let mut flags = vec![0; winners.len()];
    for (i, row) in entries.iter().enumerate().filter(|(i, _)| l.src[*i] == u32::MAX) {
        let j = le32(row, 16) as usize;
        let &winner = l.by_word.get(j).ok_or("missing winner")?;
        let q = winner as usize - n;
        let (best, e) = (l.ents[q], l.ents[i]);
        if word(q) != word(i) || best.score < e.score || best.score == e.score && best.off > e.off {
            return Err("incorrect pack winner");
        }
        if flags[j] != 0 && flags[j] != l.flags[i] {
            return Err("inconsistent pack flags");
        }
        flags[j] = l.flags[i];
    }
    let mut wp = 0;
    for (j, &p) in l.by_word.iter().enumerate() {
        let i = p as usize - n;
        let w = word(i);
        wp = gallop(wp, cv.core.n_words(), |k| cv.cmp_word_bytes(cv.by_word_at(k) as usize, w.as_bytes()).is_lt());
        let shared = wp < cv.core.n_words() && cv.cmp_word_bytes(cv.by_word_at(wp) as usize, w.as_bytes()).is_eq();
        if flags[j] != 0 {
            l.pack_bits[j / 64] |= 1 << (j % 64);
            if shared {
                l.over_words[wp / 64] |= 1 << (wp % 64);
                l.hit.insert(w.into_string(), flags[j]);
            } else if !bit(&l.overlay_bits, j) {
                return Err("invalid overlay flag");
            }
        } else if !shared || cv.by_word_at(wp) != l.src[i] {
            return Err("incorrect copied winner");
        }
    }
    Ok(())
}
