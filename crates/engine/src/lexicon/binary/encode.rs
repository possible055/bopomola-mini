use super::decode::{open_source, parse, OpenSource};
use super::{
    content_hash, derived, digits, Meta, BASE_POOL_AT, DELTA_AT, HASH_AT, HEADER_LEN, MAGIC, MAX_FILE, NAMES_AT, NSEG,
    REQUIRED_SOURCES, SEGS_AT, SEG_BASE_MASS, SEG_BY_WORD, SEG_COLLOQ, SEG_COLLOQ_NAMES, SEG_CURATED_BITS, SEG_DIGITS,
    SEG_ENTS, SEG_KEY_POOL, SEG_MAIN_ENTS, SEG_MANUAL, SEG_OVERLAY_BITS, SEG_OVERLAY_EXTRA, SEG_PRED_EXCL,
    SEG_READINGS, SEG_SYL_NAMES, SEG_VARIANTS, SEG_WORDS, SOURCES, SOURCES_AT, SRC_DIGITS, SRC_PRESENT_AT, TOOL_AT,
    TOOL_MAX, VERSION,
};
use crate::lexicon::{CoreBytes, CoreParts, Reading};
use crate::storage::sha256::sha256;
use std::path::Path;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// The image of `parts` with the header `meta`, its content hash filled in (a file's image). The same parts and meta give the same bytes.
pub(crate) fn encode(parts: CoreParts, meta: &Meta) -> Vec<u8> {
    let mut out = encode_unhashed(parts, meta);
    let hash = content_hash(&out);
    out[HASH_AT..HASH_AT + 32].copy_from_slice(&hash);
    out
}

/// The bytes of `r` joined with `-`.
fn joined_len(r: &[String]) -> usize {
    r.iter().map(String::len).sum::<usize>() + r.len().saturating_sub(1)
}

/// `encode` with the hash field left zero: the image a core built from the text keeps in memory (`Core::from_parts`). Nothing reads it from a
/// file, so there is no damage for a hash to catch, and the text route does not pay for hashing it. The image is allocated once at its final
/// length and each table of `parts` is dropped as soon as its section is written, so the tables and the image are never both held whole.
pub(crate) fn encode_unhashed(parts: CoreParts, meta: &Meta) -> Vec<u8> {
    let CoreParts {
        max_len: _,
        syl_ids,
        syl_names,
        key_pool,
        readings,
        ents,
        words,
        by_word,
        manual,
        variants,
        colloq,
        colloq_syls,
        main_ents,
        overlay_bits,
        overlay_extra,
        base_pool,
        digits,
        curated_bits,
        pred_excl,
        base_mass,
    } = parts;
    drop(syl_ids);
    let mut colloq_names: Vec<(String, u32)> = colloq_syls.into_iter().collect();
    colloq_names.sort_by_key(|&(_, i)| i);
    let manual = manual.words;
    let mut lens = [0usize; NSEG];
    for (i, d) in digits.iter().enumerate() {
        lens[SEG_DIGITS + i] = d.len();
    }
    lens[SEG_CURATED_BITS] = curated_bits.len() * 8;
    lens[SEG_PRED_EXCL] = pred_excl.len() * 8;
    lens[SEG_BASE_MASS] = base_mass.len() * 32;
    let lex_lens: [usize; SEG_DIGITS] = [
        syl_names.iter().map(|n| 4 + n.len()).sum(),
        colloq_names.iter().map(|(n, _)| 4 + n.len()).sum(),
        key_pool.len() * 4,
        readings.len() * 12,
        ents.len() * 16,
        words.len(),
        by_word.len() * 4,
        manual.iter().map(|(w, r)| 8 + w.iter().map(|c| c.len_utf8()).sum::<usize>() + joined_len(r)).sum(),
        variants.iter().map(|(_, v)| 16 + joined_len(&v.reading) + v.less.len() + v.more.len()).sum(),
        colloq.len() * 12,
        8,
        overlay_bits.len() * 8,
        overlay_extra.iter().map(|w| 4 + w.len()).sum(),
    ];
    lens[..SEG_DIGITS].copy_from_slice(&lex_lens);
    let total = lens.iter().fold(HEADER_LEN, |at, len| at.next_multiple_of(8) + len);
    let mut out = Vec::with_capacity(total);
    out.resize(HEADER_LEN, 0);
    out[..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&VERSION.to_le_bytes());
    let tool = &meta.tool.as_bytes()[..meta.tool.len().min(TOOL_MAX)];
    out[12..16].copy_from_slice(&(tool.len() as u32).to_le_bytes());
    out[TOOL_AT..TOOL_AT + tool.len()].copy_from_slice(tool);
    for (i, (size, sha)) in meta.sources.iter().enumerate() {
        let at = SOURCES_AT + i * 40;
        out[at..at + 8].copy_from_slice(&size.to_le_bytes());
        out[at + 8..at + 40].copy_from_slice(sha);
    }
    out[SRC_PRESENT_AT..SRC_PRESENT_AT + 8].copy_from_slice(&meta.src_present.to_le_bytes());
    out[NAMES_AT..NAMES_AT + 4].copy_from_slice(&(meta.names as u32).to_le_bytes());
    out[DELTA_AT..DELTA_AT + 8].copy_from_slice(&meta.neutral_delta_bits.to_le_bytes());
    out[BASE_POOL_AT..BASE_POOL_AT + 4].copy_from_slice(&base_pool.to_le_bytes());
    // Section `i` starts here: the padding to 8, its (offset, length) in the header.
    let begin = |out: &mut Vec<u8>, i: usize| {
        let off = out.len().next_multiple_of(8);
        out.resize(off, 0);
        out[SEGS_AT + i * 16..SEGS_AT + i * 16 + 8].copy_from_slice(&(off as u64).to_le_bytes());
        out[SEGS_AT + i * 16 + 8..SEGS_AT + i * 16 + 16].copy_from_slice(&(lens[i] as u64).to_le_bytes());
    };
    let reading = |out: &mut Vec<u8>, r: &Reading| {
        [r.key_off, r.key_len, r.start].iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()))
    };
    begin(&mut out, SEG_SYL_NAMES);
    syl_names.iter().for_each(|n| put_str(&mut out, n));
    drop(syl_names);
    begin(&mut out, SEG_COLLOQ_NAMES);
    colloq_names.iter().for_each(|(n, _)| put_str(&mut out, n));
    drop(colloq_names);
    begin(&mut out, SEG_KEY_POOL);
    key_pool.iter().for_each(|k| out.extend_from_slice(&k.to_le_bytes()));
    drop(key_pool);
    begin(&mut out, SEG_READINGS);
    readings.iter().for_each(|r| reading(&mut out, r));
    drop(readings);
    begin(&mut out, SEG_ENTS);
    for e in &ents {
        out.extend_from_slice(&e.off.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
        out.extend_from_slice(&e.score.to_bits().to_le_bytes());
    }
    drop(ents);
    begin(&mut out, SEG_WORDS);
    out.extend_from_slice(words.as_bytes());
    drop(words);
    begin(&mut out, SEG_BY_WORD);
    by_word.iter().for_each(|k| out.extend_from_slice(&k.to_le_bytes()));
    drop(by_word);
    begin(&mut out, SEG_MANUAL);
    for (w, r) in &manual {
        put_str(&mut out, &w.iter().collect::<String>());
        put_str(&mut out, &r.join("-"));
    }
    drop(manual);
    begin(&mut out, SEG_VARIANTS);
    for (ri, v) in &variants {
        out.extend_from_slice(&(*ri as u32).to_le_bytes());
        put_str(&mut out, &v.reading.join("-"));
        put_str(&mut out, &v.less);
        put_str(&mut out, &v.more);
    }
    drop(variants);
    begin(&mut out, SEG_COLLOQ);
    colloq.iter().for_each(|r| reading(&mut out, r));
    drop(colloq);
    begin(&mut out, SEG_MAIN_ENTS);
    out.extend_from_slice(&(main_ents as u64).to_le_bytes());
    begin(&mut out, SEG_OVERLAY_BITS);
    overlay_bits.iter().for_each(|k| out.extend_from_slice(&k.to_le_bytes()));
    drop(overlay_bits);
    begin(&mut out, SEG_OVERLAY_EXTRA);
    overlay_extra.iter().for_each(|w| put_str(&mut out, w));
    drop(overlay_extra);
    for (i, d) in digits.iter().enumerate() {
        begin(&mut out, SEG_DIGITS + i);
        out.extend_from_slice(d);
    }
    begin(&mut out, SEG_CURATED_BITS);
    curated_bits.iter().for_each(|k| out.extend_from_slice(&k.to_le_bytes()));
    drop(curated_bits);
    begin(&mut out, SEG_PRED_EXCL);
    for &(w, r) in &pred_excl {
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    drop(pred_excl);
    begin(&mut out, SEG_BASE_MASS);
    for &(syl, ch, plain, top, shifted) in &base_mass {
        out.extend_from_slice(&syl.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&plain.to_bits().to_le_bytes());
        out.extend_from_slice(&top.to_bits().to_le_bytes());
        out.extend_from_slice(&shifted.to_bits().to_le_bytes());
    }
    drop(base_mass);
    debug_assert_eq!((out.len(), out.capacity()), (total, total), "the image is exactly the length computed up front");
    out
}

/// The image of the always-on lexicon of `data_dir` built from its text (the engine's text route, names on, the current neutral delta), with
/// the sources' sizes and hashes in its header; checked by `parse` (the same checks as loading) before it is returned. The digit table is
/// `DigitTable::parse` of `digits.tsv`, as the engine reads it without this file: no such file is recorded as absent and the image holds no
/// table; a file that is there and gives no table (malformed, or not UTF-8) is recorded with its size and hash and the image holds no table
/// either. Any other failure to read it is an error.
pub fn build_image(data_dir: &Path) -> Result<Vec<u8>, String> {
    let mut opened: [Option<(std::fs::File, u64)>; SOURCES.len()] = Default::default();
    for (i, file) in SOURCES.iter().enumerate() {
        match open_source(&data_dir.join(file)) {
            OpenSource::File(f, meta) => opened[i] = Some((f, meta.len())),
            OpenSource::NotFound if i >= REQUIRED_SOURCES => {}
            OpenSource::NotFound => return Err(format!("cannot read {file} ({:?})", std::io::ErrorKind::NotFound)),
            OpenSource::NotRegular => return Err(format!("cannot read {file}: not a regular file")),
            OpenSource::Io(kind) => return Err(format!("cannot read {file} ({kind:?})")),
        }
    }
    let lex = crate::assets::load_lexicon_core_text(data_dir, true).map_err(|e| e.to_string())?;
    let mut meta = Meta { neutral_delta_bits: crate::tone3::neutral_delta().to_bits(), ..Meta::default() };
    let mut parts = lex.core.to_parts();
    let mut base_bytes = Vec::new();
    for (i, file) in SOURCES.iter().enumerate() {
        let Some((mut f, len)) = opened[i].take() else { continue };
        use std::io::Read;
        let mut text = Vec::with_capacity(len.min(MAX_FILE) as usize);
        f.read_to_end(&mut text).map_err(|e| format!("cannot read {file} ({:?})", e.kind()))?;
        meta.sources[i] = (text.len() as u64, sha256(&text));
        if i == 0 {
            base_bytes = text;
        } else if i == SRC_DIGITS {
            meta.src_present |= 1 << (i - REQUIRED_SOURCES);
            if let Some(t) = std::str::from_utf8(&text).ok().and_then(digits::DigitTable::parse) {
                parts.digits = t.sections().map(|s| s.into_owned());
            }
        }
    }
    derived::populate_parts(&lex, data_dir, &base_bytes, &mut parts)?;
    let image = encode(parts, &meta);
    parse(CoreBytes::Owned(image.clone().into_boxed_slice().into()))
        .map_err(|e| format!("the built image fails its own checks: {e}"))?;
    Ok(image)
}
