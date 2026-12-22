use super::{LexbinError, R};
use crate::Lexicon;
use crate::language::zhuyin::reading::{BaseMass, base_char_mass};
use crate::lexicon::{Core, CoreBytes, CoreParts, Tab, le32, le64};
use crate::lm::CapMask;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(crate) type BaseMassRow = (u32, u32, f64, f64, f64);

pub(crate) fn populate_parts(
    lex: &Lexicon,
    data_dir: &Path,
    base_bytes: &[u8],
    parts: &mut CoreParts,
) -> Result<(), String> {
    let mut cap = crate::assets::stream_curated_word_bits(lex, data_dir, true).map_err(|e| format!("{e:?}"))?;
    if !cap.curated_extra.is_empty() {
        return Err("curated words without a word index cannot be stored in lexicon-core.sjlx".into());
    }
    cap.pred_excl.sort_unstable();
    cap.pred_excl.dedup();
    let mass = base_char_mass(lex, base_bytes).map_err(|e| format!("cannot read mcbpmf-data.txt ({:?})", e.kind()))?;
    let mut base_mass: Vec<BaseMassRow> =
        mass.into_iter().map(|((syl, ch), (plain, top, shifted))| (syl, ch as u32, plain, top, shifted)).collect();
    base_mass.sort_unstable_by_key(|&(syl, ch, ..)| (syl, ch));
    parts.curated_bits = cap.curated_bits;
    parts.pred_excl = cap.pred_excl;
    parts.base_mass = base_mass;
    Ok(())
}

pub(crate) fn validate(b: &[u8], core: &Core, require_derived: bool) -> R<()> {
    use LexbinError as E;
    if core.curated_bits.n == 0 {
        return if !require_derived && core.pred_excl.n == 0 && core.base_mass.n == 0 {
            Ok(())
        } else {
            Err(E::CuratedBits)
        };
    }
    let w = core.by_word.n;
    let want_words = w.div_ceil(64);
    if core.curated_bits.n != want_words {
        return Err(E::CuratedBits);
    }
    if !w.is_multiple_of(64) && le64(b, core.curated_bits.off + (want_words - 1) * 8) >> (w % 64) != 0 {
        return Err(E::CuratedBits);
    }
    let nr = core.readings.n;
    let mut prev_pe: Option<(u32, u32)> = None;
    for i in 0..core.pred_excl.n {
        let at = core.pred_excl.off + i * 8;
        let pair = (le32(b, at), le32(b, at + 4));
        if pair.0 as usize >= w || pair.1 as usize >= nr || prev_pe.is_some_and(|p| p >= pair) {
            return Err(E::PredExcl);
        }
        prev_pe = Some(pair);
    }
    let ns = core.syl_names.len();
    let mut prev_bm: Option<(u32, u32)> = None;
    for i in 0..core.base_mass.n {
        let at = core.base_mass.off + i * 32;
        let (syl, ch, plain, top, shifted) = decode_base_mass_row(&b[at..at + 32]);
        let key = (syl, ch);
        if syl as usize >= ns
            || char::from_u32(ch).is_none()
            || prev_bm.is_some_and(|p| p >= key)
            || plain.is_nan()
            || plain < 0.0
            || !top.is_finite()
            || !shifted.is_finite()
            || shifted < 0.0
        {
            return Err(E::BaseMass);
        }
        prev_bm = Some(key);
    }
    Ok(())
}

fn sec_bytes(core: &Core, tab: Tab, elem: usize) -> Cow<'_, [u8]> {
    let bytes = tab.n.checked_mul(elem).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
    match &core.bytes {
        CoreBytes::Owned(b) => Cow::Borrowed(&b[tab.off..tab.off + bytes]),
        CoreBytes::Cached(bf) => {
            let mut buf = vec![0u8; bytes];
            bf.read_direct_exact_at(tab.off, &mut buf);
            Cow::Owned(buf)
        }
    }
}

fn decode_curated_bits(raw: &[u8]) -> Vec<u64> {
    raw.chunks_exact(8).map(|c| le64(c, 0)).collect()
}

fn decode_pred_excl(raw: &[u8]) -> Vec<(u32, u32)> {
    raw.chunks_exact(8).map(|c| (le32(c, 0), le32(c, 4))).collect()
}

fn decode_base_mass_row(c: &[u8]) -> BaseMassRow {
    (le32(c, 0), le32(c, 4), f64::from_bits(le64(c, 8)), f64::from_bits(le64(c, 16)), f64::from_bits(le64(c, 24)))
}

pub(crate) fn decode_parts(core: &Core) -> (Vec<u64>, Vec<(u32, u32)>, Vec<BaseMassRow>) {
    let curated_bits = decode_curated_bits(&sec_bytes(core, core.curated_bits, 8));
    let pred_excl = decode_pred_excl(&sec_bytes(core, core.pred_excl, 8));
    let base_mass = sec_bytes(core, core.base_mass, 32).chunks_exact(32).map(decode_base_mass_row).collect();
    (curated_bits, pred_excl, base_mass)
}

pub(crate) fn read_curated_mask(core: &Core) -> CapMask {
    CapMask {
        bits: vec![0; core.n_words().div_ceil(64)],
        extra: HashSet::new(),
        curated_bits: decode_curated_bits(&sec_bytes(core, core.curated_bits, 8)),
        curated_extra: HashSet::new(),
        pred_excl: decode_pred_excl(&sec_bytes(core, core.pred_excl, 8)),
    }
}

pub(crate) fn read_base_mass(core: &Core) -> BaseMass {
    let raw = sec_bytes(core, core.base_mass, 32);
    let mut out = HashMap::with_capacity(core.base_mass.n);
    for c in raw.chunks_exact(32) {
        let (syl, ch, plain, top, shifted) = decode_base_mass_row(c);
        let ch = char::from_u32(ch).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
        out.insert((syl, ch), (plain, top, shifted));
    }
    out
}
