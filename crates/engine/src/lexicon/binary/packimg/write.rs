// Adapted from Nanako0129/BopoMola v1.4.0 core/src/packimg.rs (Apache-2.0) for Mini's compiled and legacy pack builders.
use super::{
    AssetMode, BY_WORD, CLASS_HASH_AT, CappedLexicon, DEMOTE_HASH_AT, DERIVE_AT, DERIVE_VERSION, Demote, E, ENTS,
    EXCL_SHA, Ent, FLAGS, FLAGS_AT, HASH_AT, HEADER_LEN, HIT, Image, KEY_POOL, KN_HASH_AT, LEX_HASH_AT, LM_HASH_AT,
    LayerBig, Lexicon, Lm, MAGIC, MASK_AT, MAX_LEN_AT, ModelBind, NSEG, OVER, PACK_DEFAULT, PACK_SLOT, PACKS_AT,
    PARAMS_AT, PRED_DERIVE_AT, PRED_HASH_AT, PackImgError, PackSource, READINGS, SEGS_AT, SRC, SYL_NAMES, TOOL,
    TOOL_AT, TOOL_MAX, VERSION, WORD_OVERLAY_BITS, WORD_PACK_BITS, WORDS, check_lexicon_part, content_hash,
    default_files, legacy, load_model, pack_sources,
};
use crate::assets::{LEXICON_BIN_FILE, PREDIDX_BIN_FILE, load_capped_core, stream_packs_into_layer};
use crate::lexbin;
use std::path::Path;
use std::sync::Arc;

/// The bytes of the sections, filled in by their owners.
pub(crate) struct Out(pub(crate) Vec<Vec<u8>>);

impl Out {
    pub(crate) fn u32s(&mut self, i: usize, v: impl IntoIterator<Item = u32>) {
        v.into_iter().for_each(|x| self.0[i].extend_from_slice(&x.to_le_bytes()));
    }
    pub(crate) fn u16s(&mut self, i: usize, v: impl IntoIterator<Item = u16>) {
        v.into_iter().for_each(|x| self.0[i].extend_from_slice(&x.to_le_bytes()));
    }
    pub(crate) fn u64s(&mut self, i: usize, v: impl IntoIterator<Item = u64>) {
        v.into_iter().for_each(|x| self.0[i].extend_from_slice(&x.to_le_bytes()));
    }
    /// Entries of 16 bytes: offset, length, the score's bits.
    pub(crate) fn ents(&mut self, i: usize, v: impl IntoIterator<Item = Ent>) {
        for e in v {
            self.u32s(i, [e.off, e.len]);
            self.u64s(i, [e.score.to_bits()]);
        }
    }
}

/// The image of the layer of `capped`'s lexicon and of everything made from it, bound to `sources` and `bind`. The same tables, binding and
/// tool give the same bytes.
fn encode(
    capped: &CappedLexicon,
    lm: &Lm,
    sources: &[PackSource],
    bind: &ModelBind,
    tool: &str,
) -> Result<Vec<u8>, String> {
    let lex = capped.base();
    let l = lex.layer.as_ref().ok_or("the packs hold no row")?;
    let LayerBig::Built(t) = &l.big else { return Err("the layer is read from a file already".into()) };
    if **lex.manual() != lex.core.manual {
        return Err("a pack has a manual row, which the file does not hold".into());
    }
    let mut out = Out(vec![Vec::new(); NSEG]);
    out.ents(ENTS, t.ents.iter().copied());
    out.u32s(SRC, t.src.iter().copied());
    out.0[FLAGS].extend_from_slice(&t.flags);
    out.0[WORDS].extend_from_slice(t.words.as_bytes());
    out.0[KEY_POOL].extend_from_slice(t.key_pool.as_flattened());
    out.u32s(READINGS, t.readings.iter().flat_map(|r| [r.key_off, r.key_len, r.start]));
    out.u32s(OVER, l.over.iter().flat_map(|o| [o.0, o.1, o.2]));
    out.u32s(BY_WORD, t.by_word.iter().copied());
    out.u64s(WORD_OVERLAY_BITS, l.overlay_bits.iter().copied());
    out.u64s(WORD_PACK_BITS, l.pack_bits.iter().copied());
    if !l.syl_names.is_empty() {
        out.0[SYL_NAMES] = l.syl_names[lex.core.syl_names.len()..].join("\n").into_bytes();
    }
    let mut hit = Vec::with_capacity(l.hit.len());
    for (w, &f) in &l.hit {
        hit.push((
            l.view().word_place(w, |p| lex.word(p)).ok_or("a word of both parts is in no table")? as u32,
            f as u32,
        ));
    }
    hit.sort_unstable();
    out.u32s(HIT, hit.into_iter().flat_map(|x| [x.0, x.1]));
    capped.write_pack_image(&mut out);
    capped.predict_index(lm).write_pack_image(&mut out);
    out.0[EXCL_SHA].extend_from_slice(&bind.excl);

    let total = out.0.iter().fold(HEADER_LEN, |at, x| at.next_multiple_of(8) + x.len());
    let mut b = vec![0u8; HEADER_LEN];
    b.reserve_exact(total - HEADER_LEN);
    b[..8].copy_from_slice(MAGIC);
    let tool = &tool.as_bytes()[..tool.len().min(TOOL_MAX)];
    b[TOOL_AT..TOOL_AT + tool.len()].copy_from_slice(tool);
    for (at, x) in [
        (8, VERSION),
        (12, tool.len() as u32),
        (DERIVE_AT, DERIVE_VERSION),
        (PRED_DERIVE_AT, crate::predidx::DERIVE_VERSION),
        (MASK_AT, PACK_DEFAULT),
        (MAX_LEN_AT, lex.max_len as u32),
        (FLAGS_AT, l.single as u32),
    ] {
        b[at..at + 4].copy_from_slice(&x.to_le_bytes());
    }
    let (lex_hash, pred_hash) = (
        bind.of_lm.lex_hash.ok_or("the lexicon is not read from lexicon-core.sjlx")?,
        bind.predidx.ok_or("the index is not read from predidx-core.sjpi")?,
    );
    for (at, h) in [
        (LEX_HASH_AT, lex_hash),
        (PRED_HASH_AT, pred_hash),
        (LM_HASH_AT, bind.of_lm.lm_hash),
        (KN_HASH_AT, bind.of_lm.kn_hash),
        (CLASS_HASH_AT, bind.of_lm.class_hash),
        (DEMOTE_HASH_AT, bind.demote),
    ] {
        b[at..at + 32].copy_from_slice(&h);
    }
    for (i, x) in bind.of_lm.params.iter().enumerate() {
        b[PARAMS_AT + 8 * i..PARAMS_AT + 8 * i + 8].copy_from_slice(&x.to_le_bytes());
    }
    for (i, p) in sources.iter().enumerate() {
        let at = PACKS_AT + i * PACK_SLOT;
        b[at..at + 4].copy_from_slice(&p.bit.to_le_bytes());
        b[at + 4..at + 8].copy_from_slice(&p.size.to_le_bytes());
        b[at + 8..at + 40].copy_from_slice(&p.sha);
    }
    for (i, x) in out.0.iter().enumerate() {
        b.resize(b.len().next_multiple_of(8), 0);
        let off = b.len() as u64;
        b[SEGS_AT + i * 16..SEGS_AT + i * 16 + 8].copy_from_slice(&off.to_le_bytes());
        b[SEGS_AT + i * 16 + 8..SEGS_AT + i * 16 + 16].copy_from_slice(&(x.len() as u64).to_le_bytes());
        b.extend_from_slice(x);
    }
    debug_assert_eq!(b.len(), total, "the image is exactly the length computed up front");
    let hash = content_hash(&b);
    b[HASH_AT..HASH_AT + 32].copy_from_slice(&hash);
    Ok(b)
}

pub fn build_image(dir: &Path, packs: &Path, out: &Path) -> Result<Vec<u8>, String> {
    build(dir, packs, out, None)
}

pub fn build(dir: &Path, packs: &Path, out: &Path, lm_path: Option<&Path>) -> Result<Vec<u8>, String> {
    let inputs = lexbin::prediction_inputs(dir, lm_path)
        .chain([dir.join(PREDIDX_BIN_FILE)])
        .chain(default_files().map(|file| packs.join(file)));
    lexbin::check_output(out, inputs)?;
    let Some(lm_path) = lm_path else {
        return legacy::build(dir, packs);
    };
    let lm = Lm::load(lm_path).map_err(|e| format!("cannot load the model: {e}"))?;
    build_image_with(dir, packs, &lm, TOOL)
}

fn build_image_with(data_dir: &Path, packs_dir: &Path, lm: &Lm, tool: &str) -> Result<Vec<u8>, String> {
    for f in [LEXICON_BIN_FILE, PREDIDX_BIN_FILE] {
        if matches!(std::fs::symlink_metadata(data_dir.join(f)), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            return Err(format!("no {f} in the lexicon folder: build it first"));
        }
    }
    let core = lexbin::open(
        &data_dir.join(LEXICON_BIN_FILE),
        data_dir,
        true,
        crate::tone3::neutral_delta(),
        true,
        AssetMode::MemoryFirst,
    )
    .map_err(|e| format!("{LEXICON_BIN_FILE}: {e}"))?;
    let core = Lexicon::over(Arc::new(core));
    // Hashed before and after the rows are read: the rows are those of the hashes.
    let sources = pack_sources(packs_dir, PACK_DEFAULT, None)
        .map_err(|_| "a file of the default packs is missing or cannot be read")?;
    let built = Arc::new(
        stream_packs_into_layer(&core, packs_dir, PACK_DEFAULT)
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?,
    );
    if pack_sources(packs_dir, PACK_DEFAULT, None).as_ref() != Ok(&sources) {
        return Err("a pack file changed while it was read".into());
    }
    let demote_text = std::fs::read_to_string(data_dir.join("demote.tsv"))
        .map_err(|e| format!("cannot read demote.tsv ({:?})", e.kind()))?;
    let demote = Demote::parse(&demote_text).ok_or("cannot parse demote.tsv")?;
    let capped_core = load_capped_core(&core, data_dir, lm, Some(&demote))
        .map_err(|e| e.map_or("cannot read the capped lexicon".to_string(), |e| e.to_string()))?;
    let capped_core = Arc::new(capped_core);
    let bind = ModelBind::of(&core, &capped_core, lm, &demote_text);
    let want = CappedLexicon::layered(built, capped_core.clone(), lm, Some(&demote))
        .ok_or("a row of demote.tsv names no entry")?;
    let image = encode(&want, lm, &sources, &bind, tool)?;
    let refused = |e: PackImgError| format!("the built image fails its own checks: {e}");
    let same = |w: &[PackSource]| if *w == sources[..] { Ok(()) } else { Err(E::PackFile) };
    let read = check_lexicon_part(&image, &core, PACK_DEFAULT, &same)
        .map_err(refused)?
        .over(&core, Arc::new(Image::Owned(image.clone())));
    let got = load_model(&Arc::new(read), &capped_core, lm, &demote_text, &demote).map_err(refused)?;
    want.same_layer(&got, lm).map_err(|f| format!("the built image does not give back the table {f}"))?;
    Ok(image)
}

/// Every table of the layer of `a` is that of `b`, read one by one, scores bit for bit: the first that differs.
pub(crate) fn same_lexicon_layer(a: &Lexicon, b: &Lexicon) -> Result<(), String> {
    let (Some(x), Some(y)) = (&a.layer, &b.layer) else { return Err("layer".into()) };
    let (v, w) = (x.view(), y.view());
    let eq = |name: &str, same: bool| if same { Ok(()) } else { Err(name.to_string()) };
    eq("max_len", a.max_len == b.max_len)?;
    eq("manual", a.manual() == b.manual())?;
    eq("syl_ids", x.syl_ids == y.syl_ids)?;
    eq("syl_names", x.syl_names == y.syl_names)?;
    eq("over", x.over == y.over)?;
    eq("over_bits", x.over_bits == y.over_bits)?;
    eq("overlay_bits", x.overlay_bits == y.overlay_bits)?;
    eq("pack_bits", x.pack_bits == y.pack_bits)?;
    eq("hit", x.hit == y.hit)?;
    eq("single", x.single == y.single)?;
    eq("over_words", x.over_words == y.over_words)?;
    eq("filter", x.filter == y.filter)?;
    eq("counts", (v.n_ents(), v.n_readings(), v.n_words()) == (w.n_ents(), w.n_readings(), w.n_words()))?;
    let ent = |e: Ent| (e.off, e.len, e.score.to_bits());
    eq("ents", (0..v.n_ents()).all(|q| ent(v.ent(q)) == ent(w.ent(q))))?;
    eq("src", (0..v.n_ents()).all(|q| v.src(q) == w.src(q)))?;
    eq("flags", (0..v.n_ents()).all(|q| v.flags(q) == w.flags(q)))?;
    eq("words", (0..v.n_ents()).all(|q| a.word(a.core_ents() + q) == b.word(b.core_ents() + q)))?;
    eq("readings", (0..v.n_readings()).all(|i| v.key(i) == w.key(i) && v.own_range(i) == w.own_range(i)))?;
    eq("by_word", (0..v.n_words()).all(|j| v.by_word(j) == w.by_word(j)))
}
