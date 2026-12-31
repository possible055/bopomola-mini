// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predidx/tests.rs (Apache-2.0) for Mini.
use super::*;
use crate::lm::{CappedLexicon, Profile};
use crate::predict::{Mode, compat_words, predict, units_of};
use crate::storage::sha256::sha256;
use std::fmt::Write;
use std::path::PathBuf;

pub(super) const BASE: &str = "ㄇㄚ 媽 -3\nㄇㄚ 馬 -3.2\nㄅㄚ 八 -3\nㄅㄚ 巴 -3.5\nㄅㄚ 八 -3.4\nㄅㄚ-ㄇㄚ 巴媽 -5\nㄉㄚ 大 -2.9\nㄉㄚ 打 -3.1\nㄉㄚˇ 打 -3.0\nˇ 嗯 -4\nㄅㄚ-ˇ 八嗯 -6\nㄇㄚ˙ 嗎 -3\n";
pub(super) const OVERLAY: &str = "ㄅㄚ\t叭\t-4.5\tmanual\nㄇㄚ\t的\t-2\twikt\nㄇㄚ\t䶵\t-4\twikt\n";
const VARIANTS: &str = "ㄉㄚ\t打\t大\tx\n";
const TOOL_FIXED: &str = "shanjie predidx test";

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("shanjie-predidx-{name}-{}", std::process::id()));
    std::fs::create_dir(&d).unwrap();
    d
}

fn toy_model(count_of_ba: u64) -> Vec<u8> {
    let words = ["<s>", "</s>", "八", "大", "媽", "打", "的", "馬"];
    let counts = [0, 0, count_of_ba, 2, 2, 2, 2, 2];
    crate::lm::tests::lm_bytes(&words, &counts, &[(0, 3, &[(2, 2), (4, 1)])])
}

pub(super) fn toy_lm_plain() -> Lm {
    Lm::parse(&toy_model(2)).unwrap()
}

pub(super) fn toy_lm_with(count_of_ba: u64) -> Lm {
    toy_lm_sides(count_of_ba, 0.65, 0.1)
}

fn toy_lm_sides(count_of_ba: u64, beta: f64, pc: f64) -> Lm {
    let model = toy_model(count_of_ba);
    let cls = [0xFFFF, 0xFFFF, 1, 2, 0xFFFF, 1, 2, 1];
    let emit: Vec<f64> =
        cls.iter().enumerate().map(|(i, &c)| if c == 0xFFFF { 0.0 } else { 0.07 + i as f64 / 50.0 }).collect();
    let mut table = [0.2; 25];
    (table[2 * 5 + 1], table[5 + 2]) = (0.45, pc);
    let digest = sha256(&model);
    let classes = crate::lm::test_classes(&digest, 2, 0.3, &cls, &emit, &table);
    let mut lm = Lm::parse_with_classes(&model, &classes).unwrap();
    let counts = [0u32, 0, 4, 1, 9, 0, 2, 7];
    let mut kn = b"SJKN0002".to_vec();
    kn.extend((counts.len() as u32).to_le_bytes());
    kn.extend(digest);
    kn.extend(1u32.to_le_bytes());
    kn.extend(beta.to_le_bytes());
    kn.extend(counts[2..].iter().map(|&n| u64::from(n) + 1).sum::<u64>().to_le_bytes());
    kn.extend(counts.into_iter().flat_map(u32::to_le_bytes));
    lm.add_kn(&kn).unwrap();
    lm
}

pub(super) struct Toy {
    pub(super) base: Arc<Lexicon>,
    pub(super) lm: Lm,
    pub(super) capped: CappedCore,
    pub(super) built: IndexCore,
    pub(super) image: Vec<u8>,
    dir: TempDir,
}

struct TempDir(PathBuf);

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

fn write_dir(name: &str, base: &str) -> PathBuf {
    let d = scratch(name);
    for (f, t) in [
        ("mcbpmf-data.txt", base),
        ("overlay-add.tsv", OVERLAY),
        ("sandhi-add.tsv", ""),
        ("names-add.tsv", "ㄉㄚ\t達\t-6\t0\n"),
        ("variant-order.tsv", VARIANTS),
        ("rerank-protect.tsv", ""),
        ("demote.tsv", ""),
    ] {
        std::fs::write(d.join(f), t).unwrap();
    }
    let lex = crate::engine::load_lexicon_core_text(&d, true).unwrap();
    let mut meta = crate::lexbin::Meta {
        tool: "shanjie lexbin test".into(),
        neutral_delta_bits: crate::tone3::neutral_delta().to_bits(),
        ..Default::default()
    };
    let mut base_bytes = Vec::new();
    for (i, file) in crate::lexbin::SOURCES.iter().enumerate().take(crate::lexbin::REQUIRED_SOURCES) {
        let text = std::fs::read(d.join(file)).unwrap();
        meta.sources[i] = (text.len() as u64, sha256(&text));
        if i == 0 {
            base_bytes = text;
        }
    }
    let mut parts = lex.core.to_parts();
    crate::lexbin::derived::populate_parts(&lex, &d, &base_bytes, &mut parts).unwrap();
    crate::lexbin::write_atomic(&d.join(crate::engine::LEXICON_BIN_FILE), &crate::lexbin::encode(parts, &meta))
        .unwrap();
    d
}

fn mapped_base(dir: &Path) -> Arc<Lexicon> {
    let core = crate::lexbin::open(
        &dir.join(crate::engine::LEXICON_BIN_FILE),
        dir,
        true,
        crate::tone3::neutral_delta(),
        true,
        crate::engine::AssetMode::MemoryFirst,
    )
    .unwrap();
    Arc::new(Lexicon::over(Arc::new(core)))
}

fn no_demote() -> crate::lm::Demote {
    crate::lm::Demote::parse("").unwrap()
}

fn capped_of(base: &Lexicon, dir: &Path, lm: &Lm) -> CappedCore {
    crate::engine::capped_core_streamed(base, dir, lm, Some(&no_demote())).unwrap()
}

pub(super) fn toy(name: &str) -> Toy {
    toy_of(name, BASE, toy_lm_with(2))
}

pub(super) fn toy_of(name: &str, text: &str, lm: Lm) -> Toy {
    let dir = write_dir(name, text);
    let base = mapped_base(&dir);
    assert_eq!(base.core_source(), "mmap");
    let capped = capped_of(&base, &dir, &lm);
    let built = capped.index_core(base.clone(), &lm);
    let image = encode(&capped, &built, &Bind::of(&base, &lm), TOOL_FIXED);
    Toy { dir: TempDir(dir), base, lm, capped, built, image }
}

impl Toy {
    fn layered(&self, core: &Arc<CappedCore>, layer: Option<&str>) -> CappedLexicon {
        let base = match layer {
            None => self.base.clone(),
            Some(text) => Arc::new(self.base.with_layer(text).unwrap()),
        };
        CappedLexicon::layered(base, core.clone(), &self.lm, None).unwrap()
    }

    pub(super) fn load(&self, image: Vec<u8>) -> R<CappedCore> {
        load(Arc::new(Image::Owned(image)), self.base.clone(), &self.lm, Some(&no_demote()))
    }
    pub(super) fn raw(&self, f: impl FnOnce(&mut Vec<u8>)) -> Option<PredidxError> {
        let mut b = self.image.clone();
        f(&mut b);
        rehash(&mut b);
        self.load(b).err()
    }
    fn case(&self, f: impl FnOnce(&mut Parts)) -> Option<PredidxError> {
        let mut p = Parts::of(&self.built, &self.capped);
        f(&mut p);
        self.load(p.image(&Bind::of(&self.base, &self.lm))).err()
    }
}

fn rehash(b: &mut [u8]) {
    if b.len() >= HEADER_LEN {
        let h = content_hash(b);
        b[HASH_AT..HASH_AT + 32].copy_from_slice(&h);
    }
}

pub(super) fn seg(b: &[u8], i: usize) -> (usize, usize) {
    (le64(b, SEGS_AT + i * 16) as usize, le64(b, SEGS_AT + i * 16 + 8) as usize)
}

pub(super) fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub(super) fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

pub(super) struct Parts {
    ents: Vec<Ent>,
    rd: Vec<u32>,
    capped: Vec<crate::Ent>,
    bits: Vec<u64>,
    pub(super) order: order::Sections,
}

impl Parts {
    pub(super) fn of(idx: &IndexCore, capped: &CappedCore) -> Parts {
        let (ents, rd) = idx.tables();
        let (capped, bits) = capped.tables();
        Parts {
            ents: ents.iter().collect(),
            rd: rd.all().iter().collect(),
            capped: capped.to_vec(0..capped.len()),
            bits: bits.to_vec(),
            order: idx.order().sections(),
        }
    }
    pub(super) fn image(&self, bind: &Bind) -> Vec<u8> {
        encode_tables(
            &Ents::Built(self.ents.clone()),
            &U32s::Built(self.rd.clone()),
            &CappedEnts::Built(self.capped.clone()),
            &self.bits,
            &self.order,
            bind,
            TOOL_FIXED,
        )
    }
}

fn queries(t: &Toy, capped: CappedCore) {
    let capped = Arc::new(capped);
    for layer in [None, Some(QUERY_LAYER)] {
        let cl = t.layered(&capped, layer);
        for syls in [
            vec!["ㄇㄚ"],
            vec!["ㄅㄚ"],
            vec!["ㄅㄚ", "ㄇㄚ"],
            vec!["ㄉㄚ", "ㄇㄚ", "ㄅㄚ"],
            vec!["ㄉㄚˇ"],
            vec!["ˇ"],
            vec!["ㄓ"],
        ] {
            let syls: Vec<String> = syls.into_iter().map(String::from).collect();
            let _ = (cl.entries(&syls), cl.best_lp_with(&syls, "八", true), cl.best_lp_delta(&syls, "媽"));
            let _ = crate::lm::decode(&cl, &syls, &t.lm, Profile::Chat, 4);
        }
        let _ = (cl.readings(&t.lm).count(), cl.legal(&t.lm));
        let idx = cl.predict_index(&t.lm);
        for keys in ["ㄅ", "ㄅㄚ", "ㄇ", "ㄇㄚ", "ㄉㄚˇ", "ㄅㄚ ㄇ", "ㄉ", "ㄓ", "ㄆㄧ"] {
            let units = units_of(keys);
            for mode in [Mode::P, Mode::PA] {
                let _ = predict(idx, &t.lm, 0.5, "<s>", &units, mode, 10);
            }
            let _ = compat_words(idx, &units);
        }
        let _ = idx.digit_words_shared(&["八", "媽", "打", "啪"].into_iter().collect());
    }
}

const QUERY_LAYER: &str = "ㄅㄚ-ㄇㄚ\t八馬\t-2\tacg\nㄆㄧㄚ\t啪\t-5\tacg\nㄇㄚ\t碼\t-3\tacg\n";

fn digit_scores(t: &Toy, capped: &Arc<CappedCore>) {
    use crate::predict::digits::{DigitSums, DigitTable, PlainReuse, Scorer};

    let table =
        DigitTable::parse("T\t100\nN\t10\nC\t1\t4\nW\t八\t3\nW\t大\t2\nQ\t<s>\t4\nP\t<s>\t媽\t2\nQ\t媽\t5\nP\t媽\t打\t2\nP\t媽\t八馬\t1\n")
            .unwrap();
    for layer in [None, Some(QUERY_LAYER)] {
        let cl = t.layered(capped, layer);
        let idx = cl.predict_index(&t.lm);
        let words = idx.digit_words_shared(&table.all_words());
        let sums = DigitSums::build(&table, idx, &words, &t.lm);
        let legal = cl.legal(&t.lm);
        let cfg = t.lm.scoring(Profile::Chat);
        let sc = Scorer { table: &table, lm: &t.lm, idx, legal: &legal, sums: &sums, cfg };
        let mut reuse = PlainReuse::default();
        for keys in
            ["ㄅ", "ㄅㄚ", "ㄅㄚ ", "ㄉㄚ ", "ㄉㄚˇ", "ㄇㄚ ", "ㄇㄚ˙"].into_iter().chain(layer.map(|_| "ㄆㄧㄚ "))
        {
            let units = units_of(keys);
            if !units[0].done {
                let keys: Vec<_> = units[0]
                    .chars
                    .iter()
                    .map(|&c| crate::language::layout::Layout::Standard.key_of_symbol(c).unwrap())
                    .collect();
                let split = |state: &mut PlainReuse| {
                    let decision = sc.decide("<s>", &[], &keys, None, None, false, true, None, None, false, state);
                    decision.splits.iter().find(|s| s.m == 0 && s.t == keys.len()).unwrap().score
                };
                let mut reference = PlainReuse::default();
                reference.off = true;
                assert_eq!(split(&mut reuse).to_bits(), split(&mut reference).to_bits());
            }
            for c in ["<s>", "媽"] {
                for digit in [false, true] {
                    let got = sc.lp_z(c, digit, &units);
                    let want = sc.lp_z_whole(c, digit, &units);
                    assert!((got - want).abs() <= 1e-9);
                }
            }
        }
    }
}

#[test]
fn the_small_index_round_trips_and_a_mapped_file_reads_like_the_built_one() {
    round_trip(toy_of("roundtrip-plain", BASE, toy_lm_plain()));
    round_trip(toy("roundtrip"));
}

fn round_trip(t: Toy) {
    let p = Parts::of(&t.built, &t.capped);
    let names = |r: u32| t.base.reading_syllables(r as usize).join("-");
    let (ma, ba) =
        (t.base.find(&t.base.ids(&["ㄇㄚ".into()])).unwrap(), t.base.find(&t.base.ids(&["ㄅㄚ".into()])).unwrap());
    assert!(ma < ba, "premise: the lexicon orders readings by syllable id, ㄇㄚ (met first) before ㄅㄚ");
    let rd_of = |r: usize| p.rd.iter().position(|&x| x as usize == r).unwrap();
    assert!(rd_of(ba) < rd_of(ma), "premise: the index numbers them by name, ㄅㄚ first");
    assert_eq!(
        t.base.range(ba).filter(|&q| t.base.entry(q).0 == "八").count(),
        2,
        "premise: 八 is listed twice under ㄅㄚ"
    );
    assert_eq!(
        p.ents.iter().filter(|e| e.rd as usize == rd_of(ba) && t.base.word_by_wix(e.wix) == "八").count(),
        2,
        "and has two entries"
    );
    assert!(
        p.rd.iter().all(|&r| !names(r).contains('ˇ') || names(r) == "ㄉㄚˇ"),
        "the two readings with the bare tone are left out"
    );
    assert_eq!(p.rd.len() + 2, t.base.reading_count());
    assert!(
        p.ents.iter().any(|e| e.wid == u32::MAX) && p.ents.iter().any(|e| e.wid != u32::MAX),
        "words the model has and words it lacks"
    );
    let prefixes = &t.built.order().res.prefixes;
    assert!(prefixes.iter().any(|k| k.len() == 2) && prefixes.len() >= 5);

    let loaded = t.load(t.image.clone()).unwrap();
    assert_eq!((loaded.source(), loaded.index_source()), ("mmap", "mmap"));
    t.built.same_as(loaded.index().unwrap()).unwrap();
    t.capped.same_as(&loaded).unwrap();
    assert_eq!(
        encode(&loaded, loaded.index().unwrap(), &Bind::of(&t.base, &t.lm), TOOL_FIXED),
        t.image,
        "serialize(load(f)) == f"
    );
    assert_eq!(p.image(&Bind::of(&t.base, &t.lm)), t.image, "the tables written from the heap are the same bytes");
    let core = Arc::new(t.load(t.image.clone()).unwrap());
    digit_scores(&t, &core);
    queries(&t, loaded);

    let path = t.dir.join(FILE);
    crate::lexbin::write_atomic(&path, &t.image).unwrap();
    let mapped = open(&path, t.base.clone(), &t.lm, None).unwrap();
    let Ents::Mapped { n, .. } = mapped.index().unwrap().tables().0 else {
        panic!("a mapped index reads its entries from the image")
    };
    assert_eq!(*n, seg(&t.image, SEG_ENTS).1 / ENT_BYTES);
    let CappedEnts::Mapped { n, .. } = mapped.tables().0 else {
        panic!("a mapped capped core reads its entries from the image")
    };
    assert_eq!((*n, *n), (seg(&t.image, SEG_CAPPED_ENTS).1 / CAPPED_ENT_BYTES, t.base.core_ents()));
    t.built.same_as(mapped.index().unwrap()).unwrap();
    crate::engine::capped_core_streamed(&t.base, &t.dir, &t.lm, None).unwrap().same_as(&mapped).unwrap();
    let whole = open_mode(&path, t.base.clone(), &t.lm, None, crate::engine::AssetMode::SpeedFirst).unwrap();
    t.built.same_as(whole.index().unwrap()).unwrap();
    let built = Arc::new(capped_of(&t.base, &t.dir, &t.lm));
    let (cached, whole) = (Arc::new(mapped), Arc::new(whole));
    for layer in [None, Some(QUERY_LAYER)] {
        let reference = t.layered(&built, layer);
        let reference = reference.predict_index(&t.lm);
        for (c, is_cached) in [(&core, false), (&cached, true), (&whole, false)] {
            let mapped = t.layered(c, layer);
            let mapped = mapped.predict_index(&t.lm);
            assert_eq!(mapped.test_core_cached(), is_cached);
            for keys in ["ㄅ", "ㄅㄚ ", "ㄅㄚ ㄇ", "ㄇㄚ˙", "ㄉㄚˇ", "ㄉㄚˇㄅ", "ㄅㄇ", "ㄆㄧ"] {
                let units = units_of(keys);
                for cfg in [0.5.into(), t.lm.scoring(Profile::Chat), t.lm.scoring(Profile::Formal)] {
                    for mode in [Mode::P, Mode::PA, Mode::PT] {
                        for context in ["<s>", "的"] {
                            let row = |index| predict(index, &t.lm, cfg, context, &units, mode, 10);
                            assert!(row(mapped) == row(reference), "predicted rows differ");
                        }
                    }
                }
                assert!(compat_words(mapped, &units) == compat_words(reference, &units), "compatible words differ");
            }
        }
    }
    drop((cached, whole));
    let load = |base: &Lexicon| crate::engine::load_capped_core(base, &t.dir, &t.lm, Some(&no_demote()));
    let capped = load(&t.base).unwrap();
    assert_eq!((capped.source(), capped.index_source()), ("mmap", "mmap"));
    t.capped.same_as(&capped).unwrap();

    let text = Arc::new(crate::engine::load_lexicon_core_text(&t.dir, true).unwrap());
    assert_eq!(load(&text).err(), Some(Some(PredidxError::LexiconNotMapped)));

    drop(capped);
    std::fs::remove_file(&path).unwrap();
    let capped = load(&t.base).unwrap();
    assert!(capped.source() == "text" && capped.index().is_none());
    t.capped.same_as(&capped).unwrap();
    std::fs::rename(t.dir.join("names-add.tsv"), t.dir.join("names-add.bak")).unwrap();
    assert_eq!(load(&t.base).err(), Some(None), "no names-add.tsv to cap from");
    std::fs::rename(t.dir.join("names-add.bak"), t.dir.join("names-add.tsv")).unwrap();
    std::fs::write(&path, b"").unwrap();
    assert_eq!(load(&t.base).err(), Some(Some(PredidxError::Size)), "an empty file");
}

#[test]
fn container_hash_and_binding_cases() {
    use PredidxError as E;
    let t = toy("container");
    assert_eq!(t.raw(|b| b.truncate(HEADER_LEN - 1)), Some(E::Size));
    assert_eq!(t.raw(|b| b[0] = b'X'), Some(E::Magic));
    assert_eq!(t.raw(|b| put32(b, 8, VERSION + 1)), Some(E::Version));
    for (version, len) in [(1, 296), (2, 328), (3, 680), (4, 632), (5, 616), (6, 536)] {
        assert_eq!(t.raw(|b| put32(b, 8, version)), Some(E::Version), "version {version}");
        assert_eq!(
            t.raw(|b| {
                put32(b, 8, version);
                b.resize(len, 0);
            }),
            Some(E::Version),
            "version {version} header"
        );
    }
    assert_eq!(t.raw(|b| b.truncate(11)), Some(E::Size), "too short to say its version");
    assert_eq!(t.raw(|b| b[TOOL_AT] = 1), Some(E::Header), "a control character in the tool string");
    assert_eq!(t.raw(|b| b[TOOL_AT + TOOL_MAX - 1] = b'x'), Some(E::Header), "a byte after the tool string");
    assert_eq!(t.raw(|b| put32(b, 12, TOOL_MAX as u32 + 1)), Some(E::Header), "a tool string longer than its field");
    assert_eq!(t.raw(|b| put32(b, CEIL_AT, 2)), Some(E::Header), "an unseen-ceiling field that is neither 0 nor 1");
    assert_eq!(
        t.raw(|b| {
            let v = seg(b, 1).0 as u64 + 8;
            put64(b, SEGS_AT + 16, v)
        }),
        Some(E::Layout),
        "a section not where the last one ends"
    );
    assert_eq!(
        t.raw(|b| {
            let v = seg(b, 0).1 as u64 + 4;
            put64(b, SEGS_AT + 8, v)
        }),
        Some(E::Layout),
        "a length that is no whole number of entries"
    );
    assert_eq!(t.raw(|b| put64(b, SEGS_AT + 4 * 16 + 8, u64::MAX - 3)), Some(E::Layout), "a length that overflows");
    let odd =
        (0..NSEG - 1).find(|&i| !seg(&t.image, i).1.is_multiple_of(8)).expect("premise: a section followed by padding");
    assert_eq!(
        t.raw(|b| {
            let at = seg(b, odd).0 + seg(b, odd).1;
            b[at] = 1
        }),
        Some(E::Layout),
        "a nonzero padding byte"
    );
    assert_eq!(t.raw(|b| b.extend([0; 8])), Some(E::Layout), "bytes after the last section");
    assert_eq!(t.raw(|b| b.truncate(b.len() - 4)), Some(E::Layout), "the last section cut short");
    for at in [HEADER_LEN + 3, LM_HASH_AT, CAP_HASH_AT, seg(&t.image, SEG_CAPPED_ENTS).0 + 9, t.image.len() - 1] {
        let mut b = t.image.clone();
        b[at] ^= 0x10;
        assert_eq!(t.load(b).err(), Some(E::Hash), "byte {at} changed, the hash not recomputed");
    }
    assert_eq!(t.raw(|b| put32(b, DERIVE_AT, DERIVE_VERSION + 1)), Some(E::DeriveVersion));
    assert_eq!(t.raw(|b| put32(b, CEIL_AT, 1)), Some(E::UnseenCeil), "built with an unseen ceiling");
    assert_eq!(t.raw(|b| b[LEX_HASH_AT..LEX_HASH_AT + 32].fill(0)), Some(E::ZeroLexHash));
    assert_eq!(t.raw(|b| b[LEX_HASH_AT] ^= 1), Some(E::LexHash));
    assert_eq!(t.raw(|b| b[LM_HASH_AT + 31] ^= 1), Some(E::LmHash));
    assert_eq!(t.raw(|b| b[KN_HASH_AT] ^= 1), Some(E::KnHash));
    assert_eq!(t.raw(|b| b[CLASS_HASH_AT] ^= 1), Some(E::ClassHash));
    assert_eq!(t.raw(|b| b[PARAMS_AT + 31] ^= 1), Some(E::Params));
    assert_eq!(t.raw(|b| b[CLASS_HASH_AT + 31] ^= 1), Some(E::ClassHash));
    for i in 0..4 {
        assert_eq!(t.raw(|b| b[PARAMS_AT + 8 * i] ^= 1), Some(E::Params), "number {i}");
    }
    for (i, bad) in [(0, f64::NAN), (1, 0.0), (1, -1.0), (2, f64::INFINITY), (3, f64::NAN)] {
        assert_eq!(t.raw(|b| put64(b, SCALE_AT + 8 * i, bad.to_bits())), Some(E::BoundScale), "{bad} at {i}");
    }
    assert_eq!(t.image[CAP_HASH_AT..CAP_HASH_AT + 32], sha256(&t.capped.serialized_cap_bits()));
    let mut b = t.image.clone();
    b[CAP_HASH_AT + 7] ^= 1;
    rehash(&mut b);
    t.capped.same_as(&t.load(b).unwrap()).unwrap();
    let image = || Arc::new(Image::Owned(t.image.clone()));
    let text = Arc::new(crate::engine::load_lexicon_core_text(&t.dir, true).unwrap());
    assert_eq!(
        load(image(), text.clone(), &t.lm, None).err(),
        Some(E::LexiconNotMapped),
        "a lexicon built from the text"
    );
    let other_dir = write_dir("container-other", &format!("{BASE}ㄆㄚ 怕 -3\n"));
    let other = mapped_base(&other_dir);
    assert_eq!(load(image(), other.clone(), &t.lm, None).err(), Some(E::LexHash), "another lexicon file");
    drop(other);
    std::fs::remove_dir_all(&other_dir).unwrap();
    let lm2 = toy_lm_with(3);
    assert_eq!(load(image(), t.base.clone(), &lm2, None).err(), Some(E::LmHash), "another model");
    assert_eq!(load(image(), t.base.clone(), &toy_lm_sides(2, 0.65, 0.1), None).err(), None, "the same files");
    assert_eq!(
        load(image(), t.base.clone(), &toy_lm_sides(2, 0.66, 0.1), None).err(),
        Some(E::KnHash),
        "another kn.sjkn"
    );
    assert_eq!(
        load(image(), t.base.clone(), &toy_lm_sides(2, 0.65, 0.11), None).err(),
        Some(E::ClassHash),
        "another classes.sjc"
    );
    assert_eq!(
        load(image(), t.base.clone(), &toy_lm_plain(), None).err(),
        Some(E::KnHash),
        "a run without the side files"
    );
    let plain = toy_of("container-plain", BASE, toy_lm_plain());
    assert_eq!(plain.load(plain.image.clone()).err(), None, "built and loaded without the side files");
    assert_eq!(plain.image[KN_HASH_AT..PARAMS_AT], [0; 64]);
    assert_eq!(
        load(Arc::new(Image::Owned(plain.image.clone())), plain.base.clone(), &t.lm, None).err(),
        Some(E::KnHash),
        "a file without them in a run that has them"
    );
    let demote = no_demote();
    let overlay = crate::engine::capping_overlay(&t.dir, "").unwrap();
    let loaded = t.load(t.image.clone()).unwrap();
    CappedCore::build(&t.base, &overlay, "", &t.lm, Some(&demote), None).same_as(&loaded).unwrap();
    let extra = CappedCore::build(&t.base, &format!("{overlay}ㄅㄚ\t巴\t-3\tx\n"), "", &t.lm, Some(&demote), None);
    assert!(extra.same_as(&loaded).is_err(), "an extra overlay word");
    let ceil = CappedCore::build(&t.base, &overlay, "", &t.lm, Some(&demote), Some(0.5));
    assert!(ceil.same_as(&loaded).is_err(), "an unseen ceiling");
    let with_demote = crate::lm::Demote::parse("ㄇㄚ\t馬\t0.5\tx\ty\n*\t不在\t0.5\tx\ty\n").unwrap();
    let loaded = load(image(), t.base.clone(), &t.lm, Some(&with_demote)).unwrap();
    crate::engine::capped_core_streamed(&t.base, &t.dir, &t.lm, Some(&with_demote)).unwrap().same_as(&loaded).unwrap();
    assert!(loaded.same_as(&t.capped).is_err(), "premise: the table changes the capped core's demotions");
}

#[test]
fn the_capping_bits_hash_of_fixed_vectors() {
    let bytes = crate::lm::cap_bits_bytes(&[1, 0x8000_0000_0000_0000], &[], &[5]);
    let mut want = vec![1u8, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80];
    want.extend([2u8, 0, 0, 0, 0, 0, 0, 0, 0]);
    want.extend([3u8, 1, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(bytes, want);
}

#[test]
fn rd_to_lex_cases() {
    use PredidxError as E;
    let t = toy("rd");
    let n = t.base.reading_count() as u32;
    let bare = (0..n).find(|&r| t.base.reading_syllables(r as usize) == ["ˇ"]).unwrap();
    assert_eq!(t.case(|p| p.rd[0] = n), Some(E::RdRange));
    assert_eq!(t.case(|p| p.rd[0] = bare), Some(E::RdSyllable), "a reading that is a bare tone");
    assert_eq!(t.case(|p| p.rd.swap(0, 1)), Some(E::RdOrder));
    assert_eq!(t.case(|p| p.rd[1] = p.rd[0]), Some(E::RdOrder), "a reading twice");
    assert_eq!(
        t.case(|p| {
            p.rd.pop();
        }),
        Some(E::RdCount),
        "one reading short"
    );
}

#[test]
fn entry_cases() {
    use PredidxError as E;
    let t = toy("ents");
    let p = Parts::of(&t.built, &t.capped);
    let (n_rd, n_words, last) = (p.rd.len() as u32, t.base.core_word_count() as u32, p.ents.len() - 1);
    assert_eq!(t.case(|p| p.ents[last].rd = n_rd), Some(E::EntReading));
    assert_eq!(t.case(|p| p.ents[last].wix = n_words), Some(E::EntWord));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(t.case(|p| p.ents[0].lp = bad), Some(E::EntScore));
    }
    assert_eq!(t.case(|p| p.ents[0].wlen = 0), Some(E::EntWordLen));
    assert_eq!(t.case(|p| p.ents[0].wlen += 1), Some(E::EntWordLen), "not the reading's syllable count");
    assert!(p.ents[0].lp > p.ents[last].lp, "premise: the first and the last entry differ in score");
    assert_eq!(t.case(|p| p.ents.swap(0, last)), Some(E::EntOrder));
    let seen = p.ents.iter().position(|e| e.wid != u32::MAX).unwrap();
    let unseen = p.ents.iter().position(|e| e.wid == u32::MAX).unwrap();
    let other = p.ents.iter().map(|e| e.wid).find(|&w| w != u32::MAX && w != p.ents[seen].wid).unwrap();
    assert_eq!(t.case(|p| p.ents[seen].wid = other), Some(E::EntModelId), "another legal model id");
    assert_eq!(t.case(|p| p.ents[seen].wid = u32::MAX), Some(E::EntModelId));
    assert_eq!(t.case(|p| p.ents[unseen].wid = other), Some(E::EntModelId));
    let lone = (1..last)
        .find(|&i| p.ents[i - 1].lp > p.ents[i].lp && p.ents[i].lp > p.ents[i + 1].lp)
        .expect("premise: an entry that ties with neither neighbour");
    let word = (p.ents[lone].wix + 1) % n_words;
    let wid = t.lm.word_id(&t.base.word_by_wix(word)).unwrap_or(u32::MAX);
    assert_eq!(t.case(|p| (p.ents[lone].wix, p.ents[lone].wid) = (word, wid)), Some(E::EntWords));
    let multi = (1..last)
        .find(|&i| {
            p.ents[i - 1].lp > p.ents[i].lp
                && p.ents[i].lp > p.ents[i + 1].lp
                && p.ents.iter().filter(|e| e.rd == p.ents[i].rd).count() > 1
        })
        .expect("premise: such an entry in a reading with several");
    let word = (0..n_words)
        .find(|&w| p.ents.iter().all(|e| e.rd != p.ents[multi].rd || e.wix != w))
        .expect("premise: a word the reading lacks");
    let wid = t.lm.word_id(&t.base.word_by_wix(word)).unwrap_or(u32::MAX);
    assert_eq!(t.case(|p| (p.ents[multi].wix, p.ents[multi].wid) = (word, wid)), Some(E::EntWords));
    let w0 = p.ents[0].wix;
    let wid0 = p.ents[0].wid;
    assert_eq!(t.case(|p| p.ents.iter_mut().for_each(|e| (e.wix, e.wid) = (w0, wid0))), Some(E::EntWords));
    assert_eq!(
        t.case(|p| {
            p.ents.pop();
        }),
        Some(E::EntWords),
        "an entry short"
    );
}

#[test]
fn capped_section_cases() {
    use PredidxError as E;
    let t = toy("capped");
    let p = Parts::of(&t.built, &t.capped);
    let n = t.base.core_ents();
    assert!(
        p.capped.len() == n && !n.is_multiple_of(64) && p.bits.len() == 1,
        "premise: {n} entry positions, one word of bits with spare ones"
    );
    let range_of = |syl: &str| t.base.range(t.base.find(&t.base.ids(&[syl.into()])).unwrap());
    let (ma, ba) = (range_of("ㄇㄚ"), range_of("ㄅㄚ"));
    let word = |e: &crate::Ent| t.base.str_at(e.off, e.len).to_string();
    assert!(
        ma.len() >= 2 && ba.len() >= 2 && p.capped[ma.start].score > p.capped[ma.end - 1].score,
        "premise: two readings with several entries, ㄇㄚ's scores not all one"
    );
    assert!(
        ba.clone().all(|q| word(&p.capped[q]) != word(&p.capped[ma.start])),
        "premise: ㄇㄚ's best word is no word of ㄅㄚ"
    );
    assert_eq!(
        t.case(|p| {
            p.capped.pop();
        }),
        Some(E::CappedLen),
        "one entry (16 bytes) short"
    );
    assert_eq!(t.case(|p| p.capped.push(p.capped[0])), Some(E::CappedLen), "one entry more");
    assert_eq!(t.case(|p| p.capped.clear()), Some(E::CappedLen));
    assert_eq!(t.case(|p| p.bits.push(0)), Some(E::CapBitsLen), "one word more");
    assert_eq!(t.case(|p| p.bits.clear()), Some(E::CapBitsLen));
    assert_eq!(t.case(|p| p.bits[0] |= 1 << 63), Some(E::CapBitsSpare), "a bit past the last entry position");
    assert_eq!(t.case(|p| p.bits[0] |= 1 << n), Some(E::CapBitsSpare), "the first spare bit");
    assert_eq!(t.case(|p| p.bits[0] ^= 1 << (n - 1)), None, "the last entry's own bit is any bit");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(t.case(|p| p.capped[ma.start + 1].score = bad), Some(E::CappedScore), "{bad}");
    }
    assert_eq!(t.case(|p| p.capped.swap(ma.start, ma.end - 1)), Some(E::CappedOrder), "a reading whose scores ascend");
    assert_eq!(t.case(|p| p.capped[ma.end - 1].score = p.capped[ma.start].score + 1.0), Some(E::CappedOrder));
    assert_eq!(t.case(|p| p.capped[ma.start + 1].score = p.capped[ma.start].score), None, "equal scores are in order");
    let other = (p.capped[ba.start].off, p.capped[ba.start].len);
    assert_eq!(
        t.case(|p| (p.capped[ma.start].off, p.capped[ma.start].len) = other),
        Some(E::CappedEntry),
        "a word of another reading"
    );
    assert_eq!(t.case(|p| p.capped[ma.start].len += 1), Some(E::CappedEntry), "a length one more");
    assert_eq!(t.case(|p| p.capped[n - 1].len += 1), Some(E::CappedEntry), "the last entry, a length one more");
    assert_eq!(t.case(|p| p.capped[0].off = u32::MAX), Some(E::CappedEntry), "an offset past the pool");
    let trade = |p: &mut Parts| {
        let (a, b) =
            ((p.capped[ma.start].off, p.capped[ma.start].len), (p.capped[ba.start].off, p.capped[ba.start].len));
        ((p.capped[ma.start].off, p.capped[ma.start].len), (p.capped[ba.start].off, p.capped[ba.start].len)) = (b, a);
    };
    assert_eq!(t.case(trade), Some(E::CappedEntry), "two readings trade an entry (the scores stay)");
    let twice = (p.capped[ma.start].off, p.capped[ma.start].len);
    assert_eq!(
        t.case(|p| (p.capped[ma.start + 1].off, p.capped[ma.start + 1].len) = twice),
        Some(E::CappedEntry),
        "one word twice, another missing"
    );
    let tie = |p: &mut Parts| {
        let s = p.capped[ma.start].score;
        p.capped[ma.clone()].iter_mut().for_each(|e| e.score = s);
        p.capped[ma.clone()].reverse();
    };
    assert_eq!(t.case(tie), None, "re-ordered within a reading");
    assert_eq!(t.case(|_| ()), None, "the unchanged tables load");
}

#[test]
fn a_core_of_64_entries_has_no_spare_overlay_bit() {
    let more: String = (0..48u32)
        .map(|i| format!("ㄆㄚ {} -{}\n", char::from_u32(0x4E00 + i).unwrap(), 5.0 + i as f64 / 100.0))
        .collect();
    let dir = write_dir("sixty-four", &format!("{BASE}{more}"));
    {
        let (base, lm) = (mapped_base(&dir), toy_lm_with(2));
        assert_eq!(base.core_ents(), 64, "premise");
        let capped = capped_of(&base, &dir, &lm);
        let built = capped.index_core(base.clone(), &lm);
        let load_parts =
            |p: &Parts| load(Arc::new(Image::Owned(p.image(&Bind::of(&base, &lm)))), base.clone(), &lm, None).err();
        let mut p = Parts::of(&built, &capped);
        assert_eq!((p.bits.len(), load_parts(&p)), (1, None));
        p.bits[0] ^= 1 << 63;
        assert_eq!(load_parts(&p), None, "bit 63 is the last entry's");
        p.bits.push(0);
        assert_eq!(load_parts(&p), Some(PredidxError::CapBitsLen));
        assert_eq!(
            build_image_with(&dir, &lm, TOOL_FIXED).unwrap(),
            encode(&capped, &built, &Bind::of(&base, &lm), TOOL_FIXED)
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn word_ids_are_word_id_of_each_word() {
    let t = toy("wids");
    let by_wix: Vec<crate::WordBuf<'_>> = (0..t.base.core_word_count() as u32).map(|w| t.base.word_by_wix(w)).collect();
    assert!(
        by_wix.windows(2).all(|p| p[0].as_bytes() < p[1].as_bytes()),
        "premise: the lexicon's words ascend with their numbers"
    );
    let by_wix_ref: Vec<&str> = by_wix.iter().map(|w| w.as_str()).collect();
    let mut rev = by_wix_ref.clone();
    rev.reverse();
    let mixed = ["馬", "", "<s>", "八", "八", "</s>", "的", "不在", "\u{10ffff}", "大", "<", "馬"];
    for words in [&by_wix_ref[..], &rev[..], &mixed[..], &[][..]] {
        let want: Vec<u32> = words.iter().map(|w| t.lm.word_id(w).unwrap_or(u32::MAX)).collect();
        assert_eq!(t.lm.word_ids(words.iter().copied()), want);
        assert_eq!(t.lm.word_ids_iter(words.iter().copied()).collect::<Vec<_>>(), want);
    }
    assert_eq!(
        t.lm.word_ids_iter(["<s>", "馬", "不在"].into_iter()).collect::<Vec<_>>(),
        t.lm.word_ids(["<s>", "馬", "不在"].into_iter())
    );
    let owned: Vec<String> = mixed.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(
        t.lm.word_ids_iter(owned.iter().map(String::as_str)).collect::<Vec<_>>(),
        t.lm.word_ids(owned.iter().map(String::as_str))
    );
    assert!(
        t.lm.word_ids(by_wix_ref.iter().copied()).iter().any(|&i| i != u32::MAX),
        "premise: the model has some of the words"
    );
}

#[test]
fn prefix_and_bucket_cases() {
    let t = toy("prefix");
    let loaded = t.load(t.image.clone()).unwrap();
    let idx = loaded.index().unwrap();
    order::tests::against_the_old_tables(idx, &t.lm);
    let tables = idx.order();
    let res = &tables.res;
    let (entries, readings) = idx.tables();
    let mut buckets = std::collections::BTreeMap::<Vec<char>, Vec<u32>>::new();
    for (pos, e) in entries.iter().enumerate() {
        let names = t.base.reading_syllables(readings.get(e.rd as usize) as usize);
        let first = crate::predict::parse_syl(names[0]).unwrap();
        for n in 1..=first.chars.len() {
            buckets.entry(first.chars[..n].to_vec()).or_default().push(pos as u32);
        }
    }
    assert_eq!(res.prefixes.len(), buckets.len());
    for (g, (chars, expected)) in buckets.into_iter().enumerate() {
        let unit = crate::predict::Unit { chars, tone: None, done: false };
        assert_eq!(tables.group(&unit), Some(g));
        let range = res.sids.taken_by(&unit);
        let mut got: Vec<_> =
            (res.sid_at[range.start]..res.sid_at[range.end]).map(|i| tables.pos_in(tables.bytes(), i)).collect();
        got.sort_unstable();
        assert_eq!(got, expected, "prefix group {g}");
    }
    for chars in [vec![], vec!['x'], vec!['ㄅ'; 33]] {
        let unit = crate::predict::Unit { chars, tone: None, done: false };
        assert_eq!(tables.group(&unit), None);
        assert!(tables.first_chars(&unit).is_empty());
    }
}

#[test]
fn little_endian_views_compare_by_number() {
    let bytes: Vec<u8> = [1u32, 256].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(bytes[..4] > bytes[4..], "premise: as bytes, 1 sorts after 256");
    let (one, big) = (crate::KeyIds::of(&bytes[..4]), crate::KeyIds::of(&bytes[4..]));
    assert!(one < big && one.cmp_ids(&[256]).is_lt() && big.cmp_ids(&[1]).is_gt() && one.cmp_ids(&[1]).is_eq());
    assert_eq!(crate::KeyIds::of(&bytes).iter().collect::<Vec<_>>(), [1, 256]);
    let mapped = U32s::Mapped { image: Arc::new(Image::Owned(bytes)), off: 0, n: 2 };
    assert_eq!(mapped.all().iter().collect::<Vec<_>>(), [1, 256]);
    let syllables = [0, 1].map(|i| Syl { chars: vec![char::from_u32(mapped.get(i)).unwrap()], tone: None });
    let sids = order::Sids::of(syllables.iter().map(Some), 2).unwrap();
    assert_eq!(sids.starting(&['\u{1}']), 0..1);
    assert_eq!(sids.starting(&['\u{100}']), 1..2);
    assert!(sids.starting(&['\u{2}']).is_empty());
    assert!(sids.symbols(0) < sids.symbols(1));
}

pub(super) struct Rng(pub(super) u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn random_mutations_are_refused_or_safe_within_the_time_limit() {
    const BATCHES: usize = 10;
    const BATCH: usize = 200;
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let t = toy("random");
        let mut rng = Rng(0x5eed_5a91_0001);
        for _ in 0..BATCHES * BATCH {
            let mut b = t.image.clone();
            for _ in 0..1 + rng.below(3) {
                let i = rng.below(b.len());
                b[i] ^= 1 << rng.below(8);
            }
            rehash(&mut b);
            let accepted = match t.load(b) {
                Ok(core) => {
                    queries(&t, core);
                    true
                }
                Err(_) => false,
            };
            if tx.send(accepted).is_err() {
                return;
            }
        }
    });
    for batch in 0..BATCHES {
        let mut accepted = 0;
        for i in 0..BATCH {
            let a = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap_or_else(|e| {
                panic!("batch {batch} mutation {i}: no answer within 5 s ({e:?}: a loop that does not end, or a panic)")
            });
            accepted += a as usize;
        }
        assert!(accepted < BATCH, "a corrupt image must be refused");
    }
    worker.join().unwrap();
}

#[test]
fn the_fixed_input_builds_the_pinned_image() {
    for (name, model) in [("pinned", toy_lm_with(2)), ("pinned-plain", toy_lm_plain())] {
        let t = toy_of(name, BASE, model);
        let image = build_image_with(&t.dir, &t.lm, TOOL_FIXED).unwrap();
        assert_eq!(image, build_image_with(&t.dir, &t.lm, TOOL_FIXED).unwrap(), "two builds, the same bytes");
        assert_eq!(image, t.image);
    }
    let dir_nolx = write_dir("pinned-nolx", BASE);
    std::fs::remove_file(dir_nolx.join(crate::engine::LEXICON_BIN_FILE)).unwrap();
    assert!(
        build_image_with(&dir_nolx, &toy_lm_plain(), TOOL_FIXED).unwrap_err().starts_with("no lexicon-core.sjlx in ")
    );
    std::fs::remove_dir_all(&dir_nolx).unwrap();
}

#[test]
fn build_image_errors_omit_parent_directories() {
    let base = scratch("err-parent");
    let marker = "shanjie-parent-marker-predidx";
    let nested = base.join(marker).join("lex");
    std::fs::create_dir_all(&nested).unwrap();
    let e1 = build_image(&nested, &base.join(marker).join("missing.sjlm")).unwrap_err();
    assert!(!e1.contains(marker) && !e1.contains(std::path::MAIN_SEPARATOR), "{e1}");
    let lm = toy_lm_with(2);
    let e2 = build_image_with(&nested, &lm, TOOL).unwrap_err();
    assert!(e2.contains("lex") && !e2.contains(marker) && !e2.contains(std::path::MAIN_SEPARATOR), "{e2}");
    let e3 = build_image_with(&nested.join(".."), &lm, TOOL).unwrap_err();
    assert!(e3.contains("<dir>") && !e3.contains(marker) && !e3.contains(std::path::MAIN_SEPARATOR), "{e3}");
    std::fs::remove_dir_all(&base).unwrap();
}

#[test]
fn as_many_scores_as_words() {
    const N: u32 = 70_000;
    let tones = ["", "ˊ", "ˇ", "ˋ"];
    let score = |i: u32| -3.0 - f64::from(i * 7919 % N) / 16_384.0;
    let word =
        |i: u32| -> String { [0x4E00 + i / 300, 0x5E00 + i % 300].into_iter().filter_map(char::from_u32).collect() };
    let mut text = String::from(BASE);
    for i in 0..N {
        let (a, b) = (tones[i as usize % 4], tones[i as usize / 4 % 4]);
        writeln!(text, "ㄆㄚ{a}-ㄇㄚ{b} {} {}", word(i), score(i)).unwrap();
        if i % 50 == 0 {
            writeln!(text, "ㄈㄚ{a}-ㄇㄚ{b} {} {}", word(i), score(i) - 9.0).unwrap();
        }
    }
    let t = toy_of("many-scores", &text, toy_lm_with(2));
    let distinct: std::collections::HashSet<u64> = t.built.tables().0.iter().map(|e| e.lp.to_bits()).collect();
    assert!(distinct.len() > N as usize, "premise: {} different scores", distinct.len());
    t.built.check_derived(&t.lm).unwrap();
    let path = t.dir.join(FILE);
    crate::lexbin::write_atomic(&path, &t.image).unwrap();
    let open = |mode| Arc::new(open_mode(&path, t.base.clone(), &t.lm, Some(&no_demote()), mode).unwrap());
    let cores = [
        Arc::new(capped_of(&t.base, &t.dir, &t.lm)),
        open(crate::engine::AssetMode::MemoryFirst),
        open(crate::engine::AssetMode::SpeedFirst),
    ];
    let mut rows = Vec::new();
    for (core, name) in cores.iter().zip(["no file", "read", "mapped"]) {
        let capped = CappedLexicon::layered(t.base.clone(), core.clone(), &t.lm, None).unwrap();
        let idx = capped.predict_index(&t.lm);
        t.built.same_as(core.index().unwrap()).unwrap();
        let row = ["ㄆㄚ", "ㄆ", "ㄈㄚˊ", "ㄆㄚˋ ㄇ", "ㄆㄚˇ ㄇㄚˊ", "ㄇ"].map(|k| {
            [Profile::Chat, Profile::Formal].map(|p| {
                ["<s>", "媽"].map(|v| {
                    predict(idx, &t.lm, t.lm.scoring(p), v, &units_of(k), Mode::P, 40)
                        .into_iter()
                        .map(|x| (x.0, x.1.to_bits(), x.2, x.3))
                        .collect::<Vec<_>>()
                })
            })
        });
        assert!(row[0][0][0].len() == 40, "premise: {name}: a full row");
        rows.push(row);
    }
    assert!(rows[0] == rows[1] && rows[0] == rows[2], "the same rows with a file and without");
    let best = (0..N).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap();
    assert!(rows[0][1][0][0][0].0 == word(best), "the word with the best score is first");
}

#[test]
fn buffers_that_held_another_file_are_not_read() {
    use crate::predict::{ScanScratch, predict_capped_with_scratch};
    let mut x = 7u64;
    let mut below = |n: usize| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 33) as usize % n
    };
    let toys: Vec<(CappedLexicon, Toy)> = (0..6)
        .map(|k| {
            let mut rows = std::collections::BTreeMap::from([(("ㄉㄚ", "大"), 3), (("ㄉㄚ", "打"), 5)]);
            for (r, w) in [
                ("ㄅㄚ", "八"),
                ("ㄅㄚ", "巴"),
                ("ㄅㄚ", "媽"),
                ("ㄅㄚ-ㄇㄚ", "八媽"),
                ("ㄅㄚ-ㄇㄚ", "巴馬"),
                ("ㄅㄚˇ", "打"),
                ("ㄅㄚˇ-ㄇㄚ", "打馬"),
                ("ㄇㄚ", "媽"),
                ("ㄇㄚ", "馬"),
                ("ㄇㄚ-ㄅㄚ", "媽八"),
                ("ㄇㄚˇ", "馬"),
            ] {
                if below(3) != 0 {
                    rows.insert((r, w), 2 + below(12));
                }
            }
            let text: String = rows.iter().map(|((r, w), lp)| format!("{r} {w} -{lp}\n")).collect();
            let t = toy_of(&format!("other-file-{k}"), &text, toy_lm_with(2 + 9 * k));
            let path = t.dir.join(FILE);
            crate::lexbin::write_atomic(&path, &t.image).unwrap();
            let cached = Arc::new(open(&path, t.base.clone(), &t.lm, None).unwrap());
            (CappedLexicon::layered(t.base.clone(), cached, &t.lm, None).unwrap(), t)
        })
        .collect();
    let (mut kept, mut rows) = (ScanScratch::default(), std::collections::HashSet::new());
    for keys in ["ㄅ", "ㄇ", "ㄅㄚ", "ㄅㄚ ", "ㄇㄚˇ", "ㄅㄚ ㄇ"] {
        let units = units_of(keys);
        for (v, limit, most) in ["<s>", "的", "八"]
            .into_iter()
            .flat_map(|v| [1, 2, 9].into_iter().flat_map(move |k| [None, Some(1), Some(2)].map(|m| (v, k, m))))
        {
            for profile in [Profile::Chat, Profile::Formal] {
                for (k, (capped, t)) in toys.iter().enumerate() {
                    let idx = capped.predict_index(&t.lm);
                    let cfg = t.lm.scoring(profile);
                    let row = |s: &mut ScanScratch| {
                        predict_capped_with_scratch(idx, &t.lm, cfg, v, &units, Mode::P, limit, most, s)
                            .into_iter()
                            .map(|(w, score, seen, reading)| (w, score.to_bits(), seen, reading))
                            .collect::<Vec<_>>()
                    };
                    let want = row(&mut ScanScratch::default());
                    assert!(row(&mut kept) == want, "lexicon {k}: {} keys, K {limit} most {most:?}", keys.len());
                    rows.insert(want);
                }
            }
        }
    }
    assert!(rows.len() > 300, "premise: the lexicons' rows differ: {}", rows.len());
}
