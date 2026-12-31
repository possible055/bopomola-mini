use super::{TempDir, data_root, lex, v};
use crate::eval::*;
use crate::*;
use std::path::{Path, PathBuf};

/// docs/spec/evaluation.md §3.6: forms-v2 puts the extra table's word pairs and forms.tsv's in one set, so one longest-match pass sees both.
#[test]
fn forms_v2_extra_pairs_join_one_longest_match() {
    let base = || Forms::parse("# h\nword\t甲乙\t丙丁\nchar\t濕\t溼\tㄕ\n").unwrap();
    let extra = "# h\nword\t甲乙戊\t己己己\tㄧ ㄧ ㄧ\t3/7\t字條 0\n";
    let f = base().with_extra(extra).unwrap();
    // the longer extra pair wins over the shorter forms.tsv pair on the same start; the shorter one still applies elsewhere
    assert_eq!(f.apply("甲乙戊", &v(&["a", "b", "c"])), "己己己");
    assert_eq!(f.apply("甲乙", &v(&["a", "b"])), "丙丁");
    assert_eq!(
        base().apply("甲乙戊", &v(&["a", "b", "c"])),
        "丙丁戊",
        "without the extra table forms.tsv alone applies"
    );
    // the single-character pairs are forms.tsv's, with their reading condition
    assert_eq!(f.apply("濕", &v(&["ㄕ"])), "溼");
    assert_eq!(f.apply("濕", &v(&["ㄒㄧˊ"])), "濕");
    // an empty extra table (only the header) changes nothing
    assert_eq!(base().with_extra("# header only\n").unwrap().apply("甲乙", &v(&["a", "b"])), "丙丁");
    // malformed lines, duplicate spellings and spellings already in forms.tsv are errors carrying only the line number
    for bad in [
        "word\t甲\t乙\tㄧ\t1/1\n", // five fields
        "word\t甲\t乙乙\tㄧ\t1/1\t字條\n",
        "word\t甲\t乙\t\t1/1\t字條\n",
        "word\t甲\t乙\tㄧ\t1\t字條\n",
        "word\t甲\t乙\tㄧ\ta/1\t字條\n",
        "word\t甲\t乙\tㄧ\t1/1\t\n",
        "char\t甲\t乙\tㄧ\t1/1\t字條\n",
        "word\t甲乙\t戊戊\tㄧ ㄧ\t1/1\t字條\n",
        "word\t甲\t乙\tㄧ\t1/1\t字條\nword\t甲\t丙\tㄧ\t1/1\t字條\n",
        "\n",
    ] {
        assert!(matches!(base().with_extra(bad), Err(Error::BadFormsExtra { .. })), "{bad:?}");
    }
    assert_eq!(
        base().with_extra("# h\nword\t甲乙\t戊戊\tㄧ ㄧ\t1/1\t字條\n").err(),
        Some(Error::BadFormsExtra { line: 2 })
    );
}

/// docs/spec/evaluation.md §3.7: the accept file's lines, and its tie to the rows' original text.
#[test]
fn accept_file_parse_and_check() {
    let rows = ["|你好|ㄋㄧˇ ㄏㄠˇ".to_string(), "|再見|ㄗㄞˋ ㄐㄧㄢˋ".to_string()];
    let sha = |i: usize| sha256_hex(rows[i].as_bytes());
    let text = format!("# h\n2\t{}\t再建\t字條 0\n2\t{}\t在見\t字條 1\n1\t{}\t妳好\t字條 2\n", sha(1), sha(1), sha(0));
    let a = Accept::parse(&text).unwrap();
    assert_eq!(a.get(1), ["再建".to_string(), "在見".to_string()]);
    assert_eq!(a.get(0), ["妳好".to_string()]);
    assert!(a.get(2).is_empty());
    assert!(a.check(&rows).is_ok());
    // a row changed, or the set got shorter: the file does not belong to these rows
    let changed = ["|你好嗎|ㄋㄧˇ ㄏㄠˇ ˙ㄇㄚ".to_string(), rows[1].clone()];
    assert_eq!(a.check(&changed).err(), Some(Error::AcceptMismatch { row: 1 }));
    assert_eq!(a.check(&rows[..1]).err(), Some(Error::AcceptMismatch { row: 2 }));
    // an empty file (only a header) is valid and ties to nothing
    assert!(Accept::parse("# only\n").unwrap().check(&[]).is_ok());
    // malformed lines carry only the line number
    let s = sha(0);
    for bad in [
        format!("1\t{s}\t妳好\n"),
        format!("0\t{s}\t妳好\t字條\n"),
        format!("01\t{s}\t妳好\t字條\n"),
        format!("+1\t{s}\t妳好\t字條\n"),
        format!("x\t{s}\t妳好\t字條\n"),
        format!("1\t{}\t妳好\t字條\n", s.to_uppercase()),
        format!("1\t{}\t妳好\t字條\n", &s[..63]),
        format!("1\t{s}\t\t字條\n"),
        format!("1\t{s}\t妳好\t\n"),
        format!("1\t{s}\t妳好\t字條\n1\t{s}\t妳好\t字條\n"),
        format!("1\t{s}\t妳好\t字條\n1\t{}\t你好嗎\t字條\n", sha(1)),
    ] {
        assert!(matches!(Accept::parse(&bad), Err(Error::BadAccept { .. })), "{bad:?}");
    }
    assert_eq!(Accept::parse(&format!("# h\n1\t{s}\t妳好\t字條\nbad\n")).err(), Some(Error::BadAccept { line: 3 }));
}

/// docs/spec/evaluation.md §3.5: the three layers of judge-v2. 她/他 are one character after L1; 潮溼/潮濕 only meet in forms; the acceptable
/// sentence of L3 matches a candidate only after both layers have been put through it too.
#[test]
fn judge_v2_layers() {
    let l = Lenient::parse("# h\n").unwrap();
    let f = Forms::parse("# h\nchar\t濕\t溼\tㄕ\n")
        .unwrap()
        .with_extra("# h\nword\t布局\t佈局\tㄅㄨˋ ㄐㄩˊ\t30/70\t字條 0\n")
        .unwrap();
    let syls = v(&["ㄔㄠˊ", "ㄕ"]);
    // L1: 她 -> 他
    let ta = v(&["ㄊㄚ", "ㄏㄣˇ", "ㄏㄠˇ"]);
    let j = Judge2::new(&f, &l, "她很好", &ta, &[]);
    assert!(j.ok("他很好") && !j.ok("他很壞"));
    // L2: the single-character pair at its reading, and an extra word pair
    let j = Judge2::new(&f, &l, "潮濕", &syls, &[]);
    assert!(j.ok("潮溼") && j.ok("潮濕") && !j.ok("朝濕"));
    let bu = v(&["ㄅㄨˋ", "ㄐㄩˊ"]);
    let j = Judge2::new(&f, &l, "佈局", &bu, &[]);
    assert!(j.ok("布局") && !j.ok("佈居"));
    // L3: wrong under L1 and L2, right only against the acceptable sentence; the acceptable sentence differs from the candidate by an L1 character
    let syls = v(&["ㄋㄧˇ", "ㄏㄠˇ"]);
    assert!(!Judge2::new(&f, &l, "你好", &syls, &[]).ok("泥好"));
    let acc = ["泥好".to_string()];
    assert!(Judge2::new(&f, &l, "你好", &syls, &acc).ok("泥好"));
    let acc = ["妳好嗎".to_string(), "泥她".to_string()];
    let j = Judge2::new(&f, &l, "你好", &syls, &acc);
    assert!(j.ok("泥他") && !j.ok("泥好"), "the acceptable sentence and the candidate both go through L1");
    // the gold sentence itself stays right, and a candidate that is only close is not
    assert!(j.ok("你好") && !j.ok("你"));
    // a word pair and a single-character pair in one sentence: the character step still runs after a word pair matched
    let f = Forms::parse("# h\nchar\t沈\t沉\tㄔㄣˊ\n")
        .unwrap()
        .with_extra("# h\nword\t串連\t串聯\tㄔㄨㄢˋ ㄌㄧㄢˊ\t3/7\t字條 0\n")
        .unwrap();
    let syls = v(&["ㄔㄨㄢˋ", "ㄌㄧㄢˊ", "ㄔㄣˊ"]);
    assert!(Judge2::new(&f, &l, "串聯沉", &syls, &[]).ok("串連沈"));
    let other = v(&["ㄔㄨㄢˋ", "ㄌㄧㄢˊ", "ㄕㄣˇ"]);
    assert!(!Judge2::new(&f, &l, "串聯沉", &other, &[]).ok("串連沈"), "the character pair needs its reading");
}

/// A lexicon built layer by layer (`Builder::feed_*`), as `engine::load_lexicon_extra_mode` does.
fn layered(base: &str, layers: &[(&str, OverlayLayer)]) -> Result<Lexicon, Error> {
    let mut b = Builder::default();
    b.feed_base(base);
    for (t, l) in layers {
        b.feed_overlay(t, *l);
    }
    b.finish(None)
}

/// The k words: overlay-add.tsv and pack rows count, sandhi, names and `--extra-overlay` rows do not; any base row of the word (under any
/// reading) takes it out; a colloquial-tagged word counts like the rows of its layer, also when the lexicon dropped the row.
#[test]
fn overlay_only_follows_the_layers() {
    let base = "a 基 -1.0\nb 共 -1.0\n";
    let ovl = "a\t疊\t-1.0\t0\nd\t共\t-1.0\t0\nc\t異讀\t-1.0\t0\n";
    let sandhi = "a\t三\t-1.0\t0\n";
    let names = "a\t名\t-1.0\t0\nd\t疊名\t-1.0\t0\n";
    let pack = "a\t包\t-1.0\tacg\n";
    let extra = "a\t外\t-1.0\t0\n";
    let l = layered(
        base,
        &[
            (ovl, OverlayLayer::Overlay),
            (sandhi, OverlayLayer::Sandhi),
            (names, OverlayLayer::Names),
            (pack, OverlayLayer::PackOther),
            (extra, OverlayLayer::Extra),
        ],
    )
    .unwrap();
    for (w, want) in [
        ("基", false),
        ("共", false),
        ("疊", true),
        ("異讀", true),
        ("三", false),
        ("名", false),
        ("疊名", false),
        ("包", true),
        ("外", false),
        ("無", false),
    ] {
        assert_eq!(l.is_overlay_only(w), want, "{w}");
    }
    // a word under another reading in the base is not overlay-only, and a later layer's row does not change that
    let l = layered(
        "a 詞 -1.0\n",
        &[("b\t詞\t-1.0\t0\n", OverlayLayer::Overlay), ("c\t詞\t-1.0\t0\n", OverlayLayer::PackOther)],
    )
    .unwrap();
    assert!(!l.is_overlay_only("詞"));
    // the same word in the overlay and in the names: still counted (the overlay row is one of its rows)
    let l =
        layered("", &[("a\t詞\t-1.0\t0\n", OverlayLayer::Overlay), ("b\t詞\t-1.0\t0\n", OverlayLayer::Names)]).unwrap();
    assert!(l.is_overlay_only("詞"));
}

#[test]
fn overlay_only_of_colloquial_rows() {
    let colloq = tone3::COLLOQ_TAG;
    let base = "a 甲 -1.0\nb 乙 -1.0\n";
    // 甲 is in the base (not counted); 新 is also an overlay row (counted once through it); 兩字 has one character for one syllable
    // fewer than its reading says, so the lexicon drops the colloquial row (counted from the extra list); 名單 comes from names (not counted)
    let ovl = format!(
        "a\t甲\t-1.0\t{colloq}\na\t新\t-1.0\t0\na\t新\t-2.0\t{colloq}\na-b\t兩字\t-1.0\t0\nc\t兩字\t-1.0\t{colloq}\na-b\t孤立\t-1.0\t{colloq}\n"
    );
    let names = format!("a\t名單\t-1.0\t{colloq}\n");
    let l = layered(base, &[(&ovl, OverlayLayer::Overlay), (&names, OverlayLayer::Names)]).unwrap();
    let ok = |w: &str| l.is_overlay_only(w);
    assert!(!ok("甲") && ok("新") && ok("兩字") && ok("孤立") && !ok("名單"));
    // 孤立 is no entry of the lexicon (the row has two syllables for one character), so it sits in the extra list only
    assert!(l.word_info("孤立").is_none());
    assert_eq!(l.core.overlay_extra.len(), 1);
    // a pack row does the same
    let l = layered(base, &[(&format!("a\t只包\t-1.0\t{colloq}\n"), OverlayLayer::PackOther)]).unwrap();
    assert!(l.is_overlay_only("只包"));
}

#[test]
fn layered_build_equals_the_joined_text() {
    let base = "a 基 -1.0\nb 共 -1.0\na-b 共同 -2.0\n";
    let layers = [
        ("a\t疊\t-1.0\tmanual\nd\t共\t-1.5\t0\nc\t異\t-1.0\tcolloq\n", OverlayLayer::Overlay),
        ("a\t三\t-1.0\t0", OverlayLayer::Sandhi),
        ("a\t名\t-1.0\t0\n", OverlayLayer::Names),
        ("c\t包\t-3.0\tacg\n", OverlayLayer::PackOther),
        ("a\t外\t-1.0\t0\n", OverlayLayer::Extra),
    ];
    let joined: String =
        layers.iter().map(|(t, _)| if t.ends_with('\n') { t.to_string() } else { format!("{t}\n") }).collect();
    let one = Lexicon::parse_with(base, Some(&joined)).unwrap();
    let many = layered(base, &layers).unwrap();
    let (a, b) = (one.core.to_parts(), many.core.to_parts());
    assert_eq!(a.words, b.words);
    assert_eq!(a.by_word, b.by_word);
    assert_eq!(a.key_pool, b.key_pool);
    assert_eq!(a.main_ents, b.main_ents);
    assert_eq!(
        a.ents.iter().map(|e| (e.off, e.len, e.score.to_bits())).collect::<Vec<_>>(),
        b.ents.iter().map(|e| (e.off, e.len, e.score.to_bits())).collect::<Vec<_>>()
    );
    assert_eq!(*one.manual(), *many.manual());
}

/// A bad overlay row stops the reading of every later layer; a duplicate before it is reported first; a bad base score comes before both.
#[test]
fn layered_error_order() {
    let bad = "no tabs here\n";
    let dup = "a\t基\t-1.0\t0\n";
    let r = layered("a 基 -1.0\n", &[(dup, OverlayLayer::Overlay), (bad, OverlayLayer::Names)]);
    assert_eq!(r.err(), Some(Error::OverlayDuplicate { word_len: 1 }));
    let r = layered("a 基 -1.0\n", &[(bad, OverlayLayer::Overlay), (dup, OverlayLayer::PackOther)]);
    assert_eq!(r.err(), Some(Error::BadOverlayRow { line_len: 12 }));
    let r = layered("a 基 x\n", &[(bad, OverlayLayer::Overlay)]);
    assert_eq!(r.err(), Some(Error::BadScore { token_len: 1 }));
    // `parse_with` (one overlay text) gives the same answers
    assert_eq!(
        Lexicon::parse_with("a 基 -1.0\n", Some(&format!("{dup}{bad}"))).err(),
        Some(Error::OverlayDuplicate { word_len: 1 })
    );
}

/// A data folder with two packs, `it` and `meme`: characters of several readings, one of them only at the floor, a reading listed twice and rows
/// that are not entries.
fn small_data(root: &Path) -> (PathBuf, PathBuf) {
    let (dir, packs) = (root.join("lexicon"), root.join("packs"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::create_dir_all(&packs).unwrap();
    let base = "# header\n\
        ㄒㄧㄥˊ 行 -3.0\nㄏㄤˊ 行 -6.8\nㄏㄤˋ 行 -6.8\nㄧㄣˊ 銀 -4.5\nㄉㄨㄥˋ 動 -3.9\nㄓㄨㄥˋ 重 -3.5\nㄔㄨㄥˊ 重 -6.8\n\
        ㄈㄨˋ 複 -4.6\nㄋㄧˇ 你 -2.0\nㄋㄧˇ 擬 -4.0\nㄏㄠˇ 好 -2.2\nㄏㄠˋ 好 -5.0\n\
        ㄧㄣˊ-ㄏㄤˊ 銀行 -4.0\nㄧㄣˊ-ㄏㄤˊ 銀行 -3.5\nㄒㄧㄥˊ-ㄉㄨㄥˋ 行動 -4.2\nㄔㄨㄥˊ-ㄈㄨˋ 重複 -4.4\nㄋㄧˇ-ㄏㄠˇ 你好 -3.0\n";
    for (file, text) in [
        ("mcbpmf-data.txt", base),
        ("overlay-add.tsv", "ㄈㄨˋ-ㄏㄤˊ\t複行\t-5.0\t0\n"),
        ("sandhi-add.tsv", ""),
        ("names-add.tsv", ""),
        (engine::VARIANT_ORDER_FILE, ""),
        (engine::RERANK_PROTECT_FILE, ""),
        ("demote.tsv", ""),
        (engine::READING_EXEMPT_FILE, "# exempt\nㄏㄤˋ\t行\n"),
    ] {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(packs.join("it-add.tsv"), "ㄏㄥˊ\t行\t-5.5\tit\nㄔㄨㄥˊ-ㄉㄨㄥˋ\t重動\t-4.0\tit\n").unwrap();
    std::fs::write(packs.join("meme-add.tsv"), "ㄋㄧˇ-ㄏㄤˊ\t你行\t-3.8\tmeme\n").unwrap();
    (dir, packs)
}

/// The reading table is the same, dump (every single-character pair of a character with two readings, `{:?}` of the t) and summary tag, from the
/// whole text of `mcbpmf-data.txt`, from the file read line by line, from its copy with `\r\n` line ends and from the index without the file.
/// Returns the dump of each pack mask.
fn reading_tables(tmp: &Path, dir: &Path, packs: &Path, masks: &[u32]) -> Vec<String> {
    let (base, exempt) = (
        std::fs::read_to_string(dir.join("mcbpmf-data.txt")).unwrap(),
        std::fs::read_to_string(dir.join(engine::READING_EXEMPT_FILE)).unwrap(),
    );
    let (crlf, idx_dir) = (tmp.join("crlf"), tmp.join("index"));
    std::fs::create_dir_all(&crlf).unwrap();
    std::fs::create_dir_all(&idx_dir).unwrap();
    std::fs::write(crlf.join("mcbpmf-data.txt"), base.replace('\n', "\r\n")).unwrap();
    std::fs::write(crlf.join(engine::READING_EXEMPT_FILE), &exempt).unwrap();
    let image = crate::lexbin::build_image(dir).unwrap();
    crate::lexbin::write_atomic(&idx_dir.join(engine::LEXICON_BIN_FILE), &image).unwrap();
    for f in [engine::VARIANT_ORDER_FILE, engine::RERANK_PROTECT_FILE, engine::READING_EXEMPT_FILE] {
        std::fs::copy(dir.join(f), idx_dir.join(f)).unwrap();
    }
    let dumps = masks.iter().map(|&mask| {
        let (lex, _) = engine::load_lexicon_packs(dir, Some((packs, mask))).unwrap();
        let whole = reading::ReadingDecode::new(&lex, &base)
            .with_exempt(&exempt)
            .unwrap()
            .with_mass(&lex, &base)
            .with_syllable_norm(&lex);
        let dump = whole.dump_table(&lex);
        for (route, from) in [("streamed", dir), ("crlf", crlf.as_path())] {
            let table = engine::load_reading_decode(&lex, from).unwrap();
            assert!(table.dump_table(&lex) == dump, "mask {mask}: {route} dump");
            assert_eq!(table.tag(), whole.tag(), "mask {mask}: {route} tag");
        }
        let (lex_idx, _) = engine::load_lexicon_packs(&idx_dir, Some((packs, mask))).unwrap();
        assert_eq!(lex_idx.core_source(), "mmap");
        let from_idx = engine::load_reading_decode(&lex_idx, &idx_dir).unwrap();
        assert!(from_idx.dump_table(&lex_idx) == dump, "mask {mask}: index dump");
        assert_eq!(from_idx.tag(), whole.tag(), "mask {mask}: index tag");
        dump
    });
    dumps.collect()
}

#[test]
fn reading_table_is_the_same_by_every_route() {
    let tmp = TempDir::new("routes");
    let (dir, packs) = small_data(&tmp.0);
    let dumps = reading_tables(&tmp.0, &dir, &packs, &[0, engine::PACK_IT | engine::PACK_MEME]);
    let value = |dump: &str, pair: &str| -> f64 {
        dump.lines().find_map(|l| l.strip_prefix(pair)).unwrap_or_else(|| panic!("{pair}")).parse().unwrap()
    };
    assert_eq!(dumps[0].lines().count(), 7, "行 has three readings, 重 and 好 two");
    assert_eq!(dumps[1].lines().count(), 8, "the pack adds one of 行");
    for dump in &dumps {
        assert!(value(dump, "行\tㄏㄤˊ\t") < 0.0, "counted from 銀行");
        assert!(value(dump, "重\tㄔㄨㄥˊ\t") < 0.0, "counted from 重複");
        assert_eq!(value(dump, "行\tㄏㄤˋ\t"), 0.0, "exempt");
    }
}

#[test]
fn the_shipped_reading_table_is_the_same_by_every_route() {
    let tmp = TempDir::new("shipped");
    let (dir, packs) = (data_root().join("data/lexicon"), data_root().join("data/packs"));
    let dumps = reading_tables(&tmp.0, &dir, &packs, &[0, engine::PACK_ALL]);
    for dump in dumps {
        assert!(dump.lines().count() > 100);
    }
}

/// A `mcbpmf-data.txt` that is not UTF-8 fails the load although the lexicon has no character the table counts (no floor pair, so the table is built
/// without reading a row): the file is still read to its end, as the whole-file read did (`LoadError::Read`, so `shanjie_engine_load_lm` code 3).
#[test]
fn reading_table_load_reads_a_file_that_nothing_counts_to_its_end() {
    let tmp = TempDir::new("readingbad");
    let dir = tmp.0.as_path();
    let lex = lex("a 甲 -1.0\nb 乙 -1.0\n");
    std::fs::write(dir.join(engine::READING_EXEMPT_FILE), "# nothing\n").unwrap();
    std::fs::write(dir.join("mcbpmf-data.txt"), "a 甲 -1.0\nb 乙 -1.0\n").unwrap();
    let ok = engine::load_reading_decode(&lex, dir).map(|_| ());
    // the bad bytes come late in the file, after rows that parse
    std::fs::write(dir.join("mcbpmf-data.txt"), b"a \xe7\x94\xb2 -1.0\nb \xe4\xb9\x99 -1.0\n# \xff\xfe\n").unwrap();
    let bad = engine::load_reading_decode(&lex, dir);
    std::fs::remove_file(dir.join("mcbpmf-data.txt")).unwrap();
    let missing = engine::load_reading_decode(&lex, dir);
    ok.unwrap();
    assert!(
        matches!(bad, Err(engine::LoadError::Read { kind: std::io::ErrorKind::InvalidData, .. })),
        "not UTF-8: {:?}",
        bad.err()
    );
    assert!(matches!(missing, Err(engine::LoadError::Read { kind: std::io::ErrorKind::NotFound, .. })), "missing");
}

/// The output of typing `rows` (readings, syllable by syllable, then the candidate window), every key's whole `Output`, on an engine whose models are loaded.
fn typed(e: &mut engine::Engine, rows: &[Vec<String>]) -> Vec<engine::Output> {
    use engine::{Key, KeyKind};
    let l = engine::Layout::Standard;
    let mut outs = Vec::new();
    for syls in rows {
        e.reset(engine::ResetMode::Discard);
        for syl in syls {
            for c in syl.chars() {
                let key = match l.key_of_tone(c) {
                    Some(tk) if "ˊˇˋ˙".contains(c) => Key::ch(tk, 0),
                    _ => Key::ch(l.key_of_symbol(c).expect("symbol has a key"), 0),
                };
                outs.push(e.key(key).unwrap());
            }
            if !syl.chars().any(|c| "ˊˇˋ˙".contains(c)) {
                outs.push(e.key(Key::new(KeyKind::Space)).unwrap());
            }
        }
        for _ in 0..3 {
            outs.push(e.key(Key::new(KeyKind::Down)).unwrap());
        }
    }
    e.reset(engine::ResetMode::Discard);
    outs
}

#[test]
fn loads_in_any_order_repeated_or_retried_give_the_same_engine() {
    let tmp = TempDir::new("retry");
    let root = tmp.0.as_path();
    let (dir, packs) = small_data(root);
    let rows: Vec<Vec<String>> = [
        "ㄏㄥˊ",
        "ㄔㄨㄥˊ-ㄉㄨㄥˋ",
        "ㄋㄧˇ-ㄏㄤˊ",
        "ㄋㄧˇ-ㄏㄠˇ",
        "ㄧㄣˊ-ㄏㄤˊ-ㄒㄧㄥˊ-ㄉㄨㄥˋ",
        "ㄋㄧˇ-ㄏㄠˇ-ㄧㄣˊ-ㄏㄤˊ-ㄔㄨㄥˊ-ㄈㄨˋ",
        "ㄈㄨˋ-ㄏㄤˊ-ㄓㄨㄥˋ-ㄏㄠˋ",
    ]
    .iter()
    .map(|r| r.split('-').map(String::from).collect())
    .collect();
    let (bigram, colloq) = (root.join("bigram.sjlm"), root.join("colloquial.sjlm"));

    let model = lm::tests::lm_bytes(
        &["<s>", "</s>", "你", "動", "好", "擬", "行", "重"],
        &[0, 0, 1, 4, 5, 9, 6, 5],
        &[(0, 10, &[(5, 9)]), (5, 9, &[(4, 5), (6, 3)])],
    );
    let classes = lm::test_classes(
        &crate::storage::sha256::sha256(&model),
        1,
        0.5,
        &[u16::MAX, u16::MAX, 0, 0, 0, 0, 0, 0],
        &[1.0; 8],
        &[0.25; 16],
    );
    std::fs::write(&bigram, model).unwrap();
    std::fs::write(root.join("classes.sjc"), classes).unwrap();
    let table = lm::tests::lm_bytes(&["<s>", "</s>", "你", "好"], &[0, 0, 12, 8], &[(0, 4, &[(2, 4)])]);
    std::fs::write(&colloq, table).unwrap();
    let mask = engine::PACK_IT | engine::PACK_MEME;
    let fresh = || engine::Engine::new_with_packs(&dir, engine::Layout::Standard, Some((&packs, mask))).unwrap();

    let mut reference = fresh();
    let without = typed(&mut reference, &rows);
    reference.load_lm(&bigram).unwrap();
    reference.load_colloquial(&colloq).unwrap();
    let want = typed(&mut reference, &rows);
    assert!(want.len() > 60 && want != without, "premise: the model changes what is typed");

    let mut retried = fresh();
    assert!(retried.load_lm(&root.join("no-such-model.sjlm")).is_err(), "a failed load_lm");
    retried.load_colloquial(&colloq).unwrap();
    assert!(retried.load_lm(&root.join("no-such-model.sjlm")).is_err());
    retried.load_lm(&bigram).unwrap();
    assert!(retried.colloquial().is_some(), "a later load_lm keeps the colloquial table");
    assert!(typed(&mut retried, &rows) == want, "reversed order after failed loads");
}

#[test]
fn decode_beam_toneless_tie_breaks_use_winning_source_order_and_treat_neg_zero_equal() {
    let ms = flypy::ShuangpinScheme::builtin_microsoft();
    let ni = flypy::segment_with(&ms, "ni");

    // Item 6: `甲` gets a better score at `ㄋㄧˇ` after `乙`, so its tie-break index updates to the winning source.
    let updated_order_lex = Lexicon::parse("ㄋㄧˊ 甲 -3\nㄋㄧˇ 乙 -1\nㄋㄧˇ 甲 -1\n").unwrap();
    let paths = decode_beam_toneless(&updated_order_lex, &ni, 1, false, 0).unwrap();
    assert_eq!(paths[0].1[0].0, "乙");

    // Equal score does NOT overwrite the earlier index.
    let equal_order_lex = Lexicon::parse("ㄋㄧˊ 甲 -1\nㄋㄧˇ 乙 -1\nㄋㄧˇ 甲 -1\n").unwrap();
    let eq_paths = decode_beam_toneless(&equal_order_lex, &ni, 1, false, 0).unwrap();
    assert_eq!(eq_paths[0].1[0].0, "甲");

    // Item 7: `-0.0` and `0.0` are treated as equal before tie-breaking by order index.
    let zero_lex = Lexicon::parse("ㄋㄧˇ 甲 -0.0\nㄋㄧˇ 乙 0.0\n").unwrap();
    let z_paths = decode_beam_toneless(&zero_lex, &ni, 1, false, 0).unwrap();
    assert_eq!(z_paths[0].1[0].0, "甲");
}
