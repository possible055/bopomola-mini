use bopomola_engine::api::{
    Assets, BuildConfig, CandidateConfig, EnglishConfig, KeyConfig, LiveConfig, PunctConfig, ToleranceConfig,
};
use bopomola_engine::colloquial::{self, Colloquial};
use bopomola_engine::engine::{
    AssetMode, Engine, HALF_PUNCT_DEFAULT_MASK, Key, KeyKind, Layout, LoadError, LoadSource, MOD_CONTROL, MOD_SHIFT,
    Output, ResetMode, capping_overlay_detailed, load_curated_mask, load_lexicon_extra_mode, load_reading_decode,
    load_word_boosts,
};
use bopomola_engine::eval::{Lenient, sha256_hex};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::learn::{SENTINEL, context_key};
use bopomola_engine::lm::{
    CappedLexicon, Demote, Lm, Profile, RecurGrams, WORD_BOOST, decode_from_fuzzy_scored, history, pool_order,
    rerank_pool,
};
use bopomola_engine::tinylm::{RerankLevel, TOPK, TinyLm, TinyLmError, manual_mask};
use bopomola_engine::{BEAM_S1, Syls};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn fmt_load_error(err: LoadError, data_dir: &Path) -> String {
    let resolve = |source: LoadSource, file: &str| -> PathBuf {
        match source {
            LoadSource::DataDirRoot => data_dir.to_path_buf(),
            LoadSource::ExtraFile => PathBuf::from(file),
            LoadSource::LexiconBin | LoadSource::PackDir | LoadSource::DataDir => data_dir.join(file),
        }
    };
    match err {
        LoadError::Read { source, file, kind } => {
            format!("cannot read {} ({kind:?})", resolve(source, &file).display())
        }
        LoadError::Parse { source, file, detail } => {
            format!("cannot parse the lexicon in {}: {detail}", resolve(source, &file).display())
        }
    }
}

fn load_lenient() -> Result<Lenient, String> {
    let p = std::env::var_os("SHANJIE_VARIANTS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join("eval/variants.tsv"));
    let text = fs::read_to_string(p).map_err(|e| format!("cannot read variants table ({:?})", e.kind()))?;
    Lenient::parse(&text).map_err(|e| e.to_string())
}

fn dev_rows(n: usize) -> Result<Vec<(String, Syls, String)>, String> {
    let mut files: Vec<PathBuf> = fs::read_dir(root().join("eval/dev"))
        .map_err(|e| format!("cannot read directory ({:?})", e.kind()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    files.sort();
    let mut rows = Vec::new();
    for f in files {
        let text = fs::read_to_string(f).map_err(|e| format!("cannot read file ({:?})", e.kind()))?;
        for line in text.lines() {
            let parts: Vec<&str> = line.split('|').collect();
            if parts.len() == 3 {
                rows.push((
                    parts[1].to_string(),
                    parts[2].split_whitespace().map(String::from).collect(),
                    parts[0].to_string(),
                ));
            }
        }
    }
    rows.truncate(n);
    Ok(rows)
}

fn levenshtein(a: &str, b: &str) -> u32 {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<u32> = (0..=b.len() as u32).collect();
    for (i, x) in a.chars().enumerate() {
        let mut cur = vec![i as u32 + 1];
        for (j, y) in b.iter().enumerate() {
            cur.push((prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + u32::from(x != *y)));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn format_rowstats(rows: &[(bool, String, String)]) -> String {
    let mut out = String::new();
    for (i, (ok, top1, gold)) in rows.iter().enumerate() {
        let errs = if *ok { 0 } else { levenshtein(top1, gold) };
        let glen = gold.chars().count() as u32;
        out += &format!("{}\t{}\t{errs}\t{glen}\n", i + 1, u8::from(*ok));
    }
    out
}

fn run_lm(args: &[String]) -> Result<(), String> {
    let len = load_lenient()?;
    let (mut lm_path, mut profile, mut dev, mut rowstats) = (None, None, None, None);
    let (mut tinylm_path, mut colloquial_path) = (None::<String>, None::<String>);
    let (mut ctx_mode, mut asset_mode) = (false, AssetMode::MemoryFirst);

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| "missing option value".to_string());
        match a.as_str() {
            "--lm" => lm_path = Some(val()?),
            "--profile" => profile = Some(val()?),
            "--dev" => {
                let v = val()?;
                dev = Some(v.parse::<usize>().map_err(|_| format!("bad number (length {})", v.chars().count()))?);
            }
            "--rowstats" => rowstats = Some(val()?),
            "--tinylm" => tinylm_path = Some(val()?),
            "--colloquial-core" => colloquial_path = Some(val()?),
            "--context" => ctx_mode = true,
            "--asset-mode" => {
                asset_mode = match val()?.as_str() {
                    "memory" => AssetMode::MemoryFirst,
                    "speed" => AssetMode::SpeedFirst,
                    _ => return Err("--asset-mode must be memory or speed".into()),
                };
            }
            _ => return Err(format!("unknown argument: {a}")),
        }
    }

    let profile_name = profile.ok_or("--profile is required")?;
    let prof = match profile_name.as_str() {
        "chat" => Profile::Chat,
        "formal" => Profile::Formal,
        _ => return Err("--profile must be chat or formal".into()),
    };
    let lm_path = lm_path.ok_or("--lm is required")?;
    let dev_n = dev.ok_or("--dev is required")?;

    let lm = Lm::load_opts_mode(Path::new(&lm_path), true, true, &[prof], asset_mode).map_err(|e| e.to_string())?;
    let scoring = lm.scoring(prof);
    let mode_name = match asset_mode {
        AssetMode::MemoryFirst => "memory",
        AssetMode::SpeedFirst => "speed",
    };
    eprintln!("asset_mode: {mode_name}");

    let tl = tinylm_path
        .as_deref()
        .map(|p| {
            let m = TinyLm::load_paired_mode(Path::new(p), &lm, asset_mode).map_err(|e| e.to_string())?;
            let sha8 = m.file_sha256()[..8].to_string();
            Ok::<_, String>((m, sha8))
        })
        .transpose()?;

    let dir = root().join("data/lexicon");
    let (lex, pack_text) =
        load_lexicon_extra_mode(&dir, None, None, true, asset_mode).map_err(|e| fmt_load_error(e, &dir))?;
    eprintln!("lexicon: source={}", lex.core_source());
    let overlay = capping_overlay_detailed(&dir, &pack_text).map_err(|e| fmt_load_error(e, &dir))?;

    let colloq = colloquial_path
        .as_deref()
        .map(|p| {
            let mut co = Colloquial::load_with_lexicon_mode(Path::new(p), lex.clone(), asset_mode)
                .map_err(|e| format!("--colloquial-core: {e}"))?;
            co.set_unseen_start_unigram(true);
            Ok::<_, String>(co)
        })
        .transpose()?;
    let colloq_on = colloq.as_ref().filter(|_| tl.as_ref().is_some_and(|(m, _)| colloquial::applies(prof, m)));
    let colloq_off = prof == Profile::Chat && colloq.is_some() && colloq_on.is_none();

    let demote_rows =
        fs::read_to_string(dir.join("demote.tsv")).map_err(|e| format!("cannot read demote.tsv ({:?})", e.kind()))?;
    let demote = Demote::parse(&demote_rows).filter(|d| d.check(&lex)).ok_or("bad demote.tsv")?;
    let curated = load_curated_mask(&lex, &dir, true).map_err(|e| fmt_load_error(e, &dir))?;
    let capped =
        CappedLexicon::with_packs_ceil_curated(lex.clone(), &overlay, "", &lm, Some(&demote), None, Some(&curated))
            .ok_or("bad demote.tsv")?;

    let rd = load_reading_decode(&lex, &dir).map_err(|e| fmt_load_error(e, &dir))?;
    let rd_tag = rd.tag();
    let capped = capped.with_reading(rd);
    let wb = load_word_boosts(&lex, &dir, None, true, None).map_err(|e| fmt_load_error(e, &dir))?.1;
    let (capped, rd_tag) = match &wb {
        Some(wb) => {
            let capped = capped.with_word_boost(wb);
            capped.set_word_boost(true, WORD_BOOST);
            let tag = rd_tag + &capped.word_boost_tag().unwrap_or_default();
            (capped, tag)
        }
        None => (capped, rd_tag),
    };

    let rows = dev_rows(dev_n)?;
    let mut rowstats_file = rowstats
        .map(|f| fs::File::create(f).map_err(|e| format!("cannot create rowstats ({:?})", e.kind())))
        .transpose()?;

    let pool_on = ctx_mode && tl.is_some();
    let (mut top1, mut o64) = (0usize, 0usize);
    let (mut firsts, mut rs) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));

    for (truth, syls, ctx) in &rows {
        let left = if ctx_mode { Some(context_key(ctx)) } else { None };
        let start = left.as_deref().filter(|k| *k != SENTINEL).map_or("<s>", |k| history(k, &lm));
        let grams = ctx_mode.then(|| RecurGrams::from_text(ctx));
        let t3 = bopomola_engine::tone3::positions(syls, &lex, true);
        let scored = decode_from_fuzzy_scored(
            &capped,
            syls,
            &lm,
            prof,
            BEAM_S1,
            start,
            true,
            0,
            bopomola_engine::fuzzy::DELTA_SOUND,
            grams.as_ref(),
            Some((t3.as_slice(), bopomola_engine::tone3::DELTA_TONE3)),
        )
        .map_err(|e| e.to_string())?;

        let mut surf: Vec<String> = scored.iter().map(|(_, ws)| ws.iter().map(|w| w.0.as_str()).collect()).collect();
        let t = len.apply(truth);
        let mut chosen = 0usize;

        if let Some((tl, _)) = &tl {
            let pool: Vec<usize> = rerank_pool(&scored, TOPK).unwrap_or_else(|| vec![0]);
            let top0: Vec<&str> = pool.iter().map(|&p| surf[p].as_str()).collect();
            let ng0: Vec<f64> = pool.iter().map(|&p| scored[p].0).collect();
            let key = if ctx_mode {
                tl.key_for_len(ctx, top0.iter().take(TOPK).map(|c| c.chars().count()).max().unwrap_or(0))
            } else {
                String::new()
            };
            let used = if lex.manual().is_empty() {
                Vec::new()
            } else {
                lex.path_readings_with_fuzzy(syls, scored[pool[0]].1.iter().map(|w| (w.0.as_str(), w.3)), &t3, 0)
            };
            let masked0 = manual_mask(&used, &top0, lex.manual(), true);
            let bonus: Vec<f64> =
                top0.iter().map(|c| grams.as_ref().filter(|_| pool_on).map_or(0.0, |g| g.pool_bonus(c))).collect();
            let reordered = pool_order(&ng0, &bonus, &masked0);
            let (view, ng): (Vec<usize>, Vec<f64>) = match &reordered {
                Some((o, s)) => (o.clone(), s.clone()),
                None => ((0..pool.len()).collect(), ng0),
            };
            let nbest: Vec<usize> = view.iter().map(|&k| pool[k]).collect();
            let top: Vec<&str> = view.iter().map(|&k| top0[k]).collect();
            let masked: Vec<bool> = view.iter().map(|&k| masked0[k]).collect();
            let words: Vec<Vec<&str>> =
                nbest.iter().map(|&p| scored[p].1.iter().map(|w| w.0.as_str()).collect()).collect();
            let broken = capped.broken_curated_counts(&words);
            let picked = match colloq_on {
                Some(co) => tl.rerank_colloquial_with_broken(
                    &ng,
                    &top,
                    &words,
                    &key,
                    co,
                    RerankLevel::Standard,
                    &masked,
                    &Default::default(),
                    &broken,
                ),
                None => tl.rerank_with_broken(
                    &ng,
                    &top,
                    &key,
                    tl.params(prof, RerankLevel::Standard),
                    &masked,
                    &Default::default(),
                    &broken,
                ),
            };
            match picked {
                Ok((c, _)) => chosen = nbest.get(c).copied().unwrap_or(nbest[0]),
                Err(TinyLmError::TooLong) => {}
                Err(e) => return Err(e.to_string()),
            }
        }

        let is_ok = len.apply(&surf[chosen]) == t;
        top1 += usize::from(is_ok);
        o64 += usize::from(surf.iter().any(|s| len.apply(s) == t));
        let first = surf.swap_remove(chosen);
        rs.push((is_ok, first.clone(), truth.clone()));
        firsts.push(first);
    }

    if let Some(f) = rowstats_file.as_mut() {
        f.write_all(format_rowstats(&rs).as_bytes()).map_err(|e| format!("cannot write rowstats ({:?})", e.kind()))?;
    }

    let sha = sha256_hex(firsts.join("\n").as_bytes());
    let rd_tag = format!("{rd_tag}+t3c");
    println!(
        "## dev{dev_n}  lm-{profile_name}{}{}{}{}{}{}{}  {{'n': {}, 'top1': {top1}, 'oracle@64': {o64}, 'top1_sha256': '{sha}'}}",
        if ctx_mode { "+ctx" } else { "" },
        if ctx_mode { if pool_on { "+recur+pr" } else { "+recur" } } else { "" },
        lm.kn_tag(prof).unwrap_or_default(),
        tl.as_ref().map_or(String::new(), |(m, sha8)| format!(
            "+tl:{sha8}{}",
            m.boundary_k().map_or(String::new(), |k| format!("+sep:{k}"))
        )),
        if lm.uses_tri(scoring) { lm.tri_tag(prof).unwrap_or("") } else { "" },
        colloq.as_ref().map_or(String::new(), |co| format!(
            "{}colloq:{}",
            if colloq_off { "-" } else { "+" },
            &co.sha256()[..8]
        )),
        rd_tag,
        rows.len(),
    );
    Ok(())
}

fn run_lexicon_index(command: &str, args: &[String]) -> Result<(), String> {
    let usage = if command == "packimg" {
        "usage: shanjie-eval packimg build --lexicon DIR --packs DIR --out FILE".to_string()
    } else {
        format!("usage: shanjie-eval {command} build --out FILE [--lexicon DIR]")
    };
    let mut it = args.iter();
    if it.next().map(String::as_str) != Some("build") {
        return Err(usage);
    }
    let (mut out, mut dir, mut packs) = (None, None, None);
    while let Some(a) = it.next() {
        let mut val = || it.next().map(PathBuf::from).ok_or_else(|| format!("{a}: missing value"));
        match a.as_str() {
            "--out" => out = Some(val()?),
            "--lexicon" => dir = Some(val()?),
            "--packs" if command == "packimg" => packs = Some(val()?),
            _ => return Err(format!("unknown argument {a}; {usage}")),
        }
    }
    let out = out.ok_or(&usage)?;
    let dir = match dir {
        Some(dir) => dir,
        None if command == "packimg" => return Err(usage),
        None => root().join("data/lexicon"),
    };
    let image = match command {
        "packimg" => bopomola_engine::lexbin::packimg::build_image(&dir, &packs.ok_or(usage)?, &out)?,
        "engauto" => {
            if fs::canonicalize(&out).is_ok_and(|o| fs::canonicalize(dir.join("english.tsv")).is_ok_and(|s| s == o)) {
                return Err("--out must not overwrite english.tsv".into());
            }
            bopomola_engine::engauto::build_image(&dir).map_err(|e| format!("{}: {e}", dir.display()))?
        }
        "lexbin" => bopomola_engine::lexbin::build_image(&dir).map_err(|e| format!("{}: {e}", dir.display()))?,
        _ => unreachable!(),
    };
    bopomola_engine::lexbin::write_atomic(&out, &image).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("{command}: wrote {} ({} bytes)", out.display(), image.len());
    Ok(())
}

fn run_predidx(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: shanjie-eval predidx build --lexicon DIR --lm FILE --out FILE";
    let mut it = args.iter();
    if it.next().map(String::as_str) != Some("build") {
        return Err(USAGE.into());
    }
    let (mut out, mut dir, mut lm) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    while let Some(a) = it.next() {
        let mut val = || it.next().map(PathBuf::from).ok_or_else(|| format!("{a}: missing value"));
        match a.as_str() {
            "--out" => out = Some(val()?),
            "--lexicon" => dir = Some(val()?),
            "--lm" => lm = Some(val()?),
            _ => return Err(format!("unknown argument {a}; {USAGE}")),
        }
    }
    let (out, dir, lm) = (out.ok_or(USAGE)?, dir.ok_or(USAGE)?, lm.ok_or(USAGE)?);
    let image = bopomola_engine::predidx::build_image(&dir, &lm)
        .map_err(|e| format!("{} ({}): {e}", dir.display(), lm.display()))?;
    bopomola_engine::lexbin::write_atomic(&out, &image).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("predidx: wrote {} ({} bytes)", out.display(), image.len());
    Ok(())
}

fn run_lmidx(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: shanjie-eval lmidx build --lm FILE --out FILE";
    let mut it = args.iter();
    if it.next().map(String::as_str) != Some("build") {
        return Err(USAGE.into());
    }
    let (mut out, mut lm) = (None::<PathBuf>, None::<PathBuf>);
    while let Some(a) = it.next() {
        let mut val = || it.next().map(PathBuf::from).ok_or_else(|| format!("{a}: missing value"));
        match a.as_str() {
            "--out" => out = Some(val()?),
            "--lm" => lm = Some(val()?),
            _ => return Err(format!("unknown argument {a}; {USAGE}")),
        }
    }
    let (out, lm) = (out.ok_or(USAGE)?, lm.ok_or(USAGE)?);
    if fs::canonicalize(&out).is_ok_and(|o| fs::canonicalize(&lm).is_ok_and(|m| m == o)) {
        return Err("--out is the model file; give the index its own path".into());
    }
    let image = bopomola_engine::lmidx::build_image(&lm).map_err(|e| format!("{}: {e}", lm.display()))?;
    bopomola_engine::lexbin::write_atomic_checked(&out, &image, |p| bopomola_engine::lmidx::check_file(&lm, p))
        .map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("lmidx: wrote {} ({} bytes)", out.display(), image.len());
    Ok(())
}

#[derive(Clone, Copy)]
struct MatrixKey {
    key: Key,
    cat: &'static str,
    producing: bool,
}

fn shift_label(c: char) -> char {
    const PLAIN: &[u8] = b"1234567890`-=[]\\;',./";
    const SHIFT: &[u8] = b"!@#$%^&*()~_+{}|:\"<>?";
    if c.is_ascii_lowercase() {
        return c.to_ascii_uppercase();
    }
    PLAIN.iter().position(|&b| b == c as u8).map_or(c, |i| SHIFT[i] as char)
}

fn matrix_key_label(k: Key) -> String {
    match k.kind {
        KeyKind::Char => match k.modifiers {
            0 => k.ch.to_string(),
            MOD_SHIFT => format!("Shift+{}({})", k.ch, shift_label(k.ch)),
            MOD_CONTROL => format!("Ctrl+{}", k.ch),
            m if m == (MOD_CONTROL | MOD_SHIFT) => format!("Ctrl+Shift+{}({})", k.ch, shift_label(k.ch)),
            m => format!("Mod({m})+{}", k.ch),
        },
        KeyKind::Keypad => match k.modifiers {
            0 => format!("KP_{}", k.ch),
            MOD_SHIFT => format!("Shift+KP_{}", k.ch),
            m => format!("Mod({m})+KP_{}", k.ch),
        },
        KeyKind::Space => "Space".into(),
        KeyKind::Enter => if k.modifiers == MOD_SHIFT { "Shift+Enter" } else { "Enter" }.into(),
        KeyKind::Backspace => "Backspace".into(),
        KeyKind::Delete => "Delete".into(),
        KeyKind::Esc => "Esc".into(),
        KeyKind::Left => "Left".into(),
        KeyKind::Right => "Right".into(),
        KeyKind::Up => "Up".into(),
        KeyKind::Down => "Down".into(),
        KeyKind::Home => "Home".into(),
        KeyKind::End => "End".into(),
        KeyKind::Tab => if k.modifiers == MOD_SHIFT { "Shift+Tab" } else { "Tab" }.into(),
        KeyKind::PageUp => "PageUp".into(),
        KeyKind::PageDown => "PageDown".into(),
    }
}

fn is_han(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF | 0x2A700..=0x2EBEF
            | 0x30000..=0x3134F | 0x2F800..=0x2FA1F | 0x3007
    )
}

fn is_tone_key(layout: Layout, ch: char) -> bool {
    match layout {
        Layout::Standard => matches!(ch, '6' | '3' | '4' | '7'),
        Layout::Eten => matches!(ch, '2' | '3' | '4' | '1'),
        _ => false,
    }
}

fn k1_role(layout: Layout, ch: char) -> &'static str {
    if let Some((col, _)) = layout.symbol_of(ch) {
        ["initial", "medial", "final"][col.min(2)]
    } else if is_tone_key(layout, ch) {
        "tone"
    } else {
        "other"
    }
}

const MAIN_CHARS: &str = "1234567890abcdefghijklmnopqrstuvwxyz`-=[]\\;',./";

fn build_k1_keys(layout: Layout) -> Vec<Key> {
    MAIN_CHARS
        .chars()
        .filter(|&c| layout.symbol_of(c).is_some() || is_tone_key(layout, c))
        .map(|c| Key::ch(c, 0))
        .collect()
}

fn build_k2_keys() -> Vec<MatrixKey> {
    let mut out = Vec::new();
    for c in MAIN_CHARS.chars() {
        out.push(MatrixKey { key: Key::ch(c, 0), cat: "plain_char", producing: true });
    }
    for c in MAIN_CHARS.chars() {
        let cat = if c.is_ascii_alphabetic() { "shift_alpha" } else { "shift_punct" };
        out.push(MatrixKey { key: Key::ch(c, MOD_SHIFT), cat, producing: true });
    }
    for c in ['\\', ',', '.', ';', '\'', '[', ']'] {
        out.push(MatrixKey { key: Key::ch(c, MOD_CONTROL), cat: "ctrl_punct", producing: true });
    }
    for c in ['1', '/', ';', '[', ']'] {
        out.push(MatrixKey { key: Key::ch(c, MOD_CONTROL | MOD_SHIFT), cat: "ctrl_shift_punct", producing: true });
    }
    for kind in [
        KeyKind::Space,
        KeyKind::Enter,
        KeyKind::Backspace,
        KeyKind::Delete,
        KeyKind::Esc,
        KeyKind::Left,
        KeyKind::Right,
        KeyKind::Up,
        KeyKind::Down,
        KeyKind::Home,
        KeyKind::End,
        KeyKind::Tab,
    ] {
        out.push(MatrixKey { key: Key::new(kind), cat: "special", producing: false });
    }
    for kind in [KeyKind::Enter, KeyKind::Tab] {
        out.push(MatrixKey { key: Key { kind, ch: '\0', modifiers: MOD_SHIFT }, cat: "special", producing: false });
    }
    for c in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '*', '+', '-', '.', '/'] {
        out.push(MatrixKey { key: Key::keypad(c, 0), cat: "keypad", producing: true });
    }
    out.push(MatrixKey { key: Key::keypad('+', MOD_SHIFT), cat: "shift_keypad", producing: true });
    out
}

fn default_live_config(key_scheme: u32, english: bool, raw_preedit: bool) -> LiveConfig {
    LiveConfig {
        keys: KeyConfig { key_scheme, ..KeyConfig::default() },
        punct: PunctConfig { punct_layout: 0, half_punct_mask: HALF_PUNCT_DEFAULT_MASK },
        candidates: CandidateConfig {
            vertical: true,
            forward: false,
            letters: false,
            prediction: true,
            abbreviation: false,
        },
        english: EnglishConfig {
            enabled: english,
            reversal_guard: true,
            key_order: true,
            overwrite: false,
            raw_preedit,
            lower_first: false,
        },
        tolerance: ToleranceConfig { fuzzy: 0, tone3_sandhi: true },
        shuangpin: ShuangpinScheme::builtin_microsoft(),
        user_words: Default::default(),
        rerank: None,
        demote_sensitive: true,
        profile: Profile::Chat,
    }
}

fn seed_mid_state(eng: &mut Engine, layout: Layout) -> Result<String, String> {
    let keys: &[char] = match layout {
        Layout::Standard => &['j', 'i', '3'],
        Layout::Eten => &['x', 'o', '3'],
        _ => return Err("unsupported layout for mid state".into()),
    };
    let mut last = String::new();
    for &c in keys {
        let o = eng.key(Key::ch(c, 0)).map_err(|e| format!("mid seed failed: {e:?}"))?;
        if !o.commit.is_empty() {
            return Err("unexpected commit while seeding mid state".into());
        }
        last = o.preedit;
    }
    if last.is_empty() || !last.chars().any(is_han) {
        return Err(format!("mid seed produced unexpected preedit: {last:?}"));
    }
    Ok(last)
}

fn tsv_escape(s: &str) -> String {
    s.replace('\t', "\\t").replace('\r', "\\r").replace('\n', "\\n")
}

fn is_digit_alpha(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '.' | '/' | '-')
}

fn classify_1key(ms: bool, baseline: &str, mk: &MatrixKey, out1: &Output) -> Vec<&'static str> {
    let mut flags = Vec::new();
    let is_ms_backtick = ms && mk.key.kind == KeyKind::Char && mk.key.modifiers == 0 && mk.key.ch == '`';
    if baseline.is_empty() {
        if mk.producing
            && !is_ms_backtick
            && out1.handled
            && out1.commit.is_empty()
            && out1.preedit.is_empty()
            && out1.selected.is_none()
        {
            flags.push("EMPTY_SWALLOW_NOOP");
        }
    } else if !out1.handled {
        flags.push("PASSTHROUGH_WHILE_COMPOSING");
    }
    flags
}

fn classify_2key(
    layout: Layout,
    ms: bool,
    baseline: &str,
    k1: Key,
    mk2: &MatrixKey,
    out1: &Output,
    out2: &Output,
) -> Vec<&'static str> {
    let mut flags = Vec::new();
    let total = format!("{}{}{}", out1.commit, out2.commit, out2.preedit);
    let delta = total.strip_prefix(baseline).unwrap_or(&total);
    let pend1 = out1.preedit.strip_prefix(baseline).unwrap_or(&out1.preedit);
    let k2 = mk2.key;
    let k2_is_zy_or_tone = k2.kind == KeyKind::Char
        && k2.modifiers == 0
        && (layout.symbol_of(k2.ch).is_some() || is_tone_key(layout, k2.ch));
    let is_ms_backtick = ms && k2.kind == KeyKind::Char && k2.modifiers == 0 && k2.ch == '`';

    if (!out1.preedit.is_empty() || out1.selected.is_some()) && !out2.handled {
        flags.push("PASSTHROUGH_WHILE_COMPOSING");
    }
    if out2.handled
        && out2.commit.is_empty()
        && out2.preedit == out1.preedit
        && out2.cursor_utf16 == out1.cursor_utf16
        && out2.selected == out1.selected
        && mk2.producing
        && !is_ms_backtick
        && !(k2 == k1 && layout.symbol_of(k1.ch).is_some())
    {
        flags.push("SWALLOW_NOOP");
    }
    if out1.commit.is_empty()
        && !pend1.is_empty()
        && mk2.producing
        && !k2_is_zy_or_tone
        && out2.handled
        && delta != pend1
        && delta.chars().count() <= 1
        && !delta.chars().any(is_han)
    {
        flags.push(if !k1.ch.is_ascii_alphabetic() { "DROP_K1_OVERLAP" } else { "DROP_K1_ZHUYIN" });
    }
    if k1.kind == KeyKind::Char
        && k1.modifiers == 0
        && k2.kind == KeyKind::Char
        && k2.modifiers == 0
        && !k1.ch.is_ascii_alphabetic()
        && !k2.ch.is_ascii_alphabetic()
        && delta.chars().any(is_han)
    {
        flags.push(if is_digit_alpha(k1.ch) && is_digit_alpha(k2.ch) { "DIGIT_TO_HAN" } else { "SYM_TO_HAN" });
    }
    flags
}

fn parse_csv_set<T: Copy>(raw: &str, name: &str, parse: impl Fn(&str) -> Option<T>) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        out.push(parse(item).ok_or_else(|| format!("invalid {name} value: {item}"))?);
    }
    if out.is_empty() {
        return Err(format!("empty {name} list"));
    }
    Ok(out)
}

fn open_tsv_writer(path: &Option<PathBuf>, header: &str) -> Result<Option<BufWriter<fs::File>>, String> {
    let Some(p) = path else { return Ok(None) };
    if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let mut w = BufWriter::new(fs::File::create(p).map_err(|e| format!("cannot create {}: {e}", p.display()))?);
    w.write_all(header.as_bytes()).map_err(|e| format!("write error: {e}"))?;
    Ok(Some(w))
}

struct SliceResult {
    layout_name: &'static str,
    scheme_name: &'static str,
    state: &'static str,
    rows: usize,
    anoms: usize,
    counts: BTreeMap<&'static str, usize>,
    samples: BTreeMap<&'static str, Vec<String>>,
    full_lines: String,
    anom_lines: String,
}

impl SliceResult {
    fn record(
        &mut self,
        flags: &[&'static str],
        sample: impl Fn() -> String,
        line: impl FnOnce(&str) -> String,
        want_full: bool,
        want_anom: bool,
    ) {
        if !flags.is_empty() {
            self.anoms += 1;
            let mut cached: Option<String> = None;
            for &f in flags {
                *self.counts.entry(f).or_insert(0) += 1;
                let s = self.samples.entry(f).or_default();
                if s.len() < 8 {
                    s.push(cached.get_or_insert_with(&sample).clone());
                }
            }
        }
        if want_full || (want_anom && !flags.is_empty()) {
            let flags_str = flags.join(",");
            let row = line(&flags_str);
            if want_full {
                self.full_lines.push_str(&row);
            }
            if want_anom && !flags.is_empty() {
                self.anom_lines.push_str(&row);
            }
        }
        self.rows += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_slice(
    assets: &Assets,
    layout: Layout,
    scheme: u32,
    state: &'static str,
    english: bool,
    raw_preedit: bool,
    k2_list: &[MatrixKey],
    want_full: bool,
    want_anom: bool,
) -> Result<SliceResult, String> {
    let layout_name = if layout == Layout::Eten { "eten" } else { "standard" };
    let scheme_name = if scheme == 1 { "ms" } else { "mac" };
    let mut eng =
        Engine::from_assets(assets, &BuildConfig::new(layout, 0), &default_live_config(scheme, english, raw_preedit))
            .map_err(|e| format!("failed to build engine ({layout_name}/{scheme_name}): {e:?}"))?;
    let k1_list = build_k1_keys(layout);
    let mut res = SliceResult {
        layout_name,
        scheme_name,
        state,
        rows: 0,
        anoms: 0,
        counts: BTreeMap::new(),
        samples: BTreeMap::new(),
        full_lines: String::new(),
        anom_lines: String::new(),
    };

    for mk1 in k2_list {
        let _ = eng.reset(ResetMode::Discard);
        let _ = eng.set_prediction(matches!(mk1.key.kind, KeyKind::Tab | KeyKind::Down | KeyKind::Space));
        let baseline = if state == "mid" { seed_mid_state(&mut eng, layout)? } else { String::new() };
        let out1 = eng.key(mk1.key).map_err(|e| format!("1-key error: {e:?}"))?;
        let flags = classify_1key(scheme == 1, &baseline, mk1, &out1);
        let k1_lbl = matrix_key_label(mk1.key);
        let role =
            if mk1.key.kind == KeyKind::Char && mk1.key.modifiers == 0 { k1_role(layout, mk1.key.ch) } else { mk1.cat };
        res.record(
            &flags,
            || format!("{k1_lbl} -> commit={:?} preedit={:?}", out1.commit, out1.preedit),
            |fs| {
                let total = format!("{}{}", out1.commit, out1.preedit);
                format!(
                    "{layout_name}\t{scheme_name}\t{state}\t1\t{}\t{role}\t\t\t{}\t{}\t{}\t\t\t\t{}\t{fs}\n",
                    tsv_escape(&k1_lbl),
                    u8::from(out1.handled),
                    tsv_escape(&out1.commit),
                    tsv_escape(&out1.preedit),
                    tsv_escape(&total),
                )
            },
            want_full,
            want_anom,
        );
    }

    for &k1 in &k1_list {
        let k1_lbl = matrix_key_label(k1);
        let role = k1_role(layout, k1.ch);
        for mk2 in k2_list {
            let _ = eng.reset(ResetMode::Discard);
            let _ = eng.set_prediction(false);
            let baseline = if state == "mid" { seed_mid_state(&mut eng, layout)? } else { String::new() };
            if matches!(mk2.key.kind, KeyKind::Tab | KeyKind::Down | KeyKind::Space) {
                let _ = eng.set_prediction(true);
            }
            let out1 = eng.key(k1).map_err(|e| format!("k1 error: {e:?}"))?;
            let out2 = eng.key(mk2.key).map_err(|e| format!("k2 error: {e:?}"))?;
            let flags = classify_2key(layout, scheme == 1, &baseline, k1, mk2, &out1, &out2);
            let k2_lbl = matrix_key_label(mk2.key);
            res.record(
                &flags,
                || {
                    format!(
                        "{k1_lbl} + {k2_lbl} -> p1={:?} => c2={:?} p2={:?}",
                        out1.preedit, out2.commit, out2.preedit
                    )
                },
                |fs| {
                    let total = format!("{}{}{}", out1.commit, out2.commit, out2.preedit);
                    format!(
                        "{layout_name}\t{scheme_name}\t{state}\t2\t{}\t{role}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{fs}\n",
                        tsv_escape(&k1_lbl),
                        tsv_escape(&k2_lbl),
                        mk2.cat,
                        u8::from(out1.handled),
                        tsv_escape(&out1.commit),
                        tsv_escape(&out1.preedit),
                        u8::from(out2.handled),
                        tsv_escape(&out2.commit),
                        tsv_escape(&out2.preedit),
                        tsv_escape(&total),
                    )
                },
                want_full,
                want_anom,
            );
        }
    }

    Ok(res)
}

fn run_keymatrix(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: shanjie-eval keymatrix [--data DIR] [--layout standard,eten] [--scheme ms,mac] [--state empty,mid] [--english on|off] [--raw-preedit on|off] [--out FILE] [--anomalies FILE]";
    const HEADER: &str = "layout\tscheme\tstate\tarity\tk1\tk1_role\tk2\tk2_cat\thandled1\tcommit1\tpreedit1\thandled2\tcommit2\tpreedit2\ttotal_text\tflags\n";
    let d = root().join("dist");
    let mut data_dir =
        if d.join("data/lexicon").is_dir() && d.join("data/lm/bigram.sjlm").is_file() { d } else { root() };
    let mut layouts = vec![Layout::Standard, Layout::Eten];
    let mut schemes = vec![1u32, 0u32];
    let mut states = vec!["empty", "mid"];
    let mut english = true;
    let mut raw_preedit = false;
    let mut out_path: Option<PathBuf> = None;
    let mut anom_path: Option<PathBuf> = None;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("{a}: missing value"));
        match a.as_str() {
            "--data" => data_dir = PathBuf::from(val()?),
            "--layout" => {
                layouts = parse_csv_set(&val()?, "--layout", |s| match s {
                    "standard" => Some(Layout::Standard),
                    "eten" => Some(Layout::Eten),
                    _ => None,
                })?;
            }
            "--scheme" => {
                schemes = parse_csv_set(&val()?, "--scheme", |s| match s {
                    "ms" => Some(1),
                    "mac" => Some(0),
                    _ => None,
                })?;
            }
            "--state" => {
                states = parse_csv_set(&val()?, "--state", |s| match s {
                    "empty" => Some("empty"),
                    "mid" => Some("mid"),
                    _ => None,
                })?;
            }
            "--english" => {
                english = match val()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("invalid --english value: {other}")),
                };
            }
            "--raw-preedit" => {
                raw_preedit = match val()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("invalid --raw-preedit value: {other}")),
                };
            }
            "--out" => out_path = Some(PathBuf::from(val()?)),
            "--anomalies" => anom_path = Some(PathBuf::from(val()?)),
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {a}; {USAGE}")),
        }
    }

    let assets = Assets::load(&data_dir, AssetMode::SpeedFirst)
        .map_err(|e| format!("failed to load assets from {}: {e:?}", data_dir.display()))?;
    let mut full_writer = open_tsv_writer(&out_path, HEADER)?;
    let mut anom_writer = open_tsv_writer(&anom_path, HEADER)?;
    let k2_list = build_k2_keys();
    let (want_full, want_anom) = (full_writer.is_some(), anom_writer.is_some());

    let mut jobs = Vec::new();
    for &layout in &layouts {
        for &scheme in &schemes {
            for &state in &states {
                jobs.push((layout, scheme, state));
            }
        }
    }

    let results: Vec<Result<SliceResult, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|(layout, scheme, state)| {
                let assets_ref = assets.as_ref();
                let k2_ref = k2_list.as_slice();
                scope.spawn(move || {
                    eval_slice(assets_ref, layout, scheme, state, english, raw_preedit, k2_ref, want_full, want_anom)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into()))).collect()
    });

    let (mut total_rows, mut total_anoms) = (0usize, 0usize);
    for res in results {
        let r = res?;
        total_rows += r.rows;
        total_anoms += r.anoms;
        if let Some(w) = full_writer.as_mut() {
            w.write_all(r.full_lines.as_bytes()).map_err(|e| format!("write error: {e}"))?;
        }
        if let Some(w) = anom_writer.as_mut() {
            w.write_all(r.anom_lines.as_bytes()).map_err(|e| format!("write error: {e}"))?;
        }
        println!("== {} / {} / {} (rows={}) ==", r.layout_name, r.scheme_name, r.state, r.rows);
        if r.counts.is_empty() {
            println!("  (no flagged edge cases)");
        } else {
            for (flag, n) in &r.counts {
                println!("  {flag}: {n}");
                if let Some(ex) = r.samples.get(flag) {
                    for e in ex {
                        println!("    - {e}");
                    }
                }
            }
        }
    }

    if let Some(mut w) = full_writer {
        w.flush().map_err(|e| format!("flush error: {e}"))?;
    }
    if let Some(mut w) = anom_writer {
        w.flush().map_err(|e| format!("flush error: {e}"))?;
    }
    println!(
        "Total rows: {total_rows}, flagged rows: {total_anoms}{}{}",
        out_path.as_ref().map_or(String::new(), |p| format!(", matrix={}", p.display())),
        anom_path.as_ref().map_or(String::new(), |p| format!(", anomalies={}", p.display())),
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    match all.first().map(String::as_str) {
        Some(command @ ("lexbin" | "engauto" | "packimg")) => run_lexicon_index(command, &all[1..]),
        Some("predidx") => run_predidx(&all[1..]),
        Some("lmidx") => run_lmidx(&all[1..]),
        Some("keymatrix") => run_keymatrix(&all[1..]),
        _ if all.iter().any(|a| a == "--lm") => run_lm(&all),
        _ => Err(
            "usage: shanjie-eval (lexbin|engauto|packimg|predidx|lmidx) build ... | shanjie-eval keymatrix ... | shanjie-eval --lm FILE --profile chat|formal --dev N [--rowstats FILE]"
                .into(),
        ),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
