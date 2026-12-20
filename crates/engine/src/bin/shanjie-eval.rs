use bopomola_engine::colloquial::{self, Colloquial};
use bopomola_engine::engine::{
    capping_overlay_detailed, load_curated_mask, load_lexicon_extra_mode, load_reading_decode, load_word_boosts,
    AssetMode, LoadError, LoadSource,
};
use bopomola_engine::eval::{sha256_hex, Lenient};
use bopomola_engine::learn::{context_key, SENTINEL};
use bopomola_engine::lm::{
    decode_from_fuzzy_scored, history, pool_order, rerank_pool, CappedLexicon, Demote, Lm, Profile, RecurGrams,
    WORD_BOOST,
};
use bopomola_engine::tinylm::{broken_curated_counts, manual_mask, RerankLevel, TinyLm, TinyLmError, TOPK};
use bopomola_engine::{Syls, BEAM_S1};
use std::fs;
use std::io::Write;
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
    eprintln!("asset_mode: {}", if asset_mode == AssetMode::SpeedFirst { "speed" } else { "memory" });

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
    let wb = load_word_boosts(&dir, None, true, None).map_err(|e| fmt_load_error(e, &dir))?.1;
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
            let masked0 = manual_mask(&used, &top0, lex.manual());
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
            let broken = broken_curated_counts(&words, |w| capped.is_curated(w));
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

fn run_lexbin(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: shanjie-eval lexbin build --out FILE [--lexicon DIR]";
    let mut it = args.iter();
    if it.next().map(String::as_str) != Some("build") {
        return Err(USAGE.into());
    }
    let (mut out, mut dir) = (None::<PathBuf>, root().join("data/lexicon"));
    while let Some(a) = it.next() {
        let mut val = || it.next().map(PathBuf::from).ok_or_else(|| format!("{a}: missing value"));
        match a.as_str() {
            "--out" => out = Some(val()?),
            "--lexicon" => dir = val()?,
            _ => return Err(format!("unknown argument {a}; {USAGE}")),
        }
    }
    let out = out.ok_or(USAGE)?;
    let image = bopomola_engine::lexbin::build_image(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    bopomola_engine::lexbin::write_atomic(&out, &image).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("lexbin: wrote {} ({} bytes)", out.display(), image.len());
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

fn run() -> Result<(), String> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    match all.first().map(String::as_str) {
        Some("lexbin") => run_lexbin(&all[1..]),
        Some("predidx") => run_predidx(&all[1..]),
        Some("lmidx") => run_lmidx(&all[1..]),
        _ if all.iter().any(|a| a == "--lm") => run_lm(&all),
        _ => Err(
            "usage: shanjie-eval (lexbin|predidx|lmidx) build ... | shanjie-eval --lm FILE --profile chat|formal --dev N [--rowstats FILE]"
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
