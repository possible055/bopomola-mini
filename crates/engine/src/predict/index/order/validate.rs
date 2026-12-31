// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predidx/order.rs (Apache-2.0) for Mini.
use super::{
    At, Bits, CHAR_START, E, ELEM, Ent, FC_LIST, FC_OFF, Found, LEN_MOST, MAX_U16, MULTI, MULTI_OFF, N_SEC, Ordering,
    PrefixTabHead, R, REC, RX, Rec, Resident, S2, SUM_CLS, SUM_HEAD, SUM_OFF, Scale, Sections, Several, Sids, Src, UB,
    UB_BLOCK, WORD_AT, ancestors, le16, le32, le64, s2_of, sums,
};

fn check_offsets(off: &[u32], n: usize, end: usize, bad: E) -> R<()> {
    if off.len() != n + 1 || off[0] != 0 || off[n] as usize != end || off.windows(2).any(|w| w[0] > w[1]) {
        return Err(bad);
    }
    Ok(())
}

pub(crate) fn check(b: &[u8], at: &[(usize, usize); N_SEC], scale: [Scale; 2], src: &Src<'_>) -> R<Resident> {
    let sec = |i: usize| &b[at[i].0..at[i].0 + at[i].1];
    let u32s = |i: usize| -> Box<[u32]> { sec(i).as_chunks::<4>().0.iter().map(|x| u32::from_le_bytes(*x)).collect() };
    let u32_at = |s: &[u8], i: usize| le32(s, 4 * i);
    let (n, nw, v) = (src.ents.len(), src.base.core_word_count(), src.lm.vocab_len());
    let sids = Sids::new(src.syls)?;
    let count = |i: usize| at[i].1 / ELEM[i];
    if [(REC, v), (WORD_AT, nw), (RX, n), (UB, n), (S2, n)].iter().any(|&(i, want)| count(i) != want) {
        return Err(E::OrderLen);
    }
    if scale.iter().any(|s| !s.lo.is_finite() || !s.step.is_finite() || s.step <= 0.0) {
        return Err(E::BoundScale);
    }
    // The first characters: the groups tile the ids from 2 up. The model's words are strictly ascending by bytes (`Lm::parse`), so a group whose
    // first and last word start with one character holds nothing else.
    let char_start = u32s(CHAR_START);
    let (groups, ascending) = (char_start.len().wrapping_sub(1), char_start.windows(2).all(|w| w[0] < w[1]));
    if char_start.first() != Some(&2)
        || char_start.last().map(|&z| z as usize) != Some(v.max(2))
        || !ascending
        || groups > MAX_U16
    {
        return Err(E::CharStart);
    }
    let (mut group_of, mut before) = (vec![0u16; v], None);
    for (g, w) in char_start.windows(2).enumerate() {
        let c = src.sv.first_char(w[0] as usize);
        if before == Some(c) || src.sv.first_char(w[1] as usize - 1) != c {
            return Err(E::CharStart);
        }
        before = Some(c);
        group_of[w[0] as usize..w[1] as usize].fill(g as u16);
    }

    // The reading order: strictly ascending by (syllables, position), as many as there are entries, so every entry once.
    let (rx, s2) = (sec(RX), sec(S2));
    let mut chars = Bits::new(sids.len(), groups);
    let mut sid_at = vec![u32::MAX; sids.len() + 1];
    let (mut last, mut seq, mut seq_before) = (None::<(u32, u32)>, Vec::new(), Vec::new());
    for i in 0..n {
        let pos = u32_at(rx, i);
        if pos as usize >= n {
            return Err(E::OrderRange);
        }
        let e = src.ents.get(pos as usize);
        let mut same = last.is_some_and(|(rd, _)| rd == e.rd);
        if !same {
            std::mem::swap(&mut seq, &mut seq_before);
            src.seq(&sids, e.rd, &mut seq);
            same = last.is_some()
                && match seq_before.cmp(&seq) {
                    Ordering::Less => false,
                    Ordering::Equal => true,
                    Ordering::Greater => return Err(E::ReadingOrder),
                };
        }
        if same && last.is_some_and(|(_, p)| p >= pos) {
            return Err(E::ReadingOrder);
        }
        last = Some((e.rd, pos));
        if le16(s2, 2 * i) != s2_of(seq.get(1).copied(), e.wlen) {
            return Err(E::SecondSyllable);
        }
        let s = seq[0] as usize;
        if sid_at[s] == u32::MAX {
            sid_at[s] = i as u32;
        }
        if e.wid != u32::MAX {
            chars.set(s, group_of[e.wid as usize] as usize);
        }
    }
    drop(group_of);
    let used: Vec<bool> = sid_at.iter().map(|&a| a != u32::MAX).collect();
    let prefixes = sids.prefixes(|s| used[s]);
    sid_at[sids.len()] = n as u32;
    (0..sids.len()).rev().for_each(|s| sid_at[s] = sid_at[s].min(sid_at[s + 1]));

    check_words(&sec, src)?;

    // The groups' first characters: exactly those of the entries.
    let ng = prefixes.len() + sids.len();
    let (fc_off, fc_list) =
        (u32s(FC_OFF), sec(FC_LIST).as_chunks::<2>().0.iter().map(|x| u16::from_le_bytes(*x)).collect::<Box<[u16]>>());
    check_offsets(&fc_off, ng, fc_list.len(), E::FirstChars)?;
    for g in 0..ng {
        let of =
            if g < prefixes.len() { sids.starting(&prefixes[g]) } else { g - prefixes.len()..g - prefixes.len() + 1 };
        if !chars.union(of).eq(fc_list[fc_off[g] as usize..fc_off[g + 1] as usize].iter().copied()) {
            return Err(E::FirstChars);
        }
    }
    // The sums: their shape, and numbers.
    let (heads, off, classes) = (sec(SUM_HEAD).as_chunks::<56>().0, u32s(SUM_OFF), sec(SUM_CLS).as_chunks::<10>().0);
    check_offsets(&off, ng, classes.len(), E::SumOffsets)?;
    if heads.len() != ng {
        return Err(E::SumOffsets);
    }
    let class = |c: &[u8; 10]| (le16(c, 0), f64::from_bits(le64(c, 2)));
    let ascending = |c: &[[u8; 10]]| {
        c.windows(2).all(|w| class(&w[0]).0 < class(&w[1]).0)
            && c.last().is_none_or(|x| (class(x).0 as usize) < src.lm.class_slots())
    };
    if !(0..ng).all(|g| ascending(&classes[off[g] as usize..off[g + 1] as usize])) {
        return Err(E::SumClass);
    }
    if !heads.iter().all(|h| PrefixTabHead::from_le(h).is_sound(n)) || !classes.iter().all(|c| class(c).1.is_finite()) {
        return Err(E::SumValue);
    }
    let codes = sec(UB).as_chunks::<4>().0;
    let ub_most = codes
        .chunks(UB_BLOCK)
        .map(|c| c.iter().fold([0; 2], |m: [u16; 2], q| [m[0].max(le16(q, 0)), m[1].max(le16(q, 2))]))
        .collect();
    Ok(Resident { sids, sid_at: sid_at.into_boxed_slice(), prefixes, fc_off, fc_list, char_start, ub_most, scale })
}

fn check_words<'b>(sec: &impl Fn(usize) -> &'b [u8], src: &Src<'_>) -> R<()> {
    let (n, nw, v) = (src.ents.len(), src.base.core_word_count(), src.lm.vocab_len());
    let (rec, word_at, rx, multi) =
        (sec(REC).as_chunks::<{ ELEM[REC] }>().0, sec(WORD_AT), sec(RX), sec(MULTI).as_chunks::<{ ELEM[MULTI] }>().0);
    let off: Vec<u32> = sec(MULTI_OFF).as_chunks::<4>().0.iter().map(|x| u32::from_le_bytes(*x)).collect();
    if off.is_empty() {
        return Err(E::WordLists);
    }
    check_offsets(&off, off.len() - 1, multi.len(), E::WordLists)?;
    // The entry at `place`, when it is one of the word `wix` whose length is `at`'s.
    let entry = |place: u32, wix: usize, at: At| -> R<(u32, Ent)> {
        if place as usize >= n {
            return Err(E::WordAt);
        }
        let pos = le32(rx, 4 * place as usize);
        let e = src.ents.get(pos as usize);
        if e.wix as usize != wix || e.wlen.min(LEN_MOST) != at.len() {
            return Err(E::WordAt);
        }
        Ok((pos, e))
    };
    let scored = |lp: f64, e: &Ent| lp.to_bits() == e.lp.to_bits();
    let (mut lists, mut entries, mut with_id) = (0usize, 0usize, 0usize);
    for wix in 0..nw {
        let at = At(le32(word_at, 4 * wix));
        let e = match at.find() {
            Found::None => continue,
            Found::One(place) => {
                entries += 1;
                entry(place, wix, at)?.1
            }
            Found::Several(k) => {
                // The lists are numbered in the order of the words, none left out.
                if k as usize != lists || lists + 1 >= off.len() {
                    return Err(E::WordLists);
                }
                let list = &multi[off[lists] as usize..off[lists + 1] as usize];
                lists += 1;
                entries += list.len();
                let mut best = None::<(u32, Ent)>;
                let mut last = None;
                for x in list {
                    let (place, lp) = (le32(x, 0), f64::from_bits(le64(x, 4)));
                    let (pos, e) = entry(place, wix, at)?;
                    if last.is_some_and(|p| p >= pos) {
                        return Err(E::WordLists);
                    }
                    if !scored(lp, &e) {
                        return Err(E::EntryScore);
                    }
                    last = Some(pos);
                    best.get_or_insert((pos, e));
                }
                match best {
                    Some((_, e)) if list.len() > 1 => e,
                    _ => return Err(E::WordLists),
                }
            }
        };
        if e.wid != u32::MAX {
            let r = Rec::from_le(&rec[e.wid as usize]);
            if r.at != at {
                return Err(E::RecordAt);
            }
            if if matches!(at.find(), Found::One(_)) { !scored(r.lp, &e) } else { r.lp.to_bits() != 0 } {
                return Err(E::EntryScore);
            }
            with_id += 1;
        }
    }
    if entries != n || lists + 1 != off.len() {
        return Err(E::WordLists);
    }
    let mut named = 0;
    for (id, r) in rec.iter().enumerate().take(v) {
        let r = Rec::from_le(r);
        if !r.side.same_bits(&src.sv.side_fields(id as u32)) {
            return Err(E::RecordSide);
        }
        match r.at {
            At::NONE if r.lp.to_bits() != 0 => return Err(E::EntryScore),
            At::NONE => {}
            _ => named += 1,
        }
    }
    // Every word of the lexicon with an id has its record above; a record more names a word the lexicon does not have.
    if named != with_id { Err(E::RecordAt) } else { Ok(()) }
}

pub(crate) fn check_derived(s: &Sections, res: &Resident, src: &Src<'_>) -> R<()> {
    let sec = |i: usize| &s.bytes[s.at[i].0..s.at[i].0 + s.at[i].1];
    let word = |w: Option<u32>, lp: f64| (src.lm.unigram_back_both(w, lp), src.lm.class_emit(w));
    let pc_most = src.sv.class_most();
    let n = src.ents.len();
    let mut first_sid = vec![0u16; n];
    for sid in 0..res.sids.len() {
        for i in res.sid_at[sid]..res.sid_at[sid + 1] {
            first_sid[le32(sec(RX), 4 * i as usize) as usize] = sid as u16;
        }
    }
    for i in 0..n {
        let e = src.ents.get(le32(sec(RX), 4 * i) as usize);
        let (pb, class) = word((e.wid != u32::MAX).then_some(e.wid), e.lp);
        let most = src.lm.unseen_most_of(pb, class, e.lp, &pc_most);
        for (k, u) in most.into_iter().enumerate() {
            let q = le16(sec(UB), 4 * i + 2 * k);
            if res.scale[k].value(q) < u || res.scale[k].code(u) != q {
                return Err(E::BoundValue);
            }
        }
    }
    let used = |sid: usize| res.sid_at[sid] < res.sid_at[sid + 1];
    let anc = ancestors(&res.sids, &res.prefixes, used);
    let (heads, classes) =
        sums(src, &first_sid, &anc, res.prefixes.len(), &Several::new(src.ents, src.base.core_word_count()), word);
    let (heads, classes): (Vec<u8>, Vec<u8>) = (
        heads.iter().flat_map(|h| h.to_le()).collect(),
        classes
            .iter()
            .flatten()
            .flat_map(|&(cw, x)| cw.to_le_bytes().into_iter().chain(x.to_bits().to_le_bytes()))
            .collect(),
    );
    if heads != sec(SUM_HEAD) || classes != sec(SUM_CLS) { Err(E::SumValue) } else { Ok(()) }
}
