use super::reading::test_support::{built, try_built};
use super::reading::*;
use crate::Lexicon;
use std::collections::HashMap;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} vs {b}");
}

fn mk(base: &str) -> (Lexicon, ReadingDecode) {
    built(base, None, "")
}

/// 甲 has three readings (a -1.0 twice over, b -3.0, c -9.0: the duplicate row a -5.0 loses to a -1.0), 乙 ties under a and b, 丁 has one reading,
/// and 甲甲 is a two-character word whose characters would score -2 each if they were counted.
const LEX: &str = "a 甲 -1.0\nb 甲 -3.0\nc 甲 -9.0\na 甲 -5.0\na 乙 -2.0\nb 乙 -2.0\nd 丁 -7.0\na-a 甲甲 -5.0\n";

/// A single-character word is scored against its own best reading (the largest over its rows, duplicates included); a tie with the best
/// or the only reading is 0; a rare reading is penalised, a missing pair is `None` and adds 0.
#[test]
fn a_rare_reading_is_penalised_against_the_words_best() {
    let (lex, rd) = mk(LEX);
    close(rd.logp(&lex, "b", "甲").unwrap(), -2.0);
    close(rd.logp(&lex, "a", "甲").unwrap(), 0.0);
    close(rd.logp(&lex, "b", "乙").unwrap(), 0.0);
    close(rd.logp(&lex, "d", "丁").unwrap(), 0.0);
    assert!(rd.logp(&lex, "z", "甲").is_none() && rd.logp(&lex, "a", "戊").is_none());
    close(rd.term(&lex, "b", "甲"), LAMBDA * -2.0);
    close(rd.term(&lex, "z", "甲"), 0.0);
    close(rd.term(&lex, "a", "甲"), 0.0);
}

/// A one-syllable entry whose word has two characters is not a character's reading: the term is 0 whatever the lexicon scores it.
#[test]
fn a_multi_character_word_gets_no_term() {
    // the base file drops such a row; an overlay row (pack, learned word) can carry one
    let base = "a 甲 -1.0\nb 甲 -3.0\n";
    let (lex, rd) = built(base, Some("b\t甲乙\t-9.0\tx\n"), "");
    close(rd.term(&lex, "b", "甲"), LAMBDA * -2.0);
    assert!(rd.logp(&lex, "b", "甲乙").is_some());
    close(rd.term(&lex, "b", "甲乙"), 0.0);
}

/// The term is clipped at -CAP before it is weighted (-8 becomes -4, so -8.0 with LAMBDA 2).
#[test]
fn the_term_is_clipped_at_cap() {
    assert_eq!((LAMBDA, CAP), (2.0, 4.0));
    let (lex, rd) = mk(LEX);
    close(rd.logp(&lex, "c", "甲").unwrap(), -8.0);
    close(rd.term(&lex, "c", "甲"), -LAMBDA * CAP);
}

/// The three sandhi readings cost 0 where the rule would charge them; the same character's other readings and other characters do not.
#[test]
fn sandhi_readings_are_free() {
    let (lex, rd) = mk("ㄧ 一 -1.0\nㄧˊ 一 -5.0\nㄧˋ 一 -4.0\nㄧㄠ 一 -9.0\nㄅㄨˋ 不 -1.0\nㄅㄨˊ 不 -1.0\nㄅㄨ 不 -5.0\nㄧˊ 乙 -5.0\nㄧ 乙 -1.0\n");
    close(rd.logp(&lex, "ㄧˊ", "一").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄧˋ", "一").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄅㄨˊ", "不").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄅㄨ", "不").unwrap(), -4.0);
    close(rd.logp(&lex, "ㄧㄠ", "一").unwrap(), -8.0);
    close(rd.logp(&lex, "ㄧˊ", "乙").unwrap(), -4.0);
}

/// The mc value of a floor pair: 長 has a count reading a (-1.0) and two floor readings, b and c. The base word 長長 reads b then a (its repeated
/// row counts once, at the larger score -2.0), so M(b) = 10^-6.8 + 10^-2.0, M(a) = 10^-1.0 + 10^-2.0, M(c) = 10^-6.8, and each reading's value is
/// `log10 M - max log10 M`, not capped (only the term's `CAP` clips it). A floor character whose only reading is the floor one is its own best (0).
#[test]
fn floor_pairs_take_the_mc_value() {
    let base =
        "a 長 -1.0\nb 長 -6.8\nc 長 -6.8\nb-a 長長 -3.0\nb-a 長長 -2.0\nd 短 -6.8\nd-a 短短 -2.0\n_x _y 0\n# c\n";
    let (lex, rd) = mk(base);
    let best = (10f64.powf(-1.0) + 10f64.powf(-2.0)).log10();
    let want = (10f64.powf(-6.8) + 10f64.powf(-2.0)).log10() - best;
    close(rd.logp(&lex, "b", "長").unwrap(), want);
    close(rd.term(&lex, "b", "長"), LAMBDA * want.max(-CAP));
    close(rd.logp(&lex, "a", "長").unwrap(), 0.0);
    // c is a floor reading no multi-character word reads: its own mass against the best
    close(rd.logp(&lex, "c", "長").unwrap(), (10f64.powf(-6.8)).log10() - best);
    close(rd.term(&lex, "c", "長"), -LAMBDA * CAP);
    // 短's only reading is the floor one: its best reading is itself
    close(rd.logp(&lex, "d", "短").unwrap(), 0.0);
    // with no multi-character word at all the pair costs its lexicon difference
    let (lex, rd) = mk("a 長 -1.0\nb 長 -6.8\n");
    close(rd.logp(&lex, "b", "長").unwrap(), (10f64.powf(-6.8)).log10() - (10f64.powf(-1.0)).log10());
}

/// OS-REV-1: the comparison's term clips a floor pair's mc value at -AUTO_FLOOR_CAP where it is read, before the syllable normalisation.
#[test]
fn the_comparison_reads_floor_values_clipped_before_the_norm() {
    assert_eq!(AUTO_FLOOR_CAP, 1.5);
    // (a) no k on the syllable: c 長 is a floor pair no multi-character word reads, about -5.79 against the best; term clips at -CAP,
    // the comparison at -AUTO_FLOOR_CAP
    let base =
        "a 長 -1.0\nb 長 -6.8\nc 長 -6.8\nb-a 長長 -3.0\nb-a 長長 -2.0\nd 短 -6.8\nd-a 短短 -2.0\n_x _y 0\n# c\n";
    let (lex, rd) = mk(base);
    close(rd.term(&lex, "c", "長"), -LAMBDA * CAP);
    close(rd.term_for_auto(&lex, "c", "長"), -LAMBDA * AUTO_FLOOR_CAP);
    // b 長 is a floor pair above the clip: both read the same value
    close(rd.term_for_auto(&lex, "b", "長"), rd.term(&lex, "b", "長"));
    // (b) a floor pair on a syllable with k < 0: under b, 乙 is counted at -2 against its best and 長 is a floor pair whose mc is about -5.8,
    // so k(b) = -2; term = LAMBDA * max(min(0, mc - k), -CAP), the comparison min(0, max(mc, -1.5) - k) = 0 (clipping the final value would give -3.0)
    let base = "a 長 -1.0\nb 長 -6.8\nb-a 長乙 -9.0\na 乙 -1.0\nb 乙 -3.0\nc 丙 -7.9\nd 丁 -7.9\ne 戊 -7.9\n";
    let (lex, rd) = mk(base);
    let mc = (10f64.powf(-6.8) + 10f64.powf(-9.0)).log10() - (-1.0);
    let k: f64 = -2.0;
    close(rd.logp(&lex, "b", "乙").unwrap(), (-2.0 - k).min(0.0));
    close(rd.term(&lex, "b", "長"), LAMBDA * (mc - k).clamp(-CAP, 0.0));
    close(rd.term_for_auto(&lex, "b", "長"), LAMBDA * (mc.max(-AUTO_FLOOR_CAP) - k).min(0.0));
    close(rd.term_for_auto(&lex, "b", "長"), 0.0);
    // (c) everything that is not a floor pair reads the same: a rare counted reading, a sandhi reading, an exempt pair, a multi-character word
    let (lex, rd) = mk(LEX);
    for (syl, w) in [("b", "甲"), ("c", "甲"), ("a", "甲"), ("a", "甲甲"), ("z", "甲")] {
        assert_eq!(
            rd.term_for_auto(&lex, syl, w),
            rd.term(&lex, syl, w),
            "term_for_auto differs from term on a pair that is not a floor pair"
        );
    }
    let (lex, rd) = mk("ㄧ 一 -1.0\nㄧˊ 一 -6.8\nㄧˋ 一 -6.8\nㄧ-a 一丙 -2.0\na 丙 -1.0\n");
    assert_eq!(rd.term_for_auto(&lex, "ㄧˊ", "一"), rd.term(&lex, "ㄧˊ", "一"));
    let (lex, rd) = built(LEX, None, "b\t甲\n");
    assert_eq!(rd.term_for_auto(&lex, "b", "甲"), 0.0);
}

/// Scores so low that every 10^s underflows to 0 still give a finite floor value (the masses are summed shifted by their largest score), and the
/// table `dump_table` writes loads again: no_count is -400 (three pairs share it), so b 甲 is a floor pair at -400 - (-399).
#[test]
fn a_floor_value_stays_finite_when_the_masses_underflow() {
    let (lex, rd) = mk("a 甲 -399\nb 甲 -400\nc 乙 -400\nd 丙 -400\n");
    close(rd.logp(&lex, "b", "甲").unwrap(), -1.0);
    close(rd.logp(&lex, "a", "甲").unwrap(), 0.0);
    let dump = rd.dump_table(&lex);
    let back = mk("a 甲 -399\nb 甲 -400\nc 乙 -400\nd 丙 -400\n")
        .1
        .with_table(&lex, &dump)
        .unwrap_or_else(|_| panic!("the dump does not load back"));
    close(back.logp(&lex, "b", "甲").unwrap(), -1.0);
    // with multi-character masses that underflow too (甲甲 reads b then a, 甲乙 reads b twice for 甲 once): M(b) = 3·10^-400, M(a) = 1.1·10^-399
    let (lex, rd) = mk("a 甲 -399\nb 甲 -400\nc 乙 -400\nd 丙 -400\nb-a 甲甲 -400\nb-b 甲乙 -400\n");
    close(rd.logp(&lex, "b", "甲").unwrap(), 3f64.log10() - 1.0 - 1.1f64.log10());
    // finite extremes whose difference overflows: the value saturates at f64::MIN and the dump still loads
    let base = "a 甲 1e308\nb 甲 -1e308\nc 乙 -1e308\nd 丙 -1e308\n";
    let (lex, rd) = mk(base);
    assert_eq!(rd.logp(&lex, "b", "甲").unwrap(), f64::MIN);
    let back =
        mk(base).1.with_table(&lex, &rd.dump_table(&lex)).unwrap_or_else(|_| panic!("the dump does not load back"));
    assert_eq!(back.logp(&lex, "b", "甲").unwrap(), f64::MIN);
    // a multi-character mass that overflows to inf (score 400) puts 甲 into with_mass: every value of the full build stays finite and reloads
    let base = "a 甲 0\nb 甲 -6.8\nb-b 甲甲 400\n";
    let (lex, rd) = mk(base);
    let dump = rd.dump_table(&lex);
    let bad = dump
        .lines()
        .filter(|l| !l.rsplit('\t').next().and_then(|t| t.parse::<f64>().ok()).is_some_and(f64::is_finite))
        .count();
    assert_eq!(bad, 0, "dump values that are not finite numbers");
    assert!(mk(base).1.with_table(&lex, &dump).is_ok(), "the dump does not load back");
    // the reading with the overflowing mass (b) is the most attested one: it is not penalised, and not below a
    assert_eq!(rd.logp(&lex, "b", "甲").unwrap(), 0.0);
    assert!(rd.logp(&lex, "b", "甲").unwrap() >= rd.logp(&lex, "a", "甲").unwrap(), "reading order mismatch");
}

/// A `SANDHI` reading that sits at `LEX_FLOOR` or `no_count` still costs 0: `SANDHI` overrides `floor_mc`.
#[test]
fn sandhi_at_floor_stays_zero() {
    let base = "ㄧ 一 -1.0\nㄧˊ 一 -6.8\nㄧˋ 一 -6.8\nㄅㄨˋ 不 -1.0\nㄅㄨˊ 不 -7.9\n\
            a 丙 -7.9\nb 丁 -7.9\nc 戊 -7.9\n\
            ㄧ-a 一丙 -2.0\nㄧˋ-a 一丙 -4.0\nㄅㄨˋ-a 不丙 -2.0\n";
    let (lex, rd) = mk(base);
    close(rd.logp(&lex, "ㄧˊ", "一").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄧˋ", "一").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄅㄨˊ", "不").unwrap(), 0.0);
    close(rd.term(&lex, "ㄧˊ", "一"), 0.0);
    close(rd.term(&lex, "ㄧˋ", "一"), 0.0);
    close(rd.term(&lex, "ㄅㄨˊ", "不"), 0.0);
}

/// An uncounted secondary reading at `no_count` (< `LEX_FLOOR`) uses `floor_mc`, while a character whose every
/// reading sits at `no_count` stays tied at 0 so `with_mass` settles it as before, and a rare counted character with
/// `no_count < best < LEX_FLOOR` never gets inverted below its uncounted secondary reading.
#[test]
fn no_count_secondary_uses_floor_mc_while_uncounted_char_keeps_mass() {
    // no_count = -7.9 (shared by 6 pairs, below LEX_FLOOR = -6.8).
    // 哇 has counted primary ㄨㄚ (-2.0), uncounted secondary ㄨㄚ˙ (-7.9, multi-char mass 10^-2.5), and uncounted ㄨㄛ (-7.9, no multi-char word).
    // 莎 has ALL readings at -7.9 (different bodies ㄕㄚ / ㄙㄨㄛ): stays tied at 0 before with_mass, then settled by with_mass.
    // 丁 has rare counted primary d (-7.3, between no_count and LEX_FLOOR) and uncounted secondary e (-7.9, no multi-char word): e stays at -0.6 < 0.0.
    let base = "ㄨㄚ 哇 -2.0\nㄨㄚ˙ 哇 -7.9\nㄨㄛ 哇 -7.9\n\
            ㄕㄚ 莎 -7.9\nㄙㄨㄛ 莎 -7.9\n\
            d 丁 -7.3\ne 丁 -7.9\n\
            a 丙 -7.9\n\
            ㄨㄚ-a 哇丙 -2.0\nㄨㄚ˙-a 哇丙 -2.5\n\
            ㄕㄚ-a 莎丙 -2.0\nㄙㄨㄛ-a 莎丙 -5.0\n";
    let lex = Lexicon::parse(base).unwrap();
    let before_mass = ReadingDecode::new(&lex, base);
    let best_wa = (10f64.powf(-2.0) + 10f64.powf(-2.0)).log10();
    let want_wa_dot = (10f64.powf(-7.9) + 10f64.powf(-2.5)).log10() - best_wa;
    let want_wa_o = -7.9 - best_wa;
    close(before_mass.logp(&lex, "ㄨㄚ", "哇").unwrap(), 0.0);
    close(before_mass.logp(&lex, "ㄨㄚ˙", "哇").unwrap(), want_wa_dot);
    assert!(
        want_wa_o < want_wa_dot && want_wa_dot < 0.0,
        "multi-char mass lifts ㄨㄚ˙ above ㄨㄛ: {want_wa_dot} vs {want_wa_o}"
    );
    close(before_mass.logp(&lex, "ㄨㄛ", "哇").unwrap(), want_wa_o);
    // 丁's rare counted primary (-7.3) stays strictly ahead of uncounted secondary (-7.9).
    close(before_mass.logp(&lex, "d", "丁").unwrap(), 0.0);
    close(before_mass.logp(&lex, "e", "丁").unwrap(), -0.6);
    // 莎 is completely uncounted: both readings stay 0.0 before with_mass.
    close(before_mass.logp(&lex, "ㄕㄚ", "莎").unwrap(), 0.0);
    close(before_mass.logp(&lex, "ㄙㄨㄛ", "莎").unwrap(), 0.0);
    // After with_mass, 莎 ㄙㄨㄛ gets mass_ratio(1e-5, 1e-2) ≈ -3.0.
    let after_mass = before_mass.with_mass(&lex, base);
    close(after_mass.logp(&lex, "ㄙㄨㄛ", "莎").unwrap(), mass_ratio(1e-5, 1e-2));
    close(after_mass.logp(&lex, "ㄨㄚ˙", "哇").unwrap(), want_wa_dot);
    close(after_mass.logp(&lex, "ㄨㄛ", "哇").unwrap(), want_wa_o);
    close(after_mass.logp(&lex, "e", "丁").unwrap(), -0.6);
}

/// R1g: an exempt pair scores 0 (its lexicon difference is -2.0 without the list), a rare pair that is not on the list still gets the term,
/// the list's comments and blank lines are skipped, and a malformed row is a load error naming std-exempt.tsv, never a table without it.
#[test]
fn an_exempt_pair_scores_zero_and_the_rest_keep_the_term() {
    let (lex, rd) = built(LEX, None, "# header\n\nb\t甲\nz\t乙\n");
    close(rd.logp(&lex, "b", "甲").unwrap(), 0.0);
    close(rd.term(&lex, "b", "甲"), 0.0);
    close(rd.term(&lex, "c", "甲"), -LAMBDA * CAP);
    assert!(rd.logp(&lex, "z", "乙").is_none(), "an exempt pair the lexicon lacks is still absent");
    for bad in ["b\t甲乙\n", "b 甲\n", "b\t甲\textra\n", "\t甲\n"] {
        let e = try_built(LEX, None, bad).err().unwrap_or_else(|| panic!("{bad:?} loaded"));
        assert!(e.contains("std-exempt.tsv"), "{e}");
    }
}

/// Evaluation only: the dump lists the pairs of characters with at least two single-character readings (the exempt and sandhi ones as 0), and
/// read back it changes no `logp` or `term` bit; a changed row changes that pair only, a pair the table lacks is 0, and a malformed row, an
/// unknown pair or a pair twice is an error naming the line.
#[test]
fn a_table_replaces_the_built_in_values() {
    let base =
        "a 長 -1.0\nb 長 -6.8\nb-a 長長 -2.0\na 甲 -1.0\nb 甲 -3.0\nc 甲 -9.0\nㄧˊ 一 -5.0\nㄧ 一 -1.0\nd 乙 -4.0\n";
    let (lex, rd) = built(base, None, "c\t甲\n");
    let dump = rd.dump_table(&lex);
    assert_eq!(dump.lines().count(), 7, "乙 has one reading and is left out: {dump}");
    assert!(dump.contains("甲\tc\t0.0\n") && dump.contains("一\tㄧˊ\t0.0\n") && !dump.contains('乙'));
    let rd2 = ReadingDecode::new(&lex, base).with_table(&lex, &dump).unwrap();
    for syl_w in
        [("a", "長"), ("b", "長"), ("a", "甲"), ("b", "甲"), ("c", "甲"), ("ㄧˊ", "一"), ("ㄧ", "一"), ("d", "乙")]
    {
        assert_eq!(
            rd.logp(&lex, syl_w.0, syl_w.1).map(f64::to_bits),
            rd2.logp(&lex, syl_w.0, syl_w.1).map(f64::to_bits),
            "{syl_w:?}"
        );
        assert_eq!(rd.term(&lex, syl_w.0, syl_w.1).to_bits(), rd2.term(&lex, syl_w.0, syl_w.1).to_bits(), "{syl_w:?}");
    }
    assert_eq!(rd2.dump_table(&lex), dump, "the dump of a table is the table");
    let rd3 = ReadingDecode::new(&lex, base).with_table(&lex, "甲\tb\t-0.5\n").unwrap();
    close(rd3.logp(&lex, "b", "甲").unwrap(), -0.5);
    close(rd3.logp(&lex, "c", "甲").unwrap(), 0.0);
    close(rd3.logp(&lex, "ㄧˊ", "一").unwrap(), 0.0);
    assert!(rd3.logp(&lex, "z", "甲").is_none());
    for (bad, line) in [
        ("甲\tb\t-1\n甲\tb\n", 2),
        ("甲\tb\tx\n", 1),
        ("甲甲\tb\t0\n", 1),
        ("甲\tb\t0\textra\n", 1),
        ("甲\tb\tNaN\n", 1),
        ("甲\tb\t0\n甲\tb\t1\n", 2),
        ("甲\tz\t0\n", 1),
        ("戊\ta\t0\n", 1),
        ("甲\ta\t0\n甲\td\t0\n", 2),
    ] {
        let e = ReadingDecode::new(&lex, base).with_table(&lex, bad).err().unwrap_or_else(|| panic!("{bad:?} loaded"));
        assert!(e.starts_with(&format!("line {line}:")), "{bad:?}: {e}");
    }
}

/// The tag names the exempt list: `+rd+rx:` and the first 8 hex of the SHA-256 of its text; `+rm` follows once `with_mass` ran and `+rn` once
/// `with_syllable_norm` ran (the loader runs both; the hand-built tables below run neither).
#[test]
fn the_tag_carries_the_exempt_lists_hash() {
    let exempt = "b\t甲\n";
    let tag = format!("+rd+rx:{}", &crate::storage::sha256::sha256_hex(exempt.as_bytes())[..8]);
    let (_, rd) = built(LEX, None, exempt);
    assert_eq!(rd.tag(), format!("{tag}+rm+rn"));
    let plain = ReadingDecode::new(&Lexicon::parse(LEX).unwrap(), LEX);
    assert_eq!(plain.tag(), "+rd");
    assert_eq!(plain.with_exempt(exempt).unwrap().tag(), tag);
}

/// The no-count score is -9 (three pairs share it). x: 甲 (-3 under its best) and 乙 (-4.9 under its best) are the counted ones and both are charged,
/// so the best of them is freed and the other keeps the difference; 丙 has no count and stays 0. y: 甲 is counted and uncharged there, so 丁 keeps
/// its deduction. z: 戊's only uncharged companion 己 has no count, so 戊 is freed. w: no counted character, so the uncounted 辛 keeps its deduction.
const NORM: &str = "a 甲 -1.0\nx 甲 -4.0\ny 甲 -1.0\nb 乙 -1.1\nx 乙 -6.0\nx 丙 -9.0\nc 丁 -1.2\ny 丁 -3.5\nd 戊 -1.3\nz 戊 -2.5\nz 己 -9.0\n\
        e 庚 -9.0\nf 辛 -8.0\nf 辛 -9.5\nw 辛 -9.5\n";

/// The syllable normalisation: a syllable whose every counted single character is charged stops charging its best one, and nothing else moves.
#[test]
fn syllable_norm_frees_the_best_character_of_a_syllable_whose_counted_characters_are_all_charged() {
    let lex = Lexicon::parse(NORM).unwrap();
    let before = ReadingDecode::new(&lex, NORM).with_exempt("").unwrap().with_mass(&lex, NORM);
    close(before.logp(&lex, "x", "甲").unwrap(), -3.0);
    close(before.logp(&lex, "x", "乙").unwrap(), -4.9);
    close(before.logp(&lex, "z", "戊").unwrap(), -1.2);
    assert!(!before.tag().ends_with("+rn"));
    let (lex, rd) = mk(NORM);
    assert!(rd.tag().ends_with("+rm+rn"), "{}", rd.tag());
    close(rd.logp(&lex, "x", "甲").unwrap(), 0.0);
    close(rd.logp(&lex, "x", "乙").unwrap(), -1.9);
    close(rd.term(&lex, "x", "乙"), -LAMBDA * 1.9);
    close(rd.logp(&lex, "x", "丙").unwrap(), 0.0);
    close(rd.logp(&lex, "z", "戊").unwrap(), 0.0);
    close(rd.logp(&lex, "z", "己").unwrap(), 0.0);
    for syl_w in [
        ("a", "甲"),
        ("y", "甲"),
        ("b", "乙"),
        ("c", "丁"),
        ("y", "丁"),
        ("d", "戊"),
        ("e", "庚"),
        ("f", "辛"),
        ("w", "辛"),
    ] {
        assert_eq!(
            rd.logp(&lex, syl_w.0, syl_w.1).map(f64::to_bits),
            before.logp(&lex, syl_w.0, syl_w.1).map(f64::to_bits),
            "{syl_w:?}"
        );
    }
}

/// A syllable with an uncharged counted character is left alone, and so is one without any counted character.
#[test]
fn syllable_norm_leaves_a_syllable_with_an_uncharged_counted_character_alone() {
    let (lex, rd) = mk(NORM);
    close(rd.logp(&lex, "y", "甲").unwrap(), 0.0);
    close(rd.logp(&lex, "y", "丁").unwrap(), -2.3);
    close(rd.logp(&lex, "w", "辛").unwrap(), -1.5);
}

/// An exempt pair is 0 before the rule, so it is the uncharged counted character of its syllable: it stays 0 and the syllable's other characters
/// keep their deductions (x: 乙 is exempt, so 甲 stays at -3). Without the exemption the same syllable is normalised (the test above).
#[test]
fn syllable_norm_keeps_an_exempt_pair_at_zero_and_its_syllable_unchanged() {
    let (lex, rd) = built(NORM, None, "x\t乙\n");
    close(rd.logp(&lex, "x", "乙").unwrap(), 0.0);
    close(rd.logp(&lex, "x", "甲").unwrap(), -3.0);
    close(rd.logp(&lex, "x", "丙").unwrap(), 0.0);
    close(rd.logp(&lex, "z", "戊").unwrap(), 0.0);
}

/// Singles tie at -1 for every character below; the multi-character words give the masses. 甲 (a, b): m(a) = 10^-1, m(b) = 10^-3, so t(b) = -2 and
/// t(a) = 0. 乙 (a, b): m(a) = 10^-1, m(b) = 10^-1.5, a deduction of 0.5, under 1: both stay 0. 丙 (a, b, c): the third reading has no word at all and
/// takes log10(1e-9 / (0.1 + 1e-9)), about -8, the table clips it later. 丁 (a, b) has no multi-character word: all m 0, stays 0.
const TIES: &str =
    "a 甲 -1.0\nb 甲 -1.0\na 乙 -1.0\nb 乙 -1.0\na 丙 -1.0\nb 丙 -1.0\nc 丙 -1.0\na 丁 -1.0\nb 丁 -1.0\n\
        a-x 甲戊 -1.0\nb-x 甲戊 -3.0\na-x 乙戊 -1.0\nb-x 乙戊 -1.5\na-x 丙戊 -1.0\nb-x 丙戊 -1.0\nx-x 戊戊 -2.0\n";

fn mass_ratio(m: f64, mx: f64) -> f64 {
    ((m + 1e-9) / (mx + 1e-9)).log10()
}

/// A tie the multi-character words settle by at least one order of magnitude is broken (the least likely readings only); a smaller deduction, a
/// character no word reads and a character with one reading stay at 0; the mass counts a (reading, word) once, at its largest row.
#[test]
fn mass_breaks_a_tie_of_at_least_one_order_of_magnitude() {
    assert_eq!(MASS_MIN_DEDUCTION, 1.0);
    let (lex, rd) = mk(TIES);
    close(rd.logp(&lex, "b", "甲").unwrap(), mass_ratio(1e-3, 1e-1));
    close(rd.logp(&lex, "a", "甲").unwrap(), 0.0);
    close(rd.term(&lex, "b", "甲"), LAMBDA * mass_ratio(1e-3, 1e-1));
    for (syl, w) in [("a", "乙"), ("b", "乙"), ("a", "丁"), ("b", "丁"), ("c", "丙")] {
        let want = if (syl, w) == ("c", "丙") { mass_ratio(0.0, 0.1) } else { 0.0 };
        close(rd.logp(&lex, syl, w).unwrap(), want);
    }
    // 丙's a and b tie at the largest mass: 0; c has no word: about -8
    close(rd.logp(&lex, "a", "丙").unwrap(), 0.0);
    close(rd.logp(&lex, "b", "丙").unwrap(), 0.0);
    assert!(rd.logp(&lex, "c", "丙").unwrap() < -7.9);
    // a (reading, word) repeated counts once at its largest row: b-x 甲戊 -3.0 and -4.0 count once, at 10^-3, not 10^-3 + 10^-4
    let (lex2, rd2) = mk(&format!("{TIES}b-x 甲戊 -4.0\nb-x 甲戊 -3.0\n"));
    close(rd2.logp(&lex2, "b", "甲").unwrap(), mass_ratio(1e-3, 1e-1));
    // a character whose readings are not all tied is not touched (甲's b is a plain lexicon difference), nor is a single-reading one
    let (lex3, rd3) =
        mk(&format!("{TIES}a 己 -1.0\nb 己 -2.0\na-x 己戊 -1.0\nb-x 己戊 -9.0\nd 庚 -1.0\nd-x 庚戊 -1.0\n"));
    close(rd3.logp(&lex3, "b", "己").unwrap(), -1.0);
    close(rd3.logp(&lex3, "d", "庚").unwrap(), 0.0);
}

/// The boundary: a deduction of exactly `MASS_MIN_DEDUCTION` is adopted, anything smaller is not; on either side of it by 1e-7 the table follows.
#[test]
fn a_deduction_of_exactly_one_is_adopted() {
    assert!(mass_adopts(-1.0) && mass_adopts(-1.0000001) && !mass_adopts(-0.9999999) && !mass_adopts(0.0));
    // reading b has no word, a's mass is 10^s: t(b) = log10(1e-9 / (10^s + 1e-9)) is -1.0000001 for s = -8.0457573796 and -0.9999999 for -8.0457576015
    for (s, adopted) in [("-8.0457573796", true), ("-8.0457576015", false)] {
        let (lex, rd) = mk(&format!("a 甲 -1.0\nb 甲 -1.0\na-x 甲戊 {s}\n"));
        assert_eq!(rd.logp(&lex, "b", "甲").unwrap() < -0.99, adopted, "{s}");
        assert_eq!(rd.logp(&lex, "b", "甲").unwrap() == 0.0, !adopted, "{s}");
    }
}

/// Readings that differ only in tone or neutral tone (a 聲調字) are not touched, however far the masses are apart; the readings of a 聲韻字 that
/// differ in tone as well as in the body are all treated.
#[test]
fn a_tone_only_character_is_left_alone() {
    let tones = "ㄅㄚ 甲 -1.0\nㄅㄚˋ 甲 -1.0\nㄅㄚ˙ 甲 -1.0\nㄅㄚ-ㄇ 甲戊 -1.0\nㄅㄚˋ-ㄇ 甲戊 -5.0\n";
    let (lex, rd) = mk(tones);
    for syl in ["ㄅㄚ", "ㄅㄚˋ", "ㄅㄚ˙"] {
        close(rd.logp(&lex, syl, "甲").unwrap(), 0.0);
    }
    let (lex, rd) = mk(&format!("{tones}ㄆㄚˊ 甲 -1.0\nㄆㄚˊ-ㄇ 甲戊 -1.0\n"));
    close(rd.logp(&lex, "ㄅㄚˋ", "甲").unwrap(), mass_ratio(1e-5, 1e-1));
    close(rd.logp(&lex, "ㄅㄚ˙", "甲").unwrap(), mass_ratio(0.0, 1e-1));
    close(rd.logp(&lex, "ㄅㄚ", "甲").unwrap(), 0.0);
}

/// An exempt pair and a `SANDHI` reading stay 0 although their mass is the smallest (and they still count in the largest mass); a reading that is
/// not tied (not all t 0) keeps the character out: 一's ㄧㄠ costs -8 in the lexicon, so 一's other readings are not estimated.
#[test]
fn exempt_and_sandhi_readings_stay_free() {
    let base =
        "ㄅㄨˋ 不 -1.0\nㄅㄨˊ 不 -1.0\nㄈㄡˇ 不 -1.0\nㄅㄨˋ-ㄇ 不戊 -1.0\nㄅㄨˊ-ㄇ 不戊 -4.0\nㄈㄡˇ-ㄇ 不戊 -4.0\n\
                    a 甲 -1.0\nb 甲 -1.0\nc 甲 -1.0\na-x 甲戊 -1.0\nb-x 甲戊 -4.0\nc-x 甲戊 -4.0\n";
    let (lex, rd) = built(base, None, "b\t甲\n");
    // sandhi: ㄅㄨˊ is 0 whatever its mass; the other low-mass reading is estimated
    close(rd.logp(&lex, "ㄅㄨˊ", "不").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄈㄡˇ", "不").unwrap(), mass_ratio(1e-4, 1e-1));
    close(rd.logp(&lex, "ㄅㄨˋ", "不").unwrap(), 0.0);
    // exempt: b of 甲 is 0, c is estimated, a is the largest
    close(rd.logp(&lex, "b", "甲").unwrap(), 0.0);
    close(rd.logp(&lex, "c", "甲").unwrap(), mass_ratio(1e-4, 1e-1));
    // an untied character: 一 reads ㄧㄠ at -9 (t -8 in the lexicon), so its tied sandhi readings are left to the existing rule
    let (lex, rd) = mk("ㄧ 一 -1.0\nㄧˊ 一 -1.0\nㄧㄠ 一 -9.0\nㄧ-x 一戊 -1.0\nㄧˊ-x 一戊 -5.0\nㄧㄠ-x 一戊 -9.0\n");
    close(rd.logp(&lex, "ㄧˊ", "一").unwrap(), 0.0);
    close(rd.logp(&lex, "ㄧㄠ", "一").unwrap(), -8.0);
}

/// Without `with_mass` the table is the one before the rule, and the exemptions are read first: an exempt pair does not make a character untied.
#[test]
fn the_rule_follows_the_exemptions() {
    // 甲's b is -3.0 below a: not tied until it is exempt, and then the masses decide (c: m 0 against a's 10^-1: about -8)
    let base = "a 甲 -1.0\nb 甲 -4.0\nc 甲 -1.0\na-x 甲戊 -1.0\n";
    let rd = ReadingDecode::new(&Lexicon::parse(base).unwrap(), base);
    let lex = Lexicon::parse(base).unwrap();
    close(rd.logp(&lex, "c", "甲").unwrap(), 0.0);
    let (lex, rd) = built(base, None, "");
    close(rd.logp(&lex, "c", "甲").unwrap(), 0.0);
    close(rd.logp(&lex, "b", "甲").unwrap(), -3.0);
    let (lex, rd) = built(base, None, "b\t甲\n");
    assert!(rd.logp(&lex, "c", "甲").unwrap() < -7.9);
    close(rd.logp(&lex, "b", "甲").unwrap(), 0.0);
    close(rd.logp(&lex, "a", "甲").unwrap(), 0.0);
}

#[test]
fn multi_rows_reader_sharded_chunked_preserves_order_and_max() {
    let mut text = String::new();
    let mut expected: Vec<(String, String, f64)> = Vec::new();
    let mut at: HashMap<(String, String), usize> = HashMap::new();
    // > 2 * CHUNK (4096) rows crossing both chunk and shard boundaries, with duplicate updates.
    for i in 0..5000usize {
        let r = format!("s{i}-b");
        let w = format!("甲{}", char::from_u32(0x4E00 + (i % 1000) as u32).unwrap());
        let s = -((i % 97) as f64) * 0.1 - 1.0;
        text.push_str(&format!("{r} {w} {s}\n"));
        match at.get(&(r.clone(), w.clone())) {
            Some(&idx) => expected[idx].2 = expected[idx].2.max(s),
            None => {
                at.insert((r.clone(), w.clone()), expected.len());
                expected.push((r, w, s));
            }
        }
        if i % 17 == 0 {
            let r_dup = format!("s{}-b", i / 2);
            let w_dup = format!("甲{}", char::from_u32(0x4E00 + ((i / 2) % 1000) as u32).unwrap());
            let s_dup = if i % 34 == 0 { -0.25 } else { -99.0 };
            text.push_str(&format!("{r_dup} {w_dup} {s_dup}\n"));
            let idx = at[&(r_dup, w_dup)];
            expected[idx].2 = expected[idx].2.max(s_dup);
        }
    }
    let got: Vec<(String, String, f64)> = multi_rows_reader(text.as_bytes(), |c| c == '甲')
        .unwrap()
        .map(|(r, w, s)| (r.into_string(), w.into_string(), s))
        .collect();
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(&expected) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2.to_bits(), b.2.to_bits());
    }
}
