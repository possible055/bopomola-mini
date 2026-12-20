//! Cutting a continuous pinyin string into syllables.

/// The longest pinyin syllable, in letters (`zhuang`, `shuang`, `chuang`).
pub const MAX_SYLLABLE: usize = 6;

/// At most this many complete segmentations are generated before sorting (guards against exponential input).
pub const MAX_GENERATED: usize = 2000;

/// Every way to cut `input` into syllables that `is_syl` accepts, best first, at most `limit` of them.
///
/// - `input` is lowercase ASCII letters with optional `'` and space characters; both `'` and space are forced boundaries and never part of a
///   syllable (`"xi'an"` can only be `["xi", "an"]`). Leading, trailing and repeated separators are ignored.
/// - A syllable is a run of 1..=`MAX_SYLLABLE` letters with `is_syl(run)` true.
/// - Order: fewer syllables first; among the same count, the cut found first by a depth-first search that tries the **longest** syllable at each
///   position first (so `"xian"` gives `["xian"]` before `["xi", "an"]`, and `"fangan"` gives `["fang", "an"]` before `["fan", "gan"]`).
/// - Generate at most `MAX_GENERATED` complete cuts (in that DFS order), then stable-sort by syllable count and keep `limit`.
/// - Prune positions from which the end cannot be reached (compute reachability right to left first) so the search does not explode on
///   long unsegmentable input.
/// - An empty input, an input with no separator-free letters, or one that cannot be fully cut returns an empty vector.
#[cfg(test)]
pub fn segmentations(input: &str, is_syl: &dyn Fn(&str) -> bool, limit: usize) -> Vec<Vec<String>> {
    segmentations_tail(input, is_syl, &|_| false, limit)
}

/// `segmentations`, where the last piece of the whole input may also be a run that `is_tail` accepts (an unfinished syllable while
/// typing, docs/spec/pinyin.md §2); every other piece must satisfy `is_syl`. Same order and limits as `segmentations`.
pub fn segmentations_tail(
    input: &str,
    is_syl: &dyn Fn(&str) -> bool,
    is_tail: &dyn Fn(&str) -> bool,
    limit: usize,
) -> Vec<Vec<String>> {
    let runs: Vec<&str> = input.split(|c: char| c == '\'' || c.is_whitespace()).filter(|s| !s.is_empty()).collect();
    if runs.is_empty() {
        return vec![];
    }
    let never = |_: &str| false;
    let mut per_run: Vec<Vec<Vec<String>>> = Vec::with_capacity(runs.len());
    for (k, run) in runs.iter().enumerate() {
        let tail: &dyn Fn(&str) -> bool = if k + 1 == runs.len() { is_tail } else { &never };
        let cuts = cut_run(run, is_syl, tail);
        if cuts.is_empty() {
            return vec![];
        }
        per_run.push(cuts);
    }
    let mut out: Vec<Vec<String>> = vec![vec![]];
    for cuts in per_run {
        if cuts.len() == 1 {
            let only = &cuts[0];
            for a in &mut out {
                a.extend(only.iter().cloned());
            }
            continue;
        }
        let mut next: Vec<Vec<String>> = Vec::new();
        for a in &out {
            for b in &cuts {
                if next.len() >= MAX_GENERATED {
                    break;
                }
                let mut v = a.clone();
                v.extend(b.iter().cloned());
                next.push(v);
            }
            if next.len() >= MAX_GENERATED {
                break;
            }
        }
        out = next;
    }
    out.sort_by_key(|v| v.len());
    out.truncate(limit);
    out
}

/// Every way to cut one separator-free run into syllables that `is_syl` accepts (the run's last piece: `is_syl` or `is_tail`),
/// longest-first DFS order, at most `MAX_GENERATED`.
fn cut_run(run: &str, is_syl: &dyn Fn(&str) -> bool, is_tail: &dyn Fn(&str) -> bool) -> Vec<Vec<String>> {
    let n = run.len();
    // Precompute ok_tab[i][l] once so `reach` and `dfs` never re-evaluate `is_syl` / `is_tail`.
    let mut ok_tab = vec![[false; MAX_SYLLABLE + 1]; n];
    for i in 0..n {
        if !run.is_char_boundary(i) {
            continue;
        }
        let max_l = MAX_SYLLABLE.min(n - i);
        for l in 1..=max_l {
            if !run.is_char_boundary(i + l) {
                continue;
            }
            let piece = &run[i..i + l];
            ok_tab[i][l] = is_syl(piece) || (i + l == n && is_tail(piece));
        }
    }

    // reach[i]: the suffix starting at `i` can be fully cut.
    let mut reach = vec![false; n + 1];
    reach[n] = true;
    for i in (0..n).rev() {
        let max_l = MAX_SYLLABLE.min(n - i);
        reach[i] = (1..=max_l).any(|l| reach[i + l] && ok_tab[i][l]);
    }
    if !reach[0] {
        return vec![];
    }

    fn dfs(
        i: usize,
        run: &str,
        reach: &[bool],
        ok_tab: &[[bool; MAX_SYLLABLE + 1]],
        cur: &mut Vec<String>,
        out: &mut Vec<Vec<String>>,
    ) {
        if out.len() >= MAX_GENERATED {
            return;
        }
        let n = run.len();
        if i == n {
            out.push(cur.clone());
            return;
        }
        for l in (1..=MAX_SYLLABLE.min(n - i)).rev() {
            if reach[i + l] && ok_tab[i][l] {
                cur.push(run[i..i + l].to_string());
                dfs(i + l, run, reach, ok_tab, cur, out);
                cur.pop();
            }
        }
    }

    let mut out = Vec::new();
    let mut cur = Vec::new();
    dfs(0, run, &reach, &ok_tab, &mut cur, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small syllable set standing in for real pinyin.
    fn syl(s: &str) -> bool {
        [
            "xi", "an", "xian", "fang", "fan", "gan", "a", "ni", "hao", "wo", "men", "zhong", "guo", "ren", "e", "n",
            "ge", "na", "nan", "ji", "jin", "tian", "ti", "ia", "i",
        ]
        .contains(&s)
    }

    fn seg(s: &str, limit: usize) -> Vec<Vec<&'static str>> {
        segmentations(s, &syl, limit)
            .into_iter()
            .map(|v| v.into_iter().map(|x| &*Box::leak(x.into_boxed_str())).collect())
            .collect()
    }

    #[test]
    fn longest_first_and_fewest_syllables() {
        assert_eq!(seg("xian", 10)[0], vec!["xian"]);
        assert!(seg("xian", 10).contains(&vec!["xi", "an"]));
        assert_eq!(seg("fangan", 10)[0], vec!["fang", "an"]);
        assert_eq!(seg("fangan", 10)[1], vec!["fan", "gan"]);
        assert_eq!(seg("nihao", 10)[0], vec!["ni", "hao"]);
        assert_eq!(seg("womenzhongguoren", 10)[0], vec!["wo", "men", "zhong", "guo", "ren"]);
    }

    #[test]
    fn separators_force_boundaries() {
        assert_eq!(seg("xi'an", 10)[0], vec!["xi", "an"]);
        assert!(!seg("xi'an", 10).contains(&vec!["xian"]));
        assert_eq!(seg("ni hao", 10)[0], vec!["ni", "hao"]);
        assert_eq!(seg("  ni''hao ", 10), seg("ni hao", 10));
    }

    #[test]
    fn limit_and_sorting() {
        let all = seg("jintian", 100);
        for w in all.windows(2) {
            assert!(w[0].len() <= w[1].len());
        }
        assert_eq!(all[0], vec!["jin", "tian"]);
        assert_eq!(seg("jintian", 1).len(), 1);
    }

    #[test]
    fn nothing_to_cut() {
        assert!(seg("", 10).is_empty());
        assert!(seg("' '", 10).is_empty());
        assert!(seg("xyz", 10).is_empty());
        assert!(seg("nihaoq", 10).is_empty());
    }

    #[test]
    fn tail_piece_only_at_the_end() {
        let tail = |p: &str| ["zho", "zhon", "xia"].contains(&p);
        let seg_t = |s: &str| segmentations_tail(s, &syl, &tail, 10);
        assert_eq!(seg_t("womenzhon")[0], vec!["wo", "men", "zhon"]);
        assert!(seg("womenzhon", 10).is_empty());
        // Not accepted in the middle, nor at the end of an earlier run.
        assert!(seg_t("zhonguo").is_empty());
        assert!(seg_t("zhon guo").is_empty());
        assert_eq!(seg_t("guo zhon")[0], vec!["guo", "zhon"]);
        // A complete syllable still cuts as before.
        assert_eq!(seg_t("nihao"), seg("nihao", 10));
    }

    #[test]
    fn long_unsegmentable_input_is_fast() {
        let s = "a".repeat(60) + "q";
        assert!(seg(&s, 10).is_empty());
        let t = "nanan".repeat(12);
        assert!(!seg(&t, 5).is_empty());
    }

    #[test]
    fn unicode_whitespace_and_non_ascii_and_long_unique_runs() {
        assert_eq!(seg("ni\u{3000}hao", 10), seg("ni hao", 10));
        assert_eq!(seg("ni\thao\nwo", 10), seg("ni hao wo", 10));
        assert!(seg("ni你hao", 10).is_empty());
        // 1,000 space-separated unique-cut runs append in-place in linear time without quadratic cloning.
        let many = vec!["hao"; 1000].join(" ");
        let got = seg(&many, 10);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].len(), 1000);
    }
}
