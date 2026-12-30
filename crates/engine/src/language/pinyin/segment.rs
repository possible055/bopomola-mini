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
#[cfg(test)]
pub fn segmentations_tail(
    input: &str,
    is_syl: &dyn Fn(&str) -> bool,
    is_tail: &dyn Fn(&str) -> bool,
    limit: usize,
) -> Vec<Vec<String>> {
    let mut cuts = Vec::new();
    visit_segmentations(input, is_syl, is_tail, limit, |pieces| {
        cuts.push(pieces.iter().map(|p| (*p).to_owned()).collect());
        true
    });
    cuts
}

pub(crate) fn first_cut<'a>(
    input: &'a str,
    is_syl: &dyn Fn(&str) -> bool,
    is_tail: &dyn Fn(&str) -> bool,
) -> Option<Vec<&'a str>> {
    let mut cut = None;
    visit_segmentations(input, is_syl, is_tail, 1, |pieces| {
        cut = Some(pieces.to_vec());
        false
    });
    cut
}

#[derive(Clone, Copy, Default)]
struct Suffix {
    start: usize,
    lengths: [bool; MAX_SYLLABLE + 1],
    count: usize,
    shortest: usize,
    longest: usize,
}

fn suffixes(input: &str, is_syl: &dyn Fn(&str) -> bool, is_tail: &dyn Fn(&str) -> bool) -> Vec<Suffix> {
    let end = input.len();
    let mut table = vec![Suffix::default(); end + 1];
    table[end] = Suffix { start: end, count: 1, ..Suffix::default() };
    let mut boundary = end;
    for (i, c) in input.char_indices().rev() {
        if c == '\'' || c.is_whitespace() {
            boundary = i;
            table[i] = table[i + c.len_utf8()];
            continue;
        }
        let mut suffix = Suffix { start: i, shortest: usize::MAX, ..Suffix::default() };
        for len in 1..=MAX_SYLLABLE.min(boundary - i) {
            let next = &table[i + len];
            if next.count == 0 {
                continue;
            }
            let piece = &input[i..i + len];
            if is_syl(piece) || (next.start == end && is_tail(piece)) {
                suffix.lengths[len] = true;
                suffix.count = (suffix.count + next.count).min(MAX_GENERATED);
                suffix.shortest = suffix.shortest.min(1 + next.shortest);
                suffix.longest = suffix.longest.max(1 + next.longest);
            }
        }
        table[i] = suffix;
    }
    table
}

/// Visit cuts in stable syllable-count order. Skipped subtrees still consume their original
/// longest-first DFS positions: the generation cap applies before sorting, not after it.
pub(super) fn visit_segmentations<'a>(
    input: &'a str,
    is_syl: &dyn Fn(&str) -> bool,
    is_tail: &dyn Fn(&str) -> bool,
    limit: usize,
    mut visit: impl FnMut(&[&'a str]) -> bool,
) {
    let table = suffixes(input, is_syl, is_tail);
    let root = &table[0];
    let limit = limit.min(root.count);
    if limit == 0 || root.start == input.len() {
        return;
    }
    let mut pieces = Vec::with_capacity(root.shortest);
    let mut stack = Vec::with_capacity(root.shortest);
    let mut emitted = 0;
    for target in root.shortest..=root.longest {
        pieces.clear();
        stack.clear();
        stack.push((root.start, MAX_SYLLABLE));
        let mut visited = 0;
        while let Some((start, remaining)) = stack.last_mut() {
            if visited >= MAX_GENERATED {
                break;
            }
            if *remaining == 0 {
                stack.pop();
                pieces.pop();
                continue;
            }
            let len = *remaining;
            *remaining -= 1;
            if !table[*start].lengths[len] {
                continue;
            }
            let end = *start + len;
            let next = &table[end];
            let needed = target - pieces.len() - 1;
            if needed < next.shortest || needed > next.longest {
                visited += next.count;
                continue;
            }
            pieces.push(&input[*start..end]);
            if needed == 0 {
                visited += 1;
                emitted += 1;
                if !visit(&pieces) || emitted == limit {
                    return;
                }
                pieces.pop();
            } else {
                stack.push((next.start, MAX_SYLLABLE));
            }
        }
    }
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
    fn generation_cap_precedes_shortest_first_ordering() {
        let input = ["abcd"; 11].join("'");
        let accepts = |s: &str| matches!(s, "ab" | "c" | "d" | "a" | "bcd");
        let cuts = segmentations(&input, &accepts, 6);
        assert_eq!(cuts.iter().map(Vec::len).collect::<Vec<_>>(), [23, 23, 23, 23, 23, 24]);
        assert_eq!(&cuts[0][..5], ["ab", "c", "d", "a", "bcd"]);
        assert_eq!(&cuts[1][..5], ["a", "bcd", "ab", "c", "d"]);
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
