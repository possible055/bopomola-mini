use crate::lm::{CappedLexicon, Ctx, Lm, Profile, Scores, SideFields};
use crate::predict::run::RunScratch;
use crate::predict::{Index, Unit};
use std::sync::Weak;

#[derive(Default)]
pub struct PlainReuse {
    built: Option<Ctx>,
    first: Option<char>,
    scratch: RunScratch,
    pub(in crate::predict) kept: Vec<(u32, u32)>,
    owner: Option<(Weak<Lm>, Weak<CappedLexicon>, Profile)>,
    pub(in crate::predict) off: bool,
    pub hits: u32,
    pub max_kept: usize,
}

impl PlainReuse {
    pub fn clear(&mut self) {
        self.built = None;
        self.first = None;
        self.kept.clear();
    }

    pub fn new_run(&mut self) {
        self.clear();
        (self.hits, self.max_kept) = (0, 0);
    }

    pub fn bind(
        &mut self,
        lm: &std::sync::Arc<Lm>,
        capped: &std::sync::Arc<CappedLexicon>,
        profile: Profile,
        on: bool,
    ) {
        self.off = !on;
        let same = self.owner.as_ref().is_some_and(|(l, c, p)| {
            Weak::ptr_eq(l, &std::sync::Arc::downgrade(lm))
                && Weak::ptr_eq(c, &std::sync::Arc::downgrade(capped))
                && *p == profile
        });
        if !same {
            self.clear();
            self.owner = Some((std::sync::Arc::downgrade(lm), std::sync::Arc::downgrade(capped), profile));
        }
    }

    pub(in crate::predict) fn walk(
        &mut self,
        idx: &Index,
        cx: Ctx,
        scores: &Scores<'_>,
        unit: &Unit,
        mut visit: impl FnMut(u32, u32, f64, &SideFields),
    ) {
        let eligible = !self.off && !unit.done;
        let can_reuse =
            eligible && self.built == Some(cx) && unit.chars.len() > 1 && self.first == unit.chars.first().copied();
        if can_reuse {
            self.hits += 1;
            idx.seen_under_unit(scores, unit, &mut self.scratch, Some(&self.kept), visit);
        } else if eligible && unit.chars.len() == 1 {
            self.built = Some(cx);
            self.first = unit.chars.first().copied();
            self.kept.clear();
            idx.seen_under_unit(scores, unit, &mut self.scratch, None, |id, count, lp, side| {
                self.kept.push((id, count));
                visit(id, count, lp, side);
            });
            self.max_kept = self.max_kept.max(self.kept.len());
        } else {
            idx.seen_under_unit(scores, unit, &mut self.scratch, None, visit);
        }
    }
}

#[test]
fn model_intersection_preserves_exact_scores() {
    let words = ["<s>", "</s>", "丁", "丙", "乙", "己", "庚", "戊", "甲"];
    let row: Vec<_> = (1..=8).map(|i| (i, 2 * i)).collect();
    let lm = Lm::parse(&crate::lm::tests::lm_bytes(&words, &[100; 9], &[(0, 72, &row)])).unwrap();
    let text = "ㄅㄚ 丁 -1.87654321\nㄅㄚ 丙 -2.123456789\nㄅ 丙 -3.0\nㄅ 己 -24.0\nㄅ 甲 -0.0\n";
    let base = std::sync::Arc::new(crate::Lexicon::parse(text).unwrap());
    let capped = CappedLexicon::new(base, "", &lm, None).unwrap();
    let idx = capped.predict_index(&lm);
    let cx = lm.context_of("<s>");
    let scores = lm.scores(lm.scoring(Profile::Chat), cx);
    let mut seen = Vec::new();
    PlainReuse::default().walk(idx, cx, &scores, &crate::predict::units_of("ㄅ")[0], |id, count, lp, _| {
        seen.push((id, count, lp.to_bits()));
    });
    let expected = [(2, -1.87654321_f64), (3, -2.123456789), (5, -24.0), (8, -0.0)];
    assert_eq!(seen, expected.map(|(id, lp)| (id, 2 * id, lp.to_bits())));
}
