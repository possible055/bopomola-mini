use crate::continuous::{Edit, Segment};
use crate::replay::{Arm, Context, Observation};
use bopomola_engine::lm::Profile;
use serde_json::{Value, json};

#[derive(Default, Clone, Copy)]
struct Pair {
    rows: i32,
    net: i32,
}

fn interval(articles: &[Pair]) -> Option<[f64; 2]> {
    let groups: Vec<_> = articles.iter().filter(|group| group.rows > 0).collect();
    if groups.len() < 2 {
        return None;
    }
    let mut state = 20_261_227_u64;
    let mut samples = Vec::with_capacity(4000);
    for _ in 0..4000 {
        let mut total = Pair::default();
        for _ in 0..groups.len() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let group = groups[state as usize % groups.len()];
            total.rows += group.rows;
            total.net += group.net;
        }
        samples.push(100.0 * f64::from(total.net) / f64::from(total.rows));
    }
    samples.sort_unstable_by(f64::total_cmp);
    Some([samples[99], samples[3899]])
}

fn check_fixed(runs: &[Vec<Observation>]) -> Result<(), &'static str> {
    let reference = &runs[0];
    for run in &runs[1..] {
        let mut same_learning = true;
        for (a, other) in reference.iter().zip(run) {
            let comparable = !other.mapped_context && same_learning;
            same_learning = a.learned == other.learned;
            if !comparable {
                continue;
            }
            if a.pools != other.pools || a.picks != other.picks || a.frames != other.frames || a.manual != other.manual
            {
                return Err("fixed-context selection mismatch");
            }
            if !same_learning {
                return Err("fixed-context learning mismatch");
            }
        }
    }
    Ok(())
}

pub fn report(
    layout: &str,
    profile: Profile,
    context: Context,
    rows: &[Segment],
    arms: &[Arm],
    runs: &[Vec<Observation>],
) -> Result<(), &'static str> {
    if context != Context::Continuous {
        check_fixed(runs)?;
    }
    let mut pick_mismatch = false;
    for used in [false, true] {
        let n = runs[1].iter().filter(|obs| obs.used_context == used && obs.manual.is_none()).count();
        if n == 0 {
            continue;
        }
        let mut summary = json!({
            "layout": layout, "profile": format!("{profile:?}"), "context": format!("{context:?}"),
            "with_left": used, "segments": n,
        });
        for (arm, run) in arms.iter().zip(runs) {
            let base_name = arm.name.strip_suffix("+E").unwrap_or("B");
            let (base_arm, base_run) =
                arms.iter().zip(runs).find(|(other, _)| other.name == base_name).ok_or("missing baseline arm")?;
            let mut metrics = Metrics::default();
            let mut articles = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                if matches!(row.edit, Edit::Article) {
                    articles.push(Pair::default());
                }
                let a = &runs[0][i];
                let obs = &run[i];
                if obs.used_context != runs[1][i].used_context {
                    return Err("context availability differs between arms");
                }
                if obs.used_context != used {
                    continue;
                }
                let pair = articles.last_mut().ok_or("no article")?;
                metrics.add(row, a, (obs, arm.gold(row)), (&base_run[i], base_arm.gold(row)), pair);
            }
            pick_mismatch |= metrics.manual_exact != metrics.manual;
            let label = base_name.to_ascii_lowercase();
            let mut result = metrics.json(&label);
            if context == Context::Continuous && used && arm.context_map.is_some() {
                result[format!("net_vs_{label}_95pp")] = json!(interval(&articles));
            }
            summary[arm.name] = result;
        }
        println!("{summary}");
    }
    if pick_mismatch {
        return Err("picked item does not match committed entry");
    }
    Ok(())
}

#[derive(Default)]
struct Metrics {
    exact: usize,
    changed_to_right: usize,
    changed_to_wrong: usize,
    source_diff: usize,
    source_correct: usize,
    conversion_errors: usize,
    pool_miss: usize,
    pool_rows: usize,
    pool_diff: usize,
    screen_diff: usize,
    manual: usize,
    manual_exact: usize,
    partial: usize,
}

impl Metrics {
    fn add(
        &mut self,
        row: &Segment,
        a: &Observation,
        (obs, gold): (&Observation, &str),
        (base, base_gold): (&Observation, &str),
        pair: &mut Pair,
    ) {
        if let Some(selected) = &obs.manual {
            self.manual += 1;
            self.manual_exact += usize::from(*selected == obs.source);
            return;
        }
        let correct = obs.text == gold;
        let baseline = base.text == base_gold;
        pair.rows += 1;
        pair.net += i32::from(correct) - i32::from(baseline);
        self.exact += usize::from(correct);
        self.changed_to_right += usize::from(correct && !baseline);
        self.changed_to_wrong += usize::from(!correct && baseline);
        self.source_diff += usize::from(obs.source != a.source);
        self.source_correct += usize::from(obs.source == row.traditional);
        self.conversion_errors += usize::from(obs.source == row.traditional && !correct);
        self.pool_diff += usize::from(obs.pools != base.pools);
        self.screen_diff += usize::from(obs.frames != base.frames);
        self.partial += usize::from(obs.commits.len() > 1);
        if let Some(pool) = obs.pools.last()
            && pool.event + 2 == row.keys.len()
            && let [candidates] = &pool.candidates[..]
            && obs.commits.len() == 1
        {
            self.pool_rows += 1;
            self.pool_miss += usize::from(!candidates.iter().any(|s| s == row.traditional));
        }
    }

    fn json(&self, label: &str) -> Value {
        json!({
            "exact": self.exact,
            format!("gain_vs_{label}"): self.changed_to_right, format!("loss_vs_{label}"): self.changed_to_wrong,
            "source_diff_vs_a": self.source_diff, "source_exact": self.source_correct,
            "conversion_errors": self.conversion_errors, "final_single_pools": self.pool_rows,
            "absent_from_pool": self.pool_miss,
            format!("pool_diff_vs_{label}"): self.pool_diff, format!("screen_diff_vs_{label}"): self.screen_diff,
            "manual": self.manual, "manual_exact": self.manual_exact, "partial": self.partial,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{Commit, segments};
    use bopomola_engine::engine::Layout;

    #[test]
    fn a_new_first_choice_does_not_turn_a_correct_manual_pick_into_a_loss() {
        let rows = segments(Layout::Pinyin).unwrap();
        let i = rows.iter().position(|row| matches!(row.commit, Commit::ManualAt(_))).unwrap();
        let probe = &rows[i];
        let primary = &rows[i + 1];
        assert!(primary.commit == Commit::First && matches!(primary.edit, Edit::Next));
        let result = |s: &str| Observation { text: s.into(), source: s.into(), ..Observation::default() };
        let before = result("在");
        let after = result("再");
        let picked = Observation { manual: Some("在".into()), ..result("在") };
        let mut metrics = Metrics::default();
        let mut pair = Pair::default();
        metrics.add(probe, &after, (&picked, probe.simplified), (&after, probe.simplified), &mut pair);
        metrics.add(primary, &before, (&after, primary.simplified), (&before, primary.simplified), &mut pair);
        assert_eq!((metrics.manual, metrics.manual_exact), (1, 1));
        assert_eq!((metrics.exact, metrics.changed_to_right, metrics.changed_to_wrong), (1, 1, 0));
        assert_eq!((pair.rows, pair.net), (1, 1));
    }
}
