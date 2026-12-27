use serde_json::{Value, json};
use std::time::Instant;

pub fn micros(duration: std::time::Duration) -> u64 {
    duration.as_micros() as u64
}

pub struct JobTiming {
    pub key_index: usize,
    pub queued: Instant,
    pub run: Option<RunTiming>,
}

pub struct RunTiming {
    pub queue_us: u64,
    pub run_us: u64,
    pub completed: bool,
    pub applied: bool,
    pub changed: bool,
}

pub fn rerank_metrics(jobs: &[JobTiming]) -> Value {
    let mut started = 0;
    let mut completed = 0;
    let mut applied = 0;
    let mut changed = 0;
    let mut total_us = 0;
    let mut completed_us = 0;
    let mut max_completed_us = None;
    let events: Vec<_> = jobs
        .iter()
        .map(|job| {
            let Some(run) = &job.run else {
                return json!({ "key_index": job.key_index, "outcome": "replaced_before_start" });
            };
            started += 1;
            total_us += run.run_us;
            let outcome = if run.completed {
                completed += 1;
                completed_us += run.run_us;
                max_completed_us = Some(max_completed_us.map_or(run.run_us, |max: u64| max.max(run.run_us)));
                if run.applied {
                    applied += 1;
                    changed += usize::from(run.changed);
                    "applied"
                } else {
                    "completed_stale"
                }
            } else {
                "cancelled_while_running"
            };
            json!({
                "key_index": job.key_index, "outcome": outcome, "queue_us": run.queue_us, "run_us": run.run_us,
                "changed_candidates": run.changed,
            })
        })
        .collect();
    json!({
        "generated": jobs.len(),
        "started": started,
        "completed": completed,
        "applied": applied,
        "changed_candidates": changed,
        "replaced_before_start": jobs.len() - started,
        "cancelled_while_running": started - completed,
        "completed_stale": completed - applied,
        "total_run_us": total_us,
        "completed_run_us": completed_us,
        "mean_completed_run_us": (completed > 0).then(|| completed_us as f64 / completed as f64),
        "max_completed_run_us": max_completed_us,
        "jobs": events,
    })
}

pub fn edit_distance(output: &str, reference: &str) -> usize {
    let reference: Vec<char> = reference.chars().collect();
    let mut costs: Vec<usize> = (0..=reference.len()).collect();
    for (i, output) in output.chars().enumerate() {
        let mut diagonal = costs[0];
        costs[0] = i + 1;
        for (j, &expected) in reference.iter().enumerate() {
            let above = costs[j + 1];
            costs[j + 1] = (costs[j] + 1).min(above + 1).min(diagonal + usize::from(output != expected));
            diagonal = above;
        }
    }
    costs[reference.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_work_counts_toward_total_but_not_completed_mean() {
        let queued = Instant::now();
        let job = |key_index, run| JobTiming { key_index, queued, run };
        let run = |run_us, completed, applied, changed| RunTiming { queue_us: 7, run_us, completed, applied, changed };
        let metrics = rerank_metrics(&[
            job(1, None),
            job(2, Some(run(50, false, false, false))),
            job(3, Some(run(12, true, false, false))),
            job(4, Some(run(18, true, true, true))),
        ]);
        assert_eq!(metrics["generated"], 4);
        assert_eq!(metrics["started"], 3);
        assert_eq!(metrics["completed"], 2);
        assert_eq!(metrics["applied"], 1);
        assert_eq!(metrics["total_run_us"], 80);
        assert_eq!(metrics["mean_completed_run_us"], 15.0);
        assert_eq!(metrics["jobs"][0]["outcome"], "replaced_before_start");
        assert_eq!(metrics["jobs"][1]["outcome"], "cancelled_while_running");
        assert_eq!(metrics["jobs"][2]["outcome"], "completed_stale");
        assert!(rerank_metrics(&[job(1, None)])["mean_completed_run_us"].is_null());
    }
}
