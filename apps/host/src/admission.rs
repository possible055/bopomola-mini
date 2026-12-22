use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolState {
    pub(crate) idle: u32,
    pub(crate) total: u32,
}

impl PoolState {
    pub(crate) fn new_warm(initial: u32) -> Self {
        Self { idle: initial, total: initial }
    }

    pub(crate) fn mark_active(&mut self, was_idle: &mut bool, warm_target: u32, max_instances: u32) -> u32 {
        if *was_idle {
            self.idle = self.idle.saturating_sub(1);
            *was_idle = false;
        }
        let want = warm_target.saturating_sub(self.idle);
        let room = max_instances.saturating_sub(self.total);
        let n = want.min(room);
        self.idle += n;
        self.total += n;
        n
    }

    pub(crate) fn try_recycle(&mut self, is_idle: &mut bool, warm_target: u32) -> bool {
        if self.idle < warm_target {
            self.idle += 1;
            *is_idle = true;
            true
        } else {
            false
        }
    }

    pub(crate) fn drop_instance(&mut self, is_idle: bool) {
        if is_idle {
            self.idle = self.idle.saturating_sub(1);
        }
        self.total = self.total.saturating_sub(1);
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Who {
    AppContainer(Vec<u8>),
    Pid(u32),
}

#[derive(Default)]
pub(crate) struct AdmissionState {
    pending_total: u32,
    pending_by_pid: BTreeMap<u32, u32>,
    per_client: BTreeMap<Who, u32>,
    low_trust_total: u32,
}

impl AdmissionState {
    pub(crate) fn try_take_pending(&mut self, pid: u32, max_pending: u32, per_pid_pending: u32) -> bool {
        if self.pending_total >= max_pending {
            return false;
        }
        let n = self.pending_by_pid.get(&pid).copied().unwrap_or(0);
        if n >= per_pid_pending {
            return false;
        }
        self.pending_total += 1;
        self.pending_by_pid.insert(pid, n + 1);
        true
    }

    pub(crate) fn release_pending(&mut self, pid: u32) {
        self.pending_total = self.pending_total.saturating_sub(1);
        if let Some(n) = self.pending_by_pid.get_mut(&pid) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.pending_by_pid.remove(&pid);
            }
        }
    }

    pub(crate) fn try_take_slot(&mut self, who: &Who, low_trust: bool, per_client: u32, max_low_trust: u32) -> bool {
        if low_trust && self.low_trust_total >= max_low_trust {
            return false;
        }
        let n = self.per_client.get(who).copied().unwrap_or(0);
        if n >= per_client {
            return false;
        }
        self.per_client.insert(who.clone(), n + 1);
        if low_trust {
            self.low_trust_total += 1;
        }
        true
    }

    pub(crate) fn release_slot(&mut self, who: &Who, low_trust: bool) {
        if let Some(n) = self.per_client.get_mut(who) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.per_client.remove(who);
            }
        }
        if low_trust {
            self.low_trust_total = self.low_trust_total.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AdmissionState, PoolState, Who};

    #[test]
    fn warm_pool_never_overshoots_when_first_listener_accepts_immediately() {
        let warm_target = 2;
        let max_instances = 64;
        let mut pool = PoolState::new_warm(warm_target);
        let mut first_idle = true;
        let mut second_idle = true;

        let spawned = pool.mark_active(&mut first_idle, warm_target, max_instances);
        assert_eq!(spawned, 1);
        assert!(!first_idle);
        assert_eq!(pool, PoolState { idle: 2, total: 3 });

        assert!(!pool.try_recycle(&mut first_idle, warm_target));
        pool.drop_instance(first_idle);
        assert_eq!(pool, PoolState { idle: 2, total: 2 });

        let spawned2 = pool.mark_active(&mut second_idle, warm_target, max_instances);
        assert_eq!(spawned2, 1);
        pool.drop_instance(true);
        assert_eq!(pool, PoolState { idle: 1, total: 2 });
        assert!(pool.try_recycle(&mut second_idle, warm_target));
        assert!(second_idle);
        assert_eq!(pool, PoolState { idle: 2, total: 2 });

        let mut cap_pool = PoolState::new_warm(2);
        let (mut a, mut b) = (true, true);
        assert_eq!(cap_pool.mark_active(&mut a, 2, 2), 0);
        assert_eq!(cap_pool.mark_active(&mut b, 2, 2), 0);
        assert_eq!(cap_pool, PoolState { idle: 0, total: 2 });
        assert!(cap_pool.try_recycle(&mut a, 2));
        assert!(cap_pool.try_recycle(&mut b, 2));
        assert_eq!(cap_pool, PoolState { idle: 2, total: 2 });
    }

    #[test]
    fn pending_handshakes_bound_single_pid_and_global_capacity() {
        let mut st = AdmissionState::default();
        assert!(st.try_take_pending(100, 4, 2));
        assert!(st.try_take_pending(100, 4, 2));
        assert!(!st.try_take_pending(100, 4, 2), "single PID capped at per_pid_pending");

        assert!(st.try_take_pending(200, 4, 2));
        assert!(st.try_take_pending(300, 4, 2));
        assert!(!st.try_take_pending(400, 4, 2), "global pending cap enforced");

        st.release_pending(100);
        assert!(st.try_take_pending(400, 4, 2));
        st.release_pending(100);
        st.release_pending(200);
        st.release_pending(300);
        st.release_pending(400);
        assert_eq!(st.pending_total, 0);
        assert!(st.pending_by_pid.is_empty());
    }

    #[test]
    fn low_trust_quota_caps_multi_pid_clients_without_blocking_trusted_clients() {
        let mut st = AdmissionState::default();
        for pid in 1..=4 {
            assert!(st.try_take_slot(&Who::Pid(pid), true, 4, 4));
        }
        assert!(!st.try_take_slot(&Who::Pid(5), true, 4, 4), "global lower-trust cap enforced across PIDs");
        assert!(!st.try_take_slot(&Who::AppContainer(vec![1, 2]), true, 4, 4), "AppContainer shares lower-trust cap");

        let trusted = Who::Pid(900);
        for _ in 0..4 {
            assert!(st.try_take_slot(&trusted, false, 4, 4));
        }
        assert!(!st.try_take_slot(&trusted, false, 4, 4), "trusted client still bounded by per_client");

        st.release_slot(&Who::Pid(1), true);
        assert!(st.try_take_slot(&Who::Pid(5), true, 4, 4));
    }
}
