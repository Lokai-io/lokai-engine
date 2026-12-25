//! Cost curves are experiment inputs, not inference limits or speed claims.

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeCpuMissPolicy {
    pub schema: String,
    pub cpu_threads: usize,
    pub cpu_us: Vec<f64>,
    pub gpu_us: Vec<f64>,
    pub handoff_us: f64,
    pub minimum_saving_us: f64,
    pub layers: Option<Vec<usize>>,
}

impl NativeCpuMissPolicy {
    pub fn split_counts(&self) -> Result<Vec<u64>, String> {
        if self.schema != "lokai.native-cpu-miss-cost.v1"
            || self.cpu_threads == 0
            || self.cpu_us.len() < 2
            || self.cpu_us.len() != self.gpu_us.len()
            || self.cpu_us[0] != 0.0
            || self.gpu_us[0] != 0.0
            || self
                .cpu_us
                .iter()
                .chain(&self.gpu_us)
                .any(|v| !v.is_finite() || *v < 0.0)
            || !self.handoff_us.is_finite()
            || self.handoff_us < 0.0
            || !self.minimum_saving_us.is_finite()
            || self.minimum_saving_us < 0.0
        {
            return Err("native_cpu_miss_cost_contract".into());
        }
        let mut splits = vec![0; self.cpu_us.len()];
        for misses in 1..splits.len() {
            let mut best = self.gpu_us[misses];
            // Zero marks an unmeasured/unsupported count, never free work.
            if best == 0.0 {
                continue;
            }
            for cpu in 1..=misses {
                if self.cpu_us[cpu] == 0.0 || (cpu < misses && self.gpu_us[misses - cpu] == 0.0) {
                    continue;
                }
                let cost = (self.cpu_us[cpu] + self.handoff_us).max(self.gpu_us[misses - cpu]);
                if cost + self.minimum_saving_us < best {
                    best = cost;
                    splits[misses] = cpu as u64;
                }
            }
        }
        Ok(splits)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeCpuMissLayout {
    pub top_k: usize,
    pub hidden: usize,
    pub ids: usize,
    pub mask: usize,
    pub input: usize,
    pub output: usize,
    pub bytes: usize,
}

impl NativeCpuMissLayout {
    pub fn new(top_k: usize, hidden: usize) -> Result<Self, String> {
        if top_k == 0 || hidden == 0 {
            return Err("native_cpu_miss_empty_geometry".into());
        }
        let ids = 64usize;
        let mask = ids
            .checked_add(top_k.checked_mul(8).ok_or("native_cpu_miss_overflow")?)
            .ok_or("native_cpu_miss_overflow")?;
        let align = |n: usize| {
            n.checked_add(63)
                .map(|v| v / 64 * 64)
                .ok_or("native_cpu_miss_overflow")
        };
        let input = align(
            mask.checked_add(top_k.checked_mul(8).ok_or("native_cpu_miss_overflow")?)
                .ok_or("native_cpu_miss_overflow")?,
        )?;
        let output = align(
            input
                .checked_add(hidden.checked_mul(4).ok_or("native_cpu_miss_overflow")?)
                .ok_or("native_cpu_miss_overflow")?,
        )?;
        let bytes = align(
            output
                .checked_add(
                    top_k
                        .checked_mul(hidden)
                        .and_then(|v| v.checked_mul(4))
                        .ok_or("native_cpu_miss_overflow")?,
                )
                .ok_or("native_cpu_miss_overflow")?,
        )?;
        Ok(Self {
            top_k,
            hidden,
            ids,
            mask,
            input,
            output,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> NativeCpuMissPolicy {
        NativeCpuMissPolicy {
            schema: "lokai.native-cpu-miss-cost.v1".into(),
            cpu_threads: 12,
            cpu_us: vec![0., 170., 240., 0., 334.],
            gpu_us: vec![0., 120., 232., 345., 458.],
            handoff_us: 10.,
            minimum_saving_us: 0.,
            layers: None,
        }
    }
    #[test]
    fn measured_costs_keep_isolated_misses_on_gpu_and_split_heavy_batches() {
        assert_eq!(policy().split_counts().unwrap(), [0, 0, 1, 1, 2]);
    }
    #[test]
    fn unknown_cpu_cost_does_not_mean_free_compute() {
        let mut p = policy();
        p.cpu_us.fill(0.);
        assert_eq!(p.split_counts().unwrap(), [0; 5]);
    }
    #[test]
    fn large_handoff_preserves_the_gpu_fallback() {
        let mut p = policy();
        p.handoff_us = 1000.;
        assert_eq!(p.split_counts().unwrap(), [0; 5]);
    }
    #[test]
    fn invalid_curves_fail_instead_of_selecting_a_default() {
        let mut p = policy();
        p.cpu_us[1] = f64::NAN;
        assert!(p.split_counts().is_err());
        let mut p = policy();
        p.cpu_threads = 0;
        assert!(p.split_counts().is_err());
        let mut p = policy();
        p.gpu_us.pop();
        assert!(p.split_counts().is_err());
    }
    #[test]
    fn slot_regions_are_aligned_nonoverlapping_and_overflow_checked() {
        for (routes, hidden) in [(1, 1), (10, 2560), (17, 257)] {
            let l = NativeCpuMissLayout::new(routes, hidden).unwrap();
            assert!(l.mask >= l.ids + routes * 8);
            assert!(l.input >= l.mask + routes * 8);
            assert!(l.output >= l.input + hidden * 4);
            assert!(l.bytes >= l.output + routes * hidden * 4);
            assert_eq!(l.input % 64 + l.output % 64 + l.bytes % 64, 0);
        }
        assert!(NativeCpuMissLayout::new(usize::MAX, 2560).is_err());
        assert!(NativeCpuMissLayout::new(10, usize::MAX).is_err());
    }
}
