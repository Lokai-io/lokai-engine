//! Seeded top-k/nucleus selection shared by native model token boundaries.

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TokenSamplingPolicy {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for TokenSamplingPolicy {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 0 }
    }
}

impl TokenSamplingPolicy {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.temperature.is_finite() || self.temperature < 0.0
            || !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0
            || self.top_k == 0
        { return Err("token_sampling_policy_invalid"); }
        Ok(self)
    }

    pub fn required_candidates(self) -> usize {
        if self.temperature == 0.0 { 1 } else { self.top_k }
    }
}

#[derive(Clone, Debug)]
pub struct TokenSampler {
    policy: TokenSamplingPolicy,
    rng_state: u64,
    draws: u64,
    weights: Vec<f64>,
}

impl TokenSampler {
    pub fn new(policy: TokenSamplingPolicy) -> Result<Self, &'static str> {
        let policy = policy.validate()?;
        Ok(Self { rng_state: policy.seed, policy, draws: 0, weights: Vec::new() })
    }

    pub fn rng_state(&self) -> u64 { self.rng_state }
    pub fn draws(&self) -> u64 { self.draws }
    pub fn policy(&self) -> TokenSamplingPolicy { self.policy }

    fn uniform(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        self.draws = self.draws.wrapping_add(1);
        (z >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn select(&mut self, ids: &[u32], logits: &[f32]) -> Result<u32, &'static str> {
        let count = self.policy.required_candidates();
        if ids.len() != logits.len() || ids.len() < count
            || logits.iter().any(|v| !v.is_finite())
            || logits.windows(2).any(|v| v[0] < v[1])
        { return Err("token_sampling_candidates_invalid"); }
        for i in 0..count {
            if ids[..i].contains(&ids[i]) { return Err("token_sampling_duplicate_id"); }
        }
        if self.policy.temperature == 0.0 { return Ok(ids[0]); }
        self.weights.clear();
        self.weights.extend(logits[..count].iter().map(|&value|
            ((f64::from(value) - f64::from(logits[0])) / self.policy.temperature).exp()));
        let cutoff = self.weights.iter().sum::<f64>() * self.policy.top_p;
        let mut mass = 0.0;
        let mut kept = 0;
        for &weight in &self.weights {
            mass += weight;
            kept += 1;
            if mass >= cutoff { break; }
        }
        let target = self.uniform() * mass;
        let mut cumulative = 0.0;
        for (index, &weight) in self.weights[..kept].iter().enumerate() {
            cumulative += weight;
            if target < cumulative { return Ok(ids[index]); }
        }
        Ok(ids[kept - 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_default_is_exact_and_does_not_consume_random_state() {
        let mut s = TokenSampler::new(TokenSamplingPolicy::default()).unwrap();
        assert_eq!(s.select(&[7, 9], &[10.0, 9.0]), Ok(7));
        assert_eq!((s.rng_state(), s.draws()), (0, 0));
    }

    #[test]
    fn seeded_sampling_is_reproducible_and_not_argmax_only() {
        let policy = TokenSamplingPolicy { temperature: 1.0, top_p: 1.0, top_k: 3, seed: 42 };
        let mut a = TokenSampler::new(policy).unwrap();
        let mut b = a.clone();
        let left: Vec<_> = (0..1000).map(|_| a.select(&[7, 8, 9], &[0.0, 0.0, 0.0]).unwrap()).collect();
        let right: Vec<_> = (0..1000).map(|_| b.select(&[7, 8, 9], &[0.0, 0.0, 0.0]).unwrap()).collect();
        assert_eq!(left, right);
        for id in [7, 8, 9] { assert!((250..420).contains(&left.iter().filter(|&&v| v == id).count())); }
        assert_eq!(a.draws(), 1000);
    }

    #[test]
    fn nucleus_and_topk_exclude_their_respective_tails() {
        let mut s = TokenSampler::new(TokenSamplingPolicy { temperature: 1.0, top_p: 0.5, top_k: 2, seed: 9 }).unwrap();
        for _ in 0..100 { assert_eq!(s.select(&[3, 4, 5], &[0.0, -2.0, -3.0]), Ok(3)); }
        s = TokenSampler::new(TokenSamplingPolicy { top_p: 1.0, ..s.policy }).unwrap();
        let ids: Vec<_> = (0..100).map(|_| s.select(&[3, 4, 5], &[0.0, -0.01, -0.02]).unwrap()).collect();
        assert!(ids.contains(&3) && ids.contains(&4) && !ids.contains(&5));
    }

    #[test]
    fn cloning_retains_stream_position_across_generation_segments() {
        let mut s = TokenSampler::new(TokenSamplingPolicy { temperature: 1.0, top_p: 0.95, top_k: 2, seed: 1 }).unwrap();
        for _ in 0..17 { s.select(&[3, 4], &[0.0, -0.01]).unwrap(); }
        let mut resumed = s.clone();
        for _ in 0..100 { assert_eq!(s.select(&[3, 4], &[0.0, -0.01]), resumed.select(&[3, 4], &[0.0, -0.01])); }
        assert_eq!((s.rng_state(),s.draws()),(resumed.rng_state(),resumed.draws()));
    }

    #[test]
    fn invalid_policy_or_candidates_do_not_advance_random_state() {
        for p in [TokenSamplingPolicy { temperature: f64::NAN, ..Default::default() },
                  TokenSamplingPolicy { temperature: -1.0, ..Default::default() },
                  TokenSamplingPolicy { top_p: 0.0, ..Default::default() },
                  TokenSamplingPolicy { top_p: 1.01, ..Default::default() },
                  TokenSamplingPolicy { top_k: 0, ..Default::default() }] { assert!(TokenSampler::new(p).is_err()); }
        let mut s = TokenSampler::new(TokenSamplingPolicy { temperature: 1.0, top_p: 1.0, top_k: 2, seed: 7 }).unwrap();
        for (ids, logits) in [(vec![], vec![]), (vec![1], vec![0.0]),
            (vec![1,1],vec![0.0,-1.0]),(vec![1,2],vec![0.0,f32::NAN]),
            (vec![1,2],vec![-1.0,0.0])] { assert!(s.select(&ids,&logits).is_err()); }
        assert_eq!((s.rng_state(), s.draws()), (7, 0));
    }
}
