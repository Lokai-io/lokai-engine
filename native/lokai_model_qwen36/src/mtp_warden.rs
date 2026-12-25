use serde_json::{json, Value};

pub const QWEN35_MTP_DRAFT_CAP_WARDEN_SCHEMA_V1: &str = "lokai.qwen35.mtp_draft_cap_warden.v1";
pub const QWEN35_MTP_EXECUTION_POLICY_SCHEMA_V1: &str = "lokai.qwen35.mtp_execution_policy.v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35MtpTaskClass {
    Default,
    Factual,
    Coding,
}

impl Qwen35MtpTaskClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Factual => "factual",
            Self::Coding => "coding",
        }
    }

    fn from_str(value: &str) -> Option<Self> {
        match value {
            "default" => Some(Self::Default),
            "factual" => Some(Self::Factual),
            "coding" => Some(Self::Coding),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35MtpExecutionPolicy {
    pub policy_id: String,
    pub task_class: Qwen35MtpTaskClass,
    pub draft_depth: usize,
}

impl Qwen35MtpExecutionPolicy {
    pub fn from_work_contract(
        work_contract: &[u8],
        expected_policy_id: &str,
        available_depth: usize,
    ) -> Result<Option<Self>, String> {
        let root: Value = serde_json::from_slice(work_contract)
            .map_err(|error| format!("qwen35_mtp_policy_contract_parse:{error}"))?;
        let root = root
            .as_object()
            .ok_or_else(|| "qwen35_mtp_policy_contract_not_object".to_string())?;
        let Some(value) = root.get("mtp_execution") else {
            return Ok(None);
        };
        let object = value
            .as_object()
            .ok_or_else(|| "qwen35_mtp_policy_not_object".to_string())?;
        const ALLOWED_FIELDS: [&str; 7] = [
            "schema_version",
            "enabled",
            "policy_id",
            "mode",
            "task_class",
            "draft_depth",
            "deterministic_greedy",
        ];
        if let Some(field) = object
            .keys()
            .find(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
        {
            return Err(format!("qwen35_mtp_policy_unexpected_field:{field}"));
        }
        if object.get("enabled").and_then(Value::as_bool) == Some(false) {
            return Ok(None);
        }
        let string = |field: &str| object.get(field).and_then(Value::as_str);
        if string("schema_version") != Some(QWEN35_MTP_EXECUTION_POLICY_SCHEMA_V1) {
            return Err("qwen35_mtp_policy_schema_mismatch".into());
        }
        if expected_policy_id.is_empty() || string("policy_id") != Some(expected_policy_id) {
            return Err("qwen35_mtp_policy_identity_mismatch".into());
        }
        if string("mode") != Some("prompt_boundary_once") {
            return Err("qwen35_mtp_policy_mode_unqualified".into());
        }
        if object.get("deterministic_greedy").and_then(Value::as_bool) != Some(true) {
            return Err("qwen35_mtp_policy_requires_deterministic_greedy".into());
        }
        let task_class = string("task_class")
            .and_then(Qwen35MtpTaskClass::from_str)
            .ok_or_else(|| "qwen35_mtp_policy_task_class_unqualified".to_string())?;
        let draft_depth = object
            .get("draft_depth")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value == 3 && *value <= available_depth)
            .ok_or_else(|| "qwen35_mtp_policy_draft_depth_unqualified".to_string())?;
        Ok(Some(Self {
            policy_id: expected_policy_id.to_owned(),
            task_class,
            draft_depth,
        }))
    }

    pub fn as_json(&self) -> Value {
        json!({
            "schema_version": QWEN35_MTP_EXECUTION_POLICY_SCHEMA_V1,
            "enabled": true,
            "policy_id": self.policy_id,
            "mode": "prompt_boundary_once",
            "task_class": self.task_class.as_str(),
            "draft_depth": self.draft_depth,
            "deterministic_greedy": true,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35MtpDraftCapContract {
    pub maximum_verified_depth: usize,
    pub minimum_profitable_depth: usize,
    pub minimum_speedup_basis_points: u32,
    pub regression_cooldown_tokens: u32,
}

impl Qwen35MtpDraftCapContract {
    pub fn depth_three_qualified() -> Self {
        Self {
            maximum_verified_depth: 3,
            minimum_profitable_depth: 2,
            minimum_speedup_basis_points: 10_200,
            regression_cooldown_tokens: 4,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(1..=4).contains(&self.maximum_verified_depth) {
            return Err(format!(
                "mtp_draft_cap_maximum_verified_depth_invalid:{}",
                self.maximum_verified_depth
            ));
        }
        if self.minimum_profitable_depth == 0
            || self.minimum_profitable_depth > self.maximum_verified_depth
        {
            return Err(format!(
                "mtp_draft_cap_minimum_profitable_depth_invalid:{}:max={}",
                self.minimum_profitable_depth, self.maximum_verified_depth
            ));
        }
        if self.minimum_speedup_basis_points < 10_000 {
            return Err(format!(
                "mtp_draft_cap_minimum_speedup_invalid:{}",
                self.minimum_speedup_basis_points
            ));
        }
        if self.regression_cooldown_tokens == 0 {
            return Err("mtp_draft_cap_regression_cooldown_empty".into());
        }
        Ok(())
    }

    pub fn as_json(&self) -> Value {
        json!({
            "maximum_verified_depth": self.maximum_verified_depth,
            "minimum_profitable_depth": self.minimum_profitable_depth,
            "minimum_speedup_basis_points": self.minimum_speedup_basis_points,
            "regression_cooldown_tokens": self.regression_cooldown_tokens,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35MtpDraftAdmission {
    pub route_qualified: bool,
    pub deterministic_greedy: bool,
    pub sidecar_ready: bool,
    pub target_transaction_ready: bool,
    pub available_depth: usize,
}

impl Qwen35MtpDraftAdmission {
    pub fn as_json(&self) -> Value {
        json!({
            "route_qualified": self.route_qualified,
            "deterministic_greedy": self.deterministic_greedy,
            "sidecar_ready": self.sidecar_ready,
            "target_transaction_ready": self.target_transaction_ready,
            "available_depth": self.available_depth,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35MtpDraftObservation {
    pub proposed_depth: usize,
    pub accepted_drafts: usize,
    pub sequential_equivalent_us: u64,
    pub candidate_us: u64,
    pub exact_greedy_tokens: bool,
    pub ordered_topk_ids_exact: bool,
    pub continuation_exact: bool,
    pub cache_commit_exact: bool,
    pub nonfinite_count: usize,
    pub hidden_fallback_count: usize,
}

impl Qwen35MtpDraftObservation {
    fn safety_exact(&self) -> bool {
        self.exact_greedy_tokens
            && self.ordered_topk_ids_exact
            && self.continuation_exact
            && self.cache_commit_exact
            && self.nonfinite_count == 0
            && self.hidden_fallback_count == 0
    }

    pub fn as_json(&self) -> Value {
        json!({
            "proposed_depth": self.proposed_depth,
            "accepted_drafts": self.accepted_drafts,
            "sequential_equivalent_us": self.sequential_equivalent_us,
            "candidate_us": self.candidate_us,
            "exact_greedy_tokens": self.exact_greedy_tokens,
            "ordered_topk_ids_exact": self.ordered_topk_ids_exact,
            "continuation_exact": self.continuation_exact,
            "cache_commit_exact": self.cache_commit_exact,
            "nonfinite_count": self.nonfinite_count,
            "hidden_fallback_count": self.hidden_fallback_count,
            "safety_exact": self.safety_exact(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35MtpDraftCapDecision {
    pub effective_depth: usize,
    pub reason: &'static str,
    pub cooldown_remaining: u32,
    pub safety_blocked: bool,
}

impl Qwen35MtpDraftCapDecision {
    pub fn as_json(&self) -> Value {
        json!({
            "effective_depth": self.effective_depth,
            "reason": self.reason,
            "cooldown_remaining": self.cooldown_remaining,
            "safety_blocked": self.safety_blocked,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35MtpDraftCapWarden {
    contract: Qwen35MtpDraftCapContract,
    preferred_depth: usize,
    effective_depth: usize,
    cooldown_remaining: u32,
    safety_blocked: bool,
    decision_count: u64,
    observation_count: u64,
    autoregressive_cooldown_tokens: u64,
    accepted_length_histogram: [u64; 5],
    last_reason: &'static str,
}

impl Qwen35MtpDraftCapWarden {
    pub fn new(contract: Qwen35MtpDraftCapContract) -> Result<Self, String> {
        contract.validate()?;
        Ok(Self {
            preferred_depth: contract.maximum_verified_depth,
            contract,
            effective_depth: 0,
            cooldown_remaining: 0,
            safety_blocked: false,
            decision_count: 0,
            observation_count: 0,
            autoregressive_cooldown_tokens: 0,
            accepted_length_histogram: [0; 5],
            last_reason: "not_admitted",
        })
    }

    pub fn admit(&mut self, admission: &Qwen35MtpDraftAdmission) -> Qwen35MtpDraftCapDecision {
        self.decision_count = self.decision_count.saturating_add(1);
        let (depth, reason) = if self.safety_blocked {
            (0, "safety_gate_blocked")
        } else if !admission.route_qualified {
            (0, "route_not_qualified")
        } else if !admission.deterministic_greedy {
            (0, "non_greedy_decode")
        } else if !admission.sidecar_ready {
            (0, "drafter_sidecar_not_ready")
        } else if !admission.target_transaction_ready {
            (0, "target_transaction_not_ready")
        } else if self.cooldown_remaining > 0 {
            (0, "autoregressive_cooldown")
        } else {
            let depth = self
                .preferred_depth
                .min(self.contract.maximum_verified_depth)
                .min(admission.available_depth);
            if depth < self.contract.minimum_profitable_depth {
                (0, "insufficient_profitable_depth")
            } else {
                (depth, "qualified_speculative_depth")
            }
        };
        self.effective_depth = depth;
        self.last_reason = reason;
        self.decision()
    }

    pub fn observe(
        &mut self,
        observation: &Qwen35MtpDraftObservation,
    ) -> Result<Qwen35MtpDraftCapDecision, String> {
        if self.effective_depth == 0 {
            return Err("mtp_draft_cap_observation_without_active_draft".into());
        }
        if observation.proposed_depth != self.effective_depth {
            return Err(format!(
                "mtp_draft_cap_observed_depth_mismatch:{}!={}",
                observation.proposed_depth, self.effective_depth
            ));
        }
        if observation.accepted_drafts > observation.proposed_depth {
            return Err(format!(
                "mtp_draft_cap_accepted_depth_invalid:{}>{}",
                observation.accepted_drafts, observation.proposed_depth
            ));
        }
        self.observation_count = self.observation_count.saturating_add(1);
        self.accepted_length_histogram[observation.accepted_drafts] =
            self.accepted_length_histogram[observation.accepted_drafts].saturating_add(1);

        if !observation.safety_exact() {
            self.safety_blocked = true;
            self.effective_depth = 0;
            self.last_reason = "safety_gate_failed";
            return Ok(self.decision());
        }

        let timing_valid = observation.sequential_equivalent_us > 0 && observation.candidate_us > 0;
        let profitable = timing_valid
            && u128::from(observation.sequential_equivalent_us).saturating_mul(10_000)
                >= u128::from(observation.candidate_us)
                    .saturating_mul(u128::from(self.contract.minimum_speedup_basis_points));
        if !profitable || observation.accepted_drafts < self.contract.minimum_profitable_depth {
            self.preferred_depth = self.contract.maximum_verified_depth;
            self.effective_depth = 0;
            self.cooldown_remaining = self.contract.regression_cooldown_tokens;
            self.last_reason = if !timing_valid {
                "invalid_wall_measurement"
            } else if !profitable {
                "speculation_not_profitable"
            } else {
                "acceptance_below_profitable_depth"
            };
            return Ok(self.decision());
        }

        self.cooldown_remaining = 0;
        if observation.accepted_drafts == observation.proposed_depth {
            self.preferred_depth = observation
                .proposed_depth
                .saturating_add(1)
                .min(self.contract.maximum_verified_depth);
            self.effective_depth = self.preferred_depth;
            self.last_reason = "profitable_full_acceptance";
        } else {
            self.preferred_depth = observation
                .accepted_drafts
                .min(self.contract.maximum_verified_depth);
            self.effective_depth = self.preferred_depth;
            self.last_reason = "profitable_partial_acceptance";
        }
        Ok(self.decision())
    }

    pub fn observe_autoregressive_token(&mut self) -> Qwen35MtpDraftCapDecision {
        self.autoregressive_cooldown_tokens = self.autoregressive_cooldown_tokens.saturating_add(1);
        if self.safety_blocked {
            self.effective_depth = 0;
            self.last_reason = "safety_gate_blocked";
            return self.decision();
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        }
        self.effective_depth = 0;
        self.last_reason = if self.cooldown_remaining == 0 {
            "cooldown_complete_retry_available"
        } else {
            "autoregressive_cooldown"
        };
        self.decision()
    }

    pub fn decision(&self) -> Qwen35MtpDraftCapDecision {
        Qwen35MtpDraftCapDecision {
            effective_depth: self.effective_depth,
            reason: self.last_reason,
            cooldown_remaining: self.cooldown_remaining,
            safety_blocked: self.safety_blocked,
        }
    }

    pub fn as_json(&self) -> Value {
        json!({
            "schema_version": QWEN35_MTP_DRAFT_CAP_WARDEN_SCHEMA_V1,
            "contract": self.contract.as_json(),
            "preferred_depth": self.preferred_depth,
            "effective_depth": self.effective_depth,
            "cooldown_remaining": self.cooldown_remaining,
            "safety_blocked": self.safety_blocked,
            "decision_count": self.decision_count,
            "observation_count": self.observation_count,
            "autoregressive_cooldown_tokens": self.autoregressive_cooldown_tokens,
            "accepted_length_histogram": {
                "0": self.accepted_length_histogram[0],
                "1": self.accepted_length_histogram[1],
                "2": self.accepted_length_histogram[2],
                "3": self.accepted_length_histogram[3],
                "4": self.accepted_length_histogram[4],
            },
            "last_reason": self.last_reason,
            "generation_completion_owned_elsewhere": true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admission() -> Qwen35MtpDraftAdmission {
        Qwen35MtpDraftAdmission {
            route_qualified: true,
            deterministic_greedy: true,
            sidecar_ready: true,
            target_transaction_ready: true,
            available_depth: 3,
        }
    }

    fn exact_observation(
        proposed_depth: usize,
        accepted_drafts: usize,
        baseline_us: u64,
        candidate_us: u64,
    ) -> Qwen35MtpDraftObservation {
        Qwen35MtpDraftObservation {
            proposed_depth,
            accepted_drafts,
            sequential_equivalent_us: baseline_us,
            candidate_us,
            exact_greedy_tokens: true,
            ordered_topk_ids_exact: true,
            continuation_exact: true,
            cache_commit_exact: true,
            nonfinite_count: 0,
            hidden_fallback_count: 0,
        }
    }

    #[test]
    fn qualified_route_starts_at_verified_depth_three() {
        let mut warden =
            Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())
                .unwrap();
        let decision = warden.admit(&admission());
        assert_eq!(decision.effective_depth, 3);
        assert_eq!(decision.reason, "qualified_speculative_depth");
    }

    #[test]
    fn safety_failure_blocks_future_speculation() {
        let mut warden =
            Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())
                .unwrap();
        warden.admit(&admission());
        let mut observation = exact_observation(3, 3, 110_000, 80_000);
        observation.ordered_topk_ids_exact = false;
        let decision = warden.observe(&observation).unwrap();
        assert_eq!(decision.effective_depth, 0);
        assert!(decision.safety_blocked);
        assert_eq!(warden.admit(&admission()).reason, "safety_gate_blocked");
    }

    #[test]
    fn wall_regression_enters_cooldown_then_retries() {
        let mut warden =
            Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())
                .unwrap();
        warden.admit(&admission());
        let decision = warden
            .observe(&exact_observation(3, 3, 100_000, 99_000))
            .unwrap();
        assert_eq!(decision.effective_depth, 0);
        assert_eq!(decision.reason, "speculation_not_profitable");
        for _ in 0..4 {
            warden.observe_autoregressive_token();
        }
        assert_eq!(warden.admit(&admission()).effective_depth, 3);
    }

    #[test]
    fn profitable_full_acceptance_keeps_depth_three() {
        let mut warden =
            Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())
                .unwrap();
        warden.admit(&admission());
        let decision = warden
            .observe(&exact_observation(3, 3, 110_000, 81_000))
            .unwrap();
        assert_eq!(decision.effective_depth, 3);
        assert_eq!(decision.reason, "profitable_full_acceptance");
    }

    #[test]
    fn profitable_partial_acceptance_reduces_then_reprobes() {
        let mut warden =
            Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())
                .unwrap();
        warden.admit(&admission());
        let decision = warden
            .observe(&exact_observation(3, 2, 110_000, 81_000))
            .unwrap();
        assert_eq!(decision.effective_depth, 2);
        assert_eq!(warden.admit(&admission()).effective_depth, 2);
        let decision = warden
            .observe(&exact_observation(2, 2, 80_000, 60_000))
            .unwrap();
        assert_eq!(decision.effective_depth, 3);
    }

    #[test]
    fn one_accepted_draft_uses_autoregressive_cooldown() {
        let mut warden =
            Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())
                .unwrap();
        warden.admit(&admission());
        let decision = warden
            .observe(&exact_observation(3, 1, 110_000, 80_000))
            .unwrap();
        assert_eq!(decision.effective_depth, 0);
        assert_eq!(decision.reason, "acceptance_below_profitable_depth");
        assert_eq!(decision.cooldown_remaining, 4);
    }

    #[test]
    fn prompt_boundary_policy_admits_only_qualified_classes() {
        let policy_id = "policy.qwen36.q4.mtp.prompt_boundary.v1";
        let work = serde_json::to_vec(&json!({
            "adaptive_completion": {"enabled": false},
            "mtp_execution": {
                "schema_version": QWEN35_MTP_EXECUTION_POLICY_SCHEMA_V1,
                "enabled": true,
                "policy_id": policy_id,
                "mode": "prompt_boundary_once",
                "task_class": "coding",
                "draft_depth": 3,
                "deterministic_greedy": true,
            }
        }))
        .unwrap();
        let policy = Qwen35MtpExecutionPolicy::from_work_contract(&work, policy_id, 3)
            .unwrap()
            .unwrap();
        assert_eq!(policy.task_class, Qwen35MtpTaskClass::Coding);
        assert_eq!(policy.draft_depth, 3);

        let blocked = String::from_utf8(work)
            .unwrap()
            .replace("coding", "runtime_explanation");
        assert!(
            Qwen35MtpExecutionPolicy::from_work_contract(blocked.as_bytes(), policy_id, 3)
                .unwrap_err()
                .contains("task_class_unqualified")
        );
    }

    #[test]
    fn absent_or_explicitly_disabled_policy_keeps_ordinary_decode() {
        let policy_id = "policy.qwen36.q4.mtp.prompt_boundary.v1";
        assert!(
            Qwen35MtpExecutionPolicy::from_work_contract(b"{}", policy_id, 3)
                .unwrap()
                .is_none()
        );
        assert!(Qwen35MtpExecutionPolicy::from_work_contract(
            br#"{"mtp_execution":{"enabled":false}}"#,
            policy_id,
            3
        )
        .unwrap()
        .is_none());
    }
}
