//! Translate a sealed work contract into the same native Warden as the larger models.
use lokai_prefill_engine::adaptive_completion::{
    AdaptiveCompletionContract, AdaptiveCompletionState, CompletionChannel,
};
use serde_json::Value;

#[derive(Debug)]
pub(crate) struct CpuWarden {
    contract: AdaptiveCompletionContract,
    state: AdaptiveCompletionState,
}

impl CpuWarden {
    pub(crate) fn from_work(
        raw: &[u8],
        requested: usize,
        maximum: usize,
        vocabulary: usize,
        adaptive: bool,
        channel: Option<CompletionChannel>,
    ) -> Result<Option<Self>, String> {
        let root: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
        let field = match root.get("schema_version").and_then(Value::as_str) {
            Some("lokai.adaptive_completion.v1" | "lokai.qwen35_adaptive_completion.v1") => {
                Some(&root)
            }
            _ => root
                .get("adaptive_completion")
                .or_else(|| root.get("warden")),
        };
        // Older CPU callers can submit fixed work without a completion contract.
        let Some(spec) = field else {
            return if channel.is_none() {
                Ok(None)
            } else {
                Err("missing_resume_contract".into())
            };
        };
        let enabled = spec
            .get("enabled")
            .and_then(Value::as_bool)
            .ok_or("warden_mode_missing")?;
        if !enabled {
            return if channel.is_none() && !adaptive {
                Ok(None)
            } else {
                Err("warden_mode_mismatch".into())
            };
        }
        if !adaptive || requested == 0 || maximum < requested {
            return Err("warden_bounds_invalid".into());
        }
        let contract =
            AdaptiveCompletionContract::from_json(&spec.to_string(), maximum, vocabulary)?;
        if contract.initial_decode_steps != requested
            || contract.continuation_enabled != (requested < maximum)
        {
            return Err("warden_bounds_mismatch".into());
        }
        let mut state = AdaptiveCompletionState::new(&contract);
        if let Some(previous) = channel {
            state.resume_channel(&contract, previous)?;
        }
        Ok(Some(Self { contract, state }))
    }

    pub(crate) fn observe(&mut self, token: u32, eos: bool) -> (bool, bool) {
        let token = token as usize;
        let stop = self.state.observe_next(&self.contract, token);
        let hidden = eos
            || self.contract.stop_token_ids.binary_search(&token).is_ok()
            || self.state.has_invalid_completion_control_token();
        (hidden, stop)
    }

    pub(crate) fn finish(
        mut self,
        count: usize,
    ) -> Result<(Value, Option<CompletionChannel>), &'static str> {
        if self.state.observed_token_history.len() != count || count == 0 {
            return Err("warden_token_count_mismatch");
        }
        self.state.finalize_budget(&self.contract);
        let channel = if self.state.terminated_by == "max_decode_steps" {
            self.state.channel(&self.contract)
        } else {
            None
        };
        Ok((self.state.as_json(&self.contract, count), channel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec() -> Value {
        json!({
            "schema_version":"lokai.adaptive_completion.v1","enabled":true,
            "initial_decode_steps":2,"continuation_enabled":true,"stop_token_ids":[9],
            "repeat_token_run_limit":3,"numeric_literal_token_ids":[5],
            "forbidden_completion_token_ids":[7],
        })
    }

    fn make(spec: &Value, channel: Option<CompletionChannel>) -> CpuWarden {
        CpuWarden::from_work(spec.to_string().as_bytes(), 2, 8, 12, true, channel)
            .unwrap()
            .unwrap()
    }

    #[test]
    fn repeat_guard_never_accepts_a_loop_or_confuses_a_numeric_literal_with_it() {
        let mut gate = make(&json!({"adaptive_completion": spec()}), None);
        for token in [5, 5, 5, 5, 2, 2] {
            assert_eq!(gate.observe(token, false), (false, false));
        }
        assert_eq!(gate.observe(2, false), (false, true));
        let (report, channel) = gate.finish(7).unwrap();
        assert_eq!(report["terminated_by"], "repeat_token_run");
        assert_eq!(report["completion_accepted"], false);
        assert_eq!(report["bounded_continuation_eligible"], false);
        assert!(channel.is_none());
    }

    #[test]
    fn forbidden_token_and_budget_are_not_eos() {
        let mut gate = make(&spec(), None);
        assert_eq!(gate.observe(7, false), (true, true));
        let report = gate.finish(1).unwrap().0;
        assert_eq!(report["terminated_by"], "invalid_completion_control_token");
        assert_eq!(report["completion_accepted"], false);
        let mut gate = make(&spec(), None);
        assert_eq!(gate.observe(1, false), (false, false));
        assert_eq!(
            gate.finish(1).unwrap().0["terminated_by"],
            "max_decode_steps"
        );
    }

    #[test]
    fn split_thought_preserves_ignored_stop_across_an_authorized_continuation() {
        let mut rules = spec();
        rules["think_open_token_id"] = json!(3);
        rules["think_close_token_id"] = json!(4);
        rules["require_think_close_before_stop"] = json!(true);
        let mut first = make(&rules, None);
        first.observe(3, false);
        assert_eq!(first.observe(9, true), (true, false));
        let channel = first.finish(2).unwrap().1.unwrap();
        let mut retry = make(&rules, Some(channel));
        assert_eq!(retry.observe(9, true), (true, true));
        assert_eq!(
            retry.finish(1).unwrap().0["terminated_by"],
            "repeat_token_run"
        );
        let mut next = make(&rules, Some(channel));
        assert_eq!(next.observe(4, false), (false, false));
        assert_eq!(next.observe(9, true), (true, true));
        let (result, channel) = next.finish(2).unwrap();
        assert_eq!(result["completion_accepted"], true);
        assert!(channel.is_none());
    }

    #[test]
    fn contractless_legacy_and_bad_bounds_are_distinct() {
        assert!(CpuWarden::from_work(b"{}", 1, 8, 12, true, None)
            .unwrap()
            .is_none());
        let raw = spec().to_string();
        assert!(CpuWarden::from_work(raw.as_bytes(), 1, 8, 12, true, None).is_err());
        assert!(CpuWarden::from_work(raw.as_bytes(), 2, 8, 9, true, None).is_err());
        assert!(CpuWarden::from_work(raw.as_bytes(), 2, 8, 12, false, None).is_err());
        let mut gate = make(&spec(), None);
        gate.observe(2, false);
        assert!(gate.finish(2).is_err());
    }
}
