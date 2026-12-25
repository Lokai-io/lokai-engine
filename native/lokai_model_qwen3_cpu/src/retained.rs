use lokai_model_qwen36_session::{
    retained_work_input, work_session_contract, PreparedSessionTransition, Qwen35SessionLifecycle,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub(crate) struct RetainedWork {
    next: Qwen35SessionLifecycle,
    transition: PreparedSessionTransition,
    pub(crate) tokens: Vec<u32>,
    pub(crate) same_response: bool,
}

impl RetainedWork {
    pub(crate) fn prepare(
        current: &Qwen35SessionLifecycle,
        physical_rows: usize,
        contract: &[u8],
        input: &[u32],
    ) -> Result<Self, String> {
        if current.cache_rows() != physical_rows as u64 {
            return Err("qwen3_cpu_session_cache_out_of_sync".into());
        }
        let requested = work_session_contract(contract)?;
        // Do not discard a valid owner until the replacement is fully admitted.
        let next = if current.owner_rearm_required(&requested)? {
            Qwen35SessionLifecycle::new()
        } else {
            current.clone()
        };
        let transition = next.prepare(&requested.after_owner_rearm())?;
        let (tokens, same_response) = retained_work_input(contract, &transition, input)?;
        Ok(Self {
            next,
            transition,
            tokens,
            same_response,
        })
    }

    pub(crate) fn append(&self) -> bool {
        self.transition.continuation_append
    }

    pub(crate) fn rows_before(&self) -> usize {
        self.transition.cache_rows_before as usize
    }

    pub(crate) fn finish(
        mut self,
        generated: &[u32],
        cache_rows: usize,
        receipt: &mut Value,
    ) -> Result<Qwen35SessionLifecycle, String> {
        let terminal = generated.last().ok_or("qwen3_cpu_session_no_terminal")?;
        let expected = self
            .rows_before()
            .checked_add(self.tokens.len())
            .and_then(|rows| rows.checked_add(generated.len() - 1));
        if expected != Some(cache_rows)
            || receipt["cache_rows_after"].as_u64() != Some(cache_rows as u64)
            || receipt["full_depth_executed"].as_bool() != Some(true)
        {
            return Err("qwen3_cpu_session_commit_incomplete".into());
        }
        self.next
            .commit(&self.transition, cache_rows as u64, *terminal)?;
        receipt["cache_rows_before"] = json!(self.rows_before());
        receipt["pending_token_injected"] = json!(self.transition.pending_token.is_some());
        receipt["same_response_parent"] = json!(self.same_response);
        receipt["cross_request_kv_continuation"] =
            json!(self.transition.conversation_after.is_some());
        if let Some(active) = &self.transition.conversation_after {
            receipt["conversation_session"] = json!({
                "mode": if self.append() { "append" } else { "start" },
                "iteration": active.iteration,
                "session_id_sha256": format!("{:x}", Sha256::digest(active.session_id.as_bytes())),
                "cache_rows": cache_rows,
                "reused_rows": self.rows_before(),
                "appended_rows": self.tokens.len(),
                "avoided_cold_prefill_rows": self.rows_before(),
                "carried_terminal_rows": usize::from(self.transition.pending_token.is_some()),
                "stored_for_next_turn": true,
                "status": "retained_exact_native_state",
            });
        }
        Ok(self.next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(id: &str, iteration: u64, scope: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({"harness_session":{
            "schema_version": lokai_model_qwen36_session::QWEN35_HYBRID_SESSION_SCHEMA_V1,
            "mode": if iteration == 1 { "start" } else { "append" },
            "enabled": true, "reset": iteration == 1, "session_id":id,
            "iteration":iteration, "continuation_scope":scope,
        }}))
        .unwrap()
    }

    fn first() -> Qwen35SessionLifecycle {
        let plan =
            RetainedWork::prepare(&Default::default(), 0, &work("farm_notes", 1, ""), &[5, 6])
                .unwrap();
        let mut receipt = json!({"cache_rows_after":3, "full_depth_executed":true});
        let state = plan.finish(&[7, 8], 3, &mut receipt).unwrap();
        assert_eq!(receipt["conversation_session"]["reused_rows"], 0);
        assert_eq!(
            receipt["conversation_session"]["stored_for_next_turn"],
            true
        );
        state
    }

    #[test]
    fn failed_appends_preserve_a_valid_owner_and_terminal() {
        let state = first();
        for request in [
            work("other_job", 2, ""),
            work("farm_notes", 3, ""),
            work("farm_notes", 1, ""),
            work("farm_notes", 2, "invalid"),
        ] {
            assert!(RetainedWork::prepare(&state, 3, &request, &[9]).is_err());
        }
        let next = work("farm_notes", 2, "");
        assert!(RetainedWork::prepare(&state, 2, &next, &[9]).is_err());
        let plan = RetainedWork::prepare(&state, 3, &next, &[9, 10]).unwrap();
        assert_eq!(plan.tokens, [8, 9, 10]);
        let mut receipt = json!({"cache_rows_after":6, "full_depth_executed":true});
        let updated = plan.finish(&[11], 6, &mut receipt).unwrap();
        assert_eq!(receipt["conversation_session"]["reused_rows"], 3);
        assert_eq!(receipt["conversation_session"]["carried_terminal_rows"], 1);
        assert_eq!(receipt["conversation_session"]["appended_rows"], 3);
        assert!(RetainedWork::prepare(&updated, 6, &next, &[9]).is_err());
    }

    #[test]
    fn same_response_ignores_placeholder_other_work_rearms() {
        let state = first();
        let resume = work("farm_notes", 2, "same_response_parent");
        let plan = RetainedWork::prepare(&state, 3, &resume, &[99]).unwrap();
        assert_eq!(plan.tokens, [8]);
        assert!(plan.same_response);
        for request in [work("other_job", 1, ""), b"{}".to_vec()] {
            let plan = RetainedWork::prepare(&state, 3, &request, &[12]).unwrap();
            assert!(!plan.append());
            assert_eq!(plan.tokens, [12]);
            assert_eq!(plan.rows_before(), 0);
        }
    }

    #[test]
    fn incomplete_results_are_not_exported_as_reusable() {
        for (generated, rows, depth) in [
            (&[][..], 4, true),
            (&[9][..], 4, false),
            (&[9][..], 5, true),
        ] {
            let plan = RetainedWork::prepare(
                &first(),
                3,
                &work("farm_notes", 2, "same_response_parent"),
                &[1],
            )
            .unwrap();
            let mut receipt = json!({"cache_rows_after":rows, "full_depth_executed":depth});
            assert!(plan.finish(generated, rows, &mut receipt).is_err());
            assert!(receipt.get("conversation_session").is_none());
        }
    }
}
