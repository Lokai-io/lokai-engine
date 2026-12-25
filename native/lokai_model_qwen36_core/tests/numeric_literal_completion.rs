use lokai_model_qwen36_core::{Qwen35AdaptiveCompletionContract, Qwen35AdaptiveCompletionState};
use lokai_runtime_core::{AdaptiveCompletionContract, AdaptiveCompletionState};
use serde_json::json;

fn contract(numeric: bool, forbidden: bool) -> String {
    json!({"schema_version":"lokai.qwen35_adaptive_completion.v1", "enabled":true,
        "min_decode_steps":1, "initial_decode_steps":256, "stop_token_ids":[99],
        "numeric_literal_token_ids":if numeric { vec![15] } else { vec![] },
        "forbidden_completion_token_ids":if forbidden { vec![15] } else { vec![] },
        "structural_repeat_cycles":6}).to_string()
}

#[test]
fn both_wardens_complete_numeric_literal_without_disabling_word_loop_checks() {
    for (tokens, reason) in [
        ([vec![10], vec![15; 64], vec![11, 99]].concat(), "accepted_stop_token"),
        ([vec![15; 64], vec![12; 8]].concat(), "repeat_token_run"),
    ] {
        let raw = contract(true, false);
        let core = AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
        let dense = Qwen35AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
        let mut a = AdaptiveCompletionState::new(&core);
        let mut b = Qwen35AdaptiveCompletionState::new(&dense);
        for index in 0..tokens.len() {
            let ca = a.observe_next(&core, tokens[index]);
            let cb = b.observe(&dense, &tokens[..=index]);
            assert_eq!(ca, cb);
            if ca { break; }
        }
        assert_eq!(a.terminated_by, reason);
        assert_eq!(b.terminated_by, reason);
        assert_eq!(a.as_json(&core, tokens.len())["literal_repetition"]["numeric_token_observations"], 64);
    }
}

#[test]
fn numeric_policy_does_not_override_forbidden_controls_or_budget_exhaustion() {
    let raw = contract(true, true);
    let core = AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
    let dense = Qwen35AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
    let mut a = AdaptiveCompletionState::new(&core);
    let mut b = Qwen35AdaptiveCompletionState::new(&dense);
    assert!(a.observe_next(&core, 15));
    assert!(b.observe(&dense, &[15]));
    assert_eq!(a.terminated_by, "invalid_completion_control_token");
    assert_eq!(b.terminated_by, "invalid_completion_control_token");
    let raw = contract(true, false);
    let core = AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
    let dense = Qwen35AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
    let mut a = AdaptiveCompletionState::new(&core);
    let mut b = Qwen35AdaptiveCompletionState::new(&dense);
    for index in 1..=256 {
        assert!(!a.observe_next(&core, 15));
        assert!(!b.observe(&dense, &vec![15; index]));
    }
    a.finalize_budget(&core);
    b.finalize_budget(&dense);
    assert_ne!(a.terminated_by, "accepted_stop_token");
    assert_ne!(b.terminated_by, "accepted_stop_token");
}

#[test]
fn legacy_policy_still_reproduces_the_eight_digit_false_positive() {
    let raw = contract(false, false);
    let core = AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
    let dense = Qwen35AdaptiveCompletionContract::from_json(&raw, 256, 128).unwrap();
    let mut a = AdaptiveCompletionState::new(&core);
    let mut b = Qwen35AdaptiveCompletionState::new(&dense);
    for index in 1..=8 {
        assert_eq!(a.observe_next(&core, 15), index == 8);
        assert_eq!(b.observe(&dense, &vec![15; index]), index == 8);
    }
    assert_eq!(a.terminated_by, "repeat_token_run");
    assert_eq!(b.terminated_by, "repeat_token_run");
}

#[test]
fn malformed_literal_ids_cannot_silently_claim_an_active_policy() {
    for value in [json!(true), json!([true]), json!([128]), json!([-1])] {
        let mut raw: serde_json::Value = serde_json::from_str(&contract(true, false)).unwrap();
        raw["numeric_literal_token_ids"] = value;
        assert!(AdaptiveCompletionContract::from_json(&raw.to_string(), 256, 128).is_err());
        assert!(Qwen35AdaptiveCompletionContract::from_json(&raw.to_string(), 256, 128).is_err());
    }
}
