use lokai_model_qwen36::{
    plan_qwen35_q4_context_capacity, qwen35_q4_full_attention_kv_bytes_per_lineage,
    qwen35_q4_mutable_linear_bytes_per_lineage, Qwen35Q4ContextCapacityRequest,
    QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS, QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
    QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS, QWEN35_Q4_ROW_SET_MAX_QUALIFIED_CONTEXT_ROWS,
};

const ROW_WORKING_BYTES: u64 = 1024 * 1024;

#[test]
fn model_context_and_hot_device_context_remain_distinct() {
    let plan = plan_qwen35_q4_context_capacity(Qwen35Q4ContextCapacityRequest {
        requested_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
        model_supported_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
        backend_qualified_context_rows: QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS,
        physical_width: 1,
        available_device_bytes: 24 * 1024 * 1024 * 1024,
        reserve_device_bytes: 4 * 1024 * 1024 * 1024,
    })
    .unwrap();

    assert_eq!(plan.model_supported_context_rows, 262_144);
    assert_eq!(plan.admitted_device_context_rows, 16_384);
    assert!(plan.limited_by_backend);
    assert!(!plan.limited_by_device_capacity);
    assert_eq!(
        plan.receipt()["durable_mission_evidence_owned_outside_device_kv"],
        true
    );
}

#[test]
fn device_pressure_reduces_only_the_hot_kv_admission() {
    let fixed = qwen35_q4_mutable_linear_bytes_per_lineage().unwrap() + ROW_WORKING_BYTES;
    let kv_per_row = qwen35_q4_full_attention_kv_bytes_per_lineage(1).unwrap();
    let reserve = 512 * 1024 * 1024;
    let plan = plan_qwen35_q4_context_capacity(Qwen35Q4ContextCapacityRequest {
        requested_context_rows: 8_192,
        model_supported_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
        backend_qualified_context_rows: QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS,
        physical_width: 1,
        available_device_bytes: reserve + fixed + kv_per_row * 1_000,
        reserve_device_bytes: reserve,
    })
    .unwrap();

    assert_eq!(plan.admitted_device_context_rows, 1_000);
    assert_eq!(plan.model_supported_context_rows, 262_144);
    assert!(plan.limited_by_device_capacity);
    assert_eq!(plan.receipt()["device_kv_paging_qualified"], false);
}

#[test]
fn unqualified_backend_context_claim_fails_closed() {
    assert!(
        plan_qwen35_q4_context_capacity(Qwen35Q4ContextCapacityRequest {
            requested_context_rows: QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS + 1,
            model_supported_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
            backend_qualified_context_rows: QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS + 1,
            physical_width: 1,
            available_device_bytes: 24 * 1024 * 1024 * 1024,
            reserve_device_bytes: 4 * 1024 * 1024 * 1024,
        })
        .is_err()
    );
}

#[test]
fn pb1_and_row_set_context_qualifications_remain_distinct() {
    assert_eq!(QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS, 16_384);
    assert_eq!(QWEN35_Q4_ROW_SET_MAX_QUALIFIED_CONTEXT_ROWS, 8_192);
    assert_eq!(QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS, 65_536);
}

#[test]
fn resident_capacity_does_not_raise_a_smaller_backend_limit() {
    // This tests the planner with synthetic free memory, not a device qualification.
    for limit in [8_192, 16_384, 32_768, 65_536] {
        let plan = plan_qwen35_q4_context_capacity(Qwen35Q4ContextCapacityRequest {
            requested_context_rows: 65_536,
            model_supported_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
            backend_qualified_context_rows: limit,
            physical_width: 1,
            available_device_bytes: 64 * 1024 * 1024 * 1024,
            reserve_device_bytes: 4 * 1024 * 1024 * 1024,
        })
        .unwrap();
        assert_eq!(plan.admitted_device_context_rows, limit);
        assert_eq!(plan.limited_by_backend, limit < 65_536);
        assert!(!plan.limited_by_device_capacity);
    }
}
