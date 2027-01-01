//! Standard Qwen3 Vulkan candidate for the whole-session runtime host.
//! The module owns GPU work and KV; the host owns admission and release policy.
#![deny(unsafe_op_in_unsafe_fn)]

mod authority;
pub mod route;
mod runtime;

use lokai_model_qwen3_vulkan::verified::{Q4_ID, Q4_MANIFEST, Q8_ID, Q8_MANIFEST};
use lokai_runtime_abi::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const BUILD: [u8; 32] = *include_bytes!(concat!(env!("OUT_DIR"), "/closure.sha256"));
const BACKEND: &str = "vulkan";
const MODEL: &str = if cfg!(feature = "q4") { Q4_ID } else { Q8_ID };
const IDENTITY: &str = if cfg!(feature = "q4") {
    Q4_MANIFEST
} else {
    Q8_MANIFEST
};
const QTYPE: &str = if cfg!(feature = "q4") { "Q4_0" } else { "Q8_0" };
const MODULE: &str = if cfg!(feature = "q4") {
    "lokai.model.qwen3_4b_instruct_2507.q4_0.vulkan"
} else {
    "lokai.model.qwen3_4b_instruct_2507.q8.vulkan"
};
const PATH: &str = if cfg!(feature = "q4") {
    "qwen3_dense.q4_0.vulkan.spine"
} else {
    "qwen3_dense.q8.vulkan.spine"
};
const CAPS: u64 = LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
    | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
    | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS;

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash(slice: &[u8]) -> [u8; 32] {
    Sha256::digest(slice).into()
}

fn manifest() -> &'static [u8] {
    static MANIFEST: OnceLock<Vec<u8>> = OnceLock::new();
    MANIFEST.get_or_init(|| serde_json::to_vec(&json!({
        "schema":"lokai.runtime_module_abi.v1","abi_version":1,
        "module_id": MODULE, "runtime_path_id": PATH, "model_ids":[MODEL],
        "identity_manifest_sha256":IDENTITY, "architecture_ids":["standard_qwen3"],
        "backend_ids":["vulkan"],"qtypes":[QTYPE],"phase_path_ids":["phase.qwen3.vulkan_session"],
        "policy_ids":["policy.qwen3.vulkan.candidate"],"readiness":"native_session_execution_candidate",
        "ownership":{
            "sealed_phase_a_activation":true,"per_work_phase_a_authority_reseal":true,
            "cross_request_kv_continuation":true,"vulkan_resident_graph":true,"phase_a_hardware_snapshot":true,
            "numeric_literal_repetition":true,"vulkan_q8_history":true,
            "mlf_catalog":true,"persistent_activation_owner":true,"reusable_sequential_owner":true,
            "independent_work_state_rearm":true,"persistent_kv":true,"native_token_feedback":true,
            "terminal_prompt_output_head_only":true,"native_stop_token_control":true,
            "nonfinite_fail_closed":true,"result_commit":true
        },
        "execution_limits":{"row_count":1, "maximum_context_rows":262144,
            "maximum_topk_trace_width":0,"mission_completion_hard_cap":false},
        "trace":{"topk":{"supported":false},"tensor_touch":{"supported":false}},
        "cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_tile_and_token_boundaries"},
        "execution_assurance":{"full_lokai_trusted_runtime_claimed":false,"production_admission":false,
            "sequential_work_units_require_result_release":true,"python_hot_callback":false,
            "monolith_callback":false,"torch_runtime_dependency":false}
    })).expect("module manifest"))
}
