use lokai_backend_vulkan::capacity::{
    admit_vulkan_capacity, VulkanCapacityPolicy, VulkanCapacityProfile, VulkanMemoryArchitecture,
};
use lokai_model_qwen36::{plan_qwen_vulkan_session, QwenVulkanSessionDemand};
use serde_json::{json, Value};
use std::path::Path;

fn field(root: &Value, name: &str) -> Result<u64, String> {
    root.get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing_or_invalid_u64:{name}"))
}

fn optional_field(root: &Value, name: &str) -> Result<Option<u64>, String> {
    match root.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("invalid_optional_u64:{name}")),
    }
}

fn run(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("input_read_failed:{error}"))?;
    let root: Value =
        serde_json::from_slice(&bytes).map_err(|error| format!("input_parse_failed:{error}"))?;
    if !matches!(
        root.get("schema_version").and_then(Value::as_str),
        Some("lokai.qwen36_vulkan_session_request.v1")
            | Some("lokai.qwen36_vulkan_session_request.v2")
    ) {
        return Err("schema_version_mismatch".to_string());
    }
    let architecture = match root
        .get("memory_architecture")
        .and_then(Value::as_str)
        .unwrap_or("")
    {
        "unified" => VulkanMemoryArchitecture::Unified,
        "discrete" => VulkanMemoryArchitecture::Discrete,
        value => return Err(format!("memory_architecture_invalid:{value}")),
    };
    let profile = VulkanCapacityProfile {
        host_total_bytes: field(&root, "host_total_bytes")?,
        host_available_bytes: field(&root, "host_available_bytes")?,
        device_heap_bytes: field(&root, "device_heap_bytes")?,
        maximum_single_allocation_bytes: field(&root, "maximum_single_allocation_bytes")?,
        host_logical_threads: u16::try_from(field(&root, "host_logical_threads")?)
            .map_err(|_| "host_logical_threads_overflow".to_string())?,
        memory_architecture: architecture,
    };
    let policy = VulkanCapacityPolicy {
        host_headroom_bytes: field(&root, "host_headroom_bytes")?,
        device_reserve_bytes: field(&root, "device_reserve_bytes")?,
        operator_device_ceiling_bytes: optional_field(&root, "operator_device_ceiling_bytes")?,
    };
    let legacy_baseline_source_readers = if root
        .get("parallel_source_pair_proven")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        2
    } else {
        1
    };
    let demand = QwenVulkanSessionDemand {
        body_owner_device_bytes: field(&root, "body_owner_device_bytes")?,
        largest_body_allocation_bytes: field(&root, "largest_body_allocation_bytes")?,
        recurrent_state_total_bytes: field(&root, "recurrent_state_total_bytes")?,
        recurrent_state_unit_bytes: field(&root, "recurrent_state_unit_bytes")?,
        recurrent_state_window_bytes: field(&root, "recurrent_state_window_bytes")?,
        full_attention_cache_total_bytes: field(&root, "full_attention_cache_total_bytes")?,
        full_attention_cache_unit_bytes: field(&root, "full_attention_cache_unit_bytes")?,
        full_attention_cache_window_bytes: field(&root, "full_attention_cache_window_bytes")?,
        packed_output_head_bytes: field(&root, "packed_output_head_bytes")?,
        output_head_segment_bytes: field(&root, "output_head_segment_bytes")?,
        trace_host_bytes: field(&root, "trace_host_bytes")?,
        desired_source_readers: u16::try_from(field(&root, "desired_source_readers")?)
            .map_err(|_| "desired_source_readers_overflow".to_string())?,
        baseline_source_reader_count: u16::try_from(
            optional_field(&root, "baseline_source_reader_count")?
                .unwrap_or(legacy_baseline_source_readers),
        )
        .map_err(|_| "baseline_source_reader_count_overflow".to_string())?,
        proven_source_reader_count: u16::try_from(
            optional_field(&root, "proven_source_reader_count")?
                .unwrap_or(legacy_baseline_source_readers),
        )
        .map_err(|_| "proven_source_reader_count_overflow".to_string())?,
        additional_device_bytes_per_source_reader: optional_field(
            &root,
            "additional_device_bytes_per_source_reader",
        )?
        .unwrap_or(0),
        prefer_source_throughput: root
            .get("prefer_source_throughput")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    let admission = admit_vulkan_capacity(&profile, &policy)
        .map_err(|error| format!("capacity_admission_failed:{error}"))?;
    let plan = plan_qwen_vulkan_session(&admission, &demand)
        .map_err(|error| format!("session_plan_failed:{error}"))?;

    Ok(json!({
        "schema_version": "lokai.qwen36_vulkan_session_decision.v1",
        "passed": true,
        "request_path": path,
        "capacity_admission": {
            "host_budget_bytes": admission.host_budget_bytes,
            "device_budget_bytes": admission.device_budget_bytes,
            "hardware_device_budget_bytes": admission.hardware_device_budget_bytes,
            "operator_ceiling_applied": admission.operator_ceiling_applied,
            "maximum_single_allocation_bytes": admission.maximum_single_allocation_bytes,
            "host_logical_threads": admission.host_logical_threads,
            "memory_architecture": match admission.memory_architecture {
                VulkanMemoryArchitecture::Unified => "unified",
                VulkanMemoryArchitecture::Discrete => "discrete",
            },
        },
        "session_plan": plan.receipt_json(),
    }))
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_default();
    if path.is_empty() {
        eprintln!("usage: audit_vulkan_session_plan REQUEST.json");
        std::process::exit(2);
    }
    match run(Path::new(&path)) {
        Ok(receipt) => println!("{}", serde_json::to_string_pretty(&receipt).unwrap()),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
