//! Hardware-aware admission for independent Qwen3.5/3.6/3.8 Q4 lineages.
//!
//! Logical prompt breadth may be much larger than the device-resident row
//! wave. The planner keeps that distinction explicit because hybrid linear
//! attention carries substantial mutable recurrent state per lineage.

use lokai_backend_cuda::kv_cache_dtype::KvCacheDtype;
use lokai_backend_cuda::q1_full_block_contract::{
    Q1_FULL_BLOCK_KV_SIZE, Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS,
};
use lokai_backend_cuda::q1_linear_attention_contract::{
    Q1_LINEAR_CONV_KERNEL, Q1_LINEAR_QKV_DIM, Q1_LINEAR_RECURRENT_VALUES,
};
use lokai_backend_cuda::q1_token_body_contract::{
    Q1_TOKEN_BODY_FULL_BLOCK_COUNT, Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
};
use serde_json::{json, Value};
use std::mem::size_of;

pub const QWEN35_Q4_ROW_SET_MAX_QUALIFIED_PHYSICAL_WIDTH: usize = 8;
pub const QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS: u64 = 262_144;
pub const QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS: u64 = 16_384;
pub const QWEN35_Q4_ROW_SET_MAX_QUALIFIED_CONTEXT_ROWS: u64 = Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS;
pub const QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS: u64 = 65_536;
const HIDDEN_SIZE: u64 = 5_120;
const ROW_WORKING_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35Q4ContextCapacityRequest {
    pub requested_context_rows: u64,
    pub model_supported_context_rows: u64,
    pub backend_qualified_context_rows: u64,
    pub physical_width: usize,
    /// Free device bytes measured after immutable model activation.
    pub available_device_bytes: u64,
    /// Headroom retained for the active service, CUDA, and Warden repair.
    pub reserve_device_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Q4ContextCapacityPlan {
    pub kv_storage_dtype: KvCacheDtype,
    pub requested_context_rows: u64,
    pub admitted_device_context_rows: u64,
    pub model_supported_context_rows: u64,
    pub backend_qualified_context_rows: u64,
    pub device_capacity_context_rows: u64,
    pub physical_width: usize,
    pub fixed_device_bytes_per_lineage: u64,
    pub full_attention_kv_bytes_per_row: u64,
    pub admitted_device_bytes: u64,
    pub available_device_bytes: u64,
    pub reserve_device_bytes: u64,
    pub limited_by_model: bool,
    pub limited_by_backend: bool,
    pub limited_by_device_capacity: bool,
}

impl Qwen35Q4ContextCapacityPlan {
    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_context_capacity.v1",
            "owner": "lokai_model_qwen36::q4_row_set",
            "kv_storage_dtype": self.kv_storage_dtype.name(),
            "requested_context_rows": self.requested_context_rows,
            "admitted_device_context_rows": self.admitted_device_context_rows,
            "model_supported_context_rows": self.model_supported_context_rows,
            "backend_qualified_context_rows": self.backend_qualified_context_rows,
            "device_capacity_context_rows": self.device_capacity_context_rows,
            "physical_width": self.physical_width,
            "fixed_device_bytes_per_lineage": self.fixed_device_bytes_per_lineage,
            "full_attention_kv_bytes_per_row": self.full_attention_kv_bytes_per_row,
            "admitted_device_bytes": self.admitted_device_bytes,
            "available_device_bytes": self.available_device_bytes,
            "reserve_device_bytes": self.reserve_device_bytes,
            "limited_by_model": self.limited_by_model,
            "limited_by_backend": self.limited_by_backend,
            "limited_by_device_capacity": self.limited_by_device_capacity,
            "model_context_redefined_by_device_admission": false,
            "device_hot_context_is_execution_capacity": true,
            "durable_mission_evidence_owned_outside_device_kv": true,
            "device_kv_paging_qualified": false,
            "python_used": false,
            "monolith_callback": false,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35Q4RowSetCapacityRequest {
    pub logical_width: usize,
    pub maximum_context_rows_per_lineage: u64,
    /// Free device bytes measured after immutable model activation.
    pub available_device_bytes: u64,
    /// Headroom retained for the active service, CUDA, and Warden repair.
    pub reserve_device_bytes: u64,
    pub maximum_physical_width: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Q4RowSetCapacityPlan {
    pub logical_width: usize,
    pub physical_width: usize,
    pub wave_count: usize,
    pub maximum_context_rows_per_lineage: u64,
    pub mutable_linear_bytes_per_lineage: u64,
    pub full_attention_kv_bytes_per_lineage: u64,
    pub working_bytes_per_lineage: u64,
    pub total_bytes_per_lineage: u64,
    pub admitted_device_bytes: u64,
    pub available_device_bytes: u64,
    pub reserve_device_bytes: u64,
    pub limited_by_device_capacity: bool,
    pub limited_by_qualified_width: bool,
}

impl Qwen35Q4RowSetCapacityPlan {
    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_row_set_capacity.v1",
            "owner": "lokai_model_qwen36::q4_row_set",
            "logical_width": self.logical_width,
            "physical_width": self.physical_width,
            "wave_count": self.wave_count,
            "maximum_context_rows_per_lineage": self.maximum_context_rows_per_lineage,
            "mutable_linear_bytes_per_lineage": self.mutable_linear_bytes_per_lineage,
            "full_attention_kv_bytes_per_lineage": self.full_attention_kv_bytes_per_lineage,
            "working_bytes_per_lineage": self.working_bytes_per_lineage,
            "total_bytes_per_lineage": self.total_bytes_per_lineage,
            "admitted_device_bytes": self.admitted_device_bytes,
            "available_device_bytes": self.available_device_bytes,
            "reserve_device_bytes": self.reserve_device_bytes,
            "limited_by_device_capacity": self.limited_by_device_capacity,
            "limited_by_qualified_width": self.limited_by_qualified_width,
            "logical_breadth_preserved": true,
            "static_residency_width": false,
            "python_used": false,
            "monolith_callback": false,
        })
    }
}

pub fn qwen35_q4_mutable_linear_bytes_per_lineage() -> Result<u64, String> {
    let tail_values = Q1_LINEAR_CONV_KERNEL
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(Q1_LINEAR_QKV_DIM))
        .ok_or_else(|| "qwen35_q4_row_set_linear_tail_overflow".to_string())?;
    let values_per_block = tail_values
        .checked_add(Q1_LINEAR_RECURRENT_VALUES)
        .ok_or_else(|| "qwen35_q4_row_set_linear_values_overflow".to_string())?;
    values_per_block
        .checked_mul(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT)
        .and_then(|values| values.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| "qwen35_q4_row_set_linear_bytes_overflow".to_string())
}

pub fn qwen35_q4_full_attention_kv_bytes_per_lineage(
    maximum_context_rows: u64,
) -> Result<u64, String> {
    qwen35_q4_full_attention_kv_bytes_with_dtype(maximum_context_rows, KvCacheDtype::F32)
}

pub fn qwen35_q4_full_attention_kv_bytes_with_dtype(
    maximum_context_rows: u64,
    dtype: KvCacheDtype,
) -> Result<u64, String> {
    maximum_context_rows
        .checked_mul(Q1_TOKEN_BODY_FULL_BLOCK_COUNT)
        .and_then(|values| values.checked_mul(2))
        .and_then(|values| values.checked_mul(Q1_FULL_BLOCK_KV_SIZE))
        .and_then(|values| values.checked_mul(dtype.element_bytes() as u64))
        .ok_or_else(|| "qwen35_q4_row_set_kv_bytes_overflow".to_string())
}

pub fn plan_qwen35_q4_context_capacity(
    request: Qwen35Q4ContextCapacityRequest,
) -> Result<Qwen35Q4ContextCapacityPlan, String> {
    plan_qwen35_q4_context_capacity_with_dtype(request, KvCacheDtype::F32)
}

pub fn plan_qwen35_q4_context_capacity_with_dtype(
    request: Qwen35Q4ContextCapacityRequest,
    dtype: KvCacheDtype,
) -> Result<Qwen35Q4ContextCapacityPlan, String> {
    if request.requested_context_rows == 0
        || request.model_supported_context_rows == 0
        || request.backend_qualified_context_rows == 0
        || request.backend_qualified_context_rows > QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS
        || request.physical_width == 0
        || request.physical_width > QWEN35_Q4_ROW_SET_MAX_QUALIFIED_PHYSICAL_WIDTH
        || request.available_device_bytes <= request.reserve_device_bytes
    {
        return Err("qwen35_q4_context_capacity_request_invalid".into());
    }
    let mutable_linear_bytes_per_lineage = qwen35_q4_mutable_linear_bytes_per_lineage()?;
    let hidden_working_bytes = HIDDEN_SIZE
        .checked_mul(size_of::<f32>() as u64)
        .and_then(|bytes| bytes.checked_mul(4))
        .ok_or_else(|| "qwen35_q4_context_hidden_working_overflow".to_string())?;
    let working_bytes_per_lineage = ROW_WORKING_BYTES.max(hidden_working_bytes);
    let fixed_device_bytes_per_lineage = mutable_linear_bytes_per_lineage
        .checked_add(working_bytes_per_lineage)
        .ok_or_else(|| "qwen35_q4_context_fixed_bytes_overflow".to_string())?;
    let full_attention_kv_bytes_per_row = qwen35_q4_full_attention_kv_bytes_with_dtype(1, dtype)?;
    let usable_device_bytes = request
        .available_device_bytes
        .saturating_sub(request.reserve_device_bytes);
    let bytes_per_lineage = usable_device_bytes / request.physical_width as u64;
    let device_capacity_context_rows = bytes_per_lineage
        .saturating_sub(fixed_device_bytes_per_lineage)
        / full_attention_kv_bytes_per_row;
    let admitted_device_context_rows = request
        .requested_context_rows
        .min(request.model_supported_context_rows)
        .min(request.backend_qualified_context_rows)
        .min(device_capacity_context_rows);
    if admitted_device_context_rows == 0 {
        return Err("qwen35_q4_context_device_capacity_insufficient".into());
    }
    let admitted_bytes_per_lineage = fixed_device_bytes_per_lineage
        .checked_add(qwen35_q4_full_attention_kv_bytes_with_dtype(
            admitted_device_context_rows, dtype,
        )?)
        .ok_or_else(|| "qwen35_q4_context_admitted_lineage_bytes_overflow".to_string())?;
    let admitted_device_bytes = admitted_bytes_per_lineage
        .checked_mul(request.physical_width as u64)
        .ok_or_else(|| "qwen35_q4_context_admitted_device_bytes_overflow".to_string())?;
    Ok(Qwen35Q4ContextCapacityPlan {
        kv_storage_dtype: dtype,
        requested_context_rows: request.requested_context_rows,
        admitted_device_context_rows,
        model_supported_context_rows: request.model_supported_context_rows,
        backend_qualified_context_rows: request.backend_qualified_context_rows,
        device_capacity_context_rows,
        physical_width: request.physical_width,
        fixed_device_bytes_per_lineage,
        full_attention_kv_bytes_per_row,
        admitted_device_bytes,
        available_device_bytes: request.available_device_bytes,
        reserve_device_bytes: request.reserve_device_bytes,
        limited_by_model: request.model_supported_context_rows < request.requested_context_rows,
        limited_by_backend: request.backend_qualified_context_rows
            < request
                .requested_context_rows
                .min(request.model_supported_context_rows),
        limited_by_device_capacity: device_capacity_context_rows
            < request
                .requested_context_rows
                .min(request.model_supported_context_rows)
                .min(request.backend_qualified_context_rows),
    })
}

pub fn plan_qwen35_q4_row_set_capacity(
    request: Qwen35Q4RowSetCapacityRequest,
) -> Result<Qwen35Q4RowSetCapacityPlan, String> {
    if request.logical_width == 0
        || request.maximum_context_rows_per_lineage == 0
        || request.maximum_physical_width == 0
        || request.maximum_physical_width > QWEN35_Q4_ROW_SET_MAX_QUALIFIED_PHYSICAL_WIDTH
        || request.available_device_bytes <= request.reserve_device_bytes
    {
        return Err("qwen35_q4_row_set_capacity_request_invalid".into());
    }
    let mutable_linear_bytes_per_lineage = qwen35_q4_mutable_linear_bytes_per_lineage()?;
    let full_attention_kv_bytes_per_lineage =
        qwen35_q4_full_attention_kv_bytes_per_lineage(request.maximum_context_rows_per_lineage)?;
    let hidden_working_bytes = HIDDEN_SIZE
        .checked_mul(size_of::<f32>() as u64)
        .and_then(|bytes| bytes.checked_mul(4))
        .ok_or_else(|| "qwen35_q4_row_set_hidden_working_overflow".to_string())?;
    let working_bytes_per_lineage = ROW_WORKING_BYTES.max(hidden_working_bytes);
    let total_bytes_per_lineage = mutable_linear_bytes_per_lineage
        .checked_add(full_attention_kv_bytes_per_lineage)
        .and_then(|bytes| bytes.checked_add(working_bytes_per_lineage))
        .ok_or_else(|| "qwen35_q4_row_set_lineage_bytes_overflow".to_string())?;
    let usable_device_bytes = request
        .available_device_bytes
        .saturating_sub(request.reserve_device_bytes);
    let capacity_width = usize::try_from(usable_device_bytes / total_bytes_per_lineage)
        .map_err(|_| "qwen35_q4_row_set_capacity_width_overflow".to_string())?;
    let qualified_width = request
        .maximum_physical_width
        .min(QWEN35_Q4_ROW_SET_MAX_QUALIFIED_PHYSICAL_WIDTH);
    let physical_width = request
        .logical_width
        .min(qualified_width)
        .min(capacity_width);
    if physical_width == 0 {
        return Err("qwen35_q4_row_set_device_capacity_insufficient".into());
    }
    let wave_count = request.logical_width.div_ceil(physical_width);
    let admitted_device_bytes = total_bytes_per_lineage
        .checked_mul(physical_width as u64)
        .ok_or_else(|| "qwen35_q4_row_set_admitted_bytes_overflow".to_string())?;
    Ok(Qwen35Q4RowSetCapacityPlan {
        logical_width: request.logical_width,
        physical_width,
        wave_count,
        maximum_context_rows_per_lineage: request.maximum_context_rows_per_lineage,
        mutable_linear_bytes_per_lineage,
        full_attention_kv_bytes_per_lineage,
        working_bytes_per_lineage,
        total_bytes_per_lineage,
        admitted_device_bytes,
        available_device_bytes: request.available_device_bytes,
        reserve_device_bytes: request.reserve_device_bytes,
        limited_by_device_capacity: capacity_width < request.logical_width.min(qualified_width),
        limited_by_qualified_width: qualified_width < request.logical_width,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn architecture_costs_match_the_physical_hybrid_state() {
        assert_eq!(
            qwen35_q4_mutable_linear_bytes_per_lineage().unwrap(),
            156_893_184
        );
        assert_eq!(
            qwen35_q4_full_attention_kv_bytes_per_lineage(1).unwrap(),
            131_072
        );
        assert_eq!(
            qwen35_q4_full_attention_kv_bytes_per_lineage(1_200).unwrap(),
            157_286_400
        );
    }

    #[test]
    fn context_capacity_keeps_model_backend_and_device_limits_distinct() {
        let plan = plan_qwen35_q4_context_capacity(Qwen35Q4ContextCapacityRequest {
            requested_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
            model_supported_context_rows: QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS,
            backend_qualified_context_rows: QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS,
            physical_width: 1,
            available_device_bytes: 24 * 1024 * 1024 * 1024,
            reserve_device_bytes: 4 * 1024 * 1024 * 1024,
        })
        .unwrap();

        assert_eq!(
            plan.admitted_device_context_rows,
            QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS
        );
        assert_eq!(plan.model_supported_context_rows, 262_144);
        assert!(plan.limited_by_backend);
        assert!(!plan.limited_by_device_capacity);
        assert_eq!(
            plan.receipt()["durable_mission_evidence_owned_outside_device_kv"],
            true
        );
        assert_eq!(plan.receipt()["device_kv_paging_qualified"], false);
    }

    #[test]
    fn context_capacity_adapts_hot_kv_to_real_device_headroom() {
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
        assert!(plan.limited_by_device_capacity);
        assert!(!plan.limited_by_backend);
    }

    #[test]
    fn primary_bf16_capacity_uses_half_kv_bytes_without_changing_qualification() {
        let fixed = qwen35_q4_mutable_linear_bytes_per_lineage().unwrap() + ROW_WORKING_BYTES;
        let bytes = qwen35_q4_full_attention_kv_bytes_per_lineage(1).unwrap();
        let request = Qwen35Q4ContextCapacityRequest {
            requested_context_rows: 32768,
            model_supported_context_rows: 262144,
            backend_qualified_context_rows: 32768,
            physical_width: 1,
            available_device_bytes: fixed + bytes * 1000 + 1024,
            reserve_device_bytes: 1024,
        };
        let f32 = plan_qwen35_q4_context_capacity(request).unwrap();
        let bf16 = plan_qwen35_q4_context_capacity_with_dtype(request, KvCacheDtype::Bf16).unwrap();
        assert_eq!(f32.admitted_device_context_rows, 1000);
        assert_eq!(bf16.admitted_device_context_rows, 2000);
        assert_eq!(
            f32.full_attention_kv_bytes_per_row,
            bf16.full_attention_kv_bytes_per_row * 2
        );
        assert_eq!(bf16.backend_qualified_context_rows, 32768);
        assert_eq!(bf16.receipt()["kv_storage_dtype"], "bf16");
        assert_eq!(bf16.admitted_device_bytes, f32.admitted_device_bytes);
        assert!(bf16.admitted_device_bytes <= request.available_device_bytes - request.reserve_device_bytes);
    }

    #[test]
    fn context_capacity_rejects_unqualified_backend_claims() {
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
    fn wide_logical_breadth_becomes_bounded_physical_waves() {
        let plan = plan_qwen35_q4_row_set_capacity(Qwen35Q4RowSetCapacityRequest {
            logical_width: 200,
            maximum_context_rows_per_lineage: 1_200,
            available_device_bytes: 8 * 1024 * 1024 * 1024,
            reserve_device_bytes: 2 * 1024 * 1024 * 1024,
            maximum_physical_width: 8,
        })
        .unwrap();
        assert_eq!(plan.physical_width, 8);
        assert_eq!(plan.wave_count, 25);
        assert!(plan.limited_by_qualified_width);
        assert!(!plan.limited_by_device_capacity);
        assert_eq!(plan.receipt()["logical_breadth_preserved"], true);
    }

    #[test]
    fn device_pressure_reduces_physical_width_without_losing_logical_rows() {
        let per_lineage = qwen35_q4_mutable_linear_bytes_per_lineage().unwrap()
            + qwen35_q4_full_attention_kv_bytes_per_lineage(1_200).unwrap()
            + ROW_WORKING_BYTES;
        let plan = plan_qwen35_q4_row_set_capacity(Qwen35Q4RowSetCapacityRequest {
            logical_width: 8,
            maximum_context_rows_per_lineage: 1_200,
            available_device_bytes: per_lineage * 3 + 1024,
            reserve_device_bytes: 1024,
            maximum_physical_width: 8,
        })
        .unwrap();
        assert_eq!(plan.physical_width, 3);
        assert_eq!(plan.wave_count, 3);
        assert!(plan.limited_by_device_capacity);
    }

    #[test]
    fn insufficient_capacity_fails_closed() {
        assert!(
            plan_qwen35_q4_row_set_capacity(Qwen35Q4RowSetCapacityRequest {
                logical_width: 2,
                maximum_context_rows_per_lineage: 1_200,
                available_device_bytes: 1024,
                reserve_device_bytes: 512,
                maximum_physical_width: 2,
            })
            .is_err()
        );
    }
}
