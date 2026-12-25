//! ABI-owned, opt-in binary traces. This dense path executes every role once
//! per new row except the final norm/head, which run only for selected tokens.

use crate::{Qwen3CpuSourcePack, Qwen3CpuTopKRow};
use lokai_runtime_abi::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const HEADER: usize = 64;
const TOUCH_BYTES: u32 = 80;
pub(crate) const MAX_WIDTH: u32 = 256;

fn header(magic: &[u8; 8], width: u32, identity: [u8; 32]) -> Vec<u8> {
    let mut data = vec![0; HEADER];
    data[..8].copy_from_slice(magic);
    data[8..12].copy_from_slice(&1u32.to_le_bytes());
    data[12..16].copy_from_slice(&width.to_le_bytes());
    data[24..56].copy_from_slice(&identity);
    data
}

#[derive(Debug)]
pub(crate) struct RankedTokens {
    width: u32,
    data: Vec<u8>,
}

impl RankedTokens {
    pub fn new(width: u32, contract: [u8; 32]) -> Result<Self, String> {
        if !(1..=MAX_WIDTH).contains(&width) || contract == [0; 32] {
            return Err("qwen3_topk_trace_invalid".into());
        }
        Ok(Self {
            width,
            data: header(b"LKTOPK1\0", width, contract),
        })
    }

    fn stride(&self) -> usize {
        16 + self.width as usize * 8
    }

    pub fn push(&mut self, selected: u32, row: &Qwen3CpuTopKRow) -> Result<(), String> {
        if row.ids.len() != self.width as usize
            || row.values.len() != row.ids.len()
            || row.nonfinite_count != 0
            || row.ids[0] != selected as usize
            || row.ids.iter().any(|&v| v > u32::MAX as usize)
            || row.values.iter().any(|v| !v.is_finite())
        {
            return Err("qwen3_topk_trace_row_invalid".into());
        }
        let stride = self.stride();
        let step = u32::try_from((self.data.len() - HEADER) / stride)
            .map_err(|_| "qwen3_topk_trace_step_overflow")?;
        self.data
            .try_reserve(stride)
            .map_err(|_| "qwen3_topk_trace_allocation")?;
        self.data.extend_from_slice(&step.to_le_bytes());
        self.data.extend_from_slice(&selected.to_le_bytes());
        self.data.extend_from_slice(&0u64.to_le_bytes());
        for (&id, &value) in row.ids.iter().zip(&row.values) {
            self.data.extend_from_slice(&(id as u32).to_le_bytes());
            self.data.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }

    fn finish(self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        let records = self.data[HEADER..].chunks_exact(self.stride());
        if tokens.is_empty()
            || records.len() != tokens.len()
            || !records.remainder().is_empty()
            || records
                .zip(tokens)
                .any(|(record, id)| record[4..8] != id.to_le_bytes())
        {
            return Err("qwen3_topk_trace_output_mismatch".into());
        }
        Ok(self.data)
    }
}

#[derive(Default)]
pub(crate) struct Traces {
    // Keep heap buffers alive until the host releases the result.
    payloads: Vec<Vec<u8>>,
    descriptors: Vec<LokaiExecutionTraceV1>,
}

impl Traces {
    pub fn extensions(&self) -> [u64; 8] {
        let mut ext = [0; 8];
        if !self.descriptors.is_empty() {
            ext[0] = LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
            ext[1] = self.descriptors.as_ptr() as usize as u64;
            ext[2] = self.descriptors.len() as u64;
        }
        ext
    }

    fn append(&mut self, kind: u64, count: u64, mut data: Vec<u8>) -> Value {
        let bytes = data.len() as u64;
        data[16..24].copy_from_slice(&count.to_le_bytes());
        data[56..64].copy_from_slice(&(bytes - HEADER as u64).to_le_bytes());
        let digest: [u8; 32] = Sha256::digest(&data).into();
        self.descriptors.push(LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: kind,
            record_count: count,
            payload: LokaiBytesV1 {
                ptr: data.as_ptr(),
                len: bytes,
            },
            payload_sha256: digest,
            reserved: [0; 4],
        });
        self.payloads.push(data);
        json!({
            "captured": true, "record_count": count, "byte_count": bytes,
            "sha256": crate::runtime_module::hex_digest(&digest),
            "transport": "abi_result_binary_extension",
        })
    }

    pub fn commit(
        pack: &Qwen3CpuSourcePack,
        ranked: Option<RankedTokens>,
        capture_touches: bool,
        input_rows: usize,
        tokens: &[u32],
        receipt: &mut Value,
    ) -> Result<Self, String> {
        let mut traces = Self::default();
        let generated = tokens.len() as u64;
        if let Some(ranked) = ranked {
            let width = ranked.width;
            let data = ranked.finish(tokens)?;
            let mut info = traces.append(LOKAI_EXECUTION_TRACE_KIND_TOPK, generated, data);
            info["schema_version"] = json!("lokai.topk_trace.v1");
            info["width"] = json!(width);
            receipt["topk_trace"] = info;
        }
        if capture_touches {
            let plan = pack.role_plan();
            let body_rows = checked_rows(input_rows, generated, plan.blocks.len(), receipt)?;
            let bytes = tensor_touches(pack, body_rows, generated)?;
            let mut info = traces.append(
                LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
                plan.unique_source_count as u64,
                bytes,
            );
            info["schema_version"] = json!("lokai.tensor_touch_trace.v1");
            info["counter_scope"] = json!("dense_logical_rows_not_memory_reads");
            info["body_rows"] = json!(body_rows);
            info["output_rows"] = json!(generated);
            info["catalog_sha256"] =
                json!(crate::runtime_module::hex_digest(&pack.catalog_sha256()));
            receipt["tensor_touch_trace"] = info;
        }
        Ok(traces)
    }
}

// The first selection uses the last input row. The final generated token is
// not fed back until another turn. A retained prefix is never in input_rows.
fn checked_rows(
    input_rows: usize,
    generated: u64,
    blocks: usize,
    receipt: &Value,
) -> Result<u64, String> {
    let rows = (input_rows as u64)
        .checked_add(generated.checked_sub(1).ok_or("empty output")?)
        .ok_or("trace row overflow")?;
    let executions = rows
        .checked_mul(blocks as u64)
        .ok_or("trace block overflow")?;
    if input_rows == 0
        || blocks == 0
        || receipt["full_depth_executed"] != true
        || receipt["executed_block_count"] != executions
        || receipt["model_block_count"] != blocks as u64
        || receipt["prompt_token_count"] != input_rows as u64
        || receipt["generated_token_count"] != generated
        || receipt["prompt_output_head_policy"]["executed_prompt_rows"] != 1
    {
        return Err("qwen3_touch_incomplete_execution".into());
    }
    Ok(rows)
}

fn tensor_touches(pack: &Qwen3CpuSourcePack, rows: u64, outputs: u64) -> Result<Vec<u8>, String> {
    let plan = pack.role_plan();
    let mut data = header(b"LKTENS1\0", TOUCH_BYTES, pack.catalog_sha256());
    let len = plan
        .unique_source_count
        .checked_mul(TOUCH_BYTES as usize)
        .ok_or("touch count")?;
    data.try_reserve_exact(len)
        .map_err(|_| "touch allocation")?;
    let mut record = |binding: &lokai_model_qwen3::Qwen3TensorBinding,
                      block: u32,
                      role: u32,
                      compute: u64|
     -> Result<(), String> {
        let identity = pack.tensor_identity_sha256(binding.plan_slot)?;
        if binding.source_bytes == 0 || identity == [0; 32] {
            return Err("qwen3_empty_tensor_identity".into());
        }
        // One logical source binding per work unit, not a claim of a cache miss.
        let total = compute.checked_add(1).ok_or("touch overflow")?;
        for field in [binding.plan_slot, binding.source_bytes, 1, compute, total] {
            data.extend_from_slice(&field.to_le_bytes());
        }
        data.extend_from_slice(&block.to_le_bytes());
        data.extend_from_slice(&role.to_le_bytes());
        data.extend_from_slice(&identity);
        Ok(())
    };
    let tied = plan.embedding.plan_slot == plan.output_head.plan_slot;
    if tied {
        record(
            &plan.embedding,
            u32::MAX,
            4,
            rows.checked_add(outputs).ok_or("tied count")?,
        )?;
    } else {
        record(&plan.embedding, u32::MAX, 1, rows)?;
    }
    for layer in &plan.blocks {
        let block = u32::try_from(layer.block_index).map_err(|_| "layer ordinal")?;
        for tensor in layer.bindings() {
            record(tensor, block, 2, rows)?;
        }
    }
    record(&plan.final_norm, u32::MAX, 3, outputs)?;
    if !tied {
        record(&plan.output_head, u32::MAX, 4, outputs)?;
    }
    if data.len() - HEADER != len {
        return Err("qwen3_touch_catalog_coverage".into());
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_rows_bind_steps_tokens_and_work() {
        for width in [1, 4, MAX_WIDTH] {
            let row = Qwen3CpuTopKRow {
                ids: (2..2 + width as usize).collect(),
                values: (0..width).map(|n| -(n as f32)).collect(),
                nonfinite_count: 0,
            };
            let mut t = RankedTokens::new(width, [12; 32]).unwrap();
            assert!(t.push(1, &row).is_err());
            t.push(2, &row).unwrap();
            t.push(2, &row).unwrap();
            let stride = t.stride();
            let bytes = t.finish(&[2, 2]).unwrap();
            let mut traces = Traces::default();
            assert_eq!(traces.extensions(), [0; 8]);
            let info = traces.append(LOKAI_EXECUTION_TRACE_KIND_TOPK, 2, bytes);
            let data = &traces.payloads[0];
            assert_eq!(&data[..8], b"LKTOPK1\0");
            assert_eq!(&data[24..56], &[12; 32]);
            assert_eq!(&data[16..24], &2u64.to_le_bytes());
            assert_eq!(info["byte_count"], (HEADER + 2 * stride) as u64);
            assert_eq!(data[HEADER + stride], 1);
            assert_eq!(data[HEADER + stride + 16], 2);
            assert!(traces.descriptors[0].is_well_formed());
            assert_eq!(traces.descriptors[0].payload.ptr, data.as_ptr());
            assert_eq!(traces.extensions()[2], 1);
        }
    }

    #[test]
    fn reject_bad_or_unmatched_rankings() {
        for n in [0, MAX_WIDTH + 1] {
            assert!(RankedTokens::new(n, [1; 32]).is_err());
        }
        assert!(RankedTokens::new(1, [0; 32]).is_err());
        let mut row = Qwen3CpuTopKRow {
            ids: vec![7],
            values: vec![f32::NAN],
            nonfinite_count: 0,
        };
        let mut t = RankedTokens::new(1, [1; 32]).unwrap();
        assert!(t.push(7, &row).is_err());
        row.values[0] = 0.0;
        t.push(7, &row).unwrap();
        assert!(t.finish(&[8]).is_err());
    }

    #[test]
    fn counts_only_newly_executed_rows() {
        let mut receipt = json!({
            "prompt_token_count": 3, "generated_token_count": 4, "full_depth_executed": true,
            "model_block_count": 36, "executed_block_count": 216, "cache_rows_after": 2699,
            "prompt_output_head_policy": {"executed_prompt_rows": 1}
        });
        assert_eq!(checked_rows(3, 4, 36, &receipt), Ok(6));
        assert!(checked_rows(3, 0, 36, &receipt).is_err());
        assert!(checked_rows(2696, 4, 36, &receipt).is_err());
        receipt["executed_block_count"] = json!(215);
        assert!(checked_rows(3, 4, 36, &receipt).is_err());
    }
}
