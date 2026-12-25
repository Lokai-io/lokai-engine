use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecycleAttribution {
    pub source_read_ns: u64,
    pub payload_prepare_ns: u64,
    pub host_to_device_ns: u64,
    pub body_compute_ns: u64,
    pub output_head_ns: u64,
    pub device_to_host_ns: u64,
    pub warden_ns: u64,
    pub trace_emit_ns: u64,
    pub synchronization_wait_ns: u64,
    pub other_native_ns: u64,
}

impl LifecycleAttribution {
    pub fn checked_add_assign(&mut self, other: &Self) -> Option<()> {
        macro_rules! add {
            ($field:ident) => {
                self.$field = self.$field.checked_add(other.$field)?;
            };
        }
        add!(source_read_ns);
        add!(payload_prepare_ns);
        add!(host_to_device_ns);
        add!(body_compute_ns);
        add!(output_head_ns);
        add!(device_to_host_ns);
        add!(warden_ns);
        add!(trace_emit_ns);
        add!(synchronization_wait_ns);
        add!(other_native_ns);
        Some(())
    }

    pub fn total_ns(&self) -> Option<u64> {
        [
            self.source_read_ns,
            self.payload_prepare_ns,
            self.host_to_device_ns,
            self.body_compute_ns,
            self.output_head_ns,
            self.device_to_host_ns,
            self.warden_ns,
            self.trace_emit_ns,
            self.synchronization_wait_ns,
            self.other_native_ns,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReceipt {
    pub schema_version: &'static str,
    pub request_id: String,
    pub model_id: String,
    pub backend_id: String,
    pub phase_a_epoch: u64,
    pub phase_a_contract_sha256: [u8; 32],
    pub work_unit_contract_sha256: [u8; 32],
    pub generated_tokens: u64,
    pub completed_nodes: u64,
    pub failed_nodes: u64,
    pub source_bytes: u64,
    pub device_bytes: u64,
    pub source_cache_hits: u64,
    pub source_cache_misses: u64,
    pub streamed_block_island_completions: u64,
    pub streamed_blocks_committed: u64,
    pub maximum_blocks_per_streamed_island: u64,
    pub streamed_block_source_demands: u64,
    pub host_source_stage_completions_avoided: u64,
    pub python_hotpath_crossings: u64,
    pub attribution: LifecycleAttribution,
    pub warden_directives: Vec<String>,
    pub exact_source_identity_sha256: [u8; 32],
    pub complete: bool,
}

impl ExecutionReceipt {
    pub fn full_lokai_invariants_hold(&self) -> bool {
        self.complete && self.failed_nodes == 0 && self.python_hotpath_crossings == 0
    }

    pub fn seal(self) -> Result<ReceiptEnvelope, serde_json::Error> {
        let canonical_json = serde_json::to_vec(&self)?;
        let receipt_sha256 = Sha256::digest(&canonical_json).into();
        Ok(ReceiptEnvelope {
            receipt: self,
            canonical_json,
            receipt_sha256,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiptEnvelope {
    pub receipt: ExecutionReceipt,
    pub canonical_json: Vec<u8>,
    pub receipt_sha256: [u8; 32],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribution_is_checked_and_receipt_is_stable() {
        let mut total = LifecycleAttribution::default();
        total
            .checked_add_assign(&LifecycleAttribution {
                source_read_ns: 4,
                body_compute_ns: 9,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(total.total_ns(), Some(13));

        let receipt = ExecutionReceipt {
            schema_version: "lokai.native_execution_receipt.v2",
            request_id: "r".into(),
            model_id: "m".into(),
            backend_id: "b".into(),
            phase_a_epoch: 1,
            phase_a_contract_sha256: [1; 32],
            work_unit_contract_sha256: [2; 32],
            generated_tokens: 1,
            completed_nodes: 2,
            failed_nodes: 0,
            source_bytes: 4,
            device_bytes: 4,
            source_cache_hits: 1,
            source_cache_misses: 0,
            streamed_block_island_completions: 0,
            streamed_blocks_committed: 0,
            maximum_blocks_per_streamed_island: 0,
            streamed_block_source_demands: 0,
            host_source_stage_completions_avoided: 0,
            python_hotpath_crossings: 0,
            attribution: total,
            warden_directives: vec!["continue".into()],
            exact_source_identity_sha256: [3; 32],
            complete: true,
        };
        assert!(receipt.full_lokai_invariants_hold());
        let a = receipt.clone().seal().unwrap();
        let b = receipt.seal().unwrap();
        assert_eq!(a.receipt_sha256, b.receipt_sha256);
    }
}
