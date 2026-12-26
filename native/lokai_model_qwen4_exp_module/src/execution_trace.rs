//! Source-bound logical tensor touches, using the shared native binary format.

use lokai_runtime_abi::*;
use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class { BindingOnly, Embedding, Body, Output }

struct Entry {
    slot: u64,
    bytes: u64,
    identity: [u8; 32],
    layer: u32,
    role: u32,
    class: Class,
}

pub(super) struct TensorTouchPlan {
    catalog_sha256: [u8; 32],
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
struct TensorMap { tensor_count: usize, tensors: Vec<Tensor> }
#[derive(Deserialize)]
struct Tensor { name: String, n_bytes: u64 }

fn classify(name: &str, layer_count: usize) -> Result<(u32, u32, Class), String> {
    if name == "token_embd.weight" || name == "model.language_model.embed_tokens.weight" {
        return Ok((u32::MAX, 1, Class::Embedding));
    }
    if name == "output.weight" || name == "lm_head.weight" {
        return Ok((u32::MAX, 4, Class::Output));
    }
    if name.starts_with("output_hc_")
        || name.starts_with("model.language_model.hyper_connection_mixer.")
    {
        return Ok((u32::MAX, 3, Class::Output));
    }
    if let Some(rest) = name.strip_prefix("blk.")
        .or_else(|| name.strip_prefix("model.language_model.layers."))
    {
        let (layer, suffix) = rest.split_once('.').ok_or("tensor_touch_layer_missing")?;
        let layer: u32 = layer.parse().map_err(|_| "tensor_touch_layer_invalid")?;
        if layer as usize >= layer_count { return Err("tensor_touch_layer_oob".into()); }
        // These are conditional reads or admission-time controls. A zero here
        // means unobserved compute, not evidence that this source is droppable.
        let class = if suffix.contains("indexer.") || suffix.contains("ple_embedding.") {
            Class::BindingOnly
        } else { Class::Body };
        return Ok((layer, 2, class));
    }
    if name.starts_with("mtp.") || name == "per_layer_token_embd.weight" {
        return Ok((u32::MAX, 2, Class::BindingOnly));
    }
    Err(format!("tensor_touch_unknown_role:{name}"))
}

impl TensorTouchPlan {
    pub(super) fn open(
        root: &Path,
        admitted_manifest_sha256: [u8; 32],
        source_identity_sha256: [u8; 32],
        tensor_map_sha256: [u8; 32],
        tensor_count: usize,
        layer_count: usize,
    ) -> Result<Self, String> {
        if [admitted_manifest_sha256, source_identity_sha256, tensor_map_sha256].contains(&[0; 32]) {
            return Err("tensor_touch_identity_missing".into());
        }
        let bytes = std::fs::read(root.join("tensor_map.json")).map_err(|e| e.to_string())?;
        if <[u8; 32]>::from(Sha256::digest(&bytes)) != tensor_map_sha256 {
            return Err("tensor_touch_tensor_map_changed".into());
        }
        let mut map: TensorMap = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if map.tensor_count != tensor_count || map.tensors.len() != tensor_count || layer_count == 0 {
            return Err("tensor_touch_inventory_mismatch".into());
        }
        map.tensors.sort_by(|a, b| a.name.cmp(&b.name));
        let mut names = BTreeSet::new();
        let mut roles = Vec::with_capacity(tensor_count);
        let mut specs = Vec::with_capacity(tensor_count);
        for (slot, tensor) in map.tensors.iter().enumerate() {
            if tensor.name.is_empty() || tensor.name.contains(['/', '\\'])
                || !names.insert(&tensor.name) || tensor.n_bytes == 0
            { return Err("tensor_touch_tensor_invalid".into()); }
            roles.push(classify(&tensor.name, layer_count)?);
            specs.push(MlfSourceSpec {
                plan_slot: slot as u64,
                relative_path: format!("{}_s000000.mlf", tensor.name),
                expected_tensor_name: tensor.name.clone(),
                source_artifact_sha256: source_identity_sha256,
                payload_slice: None,
            });
        }
        if !roles.iter().any(|r| r.2 == Class::Embedding)
            || !roles.iter().any(|r| r.2 == Class::Output)
            || !(0..layer_count).all(|layer| roles.iter().any(|r| r.0 as usize == layer && r.2 == Class::Body))
        { return Err("tensor_touch_roles_incomplete".into()); }
        let catalog = MlfSourceCatalog::open(root, admitted_manifest_sha256, specs)
            .map_err(|e| format!("tensor_touch_catalog:{e}"))?;
        let mut entries = Vec::with_capacity(tensor_count);
        for (slot, (tensor, (layer, role, class))) in map.tensors.iter().zip(roles).enumerate() {
            let coordinate = catalog.resolve(slot as u64).map_err(|e| e.to_string())?;
            let bytes = coordinate.source_end.checked_sub(coordinate.source_offset)
                .ok_or("tensor_touch_range_invalid")?;
            if bytes != tensor.n_bytes { return Err("tensor_touch_source_bytes_mismatch".into()); }
            entries.push(Entry { slot: slot as u64, bytes, identity: coordinate.identity_sha256,
                layer, role, class });
        }
        Ok(Self { catalog_sha256: catalog.catalog_sha256(), entries })
    }

    pub(super) fn capture(&self, prompt_rows: usize, generated: usize, rows_before: usize,
        rows_after: usize) -> Result<TensorTouchCapture, String>
    {
        let decode_rows = generated.checked_sub(1).ok_or("tensor_touch_no_output")?;
        let body_rows = prompt_rows.checked_add(decode_rows).ok_or("tensor_touch_rows_overflow")?;
        if prompt_rows == 0 || rows_before.checked_add(body_rows) != Some(rows_after) {
            return Err("tensor_touch_sequence_count_mismatch".into());
        }
        let payload_bytes = self.entries.len().checked_mul(80).ok_or("tensor_touch_size_overflow")?;
        let mut payload = Vec::with_capacity(64usize.checked_add(payload_bytes).ok_or("tensor_touch_size_overflow")?);
        payload.extend_from_slice(b"LKTENS1\0");
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&80u32.to_le_bytes());
        payload.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        payload.extend_from_slice(&self.catalog_sha256);
        payload.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
        for entry in &self.entries {
            let compute = match entry.class {
                Class::BindingOnly => 0,
                Class::Embedding | Class::Body => body_rows as u64,
                Class::Output => generated as u64,
            };
            // One admitted source binding per work unit, not a CUDA upload.
            let total = compute.checked_add(1).ok_or("tensor_touch_count_overflow")?;
            for value in [entry.slot, entry.bytes, 1, compute, total] {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            payload.extend_from_slice(&entry.layer.to_le_bytes());
            payload.extend_from_slice(&entry.role.to_le_bytes());
            payload.extend_from_slice(&entry.identity);
        }
        let sha256 = Sha256::digest(&payload).into();
        Ok(TensorTouchCapture { payload, sha256, record_count: self.entries.len() as u64,
            catalog_sha256: self.catalog_sha256, body_rows: body_rows as u64,
            output_rows: generated as u64, sidecar_enqueued: false })
    }
}

pub(super) struct TensorTouchCapture {
    pub(super) payload: Vec<u8>,
    pub(super) sha256: [u8; 32],
    pub(super) record_count: u64,
    catalog_sha256: [u8; 32],
    body_rows: u64,
    output_rows: u64,
    sidecar_enqueued: bool,
}

impl TensorTouchCapture {
    pub(super) fn emit(&mut self) {
        self.sidecar_enqueued = lokai_runtime_core::emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH, self.record_count, &self.payload, self.sha256);
    }

    pub(super) fn descriptor(&self) -> LokaiExecutionTraceV1 {
        LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
            record_count: self.record_count,
            payload: LokaiBytesV1 { ptr: self.payload.as_ptr(), len: self.payload.len() as u64 },
            payload_sha256: self.sha256, reserved: [0; 4],
        }
    }

    pub(super) fn receipt(&self) -> Value {
        json!({
            "captured": true, "schema_version": "lokai.tensor_touch_trace.v1",
            "counter_scope": "work_unit", "record_count": self.record_count,
            "byte_count": self.payload.len(), "sha256": super::hex_digest(&self.sha256),
            "catalog_sha256": super::hex_digest(&self.catalog_sha256),
            "transport": "abi_result_binary_extension",
            "native_binary_sidecar_enqueued": self.sidecar_enqueued,
            "body_token_rows": self.body_rows, "output_head_executions": self.output_rows,
            "signal_class": "stable_source_identity_and_execution_touch",
            "compute_counter_semantics": "logical_token_role_uses_not_kernel_launches",
            "activation_counter_semantics": "admitted_source_binding_not_device_upload",
            "expert_scope": "packed_tensor_reference_not_all_experts_or_all_bytes",
            "unobserved_compute_roles": ["optional_indexer", "positioned_ple_tables", "ple_integer_controls", "unused_mtp"],
            "zero_compute_means_untouched": false,
            "activation_salience": false, "quantization_noise_localization": false,
            "safe_drop_evidence": false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT_PACK: AtomicU64 = AtomicU64::new(0);

    struct Pack { root: PathBuf, map: Value }
    impl Drop for Pack {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.root); }
    }

    impl Pack {
        fn new() -> Self {
            let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let sequence = NEXT_PACK.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!("qwen4_touch_{}_{nonce}_{sequence}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            let names = ["token_embd.weight", "output.weight", "output_hc_norm.weight",
                "blk.0.ffn_gate_exps.weight", "blk.0.indexer.q_proj.weight",
                "mtp.layers.0.mlp.gate.weight", "per_layer_token_embd.weight"];
            for name in names {
                let mut bytes = Vec::new();
                bytes.extend_from_slice(b"MLF1");
                bytes.extend_from_slice(&1u16.to_le_bytes());
                bytes.extend_from_slice(&[2, 0]);
                bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&11u64.to_le_bytes());
                bytes.extend_from_slice(&4u64.to_le_bytes());
                bytes.extend_from_slice(&1u16.to_le_bytes());
                bytes.extend_from_slice(&4u64.to_le_bytes());
                bytes.extend_from_slice(name.as_bytes());
                bytes.extend_from_slice(&[1, 2, 3, 4]);
                std::fs::write(root.join(format!("{name}_s000000.mlf")), bytes).unwrap();
            }
            Self { root, map: json!({"tensor_count": names.len(), "tensors": names.iter()
                .map(|name| json!({"name": name, "n_bytes": 4})).collect::<Vec<_>>()}) }
        }

        fn write_map(&self) -> [u8; 32] {
            let bytes = serde_json::to_vec(&self.map).unwrap();
            std::fs::write(self.root.join("tensor_map.json"), &bytes).unwrap();
            Sha256::digest(bytes).into()
        }

        fn open(&self) -> Result<TensorTouchPlan, String> {
            TensorTouchPlan::open(&self.root, [1; 32], [2; 32], self.write_map(),
                self.map["tensor_count"].as_u64().unwrap() as usize, 1)
        }
    }

    fn count(trace: &TensorTouchCapture, record: usize, field: usize) -> u64 {
        let start = 64 + record * 80 + field * 8;
        u64::from_le_bytes(trace.payload[start..start + 8].try_into().unwrap())
    }

    #[test]
    fn shared_catalog_real_mlf_payload_has_exact_native_binary_layout_and_digest() {
        let pack = Pack::new();
        let plan = pack.open().unwrap();
        let capture = plan.capture(5, 3, 10, 17).unwrap();
        assert_eq!(&capture.payload[..8], b"LKTENS1\0");
        assert_eq!(u32::from_le_bytes(capture.payload[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(capture.payload[12..16].try_into().unwrap()), 80);
        assert_eq!(capture.payload.len(), 64 + 7 * 80);
        assert_eq!(capture.sha256, <[u8; 32]>::from(Sha256::digest(&capture.payload)));
        assert_ne!(capture.catalog_sha256, [0; 32]);
        let descriptor = capture.descriptor();
        assert!(descriptor.is_well_formed());
        assert_eq!(descriptor.trace_kind, LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH);
        assert_eq!(descriptor.record_count, 7);
        assert_eq!(descriptor.payload.ptr, capture.payload.as_ptr());
        assert_eq!(descriptor.payload_sha256, capture.sha256);
        assert_eq!(capture.receipt()["safe_drop_evidence"], false);
    }

    #[test]
    fn terminal_prediction_is_not_counted_as_executed_body_or_embedding() {
        let capture = Pack::new().open().unwrap().capture(5, 3, 10, 17).unwrap();
        // Canonical order: body, indexer, MTP, output, final norm, PLE, embedding.
        for (i, compute) in [7, 0, 0, 3, 3, 0, 7].into_iter().enumerate() {
            assert_eq!(count(&capture, i, 2), 1);
            assert_eq!(count(&capture, i, 3), compute);
            assert_eq!(count(&capture, i, 4), compute + 1);
        }
        assert_eq!(capture.receipt()["expert_scope"], "packed_tensor_reference_not_all_experts_or_all_bytes");
        assert_eq!(capture.receipt()["zero_compute_means_untouched"], false);
    }

    #[test]
    fn append_pending_token_is_counted_once_and_prior_cache_rows_are_not_replayed() {
        let plan = Pack::new().open().unwrap();
        let first = plan.capture(5, 3, 0, 7).unwrap();
        let append = plan.capture(1, 2, 7, 9).unwrap();
        assert_eq!(count(&first, 0, 3), 7);
        assert_eq!(count(&append, 0, 3), 2);
        assert!(plan.capture(1, 2, 7, 10).is_err());
        assert!(plan.capture(1, 2, 7, 8).is_err());
    }

    #[test]
    fn capture_fails_closed_on_empty_output_wrong_sequence_and_overflow() {
        let plan = Pack::new().open().unwrap();
        for args in [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 2),
            (usize::MAX, 2, 0, 0), (1, 1, usize::MAX, 0)]
        { assert!(plan.capture(args.0, args.1, args.2, args.3).is_err()); }
        assert!(plan.capture(1, 1, 0, 1).is_ok());
    }

    #[test]
    fn catalog_is_stable_across_map_order_and_binds_source_and_manifest_identity() {
        let mut pack = Pack::new();
        let first = pack.open().unwrap();
        pack.map["tensors"].as_array_mut().unwrap().reverse();
        let second = pack.open().unwrap();
        assert_eq!(first.catalog_sha256, second.catalog_sha256);
        let map_hash = pack.write_map();
        let source_changed = TensorTouchPlan::open(&pack.root, [1; 32], [3; 32], map_hash, 7, 1).unwrap();
        let manifest_changed = TensorTouchPlan::open(&pack.root, [4; 32], [2; 32], map_hash, 7, 1).unwrap();
        assert_ne!(first.catalog_sha256, source_changed.catalog_sha256);
        assert_ne!(first.catalog_sha256, manifest_changed.catalog_sha256);
    }

    #[test]
    fn map_mutation_missing_source_and_size_mismatch_fail_closed() {
        let mut pack = Pack::new();
        assert!(TensorTouchPlan::open(&pack.root, [1; 32], [2; 32], [0; 32], 7, 1).is_err());
        let digest = pack.write_map();
        pack.map["tensors"][0]["n_bytes"] = json!(8);
        pack.write_map();
        assert!(TensorTouchPlan::open(&pack.root, [1; 32], [2; 32], digest, 7, 1).is_err());
        assert!(pack.open().is_err());
        pack.map["tensors"][0]["n_bytes"] = json!(4);
        std::fs::remove_file(pack.root.join("output.weight_s000000.mlf")).unwrap();
        assert!(pack.open().is_err());
    }

    #[test]
    fn duplicates_unsafe_names_unclassified_roles_and_inventory_gaps_are_rejected() {
        for name in ["output.weight", "../secret", "nested/tensor", "nested\\tensor", "unknown.weight", "blk.1.weight"] {
            let mut pack = Pack::new();
            pack.map["tensors"][0]["name"] = json!(name);
            assert!(pack.open().is_err(), "{name}");
        }
        let mut pack = Pack::new();
        pack.map["tensor_count"] = json!(8);
        assert!(pack.open().is_err());
        let pack = Pack::new();
        assert!(TensorTouchPlan::open(&pack.root, [1; 32], [2; 32], pack.write_map(), 7, 2).is_err());
    }

    #[test]
    fn native_and_legacy_roles_preserve_conservative_compute_scope() {
        for (name, class) in [
            ("model.language_model.embed_tokens.weight", Class::Embedding),
            ("lm_head.weight", Class::Output),
            ("model.language_model.hyper_connection_mixer.hc_norm.weight", Class::Output),
            ("model.language_model.layers.0.mlp.experts.gate_up_proj", Class::Body),
            ("model.language_model.layers.0.linear_attn.A_log", Class::Body),
            ("model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight", Class::BindingOnly),
            ("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", Class::BindingOnly),
            ("model.language_model.layers.0.ple.ple_embedding.layer_multipliers", Class::BindingOnly),
            ("mtp.fc_embedding.weight", Class::BindingOnly),
        ] { assert_eq!(classify(name, 1).unwrap().2, class, "{name}"); }
    }
}
