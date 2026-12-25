//! Controller-supplied workspace observations bound to an execution identity.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceCalibrationIdentity {
    pub model_id: String,
    pub source_sha256: String,
    pub module_build_sha256: String,
    pub hardware_identity_sha256: String,
    pub configuration_sha256: String,
    pub prefill_profile_id: String,
    pub context_capacity_rows: usize,
}

#[derive(Deserialize)]
struct WorkspaceCalibration {
    schema_version: String,
    identity: WorkspaceCalibrationIdentity,
    source_receipt_sha256: String,
    samples: Vec<(usize, usize)>,
}

/// Calibration is an estimate, not permission to bypass allocation recovery.
/// Its receipt is a controller-verified reference, not read from the hot path.
pub fn admit_workspace_calibration(
    document: &Value,
    expected: &WorkspaceCalibrationIdentity,
) -> Result<Vec<(usize, usize)>, &'static str> {
    let calibration: WorkspaceCalibration = serde_json::from_value(document.clone())
        .map_err(|_| "malformed_calibration")?;
    if calibration.schema_version != "lokai.prefill.workspace_calibration.v1" {
        return Err("calibration_schema_mismatch");
    }
    if calibration.identity != *expected {
        return Err("calibration_execution_identity_mismatch");
    }
    let digest = &calibration.source_receipt_sha256;
    if digest.len() != 64 || !digest.bytes().all(|value| value.is_ascii_hexdigit())
        || digest.bytes().all(|value| value == b'0')
    {
        return Err("calibration_receipt_reference_invalid");
    }
    let mut samples = BTreeMap::<usize, usize>::new();
    for (rows, bytes) in calibration.samples {
        if rows == 0 || rows > expected.context_capacity_rows || bytes == 0 {
            return Err("calibration_sample_invalid");
        }
        samples.entry(rows).and_modify(|maximum| *maximum = (*maximum).max(bytes)).or_insert(bytes);
    }
    if samples.is_empty() {
        return Err("calibration_samples_empty");
    }
    Ok(samples.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn identity() -> WorkspaceCalibrationIdentity {
        WorkspaceCalibrationIdentity { model_id: "fixture".into(), source_sha256: "1".repeat(64),
            module_build_sha256: "2".repeat(64), hardware_identity_sha256: "3".repeat(64),
            configuration_sha256: "4".repeat(64), prefill_profile_id: "wide".into(),
            context_capacity_rows: 65536 }
    }

    fn document() -> Value {
        json!({"schema_version": "lokai.prefill.workspace_calibration.v1", "identity": identity(),
               "source_receipt_sha256": "5".repeat(64), "samples": [[4096, 4000], [1154, 2000], [1154, 2100]]})
    }

    #[test]
    fn merges_observed_peaks_without_discarding_smaller_shapes() {
        assert_eq!(admit_workspace_calibration(&document(), &identity()).unwrap(),
                   vec![(1154, 2100), (4096, 4000)]);
    }

    #[test]
    fn rejects_every_stale_execution_identity_field() {
        for field in ["model_id", "source_sha256", "module_build_sha256", "hardware_identity_sha256",
                      "configuration_sha256", "prefill_profile_id", "context_capacity_rows"] {
            let mut value = document();
            value["identity"][field] = if field == "context_capacity_rows" { json!(32768) } else { json!("stale") };
            assert_eq!(admit_workspace_calibration(&value, &identity()),
                       Err("calibration_execution_identity_mismatch"), "{field}");
        }
    }

    #[test]
    fn rejects_malformed_or_unproven_samples() {
        for samples in [json!([]), json!([[0, 2000]]), json!([[100, 0]]), json!([[65537, 2000]]),
                        json!([[1.5, 100]]), json!([[true, 100]]), json!([[-1, 100]])] {
            let mut value = document();
            value["samples"] = samples;
            assert!(admit_workspace_calibration(&value, &identity()).is_err());
        }
        for receipt in ["0".repeat(64), "not-a-receipt".into()] {
            let mut value = document();
            value["source_receipt_sha256"] = json!(receipt);
            assert_eq!(admit_workspace_calibration(&value, &identity()), Err("calibration_receipt_reference_invalid"));
        }
    }
}
