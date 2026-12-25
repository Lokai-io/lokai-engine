//! Bind each work unit to this activation, route, hardware, and monotonically
//! increasing Phase A epoch. The host validates the route before loading us.
use crate::{hash, hex, MODEL, PATH};
use serde_json::Value;

const BINDINGS: [&str; 4] = [
    "runtime_payload_sha256",
    "route_binding_sha256",
    "hardware_snapshot_sha256",
    "runtime_path_admission_sha256",
];

pub(crate) struct Activation {
    pub digest: [u8; 32],
    seal: Value,
    epoch: u64,
}

pub(crate) struct Work {
    pub epoch: u64,
    pub request: String,
    pub digest: [u8; 32],
    pub capability: String,
}

fn identifies(root: &Value, schema: &str) -> bool {
    root["schema_version"] == schema
        && root["model_id"] == MODEL
        && root["backend_id"] == "vulkan"
        && root["runtime_path_id"] == PATH
}

fn digest(v: &Value) -> Option<&str> {
    v.as_str().filter(|s| {
        s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()) && s.bytes().any(|c| c != b'0')
    })
}

impl Activation {
    pub fn verify(bytes: &[u8], expected: [u8; 32], payload: &[u8], epoch: u64) -> Option<Self> {
        let seal: Value = serde_json::from_slice(bytes).ok()?;
        if epoch == 0
            || hash(bytes) != expected
            || !identifies(&seal, "lokai.phase_a.runtime_module_binding.v1")
            || seal["runtime_payload_sha256"] != hex(&hash(payload))
            || BINDINGS.iter().any(|&k| digest(&seal[k]).is_none())
        {
            return None;
        }
        Some(Self {
            digest: expected,
            seal,
            epoch: epoch - 1,
        })
    }

    pub fn hardware(&self) -> &str {
        self.seal["hardware_snapshot_sha256"]
            .as_str()
            .expect("checked digest")
    }

    pub fn authorize(&mut self, bytes: &[u8], expected: [u8; 32]) -> Option<Work> {
        if hash(bytes) != expected {
            return None;
        }
        let root: Value = serde_json::from_slice(bytes).ok()?;
        let a = &root["phase_a_work_authority"];
        let epoch = a["phase_a_epoch"].as_u64()?;
        let request = a["request_id"].as_str()?.trim();
        let capability = digest(&a["capability_route_receipt_sha256"])?;
        if !identifies(a, "lokai.phase_a.work_authority.v1")
            || epoch <= self.epoch
            || request.is_empty()
            || request.len() > 4096
            || BINDINGS.iter().any(|&k| a[k] != self.seal[k])
        {
            return None;
        }
        let digest = hash(&serde_json::to_vec(a).ok()?);
        self.epoch = epoch;
        Some(Work {
            epoch,
            digest,
            request: request.into(),
            capability: capability.into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn activation_and_issued_work_cannot_change_route_or_repeat() {
        let mut seal = json!({"schema_version":"lokai.phase_a.runtime_module_binding.v1",
            "model_id":MODEL, "backend_id":"vulkan", "runtime_path_id":PATH,
            "runtime_payload_sha256":hex(&hash(b"weights")), "route_binding_sha256":"1".repeat(64),
            "hardware_snapshot_sha256":"2".repeat(64), "runtime_path_admission_sha256":"3".repeat(64)});
        let b = serde_json::to_vec(&seal).unwrap();
        assert!(Activation::verify(&b, hash(&b), b"other", 4).is_none());
        assert!(Activation::verify(&b, [0; 32], b"weights", 4).is_none());
        let mut live = Activation::verify(&b, hash(&b), b"weights", 4).unwrap();
        seal["schema_version"] = json!("lokai.phase_a.work_authority.v1");
        seal["capability_route_receipt_sha256"] = json!("4".repeat(64));
        seal["request_id"] = json!("check-4");
        let pack = |s: &Value| serde_json::to_vec(&json!({"phase_a_work_authority":s})).unwrap();
        seal["phase_a_epoch"] = json!(3);
        let stale = pack(&seal);
        assert!(live.authorize(&stale, hash(&stale)).is_none());
        seal["phase_a_epoch"] = json!(4);
        let valid = pack(&seal);
        assert!(live.authorize(&valid, hash(&stale)).is_none());
        for field in BINDINGS
            .iter()
            .copied()
            .chain(["model_id", "runtime_path_id", "backend_id"])
        {
            let mut wrong = seal.clone();
            wrong[field] = json!("5".repeat(64));
            let bytes = pack(&wrong);
            assert!(live.authorize(&bytes, hash(&bytes)).is_none());
        }
        assert!(live.authorize(&valid, hash(&valid)).is_some());
        assert!(live.authorize(&valid, hash(&valid)).is_none());
    }
}
