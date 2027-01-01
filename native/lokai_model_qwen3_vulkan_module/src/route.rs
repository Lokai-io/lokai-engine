//! Convert a sealed hardware plan into a precise, verified resident session.
use crate::{hash, hex, BUILD, IDENTITY, MODEL, PATH, QTYPE};
use lokai_model_qwen3_vulkan::{
    device_profile, verified::open_session, Conversation, History, Plan,
};
use lokai_runtime_core::HardwareCapabilitySnapshot;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{fs, path::PathBuf, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adapter {
    pub name: String,
    pub local_bytes: u64,
    pub system_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VulkanRoute {
    pub first: Adapter,
    pub second: Option<Adapter>,
    pub tile: usize,
    pub splits: usize,
    pub single_row_splits: Option<usize>,
    pub tail_tile: Option<usize>,
    #[serde(default, skip_serializing_if = "HistoryFormat::is_default")]
    pub kv_storage: HistoryFormat,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryFormat {
    #[default]
    PagedF16,
    PagedQ8PerHead,
    PagedQ8RecentF16,
}

impl HistoryFormat {
    fn is_default(&self) -> bool {
        *self == Self::PagedF16
    }

    fn history(self) -> History {
        match self {
            Self::PagedF16 => History::PagedF16,
            Self::PagedQ8PerHead => History::PagedQ8,
            Self::PagedQ8RecentF16 => History::RecentF16,
        }
    }
}

impl VulkanRoute {
    fn adapters(&self) -> impl Iterator<Item = &Adapter> {
        std::iter::once(&self.first).chain(&self.second)
    }

    fn check(&self) -> Result<()> {
        if self
            .second
            .as_ref()
            .is_some_and(|b| b.name == self.first.name)
            || self.adapters().any(|a| {
                a.name.is_empty()
                    || a.name.trim() != a.name
                    || a.local_bytes == 0
                    || a.local_bytes.checked_add(a.system_bytes).is_none()
            })
            || !(1..=32).contains(&self.tile)
            || self.tail_tile.is_some_and(|n| !(2..self.tile).contains(&n))
            || !matches!(self.splits, 1 | 2 | 4 | 8)
            || !matches!(self.single_row_splits, None | Some(1 | 2 | 4 | 8))
        {
            return Err("unsupported Vulkan route".into());
        }
        Ok(())
    }

    fn snapshot(&self, profiles: &[Value]) -> Result<HardwareCapabilitySnapshot> {
        self.check()?;
        if profiles.len() != self.adapters().count() {
            return Err("Vulkan adapter count changed".into());
        }
        let mut local = 0u64;
        let mut system = 0u64;
        for (a, p) in self.adapters().zip(profiles) {
            if p["name"] != a.name || p["name_matches"] != 1 {
                return Err("missing or ambiguous Vulkan adapter".into());
            }
            let heaps = p["memory_heaps"].as_array().ok_or("missing Vulkan heaps")?;
            let largest = heaps
                .iter()
                .filter(|h| h["flags"].as_u64().unwrap_or(0) & 1 != 0)
                .filter_map(|h| h["bytes"].as_u64())
                .max()
                .unwrap_or(0);
            if a.local_bytes > largest {
                return Err("Vulkan budget exceeds local heap".into());
            }
            local = local
                .checked_add(a.local_bytes)
                .ok_or("local budget overflow")?;
            system = system
                .checked_add(a.system_bytes)
                .ok_or("host budget overflow")?;
        }
        // These are the caller's reserved budgets, not a claim about live free memory.
        Ok(HardwareCapabilitySnapshot {
            backend_id: "vulkan".into(),
            device_identity_sha256: hash(&serde_json::to_vec(profiles)?),
            available_device_bytes: local,
            available_host_bytes: system,
            feature_ids: vec!["resident_graph".into()],
        })
    }

    /// No model files are read. Use this before sealing a candidate request.
    pub fn hardware(&self) -> Result<HardwareCapabilitySnapshot> {
        self.check()?;
        let profiles = self
            .adapters()
            .map(|a| device_profile(&a.name))
            .collect::<Result<Vec<_>>>()?;
        self.snapshot(&profiles)
    }
}

/// JSON form used by the candidate installer and rechecked against live hardware.
pub fn hardware_document(hw: &HardwareCapabilitySnapshot) -> Value {
    json!({
        "backend_id":hw.backend_id, "device_identity_sha256":hex(&hw.device_identity_sha256),
        "available_device_bytes":hw.available_device_bytes, "available_host_bytes":hw.available_host_bytes,
        "feature_ids":hw.feature_ids
    })
}

#[derive(Deserialize)]
pub(crate) struct Locator {
    schema_version: String,
    model_id: String,
    backend_id: String,
    runtime_path_id: String,
    qtype: String,
    pack_root: PathBuf,
    identity_manifest_path: PathBuf,
    identity_manifest_sha256: String,
    kernel_module_sha256: String,
    context_capacity_rows: usize,
    vulkan: VulkanRoute,
    vulkan_hardware: Value,
}

impl Locator {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let m: Self = serde_json::from_slice(bytes)?;
        if m.schema_version != "lokai.qwen35.runtime_pack_locator.v1"
            || m.model_id != MODEL
            || m.backend_id != "vulkan"
            || m.runtime_path_id != PATH
            || m.qtype != QTYPE
            || m.kernel_module_sha256 != hex(&BUILD)
            || m.identity_manifest_sha256 != IDENTITY
            || !m.pack_root.is_absolute()
            || !m.identity_manifest_path.is_absolute()
            || m.context_capacity_rows < 2
        {
            return Err("Vulkan runtime payload identity mismatch".into());
        }
        m.vulkan.check()?;
        Ok(m)
    }

    pub fn activate(self, expected: &str) -> Result<(Conversation, Value)> {
        let start = Instant::now();
        let v = &self.vulkan;
        let hw = v.hardware()?;
        if hex(&hw.snapshot_sha256()) != expected || self.vulkan_hardware != hardware_document(&hw)
        {
            return Err("Vulkan hardware changed before activation".into());
        }
        let identity = fs::read(self.identity_manifest_path)?;
        if hex(&hash(&identity)) != IDENTITY {
            return Err("unadmitted Vulkan weights".into());
        }
        let root = self.pack_root.canonicalize()?;
        let first = &v.first;
        let plan = Plan {
            local_bytes: first.local_bytes,
            system_bytes: first.system_bytes,
            capacity: self.context_capacity_rows,
            device_layers: None,
            system_weight_layers: 0,
            tile: v.tile,
            splits: v.splits,
            tail_tile: v.tail_tile,
            single_row_splits: v.single_row_splits,
            history: v.kv_storage.history(),
        };
        let second = v
            .second
            .as_ref()
            .map(|b| (b.name.as_str(), b.local_bytes, b.system_bytes));
        let session = open_session(&root, identity, plan, &first.name, second)?;
        let audit = session.receipt();
        let verified_us = audit["loader"]["verified_us"]
            .as_u64()
            .ok_or("missing pack verification")?;
        let segments = std::iter::once(audit)
            .chain(audit.get("second_segment"))
            .collect::<Vec<_>>();
        let profiles = segments
            .iter()
            .map(|s| s["device_profile"].clone())
            .collect::<Vec<_>>();
        if v.snapshot(&profiles)? != hw {
            return Err("Vulkan hardware changed while loading".into());
        }
        let layout = segments.iter().map(|s| json!({
            "arena":s["arena"],"layer_span":s["layer_span"],"kv_device_layers":s["kv_device_layers"],
            "reader_wait_us":s["reader_wait_us"],"check_ms":s["check_ms"],"upload_and_pack_ms":s["upload_and_pack_ms"],"record_ms":s["record_ms"]
        })).collect::<Vec<_>>();
        let mut launch = json!({
            "device_identity_sha256":hex(&hw.device_identity_sha256),"hardware_snapshot_sha256":expected,
            "source_identity_sha256":audit["identity"],"identity_manifest_sha256":IDENTITY,
            "startup_us":start.elapsed().as_micros() as u64,"verified_us":verified_us,
            "loader":audit["loader"],
            "segments":layout,"split_after_layers":audit["split_after_layers"],
            "kv_storage":audit["kv_storage"],"prompt_widths":audit["prompt_widths"],
            "splits":audit["splits"],"single_row_splits":audit["single_row_splits"],
            "kv_row_bytes":audit["kv_row_bytes"],"cpu_token_projections":0
        });
        if v.kv_storage == HistoryFormat::PagedQ8RecentF16 {
            launch["kv_recent_pages"] = audit["kv_recent_pages"].clone();
            launch["kv_extra_bytes_per_layer"] = audit["kv_extra_bytes_per_layer"].clone();
        }
        Ok((Conversation::new(session)?, launch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> VulkanRoute {
        let a = Adapter {
            name: "One".into(),
            local_bytes: 1024,
            system_bytes: 512,
        };
        VulkanRoute {
            first: a.clone(),
            second: Some(Adapter {
                name: "Two".into(),
                ..a
            }),
            tile: 16,
            splits: 4,
            single_row_splits: Some(8),
            tail_tile: Some(4),
            kv_storage: HistoryFormat::default(),
        }
    }

    #[test]
    fn old_plans_keep_their_encoding_and_q8_is_explicit() {
        let mut old = json!(route());
        assert!(old.get("kv_storage").is_none());
        let parsed: VulkanRoute = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(parsed.kv_storage.history(), History::PagedF16);
        assert_eq!(json!(parsed), old);
        old["kv_storage"] = json!("paged_q8_per_head");
        let parsed: VulkanRoute = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(parsed.kv_storage.history(), History::PagedQ8);
        assert_eq!(json!(parsed), old);
        old["kv_storage"] = json!("paged_q8_recent_f16");
        let parsed: VulkanRoute = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(parsed.kv_storage.history(), History::RecentF16);
        assert_eq!(json!(parsed), old);
        for bad in [json!("q4"), json!(null), json!(true)] {
            old["kv_storage"] = bad;
            assert!(serde_json::from_value::<VulkanRoute>(old.clone()).is_err());
        }
    }

    #[test]
    fn split_is_ordered_and_requires_two_unambiguous_devices() {
        let r = route();
        let profiles = ["One", "Two"].map(|name| {
            json!({"name":name,"name_matches":1,
            "driver":7,"memory_heaps":[{"flags":1,"bytes":2048}]})
        });
        let current = r.snapshot(&profiles).unwrap();
        assert_eq!(
            (current.available_device_bytes, current.available_host_bytes),
            (2048, 1024)
        );
        assert!(r.snapshot(&profiles[..1]).is_err());
        for (field, value) in [
            ("name_matches", json!(2)),
            ("name", json!("One")),
            ("memory_heaps", json!([{"flags":0,"bytes":4096}])),
        ] {
            let mut changed = profiles.clone();
            changed[1][field] = value;
            assert!(r.snapshot(&changed).is_err());
        }
        let mut changed = profiles;
        changed[0]["driver"] = json!(8);
        assert_ne!(
            r.snapshot(&changed).unwrap().snapshot_sha256(),
            current.snapshot_sha256()
        );
        changed.reverse();
        assert!(r.snapshot(&changed).is_err());
    }

    #[test]
    fn locator_requires_the_compiled_variant_and_absolute_files() {
        let path = std::env::current_dir().unwrap();
        let mut row = json!({"schema_version":"lokai.qwen35.runtime_pack_locator.v1",
            "model_id":MODEL,"backend_id":"vulkan","runtime_path_id":PATH,"qtype":QTYPE,
            "kernel_module_sha256":hex(&BUILD),"identity_manifest_sha256":IDENTITY,
            "pack_root":path,"identity_manifest_path":path.join("identity.json"),
            "context_capacity_rows":1280,"vulkan":route(),"vulkan_hardware":{}});
        let parses = |v: &Value| Locator::parse(&serde_json::to_vec(v).unwrap()).is_ok();
        assert!(parses(&row));
        for key in [
            "model_id",
            "backend_id",
            "runtime_path_id",
            "kernel_module_sha256",
            "identity_manifest_sha256",
            "identity_manifest_path",
            "pack_root",
            "qtype",
        ] {
            let mut bad = row.clone();
            bad[key] = json!("other");
            assert!(!parses(&bad), "{key}");
        }
        row["vulkan"]["tile"] = json!(0);
        assert!(!parses(&row));
    }
}
