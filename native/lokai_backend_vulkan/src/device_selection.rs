//! Deterministic capability-based physical-device admission for Vulkan owners.
//!
//! Only integer-dot programs require that feature. Reported acceleration
//! can rank those programs but does not qualify an unrelated graph.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanDeviceCandidate {
    pub name: String,
    pub device_type: u32,
    pub vendor_id: u32,
    pub api_version: u32,
    pub compute_queue_family: Option<u32>,
    pub shader_integer_dot_product: bool,
    pub packed_signed_dot_accelerated: bool,
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size_x: u32,
    pub external_memory_host: bool,
}

impl VulkanDeviceCandidate {
    pub fn rejection_reasons(&self) -> Vec<&'static str> {
        self.rejection_reasons_for(true)
    }

    pub(crate) fn rejection_reasons_for(&self, needs_dot: bool) -> Vec<&'static str> {
        let mut reasons = Vec::new();
        if self.device_type == 4 {
            reasons.push("cpu_device_rejected");
        }
        if self.compute_queue_family.is_none() {
            reasons.push("compute_queue_missing");
        }
        if needs_dot && !self.shader_integer_dot_product {
            reasons.push("integer_dot_feature_missing");
        }
        if self.max_compute_work_group_invocations < 256 {
            reasons.push("work_group_invocations_below_256");
        }
        if self.max_compute_work_group_size_x < 256 {
            reasons.push("work_group_size_x_below_256");
        }
        reasons
    }

    pub fn eligible(&self) -> bool {
        self.rejection_reasons().is_empty()
    }
}

pub fn select_vulkan_device(
    candidates: &[VulkanDeviceCandidate],
    exact_name: Option<&str>,
) -> Result<usize, String> {
    select_vulkan_device_for(candidates, exact_name, true)
}

pub(crate) fn select_vulkan_device_for(
    candidates: &[VulkanDeviceCandidate],
    exact_name: Option<&str>,
    needs_dot: bool,
) -> Result<usize, String> {
    let requested = exact_name.map(str::trim).filter(|name| !name.is_empty());
    if let Some(name) = requested {
        let index = candidates
            .iter()
            .position(|candidate| candidate.name == name)
            .ok_or_else(|| format!("requested Vulkan device not found: {name}"))?;
        let reasons = candidates[index].rejection_reasons_for(needs_dot);
        if !reasons.is_empty() {
            return Err(format!(
                "requested Vulkan device rejected: {name}: {}",
                reasons.join(",")
            ));
        }
        return Ok(index);
    }

    candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.rejection_reasons_for(needs_dot).is_empty())
        .max_by(|(left_index, left), (right_index, right)| {
            (needs_dot && left.packed_signed_dot_accelerated)
                .cmp(&(needs_dot && right.packed_signed_dot_accelerated))
                .then_with(|| device_rank(left.device_type).cmp(&device_rank(right.device_type)))
                .then_with(|| right.name.cmp(&left.name))
                .then_with(|| right.vendor_id.cmp(&left.vendor_id))
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index)
        .ok_or_else(|| "no capability-qualified Vulkan compute device".to_string())
}

fn device_rank(device_type: u32) -> u8 {
    match device_type {
        2 => 4, // DISCRETE_GPU
        1 => 3, // INTEGRATED_GPU
        3 => 2, // VIRTUAL_GPU
        0 => 1, // OTHER
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(name: &str, device_type: u32) -> VulkanDeviceCandidate {
        VulkanDeviceCandidate {
            name: name.into(),
            device_type,
            vendor_id: 1,
            api_version: 1,
            compute_queue_family: Some(0),
            shader_integer_dot_product: true,
            packed_signed_dot_accelerated: true,
            max_compute_work_group_invocations: 256,
            max_compute_work_group_size_x: 256,
            external_memory_host: false,
        }
    }

    #[test]
    fn admits_capable_adreno_without_a_mali_name() {
        let rows = [candidate("Adreno (TM) 710", 1)];
        assert_eq!(select_vulkan_device(&rows, None).unwrap(), 0);
    }

    #[test]
    fn admits_semantic_dot_support_without_claiming_acceleration() {
        let mut row = candidate("Adreno", 1);
        row.packed_signed_dot_accelerated = false;
        assert!(row.eligible());
        assert_eq!(select_vulkan_device(&[row], None).unwrap(), 0);
    }

    #[test]
    fn prefers_accelerated_dot_before_device_class() {
        let mut discrete = candidate("legacy-discrete", 2);
        discrete.packed_signed_dot_accelerated = false;
        let integrated = candidate("accelerated-integrated", 1);
        assert_eq!(
            select_vulkan_device(&[discrete, integrated], None).unwrap(),
            1
        );
    }

    #[test]
    fn floating_point_graph_does_not_require_or_rank_integer_dot() {
        let mut old = candidate("discrete", 2);
        old.shader_integer_dot_product = false;
        old.packed_signed_dot_accelerated = false;
        let mut rows = [old, candidate("integrated", 1)];
        assert!(select_vulkan_device(&rows, Some("discrete")).is_err());
        assert_eq!(select_vulkan_device(&rows, None).unwrap(), 1);
        assert_eq!(select_vulkan_device_for(&rows, None, false).unwrap(), 0);
        rows[0].max_compute_work_group_size_x = 128;
        assert!(select_vulkan_device_for(&rows, Some("discrete"), false).is_err());
    }

    #[test]
    fn exact_override_does_not_bypass_capability_gates() {
        let mut rejected = candidate("requested", 1);
        rejected.compute_queue_family = None;
        let rows = [candidate("other", 2), rejected];
        let error = select_vulkan_device(&rows, Some("requested")).unwrap_err();
        assert!(error.contains("compute_queue_missing"));
    }

    #[test]
    fn deterministically_prefers_discrete_then_name() {
        let rows = [
            candidate("integrated", 1),
            candidate("zeta", 2),
            candidate("alpha", 2),
        ];
        assert_eq!(select_vulkan_device(&rows, None).unwrap(), 2);
    }

    #[test]
    fn external_host_memory_is_optional_for_owned_buffer_execution() {
        let row = candidate("mobile-uma", 1);
        assert!(!row.external_memory_host);
        assert!(row.eligible());
    }
}
