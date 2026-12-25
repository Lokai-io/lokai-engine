//! Hardware-authoritative Vulkan session capacity admission.
//!
//! The backend reports physical limits. Phase A may lower those limits, but
//! it cannot raise them. Model modules consume the resulting host/device
//! budgets and remain responsible for model-shaped component selection.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanMemoryArchitecture {
    Unified,
    Discrete,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanCapacityProfile {
    pub host_total_bytes: u64,
    pub host_available_bytes: u64,
    pub device_heap_bytes: u64,
    pub maximum_single_allocation_bytes: u64,
    pub host_logical_threads: u16,
    pub memory_architecture: VulkanMemoryArchitecture,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanCapacityPolicy {
    /// Memory retained for the OS, foreground applications, and control plane.
    pub host_headroom_bytes: u64,
    /// Memory retained for the Vulkan driver and allocations outside the plan.
    pub device_reserve_bytes: u64,
    /// Optional Phase-A/operator ceiling. It can only reduce device capacity.
    pub operator_device_ceiling_bytes: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanCapacityAdmission {
    pub host_budget_bytes: u64,
    pub device_budget_bytes: u64,
    pub hardware_device_budget_bytes: u64,
    pub operator_ceiling_applied: bool,
    pub maximum_single_allocation_bytes: u64,
    pub host_logical_threads: u16,
    pub memory_architecture: VulkanMemoryArchitecture,
}

impl VulkanCapacityAdmission {
    /// Unified-memory hosts pay both host-owned and Vulkan-owned bytes from one
    /// physical budget. Discrete devices have independent host/device budgets.
    pub fn fits(&self, host_bytes: u64, device_bytes: u64) -> bool {
        match self.memory_architecture {
            VulkanMemoryArchitecture::Unified => {
                host_bytes.checked_add(device_bytes).is_some_and(|total| {
                    total <= self.host_budget_bytes && total <= self.device_budget_bytes
                })
            }
            VulkanMemoryArchitecture::Discrete => {
                host_bytes <= self.host_budget_bytes && device_bytes <= self.device_budget_bytes
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VulkanCapacityError {
    EmptyHostCapacity,
    EmptyDeviceCapacity,
    EmptySingleAllocationLimit,
    EmptyHostThreadCount,
    HostHeadroomConsumesCapacity,
    DeviceReserveConsumesCapacity,
    EmptyOperatorCeiling,
}

impl fmt::Display for VulkanCapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VulkanCapacityError {}

pub fn admit_vulkan_capacity(
    profile: &VulkanCapacityProfile,
    policy: &VulkanCapacityPolicy,
) -> Result<VulkanCapacityAdmission, VulkanCapacityError> {
    if profile.host_total_bytes == 0 || profile.host_available_bytes == 0 {
        return Err(VulkanCapacityError::EmptyHostCapacity);
    }
    if profile.device_heap_bytes == 0 {
        return Err(VulkanCapacityError::EmptyDeviceCapacity);
    }
    if profile.maximum_single_allocation_bytes == 0 {
        return Err(VulkanCapacityError::EmptySingleAllocationLimit);
    }
    if profile.host_logical_threads == 0 {
        return Err(VulkanCapacityError::EmptyHostThreadCount);
    }
    let host_budget_bytes = profile
        .host_available_bytes
        .checked_sub(policy.host_headroom_bytes)
        .filter(|value| *value > 0)
        .ok_or(VulkanCapacityError::HostHeadroomConsumesCapacity)?;
    let hardware_heap_budget = profile
        .device_heap_bytes
        .checked_sub(policy.device_reserve_bytes)
        .filter(|value| *value > 0)
        .ok_or(VulkanCapacityError::DeviceReserveConsumesCapacity)?;
    let hardware_device_budget_bytes = match profile.memory_architecture {
        VulkanMemoryArchitecture::Unified => hardware_heap_budget.min(host_budget_bytes),
        VulkanMemoryArchitecture::Discrete => hardware_heap_budget,
    };
    let (device_budget_bytes, operator_ceiling_applied) =
        if let Some(ceiling) = policy.operator_device_ceiling_bytes {
            if ceiling == 0 {
                return Err(VulkanCapacityError::EmptyOperatorCeiling);
            }
            (
                hardware_device_budget_bytes.min(ceiling),
                ceiling < hardware_device_budget_bytes,
            )
        } else {
            (hardware_device_budget_bytes, false)
        };

    Ok(VulkanCapacityAdmission {
        host_budget_bytes,
        device_budget_bytes,
        hardware_device_budget_bytes,
        operator_ceiling_applied,
        maximum_single_allocation_bytes: profile.maximum_single_allocation_bytes,
        host_logical_threads: profile.host_logical_threads,
        memory_architecture: profile.memory_architecture,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(memory_architecture: VulkanMemoryArchitecture) -> VulkanCapacityProfile {
        VulkanCapacityProfile {
            host_total_bytes: 8 << 30,
            host_available_bytes: 2 << 30,
            device_heap_bytes: 6 << 30,
            maximum_single_allocation_bytes: 1 << 30,
            host_logical_threads: 8,
            memory_architecture,
        }
    }

    #[test]
    fn unified_memory_is_bounded_by_current_host_headroom() {
        let admission = admit_vulkan_capacity(
            &profile(VulkanMemoryArchitecture::Unified),
            &VulkanCapacityPolicy {
                host_headroom_bytes: 512 << 20,
                device_reserve_bytes: 256 << 20,
                operator_device_ceiling_bytes: None,
            },
        )
        .unwrap();
        assert_eq!(admission.host_budget_bytes, 1536 << 20);
        assert_eq!(admission.device_budget_bytes, 1536 << 20);
        assert!(admission.fits(128 << 20, 1024 << 20));
        assert!(!admission.fits(600 << 20, 1024 << 20));
    }

    #[test]
    fn operator_can_lower_but_not_raise_hardware_capacity() {
        let mut policy = VulkanCapacityPolicy {
            host_headroom_bytes: 512 << 20,
            device_reserve_bytes: 256 << 20,
            operator_device_ceiling_bytes: Some(768 << 20),
        };
        let lowered =
            admit_vulkan_capacity(&profile(VulkanMemoryArchitecture::Unified), &policy).unwrap();
        assert_eq!(lowered.device_budget_bytes, 768 << 20);
        assert!(lowered.operator_ceiling_applied);

        policy.operator_device_ceiling_bytes = Some(32 << 30);
        let not_raised =
            admit_vulkan_capacity(&profile(VulkanMemoryArchitecture::Unified), &policy).unwrap();
        assert_eq!(not_raised.device_budget_bytes, 1536 << 20);
        assert!(!not_raised.operator_ceiling_applied);
    }

    #[test]
    fn discrete_host_and_device_budgets_are_independent() {
        let admission = admit_vulkan_capacity(
            &profile(VulkanMemoryArchitecture::Discrete),
            &VulkanCapacityPolicy {
                host_headroom_bytes: 512 << 20,
                device_reserve_bytes: 256 << 20,
                operator_device_ceiling_bytes: None,
            },
        )
        .unwrap();
        assert_eq!(admission.host_budget_bytes, 1536 << 20);
        assert_eq!(admission.device_budget_bytes, 5888 << 20);
        assert!(admission.fits(1500 << 20, 5 << 30));
    }
}
