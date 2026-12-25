//! Checked lifetime handoff eligibility, not a device allocation or authority.

#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceSpan {
    pub address: u64,
    pub bytes: usize,
}

impl DeviceSpan {
    fn end(self) -> Option<u64> {
        (self.address != 0 && self.bytes != 0)
            .then(|| self.address.checked_add(self.bytes as u64)).flatten()
    }

    fn disjoint(self, other: Self) -> bool {
        match (self.end(), other.end()) {
            (Some(end), Some(other_end)) => end <= other.address || other_end <= self.address,
            _ => false,
        }
    }
}

pub(crate) fn can_lend_projection_to_moe(
    workspace: DeviceSpan,
    required_bytes: usize,
    live_inputs: &[DeviceSpan],
) -> bool {
    required_bytes > 0 && workspace.bytes >= required_bytes
        && workspace.end().is_some()
        && !live_inputs.is_empty()
        && live_inputs.iter().all(|input| workspace.disjoint(*input))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permits_only_disjoint_live_inputs() {
        let workspace = DeviceSpan { address: 4096, bytes: 4096 };
        let external = DeviceSpan { address: 16384, bytes: 1024 };
        assert!(can_lend_projection_to_moe(workspace, 2048, &[external]));
        for alias in [workspace, DeviceSpan { address: 8000, bytes: 64 }, DeviceSpan { address: 8191, bytes: 2 }] {
            assert!(!can_lend_projection_to_moe(workspace, 2048, &[alias, external]));
        }
        assert!(!can_lend_projection_to_moe(workspace, 8192, &[external]));
    }

    #[test]
    fn rejects_overflowing_or_empty_spans() {
        let workspace = DeviceSpan { address: 4096, bytes: 4096 };
        let external = DeviceSpan { address: 16384, bytes: 1024 };
        for input in [DeviceSpan { address: 4095, bytes: 2 },
            DeviceSpan { address: 8191, bytes: 2 }, DeviceSpan { address: 0, bytes: 8 },
            DeviceSpan { address: u64::MAX - 1, bytes: 8 }] {
            assert!(!can_lend_projection_to_moe(workspace, 1024, &[input, external]));
        }
        assert!(!can_lend_projection_to_moe(workspace, 0, &[external]));
        assert!(!can_lend_projection_to_moe(workspace, 1024, &[]));
    }
}
