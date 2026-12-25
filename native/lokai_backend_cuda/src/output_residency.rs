use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaOutputResidencyRequest {
    pub explicit: bool,
    pub automatic: bool,
    pub cache_present: bool,
    pub required_bytes: u64,
    pub maximum_bytes: u64,
    pub free_bytes: Option<u64>,
    pub reserve_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaOutputResidencyDecision {
    pub requested: bool,
    pub explicit: bool,
    pub automatic: bool,
    pub active: bool,
    pub reason: String,
    pub cache_present: bool,
    pub required_bytes: u64,
    pub maximum_bytes: u64,
    pub free_bytes: Option<u64>,
    pub reserve_bytes: u64,
    pub free_after_bytes: Option<u64>,
}

/// Select output residency without guessing from device class. Explicit policy
/// remains authoritative; automatic policy fails closed to streaming whenever
/// live capacity is unavailable or cannot preserve the requested reserve.
pub fn decide_output_residency(request: CudaOutputResidencyRequest) -> CudaOutputResidencyDecision {
    let requested = request.explicit || request.automatic;
    let free_after_bytes = request
        .free_bytes
        .map(|free| free.saturating_sub(request.required_bytes));
    let (active, reason) = if !requested {
        (false, "not_requested")
    } else if request.required_bytes == 0 {
        (false, "zero_required_bytes")
    } else if request.cache_present {
        (true, "resident_cache_hit")
    } else if request.explicit {
        (true, "explicit_enabled")
    } else if request.required_bytes > request.maximum_bytes {
        (false, "required_bytes_exceed_cap")
    } else if let Some(free) = request.free_bytes {
        let required_with_reserve = request.required_bytes.saturating_add(request.reserve_bytes);
        if free >= required_with_reserve {
            (true, "automatic_capacity_admitted")
        } else {
            (false, "automatic_insufficient_free_after_reserve")
        }
    } else {
        (false, "automatic_memory_snapshot_unavailable")
    };
    CudaOutputResidencyDecision {
        requested,
        explicit: request.explicit,
        automatic: request.automatic,
        active,
        reason: reason.to_string(),
        cache_present: request.cache_present,
        required_bytes: request.required_bytes,
        maximum_bytes: request.maximum_bytes,
        free_bytes: request.free_bytes,
        reserve_bytes: request.reserve_bytes,
        free_after_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn automatic(free_bytes: Option<u64>) -> CudaOutputResidencyRequest {
        CudaOutputResidencyRequest {
            explicit: false,
            automatic: true,
            cache_present: false,
            required_bytes: 5_000,
            maximum_bytes: 6_000,
            free_bytes,
            reserve_bytes: 2_000,
        }
    }

    #[test]
    fn automatic_admits_exact_capacity_boundary() {
        let decision = decide_output_residency(automatic(Some(7_000)));
        assert!(decision.active);
        assert_eq!(decision.reason, "automatic_capacity_admitted");
        assert_eq!(decision.free_after_bytes, Some(2_000));
    }

    #[test]
    fn automatic_preserves_reserve_and_fails_closed_without_memory_truth() {
        let insufficient = decide_output_residency(automatic(Some(6_999)));
        assert!(!insufficient.active);
        assert_eq!(
            insufficient.reason,
            "automatic_insufficient_free_after_reserve"
        );
        let unavailable = decide_output_residency(automatic(None));
        assert!(!unavailable.active);
        assert_eq!(unavailable.reason, "automatic_memory_snapshot_unavailable");
    }

    #[test]
    fn warm_cache_remains_active_when_current_free_memory_falls() {
        let mut request = automatic(Some(128));
        request.cache_present = true;
        let decision = decide_output_residency(request);
        assert!(decision.active);
        assert_eq!(decision.reason, "resident_cache_hit");
    }

    #[test]
    fn explicit_policy_remains_authoritative() {
        let mut request = automatic(None);
        request.explicit = true;
        request.automatic = false;
        request.maximum_bytes = 1;
        let decision = decide_output_residency(request);
        assert!(decision.active);
        assert_eq!(decision.reason, "explicit_enabled");
    }

    #[test]
    fn automatic_rejects_a_head_larger_than_its_cap() {
        let mut request = automatic(Some(100_000));
        request.maximum_bytes = 4_999;
        let decision = decide_output_residency(request);
        assert!(!decision.active);
        assert_eq!(decision.reason, "required_bytes_exceed_cap");
    }
}
