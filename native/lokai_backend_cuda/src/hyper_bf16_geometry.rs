//! Kernel work partitioning, not a model/context or action budget.

pub(crate) fn tunable_down_geometry(hidden: usize, hc: usize, rank: usize) -> bool {
    hc == 4 && matches!((hidden, rank), (2560, 320) | (2048, 256))
}

pub(crate) fn parse(down: Option<&str>, up: Option<&str>) -> Result<(u32, u32), String> {
    let down = down.unwrap_or("8").trim().parse::<u32>()
        .map_err(|_| "invalid_hyper_bf16_down_warps")?;
    let up = up.unwrap_or("0").trim().parse::<u32>()
        .map_err(|_| "invalid_hyper_bf16_up_features")?;
    if ![4, 8].contains(&down) || ![0, 8, 16, 32].contains(&up) {
        return Err("unsupported_hyper_bf16_geometry".into());
    }
    Ok((down, up))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defaults_preserve_the_original_path() { assert_eq!(parse(None, None).unwrap(), (8, 0)); }
    #[test]
    fn down_partitions_cover_both_supported_model_geometries() {
        assert!(tunable_down_geometry(2560, 4, 320));
        assert!(tunable_down_geometry(2048, 4, 256));
        assert!(!tunable_down_geometry(2048, 4, 320));
        assert!(!tunable_down_geometry(2048, 3, 256));
    }
    #[test]
    fn admits_only_implemented_partitions() {
        for down in ["4", "8"] { for up in ["0", "8", "16", "32"] {
            assert!(parse(Some(down), Some(up)).is_ok());
        }}
        for value in ["", "-1", "3", "128", "false", "4294967296"] {
            assert!(parse(Some(value), None).is_err());
            assert!(parse(None, Some(value)).is_err());
        }
    }
}
