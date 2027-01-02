use crate::dimensions::{validate_dimensions, Bf16Dims, REQUIRED_FAMILIES};
use crate::manifest::build_manifest;
use crate::pattern::{parse_pattern, LayerKind, CANONICAL_PATTERN};

#[test]
fn test_canonical_pattern_exactly_42_positions_and_kinds_match() {
    let pattern = parse_pattern(CANONICAL_PATTERN).expect("canonical pattern should parse");
    assert_eq!(
        pattern.len(),
        42,
        "canonical pattern must have exactly 42 positions"
    );

    // Each parsed LayerKind must equal the kind represented by the corresponding canonical character
    for (i, (layer, ch)) in pattern
        .layers
        .iter()
        .zip(CANONICAL_PATTERN.chars())
        .enumerate()
    {
        let expected = LayerKind::from_char(ch)
            .unwrap_or_else(|| panic!("char {:?} at position {} should be valid", ch, i));
        assert_eq!(
            *layer, expected,
            "layer {} kind mismatch: got {:?}, expected {:?}",
            i, layer, expected
        );
    }
}

#[test]
fn test_invalid_characters_rejected() {
    // A pattern with an invalid character 'X' must be rejected
    let bad = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-";
    let mut chars: Vec<char> = bad.chars().collect();
    chars[0] = 'X';
    let bad_str: String = chars.iter().collect();
    assert!(
        parse_pattern(&bad_str).is_err(),
        "pattern with invalid char 'X' must be rejected"
    );

    // Another invalid character 'A'
    let mut chars2: Vec<char> = bad.chars().collect();
    chars2[5] = 'A';
    let bad_str2: String = chars2.iter().collect();
    assert!(
        parse_pattern(&bad_str2).is_err(),
        "pattern with invalid char 'A' must be rejected"
    );
}

#[test]
fn test_wrong_nonzero_dimension_rejected() {
    let mut dims = Bf16Dims::canonical();
    dims.hidden_size = 1024;
    let result = validate_dimensions(&dims);
    assert!(
        result.is_err(),
        "hidden_size=1024 must be rejected by validate_dimensions"
    );
    let err = result.unwrap_err();
    assert!(
        err.contains("hidden_size"),
        "error should mention hidden_size, got: {}",
        err
    );
}

#[test]
fn test_all_ownership_flags_are_true() {
    let pattern = parse_pattern(CANONICAL_PATTERN).expect("canonical pattern should parse");
    let dims = Bf16Dims::canonical();
    let manifest = build_manifest(&pattern, &dims).expect("manifest should build");

    let flags = [
        "planning_only",
        "no_token_loop",
        "no_backend_executor",
        "no_native_warden",
        "no_device_token_state",
        "no_q8",
        "no_executable",
        "no_promotion",
    ];
    for flag in flags.iter() {
        let val = manifest
            .get(*flag)
            .unwrap_or_else(|| panic!("missing flag: {}", flag));
        assert_eq!(
            val.as_bool(),
            Some(true),
            "flag {} must be exactly true, got: {}",
            flag,
            val
        );
    }
}

#[test]
fn test_manifest_contains_all_dimension_fields_with_canonical_values() {
    let pattern = parse_pattern(CANONICAL_PATTERN).expect("canonical pattern should parse");
    let dims = Bf16Dims::canonical();
    let manifest = build_manifest(&pattern, &dims).expect("manifest should build");

    let expected_fields: &[(&str, serde_json::Value)] = &[
        ("source_precision", serde_json::json!("bf16")),
        ("hidden_size", serde_json::json!(3136)),
        ("num_layers", serde_json::json!(42)),
        ("num_attention_heads", serde_json::json!(40)),
        ("num_kv_heads", serde_json::json!(8)),
        ("attention_head_dim", serde_json::json!(128)),
        ("intermediate_size", serde_json::json!(12544)),
        ("vocab_size", serde_json::json!(131072)),
        ("mamba_heads", serde_json::json!(96)),
        ("mamba_head_dim", serde_json::json!(80)),
        ("mamba_d_state", serde_json::json!(128)),
        ("mamba_groups", serde_json::json!(8)),
        ("mamba_d_conv", serde_json::json!(4)),
        ("mamba_expand", serde_json::json!(2)),
        ("mamba_chunk_size", serde_json::json!(256)),
    ];

    for (field, expected_val) in expected_fields.iter() {
        let actual = manifest
            .get(*field)
            .unwrap_or_else(|| panic!("missing field: {}", field));
        assert_eq!(
            *actual, *expected_val,
            "field {} mismatch: got {:?}, expected {:?}",
            field, actual, expected_val
        );
    }

    // Also verify required_tensor_families has all 15 families
    let families = manifest.get("required_tensor_families").unwrap();
    let fam_arr = families.as_array().unwrap();
    assert_eq!(
        fam_arr.len(),
        REQUIRED_FAMILIES.len(),
        "required_tensor_families must have {} entries",
        REQUIRED_FAMILIES.len()
    );
}

#[test]
fn test_two_independently_built_manifests_are_equal() {
    let pattern1 = parse_pattern(CANONICAL_PATTERN).expect("canonical pattern should parse");
    let dims1 = Bf16Dims::canonical();
    let manifest1 = build_manifest(&pattern1, &dims1).expect("manifest 1 should build");

    let pattern2 = parse_pattern(CANONICAL_PATTERN).expect("canonical pattern should parse");
    let dims2 = Bf16Dims::canonical();
    let manifest2 = build_manifest(&pattern2, &dims2).expect("manifest 2 should build");

    assert_eq!(
        manifest1, manifest2,
        "two independently built manifests from same inputs must be exactly equal"
    );
}
