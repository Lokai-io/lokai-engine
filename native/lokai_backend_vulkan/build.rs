use std::env;
use std::fs;
use std::path::PathBuf;

fn compile_wgsl_to_spv_bytes(source: &str) -> Result<Vec<u8>, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|error| error.to_string())?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| error.to_string())?;
    let words = naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options::default(),
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".to_string(),
        }),
    )
    .map_err(|error| error.to_string())?;
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    Ok(bytes)
}

fn main() {
    let cooperative = PathBuf::from("shaders/vulkan_q8_q8_cooperative.comp.wgsl");
    println!("cargo:rerun-if-changed={}", cooperative.display());
    let cooperative_source = fs::read_to_string(&cooperative).expect("Q8 cooperative shader");
    for rows in [1, 4, 8, 16] {
        let source = cooperative_source.replace("const ROW_TILE: u32 = 1u;",
            &format!("const ROW_TILE: u32 = {rows}u;"));
        let bytes = compile_wgsl_to_spv_bytes(&source).expect("compile cooperative Q8 shader");
        fs::write(PathBuf::from(env::var("OUT_DIR").unwrap())
            .join(format!("vulkan_q8_q8_cooperative_{rows}.spv")), bytes)
            .expect("write cooperative Q8 shader");
    }
    for (shader_name, output_name) in [
        ("vulkan_q1_rowdot.comp.wgsl", "vulkan_q1_rowdot.comp.spv"),
        (
            "vulkan_q1_q8_rowdot.comp.wgsl",
            "vulkan_q1_q8_rowdot.comp.spv",
        ),
        (
            "vulkan_q1_q8_rowdot_cooperative.comp.wgsl",
            "vulkan_q1_q8_rowdot_cooperative.comp.spv",
        ),
        (
            "vulkan_q1_q8_rowdot_packed_words.comp.wgsl",
            "vulkan_q1_q8_rowdot_packed_words.comp.spv",
        ),
        (
            "vulkan_q1_q8_rowdot_packed_words_row_tile.comp.wgsl",
            "vulkan_q1_q8_rowdot_packed_words_row_tile2.comp.spv",
        ),
        (
            "vulkan_q1_q8_swiglu_gate_up_row_tile4.comp.wgsl",
            "vulkan_q1_q8_swiglu_gate_up_row_tile4.comp.spv",
        ),
        (
            "vulkan_q1_q8_swiglu_gate_up_shared_activation_row_tile4.comp.wgsl",
            "vulkan_q1_q8_swiglu_gate_up_shared_activation_row_tile4.comp.spv",
        ),
        (
            "vulkan_swiglu_activation.comp.wgsl",
            "vulkan_swiglu_activation.comp.spv",
        ),
        (
            "vulkan_q8_quantize.comp.wgsl",
            "vulkan_q8_quantize.comp.spv",
        ),
        (
            "vulkan_q8_q8_rowdot_packed_words.comp.wgsl",
            "vulkan_q8_q8_rowdot_packed_words.comp.spv",
        ),
        (
            "vulkan_q8_q8_rowdot_packed_words_row_tile4.comp.wgsl",
            "vulkan_q8_q8_rowdot_packed_words_row_tile4.comp.spv",
        ),
    ] {
        println!("cargo:rerun-if-changed=shaders/{shader_name}");
        let shader_path = PathBuf::from("shaders").join(shader_name);
        let source = fs::read_to_string(&shader_path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", shader_path.display()));
        let bytes = compile_wgsl_to_spv_bytes(&source)
            .unwrap_or_else(|error| panic!("failed to compile {}: {error}", shader_path.display()));
        let output = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing")).join(output_name);
        fs::write(&output, bytes)
            .unwrap_or_else(|error| panic!("failed to write {}: {error}", output.display()));
    }

    let packed_path = PathBuf::from("shaders").join("vulkan_q1_q8_rowdot_packed_words.comp.wgsl");
    let packed_source = fs::read_to_string(&packed_path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", packed_path.display()));
    for width in [32usize, 128, 256] {
        let variant = packed_source.replace(
            "@workgroup_size(64, 1, 1)",
            &format!("@workgroup_size({width}, 1, 1)"),
        );
        let bytes = compile_wgsl_to_spv_bytes(&variant).unwrap_or_else(|error| {
            panic!("failed to compile packed Q1/Q8 width {width}: {error}")
        });
        let output = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing")).join(format!(
            "vulkan_q1_q8_rowdot_packed_words_w{width}.comp.spv"
        ));
        fs::write(&output, bytes)
            .unwrap_or_else(|error| panic!("failed to write {}: {error}", output.display()));
    }

    let row_tile_path =
        PathBuf::from("shaders").join("vulkan_q1_q8_rowdot_packed_words_row_tile.comp.wgsl");
    let row_tile_source = fs::read_to_string(&row_tile_path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", row_tile_path.display()));
    let row_tile4_source =
        row_tile_source.replace("const ROW_TILE: u32 = 2u;", "const ROW_TILE: u32 = 4u;");
    let row_tile4_bytes = compile_wgsl_to_spv_bytes(&row_tile4_source)
        .unwrap_or_else(|error| panic!("failed to compile packed Q1/Q8 row tile 4: {error}"));
    let row_tile4_output = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"))
        .join("vulkan_q1_q8_rowdot_packed_words_row_tile4.comp.spv");
    fs::write(&row_tile4_output, row_tile4_bytes)
        .unwrap_or_else(|error| panic!("failed to write {}: {error}", row_tile4_output.display()));

    let row_tile8_source = row_tile_source
        .replace("const ROW_TILE: u32 = 2u;", "const ROW_TILE: u32 = 8u;")
        .replace(
            "var results: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);",
            "var results: array<f32, 8> = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);",
        );
    if row_tile8_source == row_tile_source || !row_tile8_source.contains("array<f32, 8>") {
        panic!("packed Q1/Q8 row tile 8 source specialization failed");
    }
    let row_tile8_bytes = compile_wgsl_to_spv_bytes(&row_tile8_source)
        .unwrap_or_else(|error| panic!("failed to compile packed Q1/Q8 row tile 8: {error}"));
    let row_tile8_output = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"))
        .join("vulkan_q1_q8_rowdot_packed_words_row_tile8.comp.spv");
    fs::write(&row_tile8_output, row_tile8_bytes)
        .unwrap_or_else(|error| panic!("failed to write {}: {error}", row_tile8_output.display()));

    let q8_row_tile4_path =
        PathBuf::from("shaders").join("vulkan_q8_q8_rowdot_packed_words_row_tile4.comp.wgsl");
    let q8_row_tile4_source = fs::read_to_string(&q8_row_tile4_path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", q8_row_tile4_path.display()));
    let q8_row_tile8_source = q8_row_tile4_source
        .replace("const ROW_TILE: u32 = 4u;", "const ROW_TILE: u32 = 8u;")
        .replace(
            "var results: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);",
            "var results: array<f32, 8> = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);",
        );
    if q8_row_tile8_source == q8_row_tile4_source || !q8_row_tile8_source.contains("array<f32, 8>")
    {
        panic!("packed Q8/Q8 row tile 8 source specialization failed");
    }
    let q8_row_tile8_bytes = compile_wgsl_to_spv_bytes(&q8_row_tile8_source)
        .unwrap_or_else(|error| panic!("failed to compile packed Q8/Q8 row tile 8: {error}"));
    let q8_row_tile8_output = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"))
        .join("vulkan_q8_q8_rowdot_packed_words_row_tile8.comp.spv");
    fs::write(&q8_row_tile8_output, q8_row_tile8_bytes).unwrap_or_else(|error| {
        panic!("failed to write {}: {error}", q8_row_tile8_output.display())
    });

    let q8_row_tile16_source = q8_row_tile4_source
        .replace("const ROW_TILE: u32 = 4u;", "const ROW_TILE: u32 = 16u;")
        .replace(
            "var results: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);",
            "var results: array<f32, 16> = array<f32, 16>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);",
        );
    if q8_row_tile16_source == q8_row_tile4_source
        || !q8_row_tile16_source.contains("array<f32, 16>")
    {
        panic!("packed Q8/Q8 row tile 16 source specialization failed");
    }
    let q8_row_tile16_bytes = compile_wgsl_to_spv_bytes(&q8_row_tile16_source)
        .unwrap_or_else(|error| panic!("failed to compile packed Q8/Q8 row tile 16: {error}"));
    let q8_row_tile16_output = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"))
        .join("vulkan_q8_q8_rowdot_packed_words_row_tile16.comp.spv");
    fs::write(&q8_row_tile16_output, q8_row_tile16_bytes).unwrap_or_else(|error| {
        panic!(
            "failed to write {}: {error}",
            q8_row_tile16_output.display()
        )
    });
    let base_q8 = fs::read_to_string("shaders/vulkan_q8_q8_rowdot_packed_words.comp.wgsl")
        .expect("packed Q8 source");
    for (rows, source) in [(1, &base_q8), (4, &q8_row_tile4_source),
        (8, &q8_row_tile8_source), (16, &q8_row_tile16_source)] {
        let begin = source.find("fn f16_bits_to_f32(").expect("half decoder start");
        let end = source.find("fn load_u16_le(").expect("half decoder end");
        assert!(end > begin);
        let optimized = format!("{}fn f16_bits_to_f32(bits: u32) -> f32 {{ return unpack2x16float(bits).x; }}\n\n{}",
            &source[..begin], &source[end..]);
        let bytes = compile_wgsl_to_spv_bytes(&optimized).expect("compile native-half Q8 shader");
        fs::write(PathBuf::from(env::var("OUT_DIR").unwrap())
            .join(format!("vulkan_q8_q8_native_half_{rows}.spv")), bytes)
            .expect("write native-half Q8 shader");
    }
}
