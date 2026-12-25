//! Rust-owned compilation and binding for the Q4/Q8 projection module.
//!
//! Model modules select an explicit source variant and target architecture.
//! This layer owns NVRTC, CUDA module lifetime, source attestation, and symbol
//! binding without calling the compatibility engine or Python.

#[cfg(target_os = "linux")]
use crate::cuda_nvrtc_module::bind_bundled_cuda_module;
#[cfg(any(target_os = "linux", test))]
use crate::cuda_nvrtc_module::CudaNvrtcMathMode;
use crate::cuda_nvrtc_module::{source_identity as nvrtc_source_identity, CudaNvrtcModule};
use crate::q4_q8_body_source::{projection_source, CudaQ4Q8BodyVariant};
use crate::{CudaQ4Q6ProjectionFunctionTable, CudaQ4Q6ProjectionKernel};

#[cfg(any(target_os = "linux", test))]
const CACHE_LABEL_PREFIX: &str = "q4_q6_projection_backend_spine_v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4ProjectionModuleIdentity {
    pub architecture: String,
    pub variant: CudaQ4Q8BodyVariant,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
}

pub struct Q4ProjectionModuleBinding {
    identity: Q4ProjectionModuleIdentity,
    function_table: CudaQ4Q6ProjectionFunctionTable,
    token_io: Q4TokenIoKernelHandles,
    _module: CudaNvrtcModule,
}

unsafe impl Send for Q4ProjectionModuleBinding {}

impl Q4ProjectionModuleBinding {
    pub fn identity(&self) -> &Q4ProjectionModuleIdentity {
        &self.identity
    }

    pub fn function_table(&self) -> CudaQ4Q6ProjectionFunctionTable {
        self.function_table
    }

    pub fn token_io_handles(&self) -> Q4TokenIoKernelHandles {
        self.token_io
    }

    pub fn require_pb1_q4_body(&self) -> Result<(), String> {
        let required = [
            CudaQ4Q6ProjectionKernel::Q4Direct,
            CudaQ4Q6ProjectionKernel::Q4DirectWarpRow,
            CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4,
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual,
        ];
        for kernel in required {
            if self.function_table.function_handle(kernel).unwrap_or(0) == 0 {
                return Err(format!(
                    "q4_projection_module_pb1_symbol_missing:{}",
                    kernel.symbol()
                ));
            }
        }
        if self
            .function_table
            .q8_activation_quantize_function_handle()
            .unwrap_or(0)
            == 0
        {
            return Err("q4_projection_module_pb1_quantizer_missing".into());
        }
        if !self.token_io.is_complete() {
            return Err("q4_projection_module_token_io_symbols_missing".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4TokenIoKernelHandles {
    pub token_embedding: u64,
    pub bf16_token_embedding: u64,
    pub zero_u64: u64,
    pub rowmajor_topk_inplace: u64,
}

impl Q4TokenIoKernelHandles {
    pub fn is_complete(self) -> bool {
        self.has_q4_embedding() && self.has_bf16_embedding() && self.has_selector()
    }

    pub fn has_q4_embedding(self) -> bool {
        self.token_embedding != 0
    }

    pub fn has_bf16_embedding(self) -> bool {
        self.bf16_token_embedding != 0
    }

    pub fn has_selector(self) -> bool {
        self.zero_u64 != 0 && self.rowmajor_topk_inplace != 0
    }
}

pub fn source_identity(
    architecture: &str,
    variant: CudaQ4Q8BodyVariant,
) -> Result<Q4ProjectionModuleIdentity, String> {
    let source = projection_source(None, variant);
    let identity = nvrtc_source_identity("q4_projection_identity", architecture, &source)?;
    Ok(Q4ProjectionModuleIdentity {
        architecture: identity.architecture,
        variant,
        source_sha256: identity.source_sha256,
        source_bytes: identity.source_bytes,
    })
}

#[cfg(any(target_os = "linux", test))]
fn projection_math_mode(variant: CudaQ4Q8BodyVariant) -> CudaNvrtcMathMode {
    if variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128 {
        CudaNvrtcMathMode::Fast
    } else {
        CudaNvrtcMathMode::Default
    }
}

#[cfg(target_os = "linux")]
pub fn bind_bundled_projection_module(
    architecture: &str,
    variant: CudaQ4Q8BodyVariant,
) -> Result<Q4ProjectionModuleBinding, String> {
    let identity = source_identity(architecture, variant)?;
    let source = projection_source(None, variant);
    let cache_label = format!("{CACHE_LABEL_PREFIX}_{}", variant.name());
    let module = bind_bundled_cuda_module(
        &cache_label,
        "lokai_q4_projection_spine.cu",
        architecture,
        &source,
        projection_math_mode(variant),
    )?;
    let table = bind_function_table(&module, &identity)?;
    let token_io = Q4TokenIoKernelHandles {
        token_embedding: module.required_function("lokai_q4_token_embedding_f32")? as u64,
        bf16_token_embedding: module.required_function("lokai_bf16_token_embedding_f32")? as u64,
        zero_u64: module.required_function("lokai_q4_token_io_zero_u64")? as u64,
        rowmajor_topk_inplace: module
            .required_function("lokai_q4_output_head_rowmajor_topk_inplace_f32")?
            as u64,
    };
    if std::env::var("LOKAI_ENGINE_CUDA_Q4_PROJECTION_RESOURCE_AUDIT")
        .ok()
        .as_deref()
        == Some("1")
    {
        let mut resources = Vec::new();
        for kernel in [
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual,
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4,
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8,
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4,
        ] {
            if module.optional_function(kernel.symbol())?.is_some() {
                let block_size = if matches!(
                    kernel,
                    CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8
                        | CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8
                ) {
                    match variant {
                        CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256 => 256,
                        CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64 => 64,
                        _ => 128,
                    }
                } else {
                    128
                };
                resources.push(module.function_resource_snapshot(kernel.symbol(), block_size)?);
            }
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
        {
            resources.push(module.function_resource_snapshot(
                "lokai_mlf_q4_k_q8_1_cooperative_ffn_island_f32",
                128,
            )?);
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
        {
            resources.push(module.function_resource_snapshot(
                "lokai_mlf_q4_k_gate_up_silu_q8_1_group32_f32_q8",
                256,
            )?);
        }
        eprintln!(
            "q4_projection_kernel_resources={}",
            serde_json::json!({
                "schema_version": "lokai.q4_projection_kernel_resources.v1",
                "variant": variant.name(),
                "kernels": resources,
                "diagnostic_only": true,
            })
        );
    }
    let binding = Q4ProjectionModuleBinding {
        identity,
        function_table: table,
        token_io,
        _module: module,
    };
    binding.require_pb1_q4_body()?;
    Ok(binding)
}

#[cfg(not(target_os = "linux"))]
pub fn bind_bundled_projection_module(
    _architecture: &str,
    _variant: CudaQ4Q8BodyVariant,
) -> Result<Q4ProjectionModuleBinding, String> {
    Err("q4_projection_module_requires_linux_cuda".into())
}

#[cfg(target_os = "linux")]
fn bind_function_table(
    module: &CudaNvrtcModule,
    identity: &Q4ProjectionModuleIdentity,
) -> Result<CudaQ4Q6ProjectionFunctionTable, String> {
    let mut required = [0usize; 6];
    for (slot, kernel) in CudaQ4Q6ProjectionKernel::REQUIRED.into_iter().enumerate() {
        required[slot] = module.required_function(kernel.symbol())?;
    }
    let mut table = CudaQ4Q6ProjectionFunctionTable::new_attested_bundled(
        module.handle(),
        identity.source_sha256,
        identity.source_bytes,
        required,
    )
    .map_err(|error| format!("q4_projection_module_function_table:{error}"))?;

    if let Some(handle) =
        optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow)?
    {
        table = table
            .with_q4_gate_up_silu_warp_row_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow,
    )? {
        table = table
            .with_q4_gate_up_silu_q8_warp_row_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8Rows2Shared,
    )? {
        table = table
            .with_q4_gate_up_silu_q8_rows2_shared_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluBatchWarpTile4PackedFactors,
    )? {
        table = table
            .with_q4_tiled_gate_up_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    let q8_tile = optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4)?;
    let gate_tile = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4,
    )?;
    if let (Some(q8), Some(gate)) = (q8_tile, gate_tile) {
        table = table
            .with_q4_q8_tile4_function_handles(q8, gate)
            .map_err(|error| error.to_string())?;
    }
    let q8_tile8 = optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8)?;
    let gate_tile8 = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8,
    )?;
    if let (Some(q8), Some(gate)) = (q8_tile8, gate_tile8) {
        table = table
            .with_q4_q8_tile8_function_handles(q8, gate)
            .map_err(|error| error.to_string())?;
    }
    let q8_vector_tile4 = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4,
    )?;
    let gate_vector_tile4 = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4,
    )?;
    if let (Some(q8), Some(gate)) = (q8_vector_tile4, gate_vector_tile4) {
        table = table
            .with_q4_q8_vector_tile4_function_handles(q8, gate)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual,
    )? {
        table = table
            .with_q4_q8_vector_tile4_residual_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) = optional_kernel(
        module,
        CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4,
    )? {
        table = table
            .with_q4_q8_grouped_vector_header_tile4_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    for (kernel, apply) in [
        (CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4, 0u8),
        (
            CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4,
            1u8,
        ),
        (CudaQ4Q6ProjectionKernel::Q4DirectMultiWarpRow, 2u8),
        (CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile4, 3u8),
        (CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile8, 4u8),
        (CudaQ4Q6ProjectionKernel::Q4DirectWarpRow, 5u8),
    ] {
        let Some(handle) = optional_kernel(module, kernel)? else {
            continue;
        };
        table = match apply {
            0 => table.with_q4_grouped_warp_row_fixed4_function_handle(handle),
            1 => table.with_q4_q8_grouped_flat_warp_row_fixed4_function_handle(handle),
            2 => table.with_q4_multi_warp_row_function_handle(handle),
            3 => table.with_q4_batch_warp_tile4_function_handle(handle),
            4 => table.with_q4_batch_warp_tile8_function_handle(handle),
            5 => table.with_q4_warp_row_function_handle(handle),
            _ => unreachable!(),
        }
        .map_err(|error| error.to_string())?;
    }
    let q8 = optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow)?;
    let quantizer = module.optional_function("lokai_mlf_q8_1_quantize_f32")?;
    if let (Some(q8), Some(quantizer)) = (q8, quantizer) {
        table = table
            .with_q4_q8_warp_row_function_handles(q8, quantizer)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) =
        optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual)?
    {
        table = table
            .with_q4_q8_warp_row_residual_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) = optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectQ8Mmvq4x128Row)?
    {
        table = table
            .with_q4_q8_mmvq4x128_row_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    if let Some(handle) =
        optional_kernel(module, CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128)?
    {
        table = table
            .with_q4_q8_grouped_mmvq4x128_function_handle(handle)
            .map_err(|error| error.to_string())?;
    }
    Ok(table)
}

#[cfg(target_os = "linux")]
fn optional_kernel(
    module: &CudaNvrtcModule,
    kernel: CudaQ4Q6ProjectionKernel,
) -> Result<Option<usize>, String> {
    module.optional_function(kernel.symbol())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_binds_architecture_and_variant_source() {
        let reference = source_identity("compute_86", CudaQ4Q8BodyVariant::Reference).unwrap();
        let vector = source_identity("compute_86", CudaQ4Q8BodyVariant::Pb1VectorHeaders).unwrap();
        let other_arch = source_identity("compute_75", CudaQ4Q8BodyVariant::Reference).unwrap();
        assert_ne!(reference.source_sha256, vector.source_sha256);
        assert_eq!(reference.source_sha256, other_arch.source_sha256);
        assert_ne!(reference.architecture, other_arch.architecture);
        assert!(reference.source_bytes > 0);
    }

    #[test]
    fn fast_math_is_explicit_and_all_other_variants_keep_default_math() {
        assert_eq!(
            projection_math_mode(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
            ),
            CudaNvrtcMathMode::Fast
        );
        assert_eq!(
            projection_math_mode(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128),
            CudaNvrtcMathMode::Default
        );
    }

    #[test]
    fn architecture_is_explicit_and_bounded() {
        for valid in ["compute_61", "compute_86", "compute_100"] {
            assert!(
                source_identity(valid, CudaQ4Q8BodyVariant::Reference).is_ok(),
                "{valid}"
            );
        }
        for invalid in [
            "",
            "sm_86",
            "compute_",
            "compute_8",
            "compute_1234",
            "compute_ab",
        ] {
            assert!(
                source_identity(invalid, CudaQ4Q8BodyVariant::Reference).is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn cache_identity_label_changes_with_variant() {
        let reference = format!(
            "{CACHE_LABEL_PREFIX}_{}",
            CudaQ4Q8BodyVariant::Reference.name()
        );
        let vector = format!(
            "{CACHE_LABEL_PREFIX}_{}",
            CudaQ4Q8BodyVariant::Pb1VectorHeaders.name()
        );
        assert_ne!(reference, vector);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a CUDA device and driver"]
    fn binds_real_pb1_module_without_compatibility_host() {
        let _stream = crate::cuda_session_stream::CudaSessionStream::create(
            "q4_projection_module_runtime_test",
        )
        .unwrap();
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".to_owned());
        let variant = std::env::var("LOKAI_TEST_Q4_BODY_VARIANT")
            .ok()
            .map(|value| CudaQ4Q8BodyVariant::from_name(&value).unwrap())
            .unwrap_or(CudaQ4Q8BodyVariant::Pb1VectorHeaders);
        let binding = bind_bundled_projection_module(&architecture, variant).unwrap();
        binding.require_pb1_q4_body().unwrap();
        assert_eq!(binding.identity().architecture, architecture);
        assert_eq!(binding.identity().variant, variant);
        assert!(binding.function_table().module_handle() != 0);
        assert!(binding.token_io_handles().is_complete());
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
        {
            let plan = crate::q4_cooperative_ffn_runtime::bind_q4_cooperative_ffn_plan(
                binding.function_table().module_handle(),
            )
            .unwrap();
            assert!(plan.function_handle != 0);
            assert!(plan.grid_blocks > 0);
            assert!(plan.blocks_per_multiprocessor > 0);
            assert!(plan.multiprocessor_count > 0);
            eprintln!("q4_cooperative_ffn_plan={plan:?}");
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
        {
            let plan = crate::q4_gate_up_output_quant_runtime::bind_q4_gate_up_output_quant_plan(
                binding.function_table().module_handle(),
                17_408,
            )
            .unwrap();
            assert!(plan.function_handle != 0);
            assert_eq!(plan.grid_blocks, 544);
            eprintln!("q4_gate_up_output_quant_plan={plan:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a CUDA device and driver"]
    fn publishes_bf16_embedding_row_bitwise_exact() {
        use crate::q4_token_io_runtime::{launch_bf16_embedding, Bf16EmbeddingLaunch};
        use crate::qwen35_block_tail_runtime::{
            allocate, copy_device_to_host, copy_host_to_device,
        };
        use std::mem::size_of;

        let stream = crate::cuda_session_stream::CudaSessionStream::create(
            "bf16_embedding_row_physical_test",
        )
        .unwrap();
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".to_owned());
        let binding =
            bind_bundled_projection_module(&architecture, CudaQ4Q8BodyVariant::Pb1VectorHeaders)
                .unwrap();

        const VOCAB: usize = 3;
        const HIDDEN: usize = 17;
        const TOKEN: usize = 1;
        let patterns = [
            0x0000u16, 0x8000, 0x3f80, 0xbf80, 0x4000, 0xc020, 0x3eaa, 0x7f7f, 0x0080,
        ];
        let payload: Vec<u16> = (0..VOCAB * HIDDEN)
            .map(|index| patterns[index % patterns.len()])
            .collect();
        let payload_device =
            allocate(payload.len() * size_of::<u16>(), "bf16_embedding_payload").unwrap();
        let output_device = allocate(HIDDEN * size_of::<f32>(), "bf16_embedding_output").unwrap();
        copy_host_to_device(
            payload_device.pointer,
            payload.as_ptr().cast(),
            payload.len() * size_of::<u16>(),
            "bf16_embedding_payload",
        )
        .unwrap();

        let receipt = launch_bf16_embedding(
            binding.token_io_handles(),
            Bf16EmbeddingLaunch {
                payload_device_address: payload_device.pointer as usize as u64,
                output_device_address: output_device.pointer as usize as u64,
                token_id: TOKEN as u64,
                vocab_size: VOCAB as u64,
                hidden_size: HIDDEN as u64,
                stream_address: stream.address(),
            },
        )
        .unwrap();
        assert_eq!(receipt.operation, "bf16_embedding");
        assert!(receipt.completion_deferred_to_caller);
        stream
            .synchronize("bf16_embedding_row_physical_test")
            .unwrap();

        let mut actual = vec![0.0f32; HIDDEN];
        copy_device_to_host(
            actual.as_mut_ptr().cast(),
            output_device.pointer,
            actual.len() * size_of::<f32>(),
            "bf16_embedding_output",
        )
        .unwrap();
        let expected = &payload[TOKEN * HIDDEN..(TOKEN + 1) * HIDDEN];
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                u32::from(*expected) << 16,
                "bf16 embedding mismatch at column {index}"
            );
        }
    }
}
