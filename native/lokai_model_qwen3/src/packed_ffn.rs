//! Backend-neutral packed Qwen3 dense FFN execution island.

use lokai_quant_dispatch::{project_packed_batch, PackedMatrix};
use std::error::Error;
use std::fmt;

/// Backend seam for a complete dense FFN island.
///
/// Implementations may keep source, activation, scratch, and synchronization
/// state private. Returning from `gated_ffn` is the single host-visible
/// completion boundary for gate, up, activation, and down.
pub trait Qwen3PackedFfnProvider: fmt::Debug {
    fn provider_id(&self) -> &'static str;

    /// A prepared execution view may replace only these integer projections.
    fn accepts_ordered_integer_projection(&self, _matrix: PackedMatrix<'_>, _rows: usize) -> bool {
        false
    }

    fn ffn_schedule(&self, _rows: usize) -> &'static str {
        "provider_default"
    }

    fn attention_input_schedule(&self, _rows: usize) -> &'static str {
        "separate_q_k_v_projection"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String>;

    fn project_pair(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        Ok((
            self.project(first, input, rows)?,
            self.project(second, input, rows)?,
        ))
    }

    fn project_three(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        third: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        Ok((
            self.project(first, input, rows)?,
            self.project(second, input, rows)?,
            self.project(third, input, rows)?,
        ))
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        let (gate_output, up_output) = self.project_pair(gate, up, normalized_input, rows)?;
        if gate_output.len() != up_output.len() {
            return Err("qwen3_ffn_gate_up_length_mismatch".into());
        }
        let activated = gate_output
            .iter()
            .zip(&up_output)
            .map(|(gate_value, up_value)| silu(*gate_value) * *up_value)
            .collect::<Vec<_>>();
        self.project(down, &activated, rows)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReferenceCpuPackedFfnProvider;

impl Qwen3PackedFfnProvider for ReferenceCpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.reference.packed_ffn.cpu.v1"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        project_packed_batch(matrix, input, rows).map_err(|error| error.to_string())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Avx2CpuPackedFfnProvider;

impl Qwen3PackedFfnProvider for Avx2CpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.classic-avx2.packed_ffn.cpu.candidate.v1"
    }

    fn ffn_schedule(&self, _rows: usize) -> &'static str {
        "separate_gate_up_then_swiglu"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(target_arch = "x86_64")]
        if matrix.format == lokai_quant_dispatch::PackedFormat::Q4_0 {
            return lokai_quant_q4_q5_q8::project_batch_q4_avx2(
                matrix.payload,
                input,
                rows,
                matrix.input_dim,
                matrix.output_dim,
            )
            .map_err(|error| error.to_string());
        }
        #[cfg(target_arch = "x86_64")]
        if matrix.format == lokai_quant_dispatch::PackedFormat::Q8_0 {
            return lokai_quant_q4_q5_q8::project_batch_q8_avx2(
                matrix.payload,
                input,
                rows,
                matrix.input_dim,
                matrix.output_dim,
            )
            .map_err(|error| error.to_string());
        }
        project_packed_batch(matrix, input, rows).map_err(|error| error.to_string())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Avx2FusedFfnCpuPackedFfnProvider;

impl Qwen3PackedFfnProvider for Avx2FusedFfnCpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.classic-avx2-fused-ffn.packed_ffn.cpu.canary.v1"
    }

    fn ffn_schedule(&self, _rows: usize) -> &'static str {
        "fused_gate_up_swiglu"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        Avx2CpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if gate.format == PackedFormat::Q8_0
            && up.format == PackedFormat::Q8_0
            && down.format == PackedFormat::Q8_0
        {
            #[cfg(target_arch = "x86_64")]
            {
                let activated = lokai_quant_q4_q5_q8::project_batch_q8_swiglu_avx2(
                    gate.payload,
                    up.payload,
                    normalized_input,
                    rows,
                    gate.input_dim,
                    gate.output_dim,
                )
                .map_err(|error| error.to_string())?;
                return lokai_quant_q4_q5_q8::project_batch_q8_avx2(
                    down.payload,
                    &activated,
                    rows,
                    down.input_dim,
                    down.output_dim,
                )
                .map_err(|error| error.to_string());
            }
        }

        let (gate_output, up_output) = self.project_pair(gate, up, normalized_input, rows)?;
        if gate_output.len() != up_output.len() {
            return Err("qwen3_ffn_gate_up_length_mismatch".into());
        }
        let activated = gate_output
            .iter()
            .zip(&up_output)
            .map(|(gate_value, up_value)| silu(*gate_value) * *up_value)
            .collect::<Vec<_>>();
        self.project(down, &activated, rows)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Avx2AdaptiveFfnCpuPackedFfnProvider;

impl Qwen3PackedFfnProvider for Avx2AdaptiveFfnCpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.classic-avx2-adaptive-pb1-fused-ffn.cpu.candidate.v1"
    }

    fn ffn_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 {
            "pb1_fused_gate_up_swiglu"
        } else {
            "multirow_separate_gate_up_then_swiglu"
        }
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        Avx2CpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        if rows == 1 {
            Avx2FusedFfnCpuPackedFfnProvider.gated_ffn(gate, up, down, normalized_input, rows)
        } else {
            Avx2CpuPackedFfnProvider.gated_ffn(gate, up, down, normalized_input, rows)
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Avx2AdaptiveFfnQkvCpuPackedFfnProvider;

impl Qwen3PackedFfnProvider for Avx2AdaptiveFfnQkvCpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.classic-avx2-adaptive-pb1-fused-ffn-qkv.cpu.canary.v1"
    }

    fn ffn_schedule(&self, rows: usize) -> &'static str {
        Avx2AdaptiveFfnCpuPackedFfnProvider.ffn_schedule(rows)
    }

    fn attention_input_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 {
            "pb1_disjoint_qkv_single_traversal"
        } else {
            "multirow_separate_q_k_v_projection"
        }
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        Avx2AdaptiveFfnCpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn project_three(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        third: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        use lokai_quant_dispatch::PackedFormat;

        if rows == 1
            && first.format == PackedFormat::Q8_0
            && second.format == PackedFormat::Q8_0
            && third.format == PackedFormat::Q8_0
            && first.input_dim == second.input_dim
            && first.input_dim == third.input_dim
        {
            #[cfg(target_arch = "x86_64")]
            {
                return lokai_quant_q4_q5_q8::project_pb1_q8_disjoint_three_avx2(
                    first.payload,
                    first.output_dim,
                    second.payload,
                    second.output_dim,
                    third.payload,
                    third.output_dim,
                    input,
                    first.input_dim,
                )
                .map_err(|error| error.to_string());
            }
        }

        Avx2AdaptiveFfnCpuPackedFfnProvider.project_three(first, second, third, input, rows)
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        Avx2AdaptiveFfnCpuPackedFfnProvider.gated_ffn(gate, up, down, normalized_input, rows)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Avx2AdaptiveRowInterleavedCpuPackedFfnProvider;

impl Qwen3PackedFfnProvider for Avx2AdaptiveRowInterleavedCpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.classic-avx2-adaptive-pb1-row-interleaved.cpu.canary.v1"
    }

    fn ffn_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 {
            "pb1_interleaved_gate_up_swiglu_down"
        } else {
            Avx2AdaptiveFfnQkvCpuPackedFfnProvider.ffn_schedule(rows)
        }
    }

    fn attention_input_schedule(&self, rows: usize) -> &'static str {
        Avx2AdaptiveFfnQkvCpuPackedFfnProvider.attention_input_schedule(rows)
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        if rows == 1 && matrix.format == lokai_quant_dispatch::PackedFormat::Q8_0 {
            #[cfg(target_arch = "x86_64")]
            {
                return lokai_quant_q4_q5_q8::project_pb1_q8_interleaved_avx2(
                    matrix.payload,
                    input,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| error.to_string());
            }
        }
        Avx2AdaptiveFfnQkvCpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn project_three(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        third: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        Avx2AdaptiveFfnQkvCpuPackedFfnProvider.project_three(first, second, third, input, rows)
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if rows == 1
            && gate.format == PackedFormat::Q8_0
            && up.format == PackedFormat::Q8_0
            && down.format == PackedFormat::Q8_0
        {
            #[cfg(target_arch = "x86_64")]
            {
                let activated = lokai_quant_q4_q5_q8::project_pb1_q8_swiglu_interleaved_avx2(
                    gate.payload,
                    up.payload,
                    normalized_input,
                    gate.input_dim,
                    gate.output_dim,
                )
                .map_err(|error| error.to_string())?;
                return lokai_quant_q4_q5_q8::project_pb1_q8_interleaved_avx2(
                    down.payload,
                    &activated,
                    down.input_dim,
                    down.output_dim,
                )
                .map_err(|error| error.to_string());
            }
        }

        Avx2AdaptiveFfnQkvCpuPackedFfnProvider.gated_ffn(gate, up, down, normalized_input, rows)
    }
}

#[cfg(feature = "avx512-canary")]
#[derive(Clone, Copy, Debug, Default)]
pub struct Avx512CpuPackedFfnProvider;

#[cfg(feature = "avx512-canary")]
impl Qwen3PackedFfnProvider for Avx512CpuPackedFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.classic-avx512.packed_ffn.cpu.canary.v1"
    }

    fn ffn_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 { "pb1_avx512_interleaved_gate_up_swiglu_down" }
        else { "multirow_avx512_fused_gate_up_swiglu" }
    }

    fn attention_input_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 { "pb1_avx512_disjoint_qkv_single_traversal" }
        else { "multirow_separate_q_k_v_projection" }
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(target_arch = "x86_64")]
        if matrix.format == lokai_quant_dispatch::PackedFormat::Q8_0 {
            if rows == 1 {
                return lokai_quant_q4_q5_q8::project_pb1_q8_interleaved_avx512(
                    matrix.payload, input, matrix.input_dim, matrix.output_dim,
                ).map_err(|error| error.to_string());
            }
            return lokai_quant_q4_q5_q8::project_batch_q8_avx512(
                matrix.payload,
                input,
                rows,
                matrix.input_dim,
                matrix.output_dim,
            )
            .map_err(|error| error.to_string());
        }
        Avx2CpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn project_three(
        &self, first: PackedMatrix<'_>, second: PackedMatrix<'_>,
        third: PackedMatrix<'_>, input: &[f32], rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        use lokai_quant_dispatch::PackedFormat;
        if rows == 1 && first.format == PackedFormat::Q8_0
            && second.format == PackedFormat::Q8_0 && third.format == PackedFormat::Q8_0
            && first.input_dim == second.input_dim && first.input_dim == third.input_dim
        {
            #[cfg(target_arch = "x86_64")]
            return lokai_quant_q4_q5_q8::project_pb1_q8_disjoint_three_avx512(
                first.payload, first.output_dim, second.payload, second.output_dim,
                third.payload, third.output_dim, input, first.input_dim,
            ).map_err(|error| error.to_string());
        }
        Ok((self.project(first, input, rows)?, self.project(second, input, rows)?,
            self.project(third, input, rows)?))
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if gate.format == PackedFormat::Q8_0
            && up.format == PackedFormat::Q8_0
            && down.format == PackedFormat::Q8_0
        {
            #[cfg(target_arch = "x86_64")]
            {
                let activated = if rows == 1 {
                    lokai_quant_q4_q5_q8::project_pb1_q8_swiglu_interleaved_avx512(
                        gate.payload, up.payload, normalized_input, gate.input_dim, gate.output_dim,
                    )
                } else {
                    lokai_quant_q4_q5_q8::project_batch_q8_swiglu_avx512(
                        gate.payload, up.payload, normalized_input, rows, gate.input_dim, gate.output_dim,
                    )
                }.map_err(|error| error.to_string())?;
                return self.project(down, &activated, rows);
            }
        }

        let (gate_output, up_output) = self.project_pair(gate, up, normalized_input, rows)?;
        if gate_output.len() != up_output.len() {
            return Err("qwen3_ffn_gate_up_length_mismatch".into());
        }
        let activated = gate_output
            .iter()
            .zip(&up_output)
            .map(|(gate_value, up_value)| silu(*gate_value) * *up_value)
            .collect::<Vec<_>>();
        self.project(down, &activated, rows)
    }
}

#[cfg(feature = "avx512-canary")]
#[derive(Clone, Copy, Debug, Default)]
pub struct Avx512WidePrefillCpuProvider<const MATRIX: bool = false>;

#[cfg(feature = "avx512-canary")]
impl<const MATRIX: bool> Qwen3PackedFfnProvider for Avx512WidePrefillCpuProvider<MATRIX> {
    fn provider_id(&self) -> &'static str {
        if MATRIX { "lokai.qwen3.avx512-matrix-8x16-avx2-pb1.cpu.canary.v1" }
        else { "lokai.qwen3.avx512-prompt-tiles-avx2-pb1.cpu.canary.v1" }
    }
    fn ffn_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 { Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.ffn_schedule(rows) }
        else if MATRIX { "prompt_matrix_8x16_reuse_q8_weights_gate_up_swiglu_down" }
        else { "prompt_row_tiles8_reuse_q8_weights_gate_up_swiglu_down" }
    }
    fn attention_input_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 { Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.attention_input_schedule(rows) }
        else if MATRIX { "prompt_matrix_8x16_reuse_q8_weights_q_k_v" }
        else { "prompt_row_tiles8_reuse_q8_weights_q_k_v" }
    }
    fn project(&self, matrix: PackedMatrix<'_>, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        #[cfg(target_arch = "x86_64")]
        if rows > 1 && matrix.format == lokai_quant_dispatch::PackedFormat::Q8_0 {
            if MATRIX {
                return lokai_quant_q4_q5_q8::project_batch_q8_matrix_avx512(
                    matrix.payload, input, rows, matrix.input_dim, matrix.output_dim,
                ).map_err(|error| error.to_string());
            }
            return lokai_quant_q4_q5_q8::project_batch_q8_wide_avx512(
                matrix.payload, input, rows, matrix.input_dim, matrix.output_dim,
            ).map_err(|error| error.to_string());
        }
        Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.project(matrix, input, rows)
    }
    fn project_three(
        &self, first: PackedMatrix<'_>, second: PackedMatrix<'_>, third: PackedMatrix<'_>,
        input: &[f32], rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        if rows == 1 {
            return Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.project_three(first, second, third, input, rows);
        }
        Ok((self.project(first, input, rows)?, self.project(second, input, rows)?, self.project(third, input, rows)?))
    }
    fn gated_ffn(
        &self, gate: PackedMatrix<'_>, up: PackedMatrix<'_>, down: PackedMatrix<'_>,
        input: &[f32], rows: usize,
    ) -> Result<Vec<f32>, String> {
        if rows == 1 {
            return Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.gated_ffn(gate, up, down, input, rows);
        }
        let gate = self.project(gate, input, rows)?;
        let up = self.project(up, input, rows)?;
        if gate.len() != up.len() { return Err("qwen3_ffn_gate_up_length_mismatch".into()); }
        let activated = gate.iter().zip(&up).map(|(g, u)| silu(*g) * *u).collect::<Vec<_>>();
        self.project(down, &activated, rows)
    }
}

/// Explicit Q8 activation-quantized decode experiment. Prefill keeps the
/// matrix provider when available, rather than falling back to decode dots.
#[derive(Clone, Copy, Debug, Default)]
pub struct Avx2Q8DecodeWidePrefillProvider<const INTEGER_PREFILL: bool = false>;

impl<const INTEGER_PREFILL: bool> Avx2Q8DecodeWidePrefillProvider<INTEGER_PREFILL> {
    fn integer_prefill(&self) -> bool {
        #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
        if std::is_x86_feature_detected!("avx512f") { return INTEGER_PREFILL; }
        true
    }

    fn prefill_provider(&self) -> &dyn Qwen3PackedFfnProvider {
        #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
        if std::is_x86_feature_detected!("avx512f") {
            return &Avx512WidePrefillCpuProvider::<true>;
        }
        &Avx2AdaptiveRowInterleavedCpuPackedFfnProvider
    }
}

impl<const INTEGER_PREFILL: bool> Qwen3PackedFfnProvider for Avx2Q8DecodeWidePrefillProvider<INTEGER_PREFILL> {
    fn accepts_ordered_integer_projection(&self, matrix: PackedMatrix<'_>, rows: usize) -> bool {
        (rows == 1 || self.integer_prefill()) && matrix.format == lokai_quant_dispatch::PackedFormat::Q8_0
    }

    fn provider_id(&self) -> &'static str {
        if INTEGER_PREFILL { "lokai.qwen3.q8-avx2-integer-all.cpu.candidate.v1" }
        else { "lokai.qwen3.q8-avx2-integer-decode-wide-prefill.cpu.candidate.v1" }
    }

    fn ffn_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 { "q8_activation_avx2_shared_gate_up_then_down" }
        else if self.integer_prefill() { "q8_activation_avx2_prompt_tiles8_shared_gate_up_then_down" }
        else { self.prefill_provider().ffn_schedule(rows) }
    }

    fn attention_input_schedule(&self, rows: usize) -> &'static str {
        if rows == 1 { "q8_activation_avx2_shared_qkv" }
        else if self.integer_prefill() { "q8_activation_avx2_prompt_tiles8_shared_qkv" }
        else { self.prefill_provider().attention_input_schedule(rows) }
    }

    fn project(&self, matrix: PackedMatrix<'_>, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        #[cfg(target_arch = "x86_64")]
        if (rows == 1 || self.integer_prefill()) && matrix.format == lokai_quant_dispatch::PackedFormat::Q8_0 {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, matrix.input_dim)
                .map_err(|error| error.to_string())?;
            return lokai_quant_q4_q5_q8::project_batch_q8_activations_avx2(
                matrix.payload, &prepared, matrix.output_dim,
            ).map_err(|error| error.to_string());
        }
        self.prefill_provider().project(matrix, input, rows)
    }

    fn project_pair(&self, first: PackedMatrix<'_>, second: PackedMatrix<'_>, input: &[f32], rows: usize)
        -> Result<(Vec<f32>, Vec<f32>), String> {
        #[cfg(target_arch = "x86_64")]
        if (rows == 1 || self.integer_prefill()) && first.format == lokai_quant_dispatch::PackedFormat::Q8_0
            && second.format == first.format && first.input_dim == second.input_dim {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, first.input_dim)
                .map_err(|error| error.to_string())?;
            let project = |matrix: PackedMatrix<'_>| {
                lokai_quant_q4_q5_q8::project_batch_q8_activations_avx2(matrix.payload, &prepared, matrix.output_dim)
                    .map_err(|error| error.to_string())
            };
            return Ok((project(first)?, project(second)?));
        }
        self.prefill_provider().project_pair(first, second, input, rows)
    }

    fn project_three(&self, first: PackedMatrix<'_>, second: PackedMatrix<'_>, third: PackedMatrix<'_>, input: &[f32], rows: usize)
        -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        #[cfg(target_arch = "x86_64")]
        if (rows == 1 || self.integer_prefill()) && first.format == lokai_quant_dispatch::PackedFormat::Q8_0
            && second.format == first.format && third.format == first.format
            && first.input_dim == second.input_dim && first.input_dim == third.input_dim {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, first.input_dim)
                .map_err(|error| error.to_string())?;
            let project = |matrix: PackedMatrix<'_>| {
                lokai_quant_q4_q5_q8::project_batch_q8_activations_avx2(matrix.payload, &prepared, matrix.output_dim)
                    .map_err(|error| error.to_string())
            };
            return Ok((project(first)?, project(second)?, project(third)?));
        }
        self.prefill_provider().project_three(first, second, third, input, rows)
    }
}

/// Explicit mixed-Q4/Q8 integer candidate. Shared inputs are prepared once
/// across projection roles; unsupported formats retain the existing provider.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClassicIntegerProvider;
pub use ClassicIntegerProvider as Avx2ClassicIntegerProvider;
#[cfg(target_arch = "aarch64")]
pub use ClassicIntegerProvider as NeonClassicIntegerProvider;

impl ClassicIntegerProvider {
    fn supports(matrix: PackedMatrix<'_>) -> bool {
        matches!(matrix.format, lokai_quant_dispatch::PackedFormat::Q4_0 | lokai_quant_dispatch::PackedFormat::Q8_0)
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn prepared(matrix: PackedMatrix<'_>, input: &lokai_quant_q4_q5_q8::BlockQ8Activations) -> Result<Vec<f32>, String> {
        #[cfg(target_arch = "x86_64")]
        use lokai_quant_q4_q5_q8::{project_batch_q4_activations_avx2 as q4, project_batch_q8_activations_avx2 as q8};
        #[cfg(target_arch = "aarch64")]
        use lokai_quant_q4_q5_q8::{project_batch_q4_activations_neon as q4, project_batch_q8_activations_neon as q8};
        match matrix.format {
            lokai_quant_dispatch::PackedFormat::Q4_0 => q4(matrix.payload, input, matrix.output_dim),
            lokai_quant_dispatch::PackedFormat::Q8_0 => q8(matrix.payload, input, matrix.output_dim),
            _ => return Err("qwen3_integer_projection_format_unsupported".into()),
        }.map_err(|error| error.to_string())
    }
}

impl Qwen3PackedFfnProvider for ClassicIntegerProvider {
    fn accepts_ordered_integer_projection(&self, matrix: PackedMatrix<'_>, _rows: usize) -> bool {
        Self::supports(matrix)
    }

    #[cfg(target_arch = "aarch64")]
    fn provider_id(&self) -> &'static str {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            "lokai.qwen3.classic-neon-dotprod.cpu.candidate.v1"
        } else {
            "lokai.qwen3.classic-neon-widen.cpu.candidate.v1"
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    fn provider_id(&self) -> &'static str { "lokai.qwen3.classic-avx2-integer-prompt-tiles.cpu.candidate.v1" }
    #[cfg(target_arch = "aarch64")]
    fn ffn_schedule(&self, rows: usize) -> &'static str {
        if rows >= 8 && std::arch::is_aarch64_feature_detected!("dotprod") {
            "q4_q8_integer_tiles16_8_4_tail_shared_gate_up_then_down"
        } else {
            "q4_q8_integer_tiles4_tail_shared_gate_up_then_down"
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    fn ffn_schedule(&self, _rows: usize) -> &'static str { "q4_q8_integer_tiles8_shared_gate_up_then_down" }
    #[cfg(target_arch = "aarch64")]
    fn attention_input_schedule(&self, rows: usize) -> &'static str {
        if rows >= 8 && std::arch::is_aarch64_feature_detected!("dotprod") {
            "q4_q8_integer_tiles16_8_4_tail_shared_qkv"
        } else {
            "q4_q8_integer_tiles4_tail_shared_qkv"
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    fn attention_input_schedule(&self, _rows: usize) -> &'static str { "q4_q8_integer_tiles8_shared_qkv" }

    fn project(&self, matrix: PackedMatrix<'_>, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if Self::supports(matrix) {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, matrix.input_dim)
                .map_err(|error| error.to_string())?;
            return Self::prepared(matrix, &prepared);
        }
        #[cfg(target_arch = "x86_64")]
        return Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.project(matrix, input, rows);
        #[cfg(not(target_arch = "x86_64"))]
        ReferenceCpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn project_pair(&self, first: PackedMatrix<'_>, second: PackedMatrix<'_>, input: &[f32], rows: usize)
        -> Result<(Vec<f32>, Vec<f32>), String> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if Self::supports(first) && Self::supports(second) && first.input_dim == second.input_dim {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, first.input_dim)
                .map_err(|error| error.to_string())?;
            return Ok((Self::prepared(first, &prepared)?, Self::prepared(second, &prepared)?));
        }
        Ok((self.project(first, input, rows)?, self.project(second, input, rows)?))
    }

    fn project_three(&self, first: PackedMatrix<'_>, second: PackedMatrix<'_>, third: PackedMatrix<'_>, input: &[f32], rows: usize)
        -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if Self::supports(first) && Self::supports(second) && Self::supports(third)
            && first.input_dim == second.input_dim && first.input_dim == third.input_dim {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, first.input_dim)
                .map_err(|error| error.to_string())?;
            return Ok((Self::prepared(first, &prepared)?, Self::prepared(second, &prepared)?, Self::prepared(third, &prepared)?));
        }
        Ok((self.project(first, input, rows)?, self.project(second, input, rows)?, self.project(third, input, rows)?))
    }
}

#[cfg(feature = "avxvnni-canary")]
#[derive(Clone, Copy, Debug, Default)]
pub struct AvxVnniQ8ActivationFfnProvider;

#[cfg(feature = "avxvnni-canary")]
impl Qwen3PackedFfnProvider for AvxVnniQ8ActivationFfnProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.q8-avxvnni-activation.packed_ffn.cpu.canary.v1"
    }

    fn ffn_schedule(&self, _rows: usize) -> &'static str {
        "q8_activation_avxvnni_gate_up_down"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        Avx2CpuPackedFfnProvider.project(matrix, input, rows)
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if gate.format != PackedFormat::Q8_0
            || up.format != PackedFormat::Q8_0
            || down.format != PackedFormat::Q8_0
        {
            return Err("qwen3_avxvnni_ffn_requires_q8_sources".into());
        }
        let prepared =
            lokai_quant_q4_q5_q8::quantize_activations_q8(normalized_input, rows, gate.input_dim)
                .map_err(|error| error.to_string())?;
        let mut gate_output = lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            gate.payload,
            &prepared,
            gate.output_dim,
        )
        .map_err(|error| error.to_string())?;
        let up_output = lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            up.payload,
            &prepared,
            up.output_dim,
        )
        .map_err(|error| error.to_string())?;
        if gate_output.len() != up_output.len() {
            return Err("qwen3_ffn_gate_up_length_mismatch".into());
        }
        for (gate_value, up_value) in gate_output.iter_mut().zip(&up_output) {
            *gate_value = silu(*gate_value) * *up_value;
        }
        let activated =
            lokai_quant_q4_q5_q8::quantize_activations_q8(&gate_output, rows, down.input_dim)
                .map_err(|error| error.to_string())?;
        lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            down.payload,
            &activated,
            down.output_dim,
        )
        .map_err(|error| error.to_string())
    }
}

/// AVX-VNNI canary that prepares Q8 activations for every packed Q8 projection.
///
/// Q/K/V share one prepared activation, as do gate/up. This mirrors the
/// quantized-activation boundary used by mature CPU inference runtimes while
/// keeping the approximation explicit and outside hardware-auto admission.
#[cfg(feature = "avxvnni-canary")]
#[derive(Clone, Copy, Debug, Default)]
pub struct AvxVnniQ8ActivationAllProvider;

#[cfg(feature = "avxvnni-canary")]
impl Qwen3PackedFfnProvider for AvxVnniQ8ActivationAllProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.q8-avxvnni-activation-all.packed_ffn.cpu.canary.v1"
    }

    fn ffn_schedule(&self, _rows: usize) -> &'static str {
        "q8_activation_avxvnni_gate_up_down"
    }

    fn attention_input_schedule(&self, _rows: usize) -> &'static str {
        "q8_activation_avxvnni_shared_qkv"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if matrix.format != PackedFormat::Q8_0 {
            return Err("qwen3_avxvnni_all_projection_requires_q8_source".into());
        }
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, matrix.input_dim)
            .map_err(|error| error.to_string())?;
        lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            matrix.payload,
            &prepared,
            matrix.output_dim,
        )
        .map_err(|error| error.to_string())
    }

    fn project_three(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        third: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        use lokai_quant_dispatch::PackedFormat;

        if first.format != PackedFormat::Q8_0
            || second.format != PackedFormat::Q8_0
            || third.format != PackedFormat::Q8_0
            || first.input_dim != second.input_dim
            || first.input_dim != third.input_dim
        {
            return Err("qwen3_avxvnni_all_qkv_requires_compatible_q8_sources".into());
        }
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, first.input_dim)
            .map_err(|error| error.to_string())?;
        let first_output = lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            first.payload,
            &prepared,
            first.output_dim,
        )
        .map_err(|error| error.to_string())?;
        let second_output = lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            second.payload,
            &prepared,
            second.output_dim,
        )
        .map_err(|error| error.to_string())?;
        let third_output = lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(
            third.payload,
            &prepared,
            third.output_dim,
        )
        .map_err(|error| error.to_string())?;
        Ok((first_output, second_output, third_output))
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        AvxVnniQ8ActivationFfnProvider.gated_ffn(gate, up, down, normalized_input, rows)
    }
}

/// Prompt-batch AVX-VNNI canary that reuses each packed Q8 weight block across
/// a tile of activation rows. This remains explicit until full-model semantic
/// and wall-time qualification proves that the output transpose pays for itself.
#[cfg(feature = "avxvnni-canary")]
#[derive(Clone, Copy, Debug, Default)]
pub struct AvxVnniQ8ActivationMultirowProvider;

#[cfg(feature = "avxvnni-canary")]
fn project_prepared_q8_avxvnni_adaptive(
    payload: &[u8],
    prepared: &lokai_quant_q4_q5_q8::BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, String> {
    if prepared.rows() == 1 {
        lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(payload, prepared, output_dim)
    } else {
        lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni_multirow(
            payload, prepared, output_dim,
        )
    }
    .map_err(|error| error.to_string())
}

#[cfg(feature = "avxvnni-canary")]
impl Qwen3PackedFfnProvider for AvxVnniQ8ActivationMultirowProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.q8-avxvnni-activation-multirow.packed_ffn.cpu.canary.v1"
    }

    fn ffn_schedule(&self, _rows: usize) -> &'static str {
        "q8_activation_avxvnni_adaptive_single_or_weight_reuse_multirow_gate_up_down"
    }

    fn attention_input_schedule(&self, _rows: usize) -> &'static str {
        "q8_activation_avxvnni_adaptive_single_or_weight_reuse_multirow_shared_qkv"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if matrix.format != PackedFormat::Q8_0 {
            return Err("qwen3_avxvnni_multirow_projection_requires_q8_source".into());
        }
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, matrix.input_dim)
            .map_err(|error| error.to_string())?;
        project_prepared_q8_avxvnni_adaptive(matrix.payload, &prepared, matrix.output_dim)
    }

    fn project_three(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        third: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        use lokai_quant_dispatch::PackedFormat;

        if first.format != PackedFormat::Q8_0
            || second.format != PackedFormat::Q8_0
            || third.format != PackedFormat::Q8_0
            || first.input_dim != second.input_dim
            || first.input_dim != third.input_dim
        {
            return Err("qwen3_avxvnni_multirow_qkv_requires_compatible_q8_sources".into());
        }
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, rows, first.input_dim)
            .map_err(|error| error.to_string())?;
        let first_output =
            project_prepared_q8_avxvnni_adaptive(first.payload, &prepared, first.output_dim)?;
        let second_output =
            project_prepared_q8_avxvnni_adaptive(second.payload, &prepared, second.output_dim)?;
        let third_output =
            project_prepared_q8_avxvnni_adaptive(third.payload, &prepared, third.output_dim)?;
        Ok((first_output, second_output, third_output))
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        normalized_input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        use lokai_quant_dispatch::PackedFormat;

        if gate.format != PackedFormat::Q8_0
            || up.format != PackedFormat::Q8_0
            || down.format != PackedFormat::Q8_0
        {
            return Err("qwen3_avxvnni_multirow_ffn_requires_q8_sources".into());
        }
        let prepared =
            lokai_quant_q4_q5_q8::quantize_activations_q8(normalized_input, rows, gate.input_dim)
                .map_err(|error| error.to_string())?;
        let mut gate_output =
            project_prepared_q8_avxvnni_adaptive(gate.payload, &prepared, gate.output_dim)?;
        let up_output = project_prepared_q8_avxvnni_adaptive(up.payload, &prepared, up.output_dim)?;
        if gate_output.len() != up_output.len() {
            return Err("qwen3_ffn_gate_up_length_mismatch".into());
        }
        for (gate_value, up_value) in gate_output.iter_mut().zip(&up_output) {
            *gate_value = silu(*gate_value) * *up_value;
        }
        let activated =
            lokai_quant_q4_q5_q8::quantize_activations_q8(&gate_output, rows, down.input_dim)
                .map_err(|error| error.to_string())?;
        project_prepared_q8_avxvnni_adaptive(down.payload, &activated, down.output_dim)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Qwen3PackedFfnWeights<'a> {
    pub post_attention_norm: &'a [f32],
    pub gate: PackedMatrix<'a>,
    pub up: PackedMatrix<'a>,
    pub down: PackedMatrix<'a>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3PackedFfnOutput {
    pub hidden: Vec<f32>,
    pub normalized_input: Vec<f32>,
    pub provider_id: &'static str,
    pub rows: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub packed_source_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen3PackedFfnError {
    InvalidGeometry(&'static str),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Provider(String),
    ArithmeticOverflow(&'static str),
}

impl fmt::Display for Qwen3PackedFfnError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry(field) => {
                write!(formatter, "invalid Qwen3 FFN geometry: {field}")
            }
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(
                formatter,
                "Qwen3 FFN {field} length mismatch: got {actual}, expected {expected}"
            ),
            Self::Provider(error) => write!(formatter, "Qwen3 FFN provider failed: {error}"),
            Self::ArithmeticOverflow(field) => {
                write!(formatter, "Qwen3 FFN arithmetic overflow: {field}")
            }
        }
    }
}

impl Error for Qwen3PackedFfnError {}

/// Execute one complete post-attention dense FFN island.
///
/// The residual input and returned hidden state are caller-owned F32 rows. A
/// device provider can override the complete `gated_ffn` method so packed
/// source admission, gate/up projection, SwiGLU, down projection, and device
/// completion do not cross the host boundary individually.
pub fn execute_qwen3_packed_ffn(
    provider: &dyn Qwen3PackedFfnProvider,
    residual_input: &[f32],
    rows: usize,
    epsilon: f32,
    weights: Qwen3PackedFfnWeights<'_>,
) -> Result<Qwen3PackedFfnOutput, Qwen3PackedFfnError> {
    if rows == 0 || weights.gate.input_dim == 0 || weights.gate.output_dim == 0 {
        return Err(Qwen3PackedFfnError::InvalidGeometry("empty_shape"));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Qwen3PackedFfnError::InvalidGeometry("rms_norm_epsilon"));
    }
    let hidden_size = weights.gate.input_dim;
    let intermediate_size = weights.gate.output_dim;
    if weights.up.input_dim != hidden_size
        || weights.up.output_dim != intermediate_size
        || weights.down.input_dim != intermediate_size
        || weights.down.output_dim != hidden_size
    {
        return Err(Qwen3PackedFfnError::InvalidGeometry(
            "projection_dimensions",
        ));
    }
    require_length(
        "post_attention_norm",
        weights.post_attention_norm.len(),
        hidden_size,
    )?;
    let hidden_values = checked_product(rows, hidden_size, "hidden_values")?;
    require_length("residual_input", residual_input.len(), hidden_values)?;

    let mut normalized_input = vec![0.0f32; hidden_values];
    for row in 0..rows {
        let start = row * hidden_size;
        let source = &residual_input[start..start + hidden_size];
        let target = &mut normalized_input[start..start + hidden_size];
        rms_norm_row(source, weights.post_attention_norm, epsilon, target);
    }

    let down = provider
        .gated_ffn(
            weights.gate,
            weights.up,
            weights.down,
            &normalized_input,
            rows,
        )
        .map_err(Qwen3PackedFfnError::Provider)?;
    require_length("provider_output", down.len(), hidden_values)?;
    let hidden = residual_input
        .iter()
        .zip(&down)
        .map(|(residual, delta)| residual + delta)
        .collect();
    let packed_source_bytes = weights
        .gate
        .payload
        .len()
        .checked_add(weights.up.payload.len())
        .and_then(|value| value.checked_add(weights.down.payload.len()))
        .ok_or(Qwen3PackedFfnError::ArithmeticOverflow(
            "packed_source_bytes",
        ))?;

    Ok(Qwen3PackedFfnOutput {
        hidden,
        normalized_input,
        provider_id: provider.provider_id(),
        rows,
        hidden_size,
        intermediate_size,
        packed_source_bytes,
    })
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn rms_norm_row(source: &[f32], scale: &[f32], epsilon: f32, output: &mut [f32]) {
    let mean_square =
        source.iter().fold(0.0f32, |sum, value| sum + value * value) / source.len() as f32;
    let inverse_rms = 1.0 / (mean_square + epsilon).sqrt();
    for ((target, value), weight) in output.iter_mut().zip(source).zip(scale) {
        *target = *value * inverse_rms * *weight;
    }
}

fn require_length(
    field: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), Qwen3PackedFfnError> {
    if actual == expected {
        Ok(())
    } else {
        Err(Qwen3PackedFfnError::LengthMismatch {
            field,
            actual,
            expected,
        })
    }
}

fn checked_product(
    left: usize,
    right: usize,
    field: &'static str,
) -> Result<usize, Qwen3PackedFfnError> {
    left.checked_mul(right)
        .ok_or(Qwen3PackedFfnError::ArithmeticOverflow(field))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_quant_dispatch::PackedFormat;
    use std::cell::Cell;

    fn q8_matrix<'a>(payload: &'a [u8], input_dim: usize, output_dim: usize) -> PackedMatrix<'a> {
        PackedMatrix {
            format: PackedFormat::Q8_0,
            payload,
            input_dim,
            output_dim,
        }
    }

    fn q8_identity_payload(size: usize) -> Vec<u8> {
        assert_eq!(size % 32, 0);
        let mut payload = Vec::new();
        for row in 0..size {
            for block_start in (0..size).step_by(32) {
                payload.extend_from_slice(&0x3c00u16.to_le_bytes());
                for column in block_start..block_start + 32 {
                    payload.push(if column == row { 1u8 } else { 0u8 });
                }
            }
        }
        payload
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn integer_decode_provider_shares_preparation_and_preserves_prefill_route() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        let payload = q8_identity_payload(32);
        let matrix = || q8_matrix(&payload, 32, 32);
        let input = (0..32).map(|i| (i as f32 - 15.0) / 17.0).collect::<Vec<_>>();
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(&input, 1, 32).unwrap();
        let expected = lokai_quant_q4_q5_q8::project_batch_q8_activations_reference(&payload, &prepared, 32).unwrap();
        let provider = Avx2Q8DecodeWidePrefillProvider::<false>;
        let (first, second, third) = provider.project_three(matrix(), matrix(), matrix(), &input, 1).unwrap();
        assert_eq!(first, expected);
        assert_eq!(second, expected);
        assert_eq!(third, expected);
        assert_eq!(provider.project_pair(matrix(), matrix(), &input, 1).unwrap(), (expected.clone(), expected));
        let input = [input.clone(), input].concat();
        let actual = provider.project(matrix(), &input, 2).unwrap();
        let expected = if provider.integer_prefill() {
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(&input, 2, 32).unwrap();
            lokai_quant_q4_q5_q8::project_batch_q8_activations_avx2(&payload, &prepared, 32).unwrap()
        } else { provider.prefill_provider().project(matrix(), &input, 2).unwrap() };
        assert_eq!(actual, expected);
        assert!(provider.ffn_schedule(2).contains("prompt"));
        let fallback_matrix = PackedMatrix { format: lokai_quant_dispatch::PackedFormat::Q4_0,
            payload: &[0; 18 * 32], input_dim: 32, output_dim: 32 };
        assert_eq!(provider.project(fallback_matrix, &input[..32], 1).unwrap(), vec![0.0; 32]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mixed_classic_integer_provider_shares_inputs_across_qtypes() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        let q8 = q8_identity_payload(32);
        let mut q4 = Vec::new();
        for row in 0..19 {
            q4.extend_from_slice(&0x3400u16.to_le_bytes());
            q4.extend((0..16).map(|i| (i * 31 + row * 17) as u8));
        }
        let q4_matrix = PackedMatrix { format: lokai_quant_dispatch::PackedFormat::Q4_0,
            payload: &q4, input_dim: 32, output_dim: 19 };
        let provider = Avx2ClassicIntegerProvider;
        for rows in [1, 3, 9] {
            let input = (0..rows * 32).map(|i| (i as f32 - 31.0) / 17.0).collect::<Vec<_>>();
            let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(&input, rows, 32).unwrap();
            let first = lokai_quant_q4_q5_q8::project_batch_q4_activations_avx2(&q4, &prepared, 19).unwrap();
            let second = lokai_quant_q4_q5_q8::project_batch_q8_activations_avx2(&q8, &prepared, 32).unwrap();
            assert_eq!(provider.project(q4_matrix, &input, rows).unwrap(), first);
            assert_eq!(provider.project_pair(q4_matrix, q8_matrix(&q8, 32, 32), &input, rows).unwrap(),
                (first.clone(), second.clone()));
            assert_eq!(provider.project_three(q4_matrix, q8_matrix(&q8, 32, 32), q4_matrix, &input, rows).unwrap(),
                (first.clone(), second, first));
            let bf16 = (0..32 * 19).flat_map(|_| 0x3f80u16.to_le_bytes()).collect::<Vec<_>>();
            let fallback = PackedMatrix { format: lokai_quant_dispatch::PackedFormat::Bf16,
                payload: &bf16, input_dim: 32, output_dim: 19 };
            assert_eq!(provider.project(fallback, &input, rows).unwrap(),
                Avx2AdaptiveRowInterleavedCpuPackedFfnProvider.project(fallback, &input, rows).unwrap());
        }
    }

    #[test]
    fn q8_reference_provider_executes_multirow_residual_ffn() {
        let size = 32;
        let payload = q8_identity_payload(size);
        let residual = (0..2 * size)
            .map(|index| (index as f32 - 17.0) / 19.0)
            .collect::<Vec<_>>();
        let weights = Qwen3PackedFfnWeights {
            post_attention_norm: &vec![1.0; size],
            gate: q8_matrix(&payload, size, size),
            up: q8_matrix(&payload, size, size),
            down: q8_matrix(&payload, size, size),
        };
        let result = execute_qwen3_packed_ffn(
            &ReferenceCpuPackedFfnProvider,
            &residual,
            2,
            1.0e-6,
            weights,
        )
        .unwrap();

        assert_eq!(result.hidden.len(), residual.len());
        assert_eq!(result.rows, 2);
        assert_eq!(result.hidden_size, size);
        assert_eq!(result.intermediate_size, size);
        assert_eq!(
            result.provider_id,
            "lokai.qwen3.reference.packed_ffn.cpu.v1"
        );
        assert_eq!(result.packed_source_bytes, payload.len() * 3);
        assert_ne!(result.hidden, residual);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_fused_ffn_provider_matches_avx2_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let size = 32;
        let payload = q8_identity_payload(size);
        let scale = vec![1.0; size];
        let residual = (0..3 * size)
            .map(|index| (index as f32 - 29.0) / 31.0)
            .collect::<Vec<_>>();
        let weights = || Qwen3PackedFfnWeights {
            post_attention_norm: &scale,
            gate: q8_matrix(&payload, size, size),
            up: q8_matrix(&payload, size, size),
            down: q8_matrix(&payload, size, size),
        };
        let control =
            execute_qwen3_packed_ffn(&Avx2CpuPackedFfnProvider, &residual, 3, 1.0e-6, weights())
                .unwrap();
        let candidate = execute_qwen3_packed_ffn(
            &Avx2FusedFfnCpuPackedFfnProvider,
            &residual,
            3,
            1.0e-6,
            weights(),
        )
        .unwrap();

        assert_eq!(
            control
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            candidate
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let pb1_control = execute_qwen3_packed_ffn(
            &Avx2CpuPackedFfnProvider,
            &residual[..size],
            1,
            1.0e-6,
            weights(),
        )
        .unwrap();
        let pb1_adaptive = execute_qwen3_packed_ffn(
            &Avx2AdaptiveFfnCpuPackedFfnProvider,
            &residual[..size],
            1,
            1.0e-6,
            weights(),
        )
        .unwrap();
        assert_eq!(
            pb1_control
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            pb1_adaptive
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let adaptive = execute_qwen3_packed_ffn(
            &Avx2AdaptiveFfnCpuPackedFfnProvider,
            &residual,
            3,
            1.0e-6,
            weights(),
        )
        .unwrap();
        assert_eq!(
            control
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            adaptive
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_adaptive_provider_fuses_only_pb1_disjoint_projection_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let size = 32;
        let payload = q8_identity_payload(size);
        let input = (0..2 * size)
            .map(|index| (index as f32 - 13.0) / 23.0)
            .collect::<Vec<_>>();
        let matrix = || q8_matrix(&payload, size, size);
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };

        let pb1_control = Avx2CpuPackedFfnProvider
            .project_three(matrix(), matrix(), matrix(), &input[..size], 1)
            .unwrap();
        let pb1_candidate = Avx2AdaptiveFfnQkvCpuPackedFfnProvider
            .project_three(matrix(), matrix(), matrix(), &input[..size], 1)
            .unwrap();
        assert_eq!(bits(&pb1_control.0), bits(&pb1_candidate.0));
        assert_eq!(bits(&pb1_control.1), bits(&pb1_candidate.1));
        assert_eq!(bits(&pb1_control.2), bits(&pb1_candidate.2));

        let multirow_control = Avx2CpuPackedFfnProvider
            .project_three(matrix(), matrix(), matrix(), &input, 2)
            .unwrap();
        let multirow_candidate = Avx2AdaptiveFfnQkvCpuPackedFfnProvider
            .project_three(matrix(), matrix(), matrix(), &input, 2)
            .unwrap();
        assert_eq!(bits(&multirow_control.0), bits(&multirow_candidate.0));
        assert_eq!(bits(&multirow_control.1), bits(&multirow_candidate.1));
        assert_eq!(bits(&multirow_control.2), bits(&multirow_candidate.2));
    }

    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    #[test]
    fn q8_avx2_provider_preserves_reference_output_with_bounded_error() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let size = 32;
        let payload = q8_identity_payload(size);
        let scale = vec![1.0; size];
        let residual = (0..2 * size)
            .map(|index| (index as f32 - 17.0) / 19.0)
            .collect::<Vec<_>>();
        let weights = || Qwen3PackedFfnWeights {
            post_attention_norm: &scale,
            gate: q8_matrix(&payload, size, size),
            up: q8_matrix(&payload, size, size),
            down: q8_matrix(&payload, size, size),
        };
        let reference = execute_qwen3_packed_ffn(
            &ReferenceCpuPackedFfnProvider,
            &residual,
            2,
            1.0e-6,
            weights(),
        )
        .unwrap();
        let candidate =
            execute_qwen3_packed_ffn(&Avx2CpuPackedFfnProvider, &residual, 2, 1.0e-6, weights())
                .unwrap();
        let maximum_absolute_error = reference
            .hidden
            .iter()
            .zip(&candidate.hidden)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0.0f32, f32::max);
        assert!(maximum_absolute_error <= 2.0e-5, "{maximum_absolute_error}");
    }

    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    #[test]
    fn q8_avxvnni_ffn_provider_keeps_attention_projection_on_avx2() {
        if !std::is_x86_feature_detected!("avxvnni") {
            return;
        }
        let size = 32;
        let payload = q8_identity_payload(size);
        let input = (0..size)
            .map(|index| (index as f32 - 17.0) / 19.0)
            .collect::<Vec<_>>();
        let avx2 = Avx2CpuPackedFfnProvider
            .project(q8_matrix(&payload, size, size), &input, 1)
            .unwrap();
        let candidate = AvxVnniQ8ActivationFfnProvider
            .project(q8_matrix(&payload, size, size), &input, 1)
            .unwrap();
        assert_eq!(
            avx2.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            candidate
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    #[test]
    fn q8_avxvnni_ffn_provider_executes_complete_island() {
        if !std::is_x86_feature_detected!("avxvnni") {
            return;
        }
        let size = 32;
        let payload = q8_identity_payload(size);
        let scale = vec![1.0; size];
        let residual = (0..2 * size)
            .map(|index| (index as f32 - 17.0) / 19.0)
            .collect::<Vec<_>>();
        let result = execute_qwen3_packed_ffn(
            &AvxVnniQ8ActivationFfnProvider,
            &residual,
            2,
            1.0e-6,
            Qwen3PackedFfnWeights {
                post_attention_norm: &scale,
                gate: q8_matrix(&payload, size, size),
                up: q8_matrix(&payload, size, size),
                down: q8_matrix(&payload, size, size),
            },
        )
        .unwrap();
        assert_eq!(result.hidden.len(), residual.len());
        assert_eq!(
            result.provider_id,
            "lokai.qwen3.q8-avxvnni-activation.packed_ffn.cpu.canary.v1"
        );
        assert!(result.hidden.iter().all(|value| value.is_finite()));
    }

    #[derive(Debug)]
    struct CompleteIslandProvider {
        called: Cell<bool>,
    }

    impl Qwen3PackedFfnProvider for CompleteIslandProvider {
        fn provider_id(&self) -> &'static str {
            "test.complete_ffn_island.v1"
        }

        fn project(
            &self,
            _matrix: PackedMatrix<'_>,
            _input: &[f32],
            _rows: usize,
        ) -> Result<Vec<f32>, String> {
            Err("per_projection_boundary_must_not_execute".into())
        }

        fn gated_ffn(
            &self,
            _gate: PackedMatrix<'_>,
            _up: PackedMatrix<'_>,
            down: PackedMatrix<'_>,
            _normalized_input: &[f32],
            rows: usize,
        ) -> Result<Vec<f32>, String> {
            self.called.set(true);
            Ok(vec![0.25; rows * down.output_dim])
        }
    }

    #[test]
    fn complete_provider_override_avoids_per_projection_round_trips() {
        let size = 32;
        let payload = q8_identity_payload(size);
        let scale = vec![1.0; size];
        let residual = vec![1.0; size];
        let provider = CompleteIslandProvider {
            called: Cell::new(false),
        };
        let result = execute_qwen3_packed_ffn(
            &provider,
            &residual,
            1,
            1.0e-6,
            Qwen3PackedFfnWeights {
                post_attention_norm: &scale,
                gate: q8_matrix(&payload, size, size),
                up: q8_matrix(&payload, size, size),
                down: q8_matrix(&payload, size, size),
            },
        )
        .unwrap();

        assert!(provider.called.get());
        assert!(result.hidden.iter().all(|value| *value == 1.25));
        assert_eq!(result.provider_id, "test.complete_ffn_island.v1");
    }

    #[test]
    fn malformed_projection_geometry_fails_before_provider_execution() {
        let payload = q8_identity_payload(32);
        let provider = CompleteIslandProvider {
            called: Cell::new(false),
        };
        let error = execute_qwen3_packed_ffn(
            &provider,
            &[0.0; 32],
            1,
            1.0e-6,
            Qwen3PackedFfnWeights {
                post_attention_norm: &[1.0; 32],
                gate: q8_matrix(&payload, 32, 32),
                up: q8_matrix(&payload, 32, 32),
                down: q8_matrix(&payload, 64, 16),
            },
        )
        .unwrap_err();

        assert_eq!(
            error,
            Qwen3PackedFfnError::InvalidGeometry("projection_dimensions")
        );
        assert!(!provider.called.get());
    }
}
