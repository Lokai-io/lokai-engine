//! Stable packed-matrix projection dispatch for architecture modules.

#[cfg(feature = "quant-iq4-nl")]
use lokai_quant_iq4_nl::project_iq4_nl_batch;
#[cfg(feature = "quant-iq4-xs")]
use lokai_quant_iq4_xs::project_iq4_xs_batch;
#[cfg(feature = "quant-ptq1")]
use lokai_quant_ptq1::project_ptq1_0_batch;
#[cfg(feature = "quant-q1")]
use lokai_quant_q1::project_host_q1_0;
#[cfg(feature = "quant-q2")]
use lokai_quant_q2::project_q2_0_batch;
#[cfg(feature = "quant-q3-q5-k")]
use lokai_quant_q3_q5_k::{project_q3_k_batch, project_q5_k_batch};
#[cfg(feature = "quant-q4-k")]
use lokai_quant_q4_k::project_q4_k_batch;
#[cfg(feature = "quant-classic-q4-q5-q8")]
use lokai_quant_q4_q5_q8::{project_batch as project_classic_batch, ClassicQuantType};
#[cfg(feature = "quant-q6-k")]
use lokai_quant_q6_k::project_q6_k_batch;
use std::error::Error;
use std::fmt;
use std::str::FromStr;

// Layout is part of the stable dispatch contract, independent of which
// executable providers were selected for a particular artifact.
const Q1_0_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(128, 18);
const PTQ1_0_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(128, 28);
const Q2_0_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(64, 18);
const Q3_K_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(256, 110);
const Q4_K_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(256, 144);
const Q5_K_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(256, 176);
const Q6_K_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(256, 210);
const IQ4_NL_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(32, 18);
const IQ4_XS_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(256, 136);
const Q4_0_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(32, 18);
const Q5_0_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(32, 22);
const Q8_0_LAYOUT: PackedStorageLayout = PackedStorageLayout::blocked(32, 34);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedFormat {
    F32,
    F16,
    Bf16,
    I64,
    Q1_0,
    Ptq1_0,
    Q2_0,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
    Q4_0,
    Q5_0,
    Q8_0,
}

impl PackedFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::I64 => "I64",
            Self::Q1_0 => "Q1_0",
            Self::Ptq1_0 => "PTQ1_0",
            Self::Q2_0 => "Q2_0",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq4Xs => "IQ4_XS",
            Self::Q4_0 => "Q4_0",
            Self::Q5_0 => "Q5_0",
            Self::Q8_0 => "Q8_0",
        }
    }

    pub const fn storage_layout(self) -> PackedStorageLayout {
        match self {
            Self::F32 => PackedStorageLayout::plain(4),
            Self::F16 | Self::Bf16 => PackedStorageLayout::plain(2),
            Self::I64 => PackedStorageLayout::plain(8),
            Self::Q1_0 => Q1_0_LAYOUT,
            Self::Ptq1_0 => PTQ1_0_LAYOUT,
            Self::Q2_0 => Q2_0_LAYOUT,
            Self::Q3K => Q3_K_LAYOUT,
            Self::Q4K => Q4_K_LAYOUT,
            Self::Q5K => Q5_K_LAYOUT,
            Self::Q6K => Q6_K_LAYOUT,
            Self::Iq4Nl => IQ4_NL_LAYOUT,
            Self::Iq4Xs => IQ4_XS_LAYOUT,
            Self::Q4_0 => Q4_0_LAYOUT,
            Self::Q5_0 => Q5_0_LAYOUT,
            Self::Q8_0 => Q8_0_LAYOUT,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedStorageLayout {
    pub block_values: usize,
    pub block_bytes: usize,
}

impl PackedStorageLayout {
    const fn plain(bytes_per_value: usize) -> Self {
        Self {
            block_values: 1,
            block_bytes: bytes_per_value,
        }
    }

    const fn blocked(block_values: usize, block_bytes: usize) -> Self {
        Self {
            block_values,
            block_bytes,
        }
    }

    pub const fn is_block_packed(self) -> bool {
        self.block_values > 1
    }
}

impl FromStr for PackedFormat {
    type Err = DispatchError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_uppercase().as_str() {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "I64" => Ok(Self::I64),
            "Q1_0" => Ok(Self::Q1_0),
            "PTQ1_0" => Ok(Self::Ptq1_0),
            "Q2_0" => Ok(Self::Q2_0),
            "Q3_K" => Ok(Self::Q3K),
            "Q4_K" => Ok(Self::Q4K),
            "Q5_K" => Ok(Self::Q5K),
            "Q6_K" => Ok(Self::Q6K),
            "IQ4_NL" => Ok(Self::Iq4Nl),
            "IQ4_XS" => Ok(Self::Iq4Xs),
            "Q4_0" => Ok(Self::Q4_0),
            "Q5_0" => Ok(Self::Q5_0),
            "Q8_0" => Ok(Self::Q8_0),
            other => Err(DispatchError::UnsupportedFormat(other.to_string())),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PackedMatrix<'a> {
    pub format: PackedFormat,
    pub payload: &'a [u8],
    pub input_dim: usize,
    pub output_dim: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchError {
    EmptyShape,
    UnsupportedFormat(String),
    InputBlockAlignment {
        format: &'static str,
        input_dim: usize,
        block_values: usize,
    },
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Overflow(&'static str),
    ProviderUnavailable {
        format: &'static str,
        required_feature: &'static str,
    },
    Primitive {
        format: &'static str,
        detail: String,
    },
}

impl fmt::Display for DispatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "packed projection shape must be nonzero"),
            Self::UnsupportedFormat(format) => {
                write!(formatter, "unsupported packed format: {format}")
            }
            Self::InputBlockAlignment {
                format,
                input_dim,
                block_values,
            } => write!(
                formatter,
                "{format} input dimension {input_dim} is not aligned to {block_values} values"
            ),
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(
                formatter,
                "packed projection {field} has {actual}; expected {expected}"
            ),
            Self::Overflow(stage) => write!(formatter, "packed projection overflow during {stage}"),
            Self::ProviderUnavailable {
                format,
                required_feature,
            } => write!(
                formatter,
                "{format} projection provider is not linked; enable Cargo feature {required_feature}"
            ),
            Self::Primitive { format, detail } => {
                write!(formatter, "{format} projection failed: {detail}")
            }
        }
    }
}

impl Error for DispatchError {}

pub fn expected_matrix_payload_bytes(
    format: PackedFormat,
    input_dim: usize,
    output_dim: usize,
) -> Result<usize, DispatchError> {
    if input_dim == 0 || output_dim == 0 {
        return Err(DispatchError::EmptyShape);
    }
    let layout = format.storage_layout();
    if input_dim % layout.block_values != 0 {
        return Err(DispatchError::InputBlockAlignment {
            format: format.name(),
            input_dim,
            block_values: layout.block_values,
        });
    }
    output_dim
        .checked_mul(input_dim / layout.block_values)
        .and_then(|blocks| blocks.checked_mul(layout.block_bytes))
        .ok_or(DispatchError::Overflow("matrix payload length"))
}

#[cfg(any(
    feature = "quant-iq4-nl",
    feature = "quant-iq4-xs",
    feature = "quant-q1",
    feature = "quant-ptq1",
    feature = "quant-q2",
    feature = "quant-q3-q5-k",
    feature = "quant-q4-k",
    feature = "quant-q6-k",
    feature = "quant-classic-q4-q5-q8"
))]
fn primitive(format: PackedFormat, error: impl fmt::Display) -> DispatchError {
    DispatchError::Primitive {
        format: format.name(),
        detail: error.to_string(),
    }
}

#[cfg(not(all(
    feature = "quant-iq4-nl",
    feature = "quant-iq4-xs",
    feature = "quant-q1",
    feature = "quant-ptq1",
    feature = "quant-q2",
    feature = "quant-q3-q5-k",
    feature = "quant-q4-k",
    feature = "quant-q6-k",
    feature = "quant-classic-q4-q5-q8"
)))]
fn provider_unavailable(format: PackedFormat, required_feature: &'static str) -> DispatchError {
    DispatchError::ProviderUnavailable {
        format: format.name(),
        required_feature,
    }
}

pub fn project_packed_batch(
    matrix: PackedMatrix<'_>,
    input: &[f32],
    batch: usize,
) -> Result<Vec<f32>, DispatchError> {
    if batch == 0 || matrix.input_dim == 0 || matrix.output_dim == 0 {
        return Err(DispatchError::EmptyShape);
    }
    match matrix.format {
        PackedFormat::F32 | PackedFormat::F16 | PackedFormat::Bf16 => {
            project_plain_batch(matrix, input, batch)
        }
        PackedFormat::I64 => Err(DispatchError::UnsupportedFormat(
            "I64 is an exact control format, not a projection format".to_owned(),
        )),
        PackedFormat::Q1_0 => {
            #[cfg(feature = "quant-q1")]
            {
                return project_host_q1_0(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-q1"))]
            Err(provider_unavailable(matrix.format, "quant-q1"))
        }
        PackedFormat::Ptq1_0 => {
            #[cfg(feature = "quant-ptq1")]
            {
                return project_ptq1_0_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-ptq1"))]
            Err(provider_unavailable(matrix.format, "quant-ptq1"))
        }
        PackedFormat::Q2_0 => {
            #[cfg(feature = "quant-q2")]
            {
                return project_q2_0_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-q2"))]
            Err(provider_unavailable(matrix.format, "quant-q2"))
        }
        PackedFormat::Q3K => {
            #[cfg(feature = "quant-q3-q5-k")]
            {
                return project_q3_k_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-q3-q5-k"))]
            Err(provider_unavailable(matrix.format, "quant-q3-q5-k"))
        }
        PackedFormat::Q4K => {
            #[cfg(feature = "quant-q4-k")]
            {
                return project_q4_k_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-q4-k"))]
            Err(provider_unavailable(matrix.format, "quant-q4-k"))
        }
        PackedFormat::Q5K => {
            #[cfg(feature = "quant-q3-q5-k")]
            {
                return project_q5_k_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-q3-q5-k"))]
            Err(provider_unavailable(matrix.format, "quant-q3-q5-k"))
        }
        PackedFormat::Q6K => {
            #[cfg(feature = "quant-q6-k")]
            {
                return project_q6_k_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-q6-k"))]
            Err(provider_unavailable(matrix.format, "quant-q6-k"))
        }
        PackedFormat::Iq4Nl => {
            #[cfg(feature = "quant-iq4-nl")]
            {
                return project_iq4_nl_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-iq4-nl"))]
            Err(provider_unavailable(matrix.format, "quant-iq4-nl"))
        }
        PackedFormat::Iq4Xs => {
            #[cfg(feature = "quant-iq4-xs")]
            {
                return project_iq4_xs_batch(
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-iq4-xs"))]
            Err(provider_unavailable(matrix.format, "quant-iq4-xs"))
        }
        PackedFormat::Q4_0 | PackedFormat::Q5_0 | PackedFormat::Q8_0 => {
            #[cfg(feature = "quant-classic-q4-q5-q8")]
            {
                let classic = match matrix.format {
                    PackedFormat::Q4_0 => ClassicQuantType::Q4_0,
                    PackedFormat::Q5_0 => ClassicQuantType::Q5_0,
                    PackedFormat::Q8_0 => ClassicQuantType::Q8_0,
                    _ => unreachable!(),
                };
                return project_classic_batch(
                    classic,
                    matrix.payload,
                    input,
                    batch,
                    matrix.input_dim,
                    matrix.output_dim,
                )
                .map_err(|error| primitive(matrix.format, error));
            }
            #[cfg(not(feature = "quant-classic-q4-q5-q8"))]
            Err(provider_unavailable(
                matrix.format,
                "quant-classic-q4-q5-q8",
            ))
        }
    }
}

fn project_plain_batch(
    matrix: PackedMatrix<'_>,
    input: &[f32],
    batch: usize,
) -> Result<Vec<f32>, DispatchError> {
    let expected_input = batch
        .checked_mul(matrix.input_dim)
        .ok_or(DispatchError::Overflow("plain input length"))?;
    if input.len() != expected_input {
        return Err(DispatchError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let expected_payload =
        expected_matrix_payload_bytes(matrix.format, matrix.input_dim, matrix.output_dim)?;
    if matrix.payload.len() != expected_payload {
        return Err(DispatchError::LengthMismatch {
            field: "payload",
            actual: matrix.payload.len(),
            expected: expected_payload,
        });
    }
    let output_len = batch
        .checked_mul(matrix.output_dim)
        .ok_or(DispatchError::Overflow("plain output length"))?;
    let mut output = vec![0.0f32; output_len];
    for batch_index in 0..batch {
        let input_row =
            &input[batch_index * matrix.input_dim..(batch_index + 1) * matrix.input_dim];
        for output_row in 0..matrix.output_dim {
            let mut sum = 0.0f32;
            for input_index in 0..matrix.input_dim {
                let value_index = output_row * matrix.input_dim + input_index;
                let weight = match matrix.format {
                    PackedFormat::F32 => {
                        let offset = value_index * 4;
                        f32::from_le_bytes([
                            matrix.payload[offset],
                            matrix.payload[offset + 1],
                            matrix.payload[offset + 2],
                            matrix.payload[offset + 3],
                        ])
                    }
                    PackedFormat::F16 => {
                        let offset = value_index * 2;
                        f16_to_f32(u16::from_le_bytes([
                            matrix.payload[offset],
                            matrix.payload[offset + 1],
                        ]))
                    }
                    PackedFormat::Bf16 => {
                        let offset = value_index * 2;
                        f32::from_bits(
                            u32::from(u16::from_le_bytes([
                                matrix.payload[offset],
                                matrix.payload[offset + 1],
                            ])) << 16,
                        )
                    }
                    _ => unreachable!(),
                };
                sum += weight * input_row[input_index];
            }
            output[batch_index * matrix.output_dim + output_row] = sum;
        }
    }
    Ok(output)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let result = if exponent == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            let mut unbiased_exponent = -14i32;
            let mut normalized_mantissa = mantissa;
            while normalized_mantissa & 0x400 == 0 {
                normalized_mantissa <<= 1;
                unbiased_exponent -= 1;
            }
            normalized_mantissa &= 0x3ff;
            (sign << 31) | (((unbiased_exponent + 127) as u32) << 23) | (normalized_mantissa << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mantissa << 13)
    } else {
        (sign << 31) | (((exponent as i32 - 15 + 127) as u32) << 23) | (mantissa << 13)
    };
    f32::from_bits(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_projection_has_stable_row_major_contract() {
        let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let output = project_packed_batch(
            PackedMatrix {
                format: PackedFormat::F32,
                payload: &payload,
                input_dim: 2,
                output_dim: 2,
            },
            &[5.0, 7.0],
            1,
        )
        .unwrap();
        assert_eq!(output, vec![19.0, 43.0]);
    }

    #[test]
    fn names_round_trip_and_unknown_formats_fail_closed() {
        for format in [
            PackedFormat::F32,
            PackedFormat::F16,
            PackedFormat::Bf16,
            PackedFormat::I64,
            PackedFormat::Q1_0,
            PackedFormat::Ptq1_0,
            PackedFormat::Q2_0,
            PackedFormat::Q3K,
            PackedFormat::Q4K,
            PackedFormat::Q5K,
            PackedFormat::Q6K,
            PackedFormat::Iq4Nl,
            PackedFormat::Iq4Xs,
            PackedFormat::Q4_0,
            PackedFormat::Q5_0,
            PackedFormat::Q8_0,
        ] {
            assert_eq!(format.name().parse::<PackedFormat>().unwrap(), format);
        }
        assert!(matches!(
            "Q9_UNKNOWN".parse::<PackedFormat>(),
            Err(DispatchError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn storage_layout_computes_row_aligned_payloads() {
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::Bf16, 32, 4).unwrap(),
            256
        );
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::I64, 3, 1).unwrap(),
            24
        );
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::Q8_0, 32, 4).unwrap(),
            136
        );
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::Q2_0, 64, 4).unwrap(),
            72
        );
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::Q1_0, 128, 4).unwrap(),
            72
        );
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::Ptq1_0, 128, 4).unwrap(),
            112
        );
        assert!(matches!(
            expected_matrix_payload_bytes(PackedFormat::Q8_0, 16, 4),
            Err(DispatchError::InputBlockAlignment { .. })
        ));
    }

    #[test]
    fn i64_control_payloads_are_described_but_never_projected() {
        let result = project_packed_batch(
            PackedMatrix {
                format: PackedFormat::I64,
                payload: &[0; 24],
                input_dim: 3,
                output_dim: 1,
            },
            &[0.0; 3],
            1,
        );
        assert!(matches!(result, Err(DispatchError::UnsupportedFormat(_))));
    }

    #[test]
    fn malformed_payload_fails_closed() {
        let result = project_packed_batch(
            PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &[0; 3],
                input_dim: 2,
                output_dim: 1,
            },
            &[1.0, 1.0],
            1,
        );
        assert!(matches!(
            result,
            Err(DispatchError::LengthMismatch {
                field: "payload",
                ..
            })
        ));
    }

    #[cfg(not(feature = "quant-q1"))]
    #[test]
    fn disabled_provider_fails_closed_without_hiding_layout() {
        assert_eq!(
            expected_matrix_payload_bytes(PackedFormat::Q1_0, 128, 1).unwrap(),
            18
        );
        let result = project_packed_batch(
            PackedMatrix {
                format: PackedFormat::Q1_0,
                payload: &[0; 18],
                input_dim: 128,
                output_dim: 1,
            },
            &[0.0; 128],
            1,
        );
        assert!(matches!(
            result,
            Err(DispatchError::ProviderUnavailable {
                format: "Q1_0",
                required_feature: "quant-q1"
            })
        ));
    }

    #[cfg(feature = "all-quant-providers")]
    #[test]
    fn stable_layouts_match_provider_crates() {
        assert_eq!(Q1_0_LAYOUT.block_values, lokai_quant_q1::Q1_BLOCK_VALUES);
        assert_eq!(Q1_0_LAYOUT.block_bytes, lokai_quant_q1::Q1_BLOCK_BYTES);
        assert_eq!(
            PTQ1_0_LAYOUT.block_values,
            lokai_quant_ptq1::PTQ1_0_BLOCK_VALUES
        );
        assert_eq!(
            PTQ1_0_LAYOUT.block_bytes,
            lokai_quant_ptq1::PTQ1_0_BLOCK_BYTES
        );
        assert_eq!(Q2_0_LAYOUT.block_values, lokai_quant_q2::Q2_0_BLOCK_VALUES);
        assert_eq!(Q2_0_LAYOUT.block_bytes, lokai_quant_q2::Q2_0_BLOCK_BYTES);
        assert_eq!(Q3_K_LAYOUT.block_values, lokai_quant_q3_q5_k::BLOCK_VALUES);
        assert_eq!(
            Q3_K_LAYOUT.block_bytes,
            lokai_quant_q3_q5_k::Q3_K_BLOCK_BYTES
        );
        assert_eq!(
            Q5_K_LAYOUT.block_bytes,
            lokai_quant_q3_q5_k::Q5_K_BLOCK_BYTES
        );
        assert_eq!(Q4_K_LAYOUT.block_values, lokai_quant_q4_k::BLOCK_VALUES);
        assert_eq!(Q4_K_LAYOUT.block_bytes, lokai_quant_q4_k::BLOCK_BYTES);
        assert_eq!(Q6_K_LAYOUT.block_values, lokai_quant_q6_k::BLOCK_VALUES);
        assert_eq!(Q6_K_LAYOUT.block_bytes, lokai_quant_q6_k::BLOCK_BYTES);
        assert_eq!(
            IQ4_NL_LAYOUT.block_values,
            lokai_quant_iq4_nl::IQ4_NL_BLOCK_VALUES
        );
        assert_eq!(
            IQ4_NL_LAYOUT.block_bytes,
            lokai_quant_iq4_nl::IQ4_NL_BLOCK_BYTES
        );
        assert_eq!(IQ4_XS_LAYOUT.block_values, lokai_quant_iq4_xs::BLOCK_VALUES);
        assert_eq!(IQ4_XS_LAYOUT.block_bytes, lokai_quant_iq4_xs::BLOCK_BYTES);
        assert_eq!(Q4_0_LAYOUT.block_values, lokai_quant_q4_q5_q8::BLOCK_VALUES);
        assert_eq!(
            Q4_0_LAYOUT.block_bytes,
            lokai_quant_q4_q5_q8::Q4_0_BLOCK_BYTES
        );
        assert_eq!(
            Q5_0_LAYOUT.block_bytes,
            lokai_quant_q4_q5_q8::Q5_0_BLOCK_BYTES
        );
        assert_eq!(
            Q8_0_LAYOUT.block_bytes,
            lokai_quant_q4_q5_q8::Q8_0_BLOCK_BYTES
        );
    }
}
