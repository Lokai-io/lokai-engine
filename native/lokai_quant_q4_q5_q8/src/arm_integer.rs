//! ARM candidate: reuse one packed weight block across a tile of prompt rows.
use super::*;
use rayon::prelude::*;
use std::arch::aarch64::*;

pub fn project_batch_q4_activations_neon(
    payload: &[u8],
    input: &BlockQ8Activations,
    columns: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    project::<true>(payload, input, columns)
}

pub fn project_batch_q8_activations_neon(
    payload: &[u8],
    input: &BlockQ8Activations,
    columns: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    project::<false>(payload, input, columns)
}

fn project<const Q4: bool>(
    payload: &[u8],
    input: &BlockQ8Activations,
    columns: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    let format = if Q4 {
        ClassicQuantType::Q4_0
    } else {
        ClassicQuantType::Q8_0
    };
    validate_prepared_projection(format, payload, input, columns)?;
    let stride = input.width / BLOCK_VALUES * format.block_bytes();
    let mut output = vec![0.0; product(input.rows, columns, "output length")?];
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    let mut start = 0;
    if dotprod {
        for width in [16, 8] {
            while input.rows - start >= width {
                let dst = &mut output[start * columns..(start + width) * columns];
                if width == 16 {
                    project_wide::<Q4, 4>(payload, input, start, stride, dst, columns);
                } else {
                    project_wide::<Q4, 2>(payload, input, start, stride, dst, columns);
                }
                start += width;
            }
        }
    }
    for (tile_index, tile) in output[start * columns..]
        .chunks_mut(columns.saturating_mul(4))
        .enumerate()
    {
        let row = start + tile_index * 4;
        if tile.len() / columns == 4 {
            let (a, rest) = tile.split_at_mut(columns);
            let (b, rest) = rest.split_at_mut(columns);
            let (c, d) = rest.split_at_mut(columns);
            let scales: Vec<[f32; 4]> = (0..input.width / BLOCK_VALUES)
                .map(|b| {
                    std::array::from_fn(|n| {
                        input.scales[(row + n) * (input.width / BLOCK_VALUES) + b]
                    })
                })
                .collect();
            (a, b, c, d, payload.par_chunks_exact(stride))
                .into_par_iter()
                .for_each(|(a, b, c, d, weights)| {
                    [*a, *b, *c, *d] = reduce::<Q4, 4>(weights, input, row, dotprod, &scales);
                });
        } else {
            for (offset, lane) in tile.chunks_exact_mut(columns).enumerate() {
                lane.par_iter_mut()
                    .zip(payload.par_chunks_exact(stride))
                    .for_each(|(dst, weights)| {
                        *dst = reduce::<Q4, 1>(weights, input, row + offset, dotprod, &[])[0];
                    });
            }
        }
    }
    Ok(output)
}

#[repr(C, align(16))]
struct FourRows {
    values: [[i8; BLOCK_VALUES]; 4],
    scales: [f32; 4],
}

fn project_wide<const Q4: bool, const GROUPS: usize>(
    payload: &[u8],
    input: &BlockQ8Activations,
    start: usize,
    stride: usize,
    dst: &mut [f32],
    columns: usize,
) {
    let blocks = input.width / BLOCK_VALUES;
    // Pack only the activations, once per tile. Keep the large mapped weights
    // in their original MLF layout. Each block visited below serves all rows.
    let packed: Vec<[FourRows; GROUPS]> = (0..blocks)
        .map(|block| {
            std::array::from_fn(|group| {
                let at = |lane: usize| (start + group * 4 + lane) * blocks + block;
                FourRows {
                    values: std::array::from_fn(|lane| {
                        let pos = at(lane) * BLOCK_VALUES;
                        input.values[pos..pos + BLOCK_VALUES].try_into().unwrap()
                    }),
                    scales: std::array::from_fn(|lane| input.scales[at(lane)]),
                }
            })
        })
        .collect();
    let columns_first: Vec<[[f32; 4]; GROUPS]> = payload
        .par_chunks_exact(stride)
        .map(|w| {
            // Only called on CPUs with DOTPROD after shape validation.
            unsafe { dot_tile::<Q4, GROUPS>(w, &packed) }
        })
        .collect();
    for (col, groups) in columns_first.iter().enumerate() {
        for (row, value) in groups.iter().flatten().enumerate() {
            dst[row * columns + col] = *value;
        }
    }
}

#[inline(always)]
unsafe fn unpack<const Q4: bool>(ptr: *const u8) -> (int8x16_t, int8x16_t) {
    if Q4 {
        let bytes = vld1q_u8(ptr);
        let bias = vdupq_n_u8(8);
        (
            vreinterpretq_s8_u8(vsubq_u8(vandq_u8(bytes, vdupq_n_u8(15)), bias)),
            vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(bytes), bias)),
        )
    } else {
        (vld1q_s8(ptr.cast()), vld1q_s8(ptr.add(16).cast()))
    }
}

#[inline(always)]
unsafe fn dot_block(lo: int8x16_t, hi: int8x16_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut accum = vdupq_n_s32(0);
    std::arch::asm!(
        "sdot {sum:v}.4s, {lo:v}.16b, {a:v}.16b",
        "sdot {sum:v}.4s, {hi:v}.16b, {b:v}.16b",
        sum = inout(vreg) accum,
        lo = in(vreg) lo, hi = in(vreg) hi,
        a = in(vreg) a, b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    accum
}

#[target_feature(enable = "dotprod")]
unsafe fn dot_tile<const Q4: bool, const GROUPS: usize>(
    weights: &[u8],
    inputs: &[[FourRows; GROUPS]],
) -> [[f32; 4]; GROUPS] {
    let size = if Q4 {
        Q4_0_BLOCK_BYTES
    } else {
        Q8_0_BLOCK_BYTES
    };
    let mut sums = [vdupq_n_f32(0.0); GROUPS];
    for (packed, groups) in weights.chunks_exact(size).zip(inputs) {
        let scale = native_scale(u16::from_le_bytes([packed[0], packed[1]]));
        let (lo, hi) = unpack::<Q4>(packed.as_ptr().add(2));
        for (sum, rows) in sums.iter_mut().zip(groups) {
            let dots: [_; 4] = std::array::from_fn(|n| {
                let p = rows.values[n].as_ptr();
                dot_block(lo, hi, vld1q_s8(p), vld1q_s8(p.add(16)))
            });
            let low = vpaddq_s32(dots[0], dots[1]);
            let high = vpaddq_s32(dots[2], dots[3]);
            let dot = vcvtq_f32_s32(vpaddq_s32(low, high));
            let scaled = vmulq_n_f32(dot, scale);
            *sum = vaddq_f32(*sum, vmulq_f32(scaled, vld1q_f32(rows.scales.as_ptr())));
        }
    }
    let mut result = [[0.0; 4]; GROUPS];
    for (dst, sum) in result.iter_mut().zip(sums) {
        vst1q_f32(dst.as_mut_ptr(), sum);
    }
    result
}

#[inline]
fn reduce<const Q4: bool, const N: usize>(
    weights: &[u8],
    input: &BlockQ8Activations,
    row: usize,
    dotprod: bool,
    scales: &[[f32; 4]],
) -> [f32; N] {
    // Validation guarantees full 32-value blocks and N complete input rows.
    unsafe {
        if dotprod {
            dot_rows::<Q4, N>(weights, input, row, scales)
        } else {
            rows::<Q4, N, false>(weights, input, row, scales)
        }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn dot_rows<const Q4: bool, const N: usize>(
    weights: &[u8],
    input: &BlockQ8Activations,
    row: usize,
    scales: &[[f32; 4]],
) -> [f32; N] {
    rows::<Q4, N, true>(weights, input, row, scales)
}

#[inline(always)]
unsafe fn native_scale(bits: u16) -> f32 {
    let scale: f32;
    std::arch::asm!(
        "fmov {scale:s}, {bits:w}",
        "fcvt {scale:s}, {scale:h}",
        scale = out(vreg) scale, bits = in(reg) u32::from(bits),
        options(pure, nomem, nostack, preserves_flags),
    );
    scale
}

#[inline(always)]
unsafe fn rows<const Q4: bool, const N: usize, const DOT: bool>(
    weights: &[u8],
    input: &BlockQ8Activations,
    row: usize,
    scales: &[[f32; 4]],
) -> [f32; N] {
    let size = if Q4 {
        Q4_0_BLOCK_BYTES
    } else {
        Q8_0_BLOCK_BYTES
    };
    let blocks = input.width / BLOCK_VALUES;
    let mut sums = [0.0; N];
    let mut wide = vdupq_n_f32(0.0);
    for (block, packed) in weights.chunks_exact(size).enumerate() {
        let scale = native_scale(u16::from_le_bytes([packed[0], packed[1]]));
        let (lo, hi) = unpack::<Q4>(packed.as_ptr().add(2));
        let mut dots = [vdupq_n_s32(0); N];
        for (offset, dot) in dots.iter_mut().enumerate() {
            let index = (row + offset) * blocks + block;
            let values = input.values.as_ptr().add(index * BLOCK_VALUES);
            let a = vld1q_s8(values);
            let b = vld1q_s8(values.add(16));
            *dot = if DOT {
                dot_block(lo, hi, a, b)
            } else {
                // Widen before adding: two products can overflow an i16.
                let accum = vpaddlq_s16(vmull_s8(vget_low_s8(lo), vget_low_s8(a)));
                let accum = vpadalq_s16(accum, vmull_high_s8(lo, a));
                let accum = vpadalq_s16(accum, vmull_s8(vget_low_s8(hi), vget_low_s8(b)));
                vpadalq_s16(accum, vmull_high_s8(hi, b))
            };
        }
        if N == 4 {
            let low = vpaddq_s32(dots[0], dots[1]);
            let high = vpaddq_s32(dots[2], dots[3]);
            let dot = vcvtq_f32_s32(vpaddq_s32(low, high));
            let scaled = vmulq_n_f32(dot, scale);
            wide = vaddq_f32(wide, vmulq_f32(scaled, vld1q_f32(scales[block].as_ptr())));
        } else {
            sums[0] += vaddvq_s32(dots[0]) as f32 * scale * input.scales[row * blocks + block];
        }
    }
    if N == 4 {
        vst1q_f32(sums.as_mut_ptr(), wide);
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_finite_half_scales_match_scalar_conversion() {
        for bits in 0..=u16::MAX {
            let expected = f16_to_f32(bits);
            if expected.is_finite() {
                assert_eq!(unsafe { native_scale(bits) }.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn tiled_and_tail_projections_match_integer_contract() {
        eprintln!(
            "dotprod={}",
            std::arch::is_aarch64_feature_detected!("dotprod")
        );
        for rows in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 49] {
            let width = 32 * 11;
            let columns = 19;
            let mut x: Vec<f32> = (0..width * rows)
                .map(|i| ((i * 437 % 251) as f32 - 125.0) / 7.0)
                .collect();
            x[..32].fill(0.0);
            x[32..64].fill(-1.0);
            let prepared = quantize_activations_q8(&x, rows, width).unwrap();
            for q4 in [false, true] {
                let size = if q4 {
                    Q4_0_BLOCK_BYTES
                } else {
                    Q8_0_BLOCK_BYTES
                };
                let mut weights = vec![0; size * columns * width / 32];
                for (i, block) in weights.chunks_exact_mut(size).enumerate() {
                    block[..2].copy_from_slice(&[i as u8, if i % 2 == 0 { 0xbc } else { 0x38 }]);
                    for (j, lane) in block[2..].iter_mut().enumerate() {
                        *lane = if i == 1 { 128 } else { (i * 31 + j * 79) as u8 };
                    }
                }
                let (kernel, reference) = if q4 {
                    (
                        project_batch_q4_activations_neon as Kernel,
                        project_batch_q4_activations_reference as Kernel,
                    )
                } else {
                    (
                        project_batch_q8_activations_neon as Kernel,
                        project_batch_q8_activations_reference as Kernel,
                    )
                };
                assert_eq!(
                    kernel(&weights, &prepared, columns),
                    reference(&weights, &prepared, columns)
                );
                assert!(kernel(&weights[1..], &prepared, columns).is_err());
            }
        }
    }

    type Kernel = fn(&[u8], &BlockQ8Activations, usize) -> Result<Vec<f32>, ClassicQuantError>;
}
