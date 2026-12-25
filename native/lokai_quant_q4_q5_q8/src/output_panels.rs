//! Eight output columns share one AVX-VNNI accumulator vector. This is a
//! private execution view, not another MLF format or a replacement source.
use super::{BlockQ8Activations, ClassicQuantType, BLOCK_VALUES};
use rayon::prelude::*;
use std::arch::x86_64::*;

pub struct OutputPanels {
    kind: ClassicQuantType,
    input: usize,
    output: usize,
    scales: Vec<u16>,
    codes: Vec<u8>,
}

impl std::fmt::Debug for OutputPanels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputPanels")
            .field("kind", &self.kind)
            .field("input", &self.input)
            .field("output", &self.output)
            .finish()
    }
}

impl OutputPanels {
    pub fn supported() -> bool {
        std::is_x86_feature_detected!("avxvnni")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c")
    }

    pub fn prepare(
        kind: ClassicQuantType,
        input: usize,
        output: usize,
        payload: &[u8],
    ) -> Option<Self> {
        if !Self::supported()
            || input == 0
            || input % BLOCK_VALUES != 0
            || output == 0
            || output % 8 != 0
            || !matches!(kind, ClassicQuantType::Q4_0 | ClassicQuantType::Q8_0)
        {
            return None;
        }
        let bytes = kind.block_bytes();
        let stride = bytes - 2;
        let blocks = input / BLOCK_VALUES;
        let count = blocks.checked_mul(output)?;
        if count.checked_mul(bytes)? != payload.len() {
            return None;
        }
        let mut scales = Vec::new();
        let mut codes = Vec::new();
        scales.try_reserve_exact(count).ok()?;
        codes.try_reserve_exact(count * stride).ok()?;
        scales.resize(count, 0);
        codes.resize(count * stride, 0);
        scales
            .par_chunks_exact_mut(8 * blocks)
            .zip(codes.par_chunks_exact_mut(8 * blocks * stride))
            .zip(payload.par_chunks_exact(8 * blocks * bytes))
            .for_each(|((s, v), src)| {
                for i in 0..blocks {
                    for col in 0..8 {
                        let at = (col * blocks + i) * bytes;
                        s[i * 8 + col] = u16::from_le_bytes([src[at], src[at + 1]]);
                        for g in 0..stride / 4 {
                            let dst = i * 8 * stride + g * 32 + col * 4;
                            let mut u = u32::from_le_bytes(
                                src[at + 2 + g * 4..at + 6 + g * 4].try_into().unwrap(),
                            );
                            if kind == ClassicQuantType::Q8_0 {
                                u ^= 0x80808080;
                            }
                            v[dst..dst + 4].copy_from_slice(&u.to_le_bytes());
                        }
                    }
                }
            });
        Some(Self {
            kind,
            input,
            output,
            scales,
            codes,
        })
    }

    pub fn project(&self, x: &BlockQ8Activations) -> Option<Vec<f32>> {
        if self.input != x.width() || x.rows() == 0 || !Self::supported() {
            return None;
        }
        let n = self.output.checked_mul(x.rows())?;
        let mut out = vec![0.0; n];
        match self.kind {
            ClassicQuantType::Q4_0 => self.apply::<18>(x, &mut out),
            ClassicQuantType::Q8_0 => self.apply::<34>(x, &mut out),
            _ => return None,
        }
        Some(out)
    }

    // One activation row shared by related projections. Dispatch a single
    // parallel range across the differently sized output slices.
    pub fn project_group<const N: usize>(
        matrices: [&Self; N],
        x: &BlockQ8Activations,
    ) -> Option<[Vec<f32>; N]> {
        let first = *matrices.first()?;
        if !Self::supported()
            || x.rows() != 1
            || x.width() != first.input
            || matrices
                .iter()
                .any(|m| m.input != first.input || m.kind != first.kind)
        {
            return None;
        }
        let mut outputs = std::array::from_fn(|i| vec![0.0; matrices[i].output]);
        match first.kind {
            ClassicQuantType::Q4_0 => Self::apply_group::<18, N>(matrices, x, &mut outputs),
            ClassicQuantType::Q8_0 => Self::apply_group::<34, N>(matrices, x, &mut outputs),
            _ => return None,
        }
        Some(outputs)
    }

    fn apply_group<const B: usize, const N: usize>(
        matrices: [&Self; N],
        x: &BlockQ8Activations,
        outputs: &mut [Vec<f32>; N],
    ) {
        let blocks = x.width() / BLOCK_VALUES;
        let inputs = Self::prepare_row_blocks::<B>(x);
        // Split inside large projections too, not just across the N matrices.
        outputs
            .par_iter_mut()
            .zip(matrices.par_iter())
            .flat_map(|(dst, &matrix)| {
                dst.par_chunks_exact_mut(8)
                    .enumerate()
                    .map(move |(index, part)| (matrix, index, part))
            })
            .for_each(|(matrix, index, part)| unsafe {
                panel::<1, B>(matrix, index * 8, &inputs, blocks, part)
            });
    }

    fn prepare_row_blocks<const B: usize>(x: &BlockQ8Activations) -> Vec<Act> {
        let offset = if B == 34 { -128 } else { -8 };
        x.values()
            .chunks_exact(32)
            .zip(x.scales())
            .map(|(v, &scale)| {
                let words = std::array::from_fn(|i| {
                    i32::from_le_bytes(std::array::from_fn(|j| v[4 * i + j] as u8))
                });
                Act {
                    words,
                    bias: offset * v.iter().map(|&b| i32::from(b)).sum::<i32>(),
                    scale,
                }
            })
            .collect()
    }

    fn apply<const B: usize>(&self, x: &BlockQ8Activations, out: &mut [f32]) {
        let blocks = self.input / 32;
        let inputs = Self::prepare_row_blocks::<B>(x);
        // prepare() fixes the panel geometry; the quantizer supplies complete
        // 32-value input blocks. No address from the mapped source is retained.
        if x.rows() == 1 {
            out.par_chunks_exact_mut(8)
                .enumerate()
                .for_each(|(index, dst)| unsafe {
                    panel::<1, B>(self, index * 8, &inputs, blocks, dst)
                });
            return;
        }
        let mut tiled = vec![0.0; out.len()];
        tiled
            .par_chunks_exact_mut(8 * x.rows())
            .enumerate()
            .for_each(|(index, dst)| {
                for (i, tile) in dst.chunks_mut(32).enumerate() {
                    let src = &inputs[i * blocks * 4..];
                    if tile.len() == 32 {
                        unsafe {
                            panel::<4, B>(self, index * 8, src, blocks, tile);
                        }
                    } else {
                        for (row, unit) in src.chunks_exact(blocks).zip(tile.chunks_exact_mut(8)) {
                            unsafe {
                                panel::<1, B>(self, index * 8, row, blocks, unit);
                            }
                        }
                    }
                }
            });
        out.par_chunks_exact_mut(self.output)
            .enumerate()
            .for_each(|(i, row)| {
                for (src, dst) in tiled
                    .chunks_exact(8 * x.rows())
                    .zip(row.chunks_exact_mut(8))
                {
                    dst.copy_from_slice(&src[i * 8..i * 8 + 8]);
                }
            });
    }
}

struct Act {
    words: [i32; 8],
    bias: i32,
    scale: f32,
}

#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn panel<const R: usize, const B: usize>(
    s: &OutputPanels,
    row: usize,
    x: &[Act],
    blocks: usize,
    dst: &mut [f32],
) {
    let mut sum = [_mm256_setzero_ps(); R];
    let sc = s.scales.as_ptr().add(row * blocks);
    let codes = s.codes.as_ptr().add(row * blocks * (B - 2));
    let mask = _mm256_set1_epi8(15);
    let mut j = 0;
    while j < blocks {
        let base = codes.add(j * 8 * (B - 2));
        // dpbusd multiplies unsigned weights by signed activations. Remove
        // the per-block code offset before scaling the complete integer dot.
        let mut dots = std::array::from_fn::<_, R, _>(|r| {
            _mm256_set1_epi32(x.get_unchecked(r * blocks + j).bias)
        });
        for g in 0..(B - 2) / 4 {
            let w = _mm256_loadu_si256(base.add(g * 32).cast());
            let lo = if B == 18 {
                _mm256_and_si256(w, mask)
            } else {
                w
            };
            let hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask);
            for r in 0..R {
                let a = x.get_unchecked(r * blocks + j);
                dots[r] = _mm256_dpbusd_avx_epi32(dots[r], lo, _mm256_set1_epi32(a.words[g]));
                if B == 18 {
                    dots[r] =
                        _mm256_dpbusd_avx_epi32(dots[r], hi, _mm256_set1_epi32(a.words[g + 4]));
                }
            }
        }
        let ws = _mm256_cvtph_ps(_mm_loadu_si128(sc.add(j * 8).cast()));
        for r in 0..R {
            let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(dots[r]), ws);
            sum[r] = _mm256_add_ps(
                sum[r],
                _mm256_mul_ps(
                    scaled,
                    _mm256_set1_ps(x.get_unchecked(r * blocks + j).scale),
                ),
            );
        }
        j += 1;
    }
    for r in 0..R {
        _mm256_storeu_ps(dst.as_mut_ptr().add(r * 8), sum[r]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        project_batch_q4_activations_reference, project_batch_q8_activations_reference,
        quantize_activations_q8,
    };

    // Read all bytes of one 8-output panel without unpacking or dot products.
    // A checksum keeps each load observable without a write stream to memory.
    #[target_feature(enable = "avx2")]
    unsafe fn read_panel(codes: &[u8], scales: &[u16]) -> u64 {
        let mut acc = [_mm256_setzero_si256(); 4];
        for (ptr, bytes) in [
            (codes.as_ptr(), codes.len()),
            (scales.as_ptr().cast(), 2 * scales.len()),
        ] {
            assert_eq!(bytes % 128, 0);
            for base in (0..bytes).step_by(128) {
                for (lane, value) in acc.iter_mut().enumerate() {
                    *value = _mm256_xor_si256(
                        *value,
                        _mm256_loadu_si256(ptr.add(base + lane * 32).cast()),
                    );
                }
            }
        }
        let v = _mm256_xor_si256(
            _mm256_xor_si256(acc[0], acc[1]),
            _mm256_xor_si256(acc[2], acc[3]),
        );
        let words: [u64; 4] = std::mem::transmute(v);
        words.into_iter().fold(0, |x, y| x ^ y)
    }

    #[test]
    #[ignore = "manual release-mode memory vs execution measurement on AVX-VNNI"]
    fn compare_panel_streams() {
        use std::{hint::black_box, time::Instant};
        assert!(OutputPanels::supported());
        for kind in [ClassicQuantType::Q4_0, ClassicQuantType::Q8_0] {
            for (input, output) in [(2560, 9728), (9728, 2560)] {
                let size = input / 32 * output * kind.block_bytes();
                let mut data = vec![0u8; size];
                for (i, block) in data.chunks_exact_mut(kind.block_bytes()).enumerate() {
                    block[..2].copy_from_slice(&(0x2a04 + (i % 154) as u16).to_le_bytes());
                    for (j, v) in block[2..].iter_mut().enumerate() {
                        *v = (i * 173 + j * 103 + output) as u8;
                    }
                }
                let panels: Vec<_> = (0..4)
                    .map(|_| OutputPanels::prepare(kind, input, output, &data).unwrap())
                    .collect();
                drop(data);
                let values: Vec<_> = (0..input)
                    .map(|i| ((i * 41 % 117) as f32 - 58.0) / 37.0)
                    .collect();
                let x = quantize_activations_q8(&values, 1, input).unwrap();
                let mut rates = [Vec::new(), Vec::new()];
                for round in 0..12 {
                    for mode in [round % 2, 1 - round % 2] {
                        let start = Instant::now();
                        for matrix in &panels {
                            if mode == 0 {
                                let width = 8 * (input / 32);
                                let checksum = matrix
                                    .codes
                                    .par_chunks_exact(width * (kind.block_bytes() - 2))
                                    .zip(matrix.scales.par_chunks_exact(width))
                                    .map(|(codes, scales)| unsafe { read_panel(codes, scales) })
                                    .reduce(|| 0, |a, b| a ^ b);
                                black_box(checksum);
                            } else {
                                black_box(matrix.project(&x).unwrap());
                            }
                        }
                        if round >= 2 {
                            rates[mode].push(
                                (panels.len() * size) as f64 / start.elapsed().as_secs_f64() / 1e9,
                            );
                        }
                    }
                }
                let [read, dot] = rates.map(|mut samples| {
                    samples.sort_by(f64::total_cmp);
                    (samples[4] + samples[5]) * 0.5
                });
                println!(
                    "{kind:?} {input}x{output} threads={} read_GBps={read:.3} dot_GBps={dot:.3}",
                    rayon::current_num_threads()
                );
            }
        }
    }

    #[test]
    fn reject_invalid_panels() {
        let kind = ClassicQuantType::Q4_0;
        assert!(OutputPanels::prepare(kind, 32, 7, &[0; 7 * 18]).is_none());
        assert!(OutputPanels::prepare(kind, 32, 8, &[0; 8 * 18 - 1]).is_none());
        assert!(OutputPanels::prepare(kind, 0, 8, &[]).is_none());
        assert!(OutputPanels::prepare(kind, usize::MAX - 31, 512, &[]).is_none());
        assert!(OutputPanels::prepare(ClassicQuantType::Q5_0, 32, 8, &[0; 8 * 22]).is_none());
    }

    #[test]
    fn grouped_decode_respects_width_kind_and_output_order() {
        if !OutputPanels::supported() {
            return;
        }
        let build = |kind: ClassicQuantType, input: usize, output: usize| {
            let mut payload = vec![0u8; output * (input / 32) * kind.block_bytes()];
            for (i, block) in payload.chunks_exact_mut(kind.block_bytes()).enumerate() {
                block[..2].copy_from_slice(&(0x2a04 + (i % 154) as u16).to_le_bytes());
                for (j, v) in block[2..].iter_mut().enumerate() {
                    *v = (i * 173 + j * 103 + output) as u8;
                }
            }
            OutputPanels::prepare(kind, input, output, &payload).unwrap()
        };
        let values: Vec<_> = (0..192)
            .map(|i| ((i * 41 % 117) as f32 - 58.0) / 37.0)
            .collect();
        let x = quantize_activations_q8(&values[..96], 1, 96).unwrap();
        let rows = quantize_activations_q8(&values, 2, 96).unwrap();
        assert!(OutputPanels::project_group([], &x).is_none());
        for kind in [ClassicQuantType::Q4_0, ClassicQuantType::Q8_0] {
            let large = build(kind, 96, 256);
            let small = build(kind, 96, 8);
            let other = build(kind, 32, 8);
            let mixed = build(ClassicQuantType::Q8_0, 96, 8);
            if kind != ClassicQuantType::Q8_0 {
                assert!(OutputPanels::project_group([&large, &mixed], &x).is_none());
            }
            assert!(OutputPanels::project_group([&small, &other], &x).is_none());
            assert!(OutputPanels::project_group([&small, &large], &rows).is_none());
            let group = [&large, &small, &small];
            let results = OutputPanels::project_group(group, &x).unwrap();
            for (m, actual) in group.iter().zip(results) {
                let expected = m.project(&x).unwrap();
                assert_eq!(expected.len(), actual.len());
                for (i, j) in expected.iter().zip(&actual) {
                    assert_eq!(i.to_bits(), j.to_bits());
                }
            }
        }
    }

    #[test]
    fn every_row_matches_ordered_dots() {
        if !OutputPanels::supported() {
            return;
        }
        let output = 24;
        for input in [32, 96, 2560, 9728] {
            for kind in [ClassicQuantType::Q4_0, ClassicQuantType::Q8_0] {
                let mut packed = vec![0; output * (input / 32) * kind.block_bytes()];
                for (i, b) in packed.chunks_exact_mut(kind.block_bytes()).enumerate() {
                    b[..2].copy_from_slice(
                        &((0x2b03 + (i % 119) as u16) | ((i as u16 & 1) << 15)).to_le_bytes(),
                    );
                    for (j, v) in b[2..].iter_mut().enumerate() {
                        *v = (i * 19 + j * 79) as u8;
                    }
                }
                let p = OutputPanels::prepare(kind, input, output, &packed).unwrap();
                for n in [1, 2, 3, 4, 7, 8, 9, 15, 32, 129] {
                    let x = quantize_activations_q8(
                        &(0..input * n)
                            .map(|i| ((i * 43 % 101) as f32 - 50.) * 0.02)
                            .collect::<Vec<_>>(),
                        n,
                        input,
                    )
                    .unwrap();
                    let y = p.project(&x).unwrap();
                    let z = match kind {
                        ClassicQuantType::Q4_0 => {
                            project_batch_q4_activations_reference(&packed, &x, output)
                        }
                        _ => project_batch_q8_activations_reference(&packed, &x, output),
                    }
                    .unwrap();
                    for (a, b) in y.iter().zip(&z) {
                        assert_eq!(a.to_bits(), b.to_bits(), "{kind:?} {input} {n}");
                    }
                    assert_eq!(y.len(), z.len());
                }
            }
        }
    }
}
