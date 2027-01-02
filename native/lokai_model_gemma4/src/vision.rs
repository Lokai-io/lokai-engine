//! Gemma 4 E2B vision tower over the original BF16 MLF tensors.
//! Only real patches enter attention. There are no padding keys to mask.
use crate::decoder_layer::{
    gelu_tanh_inplace, rmsnorm_heads_plain, rmsnorm_heads_weighted, softmax_inplace,
    Gemma4DecoderLayerError as Error, Gemma4Tensor,
};
use lokai_runtime_core::parse_mlf_scalar_header_bytes;
use rayon::prelude::*;
use serde_json::json;
use std::path::Path;

const PATCH: usize = 16;
const POOL: usize = 3;
const WIDTH: usize = 768;
const HEAD: usize = 64;
const EPS: f32 = 1e-6;
const POSITIONS: usize = 10240;
const MAX_TOKENS: usize = 280;
const TEXT_WIDTH: usize = 1536;
pub(crate) const IMAGE_ID: usize = 258880;

/// RGB8 raster, resized to the selected patch grid by the image processor.
pub struct Gemma4Image<'a> {
    rgb: &'a [u8],
    cols: usize,
    rows: usize,
}

impl<'a> Gemma4Image<'a> {
    pub fn from_rgb8(rgb: &'a [u8], width: usize, height: usize) -> Result<Self, Error> {
        let pixels = width.checked_mul(height).and_then(|n| n.checked_mul(3));
        if width == 0
            || height == 0
            || width % (PATCH * POOL) != 0
            || height % (PATCH * POOL) != 0
            || pixels != Some(rgb.len())
            || rgb.len() > MAX_TOKENS * POOL * POOL * WIDTH
        {
            return Err(Error::new("invalid_gemma4_e2b_rgb_grid"));
        }
        Ok(Self {
            rgb,
            cols: width / PATCH,
            rows: height / PATCH,
        })
    }

    pub fn token_count(&self) -> usize {
        self.rows * self.cols / (POOL * POOL)
    }

    pub(crate) fn validate_prompt(&self, ids: &[usize]) -> Result<(), Error> {
        let start = ids
            .iter()
            .position(|&id| id == 255999)
            .ok_or_else(|| Error::new("image_start_missing"))?;
        let end = start + self.token_count() + 1;
        if ids.get(end) != Some(&258882)
            || !ids[start + 1..end].iter().all(|&id| id == IMAGE_ID)
            || ids[..start]
                .iter()
                .chain(&ids[end + 1..])
                .any(|id| matches!(*id, 255999 | IMAGE_ID | 258882 | 258881 | 258884))
        {
            return Err(Error::new("image_placeholder_grid_mismatch"));
        }
        Ok(())
    }

    fn patches(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rgb.len());
        for y in 0..self.rows {
            for x in 0..self.cols {
                for dy in 0..PATCH {
                    let start = ((y * PATCH + dy) * self.cols + x) * PATCH * 3;
                    out.extend(
                        self.rgb[start..start + PATCH * 3]
                            .iter()
                            .map(|&v| v as f32 * (2.0 / 255.0) - 1.0),
                    );
                }
            }
        }
        out
    }

    pub(crate) fn encode(&self, root: &Path) -> Result<Vec<f32>, Error> {
        let tower = "model.vision_tower";
        let mut states = linear(
            root,
            &format!("{tower}.patch_embedder.input_proj.weight"),
            &self.patches(),
            WIDTH,
            WIDTH,
        )?;
        {
            let name = format!("{tower}.patch_embedder.position_embedding_table");
            let table = weight(root, &name, &[2, POSITIONS, WIDTH])?;
            let pos = table.bf16_values(&name)?;
            for (i, patch) in states.chunks_exact_mut(WIDTH).enumerate() {
                for (j, v) in patch.iter_mut().enumerate() {
                    *v += pos[(i % self.cols) * WIDTH + j]
                        + pos[(POSITIONS + i / self.cols) * WIDTH + j];
                }
            }
        }
        for layer in 0..16 {
            let prefix = format!("{tower}.encoder.layers.{layer}");
            let norm = |x: &mut [f32], name: &str, width: usize| {
                let name = format!("{prefix}.{name}.weight");
                let w = weight(root, &name, &[width])?;
                rmsnorm_heads_weighted(x, width, w.bf16_values(&name)?, EPS)
            };
            let proj = |x: &[f32], name: &str, cols, rows| {
                clipped(root, &format!("{prefix}.{name}"), x, cols, rows)
            };
            let mut input = states.clone();
            norm(&mut input, "input_layernorm", WIDTH)?;
            let mut q = proj(&input, "self_attn.q_proj", WIDTH, WIDTH)?;
            let mut k = proj(&input, "self_attn.k_proj", WIDTH, WIDTH)?;
            let mut v = proj(&input, "self_attn.v_proj", WIDTH, WIDTH)?;
            norm(&mut q, "self_attn.q_norm", HEAD)?;
            norm(&mut k, "self_attn.k_norm", HEAD)?;
            rmsnorm_heads_plain(&mut v, HEAD, EPS)?;
            spatial_rope(&mut q, &mut k, self.cols);
            let attended = attention(&q, &k, &v);
            let mut delta = proj(&attended, "self_attn.o_proj", WIDTH, WIDTH)?;
            norm(&mut delta, "post_attention_layernorm", WIDTH)?;
            for (x, d) in states.iter_mut().zip(delta) {
                *x += d;
            }
            input.copy_from_slice(&states);
            norm(&mut input, "pre_feedforward_layernorm", WIDTH)?;
            let mut gate = proj(&input, "mlp.gate_proj", WIDTH, 3072)?;
            gelu_tanh_inplace(&mut gate);
            let up = proj(&input, "mlp.up_proj", WIDTH, 3072)?;
            for (x, u) in gate.iter_mut().zip(up) {
                *x *= u;
            }
            let mut ff = proj(&gate, "mlp.down_proj", 3072, WIDTH)?;
            norm(&mut ff, "post_feedforward_layernorm", WIDTH)?;
            for (x, d) in states.iter_mut().zip(ff) {
                *x += d;
            }
        }
        let mut pooled = vec![0.0; self.token_count() * WIDTH];
        for (i, patch) in states.chunks_exact(WIDTH).enumerate() {
            let block = (i / self.cols / POOL) * (self.cols / POOL) + (i % self.cols) / POOL;
            for (dst, x) in pooled[block * WIDTH..].iter_mut().zip(patch) {
                *dst += x * ((WIDTH as f32).sqrt() / (POOL * POOL) as f32);
            }
        }
        rmsnorm_heads_plain(&mut pooled, WIDTH, EPS)?;
        linear(
            root,
            "model.embed_vision.embedding_projection.weight",
            &pooled,
            WIDTH,
            TEXT_WIDTH,
        )
    }
}

fn weight(root: &Path, name: &str, shape: &[usize]) -> Result<Gemma4Tensor, Error> {
    Gemma4Tensor::open(
        root,
        &json!({"name":name, "shape":shape, "mlf_dtype":"bf16", "source_dtype":"BF16"}),
        name,
    )
}

fn limit(root: &Path, name: &str) -> Result<f32, Error> {
    let path = root
        .join(format!("{name}_s000000.mlf"))
        .canonicalize()
        .map_err(|e| Error::new(format!("{name}: {e}")))?;
    if !path.starts_with(root)
        || !matches!(path.metadata(), Ok(m) if m.is_file() && m.len() <= 1024)
    {
        return Err(Error::new(format!("{name}:invalid_scalar_file")));
    }
    let raw = std::fs::read(path).map_err(|e| Error::new(e.to_string()))?;
    let (h, offset) = parse_mlf_scalar_header_bytes(&raw).map_err(|e| Error::new(e.to_string()))?;
    if h.tensor_name != name
        || h.shard_index != 0
        || h.version != 1
        || h.dtype != 1
        || h.payload_bytes != 2
        || offset + 2 > raw.len() as u64
    {
        return Err(Error::new(format!("{name}:invalid_bf16_limit")));
    }
    let i = offset as usize;
    let v = f32::from_le_bytes([0, 0, raw[i], raw[i + 1]]);
    if !v.is_finite() {
        return Err(Error::new(format!("{name}:nonfinite_limit")));
    }
    Ok(v)
}

fn clipped(
    root: &Path,
    name: &str,
    x: &[f32],
    cols: usize,
    rows: usize,
) -> Result<Vec<f32>, Error> {
    let lo = limit(root, &format!("{name}.input_min"))?;
    let hi = limit(root, &format!("{name}.input_max"))?;
    let out_lo = limit(root, &format!("{name}.output_min"))?;
    let out_hi = limit(root, &format!("{name}.output_max"))?;
    if lo > hi || out_lo > out_hi {
        return Err(Error::new(format!("{name}:reversed_limits")));
    }
    let input: Vec<_> = x.iter().map(|v| v.clamp(lo, hi)).collect();
    let mut y = linear(root, &format!("{name}.linear.weight"), &input, cols, rows)?;
    for v in &mut y {
        *v = v.clamp(out_lo, out_hi);
    }
    Ok(y)
}

// Reduce independent lanes to keep the inner loop vectorizable on ARM and x86.
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    for (a, b) in x.chunks_exact(16).zip(y.chunks_exact(16)) {
        for j in 0..16 {
            sums[j] += a[j] * b[j];
        }
    }
    sums.iter().sum()
}

// Each weight vector feeds four patches. Keep dot's 16 lanes in the same
// order so CPU feature selection does not change the output embeddings.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn project_four(w: &[f32], x: &[f32], y: &mut [f32], cols: usize, rows: usize) {
    use std::arch::x86_64::*;
    for (i, weights) in w.chunks_exact(cols).enumerate() {
        let mut lo = [_mm256_setzero_ps(); 4];
        let mut hi = [_mm256_setzero_ps(); 4];
        for offset in (0..cols).step_by(16) {
            let a = _mm256_loadu_ps(weights.as_ptr().add(offset));
            let b = _mm256_loadu_ps(weights.as_ptr().add(offset + 8));
            for j in 0..4 {
                let p = x.as_ptr().add(j * cols + offset);
                lo[j] = _mm256_add_ps(lo[j], _mm256_mul_ps(a, _mm256_loadu_ps(p)));
                hi[j] = _mm256_add_ps(hi[j], _mm256_mul_ps(b, _mm256_loadu_ps(p.add(8))));
            }
        }
        for j in 0..4 {
            let mut lanes = [0.0f32; 16];
            _mm256_storeu_ps(lanes.as_mut_ptr(), lo[j]);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), hi[j]);
            y[j * rows + i] = lanes.iter().sum();
        }
    }
}

#[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
#[target_feature(enable = "neon")]
unsafe fn project_four(w: &[f32], x: &[f32], y: &mut [f32], cols: usize, rows: usize) {
    use std::arch::aarch64::*;
    for (i, weights) in w.chunks_exact(cols).enumerate() {
        let mut sums = [[vdupq_n_f32(0.0); 4]; 4];
        for offset in (0..cols).step_by(16) {
            for lane in 0..4 {
                let pos = offset + lane * 4;
                let a = vld1q_f32(weights.as_ptr().add(pos));
                for (j, patch) in sums.iter_mut().enumerate() {
                    let b = vld1q_f32(x.as_ptr().add(j * cols + pos));
                    // Preserve the reference's separate multiply and addition.
                    patch[lane] = vaddq_f32(patch[lane], vmulq_f32(a, b));
                }
            }
        }
        for (j, patch) in sums.iter().enumerate() {
            let mut lanes = [0.0f32; 16];
            for (dst, &v) in lanes.chunks_exact_mut(4).zip(patch) {
                vst1q_f32(dst.as_mut_ptr(), v);
            }
            y[j * rows + i] = lanes.iter().sum();
        }
    }
}

fn project_patches(w: &[f32], x: &[f32], cols: usize, rows: usize) -> Vec<f32> {
    assert!(cols % 16 == 0 && x.len() % cols == 0);
    assert_eq!(w.len(), rows * cols);
    #[cfg(target_arch = "x86_64")]
    let tiled = std::is_x86_feature_detected!("avx2");
    #[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
    let tiled = std::arch::is_aarch64_feature_detected!("neon");
    let mut output = vec![0.0; x.len() / cols * rows];
    output
        .par_chunks_mut(rows * 8)
        .zip(x.par_chunks(cols * 8))
        .for_each(|(dst, src)| {
            #[cfg(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", feature = "arm-dot-canary")
            ))]
            if tiled {
                let groups = src.len() / (4 * cols);
                // Feed both groups while each weight tile is still in cache.
                // The output stride remains the full matrix row count.
                let tile_rows = 16;
                for (tile, weights) in w.chunks(tile_rows * cols).enumerate() {
                    for group in 0..groups {
                        // SAFETY: only complete groups, with 16-float-aligned
                        // lengths; all loads/stores permit unaligned addresses.
                        unsafe {
                            project_four(
                                weights,
                                &src[group * 4 * cols..],
                                &mut dst[group * 4 * rows + tile * tile_rows..],
                                cols,
                                rows,
                            )
                        };
                    }
                }
                if groups * 4 * cols == src.len() {
                    return;
                }
                return project_scalar(
                    w,
                    &src[groups * 4 * cols..],
                    &mut dst[groups * 4 * rows..],
                    cols,
                    rows,
                );
            }
            project_scalar(w, src, dst, cols, rows);
        });
    output
}

fn project_scalar(w: &[f32], x: &[f32], y: &mut [f32], cols: usize, rows: usize) {
    for (i, weights) in w.chunks_exact(cols).enumerate() {
        for (row, input) in y.chunks_exact_mut(rows).zip(x.chunks_exact(cols)) {
            row[i] = dot(weights, input);
        }
    }
}

fn linear(root: &Path, name: &str, x: &[f32], cols: usize, rows: usize) -> Result<Vec<f32>, Error> {
    let matrix = weight(root, name, &[rows, cols])?;
    let w = matrix.bf16_values(name)?;
    Ok(project_patches(w, x, cols, rows))
}

fn spatial_rope(q: &mut [f32], k: &mut [f32], cols: usize) {
    for (i, (query, key)) in q
        .chunks_exact_mut(WIDTH)
        .zip(k.chunks_exact_mut(WIDTH))
        .enumerate()
    {
        for (axis, pos) in [i % cols, i / cols].into_iter().enumerate() {
            for j in 0..16 {
                let (sin, cos) = (pos as f32 * 100f32.powf(-(j as f32) / 16.0)).sin_cos();
                let a = axis * 32 + j;
                for h in query
                    .chunks_exact_mut(HEAD)
                    .chain(key.chunks_exact_mut(HEAD))
                {
                    let (x, y) = (h[a], h[a + 16]);
                    h[a] = x * cos - y * sin;
                    h[a + 16] = x * sin + y * cos;
                }
            }
        }
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    const TILE: usize = 4;
    let keys = k.len() / WIDTH;
    let mut out = vec![0.0; q.len()];
    out.par_chunks_mut(TILE * WIDTH)
        .zip(q.par_chunks(TILE * WIDTH))
        .for_each_init(
            || vec![0.0; TILE * keys],
            |scratch, (dst, queries)| {
                let scores = &mut scratch[..queries.len() / WIDTH * keys];
                for start in (0..WIDTH).step_by(HEAD) {
                    let head = start..start + HEAD;
                    for (i, key) in k.chunks_exact(WIDTH).enumerate() {
                        for (row, query) in scores
                            .chunks_exact_mut(keys)
                            .zip(queries.chunks_exact(WIDTH))
                        {
                            row[i] = dot(&query[head.clone()], &key[head.clone()]);
                        }
                    }
                    // Gemma vision uses bidirectional attention with unit logit scale.
                    for row in scores.chunks_exact_mut(keys) {
                        softmax_inplace(row);
                    }
                    for (i, value) in v.chunks_exact(WIDTH).enumerate() {
                        for (row, result) in
                            scores.chunks_exact(keys).zip(dst.chunks_exact_mut(WIDTH))
                        {
                            let p = row[i];
                            for j in head.clone() {
                                result[j] += p * value[j];
                            }
                        }
                    }
                }
            },
        );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_patch_projection_is_exact_for_full_groups_and_tails() {
        for cols in [16, WIDTH, 3072] {
            let rows = 37;
            let w: Vec<_> = (0..cols * rows)
                .map(|i| ((i * 19 % 79) as f32 - 40.0) / 17.0)
                .collect();
            let x: Vec<_> = (0..cols * 16)
                .map(|i| ((i * 7 % 83) as f32 - 42.0) / 23.0)
                .collect();
            for n in [1, 3, 4, 7, 8, 9, 14, 16] {
                let x = &x[..cols * n];
                let mut reference = vec![0.0; rows * n];
                project_scalar(&w, x, &mut reference, cols, rows);
                assert_eq!(project_patches(&w, x, cols, rows), reference);
            }
        }
    }

    #[test]
    fn tiled_attention_matches_independent_queries_including_tail() {
        let data = |stride| {
            (0..9 * WIDTH)
                .map(|i| ((i * stride % 79) as f32 - 39.0) / 67.0)
                .collect::<Vec<_>>()
        };
        let (q, k, v) = (data(7), data(13), data(23));
        let mut reference = vec![0.0; q.len()];
        for (dst, query) in reference.chunks_exact_mut(WIDTH).zip(q.chunks_exact(WIDTH)) {
            for start in (0..WIDTH).step_by(HEAD) {
                let head = start..start + HEAD;
                let mut scores: Vec<_> = k
                    .chunks_exact(WIDTH)
                    .map(|key| dot(&query[head.clone()], &key[head.clone()]))
                    .collect();
                softmax_inplace(&mut scores);
                for (p, value) in scores.iter().zip(v.chunks_exact(WIDTH)) {
                    for j in head.clone() {
                        dst[j] += p * value[j];
                    }
                }
            }
        }
        assert_eq!(attention(&q, &k, &v), reference);
    }

    #[test]
    fn image_grid_and_placeholder_count_must_match() {
        let bytes = vec![0u8; 96 * 48 * 3];
        let img = Gemma4Image::from_rgb8(&bytes, 96, 48).unwrap();
        assert_eq!(img.token_count(), 2);
        assert!(img
            .validate_prompt(&[2, 255999, IMAGE_ID, IMAGE_ID, 258882, 105])
            .is_ok());
        assert!(img.validate_prompt(&[2, 255999, IMAGE_ID, 258882]).is_err());
        assert!(img
            .validate_prompt(&[255999, IMAGE_ID, IMAGE_ID, 258882, IMAGE_ID])
            .is_err());
        assert!(Gemma4Image::from_rgb8(&bytes, 48, 48).is_err());
        assert!(Gemma4Image::from_rgb8(&bytes, usize::MAX, 48).is_err());
    }

    #[test]
    fn patch_order_is_rgb_then_x_then_y() {
        let mut bytes = vec![0u8; 48 * 48 * 3];
        bytes[16 * 3 + 1] = 255;
        bytes[16 * 48 * 3 + 2] = 255;
        let values = Gemma4Image::from_rgb8(&bytes, 48, 48).unwrap().patches();
        assert_eq!(&values[WIDTH..WIDTH + 3], &[-1.0, 1.0, -1.0]);
        assert_eq!(&values[3 * WIDTH..3 * WIDTH + 3], &[-1.0, -1.0, 1.0]);
    }
}
