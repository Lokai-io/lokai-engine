use rayon::prelude::*;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GqaGeometry {
    pub query_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuAttentionSchedule {
    Serial,
    ParallelHeads,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CpuAttentionError {
    InvalidGeometry,
    SizeOverflow,
    InvalidVisibility,
    LengthMismatch { field: &'static str, expected: usize, actual: usize },
}

impl fmt::Display for CpuAttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => write!(f, "cpu_attention_invalid_geometry"),
            Self::SizeOverflow => write!(f, "cpu_attention_size_overflow"),
            Self::InvalidVisibility => write!(f, "cpu_attention_invalid_visibility"),
            Self::LengthMismatch { field, expected, actual } => {
                write!(f, "cpu_attention_length:{field}:expected={expected}:actual={actual}")
            }
        }
    }
}

impl std::error::Error for CpuAttentionError {}

/// Computes one causal query row against token-major K/V storage. Parallelism
/// is between independent heads, inside the caller's Rayon pool; lane/row sums
/// and softmax retain their serial order. Visibility excludes future KV rows.
pub fn causal_gqa_visible_rows(
    geometry: GqaGeometry,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    cache_rows: usize,
    visible_rows: usize,
    schedule: CpuAttentionSchedule,
) -> Result<Vec<f32>, CpuAttentionError> {
    let GqaGeometry { query_heads, key_value_heads, head_dim } = geometry;
    if query_heads == 0 || key_value_heads == 0 || head_dim == 0
        || query_heads % key_value_heads != 0
    {
        return Err(CpuAttentionError::InvalidGeometry);
    }
    let query_width = query_heads.checked_mul(head_dim).ok_or(CpuAttentionError::SizeOverflow)?;
    let kv_width = key_value_heads.checked_mul(head_dim).ok_or(CpuAttentionError::SizeOverflow)?;
    let cache_values = cache_rows.checked_mul(kv_width).ok_or(CpuAttentionError::SizeOverflow)?;
    for (field, actual, expected) in [
        ("query", query.len(), query_width),
        ("keys", keys.len(), cache_values),
        ("values", values.len(), cache_values),
    ] {
        if actual != expected {
            return Err(CpuAttentionError::LengthMismatch { field, expected, actual });
        }
    }
    if visible_rows == 0 || visible_rows > cache_rows {
        return Err(CpuAttentionError::InvalidVisibility);
    }
    let repeats = query_heads / key_value_heads;
    #[cfg(feature = "grouped-heads-canary")]
    if repeats == 4 && schedule == CpuAttentionSchedule::ParallelHeads {
        #[cfg(feature = "tiled-gqa-decode")]
        if head_dim == 128 {
            return Ok(tiled_decode(query, keys, values, kv_width, visible_rows));
        }
        return Ok(grouped_four(geometry, query, keys, values, visible_rows - 1, visible_rows));
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; query_width];
    let compute_head = |head: usize, target: &mut [f32], scores: &mut [f32]| {
        let kv_head = head / repeats;
        let query_start = head * head_dim;
        for row in 0..visible_rows {
            let key_start = row * kv_width + kv_head * head_dim;
            let mut dot = 0.0f32;
            for lane in 0..head_dim {
                dot += query[query_start + lane] * keys[key_start + lane];
            }
            scores[row] = dot * scale;
        }
        softmax_in_place(scores);
        for row in 0..visible_rows {
            let value_start = row * kv_width + kv_head * head_dim;
            for lane in 0..head_dim {
                target[lane] += scores[row] * values[value_start + lane];
            }
        }
    };
    match schedule {
        CpuAttentionSchedule::Serial => {
            let mut scores = vec![0.0f32; visible_rows];
            for (head, target) in output.chunks_mut(head_dim).enumerate() {
                compute_head(head, target, &mut scores);
            }
        }
        CpuAttentionSchedule::ParallelHeads => {
            output.par_chunks_mut(head_dim).enumerate()
                .for_each_init(|| vec![0.0f32; visible_rows], |scores, (head, target)| {
                    compute_head(head, target, scores);
                });
        }
    }
    Ok(output)
}

fn softmax_in_place(values: &mut [f32]) {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        sum += *value;
    }
    if sum > 0.0 {
        for value in values { *value /= sum; }
    }
}

// Four query heads share one K/V head. Interleave independent rows rather
// than splitting a dot across lanes: each sum still visits lanes in order.
#[cfg(feature = "tiled-gqa-decode")]
fn tiled_decode(
    query: &[f32], keys: &[f32], values: &[f32], pitch: usize, visible: usize,
) -> Vec<f32> {
    const DIM: usize = 128;
    const ROWS: usize = 8;
    let scale = 1.0 / (DIM as f32).sqrt();
    let mut output = vec![0.0; query.len()];
    output.par_chunks_exact_mut(4 * DIM).enumerate().for_each_init(
        || [(); 4].map(|_| vec![0.0; visible]),
        |scores, (group, out)| {
            let base = group * 4 * DIM;
            let q: [[f32; 4]; DIM] = std::array::from_fn(|i| {
                std::array::from_fn(|h| query[base + h * DIM + i])
            });
            let keys = &keys[group * DIM..];
            let values = &values[group * DIM..];
            let full = visible / ROWS * ROWS;
            for row in (0..full).step_by(ROWS) {
                let tile: [&[f32]; ROWS] = std::array::from_fn(|j| &keys[(row + j) * pitch..][..DIM]);
                let mut sums = [[0.0; 4]; ROWS];
                for i in 0..DIM {
                    for j in 0..ROWS {
                        for h in 0..4 {
                            sums[j][h] += q[i][h] * tile[j][i];
                        }
                    }
                }
                for j in 0..ROWS {
                    for h in 0..4 {
                        scores[h][row + j] = sums[j][h] * scale;
                    }
                }
            }
            for row in full..visible {
                let mut sums = [0.0; 4];
                for (x, &k) in q.iter().zip(&keys[row * pitch..][..DIM]) {
                    for h in 0..4 {
                        sums[h] += x[h] * k;
                    }
                }
                for h in 0..4 {
                    scores[h][row] = sums[h] * scale;
                }
            }
            for head in scores.iter_mut() {
                softmax_in_place(head);
            }
            for row in 0..visible {
                let v = &values[row * pitch..][..DIM];
                for (head, target) in out.chunks_exact_mut(DIM).enumerate() {
                    let weight = scores[head][row];
                    for i in 0..DIM {
                        target[i] += weight * v[i];
                    }
                }
            }
        },
    );
    output
}

/// Execute four independent, ordered reductions against the same K/V rows.
/// Each output group belongs to one query row and one KV head. All extents
/// and causal bounds have already been checked by the public entry points.
#[cfg(feature = "grouped-heads-canary")]
fn grouped_four(
    geometry: GqaGeometry, query: &[f32], keys: &[f32], values: &[f32],
    start_position: usize, visible_end: usize,
) -> Vec<f32> {
    let dim = geometry.head_dim;
    let width = geometry.key_value_heads * dim;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut output = vec![0.0; query.len()];
    output.par_chunks_exact_mut(4 * dim).enumerate().for_each_init(
        || [(); 4].map(|_| vec![0.0f32; visible_end]),
        |scores, (index, target)| {
            let visible = start_position + index / geometry.key_value_heads + 1;
            let offset = (index % geometry.key_value_heads) * dim;
            let base = index * 4 * dim;
            let q = &query[base..base + 4 * dim];
            for row in 0..visible {
                let at = row * width + offset;
                let key = &keys[at..at + dim];
                let mut sums = [0.0f32; 4];
                for (lane, &k) in key.iter().enumerate() {
                    sums[0] += q[lane] * k;
                    sums[1] += q[dim + lane] * k;
                    sums[2] += q[2 * dim + lane] * k;
                    sums[3] += q[3 * dim + lane] * k;
                }
                for head in 0..4 {
                    scores[head][row] = sums[head] * scale;
                }
            }
            for head in scores.iter_mut() {
                softmax_in_place(&mut head[..visible]);
            }
            let (a, rest) = target.split_at_mut(dim);
            let (b, rest) = rest.split_at_mut(dim);
            let (c, d) = rest.split_at_mut(dim);
            for row in 0..visible {
                let at = row * width + offset;
                let value = &values[at..at + dim];
                let [sa, sb, sc, sd] = std::array::from_fn(|h| scores[h][row]);
                for lane in 0..dim {
                    let v = value[lane];
                    a[lane] += sa * v;
                    b[lane] += sb * v;
                    c[lane] += sc * v;
                    d[lane] += sd * v;
                }
            }
        },
    );
    output
}

// One KV head supplies four heads in each of two consecutive queries. Vector
// lanes are independent dot products; no horizontal reductions or reassociation.
#[cfg(feature = "paired-gqa-prefill")]
mod paired {
    use super::*;

    const DIM: usize = 128;
    const GROUP: usize = 4 * DIM;

    #[inline(always)]
    fn pair(
        query: [&[f32]; 2],
        mut out: [&mut [f32]; 2],
        keys: &[f32],
        values: &[f32],
        kv_width: usize,
        common: usize,
        scores: &mut [Vec<f32>; 8],
    ) {
        let scale = 1.0 / (DIM as f32).sqrt();
        let q: [[f32; 8]; DIM] = std::array::from_fn(|i| {
            std::array::from_fn(|h| query[h / 4][h % 4 * DIM + i])
        });
        for r in 0..common {
            let key = &keys[r * kv_width..][..DIM];
            let mut sums = [0.0; 8];
            for i in 0..DIM {
                for h in 0..8 {
                    sums[h] += q[i][h] * key[i];
                }
            }
            for h in 0..8 {
                scores[h][r] = sums[h] * scale;
            }
        }
        // The later query sees one extra row; never mix it into the first.
        let key = &keys[common * kv_width..][..DIM];
        for h in 4..8 {
            let mut sum = 0.0;
            for i in 0..DIM {
                sum += q[i][h] * key[i];
            }
            scores[h][common] = sum * scale;
        }
        for (h, row) in scores.iter_mut().enumerate() {
            softmax_in_place(&mut row[..common + h / 4]);
        }
        let [first, second] = &mut out;
        let mut lanes = first.chunks_exact_mut(DIM).chain(second.chunks_exact_mut(DIM));
        let heads: [&mut [f32]; 8] = std::array::from_fn(|_| lanes.next().unwrap());
        for r in 0..common {
            let value = &values[r * kv_width..][..DIM];
            for h in 0..8 {
                let weight = scores[h][r];
                let target = &mut heads[h][..DIM];
                for i in 0..DIM {
                    target[i] += weight * value[i];
                }
            }
        }
        let value = &values[common * kv_width..][..DIM];
        for h in 4..8 {
            for i in 0..DIM {
                heads[h][i] += scores[h][common] * value[i];
            }
        }
    }

    pub(super) fn prompt(
        geometry: GqaGeometry, query: &[f32], keys: &[f32], values: &[f32],
        start: usize, end: usize,
    ) -> Vec<f32> {
        let width = geometry.query_heads * DIM;
        let kv_width = geometry.key_value_heads * DIM;
        let n = query.len() / (2 * width) * (2 * width);
        let mut result = vec![0.0; n];
        result.par_chunks_exact_mut(2 * width).enumerate().for_each_init(
            || [(); 8].map(|_| vec![0.0f32; end]),
            |scores, (r, dst)| {
                let base = r * 2 * width;
                let (left, right) = dst.split_at_mut(width);
                for head in 0..geometry.key_value_heads {
                    let at = head * GROUP;
                    let kv = head * DIM;
                    pair(
                        [&query[base + at..][..GROUP], &query[base + width + at..][..GROUP]],
                        [&mut left[at..][..GROUP], &mut right[at..][..GROUP]],
                        &keys[kv..], &values[kv..], kv_width, start + 2 * r + 1, scores,
                    );
                }
            },
        );
        if n < query.len() {
            result.extend(grouped_four(geometry, &query[n..], keys, values, end - 1, end));
        }
        result
    }
}

// Consecutive keys share a vector lane tile. Each lane accumulates the
// dimensions in their original order, and values stay row-major.
#[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
#[inline(always)]
fn across_keys<const H: usize>(
    query: &[f32], keys: &[f32], values: &[f32], common: usize,
    scores: &mut [Vec<f32>; H], out: &mut [f32],
) {
    let scale = 1.0 / (128.0f32).sqrt();
    debug_assert!(matches!(H, 2 | 4 | 8));
    let recent = common + usize::from(H == 8);
    for (idx, tile) in keys.chunks_exact(1024).take(recent.div_ceil(8)).enumerate() {
        let mut sums = [[0.0f32; 8]; H];
        for (i, row) in tile.chunks_exact(8).enumerate() {
            for h in 0..H {
                let x = query[h * 128 + i];
                for j in 0..8 { sums[h][j] += row[j] * x; }
            }
        }
        for h in 0..H {
            let dst = &mut scores[h][idx * 8..][..8];
            for j in 0..8 { dst[j] = sums[h][j] * scale; }
        }
    }
    for (h, s) in scores.iter_mut().enumerate() {
        softmax_in_place(&mut s[..common + h / 4]);
    }
    // Hold two dimension vectors per head while consuming a small L1 block.
    // Each output lane still visits cache rows in their original order.
    for (tile, rows) in values[..common * 128].chunks(32 * 128).enumerate() {
        for offset in (0..128).step_by(16) {
            for base in (0..H).step_by(H.min(4)) {
                let mut sums = [[0.0f32; 16]; 4];
                for h in 0..H.min(4) {
                    let dst = (base + h) * 128 + offset;
                    sums[h].copy_from_slice(&out[dst..][..16]);
                }
                for (r, v) in rows.chunks_exact(128).enumerate() {
                    let x = &v[offset..][..16];
                    for h in 0..H.min(4) {
                        let w = scores[base + h][32 * tile + r];
                        for j in 0..16 { sums[h][j] += w * x[j]; }
                    }
                }
                for h in 0..H.min(4) {
                    let dst = (base + h) * 128 + offset;
                    out[dst..][..16].copy_from_slice(&sums[h]);
                }
            }
        }
    }
    if H == 8 {
        let v = &values[common * 128..][..128];
        for h in 4..8 {
            let target = &mut out[h * 128..][..128];
            let weight = scores[h][common];
            for i in 0..128 { target[i] += weight * v[i]; }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
#[target_feature(enable = "avx2")]
unsafe fn across_keys_avx2<const H: usize>(
    query: &[f32], keys: &[f32], values: &[f32], common: usize,
    scores: &mut [Vec<f32>; H], out: &mut [f32],
) {
    across_keys::<H>(query, keys, values, common, scores, out)
}

#[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
fn blocked<const H: usize>(
    query: &[f32], keys: &[f32], values: &[f32], common: usize,
    scores: &mut [Vec<f32>; H], out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { across_keys_avx2::<H>(query, keys, values, common, scores, out) };
    }
    across_keys::<H>(query, keys, values, common, scores, out)
}

/// Contiguous K and V stores per head, shared by four 128-wide query heads.
/// Keys are [tile][dimension][8 rows], values are [row][dimension].
/// Only the visible prefix participates in softmax, including after truncation.
#[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
#[derive(Default, Debug)]
pub struct HeadRows {
    data: Vec<[Vec<f32>; 2]>,
    rows: usize,
}

#[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
impl HeadRows {
    pub fn rows(&self) -> usize { self.rows }
    pub fn heads(&self) -> usize { self.data.len() }

    /// Per-job query heads for one row in the current worker pool. Preserve
    /// KV reuse unless there are enough workers for two jobs per KV head.
    pub fn single_row_group(&self) -> usize {
        if self.heads() > 0 && self.heads() <= rayon::current_num_threads() / 2 {
            2
        } else {
            4
        }
    }

    fn single_row<const GROUP: usize>(
        &self, query: &[f32], end: usize, padded: usize, output: &mut [f32],
    ) {
        output.par_chunks_exact_mut(128 * GROUP).enumerate().for_each_init(
            || [(); GROUP].map(|_| vec![0.0; padded]),
            |scores, (job, out)| {
                let [k, v] = &self.data[job * GROUP / 4];
                let offset = job * GROUP * 128;
                blocked(&query[offset..][..128 * GROUP], k, v, end, scores, out);
            });
    }

    pub fn truncate(&mut self, rows: usize) {
        self.rows = self.rows.min(rows);
        for pair in &mut self.data {
            pair[0].truncate(self.rows.div_ceil(8) * 1024);
            pair[1].truncate(self.rows * 128);
        }
    }

    pub fn append(&mut self, heads: usize, keys: &[f32], values: &[f32]) -> Result<(), CpuAttentionError> {
        let width = heads.checked_mul(128).ok_or(CpuAttentionError::SizeOverflow)?;
        if heads == 0 || (self.heads() != 0 && self.heads() != heads) || keys.is_empty()
            || keys.len() % width != 0 || keys.len() != values.len()
        {
            return Err(CpuAttentionError::InvalidGeometry);
        }
        let end = self.rows.checked_add(keys.len() / width).ok_or(CpuAttentionError::SizeOverflow)?;
        let len = end.div_ceil(8).checked_mul(1024).ok_or(CpuAttentionError::SizeOverflow)?;
        len.checked_mul(heads).ok_or(CpuAttentionError::SizeOverflow)?;
        if self.data.is_empty() { self.data.resize_with(heads, Default::default); }
        let extra = keys.len() / heads;
        for (i, [k, v]) in self.data.iter_mut().enumerate() {
            k.resize(len, 0.0);
            v.reserve(extra);
            let at = i * 128;
            for (r, (key, value)) in keys.chunks_exact(width).zip(values.chunks_exact(width)).enumerate() {
                let pos = self.rows + r;
                let tile = &mut k[pos / 8 * 1024..][..1024];
                for (col, x) in tile.chunks_exact_mut(8).zip(&key[at..at + 128]) {
                    col[pos % 8] = *x;
                }
                v.extend_from_slice(&value[at..at + 128]);
            }
        }
        self.rows = end;
        Ok(())
    }

    /// Reconstruct token-major rows for offline verification, not for attention.
    pub fn copy_rows(&self) -> [Vec<f32>; 2] {
        std::array::from_fn(|kv| {
            let mut result = Vec::with_capacity(self.rows * self.heads() * 128);
            for r in 0..self.rows {
                for pair in &self.data {
                    if kv == 0 {
                        result.extend(pair[0][r / 8 * 1024..][..1024].chunks_exact(8).map(|x| x[r % 8]));
                    } else {
                        result.extend_from_slice(&pair[kv][r * 128..(r + 1) * 128]);
                    }
                }
            }
            result
        })
    }

    pub fn attention(&self, query: &[f32], start: usize) -> Result<Vec<f32>, CpuAttentionError> {
        let width = self.heads().checked_mul(512).ok_or(CpuAttentionError::SizeOverflow)?;
        if width == 0 || query.is_empty() || query.len() % width != 0 {
            return Err(CpuAttentionError::InvalidGeometry);
        }
        let n = query.len() / width;
        let end = start.checked_add(n).ok_or(CpuAttentionError::SizeOverflow)?;
        if end > self.rows { return Err(CpuAttentionError::InvalidVisibility); }
        let mut result = vec![0.0; query.len()];
        let (pairs, tail) = result.split_at_mut(n / 2 * 2 * width);
        let padded = end.div_ceil(8) * 8;
        if !pairs.is_empty() {
            pairs.par_chunks_exact_mut(2 * width).enumerate().for_each_init(
                || [(); 8].map(|_| vec![0.0; padded]),
                |scores, (r, dst)| {
                    let base = r * 2 * width;
                    let (left, right) = dst.split_at_mut(width);
                    for (h, [k, v]) in self.data.iter().enumerate() {
                        let at = h * 512;
                        let mut q = [0.0; 1024];
                        q[..512].copy_from_slice(&query[base + at..][..512]);
                        q[512..].copy_from_slice(&query[base + width + at..][..512]);
                        let mut pair = [0.0; 1024];
                        blocked(&q, k, v, start + 2 * r + 1, scores, &mut pair);
                        left[at..][..512].copy_from_slice(&pair[..512]);
                        right[at..][..512].copy_from_slice(&pair[512..]);
                    }
                });
        }
        if !tail.is_empty() {
            let base = (n - 1) * width;
            if self.single_row_group() == 2 {
                self.single_row::<2>(&query[base..], end, padded, tail);
            } else {
                self.single_row::<4>(&query[base..], end, padded, tail);
            }
        }
        Ok(result)
    }
}

/// Prompt attention is one pool operation across independent query rows and
/// heads, rather than a separate parallel dispatch for every query row.
pub fn causal_gqa_prompt_rows(
    geometry: GqaGeometry, query: &[f32], keys: &[f32], values: &[f32],
    cache_rows: usize, start_position: usize, query_rows: usize,
) -> Result<Vec<f32>, CpuAttentionError> {
    let GqaGeometry { query_heads, key_value_heads, head_dim } = geometry;
    if query_heads == 0 || key_value_heads == 0 || head_dim == 0 || query_heads % key_value_heads != 0 {
        return Err(CpuAttentionError::InvalidGeometry);
    }
    let width = query_heads.checked_mul(head_dim).ok_or(CpuAttentionError::SizeOverflow)?;
    let kv_width = key_value_heads.checked_mul(head_dim).ok_or(CpuAttentionError::SizeOverflow)?;
    let output_values = query_rows.checked_mul(width).ok_or(CpuAttentionError::SizeOverflow)?;
    let kv_values = cache_rows.checked_mul(kv_width).ok_or(CpuAttentionError::SizeOverflow)?;
    let visible_end = start_position.checked_add(query_rows).ok_or(CpuAttentionError::SizeOverflow)?;
    if query_rows == 0 || visible_end > cache_rows { return Err(CpuAttentionError::InvalidVisibility); }
    for (field, actual, expected) in [("query", query.len(), output_values), ("keys", keys.len(), kv_values), ("values", values.len(), kv_values)] {
        if actual != expected { return Err(CpuAttentionError::LengthMismatch { field, actual, expected }); }
    }
    let repeats = query_heads / key_value_heads;
    #[cfg(feature = "paired-gqa-prefill")]
    if repeats == 4 && head_dim == 128 && query_rows >= 2 {
        return Ok(paired::prompt(geometry, query, keys, values, start_position, visible_end));
    }
    #[cfg(feature = "grouped-heads-canary")]
    if repeats == 4 {
        return Ok(grouped_four(geometry, query, keys, values, start_position, visible_end));
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; output_values];
    output.par_chunks_mut(head_dim).enumerate().for_each_init(
        || vec![0.0f32; visible_end],
        |scores, (index, target)| {
            let query_row = index / query_heads;
            let head = index % query_heads;
            let kv_head = head / repeats;
            let query_start = query_row * width + head * head_dim;
            let visible = start_position + query_row + 1;
            let scores = &mut scores[..visible];
            for row in 0..visible {
                let start = row * kv_width + kv_head * head_dim;
                let mut dot = 0.0f32;
                for lane in 0..head_dim { dot += query[query_start + lane] * keys[start + lane]; }
                scores[row] = dot * scale;
            }
            softmax_in_place(scores);
            for row in 0..visible {
                let start = row * kv_width + kv_head * head_dim;
                for lane in 0..head_dim { target[lane] += scores[row] * values[start + lane]; }
            }
        },
    );
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "tiled-gqa-decode")]
    fn tiled_decode_is_bit_exact_through_each_tail_and_excludes_future_rows() {
        for heads in [1, 3, 8] {
            let g = GqaGeometry { query_heads: heads * 4, key_value_heads: heads, head_dim: 128 };
            let width = heads * g.head_dim;
            let data = |n: usize, p: usize| {
                (0..n).map(|i| ((i * p % 127) as f32 - 61.5) / 43.0).collect::<Vec<_>>()
            };
            let query = data(4 * width, 13);
            for visible in (1..=17).chain([193, 841, 1712]) {
                let mut keys = data(width * visible, 23);
                let mut values = data(width * visible, 31);
                let cache = visible + 1;
                keys.resize(cache * width, f32::NAN);
                values.resize(cache * width, f32::NAN);
                let run = |plan| causal_gqa_visible_rows(g, &query, &keys, &values, cache, visible, plan).unwrap();
                let reference = run(CpuAttentionSchedule::Serial);
                let tiled = run(CpuAttentionSchedule::ParallelHeads);
                assert!(reference.iter().all(|v| v.is_finite()));
                assert_eq!(bits(&tiled), bits(&reference), "heads {heads}, visible {visible}");
            }
        }
    }

    #[test]
    fn group_four_exact_on_retained_mobile_geometry() {
        let g = GqaGeometry { query_heads: 32, key_value_heads: 8, head_dim: 128 };
        let build = |n: usize| (0..n).map(|i| ((i * 11 % 53) as f32 - 27.0) / 19.0).collect::<Vec<_>>();
        let query = build(4096 * 3);
        let mut keys = build(1024 * 196);
        let mut values = build(1024 * 196);
        keys[195 * 1024..].fill(f32::NAN);
        values[195 * 1024..].fill(f32::NAN);
        let prompt = causal_gqa_prompt_rows(g, &query, &keys, &values, 196, 192, 3).unwrap();
        for (i, q) in query.chunks_exact(4096).enumerate() {
            let serial = causal_gqa_visible_rows(g, q, &keys, &values, 196, 193+i, CpuAttentionSchedule::Serial).unwrap();
            let step = causal_gqa_visible_rows(g, q, &keys, &values, 196, 193+i, CpuAttentionSchedule::ParallelHeads).unwrap();
            assert!(serial.iter().all(|v| v.is_finite()));
            assert_eq!(bits(&serial), bits(&step));
            assert_eq!(bits(&serial), bits(&prompt[i*4096..(i+1)*4096]));
        }
    }

    #[cfg(feature = "paired-gqa-prefill")]
    #[test]
    fn adjacent_rows_keep_each_causal_boundary_and_match_ordered_heads() {
        for kv in [1, 3, 8] {
            let geom = GqaGeometry { query_heads: 4 * kv, key_value_heads: kv, head_dim: 128 };
            let width = geom.query_heads * geom.head_dim;
            let stride = kv * geom.head_dim;
            let build = |n: usize, m: usize| (0..n)
                .map(|i| ((i * m % 443) as f32 - 215.0) / 173.0)
                .collect::<Vec<_>>();
            for (prefix, n) in [(0, 2), (5, 7), (61, 8), (128, 17)] {
                let rows = prefix + n + 1;
                let q = build(n * width, 61);
                let mut keys = build(stride * rows, 97);
                let mut values = build(stride * rows, 29);
                keys[(rows - 1) * stride..].fill(f32::NAN);
                values[(rows - 1) * stride..].fill(f32::NAN);
                let serial = q.chunks_exact(width).enumerate().flat_map(|(r, query)| {
                    causal_gqa_visible_rows(geom, query, &keys, &values, rows, prefix + r + 1,
                        CpuAttentionSchedule::Serial).unwrap()
                }).collect::<Vec<_>>();
                let actual = causal_gqa_prompt_rows(geom, &q, &keys, &values, rows, prefix, n).unwrap();
                assert_eq!(bits(&serial), bits(&actual));
                if n == 2 {
                    values[stride..].fill(f32::NAN);
                    let changed = causal_gqa_prompt_rows(geom, &q, &keys, &values, rows, prefix, n).unwrap();
                    assert_eq!(bits(&serial[..width]), bits(&changed[..width]));
                }
            }
        }
    }

    #[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
    #[test]
    fn key_tiles_ignore_future_and_discarded_rows_at_every_offset() {
        let geometry = GqaGeometry { query_heads: 4, key_value_heads: 1, head_dim: 128 };
        let q = (0..1024).map(|i| (i % 67) as f32 / 37.0 - 1.0).collect::<Vec<_>>();
        for n in (2..=17).chain(31..=34).chain(63..=66) {
            let mut cache = HeadRows::default();
            let mut k = vec![f32::NAN; (n + 7) * 128];
            let mut v = k.clone();
            for i in 0..n * 128 {
                k[i] = (i % 149) as f32 / 43.0 - 1.0;
                v[i] = (i % 179) as f32 / 79.0;
            }
            cache.append(1, &k, &v).unwrap();
            let expected = causal_gqa_prompt_rows(geometry, &q, &k, &v, n + 7, n - 2, 2).unwrap();
            assert!(expected.iter().all(|x| x.is_finite()));
            assert_eq!(bits(&cache.attention(&q, n - 2).unwrap()), bits(&expected));
            cache.truncate(n);
            assert_eq!(bits(&cache.attention(&q[512..], n - 1).unwrap()), bits(&expected[512..]));
            assert_eq!(cache.data[0][0].len(), n.div_ceil(8) * 1024);
            assert_eq!(cache.data[0][1].len(), n * 128);
            assert!(cache.attention(&q, n - 1).is_err());
            assert!(cache.attention(&q, usize::MAX).is_err());
        }
    }

    #[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
    #[test]
    fn head_jobs_follow_the_callers_pool_and_match_serial() {
        let g = GqaGeometry { query_heads: 12, key_value_heads: 3, head_dim: 128 };
        let data = |n: usize, m: usize| (0..n)
            .map(|i| ((i * m % 149) as f32 - 73.0) / 43.0).collect::<Vec<_>>();
        let mut cache = HeadRows::default();
        let mut k = data(384 * 69, 11);
        let mut v = data(384 * 69, 31);
        k[65 * 384..].fill(f32::NAN);
        v[65 * 384..].fill(f32::NAN);
        cache.append(3, &k, &v).unwrap();
        let q = data(1536 * 3, 17);
        let expected = q.chunks_exact(1536).enumerate().flat_map(|(i, row)| {
            causal_gqa_visible_rows(g, row, &k, &v, 69, 63 + i, CpuAttentionSchedule::Serial).unwrap()
        }).collect::<Vec<_>>();
        assert!(expected.iter().all(|v| v.is_finite()));
        for (threads, group) in [(1, 4), (5, 4), (6, 2), (7, 2)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                assert_eq!(cache.single_row_group(), group);
                assert_eq!(bits(&cache.attention(&q, 62).unwrap()), bits(&expected));
                assert_eq!(bits(&cache.attention(&q[3072..], 64).unwrap()), bits(&expected[3072..]));
            });
        }
    }

    #[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
    #[test]
    fn compact_cache_rollback_and_odd_rows_match_serial() {
        let mut cache = HeadRows::default();
        assert!(cache.append(0, &[], &[]).is_err());
        for (start, n) in [(0usize, 41usize), (41, 2), (43, 1), (5, 11), (4, 20), (0, 1)] {
            let geom = GqaGeometry { query_heads: 12, key_value_heads: 3, head_dim: 128 };
            let values = |size: usize, mul: usize| (0..size)
                .map(|i| ((i * mul % 113 + n) as f32 - 57.5) / 37.0).collect::<Vec<_>>();
            cache.truncate(start);
            let [mut k, mut v] = cache.copy_rows();
            let part = values(n * 384, 5);
            let value = values(n * 384, 13);
            assert!(cache.append(3, &part, &value[1..]).is_err());
            assert_eq!(cache.rows(), start);
            cache.append(3, &part, &value).unwrap();
            k.extend(part); v.extend(value);
            assert_eq!(cache.rows(), start + n);
            assert_eq!(cache.copy_rows(), [k.clone(), v.clone()]);
            let query = values(n * 1536, 29);
            let reference = query.chunks_exact(1536).enumerate().flat_map(|(r,q)| {
                causal_gqa_visible_rows(geom, q, &k, &v, start+n, start+r+1,
                    CpuAttentionSchedule::Serial).unwrap()
            }).collect::<Vec<_>>();
            assert_eq!(bits(&cache.attention(&query, start).unwrap()), bits(&reference));
            assert!(cache.attention(&query, start + 1).is_err());
            assert!(cache.attention(&query[1..], start).is_err());
            assert!(cache.append(2, &[0.0;256], &[0.0;256]).is_err());
        }
    }

    #[test]
    fn softmax_is_normalized_and_stable() {
        let mut values = vec![1000.0, 1001.0, 999.0];
        softmax_in_place(&mut values);
        assert!((values.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
        assert!(values[1] > values[0] && values[0] > values[2]);
    }

    #[test]
    fn prompt_dispatch_matches_independent_causal_rows_with_append_offsets() {
        let geometry = GqaGeometry { query_heads: 8, key_value_heads: 2, head_dim: 16 };
        for start in [0, 3, 17] {
            let rows = 19;
            let cache_rows = start + rows + 2;
            let query = (0..rows*128).map(|i| (i%31) as f32 / 31.0).collect::<Vec<_>>();
            let mut keys = (0..cache_rows*32).map(|i| (i%71) as f32 / 71.0).collect::<Vec<_>>();
            let mut values = (0..keys.len()).map(|i| (i%59) as f32 / 59.0).collect::<Vec<_>>();
            keys[(start+rows)*32..].fill(f32::NAN);
            values[(start+rows)*32..].fill(f32::NAN);
            let expected = query.chunks_exact(128).enumerate().flat_map(|(row,q)| {
                causal_gqa_visible_rows(geometry,q,&keys,&values,cache_rows,start+row+1,CpuAttentionSchedule::Serial).unwrap()
            }).collect::<Vec<_>>();
            for threads in [1,2,4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let actual = pool.install(|| causal_gqa_prompt_rows(geometry,&query,&keys,&values,cache_rows,start,rows)).unwrap();
                assert_eq!(bits(&actual),bits(&expected));
            }
        }
    }

    fn bits(values: &[f32]) -> Vec<u32> { values.iter().map(|x| x.to_bits()).collect() }

    #[test]
    fn schedules_are_bit_equal_across_pool_sizes_geometry_and_causal_prefixes() {
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for (query_heads, key_value_heads, head_dim) in [(1,1,1), (4,1,7), (6,2,16), (8,8,32), (32,8,128)] {
                let geometry = GqaGeometry { query_heads, key_value_heads, head_dim };
                let query = (0..query_heads * head_dim).map(|i| ((i * 13 % 71) as f32 - 35.0) / 31.0).collect::<Vec<_>>();
                let keys = (0..17 * key_value_heads * head_dim).map(|i| ((i * 17 % 97) as f32 - 48.0) / 43.0).collect::<Vec<_>>();
                let values = (0..keys.len()).map(|i| ((i * 7 % 59) as f32 - 29.0) / 23.0).collect::<Vec<_>>();
                for visible in [1, 2, 9, 17] {
                    let serial = causal_gqa_visible_rows(geometry, &query, &keys, &values, 17, visible, CpuAttentionSchedule::Serial).unwrap();
                    let parallel = pool.install(|| causal_gqa_visible_rows(geometry, &query, &keys, &values, 17, visible, CpuAttentionSchedule::ParallelHeads)).unwrap();
                    assert_eq!(bits(&parallel), bits(&serial), "threads={threads},geometry={geometry:?},visible={visible}");
                }
            }
        }
    }

    #[test]
    fn future_rows_cannot_change_a_causal_result() {
        let geometry = GqaGeometry { query_heads: 4, key_value_heads: 2, head_dim: 3 };
        let query = [0.25; 12];
        let mut keys = vec![1.0; 5 * 6];
        let mut values = vec![2.0; 5 * 6];
        let original = causal_gqa_visible_rows(geometry, &query, &keys, &values, 5, 2, CpuAttentionSchedule::Serial).unwrap();
        keys[12..].fill(f32::NAN);
        values[12..].fill(f32::INFINITY);
        let parallel = causal_gqa_visible_rows(geometry, &query, &keys, &values, 5, 2, CpuAttentionSchedule::ParallelHeads).unwrap();
        assert_eq!(bits(&parallel), bits(&original));
        assert_eq!(parallel, vec![2.0; 12]);
    }

    #[test]
    fn one_token_attention_returns_the_selected_kv_head_without_reduction_noise() {
        let geometry = GqaGeometry { query_heads: 4, key_value_heads: 2, head_dim: 2 };
        let actual = causal_gqa_visible_rows(geometry, &[0.0; 8], &[0.0; 4], &[1.0, 2.0, 3.0, 4.0], 1, 1, CpuAttentionSchedule::ParallelHeads).unwrap();
        assert_eq!(actual, [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn rejects_invalid_geometry_visibility_lengths_and_overflow() {
        let valid = GqaGeometry { query_heads: 2, key_value_heads: 1, head_dim: 2 };
        for geometry in [GqaGeometry { query_heads: 0, ..valid }, GqaGeometry { key_value_heads: 0, ..valid }, GqaGeometry { head_dim: 0, ..valid }, GqaGeometry { query_heads: 3, key_value_heads: 2, head_dim: 2 }] {
            assert_eq!(causal_gqa_visible_rows(geometry, &[], &[], &[], 1, 1, CpuAttentionSchedule::Serial), Err(CpuAttentionError::InvalidGeometry));
        }
        for visible in [0, 3] {
            assert_eq!(causal_gqa_visible_rows(valid, &[0.0; 4], &[0.0; 4], &[0.0; 4], 2, visible, CpuAttentionSchedule::Serial), Err(CpuAttentionError::InvalidVisibility));
        }
        assert!(matches!(causal_gqa_visible_rows(valid, &[0.0; 3], &[0.0; 4], &[0.0; 4], 2, 1, CpuAttentionSchedule::Serial), Err(CpuAttentionError::LengthMismatch { field: "query", .. })));
        assert!(matches!(causal_gqa_visible_rows(valid, &[0.0; 4], &[0.0; 3], &[0.0; 4], 2, 1, CpuAttentionSchedule::Serial), Err(CpuAttentionError::LengthMismatch { field: "keys", .. })));
        assert!(matches!(causal_gqa_visible_rows(valid, &[0.0; 4], &[0.0; 4], &[0.0; 3], 2, 1, CpuAttentionSchedule::Serial), Err(CpuAttentionError::LengthMismatch { field: "values", .. })));
        let overflow = GqaGeometry { query_heads: usize::MAX, key_value_heads: 1, head_dim: 2 };
        assert_eq!(causal_gqa_visible_rows(overflow, &[], &[], &[], 1, 1, CpuAttentionSchedule::Serial), Err(CpuAttentionError::SizeOverflow));
    }
}
