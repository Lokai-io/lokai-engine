//! Exercise the real writer, attention and reducer on a synthetic history.
//! The reference uses contiguous logical rows, not shader offsets or page math.
use super::*;

const TILE: usize = 4;
const D: usize = 128;
const HEADS: usize = 32;
const KD: usize = 8 * D;
const QD: usize = HEADS * D;
const WIDTH: usize = QD + KD * 2;

fn sample(row: usize, col: usize) -> f32 {
    if row == 1 && col >= QD {
        return 0.;
    }
    let value = (col * 31 + (col / 73) * 169 + row * 113 + (row * col % 193)) % 827;
    (value as f32 - 413.) / 512.
}

fn rotation(row: usize, i: usize) -> (f32, f32) {
    ((row as f32 + 1.) * (i as f32 + 1.) * 0.003).sin_cos()
}

fn norm(col: usize) -> f32 {
    0.5 + ((col * 53) % 39) as f32 / 48.
}

fn rotate(row: usize, col: usize, offset: usize) -> [f64; D] {
    let values = std::array::from_fn::<_, D, _>(|i| sample(row, col + i) as f64);
    let rms = (values.iter().map(|a| a * a).sum::<f64>() / D as f64 + 1e-6).sqrt();
    let x = std::array::from_fn::<_, D, _>(|i| values[i] * norm(offset + i) as f64 / rms);
    std::array::from_fn(|i| {
        let (s, c) = rotation(row, i % 64);
        x[i] * c as f64 + x[i ^ 64] * if i < 64 { -(s as f64) } else { s as f64 }
    })
}

fn stored(history: History, mut x: [f64; D]) -> [f64; D] {
    match history {
        History::PagedF16 => x
            .iter_mut()
            .for_each(|v| *v = half::f16::from_f64(*v).to_f64()),
        History::PagedQ8 => {
            let magnitude = x.iter().map(|a| a.abs()).fold(1e-20, f64::max);
            for v in &mut x {
                *v = (*v * 127. / magnitude).round() * magnitude / 127.;
            }
        }
        _ => {}
    }
    x
}

fn reference(history: History, rows: &[usize], head: usize) -> [f64; D] {
    let kh = (head / 4) * D;
    let query = rotate(*rows.last().unwrap(), head * D, 0);
    let mut scores = Vec::new();
    let mut values = Vec::new();
    for (index, &row) in rows.iter().enumerate() {
        let format = match history {
            History::RecentF16 if index / 128 + 1 >= (rows.len() - 1) / 128 => History::PagedF16,
            History::RecentF16 => History::PagedQ8,
            _ => history,
        };
        let key = stored(format, rotate(row, QD + kh, D));
        let val = stored(
            format,
            std::array::from_fn(|i| sample(row, QD + KD + kh + i) as f64),
        );
        let dot = query.iter().zip(key).map(|(q, k)| q * k).sum::<f64>();
        scores.push(dot / (D as f64).sqrt());
        values.push(val);
    }
    let peak = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = [0.; D];
    let mut denom = 0.;
    for (score, value) in scores.iter().zip(values) {
        let weight = (score - peak).exp();
        denom += weight;
        for (s, v) in sum.iter_mut().zip(value) {
            *s += weight * v;
        }
    }
    sum.map(|s| s / denom)
}

pub(super) fn check(gpu: &mut Arena, history: History) -> Result<Value> {
    let capacity_pages = if history == History::RecentF16 { 7 } else { 2 };
    let pages = if history.paged() { capacity_pages } else { 0 };
    let size = history.layer_bytes(capacity_pages * 128);
    let p = gpu.allocate(history.param_words(TILE) * 4, Placement::Mailbox)?;
    let qkv = gpu.allocate(TILE * WIDTH * 4, Placement::Mailbox)?;
    let scale = gpu.allocate(2 * D * 4, Placement::Mailbox)?;
    gpu.write(
        scale,
        &(0..2 * D).map(|j| norm(j).to_bits()).collect::<Vec<_>>(),
    )?;
    let out = gpu.allocate(QD * TILE * 4, Placement::Mailbox)?;
    let q = gpu.allocate(QD * TILE * 4, Placement::Device)?;
    let kv = gpu.allocate(size, Placement::Device)?;
    let writer = kernel(gpu, &positions(TILE, pages, history))?;
    let store = || Dispatch(writer, [qkv, scale, q, kv, p], TILE * 40);
    let seed = unsafe { gpu.record(&[store()])? };
    let mut cmds = vec![store()];
    if history.paged() {
        let scratch = gpu.allocate(TILE * 8 * pages * 130 * 16, Placement::Device)?;
        let att = kernel(gpu, &grouped_attention(history, pages, TILE))?;
        let reduce = kernel(
            gpu,
            &paged_source(include_str!("vulkan/combine.wgsl"), pages),
        )?;
        cmds.push(Dispatch(att, [q, kv, scratch, p, p], TILE * 8 * pages));
        cmds.push(Dispatch(reduce, [scratch, out, p, p, p], TILE * 8));
    } else {
        let att = kernel(gpu, include_str!("vulkan/attention.wgsl"))?;
        cmds.push(Dispatch(att, [q, kv, out, p, p], TILE * HEADS));
    }
    let verify = unsafe { gpu.record(&cmds)? };
    let mut rows = Vec::new();
    let mut worst = 0.0f64;
    let mut compared = 0;
    let mut logical = Vec::new();
    // Seed the first page, then span the boundary in one partial tile.
    // The final two submissions overwrite a live suffix and leave stale rows after it.
    let mut hot = HotPages::default();
    let mut spans: Vec<_> = (0..124)
        .step_by(TILE)
        .map(|i| (i, TILE, i, i == 0))
        .chain([
            (124, 2, 124, false),
            (126, 3, 126, true),
            (129, 1, 129, true),
        ])
        .collect();
    if history == History::RecentF16 {
        spans.extend(
            (130..770)
                .step_by(TILE)
                .map(|i| (i, TILE, i, i == 254 || i == 766)),
        );
        spans.push((130, 2, 777, true));
    }
    spans.extend([(127, 2, 271, true), (1, 1, 389, true)]);
    for (start, count, seq, test) in spans {
        logical.truncate(start);
        let mut params = vec![start as u32, count as u32];
        params.resize(2 + TILE, 0);
        let mut src = Vec::new();
        for row in seq..seq + count {
            logical.push(row);
            src.extend((0..WIDTH).map(|j| sample(row, j).to_bits()));
            for c in 0..64 {
                let (sn, cs) = rotation(row, c);
                params.extend([sn.to_bits(), cs.to_bits()]);
            }
        }
        if history == History::RecentF16 {
            if start == 130 || seq != start {
                hot.retain(start)?;
            }
            params.extend(hot.tile(start, count));
        }
        gpu.write(qkv, &src)?;
        gpu.write(p, &params)?;
        if !test {
            unsafe {
                gpu.replay(seed)?;
            }
            continue;
        }
        let marker = 61.5f32.to_bits();
        let mut result = vec![marker; TILE * QD];
        gpu.write(out, &result)?;
        unsafe {
            gpu.replay(verify)?;
        }
        gpu.read(out, &mut result)?;
        if result[QD * count..].iter().any(|&v| v != marker) {
            return Err("attention wrote an inactive row".into());
        }
        for t in 0..count {
            rows.push(start + t + 1);
            for head in 0..HEADS {
                let answer = reference(history, &logical[..start + t + 1], head);
                let ix = t * QD + head * D;
                for (v, &got) in answer.iter().zip(&result[ix..ix + D]) {
                    let error = (v - f32::from_bits(got) as f64).abs();
                    if !error.is_finite() {
                        return Err("nonfinite attention".into());
                    }
                    worst = worst.max(error);
                    compared += 1;
                }
            }
        }
    }
    // Quantizer tie-breaking at a bin boundary can differ from f64 by one bin.
    let tolerance = match history {
        History::PagedQ8 | History::RecentF16 => 0.011,
        History::PagedF16 => 0.0015,
        _ => 0.00003,
    };
    if worst > tolerance {
        return Err(
            format!("attention differs from independent reference: {worst} > {tolerance}").into(),
        );
    }
    Ok(
        json!({"storage":history.name(),"rows":rows,"values":compared,
              "max_abs":worst,"tolerance":tolerance,"valid":true}),
    )
}
