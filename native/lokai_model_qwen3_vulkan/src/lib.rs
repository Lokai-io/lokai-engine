//! Explicit candidate, not a registered default. The source pack supplies validated
//! MLF bindings and the CPU row decoder for startup comparison, never token math.
use lokai_backend_vulkan::pixel_compute::{
    resident::{Arena, Dispatch, Graph, Kernel, Placement, Slot},
    Result,
};
use lokai_model_qwen3::source_pack::Qwen3Matrix;
pub use lokai_model_qwen3::source_pack::{Qwen3SourcePack, Qwen3SourcePackOpen};
use serde_json::{json, Value};
use std::time::Instant;

const DIM: usize = 2560;
const FF: usize = 9728;
pub const VOCAB: usize = 151936;
const LAYERS: usize = 36;
const STAGING: usize = 8 << 20;
mod attention_check;
mod conversation;
pub mod verified;
pub use conversation::{Conversation, Progress, TokenDecision, Turn};

/// Storage choice only. The kernels use FP32 for queries, reductions and softmax.
/// Packed variants do not require native shader FP16 or integer dot products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum History {
    LinearF32,
    PagedF32,
    PagedF16,
    PagedQ8,
    /// Experimental: Q8 backing with two recent pages read at FP16.
    RecentF16,
}

const HOT_SLOTS: usize = 5;

#[derive(Clone, Copy, Default)]
struct HotPages {
    pages: [Option<usize>; HOT_SLOTS],
    pinned: [bool; HOT_SLOTS],
}

impl HotPages {
    // Preserve the committed turn across arbitrary speculative appends. Within
    // a partially filled page, new writes only touch the uncommitted suffix.
    fn retain(&mut self, rows: usize) -> Result<()> {
        let end = rows.div_ceil(128);
        let mut pinned = [false; HOT_SLOTS];
        for page in end.saturating_sub(2)..end {
            let slot = self
                .pages
                .iter()
                .position(|p| *p == Some(page))
                .ok_or("FP16 history no longer available for this rewind")?;
            pinned[slot] = true;
        }
        self.pinned = pinned;
        for (page, keep) in self.pages.iter_mut().zip(pinned) {
            if !keep {
                *page = None;
            }
        }
        Ok(())
    }

    fn tile(&mut self, start: usize, count: usize) -> [u32; 3] {
        // A <=32-row tile needs its first page, its predecessor and possibly
        // its successor. Two other slots may be reserved for rollback.
        let first = (start / 128).saturating_sub(1);
        let live = first..=(start + count - 1) / 128;
        let mut slots = [0; 3];
        for page in live.clone() {
            let slot = self
                .pages
                .iter()
                .position(|p| *p == Some(page))
                .unwrap_or_else(|| {
                    (0..HOT_SLOTS)
                        .find(|&i| {
                            !self.pinned[i] && !self.pages[i].is_some_and(|p| live.contains(&p))
                        })
                        .unwrap()
                });
            self.pages[slot] = Some(page);
            slots[page - first] = slot as u32;
        }
        slots
    }
}

impl History {
    /// Backing storage only. Add fixed_bytes once per complete model.
    pub fn bytes_per_row(self) -> usize {
        LAYERS * self.layer_row_bytes()
    }

    pub fn fixed_bytes(self) -> usize {
        LAYERS * self.layer_bytes(0)
    }

    fn layer_row_bytes(self) -> usize {
        match self {
            Self::LinearF32 | Self::PagedF32 => 8 * 2 * 128 * 4,
            Self::PagedF16 => 8 * 2 * 128 * 2,
            Self::PagedQ8 | Self::RecentF16 => 8 * 2 * (128 + 4),
        }
    }

    fn layer_bytes(self, physical: usize) -> usize {
        let extra = if self == Self::RecentF16 {
            HOT_SLOTS * 128 * Self::PagedF16.layer_row_bytes()
        } else {
            0
        };
        physical * self.layer_row_bytes() + extra
    }

    fn param_words(self, tile: usize) -> usize {
        2 + tile * 129 + if self == Self::RecentF16 { 3 } else { 0 }
    }

    fn paged(self) -> bool {
        self != Self::LinearF32
    }

    fn name(self) -> &'static str {
        match self {
            Self::LinearF32 => "linear_f32",
            Self::PagedF32 => "paged_f32",
            Self::PagedF16 => "paged_f16",
            Self::PagedQ8 => "paged_q8_per_head",
            Self::RecentF16 => "paged_q8_recent_f16",
        }
    }
}

fn compile_wgsl_to_spv_bytes(source: &str) -> std::result::Result<Vec<u8>, String> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|error| error.emit_to_string(source))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| error.emit_to_string(source))?;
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

// Statically index the per-row accumulators. Dynamic indexing may spill these
// short vectors to thread-local memory on older Vulkan drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightPlanes {
    Q4,
    Q8,
}

impl WeightPlanes {
    fn from_format(format: &str) -> Result<Self> {
        match format {
            "Q4_0" => Ok(Self::Q4),
            "Q8_0" => Ok(Self::Q8),
            _ => Err("Vulkan requires Q4_0 or Q8_0 block weights".into()),
        }
    }

    fn words(self) -> usize {
        match self {
            Self::Q4 => 4,
            Self::Q8 => 8,
        }
    }

    fn block_bytes(self) -> usize {
        2 + self.words() * 4
    }

    fn layout(self) -> &'static str {
        match self {
            Self::Q4 => "q4_0_planes_v1",
            Self::Q8 => "q8_0_planes_v1",
        }
    }

    // Both layouts produce two vec4s spaced 16 scalars apart. Select once
    // while recording the graph, including the tied embedding and head.
    fn decode(self) -> &'static str {
        match self {
            Self::Q4 => {
                r#"
                let word = w[(blocks / 2u + b * 4u + j) * rows + row];
                let q = vec4<u32>(word) >> shifts;
                let lo = vec4<f32>(q & vec4<u32>(15u)) - vec4<f32>(8.0);
                let hi = vec4<f32>((q >> vec4<u32>(4u)) & vec4<u32>(15u)) - vec4<f32>(8.0);"#
            }
            Self::Q8 => {
                r#"
                let offset = (blocks / 2u + b * 8u + j) * rows + row;
                let a = vec4<u32>(w[offset]) >> shifts;
                let c = vec4<u32>(w[offset + 4u * rows]) >> shifts;
                let lo = vec4<f32>((a & vec4<u32>(255u)) ^ vec4<u32>(128u)) - vec4<f32>(128.0);
                let hi = vec4<f32>((c & vec4<u32>(255u)) ^ vec4<u32>(128u)) - vec4<f32>(128.0);"#
            }
        }
    }

    fn embedding(self, rows: usize) -> String {
        include_str!("vulkan/embed.wgsl")
            .replace("$ROWS", &rows.to_string())
            .replace("$DECODE", self.decode())
    }

    fn split_projection(
        self,
        inputs: usize,
        rows: usize,
        batch: usize,
        residual: bool,
        last: bool,
        splits: usize,
    ) -> String {
        let mut sum = String::new();
        let mut partial = String::new();
        let mut acc = String::new();
        let mut merge = String::new();
        let mut store = String::new();
        for t in 0..batch {
            sum += &format!("var sum{t} = 0.0;\n");
            partial += &format!("var a{t} = 0.0;\n");
            acc += &format!(
                "let k{t} = idx + min({t}u, params[1] - 1u) * {inputs}u / 4u;
            a{t} += dot(lo, x[k{t}]) + dot(hi, x[k{t} + 4u]);\n"
            );
            merge += &format!("sum{t} = fma(d, a{t}, sum{t});\n");
            let op = if residual { "+=" } else { "=" };
            store += &format!(
                "scratch[tid] = sum{t};
            workgroupBarrier();
            if id.y == 0u && {t}u < params[1] {{
                var v = scratch[id.x];
                for (var z = 1u; z < splits; z++) {{ v += scratch[z * 32u + id.x]; }}
                y[{t}u * rows + row] {op} v;
            }}
            workgroupBarrier();\n"
            );
        }
        include_str!("vulkan/split.wgsl")
            .replace("$DECODE", self.decode())
            .replace("$BLOCKS", &(inputs / 32).to_string())
            .replace("$ROWS", &rows.to_string())
            .replace("$SPLITS", &splits.to_string())
            .replace("$ADD", &residual.to_string())
            .replace("$HEAD", &last.to_string())
            .replace("$SUM", &sum)
            .replace("$TMP", &partial)
            .replace("$ACC", &acc)
            .replace("$MERGE", &merge)
            .replace("$STORE", &store)
    }
}

fn positions(tile: usize, pages: usize, history: History) -> String {
    let write = match history {
        History::LinearF32 => {
            "let dst = (params[0] + t) * 2048u + (head - 32u) * 128u + i;
        cache[dst] = r0;
        cache[dst + 64u] = r1;
        cache[dst + 1024u] = qkv[offset + 1024u];
        cache[dst + 1088u] = qkv[offset + 1088u];"
        }
        History::PagedF32 => {
            "let pos = params[0] + t;
        let base = ((head - 32u) * $PAGESu + pos / 128u) * 32768u;
        let key = base + (i / 4u) * 512u + (pos % 128u) * 4u + (i % 4u);
        let value = base + 16384u + (pos % 128u) * 128u + i;
        cache[key] = r0;
        cache[key + 8192u] = r1;
        cache[value] = qkv[offset + 1024u];
        cache[value + 64u] = qkv[offset + 1088u];"
        }
        History::PagedF16 => include_str!("vulkan/write_f16.wgsl"),
        History::PagedQ8 | History::RecentF16 => include_str!("vulkan/write_q8.wgsl"),
    };
    let packed = matches!(
        history,
        History::PagedF16 | History::PagedQ8 | History::RecentF16
    );
    let shared = if matches!(history, History::PagedQ8 | History::RecentF16) {
        "var<workgroup> pairs: array<vec4<f32>, 64>;
         var<workgroup> limits: array<vec2<f32>, 64>;"
    } else {
        ""
    };
    let recent = history == History::RecentF16;
    let f16_base = if recent {
        "$PAGESu * 8u * 8448u + ((head - 32u) * $SLOTSu + hot_slot(pos / 128u)) * 16384u"
    } else {
        "((head - 32u) * $PAGESu + pos / 128u) * 16384u"
    };
    let combined;
    let write = if recent {
        combined = format!("{write}\n{}", include_str!("vulkan/write_f16.wgsl"));
        &combined
    } else {
        write
    };
    hot_source(include_str!("vulkan/rope.wgsl"), history, tile)
        .replace("$SHARED", shared)
        .replace("$WORD", if packed { "u32" } else { "f32" })
        .replace("$WRITE", write)
        .replace("$F16_BASE", f16_base)
        .replace("$SLOTS", &HOT_SLOTS.to_string())
        .replace("$PAGES", &pages.to_string())
        .replace("$TILE", &tile.to_string())
}

fn hot_source(source: &str, history: History, tile: usize) -> String {
    if history != History::RecentF16 {
        return source.to_owned();
    }
    format!(
        "{source}\nfn hot_slot(page_id: u32) -> u32 {{
    let first = max(1u, params[0] / 128u) - 1u;
    return params[{}u + params[1] * 128u + (page_id - first)];
}}",
        2 + tile
    )
}

fn grouped_attention(history: History, pages: usize, tile: usize) -> String {
    let (word, stride, keys, value) = match history {
        History::PagedF32 => (
            "vec4<f32>",
            8192,
            "for (var j = 0u; j < 32u; j++) {
    total += dots(j,cache[base + j * 128u + i]);
}",
            "cache[base + 4096u + j * 32u + i / 4u][i % 4u]",
        ),
        History::PagedF16 => (
            "vec4<u32>",
            4096,
            include_str!("vulkan/keys_f16.wgsl"),
            "unpack2x16float(cache[base + 2048u + j * 16u + (i % 64u) / 4u][i % 4u])[i / 64u]",
        ),
        History::PagedQ8 | History::RecentF16 => (
            "u32",
            8448,
            "for (var j = 0u; j < 32u; j++) {
    total += dots(j,unpack4x8snorm(cache[base + j * 128u + i]));
}
total *= bitcast<f32>(cache[base + 8192u + i]);",
            "unpack4x8snorm(cache[base + 4096u + j * 32u + i / 4u])[i % 4u]
             * bitcast<f32>(cache[base + 8320u + j])",
        ),
        History::LinearF32 => unreachable!("linear kernel does not use page reduction"),
    };
    let mut shader = hot_source(include_str!("vulkan/grouped.wgsl"), history, tile);
    if history == History::RecentF16 {
        let f16 = include_str!("vulkan/keys_f16.wgsl").replace(
            "$F16_LOAD",
            "let addr = hot + j * 512u + i * 4u;
             let word = vec4<u32>(cache[addr], cache[addr+1u], cache[addr+2u], cache[addr+3u]);",
        );
        shader = shader.replace("$PAGE_SETUP", &format!(
            "let recent = page + 1u >= (count - 1u) / 128u;
             var hot = 0u;
             if recent {{ hot = pages * 8u * 8448u + ((head % 8u) * {HOT_SLOTS}u + hot_slot(page)) * 16384u; }}"))
            .replace("$KEYS", &format!("if recent {{ {f16} }} else {{ $KEYS }}"))
            .replace("$READ_VALUE", "var value: f32;
                if recent {
                    value = unpack2x16float(cache[hot + 8192u + j * 64u + i % 64u])[i / 64u];
                } else { value = $VALUE; }");
    } else {
        shader = shader
            .replace("$PAGE_SETUP", "")
            .replace("$READ_VALUE", "let value = $VALUE;");
    }
    paged_source(&shader, pages)
        .replace("$WORD", word)
        .replace("$STRIDE", &stride.to_string())
        .replace("$KEYS", keys)
        .replace("$F16_LOAD", "let word = cache[base + j * 128u + i];")
        .replace("$VALUE", value)
}

fn paged_source(source: &str, pages: usize) -> String {
    source.replace("$PAGES", &pages.to_string())
}

#[test]
fn compile_execution_variants() {
    for source in [
        &WeightPlanes::Q4.embedding(VOCAB),
        &WeightPlanes::Q8.embedding(VOCAB),
        COPY_HIDDEN,
        include_str!("vulkan/silu.wgsl"),
        include_str!("vulkan/norm.wgsl"),
        include_str!("vulkan/attention.wgsl"),
        include_str!("vulkan/argmax.wgsl"),
        &positions(4, 0, History::LinearF32),
        &positions(4, 10, History::PagedF32),
        &positions(4, 10, History::PagedF16),
        &positions(4, 10, History::PagedQ8),
        &positions(4, 10, History::RecentF16),
        &grouped_attention(History::PagedF32, 10, 4),
        &grouped_attention(History::PagedF16, 10, 4),
        &grouped_attention(History::PagedQ8, 10, 4),
        &grouped_attention(History::RecentF16, 10, 4),
        &paged_source(include_str!("vulkan/combine.wgsl"), 10),
        &WeightPlanes::Q4.split_projection(DIM, VOCAB, 1, false, true, 4),
        &WeightPlanes::Q4.split_projection(DIM, FF * 2, 4, false, false, 8),
        &WeightPlanes::Q4.split_projection(FF, DIM, 4, true, false, 4),
        &WeightPlanes::Q8.split_projection(DIM, VOCAB, 1, false, true, 4),
        &WeightPlanes::Q8.split_projection(DIM, FF * 2, 4, false, false, 8),
        &WeightPlanes::Q8.split_projection(FF, DIM, 4, true, false, 4),
    ] {
        assert!(!compile_wgsl_to_spv_bytes(source).unwrap().is_empty());
    }
}

// The upload is a byte permutation, not a new pack or a requantization.
fn plane_layout(
    format: WeightPlanes,
    src: &[&[u8]],
    rows: usize,
    inputs: usize,
) -> Result<Vec<u8>> {
    if rows == 0 || rows % 64 != 0 || inputs == 0 || inputs % 64 != 0 {
        return Err("unsupported packed tile shape".into());
    }
    let blocks = inputs / 32;
    let stride = blocks * format.block_bytes();
    let words = format.words();
    let mut out = vec![0u8; rows * stride];
    let scale_bytes = rows * blocks * 2;
    let mut row = 0;
    for part in src {
        if part.len() % (64 * stride) != 0 || part.len() / stride > rows - row {
            return Err("packed source length mismatch".into());
        }
        for chunk in part.chunks_exact(stride * 64) {
            for b in 0..blocks {
                let scales = (b * rows + row) * 2;
                for r in 0..64 {
                    let idx = r * stride + b * format.block_bytes();
                    let s = scales + r * 2;
                    out[s..s + 2].copy_from_slice(&chunk[idx..idx + 2]);
                    for j in 0..words {
                        let dest = scale_bytes + ((words * b + j) * rows + row + r) * 4;
                        let word = idx + 2 + j * 4;
                        out[dest..dest + 4].copy_from_slice(&chunk[word..word + 4]);
                    }
                }
            }
            row += 64;
        }
    }
    if row != rows {
        return Err("incomplete packed plane".into());
    }
    Ok(out)
}

fn plane_batch(
    format: WeightPlanes,
    parts: &[&[u8]],
    inputs: usize,
    start: usize,
    count: usize,
) -> Result<Vec<u8>> {
    let stride = (inputs / 32)
        .checked_mul(format.block_bytes())
        .filter(|n| *n > 0)
        .ok_or("invalid matrix stride")?;
    let end = start.checked_add(count).ok_or("invalid plane window")?;
    let mut first = 0usize;
    let mut slices = Vec::with_capacity(parts.len());
    for part in parts {
        if part.len() % stride != 0 || (part.len() / stride) % 64 != 0 {
            return Err("packed source length mismatch".into());
        }
        let last = first
            .checked_add(part.len() / stride)
            .ok_or("plane row overflow")?;
        let lo = first.max(start);
        let hi = last.min(end);
        if lo < hi {
            slices.push(&part[(lo - first) * stride..(hi - first) * stride]);
        }
        first = last;
    }
    plane_layout(format, &slices, count, inputs)
}

fn matrix(
    gpu: &mut Arena,
    placement: Placement,
    format: WeightPlanes,
    parts: &[&Qwen3Matrix],
    inputs: usize,
    rows: usize,
) -> Result<Slot> {
    if parts.iter().any(|m| {
        WeightPlanes::from_format(m.source().format().name()).ok() != Some(format)
            || m.input_dim() != inputs
            || m.output_dim() % 64 != 0
    }) || parts.iter().map(|x| x.output_dim()).sum::<usize>() != rows
    {
        return Err("packed projection dimension mismatch".into());
    }
    let data: Vec<_> = parts.iter().map(|m| m.source().payload()).collect();
    gpu.upload_planes(
        rows,
        inputs / 32,
        format.words(),
        placement,
        |start, count| plane_batch(format, &data, inputs, start, count),
    )
}

fn floats(gpu: &mut Arena, parts: &[&[f32]], expected: usize) -> Result<Slot> {
    let values: Vec<_> = parts
        .iter()
        .flat_map(|p| p.iter())
        .flat_map(|x| x.to_le_bytes())
        .collect();
    if values.len() != expected * 4 {
        return Err("normalization dimension mismatch".into());
    }
    gpu.upload(&[&values])
}

fn kernel(gpu: &mut Arena, source: &str) -> Result<Kernel> {
    let bytes = compile_wgsl_to_spv_bytes(source)?;
    // Only fixed, validated shaders from this executable reach the driver.
    unsafe { gpu.kernel(&bytes) }
}

struct Block {
    input: Slot,
    qkv: Slot,
    qk_norm: Slot,
    output: Slot,
    post: Slot,
    gate_up: Slot,
    down: Slot,
}

// A split keeps each layer's weights and KV in the same arena. Only the
// active hidden rows cross the boundary, never the weights or attention state.
#[derive(Clone, Copy)]
enum Boundary {
    Whole,
    First(usize),
    Last(usize),
}

impl Boundary {
    fn range(self) -> std::ops::Range<usize> {
        match self {
            Self::Whole => 0..LAYERS,
            Self::First(end) => 0..end,
            Self::Last(start) => start..LAYERS,
        }
    }
}

const COPY_HIDDEN: &str = r#"
@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < params[1] * 640u { dst[id.x] = src[id.x]; }
}"#;

struct State {
    boundary: Boundary,
    bridge: Option<Slot>,
    weights: Vec<Block>,
    caches: Vec<Slot>,
    local_layers: usize,
    format: WeightPlanes,
    head: Slot,
    norm: Slot,
    params: Slot,
    result: Slot,
    x: Slot,
    n: Slot,
    qkv: Slot,
    q: Slot,
    context: Slot,
    gate_up: Slot,
    ff: Slot,
    logits: Slot,
    pages: usize,
    partials: Option<Slot>,
    history: History,
}

fn choose_layers(total: usize, fixed: Option<usize>, local: usize, system: usize) -> Result<usize> {
    let count = fixed.unwrap_or(local.min(total));
    if count > total || count > local || total - count > system {
        return Err(format!(
            "KV placement cannot fit {total} layers (device fits {local}, system fits {system})"
        )
        .into());
    }
    Ok(count)
}

impl State {
    fn load(
        gpu: &mut Arena,
        pack: &verified::LoadSource<'_>,
        plan: Plan,
        boundary: Boundary,
    ) -> Result<Self> {
        let Plan {
            tile,
            capacity,
            device_layers,
            history,
            system_weight_layers,
            ..
        } = plan;
        let range = boundary.range();
        let count = range.len();
        let grouped = history.paged();
        let pages = if grouped { capacity.div_ceil(128) } else { 0 };
        let physical = if grouped { pages * 128 } else { capacity };
        let mut weights = Vec::new();
        let format = WeightPlanes::from_format(pack.terminal().embedding.source().format().name())?;
        let head = matrix(
            gpu,
            Placement::Device,
            format,
            &[&pack.terminal().embedding],
            DIM,
            VOCAB,
        )?;
        let norm = floats(gpu, &[&pack.terminal().final_norm], DIM)?;
        for i in range {
            let b = pack.block(i)?;
            let placement = if i < system_weight_layers {
                Placement::System
            } else {
                Placement::Device
            };
            weights.push(Block {
                input: floats(gpu, &[&b.input_norm], DIM)?,
                qkv: matrix(
                    gpu,
                    placement,
                    format,
                    &[&b.query, &b.key, &b.value],
                    DIM,
                    6144,
                )?,
                qk_norm: floats(gpu, &[&b.query_norm, &b.key_norm], 256)?,
                output: matrix(gpu, placement, format, &[&b.attention_output], 4096, DIM)?,
                post: floats(gpu, &[&b.post_attention_norm], DIM)?,
                gate_up: matrix(gpu, placement, format, &[&b.gate, &b.up], DIM, FF * 2)?,
                down: matrix(gpu, placement, format, &[&b.down], FF, DIM)?,
            });
        }
        let mut state = Self {
            boundary,
            bridge: if matches!(boundary, Boundary::Whole) {
                None
            } else {
                Some(gpu.allocate(tile * DIM * 4, Placement::Mailbox)?)
            },
            caches: Vec::with_capacity(count),
            local_layers: 0,
            weights,
            format,
            head,
            norm,
            params: gpu.allocate(history.param_words(tile) * 4, Placement::Mailbox)?,
            result: gpu.allocate(12, Placement::Mailbox)?,
            x: gpu.allocate(tile * DIM * 4, Placement::Device)?,
            n: gpu.allocate(tile * DIM * 4, Placement::Device)?,
            qkv: gpu.allocate(tile * 6144 * 4, Placement::Device)?,
            q: gpu.allocate(tile * 4096 * 4, Placement::Device)?,
            context: gpu.allocate(tile * 4096 * 4, Placement::Device)?,
            gate_up: gpu.allocate(tile * FF * 8, Placement::Device)?,
            ff: gpu.allocate(tile * FF * 4, Placement::Device)?,
            logits: gpu.allocate(VOCAB * 4, Placement::Device)?,
            pages,
            history,
            partials: if grouped {
                Some(gpu.allocate(tile * 8 * pages * 130 * 16, Placement::Device)?)
            } else {
                None
            },
        };
        // The pack, graph scratch, staging and mailboxes now have real allocations.
        // Only place KV in the remaining budgets. Never reduce requested history.
        let bytes = history.layer_bytes(physical);
        let local = gpu.fit(bytes, Placement::Device)?.min(count);
        let system = if device_layers.unwrap_or(local) < count {
            gpu.fit(bytes, Placement::System)?
        } else {
            0
        };
        state.local_layers = choose_layers(count, device_layers, local, system)?;
        for i in 0..count {
            let placement = if i < state.local_layers {
                Placement::Device
            } else {
                Placement::System
            };
            state.caches.push(gpu.allocate(bytes, placement)?);
        }
        Ok(state)
    }

    fn record(
        &self,
        gpu: &mut Arena,
        tile: usize,
        batch: usize,
        splits: usize,
    ) -> Result<(Graph, Graph)> {
        let make = |inputs, rows, batch, add, last| {
            self.format
                .split_projection(inputs, rows, batch, add, last, splits)
        };
        let width = 32;
        let transfer = match self.bridge {
            Some(slot) => Some((slot, kernel(gpu, COPY_HIDDEN)?)),
            None => None,
        };
        let norm = kernel(gpu, include_str!("vulkan/norm.wgsl"))?;
        let qkv = kernel(gpu, &make(DIM, 6144, batch, false, false))?;
        let rope = kernel(gpu, &positions(tile, self.pages, self.history))?;
        let (attend, reduce) = if let Some(buffer) = self.partials {
            let a = kernel(gpu, &grouped_attention(self.history, self.pages, tile))?;
            let b = kernel(
                gpu,
                &paged_source(include_str!("vulkan/combine.wgsl"), self.pages),
            )?;
            (a, Some((b, buffer)))
        } else {
            (kernel(gpu, include_str!("vulkan/attention.wgsl"))?, None)
        };
        let out = kernel(gpu, &make(4096, DIM, batch, true, false))?;
        let up = kernel(gpu, &make(DIM, FF * 2, batch, false, false))?;
        let silu = kernel(gpu, include_str!("vulkan/silu.wgsl"))?;
        let down = kernel(gpu, &make(FF, DIM, batch, true, false))?;
        let p = self.params;
        let mut cmds = Vec::new();
        if matches!(self.boundary, Boundary::Last(_)) {
            let (src, copy) = transfer.ok_or("missing transfer input")?;
            cmds.push(Dispatch(copy, [p, src, self.x, p, p], batch * (DIM / 256)));
        } else {
            let embed = kernel(gpu, &self.format.embedding(VOCAB))?;
            cmds.push(Dispatch(embed, [p, self.head, self.x, p, p], batch * 5));
        }
        for (b, &kv) in self.weights.iter().zip(&self.caches) {
            cmds.extend([
                Dispatch(norm, [self.x, b.input, self.n, p, p], batch),
                Dispatch(qkv, [self.n, b.qkv, self.qkv, p, p], 6144 / width),
                Dispatch(rope, [self.qkv, b.qk_norm, self.q, kv, p], batch * 40),
            ]);
            if let Some((combine, buffer)) = reduce {
                cmds.push(Dispatch(
                    attend,
                    [self.q, kv, buffer, p, p],
                    batch * 8 * self.pages,
                ));
                cmds.push(Dispatch(
                    combine,
                    [buffer, self.context, p, p, p],
                    batch * 8,
                ));
            } else {
                cmds.push(Dispatch(
                    attend,
                    [self.q, kv, self.context, p, p],
                    batch * 32,
                ));
            }
            cmds.extend([
                Dispatch(out, [self.context, b.output, self.x, p, p], DIM / width),
                Dispatch(norm, [self.x, b.post, self.n, p, p], batch),
                Dispatch(up, [self.n, b.gate_up, self.gate_up, p, p], 2 * FF / width),
                Dispatch(silu, [self.gate_up, self.ff, p, p, p], batch * (FF / 512)),
                Dispatch(down, [self.ff, b.down, self.x, p, p], DIM / width),
            ]);
        }
        if matches!(self.boundary, Boundary::First(_)) {
            let (dst, copy) = transfer.ok_or("missing transfer output")?;
            cmds.push(Dispatch(copy, [p, self.x, dst, p, p], batch * (DIM / 256)));
            let forward = unsafe { gpu.record(&cmds)? };
            return Ok((forward, forward));
        }
        // The prompt-only graph omits the vocabulary projection altogether.
        // Only the last prompt row and subsequent decode rows need logits.
        let body = unsafe { gpu.record(&cmds)? };
        let head = kernel(gpu, &make(DIM, VOCAB, 1, false, true))?;
        let argmax = kernel(gpu, include_str!("vulkan/argmax.wgsl"))?;
        cmds.extend([
            Dispatch(norm, [self.x, self.norm, self.n, p, p], batch),
            Dispatch(head, [self.n, self.head, self.logits, p, p], VOCAB / width),
            Dispatch(argmax, [self.logits, self.result, p, p, p], 1),
        ]);
        Ok((body, unsafe { gpu.record(&cmds)? }))
    }
}
struct Segment {
    gpu: Arena,
    state: State,
    graphs: GraphSet<Graph>,
}

struct Bridge {
    source: Segment,
    words: Vec<u32>,
}

pub struct Session {
    bridge: Option<Bridge>,
    final_segment: Segment,
    audit: Value,
    stop_tokens: Vec<u32>,
    capacity: usize,
    retained: usize,
    hot: Option<HotPages>,
    tile: usize,
    params: Vec<u32>,
    inverse: [f32; 64],
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub local_bytes: u64,
    pub system_bytes: u64,
    pub capacity: usize,
    /// None maximizes on-device history within the caller's two budgets.
    /// Some(n) requires exactly n layers on device, and never silently spills.
    pub device_layers: Option<usize>,
    /// Explicit experiment only. The tied head and vector parameters stay local.
    pub system_weight_layers: usize,
    pub tile: usize,
    pub splits: usize,
    /// Smallest optional tail width, doubled until the prompt tile. This does not
    /// change token positions, device allocation sizes or KV capacity.
    pub tail_tile: Option<usize>,
    /// Separate reduction geometry for single-row predictions, including a
    /// one-row final prompt tile. None preserves the prompt reduction order.
    pub single_row_splits: Option<usize>,
    pub history: History,
}

impl Plan {
    fn single_splits(self) -> usize {
        self.single_row_splits.unwrap_or(self.splits)
    }

    fn prompt_widths(self) -> impl Iterator<Item = usize> {
        std::iter::successors(self.tail_tile, |width| width.checked_mul(2))
            .take_while(move |&width| width < self.tile)
            .chain([self.tile])
    }

    fn validate_graphs(self) -> Result<()> {
        if !(1..=32).contains(&self.tile)
            || !matches!(self.splits, 1 | 2 | 4 | 8)
            || !matches!(self.single_splits(), 1 | 2 | 4 | 8)
            || self.tail_tile.is_some_and(|n| !(2..self.tile).contains(&n))
        {
            return Err("unsupported Vulkan graph geometry".into());
        }
        Ok(())
    }

    fn validate(self, pack: &Qwen3SourcePack, boundary: Boundary) -> Result<()> {
        self.validate_graphs()?;
        let total = boundary.range().len();
        if self.capacity < 2
            || self.device_layers.is_some_and(|n| n > total)
            || self.system_weight_layers > total
        {
            return Err("unsupported Vulkan launch geometry".into());
        }
        let g = &pack.role_plan().geometry;
        if (pack.matrix_qtypes() != ["Q4_0"] && pack.matrix_qtypes() != ["Q8_0"])
            || !pack.terminal().tied_output_head
            || g.layer_count != LAYERS
            || g.key_value_heads != 8
            || g.head_dim != 128
            || g.attention_heads != 32
            || g.hidden_size != DIM
            || g.intermediate_size != FF
            || g.vocabulary_size != VOCAB
            || g.rms_norm_epsilon != 1e-6
            || g.rope_theta != 5_000_000.0
        {
            return Err("unsupported Vulkan geometry or matrix format".into());
        }
        if self.capacity > g.context_length
            || self.capacity
                > (u32::MAX as usize / self.history.layer_row_bytes()).saturating_sub(127)
        {
            return Err("Vulkan KV capacity out of range".into());
        }
        let physical = if self.history.paged() {
            self.capacity.next_multiple_of(128)
        } else {
            self.capacity
        };
        let per_layer = self.history.layer_bytes(physical) as u64;
        if per_layer > u32::MAX as u64 {
            return Err("Vulkan KV buffer too large".into());
        }
        if self.device_layers.is_some_and(|layers| {
            per_layer * layers as u64 >= self.local_bytes
                || per_layer * (total - layers) as u64 > self.system_bytes
        }) || per_layer * total as u64 > self.local_bytes.saturating_add(self.system_bytes)
        {
            return Err("KV exceeds placement budgets".into());
        }
        Ok(())
    }

    pub fn check(self, pack: &Qwen3SourcePack) -> Result<Value> {
        self.check_on(&verified::LoadSource::verified(pack), Boundary::Whole, None)
    }

    fn check_on(
        self,
        pack: &verified::LoadSource<'_>,
        boundary: Boundary,
        name: Option<&str>,
    ) -> Result<Value> {
        self.validate(pack, boundary)?;
        let mut gpu = Arena::new_on(self.local_bytes, self.system_bytes, 1 << 20, name)?;
        let layer = pack.block(boundary.range().start)?;
        let embedding = check_embedding(&mut gpu, &pack.terminal().embedding)?;
        let mut checks = Vec::new();
        for (m, residual) in [
            (&pack.terminal().embedding, false),
            (&layer.query, false),
            (&layer.attention_output, true),
            (&layer.down, true),
        ] {
            checks.push(check_projection(&mut gpu, m, 1, self.splits, residual)?);
            if self.single_splits() != self.splits {
                checks.push(check_projection(
                    &mut gpu,
                    m,
                    1,
                    self.single_splits(),
                    residual,
                )?);
            }
            for width in self.prompt_widths().filter(|&n| n > 1) {
                checks.push(check_projection(&mut gpu, m, width, self.splits, residual)?);
            }
        }
        let attention = attention_check::check(&mut gpu, self.history)?;
        Ok(
            json!({"device":gpu.stats()["device"],"projections":checks,"attention":attention,
            "embedding":embedding, "weights":pack.primary_qtype()}),
        )
    }
}

struct GraphSet<T> {
    // Sorted by width, with the full tile last. Slots and KV are shared.
    prompt: Vec<(usize, (T, T))>,
    decode: T,
}

impl<T: Copy> GraphSet<T> {
    fn select(&self, count: usize, output: bool) -> Result<(usize, T)> {
        if count == 0 {
            return Err("cannot submit empty graph".into());
        }
        if output && count == 1 {
            return Ok((1, self.decode));
        }
        let &(width, (body, final_row)) = self
            .prompt
            .iter()
            .find(|(width, _)| count <= *width)
            .ok_or("prompt exceeds recorded graph widths")?;
        Ok((width, if output { final_row } else { body }))
    }
}

impl Segment {
    fn open(
        pack: &verified::LoadSource<'_>,
        plan: Plan,
        boundary: Boundary,
        name: Option<&str>,
    ) -> Result<(Self, Value)> {
        let Plan {
            local_bytes,
            system_bytes,
            capacity,
            tile,
            splits,
            device_layers,
            system_weight_layers,
            history,
            tail_tile,
            ..
        } = plan;
        let start = Instant::now();
        let waited = pack.waited();
        let check = plan.check_on(pack, boundary, name)?;
        let mut gpu = Arena::new_on(local_bytes, system_bytes, STAGING, name)?;
        if check["device"] != gpu.stats()["device"] {
            return Err("Vulkan device changed after check".into());
        }
        let check_wall = start.elapsed();
        let check_wait = pack.waited() - waited;
        let state = State::load(&mut gpu, pack, plan, boundary)?;
        let load_wall = start.elapsed();
        let total_wait = pack.waited() - waited;
        let mut prompt = Vec::new();
        for width in plan.prompt_widths() {
            let pair = state.record(&mut gpu, tile, width, splits)?;
            prompt.push((width, pair));
        }
        let decode = if tile == 1 && plan.single_splits() == splits {
            let (_, (_, token)) = prompt[0];
            token
        } else {
            state.record(&mut gpu, tile, 1, plan.single_splits())?.1
        };
        let mut audit = json!({"phase":"loaded","identity":pack.stable_source_identity_sha256(),
            "device_profile":gpu.device_profile()?,
            "layout":state.format.layout(),"arena":gpu.stats(),"numeric_check":check,
            "layer_span":[boundary.range().start, boundary.range().end],
            "system_weight_layers":system_weight_layers,"device_weight_layers":boundary.range().len()-system_weight_layers,
            "system_weight_bytes": system_weight_layers * DIM * (6144 + 4096 + 3 * FF) / 32 * state.format.block_bytes(),
            "check_ms":(check_wall - check_wait).as_millis(),
            "upload_and_pack_ms":(load_wall - check_wall - (total_wait - check_wait)).as_millis(),
            "reader_wait_us":total_wait.as_micros(),
            "record_ms":(start.elapsed() - load_wall).as_millis(),"context_rows":capacity,
            "grouped":history.paged(),"kv_storage":history.name(),
            "tile":tile,"splits":splits,"tail_tile":tail_tile,"prompt_widths":plan.prompt_widths().collect::<Vec<_>>(),
            "single_row_splits":plan.single_splits(),"kv_device_layers":state.local_layers,
            "kv_placement":if device_layers.is_some() { "fixed" } else { "fit_after_allocations" },
            "kv_row_bytes":history.bytes_per_row(),
            "experimental":true,"cpu_token_projections":0});
        if history == History::RecentF16 {
            audit["kv_recent_pages"] = json!(2);
            audit["kv_extra_bytes_per_layer"] = json!(history.layer_bytes(0));
        }
        Ok((
            Self {
                gpu,
                state,
                graphs: GraphSet { prompt, decode },
            },
            audit,
        ))
    }

    fn submit(&mut self, params: &[u32], count: usize, output: bool) -> Result<()> {
        self.gpu.write(self.state.params, params)?;
        let (_, graph) = self.graphs.select(count, output)?;
        // The session validated count, position and the submitted token IDs.
        unsafe {
            self.gpu.replay(graph)?;
        }
        Ok(())
    }
}

// Match the allocations in State::load. Driver-rounded requirements, not
// source file sizes, decide how many whole layers fit with local KV.
fn split_capacity(pack: &Qwen3SourcePack, plan: Plan, name: &str) -> Result<usize> {
    use Placement::{Device, Mailbox, Staging};
    plan.validate(pack, Boundary::First(1))?;
    let format = WeightPlanes::from_format(pack.terminal().embedding.source().format().name())?;
    let matrix = |rows: usize, width: usize| (rows * width / 32 * format.block_bytes(), Device);
    let tile = plan.tile;
    let gpu = Arena::new_on(plan.local_bytes, plan.system_bytes, STAGING, Some(name))?;
    let mut fixed = vec![
        (STAGING, Staging),
        matrix(VOCAB, DIM),
        (DIM * 4, Device),
        (tile * DIM * 4, Mailbox),
        (plan.history.param_words(tile) * 4, Mailbox),
        (12, Mailbox),
        (tile * DIM * 4, Device),
        (tile * DIM * 4, Device),
        (tile * 6144 * 4, Device),
        (tile * 4096 * 4, Device),
        (tile * 4096 * 4, Device),
        (tile * FF * 8, Device),
        (tile * FF * 4, Device),
        (VOCAB * 4, Device),
    ];
    let rows = if plan.history.paged() {
        let pages = plan.capacity.div_ceil(128);
        fixed.push((tile * 8 * pages * 130 * 16, Device));
        pages * 128
    } else {
        plan.capacity
    };
    let layer = [
        (DIM * 4, Device),
        matrix(6144, DIM),
        (256 * 4, Device),
        matrix(DIM, 4096),
        (DIM * 4, Device),
        matrix(FF * 2, DIM),
        matrix(DIM, FF),
        (plan.history.layer_bytes(rows), Device),
    ];
    gpu.fit_groups(&fixed, &layer)
}

fn fit_cut(first: usize, second: usize) -> Result<usize> {
    let cut = first.min(LAYERS - 1);
    if cut == 0 || LAYERS - cut > second {
        return Err(format!("full on-device split cannot fit {LAYERS} layers (first fits {first}, second fits {second})").into());
    }
    Ok(cut)
}

fn validate_split(plan: Plan, first: &str, second: &str, cut: usize) -> Result<()> {
    if first.trim().is_empty() || second.trim().is_empty() || first.trim() == second.trim() {
        return Err("two distinct exact device names are required".into());
    }
    if !(1..LAYERS).contains(&cut) || plan.device_layers.is_some() || plan.system_weight_layers != 0
    {
        return Err("split requires a nonempty layer range on both devices, automatic KV placement and no weight spill".into());
    }
    Ok(())
}

/// Inspect one named Vulkan adapter without loading model weights.
pub fn device_profile(name: &str) -> Result<Value> {
    Arena::new_on(STAGING as u64, 0, STAGING, Some(name))?.device_profile()
}

impl Session {
    pub fn open(pack: &Qwen3SourcePack, plan: Plan) -> Result<Self> {
        Self::open_on(pack, plan, None)
    }

    /// A named device takes precedence over the process environment.
    pub fn open_on(pack: &Qwen3SourcePack, plan: Plan, name: Option<&str>) -> Result<Self> {
        Self::open_source(&verified::LoadSource::verified(pack), plan, name)
    }

    fn open_source(
        pack: &verified::LoadSource<'_>,
        plan: Plan,
        name: Option<&str>,
    ) -> Result<Self> {
        let (segment, audit) = Segment::open(pack, plan, Boundary::Whole, name)?;
        Ok(Self::new(segment, None, audit, plan, pack))
    }

    /// Favor the first named device; choose a cut only if both devices
    /// can hold all assigned weights and history in their local budgets.
    pub fn open_split_fit(
        pack: &Qwen3SourcePack,
        plan: Plan,
        first: &str,
        second: &str,
        second_local_bytes: u64,
        second_system_bytes: u64,
    ) -> Result<Self> {
        Self::open_split_source_fit(
            &verified::LoadSource::verified(pack),
            plan,
            first,
            second,
            second_local_bytes,
            second_system_bytes,
        )
    }

    fn open_split_source_fit(
        pack: &verified::LoadSource<'_>,
        plan: Plan,
        first: &str,
        second: &str,
        second_local_bytes: u64,
        second_system_bytes: u64,
    ) -> Result<Self> {
        validate_split(plan, first, second, 1)?;
        let tail = Plan {
            local_bytes: second_local_bytes,
            system_bytes: second_system_bytes,
            ..plan
        };
        let first_fit = split_capacity(pack, plan, first)?;
        let second_fit = split_capacity(pack, tail, second)?;
        let cut = fit_cut(first_fit, second_fit)?;
        let mut session = Self::open_split_source(
            pack,
            plan,
            first,
            second,
            cut,
            second_local_bytes,
            second_system_bytes,
        )?;
        if session.audit["kv_device_layers"] != cut
            || session.audit["second_segment"]["kv_device_layers"] != LAYERS - cut
        {
            return Err("allocated split differs from the full on-device plan".into());
        }
        session.audit["split_policy"] = json!("fill_first_local_kv");
        session.audit["full_layer_capacity"] = json!([first_fit, second_fit]);
        Ok(session)
    }

    /// A single request split over two explicitly chosen Vulkan devices. Each
    /// device owns its KV. The host transfers only the current tile at the cut.
    pub fn open_split(
        pack: &Qwen3SourcePack,
        plan: Plan,
        first: &str,
        second: &str,
        cut: usize,
        second_local_bytes: u64,
        second_system_bytes: u64,
    ) -> Result<Self> {
        Self::open_split_source(
            &verified::LoadSource::verified(pack),
            plan,
            first,
            second,
            cut,
            second_local_bytes,
            second_system_bytes,
        )
    }

    fn open_split_source(
        pack: &verified::LoadSource<'_>,
        plan: Plan,
        first: &str,
        second: &str,
        cut: usize,
        second_local_bytes: u64,
        second_system_bytes: u64,
    ) -> Result<Self> {
        validate_split(plan, first, second, cut)?;
        let tail = Plan {
            local_bytes: second_local_bytes,
            system_bytes: second_system_bytes,
            ..plan
        };
        tail.validate(pack, Boundary::Last(cut))?;
        let (source, mut audit) = Segment::open(pack, plan, Boundary::First(cut), Some(first))?;
        let (dest, tail_audit) = Segment::open(pack, tail, Boundary::Last(cut), Some(second))?;
        audit["second_segment"] = tail_audit;
        audit["split_after_layers"] = json!(cut);
        audit["split_policy"] = json!("fixed_cut");
        audit["hidden_row_bytes"] = json!(DIM * 4);
        audit["handoff"] = json!("staged_fp32_once_per_tile");
        let bridge = Bridge {
            source,
            words: vec![0; plan.tile * DIM],
        };
        Ok(Self::new(dest, Some(bridge), audit, plan, pack))
    }

    fn new(
        final_segment: Segment,
        bridge: Option<Bridge>,
        mut audit: Value,
        plan: Plan,
        pack: &Qwen3SourcePack,
    ) -> Self {
        let geometry = &pack.role_plan().geometry;
        let stop_tokens = geometry.eos_token_ids.clone();
        audit["stop_tokens"] = json!(stop_tokens);
        audit["model_context_rows"] = json!(geometry.context_length);
        let tile = plan.tile;
        Self {
            bridge,
            final_segment,
            capacity: plan.capacity,
            tile,
            audit,
            stop_tokens,
            retained: 0,
            hot: (plan.history == History::RecentF16).then(HotPages::default),
            params: vec![0; plan.history.param_words(tile)],
            inverse: std::array::from_fn(|j| 1.0 / 5_000_000f32.powf(j as f32 / 64.0)),
        }
    }

    pub fn receipt(&self) -> &Value {
        &self.audit
    }
    pub fn stop_tokens(&self) -> &[u32] {
        &self.stop_tokens
    }
    pub fn retained(&self) -> usize {
        self.retained
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn tile(&self) -> usize {
        self.tile
    }

    /// Projection width actually executed by a final prompt submission.
    fn prediction_width(&self, count: usize) -> Result<usize> {
        Ok(self.final_segment.graphs.select(count, true)?.0)
    }

    /// Invalidate the tail; subsequent writes overwrite the cache in causal order.
    /// RecentF16 callers must pin the current prefix here before a speculative
    /// turn. Older arbitrary rewinds may no longer have their FP16 pages.
    pub fn retain_prefix(&mut self, rows: usize) -> Result<()> {
        if rows > self.retained {
            return Err("cannot extend retained context".into());
        }
        if let Some(hot) = &mut self.hot {
            hot.retain(rows)?;
        }
        self.retained = rows;
        Ok(())
    }

    pub fn append(&mut self, tokens: &[u32]) -> Result<()> {
        self.run(tokens, false).map(|_| ())
    }

    /// Last submitted row produces the next token, with one submission per device.
    pub fn predict(&mut self, tokens: &[u32]) -> Result<u32> {
        self.run(tokens, true)
    }

    fn run(&mut self, tokens: &[u32], output: bool) -> Result<u32> {
        if tokens.is_empty()
            || tokens.len() > self.tile
            || tokens.len() > self.capacity - self.retained
            || tokens.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("token or position outside graph capacity".into());
        }
        self.params[0] = self.retained as u32;
        self.params[1] = tokens.len() as u32;
        let mut offset = 2 + self.tile;
        for (i, &token) in tokens.iter().enumerate() {
            self.params[2 + i] = token;
            for inv in self.inverse {
                let (s, c) = ((self.retained + i) as f32 * inv).sin_cos();
                self.params[offset] = s.to_bits();
                self.params[offset + 1] = c.to_bits();
                offset += 2;
            }
        }
        if let Some(hot) = &mut self.hot {
            let slots = hot.tile(self.retained, tokens.len());
            self.params[offset..offset + slots.len()].copy_from_slice(&slots);
            offset += slots.len();
        }
        let params = &self.params[..offset];
        let dest = &mut self.final_segment;
        if let Some(bridge) = &mut self.bridge {
            let source = &mut bridge.source;
            source.submit(params, tokens.len(), output)?;
            let active = &mut bridge.words[..tokens.len() * DIM];
            source.gpu.read(
                source.state.bridge.ok_or("missing transfer output")?,
                active,
            )?;
            dest.gpu
                .write(dest.state.bridge.ok_or("missing transfer input")?, active)?;
        }
        dest.submit(params, tokens.len(), output)?;
        if !output {
            self.retained += tokens.len();
            return Ok(0);
        }
        let mut out = [0u32; 3];
        dest.gpu.read(dest.state.result, &mut out)?;
        if out[1] != 0 || out[0] as usize >= VOCAB || !f32::from_bits(out[2]).is_finite() {
            return Err("invalid Vulkan logits".into());
        }
        self.retained += tokens.len();
        Ok(out[0])
    }
}

fn check_embedding(gpu: &mut Arena, table: &Qwen3Matrix) -> Result<Value> {
    const ROWS: usize = 64;
    let format = WeightPlanes::from_format(table.source().format().name())?;
    let bytes = ROWS * DIM / 32 * format.block_bytes();
    let src = table
        .source()
        .payload()
        .get(..bytes)
        .ok_or("incomplete embedding rows")?;
    let w = gpu.upload(&[&plane_layout(format, &[src], ROWS, DIM)?])?;
    let program = kernel(gpu, &format.embedding(ROWS))?;
    let ids = [0, 1, 62, 63];
    let p = gpu.allocate((ids.len() + 2) * 4, Placement::Mailbox)?;
    let y = gpu.allocate(ids.len() * DIM * 4, Placement::Mailbox)?;
    let graph = unsafe { gpu.record(&[Dispatch(program, [p, w, y, p, p], 5 * ids.len())])? };
    gpu.write(p, &[&[0, ids.len() as u32][..], &ids].concat())?;
    unsafe {
        gpu.replay(graph)?;
    }
    let mut output = vec![0; ids.len() * DIM];
    gpu.read(y, &mut output)?;
    for (id, got) in ids.into_iter().zip(output.chunks_exact(DIM)) {
        let expected = table.decode_row(id as usize)?;
        if expected.len() != DIM
            || got
                .iter()
                .zip(expected)
                .any(|(&word, value)| !value.is_finite() || f32::from_bits(word) != value)
        {
            return Err("tied embedding disagreement with decoded weight reference".into());
        }
    }
    Ok(json!({"rows":ids, "exact_values":output.len(), "valid":true}))
}

fn check_projection(
    gpu: &mut Arena,
    a: &Qwen3Matrix,
    batch: usize,
    splits: usize,
    residual: bool,
) -> Result<Value> {
    // Real MLF rows and independently decoded f32 weights. A partial last tile
    // also checks that workgroups never write unsubmitted prompt rows.
    let rows = 64;
    let inputs = a.input_dim();
    let format = WeightPlanes::from_format(a.source().format().name())?;
    let bytes = rows * inputs / 32 * format.block_bytes();
    let planes = plane_layout(format, &[&a.source().payload()[..bytes]], rows, inputs)?;
    let w = gpu.upload(&[&planes])?;
    let source = format.split_projection(inputs, rows, batch, residual, false, splits);
    let k = kernel(gpu, &source)?;
    let x = gpu.allocate(inputs * batch * 4, Placement::Mailbox)?;
    let y = gpu.allocate(rows * batch * 4, Placement::Mailbox)?;
    let p = gpu.allocate(8, Placement::Mailbox)?;
    let program = unsafe { gpu.record(&[Dispatch(k, [x, w, y, p, p], 2)])? };
    let input: Vec<f32> = (0..inputs * batch)
        .map(|i| (((i * 17 + i / 137) % 149) as f32 - 74.0) * 0.0078125)
        .collect();
    let base = 0.125f32;
    gpu.write(x, &input.iter().map(|x| x.to_bits()).collect::<Vec<_>>())?;
    let expected: Vec<Vec<_>> = (0..rows)
        .map(|r| a.decode_row(r))
        .collect::<std::result::Result<_, _>>()?;
    let mut max_rel = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut worst = 0.0f64;
    for count in [batch, (batch - 1).max(1)] {
        gpu.write(y, &vec![base.to_bits(); rows * batch])?;
        gpu.write(p, &[0, count as u32])?;
        unsafe {
            gpu.replay(program)?;
        }
        let mut values = vec![0u32; rows * batch];
        gpu.read(y, &mut values)?;
        for t in 0..batch {
            for row in 0..rows {
                let got = f32::from_bits(values[t * rows + row]);
                if t >= count {
                    if got != base {
                        return Err("inactive row written".into());
                    }
                    continue;
                }
                let (mut sum, mut norm) = (0.0f64, 0.0f64);
                for (q, v) in expected[row].iter().zip(&input[t * inputs..]) {
                    let z = *q as f64 * *v as f64;
                    sum += z;
                    norm += z.abs();
                }
                if residual {
                    sum += base as f64;
                }
                let delta = (got as f64 - sum).abs();
                if !delta.is_finite() {
                    return Err("nonfinite projection".into());
                }
                max_abs = max_abs.max(delta);
                max_rel = max_rel.max(delta / norm.max(1e-10));
                worst = worst.max(delta / (2e-6 + 2e-6 * norm));
            }
        }
    }
    if worst > 1.0 {
        return Err("projection disagreement with decoded weight reference".into());
    }
    Ok(
        json!({"phase":"projection_check","columns":inputs,"batch":batch,"splits":splits,
        "residual":residual,"max_abs":max_abs,"max_over_l1":max_rel,"valid":true}),
    )
}

#[test]
fn partial_graph_preserves_output_and_active_width() {
    let graphs = GraphSet {
        prompt: vec![(4, (4, 5)), (8, (8, 9)), (16, (16, 17))],
        decode: 1,
    };
    assert!(graphs.select(0, false).is_err());
    assert!(graphs.select(17, true).is_err());
    assert_eq!(graphs.select(1, true).unwrap(), (1, 1));
    for n in 1..=16 {
        let width = if n <= 4 {
            4
        } else if n <= 8 {
            8
        } else {
            16
        };
        assert_eq!(graphs.select(n, false).unwrap(), (width, width));
        if n > 1 {
            assert_eq!(graphs.select(n, true).unwrap(), (width, width + 1));
        }
    }
}

#[test]
fn split_covers_all_layers_once_and_rejects_ambiguous_devices() {
    let plan = Plan {
        local_bytes: 1 << 30,
        system_bytes: 1 << 20,
        tile: 4,
        capacity: 512,
        history: History::PagedF16,
        splits: 4,
        tail_tile: None,
        single_row_splits: None,
        device_layers: None,
        system_weight_layers: 0,
    };
    assert!(plan.validate_graphs().is_ok());
    assert_eq!(plan.single_splits(), 4);
    for n in [0, 1, 4, 5, usize::MAX] {
        assert!(Plan {
            tail_tile: Some(n),
            ..plan
        }
        .validate_graphs()
        .is_err());
    }
    for n in [0, 3, 5, 16, usize::MAX] {
        assert!(Plan {
            single_row_splits: Some(n),
            ..plan
        }
        .validate_graphs()
        .is_err());
    }
    let tuned = Plan {
        tail_tile: Some(2),
        single_row_splits: Some(8),
        ..plan
    };
    assert!(tuned.validate_graphs().is_ok());
    assert_eq!(tuned.single_splits(), 8);
    assert_eq!(plan.prompt_widths().collect::<Vec<_>>(), [4]);
    assert_eq!(
        Plan { tile: 15, ..tuned }
            .prompt_widths()
            .collect::<Vec<_>>(),
        [2, 4, 8, 15]
    );
    for cut in 1..LAYERS {
        validate_split(plan, "card0", "card1", cut).unwrap();
        assert!(Boundary::First(cut)
            .range()
            .chain(Boundary::Last(cut).range())
            .eq(0..LAYERS));
    }
    for (a, b, k) in [
        ("card0", "card0 ", 5),
        ("", "card0", 1),
        ("x", "y", 0),
        ("x", "y", LAYERS),
    ] {
        assert!(validate_split(plan, a, b, k).is_err());
    }
    assert_eq!(choose_layers(9, None, 5, 4).unwrap(), 5);
    assert!(choose_layers(9, None, 4, 4).is_err());
    assert!(validate_split(
        Plan {
            system_weight_layers: 1,
            ..plan
        },
        "a",
        "b",
        1
    )
    .is_err());
    assert!(validate_split(
        Plan {
            device_layers: Some(36),
            ..plan
        },
        "a",
        "b",
        1
    )
    .is_err());
}

#[test]
fn automatic_split_keeps_all_layers_local_and_both_devices_active() {
    assert_eq!(fit_cut(18, 18).unwrap(), 18);
    assert_eq!(fit_cut(19, 30).unwrap(), 19);
    assert_eq!(fit_cut(40, 1).unwrap(), 35);
    assert!(fit_cut(0, 36).is_err());
    assert!(fit_cut(36, 0).is_err());
    assert!(fit_cut(17, 18).is_err());
}

#[test]
fn protected_pages_survive_long_failed_append_and_partial_retry() {
    let mut hot = HotPages::default();
    for first in (0..240).step_by(16) {
        hot.tile(first, 16);
    }
    let parent = hot.tile(240, 15);
    hot.retain(255).unwrap();
    for first in (255..4096).step_by(32) {
        let slots = hot.tile(first, 32);
        assert_ne!(slots[0], slots[1]);
        if first % 128 + 32 > 128 {
            assert_ne!(slots[1], slots[2]);
            assert_ne!(slots[0], slots[2]);
        }
    }
    assert!(hot.retain(768).is_err());
    hot.retain(255).unwrap();
    assert_eq!(&hot.tile(255, 32)[..2], &parent[..2]);
    hot.retain(0).unwrap();
    assert_eq!(hot.pages, [None; HOT_SLOTS]);
    assert_eq!(
        History::RecentF16.layer_bytes(4096),
        4096 * 2112 + 5 * 128 * 4096
    );
}

#[test]
fn placement_fills_device_first_without_implicit_precision_or_context_changes() {
    assert_eq!(choose_layers(LAYERS, None, 48, 0).unwrap(), 36);
    assert_eq!(choose_layers(LAYERS, None, 18, 18).unwrap(), 18);
    assert_eq!(choose_layers(LAYERS, None, 0, 36).unwrap(), 0);
    assert_eq!(choose_layers(LAYERS, Some(4), 33, 32).unwrap(), 4);
    assert!(choose_layers(LAYERS, None, 18, 17).is_err());
    assert!(choose_layers(LAYERS, Some(20), 18, 36).is_err());
    assert!(choose_layers(LAYERS, Some(37), 50, 20).is_err());
    assert_eq!(History::PagedF32.bytes_per_row(), 294912);
    assert_eq!(History::PagedF16.bytes_per_row(), 147456);
    assert_eq!(History::PagedQ8.bytes_per_row(), 76032);
}

/// Run the actual cache writer, attention and reducer on generated rows.
/// No model files, chat, external service or user data are needed.
pub fn check_attention(history: History) -> Result<Value> {
    let mut gpu = Arena::new(16 << 20, 8 << 20, 1 << 20)?;
    let check = attention_check::check(&mut gpu, history)?;
    Ok(
        json!({"schema":"lokai.vulkan.attention-check.v1", "kind":"component_only",
              "device":gpu.stats()["device"], "attention":check, "kv_bytes_per_row":history.bytes_per_row(),
              "model_loaded":false,"production_admission":false}),
    )
}

#[test]
fn batch_crosses_a_fused_projection_boundary_and_rejects_a_short_source() {
    for format in [WeightPlanes::Q4, WeightPlanes::Q8] {
        let stride = 4 * format.block_bytes();
        let bytes: Vec<_> = (0..320 * stride).map(|n| (n % 251) as u8).collect();
        let (a, b) = bytes.split_at(128 * stride);
        assert_eq!(
            plane_batch(format, &[a, b], 128, 64, 128).unwrap(),
            plane_layout(format, &[&bytes[64 * stride..192 * stride]], 128, 128).unwrap()
        );
        assert!(plane_batch(format, &[a, b], 128, 256, 128).is_err());
        assert!(plane_batch(format, &[a, &b[1..]], 128, 0, 64).is_err());
    }
}

#[test]
fn repack_is_a_permutation_including_both_scale_halves_and_fused_slices() {
    for format in [WeightPlanes::Q4, WeightPlanes::Q8] {
        let block_bytes = format.block_bytes();
        let blocks = 4;
        let rows = 128;
        let original: Vec<u8> = (0..rows * blocks * block_bytes)
            .map(|i| ((i * 17) % 251) as u8)
            .collect();
        let (a, b) = original.split_at(original.len() / 2);
        let w = plane_layout(format, &[a, b], rows, blocks * 32).unwrap();
        assert_eq!(w.len(), original.len());
        for r in 0..rows {
            for block in 0..blocks {
                let src = (r * blocks + block) * block_bytes;
                for byte in 0..block_bytes {
                    let d = if byte < 2 {
                        (block * rows + r) * 2 + byte
                    } else {
                        blocks * rows * 2
                            + ((block * format.words() + (byte - 2) / 4) * rows + r) * 4
                            + (byte - 2) % 4
                    };
                    assert_eq!(w[d], original[src + byte]);
                }
            }
        }
        assert!(plane_layout(format, &[a], rows, blocks * 32).is_err());
        assert!(plane_layout(format, &[a, &b[1..]], rows, blocks * 32).is_err());
    }
}
