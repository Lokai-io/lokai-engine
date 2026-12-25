@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4<f32>>;
const rows = $ROWSu;
const blocks = 80u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x / 320u;
    if t >= params[1] { return; }
    let row = params[2u + t];
    let b = id.x % 320u / 4u;
    let j = id.x % 4u;
    let d = unpack2x16float(w[b * (rows / 2u) + row / 2u] >> ((row & 1u) * 16u)).x;
    let shifts = vec4<u32>(0u, 8u, 16u, 24u);
    $DECODE
    let idx = (t * blocks + b) * 8u + j;
    x[idx] = d * lo;
    x[idx + 4u] = d * hi;
}
