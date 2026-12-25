@group(0) @binding(0) var<storage, read> gate_up: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> ff: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x / 2432u;
    if t >= params[1] { return; }
    let idx = id.x + t * 2432u;
    let g = gate_up[idx];
    ff[id.x] = (g / (vec4<f32>(1.0) + exp(-g))) * gate_up[idx + 2432u];
}
