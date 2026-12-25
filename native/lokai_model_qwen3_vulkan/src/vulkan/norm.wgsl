@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    if group.x >= params[1] { return; }
    let base = group.x * 640u;
    var s = 0.0;
    for (var j = i; j < 640u; j += 128u) {
        let v = x[base + j];
        s += dot(v, v);
    }
    part[i] = s;
    for (var k = 64u; k != 0u; k >>= 1u) {
        workgroupBarrier();
        if i < k { part[i] += part[i + k]; }
    }
    workgroupBarrier();
    let gain = inverseSqrt(part[0] / 2560.0 + 1e-6);
    for (var j = i; j < 640u; j += 128u) {
        y[base + j] = x[base + j] * gain * w[j];
    }
}
