@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> norms: array<f32>;
@group(0) @binding(2) var<storage, read_write> query: array<f32>;
@group(0) @binding(3) var<storage, read_write> cache: array<$WORD>;
@group(0) @binding(4) var<storage, read> params: array<u32>;
var<workgroup> part: array<f32, 64>;
$SHARED
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let t = g.x / 40u;
    if t >= params[1] { return; }
    let head = g.x % 40u;
    let offset = t * 6144u + head * 128u + i;
    let a = qkv[offset];
    let b = qkv[offset + 64u];
    part[i] = a * a + b * b;
    for (var k = 32u; k != 0u; k >>= 1u) {
        workgroupBarrier();
        if i < k { part[i] += part[i + k]; }
    }
    workgroupBarrier();
    let gain = inverseSqrt(part[0] / 128.0 + 1e-6);
    let norm = select(0u, 128u, head >= 32u) + i;
    let left = a * gain * norms[norm];
    let right = b * gain * norms[norm + 64u];
    let trig = 2u + $TILEu + t * 128u + 2u * i;
    let sn = bitcast<f32>(params[trig]);
    let cs = bitcast<f32>(params[trig + 1u]);
    let r0 = left * cs - right * sn;
    let r1 = right * cs + left * sn;
    if head < 32u {
        let dst = t * 4096u + head * 128u + i;
        query[dst] = r0;
        query[dst + 64u] = r1;
    } else {
        $WRITE
    }
}
