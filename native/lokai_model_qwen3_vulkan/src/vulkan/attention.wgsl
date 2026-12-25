// Online softmax per query head. Cache length is not a workgroup-size limit.
@group(0) @binding(0) var<storage, read> query: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cache: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
var<workgroup> q: array<vec4<f32>, 32>;
var<workgroup> scores: array<f32, 128>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let t = g.x / 32u;
    if t >= params[1] { return; }
    let count = params[0] + t + 1u;
    let kv = (g.x % 32u / 4u) * 32u;
    if i < 32u { q[i] = query[g.x * 32u + i]; }
    workgroupBarrier();
    var m = -3.4e38;
    var denom = 0.0;
    var weighted = 0.0;
    for (var start = 0u; start < count; start += 128u) {
        let row = start + i;
        var s = -3.4e38;
        if row < count {
            var dot_qk = 0.0;
            for (var j = 0u; j < 32u; j++) {
                dot_qk += dot(q[j], cache[row * 512u + kv + j]);
            }
            s = dot_qk * 0.08838834764831845;
        }
        part[i] = s;
        for (var k = 64u; k != 0u; k >>= 1u) {
            workgroupBarrier();
            if i < k { part[i] = max(part[i], part[i + k]); }
        }
        workgroupBarrier();
        let next = max(m, part[0]);
        let rescale = exp(m - next);
        scores[i] = exp(s - next);
        workgroupBarrier();
        denom *= rescale;
        weighted *= rescale;
        for (var j = 0u; j < min(128u, count - start); j++) {
            let value = cache[(start + j) * 512u + 256u + kv + i / 4u];
            denom += scores[j];
            weighted = fma(scores[j], value[i % 4u], weighted);
        }
        m = next;
        workgroupBarrier();
    }
    y[g.x * 128u + i] = weighted / denom;
}
