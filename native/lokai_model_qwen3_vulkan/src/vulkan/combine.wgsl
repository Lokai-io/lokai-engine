@group(0) @binding(0) var<storage, read> chunks: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
const pages = $PAGESu;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let t = g.x / 8u;
    if t >= params[1] { return; }
    let live = 1u + (params[0] + t) / 128u;
    let base = g.x * pages * 130u;
    var m = chunks[base];
    var d = chunks[base+1u];
    var a = chunks[base+2u+i];
    for (var j = 1u; j < live; j++) {
        let offset = base + j * 130u;
        let peak = chunks[offset];
        let next = max(m,peak);
        let l = exp(m-next);
        let r = exp(peak-next);
        a = a*l + chunks[offset+2u+i]*r;
        d = d*l + chunks[offset+1u]*r;
        m = next;
    }
    let o = g.x * 512u + i;
    let res = a / d;
    y[o] = res.x;
    y[o+128u] = res.y;
    y[o+256u] = res.z;
    y[o+384u] = res.w;
}
