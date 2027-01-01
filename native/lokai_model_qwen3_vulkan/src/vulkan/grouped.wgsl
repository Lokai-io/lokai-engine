// One workgroup per 128 cached rows and KV head. The four query heads
// share every fetched word. All positions up to the current row participate.
@group(0) @binding(0) var<storage, read> query: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cache: array<$WORD>;
@group(0) @binding(2) var<storage, read_write> chunks: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

const pages = $PAGESu;
var<workgroup> q: array<vec4<f32>, 128>;
var<workgroup> scores: array<vec4<f32>, 128>;

fn dots(j: u32, key: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(dot(q[j], key),dot(q[j+32u], key),
                     dot(q[j+64u], key),dot(q[j+96u], key));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let page = g.x % pages;
    let head = g.x / pages;
    let t = head / 8u;
    let count = params[0] + t + 1u;
    let first = page * 128u;
    if t >= params[1] || first >= count { return; }
    let rows = min(128u, count - first);
    let base = ((head % 8u) * pages + page) * $STRIDEu;
    $PAGE_SETUP
    let dst = g.x * 130u;
    q[i] = query[head * 128u + i];
    workgroupBarrier();
    var logits = vec4<f32>(-3.4e38);
    if i < rows {
        var total = vec4<f32>(0.0);
        $KEYS
        logits = total * 0.08838834764831845;
    }
    scores[i] = logits;
    for (var k = 64u; k != 0u; k >>= 1u) {
        workgroupBarrier();
        if i < k { scores[i] = max(scores[i], scores[i+k]); }
    }
    workgroupBarrier();
    let peak = scores[0];
    workgroupBarrier();
    scores[i] = exp(logits - peak);
    workgroupBarrier();
    var weighted = vec4<f32>(0.0);
    var denom = vec4<f32>(0.0);
    for (var j = 0u; j < rows; j++) {
        $READ_VALUE
        denom += scores[j];
        weighted = fma(scores[j], vec4<f32>(value), weighted);
    }
    if i == 0u {
        chunks[dst] = peak;
        chunks[dst+1u] = denom;
    }
    chunks[dst + 2u + i] = weighted;
}
