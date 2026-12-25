@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<u32>;
var<workgroup> best: array<f32, 256>;
var<workgroup> ids: array<u32, 256>;
var<workgroup> invalid: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) i: u32) {
    var top = -3.4e38;
    var id = i;
    var bad = 0u;
    for (var j = i; j < 151936u; j += 256u) {
        let score = logits[j];
        if (bitcast<u32>(score) & 0x7f800000u) == 0x7f800000u { bad++; }
        if score > top {
            top = score;
            id = j;
        }
    }
    best[i] = top;
    ids[i] = id;
    invalid[i] = bad;
    for (var k = 128u; k != 0u; k >>= 1u) {
        workgroupBarrier();
        if i < k {
            if best[i + k] > best[i] || (best[i + k] == best[i] && ids[i + k] < ids[i]) {
                best[i] = best[i + k];
                ids[i] = ids[i + k];
            }
            invalid[i] += invalid[i + k];
        }
    }
    if i == 0u {
        result[0] = ids[0];
        result[1] = invalid[0];
        result[2] = bitcast<u32>(best[0]);
    }
}
