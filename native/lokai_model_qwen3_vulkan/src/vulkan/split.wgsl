// A column of 32 output lanes reads consecutive words from each plane.
// Independent splits traverse disjoint input blocks then reduce on chip.
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

const rows = $ROWSu;
const blocks = $BLOCKSu;
const splits = $SPLITSu;
const add_residual = $ADD;
const final_row = $HEAD;
const shifts = vec4<u32>(0u, 8u, 16u, 24u);
var<workgroup> scratch: array<f32, 32u * splits>;

@compute @workgroup_size(32, splits)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let row = g.x * 32u + id.x;
    let first = select(0u, params[1] - 1u, final_row);
    let tid = id.y * 32u + id.x;
    $SUM
    for (var b = id.y; b < blocks; b += splits) {
        let scale_word = w[b * (rows / 2u) + row / 2u];
        let d = unpack2x16float(scale_word >> ((row & 1u) * 16u)).x;
        $TMP
        for (var j = 0u; j < 4u; j++) {
            $DECODE
            let idx = (first * blocks + b) * 8u + j;
            $ACC
        }
        $MERGE
    }
    $STORE
}
