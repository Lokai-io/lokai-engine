@group(0) @binding(0) var<storage, read> x_q8: array<u32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32, 4>;
@group(0) @binding(4) var<storage, read> scales: array<f32>;

const ROW_TILE: u32 = 1u;
const WIDTH: u32 = 64u;
var<workgroup> partials: array<f32, WIDTH * ROW_TILE>;

fn load_word(offset: u32) -> u32 {
  let index = offset >> 2u;
  if ((offset & 2u) == 0u) { return weights[index]; }
  return (weights[index] >> 16u) | (weights[index + 1u] << 16u);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32,
        @builtin(num_workgroups) groups: vec3<u32>) {
  let input_dim = params[0];
  let output_dim = params[1];
  let rows = params[2];
  let blocks = input_dim / 32u;
  let count = ((rows + ROW_TILE - 1u) / ROW_TILE) * output_dim;
  // Grid-stride ownership keeps dispatch bounded by the physical device, not rows.
  for (var item = group.x; item < count; item += groups.x) {
    let output_row = item % output_dim;
    let row_base = (item / output_dim) * ROW_TILE;
    let source_base = output_row * blocks * 34u;
    var accum: array<f32, ROW_TILE>;
    // Eight adjacent lanes load one contiguous packed Q8 block.
    for (var block = lane / 8u; block < blocks; block += WIDTH / 8u) {
      let packed_base = source_base + block * 34u;
      let packed_scale = (weights[packed_base >> 2u] >> ((packed_base & 2u) * 8u)) & 65535u;
      let weight_scale = unpack2x16float(packed_scale).x;
      let weight_word = load_word(packed_base + 2u + (lane % 8u) * 4u);
      for (var row = 0u; row < ROW_TILE; row += 1u) {
        let input_row = row_base + row;
        if (input_row < rows) {
          let word = x_q8[input_row * (input_dim / 4u) + block * 8u + lane % 8u];
          accum[row] += f32(dot4I8Packed(weight_word, word)) * weight_scale * scales[input_row * blocks + block];
        }
      }
    }
    for (var row = 0u; row < ROW_TILE; row += 1u) {
      partials[row * WIDTH + lane] = accum[row];
    }
    workgroupBarrier();
    for (var stride = WIDTH / 2u; stride > 0u; stride /= 2u) {
      if (lane < stride) {
        for (var row = 0u; row < ROW_TILE; row += 1u) {
          partials[row * WIDTH + lane] += partials[row * WIDTH + lane + stride];
        }
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      for (var row = 0u; row < ROW_TILE; row += 1u) {
        if (row_base + row < rows) {
          output[(row_base + row) * output_dim + output_row] = partials[row * WIDTH];
        }
      }
    }
    workgroupBarrier();
  }
}
