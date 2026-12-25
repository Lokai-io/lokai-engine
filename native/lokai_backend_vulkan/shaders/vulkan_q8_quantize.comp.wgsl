@group(0) @binding(0)
var<storage, read> x_in: array<f32>;

@group(0) @binding(1)
var<storage, read> reserved_input: array<u32>;

@group(0) @binding(2)
var<storage, read_write> x_q8: array<u32>;

@group(0) @binding(3)
var<storage, read> params: array<u32, 4>; // [input_dim, rows, reserved, reserved]

@group(0) @binding(4)
var<storage, read_write> x_scales: array<f32>;

const Q8_BLOCK_VALUES: u32 = 32u;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let block: u32 = global_id.x;
  let input_dim: u32 = params[0];
  let rows: u32 = params[1];
  let blocks_per_row: u32 = input_dim / Q8_BLOCK_VALUES;
  let block_count: u32 = blocks_per_row * rows;
  if (input_dim == 0u || rows == 0u || block >= block_count) {
    return;
  }

  let input_base: u32 = block * Q8_BLOCK_VALUES;
  var maximum: f32 = 0.0;
  var element: u32 = 0u;
  loop {
    if (element >= Q8_BLOCK_VALUES) {
      break;
    }
    maximum = max(maximum, abs(x_in[input_base + element]));
    element = element + 1u;
  }
  let scale: f32 = maximum / 127.0;
  x_scales[block] = scale;

  let output_word_base: u32 = block * 8u;
  var word_index: u32 = 0u;
  loop {
    if (word_index >= 8u) {
      break;
    }
    var packed: u32 = 0u;
    var lane: u32 = 0u;
    loop {
      if (lane >= 4u) {
        break;
      }
      let value: f32 = x_in[input_base + word_index * 4u + lane];
      let quantized: i32 = select(
        0,
        i32(round(clamp(value / scale, -127.0, 127.0))),
        scale > 0.0
      );
      packed = packed | ((u32(quantized) & 255u) << (lane * 8u));
      lane = lane + 1u;
    }
    x_q8[output_word_base + word_index] = packed;
    word_index = word_index + 1u;
  }
}
