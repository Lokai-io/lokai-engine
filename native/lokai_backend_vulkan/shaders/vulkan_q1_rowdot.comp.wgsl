@group(0) @binding(0)
var<storage, read> x_in: array<f32>;

@group(0) @binding(1)
var<storage, read> packed_q1: array<u32>;

@group(0) @binding(2)
var<storage, read_write> y_out: array<f32>;

@group(0) @binding(3)
var<storage, read> params: array<u32, 4>; // [input_dim, output_dim, rows, reserved]

@group(0) @binding(4)
var<storage, read> reserved_buffer: array<u32>;

const Q1_BLOCK_VALUES: u32 = 128u;
const Q1_BLOCK_BYTES: u32 = 18u;
const WORKGROUP_SIZE: u32 = 64u;

fn packed_byte(byte_index: u32) -> u32 {
  let word: u32 = packed_q1[byte_index >> 2u];
  let shift: u32 = (byte_index & 3u) << 3u;
  return (word >> shift) & 255u;
}

fn f16_bits_to_f32(bits: u32) -> f32 {
  let sign: u32 = (bits & 0x8000u) << 16u;
  var exponent: u32 = (bits >> 10u) & 0x1fu;
  var mantissa: u32 = bits & 0x03ffu;
  if (exponent == 0u) {
    if (mantissa == 0u) {
      return bitcast<f32>(sign);
    }
    var normalized_exponent: i32 = -14;
    loop {
      if ((mantissa & 0x0400u) != 0u) {
        break;
      }
      mantissa = mantissa << 1u;
      normalized_exponent = normalized_exponent - 1;
    }
    mantissa = mantissa & 0x03ffu;
    let f32_exponent: u32 = u32(normalized_exponent + 127);
    return bitcast<f32>(sign | (f32_exponent << 23u) | (mantissa << 13u));
  }
  if (exponent == 31u) {
    return bitcast<f32>(sign | 0x7f800000u | (mantissa << 13u));
  }
  exponent = exponent + 112u;
  return bitcast<f32>(sign | (exponent << 23u) | (mantissa << 13u));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let output_element: u32 = global_id.x;
  let input_dim: u32 = params[0];
  let output_dim: u32 = params[1];
  let rows: u32 = params[2];
  let output_elements: u32 = output_dim * rows;
  if (rows == 0u || input_dim == 0u || output_element >= output_elements) {
    return;
  }
  let input_row: u32 = output_element / output_dim;
  let output_row: u32 = output_element % output_dim;

  let blocks_per_output: u32 = input_dim / Q1_BLOCK_VALUES;
  let packed_output_bytes: u32 = blocks_per_output * Q1_BLOCK_BYTES;
  let weight_base: u32 = output_row * packed_output_bytes;
  var dot: f32 = 0.0;
  var block: u32 = 0u;
  loop {
    if (block >= blocks_per_output) {
      break;
    }
    let packed_base: u32 = weight_base + block * Q1_BLOCK_BYTES;
    let scale_bits: u32 = packed_byte(packed_base) | (packed_byte(packed_base + 1u) << 8u);
    let scale: f32 = f16_bits_to_f32(scale_bits);
    let input_base: u32 = input_row * input_dim + block * Q1_BLOCK_VALUES;
    var block_sum: f32 = 0.0;
    var element: u32 = 0u;
    loop {
      if (element >= Q1_BLOCK_VALUES) {
        break;
      }
      let sign_byte: u32 = packed_byte(packed_base + 2u + (element >> 3u));
      let positive: bool = ((sign_byte >> (element & 7u)) & 1u) != 0u;
      let weight: f32 = select(-1.0, 1.0, positive);
      block_sum = block_sum + x_in[input_base + element] * weight;
      element = element + 1u;
    }
    dot = dot + scale * block_sum;
    block = block + 1u;
  }
  y_out[output_element] = dot;
}
