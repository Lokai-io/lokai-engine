@group(0) @binding(0)
var<storage, read> x_q8: array<u32>;

@group(0) @binding(1)
var<storage, read> packed_q1: array<u32>;

@group(0) @binding(2)
var<storage, read_write> y_out: array<f32>;

@group(0) @binding(3)
var<storage, read> params: array<u32, 4>; // [input_dim, output_dim, rows, reserved]

@group(0) @binding(4)
var<storage, read> x_scales: array<f32>;

const Q1_BLOCK_VALUES: u32 = 128u;
const Q1_BLOCK_BYTES: u32 = 18u;
const WORKGROUP_WIDTH: u32 = 64u;

var<workgroup> block_terms: array<f32, 64>;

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
    return bitcast<f32>(
      sign | (u32(normalized_exponent + 127) << 23u) | (mantissa << 13u)
    );
  }
  if (exponent == 31u) {
    return bitcast<f32>(sign | 0x7f800000u | (mantissa << 13u));
  }
  exponent = exponent + 112u;
  return bitcast<f32>(sign | (exponent << 23u) | (mantissa << 13u));
}

const Q1_SIGN_WORDS: array<u32, 16> = array<u32, 16>(
  0xffffffffu, 0xffffff01u, 0xffff01ffu, 0xffff0101u,
  0xff01ffffu, 0xff01ff01u, 0xff0101ffu, 0xff010101u,
  0x01ffffffu, 0x01ffff01u, 0x01ff01ffu, 0x01ff0101u,
  0x0101ffffu, 0x0101ff01u, 0x010101ffu, 0x01010101u,
);

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let output_row: u32 = workgroup_id.x;
  let lane: u32 = local_id.x;
  let input_dim: u32 = params[0];
  let output_dim: u32 = params[1];
  let rows: u32 = params[2];
  let blocks_per_output: u32 = input_dim / Q1_BLOCK_VALUES;
  var term: f32 = 0.0;

  if (
    rows == 1u && input_dim != 0u && output_row < output_dim &&
    blocks_per_output <= WORKGROUP_WIDTH && lane < blocks_per_output
  ) {
    let packed_output_bytes: u32 = blocks_per_output * Q1_BLOCK_BYTES;
    let packed_base: u32 =
      output_row * packed_output_bytes + lane * Q1_BLOCK_BYTES;
    let scale_bits: u32 =
      packed_byte(packed_base) | (packed_byte(packed_base + 1u) << 8u);
    let weight_scale: f32 = f16_bits_to_f32(scale_bits);
    var block_dot: f32 = 0.0;
    var scale_group: u32 = 0u;
    loop {
      if (scale_group >= 4u) {
        break;
      }
      let activation_scale: f32 = x_scales[lane * 4u + scale_group];
      let sign_byte_base: u32 = packed_base + 2u + scale_group * 4u;
      let activation_word_base: u32 = lane * 32u + scale_group * 8u;
      var sign_pair: u32 = 0u;
      loop {
        if (sign_pair >= 4u) {
          break;
        }
        let sign_byte: u32 = packed_byte(sign_byte_base + sign_pair);
        let activation_word_index: u32 = activation_word_base + sign_pair * 2u;
        block_dot = block_dot +
          f32(dot4I8Packed(Q1_SIGN_WORDS[sign_byte & 15u], x_q8[activation_word_index])) *
          activation_scale;
        block_dot = block_dot +
          f32(dot4I8Packed(Q1_SIGN_WORDS[sign_byte >> 4u], x_q8[activation_word_index + 1u])) *
          activation_scale;
        sign_pair = sign_pair + 1u;
      }
      scale_group = scale_group + 1u;
    }
    term = weight_scale * block_dot;
  }

  block_terms[lane] = term;
  workgroupBarrier();

  if (lane == 0u && rows == 1u && input_dim != 0u && output_row < output_dim) {
    var result: f32 = 0.0;
    var block: u32 = 0u;
    loop {
      if (block >= blocks_per_output) {
        break;
      }
      result = result + block_terms[block];
      block = block + 1u;
    }
    y_out[output_row] = result;
  }
}
