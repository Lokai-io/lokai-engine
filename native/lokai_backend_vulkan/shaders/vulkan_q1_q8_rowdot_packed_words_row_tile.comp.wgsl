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
const ROW_TILE: u32 = 2u;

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

fn accumulate_sign_word(
  initial: f32,
  signs: u32,
  activation_word_base: u32,
  activation_scale: f32,
) -> f32 {
  var result: f32 = initial;
  let sign0: u32 = signs & 255u;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign0 & 15u], x_q8[activation_word_base])) *
    activation_scale;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign0 >> 4u], x_q8[activation_word_base + 1u])) *
    activation_scale;
  let sign1: u32 = (signs >> 8u) & 255u;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign1 & 15u], x_q8[activation_word_base + 2u])) *
    activation_scale;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign1 >> 4u], x_q8[activation_word_base + 3u])) *
    activation_scale;
  let sign2: u32 = (signs >> 16u) & 255u;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign2 & 15u], x_q8[activation_word_base + 4u])) *
    activation_scale;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign2 >> 4u], x_q8[activation_word_base + 5u])) *
    activation_scale;
  let sign3: u32 = signs >> 24u;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign3 & 15u], x_q8[activation_word_base + 6u])) *
    activation_scale;
  result = result +
    f32(dot4I8Packed(Q1_SIGN_WORDS[sign3 >> 4u], x_q8[activation_word_base + 7u])) *
    activation_scale;
  return result;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let tiled_output: u32 = global_id.x;
  let input_dim: u32 = params[0];
  let output_dim: u32 = params[1];
  let rows: u32 = params[2];
  let row_tiles: u32 = (rows + ROW_TILE - 1u) / ROW_TILE;
  let tiled_output_elements: u32 = output_dim * row_tiles;
  if (rows == 0u || input_dim == 0u || tiled_output >= tiled_output_elements) {
    return;
  }
  let row_tile_index: u32 = tiled_output / output_dim;
  let output_row: u32 = tiled_output % output_dim;
  let input_row_base: u32 = row_tile_index * ROW_TILE;

  let blocks_per_output: u32 = input_dim / Q1_BLOCK_VALUES;
  let packed_output_bytes: u32 = blocks_per_output * Q1_BLOCK_BYTES;
  let weight_base: u32 = output_row * packed_output_bytes;
  var results: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var block: u32 = 0u;
  loop {
    if (block >= blocks_per_output) {
      break;
    }
    let packed_base: u32 = weight_base + block * Q1_BLOCK_BYTES;
    let word_base: u32 = packed_base >> 2u;
    let word0: u32 = packed_q1[word_base];
    let word1: u32 = packed_q1[word_base + 1u];
    let word2: u32 = packed_q1[word_base + 2u];
    let word3: u32 = packed_q1[word_base + 3u];
    let word4: u32 = packed_q1[word_base + 4u];
    let half_aligned: bool = (packed_base & 2u) != 0u;
    let scale_bits: u32 = select(word0 & 0xffffu, word0 >> 16u, half_aligned);
    let weight_scale: f32 = f16_bits_to_f32(scale_bits);
    let sign_group0: u32 = select((word0 >> 16u) | (word1 << 16u), word1, half_aligned);
    let sign_group1: u32 = select((word1 >> 16u) | (word2 << 16u), word2, half_aligned);
    let sign_group2: u32 = select((word2 >> 16u) | (word3 << 16u), word3, half_aligned);
    let sign_group3: u32 = select((word3 >> 16u) | (word4 << 16u), word4, half_aligned);

    var local_row: u32 = 0u;
    loop {
      if (local_row >= ROW_TILE) {
        break;
      }
      let input_row: u32 = input_row_base + local_row;
      if (input_row < rows) {
        let activation_word_base: u32 = input_row * (input_dim / 4u) + block * 32u;
        let activation_scale_base: u32 = input_row * (input_dim / 32u) + block * 4u;
        var block_dot: f32 = 0.0;
        block_dot = accumulate_sign_word(
          block_dot, sign_group0, activation_word_base, x_scales[activation_scale_base]
        );
        block_dot = accumulate_sign_word(
          block_dot, sign_group1, activation_word_base + 8u, x_scales[activation_scale_base + 1u]
        );
        block_dot = accumulate_sign_word(
          block_dot, sign_group2, activation_word_base + 16u, x_scales[activation_scale_base + 2u]
        );
        block_dot = accumulate_sign_word(
          block_dot, sign_group3, activation_word_base + 24u, x_scales[activation_scale_base + 3u]
        );
        results[local_row] = results[local_row] + weight_scale * block_dot;
      }
      local_row = local_row + 1u;
    }
    block = block + 1u;
  }

  var local_row: u32 = 0u;
  loop {
    if (local_row >= ROW_TILE) {
      break;
    }
    let input_row: u32 = input_row_base + local_row;
    if (input_row < rows) {
      y_out[input_row * output_dim + output_row] = results[local_row];
    }
    local_row = local_row + 1u;
  }
}
