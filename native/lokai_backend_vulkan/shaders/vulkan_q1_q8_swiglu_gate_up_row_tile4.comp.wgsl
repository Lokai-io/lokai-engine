@group(0) @binding(0)
var<storage, read> x_q8: array<u32>;

@group(0) @binding(1)
var<storage, read> packed_gate_up_q1: array<u32>;

@group(0) @binding(2)
var<storage, read_write> activated: array<f32>;

@group(0) @binding(3)
var<storage, read> params: array<u32, 4>; // [input_dim, ffn_dim, rows, reserved]

@group(0) @binding(4)
var<storage, read> x_scales: array<f32>;

const Q1_BLOCK_VALUES: u32 = 128u;
const Q1_BLOCK_BYTES: u32 = 18u;
const ROW_TILE: u32 = 4u;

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

fn packed_scale(word0: u32, half_aligned: bool) -> f32 {
  return f16_bits_to_f32(select(word0 & 0xffffu, word0 >> 16u, half_aligned));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let tiled_output: u32 = global_id.x;
  let input_dim: u32 = params[0];
  let ffn_dim: u32 = params[1];
  let rows: u32 = params[2];
  let row_tiles: u32 = (rows + ROW_TILE - 1u) / ROW_TILE;
  if (rows == 0u || input_dim == 0u || tiled_output >= ffn_dim * row_tiles) {
    return;
  }

  let row_tile_index: u32 = tiled_output / ffn_dim;
  let output_row: u32 = tiled_output % ffn_dim;
  let input_row_base: u32 = row_tile_index * ROW_TILE;
  let blocks_per_output: u32 = input_dim / Q1_BLOCK_VALUES;
  let packed_output_bytes: u32 = blocks_per_output * Q1_BLOCK_BYTES;
  let gate_weight_base: u32 = output_row * packed_output_bytes;
  let up_weight_base: u32 = (ffn_dim + output_row) * packed_output_bytes;
  var gate_results: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var up_results: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

  var block: u32 = 0u;
  loop {
    if (block >= blocks_per_output) {
      break;
    }
    let gate_packed_base: u32 = gate_weight_base + block * Q1_BLOCK_BYTES;
    let gate_word_base: u32 = gate_packed_base >> 2u;
    let gate_word0: u32 = packed_gate_up_q1[gate_word_base];
    let gate_word1: u32 = packed_gate_up_q1[gate_word_base + 1u];
    let gate_word2: u32 = packed_gate_up_q1[gate_word_base + 2u];
    let gate_word3: u32 = packed_gate_up_q1[gate_word_base + 3u];
    let gate_word4: u32 = packed_gate_up_q1[gate_word_base + 4u];
    let gate_half: bool = (gate_packed_base & 2u) != 0u;
    let gate_scale: f32 = packed_scale(gate_word0, gate_half);
    let gate_sign0: u32 = select((gate_word0 >> 16u) | (gate_word1 << 16u), gate_word1, gate_half);
    let gate_sign1: u32 = select((gate_word1 >> 16u) | (gate_word2 << 16u), gate_word2, gate_half);
    let gate_sign2: u32 = select((gate_word2 >> 16u) | (gate_word3 << 16u), gate_word3, gate_half);
    let gate_sign3: u32 = select((gate_word3 >> 16u) | (gate_word4 << 16u), gate_word4, gate_half);

    let up_packed_base: u32 = up_weight_base + block * Q1_BLOCK_BYTES;
    let up_word_base: u32 = up_packed_base >> 2u;
    let up_word0: u32 = packed_gate_up_q1[up_word_base];
    let up_word1: u32 = packed_gate_up_q1[up_word_base + 1u];
    let up_word2: u32 = packed_gate_up_q1[up_word_base + 2u];
    let up_word3: u32 = packed_gate_up_q1[up_word_base + 3u];
    let up_word4: u32 = packed_gate_up_q1[up_word_base + 4u];
    let up_half: bool = (up_packed_base & 2u) != 0u;
    let up_scale: f32 = packed_scale(up_word0, up_half);
    let up_sign0: u32 = select((up_word0 >> 16u) | (up_word1 << 16u), up_word1, up_half);
    let up_sign1: u32 = select((up_word1 >> 16u) | (up_word2 << 16u), up_word2, up_half);
    let up_sign2: u32 = select((up_word2 >> 16u) | (up_word3 << 16u), up_word3, up_half);
    let up_sign3: u32 = select((up_word3 >> 16u) | (up_word4 << 16u), up_word4, up_half);

    var local_row: u32 = 0u;
    loop {
      if (local_row >= ROW_TILE) {
        break;
      }
      let input_row: u32 = input_row_base + local_row;
      if (input_row < rows) {
        let activation_word_base: u32 = input_row * (input_dim / 4u) + block * 32u;
        let activation_scale_base: u32 = input_row * (input_dim / 32u) + block * 4u;
        var gate_dot: f32 = 0.0;
        var up_dot: f32 = 0.0;
        gate_dot = accumulate_sign_word(gate_dot, gate_sign0, activation_word_base, x_scales[activation_scale_base]);
        gate_dot = accumulate_sign_word(gate_dot, gate_sign1, activation_word_base + 8u, x_scales[activation_scale_base + 1u]);
        gate_dot = accumulate_sign_word(gate_dot, gate_sign2, activation_word_base + 16u, x_scales[activation_scale_base + 2u]);
        gate_dot = accumulate_sign_word(gate_dot, gate_sign3, activation_word_base + 24u, x_scales[activation_scale_base + 3u]);
        up_dot = accumulate_sign_word(up_dot, up_sign0, activation_word_base, x_scales[activation_scale_base]);
        up_dot = accumulate_sign_word(up_dot, up_sign1, activation_word_base + 8u, x_scales[activation_scale_base + 1u]);
        up_dot = accumulate_sign_word(up_dot, up_sign2, activation_word_base + 16u, x_scales[activation_scale_base + 2u]);
        up_dot = accumulate_sign_word(up_dot, up_sign3, activation_word_base + 24u, x_scales[activation_scale_base + 3u]);
        gate_results[local_row] = gate_results[local_row] + gate_scale * gate_dot;
        up_results[local_row] = up_results[local_row] + up_scale * up_dot;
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
      let gate: f32 = gate_results[local_row];
      let silu: f32 = gate / (1.0 + exp(-gate));
      activated[input_row * ffn_dim + output_row] = silu * up_results[local_row];
    }
    local_row = local_row + 1u;
  }
}
