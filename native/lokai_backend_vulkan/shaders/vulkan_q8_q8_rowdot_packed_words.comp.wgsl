@group(0) @binding(0)
var<storage, read> x_q8: array<u32>;

@group(0) @binding(1)
var<storage, read> packed_q8: array<u32>;

@group(0) @binding(2)
var<storage, read_write> y_out: array<f32>;

@group(0) @binding(3)
var<storage, read> params: array<u32, 4>; // [input_dim, output_dim, rows, reserved]

@group(0) @binding(4)
var<storage, read> x_scales: array<f32>;

const Q8_BLOCK_VALUES: u32 = 32u;
const Q8_BLOCK_BYTES: u32 = 34u;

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

fn load_u16_le(byte_offset: u32) -> u32 {
  let word: u32 = packed_q8[byte_offset >> 2u];
  return select(word & 0xffffu, word >> 16u, (byte_offset & 2u) != 0u);
}

// Q8_0 blocks are 34 bytes, so every other block starts on a half-word.
fn load_u32_le(byte_offset: u32) -> u32 {
  let word_base: u32 = byte_offset >> 2u;
  let low: u32 = packed_q8[word_base];
  if ((byte_offset & 2u) == 0u) {
    return low;
  }
  return (low >> 16u) | (packed_q8[word_base + 1u] << 16u);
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
  let blocks_per_output: u32 = input_dim / Q8_BLOCK_VALUES;
  let packed_output_bytes: u32 = blocks_per_output * Q8_BLOCK_BYTES;
  let weight_base: u32 = output_row * packed_output_bytes;
  let activation_word_row_base: u32 = input_row * (input_dim / 4u);
  let activation_scale_row_base: u32 = input_row * blocks_per_output;

  var result: f32 = 0.0;
  var block: u32 = 0u;
  loop {
    if (block >= blocks_per_output) {
      break;
    }
    let packed_base: u32 = weight_base + block * Q8_BLOCK_BYTES;
    let weight_scale: f32 = f16_bits_to_f32(load_u16_le(packed_base));
    let weight_word_base: u32 = packed_base + 2u;
    let activation_word_base: u32 = activation_word_row_base + block * 8u;
    var dot: i32 = 0;
    var word: u32 = 0u;
    loop {
      if (word >= 8u) {
        break;
      }
      dot = dot + dot4I8Packed(
        load_u32_le(weight_word_base + word * 4u),
        x_q8[activation_word_base + word]
      );
      word = word + 1u;
    }
    result = result + f32(dot) * weight_scale * x_scales[activation_scale_row_base + block];
    block = block + 1u;
  }
  y_out[output_element] = result;
}
