@group(0) @binding(0)
var<storage, read> gate_up: array<f32>;

@group(0) @binding(1)
var<storage, read> reserved_input: array<u32>;

@group(0) @binding(2)
var<storage, read_write> activated: array<f32>;

@group(0) @binding(3)
var<storage, read> params: array<u32, 4>; // [ffn_dim, rows, reserved, reserved]

@group(0) @binding(4)
var<storage, read> reserved_scales: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let element: u32 = global_id.x;
  let ffn_dim: u32 = params[0];
  let rows: u32 = params[1];
  let elements: u32 = ffn_dim * rows;
  if (ffn_dim == 0u || rows == 0u || element >= elements) {
    return;
  }
  let input_row: u32 = element / ffn_dim;
  let feature: u32 = element % ffn_dim;
  let row_base: u32 = input_row * ffn_dim * 2u;
  let gate: f32 = gate_up[row_base + feature];
  let up: f32 = gate_up[row_base + ffn_dim + feature];
  let silu: f32 = gate / (1.0 + exp(-gate));
  activated[element] = silu * up;
}
