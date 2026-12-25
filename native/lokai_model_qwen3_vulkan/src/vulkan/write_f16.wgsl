// Neighboring lanes write the low and high halves of a head together.
// No arithmetic is performed at half precision.
let pos = params[0] + t;
let base = ((head - 32u) * $PAGESu + pos / 128u) * 16384u;
let row = pos % 128u;
let key = base + (i / 4u) * 512u + row * 4u + (i % 4u);
let value = base + 8192u + row * 64u + i;
cache[key] = pack2x16float(vec2<f32>(r0, r1));
cache[value] = pack2x16float(vec2<f32>(qkv[offset+1024u], qkv[offset+1088u]));
