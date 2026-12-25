// Use independent key and value scales per position and KV head.
// No other row can rescale an existing row, including on prefix reuse.
let v0 = qkv[offset + 1024u];
let v1 = qkv[offset + 1088u];
pairs[i] = vec4<f32>(r0, r1, v0, v1);
limits[i] = max(abs(vec2<f32>(r0,v0)), abs(vec2<f32>(r1,v1)));
for (var k = 32u; k != 0u; k >>= 1u) {
    workgroupBarrier();
    if i < k { limits[i] = max(limits[i], limits[i+k]); }
}
workgroupBarrier();
if i < 32u {
    let pos = params[0] + t;
    let base = ((head - 32u) * $PAGESu + pos / 128u) * 8448u;
    let row = pos % 128u;
    let scale = max(limits[0], vec2<f32>(1e-20));
    if i == 0u {
        cache[base + 8192u + row] = bitcast<u32>(scale.x);
        cache[base + 8320u + row] = bitcast<u32>(scale.y);
    }
    let a = (i % 16u) * 4u;
    let b = i / 16u;
    let key = vec4<f32>(pairs[a][b],pairs[a+1u][b],pairs[a+2u][b],pairs[a+3u][b]);
    let val = vec4<f32>(pairs[a][b+2u],pairs[a+1u][b+2u],pairs[a+2u][b+2u],pairs[a+3u][b+2u]);
    cache[base + i * 128u + row] = pack4x8snorm(key / scale.x);
    cache[base + 4096u + row * 32u + i] = pack4x8snorm(val / scale.y);
}
