for (var j = 0u; j < 16u; j++) {
    let word = cache[base + j * 128u + i];
    let a = unpack2x16float(word.x);
    let b = unpack2x16float(word.y);
    let c = unpack2x16float(word.z);
    let d = unpack2x16float(word.w);
    let low = vec4<f32>(a.x,b.x,c.x,d.x);
    let high = vec4<f32>(a.y,b.y,c.y,d.y);
    total += dots(j,low) + dots(j+16u,high);
}
