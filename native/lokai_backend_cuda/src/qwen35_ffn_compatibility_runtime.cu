extern "C" __global__ void lokai_ffn_silu_mul_f32(
    const float* gate,
    const float* __restrict__ up,
    float* out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long gate_s0,
    unsigned long long gate_s1,
    unsigned long long up_s0,
    unsigned long long up_s1,
    unsigned long long out_s0,
    unsigned long long out_s1
) {
    for (unsigned long long row = blockIdx.y; row < rows; row += gridDim.y) {
        unsigned long long gate_row = row * gate_s0;
        unsigned long long up_row = row * up_s0;
        unsigned long long out_row = row * out_s0;
        unsigned long long col_stride = gridDim.x * (unsigned long long)blockDim.x;
        for (unsigned long long col = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
             col < cols;
             col += col_stride) {
            float g = gate[gate_row + col * gate_s1];
            float sig = 1.0f / (1.0f + expf(-g));
            out[out_row + col * out_s1] = (g * sig) * up[up_row + col * up_s1];
        }
    }
}
