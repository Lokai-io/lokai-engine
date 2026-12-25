// Differential-only variants: none of these symbols is bound for production.
#include <cuda_fp16.h>

__device__ __forceinline__ int q8_probe_dp4a(int a, int b, int c) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(c));
    return result;
}

template<int Layout>
__device__ __forceinline__ void q8_cell_probe(
    const unsigned char* __restrict__ packed, const signed char* __restrict__ q8,
    const float* __restrict__ scales, float* __restrict__ output,
    unsigned long long rows, float alpha, float beta
) {
    unsigned lane = threadIdx.x & 31;
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned char* w = packed + row * 2176ULL;
    const int* data = reinterpret_cast<const int*>(w);
    const int4* x = reinterpret_cast<const int4*>(q8);
    float sum = 0;
#pragma unroll
    for (int tile = 0; tile < 64; tile += 32) {
        const int b = tile + lane;
        const int4 a = x[b * 2], c = x[b * 2 + 1];
        int v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        int lo = 0, hi = 0;
        int r[8];
        if (Layout == 0) {
            const int base = (b * 17 + 1) >> 1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned left = data[base + j];
                unsigned right = data[base + j + (b != 63)];
                r[j] = (int)__funnelshift_r(left, right, (1 - (b & 1)) << 4);
            }
        } else if (Layout == 1 || Layout == 3) {
            int idx = Layout == 1 ? b * 2 : tile * 2 + lane;
            int4 u = reinterpret_cast<const int4*>(data)[idx];
            int4 t = reinterpret_cast<const int4*>(data)[idx + (Layout == 1 ? 1 : 32)];
            r[0]=u.x; r[1]=u.y; r[2]=u.z; r[3]=u.w;
            r[4]=t.x; r[5]=t.y; r[6]=t.z; r[7]=t.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) r[j] = data[tile * 8 + j * 32 + lane];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo = q8_probe_dp4a(v[j], r[j], lo);
            hi = q8_probe_dp4a(v[j + 4], r[j + 4], hi);
        }
        float d = __half2float(reinterpret_cast<const __half*>(w)[Layout ? 1024 + b : b * 17]);
        float val = (lo + hi) * d * scales[b];
        val += __shfl_down_sync(0xffffffffU, val, 2);
        val += __shfl_down_sync(0xffffffffU, val, 1);
#pragma unroll
        for (unsigned j = 0; j < 32; j += 4) sum += __shfl_sync(0xffffffffU, val, j);
    }
    if (!lane) {
        float result = alpha * sum;
        if (beta != 0.f) result += beta * output[row];
        output[row] = result;
    }
}

#define LOKAI_CELL_PROBE(id) \
extern "C" __global__ void q8_probe_##id(const unsigned char* packed, const signed char* q8, \
    const float* scales, float* output, unsigned long long batch, unsigned long long rows, \
    unsigned long long cols, float alpha, float beta, unsigned format) { \
    if (batch == 1 && cols == 2048 && format == 80) \
        q8_cell_probe<id>(packed, q8, scales, output, rows, alpha, beta); \
}
LOKAI_CELL_PROBE(0)
LOKAI_CELL_PROBE(1)
LOKAI_CELL_PROBE(2)
LOKAI_CELL_PROBE(3)
#undef LOKAI_CELL_PROBE
