// SM80+ dense causal attention over direct [token, kv_head, 256] BF16 K/V.
// Q and result use [kv_head, token * group + query_head, 256] layout.
// Each warp holds 16 queries' FP32 numerators; warps share 32 source rows.
// Softmax is online: BF16 rounding precedes the final normalization.
__device__ __forceinline__ void lokai_online_mma(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ unsigned lokai_online_pair(float x, float y) {
    unsigned result;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(y), "f"(x));
#else
    result = 0;
#endif
    return result;
}

__device__ __forceinline__ unsigned lokai_online_tile_offset(unsigned row, unsigned vec) {
    return row * 32u + (vec ^ (row & 7u));
}

template<int W>
__device__ __forceinline__ void lokai_online_stage(
    uint4* shared_buf, const unsigned short* src, unsigned start, unsigned count,
    unsigned stride, unsigned kv
) {
#if __CUDA_ARCH__ >= 800
    #pragma unroll
    for (unsigned i = threadIdx.x; i < 32u * 32u; i += W * 32u) {
        const unsigned row = i >> 5, v = i & 31;
        const bool valid = start + row < count;
        const unsigned offset = ((valid ? start + row : 0u) * stride + kv) * 32u + v;
        unsigned ptr = (unsigned)__cvta_generic_to_shared(
            shared_buf + lokai_online_tile_offset(row, v));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(ptr), "l"(reinterpret_cast<const uint4*>(src) + offset), "r"(valid ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");
#endif
}

template<bool TRANSPOSE>
__device__ __forceinline__ void lokai_online_read(
    const uint4* smem, unsigned row, unsigned d, unsigned (&r)[4]
) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x & 31;
    const unsigned i = lokai_online_tile_offset(row + (lane & 15u), d + (lane >> 4));
    const unsigned ptr = (unsigned)__cvta_generic_to_shared(smem + i);
    if (TRANSPOSE) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(ptr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(ptr));
    }
#endif
}

template<int W, bool Segmented = false>
__device__ __forceinline__ void lokai_online_direct(
    const unsigned short* __restrict__ qbuf, const unsigned short* __restrict__ key,
    const unsigned short* __restrict__ value, float* __restrict__ result,
    unsigned nquery, unsigned before, unsigned group, unsigned kv_heads,
    float2* stats = nullptr, unsigned first = 0, unsigned size = 0, bool last = true
) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint4 kb[32*32], vb[32*32];
    const unsigned kv = blockIdx.y, warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u, g = lane >> 2, s = lane & 3;
    const unsigned qb = blockIdx.x * (W * 16);
    const unsigned j = qb + warp * 16 + g;
    const unsigned limit = before + (min(nquery, qb + W * 16u) + group - 1u) / group;
    const unsigned end = Segmented ? min(size, limit) : limit;
    const unsigned bound[2] = {before + min(j, nquery-1u) / group + 1u,
                               before + min(j + 8u, nquery-1u) / group + 1u};
    const unsigned* qa = reinterpret_cast<const unsigned*>(qbuf) + kv * nquery * 128u;
    const unsigned* q0 = qa + min(j, nquery-1u) * 128u + s;
    const unsigned* q1 = qa + min(j + 8u, nquery-1u) * 128u + s;
    // Keep the hot Q fragments beside the FP32 accumulators on SM86.
    constexpr int cached = Segmented ? 15 : 12;
    unsigned qs[cached][4];
    #pragma unroll
    for (int d = 0; d < cached; ++d) {
        qs[d][0] = q0[d * 8];
        qs[d][1] = q1[d * 8];
        qs[d][2] = q0[d * 8 + 4];
        qs[d][3] = q1[d * 8 + 4];
    }
    float out[32][4] = {};
    float m[2] = {-3.402823466e+38F, -3.402823466e+38F}, denom[2] = {};
    // Online softmax carries an unnormalized numerator, denominator and
    // maximum across segments. Normalize exactly once, on the last tile.
    if (Segmented && first) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (j + 8 * r >= nquery) continue;
            const unsigned index = kv * nquery + j + 8 * r;
            float2 old = stats[index];
            m[r] = old.x;
            denom[r] = old.y;
#pragma unroll
            for (int d = 0; d < 32; d++) {
                float2 val = *reinterpret_cast<const float2*>(result + index * 256u + s * 2 + d * 8);
                out[d][2 * r] = val.x;
                out[d][2 * r + 1] = val.y;
            }
        }
    }
    lokai_online_stage<W>(kb, key, 0u, end, kv_heads, kv);
    for (unsigned base = 0; base < end; base += 32u) {
        lokai_online_stage<W>(vb, value, base, end, kv_heads, kv);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        float scores[4][4] = {};
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const unsigned a0 = d < cached ? qs[d][0] : q0[d * 8];
            const unsigned a1 = d < cached ? qs[d][1] : q1[d * 8];
            const unsigned a2 = d < cached ? qs[d][2] : q0[d * 8 + 4];
            const unsigned a3 = d < cached ? qs[d][3] : q1[d * 8 + 4];
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                unsigned k[4];
                lokai_online_read<false>(kb, b*16u, d*2u, k);
                lokai_online_mma(scores[2*b], a0,a1,a2,a3,k[0],k[2]);
                lokai_online_mma(scores[2*b+1],a0,a1,a2,a3,k[1],k[3]);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base + 32u < end) lokai_online_stage<W>(kb, key, base + 32u, end, kv_heads, kv);
        unsigned p[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float mx = m[r];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned src = base + b*8u + s*2u + i;
                    float score = src < bound[r] ? scores[b][r*2+i] * .0625f : -3.402823466e+38F;
                    scores[b][r*2+i] = score;
                    mx = fmaxf(mx, score);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 2));
            float alpha = __expf(m[r] - mx);
            float sum = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float x = __expf(scores[b][r*2] - mx);
                float y = __expf(scores[b][r*2+1] - mx);
                sum += x + y;
                p[b/2][(b%2)*2+r] = lokai_online_pair(x,y);
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            denom[r] = denom[r]*alpha + sum;
            m[r] = mx;
            // Most tiles leave each row's running maximum unchanged.
            if (!Segmented || alpha != 1.0f) {
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    out[d][r*2] *= alpha;
                    out[d][r*2+1] *= alpha;
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                unsigned v[4];
                lokai_online_read<true>(vb, b*16u, d*2u, v);
                lokai_online_mma(out[2*d],   p[b][0],p[b][1],p[b][2],p[b][3],v[0],v[1]);
                lokai_online_mma(out[2*d+1], p[b][0],p[b][1],p[b][2],p[b][3],v[2],v[3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (j+8*r < nquery) {
            const unsigned start = (kv * nquery + j + 8*r) * 256u + s*2;
            if (Segmented && !last && s == 0) stats[kv*nquery+j+8*r]=make_float2(m[r],denom[r]);
            float inv = last ? 1.f/denom[r] : 1.f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                *reinterpret_cast<float2*>(result + start + d*8) =
                    make_float2(out[d][2*r]*inv,out[d][2*r+1]*inv);
            }
        }
    }
#endif
}

extern "C" __global__ void lokai_qwen35_online_direct_bf16(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    float* y, unsigned n, unsigned before, unsigned group, unsigned kv_heads
) {
    lokai_online_direct<4>(q,k,v,y,n,before,group,kv_heads);
}

extern "C" __global__ void lokai_qwen35_segment_bf16(const unsigned short* q, const unsigned short* k,
                                                     const unsigned short* v, float* y, unsigned n,
                                                     unsigned before, unsigned group, unsigned kv_heads,
                                                     float2* stats, unsigned first, unsigned size,
                                                     unsigned last) {
    lokai_online_direct<4, true>(q, k, v, y, n, before, group, kv_heads, stats, first, size, last != 0);
}
