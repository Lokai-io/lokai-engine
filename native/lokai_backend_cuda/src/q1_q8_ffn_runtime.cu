// PB1 Q1 group128 weights, symmetric Q8 block32 activations, F32 sums.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#error Q1_Q8_FFN_REQUIRES_SM61
#endif

__device__ __constant__ unsigned long long q1_linear_expf_table[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL,
    0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL,
    0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL,
    0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL,
    0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL,
    0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL,
    0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL,
    0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL,
    0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL
};

__device__ __forceinline__ double q1_linear_double_from_bits(unsigned long long bits) {
    union {
        unsigned long long bits;
        double value;
    } converted;
    converted.bits = bits;
    return converted.value;
}

__device__ __forceinline__ float q1_linear_host_parity_expf(float x) {
    if (x != x) return x + x;
    if (x < -103.97208404541015625f) return 0.0f;
    if (x > 88.72283935546875f) return __int_as_float(0x7f800000);
    double z = 46.166241308446828 * (double)x;
    long long k = __double2ll_rn(z);
    double r = z - (double)k;
    unsigned long long ki = (unsigned long long)k;
    unsigned long long t = q1_linear_expf_table[ki & 31ULL];
    t += ki << 47;
    double s = q1_linear_double_from_bits(t);
    double p = fma(1.6938359250920212e-06, r, 0.00023459809789509004);
    double r2 = r * r;
    double y = fma(0.021660849396613134, r, 1.0);
    y = fma(p, r2, y);
    return (float)(y * s);
}

/*
 * Binary32 log1p operation order adapted from glibc 2.39 s_log1pf.c.
 *
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this software is freely
 * granted, provided that this notice is preserved.
 *
 * This lane receives the positive result of expf. Explicit round-to-nearest
 * operations preserve the server's Rust/glibc boundaries under NVRTC.
 */
__device__ __forceinline__ float q1_linear_host_parity_log1pf_positive(float x) {
    const float ln2_hi = __uint_as_float(0x3f317180U);
    const float ln2_lo = __uint_as_float(0x3717f7d1U);
    const float lp1 = __uint_as_float(0x3f2aaaabU);
    const float lp2 = __uint_as_float(0x3ecccccdU);
    const float lp3 = __uint_as_float(0x3e924925U);
    const float lp4 = __uint_as_float(0x3e638e29U);
    const float lp5 = __uint_as_float(0x3e3a3325U);
    const float lp6 = __uint_as_float(0x3e1cd04fU);
    const float lp7 = __uint_as_float(0x3e178897U);
    unsigned int hx = __float_as_uint(x);
    unsigned int ax = hx & 0x7fffffffU;
    int k = 1;
    unsigned int hu = 0U;
    float f = 0.0f;
    float c = 0.0f;
    float u = 0.0f;

    if (hx < 0x3ed413d7U) {
        if (ax < 0x31000000U) {
            if (ax < 0x24800000U) return x;
            return __fsub_rn(x, __fmul_rn(__fmul_rn(x, x), 0.5f));
        }
        k = 0;
        f = x;
        hu = 1U;
    }
    if (hx >= 0x7f800000U) return __fadd_rn(x, x);
    if (k != 0) {
        if (hx < 0x5a000000U) {
            u = __fadd_rn(1.0f, x);
            hu = __float_as_uint(u);
            k = ((int)(hu >> 23)) - 127;
            c = (k > 0)
                ? __fsub_rn(1.0f, __fsub_rn(u, x))
                : __fsub_rn(x, __fsub_rn(u, 1.0f));
            c = __fdiv_rn(c, u);
        } else {
            u = x;
            hu = __float_as_uint(u);
            k = ((int)(hu >> 23)) - 127;
        }
        hu &= 0x007fffffU;
        if (hu < 0x3504f7U) {
            u = __uint_as_float(hu | 0x3f800000U);
        } else {
            k += 1;
            u = __uint_as_float(hu | 0x3f000000U);
            hu = (0x00800000U - hu) >> 2;
        }
        f = __fsub_rn(u, 1.0f);
    }

    float hfsq = __fmul_rn(__fmul_rn(0.5f, f), f);
    if (hu == 0U) {
        if (f == 0.0f) {
            if (k == 0) return 0.0f;
            c = __fadd_rn(c, __fmul_rn((float)k, ln2_lo));
            return __fadd_rn(__fmul_rn((float)k, ln2_hi), c);
        }
        float r = __fmul_rn(
            hfsq,
            __fsub_rn(1.0f, __fmul_rn(0.66666666666666666f, f))
        );
        if (k == 0) return __fsub_rn(f, r);
        float correction = __fadd_rn(__fmul_rn((float)k, ln2_lo), c);
        return __fsub_rn(
            __fmul_rn((float)k, ln2_hi),
            __fsub_rn(__fsub_rn(r, correction), f)
        );
    }

    float s = __fdiv_rn(f, __fadd_rn(2.0f, f));
    float z = __fmul_rn(s, s);
    float polynomial = __fadd_rn(lp6, __fmul_rn(z, lp7));
    polynomial = __fadd_rn(lp5, __fmul_rn(z, polynomial));
    polynomial = __fadd_rn(lp4, __fmul_rn(z, polynomial));
    polynomial = __fadd_rn(lp3, __fmul_rn(z, polynomial));
    polynomial = __fadd_rn(lp2, __fmul_rn(z, polynomial));
    polynomial = __fadd_rn(lp1, __fmul_rn(z, polynomial));
    float r = __fmul_rn(z, polynomial);
    if (k == 0) {
        return __fsub_rn(
            f,
            __fsub_rn(hfsq, __fmul_rn(s, __fadd_rn(hfsq, r)))
        );
    }
    float low = __fadd_rn(__fmul_rn((float)k, ln2_lo), c);
    float inner = __fadd_rn(__fmul_rn(s, __fadd_rn(hfsq, r)), low);
    return __fsub_rn(
        __fmul_rn((float)k, ln2_hi),
        __fsub_rn(__fsub_rn(hfsq, inner), f)
    );
}

__device__ __forceinline__ float q1_linear_silu_f32(
    float value,
    unsigned long long numeric_policy
) {
    float exp_value = (numeric_policy >= 2ULL)
        ? q1_linear_host_parity_expf(-value)
        : ((numeric_policy != 0ULL) ? __expf(-value) : expf(-value));
    return value / (1.0f + exp_value);
}

__device__ __forceinline__ float q1_projection_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000U)) << 16;
    unsigned int exp = (unsigned int)((h >> 10) & 0x1FU);
    unsigned int mant = (unsigned int)(h & 0x03FFU);
    unsigned int out;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFU;
            out = sign | ((unsigned int)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp - 15U + 127U) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

// Commits the selected token to backend-owned history and optionally publishes
// its exact Q1 embedding as the next device-resident input.
extern "C" __global__ void q1_token_chain_commit_embedding_f32(
    const unsigned char* __restrict__ payload,
    const long long* __restrict__ token_id,
    long long* __restrict__ history,
    unsigned long long history_slot,
    float* __restrict__ out,
    unsigned long long vocab,
    unsigned long long cols,
    unsigned int write_embedding
) {
    if (payload == 0 || token_id == 0 || history == 0 || out == 0 ||
        vocab == 0ULL || cols == 0ULL || (cols & 127ULL) != 0ULL) {
        return;
    }
    long long raw_token = token_id[0];
    if (raw_token < 0LL || (unsigned long long)raw_token >= vocab) {
        return;
    }
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        history[history_slot] = raw_token;
    }
    if (write_embedding == 0U) {
        return;
    }
    unsigned long long row = (unsigned long long)raw_token;
    unsigned long long groups = cols >> 7;
    unsigned long long row_base = row * groups * 18ULL;
    unsigned long long stride =
        (unsigned long long)blockDim.x * (unsigned long long)gridDim.x;
    for (unsigned long long col =
             (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         col < cols;
         col += stride) {
        unsigned long long group = col >> 7;
        unsigned int lane = (unsigned int)(col & 31ULL);
        unsigned int word = (unsigned int)((col >> 5) & 3ULL);
        unsigned long long payload_base = row_base + group * 18ULL;
        unsigned short h = (unsigned short)payload[payload_base] |
            ((unsigned short)payload[payload_base + 1ULL] << 8);
        unsigned long long sign_base =
            payload_base + 2ULL + (unsigned long long)word * 4ULL;
        unsigned int signs =
            (unsigned int)payload[sign_base] |
            ((unsigned int)payload[sign_base + 1ULL] << 8) |
            ((unsigned int)payload[sign_base + 2ULL] << 16) |
            ((unsigned int)payload[sign_base + 3ULL] << 24);
        float d = q1_projection_f16_to_f32(h);
        out[col] = ((signs >> lane) & 1U) == 0U ? -d : d;
    }
}

// Publishes one caller-selected prompt token directly from the exact packed
// embedding source. The scalar token launch argument avoids a host/device
// staging fence before prefill body execution on the same stream.
extern "C" __global__ void q1_prompt_embedding_f32(
    const unsigned char* __restrict__ payload,
    unsigned long long token_id,
    float* __restrict__ out,
    unsigned long long vocab,
    unsigned long long cols
) {
    if (payload == 0 || out == 0 || token_id >= vocab ||
        cols == 0ULL || (cols & 127ULL) != 0ULL) {
        return;
    }
    unsigned long long groups = cols >> 7;
    unsigned long long row_base = token_id * groups * 18ULL;
    unsigned long long stride =
        (unsigned long long)blockDim.x * (unsigned long long)gridDim.x;
    for (unsigned long long col =
             (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
             (unsigned long long)threadIdx.x;
         col < cols;
         col += stride) {
        unsigned long long group = col >> 7;
        unsigned int lane = (unsigned int)(col & 31ULL);
        unsigned int word = (unsigned int)((col >> 5) & 3ULL);
        unsigned long long payload_base = row_base + group * 18ULL;
        unsigned short h = (unsigned short)payload[payload_base] |
            ((unsigned short)payload[payload_base + 1ULL] << 8);
        unsigned long long sign_base =
            payload_base + 2ULL + (unsigned long long)word * 4ULL;
        unsigned int signs =
            (unsigned int)payload[sign_base] |
            ((unsigned int)payload[sign_base + 1ULL] << 8) |
            ((unsigned int)payload[sign_base + 2ULL] << 16) |
            ((unsigned int)payload[sign_base + 3ULL] << 24);
        float d = q1_projection_f16_to_f32(h);
        out[col] = ((signs >> lane) & 1U) == 0U ? -d : d;
    }
}

__device__ __forceinline__ void q1_projection_write_axpby(
    float* out, unsigned long long index, float alpha, float value, float beta) {
    float result = alpha * value;
    if (beta != 0.0f) result += beta * out[index];
    out[index] = result;
}

extern "C" __global__ void q1_q8_quantize(
    const float* x, const float* up, signed char* q, float* scales,
    unsigned long long count, unsigned int silu) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i];
    if (silu) v = (v / (1.0f + expf(-v))) * up[i];
    bool bad = __any_sync(0xffffffffU, !isfinite(v));
    float m = fabsf(v);
#pragma unroll
    for (unsigned int d=16; d; d>>=1) m = fmaxf(m, __shfl_down_sync(0xffffffffU,m,d));
    m = __shfl_sync(0xffffffffU,m,0);
    float scale = bad ? nanf("") : m * (1.0f/127.0f);
    int z = !bad && scale > 0.0f ? __float2int_rn(v/scale) : 0;
    q[i] = (signed char)max(-127,min(127,z));
    if (!lane) scales[i/32] = scale;
}

extern "C" __global__ void q1_q8_quantize_row4(
    const float* x0, const float* up0, signed char* q0, float* scales0,
    const float* x1, const float* up1, signed char* q1, float* scales1,
    const float* x2, const float* up2, signed char* q2, float* scales2,
    const float* x3, const float* up3, signed char* q3, float* scales3,
    unsigned long long count, unsigned int silu) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= count * 4ULL) return;
    unsigned int lineage = (unsigned int)(flat / count);
    unsigned long long i = flat - (unsigned long long)lineage * count;
    const float* x = x0;
    const float* up = up0;
    signed char* q = q0;
    float* scales = scales0;
    if (lineage == 1U) { x = x1; up = up1; q = q1; scales = scales1; }
    else if (lineage == 2U) { x = x2; up = up2; q = q2; scales = scales2; }
    else if (lineage == 3U) { x = x3; up = up3; q = q3; scales = scales3; }
    float v = x[i];
    if (silu) v = (v / (1.0f + expf(-v))) * up[i];
    bool bad = __any_sync(0xffffffffU, !isfinite(v));
    float m = fabsf(v);
#pragma unroll
    for (unsigned int d=16; d; d>>=1) m = fmaxf(m, __shfl_down_sync(0xffffffffU,m,d));
    m = __shfl_sync(0xffffffffU,m,0);
    float scale = bad ? nanf("") : m * (1.0f/127.0f);
    int z = !bad && scale > 0.0f ? __float2int_rn(v/scale) : 0;
    q[i] = (signed char)max(-127,min(127,z));
    if (!lane) scales[i/32] = scale;
}

__device__ __forceinline__ float q1_q8_dot(
    const signed char* x, const float* scales, const unsigned char* payload,
    unsigned long long row, unsigned long long cols) {
    unsigned int lane = threadIdx.x & 31U;
    float sum = 0.0f;
    for (unsigned long long g=0; g<cols/128; ++g) {
        const unsigned char* w = payload + (row*(cols/128)+g)*18;
        unsigned short h = (unsigned short)w[0] | ((unsigned short)w[1]<<8);
        float d;
        asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(h));
        unsigned int nibble = (w[2+(lane>>1)] >> ((lane&1)*4)) & 15;
        unsigned int signs=0;
#pragma unroll
        for (unsigned int k=0;k<4;++k) signs |= ((nibble & (1U<<k)) ? 1U:255U) << (8*k);
        int a = reinterpret_cast<const int*>(x+g*128)[lane];
        int dot;
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"((int)signs),"r"(a),"r"(0));
        sum += (float)dot * d * scales[g*4+(lane>>3)];
    }
#pragma unroll
    for (unsigned int d=16;d;d>>=1) sum += __shfl_down_sync(0xffffffffU,sum,d);
    return sum;
}

__device__ __forceinline__ void q1_q8_pair_dot(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, unsigned long long row, unsigned long long cols,
    float* gate_sum, float* up_sum) {
    unsigned int lane = threadIdx.x & 31U;
    float gsum = 0.0f;
    float usum = 0.0f;
    for (unsigned long long g=0; g<cols/128; ++g) {
        const unsigned char* gw = gate + (row*(cols/128)+g)*18;
        const unsigned char* uw = up + (row*(cols/128)+g)*18;
        unsigned short gh = (unsigned short)gw[0] | ((unsigned short)gw[1]<<8);
        unsigned short uh = (unsigned short)uw[0] | ((unsigned short)uw[1]<<8);
        float gd;
        float ud;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gd) : "h"(gh));
        asm("cvt.f32.f16 %0, %1;" : "=f"(ud) : "h"(uh));
        unsigned int gn = (gw[2+(lane>>1)] >> ((lane&1)*4)) & 15;
        unsigned int un = (uw[2+(lane>>1)] >> ((lane&1)*4)) & 15;
        unsigned int gs = 0;
        unsigned int us = 0;
#pragma unroll
        for (unsigned int k=0;k<4;++k) {
            gs |= ((gn & (1U<<k)) ? 1U:255U) << (8*k);
            us |= ((un & (1U<<k)) ? 1U:255U) << (8*k);
        }
        int a = reinterpret_cast<const int*>(x+g*128)[lane];
        int gdot;
        int udot;
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gdot) : "r"((int)gs),"r"(a),"r"(0));
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(udot) : "r"((int)us),"r"(a),"r"(0));
        float activation_scale = scales[g*4+(lane>>3)];
        gsum += (float)gdot * gd * activation_scale;
        usum += (float)udot * ud * activation_scale;
    }
#pragma unroll
    for (unsigned int d=16;d;d>>=1) {
        gsum += __shfl_down_sync(0xffffffffU,gsum,d);
        usum += __shfl_down_sync(0xffffffffU,usum,d);
    }
    *gate_sum = gsum;
    *up_sum = usum;
}

extern "C" __global__ void q1_q8_pair(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out) {
    unsigned long long row = (unsigned long long)blockIdx.x*(blockDim.x/32)+(threadIdx.x/32);
    if (row>=17408) return;
    float g;
    float u;
    q1_q8_pair_dot(x,scales,gate,up,row,5120,&g,&u);
    if (!(threadIdx.x&31)) { out[row]=g; out[17408+row]=u; }
}

extern "C" __global__ void q1_q8_down(
    const signed char* x, const float* scales, const unsigned char* down,
    const float* residual, float* out, float scale) {
    unsigned long long row = (unsigned long long)blockIdx.x*(blockDim.x/32)+(threadIdx.x/32);
    if (row>=5120) return;
    float value=q1_q8_dot(x,scales,down,row,17408);
    if (!(threadIdx.x&31)) out[row]=residual[row]+scale*value;
}

// Expand 16 consecutive Q1 sign bits into four signed-byte vectors. Each
// thread consumes one 32-value Q8 chunk, increasing DP4A work per thread while
// four warps partition the complete K axis for one output row.
__device__ __forceinline__ void q1_q8_unpack_sign16(
    unsigned int q, int* v0, int* v1, int* v2, int* v3) {
    int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0);
    int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2);
    int s0 = __byte_perm(0x01FF, 0x01FF, n0 >> 0);
    int s1 = __byte_perm(0x01FF, 0x01FF, n1 >> 0);
    int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
    int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
    *v0 = __byte_perm(s0, s1, 0x5410);
    *v1 = __byte_perm(s0, s1, 0x7632);
    *v2 = __byte_perm(s2, s3, 0x5410);
    *v3 = __byte_perm(s2, s3, 0x7632);
}

extern "C" __launch_bounds__(128, 1) __global__ void q1_q8_pair_split_k4(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 17408ULL) return;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 40ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* gate_block = gate + (row * 40ULL + group) * 18ULL;
        const unsigned char* up_block = up + (row * 40ULL + group) * 18ULL;
        unsigned int gate_q0 = (unsigned int)gate_block[2ULL + chunk * 4ULL] |
            ((unsigned int)gate_block[3ULL + chunk * 4ULL] << 8);
        unsigned int gate_q1 = (unsigned int)gate_block[4ULL + chunk * 4ULL] |
            ((unsigned int)gate_block[5ULL + chunk * 4ULL] << 8);
        unsigned int up_q0 = (unsigned int)up_block[2ULL + chunk * 4ULL] |
            ((unsigned int)up_block[3ULL + chunk * 4ULL] << 8);
        unsigned int up_q1 = (unsigned int)up_block[4ULL + chunk * 4ULL] |
            ((unsigned int)up_block[5ULL + chunk * 4ULL] << 8);
        int gv0, gv1, gv2, gv3;
        int gv4, gv5, gv6, gv7;
        int uv0, uv1, uv2, uv3;
        int uv4, uv5, uv6, uv7;
        q1_q8_unpack_sign16(gate_q0, &gv0, &gv1, &gv2, &gv3);
        q1_q8_unpack_sign16(gate_q1, &gv4, &gv5, &gv6, &gv7);
        q1_q8_unpack_sign16(up_q0, &uv0, &uv1, &uv2, &uv3);
        q1_q8_unpack_sign16(up_q1, &uv4, &uv5, &uv6, &uv7);
        const int* activation = reinterpret_cast<const int*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int gate_dot = 0;
        int up_dot = 0;
#define Q1_Q8_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv##N), "r"(activation[N]), "r"(gate_dot)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv##N), "r"(activation[N]), "r"(up_dot));
        Q1_Q8_PAIR_DP4A(0)
        Q1_Q8_PAIR_DP4A(1)
        Q1_Q8_PAIR_DP4A(2)
        Q1_Q8_PAIR_DP4A(3)
        Q1_Q8_PAIR_DP4A(4)
        Q1_Q8_PAIR_DP4A(5)
        Q1_Q8_PAIR_DP4A(6)
        Q1_Q8_PAIR_DP4A(7)
#undef Q1_Q8_PAIR_DP4A
        unsigned short gate_half = (unsigned short)gate_block[0] |
            ((unsigned short)gate_block[1] << 8);
        unsigned short up_half = (unsigned short)up_block[0] |
            ((unsigned short)up_block[1] << 8);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"(gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"(up_half));
        float activation_scale = scales[group * 4ULL + chunk];
        gate_sum += (float)gate_dot * gate_scale * activation_scale;
        up_sum += (float)up_dot * up_scale * activation_scale;
    }
    __shared__ float gate_partial[3][32];
    __shared__ float up_partial[3][32];
    if (warp > 0U) {
        gate_partial[warp - 1U][lane] = gate_sum;
        up_partial[warp - 1U][lane] = up_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        gate_sum += gate_partial[split][lane];
        up_sum += up_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffffU, gate_sum, delta);
        up_sum += __shfl_down_sync(0xffffffffU, up_sum, delta);
    }
    if (lane == 0U) {
        out[row] = gate_sum;
        out[17408ULL + row] = up_sum;
    }
}

extern "C" __launch_bounds__(128, 1) __global__ void q1_q8_down_split_k4(
    const signed char* x, const float* scales, const unsigned char* down,
    const float* residual, float* out, float scale) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 5120ULL) return;
    float sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 136ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* block = down + (row * 136ULL + group) * 18ULL;
        unsigned int q0 = (unsigned int)block[2ULL + chunk * 4ULL] |
            ((unsigned int)block[3ULL + chunk * 4ULL] << 8);
        unsigned int q1 = (unsigned int)block[4ULL + chunk * 4ULL] |
            ((unsigned int)block[5ULL + chunk * 4ULL] << 8);
        int v0, v1, v2, v3;
        int v4, v5, v6, v7;
        q1_q8_unpack_sign16(q0, &v0, &v1, &v2, &v3);
        q1_q8_unpack_sign16(q1, &v4, &v5, &v6, &v7);
        const int* activation = reinterpret_cast<const int*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int dot = 0;
#define Q1_Q8_DOWN_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v##N), "r"(activation[N]), "r"(dot));
        Q1_Q8_DOWN_DP4A(0)
        Q1_Q8_DOWN_DP4A(1)
        Q1_Q8_DOWN_DP4A(2)
        Q1_Q8_DOWN_DP4A(3)
        Q1_Q8_DOWN_DP4A(4)
        Q1_Q8_DOWN_DP4A(5)
        Q1_Q8_DOWN_DP4A(6)
        Q1_Q8_DOWN_DP4A(7)
#undef Q1_Q8_DOWN_DP4A
        unsigned short half = (unsigned short)block[0] |
            ((unsigned short)block[1] << 8);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"(half));
        sum += (float)dot * weight_scale * scales[group * 4ULL + chunk];
    }
    __shared__ float partial[3][32];
    if (warp > 0U) partial[warp - 1U][lane] = sum;
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        sum += partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0U) {
        out[row] = residual[row] + scale * sum;
    }
}

// Preserve the split-K4 launch and accumulation order while loading the Q1
// payload at its natural 16-bit alignment. One lane in each four-lane chunk
// group converts the row scale and broadcasts it to the other chunk lanes.
extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_pair_split_k4_packed_factors(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 17408ULL) return;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 40ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* gate_block = gate + (row * 40ULL + group) * 18ULL;
        const unsigned char* up_block = up + (row * 40ULL + group) * 18ULL;
        const unsigned short* gate_signs = reinterpret_cast<const unsigned short*>(
            gate_block + 2ULL + (unsigned long long)chunk * 4ULL);
        const unsigned short* up_signs = reinterpret_cast<const unsigned short*>(
            up_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int gate_q0 = (unsigned int)gate_signs[0];
        unsigned int gate_q1 = (unsigned int)gate_signs[1];
        unsigned int up_q0 = (unsigned int)up_signs[0];
        unsigned int up_q1 = (unsigned int)up_signs[1];
        int gv0, gv1, gv2, gv3;
        int gv4, gv5, gv6, gv7;
        int uv0, uv1, uv2, uv3;
        int uv4, uv5, uv6, uv7;
        q1_q8_unpack_sign16(gate_q0, &gv0, &gv1, &gv2, &gv3);
        q1_q8_unpack_sign16(gate_q1, &gv4, &gv5, &gv6, &gv7);
        q1_q8_unpack_sign16(up_q0, &uv0, &uv1, &uv2, &uv3);
        q1_q8_unpack_sign16(up_q1, &uv4, &uv5, &uv6, &uv7);
        const int* activation = reinterpret_cast<const int*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int gate_dot = 0;
        int up_dot = 0;
#define Q1_Q8_PACKED_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv##N), "r"(activation[N]), "r"(gate_dot)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv##N), "r"(activation[N]), "r"(up_dot));
        Q1_Q8_PACKED_PAIR_DP4A(0)
        Q1_Q8_PACKED_PAIR_DP4A(1)
        Q1_Q8_PACKED_PAIR_DP4A(2)
        Q1_Q8_PACKED_PAIR_DP4A(3)
        Q1_Q8_PACKED_PAIR_DP4A(4)
        Q1_Q8_PACKED_PAIR_DP4A(5)
        Q1_Q8_PACKED_PAIR_DP4A(6)
        Q1_Q8_PACKED_PAIR_DP4A(7)
#undef Q1_Q8_PACKED_PAIR_DP4A
        unsigned int gate_half = 0U;
        unsigned int up_half = 0U;
        if (chunk == 0U) {
            gate_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(gate_block));
            up_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(up_block));
        }
        unsigned int source_lane = lane & ~3U;
        gate_half = __shfl_sync(0xffffffffU, gate_half, source_lane);
        up_half = __shfl_sync(0xffffffffU, up_half, source_lane);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"((unsigned short)gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"((unsigned short)up_half));
        float activation_scale = scales[group * 4ULL + chunk];
        gate_sum += (float)gate_dot * gate_scale * activation_scale;
        up_sum += (float)up_dot * up_scale * activation_scale;
    }
    __shared__ float gate_partial[3][32];
    __shared__ float up_partial[3][32];
    if (warp > 0U) {
        gate_partial[warp - 1U][lane] = gate_sum;
        up_partial[warp - 1U][lane] = up_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        gate_sum += gate_partial[split][lane];
        up_sum += up_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffffU, gate_sum, delta);
        up_sum += __shfl_down_sync(0xffffffffU, up_sum, delta);
    }
    if (lane == 0U) {
        out[row] = gate_sum;
        out[17408ULL + row] = up_sum;
    }
}

extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_down_split_k4_packed_factors(
    const signed char* x, const float* scales, const unsigned char* down,
    const float* residual, float* out, float scale) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 5120ULL) return;
    float sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 136ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* block = down + (row * 136ULL + group) * 18ULL;
        const unsigned short* signs = reinterpret_cast<const unsigned short*>(
            block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int q0 = (unsigned int)signs[0];
        unsigned int q1 = (unsigned int)signs[1];
        int v0, v1, v2, v3;
        int v4, v5, v6, v7;
        q1_q8_unpack_sign16(q0, &v0, &v1, &v2, &v3);
        q1_q8_unpack_sign16(q1, &v4, &v5, &v6, &v7);
        const int* activation = reinterpret_cast<const int*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int dot = 0;
#define Q1_Q8_PACKED_DOWN_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v##N), "r"(activation[N]), "r"(dot));
        Q1_Q8_PACKED_DOWN_DP4A(0)
        Q1_Q8_PACKED_DOWN_DP4A(1)
        Q1_Q8_PACKED_DOWN_DP4A(2)
        Q1_Q8_PACKED_DOWN_DP4A(3)
        Q1_Q8_PACKED_DOWN_DP4A(4)
        Q1_Q8_PACKED_DOWN_DP4A(5)
        Q1_Q8_PACKED_DOWN_DP4A(6)
        Q1_Q8_PACKED_DOWN_DP4A(7)
#undef Q1_Q8_PACKED_DOWN_DP4A
        unsigned int half = 0U;
        if (chunk == 0U) {
            half = (unsigned int)(*reinterpret_cast<const unsigned short*>(block));
        }
        half = __shfl_sync(0xffffffffU, half, lane & ~3U);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"((unsigned short)half));
        sum += (float)dot * weight_scale * scales[group * 4ULL + chunk];
    }
    __shared__ float partial[3][32];
    if (warp > 0U) partial[warp - 1U][lane] = sum;
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        sum += partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0U) {
        out[row] = residual[row] + scale * sum;
    }
}

// Preserve the qualified packed-factor math while issuing each aligned
// 32-byte Q8 activation chunk as two vector loads. DP4A issue order,
// split-K ownership, reductions, and output operations remain unchanged.
extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_pair_split_k4_packed_factors_vector_activation(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 17408ULL) return;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 40ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* gate_block = gate + (row * 40ULL + group) * 18ULL;
        const unsigned char* up_block = up + (row * 40ULL + group) * 18ULL;
        const unsigned short* gate_signs = reinterpret_cast<const unsigned short*>(
            gate_block + 2ULL + (unsigned long long)chunk * 4ULL);
        const unsigned short* up_signs = reinterpret_cast<const unsigned short*>(
            up_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int gate_q0 = (unsigned int)gate_signs[0];
        unsigned int gate_q1 = (unsigned int)gate_signs[1];
        unsigned int up_q0 = (unsigned int)up_signs[0];
        unsigned int up_q1 = (unsigned int)up_signs[1];
        int gv0, gv1, gv2, gv3;
        int gv4, gv5, gv6, gv7;
        int uv0, uv1, uv2, uv3;
        int uv4, uv5, uv6, uv7;
        q1_q8_unpack_sign16(gate_q0, &gv0, &gv1, &gv2, &gv3);
        q1_q8_unpack_sign16(gate_q1, &gv4, &gv5, &gv6, &gv7);
        q1_q8_unpack_sign16(up_q0, &uv0, &uv1, &uv2, &uv3);
        q1_q8_unpack_sign16(up_q1, &uv4, &uv5, &uv6, &uv7);
        const int4* activation = reinterpret_cast<const int4*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation0 = activation[0];
        int4 activation1 = activation[1];
        int activation_values[8] = {
            activation0.x, activation0.y, activation0.z, activation0.w,
            activation1.x, activation1.y, activation1.z, activation1.w
        };
        int gate_dot = 0;
        int up_dot = 0;
#define Q1_Q8_VECTOR_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv##N), "r"(activation_values[N]), "r"(gate_dot)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv##N), "r"(activation_values[N]), "r"(up_dot));
        Q1_Q8_VECTOR_PAIR_DP4A(0)
        Q1_Q8_VECTOR_PAIR_DP4A(1)
        Q1_Q8_VECTOR_PAIR_DP4A(2)
        Q1_Q8_VECTOR_PAIR_DP4A(3)
        Q1_Q8_VECTOR_PAIR_DP4A(4)
        Q1_Q8_VECTOR_PAIR_DP4A(5)
        Q1_Q8_VECTOR_PAIR_DP4A(6)
        Q1_Q8_VECTOR_PAIR_DP4A(7)
#undef Q1_Q8_VECTOR_PAIR_DP4A
        unsigned int gate_half = 0U;
        unsigned int up_half = 0U;
        if (chunk == 0U) {
            gate_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(gate_block));
            up_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(up_block));
        }
        unsigned int source_lane = lane & ~3U;
        gate_half = __shfl_sync(0xffffffffU, gate_half, source_lane);
        up_half = __shfl_sync(0xffffffffU, up_half, source_lane);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"((unsigned short)gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"((unsigned short)up_half));
        float activation_scale = scales[group * 4ULL + chunk];
        gate_sum += (float)gate_dot * gate_scale * activation_scale;
        up_sum += (float)up_dot * up_scale * activation_scale;
    }
    __shared__ float gate_partial[3][32];
    __shared__ float up_partial[3][32];
    if (warp > 0U) {
        gate_partial[warp - 1U][lane] = gate_sum;
        up_partial[warp - 1U][lane] = up_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        gate_sum += gate_partial[split][lane];
        up_sum += up_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffffU, gate_sum, delta);
        up_sum += __shfl_down_sync(0xffffffffU, up_sum, delta);
    }
    if (lane == 0U) {
        out[row] = gate_sum;
        out[17408ULL + row] = up_sum;
    }
}

// Preserve the qualified pair math while constraining register allocation
// enough to increase active 128-thread CTAs on SM86. The candidate remains a
// separate entry point so the qualified baseline is unchanged.
extern "C" __launch_bounds__(128, 12) __global__ void
q1_q8_pair_split_k4_packed_factors_vector_activation_occupancy12(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 17408ULL) return;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 40ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* gate_block = gate + (row * 40ULL + group) * 18ULL;
        const unsigned char* up_block = up + (row * 40ULL + group) * 18ULL;
        const unsigned short* gate_signs = reinterpret_cast<const unsigned short*>(
            gate_block + 2ULL + (unsigned long long)chunk * 4ULL);
        const unsigned short* up_signs = reinterpret_cast<const unsigned short*>(
            up_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int gate_q0 = (unsigned int)gate_signs[0];
        unsigned int gate_q1 = (unsigned int)gate_signs[1];
        unsigned int up_q0 = (unsigned int)up_signs[0];
        unsigned int up_q1 = (unsigned int)up_signs[1];
        int gv0, gv1, gv2, gv3;
        int gv4, gv5, gv6, gv7;
        int uv0, uv1, uv2, uv3;
        int uv4, uv5, uv6, uv7;
        q1_q8_unpack_sign16(gate_q0, &gv0, &gv1, &gv2, &gv3);
        q1_q8_unpack_sign16(gate_q1, &gv4, &gv5, &gv6, &gv7);
        q1_q8_unpack_sign16(up_q0, &uv0, &uv1, &uv2, &uv3);
        q1_q8_unpack_sign16(up_q1, &uv4, &uv5, &uv6, &uv7);
        const int4* activation = reinterpret_cast<const int4*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation0 = activation[0];
        int4 activation1 = activation[1];
        int activation_values[8] = {
            activation0.x, activation0.y, activation0.z, activation0.w,
            activation1.x, activation1.y, activation1.z, activation1.w
        };
        int gate_dot = 0;
        int up_dot = 0;
#define Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv##N), "r"(activation_values[N]), "r"(gate_dot)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv##N), "r"(activation_values[N]), "r"(up_dot));
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(0)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(1)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(2)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(3)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(4)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(5)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(6)
        Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A(7)
#undef Q1_Q8_VECTOR_PAIR_OCCUPANCY12_DP4A
        unsigned int gate_half = 0U;
        unsigned int up_half = 0U;
        if (chunk == 0U) {
            gate_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(gate_block));
            up_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(up_block));
        }
        unsigned int source_lane = lane & ~3U;
        gate_half = __shfl_sync(0xffffffffU, gate_half, source_lane);
        up_half = __shfl_sync(0xffffffffU, up_half, source_lane);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"((unsigned short)gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"((unsigned short)up_half));
        float activation_scale = scales[group * 4ULL + chunk];
        gate_sum += (float)gate_dot * gate_scale * activation_scale;
        up_sum += (float)up_dot * up_scale * activation_scale;
    }
    __shared__ float gate_partial[3][32];
    __shared__ float up_partial[3][32];
    if (warp > 0U) {
        gate_partial[warp - 1U][lane] = gate_sum;
        up_partial[warp - 1U][lane] = up_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        gate_sum += gate_partial[split][lane];
        up_sum += up_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffffU, gate_sum, delta);
        up_sum += __shfl_down_sync(0xffffffffU, up_sum, delta);
    }
    if (lane == 0U) {
        out[row] = gate_sum;
        out[17408ULL + row] = up_sum;
    }
}

extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_down_split_k4_packed_factors_vector_activation(
    const signed char* x, const float* scales, const unsigned char* down,
    const float* residual, float* out, float scale) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 5120ULL) return;
    float sum = 0.0f;
    for (unsigned long long group = tid >> 2; group < 136ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* block = down + (row * 136ULL + group) * 18ULL;
        const unsigned short* signs = reinterpret_cast<const unsigned short*>(
            block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int q0 = (unsigned int)signs[0];
        unsigned int q1 = (unsigned int)signs[1];
        int v0, v1, v2, v3;
        int v4, v5, v6, v7;
        q1_q8_unpack_sign16(q0, &v0, &v1, &v2, &v3);
        q1_q8_unpack_sign16(q1, &v4, &v5, &v6, &v7);
        const int4* activation = reinterpret_cast<const int4*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation0 = activation[0];
        int4 activation1 = activation[1];
        int activation_values[8] = {
            activation0.x, activation0.y, activation0.z, activation0.w,
            activation1.x, activation1.y, activation1.z, activation1.w
        };
        int dot = 0;
#define Q1_Q8_VECTOR_DOWN_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v##N), "r"(activation_values[N]), "r"(dot));
        Q1_Q8_VECTOR_DOWN_DP4A(0)
        Q1_Q8_VECTOR_DOWN_DP4A(1)
        Q1_Q8_VECTOR_DOWN_DP4A(2)
        Q1_Q8_VECTOR_DOWN_DP4A(3)
        Q1_Q8_VECTOR_DOWN_DP4A(4)
        Q1_Q8_VECTOR_DOWN_DP4A(5)
        Q1_Q8_VECTOR_DOWN_DP4A(6)
        Q1_Q8_VECTOR_DOWN_DP4A(7)
#undef Q1_Q8_VECTOR_DOWN_DP4A
        unsigned int half = 0U;
        if (chunk == 0U) {
            half = (unsigned int)(*reinterpret_cast<const unsigned short*>(block));
        }
        half = __shfl_sync(0xffffffffU, half, lane & ~3U);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"((unsigned short)half));
        sum += (float)dot * weight_scale * scales[group * 4ULL + chunk];
    }
    __shared__ float partial[3][32];
    if (warp > 0U) partial[warp - 1U][lane] = sum;
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        sum += partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0U) {
        out[row] = residual[row] + scale * sum;
    }
}

// Four sign bits become four signed bytes (+1 or -1). Bit i is copied to
// bit 8*i; the byte-wise product cannot carry into the next byte.
__device__ __forceinline__ int q1_q8_expand4(unsigned int bits) {
    const unsigned int ones = ((bits & 15U) * 0x00204081U) & 0x01010101U;
    return (int)~(ones * 254U);
}

__device__ __forceinline__ int q1_q8_dot32(
    const unsigned char* signs, int4 x0, int4 x1
) {
    const int values[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    // The 18-byte PB1 stride guarantees two-byte, not four-byte, alignment.
    const unsigned short* p = reinterpret_cast<const unsigned short*>(signs);
    unsigned int bits = (unsigned int)p[0] | ((unsigned int)p[1] << 16);
    int dot = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int packed = q1_q8_expand4(bits >> (4 * k));
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) :
            "r"(packed), "r"(values[k]), "r"(dot));
    }
    return dot;
}

__device__ __forceinline__ float q1_q8_block_scale(const unsigned char* block) {
    float scale;
    const unsigned short h = *reinterpret_cast<const unsigned short*>(block);
    asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(h));
    return scale;
}

// Each warp owns one complete row. Traverse the four virtual K splits and
// merge them in the original order, without a block-wide reduction.
template<int Groups>
__device__ __forceinline__ void q1_q8_warp_row(
    const signed char* __restrict__ x, const float* __restrict__ scales,
    const unsigned char* __restrict__ weight, const unsigned char* __restrict__ up,
    float* __restrict__ out, const float* residual, float scale
) {
    constexpr bool pair = Groups == 40;
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (blockDim.x != 64U || row >= (pair ? 17408 : 5120)) return;
    const int lane = threadIdx.x & 31;
    const int chunk = lane & 3;
    float first = 0.0f;
    float second = 0.0f;
#pragma unroll
    for (int split = 0; split < 4; ++split) {
        float a = 0.0f;
        float b = 0.0f;
#pragma unroll
        for (int i = split; i < Groups / 8; i += 4) {
            const int group = i * 8 + (lane >> 2);
            const int offset = (row * Groups + group) * 18;
            const int bits = offset + 2 + chunk * 4;
            const int4* act = reinterpret_cast<const int4*>(x) + group * 8 + chunk * 2;
            const int4 x0 = act[0], x1 = act[1];
            const float s = scales[group * 4 + chunk];
            const int dot = q1_q8_dot32(weight + bits, x0, x1);
            a += (float)dot * q1_q8_block_scale(weight + offset) * s;
            if (pair) {
                const int other = q1_q8_dot32(up + bits, x0, x1);
                b += (float)other * q1_q8_block_scale(up + offset) * s;
            }
        }
        first += a;
        second += b;
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) {
        first += __shfl_down_sync(0xffffffffU, first, k);
        if (pair) second += __shfl_down_sync(0xffffffffU, second, k);
    }
    if (lane == 0) {
        if (pair) {
            out[row] = first;
            out[row + 17408] = second;
        } else {
            out[row] = residual[row] + scale * first;
        }
    }
}

extern "C" __launch_bounds__(64) __global__ void q1_q8_pair_warp_row(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out
) {
    q1_q8_warp_row<40>(x, scales, gate, up, out, nullptr, 0.0f);
}

extern "C" __launch_bounds__(64) __global__ void q1_q8_down_warp_row(
    const signed char* x, const float* scales, const unsigned char* down,
    const float* residual, float* out, float scale
) {
    q1_q8_warp_row<136>(x, scales, down, nullptr, out, residual, scale);
}

// Two independent decode lineages share each packed Q1 weight read while
// retaining the qualified split-K4 accumulation and reduction order per row.
extern "C" __launch_bounds__(128, 4) __global__ void
q1_q8_pair_split_k4_packed_factors_vector_activation_row2(
    const signed char* x0, const float* scales0,
    const signed char* x1, const float* scales1,
    const unsigned char* gate, const unsigned char* up,
    float* out0, float* out1) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 17408ULL) return;
    float gate_sum0 = 0.0f;
    float up_sum0 = 0.0f;
    float gate_sum1 = 0.0f;
    float up_sum1 = 0.0f;
    for (unsigned long long group = tid >> 2; group < 40ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* gate_block = gate + (row * 40ULL + group) * 18ULL;
        const unsigned char* up_block = up + (row * 40ULL + group) * 18ULL;
        const unsigned short* gate_signs = reinterpret_cast<const unsigned short*>(
            gate_block + 2ULL + (unsigned long long)chunk * 4ULL);
        const unsigned short* up_signs = reinterpret_cast<const unsigned short*>(
            up_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int gate_q0 = (unsigned int)gate_signs[0];
        unsigned int gate_q1 = (unsigned int)gate_signs[1];
        unsigned int up_q0 = (unsigned int)up_signs[0];
        unsigned int up_q1 = (unsigned int)up_signs[1];
        int gv0, gv1, gv2, gv3;
        int gv4, gv5, gv6, gv7;
        int uv0, uv1, uv2, uv3;
        int uv4, uv5, uv6, uv7;
        q1_q8_unpack_sign16(gate_q0, &gv0, &gv1, &gv2, &gv3);
        q1_q8_unpack_sign16(gate_q1, &gv4, &gv5, &gv6, &gv7);
        q1_q8_unpack_sign16(up_q0, &uv0, &uv1, &uv2, &uv3);
        q1_q8_unpack_sign16(up_q1, &uv4, &uv5, &uv6, &uv7);
        const int4* activation0 = reinterpret_cast<const int4*>(
            x0 + group * 128ULL + (unsigned long long)chunk * 32ULL);
        const int4* activation1 = reinterpret_cast<const int4*>(
            x1 + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation00 = activation0[0];
        int4 activation01 = activation0[1];
        int4 activation10 = activation1[0];
        int4 activation11 = activation1[1];
        int values0[8] = {
            activation00.x, activation00.y, activation00.z, activation00.w,
            activation01.x, activation01.y, activation01.z, activation01.w
        };
        int values1[8] = {
            activation10.x, activation10.y, activation10.z, activation10.w,
            activation11.x, activation11.y, activation11.z, activation11.w
        };
        int gate_dot0 = 0;
        int up_dot0 = 0;
        int gate_dot1 = 0;
        int up_dot1 = 0;
#define Q1_Q8_ROW2_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot0) : "r"(gv##N), "r"(values0[N]), "r"(gate_dot0)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot0) : "r"(uv##N), "r"(values0[N]), "r"(up_dot0)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot1) : "r"(gv##N), "r"(values1[N]), "r"(gate_dot1)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot1) : "r"(uv##N), "r"(values1[N]), "r"(up_dot1));
        Q1_Q8_ROW2_PAIR_DP4A(0)
        Q1_Q8_ROW2_PAIR_DP4A(1)
        Q1_Q8_ROW2_PAIR_DP4A(2)
        Q1_Q8_ROW2_PAIR_DP4A(3)
        Q1_Q8_ROW2_PAIR_DP4A(4)
        Q1_Q8_ROW2_PAIR_DP4A(5)
        Q1_Q8_ROW2_PAIR_DP4A(6)
        Q1_Q8_ROW2_PAIR_DP4A(7)
#undef Q1_Q8_ROW2_PAIR_DP4A
        unsigned int gate_half = 0U;
        unsigned int up_half = 0U;
        if (chunk == 0U) {
            gate_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(gate_block));
            up_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(up_block));
        }
        unsigned int source_lane = lane & ~3U;
        gate_half = __shfl_sync(0xffffffffU, gate_half, source_lane);
        up_half = __shfl_sync(0xffffffffU, up_half, source_lane);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"((unsigned short)gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"((unsigned short)up_half));
        float activation_scale0 = scales0[group * 4ULL + chunk];
        float activation_scale1 = scales1[group * 4ULL + chunk];
        gate_sum0 += (float)gate_dot0 * gate_scale * activation_scale0;
        up_sum0 += (float)up_dot0 * up_scale * activation_scale0;
        gate_sum1 += (float)gate_dot1 * gate_scale * activation_scale1;
        up_sum1 += (float)up_dot1 * up_scale * activation_scale1;
    }
    __shared__ float gate_partial0[3][32];
    __shared__ float up_partial0[3][32];
    __shared__ float gate_partial1[3][32];
    __shared__ float up_partial1[3][32];
    if (warp > 0U) {
        gate_partial0[warp - 1U][lane] = gate_sum0;
        up_partial0[warp - 1U][lane] = up_sum0;
        gate_partial1[warp - 1U][lane] = gate_sum1;
        up_partial1[warp - 1U][lane] = up_sum1;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        gate_sum0 += gate_partial0[split][lane];
        up_sum0 += up_partial0[split][lane];
        gate_sum1 += gate_partial1[split][lane];
        up_sum1 += up_partial1[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        gate_sum0 += __shfl_down_sync(0xffffffffU, gate_sum0, delta);
        up_sum0 += __shfl_down_sync(0xffffffffU, up_sum0, delta);
        gate_sum1 += __shfl_down_sync(0xffffffffU, gate_sum1, delta);
        up_sum1 += __shfl_down_sync(0xffffffffU, up_sum1, delta);
    }
    if (lane == 0U) {
        out0[row] = gate_sum0;
        out0[17408ULL + row] = up_sum0;
        out1[row] = gate_sum1;
        out1[17408ULL + row] = up_sum1;
    }
}

extern "C" __launch_bounds__(128, 4) __global__ void
q1_q8_down_split_k4_packed_factors_vector_activation_row2(
    const signed char* x0, const float* scales0,
    const signed char* x1, const float* scales1,
    const unsigned char* down,
    const float* residual0, const float* residual1,
    float* out0, float* out1, float scale) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 5120ULL) return;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (unsigned long long group = tid >> 2; group < 136ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* block = down + (row * 136ULL + group) * 18ULL;
        const unsigned short* signs = reinterpret_cast<const unsigned short*>(
            block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int q0 = (unsigned int)signs[0];
        unsigned int q1 = (unsigned int)signs[1];
        int v0, v1, v2, v3;
        int v4, v5, v6, v7;
        q1_q8_unpack_sign16(q0, &v0, &v1, &v2, &v3);
        q1_q8_unpack_sign16(q1, &v4, &v5, &v6, &v7);
        const int4* activation0 = reinterpret_cast<const int4*>(
            x0 + group * 128ULL + (unsigned long long)chunk * 32ULL);
        const int4* activation1 = reinterpret_cast<const int4*>(
            x1 + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation00 = activation0[0];
        int4 activation01 = activation0[1];
        int4 activation10 = activation1[0];
        int4 activation11 = activation1[1];
        int values0[8] = {
            activation00.x, activation00.y, activation00.z, activation00.w,
            activation01.x, activation01.y, activation01.z, activation01.w
        };
        int values1[8] = {
            activation10.x, activation10.y, activation10.z, activation10.w,
            activation11.x, activation11.y, activation11.z, activation11.w
        };
        int dot0 = 0;
        int dot1 = 0;
#define Q1_Q8_ROW2_DOWN_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot0) : "r"(v##N), "r"(values0[N]), "r"(dot0)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot1) : "r"(v##N), "r"(values1[N]), "r"(dot1));
        Q1_Q8_ROW2_DOWN_DP4A(0)
        Q1_Q8_ROW2_DOWN_DP4A(1)
        Q1_Q8_ROW2_DOWN_DP4A(2)
        Q1_Q8_ROW2_DOWN_DP4A(3)
        Q1_Q8_ROW2_DOWN_DP4A(4)
        Q1_Q8_ROW2_DOWN_DP4A(5)
        Q1_Q8_ROW2_DOWN_DP4A(6)
        Q1_Q8_ROW2_DOWN_DP4A(7)
#undef Q1_Q8_ROW2_DOWN_DP4A
        unsigned int half = 0U;
        if (chunk == 0U) {
            half = (unsigned int)(*reinterpret_cast<const unsigned short*>(block));
        }
        half = __shfl_sync(0xffffffffU, half, lane & ~3U);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"((unsigned short)half));
        sum0 += (float)dot0 * weight_scale * scales0[group * 4ULL + chunk];
        sum1 += (float)dot1 * weight_scale * scales1[group * 4ULL + chunk];
    }
    __shared__ float partial0[3][32];
    __shared__ float partial1[3][32];
    if (warp > 0U) {
        partial0[warp - 1U][lane] = sum0;
        partial1[warp - 1U][lane] = sum1;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        sum0 += partial0[split][lane];
        sum1 += partial1[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffU, sum0, delta);
        sum1 += __shfl_down_sync(0xffffffffU, sum1, delta);
    }
    if (lane == 0U) {
        out0[row] = residual0[row] + scale * sum0;
        out1[row] = residual1[row] + scale * sum1;
    }
}

// Four independent lineages reuse each packed Q1 weight value. Each lineage
// retains the row2 split-K4 dot, scale, reduction, and write order exactly.
extern "C" __launch_bounds__(128, 2) __global__ void
q1_q8_pair_split_k4_packed_factors_vector_activation_row4(
    const signed char* x0, const float* scales0,
    const signed char* x1, const float* scales1,
    const signed char* x2, const float* scales2,
    const signed char* x3, const float* scales3,
    const unsigned char* gate, const unsigned char* up,
    float* out0, float* out1, float* out2, float* out3) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 17408ULL) return;
    float gate_sum0 = 0.0f, up_sum0 = 0.0f;
    float gate_sum1 = 0.0f, up_sum1 = 0.0f;
    float gate_sum2 = 0.0f, up_sum2 = 0.0f;
    float gate_sum3 = 0.0f, up_sum3 = 0.0f;
    for (unsigned long long group = tid >> 2; group < 40ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* gate_block = gate + (row * 40ULL + group) * 18ULL;
        const unsigned char* up_block = up + (row * 40ULL + group) * 18ULL;
        const unsigned short* gate_signs = reinterpret_cast<const unsigned short*>(
            gate_block + 2ULL + (unsigned long long)chunk * 4ULL);
        const unsigned short* up_signs = reinterpret_cast<const unsigned short*>(
            up_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int gate_q0 = (unsigned int)gate_signs[0];
        unsigned int gate_q1 = (unsigned int)gate_signs[1];
        unsigned int up_q0 = (unsigned int)up_signs[0];
        unsigned int up_q1 = (unsigned int)up_signs[1];
        int gv0, gv1, gv2, gv3, gv4, gv5, gv6, gv7;
        int uv0, uv1, uv2, uv3, uv4, uv5, uv6, uv7;
        q1_q8_unpack_sign16(gate_q0, &gv0, &gv1, &gv2, &gv3);
        q1_q8_unpack_sign16(gate_q1, &gv4, &gv5, &gv6, &gv7);
        q1_q8_unpack_sign16(up_q0, &uv0, &uv1, &uv2, &uv3);
        q1_q8_unpack_sign16(up_q1, &uv4, &uv5, &uv6, &uv7);
        unsigned int gate_half = 0U;
        unsigned int up_half = 0U;
        if (chunk == 0U) {
            gate_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(gate_block));
            up_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(up_block));
        }
        unsigned int source_lane = lane & ~3U;
        gate_half = __shfl_sync(0xffffffffU, gate_half, source_lane);
        up_half = __shfl_sync(0xffffffffU, up_half, source_lane);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"((unsigned short)gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"((unsigned short)up_half));
#define Q1_Q8_ROW4_GATE_UP_ACCUMULATE(R, X, SCALES) \
        { \
            const int4* activation = reinterpret_cast<const int4*>( \
                X + group * 128ULL + (unsigned long long)chunk * 32ULL); \
            int4 activation0 = activation[0]; \
            int4 activation1 = activation[1]; \
            int values[8] = { \
                activation0.x, activation0.y, activation0.z, activation0.w, \
                activation1.x, activation1.y, activation1.z, activation1.w \
            }; \
            int gate_dot = 0; \
            int up_dot = 0; \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv0), "r"(values[0]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv0), "r"(values[0]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv1), "r"(values[1]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv1), "r"(values[1]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv2), "r"(values[2]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv2), "r"(values[2]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv3), "r"(values[3]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv3), "r"(values[3]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv4), "r"(values[4]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv4), "r"(values[4]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv5), "r"(values[5]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv5), "r"(values[5]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv6), "r"(values[6]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv6), "r"(values[6]), "r"(up_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"(gv7), "r"(values[7]), "r"(gate_dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"(uv7), "r"(values[7]), "r"(up_dot)); \
            float activation_scale = SCALES[group * 4ULL + chunk]; \
            gate_sum##R += (float)gate_dot * gate_scale * activation_scale; \
            up_sum##R += (float)up_dot * up_scale * activation_scale; \
        }
        Q1_Q8_ROW4_GATE_UP_ACCUMULATE(0, x0, scales0)
        Q1_Q8_ROW4_GATE_UP_ACCUMULATE(1, x1, scales1)
        Q1_Q8_ROW4_GATE_UP_ACCUMULATE(2, x2, scales2)
        Q1_Q8_ROW4_GATE_UP_ACCUMULATE(3, x3, scales3)
#undef Q1_Q8_ROW4_GATE_UP_ACCUMULATE
    }
    __shared__ float gate_partial[4][3][32];
    __shared__ float up_partial[4][3][32];
    if (warp > 0U) {
        gate_partial[0][warp - 1U][lane] = gate_sum0;
        up_partial[0][warp - 1U][lane] = up_sum0;
        gate_partial[1][warp - 1U][lane] = gate_sum1;
        up_partial[1][warp - 1U][lane] = up_sum1;
        gate_partial[2][warp - 1U][lane] = gate_sum2;
        up_partial[2][warp - 1U][lane] = up_sum2;
        gate_partial[3][warp - 1U][lane] = gate_sum3;
        up_partial[3][warp - 1U][lane] = up_sum3;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        gate_sum0 += gate_partial[0][split][lane]; up_sum0 += up_partial[0][split][lane];
        gate_sum1 += gate_partial[1][split][lane]; up_sum1 += up_partial[1][split][lane];
        gate_sum2 += gate_partial[2][split][lane]; up_sum2 += up_partial[2][split][lane];
        gate_sum3 += gate_partial[3][split][lane]; up_sum3 += up_partial[3][split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        gate_sum0 += __shfl_down_sync(0xffffffffU, gate_sum0, delta);
        up_sum0 += __shfl_down_sync(0xffffffffU, up_sum0, delta);
        gate_sum1 += __shfl_down_sync(0xffffffffU, gate_sum1, delta);
        up_sum1 += __shfl_down_sync(0xffffffffU, up_sum1, delta);
        gate_sum2 += __shfl_down_sync(0xffffffffU, gate_sum2, delta);
        up_sum2 += __shfl_down_sync(0xffffffffU, up_sum2, delta);
        gate_sum3 += __shfl_down_sync(0xffffffffU, gate_sum3, delta);
        up_sum3 += __shfl_down_sync(0xffffffffU, up_sum3, delta);
    }
    if (lane == 0U) {
        out0[row] = gate_sum0; out0[17408ULL + row] = up_sum0;
        out1[row] = gate_sum1; out1[17408ULL + row] = up_sum1;
        out2[row] = gate_sum2; out2[17408ULL + row] = up_sum2;
        out3[row] = gate_sum3; out3[17408ULL + row] = up_sum3;
    }
}

extern "C" __launch_bounds__(128, 2) __global__ void
q1_q8_down_split_k4_packed_factors_vector_activation_row4(
    const signed char* x0, const float* scales0,
    const signed char* x1, const float* scales1,
    const signed char* x2, const float* scales2,
    const signed char* x3, const float* scales3,
    const unsigned char* down,
    const float* residual0, const float* residual1,
    const float* residual2, const float* residual3,
    float* out0, float* out1, float* out2, float* out3, float scale) {
    if (blockDim.x != 128U) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= 5120ULL) return;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (unsigned long long group = tid >> 2; group < 136ULL; group += 32ULL) {
        unsigned int chunk = tid & 3U;
        const unsigned char* block = down + (row * 136ULL + group) * 18ULL;
        const unsigned short* signs = reinterpret_cast<const unsigned short*>(
            block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int q0 = (unsigned int)signs[0];
        unsigned int q1 = (unsigned int)signs[1];
        int v0, v1, v2, v3, v4, v5, v6, v7;
        q1_q8_unpack_sign16(q0, &v0, &v1, &v2, &v3);
        q1_q8_unpack_sign16(q1, &v4, &v5, &v6, &v7);
        unsigned int half = 0U;
        if (chunk == 0U) half = (unsigned int)(*reinterpret_cast<const unsigned short*>(block));
        half = __shfl_sync(0xffffffffU, half, lane & ~3U);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"((unsigned short)half));
#define Q1_Q8_ROW4_DOWN_ACCUMULATE(R, X, SCALES) \
        { \
            const int4* activation = reinterpret_cast<const int4*>( \
                X + group * 128ULL + (unsigned long long)chunk * 32ULL); \
            int4 activation0 = activation[0]; \
            int4 activation1 = activation[1]; \
            int values[8] = { \
                activation0.x, activation0.y, activation0.z, activation0.w, \
                activation1.x, activation1.y, activation1.z, activation1.w \
            }; \
            int dot = 0; \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v0), "r"(values[0]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v1), "r"(values[1]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v2), "r"(values[2]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v3), "r"(values[3]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v4), "r"(values[4]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v5), "r"(values[5]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v6), "r"(values[6]), "r"(dot)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(v7), "r"(values[7]), "r"(dot)); \
            sum##R += (float)dot * weight_scale * SCALES[group * 4ULL + chunk]; \
        }
        Q1_Q8_ROW4_DOWN_ACCUMULATE(0, x0, scales0)
        Q1_Q8_ROW4_DOWN_ACCUMULATE(1, x1, scales1)
        Q1_Q8_ROW4_DOWN_ACCUMULATE(2, x2, scales2)
        Q1_Q8_ROW4_DOWN_ACCUMULATE(3, x3, scales3)
#undef Q1_Q8_ROW4_DOWN_ACCUMULATE
    }
    __shared__ float partial[4][3][32];
    if (warp > 0U) {
        partial[0][warp - 1U][lane] = sum0;
        partial[1][warp - 1U][lane] = sum1;
        partial[2][warp - 1U][lane] = sum2;
        partial[3][warp - 1U][lane] = sum3;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        sum0 += partial[0][split][lane];
        sum1 += partial[1][split][lane];
        sum2 += partial[2][split][lane];
        sum3 += partial[3][split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffU, sum0, delta);
        sum1 += __shfl_down_sync(0xffffffffU, sum1, delta);
        sum2 += __shfl_down_sync(0xffffffffU, sum2, delta);
        sum3 += __shfl_down_sync(0xffffffffU, sum3, delta);
    }
    if (lane == 0U) {
        out0[row] = residual0[row] + scale * sum0;
        out1[row] = residual1[row] + scale * sum1;
        out2[row] = residual2[row] + scale * sum2;
        out3[row] = residual3[row] + scale * sum3;
    }
}

extern "C" __global__ void q1_q8_grouped_projection(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    unsigned long long spec = (unsigned long long)blockIdx.z;
    if (spec >= spec_count || spec_count > 4 || cols != 5120) return;
    const unsigned char* weight = weight0;
    unsigned long long offset = offset0;
    unsigned long long rows = rows0;
    if (spec == 1) { weight=weight1; offset=offset1; rows=rows1; }
    else if (spec == 2) { weight=weight2; offset=offset2; rows=rows2; }
    else if (spec == 3) { weight=weight3; offset=offset3; rows=rows3; }
    unsigned long long row =
        (unsigned long long)blockIdx.x*(blockDim.x/32)+(threadIdx.x/32);
    if (!weight || row >= rows || row >= max_rows) return;
    float value = q1_q8_dot(x, scales, weight, row, cols);
    if (!(threadIdx.x&31)) out[offset+row]=value;
}

// Preserve the exact per-row Q1/Q8 dot product while packing disjoint
// projection rows into one launch domain. The rectangular grouped route gives
// every projection the largest row count and discards most warps for narrow
// q/k/v or linear-attention roles.
extern "C" __global__ void q1_q8_grouped_projection_flattened(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    if (spec_count == 0 || spec_count > 4 || cols != 5120 || max_rows == 0) return;
    unsigned long long row =
        (unsigned long long)blockIdx.x*(blockDim.x/32)+(threadIdx.x/32);
    unsigned long long total_rows = rows0;
    if (spec_count > 1) total_rows += rows1;
    if (spec_count > 2) total_rows += rows2;
    if (spec_count > 3) total_rows += rows3;
    if (row >= total_rows) return;

    const unsigned char* weight = weight0;
    unsigned long long offset = offset0;
    unsigned long long local_row = row;
    unsigned long long rows = rows0;
    if (local_row >= rows0 && spec_count > 1) {
        local_row -= rows0;
        weight = weight1;
        offset = offset1;
        rows = rows1;
        if (local_row >= rows1 && spec_count > 2) {
            local_row -= rows1;
            weight = weight2;
            offset = offset2;
            rows = rows2;
            if (local_row >= rows2 && spec_count > 3) {
                local_row -= rows2;
                weight = weight3;
                offset = offset3;
                rows = rows3;
            }
        }
    }
    if (!weight || local_row >= rows || local_row >= max_rows) return;
    float value = q1_q8_dot(x, scales, weight, local_row, cols);
    if (!(threadIdx.x&31)) out[offset+local_row]=value;
}

// Exact F32-activation counterpart of the monolithic fixed4 Q1 projection.
extern "C" __global__ void q1_grouped_projection_f32(
    const float* x,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long batch, unsigned long long max_rows,
    unsigned long long cols, float alpha, float beta) {
    if ((blockDim.x & 31U) != 0U || (cols & 127ULL) != 0ULL ||
        cols == 0ULL || spec_count == 0ULL || spec_count > 4ULL || max_rows == 0ULL) return;
    unsigned long long spec = (unsigned long long)blockIdx.z;
    if (spec >= spec_count) return;
    const unsigned char* weight = weight0;
    unsigned long long output_offset = offset0;
    unsigned long long rows = rows0;
    if (spec == 1ULL) { weight=weight1; output_offset=offset1; rows=rows1; }
    else if (spec == 2ULL) { weight=weight2; output_offset=offset2; rows=rows2; }
    else if (spec == 3ULL) { weight=weight3; output_offset=offset3; rows=rows3; }
    if (!weight || rows == 0ULL) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || row >= max_rows || batch_row >= batch) return;
    unsigned long long groups = cols >> 7;
    unsigned long long x_row_base = batch_row * cols;
    unsigned long long payload_row_base = row * groups * 18ULL;
    float acc = 0.0f;
    for (unsigned long long group = 0ULL; group < groups; ++group) {
        unsigned long long payload_base = payload_row_base + group * 18ULL;
        float d = 0.0f;
        if (lane == 0U) {
            unsigned short h = (unsigned short)weight[payload_base] |
                ((unsigned short)weight[payload_base + 1ULL] << 8);
            d = q1_projection_f16_to_f32(h);
        }
        unsigned int sign_word = 0U;
        if (lane < 4U) {
            unsigned long long sign_base = payload_base + 2ULL + (unsigned long long)lane * 4ULL;
            sign_word = (unsigned int)weight[sign_base] |
                ((unsigned int)weight[sign_base + 1ULL] << 8) |
                ((unsigned int)weight[sign_base + 2ULL] << 16) |
                ((unsigned int)weight[sign_base + 3ULL] << 24);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        unsigned long long x_group_base = x_row_base + (group << 7);
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
            float xv = x[x_group_base + (unsigned long long)(word << 5) + lane];
            float value = ((signs >> lane) & 1U) == 0U ? -d : d;
            acc += xv * value;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        unsigned long long out_index = output_offset + batch_row * rows + row;
        q1_projection_write_axpby(out, out_index, alpha, acc, beta);
    }
}

// Exact single-row counterpart with disjoint projection rows packed into one
// launch domain. Each warp retains the original per-row accumulation order.
extern "C" __global__ void q1_grouped_projection_flattened_f32(
    const float* x,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long batch, unsigned long long max_rows,
    unsigned long long cols, float alpha, float beta) {
    if ((blockDim.x & 31U) != 0U || (cols & 127ULL) != 0ULL ||
        cols == 0ULL || spec_count == 0ULL || spec_count > 4ULL ||
        batch != 1ULL || max_rows == 0ULL) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long total_rows = rows0;
    if (spec_count > 1ULL) total_rows += rows1;
    if (spec_count > 2ULL) total_rows += rows2;
    if (spec_count > 3ULL) total_rows += rows3;
    if (row >= total_rows) return;

    const unsigned char* weight = weight0;
    unsigned long long output_offset = offset0;
    unsigned long long local_row = row;
    unsigned long long rows = rows0;
    if (local_row >= rows0 && spec_count > 1ULL) {
        local_row -= rows0;
        weight = weight1;
        output_offset = offset1;
        rows = rows1;
        if (local_row >= rows1 && spec_count > 2ULL) {
            local_row -= rows1;
            weight = weight2;
            output_offset = offset2;
            rows = rows2;
            if (local_row >= rows2 && spec_count > 3ULL) {
                local_row -= rows2;
                weight = weight3;
                output_offset = offset3;
                rows = rows3;
            }
        }
    }
    if (!weight || local_row >= rows || local_row >= max_rows) return;

    unsigned long long groups = cols >> 7;
    unsigned long long payload_row_base = local_row * groups * 18ULL;
    float acc = 0.0f;
    for (unsigned long long group = 0ULL; group < groups; ++group) {
        unsigned long long payload_base = payload_row_base + group * 18ULL;
        float d = 0.0f;
        if (lane == 0U) {
            unsigned short h = (unsigned short)weight[payload_base] |
                ((unsigned short)weight[payload_base + 1ULL] << 8);
            d = q1_projection_f16_to_f32(h);
        }
        unsigned int sign_word = 0U;
        if (lane < 4U) {
            unsigned long long sign_base = payload_base + 2ULL + (unsigned long long)lane * 4ULL;
            sign_word = (unsigned int)weight[sign_base] |
                ((unsigned int)weight[sign_base + 1ULL] << 8) |
                ((unsigned int)weight[sign_base + 2ULL] << 16) |
                ((unsigned int)weight[sign_base + 3ULL] << 24);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        unsigned long long x_group_base = group << 7;
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
            float xv = x[x_group_base + (unsigned long long)(word << 5) + lane];
            float value = ((signs >> lane) & 1U) == 0U ? -d : d;
            acc += xv * value;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        q1_projection_write_axpby(out, output_offset + local_row, alpha, acc, beta);
    }
}

__device__ __forceinline__ bool q1_flattened_projection_row(
    unsigned long long row, unsigned long long spec_count,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    unsigned long long max_rows,
    const unsigned char** weight, unsigned long long* output_offset,
    unsigned long long* local_row) {
    *weight = weight0;
    *output_offset = offset0;
    *local_row = row;
    unsigned long long rows = rows0;
    if (*local_row >= rows0 && spec_count > 1ULL) {
        *local_row -= rows0;
        *weight = weight1;
        *output_offset = offset1;
        rows = rows1;
        if (*local_row >= rows1 && spec_count > 2ULL) {
            *local_row -= rows1;
            *weight = weight2;
            *output_offset = offset2;
            rows = rows2;
            if (*local_row >= rows2 && spec_count > 3ULL) {
                *local_row -= rows2;
                *weight = weight3;
                *output_offset = offset3;
                rows = rows3;
            }
        }
    }
    return *weight && *local_row < rows && *local_row < max_rows;
}

// One warp computes two source-ordered output rows. Both rows preserve the
// exact scalar accumulation and warp-reduction order while sharing each F32
// activation load.
extern "C" __global__ void q1_grouped_projection_flattened_row_pair_f32(
    const float* x,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long batch, unsigned long long max_rows,
    unsigned long long cols, float alpha, float beta) {
    if ((blockDim.x & 31U) != 0U || (cols & 127ULL) != 0ULL ||
        cols == 0ULL || spec_count == 0ULL || spec_count > 4ULL ||
        batch != 1ULL || max_rows == 0ULL) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long pair =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long row0 = pair << 1;
    unsigned long long total_rows = rows0;
    if (spec_count > 1ULL) total_rows += rows1;
    if (spec_count > 2ULL) total_rows += rows2;
    if (spec_count > 3ULL) total_rows += rows3;
    if (row0 >= total_rows) return;
    unsigned long long row1 = row0 + 1ULL;

    const unsigned char* weight_first = 0;
    const unsigned char* weight_second = 0;
    unsigned long long output_offset_first = 0ULL;
    unsigned long long output_offset_second = 0ULL;
    unsigned long long local_row_first = 0ULL;
    unsigned long long local_row_second = 0ULL;
    bool first_valid = q1_flattened_projection_row(
        row0, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_first, &output_offset_first, &local_row_first);
    bool second_valid = row1 < total_rows && q1_flattened_projection_row(
        row1, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_second, &output_offset_second, &local_row_second);
    if (!first_valid) return;

    unsigned long long groups = cols >> 7;
    unsigned long long payload_row_first = local_row_first * groups * 18ULL;
    unsigned long long payload_row_second = local_row_second * groups * 18ULL;
    float acc_first = 0.0f;
    float acc_second = 0.0f;
    for (unsigned long long group = 0ULL; group < groups; ++group) {
        unsigned long long payload_first = payload_row_first + group * 18ULL;
        unsigned long long payload_second = payload_row_second + group * 18ULL;
        float d_first = 0.0f;
        float d_second = 0.0f;
        if (lane == 0U) {
            unsigned short h_first = (unsigned short)weight_first[payload_first] |
                ((unsigned short)weight_first[payload_first + 1ULL] << 8);
            d_first = q1_projection_f16_to_f32(h_first);
            if (second_valid) {
                unsigned short h_second = (unsigned short)weight_second[payload_second] |
                    ((unsigned short)weight_second[payload_second + 1ULL] << 8);
                d_second = q1_projection_f16_to_f32(h_second);
            }
        }
        unsigned int signs_first = 0U;
        unsigned int signs_second = 0U;
        if (lane < 4U) {
            unsigned long long sign_first = payload_first + 2ULL + (unsigned long long)lane * 4ULL;
            signs_first = (unsigned int)weight_first[sign_first] |
                ((unsigned int)weight_first[sign_first + 1ULL] << 8) |
                ((unsigned int)weight_first[sign_first + 2ULL] << 16) |
                ((unsigned int)weight_first[sign_first + 3ULL] << 24);
            if (second_valid) {
                unsigned long long sign_second = payload_second + 2ULL + (unsigned long long)lane * 4ULL;
                signs_second = (unsigned int)weight_second[sign_second] |
                    ((unsigned int)weight_second[sign_second + 1ULL] << 8) |
                    ((unsigned int)weight_second[sign_second + 2ULL] << 16) |
                    ((unsigned int)weight_second[sign_second + 3ULL] << 24);
            }
        }
        d_first = __shfl_sync(0xFFFFFFFFU, d_first, 0);
        d_second = __shfl_sync(0xFFFFFFFFU, d_second, 0);
        unsigned long long x_group_base = group << 7;
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int mask_first = __shfl_sync(0xFFFFFFFFU, signs_first, word);
            unsigned int mask_second = __shfl_sync(0xFFFFFFFFU, signs_second, word);
            float xv = x[x_group_base + (unsigned long long)(word << 5) + lane];
            float value_first = ((mask_first >> lane) & 1U) == 0U ? -d_first : d_first;
            acc_first += xv * value_first;
            if (second_valid) {
                float value_second = ((mask_second >> lane) & 1U) == 0U ? -d_second : d_second;
                acc_second += xv * value_second;
            }
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc_first += __shfl_down_sync(0xFFFFFFFFU, acc_first, offset);
        acc_second += __shfl_down_sync(0xFFFFFFFFU, acc_second, offset);
    }
    if (lane == 0U) {
        q1_projection_write_axpby(
            out, output_offset_first + local_row_first, alpha, acc_first, beta);
        if (second_valid) {
            q1_projection_write_axpby(
                out, output_offset_second + local_row_second, alpha, acc_second, beta);
        }
    }
}

// Prism-style Q1/Q8 MMVQ mapping for disjoint attention projections. Four
// threads own each 128-value Q1 group, four warps partition K, and adjacent
// output rows reuse the same eight packed activation words per thread.
extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_grouped_projection_chunked_k4_row_pair(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    if (blockDim.x != 128U || (cols & 127ULL) != 0ULL || cols == 0ULL ||
        spec_count == 0ULL || spec_count > 4ULL || max_rows == 0ULL) return;

    unsigned long long total_rows = rows0;
    if (spec_count > 1ULL) total_rows += rows1;
    if (spec_count > 2ULL) total_rows += rows2;
    if (spec_count > 3ULL) total_rows += rows3;
    unsigned long long row0 = (unsigned long long)blockIdx.x << 1;
    if (row0 >= total_rows) return;
    unsigned long long row1 = row0 + 1ULL;

    const unsigned char* weight_first = 0;
    const unsigned char* weight_second = 0;
    unsigned long long output_offset_first = 0ULL;
    unsigned long long output_offset_second = 0ULL;
    unsigned long long local_row_first = 0ULL;
    unsigned long long local_row_second = 0ULL;
    bool first_valid = q1_flattened_projection_row(
        row0, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_first, &output_offset_first, &local_row_first);
    bool second_valid = row1 < total_rows && q1_flattened_projection_row(
        row1, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_second, &output_offset_second, &local_row_second);
    if (!first_valid) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5;
    unsigned int chunk = tid & 3U;
    unsigned long long groups = cols >> 7;
    unsigned long long payload_row_first = local_row_first * groups * 18ULL;
    unsigned long long payload_row_second = local_row_second * groups * 18ULL;
    float first_sum = 0.0f;
    float second_sum = 0.0f;

    for (unsigned long long group = tid >> 2; group < groups; group += 32ULL) {
        const unsigned char* first_block =
            weight_first + payload_row_first + group * 18ULL;
        unsigned int first_q0 =
            (unsigned int)first_block[2ULL + chunk * 4ULL] |
            ((unsigned int)first_block[3ULL + chunk * 4ULL] << 8);
        unsigned int first_q1 =
            (unsigned int)first_block[4ULL + chunk * 4ULL] |
            ((unsigned int)first_block[5ULL + chunk * 4ULL] << 8);
        int fv0, fv1, fv2, fv3;
        int fv4, fv5, fv6, fv7;
        q1_q8_unpack_sign16(first_q0, &fv0, &fv1, &fv2, &fv3);
        q1_q8_unpack_sign16(first_q1, &fv4, &fv5, &fv6, &fv7);

        int sv0 = 0, sv1 = 0, sv2 = 0, sv3 = 0;
        int sv4 = 0, sv5 = 0, sv6 = 0, sv7 = 0;
        const unsigned char* second_block = 0;
        if (second_valid) {
            second_block = weight_second + payload_row_second + group * 18ULL;
            unsigned int second_q0 =
                (unsigned int)second_block[2ULL + chunk * 4ULL] |
                ((unsigned int)second_block[3ULL + chunk * 4ULL] << 8);
            unsigned int second_q1 =
                (unsigned int)second_block[4ULL + chunk * 4ULL] |
                ((unsigned int)second_block[5ULL + chunk * 4ULL] << 8);
            q1_q8_unpack_sign16(second_q0, &sv0, &sv1, &sv2, &sv3);
            q1_q8_unpack_sign16(second_q1, &sv4, &sv5, &sv6, &sv7);
        }

        const int* activation = reinterpret_cast<const int*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int first_dot = 0;
        int second_dot = 0;
#define Q1_Q8_GROUPED_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(first_dot) : "r"(fv##N), "r"(activation[N]), "r"(first_dot)); \
        if (second_valid) asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(second_dot) : "r"(sv##N), "r"(activation[N]), "r"(second_dot));
        Q1_Q8_GROUPED_PAIR_DP4A(0)
        Q1_Q8_GROUPED_PAIR_DP4A(1)
        Q1_Q8_GROUPED_PAIR_DP4A(2)
        Q1_Q8_GROUPED_PAIR_DP4A(3)
        Q1_Q8_GROUPED_PAIR_DP4A(4)
        Q1_Q8_GROUPED_PAIR_DP4A(5)
        Q1_Q8_GROUPED_PAIR_DP4A(6)
        Q1_Q8_GROUPED_PAIR_DP4A(7)
#undef Q1_Q8_GROUPED_PAIR_DP4A

        unsigned short first_half = (unsigned short)first_block[0] |
            ((unsigned short)first_block[1] << 8);
        float first_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(first_scale) : "h"(first_half));
        float activation_scale = scales[group * 4ULL + chunk];
        first_sum += (float)first_dot * first_scale * activation_scale;
        if (second_valid) {
            unsigned short second_half = (unsigned short)second_block[0] |
                ((unsigned short)second_block[1] << 8);
            float second_scale;
            asm("cvt.f32.f16 %0, %1;" : "=f"(second_scale) : "h"(second_half));
            second_sum += (float)second_dot * second_scale * activation_scale;
        }
    }

    __shared__ float first_partial[3][32];
    __shared__ float second_partial[3][32];
    if (warp > 0U) {
        first_partial[warp - 1U][lane] = first_sum;
        second_partial[warp - 1U][lane] = second_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        first_sum += first_partial[split][lane];
        second_sum += second_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        first_sum += __shfl_down_sync(0xFFFFFFFFU, first_sum, delta);
        second_sum += __shfl_down_sync(0xFFFFFFFFU, second_sum, delta);
    }
    if (lane == 0U) {
        out[output_offset_first + local_row_first] = first_sum;
        if (second_valid) {
            out[output_offset_second + local_row_second] = second_sum;
        }
    }
}

// Preserve the qualified attention row-pair/split-K4 geometry while loading
// packed Q1 sign words directly and sharing each row scale across its four
// chunk lanes. Activation scales and every DP4A/reduction boundary are exact.
extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    if (blockDim.x != 128U || (cols & 127ULL) != 0ULL || cols == 0ULL ||
        spec_count == 0ULL || spec_count > 4ULL || max_rows == 0ULL) return;

    unsigned long long total_rows = rows0;
    if (spec_count > 1ULL) total_rows += rows1;
    if (spec_count > 2ULL) total_rows += rows2;
    if (spec_count > 3ULL) total_rows += rows3;
    unsigned long long row0 = (unsigned long long)blockIdx.x << 1;
    if (row0 >= total_rows) return;
    unsigned long long row1 = row0 + 1ULL;

    const unsigned char* weight_first = 0;
    const unsigned char* weight_second = 0;
    unsigned long long output_offset_first = 0ULL;
    unsigned long long output_offset_second = 0ULL;
    unsigned long long local_row_first = 0ULL;
    unsigned long long local_row_second = 0ULL;
    bool first_valid = q1_flattened_projection_row(
        row0, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_first, &output_offset_first, &local_row_first);
    bool second_valid = row1 < total_rows && q1_flattened_projection_row(
        row1, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_second, &output_offset_second, &local_row_second);
    if (!first_valid) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5;
    unsigned int chunk = tid & 3U;
    unsigned long long groups = cols >> 7;
    unsigned long long payload_row_first = local_row_first * groups * 18ULL;
    unsigned long long payload_row_second = local_row_second * groups * 18ULL;
    float first_sum = 0.0f;
    float second_sum = 0.0f;

    for (unsigned long long group = tid >> 2; group < groups; group += 32ULL) {
        const unsigned char* first_block =
            weight_first + payload_row_first + group * 18ULL;
        const unsigned short* first_signs = reinterpret_cast<const unsigned short*>(
            first_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int first_q0 = (unsigned int)first_signs[0];
        unsigned int first_q1 = (unsigned int)first_signs[1];
        int fv0, fv1, fv2, fv3;
        int fv4, fv5, fv6, fv7;
        q1_q8_unpack_sign16(first_q0, &fv0, &fv1, &fv2, &fv3);
        q1_q8_unpack_sign16(first_q1, &fv4, &fv5, &fv6, &fv7);

        int sv0 = 0, sv1 = 0, sv2 = 0, sv3 = 0;
        int sv4 = 0, sv5 = 0, sv6 = 0, sv7 = 0;
        const unsigned char* second_block = 0;
        if (second_valid) {
            second_block = weight_second + payload_row_second + group * 18ULL;
            const unsigned short* second_signs = reinterpret_cast<const unsigned short*>(
                second_block + 2ULL + (unsigned long long)chunk * 4ULL);
            unsigned int second_q0 = (unsigned int)second_signs[0];
            unsigned int second_q1 = (unsigned int)second_signs[1];
            q1_q8_unpack_sign16(second_q0, &sv0, &sv1, &sv2, &sv3);
            q1_q8_unpack_sign16(second_q1, &sv4, &sv5, &sv6, &sv7);
        }

        const int* activation = reinterpret_cast<const int*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int first_dot = 0;
        int second_dot = 0;
#define Q1_Q8_PACKED_GROUPED_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(first_dot) : "r"(fv##N), "r"(activation[N]), "r"(first_dot)); \
        if (second_valid) asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(second_dot) : "r"(sv##N), "r"(activation[N]), "r"(second_dot));
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(0)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(1)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(2)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(3)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(4)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(5)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(6)
        Q1_Q8_PACKED_GROUPED_PAIR_DP4A(7)
#undef Q1_Q8_PACKED_GROUPED_PAIR_DP4A

        unsigned int first_half = 0U;
        unsigned int second_half = 0U;
        if (chunk == 0U) {
            first_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(first_block));
            if (second_valid) {
                second_half =
                    (unsigned int)(*reinterpret_cast<const unsigned short*>(second_block));
            }
        }
        unsigned int source_lane = lane & ~3U;
        first_half = __shfl_sync(0xFFFFFFFFU, first_half, source_lane);
        second_half = __shfl_sync(0xFFFFFFFFU, second_half, source_lane);
        float first_scale;
        float second_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(first_scale) : "h"((unsigned short)first_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(second_scale) : "h"((unsigned short)second_half));
        float activation_scale = scales[group * 4ULL + chunk];
        first_sum += (float)first_dot * first_scale * activation_scale;
        if (second_valid) {
            second_sum += (float)second_dot * second_scale * activation_scale;
        }
    }

    __shared__ float first_partial[3][32];
    __shared__ float second_partial[3][32];
    if (warp > 0U) {
        first_partial[warp - 1U][lane] = first_sum;
        second_partial[warp - 1U][lane] = second_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        first_sum += first_partial[split][lane];
        second_sum += second_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        first_sum += __shfl_down_sync(0xFFFFFFFFU, first_sum, delta);
        second_sum += __shfl_down_sync(0xFFFFFFFFU, second_sum, delta);
    }
    if (lane == 0U) {
        out[output_offset_first + local_row_first] = first_sum;
        if (second_valid) {
            out[output_offset_second + local_row_second] = second_sum;
        }
    }
}

// Preserve the qualified attention row-pair/split-K4 packed-factor path while
// issuing each aligned 32-byte Q8 activation chunk as two vector loads.
// DP4A issue order, reductions, and output placement remain unchanged.
__device__ __forceinline__ void
q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_body(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    if (blockDim.x != 128U || (cols & 127ULL) != 0ULL || cols == 0ULL ||
        spec_count == 0ULL || spec_count > 4ULL || max_rows == 0ULL) return;

    unsigned long long total_rows = rows0;
    if (spec_count > 1ULL) total_rows += rows1;
    if (spec_count > 2ULL) total_rows += rows2;
    if (spec_count > 3ULL) total_rows += rows3;
    unsigned long long row0 = (unsigned long long)blockIdx.x << 1;
    if (row0 >= total_rows) return;
    unsigned long long row1 = row0 + 1ULL;

    const unsigned char* weight_first = 0;
    const unsigned char* weight_second = 0;
    unsigned long long output_offset_first = 0ULL;
    unsigned long long output_offset_second = 0ULL;
    unsigned long long local_row_first = 0ULL;
    unsigned long long local_row_second = 0ULL;
    bool first_valid = q1_flattened_projection_row(
        row0, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_first, &output_offset_first, &local_row_first);
    bool second_valid = row1 < total_rows && q1_flattened_projection_row(
        row1, spec_count, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        max_rows, &weight_second, &output_offset_second, &local_row_second);
    if (!first_valid) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5;
    unsigned int chunk = tid & 3U;
    unsigned long long groups = cols >> 7;
    unsigned long long payload_row_first = local_row_first * groups * 18ULL;
    unsigned long long payload_row_second = local_row_second * groups * 18ULL;
    float first_sum = 0.0f;
    float second_sum = 0.0f;

    for (unsigned long long group = tid >> 2; group < groups; group += 32ULL) {
        const unsigned char* first_block =
            weight_first + payload_row_first + group * 18ULL;
        const unsigned short* first_signs = reinterpret_cast<const unsigned short*>(
            first_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int first_q0 = (unsigned int)first_signs[0];
        unsigned int first_q1 = (unsigned int)first_signs[1];
        int fv0, fv1, fv2, fv3;
        int fv4, fv5, fv6, fv7;
        q1_q8_unpack_sign16(first_q0, &fv0, &fv1, &fv2, &fv3);
        q1_q8_unpack_sign16(first_q1, &fv4, &fv5, &fv6, &fv7);

        int sv0 = 0, sv1 = 0, sv2 = 0, sv3 = 0;
        int sv4 = 0, sv5 = 0, sv6 = 0, sv7 = 0;
        const unsigned char* second_block = 0;
        if (second_valid) {
            second_block = weight_second + payload_row_second + group * 18ULL;
            const unsigned short* second_signs = reinterpret_cast<const unsigned short*>(
                second_block + 2ULL + (unsigned long long)chunk * 4ULL);
            unsigned int second_q0 = (unsigned int)second_signs[0];
            unsigned int second_q1 = (unsigned int)second_signs[1];
            q1_q8_unpack_sign16(second_q0, &sv0, &sv1, &sv2, &sv3);
            q1_q8_unpack_sign16(second_q1, &sv4, &sv5, &sv6, &sv7);
        }

        const int4* activation = reinterpret_cast<const int4*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation0 = activation[0];
        int4 activation1 = activation[1];
        int activation_values[8] = {
            activation0.x, activation0.y, activation0.z, activation0.w,
            activation1.x, activation1.y, activation1.z, activation1.w
        };
        int first_dot = 0;
        int second_dot = 0;
#define Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(first_dot) : "r"(fv##N), "r"(activation_values[N]), "r"(first_dot)); \
        if (second_valid) asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(second_dot) : "r"(sv##N), "r"(activation_values[N]), "r"(second_dot));
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(0)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(1)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(2)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(3)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(4)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(5)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(6)
        Q1_Q8_VECTOR_GROUPED_PAIR_DP4A(7)
#undef Q1_Q8_VECTOR_GROUPED_PAIR_DP4A

        unsigned int first_half = 0U;
        unsigned int second_half = 0U;
        if (chunk == 0U) {
            first_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(first_block));
            if (second_valid) {
                second_half =
                    (unsigned int)(*reinterpret_cast<const unsigned short*>(second_block));
            }
        }
        unsigned int source_lane = lane & ~3U;
        first_half = __shfl_sync(0xFFFFFFFFU, first_half, source_lane);
        second_half = __shfl_sync(0xFFFFFFFFU, second_half, source_lane);
        float first_scale;
        float second_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(first_scale) : "h"((unsigned short)first_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(second_scale) : "h"((unsigned short)second_half));
        float activation_scale = scales[group * 4ULL + chunk];
        first_sum += (float)first_dot * first_scale * activation_scale;
        if (second_valid) {
            second_sum += (float)second_dot * second_scale * activation_scale;
        }
    }

    __shared__ float first_partial[3][32];
    __shared__ float second_partial[3][32];
    if (warp > 0U) {
        first_partial[warp - 1U][lane] = first_sum;
        second_partial[warp - 1U][lane] = second_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        first_sum += first_partial[split][lane];
        second_sum += second_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        first_sum += __shfl_down_sync(0xFFFFFFFFU, first_sum, delta);
        second_sum += __shfl_down_sync(0xFFFFFFFFU, second_sum, delta);
    }
    if (lane == 0U) {
        out[output_offset_first + local_row_first] = first_sum;
        if (second_valid) {
            out[output_offset_second + local_row_second] = second_sum;
        }
    }
}

extern "C" __launch_bounds__(128, 1) __global__ void
q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_body(
        x, scales, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        out, spec_count, max_rows, cols);
}

// Preserve the exact qualified row-pair arithmetic while constraining register
// allocation enough to admit ten 128-thread blocks per SM on the RTX 3090.
extern "C" __launch_bounds__(128, 10) __global__ void
q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_occupancy10(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    unsigned long long offset0, unsigned long long offset1,
    unsigned long long offset2, unsigned long long offset3,
    unsigned long long rows0, unsigned long long rows1,
    unsigned long long rows2, unsigned long long rows3,
    float* out, unsigned long long spec_count,
    unsigned long long max_rows, unsigned long long cols) {
    q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_body(
        x, scales, weight0, weight1, weight2, weight3,
        offset0, offset1, offset2, offset3, rows0, rows1, rows2, rows3,
        out, spec_count, max_rows, cols);
}

// The qualified Bonsai input shapes have even tensor boundaries, so a row pair
// never crosses between projection sources. Specializing those two shapes
// removes generic tensor lookup and the impossible odd-tail branch while
// preserving the exact Q1 unpack, DP4A, scale, and reduction order.
template <unsigned int SHAPE>
__device__ __forceinline__ void
q1_q8_static_attention_input_row_pair_body(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3,
    float* out) {
    if (blockDim.x != 128U) return;

    const unsigned long long total_rows = SHAPE == 0U ? 16480ULL : 14336ULL;
    unsigned long long row0 = (unsigned long long)blockIdx.x << 1;
    if (row0 >= total_rows) return;
    unsigned long long row1 = row0 + 1ULL;

    const unsigned char* weight = weight0;
    unsigned long long local_row0 = row0;
    if (SHAPE == 0U) {
        if (row0 >= 16432ULL) {
            weight = weight3;
            local_row0 = row0 - 16432ULL;
        } else if (row0 >= 16384ULL) {
            weight = weight2;
            local_row0 = row0 - 16384ULL;
        } else if (row0 >= 10240ULL) {
            weight = weight1;
            local_row0 = row0 - 10240ULL;
        }
    } else {
        if (row0 >= 13312ULL) {
            weight = weight2;
            local_row0 = row0 - 13312ULL;
        } else if (row0 >= 12288ULL) {
            weight = weight1;
            local_row0 = row0 - 12288ULL;
        }
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5;
    unsigned int chunk = tid & 3U;
    const unsigned long long groups = 40ULL;
    unsigned long long payload_row_first = local_row0 * groups * 18ULL;
    unsigned long long payload_row_second = payload_row_first + groups * 18ULL;
    float first_sum = 0.0f;
    float second_sum = 0.0f;

    for (unsigned long long group = tid >> 2; group < groups; group += 32ULL) {
        const unsigned char* first_block =
            weight + payload_row_first + group * 18ULL;
        const unsigned char* second_block =
            weight + payload_row_second + group * 18ULL;
        const unsigned short* first_signs = reinterpret_cast<const unsigned short*>(
            first_block + 2ULL + (unsigned long long)chunk * 4ULL);
        const unsigned short* second_signs = reinterpret_cast<const unsigned short*>(
            second_block + 2ULL + (unsigned long long)chunk * 4ULL);
        unsigned int first_q0 = (unsigned int)first_signs[0];
        unsigned int first_q1 = (unsigned int)first_signs[1];
        unsigned int second_q0 = (unsigned int)second_signs[0];
        unsigned int second_q1 = (unsigned int)second_signs[1];
        int fv0, fv1, fv2, fv3;
        int fv4, fv5, fv6, fv7;
        int sv0, sv1, sv2, sv3;
        int sv4, sv5, sv6, sv7;
        q1_q8_unpack_sign16(first_q0, &fv0, &fv1, &fv2, &fv3);
        q1_q8_unpack_sign16(first_q1, &fv4, &fv5, &fv6, &fv7);
        q1_q8_unpack_sign16(second_q0, &sv0, &sv1, &sv2, &sv3);
        q1_q8_unpack_sign16(second_q1, &sv4, &sv5, &sv6, &sv7);

        const int4* activation = reinterpret_cast<const int4*>(
            x + group * 128ULL + (unsigned long long)chunk * 32ULL);
        int4 activation0 = activation[0];
        int4 activation1 = activation[1];
        int activation_values[8] = {
            activation0.x, activation0.y, activation0.z, activation0.w,
            activation1.x, activation1.y, activation1.z, activation1.w
        };
        int first_dot = 0;
        int second_dot = 0;
#define Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(N) \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(first_dot) : "r"(fv##N), "r"(activation_values[N]), "r"(first_dot)); \
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(second_dot) : "r"(sv##N), "r"(activation_values[N]), "r"(second_dot));
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(0)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(1)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(2)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(3)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(4)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(5)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(6)
        Q1_Q8_STATIC_ATTENTION_PAIR_DP4A(7)
#undef Q1_Q8_STATIC_ATTENTION_PAIR_DP4A

        unsigned int first_half = 0U;
        unsigned int second_half = 0U;
        if (chunk == 0U) {
            first_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(first_block));
            second_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(second_block));
        }
        unsigned int source_lane = lane & ~3U;
        first_half = __shfl_sync(0xFFFFFFFFU, first_half, source_lane);
        second_half = __shfl_sync(0xFFFFFFFFU, second_half, source_lane);
        float first_scale;
        float second_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(first_scale) : "h"((unsigned short)first_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(second_scale) : "h"((unsigned short)second_half));
        float activation_scale = scales[group * 4ULL + chunk];
        first_sum += (float)first_dot * first_scale * activation_scale;
        second_sum += (float)second_dot * second_scale * activation_scale;
    }

    __shared__ float first_partial[3][32];
    __shared__ float second_partial[3][32];
    if (warp > 0U) {
        first_partial[warp - 1U][lane] = first_sum;
        second_partial[warp - 1U][lane] = second_sum;
    }
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int split = 0U; split < 3U; ++split) {
        first_sum += first_partial[split][lane];
        second_sum += second_partial[split][lane];
    }
#pragma unroll
    for (unsigned int delta = 16U; delta > 0U; delta >>= 1) {
        first_sum += __shfl_down_sync(0xFFFFFFFFU, first_sum, delta);
        second_sum += __shfl_down_sync(0xFFFFFFFFU, second_sum, delta);
    }
    if (lane == 0U) {
        out[row0] = first_sum;
        out[row1] = second_sum;
    }
}

#define Q1_Q8_STATIC_ATTENTION_INPUT_WRAPPER(NAME, SHAPE, MIN_BLOCKS) \
extern "C" __launch_bounds__(128, MIN_BLOCKS) __global__ void NAME( \
    const signed char* x, const float* scales, \
    const unsigned char* weight0, const unsigned char* weight1, \
    const unsigned char* weight2, const unsigned char* weight3, float* out) { \
    q1_q8_static_attention_input_row_pair_body<SHAPE>( \
        x, scales, weight0, weight1, weight2, weight3, out); \
}

Q1_Q8_STATIC_ATTENTION_INPUT_WRAPPER(
    q1_q8_static_linear_attention_input_row_pair_occupancy12, 0U, 12)
Q1_Q8_STATIC_ATTENTION_INPUT_WRAPPER(
    q1_q8_static_full_attention_input_row_pair_occupancy12, 1U, 12)

#undef Q1_Q8_STATIC_ATTENTION_INPUT_WRAPPER

// Same four logical K splits as the block-wide projection. One warp owns
// a complete output row; only the order of issuing the reads changes.
template<int Groups>
__device__ __forceinline__ float q1_q8_projection_row(
    const signed char* x, const float* scales, const unsigned char* weight
) {
    const int lane = threadIdx.x & 31;
    const int chunk = lane & 3;
    float sum = 0.0f;
#pragma unroll
    for (int split = 0; split < 4; ++split) {
        float part = 0.0f;
#pragma unroll
        for (int i = split; i < Groups / 8; i += 4) {
            const int group = i * 8 + (lane >> 2);
            const unsigned char* block = weight + group * 18;
            const int4* act = reinterpret_cast<const int4*>(x) + group * 8 + chunk * 2;
            const int dot = q1_q8_dot32(block + 2 + chunk * 4, act[0], act[1]);
            part += (float)dot * q1_q8_block_scale(block) * scales[group * 4 + chunk];
        }
        sum += part;
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffffU, sum, k);
    return sum;
}

template<int Shape>
__device__ __forceinline__ void q1_q8_warp_projection(
    const signed char* x, const float* scales,
    const unsigned char* weight0, const unsigned char* weight1,
    const unsigned char* weight2, const unsigned char* weight3, float* out
) {
    constexpr int Warps = 2;
    constexpr unsigned int total = Shape == 0 ? 16480 : Shape == 1 ? 14336 : 5120;
    constexpr int groups = Shape == 2 ? 48 : 40;
    unsigned int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (blockDim.x != Warps * 32 || row >= total) return;
    const unsigned char* weight = weight0;
    unsigned int local_row = row;
    if (Shape == 0U) {
        if (row >= 16432U) {
            weight = weight3;
            local_row = row - 16432U;
        } else if (row >= 16384U) {
            weight = weight2;
            local_row = row - 16384U;
        } else if (row >= 10240U) {
            weight = weight1;
            local_row = row - 10240U;
        }
    } else if (Shape == 1) {
        if (row >= 13312U) {
            weight = weight2;
            local_row = row - 13312U;
        } else if (row >= 12288U) {
            weight = weight1;
            local_row = row - 12288U;
        }
    }

    const float sum = q1_q8_projection_row<groups>(x, scales, weight + local_row * groups * 18);
    if (!(threadIdx.x & 31)) out[row] = sum;
}

extern "C" __launch_bounds__(64) __global__ void q1_q8_linear_input_warp_row(
    const signed char* x, const float* scales,
    const unsigned char* w0, const unsigned char* w1,
    const unsigned char* w2, const unsigned char* w3, float* out
) {
    q1_q8_warp_projection<0>(x, scales, w0, w1, w2, w3, out);
}

extern "C" __launch_bounds__(64) __global__ void q1_q8_full_input_warp_row(
    const signed char* x, const float* scales,
    const unsigned char* w0, const unsigned char* w1,
    const unsigned char* w2, const unsigned char* w3, float* out
) {
    q1_q8_warp_projection<1>(x, scales, w0, w1, w2, w3, out);
}

extern "C" __launch_bounds__(64) __global__ void q1_q8_attention_output_warp_row(
    const signed char* x, const float* scales,
    const unsigned char* w0, const unsigned char* w1,
    const unsigned char* w2, const unsigned char* w3, float* out
) {
    q1_q8_warp_projection<2>(x, scales, w0, w1, w2, w3, out);
}

// Prompt-only grouped attention-input projection. Each warp owns one output
// row and reuses its packed Q1 source while advancing four Q8 prompt rows.
// The result layout matches the existing role-major F32 prompt projection.
extern "C" __launch_bounds__(256, 1) __global__ void
q1_q8_prompt_attention_input_tile4_cols5120_f32(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    unsigned long long offset0,
    unsigned long long offset1,
    unsigned long long offset2,
    unsigned long long offset3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    float* __restrict__ out,
    unsigned long long spec_count,
    unsigned long long batch,
    unsigned long long max_rows
) {
    if (blockDim.x != 256U || x == 0 || scales == 0 || out == 0 ||
        spec_count == 0ULL || spec_count > 4ULL || batch == 0ULL ||
        max_rows == 0ULL) return;

    unsigned long long spec = (unsigned long long)blockIdx.z;
    if (spec >= spec_count) return;
    const unsigned char* weight = weight0;
    unsigned long long output_offset = offset0;
    unsigned long long rows = rows0;
    if (spec == 1ULL) { weight = weight1; output_offset = offset1; rows = rows1; }
    else if (spec == 2ULL) { weight = weight2; output_offset = offset2; rows = rows2; }
    else if (spec == 3ULL) { weight = weight3; output_offset = offset3; rows = rows3; }
    if (weight == 0 || rows == 0ULL) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x * 8ULL + warp;
    unsigned long long batch_start = (unsigned long long)blockIdx.y * 4ULL;
    if (row >= rows || row >= max_rows || batch_start >= batch) return;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    unsigned long long payload_row_base = row * 40ULL * 18ULL;

#pragma unroll
    for (unsigned int group = 0U; group < 40U; ++group) {
        const unsigned char* block =
            weight + payload_row_base + (unsigned long long)group * 18ULL;
        unsigned int half = 0U;
        if (lane == 0U) {
            half = (unsigned int)(*reinterpret_cast<const unsigned short*>(block));
        }
        half = __shfl_sync(0xFFFFFFFFU, half, 0);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"((unsigned short)half));

        unsigned int nibble_shift = (lane & 1U) << 2;
        unsigned int sign_index = 2U + (lane >> 1);
        unsigned int nibble = (block[sign_index] >> nibble_shift) & 15U;
        unsigned int signs = 0U;
#pragma unroll
        for (unsigned int value = 0U; value < 4U; ++value) {
            signs |= ((nibble & (1U << value)) ? 1U : 255U) << (value * 8U);
        }

        unsigned long long group_base = (unsigned long long)group * 128ULL;
        unsigned long long scale_group_base = (unsigned long long)group * 4ULL;
#define Q1_Q8_PROMPT_ATTN_INPUT_ACCUMULATE(N) \
        if (batch_start + N##ULL < batch) { \
            unsigned long long batch_row = batch_start + N##ULL; \
            int activation = reinterpret_cast<const int*>( \
                x + batch_row * 5120ULL + group_base)[lane]; \
            int dot; \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"((int)signs), "r"(activation), "r"(0)); \
            float activation_scale = scales[ \
                batch_row * 160ULL + scale_group_base + (unsigned long long)(lane >> 3)]; \
            sum##N += (float)dot * weight_scale * activation_scale; \
        }
        Q1_Q8_PROMPT_ATTN_INPUT_ACCUMULATE(0)
        Q1_Q8_PROMPT_ATTN_INPUT_ACCUMULATE(1)
        Q1_Q8_PROMPT_ATTN_INPUT_ACCUMULATE(2)
        Q1_Q8_PROMPT_ATTN_INPUT_ACCUMULATE(3)
#undef Q1_Q8_PROMPT_ATTN_INPUT_ACCUMULATE
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        sum0 += __shfl_down_sync(0xFFFFFFFFU, sum0, offset);
        sum1 += __shfl_down_sync(0xFFFFFFFFU, sum1, offset);
        sum2 += __shfl_down_sync(0xFFFFFFFFU, sum2, offset);
        sum3 += __shfl_down_sync(0xFFFFFFFFU, sum3, offset);
    }
    if (lane != 0U) return;

#define Q1_Q8_PROMPT_ATTN_INPUT_WRITE(N) \
    if (batch_start + N##ULL < batch) { \
        unsigned long long batch_row = batch_start + N##ULL; \
        out[output_offset + batch_row * rows + row] = sum##N; \
    }
    Q1_Q8_PROMPT_ATTN_INPUT_WRITE(0)
    Q1_Q8_PROMPT_ATTN_INPUT_WRITE(1)
    Q1_Q8_PROMPT_ATTN_INPUT_WRITE(2)
    Q1_Q8_PROMPT_ATTN_INPUT_WRITE(3)
#undef Q1_Q8_PROMPT_ATTN_INPUT_WRITE
}

// Prompt-only FFN down projection. The preceding quantizer applies SiLU and
// gate/up multiplication once, then each warp reuses one packed Q1 output row
// across four Q8 prompt rows and commits the residual in the same launch.
extern "C" __launch_bounds__(256, 1) __global__ void
q1_q8_prompt_down_tile4_cols17408_residual_f32(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ down,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    float residual_scale
) {
    if (blockDim.x != 256U || x == 0 || scales == 0 || down == 0 ||
        residual == 0 || out == 0 || batch == 0ULL) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x * 8ULL + warp;
    unsigned long long batch_start = (unsigned long long)blockIdx.y * 4ULL;
    if (row >= 5120ULL || batch_start >= batch) return;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    unsigned long long payload_row_base = row * 136ULL * 18ULL;

#pragma unroll 4
    for (unsigned int group = 0U; group < 136U; ++group) {
        const unsigned char* block =
            down + payload_row_base + (unsigned long long)group * 18ULL;
        unsigned int half = 0U;
        if (lane == 0U) {
            half = (unsigned int)(*reinterpret_cast<const unsigned short*>(block));
        }
        half = __shfl_sync(0xFFFFFFFFU, half, 0);
        float weight_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(weight_scale) : "h"((unsigned short)half));

        unsigned int nibble_shift = (lane & 1U) << 2;
        unsigned int sign_index = 2U + (lane >> 1);
        unsigned int nibble = (block[sign_index] >> nibble_shift) & 15U;
        unsigned int signs = 0U;
#pragma unroll
        for (unsigned int value = 0U; value < 4U; ++value) {
            signs |= ((nibble & (1U << value)) ? 1U : 255U) << (value * 8U);
        }

        unsigned long long group_base = (unsigned long long)group * 128ULL;
        unsigned long long scale_group_base = (unsigned long long)group * 4ULL;
#define Q1_Q8_PROMPT_DOWN_ACCUMULATE(N) \
        if (batch_start + N##ULL < batch) { \
            unsigned long long batch_row = batch_start + N##ULL; \
            int activation = reinterpret_cast<const int*>( \
                x + batch_row * 17408ULL + group_base)[lane]; \
            int dot; \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"((int)signs), "r"(activation), "r"(0)); \
            float activation_scale = scales[ \
                batch_row * 544ULL + scale_group_base + (unsigned long long)(lane >> 3)]; \
            sum##N += (float)dot * weight_scale * activation_scale; \
        }
        Q1_Q8_PROMPT_DOWN_ACCUMULATE(0)
        Q1_Q8_PROMPT_DOWN_ACCUMULATE(1)
        Q1_Q8_PROMPT_DOWN_ACCUMULATE(2)
        Q1_Q8_PROMPT_DOWN_ACCUMULATE(3)
#undef Q1_Q8_PROMPT_DOWN_ACCUMULATE
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        sum0 += __shfl_down_sync(0xFFFFFFFFU, sum0, offset);
        sum1 += __shfl_down_sync(0xFFFFFFFFU, sum1, offset);
        sum2 += __shfl_down_sync(0xFFFFFFFFU, sum2, offset);
        sum3 += __shfl_down_sync(0xFFFFFFFFU, sum3, offset);
    }
    if (lane != 0U) return;

#define Q1_Q8_PROMPT_DOWN_WRITE(N) \
    if (batch_start + N##ULL < batch) { \
        unsigned long long output_index = (batch_start + N##ULL) * 5120ULL + row; \
        out[output_index] = residual[output_index] + residual_scale * sum##N; \
    }
    Q1_Q8_PROMPT_DOWN_WRITE(0)
    Q1_Q8_PROMPT_DOWN_WRITE(1)
    Q1_Q8_PROMPT_DOWN_WRITE(2)
    Q1_Q8_PROMPT_DOWN_WRITE(3)
#undef Q1_Q8_PROMPT_DOWN_WRITE
}

// Exact multi-row projection used by the qualified Qwen3.5/Bonsai prompt
// route. Each warp advances eight source-ordered prompt rows so the modular
// body preserves the compatibility runtime's accumulation and launch shape.
extern "C" __global__ void q1_grouped_projection_static_tile8_cols5120_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    unsigned long long offset0,
    unsigned long long offset1,
    unsigned long long offset2,
    unsigned long long offset3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    float* __restrict__ out,
    unsigned long long spec_count,
    unsigned long long batch,
    unsigned long long max_rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int batch_tile
) {
    if ((blockDim.x & 31U) != 0U || cols != 5120ULL ||
        spec_count == 0ULL || spec_count > 4ULL || max_rows == 0ULL ||
        batch == 0ULL || batch_tile != 8U || x == 0 || out == 0) return;
    unsigned long long spec = (unsigned long long)blockIdx.z;
    if (spec >= spec_count) return;
    const unsigned char* weight = weight0;
    unsigned long long output_offset = offset0;
    unsigned long long rows = rows0;
    if (spec == 1ULL) { weight=weight1; output_offset=offset1; rows=rows1; }
    else if (spec == 2ULL) { weight=weight2; output_offset=offset2; rows=rows2; }
    else if (spec == 3ULL) { weight=weight3; output_offset=offset3; rows=rows3; }
    if (!weight || rows == 0ULL) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long batch_start = (unsigned long long)blockIdx.y * 8ULL;
    if (row >= rows || row >= max_rows || batch_start >= batch) return;

    unsigned long long payload_row_base = row * 720ULL;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
#pragma unroll
    for (unsigned int group = 0U; group < 40U; ++group) {
        unsigned long long payload_base =
            payload_row_base + (unsigned long long)group * 18ULL;
        float d = 0.0f;
        if (lane == 0U) {
            unsigned short h = (unsigned short)weight[payload_base] |
                ((unsigned short)weight[payload_base + 1ULL] << 8);
            d = q1_projection_f16_to_f32(h);
        }
        unsigned int sign_word = 0U;
        if (lane < 4U) {
            unsigned long long sign_base =
                payload_base + 2ULL + (unsigned long long)lane * 4ULL;
            sign_word =
                (unsigned int)weight[sign_base] |
                ((unsigned int)weight[sign_base + 1ULL] << 8) |
                ((unsigned int)weight[sign_base + 2ULL] << 16) |
                ((unsigned int)weight[sign_base + 3ULL] << 24);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        unsigned long long x_group_col_base = (unsigned long long)group << 7;
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
            float weight_value = ((signs >> lane) & 1U) == 0U ? -d : d;
            unsigned long long col_index =
                x_group_col_base + (unsigned long long)(word << 5) + lane;
            acc0 += x[(batch_start + 0ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 1ULL < batch)
                acc1 += x[(batch_start + 1ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 2ULL < batch)
                acc2 += x[(batch_start + 2ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 3ULL < batch)
                acc3 += x[(batch_start + 3ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 4ULL < batch)
                acc4 += x[(batch_start + 4ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 5ULL < batch)
                acc5 += x[(batch_start + 5ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 6ULL < batch)
                acc6 += x[(batch_start + 6ULL) * 5120ULL + col_index] * weight_value;
            if (batch_start + 7ULL < batch)
                acc7 += x[(batch_start + 7ULL) * 5120ULL + col_index] * weight_value;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
        acc2 += __shfl_down_sync(0xFFFFFFFFU, acc2, offset);
        acc3 += __shfl_down_sync(0xFFFFFFFFU, acc3, offset);
        acc4 += __shfl_down_sync(0xFFFFFFFFU, acc4, offset);
        acc5 += __shfl_down_sync(0xFFFFFFFFU, acc5, offset);
        acc6 += __shfl_down_sync(0xFFFFFFFFU, acc6, offset);
        acc7 += __shfl_down_sync(0xFFFFFFFFU, acc7, offset);
    }
    if (lane != 0U) return;
#define Q1_GROUPED_STATIC_TILE8_WRITE(N) \
    if (batch_start + N##ULL < batch) { \
        unsigned long long out_index = output_offset + (batch_start + N##ULL) * rows + row; \
        q1_projection_write_axpby(out, out_index, alpha, acc##N, beta); \
    }
    Q1_GROUPED_STATIC_TILE8_WRITE(0);
    Q1_GROUPED_STATIC_TILE8_WRITE(1);
    Q1_GROUPED_STATIC_TILE8_WRITE(2);
    Q1_GROUPED_STATIC_TILE8_WRITE(3);
    Q1_GROUPED_STATIC_TILE8_WRITE(4);
    Q1_GROUPED_STATIC_TILE8_WRITE(5);
    Q1_GROUPED_STATIC_TILE8_WRITE(6);
    Q1_GROUPED_STATIC_TILE8_WRITE(7);
#undef Q1_GROUPED_STATIC_TILE8_WRITE
}

// Exact linear-attention output projection for the prompt path. One warp owns
// one output row and reuses its packed Q1 source across eight prompt rows.
extern "C" __global__ void q1_prompt_attention_output_tile8_cols6144_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ weight,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int batch_tile
) {
    if ((blockDim.x & 31U) != 0U || cols != 6144ULL || rows != 5120ULL ||
        batch == 0ULL || batch_tile != 8U || weight == 0 || x == 0 || out == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long batch_start = (unsigned long long)blockIdx.y * 8ULL;
    if (row >= rows || batch_start >= batch) return;

    unsigned long long payload_row_base = row * 864ULL;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
#pragma unroll 4
    for (unsigned int group = 0U; group < 48U; ++group) {
        unsigned long long payload_base =
            payload_row_base + (unsigned long long)group * 18ULL;
        float d = 0.0f;
        if (lane == 0U) {
            unsigned short h = (unsigned short)weight[payload_base] |
                ((unsigned short)weight[payload_base + 1ULL] << 8);
            d = q1_projection_f16_to_f32(h);
        }
        unsigned int sign_word = 0U;
        if (lane < 4U) {
            unsigned long long sign_base =
                payload_base + 2ULL + (unsigned long long)lane * 4ULL;
            sign_word =
                (unsigned int)weight[sign_base] |
                ((unsigned int)weight[sign_base + 1ULL] << 8) |
                ((unsigned int)weight[sign_base + 2ULL] << 16) |
                ((unsigned int)weight[sign_base + 3ULL] << 24);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        unsigned long long x_group_col_base = (unsigned long long)group << 7;
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
            float weight_value = ((signs >> lane) & 1U) == 0U ? -d : d;
            unsigned long long col_index =
                x_group_col_base + (unsigned long long)(word << 5) + lane;
            acc0 += x[(batch_start + 0ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 1ULL < batch)
                acc1 += x[(batch_start + 1ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 2ULL < batch)
                acc2 += x[(batch_start + 2ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 3ULL < batch)
                acc3 += x[(batch_start + 3ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 4ULL < batch)
                acc4 += x[(batch_start + 4ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 5ULL < batch)
                acc5 += x[(batch_start + 5ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 6ULL < batch)
                acc6 += x[(batch_start + 6ULL) * 6144ULL + col_index] * weight_value;
            if (batch_start + 7ULL < batch)
                acc7 += x[(batch_start + 7ULL) * 6144ULL + col_index] * weight_value;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
        acc2 += __shfl_down_sync(0xFFFFFFFFU, acc2, offset);
        acc3 += __shfl_down_sync(0xFFFFFFFFU, acc3, offset);
        acc4 += __shfl_down_sync(0xFFFFFFFFU, acc4, offset);
        acc5 += __shfl_down_sync(0xFFFFFFFFU, acc5, offset);
        acc6 += __shfl_down_sync(0xFFFFFFFFU, acc6, offset);
        acc7 += __shfl_down_sync(0xFFFFFFFFU, acc7, offset);
    }
    if (lane != 0U) return;
#define Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(N) \
    if (batch_start + N##ULL < batch) { \
        unsigned long long out_index = (batch_start + N##ULL) * rows + row; \
        q1_projection_write_axpby(out, out_index, alpha, acc##N, beta); \
    }
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(0);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(1);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(2);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(3);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(4);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(5);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(6);
    Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE(7);
#undef Q1_PROMPT_ATTENTION_OUTPUT_TILE8_WRITE
}

// Prompt-only Q1/Q8 gate/up projection. Eight warps own eight independent
// output rows while each warp advances four prompt rows through the same Q1
// sources. This preserves the accepted CTA count while using DP4A arithmetic.
extern "C" __launch_bounds__(256, 1) __global__ void
q1_q8_prompt_gate_up_tile4_cols5120_f32(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ gate,
    const unsigned char* __restrict__ up,
    float* __restrict__ out,
    unsigned long long batch
) {
    if (blockDim.x != 256U || x == 0 || scales == 0 || gate == 0 ||
        up == 0 || out == 0 || batch == 0ULL) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x * 8ULL + warp;
    unsigned long long batch_start = (unsigned long long)blockIdx.y * 4ULL;
    if (row >= 17408ULL || batch_start >= batch) return;

    float gate_sum0 = 0.0f, up_sum0 = 0.0f;
    float gate_sum1 = 0.0f, up_sum1 = 0.0f;
    float gate_sum2 = 0.0f, up_sum2 = 0.0f;
    float gate_sum3 = 0.0f, up_sum3 = 0.0f;
    unsigned long long payload_row_base = row * 40ULL * 18ULL;

#pragma unroll
    for (unsigned int group = 0U; group < 40U; ++group) {
        unsigned long long payload_base =
            payload_row_base + (unsigned long long)group * 18ULL;
        const unsigned char* gate_block = gate + payload_base;
        const unsigned char* up_block = up + payload_base;

        unsigned int gate_half = 0U;
        unsigned int up_half = 0U;
        if (lane == 0U) {
            gate_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(gate_block));
            up_half = (unsigned int)(*reinterpret_cast<const unsigned short*>(up_block));
        }
        gate_half = __shfl_sync(0xFFFFFFFFU, gate_half, 0);
        up_half = __shfl_sync(0xFFFFFFFFU, up_half, 0);
        float gate_scale;
        float up_scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(gate_scale) : "h"((unsigned short)gate_half));
        asm("cvt.f32.f16 %0, %1;" : "=f"(up_scale) : "h"((unsigned short)up_half));

        unsigned int nibble_shift = (lane & 1U) << 2;
        unsigned int sign_index = 2U + (lane >> 1);
        unsigned int gate_nibble = (gate_block[sign_index] >> nibble_shift) & 15U;
        unsigned int up_nibble = (up_block[sign_index] >> nibble_shift) & 15U;
        unsigned int gate_signs = 0U;
        unsigned int up_signs = 0U;
#pragma unroll
        for (unsigned int value = 0U; value < 4U; ++value) {
            gate_signs |= ((gate_nibble & (1U << value)) ? 1U : 255U) << (value * 8U);
            up_signs |= ((up_nibble & (1U << value)) ? 1U : 255U) << (value * 8U);
        }

        unsigned long long group_base = (unsigned long long)group * 128ULL;
        unsigned long long scale_group_base = (unsigned long long)group * 4ULL;
#define Q1_Q8_PROMPT_GATE_UP_ACCUMULATE(N) \
        if (batch_start + N##ULL < batch) { \
            unsigned long long batch_row = batch_start + N##ULL; \
            int activation = reinterpret_cast<const int*>( \
                x + batch_row * 5120ULL + group_base)[lane]; \
            int gate_dot; \
            int up_dot; \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(gate_dot) : "r"((int)gate_signs), "r"(activation), "r"(0)); \
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(up_dot) : "r"((int)up_signs), "r"(activation), "r"(0)); \
            float activation_scale = scales[ \
                batch_row * 160ULL + scale_group_base + (unsigned long long)(lane >> 3)]; \
            gate_sum##N += (float)gate_dot * gate_scale * activation_scale; \
            up_sum##N += (float)up_dot * up_scale * activation_scale; \
        }
        Q1_Q8_PROMPT_GATE_UP_ACCUMULATE(0)
        Q1_Q8_PROMPT_GATE_UP_ACCUMULATE(1)
        Q1_Q8_PROMPT_GATE_UP_ACCUMULATE(2)
        Q1_Q8_PROMPT_GATE_UP_ACCUMULATE(3)
#undef Q1_Q8_PROMPT_GATE_UP_ACCUMULATE
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        gate_sum0 += __shfl_down_sync(0xFFFFFFFFU, gate_sum0, offset);
        up_sum0 += __shfl_down_sync(0xFFFFFFFFU, up_sum0, offset);
        gate_sum1 += __shfl_down_sync(0xFFFFFFFFU, gate_sum1, offset);
        up_sum1 += __shfl_down_sync(0xFFFFFFFFU, up_sum1, offset);
        gate_sum2 += __shfl_down_sync(0xFFFFFFFFU, gate_sum2, offset);
        up_sum2 += __shfl_down_sync(0xFFFFFFFFU, up_sum2, offset);
        gate_sum3 += __shfl_down_sync(0xFFFFFFFFU, gate_sum3, offset);
        up_sum3 += __shfl_down_sync(0xFFFFFFFFU, up_sum3, offset);
    }
    if (lane != 0U) return;

#define Q1_Q8_PROMPT_GATE_UP_WRITE(N) \
    if (batch_start + N##ULL < batch) { \
        unsigned long long batch_row = batch_start + N##ULL; \
        unsigned long long row_offset = batch_row * 17408ULL + row; \
        out[row_offset] = gate_sum##N; \
        out[batch * 17408ULL + row_offset] = up_sum##N; \
    }
    Q1_Q8_PROMPT_GATE_UP_WRITE(0)
    Q1_Q8_PROMPT_GATE_UP_WRITE(1)
    Q1_Q8_PROMPT_GATE_UP_WRITE(2)
    Q1_Q8_PROMPT_GATE_UP_WRITE(3)
#undef Q1_Q8_PROMPT_GATE_UP_WRITE
}

// Exact F32-activation Q1 down projection used during prompt prefill. This is
// the modular owner of the qualified compatibility-runtime reduction order;
// cached decode deliberately keeps the faster Q1/Q8 activation path.
extern "C" __global__ void q1_down_from_gate_up_silu_residual_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const unsigned char* __restrict__ payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float scale,
    unsigned int qtype_id
) {
    if (qtype_id != 11U || (blockDim.x & 31U) != 0U ||
        cols != 17408ULL || rows == 0ULL || batch == 0ULL ||
        payload == 0 || gate == 0 || up == 0 || residual == 0 || out == 0) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) return;

    unsigned long long activation_row_base = batch_row * 17408ULL;
    unsigned long long payload_row_base = row * 2448ULL;
    float acc = 0.0f;
#pragma unroll 4
    for (unsigned int group = 0U; group < 136U; ++group) {
        unsigned long long payload_base =
            payload_row_base + (unsigned long long)group * 18ULL;
        float d = 0.0f;
        if (lane == 0U) {
            unsigned short h = (unsigned short)payload[payload_base] |
                ((unsigned short)payload[payload_base + 1ULL] << 8);
            d = q1_projection_f16_to_f32(h);
        }
        unsigned int sign_word = 0U;
        if (lane < 4U) {
            unsigned long long sign_base =
                payload_base + 2ULL + (unsigned long long)lane * 4ULL;
            sign_word =
                (unsigned int)payload[sign_base] |
                ((unsigned int)payload[sign_base + 1ULL] << 8) |
                ((unsigned int)payload[sign_base + 2ULL] << 16) |
                ((unsigned int)payload[sign_base + 3ULL] << 24);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        unsigned long long x_group_base =
            activation_row_base + ((unsigned long long)group << 7);
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
            unsigned long long activation_idx =
                x_group_base + (unsigned long long)(word << 5) + lane;
            float g = gate[activation_idx];
            float sig = 1.0f / (1.0f + expf(-g));
            float xv = (g * sig) * up[activation_idx];
            float weight = ((signs >> lane) & 1U) == 0U ? -d : d;
            acc += xv * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        unsigned long long out_index = batch_row * rows + row;
        out[out_index] = residual[out_index] + scale * acc;
    }
}

extern "C" __global__ void q1_silu_gate_mul_up_inplace_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned long long values
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= values || gate == 0 || up == 0) return;
    float g = gate[index];
    float sig = 1.0f / (1.0f + expf(-g));
    gate[index] = (g * sig) * up[index];
}

template<bool FULL_TILE>
__device__ __forceinline__ void q1_down_activated_silu_residual_static_tile8_body(
    const float* __restrict__ activated,
    const unsigned char* __restrict__ payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long row,
    unsigned long long batch_start,
    unsigned int lane,
    float scale
) {
    unsigned long long payload_row_base = row * 2448ULL;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
#pragma unroll 4
    for (unsigned int group = 0U; group < 136U; ++group) {
        unsigned long long payload_base =
            payload_row_base + (unsigned long long)group * 18ULL;
        float d = 0.0f;
        if (lane == 0U) {
            unsigned short h = (unsigned short)payload[payload_base] |
                ((unsigned short)payload[payload_base + 1ULL] << 8);
            d = q1_projection_f16_to_f32(h);
        }
        unsigned int sign_word = 0U;
        if (lane < 4U) {
            unsigned long long sign_base =
                payload_base + 2ULL + (unsigned long long)lane * 4ULL;
            sign_word =
                (unsigned int)payload[sign_base] |
                ((unsigned int)payload[sign_base + 1ULL] << 8) |
                ((unsigned int)payload[sign_base + 2ULL] << 16) |
                ((unsigned int)payload[sign_base + 3ULL] << 24);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        unsigned long long group_col_base = (unsigned long long)group << 7;
#pragma unroll
        for (unsigned int word = 0U; word < 4U; ++word) {
            unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
            unsigned long long col =
                group_col_base + (unsigned long long)(word << 5) + lane;
            float weight = ((signs >> lane) & 1U) == 0U ? -d : d;
#define Q1_EXACT_DOWN_STATIC8_ACC(N) \
            if (FULL_TILE || batch_start + N##ULL < batch) { \
                unsigned long long activation_idx = \
                    (batch_start + N##ULL) * 17408ULL + col; \
                float xv = activated[activation_idx]; \
                acc##N += xv * weight; \
            }
            Q1_EXACT_DOWN_STATIC8_ACC(0); Q1_EXACT_DOWN_STATIC8_ACC(1);
            Q1_EXACT_DOWN_STATIC8_ACC(2); Q1_EXACT_DOWN_STATIC8_ACC(3);
            Q1_EXACT_DOWN_STATIC8_ACC(4); Q1_EXACT_DOWN_STATIC8_ACC(5);
            Q1_EXACT_DOWN_STATIC8_ACC(6); Q1_EXACT_DOWN_STATIC8_ACC(7);
#undef Q1_EXACT_DOWN_STATIC8_ACC
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
        acc2 += __shfl_down_sync(0xFFFFFFFFU, acc2, offset);
        acc3 += __shfl_down_sync(0xFFFFFFFFU, acc3, offset);
        acc4 += __shfl_down_sync(0xFFFFFFFFU, acc4, offset);
        acc5 += __shfl_down_sync(0xFFFFFFFFU, acc5, offset);
        acc6 += __shfl_down_sync(0xFFFFFFFFU, acc6, offset);
        acc7 += __shfl_down_sync(0xFFFFFFFFU, acc7, offset);
    }
    if (lane != 0U) return;
#define Q1_EXACT_DOWN_STATIC8_WRITE(N) \
    if (FULL_TILE || batch_start + N##ULL < batch) { \
        unsigned long long out_index = (batch_start + N##ULL) * rows + row; \
        out[out_index] = residual[out_index] + scale * acc##N; \
    }
    Q1_EXACT_DOWN_STATIC8_WRITE(0); Q1_EXACT_DOWN_STATIC8_WRITE(1);
    Q1_EXACT_DOWN_STATIC8_WRITE(2); Q1_EXACT_DOWN_STATIC8_WRITE(3);
    Q1_EXACT_DOWN_STATIC8_WRITE(4); Q1_EXACT_DOWN_STATIC8_WRITE(5);
    Q1_EXACT_DOWN_STATIC8_WRITE(6); Q1_EXACT_DOWN_STATIC8_WRITE(7);
#undef Q1_EXACT_DOWN_STATIC8_WRITE
}

// Prompt-only exact down projection. SiLU(gate) * up is materialized once per
// activation above; this kernel then shares each packed Q1 payload traversal
// across eight source-ordered prompt rows without changing dot reduction order.
extern "C" __global__ void q1_down_activated_silu_residual_static_tile8_f32(
    const float* __restrict__ activated,
    const float* __restrict__ unused_up,
    const unsigned char* __restrict__ payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float scale,
    unsigned int qtype_id
) {
    if (qtype_id != 11U || (blockDim.x & 31U) != 0U ||
        cols != 17408ULL || rows == 0ULL || batch <= 1ULL ||
        payload == 0 || activated == 0 || residual == 0 || out == 0) {
        return;
    }
    (void)unused_up;
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)(blockDim.x >> 5) +
        (unsigned long long)(threadIdx.x >> 5);
    unsigned long long batch_start = (unsigned long long)blockIdx.y * 8ULL;
    if (row >= rows || batch_start >= batch) return;
    if (batch_start + 7ULL < batch) {
        q1_down_activated_silu_residual_static_tile8_body<true>(
            activated, payload, residual, out, batch, rows, row, batch_start, lane, scale);
    } else {
        q1_down_activated_silu_residual_static_tile8_body<false>(
            activated, payload, residual, out, batch, rows, row, batch_start, lane, scale);
    }
}

// Exact PB1 Qwen3.5 path qualified by the compatibility runtime. The fused
// launch preserves its convolution, tail-update, Q/K normalization, and
// reduction order while keeping projected rows on device.
extern "C" __global__ void q1_linear_conv_silu_qk_norm_f32(
    float* qkv,
    float* conv_tail,
    const float* conv,
    unsigned long long qkv_dim,
    unsigned long long conv_kernel,
    unsigned long long tail_rows,
    unsigned long long key_dim,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim
) {
    unsigned long long group = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    bool is_qk = group < 2ULL * num_k_heads;
    unsigned long long dim = is_qk ? head_k_dim : head_v_dim;
    unsigned long long ch = 0ULL;
    bool active = hd < dim;
    if (active) {
        if (is_qk) {
            unsigned long long head = group % num_k_heads;
            ch = (group >= num_k_heads ? key_dim : 0ULL) + head * head_k_dim + hd;
        } else {
            unsigned long long value_head = group - 2ULL * num_k_heads;
            if (value_head >= num_v_heads) {
                active = false;
            } else {
                ch = 2ULL * key_dim + value_head * head_v_dim + hd;
            }
        }
    }
    if (active && ch < qkv_dim) {
        float sum = 0.0f;
        unsigned long long hist_rows = tail_rows + 1ULL;
        unsigned long long pos = hist_rows - 1ULL;
        for (unsigned long long k = 0ULL; k < conv_kernel; ++k) {
            long long offset = (long long)pos + (long long)k - ((long long)conv_kernel - 1LL);
            if (offset < 0LL || (unsigned long long)offset >= hist_rows) continue;
            float source = ((unsigned long long)offset < tail_rows)
                ? conv_tail[(unsigned long long)offset * qkv_dim + ch]
                : qkv[ch];
            sum += source * conv[ch * conv_kernel + k];
        }
        float current = qkv[ch];
        for (unsigned long long row = 0ULL; row < tail_rows; ++row) {
            float next = (row + 1ULL < tail_rows)
                ? conv_tail[(row + 1ULL) * qkv_dim + ch]
                : current;
            conv_tail[row * qkv_dim + ch] = next;
        }
        qkv[ch] = sum / (1.0f + expf(-sum));
    }
    if (is_qk) {
        extern __shared__ float scratch[];
        float value = (active && ch < qkv_dim) ? qkv[ch] : 0.0f;
        scratch[hd] = value * value;
        __syncthreads();
        for (unsigned long long stride = blockDim.x / 2ULL; stride > 0ULL; stride >>= 1ULL) {
            if (hd < stride) scratch[hd] += scratch[hd + stride];
            __syncthreads();
        }
        if (active && ch < qkv_dim) {
            float inv = 1.0f / sqrtf(scratch[0] + 1.0e-6f);
            float scale = (group < num_k_heads) ? (1.0f / sqrtf((float)head_k_dim)) : 1.0f;
            qkv[ch] *= inv * scale;
        }
    }
}

// Cold-prefill compatibility counterpart. The host oracle accumulates each
// Q/K norm from dimension zero upward, so the exact lane must not substitute
// the tree reduction used by the throughput-oriented kernel above.
extern "C" __global__ void qwen35_linear_conv_silu_qk_norm_host_order_f32(
    float* qkv,
    float* conv_tail,
    const float* conv,
    unsigned long long qkv_dim,
    unsigned long long conv_kernel,
    unsigned long long tail_rows,
    unsigned long long key_dim,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long fast_silu
) {
    unsigned long long group = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    bool is_qk = group < 2ULL * num_k_heads;
    unsigned long long dim = is_qk ? head_k_dim : head_v_dim;
    unsigned long long ch = 0ULL;
    bool active = hd < dim;
    if (active) {
        if (is_qk) {
            unsigned long long head = group % num_k_heads;
            ch = (group >= num_k_heads ? key_dim : 0ULL) + head * head_k_dim + hd;
        } else {
            unsigned long long value_head = group - 2ULL * num_k_heads;
            if (value_head >= num_v_heads) {
                active = false;
            } else {
                ch = 2ULL * key_dim + value_head * head_v_dim + hd;
            }
        }
    }
    if (active && ch < qkv_dim) {
        float sum = 0.0f;
        unsigned long long hist_rows = tail_rows + 1ULL;
        unsigned long long pos = hist_rows - 1ULL;
        for (unsigned long long k = 0ULL; k < conv_kernel; ++k) {
            long long offset = (long long)pos + (long long)k - ((long long)conv_kernel - 1LL);
            if (offset < 0LL || (unsigned long long)offset >= hist_rows) continue;
            float source = ((unsigned long long)offset < tail_rows)
                ? conv_tail[(unsigned long long)offset * qkv_dim + ch]
                : qkv[ch];
            sum += source * conv[ch * conv_kernel + k];
        }
        float current = qkv[ch];
        for (unsigned long long row = 0ULL; row < tail_rows; ++row) {
            float next = (row + 1ULL < tail_rows)
                ? conv_tail[(row + 1ULL) * qkv_dim + ch]
                : current;
            conv_tail[row * qkv_dim + ch] = next;
        }
        // The exact contract rejects fast_silu before launch. Retain the
        // argument in this symbol so the Rust launcher and CUDA ABI agree.
        (void)fast_silu;
        float denom = __fadd_rn(1.0f, q1_linear_host_parity_expf(-sum));
        qkv[ch] = __fdiv_rn(sum, denom);
    }
    if (is_qk) {
        extern __shared__ float scratch[];
        scratch[hd] = (active && ch < qkv_dim) ? qkv[ch] : 0.0f;
        __syncthreads();
        if (hd == 0ULL) {
            float sum = 0.0f;
            for (unsigned long long index = 0ULL; index < dim; ++index) {
                float value = scratch[index];
                sum = __fadd_rn(sum, __fmul_rn(value, value));
            }
            float denominator = __fsqrt_rn(__fadd_rn(sum, 1.0e-6f));
            scratch[0] = __fdiv_rn(1.0f, denominator);
        }
        __syncthreads();
        if (active && ch < qkv_dim) {
            float normalized = __fmul_rn(qkv[ch], scratch[0]);
            if (group < num_k_heads) {
                float denominator = __fsqrt_rn((float)head_k_dim);
                float scale = __fdiv_rn(1.0f, denominator);
                normalized = __fmul_rn(normalized, scale);
            }
            qkv[ch] = normalized;
        }
    }
}

// Exact block-major counterpart of the host-order single-row kernel above.
// Raw projected rows remain immutable while the convolution walks the prompt;
// the transformed rows are written to separate scratch so later rows observe
// the same source history as repeated single-row execution.
extern "C" __global__ void qwen35_linear_conv_silu_qk_norm_host_order_rows_f32(
    const float* qkv_in,
    float* qkv_out,
    float* conv_tail,
    const float* conv,
    unsigned long long rows,
    unsigned long long qkv_dim,
    unsigned long long conv_kernel,
    unsigned long long tail_rows,
    unsigned long long key_dim,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long fast_silu
) {
    // Internal launch phases preserve the existing argument ABI and arithmetic.
    // Tail writes must follow all row reads, including rows shorter than history.
    if ((fast_silu & 8ULL) != 0ULL) {
        unsigned long long ch = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (ch >= qkv_dim) return;
        for (unsigned long long tail_row = 0ULL; tail_row < tail_rows; ++tail_row) {
            unsigned long long source_index = rows + tail_row;
            float source = (source_index < tail_rows)
                ? conv_tail[source_index * qkv_dim + ch]
                : qkv_in[(source_index - tail_rows) * qkv_dim + ch];
            conv_tail[tail_row * qkv_dim + ch] = source;
        }
        return;
    }
    const bool parallel_rows = (fast_silu & 4ULL) != 0ULL;
    const unsigned long long groups = 2ULL * num_k_heads + num_v_heads;
    const unsigned long long first_row = parallel_rows ? blockIdx.x / groups : 0ULL;
    const unsigned long long end_row = parallel_rows ? first_row + 1ULL : rows;
    if (first_row >= rows) return;
    unsigned long long group = parallel_rows ? blockIdx.x % groups : blockIdx.x;
    unsigned long long hd = threadIdx.x;
    bool is_qk = group < 2ULL * num_k_heads;
    unsigned long long dim = is_qk ? head_k_dim : head_v_dim;
    unsigned long long ch = 0ULL;
    bool active = hd < dim;
    if (active) {
        if (is_qk) {
            unsigned long long head = group % num_k_heads;
            ch = (group >= num_k_heads ? key_dim : 0ULL) + head * head_k_dim + hd;
        } else {
            unsigned long long value_head = group - 2ULL * num_k_heads;
            if (value_head >= num_v_heads) {
                active = false;
            } else {
                ch = 2ULL * key_dim + value_head * head_v_dim + hd;
            }
        }
    }
    extern __shared__ float scratch[];
    for (unsigned long long row = first_row; row < end_row; ++row) {
        if (active && ch < qkv_dim) {
            float sum = 0.0f;
            unsigned long long pos = tail_rows + row;
            for (unsigned long long k = 0ULL; k < conv_kernel; ++k) {
                long long offset = (long long)pos + (long long)k
                    - ((long long)conv_kernel - 1LL);
                if (offset < 0LL || (unsigned long long)offset >= tail_rows + rows) continue;
                float source = ((unsigned long long)offset < tail_rows)
                    ? conv_tail[(unsigned long long)offset * qkv_dim + ch]
                    : qkv_in[((unsigned long long)offset - tail_rows) * qkv_dim + ch];
                sum += source * conv[ch * conv_kernel + k];
            }
            (void)fast_silu;
            float denom = __fadd_rn(1.0f, q1_linear_host_parity_expf(-sum));
            qkv_out[row * qkv_dim + ch] = __fdiv_rn(sum, denom);
        }
        if (is_qk) {
            scratch[hd] = (active && ch < qkv_dim)
                ? qkv_out[row * qkv_dim + ch]
                : 0.0f;
            __syncthreads();
            if (hd == 0ULL) {
                float sum = 0.0f;
                for (unsigned long long index = 0ULL; index < dim; ++index) {
                    float value = scratch[index];
                    sum = __fadd_rn(sum, __fmul_rn(value, value));
                }
                float denominator = __fsqrt_rn(__fadd_rn(sum, 1.0e-6f));
                scratch[0] = __fdiv_rn(1.0f, denominator);
            }
            __syncthreads();
            if (active && ch < qkv_dim) {
                float normalized = __fmul_rn(qkv_out[row * qkv_dim + ch], scratch[0]);
                if (group < num_k_heads) {
                    float denominator = __fsqrt_rn((float)head_k_dim);
                    normalized = __fmul_rn(normalized, __fdiv_rn(1.0f, denominator));
                }
                qkv_out[row * qkv_dim + ch] = normalized;
            }
            __syncthreads();
        }
    }
    if (!parallel_rows && active && ch < qkv_dim) {
        for (unsigned long long tail_row = 0ULL; tail_row < tail_rows; ++tail_row) {
            unsigned long long source_index = rows + tail_row;
            float source = (source_index < tail_rows)
                ? conv_tail[source_index * qkv_dim + ch]
                : qkv_in[(source_index - tail_rows) * qkv_dim + ch];
            conv_tail[tail_row * qkv_dim + ch] = source;
        }
    }
}

extern "C" __global__ void q1_linear_recurrent_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * qkv[k_base + kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        state[index] += qkv[k_base + kd] * delta;
    }
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        sum += state[state_base + kd * head_v_dim + hd] * qkv[q_base + kd];
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    core[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
}

// Cached exact-reference counterpart. Prompt prefill keeps the throughput
// route above; compatibility cached decode preserves Rust f32 operation
// boundaries so NVRTC cannot contract the recurrence into different FMAs.
extern "C" __global__ void q1_linear_recurrent_cached_compat_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = __fmul_rn(state[index], scalars[1]);
        state[index] = next_state;
        kv_mem = __fadd_rn(kv_mem, __fmul_rn(next_state, qkv[k_base + kd]));
    }
    float delta = __fmul_rn(
        __fsub_rn(qkv[v_base + hd], kv_mem),
        scalars[0]
    );
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        state[index] = __fadd_rn(
            state[index],
            __fmul_rn(qkv[k_base + kd], delta)
        );
    }
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        sum = __fadd_rn(
            sum,
            __fmul_rn(
                state[state_base + kd * head_v_dim + hd],
                qkv[q_base + kd]
            )
        );
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq = __fadd_rn(sum_sq, __fmul_rn(value, value));
        }
        scalars[2] = __fdiv_rn(
            1.0f,
            __fsqrt_rn(
                __fadd_rn(__fdiv_rn(sum_sq, (float)head_v_dim), eps)
            )
        );
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    float normalized = __fmul_rn(recurrent[hd], scalars[2]);
    normalized = __fmul_rn(normalized, linear_norm[hd]);
    core[output] = __fmul_rn(normalized, z_silu);
}

// Exact cached-decode candidate. Every value-head CTA consumes one Q/K pair,
// but the control reloads those same 128 scalars independently in all 128
// value lanes. Stage Q/K once per CTA while preserving each lane's state-walk
// and explicit round-to-nearest accumulation order.
extern "C" __global__ void q1_linear_recurrent_cached_shared_qk_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = recurrent + head_v_dim;
    float* shared_q = scalars + 3ULL;
    float* shared_k = shared_q + head_k_dim;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    if (hd < head_k_dim) {
        shared_q[hd] = qkv[q_base + hd];
        shared_k[hd] = qkv[k_base + hd];
    }
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * shared_k[kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        state[index] += shared_k[kd] * delta;
    }
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        sum += state[state_base + kd * head_v_dim + hd] * shared_q[kd];
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    core[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
}

// Compose the two independently exact cached-decode improvements: stage the
// CTA's Q/K vectors once, then consume each rounded state update immediately
// in the output accumulation instead of walking the recurrent state a third
// time. Strict NVRTC ownership preserves every F32 operation boundary.
extern "C" __global__ void q1_linear_recurrent_cached_shared_qk_update_output_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = recurrent + head_v_dim;
    float* shared_q = scalars + 3ULL;
    float* shared_k = shared_q + head_k_dim;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    if (hd < head_k_dim) {
        shared_q[hd] = qkv[q_base + hd];
        shared_k[hd] = qkv[k_base + hd];
    }
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * shared_k[kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] + shared_k[kd] * delta;
        state[index] = next_state;
        sum += next_state * shared_q[kd];
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    core[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
}

// Keep one CTA as the sole owner of each recurrent head while exposing the
// independent state-cell updates to the whole CTA. The 128 owner lanes retain
// the original ordered F32 reductions, so the candidate changes scheduling
// without changing reduction order or introducing cross-CTA synchronization.
extern "C" __global__ void q1_linear_recurrent_cached_shared_qk_update_output_parallel_state_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long lane = threadIdx.x;
    if (vh >= num_v_heads) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = recurrent + head_v_dim;
    float* shared_q = scalars + 3ULL;
    float* shared_k = shared_q + head_k_dim;
    float* deltas = shared_k + head_k_dim;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    if (lane < head_k_dim) {
        shared_q[lane] = qkv[q_base + lane];
        shared_k[lane] = qkv[k_base + lane];
    }
    if (lane == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    unsigned long long state_values = head_k_dim * head_v_dim;
    for (unsigned long long flat = lane; flat < state_values; flat += blockDim.x) {
        unsigned long long index = state_base + flat;
        state[index] = __fmul_rn(state[index], scalars[1]);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    if (lane < head_v_dim) {
        float kv_mem = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + lane;
            kv_mem = __fadd_rn(
                kv_mem,
                __fmul_rn(state[index], shared_k[kd])
            );
        }
        deltas[lane] = __fmul_rn(
            __fsub_rn(qkv[v_base + lane], kv_mem),
            scalars[0]
        );
    }
    __syncthreads();

    for (unsigned long long flat = lane; flat < state_values; flat += blockDim.x) {
        unsigned long long kd = flat / head_v_dim;
        unsigned long long hd = flat - kd * head_v_dim;
        unsigned long long index = state_base + flat;
        state[index] = __fadd_rn(
            state[index],
            __fmul_rn(shared_k[kd], deltas[hd])
        );
    }
    __syncthreads();

    if (lane < head_v_dim) {
        float sum = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + lane;
            sum = __fadd_rn(
                sum,
                __fmul_rn(state[index], shared_q[kd])
            );
        }
        recurrent[lane] = sum;
    }
    __syncthreads();

    if (lane == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq = __fadd_rn(sum_sq, __fmul_rn(value, value));
        }
        scalars[2] = __fdiv_rn(
            1.0f,
            __fsqrt_rn(
                __fadd_rn(__fdiv_rn(sum_sq, (float)head_v_dim), eps)
            )
        );
    }
    __syncthreads();
    if (lane < head_v_dim) {
        unsigned long long output = vh * head_v_dim + lane;
        float z_value = z[output];
        float z_silu = __fdiv_rn(
            z_value,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
        );
        float normalized = __fmul_rn(recurrent[lane], scalars[2]);
        normalized = __fmul_rn(normalized, linear_norm[lane]);
        core[output] = __fmul_rn(normalized, z_silu);
    }
}

// One thread owns a value column for the whole step. Keep the first tile
// live and let the compiler reuse or reload later tiles rather than writing
// decayed state to global memory. Volatile Q/K loads bound register pressure.
// All reductions retain the parallel-state kernel's serial FP32 order.
extern "C" __global__ __launch_bounds__(128) void q1_linear_recurrent_decode_column_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    if (num_k_heads != 16 || num_v_heads != 48 || head_k_dim != 128 || head_v_dim != 128 ||
        blockDim.x != 128 || blockIdx.x >= num_v_heads) return;
    constexpr int K = 128, V = 128, Key = K*16;
    constexpr int Slots = 32;
    const unsigned int vh = blockIdx.x;
    const unsigned int t = threadIdx.x, col = t;
    const unsigned int kh = vh % 16;
    const unsigned int output = vh*V + col;
    __shared__ volatile float query[K], key[K];
    __shared__ float squares[V], scalars[3];
    float* base = state + vh*K*V + col;
    float local[Slots];
    #pragma unroll
    for (int i = 0; i < Slots; ++i) local[i] = base[i*V];
    query[t] = qkv[kh*K + t];
    key[t] = qkv[Key + kh*K + t];
    if (t == 0) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    const float z_val = z[output];
    float z_silu = __fdiv_rn(z_val, __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_val)));
    __syncthreads();
    float kv_mem = 0.0f;
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        float x = i < Slots ? local[i] : base[i * V];
        x = __fmul_rn(x, scalars[1]);
        if (i < Slots) local[i] = x;
        kv_mem = __fadd_rn(kv_mem, __fmul_rn(x, key[i]));
    }
    float delta = __fmul_rn(__fsub_rn(qkv[2*Key + output], kv_mem), scalars[0]);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        const float x = i < Slots ? local[i] : __fmul_rn(base[i * V], scalars[1]);
        const float updated = __fadd_rn(x, __fmul_rn(key[i], delta));
        base[i * V] = updated;
        sum = __fadd_rn(sum, __fmul_rn(updated, query[i]));
    }
    squares[t] = __fmul_rn(sum, sum);
    __syncthreads();
    if (t == 0) {
        float sq = 0.0f;
        #pragma unroll 16
        for (int i = 0; i < V; ++i) sq = __fadd_rn(sq, squares[i]);
        scalars[2] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sq, 128.0f), eps)));
    }
    __syncthreads();
    core[output] = __fmul_rn(__fmul_rn(__fmul_rn(sum, scalars[2]), linear_norm[t]), z_silu);
}

struct q1_cooperative_grid_workspace {
    unsigned int size;
    unsigned int barrier;
};

__device__ __forceinline__ volatile unsigned int* q1_cooperative_grid_barrier() {
    unsigned int high;
    unsigned int low;
    asm("mov.u32 %0, %%envreg1;" : "=r"(high));
    asm("mov.u32 %0, %%envreg2;" : "=r"(low));
    unsigned long long address =
        ((unsigned long long)high << 32U) | (unsigned long long)low;
    q1_cooperative_grid_workspace* workspace =
        (q1_cooperative_grid_workspace*)address;
    return workspace == 0 ? 0 : &workspace->barrier;
}

__device__ __forceinline__ void q1_cooperative_grid_sync() {
    __syncthreads();
    if (threadIdx.x == 0U) {
        volatile unsigned int* barrier = q1_cooperative_grid_barrier();
        if (barrier == 0) {
            asm volatile("trap;");
        }
        unsigned int expected = gridDim.x * gridDim.y * gridDim.z;
        unsigned int increment = blockIdx.x == 0U && blockIdx.y == 0U && blockIdx.z == 0U
            ? 0x80000000U - (expected - 1U)
            : 1U;
        unsigned int prior;
        asm volatile(
            "atom.add.release.gpu.u32 %0, [%1], %2;"
            : "=r"(prior)
            : "l"((unsigned int*)barrier), "r"(increment)
            : "memory"
        );
        unsigned int current;
        do {
            asm volatile(
                "ld.acquire.gpu.u32 %0, [%1];"
                : "=r"(current)
                : "l"((unsigned int*)barrier)
                : "memory"
            );
        } while (((prior ^ current) & 0x80000000U) == 0U);
    }
    __syncthreads();
}

// Two 64-thread CTAs expose each value head's independent state lanes to the
// whole device. One cooperative barrier replaces the old second finalizer
// launch; segment zero then preserves the ordered 128-value normalization.
extern "C" __global__ void q1_linear_recurrent_cached_shared_qk_update_output_cooperative_split64_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x >> 1ULL;
    unsigned long long segment = blockIdx.x & 1ULL;
    unsigned long long hd = segment * blockDim.x + threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim || blockDim.x != 64U) return;
    extern __shared__ float scratch[];
    float* scalars = scratch;
    float* shared_q = scalars + 3ULL;
    float* shared_k = shared_q + head_k_dim;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    for (unsigned long long kd = threadIdx.x; kd < head_k_dim; kd += blockDim.x) {
        shared_q[kd] = qkv[q_base + kd];
        shared_k[kd] = qkv[k_base + kd];
    }
    if (threadIdx.x == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * shared_k[kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] + shared_k[kd] * delta;
        state[index] = next_state;
        sum += next_state * shared_q[kd];
    }
    core[vh * head_v_dim + hd] = sum;
    q1_cooperative_grid_sync();

    if (segment != 0ULL) return;
    if (threadIdx.x == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = core[vh * head_v_dim + dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    for (unsigned long long dim = threadIdx.x; dim < head_v_dim; dim += blockDim.x) {
        unsigned long long output = vh * head_v_dim + dim;
        float z_value = z[output];
        float z_silu = __fdiv_rn(
            z_value,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
        );
        core[output] = core[output] * scalars[2] * linear_norm[dim] * z_silu;
    }
}

// Split each value head across two resident CTAs without paying the
// cooperative-launch boundary. Segment one publishes its completed state
// lanes through a per-head epoch; segment zero then preserves the exact
// ordered 128-value normalization and emits both halves of the head.
extern "C" __global__ void q1_linear_recurrent_cached_shared_qk_update_output_rendezvous_split64_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps,
    unsigned long long* ready_epochs,
    unsigned long long launch_epoch
) {
    unsigned long long vh = blockIdx.x >> 1ULL;
    unsigned long long segment = blockIdx.x & 1ULL;
    unsigned long long hd = segment * blockDim.x + threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim || blockDim.x != 64U) return;
    extern __shared__ float scratch[];
    float* scalars = scratch;
    float* shared_q = scalars + 3ULL;
    float* shared_k = shared_q + head_k_dim;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    for (unsigned long long kd = threadIdx.x; kd < head_k_dim; kd += blockDim.x) {
        shared_q[kd] = qkv[q_base + kd];
        shared_k[kd] = qkv[k_base + kd];
    }
    if (threadIdx.x == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * shared_k[kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] + shared_k[kd] * delta;
        state[index] = next_state;
        sum += next_state * shared_q[kd];
    }
    core[vh * head_v_dim + hd] = sum;
    __syncthreads();

    if (segment != 0ULL) {
        if (threadIdx.x == 0ULL) {
            __threadfence();
            atomicExch(&ready_epochs[vh], launch_epoch);
        }
        return;
    }
    if (threadIdx.x == 0ULL) {
        while (atomicAdd(&ready_epochs[vh], 0ULL) != launch_epoch) {
        }
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = core[vh * head_v_dim + dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    for (unsigned long long dim = threadIdx.x; dim < head_v_dim; dim += blockDim.x) {
        unsigned long long output = vh * head_v_dim + dim;
        float z_value = z[output];
        float z_silu = __fdiv_rn(
            z_value,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
        );
        core[output] = core[output] * scalars[2] * linear_norm[dim] * z_silu;
    }
}

// Diagnostic counterpart of shared-Q/K staging. Only Q is staged so state
// evolution continues to consume K from the exact control address space.
extern "C" __global__ void q1_linear_recurrent_cached_shared_q_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = recurrent + head_v_dim;
    float* shared_q = scalars + 3ULL;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    if (hd < head_k_dim) shared_q[hd] = qkv[q_base + hd];
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * qkv[k_base + kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        state[index] += qkv[k_base + kd] * delta;
    }
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        sum += state[state_base + kd * head_v_dim + hd] * shared_q[kd];
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    core[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
}

// Diagnostic counterpart of shared-Q/K staging. Only K is staged so output
// accumulation continues to consume Q from the exact control address space.
extern "C" __global__ void q1_linear_recurrent_cached_shared_k_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = recurrent + head_v_dim;
    float* shared_k = scalars + 3ULL;

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    if (hd < head_k_dim) shared_k[hd] = qkv[k_base + hd];
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * shared_k[kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        state[index] += shared_k[kd] * delta;
    }
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        sum += state[state_base + kd * head_v_dim + hd] * qkv[q_base + kd];
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    core[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
}

// Q8 cached-decode candidate. It retains the qualified Q8 scalar math and
// accumulation order while consuming each just-written state value in the
// output accumulation, eliminating the third full state walk.
extern "C" __global__ void q1_linear_recurrent_cached_update_output_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    if (hd == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha[vh] + dt_bias[vh]));
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float softplus = log1pf(q1_linear_host_parity_expf(alpha_x));
        scalars[1] = q1_linear_host_parity_expf(a_signed * softplus);
    }
    __syncthreads();

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] * scalars[1];
        state[index] = next_state;
        kv_mem += next_state * qkv[k_base + kd];
    }
    float delta = (qkv[v_base + hd] - kv_mem) * scalars[0];
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = state[index] + qkv[k_base + kd] * delta;
        state[index] = next_state;
        sum += next_state * qkv[q_base + kd];
    }
    recurrent[hd] = sum;
    __syncthreads();

    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq += value * value;
        }
        scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    unsigned long long output = vh * head_v_dim + hd;
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    core[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
}

// Exact cached-decode occupancy candidate. Two 64-thread blocks own disjoint
// halves of each 128-wide value head, so the state-heavy work exposes 96
// independent blocks on an 82-SM device. The three state walks retain the
// qualified scalar operation order; the raw recurrent vector remains on the
// device for the ordered finalization kernel below.
extern "C" __global__ void q1_linear_recurrent_cached_split64_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x >> 1ULL;
    unsigned long long segment = blockIdx.x & 1ULL;
    unsigned long long hd = segment * blockDim.x + threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scalars[];
    if (threadIdx.x == 0ULL) {
        float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_projection[vh]));
        scalars[0] = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, q1_linear_host_parity_expf(-beta_x))
        );
        float alpha_x = fminf(
            60.0f,
            fmaxf(-60.0f, __fadd_rn(alpha[vh], dt_bias[vh]))
        );
        float a_signed = -q1_linear_host_parity_expf(
            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
        );
        float alpha_exp = q1_linear_host_parity_expf(alpha_x);
        float softplus = q1_linear_host_parity_log1pf_positive(alpha_exp);
        scalars[1] = q1_linear_host_parity_expf(__fmul_rn(a_signed, softplus));
    }
    __syncthreads();

    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long kh = vh % num_k_heads;
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        float next_state = __fmul_rn(state[index], scalars[1]);
        state[index] = next_state;
        kv_mem = __fadd_rn(kv_mem, __fmul_rn(next_state, qkv[k_base + kd]));
    }
    float delta = __fmul_rn(
        __fsub_rn(qkv[v_base + hd], kv_mem),
        scalars[0]
    );
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        unsigned long long index = state_base + kd * head_v_dim + hd;
        state[index] = __fadd_rn(
            state[index],
            __fmul_rn(qkv[k_base + kd], delta)
        );
    }
    float sum = 0.0f;
    for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
        sum = __fadd_rn(
            sum,
            __fmul_rn(
                state[state_base + kd * head_v_dim + hd],
                qkv[q_base + kd]
            )
        );
    }
    core[vh * head_v_dim + hd] = sum;
    (void)z;
    (void)linear_norm;
    (void)eps;
}

extern "C" __global__ void q1_linear_recurrent_cached_finalize_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    float eps
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    unsigned long long output = vh * head_v_dim + hd;
    recurrent[hd] = core[output];
    __syncthreads();
    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = recurrent[dim];
            sum_sq = __fadd_rn(sum_sq, __fmul_rn(value, value));
        }
        scalars[0] = __fdiv_rn(
            1.0f,
            __fsqrt_rn(
                __fadd_rn(__fdiv_rn(sum_sq, (float)head_v_dim), eps)
            )
        );
    }
    __syncthreads();
    float z_value = z[output];
    float z_silu = __fdiv_rn(
        z_value,
        __fadd_rn(1.0f, q1_linear_host_parity_expf(-z_value))
    );
    float normalized = __fmul_rn(recurrent[hd], scalars[0]);
    normalized = __fmul_rn(normalized, linear_norm[hd]);
    core[output] = __fmul_rn(normalized, z_silu);
    (void)qkv;
    (void)alpha;
    (void)beta_projection;
    (void)state;
    (void)a_state;
    (void)dt_bias;
    (void)num_k_heads;
    (void)head_k_dim;
}

// Block-major prompt counterpart of the qualified linear convolution and Q/K
// normalization path. One launch advances every prompt row in source order.
extern "C" __global__ void q1_linear_conv_silu_qk_norm_rows_f32(
    const float* qkv_in,
    float* qkv_out,
    float* conv_tail,
    const float* conv,
    unsigned long long rows,
    unsigned long long qkv_dim,
    unsigned long long conv_kernel,
    unsigned long long tail_rows,
    unsigned long long key_dim,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long silu_numeric_policy
) {
    unsigned long long group = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    bool is_qk = group < 2ULL * num_k_heads;
    unsigned long long dim = is_qk ? head_k_dim : head_v_dim;
    unsigned long long ch = 0ULL;
    bool active = hd < dim;
    if (active) {
        if (is_qk) {
            unsigned long long head = group % num_k_heads;
            ch = (group >= num_k_heads ? key_dim : 0ULL) + head * head_k_dim + hd;
        } else {
            unsigned long long value_head = group - 2ULL * num_k_heads;
            if (value_head >= num_v_heads) {
                active = false;
            } else {
                ch = 2ULL * key_dim + value_head * head_v_dim + hd;
            }
        }
    }

    if (active && ch < qkv_dim) {
        unsigned long long hist_rows = tail_rows + rows;
        for (unsigned long long row = 0ULL; row < rows; ++row) {
            float sum = 0.0f;
            unsigned long long pos = tail_rows + row;
            for (unsigned long long k = 0ULL; k < conv_kernel; ++k) {
                long long offset = (long long)pos + (long long)k - ((long long)conv_kernel - 1LL);
                if (offset < 0LL || (unsigned long long)offset >= hist_rows) continue;
                float source = ((unsigned long long)offset < tail_rows)
                    ? conv_tail[(unsigned long long)offset * qkv_dim + ch]
                    : qkv_in[((unsigned long long)offset - tail_rows) * qkv_dim + ch];
                sum += source * conv[ch * conv_kernel + k];
            }
            qkv_out[row * qkv_dim + ch] = q1_linear_silu_f32(sum, silu_numeric_policy);
        }
        unsigned long long start = rows;
        for (unsigned long long tail_row = 0ULL; tail_row < tail_rows; ++tail_row) {
            unsigned long long source_index = start + tail_row;
            float source = (source_index < tail_rows)
                ? conv_tail[source_index * qkv_dim + ch]
                : qkv_in[(source_index - tail_rows) * qkv_dim + ch];
            conv_tail[tail_row * qkv_dim + ch] = source;
        }
    }

    if (is_qk) {
        extern __shared__ float scratch[];
        for (unsigned long long row = 0ULL; row < rows; ++row) {
            float value = (active && ch < qkv_dim) ? qkv_out[row * qkv_dim + ch] : 0.0f;
            scratch[hd] = value * value;
            __syncthreads();
            for (unsigned long long stride = blockDim.x / 2ULL; stride > 0ULL; stride >>= 1ULL) {
                if (hd < stride) scratch[hd] += scratch[hd + stride];
                __syncthreads();
            }
            if (active && ch < qkv_dim) {
                float inv = 1.0f / sqrtf(scratch[0] + 1.0e-6f);
                float scale = (group < num_k_heads) ? (1.0f / sqrtf((float)head_k_dim)) : 1.0f;
                qkv_out[row * qkv_dim + ch] *= inv * scale;
            }
            __syncthreads();
        }
    }
}

// All prompt rows can read the same history before the tail advances.
// Keep the same reduction tree and the strict FP32 linear math policy.
extern "C" __global__ void q1_prompt_parallel_conv(
    const float* input, float* out, const float* history, const float* weight
) {
    const unsigned int group = blockIdx.x % 80U;
    const unsigned int row = blockIdx.x / 80U;
    const unsigned int d = threadIdx.x;
    const unsigned int ch = group * 128U + d;
    float sum = 0.0f;
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        const unsigned int t = row + j;
        const float x = t < 3U ? history[t * 10240U + ch] : input[(t - 3U) * 10240U + ch];
        sum += x * weight[ch * 4U + j];
    }
    float y = q1_linear_silu_f32(sum, 0ULL);
    if (group < 32U) {
        __shared__ float squares[128];
        squares[d] = y * y;
        __syncthreads();
#pragma unroll
        for (unsigned int step = 64U; step; step >>= 1) {
            if (d < step) squares[d] += squares[d + step];
            __syncthreads();
        }
        float inv = 1.0f / sqrtf(squares[0] + 1.0e-6f);
        y *= inv * (group < 16U ? (1.0f / sqrtf(128.0f)) : 1.0f);
    }
    out[row * 10240U + ch] = y;
}

// One warp carries a 32-column slice of recurrent state across all prompt
// rows. Columns are independent until normalization, which runs afterwards.
extern "C" __launch_bounds__(32, 1) __global__ void q1_prompt_column_state(
    const float* __restrict__ qkv, const float* __restrict__ alpha,
    const float* __restrict__ beta, float* __restrict__ state,
    const float* __restrict__ a, const float* __restrict__ dt,
    float* __restrict__ out, unsigned int rows
) {
    const unsigned int h = blockIdx.x / 4U;
    const unsigned int col = (blockIdx.x % 4U) * 32U + threadIdx.x;
    const unsigned int v = h * 128U + col;
    const unsigned int kh = h % 16U;
    const unsigned int base = h * 16384U + col;
    float s[128];
#pragma unroll
    for (int d = 0; d < 128; ++d) s[d] = state[base + d * 128U];
    const float decay = -expf(fminf(60.0f, fmaxf(-60.0f, a[h])));
    // One warp owns these columns. Stage each Q/K row once for the 32 lanes.
    __shared__ float key[128], query[128];
#pragma unroll 2
    for (unsigned int r = 0; r < rows; ++r) {
        const float* q = qkv + r * 10240U + kh * 128U;
        const float* k = q + 2048U;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int i = j * 32U + threadIdx.x;
            key[i] = k[i];
            query[i] = q[i];
        }
        __syncwarp();
        const float bx = fminf(60.0f, fmaxf(-60.0f, beta[r * 48U + h]));
        const float ax = fminf(60.0f, fmaxf(-60.0f, alpha[r * 48U + h] + dt[h]));
        const float b = 1.0f / (1.0f + expf(-bx));
        const float g = expf(decay * log1pf(expf(ax)));
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 128; ++d) {
            s[d] *= g;
            dot += s[d] * key[d];
        }
        float delta = (qkv[r * 10240U + 4096U + v] - dot) * b;
        float y = 0.0f;
#pragma unroll
        for (int d = 0; d < 128; ++d) {
            s[d] += key[d] * delta;
            y += s[d] * query[d];
        }
        out[r * 6144U + v] = y;
        __syncwarp();
    }
#pragma unroll
    for (int d = 0; d < 128; ++d) state[base + d * 128U] = s[d];
}

extern "C" __global__ void q1_prompt_normalize_columns(
    float* out, const float* z, const float* norm
) {
    __shared__ float tmp[128];
    __shared__ float scale;
    const unsigned int lane = threadIdx.x;
    const unsigned int i = blockIdx.x * 128U + lane;
    float v = out[i];
    tmp[lane] = v * v;
    __syncthreads();
    if (lane == 0U) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned int d = 0; d < 128U; ++d) sum += tmp[d];
        scale = 1.0f / sqrtf(sum / 128.0f + 1.0e-6f);
    }
    __syncthreads();
    float gate = z[i] / (1.0f + expf(-z[i]));
    out[i] = v * scale * norm[lane] * gate;
}

extern "C" __global__ void q1_prompt_commit_tail(
    const float* input, float* history, unsigned int rows
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3U * 10240U) history[i] = input[(rows - 3U) * 10240U + i];
}

// Model-policy-driven row-sequential recurrent update used by qualified cold
// prefill. Qwen3.5 uses numeric policy 0; Qwen3.6 can select the precomputed or
// host-parity scalar contracts without requiring another physical kernel.
extern "C" __global__ void q1_linear_recurrent_rows_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads) return;
    bool parallel_state = blockDim.x == 1024U
        && head_k_dim == 128ULL
        && head_v_dim == 128ULL;
    if (!parallel_state && hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long value_dim = num_v_heads * head_v_dim;
    unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    unsigned long long kh = (kv_head_modulo_mapping != 0ULL)
        ? (vh % num_k_heads)
        : (vh / (num_v_heads / num_k_heads));
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;

    if (parallel_state) {
        float* shared_q = scalars + 3ULL;
        float* shared_k = shared_q + head_k_dim;
        float* deltas = shared_k + head_k_dim;
        unsigned long long state_values = head_k_dim * head_v_dim;

        for (unsigned long long row = 0ULL; row < rows; ++row) {
            const float* qkv_row = qkv + row * qkv_dim;
            const float* z_row = z + row * value_dim;
            const float* alpha_row = alpha + row * num_v_heads;
            const float* beta_row = beta_projection + row * num_v_heads;
            float* core_row = core + row * value_dim;
            if (hd < head_k_dim) {
                shared_q[hd] = qkv_row[q_base + hd];
                shared_k[hd] = qkv_row[k_base + hd];
            }
            if (hd == 0ULL) {
                if ((numeric_policy & 2ULL) != 0ULL) {
                    scalars[0] = beta_row[vh];
                    scalars[1] = alpha_row[vh];
                } else {
                    float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                    float beta_exp = (numeric_policy & 1ULL) != 0ULL
                        ? q1_linear_host_parity_expf(-beta_x)
                        : expf(-beta_x);
                    scalars[0] = 1.0f / (1.0f + beta_exp);
                    float alpha_x = fminf(
                        60.0f,
                        fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh])
                    );
                    float a_signed = (direct_ssm_a != 0ULL)
                        ? a_state[vh]
                        : -((numeric_policy & 1ULL) != 0ULL
                            ? q1_linear_host_parity_expf(
                                fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
                            )
                            : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                    float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                        ? q1_linear_host_parity_expf(alpha_x)
                        : expf(alpha_x);
                    float softplus = log1pf(alpha_exp);
                    scalars[1] = (numeric_policy & 1ULL) != 0ULL
                        ? q1_linear_host_parity_expf(a_signed * softplus)
                        : expf(a_signed * softplus);
                }
            }
            __syncthreads();

            for (unsigned long long flat = hd; flat < state_values; flat += blockDim.x) {
                unsigned long long index = state_base + flat;
                state[index] = state[index] * scalars[1];
            }
            __syncthreads();

            if (hd < head_v_dim) {
                float kv_mem = 0.0f;
                for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                    unsigned long long index = state_base + kd * head_v_dim + hd;
                    kv_mem += state[index] * shared_k[kd];
                }
                deltas[hd] = (qkv_row[v_base + hd] - kv_mem) * scalars[0];
            }
            __syncthreads();

            for (unsigned long long flat = hd; flat < state_values; flat += blockDim.x) {
                unsigned long long kd = flat / head_v_dim;
                unsigned long long vd = flat - kd * head_v_dim;
                unsigned long long index = state_base + flat;
                state[index] += shared_k[kd] * deltas[vd];
            }
            __syncthreads();

            if (hd < head_v_dim) {
                float sum = 0.0f;
                for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                    sum += state[state_base + kd * head_v_dim + hd] * shared_q[kd];
                }
                recurrent[hd] = sum;
            }
            __syncthreads();

            if (hd == 0ULL) {
                float sum_sq = 0.0f;
                for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
                    float value = recurrent[dim];
                    sum_sq += value * value;
                }
                scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
            }
            __syncthreads();
            if (hd < head_v_dim) {
                unsigned long long output = vh * head_v_dim + hd;
                float z_value = z_row[output];
                float z_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(-z_value)
                    : expf(-z_value);
                float z_gate = ((numeric_policy & 8ULL) != 0ULL)
                    ? (1.0f / (1.0f + z_exp))
                    : (z_value / (1.0f + z_exp));
                core_row[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_gate;
            }
            __syncthreads();
        }
        return;
    }

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* z_row = z + row * value_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        float* core_row = core + row * value_dim;
        if (hd == 0ULL) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scalars[0] = beta_row[vh];
                scalars[1] = alpha_row[vh];
            } else {
                float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scalars[0] = 1.0f / (1.0f + beta_exp);
                float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh]));
                float a_signed = (direct_ssm_a != 0ULL)
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? q1_linear_host_parity_expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                float softplus = log1pf(alpha_exp);
                scalars[1] = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

        float kv_mem = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + hd;
            float next_state = state[index] * scalars[1];
            state[index] = next_state;
            kv_mem += next_state * qkv_row[k_base + kd];
        }
        float delta = (qkv_row[v_base + hd] - kv_mem) * scalars[0];
        float sum = 0.0f;
        if ((numeric_policy & 4ULL) != 0ULL) {
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                float updated = state[index] + qkv_row[k_base + kd] * delta;
                state[index] = updated;
                sum += updated * qkv_row[q_base + kd];
            }
        } else {
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                state[index] += qkv_row[k_base + kd] * delta;
            }
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                sum += state[state_base + kd * head_v_dim + hd] * qkv_row[q_base + kd];
            }
        }
        recurrent[hd] = sum;
        __syncthreads();
        if (hd == 0ULL) {
            float sum_sq = 0.0f;
            for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
                float value = recurrent[dim];
                sum_sq += value * value;
            }
            scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
        }
        __syncthreads();
        unsigned long long output = vh * head_v_dim + hd;
        float z_value = z_row[output];
        float z_exp = (numeric_policy & 1ULL) != 0ULL
            ? q1_linear_host_parity_expf(-z_value)
            : expf(-z_value);
        float z_gate = ((numeric_policy & 8ULL) != 0ULL)
            ? (1.0f / (1.0f + z_exp))
            : (z_value / (1.0f + z_exp));
        core_row[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_gate;
        __syncthreads();
    }
}

// Cold-prefill row-wave counterpart. Each grid-y lane owns one independent
// prompt sequence and therefore one convolution tail and recurrent state.
// Rows remain packed globally so the projection and output stages retain their
// existing contiguous row-major contracts.
extern "C" __global__ void qwen35_linear_conv_silu_qk_norm_sequence_rows_f32(
    const float* qkv_in,
    float* qkv_out,
    const unsigned long long* row_offsets,
    const unsigned long long* row_lengths,
    float* conv_tail,
    const float* conv,
    unsigned long long sequences,
    unsigned long long qkv_dim,
    unsigned long long conv_kernel,
    unsigned long long tail_rows,
    unsigned long long key_dim,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long numeric_policy
) {
    unsigned long long sequence = blockIdx.y;
    unsigned long long group = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (sequence >= sequences) return;
    unsigned long long row_offset = row_offsets[sequence];
    unsigned long long rows = row_lengths[sequence];
    unsigned long long tail_base = sequence * tail_rows * qkv_dim;
    bool is_qk = group < 2ULL * num_k_heads;
    unsigned long long dim = is_qk ? head_k_dim : head_v_dim;
    unsigned long long ch = 0ULL;
    bool active = hd < dim;
    if (active) {
        if (is_qk) {
            unsigned long long head = group % num_k_heads;
            ch = (group >= num_k_heads ? key_dim : 0ULL) + head * head_k_dim + hd;
        } else {
            unsigned long long value_head = group - 2ULL * num_k_heads;
            if (value_head >= num_v_heads) {
                active = false;
            } else {
                ch = 2ULL * key_dim + value_head * head_v_dim + hd;
            }
        }
    }
    extern __shared__ float scratch[];
    for (unsigned long long row = 0ULL; row < rows; ++row) {
        unsigned long long global_row = row_offset + row;
        if (active && ch < qkv_dim) {
            float sum = 0.0f;
            unsigned long long pos = tail_rows + row;
            for (unsigned long long k = 0ULL; k < conv_kernel; ++k) {
                long long source_offset = (long long)pos + (long long)k
                    - ((long long)conv_kernel - 1LL);
                if (source_offset < 0LL
                    || (unsigned long long)source_offset >= tail_rows + rows) continue;
                float source = ((unsigned long long)source_offset < tail_rows)
                    ? conv_tail[tail_base + (unsigned long long)source_offset * qkv_dim + ch]
                    : qkv_in[(row_offset + (unsigned long long)source_offset - tail_rows)
                        * qkv_dim + ch];
                sum = __fadd_rn(sum, __fmul_rn(source, conv[ch * conv_kernel + k]));
            }
            float sum_exp = (numeric_policy & 1ULL) != 0ULL
                ? q1_linear_host_parity_expf(-sum)
                : expf(-sum);
            qkv_out[global_row * qkv_dim + ch] = __fdiv_rn(
                sum,
                __fadd_rn(1.0f, sum_exp)
            );
        }
        if (is_qk) {
            scratch[hd] = (active && ch < qkv_dim)
                ? qkv_out[global_row * qkv_dim + ch]
                : 0.0f;
            __syncthreads();
            if (hd == 0ULL) {
                float sum = 0.0f;
                for (unsigned long long index = 0ULL; index < dim; ++index) {
                    float value = scratch[index];
                    sum = __fadd_rn(sum, __fmul_rn(value, value));
                }
                scratch[0] = __fdiv_rn(
                    1.0f,
                    __fsqrt_rn(__fadd_rn(sum, 1.0e-6f))
                );
            }
            __syncthreads();
            if (active && ch < qkv_dim) {
                float normalized = __fmul_rn(
                    qkv_out[global_row * qkv_dim + ch],
                    scratch[0]
                );
                if (group < num_k_heads) {
                    normalized = __fmul_rn(
                        normalized,
                        __fdiv_rn(1.0f, __fsqrt_rn((float)head_k_dim))
                    );
                }
                qkv_out[global_row * qkv_dim + ch] = normalized;
            }
            __syncthreads();
        }
    }
    if (active && ch < qkv_dim) {
        for (unsigned long long tail_row = 0ULL; tail_row < tail_rows; ++tail_row) {
            unsigned long long source_index = rows + tail_row;
            float source = (source_index < tail_rows)
                ? conv_tail[tail_base + source_index * qkv_dim + ch]
                : qkv_in[(row_offset + source_index - tail_rows) * qkv_dim + ch];
            conv_tail[tail_base + tail_row * qkv_dim + ch] = source;
        }
    }
}

extern "C" __global__ void q1_linear_recurrent_sequence_rows_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    const unsigned long long* row_offsets,
    const unsigned long long* row_lengths,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long sequences,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    unsigned long long sequence = blockIdx.y;
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (sequence >= sequences || vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long value_dim = num_v_heads * head_v_dim;
    unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    unsigned long long kh = (kv_head_modulo_mapping != 0ULL)
        ? (vh % num_k_heads)
        : (vh / (num_v_heads / num_k_heads));
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_values = num_v_heads * head_k_dim * head_v_dim;
    unsigned long long state_base = sequence * state_values
        + vh * head_k_dim * head_v_dim;
    unsigned long long row_offset = row_offsets[sequence];
    unsigned long long rows = row_lengths[sequence];

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        unsigned long long global_row = row_offset + row;
        const float* qkv_row = qkv + global_row * qkv_dim;
        const float* z_row = z + global_row * value_dim;
        const float* alpha_row = alpha + global_row * num_v_heads;
        const float* beta_row = beta_projection + global_row * num_v_heads;
        float* core_row = core + global_row * value_dim;
        if (hd == 0ULL) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scalars[0] = beta_row[vh];
                scalars[1] = alpha_row[vh];
            } else {
                float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scalars[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, beta_exp));
                float alpha_x = fminf(
                    60.0f,
                    fmaxf(-60.0f, __fadd_rn(alpha_row[vh], dt_bias[vh]))
                );
                float a_signed = (direct_ssm_a != 0ULL)
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? q1_linear_host_parity_expf(
                            fminf(60.0f, fmaxf(-60.0f, a_state[vh]))
                        )
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                float softplus = log1pf(alpha_exp);
                float gate_arg = __fmul_rn(a_signed, softplus);
                scalars[1] = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(gate_arg)
                    : expf(gate_arg);
            }
        }
        __syncthreads();

        float kv_mem = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + hd;
            float next_state = __fmul_rn(state[index], scalars[1]);
            state[index] = next_state;
            kv_mem = __fadd_rn(
                kv_mem,
                __fmul_rn(next_state, qkv_row[k_base + kd])
            );
        }
        float delta = __fmul_rn(
            __fsub_rn(qkv_row[v_base + hd], kv_mem),
            scalars[0]
        );
        float sum = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + hd;
            state[index] = __fadd_rn(
                state[index],
                __fmul_rn(qkv_row[k_base + kd], delta)
            );
        }
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            sum = __fadd_rn(
                sum,
                __fmul_rn(
                    state[state_base + kd * head_v_dim + hd],
                    qkv_row[q_base + kd]
                )
            );
        }
        recurrent[hd] = sum;
        __syncthreads();
        if (hd == 0ULL) {
            float sum_sq = 0.0f;
            for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
                float value = recurrent[dim];
                sum_sq = __fadd_rn(sum_sq, __fmul_rn(value, value));
            }
            scalars[2] = __fdiv_rn(
                1.0f,
                __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, (float)head_v_dim), eps))
            );
        }
        __syncthreads();
        unsigned long long output = vh * head_v_dim + hd;
        float z_value = z_row[output];
        float z_exp = (numeric_policy & 1ULL) != 0ULL
            ? q1_linear_host_parity_expf(-z_value)
            : expf(-z_value);
        float z_gate = ((numeric_policy & 8ULL) != 0ULL)
            ? __fdiv_rn(1.0f, __fadd_rn(1.0f, z_exp))
            : __fdiv_rn(z_value, __fadd_rn(1.0f, z_exp));
        core_row[output] = __fmul_rn(
            __fmul_rn(
                __fmul_rn(recurrent[hd], scalars[2]),
                linear_norm[hd]
            ),
            z_gate
        );
        __syncthreads();
    }
}

// Direct-BF16 companion for the streamed dense path. Accumulation, recurrent
// mutation, normalization, and gating remain F32 and in the same order as the
// qualified F32 kernel; only the final store is rounded once to BF16 so the
// following direct-BF16 out projection does not require a conversion launch.
__device__ __forceinline__ unsigned short q1_linear_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int rounding = 0x7FFFU + ((bits >> 16U) & 1U);
    return (unsigned short)((bits + rounding) >> 16U);
}

// Prompt-only expansion. One half warp reads a complete 18-byte Q1 group;
// each lane emits eight consecutive BF16 weights in one aligned store.
extern "C" __global__ void q1_prompt_expand_bf16(
    const unsigned char* __restrict__ packed, uint4* __restrict__ dst,
    unsigned int groups
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int group = i >> 4U;
    if (group >= groups) return;
    const unsigned char* src = packed + group * 18U;
    unsigned short h = *reinterpret_cast<const unsigned short*>(src);
    unsigned int scale = q1_linear_f32_to_bf16_rne(q1_projection_f16_to_f32(h));
    unsigned int both = scale | (scale << 16U);
    unsigned int signs = src[2U + (i & 15U)] ^ 0xffU;
    unsigned int words[4];
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        unsigned int pair = signs >> (2U * j);
        words[j] = both ^ ((pair & 1U) << 15U) ^ ((pair & 2U) << 30U);
    }
    uint4 out = {words[0], words[1], words[2], words[3]};
    dst[i] = out;
}

extern "C" __global__ void q1_prompt_input_bf16(
    const float* __restrict__ input, const float* __restrict__ up,
    unsigned short* __restrict__ dst, unsigned int count
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = input[i];
    if (up) x = (x / (1.0f + expf(-x))) * up[i];
    dst[i] = q1_linear_f32_to_bf16_rne(x);
}

extern "C" __global__ void q1_prompt_add_residual(
    float* __restrict__ output, const float* __restrict__ residual,
    float scale, unsigned int count
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = residual[i] + scale * output[i];
}

extern "C" __global__ void q1_linear_recurrent_rows_bf16(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    unsigned short* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) return;
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long value_dim = num_v_heads * head_v_dim;
    unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    unsigned long long kh = (kv_head_modulo_mapping != 0ULL)
        ? (vh % num_k_heads)
        : (vh / (num_v_heads / num_k_heads));
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* z_row = z + row * value_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        unsigned short* core_row = core + row * value_dim;
        if (hd == 0ULL) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scalars[0] = beta_row[vh];
                scalars[1] = alpha_row[vh];
            } else {
                float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scalars[0] = 1.0f / (1.0f + beta_exp);
                float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh]));
                float a_signed = (direct_ssm_a != 0ULL)
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? q1_linear_host_parity_expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                float softplus = log1pf(alpha_exp);
                scalars[1] = (numeric_policy & 1ULL) != 0ULL
                    ? q1_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

        float kv_mem = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + hd;
            float next_state = state[index] * scalars[1];
            state[index] = next_state;
            kv_mem += next_state * qkv_row[k_base + kd];
        }
        float delta = (qkv_row[v_base + hd] - kv_mem) * scalars[0];
        float sum = 0.0f;
        if ((numeric_policy & 4ULL) != 0ULL) {
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                float updated = state[index] + qkv_row[k_base + kd] * delta;
                state[index] = updated;
                sum += updated * qkv_row[q_base + kd];
            }
        } else {
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                state[index] += qkv_row[k_base + kd] * delta;
            }
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                sum += state[state_base + kd * head_v_dim + hd] * qkv_row[q_base + kd];
            }
        }
        recurrent[hd] = sum;
        __syncthreads();
        if (hd == 0ULL) {
            float sum_sq = 0.0f;
            for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
                float item = recurrent[dim];
                sum_sq += item * item;
            }
            scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
        }
        __syncthreads();
        unsigned long long output = vh * head_v_dim + hd;
        float z_value = z_row[output];
        float z_exp = (numeric_policy & 1ULL) != 0ULL
            ? q1_linear_host_parity_expf(-z_value)
            : expf(-z_value);
        float z_silu = z_value / (1.0f + z_exp);
        float output_value = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
        core_row[output] = q1_linear_f32_to_bf16_rne(output_value);
        __syncthreads();
    }
}

// Exact PB1 counterpart of the monolithic residual/RMSNorm pair. The launch
// geometry and reduction order are fixed to the qualified path.
extern "C" __global__ void q1_residual_rmsnorm_pair_inplace_f32(
    const float* __restrict__ x,
    float* residual_and_x_attn,
    const float* __restrict__ scale,
    float* __restrict__ norm_out,
    unsigned long long cols,
    float eps
) {
    if (cols == 0ULL) return;
    __shared__ float sum_buf[256];
    float sum = 0.0f;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = x[col] + residual_and_x_attn[col];
        residual_and_x_attn[col] = value;
        sum += value * value;
    }
    sum_buf[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        norm_out[col] = residual_and_x_attn[col] * inv * scale[col];
    }
}

// Decode-only dense-Qwen lifecycle translation: preserve the established
// residual/RMSNorm reduction while emitting the F32 and Q8 views together.
// The original PB1 tree uses 256 partials. Preserve its exact sum order,
// then let all 32 warps convert five independent Q8 groups apiece.
template<bool Residual>
__device__ __forceinline__ void q1_rmsnorm_q8_wide5120(
    const float* x, float* residual, const float* scale, float* out,
    signed char* q8, float* scales, float eps
) {
    constexpr int Threads = 1024;
    __shared__ float partial[256];
    const int t = (int)threadIdx.x;
    __shared__ float row[5120];
#pragma unroll
    for (int i = 0; i < 5120 / Threads; ++i) {
        const int c = i * Threads + t;
        float v = x[c];
        if (Residual) {
            v += residual[c];
            residual[c] = v;
        }
        row[c] = v;
    }
    __syncthreads();
    if (t < 256) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 20; ++i) {
            const float v = row[i * 256 + t];
            sum += v * v;
        }
        partial[t] = sum;
    }
    __syncthreads();
    if (t < 32) {
        float a = (partial[t] + partial[t+128]) + (partial[t+64] + partial[t+192]);
        float b = (partial[t+32] + partial[t+160]) + (partial[t+96] + partial[t+224]);
        float total = a + b;
#pragma unroll
        for (int k = 16; k; k >>= 1) total += __shfl_down_sync(0xffffffffu, total, k);
        if (!t) partial[0] = rsqrtf(total / 5120.0f + eps);
    }
    __syncthreads();
    const float inv = partial[0];
#pragma unroll
    for (int i = 0; i < 5120 / Threads; ++i) {
        const int c = i * Threads + t;
        const float v = row[c] * inv * scale[c];
        out[c] = v;
        const bool bad = __any_sync(0xffffffffu, !isfinite(v));
        float maximum = fabsf(v);
#pragma unroll
        for (int k = 16; k; k >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, k));
        const float s = bad ? nanf("") : maximum * (1.0f / 127.0f);
        const int q = s > 0.0f ? __float2int_rn(v / s) : 0;
        q8[c] = (signed char)max(-127, min(127, q));
        if ((t & 31) == 0) scales[c >> 5] = s;
    }
}

extern "C" __global__ __launch_bounds__(1024) void q1_token_input_rmsnorm_q8_wide_f32(
    const float* __restrict__ x, const float* __restrict__ scale, float* __restrict__ out,
    signed char* __restrict__ q8, float* __restrict__ q8_scales, unsigned long long cols, float eps
) {
    if (cols == 5120ULL && blockDim.x == 1024U)
        q1_rmsnorm_q8_wide5120<false>(x, nullptr, scale, out, q8, q8_scales, eps);
}

extern "C" __global__ __launch_bounds__(1024) void q1_residual_rmsnorm_pair_inplace_q8_wide_f32(
    const float* __restrict__ x, float* residual, const float* __restrict__ scale,
    float* __restrict__ out, signed char* __restrict__ q8, float* __restrict__ q8_scales,
    unsigned long long cols, float eps
) {
    if (cols == 5120ULL && blockDim.x == 1024U)
        q1_rmsnorm_q8_wide5120<true>(x, residual, scale, out, q8, q8_scales, eps);
}

extern "C" __global__ void q1_residual_rmsnorm_pair_inplace_q8_f32(
    const float* __restrict__ x,
    float* residual_and_x_attn,
    const float* __restrict__ scale,
    float* __restrict__ norm_out,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long cols,
    float eps
) {
    if (cols == 0ULL || (cols & 31ULL) != 0ULL || blockDim.x != 256U) return;
    __shared__ float sum_buf[256];
    float sum = 0.0f;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = x[col] + residual_and_x_attn[col];
        residual_and_x_attn[col] = value;
        sum += value * value;
    }
    sum_buf[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
    unsigned int lane = threadIdx.x & 31U;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = residual_and_x_attn[col] * inv * scale[col];
        norm_out[col] = value;

        bool bad = __any_sync(0xFFFFFFFFU, !isfinite(value));
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(maximum, __shfl_down_sync(0xFFFFFFFFU, maximum, offset));
        }
        maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
        float q8_scale = bad ? nanf("") : maximum * (1.0f / 127.0f);
        int quantized = !bad && q8_scale > 0.0f
            ? __float2int_rn(value / q8_scale)
            : 0;
        q8[col] = (signed char)max(-127, min(127, quantized));
        if (lane == 0U) q8_scales[col >> 5U] = q8_scale;
    }
}

// Block-major counterpart of the qualified residual/RMSNorm pair. Each CUDA
// block owns one prompt row, preserving the PB1 reduction order within it.
extern "C" __global__ void q1_residual_rmsnorm_pair_rows_f32(
    const float* __restrict__ x,
    float* residual_and_x_attn,
    const float* __restrict__ scale,
    float* __restrict__ norm_out,
    unsigned long long rows,
    unsigned long long cols,
    float eps
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows || cols == 0ULL) return;
    unsigned long long row_base = row * cols;
    __shared__ float sum_buf[256];
    float sum = 0.0f;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        unsigned long long index = row_base + col;
        float value = x[index] + residual_and_x_attn[index];
        residual_and_x_attn[index] = value;
        sum += value * value;
    }
    sum_buf[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        unsigned long long index = row_base + col;
        norm_out[index] = residual_and_x_attn[index] * inv * scale[col];
    }
}

// Exact PB1 input RMSNorm used before every decoder block. This preserves the
// compatibility kernel's 256-thread reduction and source-order accumulation.
extern "C" __global__ void q1_token_input_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    unsigned long long cols,
    float eps
) {
    if (cols == 0ULL) return;
    __shared__ float sum_buf[256];
    float sum = 0.0f;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = x[col];
        sum += value * value;
    }
    sum_buf[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        out[col] = x[col] * inv * scale[col];
    }
}

// Decode-only attention-input boundary: preserve the established RMSNorm
// reduction while emitting the exact F32 vector and its Q8 projection view.
extern "C" __global__ void q1_token_input_rmsnorm_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long cols,
    float eps
) {
    if (cols == 0ULL || (cols & 31ULL) != 0ULL || blockDim.x != 256U) return;
    __shared__ float sum_buf[256];
    float sum = 0.0f;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = x[col];
        sum += value * value;
    }
    sum_buf[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
    unsigned int lane = threadIdx.x & 31U;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = x[col] * inv * scale[col];
        out[col] = value;

        bool bad = __any_sync(0xFFFFFFFFU, !isfinite(value));
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(maximum, __shfl_down_sync(0xFFFFFFFFU, maximum, offset));
        }
        maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
        float q8_scale = bad ? nanf("") : maximum * (1.0f / 127.0f);
        int quantized = !bad && q8_scale > 0.0f
            ? __float2int_rn(value / q8_scale)
            : 0;
        q8[col] = (signed char)max(-127, min(127, quantized));
        if (lane == 0U) q8_scales[col >> 5U] = q8_scale;
    }
}

// Exact multi-row input RMSNorm for block-major prompt prefill. Each CUDA
// block owns one prompt row and preserves the PB1 reduction order within it.
extern "C" __global__ void q1_token_input_rmsnorm_rows_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols,
    float eps
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows || cols == 0ULL) return;
    unsigned long long base = row * cols;
    __shared__ float sum_buf[256];
    float sum = 0.0f;
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        float value = x[base + col];
        sum += value * value;
    }
    sum_buf[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
    for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
        out[base + col] = x[base + col] * inv * scale[col];
    }
}

__device__ __forceinline__ void q1_output_head_top2_update(
    float value,
    unsigned long long index,
    float* best,
    unsigned long long* best_index,
    float* second,
    unsigned long long* second_index
) {
    if (index == 18446744073709551615ULL) return;
    if (value > *best || (value == *best && index < *best_index)) {
        if (*best_index != 18446744073709551615ULL &&
            (*best > *second || (*best == *second && *best_index < *second_index))) {
            *second = *best;
            *second_index = *best_index;
        }
        *best = value;
        *best_index = index;
    } else if (value > *second || (value == *second && index < *second_index)) {
        if (index != *best_index) {
            *second = value;
            *second_index = index;
        }
    }
}

extern "C" __global__ void q1_output_head_reset_top2_f32(
    float* out_vals,
    long long* out_idxs,
    unsigned long long* nonfinite_count,
    unsigned long long k_eff
) {
    unsigned int tid = threadIdx.x;
    if (tid < k_eff && tid < 2U) {
        out_vals[tid] = -3.4028234663852886e38f;
        out_idxs[tid] = -1LL;
    }
    if (tid == 0U) *nonfinite_count = 0ULL;
}

extern "C" __global__ void q1_output_head_top2_stage_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ stage_vals,
    long long* __restrict__ stage_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long vocab,
    unsigned long long cols,
    unsigned long long k_eff
) {
    __shared__ float warp_vals[32];
    __shared__ unsigned long long warp_idxs[32];
    if ((blockDim.x & 31U) != 0U || blockDim.x > 1024U ||
        (cols & 127ULL) != 0ULL || cols == 0ULL || vocab == 0ULL ||
        k_eff == 0ULL || k_eff > 2ULL) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;

    float acc = -3.4028234663852886e38f;
    if (row < vocab) {
        unsigned long long groups = cols >> 7;
        unsigned long long payload_row_base = row * groups * 18ULL;
        acc = 0.0f;
        for (unsigned long long group = 0ULL; group < groups; ++group) {
            unsigned long long payload_base = payload_row_base + group * 18ULL;
            float d = 0.0f;
            if (lane == 0U) {
                unsigned short h = (unsigned short)payload[payload_base] |
                    ((unsigned short)payload[payload_base + 1ULL] << 8);
                d = q1_projection_f16_to_f32(h);
            }
            unsigned int sign_word = 0U;
            if (lane < 4U) {
                unsigned long long sign_base =
                    payload_base + 2ULL + (unsigned long long)lane * 4ULL;
                sign_word =
                    (unsigned int)payload[sign_base] |
                    ((unsigned int)payload[sign_base + 1ULL] << 8) |
                    ((unsigned int)payload[sign_base + 2ULL] << 16) |
                    ((unsigned int)payload[sign_base + 3ULL] << 24);
            }
            d = __shfl_sync(0xFFFFFFFFU, d, 0);
            unsigned long long x_group_base = group << 7;
#pragma unroll
            for (unsigned int word = 0U; word < 4U; ++word) {
                unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
                float xv = x[x_group_base + (unsigned long long)(word << 5) + lane];
                float weight = ((signs >> lane) & 1U) == 0U ? -d : d;
                acc += xv * weight;
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        }
        if (lane == 0U && !isfinite(acc)) atomicAdd(nonfinite_count, 1ULL);
    }

    if (lane == 0U) {
        warp_vals[warp] = acc;
        warp_idxs[warp] = row < vocab ? row : 18446744073709551615ULL;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float best = -3.4028234663852886e38f;
        float second = -3.4028234663852886e38f;
        unsigned long long best_index = 18446744073709551615ULL;
        unsigned long long second_index = 18446744073709551615ULL;
        for (unsigned int w = 0U; w < warps_per_block; ++w) {
            q1_output_head_top2_update(
                warp_vals[w], warp_idxs[w], &best, &best_index, &second, &second_index);
        }
        unsigned long long base = (unsigned long long)blockIdx.x * k_eff;
        stage_vals[base] = best;
        stage_idxs[base] = best_index == 18446744073709551615ULL ? -1LL : (long long)best_index;
        if (k_eff == 2ULL) {
            stage_vals[base + 1ULL] = second;
            stage_idxs[base + 1ULL] =
                second_index == 18446744073709551615ULL ? -1LL : (long long)second_index;
        }
    }
}

// Use the existing Q8 activation contract to identify the two most likely
// vocabulary rows. A subsequent exact F32 repair kernel recomputes and orders
// those rows before they become observable output.
__device__ __forceinline__ float q1_q8_dot_head_5120(
    const signed char* x, const float* scales, const unsigned char* payload, unsigned long long row
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned char* base = payload + row * 720ULL;
    float sum = 0.0f;
#pragma unroll 4
    for (int g = 0; g < 40; ++g) {
        const unsigned char* w = base + g * 18;
        const float d = q1_q8_block_scale(w);
        const int signs = q1_q8_expand4(w[2 + (lane >> 1)] >> ((lane & 1) * 4));
        const int a = reinterpret_cast<const int*>(x)[g * 32 + lane];
        int dot;
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(signs), "r"(a), "r"(0));
        sum += (float)dot * d * scales[g * 4 + (lane >> 3)];
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffffU, sum, k);
    return sum;
}

template<bool FixedHead>
__device__ __forceinline__ void q1_output_head_top2_stage_q8_impl(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ stage_vals,
    long long* __restrict__ stage_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long vocab,
    unsigned long long cols,
    unsigned long long k_eff
) {
    __shared__ float warp_vals[32];
    __shared__ unsigned long long warp_idxs[32];
    if ((blockDim.x & 31U) != 0U || blockDim.x > 1024U ||
        (cols & 127ULL) != 0ULL || cols == 0ULL || vocab == 0ULL ||
        k_eff == 0ULL || k_eff > 2ULL) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;

    float value = -3.4028234663852886e38f;
    if (row < vocab) {
        value = FixedHead && cols == 5120ULL
            ? q1_q8_dot_head_5120(x, scales, payload, row)
            : q1_q8_dot(x, scales, payload, row, cols);
        if (lane == 0U && !isfinite(value)) atomicAdd(nonfinite_count, 1ULL);
    }

    if (lane == 0U) {
        warp_vals[warp] = value;
        warp_idxs[warp] = row < vocab ? row : 18446744073709551615ULL;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float best = -3.4028234663852886e38f;
        float second = -3.4028234663852886e38f;
        unsigned long long best_index = 18446744073709551615ULL;
        unsigned long long second_index = 18446744073709551615ULL;
        for (unsigned int w = 0U; w < warps_per_block; ++w) {
            q1_output_head_top2_update(
                warp_vals[w], warp_idxs[w], &best, &best_index, &second, &second_index);
        }
        unsigned long long base = (unsigned long long)blockIdx.x * k_eff;
        stage_vals[base] = best;
        stage_idxs[base] = best_index == 18446744073709551615ULL ? -1LL : (long long)best_index;
        if (k_eff == 2ULL) {
            stage_vals[base + 1ULL] = second;
            stage_idxs[base + 1ULL] =
                second_index == 18446744073709551615ULL ? -1LL : (long long)second_index;
        }
    }
}

extern "C" __global__ void q1_output_head_top2_stage_q8(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ stage_vals,
    long long* __restrict__ stage_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long vocab,
    unsigned long long cols,
    unsigned long long k_eff
) {
    q1_output_head_top2_stage_q8_impl<false>(
        x, scales, payload, stage_vals, stage_idxs, nonfinite_count, vocab, cols, k_eff);
}

extern "C" __global__ void q1_output_head_top2_stage_q8_packed(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ stage_vals,
    long long* __restrict__ stage_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long vocab,
    unsigned long long cols,
    unsigned long long k_eff
) {
    q1_output_head_top2_stage_q8_impl<true>(
        x, scales, payload, stage_vals, stage_idxs, nonfinite_count, vocab, cols, k_eff);
}

// Four vocabulary rows share one activation load. Keep the original per-row
// dot and reduction order and the 32-row stage boundary for exact repair.
extern "C" __global__ void q1_output_head_top2_stage_q8_quad(
    const signed char* __restrict__ x,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ stage_vals,
    long long* __restrict__ stage_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long vocab,
    unsigned long long cols,
    unsigned long long k_eff
) {
    constexpr int Rows = 4;
    if (blockDim.x != 256U || cols != 5120ULL ||
        (vocab & 31ULL) != 0ULL || vocab == 0ULL || k_eff == 0ULL || k_eff > 2ULL) return;
    __shared__ float values[32];
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int local = (threadIdx.x >> 5) * Rows;
    const unsigned long long base = (unsigned long long)blockIdx.x * 32ULL;
    if (base >= vocab) return;
    const unsigned long long row = base + local;
    const unsigned char* w = payload + row * 720ULL;
    float sums[Rows] = {};
#pragma unroll 4
    for (int g = 0; g < 40; ++g) {
        const int a = reinterpret_cast<const int*>(x)[g * 32 + lane];
        const float scale = scales[g * 4 + (lane >> 3)];
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const unsigned char* b = w + j * 720 + g * 18;
            const float d = q1_q8_block_scale(b);
            const int signs = q1_q8_expand4(b[2 + (lane >> 1)] >> ((lane & 1) * 4));
            int dot;
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot) : "r"(signs), "r"(a), "r"(0));
            sums[j] += (float)dot * d * scale;
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
#pragma unroll
        for (int k = 16; k; k >>= 1) sums[j] += __shfl_down_sync(0xffffffffU, sums[j], k);
        if (lane == 0U) {
            if (!isfinite(sums[j])) atomicAdd(nonfinite_count, 1ULL);
            values[local + j] = sums[j];
        }
    }
    __syncthreads();
    if (threadIdx.x < 32U) {
        const float v = values[lane];
        // Election by first set bit preserves the lowest-index tie break.
        // NaN and -infinity cannot beat the serial sentinel either.
        bool valid = v >= -3.4028234663852886e38f;
        const unsigned long long start = (unsigned long long)blockIdx.x * k_eff;
        for (unsigned int i = 0; i < k_eff; ++i) {
            float maximum = valid ? v : -3.4028234663852886e38f;
#pragma unroll
            for (int k = 16; k; k >>= 1)
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, k));
            const unsigned int winner = __ffs(__ballot_sync(0xffffffffU, valid && v == maximum)) - 1;
            if (winner == lane) {
                stage_vals[start + i] = v;
                stage_idxs[start + i] = (long long)(base + lane);
                valid = false;
            } else if (winner == 0xffffffffU && lane == 0U) {
                stage_vals[start + i] = -3.4028234663852886e38f;
                stage_idxs[start + i] = -1LL;
            }
        }
    }
}

extern "C" __global__ void q1_output_head_top2_finalize_f32(
    const float* __restrict__ stage_vals,
    const long long* __restrict__ stage_idxs,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long candidate_count,
    unsigned long long k_eff
) {
    __shared__ float best_vals[256];
    __shared__ float second_vals[256];
    __shared__ unsigned long long best_idxs[256];
    __shared__ unsigned long long second_idxs[256];
    if (candidate_count == 0ULL || k_eff == 0ULL || k_eff > 2ULL) return;

    unsigned int tid = threadIdx.x;
    float best = -3.4028234663852886e38f;
    float second = -3.4028234663852886e38f;
    unsigned long long best_index = 18446744073709551615ULL;
    unsigned long long second_index = 18446744073709551615ULL;
    for (unsigned long long col = (unsigned long long)tid;
         col < candidate_count;
         col += (unsigned long long)blockDim.x) {
        long long raw_index = stage_idxs[col];
        if (raw_index < 0LL) continue;
        q1_output_head_top2_update(
            stage_vals[col], (unsigned long long)raw_index,
            &best, &best_index, &second, &second_index);
    }

    best_vals[tid] = best;
    second_vals[tid] = second;
    best_idxs[tid] = best_index;
    second_idxs[tid] = second_index;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            q1_output_head_top2_update(
                best_vals[tid + stride], best_idxs[tid + stride],
                &best_vals[tid], &best_idxs[tid], &second_vals[tid], &second_idxs[tid]);
            q1_output_head_top2_update(
                second_vals[tid + stride], second_idxs[tid + stride],
                &best_vals[tid], &best_idxs[tid], &second_vals[tid], &second_idxs[tid]);
        }
        __syncthreads();
    }

    if (tid == 0U) {
        out_vals[0] = best_vals[0];
        out_idxs[0] = best_idxs[0] == 18446744073709551615ULL ? -1LL : (long long)best_idxs[0];
        if (k_eff == 2ULL) {
            out_vals[1] = second_vals[0];
            out_idxs[1] =
                second_idxs[0] == 18446744073709551615ULL ? -1LL : (long long)second_idxs[0];
        }
    }
}

// Reduce the approximate Q8 shortlist, then repair the selected rows with the
// exact F32 dot contract before publishing them. Keeping both operations in
// one CTA preserves the stable four-launch token-output lifecycle.
extern "C" __global__ void q1_output_head_top2_finalize_exact_repair_f32(
    const float* __restrict__ stage_vals,
    const long long* __restrict__ stage_idxs,
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long candidate_count,
    unsigned long long cols,
    unsigned long long k_eff
) {
    __shared__ float best_vals[256];
    __shared__ float second_vals[256];
    __shared__ unsigned long long best_idxs[256];
    __shared__ unsigned long long second_idxs[256];
    if (blockDim.x != 256U || candidate_count == 0ULL ||
        (cols & 127ULL) != 0ULL || cols == 0ULL ||
        k_eff == 0ULL || k_eff > 2ULL) return;

    unsigned int tid = threadIdx.x;
    float best = -3.4028234663852886e38f;
    float second = -3.4028234663852886e38f;
    unsigned long long best_index = 18446744073709551615ULL;
    unsigned long long second_index = 18446744073709551615ULL;
    for (unsigned long long col = (unsigned long long)tid;
         col < candidate_count;
         col += (unsigned long long)blockDim.x) {
        long long raw_index = stage_idxs[col];
        if (raw_index < 0LL) continue;
        q1_output_head_top2_update(
            stage_vals[col], (unsigned long long)raw_index,
            &best, &best_index, &second, &second_index);
    }

    best_vals[tid] = best;
    second_vals[tid] = second;
    best_idxs[tid] = best_index;
    second_idxs[tid] = second_index;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            q1_output_head_top2_update(
                best_vals[tid + stride], best_idxs[tid + stride],
                &best_vals[tid], &best_idxs[tid], &second_vals[tid], &second_idxs[tid]);
            q1_output_head_top2_update(
                second_vals[tid + stride], second_idxs[tid + stride],
                &best_vals[tid], &best_idxs[tid], &second_vals[tid], &second_idxs[tid]);
        }
        __syncthreads();
    }

    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5;
    unsigned long long row = 18446744073709551615ULL;
    if (warp == 0U) row = best_idxs[0];
    if (warp == 1U && k_eff == 2ULL) row = second_idxs[0];
    float acc = -3.4028234663852886e38f;
    if (warp < k_eff && row != 18446744073709551615ULL) {
        unsigned long long groups = cols >> 7;
        unsigned long long payload_row_base = row * groups * 18ULL;
        acc = 0.0f;
        for (unsigned long long group = 0ULL; group < groups; ++group) {
            unsigned long long payload_base = payload_row_base + group * 18ULL;
            float d = 0.0f;
            if (lane == 0U) {
                unsigned short h = (unsigned short)payload[payload_base] |
                    ((unsigned short)payload[payload_base + 1ULL] << 8);
                d = q1_projection_f16_to_f32(h);
            }
            unsigned int sign_word = 0U;
            if (lane < 4U) {
                unsigned long long sign_base =
                    payload_base + 2ULL + (unsigned long long)lane * 4ULL;
                sign_word =
                    (unsigned int)payload[sign_base] |
                    ((unsigned int)payload[sign_base + 1ULL] << 8) |
                    ((unsigned int)payload[sign_base + 2ULL] << 16) |
                    ((unsigned int)payload[sign_base + 3ULL] << 24);
            }
            d = __shfl_sync(0xFFFFFFFFU, d, 0);
            unsigned long long x_group_base = group << 7;
#pragma unroll
            for (unsigned int word = 0U; word < 4U; ++word) {
                unsigned int signs = __shfl_sync(0xFFFFFFFFU, sign_word, word);
                float xv = x[x_group_base + (unsigned long long)(word << 5) + lane];
                float weight = ((signs >> lane) & 1U) == 0U ? -d : d;
                acc += xv * weight;
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        }
    }
    if (lane == 0U && warp < k_eff) {
        best_vals[warp] = acc;
        best_idxs[warp] = row;
    }
    __syncthreads();

    if (tid == 0U) {
        best = -3.4028234663852886e38f;
        second = -3.4028234663852886e38f;
        best_index = 18446744073709551615ULL;
        second_index = 18446744073709551615ULL;
        for (unsigned int candidate = 0U; candidate < k_eff; ++candidate) {
            q1_output_head_top2_update(
                best_vals[candidate], best_idxs[candidate],
                &best, &best_index, &second, &second_index);
        }
        out_vals[0] = best;
        out_idxs[0] = best_index == 18446744073709551615ULL ? -1LL : (long long)best_index;
        if (k_eff == 2ULL) {
            out_vals[1] = second;
            out_idxs[1] =
                second_index == 18446744073709551615ULL ? -1LL : (long long)second_index;
        }
    }
}
