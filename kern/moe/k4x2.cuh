// k4x2.cuh - the arithmetic of the routed experts' activations as NVFP4 terms (moe.h MoeLayer::a4) as device functions,
// so a kernel that makes x's f16 rows can write their k4x2 rows itself with the bits of moe_a4_rows.
#pragma once

#include "kern/moe/moe.h"
#include "kern/prod/ptx.cuh"

#include <cuda_fp16.h>

namespace fp4::kern::k4x2 {

__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {   // RN, satfinite; lo -> low byte
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
    return d;
}
// Four f32 to E2M1 codes in nibbles 0..3 (a0, a1, b0, b1), RN, satfinite.
__device__ __forceinline__ uint32_t e2m1x4(float a0, float a1, float b0, float b1) {
    uint32_t d;
    asm("{ .reg .b8 x, y; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 x, %2, %1; cvt.rn.satfinite.e2m1x2.f32 y, %4, %3; "
        "mov.b16 h, {x, y}; cvt.u32.u16 %0, h; }"
        : "=r"(d)
        : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
    return d;
}
// silu(z) = z / (1 + e^-z) without the branch of an IEEE division. Its bits for every finite z >= -69 but -0, which no sum that
// started at 0 gives; below, where |silu(z)| < 2^-90, another such number of the same sign: rounded to f16, h = silu(g) u is the
// same zero with both (kern_moe_tests silu)
__device__ __forceinline__ float silu_fast(float z) {
    z = fmaxf(z, -69.f);
    const float d = 1.0f + expf(-z);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    const float q = __fmul_rn(z, r);
    return __fmaf_rn(r, __fmaf_rn(-d, q, z), q);
}
// r6 = RN(1 / (6 s)) of a unit s (the layer's input_scale)
__host__ __device__ __forceinline__ float sixth(float s) { return 1.0f / (6.0f * s); }
// The block scale of largest magnitude m: its E4M3 byte, q = k s and inv = RN(1 / q).
__device__ __forceinline__ uint32_t k4_scale(float m, float s, float r6, float& q, float& inv) {
    const uint32_t kb = e4m3x2_from_f32(__fmul_rn(m, r6), 0.f) & 0xffu;
    q = __fmul_rn(__half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(kb) & 0xffffu))), s);
    inv = q > 0.f ? __frcp_rn(q) : 0.f;
    return kb;
}
// v0, v1 -= the values of code byte c (low nibble v0) times q.
__device__ __forceinline__ void k4_residual(uint32_t c, float q, float& v0, float& v1) {
    const uint32_t d = ptx::e2m1x2_to_f16x2(c);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&d));
    v0 = __fmaf_rn(-f.x, q, v0);
    v1 = __fmaf_rn(-f.y, q, v1);
}
// The codes of 8 values under inv, value i in nibble i
__device__ __forceinline__ uint32_t codes8(const float (&v)[8], float inv) {
    return e2m1x4(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv), __fmul_rn(v[2], inv), __fmul_rn(v[3], inv)) |
           e2m1x4(__fmul_rn(v[4], inv), __fmul_rn(v[5], inv), __fmul_rn(v[6], inv), __fmul_rn(v[7], inv)) << 16;
}
// One row of x with both terms (moe_a4_row_bytes(kMoeHidden) bytes at `row`), by 8 whole warps: thread i holds the values
// 8 i .. 8 i + 7 in v (step i / 8; a 16-value block is lanes i, i ^ 1). s: the unit, r6 = sixth(s). v is used up.
__device__ __forceinline__ void store_row(float (&v)[8], int i, uint8_t* row, float s, float r6) {
    const int st = i >> 3, j = i & 7, base = i & 24;   // base: the first lane of the step's 8
    uint32_t c[2], kw[2];
#pragma unroll
    for (int term = 0; term < 2; ++term) {
        float a = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) a = fmaxf(a, fabsf(v[p]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        float q, inv;
        const uint32_t kb = k4_scale(a, s, r6, q, inv);
        c[term] = codes8(v, inv);
        if (term == 0)
#pragma unroll
            for (int p = 0; p < 4; ++p) k4_residual(c[0] >> (8 * p), q, v[2 * p], v[2 * p + 1]);
        kw[term] = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) kw[term] |= __shfl_sync(0xffffffffu, kb, base + 2 * b) << (8 * b);   // block b: lane base + 2 b
    }
    // 16 bytes at 64 st + 16 (j & 3): term 0's words of lanes j and j + 4, then term 1's
    const uint32_t c0 = __shfl_xor_sync(0xffffffffu, c[0], 4), c1 = __shfl_xor_sync(0xffffffffu, c[1], 4);
    if (j < 4) *reinterpret_cast<uint4*>(row + 64 * st + 16 * j) = make_uint4(c[0], c0, c[1], c1);
    if (j == 0) *reinterpret_cast<uint2*>(row + kMoeHidden + 8 * st) = make_uint2(kw[0], kw[1]);
}

}  // namespace fp4::kern::k4x2
