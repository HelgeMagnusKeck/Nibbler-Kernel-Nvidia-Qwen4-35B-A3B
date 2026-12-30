// wht.cuh - the Walsh-Hadamard transform in front of an int8 rounding: a block of neighbouring values of a row goes
// through it before the largest one sets the block's scale, and the weight rows go through the same transform once at
// load. The product is the same (H H = L 1), but a single large value is spread over its whole block, so far fewer
// scales are needed for the same error.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::kern::wht {

// 2^LANES lanes of a warp (from a lane that is a multiple of it), N values per lane: v = H v, not normalized (the
// values grow by up to 2^LANES N, their energy by exactly that). The bits depend on this order of the steps.
template <int LANES, int N>
__device__ __forceinline__ void transform(float (&v)[N], int lane) {
#pragma unroll
    for (int s = 1; s < N; s <<= 1)
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (!(i & s)) {
                const float a = v[i], b = v[i + s];
                v[i] = __fadd_rn(a, b), v[i + s] = __fsub_rn(a, b);
            }
#pragma unroll
    for (int l = 0; l < LANES; ++l) {
        const float sg = lane >> l & 1 ? -1.f : 1.f;
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = __fmaf_rn(v[i], sg, __shfl_xor_sync(0xffffffffu, v[i], 1 << l));
    }
}

// The code step of a row (k8r.h) from its largest transformed value: 127 steps reach it; 0 for a row of zeros.
__device__ __forceinline__ float row_scale(float amax) { return __fdiv_rn(amax, 127.0f); }
__device__ __forceinline__ float row_inverse(float amax) { return amax > 0.f ? __fdiv_rn(127.0f, amax) : 0.f; }
// The code byte of a transformed value (two's complement). The product can end a hair above 127.
__device__ __forceinline__ uint32_t row_code(float v, float inv) {
    return static_cast<uint32_t>(max(-127, min(127, __float2int_rn(__fmul_rn(v, inv))))) & 0xffu;
}
// Eight bf16 values (F16: f16), four packed pairs
template <bool F16 = false>
__device__ __forceinline__ void values8(const uint4& w, float (&v)[8]) {
    const uint32_t p[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (F16) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p[i]));
            v[2 * i] = f.x, v[2 * i + 1] = f.y;
        } else {
            v[2 * i] = __uint_as_float(p[i] << 16), v[2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
        }
    }
}
// A lane's eight of a warp's 256 values -> transformed; the largest of the eight
__device__ __forceinline__ float spread8(float (&v)[8], int lane) {
    transform<5>(v, lane);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
    return a;
}
template <bool F16 = false>
__device__ __forceinline__ float load8(const uint4& w, int lane, float (&v)[8]) {
    values8<F16>(w, v);
    return spread8(v, lane);
}
// A block's part of a row's f32 product with a bf16 row (k8r.h RowDot): a lane's eight in order, then the lanes as a tree.
// The parts of the row's blocks are added in order.
__device__ __forceinline__ float warp_dot(const float (&v)[8], const uint4& w) {
    float r[8], s = 0.f;
    values8(w, r);
#pragma unroll
    for (int i = 0; i < 8; ++i) s = __fmaf_rn(v[i], r[i], s);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
}
__device__ __forceinline__ float warp_max(float a) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}
__device__ __forceinline__ uint2 codes8(const float (&v)[8], float inv) {
    uint32_t c[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i >> 2] |= row_code(v[i], inv) << (8 * (i & 3));
    return make_uint2(c[0], c[1]);
}

// Fixed signs in front of a 128-value block: rows whose values share an offset would otherwise put all of it into one
// value of the block.
constexpr uint64_t kSigns0 = 0x4DE0B31D9B2A57C6ull, kSigns1 = 0x36D94E8AC1786AF5ull;
__host__ __device__ __forceinline__ bool negative(int k) { return (k & 64 ? kSigns1 : kSigns0) >> (k & 63) & 1; }

}  // namespace fp4::kern::wht
