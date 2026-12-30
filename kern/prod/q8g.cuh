// q8g.cuh - the arithmetic of dense_a8's int8 groups (k8.h prod8g_quantize: a power-of-two scale per 32 values,
// codes in group order) as device functions, so a kernel that makes a W8A8 product's input rows can write the codes
// and scales itself with the quantization pass's bits.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::kern::q8g {

// smallest 2^e >= v (v > 0), as mx8.cu's pow2_up
__device__ __forceinline__ float pow2_at_least(float v) {
    const uint32_t b = __float_as_uint(v);
    if (b >= 0x00800000u && b < 0x7f000000u)   // normal, 2^e below 2^127: the next exponent unless a power of two
        return b & 0x007fffffu ? __uint_as_float((b & 0x7f800000u) + 0x00800000u) : v;
    int ex;
    const float f = frexpf(v, &ex);   // v = f 2^ex, f in [0.5, 1)
    return ldexpf(1.f, f == 0.5f ? ex - 1 : ex);
}

// A group's scale p from the largest |value| of its 32 bf16 values: 0 for an all-zero group
__device__ __forceinline__ float scale(float amax) { return amax > 0.f ? pow2_at_least(__fdiv_rn(amax, 127.0f)) : 0.f; }

// The codes of one group under p: f / p = f (1 / p), the same rounding of the same exact quotient (1 / p is a power
// of two, exact while p is normal), a multiplication per value; p = 0 or subnormal (amax < 2^-119) divides.
struct Coder {
    float p, inv;
    bool mul;
    __device__ __forceinline__ explicit Coder(float p_) : p(p_), inv(0.f), mul(p_ >= 1.17549435e-38f) {
        if (mul) inv = __frcp_rn(p_);
    }
    // f: a bf16 value (as f32); the excess-free code byte (two's complement, clamped to +-127)
    __device__ __forceinline__ uint32_t operator()(float f) const {
        const float q = mul ? __fmul_rn(f, inv) : p > 0.f ? __fdiv_rn(f, p) : 0.f;
        return static_cast<uint32_t>(max(-127, min(127, __float2int_rn(q)))) & 0xffu;
    }
};

// Byte offset of value k of a row in group order: within a 64-value step byte 16 t + 8 i + b holds value 32 i + 8 t
// + b, so an mma lane's 16 bytes are its 8 values of both groups.
__host__ __device__ __forceinline__ constexpr int byte_of(int k) {
    return (k & ~63) + 16 * ((k >> 3) & 3) + 8 * ((k >> 5) & 1) + (k & 7);
}

// The two bf16 values of a packed pair (low half = lower index) as f32, exactly
__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Four bf16 values (two packed pairs, k ascending) -> their four code bytes in one word, k ascending
__device__ __forceinline__ uint32_t codes4(const Coder& c, uint32_t w0, uint32_t w1) {
    return c(lo16(w0)) | c(hi16(w0)) << 8 | c(lo16(w1)) << 16 | c(hi16(w1)) << 24;
}
__device__ __forceinline__ float amax4(uint32_t w0, uint32_t w1) {
    return fmaxf(fmaxf(fabsf(lo16(w0)), fabsf(hi16(w0))), fmaxf(fabsf(lo16(w1)), fabsf(hi16(w1))));
}

// scale and Coder of one group in one, the same bits without a division: p from the exponent of amax (a bf16 value, so
// one step of its last place carries exactly when amax > 127 2^e), 1 / p from p's exponent, a code as the low byte of
// 1.5 x 2^23 + f / p (rounded to nearest even, |f / p| <= 127). Below 2^-119 the long way.
struct Coder8 {
    float p, inv;
    bool fast;
    __device__ __forceinline__ explicit Coder8(float amax) {
        const uint32_t b = __float_as_uint(amax), e = (b + 0x00010000u) & 0x7f800000u;
        const uint32_t pb = b ? e - (6u << 23) : 0u;
        p = __uint_as_float(pb), inv = __uint_as_float(0x7f000000u - pb), fast = !b || b >= 0x04000000u;
        if (!fast) p = scale(amax);
    }
    __device__ __forceinline__ uint32_t codes4(uint32_t w0, uint32_t w1) const {
        if (!fast) return q8g::codes4(Coder(p), w0, w1);
        auto c = [&](float f) { return __float_as_uint(__fmaf_rn(f, inv, 12582912.f)); };
        return __byte_perm(__byte_perm(c(lo16(w0)), c(hi16(w0)), 0x0040u), __byte_perm(c(lo16(w1)), c(hi16(w1)), 0x0040u), 0x5410u);
    }
};

}  // namespace fp4::kern::q8g
