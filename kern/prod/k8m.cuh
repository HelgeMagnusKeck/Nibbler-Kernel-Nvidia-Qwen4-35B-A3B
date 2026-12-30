// k8m.cuh - the arithmetic of int8 rows with a whole-number step per 64 values (k8m.h) as device functions: a kernel that
// makes a product's input rows writes the codes and steps itself, with the bits of the row pass (k8m_rows).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "kern/prod/k8m.h"

namespace fp4::kern::k8m {

// The step of a group in units, from the largest |value| of its 64 bf16 values: the smallest whole number whose 127-fold
// reaches it, at least 1 (a group of zeros). per = 1 / (127 unit).
__device__ __forceinline__ uint32_t step(float amax, float per) {
    uint32_t m;
    asm("cvt.rpi.u32.f32 %0, %1;" : "=r"(m) : "f"(__fmul_rn(amax, per)));
    return max(1u, m);
}
// What a value is multiplied with to become a code: 1 / (m unit). The approximate reciprocal and one step on it give 1 / m
// correctly rounded for every m a step can be (tests/gate/k8_tests.cu goes through them all) without the division's branch;
// the unit is a power of two, so the second factor is exact.
__device__ __forceinline__ float inverse(uint32_t m, float per_unit) {
    const float f = static_cast<float>(m);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(f));
    return __fmul_rn(__fmaf_rn(r, __fmaf_rn(-f, r, 1.f), r), per_unit);
}
__device__ __forceinline__ uint16_t step16(uint32_t m) { return static_cast<uint16_t>(min(m, 65535u)); }

// Four bf16 values (two packed pairs, k ascending) -> their code bytes, k ascending. 1.5 * 2^23 added in one rounding leaves
// the nearest whole number (ties to even) in the low byte; |v| <= 127 steps by the choice of m, so nothing is clamped.
__device__ __forceinline__ uint32_t codes4(uint32_t w0, uint32_t w1, float inv) {
    auto code = [&](uint32_t bits) { return __float_as_uint(__fmaf_rn(__uint_as_float(bits), inv, 12582912.f)); };
    const uint32_t a = __byte_perm(code(w0 << 16), code(w0 & 0xffff0000u), 0x0040u);
    const uint32_t b = __byte_perm(code(w1 << 16), code(w1 & 0xffff0000u), 0x0040u);
    return __byte_perm(a, b, 0x5410u);
}
__device__ __forceinline__ float amax4(uint32_t w0, uint32_t w1) {
    auto mag = [](uint32_t bits) { return __uint_as_float(bits & 0x7fff0000u); };
    return fmaxf(fmaxf(mag(w0 << 16), mag(w0)), fmaxf(mag(w1 << 16), mag(w1)));
}

// The same for two groups at once: without their signs bf16 values are in the order of their bits as whole numbers, so two
// groups' largest share a word, and each shuffle and maximum on the way to a group's whole serves both.
__device__ __forceinline__ uint32_t max2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t amax4x2(const uint32_t (&x)[2], const uint32_t (&y)[2]) {   // group x below, y above
    constexpr uint32_t kMag = 0x7fff7fffu;
    const uint32_t a = max2(x[0] & kMag, x[1] & kMag), b = max2(y[0] & kMag, y[1] & kMag);
    return max2(__byte_perm(a, b, 0x5410u), __byte_perm(a, b, 0x7632u));
}
__device__ __forceinline__ float half(uint32_t a, bool upper) { return __uint_as_float(upper ? a & 0xffff0000u : a << 16); }

}  // namespace fp4::kern::k8m
