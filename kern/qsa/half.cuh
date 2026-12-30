// half.cuh - int8 codes as f16 pairs, for attention on the kv8 cells (kv8: qsa.h).
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace fp4::qsa::half {

// A stored byte b = code + 128 beside the constant byte 0x64 is the f16 number 1024 + b. So one PRMT makes an exact pair
// of two codes, and one HFMA2 with s = 2^e and c = -1152 s the pair of their values code x 2^e. That is exact while
// f16 holds 2^e and 1152 x 2^e, e = -24 .. 5; a smaller e gives 0 (values below 2^-18).
constexpr uint32_t kSelLo = 0x4140u, kSelHi = 0x4342u;   // the lower, the upper two bytes of a word, each below a byte of M
__device__ __forceinline__ __half2 as_half2(uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ uint32_t bits_of(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ uint32_t pair_of(float lo, float hi) { return bits_of(__floats2half2_rn(lo, hi)); }
__device__ __forceinline__ uint32_t zero_of(uint32_t s) { return bits_of(__hmul2(as_half2(s), as_half2(0xE480E480u))); }   // -1152 s
__device__ __forceinline__ uint32_t code_pair(uint32_t w, uint32_t sel, uint32_t M, uint32_t s, uint32_t c) {
    return bits_of(__hfma2(as_half2(__byte_perm(w, M, sel)), as_half2(s), as_half2(c)));
}
template <int H>
__device__ __forceinline__ uint32_t both(uint32_t x) {   // half H of x twice: an operand modifier of HFMA2, no instruction
    uint32_t y;
    if (H) asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h}; }" : "=r"(y) : "r"(x));
    else asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l}; }" : "=r"(y) : "r"(x));
    return y;
}
__device__ __forceinline__ float exp2_of(uint32_t w, int k) {   // 2^e of the signed byte k of w
    return __uint_as_float((uint32_t)(((int)__byte_perm(w, 0u, 0x0444u | (uint32_t)k << 12) >> 1) + 0x3F800000));
}

}   // namespace fp4::qsa::half
