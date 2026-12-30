// mx8.h - MXFP8 for the dense prompt products: E4M3 values with a power-of-two scale per 32 values along K, the operand
// format of the block-scaled 8-bit mma. Here: that form emulated in bf16, for the quality measurement of tests/gate
// (scoring a text only, QWEN4_GATE_DFAKE).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::kern {

// Emulated activation forms. kFakeI8G: int8 with p = the smallest 2^e >= amax / 127 per 32 values (the
// arithmetic of prod8g, here as values: the control of the emulation path). kFakeMx8: E4M3 (RN, satfinite) of v / p
// with p = the smallest 2^e >= amax / 448 per 32 values (no value saturates), times p.
inline constexpr int kFakeNone = 0, kFakeI8G = 1, kFakeMx8 = 2, kFakeCopy = 3;   // kFakeCopy: out = in (a check)

// out[n][k] = bf16 of in[n][k] (bf16 rows) in form `form`, for n < min(ncap, *n_live) (n_live may be nullptr);
// K % 256 == 0, K <= 8,192; out may equal in. Every value is exact in bf16 (at most 8 significant bits, a power-of-two
// scale). No PDL (a plain launch in stream order).
cudaError_t mx8_fake_rows(int form, const uint16_t* in, int ldi, uint16_t* out, int ldo, int K, int ncap,
                          const int* n_live, cudaStream_t stream);

// In place, a bf16 matrix [M][K] (K contiguous, K % 32 == 0): each 32 values along K become p E4M3(w / p), p the
// smallest 2^e >= amax / 448 (0 for an all-zero group): the values an MXFP8 weight copy holds.
cudaError_t mx8_fake_weights(uint16_t* w, int M, int K, cudaStream_t stream);

}   // namespace fp4::kern
