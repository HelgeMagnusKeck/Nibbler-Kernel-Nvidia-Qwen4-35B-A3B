// k8r.h - prompt products of int8 weights and int8 rows with ONE scale per row. Both sides go through the transform of
// wht.cuh first: it spreads a row's large values over their blocks of 256, so a single scale loses less than one per 32
// values does without it (k8.h, dense_a8). A sum over all of K then stays in the tensor cores' int32 accumulators:
// nothing is scaled on the way, and every tile, row count and order gives a row the same bits.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "kern/prod/k8.h"
#include "kern/prod/prod.h"

namespace fp4::kern {

// The matrix is a K8Matrix with `rot` = 256: M * K signed code bytes of the transformed rows in K8's fragment order
// (k8_offset), then a f32 scale per row, the transform's factor 1 / 256 in it.
// y[n][r] = (float(sum_k w[r][k] q[n][k]) xs[n]) scale[r]; K <= 4,096, so a sum stays below 2^27.

// Load time: BF16 [M][K] row-major -> codes and row scales (k8_bytes(M, K) in all). They must not overlap `bf16`. K = 2,048.
// One CTA per row; stream order, no PDL. turned (% 64 == 0, as M - turned): K8Matrix::turned, for a product with byte
// outputs from that row on (Y8).
cudaError_t k8r_quantize(const uint16_t* bf16, int M, int K, uint8_t* w8, float* scale, cudaStream_t stream, int turned = -1);

// The rows' f32 product with one bf16 row w[K] on the side, y[n * ld]: for an output that wants the values themselves and is
// not worth a pass of its own over the rows.
struct RowDot {
    const uint16_t* w = nullptr;
    float* y = nullptr;
    int ld = 1;
};
// Rows of K = 2,048 bf16 values (f16: of f16 values) -> codes [rows][ldq] in natural order and one scale per row xs[rows]:
// q = the transformed values over (largest / 127), rounded to nearest even. wht.cuh row_scale / row_code / warp_dot are the
// arithmetic, shared with the kernels that write the codes themselves.
cudaError_t k8r_rows(const uint16_t* x16, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap, const int* n_live,
                     cudaStream_t stream, bool pdl = true, bool f16 = false, const RowDot& dot = {});

// Outputs as bytes: those from row m.turned of the matrix on leave as one byte each, output m.turned + i of row n at
// p[n * ld + i], in groups of 64 (for a matrix turned at load: a lane then holds 8 neighbouring outputs of a row).
//  - Codes: value = (byte - 128) * step, bytes 1 .. 255. A group's step is a bf16 of the row, step[(i / 64) * ld_step + n]: at
//    most 2 % above the smallest that reaches the group's largest value; 0 where all values are below 1e-28 (their bytes: 128).
//  - Gates, i >= gates (% 64 == 0): outputs that are read through a sigmoid alone leave as that sigmoid, u8 in steps of 1 / 255.
//    Their steps are not written.
struct Y8 {
    uint8_t* p = nullptr;       // 16-byte aligned, ld % 16 == 0
    int ld = 0;
    uint16_t* step = nullptr;   // [groups][ld_step >= ncap]
    int ld_step = 0;
    int gates = 0;
};
inline constexpr int kY8Group = 64;

// The product of up to ncap rows (live count from n_live). q and m.w 16-byte aligned, ldq % 16 == 0. y16 as in k8.h, f16 only.
// A turned matrix wants y8 (then no y16): the outputs in front of m.turned are f32 in y.
cudaError_t k8r_prod(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                     const int* n_live, cudaStream_t stream, bool pdl = true, const Y16& y16 = {}, const Y8& y8 = {});

// The same product of a gated unit's gate and up rows, interleaved by 8 (rows 16 i + g and 16 i + 8 + g are gate and up of
// output 8 i + g; moe.h moe_interleave_gate_up), with the unit's end in the epilogue: h[n][o] = bf16(silu(gate) up),
// M / 2 values per row, silu by ptx.cuh silu_fast. The matrix may go on with rows of another product on the same input: with
// `more` the unit has more.from rows (% 16 == 0) and the others give more.y[n][r - more.from] in f32.
struct MoreRows {
    float* y = nullptr;
    int ld = 0, from = 0;
};
cudaError_t k8r_gated(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, uint16_t* h, int ldh, int ncap,
                      const int* n_live, cudaStream_t stream, bool pdl = true, const MoreRows& more = {});

}  // namespace fp4::kern
