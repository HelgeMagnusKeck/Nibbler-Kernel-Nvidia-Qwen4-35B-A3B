// k8m.h - prompt products of int8 weights (K8, as they are) and int8 rows with a WHOLE-NUMBER step per 64 values. A group's
// step is m units, m a 16-bit whole number, the unit one power of two per matrix. So a sum over all of K stays a whole number:
// the 64 products of a group in the tensor cores' accumulators, times m, added up in 32 bits. Nothing is turned into a float
// before the end, and every tile, row count and order gives a row the same bits. A step that is not a power of two also
// follows the group's largest value closer: 64 values lose less than 32 do with powers of two (k8.h, dense_a8).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kern/prod/k8.h"
#include "kern/prod/prod.h"

namespace fp4::kern {

inline constexpr int kStepGroup = 64;   // values per step

// The unit of a matrix's steps and what the writers of its rows need of it.
struct StepUnit {
    float unit = 0.f;       // a power of two; 0: none
    float per = 0.f;        // 1 / (127 unit): the largest value of a group -> its step (k8m.cuh)
    float per_unit = 0.f;   // 1 / unit
    constexpr StepUnit() = default;
    constexpr explicit StepUnit(float u) : unit(u), per(static_cast<float>(1.0 / (127.0 * u))), per_unit(1.f / u) {}
};

// y[n][r] = float(sum_g m[g][n] sum_{k in g} w[r][k] q[n][k]) (unit scale[r]). Only the whole sum has to fit in 32 bits (the
// additions wrap around): |y[n][r]| < 2^31 unit scale[r], which is what the unit is chosen for.

// Rows of bf16 values -> codes [rows][ldq] in natural order and steps m[g][row] = qm[g ldm + row] (a group's steps of
// neighbouring rows lie together: a tile copies them in one piece). K = 2,048 or 4,096.
cudaError_t k8m_rows(const uint16_t* x16, int ldx, int K, const StepUnit& u, int8_t* q, int ldq, uint16_t* qm, int ldm, int ncap,
                     const int* n_live, cudaStream_t stream, bool pdl = true);

// The product of up to ncap rows (live count from n_live) with a K8 matrix. q, qm and m.w 16-byte aligned, ldq % 16 == 0,
// ldm % 8 == 0, K % 256 == 0, M % 16 == 0. `gate`: behind a row gate (prod.h RowGate). `y16`: every output rounded once to bf16
// instead of y (k8.h Y16::bf16 and its rules). shape (tests): 0 = by ncap, 1 = 256 weight rows x 128 rows per tile, 2 = 128 x 128.
cudaError_t k8m_prod(const K8Matrix& m, const int8_t* q, int ldq, const uint16_t* qm, int ldm, const StepUnit& u, float* y, int ldy,
                     int ncap, const int* n_live, cudaStream_t stream, bool pdl = true, const RowGate* gate = nullptr, const Y16& y16 = {},
                     int shape = 0);

// At load (both wait for the stream; work: kUnitWork bytes of device memory):
// The finest unit with which no input row can overflow a matrix's sums, whatever the tokens are. That the rows are normed gives
// the limits: in every block of n (128 or 256) of their K values the sum of (x[k] / lim[k])^2 is at most 1. bound: the largest
// |sum_k w[r][k] x[k]| in the weights' codes over all r and such x.
cudaError_t k8m_unit(const K8Matrix& m, const std::vector<float>& lim, int n, void* work, cudaStream_t stream, StepUnit* u,
                     float* bound = nullptr);
// The largest |A diag(d) x| / |x| of a BF16 matrix A [256][d.size()], or up to 19 % more, never less.
cudaError_t k8m_gain(const uint16_t* a, const std::vector<float>& d, void* work, cudaStream_t stream, float* gain);
inline constexpr size_t kUnitWork = size_t{1} << 20;

}  // namespace fp4::kern
