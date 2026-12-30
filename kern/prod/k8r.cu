// k8r.cu - prompt products of int8 weights and int8 rows with one scale per row (k8r.h): the load-time conversion, the
// row quantizer and the tiles. A tile is 128 weight rows x 256 activation rows; one CTA per SM runs them one after the
// other, fed by TMA through a ring of three stages.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "gpu/chip.h"
#include "kern/prod/k8r.h"
#include "kern/prod/prod_core.cuh"
#include "kern/prod/ptx.cuh"
#include "kern/prod/tma.cuh"
#include "kern/prod/wht.cuh"

namespace fp4::kern {
namespace {

using namespace tma;
using gpu::kSMs;

constexpr int kBM = 128, kBN = 256;            // weight rows x activation rows of a tile
constexpr int kWN = 4;                         // warps side by side: 2 x 4, each 64 x 64
constexpr int kMI = 4, kNI = 8;                // a warp's m16 x n8 tiles
constexpr int kWarps = 8;
constexpr int kAB = kBM * 64, kBB = kBN * 64;  // a step's weight / row bytes: 64 values of K
constexpr int kStage = kAB + kBB;              // 24 KiB
constexpr int kST = 3;
constexpr int kSmem = kST * kStage + kST * 12 + 1024;   // + a barrier and a counter per stage, alignment to 1 KiB
static_assert(kSmem <= 101376, "a CTA's shared memory");

// D = A (16 x 32) B (32 x 8) + D in int32
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Counts up and starts again at 0 after `last`; the count before. (For a plain add ptxas gathers the warp's lanes first.)
__device__ __forceinline__ int count_to(uint32_t cnt, int last) {
    int r;
    asm volatile("atom.relaxed.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(r) : "r"(cnt), "r"(last) : "memory");
    return r;
}

struct Args {
    int M, K, ncap;
    const int* n_live;
    const float *wscale, *xscale;   // [M], [ncap]
    float* y;
    int ldy, mt, gm;
    Y16 o;
    Y8 b;
    int bfrom;   // K8Matrix::turned
};

// The 64 x 64 sums of a warp as bytes (k8r.h Y8); i0: its first output behind Args::bfrom. The matrix is turned, so a lane's
// eight sums of a column are outputs 8 g .. 8 g + 7 and leave in one store.
__device__ __forceinline__ uint32_t low_bytes(const float* f) {
    const uint32_t a = __byte_perm(__float_as_uint(f[0]), __float_as_uint(f[1]), 0x0040u);
    return __byte_perm(a, __byte_perm(__float_as_uint(f[2]), __float_as_uint(f[3]), 0x0040u), 0x5410u);
}
template <bool GATE>
__device__ __forceinline__ void store_bytes(const int (&cur)[kMI][kNI][4], const float (&sw)[kMI][2], const float (&sx)[kNI][2],
                                            const Y8& b, int i0, int g, int col, int n) {
    constexpr float kLow = 12582912.f;   // 1.5 * 2^23: a sum with it has the nearest whole number in its low bits
    uint8_t* p = b.p + static_cast<size_t>(col) * b.ld + i0 + 8 * g;
    uint16_t* st = b.step + static_cast<size_t>(i0 / kY8Group) * b.ld_step + col;
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        float v[2][8];
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int j = 0; j < 8; ++j) v[e][j] = __fmul_rn(__int2float_rn(cur[j >> 1][ni][e + 2 * (j & 1)]), sw[j >> 1][j & 1]);
        if constexpr (GATE) {   // 255 sigmoid(x) = 127.5 tanh(x / 2) + 127.5
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float half = __fmul_rn(0.5f, sx[ni][e]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float t;
                    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fmul_rn(v[e][j], half)));
                    v[e][j] = __fadd_rn(__fmaf_rn(127.5f, t, 127.5f), kLow);
                }
            }
        } else {
            // The largest of both columns' groups in one word: the upper halves of floats are in the order of the floats
            uint32_t top[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float am = fabsf(v[e][0]);
#pragma unroll
                for (int j = 1; j < 8; ++j) am = fmaxf(am, fabsf(v[e][j]));
                top[e] = __float_as_uint(am);
            }
            uint32_t w = __byte_perm(top[0], top[1], 0x7632u);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                const uint32_t x = __shfl_xor_sync(0xffffffffu, w, o);
                asm("max.u16x2 %0, %1, %2;" : "=r"(w) : "r"(w), "r"(x));
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float lim = __uint_as_float(((e ? w >> 16 : w & 0xffffu) + 1) << 16);   // just above the largest
                const float s = __fmul_rn(__fmul_rn(lim, sx[ni][e]), 1.f / 127);
                const bool on = s > 1e-30f;
                const uint32_t up = on ? (__float_as_uint(s) + 0xffffu) & 0xffff0000u : 0u;
                float r;
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__uint_as_float(up)));
                const float inv = on ? __fmul_rn(sx[ni][e], r) : 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) v[e][j] = __fmaf_rn(v[e][j], inv, kLow + 128);
                if (g == 0 && col + 8 * ni + e < n) st[8 * ni + e] = static_cast<uint16_t>(up >> 16);
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2 w = make_uint2(low_bytes(v[e]), low_bytes(v[e] + 4));
            if (col + 8 * ni + e < n) *reinterpret_cast<uint2*>(p + static_cast<size_t>(8 * ni + e) * b.ld) = w;
        }
    }
}

// Each warp keeps the sums of 64 x 64 values in registers over the whole of K. A stage = 64 values of K: the tile's weight
// codes as stored (fragment order: 8 blocks of 1 KiB, 128-byte swizzle) and its rows (64 bytes each, 64-byte swizzle),
// both read by ldmatrix without bank conflicts. The warp that leaves a stage last fetches the next step into it: no warp waits
// for a copy it does not need. The scales of a job come into registers before its first step, so they never hold up its end.
// OUT: kF16: the 16-row tiles from weight row o.from on store f16 (k8.h Y16). kGated: up to weight row o.from rows g and g + 8
// of a 16-row tile are a gate and its up value, so a lane holds both, and silu(gate) up is stored as bf16 (o.p, o.ld); the
// rows behind them are plain f32 outputs (y, ldy). kBytes: the 64-row blocks from weight row bfrom on store bytes (k8r.h Y8).
enum { kF32, kF16, kGated, kBytes };
template <int OUT>
__global__ void __launch_bounds__(kWarps * 32, 1)
    k8r_kernel(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB, const __grid_constant__ Args a) {
    ptx::pdl_trigger();
    extern __shared__ __align__(1024) uint8_t smraw[];
    const uint32_t base = (saddr(smraw) + 1023u) & ~1023u, bars = base + kST * kStage, cnts = bars + kST * 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / kWN, wn = warp % kWN, steps = a.K / 64;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kST; ++i) {
            mbar_init(bars + 8 * i, 1);
            asm volatile("st.shared.u32 [%0], 0;" ::"r"(cnts + 4 * i) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    ptx::pdl_wait();   // the rows, their scales and n_live come from the kernels before
    __syncthreads();
    const int n = a.n_live ? max(0, min(*a.n_live, a.ncap)) : a.ncap;
    const int nt = (n + kBN - 1) / kBN, jobs = a.mt * nt;
    const int bid = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    const int mine = bid < jobs ? (jobs - bid + grid - 1) / grid : 0;
    // Jobs in groups of gm weight tiles x all row tiles: the CTAs in flight share those weights in L2
    auto job_mn = [&](int jl, int& m0, int& n0) {
        const int i = bid + jl * grid, per = a.gm * nt, grp = i / per, rem = i % per, gs = min(a.gm, a.mt - grp * a.gm);
        m0 = (grp * a.gm + rem % gs) * kBM;
        n0 = (rem / gs) * kBN;
    };
    auto issue = [&](int slot, int ls, int m0, int n0) {
        const uint32_t fb = bars + 8 * slot, dst = base + slot * kStage;
        mbar_expect(fb, kStage);
        tma3(dst, &tA, 0, 8 * ls, m0 / 16, fb);
        tma2(dst + kAB, &tB, 64 * ls, n0, fb);
    };
    if (mine == 0) return;
    int m0, n0;
    job_mn(0, m0, n0);
    if (threadIdx.x == 0)
        for (int s = 0; s < kST; ++s) issue(s, s, m0, n0);   // K >= 256: at least four steps

    int cur[kMI][kNI][4];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0;
    // ldmatrix: a lane addresses row mr of matrix mj; both matrices' 16-byte pieces are where the swizzle puts them
    const int mj = lane >> 3, mr = lane & 7, xl = (mr >> 1) & 3;
    const uint32_t aoff = (wm * kMI) * 1024 + mr * 128, boff = kAB + ((wn * kNI + (mj >> 1)) * 8 + mr) * 64;
    int slot = 0;
    uint32_t parity = 0;
    for (int jl = 0; jl < mine; ++jl) {
        const int row = m0 + wm * kMI * 16 + g, col = n0 + wn * kNI * 8 + 2 * t;   // this lane's first row and column
        float sw[kMI][2], sx[kNI][2];
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int r = row + 16 * mi + 8 * e;
                sw[mi][e] = r < a.M ? a.wscale[r] : 0.f;
            }
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
            const int c = col + 8 * ni;
            const float2 v = c < n ? *reinterpret_cast<const float2*>(a.xscale + c) : make_float2(0.f, 0.f);
            sx[ni][0] = v.x, sx[ni][1] = v.y;
        }
        for (int ls = 0; ls < steps; ++ls) {
            mbar_wait(bars + 8 * slot, parity);
            const uint32_t As = base + slot * kStage;
            uint32_t bf[kNI][4];
#pragma unroll
            for (int ni = 0; ni < kNI; ni += 2)
#pragma unroll
                for (int i = 0; i < 2; ++i) {   // matrices 0, 1: 16-byte pieces 2 i, 2 i + 1 of n8 tile ni; 2, 3: of ni + 1
                    uint32_t r[4];
                    ldsm4(As + boff + ni * 512 + (((2 * i + (mj & 1)) ^ xl) * 16), r);
                    bf[ni][2 * i] = r[0], bf[ni][2 * i + 1] = r[1], bf[ni + 1][2 * i] = r[2], bf[ni + 1][2 * i + 1] = r[3];
                }
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi) {
                uint32_t af[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) ldsm4(As + aoff + mi * 1024 + (((4 * h + mj) ^ mr) * 16), af[h]);
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int ni = 0; ni < kNI; ++ni) mma_s8(cur[mi][ni], af[h], bf[ni][2 * h], bf[ni][2 * h + 1]);
            }
            __syncwarp();
            if (lane == 0 && count_to(cnts + 4 * slot, kWarps - 1) == kWarps - 1) {   // the last warp to leave the stage
                if (ls + kST < steps) issue(slot, ls + kST, m0, n0);
                else if (jl + 1 < mine) {
                    int m1, n1;
                    job_mn(jl + 1, m1, n1);
                    issue(slot, ls + kST - steps, m1, n1);
                }
            }
            if (++slot == kST) slot = 0, parity ^= 1;
        }
        if (const int i0 = row - g - a.bfrom; OUT == kBytes && i0 >= 0) {
            if (row < a.M) {
                if (i0 >= a.b.gates) store_bytes<true>(cur, sw, sx, a.b, i0, g, col, n);
                else store_bytes<false>(cur, sw, sx, a.b, i0, g, col, n);
            }
#pragma unroll
            for (int i = 0; i < kMI * kNI * 4; ++i) cur[i / (kNI * 4)][i / 4 % kNI][i % 4] = 0;
            if (jl + 1 < mine) job_mn(jl + 1, m0, n0);
            continue;
        }
        // The job's outputs. M % 16 == 0 and o.from % 16 == 0: a 16-row tile is whole or absent, and in one format, so the
        // branches are per 16-row tile and the stores only predicated.
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
            const int r = row + 16 * mi;
            float v[kNI][2][2];
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        v[ni][e][k] = __fmul_rn(__fmul_rn(__int2float_rn(cur[mi][ni][e + 2 * k]), sx[ni][e]), sw[mi][k]);
                        cur[mi][ni][e + 2 * k] = 0;
                    }
            if (r >= a.M) continue;
            if (OUT == kGated && r - g < a.o.from) {
                uint16_t* hr = a.o.p + static_cast<size_t>(col) * a.o.ld + (r + g) / 2;
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    const uint32_t w = ptx::pack_bf16(__fmul_rn(ptx::silu_fast(v[ni][0][0]), v[ni][0][1]),
                                                      __fmul_rn(ptx::silu_fast(v[ni][1][0]), v[ni][1][1]));
                    uint16_t* hc = hr + static_cast<size_t>(8 * ni) * a.o.ld;
                    if (col + 8 * ni < n) hc[0] = static_cast<uint16_t>(w & 0xffffu);
                    if (col + 8 * ni + 1 < n) hc[a.o.ld] = static_cast<uint16_t>(w >> 16);
                }
            } else if (OUT == kF16 && r - g >= a.o.from) {
                uint16_t* yr = a.o.p + static_cast<size_t>(col) * a.o.ld + (r - a.o.from);
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        uint32_t w;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(v[ni][e][1]), "f"(v[ni][e][0]));
                        uint16_t* yc = yr + static_cast<size_t>(8 * ni + e) * a.o.ld;
                        if (col + 8 * ni + e < n) yc[0] = static_cast<uint16_t>(w & 0xffffu), yc[8] = static_cast<uint16_t>(w >> 16);
                    }
            } else {
                float* yr = a.y + static_cast<size_t>(col) * a.ldy + (OUT == kGated ? r - a.o.from : r);
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float* yc = yr + static_cast<size_t>(8 * ni + e) * a.ldy;
                        if (col + 8 * ni + e < n) yc[0] = v[ni][e][0], yc[8] = v[ni][e][1];
                    }
            }
        }
        if (jl + 1 < mine) job_mn(jl + 1, m0, n0);
    }
}

// One warp per row: its 2,048 values in registers, transformed block by block, then the row's largest sets the scale.
constexpr int kRK = 2048, kRB = kRK / 256;
template <bool F16>
__global__ void __launch_bounds__(256) rows_kernel(const uint16_t* x, int ldx, int8_t* q, int ldq, float* xs, int ncap,
                                                   const int* n_live, const RowDot dot) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n) return;
    uint4 w[kRB];
#pragma unroll
    for (int b = 0; b < kRB; ++b)
        w[b] = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + b * 256 + lane * 8);
    float v[kRB][8], am = 0.f;
#pragma unroll
    for (int b = 0; b < kRB; ++b) wht::values8<F16>(w[b], v[b]);
    if (dot.w) {
        float s = 0.f;
#pragma unroll
        for (int b = 0; b < kRB; ++b)
            s = __fadd_rn(s, wht::warp_dot(v[b], *reinterpret_cast<const uint4*>(dot.w + b * 256 + lane * 8)));
        if (lane == 0) dot.y[static_cast<size_t>(row) * dot.ld] = s;
    }
#pragma unroll
    for (int b = 0; b < kRB; ++b) am = fmaxf(am, wht::spread8(v[b], lane));
    am = wht::warp_max(am);
    if (lane == 0) xs[row] = wht::row_scale(am);
    const float inv = wht::row_inverse(am);
#pragma unroll
    for (int b = 0; b < kRB; ++b)
        *reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * ldq + b * 256 + lane * 8) = wht::codes8(v[b], inv);
}

// One CTA per weight row, a warp per block of 256 values.
__global__ void __launch_bounds__(256) quantize_kernel(const uint16_t* src, int K, uint8_t* w8, float* scale, int turned) {
    __shared__ float red[8];
    const int from = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = warp * 256 + lane * 8;
    const int r = from < turned ? from : (from & ~63) | (from >> 3 & 7) | (from & 7) << 3;   // its place in the matrix
    float v[8];
    red[warp] = 0.f;
    const float a = wht::warp_max(wht::load8(*reinterpret_cast<const uint4*>(src + static_cast<size_t>(from) * K + c), lane, v));
    __syncwarp();
    if (lane == 0) red[warp] = a;
    __syncthreads();
    float am = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) am = fmaxf(am, red[i]);
    if (threadIdx.x == 0) scale[r] = __fmul_rn(wht::row_scale(am), 1.f / 256);
    const float inv = wht::row_inverse(am);
#pragma unroll
    for (int i = 0; i < 8; ++i) w8[k8_offset(r, c + i, K)] = static_cast<uint8_t>(wht::row_code(v[i], inv));
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

}  // namespace

cudaError_t k8r_quantize(const uint16_t* bf16, int M, int K, uint8_t* w8, float* scale, cudaStream_t stream, int turned) {
    if (!bf16 || !w8 || !scale || M <= 0 || M % 16 || K != kRK || !aligned16(bf16) ||
        (turned >= 0 && (turned % 64 || turned >= M || (M - turned) % 64)))
        return cudaErrorInvalidValue;
    quantize_kernel<<<M, 256, 0, stream>>>(bf16, K, w8, scale, turned < 0 ? M : turned);
    return cudaGetLastError();
}

cudaError_t k8r_rows(const uint16_t* x16, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap, const int* n_live,
                     cudaStream_t stream, bool pdl, bool f16, const RowDot& dot) {
    if (!x16 || !q || !xs || K != kRK || ldx < K || ldx % 8 || ldq < K || ldq % 16 || ncap < 1 || !aligned16(x16) || !aligned16(q) ||
        (dot.w && (!dot.y || dot.ld < 1 || !aligned16(dot.w))))
        return cudaErrorInvalidValue;
    return prodcore::launch(f16 ? rows_kernel<true> : rows_kernel<false>, (ncap + 7) / 8, 256, 0, stream, pdl, x16, ldx, q, ldq, xs,
                            ncap, n_live, dot);
}

// The launch, the same for every form; `a` comes with the outputs.
template <int OUT>
static cudaError_t run(Args a, const K8Matrix& m, const int8_t* q, int ldq, const float* xs, int ncap, const int* n_live,
                       cudaStream_t stream, bool pdl) {
    if (m.rot != 256 || !m.w || !m.scale || m.M < 16 || m.M % 16 || m.K % 256 || m.K > 4096 || !q || !xs || ncap < 1 || ldq < m.K ||
        ldq % 16 || !aligned16(m.w) || !aligned16(q) || (reinterpret_cast<uintptr_t>(xs) & 7u))
        return cudaErrorInvalidValue;
    static const cudaError_t attr = cudaFuncSetAttribute(k8r_kernel<OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (attr != cudaSuccess) return attr;
    CUtensorMap tA, tB;
    // weights: [M / 16 tiles][K / 64 steps x 8 regions][128 bytes]; a box is one step of 8 tiles (1 KiB each)
    const cuuint64_t da[3] = {128, static_cast<cuuint64_t>(8 * (m.K / 64)), static_cast<cuuint64_t>(m.M / 16)};
    const cuuint64_t sa[2] = {128, static_cast<cuuint64_t>(m.K / 64) * 1024};
    const cuuint32_t ba[3] = {128, 8, kBM / 16};
    // rows: [ncap][ldq] codes, a box is one step (64 bytes) of 256 rows
    const cuuint64_t db[2] = {static_cast<cuuint64_t>(m.K), static_cast<cuuint64_t>(ncap)};
    const cuuint64_t sb[1] = {static_cast<cuuint64_t>(ldq)};
    const cuuint32_t bb[2] = {64, kBN};
    if (!tensor_map(tA, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, m.w, da, sa, ba, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !tensor_map(tB, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, q, db, sb, bb, CU_TENSOR_MAP_SWIZZLE_64B))
        return cudaErrorInvalidValue;
    a.M = m.M, a.K = m.K, a.ncap = ncap, a.n_live = n_live, a.wscale = m.scale, a.xscale = xs;
    a.mt = (m.M + kBM - 1) / kBM;
    a.gm = std::max(1, std::min(a.mt, static_cast<int>(6.0e6 / (static_cast<double>(kBM) * m.K))));   // 6 MB of weights
    const int nt = (ncap + kBN - 1) / kBN;
    return prodcore::launch(k8r_kernel<OUT>, std::min(a.mt * nt, kSMs), kWarps * 32, kSmem, stream, pdl, tA, tB, a);
}

cudaError_t k8r_prod(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap, const int* n_live,
                     cudaStream_t stream, bool pdl, const Y16& y16, const Y8& y8) {
    if ((m.turned >= 0) != (y8.p != nullptr) || (y8.p && y16.p)) return cudaErrorInvalidValue;
    if (y8.p) {
        if (y8.ld < m.M - m.turned || y8.ld % 16 || !aligned16(y8.p) || !y8.step || y8.ld_step < ncap || y8.gates < 0 ||
            y8.gates % kY8Group || (m.turned && (!y || ldy < m.turned)))
            return cudaErrorInvalidValue;
        Args a{};
        a.y = y, a.ldy = ldy, a.b = y8, a.bfrom = m.turned;
        return run<kBytes>(a, m, q, ldq, xs, ncap, n_live, stream, pdl);
    }
    if (y16.p && (y16.bf16 || y16.from < 0 || y16.from % 16 || y16.from >= m.M || y16.ld < m.M - y16.from)) return cudaErrorInvalidValue;
    if (!y || ldy < (y16.p ? y16.from : m.M)) return cudaErrorInvalidValue;
    Args a{};
    a.y = y, a.ldy = ldy, a.o = y16;
    return y16.p ? run<kF16>(a, m, q, ldq, xs, ncap, n_live, stream, pdl) : run<kF32>(a, m, q, ldq, xs, ncap, n_live, stream, pdl);
}

cudaError_t k8r_gated(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, uint16_t* h, int ldh, int ncap,
                      const int* n_live, cudaStream_t stream, bool pdl, const MoreRows& more) {
    const int unit = more.y ? more.from : m.M;
    if (!h || m.turned >= 0 || unit < 16 || unit % 16 || unit > m.M || ldh < unit / 2 || (more.y && more.ld < m.M - unit)) return cudaErrorInvalidValue;
    Args a{};
    a.o.p = h, a.o.ld = ldh, a.o.from = unit;
    a.y = more.y, a.ldy = more.ld;
    return run<kGated>(a, m, q, ldq, xs, ncap, n_live, stream, pdl);
}

}  // namespace fp4::kern
