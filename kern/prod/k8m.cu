// k8m.cu - prompt products of int8 weights and int8 rows with a whole-number step per 64 values (k8m.h): the row pass and
// the tiles. One CTA per SM runs its tiles one after the other, fed by TMA through a ring of three stages.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "gpu/chip.h"
#include "kern/prod/k8m.cuh"
#include "kern/prod/k8m.h"
#include "kern/prod/prod_core.cuh"
#include "kern/prod/ptx.cuh"
#include "kern/prod/tma.cuh"

namespace fp4::kern {
namespace {

using namespace tma;
using gpu::kSMs;

constexpr int kMI = 4;            // a warp's m16 tiles: 64 weight rows
constexpr int kST = 3;            // stages of the ring, 64 values of K each

// D = A (16 x 32) B (32 x 8) in int32; + D
__device__ __forceinline__ void mma_s8_zero(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_s8_add(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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
__device__ __forceinline__ int ld_word(uint32_t p) {
    int r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(p) : "memory");
    return r;
}
__device__ __forceinline__ void st_word(uint32_t p, int v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(p), "r"(v) : "memory"); }

// A lane's outputs of one 16-row tile: rows g and g + 8 of columns col + 8 ni + e, those below n; y = the tile's row 0
template <int NI>
__device__ __forceinline__ void store(float* y, int ldy, int col, int n, int g, const float (&v)[NI][2][2]) {
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float* p = y + static_cast<size_t>(8 * ni + e) * ldy + g;
            if (col + 8 * ni + e < n) p[0] = v[ni][e][0], p[8] = v[ni][e][1];
        }
}
// The same rounded to bf16, in whole sectors
template <int NI>
__device__ __forceinline__ void store(uint16_t* y, int ldy, int col, int n, int g, const float (&v)[NI][2][2]) {
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 2; ++e)
            prodcore::store_bf16_pair(y + static_cast<size_t>(8 * ni + e) * ldy, g, v[ni][e][0], v[ni][e][1], col + 8 * ni + e < n);
}

struct Args {
    int M, K, ncap;
    const int* n_live;
    const float* wscale;   // [M]
    float unit;
    float* y;
    uint16_t* y16;         // in place of y: bf16
    int ldy, mt;
    unsigned* done;        // the gate's words and the count of the CTAs that are through
    int nwords;
    unsigned* exits;
};

template <int WM, int WN, int NI>
constexpr int smem_bytes() {   // the stages, the steps beside them, a barrier and a count per stage; alignment
    return kST * (WM * 64 + WN * NI * 8) * 64 + kST * WN * NI * 16 + kST * 12 + 1024;
}

// WM x WN warps, each with the sums of 64 weight rows x 8 NI rows in registers over the whole of K. A stage = 64 values of K: the
// tile's weight codes as stored (excess 128, fragment order: blocks of 1 KiB per 16 rows, 128-byte swizzle), its rows (64 bytes
// each, 64-byte swizzle) and their steps. The warp that leaves a stage last fetches the next one into it, so no warp waits for a
// copy it does not need. A warp takes 32 rows at a time: codes, steps and products of 64 would not fit in registers.
// Tiles go first rows first. Behind a gate every tile is a CTA, which starts when its rows are there: the few SMs the writer
// leaves free begin and all others join in when it ends. Without one a CTA per SM takes every grid-th tile.
template <int WM, int WN, int NI, bool GATED>
__global__ void __launch_bounds__(WM * WN * 32, 1)
    k8m_kernel(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB, const __grid_constant__ CUtensorMap tS,
               const __grid_constant__ Args a) {
    constexpr int kBM = 64 * WM, kBN = 8 * NI * WN, kWarps = WM * WN;
    constexpr int kAB = kBM * 64, kPart = kAB + kBN * 64, kSB = kBN * 2;
    constexpr uint32_t kX = 0x80808080u;
    ptx::pdl_trigger();
    extern __shared__ __align__(1024) uint8_t smraw[];
    const uint32_t base = (saddr(smraw) + 1023u) & ~1023u, scl = base + kST * kPart, bars = scl + kST * kSB, cnts = bars + kST * 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, steps = a.K / 64;
    const int bid = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    if (threadIdx.x == 0) {
        for (int i = 0; i < kST; ++i) mbar_init(bars + 8 * i, 1), st_word(cnts + 4 * i, 0);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (GATED) {
        if (warp == 0) {   // until every word of the gate says that the tile's rows are written
            const unsigned end = static_cast<unsigned>(min((bid / a.mt + 1) * kBN, a.ncap));
            for (;;) {
                unsigned v = 0xffffffffu;
                for (int i = lane; i < a.nwords; i += 32) {
                    unsigned w;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(w) : "l"(a.done + i) : "memory");
                    v = min(v, w);
                }
                if (__reduce_min_sync(0xffffffffu, v) >= end) break;
                __nanosleep(400);
            }
        }
    } else {
        ptx::pdl_wait();   // the rows, their steps and n_live come from the kernels before
    }
    __syncthreads();
    // The last CTA behind a gate waits for the kernel before, so this grid completes after it, and zeroes the words for the next launch
    auto leave = [&] {
        if constexpr (GATED) {
            if (threadIdx.x) return;
            unsigned v;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(a.exits) : "memory");
            if (static_cast<int>(v) != grid - 1) return;
            ptx::pdl_wait();
            for (int i = 0; i < a.nwords; ++i) a.done[i] = 0;
            *a.exits = 0;
        }
    };
    const int n = a.n_live ? max(0, min(*a.n_live, a.ncap)) : a.ncap, jobs = a.mt * ((n + kBN - 1) / kBN);
    if (bid >= jobs) {
        leave();
        return;
    }
    auto issue = [&](int slot, int ls, int job) {
        const uint32_t fb = bars + 8 * slot, dst = base + slot * kPart;
        const int m0 = (job % a.mt) * kBM, n0 = (job / a.mt) * kBN;
        mbar_expect(fb, kPart + kSB);
        tma3(dst, &tA, 0, 8 * ls, m0 / 16, fb);
        tma2(dst + kAB, &tB, 64 * ls, n0, fb);
        tma2(scl + slot * kSB, &tS, n0, ls, fb);
    };
    if (threadIdx.x == 0)
        for (int s = 0; s < kST; ++s) issue(s, s, bid);   // K >= 256: at least four steps

    int cur[kMI][NI][4];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0;
    // ldmatrix: a lane addresses row mr of matrix mj; both matrices' 16-byte pieces are where the swizzle puts them
    constexpr int kNQ = 4;   // n8 tiles at a time
    const int mj = lane >> 3, mr = lane & 7, xl = (mr >> 1) & 3;
    const uint32_t aoff = (wm * kMI) * 1024 + mr * 128, boff = kAB + ((wn * NI + (mj >> 1)) * 8 + mr) * 64;
    const uint32_t soff = (wn * NI * 8 + 2 * t) * 2;   // the steps of rows 2 t and 2 t + 1 of the warp's first n8 tile
    int slot = 0;
    uint32_t parity = 0;
    for (int job = bid; job < jobs; job += grid) {
        // the warp's first weight row and this lane's first row of the product
        const int row = (job % a.mt) * kBM + wm * kMI * 16, col = (job / a.mt) * kBN + wn * NI * 8 + 2 * t;
        float sw[kMI][2];   // in registers before the first step, so they never hold up the tile's end
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int r = row + 16 * mi + 8 * e + g;
                sw[mi][e] = r < a.M ? __fmul_rn(a.wscale[r], a.unit) : 0.f;
            }
        for (int ls = 0; ls < steps; ++ls) {
            mbar_wait(bars + 8 * slot, parity);
            const uint32_t As = base + slot * kPart, Ss = scl + slot * kSB + soff;
#pragma unroll
            for (int h = 0; h < NI / kNQ; ++h) {
                uint32_t bf[kNQ][4];
                int ms[kNQ][2];
#pragma unroll
                for (int ni = 0; ni < kNQ; ni += 2)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {   // matrices 0, 1: 16-byte pieces 2 i, 2 i + 1 of n8 tile ni; 2, 3: of ni + 1
                        uint32_t r[4];
                        ldsm4(As + boff + (h * kNQ + ni) * 512 + (((2 * i + (mj & 1)) ^ xl) * 16), r);
                        bf[ni][2 * i] = r[0], bf[ni][2 * i + 1] = r[1], bf[ni + 1][2 * i] = r[2], bf[ni + 1][2 * i + 1] = r[3];
                    }
#pragma unroll
                for (int ni = 0; ni < kNQ; ++ni) {
                    const uint32_t w = static_cast<uint32_t>(ld_word(Ss + (h * kNQ + ni) * 16));
                    ms[ni][0] = static_cast<int>(w & 0xffffu), ms[ni][1] = static_cast<int>(w >> 16);
                }
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) {
                    uint32_t af[2][4];
                    int d[kNQ][4];
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        ldsm4(As + aoff + mi * 1024 + (((4 * p + mj) ^ mr) * 16), af[p]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) af[p][e] ^= kX;
                    }
#pragma unroll
                    for (int ni = 0; ni < kNQ; ++ni) mma_s8_zero(d[ni], af[0], bf[ni][0], bf[ni][1]);
#pragma unroll
                    for (int ni = 0; ni < kNQ; ++ni) mma_s8_add(d[ni], af[1], bf[ni][2], bf[ni][3]);
#pragma unroll
                    for (int ni = 0; ni < kNQ; ++ni)
#pragma unroll
                        for (int e = 0; e < 4; ++e) cur[mi][h * kNQ + ni][e] += d[ni][e] * ms[ni][e & 1];
                }
            }
            __syncwarp();
            if (lane == 0 && count_to(cnts + 4 * slot, kWarps - 1) == kWarps - 1) {   // the last warp to leave the stage
                if (ls + kST < steps) issue(slot, ls + kST, job);
                else if (job + grid < jobs) issue(slot, ls + kST - steps, job + grid);
            }
            if (++slot == kST) slot = 0, parity ^= 1;
        }
        // The tile's outputs. M % 16 == 0: a 16-row tile is whole or absent, so the branches are per 16-row tile and the stores only predicated.
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
            float v[NI][2][2];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        v[ni][e][k] = __fmul_rn(__int2float_rn(cur[mi][ni][e + 2 * k]), sw[mi][k]);
                        cur[mi][ni][e + 2 * k] = 0;
                    }
            const int r = row + 16 * mi;
            if (r >= a.M) continue;
            if (a.y16) store(a.y16 + static_cast<size_t>(col) * a.ldy + r, a.ldy, col, n, g, v);
            else store(a.y + static_cast<size_t>(col) * a.ldy + r, a.ldy, col, n, g, v);
        }
    }
    leave();
}

// One warp per row, its values in registers: 8 of every block of 256 per lane, so a step belongs to 8 neighbouring lanes.
template <int KR>
__global__ void __launch_bounds__(256) rows_kernel(const uint16_t* x, int ldx, StepUnit u, int8_t* q, int ldq, uint16_t* qm, int ldm,
                                                   int ncap, const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n) return;
    uint4 w[KR];
#pragma unroll
    for (int b = 0; b < KR; ++b) w[b] = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + b * 256 + lane * 8);
    float am[KR];
#pragma unroll
    for (int b = 0; b < KR; ++b) am[b] = fmaxf(k8m::amax4(w[b].x, w[b].y), k8m::amax4(w[b].z, w[b].w));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1)
#pragma unroll
        for (int b = 0; b < KR; ++b) am[b] = fmaxf(am[b], __shfl_xor_sync(0xffffffffu, am[b], o));
#pragma unroll
    for (int b = 0; b < KR; ++b) {
        const uint32_t m = k8m::step(am[b], u.per);
        const float inv = k8m::inverse(m, u.per_unit);
        if ((lane & 7) == 0) qm[static_cast<size_t>(4 * b + (lane >> 3)) * ldm + row] = k8m::step16(m);
        *reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * ldq + b * 256 + lane * 8) =
            make_uint2(k8m::codes4(w[b].x, w[b].y, inv), k8m::codes4(w[b].z, w[b].w, inv));
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

template <int WM, int WN, int NI, bool GATED>
cudaError_t tiles(const CUtensorMap& tA, const CUtensorMap& tB, const CUtensorMap& tS, const Args& a, cudaStream_t st, bool pdl) {
    constexpr int bytes = smem_bytes<WM, WN, NI>(), rows = 8 * NI * WN;
    static const cudaError_t attr = cudaFuncSetAttribute(k8m_kernel<WM, WN, NI, GATED>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (attr != cudaSuccess) return attr;
    const int jobs = a.mt * ((a.ncap + rows - 1) / rows);
    return prodcore::launch(k8m_kernel<WM, WN, NI, GATED>, GATED ? jobs : std::min(jobs, kSMs), WM * WN * 32, bytes, st, pdl, tA, tB, tS, a);
}
template <int WM, int WN, int NI>
cudaError_t shaped(const K8Matrix& m, const int8_t* q, int ldq, const uint16_t* qm, int ldm, Args& a, cudaStream_t st, bool pdl) {
    CUtensorMap tA, tB, tS;
    // weights: [M / 16 tiles][K / 64 steps x 8 regions][128 bytes]; a box is one step of the tile's 16-row tiles (1 KiB each)
    const cuuint64_t da[3] = {128, static_cast<cuuint64_t>(8 * (m.K / 64)), static_cast<cuuint64_t>(m.M / 16)};
    const cuuint64_t sa[2] = {128, static_cast<cuuint64_t>(m.K / 64) * 1024};
    const cuuint32_t ba[3] = {128, 8, 4 * WM};
    // rows: [ncap][ldq] codes, a box is one step (64 bytes) of the tile's rows; their steps: [K / 64][ldm]
    const cuuint64_t db[2] = {static_cast<cuuint64_t>(m.K), static_cast<cuuint64_t>(a.ncap)};
    const cuuint64_t sb[1] = {static_cast<cuuint64_t>(ldq)};
    const cuuint32_t bb[2] = {64, 8 * NI * WN};
    const cuuint64_t ds[2] = {static_cast<cuuint64_t>(a.ncap), static_cast<cuuint64_t>(m.K / 64)};
    const cuuint64_t ss[1] = {static_cast<cuuint64_t>(ldm) * 2};
    const cuuint32_t bs[2] = {8 * NI * WN, 1};
    if (!tensor_map(tA, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, m.w, da, sa, ba, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !tensor_map(tB, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, q, db, sb, bb, CU_TENSOR_MAP_SWIZZLE_64B) ||
        !tensor_map(tS, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, qm, ds, ss, bs, CU_TENSOR_MAP_SWIZZLE_NONE))
        return cudaErrorInvalidValue;
    a.mt = (m.M + 64 * WM - 1) / (64 * WM);
    return a.done ? tiles<WM, WN, NI, true>(tA, tB, tS, a, st, pdl) : tiles<WM, WN, NI, false>(tA, tB, tS, a, st, pdl);
}

// How large |sum_k q[r][k] x[k]| can get for a normed x (k8m_unit), its rounding to codes included: per block of n values the
// length of q lim, summed over the blocks; the largest of all rows. A warp per row, 128 values of it per lane.
__global__ void bound_kernel(const uint8_t* w, int K, const float* lim, int n, float* out) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), per = n / 128;
    float a = 0.f, b = 0.f, top = 0.f;   // sum (q lim)^2, sum q^2, the largest lim
    if (lane * 128 < K)
        for (int k = lane * 128; k < lane * 128 + 128; ++k) {
            const float q = static_cast<float>(static_cast<int>(w[k8_offset(r, k, K)]) - 128), l = lim[k];
            a = __fmaf_rn(__fmul_rn(q, l), __fmul_rn(q, l), a), b = __fmaf_rn(q, q, b), top = fmaxf(top, l);
        }
    for (int o = 1; o < per; o <<= 1)
        a += __shfl_xor_sync(0xffffffffu, a, o), b += __shfl_xor_sync(0xffffffffu, b, o), top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    // x is rounded to bf16 (less than 2^-8 of it), then by up to half a step, 1 / 254 of its group's largest value, at each of the
    // 64 values: together at most sqrt(64) / 254 of the group's length
    float v = lane % per ? 0.f : __fmaf_rn(sqrtf(a), 1.f + 1.f / 256, __fmul_rn(__fmul_rn(sqrtf(b), top), 8.f / 254));
    for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) atomicMax(reinterpret_cast<unsigned*>(out), __float_as_uint(v));
}

// g = A diag(d)^2 A^T of the rows a [M][K], M = the block's threads; d = nullptr: ones
__device__ __forceinline__ float value(uint16_t v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }
__device__ __forceinline__ float value(float v) { return v; }
template <class T>
__global__ void gram_kernel(const T* a, const float* d, int K, float* g) {
    const int i = blockIdx.x, j = threadIdx.x;
    float s = 0.f;
    for (int k = 0; k < K; ++k) {
        const float f = d ? d[k] : 1.f;
        s = __fmaf_rn(__fmul_rn(value(a[static_cast<size_t>(i) * K + k]), f), __fmul_rn(value(a[static_cast<size_t>(j) * K + k]), f), s);
    }
    g[i * static_cast<int>(blockDim.x) + j] = s;
}

}  // namespace

cudaError_t k8m_rows(const uint16_t* x16, int ldx, int K, const StepUnit& u, int8_t* q, int ldq, uint16_t* qm, int ldm, int ncap,
                     const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x16 || !q || !qm || u.unit <= 0.f || (K != 2048 && K != 4096) || ldx < K || ldx % 8 || ldq < K || ldq % 16 || ncap < 1 ||
        ldm < ncap || !aligned16(x16) || !aligned16(q))
        return cudaErrorInvalidValue;
    const int grid = (ncap + 7) / 8;
    if (K == 2048) return prodcore::launch(rows_kernel<8>, grid, 256, 0, stream, pdl, x16, ldx, u, q, ldq, qm, ldm, ncap, n_live);
    return prodcore::launch(rows_kernel<16>, grid, 256, 0, stream, pdl, x16, ldx, u, q, ldq, qm, ldm, ncap, n_live);
}

cudaError_t k8m_prod(const K8Matrix& m, const int8_t* q, int ldq, const uint16_t* qm, int ldm, const StepUnit& u, float* y, int ldy,
                     int ncap, const int* n_live, cudaStream_t stream, bool pdl, const RowGate* gate, const Y16& y16, int shape) {
    if (m.rot || !m.w || !m.scale || m.M < 16 || m.M % 16 || m.K % 256 || m.K > 4096 || !q || !qm || u.unit <= 0.f || ncap < 1 || ldq < m.K ||
        ldq % 16 || ldm < ncap || ldm % 8 || !aligned16(m.w) || !aligned16(q) || !aligned16(qm))
        return cudaErrorInvalidValue;
    if (y16.p ? !y16.bf16 || y16.from || y16.ld < m.M || y16.ld % 16 || reinterpret_cast<uintptr_t>(y16.p) % 32 : !y || ldy < m.M)
        return cudaErrorInvalidValue;
    if (gate && (!gate->done || !gate->exits || gate->nwords < 1)) return cudaErrorInvalidValue;
    Args a{};
    a.M = m.M, a.K = m.K, a.ncap = ncap, a.n_live = n_live, a.wscale = m.scale, a.unit = u.unit, a.y = y, a.y16 = y16.p, a.ldy = y16.p ? y16.ld : ldy;
    if (gate) a.done = gate->done, a.nwords = gate->nwords, a.exits = gate->exits;
    switch (shape ? shape : ncap <= 2048 ? 2 : 1) {   // few rows: small tiles, so the last ones find all SMs busy
    case 1: return shaped<4, 2, 8>(m, q, ldq, qm, ldm, a, stream, pdl);
    case 2: return shaped<2, 4, 4>(m, q, ldq, qm, ldm, a, stream, pdl);
    default: return cudaErrorInvalidValue;
    }
}

cudaError_t k8m_unit(const K8Matrix& m, const std::vector<float>& lim, int n, void* work, cudaStream_t stream, StepUnit* u, float* bound) {
    if (m.rot || !m.w || m.M % 8 || m.K > 4096 || (n != 128 && n != 256) || m.K % n || lim.size() != static_cast<size_t>(m.K) || !work || !u)
        return cudaErrorInvalidValue;
    float *d = static_cast<float*>(work), *out = d + m.K, b = 0.f;
    cudaError_t e = cudaMemcpyAsync(d, lim.data(), lim.size() * 4, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(out, 0, 4, stream);
    if (e == cudaSuccess) e = prodcore::launch(bound_kernel, m.M / 8, 256, 0, stream, false, m.w, m.K, d, n, out);
    if (e == cudaSuccess) e = cudaMemcpyAsync(&b, out, 4, cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return e;
    if (bound) *bound = b;
    // 2^18: the codes' other half unit at each of up to 4,096 values, times 127 at most. And a step has 16 bits.
    const double top = *std::max_element(lim.begin(), lim.end()), unit = std::max(b / (2147483648.0 - 262144.0), top / (127.0 * 65535.0));
    if (!(unit > 0.0 && unit < 1e6)) return cudaErrorInvalidValue;
    *u = StepUnit(static_cast<float>(std::ldexp(1.0, static_cast<int>(std::ceil(std::log2(unit))))));
    return cudaSuccess;
}

cudaError_t k8m_gain(const uint16_t* a, const std::vector<float>& d, void* work, cudaStream_t stream, float* gain) {
    constexpr int M = 256;
    static_assert(kUnitWork >= (4096 + 2 * M * M) * 4);
    const int K = static_cast<int>(d.size());
    if (!a || K < 1 || K > 4096 || !work || !gain) return cudaErrorInvalidValue;
    float *w = static_cast<float*>(work), *g[2] = {w + K, w + K + M * M};
    const float* ones = nullptr;
    std::vector<float> h(M * M);
    // G = A diag(d)^2 A^T has the square of the gain as its largest eigenvalue, G^8 that to the 8th, and no eigenvalue exceeds
    // the root of the sum of all squares
    cudaError_t e = cudaMemcpyAsync(w, d.data(), d.size() * 4, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) e = prodcore::launch(gram_kernel<uint16_t>, M, M, 0, stream, false, a, static_cast<const float*>(w), K, g[0]);
    for (int i = 0; i < 3 && e == cudaSuccess; ++i)
        e = prodcore::launch(gram_kernel<float>, M, M, 0, stream, false, static_cast<const float*>(g[i & 1]), ones, M, g[(i & 1) ^ 1]);
    if (e == cudaSuccess) e = cudaMemcpyAsync(h.data(), g[1], h.size() * 4, cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return e;
    double s = 0;
    for (float v : h) s += static_cast<double>(v) * v;
    *gain = static_cast<float>(std::pow(s, 1.0 / 32));
    return cudaSuccess;
}

}  // namespace fp4::kern
