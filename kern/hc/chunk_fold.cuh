// chunk_fold.cuh - a prompt chunk's read at Read::hc2 = kHc2Level (BF16 streams, E4M3 modules), three kernels per sub-chunk:
//   hc_fold  folds y into the streams, stores them, and multiplies them with W_down and the injection rows: the normed
//            streams pass from warp to warp through shared memory and never reach L2.
//   hc_lo    a CTA per row: the streams' scales, lo, the injection weights, and the next product's codes (Read::q8, x4) of
//            the same row of the sub-chunk before.
//   hc_up    W_up in registers, the rows in tiles that every warp walks at its own pace: mixed.
// The streams have the bits of the lower levels; mixed and w_out differ from theirs in the last ones (sums in other orders).
// A row's values depend on that row alone, however a chunk is cut.
// chunk.cu includes this file behind what the levels share: the workspace, the prefetch, the codes, the tensor maps.
#pragma once

namespace fp4::hc::detail {
namespace {

// hc_fold's CTA: kFoRows rows x a third of one stream's 32 chunks of 64 values: 48 CTAs for a whole sub-chunk.
constexpr int kFoRows = 64, kFoThirds = 3, kFoParts = 4 * kFoThirds;
__host__ __device__ constexpr int third_begin(int h) { return h == 3 ? 32 : 11 * h; }   // 11, 11 and 10 chunks

// In the workspace xg's place is free. z is [kFoParts][kSub][256] f32 at kCwZ; lo and the scales are where they were.
constexpr size_t kFoMix = kCwXg;                                  // [kSub][2048]: the 16-bit rows the codes are made of
constexpr size_t kFoSq = kFoMix + (size_t)kSub * kHidden * 2;     // [kSub][kFoParts] f32: the parts' sums of squares
constexpr size_t kFoInj = kFoSq + (size_t)kSub * kFoParts * 4;    // [kSub][kFoParts][4] f32: the parts' injection products
static_assert(kFoInj + (size_t)kSub * kFoParts * 16 <= kCwLo, "what takes xg's place fits it");

// Rows of the next sub-chunk that hc_fold prefetches into L2; hc_up takes the rest, a share per tile (measured: 32 and 64 are
// alike, 0 is 1 % slower, 128 is 5 % slower: they delay the fold's own rows).
constexpr int kFoPrefetch = 64;

// ---- What a fold reads and writes, 8 consecutive d of a row at a time.
struct YF32 {   // y in f32; the fold takes it rounded to BF16, in pairs
    float v[8];
    __device__ __forceinline__ void load(const Read& a, int j, int d) { ldcg8(a.y + (size_t)j * kHidden + d, v); }
    __device__ __forceinline__ uint32_t pair(int e) const { return pack_bf16(v[2 * e], v[2 * e + 1]); }
};
struct YB16 {   // y as those pairs (Read::y16)
    uint32_t v[4];
    __device__ __forceinline__ void load(const Read& a, int j, int d) {
        const uint4 p = ldcg16(a.y16 + (size_t)j * kHidden + d);
        v[0] = p.x, v[1] = p.y, v[2] = p.z, v[3] = p.w;
    }
    __device__ __forceinline__ uint32_t pair(int e) const { return v[e]; }
};
__device__ __forceinline__ uint4 load_stream(const Read& a, int j, int c, int d) {
    return ldcg16(a.R16 + (size_t)j * kWidth + c * kHidden + d);
}
__device__ __forceinline__ void store_stream(const Read& a, int j, int c, int d, const uint32_t (&w)[4]) {
    *reinterpret_cast<uint4*>(a.R16 + (size_t)j * kWidth + c * kHidden + d) = make_uint4(w[0], w[1], w[2], w[3]);
}

// ---- hc_fold. 4 warps fold: they load the next chunk of 64 values while they compute this one, store R', square it and hand
// R' (1 + g) to the 8 others through a ring in shared memory that is laid out as the product reads it. Those multiply 32
// rows of W_down each with the CTA's 64 rows, and the four injection rows with 8 of them each.
constexpr int kFoMul = 8, kFoThreads = (kFoMul + 4) * 32;
constexpr int kFoWs = 3, kFoXs = 4;           // stages of the two rings
constexpr int kFoW = kRank * 64;              // a chunk of W_down: 256 rows x 64 codes, by a tensor copy
constexpr int kFoX = kFoRows * 128;           // a chunk of the rows as f16: [k16 step][n8 tile][lane] 8 bytes
constexpr int kFoE = kRank * 32;              // W_down's exponent bytes, 32 per row from the 16-byte bound below the part's first
constexpr int kFoI = 4 * 1024 + 4 * 32;       // the injection rows' codes [4 chunks][row][256], their exponent bytes [row][32]
constexpr int kFoSmem = kFoWs * kFoW + kFoXs * kFoX + kFoE + kFoI + 128;   // 94,464 B; 128: where a tensor copy may land
struct alignas(kMapAlign) FoldMaps {
    CUtensorMap w, wx, j, jx;   // codes and exponent bytes: W_down's (boxes 64 x 256, 32 x 256), the injection rows' (256 x 4, 32 x 4)
};

template <Source S, class Y>
__global__ void __launch_bounds__(kFoThreads, 1)
    hc_fold_kernel(const __grid_constant__ FoldMaps fm, const Read a, const int base, const int ncap) {
    extern __shared__ __align__(16) uint8_t fo_raw[];
    uint8_t* const sw = fo_raw + ((128u - (smem_addr(fo_raw) & 127u)) & 127u);
    uint8_t *const sx = sw + kFoWs * kFoW, *const se = sx + kFoXs * kFoX, *const si = se + kFoE;
    __shared__ __align__(8) uint64_t wfull[kFoWs], xfull[kFoXs], xfree[kFoXs], efull;
    __shared__ unsigned wdone[kFoWs];   // warps done with a stage, counted up over its fills
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int part = blockIdx.x, c = part / kFoThirds, h = part % kFoThirds, jl0 = blockIdx.y * kFoRows;
    const int k0 = 32 * c + third_begin(h), nk = third_begin(h + 1) - third_begin(h);   // chunks of the whole row
    const int x0 = (2 * k0) & ~15;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    const bool inj = a.m.inject != nullptr;
    pdl_trigger();
    const uint64_t el = l2_evict_last();
    if (tid == 0) {   // static weights: before any wait
        for (int x = 0; x < kFoXs; ++x) mbar_init(&xfull[x], kFoThreads / 32 - kFoMul), mbar_init(&xfree[x], kFoMul);
        mbar_init(&efull, 1);
        mbar_expect_tx(&efull, inj ? kFoE + kFoI : kFoE);
        tma2d(se, &fm.wx, x0, 0, &efull);
        if (inj) {
            for (int q = 0; q < 4; ++q) tma2d(si + 1024 * q, &fm.j, 64 * k0 + 256 * q, 0, &efull);
            tma2d(si + 4096, &fm.jx, x0, 0, &efull);
        }
        for (int q = 0; q < kFoWs; ++q) {
            wdone[q] = 0;
            mbar_init(&wfull[q], 1);
            mbar_expect_tx(&wfull[q], kFoW);
            tma2d_hint(sw + q * kFoW, &fm.w, 64 * (k0 + q), 0, &wfull[q], el);
        }
    }
    __syncthreads();
    // The rows of a later sub-chunk were ready when the read started, and hc_up triggers behind its own wait: when this
    // kernel starts, all but that hc_up is over. So a later sub-chunk reads and folds its rows at once, and waits only
    // before it writes the workspace.
    const bool early = base > 0;
    if (!early) pdl_wait();
    if (warp < kFoMul) {
        const int all = live_rows(a, ncap), live = min(all - base, kSub);
        if (warp == 0)
            prefetch_rows(a, base + kSub, min(base + kSub + kFoPrefetch, all), (blockIdx.y * kFoParts + blockIdx.x) * 32 + lane,
                          gridDim.x * gridDim.y * 32);
        mbar_wait(&efull, 0);
        if (jl0 >= live) {   // the copies into this CTA's shared memory land before it ends
            for (int q = 0; q < kFoWs; ++q) mbar_wait(&wfull[q], 0);
            if (early) pdl_wait();   // every CTA: the next kernel's wait covers what came before this one
            return;
        }
        // The weights of one chunk: raw codes and their exponent bytes, [m16 tile][row g, row g + 8]; the injection row's.
        struct Weights {
            uint32_t w[2][2][4], x[2][2], j[4], jx;
        };
        const int wr = 32 * warp + g;
        auto load_w = [&](int k, Weights& v) {
            const int q = k % kFoWs, xk = 2 * (k0 + k) - x0 + (t >> 1);
            mbar_wait(&wfull[q], (uint32_t)(k / kFoWs) & 1u);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int r = wr + 16 * mt + 8 * u;
                    const uint4 p = *reinterpret_cast<const uint4*>(sw + q * kFoW + r * 64 + 16 * t);
                    v.w[mt][u][0] = p.x, v.w[mt][u][1] = p.y, v.w[mt][u][2] = p.z, v.w[mt][u][3] = p.w;
                    v.x[mt][u] = se[r * 32 + xk];
                }
            if (inj) {   // injection row g of lanes g < 4; the others' values count as 0 below
                const uint4 p = *reinterpret_cast<const uint4*>(si + (k >> 2) * 1024 + (g & 3) * 256 + 64 * (k & 3) + 16 * t);
                v.j[0] = p.x, v.j[1] = p.y, v.j[2] = p.z, v.j[3] = p.w;
                v.jx = si[4096 + (g & 3) * 32 + xk];
            }
            __syncwarp();
            if (lane == 0 && atomicAdd(&wdone[q], 1u) == (unsigned)(kFoMul * (k / kFoWs) + kFoMul - 1) && k + kFoWs < nk) {
                mbar_expect_tx(&wfull[q], kFoW);   // the last warp done with the stage fills it again
                tma2d_hint(sw + q * kFoW, &fm.w, 64 * (k0 + k + kFoWs), 0, &wfull[q], el);
            }
        };
        float acc[2][8][4], uacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[mt][n][v] = 0.f;
        Weights now{}, next{};
        load_w(0, now);
        for (int k = 0; k < nk; ++k) {
            const int x = k % kFoXs;
            mbar_wait(&xfull[x], (uint32_t)(k / kFoXs) & 1u);
            const uint8_t* px = sx + x * kFoX + 8 * lane;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint2 b[8], bj = make_uint2(0, 0);
#pragma unroll
                for (int n = 0; n < 8; ++n) b[n] = *reinterpret_cast<const uint2*>(px + (8 * i + n) * 256);
                if (inj) bj = *reinterpret_cast<const uint2*>(px + (8 * i + warp) * 256);   // rows 8 warp ..
                if (i == 3) {   // the stage is read
                    __syncwarp();
                    if (lane == 0) mbar_arrive(&xfree[x]);
                }
                uint32_t A[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t sc = e4_scale2(now.x[mt][u]);
                        A[mt][u] = e4_pair(now.w[mt][u][i], sc), A[mt][2 + u] = e4_pair(now.w[mt][u][i] >> 16, sc);
                    }
                if (i == 2 && k + 1 < nk) load_w(k + 1, next);   // on their way during this chunk's products
#pragma unroll
                for (int n = 0; n < 8; ++n)
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const uint32_t B[2] = {b[n].x, b[n].y};
                        mma_f16(acc[mt][n], A[mt], B);
                    }
                if (inj) {
                    const uint32_t sc = e4_scale2(now.jx), z = g < 4 ? 0xFFFFFFFFu : 0u;
                    const uint32_t J[4] = {e4_pair(now.j[i], sc) & z, 0, e4_pair(now.j[i] >> 16, sc) & z, 0}, B[2] = {bj.x, bj.y};
                    mma_f16(uacc, J, B);
                }
            }
            now = next;
        }
        if (early) pdl_wait();
        // Lane value v of a tile: W_down row g (v < 2) or g + 8, row 2 t + (v & 1) of the n8 tile
        float* z = reinterpret_cast<float*>(ws + kCwZ) + (size_t)part * kSub * kRank;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int jl = jl0 + 8 * n + 2 * t + v;
                if (jl < live)
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int u = 0; u < 2; ++u) z[(size_t)jl * kRank + wr + 16 * mt + 8 * u] = acc[mt][n][2 * u + v];
            }
        if (inj && g < 4)   // rows past the live ones too: into the workspace, read by no one
#pragma unroll
            for (int v = 0; v < 2; ++v)
                reinterpret_cast<float*>(ws + kFoInj)[((jl0 + 8 * warp + 2 * t + v) * kFoParts + part) * 4 + g] = uacc[v];
        return;
    }
    // A fold warp f: rows 16 f + 4 i + (lane >> 3) (i < 4) of the CTA's, d values 8 o .. + 7 of the chunk.
    const int f = warp - kFoMul, ra = lane >> 3, o = lane & 7;
    struct In {
        uint4 r[4], gn;
        Y y[4];
    };
    // The first rows are asked for before the live count is known: up to ncap they exist. Ids exist for live rows only.
    int all = ncap;
    if constexpr (S == Source::kEmbed) {
        all = live_rows(a, ncap);
        if (base + jl0 >= all) {
            if (early) pdl_wait();
            return;
        }
    }
    int jr[4];
    const uint16_t* er[4];
    float w[4], ss[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        jr[i] = min(base + jl0 + 16 * f + 4 * i + ra, all - 1);
        if constexpr (S == Source::kEmbed) er[i] = embed_row(a, a.ids[(size_t)jr[i] * a.ids_stride]);
    }
    auto load = [&](int k, In& in) {
        const int d = 64 * (third_begin(h) + k) + 8 * o;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (S == Source::kEmbed) in.r[i] = *reinterpret_cast<const uint4*>(er[i] + d);
            else in.r[i] = load_stream(a, jr[i], c, d);
        }
        if constexpr (S == Source::kFold)
#pragma unroll
            for (int i = 0; i < 4; ++i) in.y[i].load(a, jr[i], d);
        in.gn = __ldg(reinterpret_cast<const uint4*>(a.m.norm + c * kHidden + d));
    };
    In cur{}, nxt{};
    load(0, cur), load(1, nxt);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = S == Source::kFold ? ldcg(a.w_in + jr[i] * 4 + c) : 0.f, ss[i] = 0.f;
    const int live = min(live_rows(a, ncap) - base, kSub);
    if (jl0 >= live) {
        if (early) pdl_wait();
        return;
    }
    for (int k = 0; k < nk; ++k) {
        if (k && k + 1 < nk) load(k + 1, nxt);
        const int x = k % kFoXs, d = 64 * (third_begin(h) + k) + 8 * o;
        const uint32_t gw[4] = {cur.gn.x, cur.gn.y, cur.gn.z, cur.gn.w};
        uint32_t xw[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t rw[4] = {cur.r[i].x, cur.r[i].y, cur.r[i].z, cur.r[i].w};
            if constexpr (S == Source::kFold) {   // the bits of fold16: the pack rounds
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t y = cur.y[i].pair(e);
                    rw[e] = pack_bf16(__fmaf_rn(w[i], bf_lo(y), bf_lo(rw[e])), __fmaf_rn(w[i], bf_hi(y), bf_hi(rw[e])));
                }
            }
            if constexpr (S != Source::kStreams)
                if (jl0 + 16 * f + 4 * i + ra < live) store_stream(a, jr[i], c, d, rw);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float lo = bf_lo(rw[e]), hi = bf_hi(rw[e]);
                ss[i] = __fmaf_rn(hi, hi, __fmaf_rn(lo, lo, ss[i]));
                xw[i][e] = pack_x<true>(__fmul_rn(lo, gain(gw[e] & 0xFFFFu)), __fmul_rn(hi, gain(gw[e] >> 16)));
            }
        }
        if (k >= kFoXs) mbar_wait(&xfree[x], (uint32_t)(k / kFoXs - 1) & 1u);
        // values 4 (o >> 1) + .. of k16 step 2 (o & 1) and the next: lane (row & 7, o >> 1) of the tile the row is in
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t* p = sx + x * kFoX + (16 * (o & 1) + 2 * f + (i >> 1)) * 256 + 8 * (4 * (4 * (i & 1) + ra) + (o >> 1));
            *reinterpret_cast<uint2*>(p) = make_uint2(xw[i][0], xw[i][1]);
            *reinterpret_cast<uint2*>(p + 8 * 256) = make_uint2(xw[i][2], xw[i][3]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&xfull[x]);
        cur = nxt;
    }
    if (early) pdl_wait();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = ss[i];
#pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, s));   // the row's 8 lanes
        const int jl = jl0 + 16 * f + 4 * i + ra;
        if (o == 0 && jl < live) reinterpret_cast<float*>(ws + kFoSq)[jl * kFoParts + part] = v;
    }
}

// ---- hc_lo. The codes (Q) of row j, all threads of a CTA (thread tid: values 8 tid ..); on: there is such a row. dw: the
// thread's 8 values of Read::dot_w.
// What these kernels consume (z, the 16-bit rows) is not discarded from L2: a kernel ends only when its discards are through,
// and hc_up waits for that end (measured: 2 to 10 % of a read). The next sub-chunk writes the same lines again; only a read's
// last ones, 4 MB, go to memory once.
__device__ __forceinline__ uint4 load_mix4(const Read& a, int jl, int tid) {
    return ldcg16(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(a.work) + kFoMix) + (size_t)jl * kHidden + 8 * tid);
}
template <int Q>
__device__ __forceinline__ uint4 load_dot_w(const Read& a, int tid) {
    if (Q != kX4R8 || !a.dot_w) return make_uint4(0, 0, 0, 0);
    return __ldg(reinterpret_cast<const uint4*>(a.dot_w + 8 * tid));
}
template <int Q>
__device__ __forceinline__ void codes_of_row(const Read& a, int j, bool on, const uint4& m, const uint4& dw, float r6, float* red, float* part) {
    const int tid = threadIdx.x, lane = tid & 31;
    if constexpr (row_codes(Q)) {
        const bool dot = Q == kX4R8 && a.dot_w;
        float v[8], z = 0.f;
        kern::wht::values8<Q == kX4R8>(m, v);
        if (dot) z = kern::wht::warp_dot(v, dw);
        const float am = kern::wht::warp_max(kern::wht::spread8(v, lane));
        if (lane == 0) red[tid >> 5] = am, part[tid >> 5] = z;
        if constexpr (Q == kX4R8)
            if (on) store_codes<kX4>(a, j, tid, m, r6);
        __syncthreads();
        if (on) store_row_codes(a, j, tid, v, red, 1);
        if (on && dot && tid == 0) store_dot(a, j, part, 1);
    } else if (on) {
        store_codes<Q>(a, j, tid, m, r6);
    }
}

template <int Q>
__global__ void __launch_bounds__(256) hc_lo_kernel(const Read a, const int base, const int ncap, const float r6) {
    __shared__ float red[8], part[8];
    const int jl = blockIdx.x, tid = threadIdx.x;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    pdl_trigger();
    const uint4 dw = load_dot_w<Q>(a, tid);
    pdl_wait();
    const int all = live_rows(a, ncap), live = min(all - base, kSub);
    const bool on = jl < live, code = Q != kNoCodes && base && jl < min(all - (base - kSub), kSub);
    if (!on && !code) return;
    float4 sq[kFoParts / 4];
    float z[kFoParts], u[kFoParts];
    uint4 mix = make_uint4(0, 0, 0, 0);
    if (on) {
#pragma unroll
        for (int i = 0; i < kFoParts / 4; ++i) sq[i] = ldcg4(reinterpret_cast<const float*>(ws + kFoSq) + jl * kFoParts + 4 * i);
#pragma unroll
        for (int i = 0; i < kFoParts; ++i)
            z[i] = ldcg(reinterpret_cast<const float*>(ws + kCwZ) + ((size_t)i * kSub + jl) * kRank + tid);
        if (a.m.inject && tid < 4)
#pragma unroll
            for (int i = 0; i < kFoParts; ++i) u[i] = ldcg(reinterpret_cast<const float*>(ws + kFoInj) + (jl * kFoParts + i) * 4 + tid);
    }
    if (code) mix = load_mix4(a, jl, tid);
    if (on) {
        const float q[kFoParts] = {sq[0].x, sq[0].y, sq[0].z, sq[0].w, sq[1].x, sq[1].y, sq[1].z, sq[1].w, sq[2].x, sq[2].y, sq[2].z, sq[2].w};
        float sc[4], zs = 0.f, us = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float ms = __fadd_rn(__fadd_rn(q[3 * c], q[3 * c + 1]), q[3 * c + 2]);
            sc[c] = __frsqrt_rn(__fadd_rn(__fmul_rn(ms, 1.0f / kHidden), 1e-6f));
            zs = __fmaf_rn(sc[c], __fadd_rn(__fadd_rn(z[3 * c], z[3 * c + 1]), z[3 * c + 2]), zs);
        }
        reinterpret_cast<uint16_t*>(ws + kCwLo)[jl * kRank + tid] = bits_x<true>(silu(__fmul_rn(zs, 0.25f)));
        if (tid < 4) {
            reinterpret_cast<float*>(ws + kCwScale)[jl * 4 + tid] = sc[tid];
            if (a.m.inject) {
#pragma unroll
                for (int c = 0; c < 4; ++c) us = __fmaf_rn(sc[c], __fadd_rn(__fadd_rn(u[3 * c], u[3 * c + 1]), u[3 * c + 2]), us);
                a.w_out[(base + jl) * 4 + tid] = __fmul_rn(2.0f, sigmoid(__fmul_rn(us, 0.25f)));
            }
        }
    }
    if constexpr (Q != kNoCodes) codes_of_row<Q>(a, base - kSub + jl, code, mix, dw, r6, red, part);
}
// The codes of the rows [base, live) of a read's last sub-chunk, one CTA per row.
template <int Q>
__global__ void __launch_bounds__(256) hc_codes_kernel(const Read a, const int base, const int ncap, const float r6) {
    __shared__ float red[8], part[8];
    pdl_trigger();
    pdl_wait();
    const int jl = blockIdx.x;
    if (base + jl >= live_rows(a, ncap)) return;
    codes_of_row<Q>(a, base + jl, true, load_mix4(a, jl, threadIdx.x), load_dot_w<Q>(a, threadIdx.x), r6, red, part);
}

// ---- hc_up: the CTAs, warps and tiles of up_kernel, but nothing holds the CTA's warps together. Each of the 11 that hold
// W_up walks the tiles at its own pace and mixes tile T - 1 (two gates per lane and value) between the products of tile T,
// so the tensor cores do not wait for the gates. A twelfth warp stages the tiles by tensor copies, in two rings: the lo rows
// (as up_kernel's TU form has them), and the streams with the scales. It stores the finished rows and prefetches the next
// sub-chunk's.
// Stream c of a stage: the CTA's 44 d in rows of 112 bytes, from the 16-byte bound below them on, the odd streams' 16 bytes
// earlier: the lanes of a warp, on rows 2 apart and two streams, then read different banks.
constexpr int kU4Stages = 3, kU4Warps = kUpWarps + 1, kU4Threads = kU4Warps * 32;
constexpr int kU4Lo = 4 * 4096, kU4Row = 112, kU4Stream = kUpCols * kU4Row, kU4Sc = 4 * kU4Stream, kU4R = kU4Sc + kUpCols * 16;
constexpr int kU4Smem = kU4Stages * (kU4Lo + kU4R) + 1024;   // 94,720 B; 1,024: the swizzle's unit
struct alignas(kMapAlign) UpMaps {
    CUtensorMap lo, r;   // the workspace's lo (boxes 64 x 32), the streams [ncap][8192] BF16 (56 x 32)
};

__global__ void __launch_bounds__(kU4Threads, 1)
    hc_up_kernel(const __grid_constant__ UpMaps um, const Read a, const int base, const int ncap) {
    extern __shared__ __align__(16) uint8_t u4_raw[];
    uint8_t* const slo = u4_raw + ((1024u - (smem_addr(u4_raw) & 1023u)) & 1023u);
    uint8_t* const srr = slo + kU4Stages * kU4Lo;
    // idone[i & 3]: the 11 warps are through with iteration i, the product of tile i and the mix of tile i - 1. No warp gets
    // further ahead of the twelfth than the ring of lo rows, so four barriers never meet in one.
    __shared__ __align__(8) uint64_t lfull[kU4Stages], rfull[kU4Stages], idone[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int q = blockIdx.x * kUpWarps + warp;   // quad; q >= 512: the warp has none
    const bool act = warp < kUpWarps && q < kWidth / 16;
    const int d0 = blockIdx.x * kUpD, dn = min(kUpD, kHidden - d0);   // the CTA's d values
    const int dx = d0 & ~7, od = d0 - dx;                             // where the copies start
    if (tid == kUpWarps * 32) {
        for (int b = 0; b < kU4Stages; ++b) mbar_init(&lfull[b], 1), mbar_init(&rfull[b], 1);
        for (int b = 0; b < 4; ++b) mbar_init(&idone[b], kUpWarps);
    }
    __syncthreads();
    if (warp == kUpWarps) {
        pdl_wait();
        pdl_trigger();   // behind the wait: hc_fold of the next sub-chunk counts on it
        const uint64_t ef = l2_evict_first();
        const float* scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(a.work) + kCwScale);
        auto stage_lo = [&](int tile) {   // one lane
            const int b = tile % kU4Stages;
            mbar_expect_tx(&lfull[b], kU4Lo);
#pragma unroll
            for (int s = 0; s < 4; ++s) tma2d(slo + b * kU4Lo + 4096 * s, &um.lo, 64 * s, kUpCols * tile, &lfull[b]);
        };
        auto stage_r = [&](int tile) {
            const int b = tile % kU4Stages;
            uint8_t* to = srr + b * kU4R;
            mbar_expect_tx(&rfull[b], kU4R);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                tma2d_hint(to + kU4Stream * c, &um.r, kHidden * c + dx - 8 * (c & 1), base + kUpCols * tile, &rfull[b], ef);
            tma_load(to + kU4Sc, scale + 4 * kUpCols * tile, kUpCols * 16, &rfull[b]);
        };
        if (lane == 0) {   // before the live count is known: the workspace has every row, a copy reads zeros past ncap
            for (int tile = 0; tile < kU4Stages; ++tile) stage_lo(tile);
            for (int tile = 0; tile < kU4Stages; ++tile) stage_r(tile);
        }
        const int off = a.mixed && a.mixed_off ? *a.mixed_off : 0;   // Read::mixed_off
        const int all = live_rows(a, ncap), live = min(all - base, kSub), ntile = live > 0 ? (live + kUpCols - 1) / kUpCols : 0;
        const int pf0 = base + kSub + kFoPrefetch, pf1 = min(base + 2 * kSub, all), pfn = (kSub - kFoPrefetch) / (kSub / kUpCols);
        for (int it = 0; it <= ntile && ntile; ++it) {
            if (it < ntile)
                prefetch_rows(a, pf0 + pfn * it, min(pf0 + pfn * (it + 1), pf1), blockIdx.x * 32 + lane, gridDim.x * 32);
            mbar_wait(&idone[it & 3], (uint32_t)(it >> 2) & 1u);
            if (lane == 0 && it + kU4Stages < ntile) stage_lo(it + kU4Stages);
            if (it == 0) continue;
            const int tile = it - 1, jl = kUpCols * tile + lane;
            const uint8_t* sr = srr + tile % kU4Stages * kU4R + lane * kU4Row;
            if (jl < live) {   // the finished rows, in pieces of 8 d from dx on: whole, or the half inside the CTA's d
                uint4 vb[6], vh[6];
#pragma unroll
                for (int p = 0; p < 6; ++p) {
                    if (a.mixed_bf16) vb[p] = *reinterpret_cast<const uint4*>(sr + 2 * kU4Stream + 16 * p);
                    if (a.mixed_f16) vh[p] = *reinterpret_cast<const uint4*>(sr + 3 * kU4Stream + 16 + 16 * p);
                }
                const size_t at = (size_t)(base + jl) * kHidden + dx;
                auto put = [&](uint16_t* dst, const uint4 (&v)[6]) {
#pragma unroll
                    for (int p = 0; p < 6; ++p) {
                        const bool l = 8 * p >= od && 8 * p < od + dn, u = 8 * p + 4 >= od && 8 * p + 4 < od + dn;
                        if (l && u) *reinterpret_cast<uint4*>(dst + at + 8 * p) = v[p];
                        else if (l) *reinterpret_cast<uint2*>(dst + at + 8 * p) = make_uint2(v[p].x, v[p].y);
                        else if (u) *reinterpret_cast<uint2*>(dst + at + 8 * p + 4) = make_uint2(v[p].z, v[p].w);
                    }
                };
                if (a.mixed_bf16) put(a.mixed_bf16, vb);
                if (a.mixed_f16) put(a.mixed_f16, vh);
                if (a.mixed && base + jl + off >= 0)
#pragma unroll
                    for (int p = 0; p < kUpWarps; ++p)
                        if (4 * p < dn) {
                            const uint2 f01 = *reinterpret_cast<const uint2*>(sr + 2 * od + 8 * p);
                            const uint2 f23 = *reinterpret_cast<const uint2*>(sr + kU4Stream + 16 + 2 * od + 8 * p);
                            *reinterpret_cast<uint4*>(a.mixed + at + od + 4 * p) = make_uint4(f01.x, f01.y, f23.x, f23.y);
                        }
            }
            __syncwarp();
            if (lane == 0 && tile + kU4Stages < ntile) stage_r(tile + kU4Stages);
        }
        // copies no warp waited for land before the CTA ends
        for (int tile = ntile; tile < kU4Stages; ++tile) mbar_wait(&lfull[tile], 0), mbar_wait(&rfull[tile], 0);
        return;
    }
    // The quad's W_up fragments (static weights: before the wait), as up_kernel has them.
    uint32_t af[4][4][4];
    const int mc = g >> 2, md = 4 * q + (g & 3);   // the lane's streams mc and mc + 2, its d
    float glo = 0.f, ghi = 0.f;
    if (act) {
        const uint64_t el = l2_evict_last();
        const uint8_t* u8 = reinterpret_cast<const uint8_t*>(a.m.up);
        const size_t row = (size_t)mc * kHidden + md, row8 = row + (size_t)2 * kHidden;
        const uint2 eu0 = __ldg(reinterpret_cast<const uint2*>(u8 + kE4Mat + row * (kRank / 32)));
        const uint2 eu1 = __ldg(reinterpret_cast<const uint2*>(u8 + kE4Mat + row8 * (kRank / 32)));
        const uint32_t g0 = __ldg(a.m.norm + row), g1 = __ldg(a.m.norm + row8);
        uint4 ca[4], cb[4];
#pragma unroll
        for (int s = 0; s < 4; ++s)
            ca[s] = ldw_hint(u8 + row * kRank + 64 * s + 16 * t, el), cb[s] = ldw_hint(u8 + row8 * kRank + 64 * s + 16 * t, el);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 a0, a1, b0, b1;
            const int eb = 8 * (2 * s + (t >> 1));   // exponent byte 2 s + t / 2 of the row
            e4_dec16(ca[s], (uint32_t)(((uint64_t)eu0.y << 32 | eu0.x) >> eb) & 0xFFu, a0, a1);
            e4_dec16(cb[s], (uint32_t)(((uint64_t)eu1.y << 32 | eu1.x) >> eb) & 0xFFu, b0, b1);
            const uint32_t wa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t wb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                af[s][i][0] = wa[2 * i], af[s][i][1] = wb[2 * i], af[s][i][2] = wa[2 * i + 1], af[s][i][3] = wb[2 * i + 1];
        }
        glo = gain(g0), ghi = gain(g1);
    }
    pdl_wait();
    const int live = min(live_rows(a, ncap) - base, kSub), ntile = live > 0 ? (live + kUpCols - 1) / kUpCols : 0;
    if (!ntile) return;
    const int dl = od + 4 * warp + (g & 3);   // the lane's d in a staged row
    // The lane's output words of a row: f32 (g < 4) of d 4 warp + 0, 1 in the place of the warp's own 4 d of stream 0, + 2, 3
    // of stream 1; the bf16 pairs in stream 2's, the f16 pairs in stream 3's.
    const int sp = g < 4 ? g >> 1 : 2 + (g & 1), out = sp * kU4Stream + 16 * (sp & 1) + 2 * (od + 4 * warp) + 4 * (g < 4 ? g & 1 : (g >> 1) & 1);
    float z[4][4], zl[4][4];   // the gates' inputs of tile `it` as its products give them, and of the tile before, being mixed
    auto iteration = [&]<bool PRODUCT, bool MIX>(int it) {   // of tile it, of tile it - 1
        const uint8_t* sb = slo + it % kU4Stages * kU4Lo;
        uint8_t* sr = srr + (it + kU4Stages - 1) % kU4Stages * kU4R;
        const float* sc = reinterpret_cast<const float*>(sr + kU4Sc);
        if constexpr (PRODUCT) mbar_wait(&lfull[it % kU4Stages], (uint32_t)(it / kU4Stages) & 1u);
        if constexpr (MIX) mbar_wait(&rfull[(it - 1) % kU4Stages], (uint32_t)((it - 1) / kU4Stages) & 1u);
        if (act) {
            if constexpr (PRODUCT) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) z[n][v] = 0.f;
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {   // K chunk s of the products, rows 8 s .. + 7 of the mix
                uint4 x0[4], x1[4];
                if constexpr (PRODUCT) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {   // row 8 n + g: (row & 7) = g
                        const uint8_t* br = sb + 4096 * s + (8 * n + g) * 128;
                        x0[n] = *reinterpret_cast<const uint4*>(br + 16 * ((2 * t) ^ g));
                        x1[n] = *reinterpret_cast<const uint4*>(br + 16 * ((2 * t + 1) ^ g));
                    }
                }
                // The mix in four steps, one behind each k16 step of the products: mixed_half_fast and mixed_join, the same
                // operations. lo, hi: streams mc and mc + 2.
                uint32_t rlo[2], rhi[2];
                float slo_[2], shi[2], elo[2], ehi[2], v[2], xhi[2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (PRODUCT) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const uint32_t xw[8] = {x0[n].x, x0[n].y, x0[n].z, x0[n].w, x1[n].x, x1[n].y, x1[n].z, x1[n].w};
                            const uint32_t B[2] = {xw[2 * i], xw[2 * i + 1]};
                            mma_f16(z[n], af[s][i], B);
                        }
                    }
                    if constexpr (MIX) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int r = 8 * s + 2 * t + e;
                            if (i == 0) {
                                const uint8_t* rr = sr + r * kU4Row + 2 * dl + mc * (kU4Stream + 16);
                                rlo[e] = *reinterpret_cast<const uint16_t*>(rr), rhi[e] = *reinterpret_cast<const uint16_t*>(rr + 2 * kU4Stream);
                                slo_[e] = sc[4 * r + mc], shi[e] = sc[4 * r + mc + 2];
                                const float tl = __fmul_rn(zl[s][e], -1.4426950408889634f), th = __fmul_rn(zl[s][2 + e], -1.4426950408889634f);
                                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(elo[e]) : "f"(tl));
                                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ehi[e]) : "f"(th));
                            }
                            if (i == 1) {
                                v[e] = __fmul_rn(__fmul_rn(bf(rlo[e]), slo_[e]), glo), xhi[e] = __fmul_rn(__fmul_rn(bf(rhi[e]), shi[e]), ghi);
                                const float pl = __fadd_rn(1.0f, elo[e]), ph = __fadd_rn(1.0f, ehi[e]);
                                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(elo[e]) : "f"(pl));
                                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(ehi[e]) : "f"(ph));
                            }
                            if (i == 2) {   // lanes g and g + 4 end with the same value
                                const float part = __fmaf_rn(ehi[e], xhi[e], __fmul_rn(elo[e], v[e]));
                                v[e] = mixed_join(part, __shfl_xor_sync(0xffffffffu, part, 16));
                            }
                        }
                        if (i == 3) {   // g < 4 give it as f32, the others in 16 bits, in pairs with lane g ^ 1: even g bf16, odd f16
                            uint32_t word[2];
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const float nb = __shfl_xor_sync(0xffffffffu, v[e], 4);
                                const bool even = (g & 1) == 0;
                                const float lo = even ? v[e] : nb, hi = even ? nb : v[e];
                                word[e] = g < 4 ? __float_as_uint(v[e]) : even ? pack_x<false>(lo, hi) : pack_x<true>(lo, hi);
                            }
                            __syncwarp();   // the warp has read its places in these rows
#pragma unroll
                            for (int e = 0; e < 2; ++e) *reinterpret_cast<uint32_t*>(sr + (8 * s + 2 * t + e) * kU4Row + out) = word[e];
                        }
                    }
                }
            }
            if constexpr (PRODUCT) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) zl[n][v] = z[n][v];
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&idone[it & 3]);
    };
    iteration.template operator()<true, false>(0);
    for (int it = 1; it < ntile; ++it) iteration.template operator()<true, true>(it);
    iteration.template operator()<false, true>(ntile);
}

cudaError_t map2d(CUtensorMap* m, CUtensorMapDataType type, const void* p, size_t cols, size_t rows, size_t pitch, int box_cols, int box_rows,
                  CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE) {
    if (const cudaError_t e = get_encoder(); e != cudaSuccess) return e;
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {pitch};
    const cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows}, es[2] = {1, 1};
    return g_encode(m, type, 2, const_cast<void*>(p), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS
               ? cudaSuccess
               : cudaErrorInvalidValue;
}

cudaError_t setup_fold() {
    cudaError_t e;
    for (auto k : {hc_fold_kernel<Source::kFold, YF32>, hc_fold_kernel<Source::kFold, YB16>, hc_fold_kernel<Source::kStreams, YF32>,
                   hc_fold_kernel<Source::kEmbed, YF32>})
        if ((e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kFoSmem)) != cudaSuccess) return e;
    return cudaFuncSetAttribute(hc_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kU4Smem);
}

// read_chunk at this level. codes, r6: as there.
cudaError_t read_fold(const Read& r, int ncap, int codes, float r6, cudaStream_t stream, bool pdl) {
    constexpr auto U8 = CU_TENSOR_MAP_DATA_TYPE_UINT8, U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16;
    uint8_t* ws = static_cast<uint8_t*>(r.work);
    const uint8_t *down = reinterpret_cast<const uint8_t*>(r.m.down), *inject = reinterpret_cast<const uint8_t*>(r.m.inject);
    FoldMaps fm{};
    UpMaps um{};
    cudaError_t e;
    if ((e = map2d(&fm.w, U8, down, kWidth, kRank, kWidth, 64, kRank)) != cudaSuccess) return e;
    if ((e = map2d(&fm.wx, U8, down + kE4Mat, kWidth / 32, kRank, kWidth / 32, 32, kRank)) != cudaSuccess) return e;
    if (inject) {
        if ((e = map2d(&fm.j, U8, inject, kWidth, 4, kWidth, 256, 4)) != cudaSuccess) return e;
        if ((e = map2d(&fm.jx, U8, inject + kE4Inj, kWidth / 32, 4, kWidth / 32, 32, 4)) != cudaSuccess) return e;
    }
    if ((e = map2d(&um.lo, U16, ws + kCwLo, kRank, kSub, kRank * 2, 64, kUpCols, CU_TENSOR_MAP_SWIZZLE_128B)) != cudaSuccess) return e;
    if ((e = map2d(&um.r, U16, r.R16, kWidth, ncap, kWidth * 2, kU4Row / 2, kUpCols)) != cudaSuccess) return e;
    auto fold = r.src == Source::kFold      ? (r.y16 ? hc_fold_kernel<Source::kFold, YB16> : hc_fold_kernel<Source::kFold, YF32>)
                : r.src == Source::kStreams ? hc_fold_kernel<Source::kStreams, YF32>
                                            : hc_fold_kernel<Source::kEmbed, YF32>;
    auto lo = codes == kQ8     ? hc_lo_kernel<kQ8>
              : codes == kR8   ? hc_lo_kernel<kR8>
              : codes == kX4   ? hc_lo_kernel<kX4>
              : codes == kX4R8 ? hc_lo_kernel<kX4R8>
                               : hc_lo_kernel<kNoCodes>;
    for (int base = 0; base < ncap; base += kSub) {
        const int n = ncap - base < kSub ? ncap - base : kSub;
        if ((e = launch(fold, dim3(kFoParts, (n + kFoRows - 1) / kFoRows), kFoThreads, kFoSmem, stream, pdl, fm, r, base, ncap)) != cudaSuccess)
            return e;
        const int rows = codes != kNoCodes && base ? kSub : n;   // the codes of a whole sub-chunk before this one
        if ((e = launch(lo, dim3(rows), 256, 0, stream, pdl, r, base, ncap, r6)) != cudaSuccess) return e;
        // The codes' values go to the workspace's rows of one sub-chunk: hc_up addresses its 16-bit rows by row of the read
        Read ru = r;
        uint16_t* mix = reinterpret_cast<uint16_t*>(ws + kFoMix) - (ptrdiff_t)base * kHidden;
        if (codes == kQ8 || codes == kR8) ru.mixed_bf16 = mix;
        if (codes == kX4 || codes == kX4R8) ru.mixed_f16 = mix;
        if ((e = launch(hc_up_kernel, dim3(kUpCtas), kU4Threads, kU4Smem, stream, pdl, um, ru, base, ncap)) != cudaSuccess) return e;
    }
    if (codes == kNoCodes) return cudaSuccess;
    const int base = (ncap - 1) / kSub * kSub;
    return launch(codes == kQ8     ? hc_codes_kernel<kQ8>
                  : codes == kR8 ? hc_codes_kernel<kR8>
                  : codes == kX4 ? hc_codes_kernel<kX4>
                                 : hc_codes_kernel<kX4R8>,
                  dim3(ncap - base), 256, 0, stream, pdl, r, base, ncap, r6);
}

}  // namespace
}  // namespace fp4::hc::detail
