// ple.cu - gather and mix of layer 1's PLE block, for windows (up to 32 rows) and prompt chunks (any
// number of rows). Arithmetic in f32 with explicit roundings, fixed reduction orders, nothing that depends on the
// number of rows or on the path.
#include "gpu/chip.h"
#include "kern/hc/device.cuh"
#include "kern/ple/ple.h"

namespace fp4::ple {
namespace {

using namespace fp4::kdev;

constexpr int kGatherThreads = kHeads * 8;    // 16 bytes per thread
constexpr int kGridRows = 4;                  // rows in flight per thread of the persistent gather
constexpr int kMixThreads = 256;              // 8 values of one stream per thread
constexpr int kMixCtas = kMaxWindow * 4;      // CTA (row j, stream s) = (b / 4, b % 4), at most (grid barrier)
constexpr int kMixPerSm = (kMixCtas + gpu::kSMs - 1) / gpu::kSMs;   // the barrier wants them all at once: a bound for the registers

// ---- gather -------------------------------------------------------------------------------------------------------
// The pieces both gather kernels share, so the one-CTA-per-row form and the persistent form give the same bits.

// scale * E4M3(b), exact in f32 (an integer below 316 times a power of two). 0x7F / 0xFF are NaN.
__device__ __forceinline__ void fill_lut(float* lut, const float scale) {
    for (int b = threadIdx.x; b < 256; b += kGatherThreads) {
        const int e = (b >> 3) & 15, m = b & 7;
        float v = e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 10);
        if ((b & 0x7F) == 0x7F) v = __int_as_float(0x7fc00000);
        lut[b] = __fmul_rn((b & 0x80) ? -v : v, scale);
    }
}

// The hash: c2 = EOS when p1 is EOS; products below 2^63, XOR, remainder by the head's prime P (offset O; both
// passed in, so the persistent form loads them once).
__device__ __forceinline__ uint64_t table_row(const Consts& c, const uint64_t P, const uint64_t O, const Row r,
                                              const int h) {
    const uint64_t x0 = (uint32_t)r.id, c1 = (uint32_t)r.prev1, c2 = r.prev1 == kEos ? (uint64_t)kEos : (uint32_t)r.prev2;
    uint64_t mixed = (x0 * c.m[0]) ^ (c1 * c.m[1]);
    if (h >= 8) mixed ^= c2 * c.m[2];
    return mixed % P + O;
}

// This thread's 16 bytes of table row g (head h, piece part) as 16 BF16 values into row j of e.
__device__ __forceinline__ void store_part(uint16_t* e, int32_t* gout, const float* lut, const int j, const int h,
                                           const int part, const uint64_t g, const uint4 v) {
    const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        o[2 * i] = pack_bf16(lut[wv[i] & 0xFF], lut[(wv[i] >> 8) & 0xFF]),
        o[2 * i + 1] = pack_bf16(lut[(wv[i] >> 16) & 0xFF], lut[wv[i] >> 24]);
    uint4* dst = reinterpret_cast<uint4*>(e + (size_t)j * kHidden + 128 * h + 16 * part);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    if (gout && part == 0) gout[j * kHeads + h] = (int32_t)g;
}

// Gather::staged: the host already hashed the rows and put their table rows of kRow bytes side by side, so the address needs
// no hash and g stays 0. A template, so the kernel without it (kStaged false) carries none of its code.
template <bool kStaged, int kRow = kRowBytes>
__device__ __forceinline__ const uint8_t* row_src(const Gather& a, const uint64_t P, const uint64_t O, const int j,
                                                  const int h, uint64_t& g) {
    if constexpr (kStaged) {
        g = 0;
        return a.staged + ((size_t)j * kHeads + h) * kRow;
    } else {
        g = table_row(a.c, P, O, a.rows[j], h);
        return a.table + g * kRow;
    }
}

template <bool kStaged>
__global__ void __launch_bounds__(kGatherThreads) gather_kernel(const Gather a, const int ncap) {
    __shared__ float lut[256];
    const int tid = threadIdx.x, j = blockIdx.x;
    pdl_trigger();
    fill_lut(lut, a.c.scale);
    __syncthreads();
    // All of it before the wait: the rows, their count and the staged bytes are host-written (the round's
    // first kernel copied them, without an early trigger), the table is constant, and e / g are read only by the
    // products after this kernel. The wait then only keeps completion transitive.
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    if (j < W) {
        const int h = tid >> 3, part = tid & 7;
        uint64_t g;
        const uint8_t* src = row_src<kStaged>(a, a.c.P[h], a.c.O[h], j, h, g);
        store_part(a.e, a.g, lut, j, h, part, g, *reinterpret_cast<const uint4*>(src + 16 * part));
    }
    pdl_wait();
}

// Persistent form (gather_grid): the CTAs walk the rows in groups of kGridRows, every thread with kGridRows table loads in
// flight before it converts any.
template <bool kStaged>
__global__ void __launch_bounds__(kGatherThreads) gather_grid_kernel(const Gather a, const int ncap) {
    __shared__ float lut[256];
    const int tid = threadIdx.x;
    pdl_trigger();
    fill_lut(lut, a.c.scale);
    __syncthreads();
    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    const int h = tid >> 3, part = tid & 7;
    const uint64_t P = a.c.P[h], O = a.c.O[h];
    for (int j0 = blockIdx.x * kGridRows; j0 < W; j0 += gridDim.x * kGridRows) {
        uint64_t g[kGridRows];
        uint4 v[kGridRows];
#pragma unroll
        for (int k = 0; k < kGridRows; ++k) {
            g[k] = 0, v[k] = make_uint4(0u, 0u, 0u, 0u);
            if (j0 + k < W) v[k] = *reinterpret_cast<const uint4*>(row_src<kStaged>(a, P, O, j0 + k, h, g[k]) + 16 * part);
        }
#pragma unroll
        for (int k = 0; k < kGridRows; ++k)
            if (j0 + k < W) store_part(a.e, a.g, lut, j0 + k, h, part, g[k], v[k]);
    }
}

// A 5- or 4-bit table (Gather::values), for windows (kRows 1: one CTA per row) and for the persistent grid (kGridRows in
// flight). Each thread takes 16 values: their codes and scale byte from one table row (one page walk), then 16 look-ups
// among its scale's values. Everything before the wait, as in gather_kernel.
template <int kRows, int kBits, bool kStaged>
__global__ void __launch_bounds__(kGatherThreads) gather_codes_kernel(const Gather a, const int ncap) {
    constexpr int kHead = kBits == 5 ? 4 : 8, kRow = kHead + 16 * kBits;   // code_scale_bytes, code_row_bytes
    const int tid = threadIdx.x, h = tid >> 3, part = tid & 7;
    pdl_trigger();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    const uint64_t P = a.c.P[h], O = a.c.O[h];
    for (int j0 = blockIdx.x * kRows; j0 < W; j0 += gridDim.x * kRows) {
        uint64_t g[kRows];
        uint2 c[kRows];
        uint32_t s[kRows], high[kRows];   // high: the fifth bits
#pragma unroll
        for (int k = 0; k < kRows; ++k) {
            g[k] = 0, c[k] = make_uint2(0u, 0u), s[k] = 0, high[k] = 0;
            if (j0 + k >= W) continue;
            const uint8_t* row = row_src<kStaged, kRow>(a, P, O, j0 + k, h, g[k]);
            s[k] = row[part * kHead >> 3];
            const uint8_t* low = row + kHead + 8 * part;
            if constexpr (kBits == 5) {   // rows of 84 bytes: aligned to 4
                c[k] = make_uint2(reinterpret_cast<const uint32_t*>(low)[0], reinterpret_cast<const uint32_t*>(low)[1]);
                high[k] = *reinterpret_cast<const uint16_t*>(row + kHead + 64 + 2 * part);
            } else {
                c[k] = *reinterpret_cast<const uint2*>(low);
            }
        }
#pragma unroll
        for (int k = 0; k < kRows; ++k) {
            if (j0 + k >= W) continue;
            const uint16_t* v = a.values + (s[k] << kBits);
            uint32_t o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // one byte: two values
                const uint32_t b = (i < 4 ? c[k].x : c[k].y) >> (8 * (i & 3));
                uint32_t lo = b & 15, hi = (b >> 4) & 15;
                if constexpr (kBits == 5) lo |= (high[k] >> (2 * i) & 1) << 4, hi |= (high[k] >> (2 * i + 1) & 1) << 4;
                o[i] = v[lo] | static_cast<uint32_t>(v[hi]) << 16;
            }
            uint4* dst = reinterpret_cast<uint4*>(a.e + (size_t)(j0 + k) * kHidden + 128 * h + 16 * part);
            dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
            dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
            if (a.g && part == 0) a.g[(j0 + k) * kHeads + h] = (int32_t)g[k];
        }
    }
    pdl_wait();
}

// ---- mix ----------------------------------------------------------------------------------------------------------

// 8 f32 (32 bytes) in one load, at L2 (ldcg4's cache operator). Two 16-byte loads 16 bytes apart per lane, 32 bytes
// between lanes, would ask for every 32-byte sector twice; one 32-byte load per lane asks once (as hc chunk.cu's
// ldcg8). Every caller's address is 32-byte aligned: 8 channels per thread from row starts of 8,192 / 2,048
// floats in buffers aligned to 256 bytes (engine arena, cudaMalloc).
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    asm volatile("ld.global.cg.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                 : "l"(p)
                 : "memory");   // not moved ahead of the window's grid barrier
}
// 8 BF16 stream values (Mix::R16) in one 16-byte load at L2; 16-byte aligned like load8's addresses.
__device__ __forceinline__ uint4 load16(const uint16_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
// 8 f32 in one 32-byte store (aligned as load8's addresses): whole sectors per instruction instead of half ones.
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
                 "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7])
                 : "memory");
}
__device__ __forceinline__ void gains8(const uint16_t* p, float (&v)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = __fadd_rn(1.0f, bf_lo(w[i])), v[2 * i + 1] = __fadd_rn(1.0f, bf_hi(w[i]));
}

// Sum over the CTA in a fixed order: xor tree in each warp, then the 8 warp sums in warp order (every thread does
// the same additions, so all hold the same bits).
template <int NV>
__device__ __forceinline__ void cta_sum(float (&v)[NV], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NV; ++k) {
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v[k] = __fadd_rn(v[k], __shfl_xor_sync(0xffffffffu, v[k], o));
        if (lane == 0) red[warp * NV + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        float s = red[k];
#pragma unroll
        for (int w = 1; w < kMixThreads / 32; ++w) s = __fadd_rn(s, red[w * NV + k]);
        v[k] = s;
    }
}

// Row j's inputs at one thread's 8 channels: channels c0 .. c0 + 7 of the four streams, d0 .. d0 + 7 of its stream s.
struct RowIn {
    float H[8], y[8], K[8], V[8], w;
};
__device__ __forceinline__ void floats(const uint4& u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = bf_lo(w[i]), v[2 * i + 1] = bf_hi(w[i]);
}
// R16 (Mix::R16 set): BF16 streams, and y in f32 or in BF16 (Mix::y16); a template flag, so that the f32 kernels (windows,
// every other chunk) carry none of its code.
template <bool R16>
__device__ __forceinline__ bool folds(const Mix& a) {
    return R16 ? a.y || a.y16 : a.y != nullptr;
}
template <bool R16>
__device__ __forceinline__ void load_row(const Mix& a, const int j, const int s, const int d0, RowIn& in) {
    const int c0 = s * kHidden + d0;
    const bool y16 = R16 && a.y16;
    uint4 h{}, y{};   // turned into floats behind the last load: a conversion waits for its load
    if constexpr (R16) h = load16(a.R16 + (size_t)j * kWidth + c0);
    else load8(a.R + (size_t)j * kWidth + c0, in.H);
    if (folds<R16>(a)) {
        if (y16) y = load16(a.y16 + (size_t)j * kHidden + d0);
        else load8(a.y + (size_t)j * kHidden + d0, in.y);
        in.w = a.w_in[j * 4 + s];
    }
    load8(a.K + (size_t)j * kWidth + c0, in.K);
    load8(a.V + (size_t)j * kHidden + d0, in.V);
    if constexpr (R16) floats(h, in.H);
    if (y16) floats(y, in.y);
}

// The gate of one row and stream, thread tid's 8 channels: H = R + w y (in place in in.H), G = sg V and N, G normed.
template <bool R16>
__device__ __forceinline__ void gate(const Mix& a, RowIn& in, const float (&gk)[8], const float (&gq)[8], const float (&gc)[8],
                                     float (&G)[8], float (&N)[8], float* red1, float* red2) {
    float(&H)[8] = in.H;
    if (folds<R16>(a)) {
#pragma unroll
        for (int i = 0; i < 8; ++i)   // BF16 streams: the fold rounded as hc's chunk read rounds it (fold16)
            H[i] = R16 ? round_bf16(__fmaf_rn(in.w, round_bf16(in.y[i]), H[i])) : __fmaf_rn(in.w, in.y[i], H[i]);
    }
    // The norms of key and query and their dot in one pass: sum K^2, sum H^2, sum (K gk)(H gq); the factors
    // leave the sum.
    float v3[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v3[0] = __fmaf_rn(in.K[i], in.K[i], v3[0]);
        v3[1] = __fmaf_rn(H[i], H[i], v3[1]);
        v3[2] = __fmaf_rn(__fmul_rn(in.K[i], gk[i]), __fmul_rn(H[i], gq[i]), v3[2]);
    }
    cta_sum(v3, red1);
    const float rk = __frsqrt_rn(__fadd_rn(__fmul_rn(v3[0], 1.0f / kHidden), 1e-6f));
    const float rq = __frsqrt_rn(__fadd_rn(__fmul_rn(v3[1], 1.0f / kHidden), 1e-6f));
    const float z = __fdiv_rn(__fmul_rn(__fmul_rn(v3[2], rk), rq), 45.254833995939045f);
    // The gate: u = sign(z) sqrt(max(|z|, 1e-6)), 0 for z = 0; sg = sigmoid(u), G = sg V.
    const float u = z == 0.f ? 0.f : copysignf(__fsqrt_rn(fmaxf(fabsf(z), 1e-6f)), z);
    const float sg = sigmoid(u);
    float v1[1] = {0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) G[i] = __fmul_rn(sg, in.V[i]), v1[0] = __fmaf_rn(G[i], G[i], v1[0]);
    cta_sum(v1, red2);
    const float rg = __frsqrt_rn(__fadd_rn(__fmul_rn(v1[0], 1.0f / kHidden), 1e-6f));
#pragma unroll
    for (int i = 0; i < 8; ++i) N[i] = __fmul_rn(__fmul_rn(G[i], rg), gc[i]);
}

// The dilated conv of 8 channels, fed with N of one sequence's positions t - 9, t - 6, t - 3 and t in this order, or on
// and on along t, t + 3, t + 6, ..: A = w0 N(t-9) + w1 N(t-6) + w2 N(t-3) + w3 N(t), summed from the oldest tap. The
// thread keeps the three sums begun so far instead of the three N; each N takes the same steps in the same order.
struct Conv {
    uint4 cw[4];   // channel i has taps 4 i .. 4 i + 3
    float p1[8], p2[8], p3[8];   // w0 N(t-3); w0 N(t-6) + w1 N(t-3); w0 N(t-9) + w1 N(t-6) + w2 N(t-3)
    __device__ __forceinline__ Conv(const uint16_t* conv, const int c0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) cw[i] = __ldg(reinterpret_cast<const uint4*>(conv + (size_t)c0 * 4) + i);
#pragma unroll
        for (int i = 0; i < 8; ++i) p1[i] = p2[i] = p3[i] = 0.f;
    }
    __device__ __forceinline__ float out(const int i, const float n) const {
        return __fmaf_rn(bf_hi(reinterpret_cast<const uint32_t*>(cw)[2 * i + 1]), n, p3[i]);
    }
    __device__ __forceinline__ void push(const float (&n)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w01 = reinterpret_cast<const uint32_t*>(cw)[2 * i], w23 = reinterpret_cast<const uint32_t*>(cw)[2 * i + 1];
            p3[i] = __fmaf_rn(bf_lo(w23), n[i], p2[i]);
            p2[i] = __fmaf_rn(bf_hi(w01), n[i], p1[i]);
            p1[i] = __fmul_rn(bf_lo(w01), n[i]);
        }
    }
};
__device__ __forceinline__ float* ring_row(const Mix& a, const int slot, const int pos) {
    return a.ring + ((size_t)slot * a.ring_rows + pos % a.ring_rows) * kWidth;
}
// The sums before position pos of a slot whose three taps are in its ring; positions < 0 are 0.
__device__ __forceinline__ void history(const Mix& a, Conv& conv, const int slot, const int pos, const int c0) {
#pragma unroll
    for (int k = 3; k >= 1; --k) {
        float n[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (pos - 3 * k >= 0) load8(ring_row(a, slot, pos - 3 * k) + c0, n);
        conv.push(n);
    }
}
// H' = H + (G + silu(A)) of row j
template <bool R16>
__device__ __forceinline__ void store_row(const Mix& a, const int j, const int c0, const float (&H)[8], const float (&G)[8],
                                          const float (&N)[8], const Conv& conv) {
    float out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __fadd_rn(H[i], __fadd_rn(G[i], silu(conv.out(i, N[i]))));
    if constexpr (R16)
        *reinterpret_cast<uint4*>(a.R16 + (size_t)j * kWidth + c0) =
            make_uint4(pack_bf16(out[0], out[1]), pack_bf16(out[2], out[3]), pack_bf16(out[4], out[5]), pack_bf16(out[6], out[7]));
    else
        store8(a.R + (size_t)j * kWidth + c0, out);
}

// A window: CTA (row, stream) of the rows base .. base + gridDim.x / 4 - 1, at most kMaxWindow of them.
template <bool R16>
__global__ void __launch_bounds__(kMixThreads, kMixPerSm) mix_kernel(const Mix a, const int base, const int ncap) {
    __shared__ float red1[8 * 3], red2[8];
    const int j = base + (blockIdx.x >> 2), s = blockIdx.x & 3;
    const int d0 = 8 * threadIdx.x, c0 = s * kHidden + d0;   // this thread's 8 channels
    pdl_trigger();
    float gk[8], gq[8], gc[8];
    gains8(a.w.norm_key + c0, gk);
    gains8(a.w.norm_query + c0, gq);
    gains8(a.w.norm_conv + c0, gc);
    Conv conv(a.w.conv, c0);
    pdl_wait();
    const bool on = j < min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    RowIn in;
    float G[8], N[8];
    Row r{};
    if (on) {
        r = a.rows[j];
        load_row<R16>(a, j, s, d0, in);
        gate<R16>(a, in, gk, gq, gc, G, N, red1, red2);
        store8(ring_row(a, r.slot, r.pos) + c0, N);
    }
    // Every N of this window is in the ring before any row reads its taps (rows of the same window 3, 6, 9 back).
    grid_sync(static_cast<unsigned*>(a.work));
    if (!on) return;
    history(a, conv, r.slot, r.pos, c0);
    store_row<R16>(a, j, c0, in.H, G, N, conv);
}

// A prompt chunk: every row is read once. A CTA takes one stream of every third row of a tile (its chain): the taps of a
// row are the chain's rows before it, whose N went through the CTA's registers. Only the chain's first three rows need
// more: the last three of the tile before (their gates are computed twice) or, where a sequence begins, its slot's ring.
constexpr int kWindowsMost = 4 * kMaxWindow;   // up to so many rows windows are faster than a walk with its short chains
constexpr int kWalkTiles = gpu::kSMs * 2 / 12 > 0 ? gpu::kSMs * 2 / 12 : 1, kWalkCtas = kWalkTiles * 3 * 4;   // two CTAs per SM

template <bool R16>
__global__ void __launch_bounds__(kMixThreads, 2) walk_kernel(const Mix a, const int ncap, const bool parked) {
    __shared__ float red1[8 * 3], red2[8];
    const int s = blockIdx.x & 3, chain = blockIdx.x >> 2;
    const int d0 = 8 * threadIdx.x, c0 = s * kHidden + d0;
    pdl_trigger();
    float gk[8], gq[8], gc[8];
    gains8(a.w.norm_key + c0, gk);
    gains8(a.w.norm_query + c0, gq);
    gains8(a.w.norm_conv + c0, gc);
    Conv conv(a.w.conv, c0);
    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    const int T = 3 * ((W + 3 * kWalkTiles - 1) / (3 * kWalkTiles));   // rows of a tile
    const int tile = chain / 3, j0 = tile * T + chain % 3, end = min((tile + 1) * T, W);
    RowIn in;
    float G[8], N[8];
    int slot = -1;   // the sequence whose sums conv holds
    // The sums before row r, whose chain comes from another sequence (or from nowhere): from its slot's ring.
    auto enter = [&](const Row& r) {
        if (r.slot != slot) history(a, conv, r.slot, r.pos, c0);
        slot = r.slot;
    };
    if (j0 < end) {
        for (int j = max(j0 - 9, chain % 3); j < j0; j += 3) {   // (T is a multiple of 3: the chain's rows of the tile before)
            const Row r = a.rows[j];
            if (j == j0 - 9) slot = r.slot;   // only its N counts
            else enter(r);
            load_row<R16>(a, j, s, d0, in);
            gate<R16>(a, in, gk, gq, gc, G, N, red1, red2);
            conv.push(N);
        }
        enter(a.rows[j0]);
    }
    // From here on rows and rings are overwritten: every chain has what it needs of the tile before and of the rings.
    grid_sync(static_cast<unsigned*>(a.work));
    if (j0 >= end) return;
    for (int j = j0; j < end; j += 3) {
        const Row r = a.rows[j];
        enter(r);
        load_row<R16>(a, j, s, d0, in);
        gate<R16>(a, in, gk, gq, gc, G, N, red1, red2);
        store_row<R16>(a, j, c0, in.H, G, N, conv);
        conv.push(N);
        // N for the rows that come after this call: into the ring, or (parked) the last ring_rows of each sequence into
        // the row's place in K, which nobody reads again.
        if (!parked) store8(ring_row(a, slot, r.pos) + c0, N);
        else if (j + a.ring_rows >= W || a.rows[j + a.ring_rows].slot != slot) store8(a.K + (size_t)j * kWidth + c0, N);
    }
}

// After a walk longer than the rings: the parked N go to their slots' rings. (The walk itself must not write there: a
// sequence that begins in the middle of the rows reads its ring after the barrier.)
constexpr int kUnparkCtas = gpu::kSMs;
__global__ void __launch_bounds__(kMixThreads) unpark_kernel(const Mix a, const int ncap) {
    __shared__ bool mine[kMixThreads];
    const int tid = threadIdx.x;
    pdl_trigger();
    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    for (int b = blockIdx.x; b < W; b += kUnparkCtas * kMixThreads) {   // rows b, b + kUnparkCtas, ..: a thread looks at one each
        const int jt = b + tid * kUnparkCtas;
        mine[tid] = jt < W && (jt + a.ring_rows >= W || a.rows[jt + a.ring_rows].slot != a.rows[jt].slot);
        __syncthreads();
        for (int t = 0; t < kMixThreads; ++t) {
            if (!mine[t]) continue;
            const int j = b + t * kUnparkCtas;
            const Row r = a.rows[j];
            const float* src = a.K + (size_t)j * kWidth;
            float* dst = ring_row(a, r.slot, r.pos);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                float v[8];
                load8(src + s * kHidden + 8 * tid, v);
                store8(dst + s * kHidden + 8 * tid, v);
            }
        }
        __syncthreads();
    }
}

template <class K, class... A>
cudaError_t launch(K kernel, int grid, int threads, cudaStream_t stream, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace

cudaError_t gather_rows(const Gather& a, int ncap, cudaStream_t stream, bool pdl) {
    if (ncap < 1) return cudaErrorInvalidValue;
    if (a.values && a.staged) return cudaErrorInvalidValue;
    if (a.values) return launch(a.bits == 5 ? gather_codes_kernel<1, 5, false> : gather_codes_kernel<1, 4, false>, ncap, kGatherThreads, stream, pdl, a, ncap);
    if (a.staged) return launch(gather_kernel<true>, ncap, kGatherThreads, stream, pdl, a, ncap);
    return launch(gather_kernel<false>, ncap, kGatherThreads, stream, pdl, a, ncap);
}
cudaError_t gather(const Gather& a, cudaStream_t stream, bool pdl) { return gather_rows(a, kMaxRows, stream, pdl); }
cudaError_t gather_grid(const Gather& a, int ncap, int ctas, cudaStream_t stream, bool pdl) {
    if (ncap < 1 || ctas < 1) return cudaErrorInvalidValue;
    const int need = (ncap + kGridRows - 1) / kGridRows, grid = ctas < need ? ctas : need;   // more CTAs than row groups would only idle
    auto go = [&](auto kernel) { return launch(kernel, grid, kGatherThreads, stream, pdl, a, ncap); };
    if (a.values && a.staged) return go(a.bits == 5 ? gather_codes_kernel<kGridRows, 5, true> : gather_codes_kernel<kGridRows, 4, true>);
    if (a.values) return go(a.bits == 5 ? gather_codes_kernel<kGridRows, 5, false> : gather_codes_kernel<kGridRows, 4, false>);
    return go(a.staged ? gather_grid_kernel<true> : gather_grid_kernel<false>);
}

size_t workspace_bytes() { return 128; }

cudaError_t setup() {
    int sms = 0, dev = 0;
    cudaError_t e;
    if ((e = cudaGetDevice(&dev)) != cudaSuccess) return e;
    if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return e;
    auto resident = [&](auto kernel, int ctas) {
        int per_sm = 0;
        if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kMixThreads, 0);
        if (e == cudaSuccess && per_sm * sms < ctas) e = cudaErrorCooperativeLaunchTooLarge;
    };
    resident(mix_kernel<false>, kMixCtas), resident(mix_kernel<true>, kMixCtas);
    resident(walk_kernel<false>, kWalkCtas), resident(walk_kernel<true>, kWalkCtas);
    return e;
}

cudaError_t mix_rows(const Mix& a, int ncap, cudaStream_t stream, bool pdl) {
    if (ncap < 1 || a.ring_rows < 9 + (ncap < kMaxWindow ? ncap : kMaxWindow)) return cudaErrorInvalidValue;
    cudaError_t e;
    if (ncap <= kWindowsMost) {
        for (int base = 0; base < ncap; base += kMaxWindow) {
            const int n = ncap - base < kMaxWindow ? ncap - base : kMaxWindow;
            if ((e = launch(a.R16 ? mix_kernel<true> : mix_kernel<false>, 4 * n, kMixThreads, stream, pdl, a, base, ncap)) != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    const bool parked = ncap > a.ring_rows - 9;   // else no two of the positions it reads and writes share a ring row
    if ((e = launch(a.R16 ? walk_kernel<true> : walk_kernel<false>, kWalkCtas, kMixThreads, stream, pdl, a, ncap, parked)) != cudaSuccess) return e;
    return parked ? launch(unpark_kernel, kUnparkCtas, kMixThreads, stream, pdl, a, ncap) : cudaSuccess;
}

cudaError_t mix(const Mix& a, cudaStream_t stream, bool pdl) { return mix_rows(a, kMaxRows, stream, pdl); }

}  // namespace fp4::ple
