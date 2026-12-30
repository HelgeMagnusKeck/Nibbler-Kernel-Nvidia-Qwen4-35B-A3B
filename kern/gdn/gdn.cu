// Gated DeltaNet kernels: prep (conv + SiLU + q/k L2 norm + gates), window (serial step over a slot's rows with the
// state in registers, then the gated RMS norm), commit (replay of the kept rows), chunk (prep fused into an in-place
// window, for prompts). One step function for all, built with --fmad=false and explicit __fmaf_rn / __ffma2_rn, so a
// row's bits never depend on the window or chunk it runs in. chunk_wy reads long prompts, 16 rows at a time on tensor cores.
#include "kern/gdn/gdn.h"

#include "kern/prod/k8m.cuh"
#include "kern/prod/q8g.cuh"

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace fp4::gdn {
namespace {

// Scan kernels (window, commit, chunk): 8 consumer warps hold the state of one value head and run the step; 4 producer
// warps fill a two-stage shared-memory pipeline of kTile rows with the step inputs and do the gated RMS norm of the
// finished rows. The numbers here are the fastest measured.
constexpr int kTile = 8;                    // rows per pipeline stage
constexpr int kCons = 256;                  // consumer threads: 32 column quads x 8 row lanes
constexpr int kProd = 128;                  // producer threads
constexpr int kThreads = kCons + kProd;
constexpr int kBarFull = 1, kBarEmpty = 3, kBarProd = 5;   // named barriers (+ stage); 0 is __syncthreads
constexpr bool kEarly = true;               // load S before griddepcontrol.wait (measured faster)

enum Mode { kWindowMode, kCommitMode, kChunkMode };

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
// f16 bits as f32 (exact)
__device__ __forceinline__ float f16f(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float rn16(float v) {   // rounded to f16 (RN), as f32
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return f16f(h);
}
// The two f16 values of a word (low half = lower index) as f32: one conversion each, the halves are not cut out first
__device__ __forceinline__ float f16lo(uint32_t w) {
    float f;
    asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;\n}" : "=f"(f) : "r"(w));
    return f;
}
__device__ __forceinline__ float f16hi(uint32_t w) {
    float f;
    asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, h;\n}" : "=f"(f) : "r"(w));
    return f;
}
// Two f32 to one bf16x2 word, round to nearest even (prod's pack_bf16); `lo` in the low half.
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
// The same pair as f16(bf16(v)) (the 4-bit out_proj's input; prod.h prod_round_rows_bh), `lo` in the low half.
__device__ __forceinline__ uint32_t bh2(float lo, float hi) {
    const uint32_t b = bf16x2(lo, hi);
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(__uint_as_float(b & 0xFFFF0000u)), "f"(__uint_as_float(b << 16)));
    return d;
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// Row handoff (gdn.h Layer::ready): the warp of channel group g has stored rows row .. row + n - 1 (n <= 16); raise
// the flags of their consumers (q, k: the two value heads of the key head; v: its value head). The warp barrier makes
// every lane's stores part of the releasing lane's release.
__device__ __forceinline__ void raise_rows(unsigned* ready, int g, int row, int n, int lane) {
    __syncwarp();
    if (g < 32) {
        const int i = lane >> 1, c = lane & 1;
        const int f = g < 16 ? kReadyQ + 2 * g : kReadyK + 2 * (g - 16);
        if (i < n) st_release(ready + (size_t)(row + i) * kReadyFlags + f + c, 1u);
    } else if (lane < n) {
        st_release(ready + (size_t)(row + lane) * kReadyFlags + kReadyV + (g - 32), 1u);
    }
}
constexpr unsigned kRowsDone = 0x40000000u;   // = kern::kRowsDone (prod.h)
constexpr int kPublishRows = 64;              // progress words move in steps of 64 rows (the gated tiles take 128)
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

// DSMEM and mbarriers for the shared q / k of the chunk scan (SHARE, below).
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
// The shared::cluster address of the same variable in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void st_cluster4(uint32_t a, float4 v) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
__device__ __forceinline__ void mbar_init(unsigned long long* b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
// Arrival on a barrier of the other CTA; release: this thread's stores before it (the waiter acquires).
__device__ __forceinline__ void mbar_arrive_rel_cl(uint32_t a) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
// Wait for the phase of the given parity of a barrier in this CTA, acquire at cluster scope.
__device__ __forceinline__ void mbar_wait_cl(unsigned long long* b, uint32_t parity) {
    const uint32_t a = smem_u32(b);
    uint32_t ok;
    do {
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(a), "r"(parity)
            : "memory");
    } while (!ok);
}

// 1 / (1 + e^-x) with the accurate expf (no fast math anywhere in this file).
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// 1 / d for d in [1, 2^126): MUFU.RCP and one Newton step. Equal to __fdiv_rn(1, d) for every float of that range
// (checked exhaustively on this GPU).
__device__ __forceinline__ float rcp_in_range(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return __fmaf_rn(r, __fmaf_rn(-d, r, 1.f), r);
}
// 1 / sqrt(x) for a normal x: rsqrtf without its case for the others, the same bits (checked likewise from 1e-6 on).
__device__ __forceinline__ float rsqrt_normal(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// 1 + e^-x for |x| < 87, the bits of 1 + expf(-x) (checked likewise). e^-x = 2^i 2^f as expf makes it, i = floor(-x / ln 2),
// but 2^i goes into the exponent by an integer addition: j = 1.5 2^23 + 512 + i, whose bits shifted left by 23 are i there.
__device__ __forceinline__ float one_plus_exp_neg(float x) {
    constexpr float kLog2e = 1.44269502f, kLog2eLow = 1.92596303e-8f, kI = 12582912.f + 512.f;
    float t, j, m;
    asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(t) : "f"(x), "f"(-kLog2e / 252.f), "f"(0.5f));   // (-x / ln 2 + 126) / 252
    asm("fma.rm.f32 %0, %1, %2, %3;" : "=f"(j) : "f"(t), "f"(252.f), "f"(kI - 126.f));
    float f = __fmaf_rn(x, -kLog2e, __fsub_rn(kI, j));
    f = __fmaf_rn(x, -kLog2eLow, f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(m) : "f"(f));
    return __fadd_rn(1.f, __uint_as_float((__float_as_uint(j) << 23) + __float_as_uint(m)));
}
// sigm of N values, same bits. __fdiv_rn branches to a slow path per call, and every branch ends a block the
// scheduler cannot overlap: N sigmoids in a row ran as N serial latency chains. Here they run branch-free, and one
// branch per batch takes sigm itself for the rare |x| >= 87 or NaN.
template <int N>
__device__ __forceinline__ void sigm_n(const float (&x)[N], float (&y)[N]) {
    bool ok = true;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        ok &= fabsf(x[i]) < 87.f;
        y[i] = rcp_in_range(one_plus_exp_neg(x[i]));
    }
    if (__builtin_expect(!ok, 0)) {
#pragma unroll
        for (int i = 0; i < N; ++i) y[i] = sigm(x[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Per-row input math, shared by prep and the chunk producers so both give the same bits.
// A warp owns one 128-channel group, lane l the channels c0 = 128 g + 4 l .. + 3.

__device__ __forceinline__ void load_conv(const uint16_t* conv, int c0, float (&cw)[4][kTaps]) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(conv + (size_t)c0 * kTaps);
    const uint4 w1 = *reinterpret_cast<const uint4*>(conv + (size_t)c0 * kTaps + 8);
    const uint32_t u[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int t = 0; t < kTaps; ++t) {
            const uint32_t word = u[(e * kTaps + t) >> 1];
            cw[e][t] = bf16f((uint16_t)(((e * kTaps + t) & 1) ? word >> 16 : word & 0xffffu));
        }
}

// Conv of N consecutive rows, taps oldest to newest, then SiLU: row r uses (x[r - 3], .., x[r]) with x[-3..-1] =
// h[0..2]. All N rows at once, so their sigmoids and shuffle trees overlap.
template <int N>
__device__ __forceinline__ void conv_silu_n(const float (&cw)[4][kTaps], const float4 (&h)[3], const float4 (&x)[N],
                                            float (&y)[N][4]) {
    float u[N * 4], sg[N * 4];
#pragma unroll
    for (int r = 0; r < N; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float xs[kTaps];
#pragma unroll
            for (int t = 0; t < kTaps; ++t) {
                const int i = r + t - (kTaps - 1);
                xs[t] = i < 0 ? (&h[i + 3].x)[e] : (&x[i].x)[e];
            }
            float a = __fmul_rn(cw[e][0], xs[0]);
            a = __fmaf_rn(cw[e][1], xs[1], a);
            a = __fmaf_rn(cw[e][2], xs[2], a);
            u[4 * r + e] = __fmaf_rn(cw[e][3], xs[3], a);
        }
    sigm_n(u, sg);
#pragma unroll
    for (int r = 0; r < N; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) y[r][e] = __fmul_rn(u[4 * r + e], sg[4 * r + e]);
}

// The sum of the squares of a 128-channel group per row (fixed shuffle tree over the warp), N rows interleaved: a lane's four
// values, then the lanes 16, 8, 4, 2 and 1 apart.
__device__ __forceinline__ float sq_sum4(const float (&y)[4]) {
    return __fmaf_rn(y[3], y[3], __fmaf_rn(y[2], y[2], __fmaf_rn(y[1], y[1], __fmul_rn(y[0], y[0]))));
}
template <int N>
__device__ __forceinline__ void sq_sum_n(const float (&y)[N][4], float (&ss)[N]) {
#pragma unroll
    for (int r = 0; r < N; ++r) ss[r] = sq_sum4(y[r]);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1)
#pragma unroll
        for (int r = 0; r < N; ++r) ss[r] = __fadd_rn(ss[r], __shfl_xor_sync(0xffffffffu, ss[r], o));
}
template <int N>
__device__ __forceinline__ void l2_inv_n(const float (&y)[N][4], float (&inv)[N]) {
    float ss[N];
    sq_sum_n(y, ss);
#pragma unroll
    for (int r = 0; r < N; ++r) inv[r] = rsqrt_normal(__fadd_rn(ss[r], 1e-6f));
}
__device__ __forceinline__ float4 q_scaled(const float (&y)[4], float inv) {
    const float sc = 0.08838834764831845f;   // 128^-0.5
    return make_float4(__fmul_rn(__fmul_rn(y[0], inv), sc), __fmul_rn(__fmul_rn(y[1], inv), sc),
                       __fmul_rn(__fmul_rn(y[2], inv), sc), __fmul_rn(__fmul_rn(y[3], inv), sc));
}
__device__ __forceinline__ float4 k_normed(const float (&y)[4], float inv) {
    return make_float4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv), __fmul_rn(y[3], inv));
}
// Gates of one head.
__device__ __forceinline__ void gates(float b, float a, float dt_bias, float a_log, float& dec, float& beta) {
    const float w = __fadd_rn(a, dt_bias);
    const float sp = w > 20.f ? w : log1pf(expf(w));                  // never log(1 + exp(w)): it overflows
    const float gg = __fmul_rn(-expf(a_log), sp);
    dec = expf(gg);                                                   // never divided by: it may be 0
    beta = sigm(b);
}

// ---------------------------------------------------------------------------------------------------------------
// THE step. Consumer warp w, lane = 4 rg + cq holds columns j = 4 Q + c (Q = 4 w + cq, c = 0..3) of
// one value head for the rows i = 4 (cc * 8 + rg) + e (cc, e = 0..3): s[4 cc + e] = S[i][4Q .. 4Q + 3].
//   decay S' = dec * S; read p = S'^T kn; delta d = (v - p) * beta; write S = S' + kn d; output o = S^T qs (new S).
// Summation order (part of the arithmetic; the CPU twin in tests/kern/gdn copies it): per lane and column four
// accumulators, accumulator e over its rows in ascending cc, combined (a0 + a1) + (a2 + a3); then the 8 row lanes
// rg of a column by the tree ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)), done as a reduce-scatter (each
// lane ends with one column, cs = 2 bit2(rg) + bit1(rg)); IEEE addition is commutative, so every lane that computes
// a node gets the same bits. Four columns per thread let one kn / qs register feed four FMAs in a row (the operand
// reuse cache: register reads, not FMA slots, limit this loop).
__device__ __forceinline__ int s_row(int n, int rg) { return 4 * ((n >> 2) * 8 + rg) + (n & 3); }

// Reduce-scatter of x[0..3] over the 8 row lanes (lane bits 2..4): returns the column cs = 2 bit2(rg) + bit1(rg).
__device__ __forceinline__ float col_reduce(const float (&x)[4], int rg) {
    const bool hi = (rg >> 2) & 1, mid = (rg >> 1) & 1;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? x[0] : x[2], 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? x[1] : x[3], 16);
    const float y0 = __fadd_rn(hi ? x[2] : x[0], r0), y1 = __fadd_rn(hi ? x[3] : x[1], r1);
    const float z = __fadd_rn(mid ? y1 : y0, __shfl_xor_sync(0xffffffffu, mid ? y0 : y1, 8));
    return __fadd_rn(z, __shfl_xor_sync(0xffffffffu, z, 4));
}
__device__ __forceinline__ float lane_sum(const float (&a)[4]) { return __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])); }
__device__ __forceinline__ float& comp(float4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

// v: v[4Q .. 4Q + 3] of the row (smem). Returns o of column cs (OUT), valid on every lane.
template <bool OUT>
__device__ __forceinline__ float step(float4 (&s)[16], const float4* kn4, const float4* qs4, const float* v, float dec,
                                      float beta, int rg, int cq) {
    float4 k[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) k[cc] = kn4[cc * 8 + rg];
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float& x = comp(s[cc * 4 + e], c);
                x = __fmul_rn(x, dec);
                acc[c][e] = __fmaf_rn(x, kv, acc[c][e]);
            }
        }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    const int cs = 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1);
    const float p = col_reduce(part, rg);
    const float d = __fmul_rn(__fsub_rn(v[cs], p), beta);
    float dc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) dc[c] = __shfl_sync(0xffffffffu, d, ((c >> 1) * 4 + (c & 1) * 2) * 4 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        float4 qq = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (OUT) qq = qs4[cc * 8 + rg];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e), qv = comp(qq, e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float& x = comp(s[cc * 4 + e], c);
                x = __fmaf_rn(kv, dc[c], x);
                if constexpr (OUT) acc[c][e] = __fmaf_rn(x, qv, acc[c][e]);
            }
        }
    }
    if constexpr (OUT) {
#pragma unroll
        for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
        return col_reduce(part, rg);
    } else {
        return 0.f;
    }
}

// The step of a leaf (gdn.h Slot::nleaf): the same operations in the same order as step<true>, but the decayed and the
// written state are temporaries, so s keeps the state the leaf started from. Same bits as step<true> would give.
__device__ __forceinline__ float step_leaf(const float4 (&s)[16], const float4* kn4, const float4* qs4, const float* v,
                                           float dec, float beta, int rg, int cq) {
    float4 k[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) k[cc] = kn4[cc * 8 + rg];
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 sv = s[cc * 4 + e];
                acc[c][e] = __fmaf_rn(__fmul_rn(comp(sv, c), dec), kv, acc[c][e]);
            }
        }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    const int cs = 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1);
    const float p = col_reduce(part, rg);
    const float d = __fmul_rn(__fsub_rn(v[cs], p), beta);
    float dc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) dc[c] = __shfl_sync(0xffffffffu, d, ((c >> 1) * 4 + (c & 1) * 2) * 4 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[c][e] = 0.f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        float4 qq = qs4[cc * 8 + rg];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float kv = comp(k[cc], e), qv = comp(qq, e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 sv = s[cc * 4 + e];
                const float x = __fmaf_rn(kv, dc[c], __fmul_rn(comp(sv, c), dec));
                acc[c][e] = __fmaf_rn(x, qv, acc[c][e]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) part[c] = lane_sum(acc[c]);
    return col_reduce(part, rg);
}

__device__ __forceinline__ size_t hist_off(int s16) { return s16 ? kStateS / 2 : kStateS; }   // gdn.h hist_offset
// 16-bit state (Layer::s16): two values per word, `lo` in the low half.
__device__ __forceinline__ float h16f(uint16_t v, int s16) {
    if (s16 == kS16Bf16) return bf16f(v);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ __forceinline__ uint32_t pack16(float lo, float hi, int s16) {
    if (s16 == kS16Bf16) return bf16x2(lo, hi);
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
// S rounded to the 16-bit format in the registers after every row (after the row's output): the state is then the
// same function of the tokens however they are grouped into windows, commits, chunks and snapshots (a window replays
// rows the 1-row path committed and stored one by one), so drafted == undrafted and a resumed read == an unbroken one
// hold with gdn16 too. store_s then packs exact values.
__device__ __forceinline__ void round_s(float4 (&s)[16], int s16) {
    if (!s16) return;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const uint32_t a = pack16(s[n].x, s[n].y, s16), b = pack16(s[n].z, s[n].w, s16);
        s[n] = make_float4(h16f((uint16_t)(a & 0xffffu), s16), h16f((uint16_t)(a >> 16), s16),
                           h16f((uint16_t)(b & 0xffffu), s16), h16f((uint16_t)(b >> 16), s16));
    }
}
// Head h's S inside a state block (or a snapshot block) in the format s16.
__device__ __forceinline__ float* head_s(float* S, int h, int s16) {
    return s16 ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(S) + (size_t)h * kDim * kDim) : S + (size_t)h * kDim * kDim;
}
__device__ __forceinline__ void load_s(float4 (&s)[16], const float* Sh, int Q, int rg, int s16) {
    if (s16) {
        const uint16_t* S16 = reinterpret_cast<const uint16_t*>(Sh);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint2 w = *reinterpret_cast<const uint2*>(S16 + (size_t)s_row(n, rg) * kDim + 4 * Q);
            s[n] = make_float4(h16f((uint16_t)(w.x & 0xffffu), s16), h16f((uint16_t)(w.x >> 16), s16),
                               h16f((uint16_t)(w.y & 0xffffu), s16), h16f((uint16_t)(w.y >> 16), s16));
        }
        return;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) s[n] = *reinterpret_cast<const float4*>(Sh + (size_t)s_row(n, rg) * kDim + 4 * Q);
}
__device__ __forceinline__ void store_s(const float4 (&s)[16], float* Sh, int Q, int rg, int s16) {
    if (s16) {
        uint16_t* S16 = reinterpret_cast<uint16_t*>(Sh);
#pragma unroll
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<uint2*>(S16 + (size_t)s_row(n, rg) * kDim + 4 * Q) =
                make_uint2(pack16(s[n].x, s[n].y, s16), pack16(s[n].z, s[n].w, s16));
        return;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) *reinterpret_cast<float4*>(Sh + (size_t)s_row(n, rg) * kDim + 4 * Q) = s[n];
}

// hist <- the last three of (hist, m_0 .. m_{k-1}) for the channels c = c0 + tid, c0 + tid + nthreads, ... < c1.
// m_r is at m + (row0 + r) * ld: the staged copies (commit) or the product buffer itself (in-place window, chunk).
// The tree (gdn.h Slot::nleaf): the i-th row a scan steps through is slot row seq_row(i). Window: row 0, the leaves, then
// rows 1.. (a leaf needs the state after row 0); commit with take: row 0, then the taken leaf.
__device__ __forceinline__ int seq_row(int i, int nchain, int nleaf, int take) {
    if (take > 0) return i == 0 ? 0 : nchain + take - 1;
    return i == 0 || nleaf == 0 ? i : i <= nleaf ? nchain + i - 1 : i - nleaf;
}

// The lazy commit (gdn.h Slot): staging buffer b of a layer, and the window row offset of a slot's i-th
// pending row (row 0, then row 1 or the taken leaf, then the chain).
__device__ __forceinline__ float* stage_of(const Layer& L, int b) { return b ? L.stage_b : L.stage; }
__device__ __forceinline__ int pend_off(int i, int palt) { return i == 1 ? palt : i; }

// hist <- the last three of (hist, p_0 .. p_{np-1}, o_0 .. o_{no-1}) for the channels of [c0, c1) this thread owns:
// p_i = the pending rows' staged m (pm + pend_off(i) * kRowFloats), o_i = the window's own rows in the product buffer
// (om + i * ld; in-place slots only).
__device__ __forceinline__ void hist_shift_lazy(float* hist, const float* pm, int palt, int np, const float* om, size_t ld,
                                                int no, int c0, int c1, int tid, int nthreads) {
    const int k = np + no;
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i, j = x - 3;   // index into (hist0, hist1, hist2, p_0, .., o_0, ..)
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2
                    : j < np ? pm[(size_t)pend_off(j, palt) * kRowFloats + c] : om[(size_t)(j - np) * ld + c];
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

// dst <- the last three of (hist, m_0 .. m_{k-1}), k >= 1, for the channels of [c0, c1) this thread owns; hist itself
// is only read (a snapshot inside a chunk: the hist the chunk would leave had it ended after row k - 1).
// m(row, c): channel c of a row of the buffer that holds the m rows, as f32.
struct RowsF32 {
    const float* p;
    size_t ld;
    __device__ __forceinline__ float operator()(size_t row, int c) const { return p[row * ld + c]; }
};
template <class M>
__device__ __forceinline__ void hist_snap(const float* hist, float* dst, const M& m, int row0, int k, int c0, int c1, int tid,
                                          int nthreads) {
    for (int c = c0 + tid; c < c1; c += nthreads) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;   // index into (hist0, hist1, hist2, m_0, m_1, ...)
            dst[(size_t)i * kQkv + c] = x < 3 ? hist[(size_t)x * kQkv + c] : m((size_t)(row0 + x - 3), c);
        }
    }
}

// m_i (i-th kept row) is row row0 + seq_row(i, nchain, 0, take) of m.
template <class M>
__device__ __forceinline__ void hist_shift(float* hist, const M& m, int row0, int k, int c0, int c1, int tid, int nthreads,
                                           int nchain = 0, int take = 0) {
    if (k <= 0) return;
    for (int c = c0 + tid; c < c1; c += nthreads) {
        const float h0 = hist[c], h1 = hist[kQkv + c], h2 = hist[2 * kQkv + c];
        float nw[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int x = k + i;   // index into (hist0, hist1, hist2, m_0, m_1, ...)
            nw[i] = x == 0 ? h0 : x == 1 ? h1 : x == 2 ? h2 : m((size_t)(row0 + seq_row(x - 3, nchain, 0, take)), c);
        }
        hist[c] = nw[0];
        hist[kQkv + c] = nw[1];
        hist[2 * kQkv + c] = nw[2];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// prep: grid (8, rows_cap), 256 threads. Warp w of CTA x owns the 128-channel group g = 8x + w (0..15 q, 16..31 k,
// 32..63 v); lane l the channels 128 g + 4 l .. + 3. CTA x = 0, warp 0 also computes the 32 gates (lane = head).
// 6 CTAs per SM (<= 40 registers, no spills): at 32 window rows the 256 CTAs fit in one wave (48 regs: 5 per SM, 240
// slots, a second wave of 16 CTAs that held back the window's launch and its early S loads).
__global__ void __launch_bounds__(256, 6) prep_kernel(Layer L) {
    pdl_trigger();
    const int row = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp, c0 = g * 128 + lane * 4;
    float cw[4][kTaps];   // weights first: they never change
    load_conv(L.w.conv, c0, cw);
    // Before the wait: the slot fields the host writes, and the conv taps that
    // lie before the slot's first row: hist and the pending rows' staged m come from earlier launches, and no kernel
    // of this launch writes them before this layer's window (the same contract as the window's S). Only the taps of
    // this window's own rows (L.m, the product's output) and flags wait.
    int row0 = 0, pos = -1, state = 0, buf = 0, pkeep = 0, prow0 = 0, palt = 1, ks = 0;
    for (int k = 0; k < L.max_slots; ++k) {
        const int r0 = L.slots[k].row0, nr = L.slots[k].nrows;
        if (row >= r0 && row < r0 + nr) {
            const Slot& sl = L.slots[k];
            row0 = r0;
            pos = row - r0;
            state = sl.state;
            buf = sl.buf, pkeep = sl.pkeep, prow0 = sl.prow0, palt = sl.palt;
            if (pos >= nr - sl.nleaf) pos = 1;   // a leaf: the conv sees row 0 and the history before it
            ks = k;
            break;
        }
    }
    float4 x[kTaps];       // x[t] = m of the token 3 - t before this one
    if (pos >= 0) {
        const float* hist = L.state_base + (size_t)state * L.state_stride + hist_off(L.s16);
        // The history before the slot's rows: the last three of (hist, the pending rows' m), as the window will shift it.
        const float* pm = pkeep > 0 ? stage_of(L, buf ^ 1) + (size_t)prow0 * kRowFloats + kRowM : nullptr;
#pragma unroll
        for (int t = 0; t < kTaps; ++t) {
            const int pr = pos - (kTaps - 1 - t);
            const int e = pkeep + 3 + pr;   // pr < 0: index into (hist0, hist1, hist2, p_0, ..)
            if (pr < 0)
                x[t] = e < 3 ? *reinterpret_cast<const float4*>(hist + (size_t)e * kQkv + c0)
                             : *reinterpret_cast<const float4*>(pm + (size_t)pend_off(e - 3, palt) * kRowFloats + c0);
        }
    }
    const bool gate_warp = blockIdx.x == 0 && warp == 0;
    float dt_bias = 0.f, a_log = 0.f;
    if (gate_warp) dt_bias = bf16f(L.w.dt_bias[lane]), a_log = bf16f(L.w.a_log[lane]);
    pdl_wait();
    if (pos < 0) return;   // padded row
    const int flags = L.slots[ks].flags;
#pragma unroll
    for (int t = 0; t < kTaps; ++t) {
        const int pr = pos - (kTaps - 1 - t);
        if (pr >= 0) x[t] = *reinterpret_cast<const float4*>(L.m + (size_t)(pr == pos ? row : row0 + pr) * L.ld_m + c0);
    }
    float* st = stage_of(L, buf) + (size_t)row * kRowFloats;
    // The commit needs the raw m for the history; an in-place slot shifts hist from L.m itself (no copy).
    if (!(flags & kInPlace)) *reinterpret_cast<float4*>(st + kRowM + c0) = x[kTaps - 1];
    float y[1][4], inv[1];
    conv_silu_n(cw, {x[0], x[1], x[2]}, {x[3]}, y);
    if (g < 32) l2_inv_n(y, inv);
    if (g < 16) {
        *reinterpret_cast<float4*>(L.qs + (size_t)row * (kKeyHeads * kDim) + c0) = q_scaled(y[0], inv[0]);
    } else if (g < 32) {
        *reinterpret_cast<float4*>(st + kRowKn + (c0 - 2048)) = k_normed(y[0], inv[0]);
    } else {
        *reinterpret_cast<float4*>(st + kRowV + (c0 - 4096)) = make_float4(y[0][0], y[0][1], y[0][2], y[0][3]);
    }
    if (gate_warp) {   // gates of head h = lane
        const int h = lane;
        gates(L.b[(size_t)row * L.ld_b + h], L.a[(size_t)row * L.ld_a + h], dt_bias, a_log, st[kRowDec + h],
              st[kRowBeta + h]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Wide prep (gdn.h prep_wide): the same job for windows of many rows. Warp item i = blockIdx.x * NW + warp: channel
// group g = i % 64 (as prep's warps) and the runs j = i / 64, j + W / 64, .. (W = the grid's warps), run j = window
// rows [RR j, RR j + RR), so the runs finish roughly in row order. A run is cut into pieces: up to P consecutive
// chain rows of one slot, or one leaf row. A piece loads its m rows and the three
// taps before its first row once and convolves all its rows with conv_silu_n<P> (the chunk producers' form); the next
// piece of the same slot takes its taps from the registers. Every row gets prep's taps and the same functions in the
// same order, so prep's bits. Slots: lane k holds slot k's fields (max_slots <= 32).
template <int P, int RR, int NW>
__global__ void __launch_bounds__(NW * 32) prep_wide_kernel(Layer L, int rows_cap) {
    static_assert(P >= kTaps - 1 && P <= 16 && RR % P == 0 && 64 % NW == 0);
    pdl_trigger();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int item = blockIdx.x * NW + warp, g = item & 63, c0 = g * 128 + lane * 4;
    const int run_step = gridDim.x * NW / 64;   // a grid smaller than the runs: each warp takes every run_step-th run
    float cw[4][kTaps];
    load_conv(L.w.conv, c0, cw);
    // Before the wait, as prep: the slot fields the host writes (flags waits: a cancel latch may write it).
    int s_row0 = 0, s_nrows = 0, s_nleaf = 0, s_state = 0, s_buf = 0, s_pkeep = 0, s_prow0 = 0, s_palt = 1;
    if (lane < L.max_slots) {
        const Slot& sl = L.slots[lane];
        s_row0 = sl.row0, s_nrows = sl.nrows, s_nleaf = sl.nleaf, s_state = sl.state;
        s_buf = sl.buf, s_pkeep = sl.pkeep, s_prow0 = sl.prow0, s_palt = sl.palt;
    }
    const bool gate_warp = g == 0;
    float dt_bias = 0.f, a_log = 0.f;
    if (gate_warp) dt_bias = bf16f(L.w.dt_bias[lane]), a_log = bf16f(L.w.a_log[lane]);
    pdl_wait();
    float4 x[P];
    int prev_k = -1, prev_end = -1;   // the last piece, when it had P chain rows: its slot and the row after it
    int fl_k = -1, flags = 0;
    // runs in row order over all warps of a group, so the window's first tiles are ready first
    for (int run = item >> 6; run * RR < rows_cap; run += run_step)
    for (int r = run * RR, r_end = r + RR;;) {
        // the next row >= r that a slot owns (prep's rule: the first slot in table order whose rows hold it)
        const int cand = s_nrows > 0 && s_row0 + s_nrows > r ? max(r, s_row0) : 0x7fffffff;
        int rr = cand;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) rr = min(rr, __shfl_xor_sync(0xffffffffu, rr, o));
        if (rr >= r_end) break;
        const int k = __ffs(__ballot_sync(0xffffffffu, cand == rr)) - 1;
        const int row0 = __shfl_sync(0xffffffffu, s_row0, k), nrows = __shfl_sync(0xffffffffu, s_nrows, k);
        const int nchain = nrows - __shfl_sync(0xffffffffu, s_nleaf, k);
        const int state = __shfl_sync(0xffffffffu, s_state, k), buf = __shfl_sync(0xffffffffu, s_buf, k);
        const int pkeep = __shfl_sync(0xffffffffu, s_pkeep, k), prow0 = __shfl_sync(0xffffffffu, s_prow0, k);
        const int palt = __shfl_sync(0xffffffffu, s_palt, k);
        int pos = rr - row0, n;
        const bool leaf = pos >= nchain;
        if (leaf) pos = 1, n = 1;   // a leaf: the conv sees row 0 and the history before it
        else n = min(P, min(nchain - pos, r_end - rr));
        if (k != fl_k) fl_k = k, flags = L.slots[k].flags;
        float4 h[3];
        if (!leaf && k == prev_k && rr == prev_end) {   // taps slid from the last piece
#pragma unroll
            for (int t = 0; t < 3; ++t) h[t] = x[P - 3 + t];
        } else {
            const float* hist = L.state_base + (size_t)state * L.state_stride + hist_off(L.s16);
            const float* pm = pkeep > 0 ? stage_of(L, buf ^ 1) + (size_t)prow0 * kRowFloats + kRowM : nullptr;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int pr = pos - (kTaps - 1 - t);
                const int e = pkeep + 3 + pr;   // pr < 0: index into (hist0, hist1, hist2, p_0, ..)
                h[t] = pr >= 0  ? *reinterpret_cast<const float4*>(L.m + (size_t)(row0 + pr) * L.ld_m + c0)
                       : e < 3 ? *reinterpret_cast<const float4*>(hist + (size_t)e * kQkv + c0)
                               : *reinterpret_cast<const float4*>(pm + (size_t)pend_off(e - 3, palt) * kRowFloats + c0);
            }
        }
#pragma unroll
        for (int i = 0; i < P; ++i)
            x[i] = i < n ? *reinterpret_cast<const float4*>(L.m + (size_t)(rr + i) * L.ld_m + c0)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
        float* st0 = stage_of(L, buf) + (size_t)rr * kRowFloats;
        // The commit needs the raw m for the history; an in-place slot shifts hist from L.m itself (no copy).
        if (!(flags & kInPlace)) {
#pragma unroll
            for (int i = 0; i < P; ++i)
                if (i < n) *reinterpret_cast<float4*>(st0 + (size_t)i * kRowFloats + kRowM + c0) = x[i];
        }
        float y[P][4], inv[P];
        conv_silu_n(cw, h, x, y);
        if (g < 32) l2_inv_n(y, inv);
#pragma unroll
        for (int i = 0; i < P; ++i) {
            if (i >= n) break;
            float* st = st0 + (size_t)i * kRowFloats;
            if (g < 16)
                *reinterpret_cast<float4*>(L.qs + (size_t)(rr + i) * (kKeyHeads * kDim) + c0) = q_scaled(y[i], inv[i]);
            else if (g < 32)
                *reinterpret_cast<float4*>(st + kRowKn + (c0 - 2048)) = k_normed(y[i], inv[i]);
            else
                *reinterpret_cast<float4*>(st + kRowV + (c0 - 4096)) = make_float4(y[i][0], y[i][1], y[i][2], y[i][3]);
        }
        if (L.ready) raise_rows(L.ready, g, rr, n, lane);
        if (gate_warp) {   // gates of head h = lane
            for (int i = 0; i < n; ++i) {
                const size_t row = (size_t)(rr + i);
                float* st = st0 + (size_t)i * kRowFloats;
                gates(L.b[row * L.ld_b + lane], L.a[row * L.ld_a + lane], dt_bias, a_log, st[kRowDec + lane],
                      st[kRowBeta + lane]);
                if (L.ready) st_release(L.ready + row * kReadyFlags + kReadyGate + lane, 1u);   // this lane's stores
            }
        }
        prev_k = !leaf && n == P ? k : -1;
        prev_end = rr + n;
        r = rr + n;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Scan kernel: grid (32 heads, max_slots), kThreads. Threads 0..255 consume (step), 256..383 produce (inputs, norm).
// Stage b of the pipeline holds kTile rows; FULL[b] (producers arrive, consumers sync) and EMPTY[b] (the other way)
// hand it back and forth. Per tile t (stage b = t & 1):
//   producers: [t >= 2] sync EMPTY[b]; norm of tile t - 2 from o[b], z[b]; sync PROD; fill tile t; arrive FULL[b]
//   consumers: sync FULL[b]; step for the tile's rows, o -> o[b]; arrive EMPTY[b]
struct Smem {
    float kn[2][kTile][kDim];
    float qs[2][kTile][kDim];
    float v[2][kTile][kDim];
    float z[2][kTile][kDim];
    float o[2][kTile][kDim];
    float dec[2][kTile], beta[2][kTile];
    float nw[kDim];
};

// r's values j = 4 lane .. + 3 of head h in row rw as W8A8 group codes and scales (Layer::q8): the bf16 rows out16
// would hold, quantized as prod8g_quantize does it (q8g.cuh; a group of 32 is lanes 8 m .. 8 m + 7). Every lane of
// the warp must call it (the amax shuffles).
__device__ __forceinline__ void store_q8(const Layer& L, size_t rw, int h, int lane, const float (&rv)[4]) {
    const uint32_t w0 = bf16x2(rv[0], rv[1]), w1 = bf16x2(rv[2], rv[3]);
    float a = kern::q8g::amax4(w0, w1);
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    const float p = kern::q8g::scale(a);
    if ((lane & 7) == 0) L.qs8[rw * (kValue / 32) + h * (kDim / 32) + (lane >> 3)] = p;
    const kern::q8g::Coder c(p);
    *reinterpret_cast<uint32_t*>(L.q8 + rw * L.ld_q8 + h * kDim + kern::q8g::byte_of(4 * lane)) = kern::q8g::codes4(c, w0, w1);
}

// A lane's values of N rows on their way to codes with a whole-number step per 64 values (Layer::qm8; k8m.cuh): a group is
// lanes 0 .. 15 or 16 .. 31. The rows take every step together, so one's shuffles fill the waits of the others, and a caller
// can put work of its own between them: take, then send and merge with o = 1, 2, 4, 8, then store. Every lane of the warp
// must call them.
template <int N>
struct Q8mRows {
    static constexpr int P = (N + 1) / 2;
    uint32_t w[N][2], a[P], b[P];
    __device__ __forceinline__ void take(const float (&rv)[N][4]) {
#pragma unroll
        for (int k = 0; k < N; ++k) w[k][0] = bf16x2(rv[k][0], rv[k][1]), w[k][1] = bf16x2(rv[k][2], rv[k][3]);
#pragma unroll
        for (int p = 0; p < P; ++p) a[p] = kern::k8m::amax4x2(w[2 * p], w[2 * p + 1 < N ? 2 * p + 1 : 2 * p]);
    }
    __device__ __forceinline__ void send(int o) {
#pragma unroll
        for (int p = 0; p < P; ++p) b[p] = __shfl_xor_sync(0xffffffffu, a[p], o);
    }
    __device__ __forceinline__ void merge() {
#pragma unroll
        for (int p = 0; p < P; ++p) a[p] = kern::k8m::max2(a[p], b[p]);
    }
    // as rows rw, rw + STEP, .. of head h: those below `end`
    template <int STEP = 1>
    __device__ __forceinline__ void store(const Layer& L, size_t rw, size_t end, int h, int lane) const {
        namespace k8m = kern::k8m;
        int8_t* q = L.q8 + rw * L.ld_q8 + h * kDim + 4 * lane;
        uint16_t* qm = L.qm8 + (size_t)(2 * h + (lane >> 4)) * L.ld_qm8 + rw;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const uint32_t m = k8m::step(k8m::half(a[k / 2], k & 1), L.qu8.per);
            const uint32_t c = k8m::codes4(w[k][0], w[k][1], k8m::inverse(m, L.qu8.per_unit));
            // all but the stores before the tests, so these are predicates and no branches
            uint32_t* const cp = reinterpret_cast<uint32_t*>(q + (size_t)(k * STEP) * L.ld_q8);
            const uint16_t m16 = k8m::step16(m);
            const bool in = rw + k * STEP < end, first = in && (lane & 15) == 0;
            if (in) *cp = c;
            if (first) qm[k * STEP] = m16;
        }
    }
};
template <int STEP = 1, int N>
__device__ __forceinline__ void store_q8m(const Layer& L, size_t rw, size_t end, int h, int lane, const float (&rv)[N][4]) {
    Q8mRows<N> r;
    r.take(rv);
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) r.send(o), r.merge();
    r.template store<STEP>(L, rw, end, h, lane);
}

// r of a lane's four values of a row: o through the RMS norm (ss: the row's sum of squares; eps on the mean), the norm's
// weights and the gate sigm(z).
__device__ __forceinline__ void gated_norm(const float (&o)[4], float ss, const float4& nw, const float* gate, float (&r)[4]) {
    const float inv = rsqrt_normal(__fadd_rn(__fmul_rn(ss, 1.f / 128.f), 1e-6f));
    r[0] = __fmul_rn(__fmul_rn(__fmul_rn(o[0], inv), nw.x), gate[0]);
    r[1] = __fmul_rn(__fmul_rn(__fmul_rn(o[1], inv), nw.y), gate[1]);
    r[2] = __fmul_rn(__fmul_rn(__fmul_rn(o[2], inv), nw.z), gate[2]);
    r[3] = __fmul_rn(__fmul_rn(__fmul_rn(o[3], inv), nw.w), gate[3]);
}

// Row rw of r (and for the tests of o), the lane's values j = 4 lane .. + 3 of head h, in the form the layer asks for. Every
// lane of the warp must call it.
template <bool Q8>   // Q8: chunk mode, Layer::q8 may be set (the window and commit kernels never carry its code)
__device__ __forceinline__ void store_row(const Layer& L, size_t rw, int h, int lane, const float (&o)[4], const float (&r)[4]) {
    const int j = h * kDim + 4 * lane;
    if (L.o_debug) *reinterpret_cast<float4*>(L.o_debug + rw * kValue + j) = make_float4(o[0], o[1], o[2], o[3]);
    if (Q8 && L.q8) {
        if (L.qm8) store_q8m(L, rw, rw + 1, h, lane, {{r[0], r[1], r[2], r[3]}});
        else store_q8(L, rw, h, lane, r);
    }
    else if (L.out16 && L.out16_h)   // NVFP4 out_proj: f16(bf16(r)), as prod_round_rows_bh makes it
        *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + j) = make_uint2(bh2(r[0], r[1]), bh2(r[2], r[3]));
    else if (L.out16)   // the out_proj input as prod_round_rows makes it: RN to bf16 once, lo half = lower index
        *reinterpret_cast<uint2*>(L.out16 + rw * L.ld_out16 + j) = make_uint2(bf16x2(r[0], r[1]), bf16x2(r[2], r[3]));
    else
        *reinterpret_cast<float4*>(L.out + rw * L.ld_out + j) = make_float4(r[0], r[1], r[2], r[3]);
}

// Gated RMS norm of rows r0 and r0 + 4 of stage b by one warp (both at once, so their shuffle trees
// and sigmoids overlap; the second only if r0 + 4 < pn). Lane l owns j = 4l..4l+3.
template <bool Q8>   // store_row's
__device__ __forceinline__ void norm_rows(const float (&o)[kTile][kDim], const float (&z)[kTile][kDim], const float* nw,
                                          int r0, int pn, size_t row_a, size_t row_b, const Layer& L, int h, int lane) {
    constexpr int N = 2, kStep = 4;
    const int jb = lane * 4;
    float ov[N][4], zv[N * 4], sg[N * 4], ss[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float4 o4 = *reinterpret_cast<const float4*>(&o[r0 + k * kStep][jb]);
        const float4 z4 = *reinterpret_cast<const float4*>(&z[r0 + k * kStep][jb]);
        ov[k][0] = o4.x, ov[k][1] = o4.y, ov[k][2] = o4.z, ov[k][3] = o4.w;
        zv[4 * k] = z4.x, zv[4 * k + 1] = z4.y, zv[4 * k + 2] = z4.z, zv[4 * k + 3] = z4.w;
    }
    sq_sum_n(ov, ss);
    sigm_n(zv, sg);
    const float4 nw4 = *reinterpret_cast<const float4*>(nw + jb);
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (r0 + k * kStep >= pn) break;
        float rv[4];
        gated_norm(ov[k], ss[k], nw4, sg + 4 * k, rv);
        store_row<Q8>(L, k ? row_b : row_a, h, lane, ov[k], rv);
    }
}

// SHARE (chunk mode: q and k once per key head): the two CTAs of a cluster (value heads 2 kh, 2 kh + 1)
// need the same q and k of key head kh. Producer warp 0 of cluster rank 0 computes q, warp 1 of rank 1 computes k,
// and each stores its rows into both CTAs' stage (DSMEM); the other CTA's warp of the same index (the receiver) waits
// for them instead of computing. Per stage b two mbarriers in each CTA: in[b] (32 arrivals of the sibling's sender
// lanes, release after their stores; the receiver acquires, then arrives on FULL[b]) and back[b] (1 arrival of the
// sibling's receiver once its consumers freed stage b; the sender waits before it overwrites the sibling's stage b).
// Same functions on the same values as both CTAs computing them: same bits.
template <int MODE>
__global__ void __launch_bounds__(kThreads) scan_kernel(Layer L) {
    __shared__ __align__(16) Smem sm;
    constexpr bool kShare = MODE == kChunkMode;
    __shared__ __align__(8) unsigned long long mb_in[2], mb_back[2];
    pdl_trigger();
    const int h = blockIdx.x, kh = h >> 1, tid = threadIdx.x;
    uint32_t rank = 0;
    if constexpr (kShare) {
        rank = cluster_rank();
        if (tid == 0) {
            for (int b = 0; b < 2; ++b) mbar_init(&mb_in[b], 32), mbar_init(&mb_back[b], 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        cluster_arrive();   // both CTAs' barriers are initialised and visible before any remote arrival
        cluster_wait();
    }
    const Slot* sp = L.slots + blockIdx.y;
    const int nrows = sp->nrows, row0 = sp->row0;   // host-written: legal before the wait
    const int nleaf = MODE == kChunkMode ? 0 : sp->nleaf, nchain = nrows - nleaf;
    // The lazy commit (window; host-written): the slot's pending rows, in the other buffer.
    const int pk = MODE == kWindowMode ? sp->pkeep : 0, buf = MODE == kChunkMode ? 0 : sp->buf;
    // The log (window; host-written): nlog rows replayed before the pending ones (replay row i < nlog is
    // log row i, the others pending row i - nlog); lput: the pending rows go to the log (as log rows nlog..), S is not
    // stored. rp: the rows replayed before the own rows.
    const int nlog = MODE == kWindowMode && L.log ? sp->nlog : 0;
    const bool lput = MODE == kWindowMode && L.log && sp->lput;
    const int rp = nlog + pk;
    float* S = L.state_base + (size_t)sp->state * L.state_stride;
    const int s16 = L.s16;
    float* Sh = head_s(S, h, s16);
    // A snapshot inside the chunk (host-written): S after row snap - 1 and the hist at that row go to L.snap.
    [[maybe_unused]] const int snap = MODE == kChunkMode && L.snap ? sp->snap : 0;
    const bool consumer = tid < kCons;
    const int warp = tid >> 5, lane = tid & 31;
    const int rg = lane >> 2, cq = lane & 3, Q = warp * 4 + cq;   // consumers
    const int pw = warp - kCons / 32;                        // producer warp 0..3
    // SHARE: rank 0 sends q (warp 0) and receives k (warp 1), rank 1 the other way (consumers have pw < 0).
    const uint32_t peer = rank ^ 1u;
    const bool recv = kShare && pw == (int)peer, send = kShare && pw == (int)rank;
    float4 s[16];
    // A 1-row commit is normally committed in place by the window: do not read 64 KB for nothing.
    const bool early = kEarly && (nrows > 0 || rp > 0) && (MODE != kCommitMode || nrows > 1);
    if (consumer && early) load_s(s, Sh, Q, rg, s16);
    // Producer constants (chunk: conv weights of the warp's channel group).
    float cw[4][kTaps] = {};
    int c0 = 0;
    if constexpr (MODE == kChunkMode) {
        if (!consumer && pw < 3 && !recv) {
            c0 = (pw == 0 ? kh * kDim : pw == 1 ? 2048 + kh * kDim : 4096 + h * kDim) + lane * 4;
            load_conv(L.w.conv, c0, cw);
        }
    }
    if constexpr (MODE != kCommitMode) {
        if (!consumer)
            for (int i = tid - kCons; i < kDim; i += kProd) sm.nw[i] = bf16f(L.w.norm[i]);
    }
    // Pending rows are replayed before the wait: their inputs and S come from earlier launches, and no kernel of this
    // launch touches this layer's S (window contract). The wait comes before the first own row. Log rows likewise (and
    // the log rows this launch appends are read by none of its kernels).
    const bool pre = rp > 0;
    // Row handoff (window, Layer::ready): the own rows wait for their prep flags, not for all of prep; the
    // wait comes before the end (the hist shift and every exit).
    const bool rdy = MODE == kWindowMode && L.ready != nullptr;
    if (!pre && !rdy) pdl_wait();
    unsigned* done = MODE == kChunkMode && L.done ? L.done + blockIdx.y * kHeads + h : nullptr;
    if (nrows <= 0 && !pre) {
        if (rdy) pdl_wait();
        if (done && tid == 0) st_release(done, kRowsDone);
        return;
    }
    int n = nrows, take = 0;
    bool write_state = true;
    if constexpr (MODE == kCommitMode) {
        n = min(sp->keep, nrows);
        if ((sp->flags & kInPlace) || n <= 0) return;
        if (nleaf > 0) take = sp->take;   // the accept chose a leaf: row 0, then that leaf
    } else if constexpr (MODE == kWindowMode) {
        write_state = (sp->flags & kInPlace) != 0;   // host-written (read before the wait when rows are pending)
    }
    if (consumer && !early) load_s(s, Sh, Q, rg, s16);
    float* hist = S + hist_off(s16);
    const int pt = (rp + kTile - 1) / kTile;            // log and pending tiles, first (window)
    const int ntiles = pt + (n + kTile - 1) / kTile;    // then the own rows' tiles (none in a flush)

    if (consumer) {
        if constexpr (MODE == kChunkMode) cluster_arrive();
        if constexpr (MODE == kWindowMode) {
            for (int t = 0; t < pt; ++t) {
                const int b = t & 1, nt = min(kTile, rp - t * kTile);
                bar_sync(kBarFull + b, kThreads);
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < nt) {
                        step<false>(s, reinterpret_cast<const float4*>(sm.kn[b][r]), nullptr, &sm.v[b][r][4 * Q],
                                    sm.dec[b][r], sm.beta[b][r], rg, cq);
                        round_s(s, s16);
                    }
                bar_arrive(kBarEmpty + b, kThreads);
            }
            if (pre) {
                // the committed state (an in-place slot stores at the end; with lput the state block keeps S from
                // before the log, which now also holds the pending rows)
                if (!write_state && !lput) store_s(s, Sh, Q, rg, s16);
                if (!rdy) pdl_wait();
            }
        }
        for (int t = pt; t < ntiles; ++t) {
            const int b = t & 1, tr = (t - pt) * kTile, nt = min(kTile, n - tr);
            bar_sync(kBarFull + b, kThreads);
            // Unrolled over the tile: the state stays in the same registers from row to row (a rolled loop costs
            // ~48 register moves per row, measured in the SASS).
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                if (r < nt) {
                    const float* v = &sm.v[b][r][4 * Q];
                    const float4* kn4 = reinterpret_cast<const float4*>(sm.kn[b][r]);
                    if constexpr (MODE == kCommitMode) {
                        step<false>(s, kn4, nullptr, v, sm.dec[b][r], sm.beta[b][r], rg, cq);
                        round_s(s, s16);
                    } else {
                        const float4* qs4 = reinterpret_cast<const float4*>(sm.qs[b][r]);
                        const int i = tr + r;   // a leaf (window rows 1..nleaf of the order): state unchanged
                        const bool leaf = MODE == kWindowMode && i >= 1 && i <= nleaf;
                        const float o = leaf ? step_leaf(s, kn4, qs4, v, sm.dec[b][r], sm.beta[b][r], rg, cq)
                                             : step<true>(s, kn4, qs4, v, sm.dec[b][r], sm.beta[b][r], rg, cq);
                        if (!leaf) round_s(s, s16);
                        if (!(rg & 1)) sm.o[b][r][4 * Q + 2 * ((rg >> 2) & 1) + ((rg >> 1) & 1)] = o;
                    }
                }
                // chunk: the snapshot follows row snap - 1. Warp-uniform and taken at most once per chunk: the
                // registers already hold S after this row
                if constexpr (MODE == kChunkMode)
                    if (tr + r + 1 == snap) store_s(s, head_s(L.snap, h, s16), Q, rg, s16);
            }
            bar_arrive(kBarEmpty + b, kThreads);
        }
        if (write_state) store_s(s, Sh, Q, rg, s16);
    } else {
        // Each producer warp streams one 128-float row segment per row (src, ld -> dst) and/or the two gate values of
        // the tile's rows (lane = row). Chunk warps 0..2 instead compute q, k, v from m (conv history in registers,
        // hh[0] oldest; read before the cluster arrive, so the sibling CTA shifts hist only after this CTA read it).
        const float* src = nullptr;
        size_t ld = 0;
        float* dst = nullptr;   // stage 0 row 0; stage b row r at dst + (b * kTile + r) * kDim
        const float *g0src = nullptr, *g1src = nullptr;   // gate inputs of row 0: b, a (chunk) or dec, beta
        float4 hh[3] = {};
        float dtb = 0.f, alog = 0.f;
        const float* st0 = stage_of(L, buf) + (size_t)row0 * kRowFloats;
        // replayed rows (window): kn, v, dec and beta, first of the log rows (the slot's log, kLogFloats apart), then of
        // the pending rows (the other buffer, kRowFloats apart); no q, no z (nothing is output). poff: the warp's place
        // in a row (its kn / v segment, or dec with beta 32 floats on); lgw: lput, the warp appends the pending rows
        float *lg = nullptr, *lgw = nullptr;
        const float* pst = nullptr;
        int poff = -1;
        float* pdst = nullptr;
        const int palt = pk > 0 ? sp->palt : 1;
        static_assert(kRowBeta == kRowDec + kHeads && kLogFloats >= kRowBeta + kHeads);
        auto rrow = [&](int i) -> const float* {   // replay row i
            return i < nlog ? lg + (size_t)i * kLogFloats : pst + (size_t)pend_off(i - nlog, palt) * kRowFloats;
        };
        uint32_t rdst = 0;   // SHARE, sender: the sibling's copy of dst (shared::cluster address)
        if constexpr (MODE == kChunkMode) {
            if (pw < 3) {
                if (!recv) {   // a receiver's rows arrive from the sibling: nothing to load, no conv history
                    src = L.m + (size_t)row0 * L.ld_m + c0 - lane * 4, ld = L.ld_m;
                    dst = pw == 0 ? &sm.qs[0][0][0] : pw == 1 ? &sm.kn[0][0][0] : &sm.v[0][0][0];
                    if (send) rdst = mapa(smem_u32(dst), peer);
#pragma unroll
                    for (int i = 0; i < 3; ++i) hh[i] = *reinterpret_cast<const float4*>(hist + i * kQkv + c0);
                }
            } else {
                src = L.z + (size_t)row0 * L.ld_z + h * kDim, ld = L.ld_z, dst = &sm.z[0][0][0];
                g0src = L.b + (size_t)row0 * L.ld_b + h, g1src = L.a + (size_t)row0 * L.ld_a + h;
                dtb = bf16f(L.w.dt_bias[h]);
                alog = bf16f(L.w.a_log[h]);
            }
            cluster_arrive();
        } else if constexpr (MODE == kWindowMode) {
            if (pw == 0) src = st0 + kRowKn + kh * kDim, ld = kRowFloats, dst = &sm.kn[0][0][0];
            else if (pw == 1)
                src = L.qs + (size_t)row0 * (kKeyHeads * kDim) + kh * kDim, ld = kKeyHeads * kDim, dst = &sm.qs[0][0][0];
            else if (pw == 2) src = st0 + kRowV + h * kDim, ld = kRowFloats, dst = &sm.v[0][0][0];
            else src = L.z + (size_t)row0 * L.ld_z + h * kDim, ld = L.ld_z, dst = &sm.z[0][0][0];
            if (rp > 0) {
                if (pk > 0) pst = stage_of(L, buf ^ 1) + (size_t)sp->prow0 * kRowFloats;
                if (nlog > 0 || lput) lg = L.log + (size_t)sp->state * L.log_stride;
                if (pw == 0) poff = kRowKn + kh * kDim, pdst = &sm.kn[0][0][0];
                else if (pw == 2) poff = kRowV + h * kDim, pdst = &sm.v[0][0][0];
                else if (pw == 3) poff = kRowDec + h;
                // kn of key head kh is appended by its even value head's CTA only (the odd one has the same bits)
                if (lput && poff >= 0 && !(pw == 0 && (h & 1))) lgw = lg;
            }
        } else {
            if (pw == 0) src = st0 + kRowKn + kh * kDim, ld = kRowFloats, dst = &sm.kn[0][0][0];
            else if (pw == 1) src = st0 + kRowV + h * kDim, ld = kRowFloats, dst = &sm.v[0][0][0];
        }
        if constexpr (MODE != kChunkMode) {
            if (pw == (MODE == kWindowMode ? 3 : 2)) g0src = st0 + kRowDec + h, g1src = st0 + kRowBeta + h;
        }
        // slot row of the i-th row of the order (identity without leaves)
        auto srow = [&](int i) { return MODE == kChunkMode ? i : seq_row(i, nchain, MODE == kWindowMode ? nleaf : 0, take); };
        const size_t gld0 = MODE == kChunkMode ? (size_t)L.ld_b : kRowFloats;
        const size_t gld1 = MODE == kChunkMode ? (size_t)L.ld_a : kRowFloats;
        for (int t = 0; t < ntiles + 2; ++t) {
            if (pre && t == pt && !rdy) pdl_wait();   // own rows: written by prep and the products of this launch
            const bool pend = t < pt;
            const int b = t & 1, tr = pend ? t * kTile : (t - pt) * kTile, nt = min(kTile, (pend ? rp : n) - tr);
            if (rdy && !pend && t < ntiles) {
                // the tile's rows from prep: lane r waits for row r's flag of this warp's input, acquires, lowers it
                // (its only reader; the next writer is the next launch's prep). z: prep raised the gate flag after
                // its own wait for the products, so z is complete too.
                if (lane < nt) {
                    unsigned* f = L.ready + (size_t)(row0 + srow(tr + lane)) * kReadyFlags +
                                  (pw == 0 ? kReadyK : pw == 1 ? kReadyQ : pw == 2 ? kReadyV : kReadyGate) + h;
                    // a flag that never comes (a window launched without its prep) traps within ~0.5 s instead
                    // of hanging the GPU until the driver resets it
                    for (int spin = 0; ld_relaxed(f) == 0; ++spin)
                        if (spin == (1 << 19)) __trap();
                    fence_acq_rel();
                    *f = 0u;
                }
                __syncwarp();
            }
            // Loads of tile t first: their latency overlaps the wait for the consumers and the norm of tile t - 2.
            float4 x[kTile];
            float g0 = 0.f, g1 = 0.f;
            if (t < ntiles) {
                if (pend) {
                    if (pdst) {
#pragma unroll
                        for (int r = 0; r < kTile; ++r)
                            if (r < nt) x[r] = *reinterpret_cast<const float4*>(rrow(tr + r) + poff + lane * 4);
                    }
                    if (pw == 3 && lane < nt) {
                        const float* rw = rrow(tr + lane);
                        g0 = rw[poff], g1 = rw[poff + kHeads];
                    }
                    // lput: the tile's pending rows become log rows (replay row i is log row i), copied as loaded
                    if (lgw) {
                        if (pdst) {
#pragma unroll
                            for (int r = 0; r < kTile; ++r)
                                if (r < nt && tr + r >= nlog)
                                    *reinterpret_cast<float4*>(lgw + (size_t)(tr + r) * kLogFloats + poff + lane * 4) = x[r];
                        } else if (lane < nt && tr + lane >= nlog) {
                            float* w = lgw + (size_t)(tr + lane) * kLogFloats + poff;
                            w[0] = g0, w[kHeads] = g1;
                        }
                    }
                } else {
                    if (src) {
#pragma unroll
                        for (int r = 0; r < kTile; ++r)
                            if (r < nt) x[r] = *reinterpret_cast<const float4*>(src + (size_t)srow(tr + r) * ld + lane * 4);
                    }
                    if (g0src && lane < nt) g0 = g0src[(size_t)srow(tr + lane) * gld0], g1 = g1src[(size_t)srow(tr + lane) * gld1];
                }
            }
            if (t >= 2) {
                bar_sync(kBarEmpty + b, kThreads);
                // SHARE: this CTA's consumers are done with stage b; the sibling's sender may refill it (only when it
                // will, so that no arrival reaches a CTA that has already left)
                if (recv && t < ntiles && lane == 0) mbar_arrive_rel_cl(mapa(smem_u32(&mb_back[b]), peer));
                if constexpr (MODE != kCommitMode) {
                    if (t - 2 >= pt) {   // pending tiles have no output
                        const int pr = (t - 2 - pt) * kTile, pn = min(kTile, n - pr);
                        static_assert(kProd / 32 == 4 && kTile == 8, "norm_rows: warp pw takes rows pw and pw + 4");
                        if (pw < pn)
                            norm_rows<MODE == kChunkMode>(sm.o[b], sm.z[b], sm.nw, pw, pn, (size_t)(row0 + srow(pr + pw)),
                                      (size_t)(row0 + srow(min(pr + pw + 4, n - 1))), L, h, lane);
                        bar_sync(kBarProd, kProd);   // o[b], z[b] read by every producer warp before the refill
                        // rows up to pr + pn have their r (every producer warp's stores are before the barrier):
                        // published every kPublishRows rows and at the end, by the gate warp (the lightest one)
                        if (MODE == kChunkMode && done && tid == kCons + 96 &&
                            ((pr + pn) % kPublishRows == 0 || t - 1 == ntiles))
                            st_release(done, t - 1 == ntiles ? kRowsDone : (unsigned)(row0 + pr + pn));
                    }
                }
            }
            if (t >= ntiles) continue;
            if (pend) {
                if (pdst) {
                    float* d = pdst + (size_t)b * kTile * kDim + lane * 4;
#pragma unroll
                    for (int r = 0; r < kTile; ++r)
                        if (r < nt) *reinterpret_cast<float4*>(d + r * kDim) = x[r];
                }
                if (pw == 3 && lane < nt) sm.dec[b][lane] = g0, sm.beta[b][lane] = g1;
                bar_arrive(kBarFull + b, kThreads);
                continue;
            }
            float* d = dst ? dst + (size_t)b * kTile * kDim + lane * 4 : nullptr;
            if (MODE == kChunkMode && pw < 3 && recv) {
                mbar_wait_cl(&mb_in[b], (uint32_t)(t >> 1) & 1u);   // the sibling's rows of tile t are in stage b
            } else if (MODE == kChunkMode && pw < 3) {
                // All rows of the tile at once (rows >= nt compute garbage that is never stored; only the last tile
                // has them, and no history is needed after it).
                float y[kTile][4], inv[kTile];
                conv_silu_n(cw, hh, x, y);
                if (pw < 2) l2_inv_n(y, inv);
                // SHARE: the sibling has freed its stage b (tile t - 2 consumed) before this overwrites it
                if (send && t >= 2) mbar_wait_cl(&mb_back[b], (uint32_t)((t >> 1) - 1) & 1u);
#pragma unroll
                for (int r = 0; r < kTile; ++r) {
                    if (r < nt) {
                        const float4 o4 = pw == 0   ? q_scaled(y[r], inv[r])
                                          : pw == 1 ? k_normed(y[r], inv[r])
                                                    : make_float4(y[r][0], y[r][1], y[r][2], y[r][3]);
                        *reinterpret_cast<float4*>(d + r * kDim) = o4;
                        if (send) st_cluster4(rdst + 4u * (uint32_t)((b * kTile + r) * kDim + lane * 4), o4);
                    }
                }
                if (send) mbar_arrive_rel_cl(mapa(smem_u32(&mb_in[b]), peer));   // every lane, after its own stores
                hh[0] = x[kTile - 3], hh[1] = x[kTile - 2], hh[2] = x[kTile - 1];
            } else if (dst) {
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < nt) *reinterpret_cast<float4*>(d + r * kDim) = x[r];
            }
            if (g0src && lane < nt) {
                if constexpr (MODE == kChunkMode) gates(g0, g1, dtb, alog, sm.dec[b][lane], sm.beta[b][lane]);
                else sm.dec[b][lane] = g0, sm.beta[b][lane] = g1;
            }
            bar_arrive(kBarFull + b, kThreads);
        }
    }
    if constexpr (MODE == kWindowMode) {
        if (rdy) pdl_wait();
        // hist <- (hist, pending rows' m, and for an in-place slot its own rows' m from the product buffer). After the
        // wait: prep of this launch has read hist and the pending m.
        if (pk > 0 || write_state) {
            const float* pm = pk > 0 ? stage_of(L, buf ^ 1) + (size_t)sp->prow0 * kRowFloats + kRowM : nullptr;
            hist_shift_lazy(hist, pm, pk > 0 ? sp->palt : 1, pk, L.m + (size_t)row0 * L.ld_m, L.ld_m, write_state ? n : 0,
                            h * (kQkv / kHeads), (h + 1) * (kQkv / kHeads), tid, kThreads);
        }
        return;
    }
    if (!write_state) return;
    if constexpr (MODE == kChunkMode) {
        // Both CTAs of the cluster (the two value heads of key head kh) have read their hist: shift the channels only
        // this CTA owns, v of head h and q (h even) or k (h odd) of key head kh.
        cluster_wait();
        const int cq = (h & 1) ? 2048 + kh * kDim : kh * kDim;
        const RowsF32 m{L.m, (size_t)L.ld_m};
        if (snap > 0 && snap <= n) {   // before the shift below: the same thread reads each channel's old hist first
            float* sh = L.snap + hist_off(L.s16);
            hist_snap(hist, sh, m, row0, snap, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
            hist_snap(hist, sh, m, row0, snap, cq, cq + kDim, tid, kThreads);
        }
        hist_shift(hist, m, row0, n, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
        hist_shift(hist, m, row0, n, cq, cq + kDim, tid, kThreads);
    } else {
        hist_shift(hist, RowsF32{stage_of(L, buf) + kRowM, kRowFloats}, row0, n, h * (kQkv / kHeads),
                   (h + 1) * (kQkv / kHeads), tid, kThreads, nchain, take);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// chunk_wy: the prompt scan in chunked (WY) form on tensor cores.
// Runs of kRun rows; per run and value head, from the state S0 at the run's start (G_t = dec_0 .. dec_t, P[t][s] =
// dec_{s+1} .. dec_t for s <= t, else 0; K, Q, V the run's kn, qs, v rows):
//   X_Q = Q S0, X_K = K S0                     (S0 rounded to f16 as the operand)
//   R = V - diag(G) X_K                         (f32)
//   D = T R,  T = (I + A)^-1 diag(beta),  A[t][s] = beta_t P[t][s] (k_t . k_s) for s < t   (solve in f32)
//   O = diag(G) X_Q + M D,  M[t][s] = P[t][s] (q_t . k_s) for s <= t
//   S = G_15 S0 + K^T diag(P[15][.]) D          (accumulated into the f32 state by the mma itself)
// The state is held transposed, S^T[j][i] (j value, i key), as the f32 accumulators of m16n8 tiles: state warp w
// owns j = 16 w .. 16 w + 15, 16 n-tiles of 8 i each (64 floats per thread, as the serial scan). An accumulator pair of
// tiles is exactly the A fragment of an m16k16 product, so S^T [Q; K]^T needs no shuffles. Padded rows of the last run
// get q = k = v = 0, beta = 0, dec = 1: they change nothing. Same Layer, Slot and launch contract as chunk().
namespace wy {
constexpr int kRun = 16;               // rows per run (the m16 / k16 of the products)
constexpr int kHalf = kRun / 2;        // an input warp's rows of a run
constexpr int kLdH = kDim + 8;         // f16 row stride of q, k (272 B: 8 ldmatrix rows on distinct banks)
constexpr int kLdV = kDim + 4;         // f32 row stride of v, o (the [t][j] accesses of a warp on distinct banks)
constexpr int kLdS = kRun + 8;         // f16 row stride of the 16 x 16 matrices T, M (48 B)
struct Smem {
    // run r in stage r & 1: what only its products read
    uint16_t qh[2][kRun][kLdH];        // qs as f16
    uint16_t kh[2][kRun][kLdH];        // kn as f16
    uint16_t th[2][kRun][kLdS];        // T as f16
    uint16_t mh[2][kRun][kLdS];        // M as f16
    // run r in place r % 3: what is made before the products of the run before it, or read after them
    float vo[3][kRun][kLdV];           // v (f32), from the run's products on its outputs o: a lane writes o over the v it read
    float p[3][kRun][kRun];            // P[t][s] (0 above the diagonal); row 15 = the state update's column scales
    float g[3][kRun];                  // G_t
    float beta[3][kRun];
    float am[kRun][kRun];              // A, the solve's scratch
    float dec[kRun];                   // the gates' scratch
    float cv[kDim][kTaps];             // v's conv taps
    float nw[kDim];                    // the norm's weights
    float ba[2][2][kRun];              // b, a of run r in r & 1
    float step[kThreads / 32][2][kRun];   // kMzByte: the steps of each warp's rows of m
};
// Behind it the rows each warp needs next, as they lie in memory; Four: a lane's four values of a row
template <class Four>
struct Rows {
    Four v[8][5][32];                  // state warps: m of their two rows of v and of the three before them,
    Four z[8][2][32];                  // z of their two rows of the norm
    Four qk[4][kHalf][32];             // input warps: m
};
template <class Four>
constexpr size_t kSmem = sizeof(Smem) + sizeof(Rows<Four>);
static_assert(sizeof(Smem) % 16 == 0 && kSmem<float4> <= 99 * 1024, "one CTA per SM, dynamic shared memory");
constexpr int kBarState = 6;           // named barriers beside FULL, EMPTY, PROD: the state warps' own
constexpr int kBarTurn = 7;            // + i: half i of the state warps may do its products
}   // namespace wy

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// Two f32 to f16x2, RN, `lo` in the low half (the lower k index of a fragment pair)
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint16_t h1(float x) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The state in accumulator form (S^T tiles, see above) from / to S[h][i][j]
__device__ __forceinline__ void wy_load_s(float (&acc)[16][4], const float* Sh, int j0, int q, int s16) {
    if (s16) {
        const uint16_t* S16 = reinterpret_cast<const uint16_t*>(Sh);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int i0 = 8 * nt + 2 * q;
            acc[nt][0] = h16f(S16[(size_t)i0 * kDim + j0], s16);
            acc[nt][1] = h16f(S16[(size_t)(i0 + 1) * kDim + j0], s16);
            acc[nt][2] = h16f(S16[(size_t)i0 * kDim + j0 + 8], s16);
            acc[nt][3] = h16f(S16[(size_t)(i0 + 1) * kDim + j0 + 8], s16);
        }
        return;
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int i0 = 8 * nt + 2 * q;
        acc[nt][0] = Sh[(size_t)i0 * kDim + j0];
        acc[nt][1] = Sh[(size_t)(i0 + 1) * kDim + j0];
        acc[nt][2] = Sh[(size_t)i0 * kDim + j0 + 8];
        acc[nt][3] = Sh[(size_t)(i0 + 1) * kDim + j0 + 8];
    }
}
__device__ __forceinline__ void wy_store_tile(const float (&c)[4], float* Sh, int nt, int j0, int q, int s16) {
    const int i0 = 8 * nt + 2 * q;
    if (s16) {
        uint16_t* S16 = reinterpret_cast<uint16_t*>(Sh);
        const uint32_t a = pack16(c[0], c[2], s16), b = pack16(c[1], c[3], s16);
        S16[(size_t)i0 * kDim + j0] = (uint16_t)(a & 0xffffu);
        S16[(size_t)(i0 + 1) * kDim + j0] = (uint16_t)(b & 0xffffu);
        S16[(size_t)i0 * kDim + j0 + 8] = (uint16_t)(a >> 16);
        S16[(size_t)(i0 + 1) * kDim + j0 + 8] = (uint16_t)(b >> 16);
        return;
    }
    Sh[(size_t)i0 * kDim + j0] = c[0];
    Sh[(size_t)(i0 + 1) * kDim + j0] = c[1];
    Sh[(size_t)i0 * kDim + j0 + 8] = c[2];
    Sh[(size_t)(i0 + 1) * kDim + j0 + 8] = c[3];
}

// Where m and z come from (gdn.h Layer): kMzF32 the f32 rows; kMzF16 the f16 rows; kMzRound the f32 rows, rounded to f16 as
// they are read (the same bits as kMzF16); kMzByte m's codes and z's gates. Everything after the read is one code.
enum MzForm { kMzF32, kMzF16, kMzRound, kMzByte };
// Byte k of a word as 2^15 + byte
__device__ __forceinline__ float byte_f(uint32_t w, int k) { return __uint_as_float(__byte_perm(w, 0x47000000u, 0x7504u + (k << 4))); }
// 128 neighbouring channels of a slot's rows i >= 0 of m or z: all that reads m or z goes through this and m_at. A row past
// the last one reads as the last one; nothing made of it is stored.
template <int MZ>
struct MzRows {
    static constexpr bool kByte = MZ == kMzByte;
    using Val = std::conditional_t<kByte, uint8_t, std::conditional_t<MZ == kMzF16, uint16_t, float>>;
    using Four = std::conditional_t<kByte, uint32_t, std::conditional_t<MZ == kMzF16, uint2, float4>>;
    const char* p;         // row 0
    unsigned stride;       // bytes from row to row
    int last;              // the last row
    const uint16_t* st;    // kMzByte, m: row 0's step of the first 64 channels; that of the others is ld_st further
    int ld_st;
    __device__ __forceinline__ MzRows(const Val* rows, int ld, const uint16_t* steps, int ld_steps, int row0, int n, int c)
        : p(reinterpret_cast<const char*>(rows + (size_t)row0 * ld + c)), stride((unsigned)ld * (unsigned)sizeof(Val)), last(n - 1),
          st(steps + (size_t)(c / 64) * ld_steps + row0), ld_st(ld_steps) {}
    __device__ __forceinline__ const char* row(int i) const { return p + (uint64_t)(unsigned)min(i, last) * stride; }
    __device__ __forceinline__ Four load(int i, int lane) const { return reinterpret_cast<const Four*>(row(i))[lane]; }
    __device__ __forceinline__ uint32_t step(int i, int group) const {   // as bf16 bits
        if constexpr (kByte) return st[(size_t)group * ld_st + (unsigned)min(i, last)];
        else return 0u;
    }
    // Starts copying rows i .. i + N - 1 to dst: a lane has 16 bytes per instruction
    template <int N>
    __device__ __forceinline__ void copy(const Four (&dst)[N][32], int i, int lane) const {
        constexpr int kPieces = kDim * (int)sizeof(Val) / 16;   // of a row: 8, 16 or 32, so a lane's are at one place in their rows
        const int at = 16 * (lane % kPieces);
#pragma unroll
        for (int e = lane; e < N * kPieces; e += 32) cp_async16(smem_u32(dst) + 16u * e, row(i + e / kPieces) + at);
    }
    // A lane's four values of m as f32; s: its row's step
    static __device__ __forceinline__ float4 f32(const Four& v, float s) {
        if constexpr (kByte) {   // (byte - 128) s, exact
            const float o = __fmul_rn(-32896.f, s);
            return make_float4(__fmaf_rn(byte_f(v, 0), s, o), __fmaf_rn(byte_f(v, 1), s, o), __fmaf_rn(byte_f(v, 2), s, o),
                               __fmaf_rn(byte_f(v, 3), s, o));
        } else if constexpr (MZ == kMzF16) return make_float4(f16lo(v.x), f16hi(v.x), f16lo(v.y), f16hi(v.y));
        else if constexpr (MZ == kMzRound) return make_float4(rn16(v.x), rn16(v.y), rn16(v.z), rn16(v.w));
        else return v;
    }
    // of z: its gates from the bytes (byte / 255, rounded once), else z itself
    static __device__ __forceinline__ float4 z32(const Four& v) {
        if constexpr (kByte) {
            constexpr float c = 1.f / 255, o = -32768.f * c;
            return make_float4(__fmaf_rn(byte_f(v, 0), c, o), __fmaf_rn(byte_f(v, 1), c, o), __fmaf_rn(byte_f(v, 2), c, o),
                               __fmaf_rn(byte_f(v, 3), c, o));
        } else return f32(v, 0.f);
    }
};
// m of channel c in row `row` of the layer's rows, for the history
template <int MZ>
__device__ __forceinline__ float m_at(const Layer& L, size_t row, int c) {
    if constexpr (MZ == kMzByte)
        return __fmul_rn((float)(L.mz8[row * L.ld_mz8 + c] - 128), bf16f(L.mstep[(size_t)(c / 64) * L.ld_mstep + row]));
    else if constexpr (MZ == kMzF16) return f16f(L.m16[row * L.ld_m16 + c]);
    else if constexpr (MZ == kMzRound) return rn16(L.m[row * L.ld_m + c]);
    else return L.m[row * L.ld_m + c];
}

// c[u] = rows t of `a` times rows s = 8 u .. 8 u + 7 of `bm` over the 128 channels (both f16 [16][kLdH]); C layout:
// c[u][0..3] = (t = g, s = 8u + 2q), (g, s + 1), (g + 8, s), (g + 8, s + 1) with g = lane / 4, q = lane % 4.
__device__ __forceinline__ void wy_dots(const uint16_t (&a)[wy::kRun][wy::kLdH], const uint16_t (&bm)[wy::kRun][wy::kLdH],
                                        int lane, float (&c)[2][4]) {
    // ldmatrix matrix m = lane / 8: A rows 8 (m & 1) + lane % 8, channels + 8 (m >> 1); B rows 8 (m >> 1) + lane % 8,
    // channels + 8 (m & 1)
    const uint32_t aa = smem_u32(&a[(lane & 7) + ((lane >> 3) & 1) * 8][(lane >> 4) * 8]);
    const uint32_t ba = smem_u32(&bm[(lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) c[u][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < kDim / 16; ++ks) {
        uint32_t af[4], bf[4];
        ldsm4(af, aa + 32u * ks);
        ldsm4(bf, ba + 32u * ks);
        mma16(c[0], af, bf[0], bf[1]);
        mma16(c[1], af, bf[2], bf[3]);
    }
}
// Where a lane's entries of a 16 x 16 matrix start in that layout: (g, 2q); the others are 8 columns and 8 rows on. One
// address per matrix and constant offsets: addresses of their own for all entries end up on the stack.
template <class T>
__device__ __forceinline__ T* wy_at(T* m, int ld, int lane) { return m + (lane >> 2) * ld + 2 * (lane & 3); }
// The lane as a value the compiler does not know: what is computed from it stays where it is used, instead of being kept
// in registers across the whole loop.
__device__ __forceinline__ int fresh(int lane) {
    asm volatile("" : "+r"(lane));
    return lane;
}

// The gates of a run whose rows' b and a the lanes hold (row = lane; rows past the end: dec 1, beta 0): beta, G and P.
// P's row t from s = t down: products, never quotients (dec may be 0). dec <= 1, so a maximum with 1 leaves a dec out of
// row t's chain and a minimum with 0 clears the entries above the diagonal.
__device__ __forceinline__ void wy_gates(wy::Smem& sm, int c, int lane, float b, float a, float dtb, float alog, bool past) {
    using wy::kRun;
    float dec, beta;
    gates(b, a, dtb, alog, dec, beta);
    if (past) dec = 1.f, beta = 0.f;
    if (lane < kRun) sm.dec[lane] = dec;
    __syncwarp();
    if (lane >= kRun) return;
    float d[kRun], pr[kRun];
#pragma unroll
    for (int i = 0; i < kRun; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.dec[i]);
        d[i] = v.x, d[i + 1] = v.y, d[i + 2] = v.z, d[i + 3] = v.w;
    }
    const float t = (float)lane;
    float x = 1.f;
    pr[kRun - 1] = __saturatef(__fadd_rn(t, (float)(2 - kRun)));   // 1 in the last row, else 0
#pragma unroll
    for (int s = kRun - 2; s >= 0; --s) {
        x = __fmul_rn(x, fmaxf(d[s + 1], __saturatef(__fadd_rn((float)(s + 1), -t))));   // 1 where s >= t, else 0
        pr[s] = fminf(x, __saturatef(__fadd_rn(t, (float)(1 - s))));                    // 1 where s <= t, else 0
    }
    sm.g[c][lane] = __fmul_rn(pr[0], d[0]);
    sm.beta[c][lane] = beta;
#pragma unroll
    for (int s = 0; s < kRun; s += 4)
        *reinterpret_cast<float4*>(&sm.p[c][lane][s]) = make_float4(pr[s], pr[s + 1], pr[s + 2], pr[s + 3]);
}

// M[t][s] = P[t][s] (q_t . k_s) (P is 0 above the diagonal), as f16.
__device__ __forceinline__ void wy_make_m(wy::Smem& sm, int b, int c, int lane) {
    const float* p = wy_at(&sm.p[c][0][0], wy::kRun, lane);
    uint16_t* m = wy_at(&sm.mh[b][0][0], wy::kLdS, lane);
    float2 e[2][2];   // loaded ahead of the products, not after them
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int i = 0; i < 2; ++i) e[u][i] = *reinterpret_cast<const float2*>(p + 8 * wy::kRun * i + 8 * u);
    float d[2][4];
    wy_dots(sm.qh[b], sm.kh[b], lane, d);
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<uint32_t*>(m + 8 * wy::kLdS * i + 8 * u) =
                h2(__fmul_rn(e[u][i].x, d[u][2 * i]), __fmul_rn(e[u][i].y, d[u][2 * i + 1]));
}

// T = (I + A)^-1 diag(beta) by forward substitution in f32 (lane s < 16 holds column s of the inverse, which is lower
// triangular with a unit diagonal), stored as f16.
__device__ __forceinline__ void wy_make_t(wy::Smem& sm, int b, int c, int lane) {
    using wy::kRun;
    float bp[2][4];   // beta_t P[t][s]
    {
        const float* be = &sm.beta[c][lane >> 2];
        const float* p = wy_at(&sm.p[c][0][0], kRun, lane);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float bt = be[8 * i];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float2 e = *reinterpret_cast<const float2*>(p + 8 * kRun * i + 8 * u);
                bp[u][2 * i] = __fmul_rn(bt, e.x), bp[u][2 * i + 1] = __fmul_rn(bt, e.y);
            }
        }
    }
    float d[2][4];
    wy_dots(sm.kh[b], sm.kh[b], lane, d);
    float* am = wy_at(&sm.am[0][0], kRun, lane);
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t = (lane >> 2) + 8 * i, s = 8 * u + 2 * (lane & 3);
            const float a0 = __fmul_rn(bp[u][2 * i], d[u][2 * i]), a1 = __fmul_rn(bp[u][2 * i + 1], d[u][2 * i + 1]);
            *reinterpret_cast<float2*>(am + 8 * kRun * i + 8 * u) = make_float2(s < t ? a0 : 0.f, s + 1 < t ? a1 : 0.f);
        }
    __syncwarp();
    if (lane >= kRun) return;
    // Four rows t at a time, so that their operations overlap. Each row's sum runs over s = 0, 1, .. as if the rows were
    // solved one after the other: part of the arithmetic.
    float x[kRun];
    const float bc = sm.beta[c][lane];
#pragma unroll
    for (int k = 0; k < kRun; k += 4) {
        float a[4][kRun], y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[i] = lane == k + i ? 1.f : 0.f;
#pragma unroll
            for (int s = 0; s < k + i; s += 4) {
                const float4 v = *reinterpret_cast<const float4*>(&sm.am[k + i][s]);
                a[i][s] = v.x, a[i][s + 1] = v.y, a[i][s + 2] = v.z, a[i][s + 3] = v.w;
            }
        }
#pragma unroll
        for (int s = 0; s < k + 3; ++s)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (s == k + i) x[s] = y[i];
                if (s < k + i) y[i] = __fmaf_rn(-a[i][s], x[s], y[i]);
            }
        x[k + 3] = y[3];
    }
    uint16_t* th = &sm.th[b][0][lane];
#pragma unroll
    for (int t = 0; t < kRun; ++t) th[t * wy::kLdS] = h1(__fmul_rn(x[t], bc));
}

// The products of one run by a state warp (see above), first those that give o -> sm.vo, and D^T for the state's: a lane's
// pieces dd. b: the run's stage, c: its place.
__device__ __forceinline__ void wy_outputs(const float (&acc)[16][4], wy::Smem& sm, int b, int c, int warp, int lane, float (&dd)[2][4]) {
    const int g = lane >> 2, q = lane & 3, j0 = 16 * warp + g;
    // B fragments from rows t of a [16][ld] f16 matrix (n = t, k = column): ldmatrix matrix m = lane / 8 -> rows
    // 8 (m >> 1) + lane % 8, columns + 8 (m & 1); registers 0, 1 = n-tile 0 (k lo, hi), 2, 3 = n-tile 1
    const int bt = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;
    // 1. X_Q^T, X_K^T = S0^T [Q; K]^T: m = j, n = t, k = i (8 steps of 16 keys)
    float xq[2][4] = {}, xk[2][4] = {};
    {
        const uint32_t qa = smem_u32(&sm.qh[b][bt][bc]);
        constexpr uint32_t kQK = offsetof(wy::Smem, kh) - offsetof(wy::Smem, qh);   // from a q to its k: one address for both
#pragma unroll
        for (int ks = 0; ks < kDim / 16; ++ks) {
            uint32_t a[4];
            a[0] = h2(acc[2 * ks][0], acc[2 * ks][1]);
            a[1] = h2(acc[2 * ks][2], acc[2 * ks][3]);
            a[2] = h2(acc[2 * ks + 1][0], acc[2 * ks + 1][1]);
            a[3] = h2(acc[2 * ks + 1][2], acc[2 * ks + 1][3]);
            uint32_t bq[4], bk[4];
            ldsm4(bq, qa + 32u * ks);
            ldsm4(bk, qa + kQK + 32u * ks);
            mma16(xq[0], a, bq[0], bq[1]);
            mma16(xq[1], a, bq[2], bq[3]);
            mma16(xk[0], a, bk[0], bk[1]);
            mma16(xk[1], a, bk[2], bk[3]);
        }
    }
    // what the next products need, loaded while the last ones run
    float G[2][2], v[2][4];   // rows t = 8 u + 2 q, t + 1 (columns j0, j0 + 8)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = 8 * u + 2 * q;
        const float2 e = *reinterpret_cast<const float2*>(&sm.g[c][t]);
        G[u][0] = e.x, G[u][1] = e.y;
        v[u][0] = sm.vo[c][t][j0], v[u][1] = sm.vo[c][t + 1][j0], v[u][2] = sm.vo[c][t][j0 + 8], v[u][3] = sm.vo[c][t + 1][j0 + 8];
    }
    uint32_t bt4[4], bm4[4];
    ldsm4(bt4, smem_u32(&sm.th[b][bt][bc]));
    ldsm4(bm4, smem_u32(&sm.mh[b][bt][bc]));
    // 2. R^T = V^T - X_K^T diag(G), columns s = t (+ 1), rows j0, j0 + 8
    uint32_t ar[4];
    {
        float r[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int e = 0; e < 4; ++e) r[u][e] = __fmaf_rn(-G[u][e & 1], xk[u][e], v[u][e]);
        ar[0] = h2(r[0][0], r[0][1]);
        ar[1] = h2(r[0][2], r[0][3]);
        ar[2] = h2(r[1][0], r[1][1]);
        ar[3] = h2(r[1][2], r[1][3]);
    }
    // 3. D^T = R^T T^T (k = s, n = t)
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) dd[u][e] = 0.f;
    mma16(dd[0], ar, bt4[0], bt4[1]);
    mma16(dd[1], ar, bt4[2], bt4[3]);
    // 4. O^T = diag(G) X_Q^T + D^T M^T, for the norm in the place of v
    {
        float oo[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int e = 0; e < 4; ++e) oo[u][e] = __fmul_rn(G[u][e & 1], xq[u][e]);
        const uint32_t ad[4] = {h2(dd[0][0], dd[0][1]), h2(dd[0][2], dd[0][3]), h2(dd[1][0], dd[1][1]),
                                h2(dd[1][2], dd[1][3])};
        mma16(oo[0], ad, bm4[0], bm4[1]);
        mma16(oo[1], ad, bm4[2], bm4[3]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = 8 * u + 2 * q;
            sm.vo[c][t][j0] = oo[u][0];
            sm.vo[c][t + 1][j0] = oo[u][1];
            sm.vo[c][t][j0 + 8] = oo[u][2];
            sm.vo[c][t + 1][j0 + 8] = oo[u][3];
        }
    }
}

// 5. S^T = G_e S0^T + (D^T diag(P[e][.])) K, e = 15 (the update) or a snapshot's row. K as B (k = s, n = i) transposed by
// ldmatrix: matrix m = lane / 8 -> rows s = 8 (m & 1) + lane % 8, keys + 8 (m >> 1)
__device__ __forceinline__ uint32_t wy_kt(const wy::Smem& sm, int b, int lane) {
    return smem_u32(&sm.kh[b][(lane & 7) + ((lane >> 3) & 1) * 8][(lane >> 4) * 8]);
}
__device__ __forceinline__ void wy_scaled(const float (&dd)[2][4], const float (&e)[wy::kRun], int lane, uint32_t (&a)[4]) {
    const float2 e0 = *reinterpret_cast<const float2*>(e + 2 * (lane & 3)), e1 = *reinterpret_cast<const float2*>(e + 2 * (lane & 3) + 8);
    a[0] = h2(__fmul_rn(dd[0][0], e0.x), __fmul_rn(dd[0][1], e0.y));
    a[1] = h2(__fmul_rn(dd[0][2], e0.x), __fmul_rn(dd[0][3], e0.y));
    a[2] = h2(__fmul_rn(dd[1][0], e1.x), __fmul_rn(dd[1][1], e1.y));
    a[3] = h2(__fmul_rn(dd[1][2], e1.x), __fmul_rn(dd[1][3], e1.y));
}
// The state after row ks of the run -> snapS, through temporaries
__device__ __forceinline__ void wy_snapshot(const float (&acc)[16][4], const wy::Smem& sm, int b, int c, int warp, int lane,
                                            const float (&dd)[2][4], int ks, float* snapS, int s16) {
    uint32_t ae[4];
    wy_scaled(dd, sm.p[c][ks], lane, ae);
    const float Gk = sm.g[c][ks];
    const uint32_t kt = wy_kt(sm, b, lane);
#pragma unroll
    for (int np = 0; np < 8; ++np) {
        uint32_t bk[4];
        __syncwarp();   // one pair of tiles after the other: few registers beside the state's
        ldsm4t(bk, kt + 32u * np);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int nt = 2 * np + e;
            float x[4] = {__fmul_rn(acc[nt][0], Gk), __fmul_rn(acc[nt][1], Gk), __fmul_rn(acc[nt][2], Gk),
                          __fmul_rn(acc[nt][3], Gk)};
            mma16(x, ae, bk[2 * e], bk[2 * e + 1]);
            wy_store_tile(x, snapS, nt, 16 * warp + (lane >> 2), lane & 3, s16);
        }
    }
    __syncwarp();
}
// The state after the run. beside(i), i = 0 .. 7: other work, to run in the waits of the products.
template <class Beside>
__device__ __forceinline__ void wy_update(float (&acc)[16][4], const wy::Smem& sm, int b, int c, int lane, const float (&dd)[2][4],
                                          const Beside& beside) {
    uint32_t ae[4];
    wy_scaled(dd, sm.p[c][wy::kRun - 1], lane, ae);
    const float Gl = sm.g[c][wy::kRun - 1];
    const uint32_t kt = wy_kt(sm, b, lane);
#pragma unroll
    for (int np = 0; np < 8; ++np) {
        uint32_t bk[4];
        ldsm4t(bk, kt + 32u * np);
        beside(np);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int nt = 2 * np + e;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[nt][k] = __fmul_rn(acc[nt][k], Gl);
            mma16(acc[nt], ae, bk[2 * e], bk[2 * e + 1]);
        }
    }
}

// The conv history after the chunk (and the snapshot's) for the channels of v of head h and the 128 from cqk on; m(row, c)
template <class M>
__device__ __forceinline__ void wy_hist(const Layer& L, float* hist, const M& m, int row0, int n, int snap, int h, int cqk, int tid) {
    if (snap > 0 && snap <= n) {
        float* sh = L.snap + hist_off(L.s16);
        hist_snap(hist, sh, m, row0, snap, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
        hist_snap(hist, sh, m, row0, snap, cqk, cqk + kDim, tid, kThreads);
    }
    hist_shift(hist, m, row0, n, 4096 + h * kDim, 4096 + (h + 1) * kDim, tid, kThreads);
    hist_shift(hist, m, row0, n, cqk, cqk + kDim, tid, kThreads);
}

// grid (32 heads, max_slots) in clusters of 2, kThreads, dynamic shared memory wy::Smem and wy::Rows.
// Warps 8..11 (input warps) make a run's q (8, 9) and k (10, 11), eight rows each, then its M (8) and T (9); warp 10
// makes P, G and beta one run ahead. Warps 0..7 hold the state. In round r they do run r's products, and beside them
// what else there is to do, two rows each: the norm of run r - 1 with its store, and v of run r + 2. The two halves of
// these warps take turns at the products up to o (0..3, then 4..7), so the tensor cores work for one half while the other
// half's state updates, convolutions, sigmoids and sums run. The shuffle chains (the norm's sum of squares, the largest
// values behind the codes of Layer::qm8) run between the products of the state's update, those codes a round later.
//   input warps:  q, k of run r; [r >= 2] sync EMPTY[b]; store them; sync PROD; M, T; arrive FULL[b]; P of run r + 1
//   first half:   [r >= 1] sync TURN[0]; sync FULL[b]; o; arrive TURN[1]; S; arrive EMPTY[b]; norm of run r - 1, v of run r + 2
//   second half:  sync TURN[1]; o; arrive TURN[0]; S; arrive EMPTY[b]; norm of run r - 1, v of run r + 2
// Round nruns has no products, only the last run's norm; the round after it stores that run's codes, where codes are wanted.
// The rows of m and z are copied to shared memory a round ahead of their use, not loaded into registers: there are not
// enough of them, and a load that the compiler puts on the stack waits for the memory right there.
template <int MZ>
__global__ void __launch_bounds__(kThreads, 1) wy_kernel(Layer L) {
    using MRows = MzRows<MZ>;
    using Four = typename MRows::Four;
    using wy::kRun, wy::kHalf, wy::kBarState, wy::kBarTurn;
    extern __shared__ __align__(16) unsigned char wy_smem[];
    wy::Smem& sm = *reinterpret_cast<wy::Smem*>(wy_smem);
    wy::Rows<Four>& in = *reinterpret_cast<wy::Rows<Four>*>(wy_smem + sizeof(wy::Smem));
    pdl_trigger();
    const int h = blockIdx.x, kh = h >> 1, tid = threadIdx.x;
    const Slot* sp = L.slots + blockIdx.y;
    const int n = sp->nrows, row0 = sp->row0;   // host-written: legal before the wait
    float* S = L.state_base + (size_t)sp->state * L.state_stride;
    const int s16 = L.s16;
    float* Sh = head_s(S, h, s16);
    float* hist = S + hist_off(s16);
    const int snap = L.snap ? sp->snap : 0;
    const int warp = tid >> 5, lane = tid & 31;
    const bool state = tid < kCons;
    const int iw = warp - kCons / 32;                        // input warp 0..3
    const int j0 = 16 * warp + (lane >> 2), q = lane & 3;    // state warps
    float acc[16][4];
    if (state && n > 0) wy_load_s(acc, Sh, j0, q, s16);      // S before the wait (chunk() contract)
    // this warp's channels of m: v of head h, or q or k of key head kh
    const int cb = state ? 4096 + h * kDim : iw < 2 ? kh * kDim : 2048 + kh * kDim, c0 = cb + lane * 4;
    float cw[4][kTaps];
    load_conv(L.w.conv, c0, cw);
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            sm.nw[4 * lane + e] = bf16f(L.w.norm[4 * lane + e]);
            *reinterpret_cast<float4*>(sm.cv[4 * lane + e]) = make_float4(cw[e][0], cw[e][1], cw[e][2], cw[e][3]);
        }
    }
    pdl_wait();
    unsigned* done = L.done ? L.done + blockIdx.y * kHeads + h : nullptr;
    if (n <= 0) {
        if (done && tid == 0) st_release(done, kRowsDone);
        return;
    }
    const int nruns = (n + kRun - 1) / kRun;
    const MRows m = [&] {
        if constexpr (MZ == kMzByte) return MRows(L.mz8, L.ld_mz8, L.mstep, L.ld_mstep, row0, n, cb);
        else if constexpr (MZ == kMzF16) return MRows(L.m16, L.ld_m16, nullptr, 0, row0, n, cb);
        else return MRows(L.m, L.ld_m, nullptr, 0, row0, n, cb);
    }();
    const MRows z = [&] {
        if constexpr (MZ == kMzByte) return MRows(L.mz8, L.ld_mz8, nullptr, 0, row0, n, kQkv + h * kDim);
        else if constexpr (MZ == kMzF16) return MRows(L.z16, L.ld_z16, nullptr, 0, row0, n, h * kDim);
        else return MRows(L.z, L.ld_z, nullptr, 0, row0, n, h * kDim);
    }();
    auto row_now = [&](int i) { return MRows::f32(m.load(i, lane), bf16f((uint16_t)m.step(i, lane >> 4))); };
    // the three rows before this warp's first one: the history, then the slot's own rows. Read before the cluster
    // arrive: the sibling CTA shifts hist only after both have read it
    float4 hh[3];
    const int first = state ? 2 * warp : kHalf * (iw & 1);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = first - 3 + i;
        hh[i] = r < 0 ? *reinterpret_cast<const float4*>(hist + (r + 3) * kQkv + c0) : row_now(r);
    }
    cluster_arrive();
    // kMzByte: the steps of a warp's rows i, i + 1, .. (up to 16) and both its groups of 64 channels, one per lane and a
    // round ahead like the rows; put_steps() hands them to the warp. Their bits: a conversion would wait for the memory
    uint32_t ahead = 0u;
    auto load_steps = [&](int i, int rows) {
        if constexpr (MRows::kByte) ahead = m.step(max(0, i + min(lane & 15, rows - 1)), lane >> 4);   // < 0: the history's rows
    };
    auto put_steps = [&] {
        if constexpr (MRows::kByte) sm.step[warp][lane >> 4][lane & 15] = bf16f((uint16_t)ahead);
    };
    auto step_of = [&](int k) {
        if constexpr (MRows::kByte) return sm.step[warp][lane >> 4][k];
        else return 0.f;
    };

    if (state) {
        float* snapS = L.snap ? head_s(L.snap, h, s16) : nullptr;
        const int rsnap = snap > 0 && snap <= n ? (snap - 1) / kRun : -1;
        const int half = warp >> 2, t = 2 * warp;   // the warp's rows of a run in v and in the norm: t, t + 1
        // v's conv of two rows x[3], x[4]. The taps from shared memory: no registers for them beside the state
        auto conv = [&](const float4 (&x)[5], float* u) {
            float4 w[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) w[e] = *reinterpret_cast<const float4*>(sm.cv[4 * lane + e]);
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float a = __fmul_rn(w[e].x, (&x[k].x)[e]);
                    a = __fmaf_rn(w[e].y, (&x[k + 1].x)[e], a);
                    a = __fmaf_rn(w[e].z, (&x[k + 2].x)[e], a);
                    u[4 * k + e] = __fmaf_rn(w[e].w, (&x[k + 3].x)[e], a);
                }
        };
        // v = u sigm(u) of run r into place c (rows past the end: 0)
        auto put_v = [&](int r, int c, const float* u, const float* sg) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const bool ok = r * kRun + t + k < n;
                float y[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) y[e] = ok ? __fmul_rn(u[4 * k + e], sg[4 * k + e]) : 0.f;
                *reinterpret_cast<float4*>(&sm.vo[c][t + k][4 * lane]) = make_float4(y[0], y[1], y[2], y[3]);
            }
        };
        // A round's rows: m for v of run rv, z for the norm of run rz
        auto fetch = [&](int rv, int rz) {
            m.copy(in.v[warp], rv * kRun + t - 3, lane);
            z.copy(in.z[warp], rz * kRun + t, lane);
            cp_commit();
            load_steps(rv * kRun + t - 3, 5);
        };
        bar_sync(kBarState, kCons);   // the taps and the norm's weights are there
        {   // v of runs 0 and 1
            float4 x[5] = {hh[0], hh[1], hh[2], row_now(t), row_now(t + 1)};
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                float u[8], sg[8];
                conv(x, u);
                sigm_n(u, sg);
                put_v(r, r, u, sg);
#pragma unroll
                for (int k = 0; k < 5; ++k) x[k] = row_now(kRun + t - 3 + k);
            }
        }
        fetch(2, 0);
        bar_sync(kBarState, kCons);
        int c = 0;   // r % 3: run r's place
        float ov[2][4], ss[2];
        Q8mRows<2> out;   // r of the run before the last one, on its way out
        for (int r = 0; r <= nruns + 1; ++r) {
            const int b = r & 1;
            const int cp = c == 0 ? 2 : c - 1;   // the place of runs r - 1 and r + 2: o of the one, then v of the other
            // Beside the update of S: the sums of squares of run r - 1's o, and the codes of run r - 2. Both are chains of
            // shuffles, which nothing would fill
            const size_t rs = (size_t)(row0 + (r - 2) * kRun + t), ends = r >= 2 && L.qm8 ? (size_t)(row0 + n) : 0;
            float sh[2];
            auto beside = [&](int i) {
                if (i == 0) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const float4 o4 = *reinterpret_cast<const float4*>(&sm.vo[cp][t + k][4 * lane]);
                        ov[k][0] = o4.x, ov[k][1] = o4.y, ov[k][2] = o4.z, ov[k][3] = o4.w;
                        ss[k] = sq_sum4(ov[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    if (i >= 1 && i <= 5) ss[k] = __fadd_rn(ss[k], sh[k]);
                    if (i <= 4) sh[k] = __shfl_xor_sync(0xffffffffu, ss[k], 16 >> i);
                }
                if (i >= 1 && i <= 4) out.merge();
                if (i <= 3) out.send(1 << i);
                if (i == 4) out.store(L, rs, ends, h, lane);
            };
            if (r < nruns) {
                if (half == 0) {
                    if (r) bar_sync(kBarTurn, kCons);
                    bar_sync(kBarFull + b, kCons);
                } else {
                    bar_sync(kBarTurn + 1, kCons);
                }
                float dd[2][4];
                wy_outputs(acc, sm, b, c, warp, lane, dd);
                if (half == 0) bar_arrive(kBarTurn + 1, kCons);
                else if (r + 1 < nruns) bar_arrive(kBarTurn, kCons);
                if (r == rsnap) wy_snapshot(acc, sm, b, c, warp, lane, dd, (snap - 1) % kRun, snapS, s16);
                wy_update(acc, sm, b, c, lane, dd, beside);
                if (r + 2 < nruns) bar_arrive(kBarEmpty + b, kThreads);   // done with the stage
                // gdn16: S rounded at every run end, so a read split at a run boundary (a cached prefix, a snapshot
                // point) gives what the unbroken read gives, as in f32 (the chunked form cannot round per row)
                if (s16) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        const uint32_t a = pack16(acc[nt][0], acc[nt][1], s16), e = pack16(acc[nt][2], acc[nt][3], s16);
                        acc[nt][0] = h16f((uint16_t)(a & 0xffffu), s16), acc[nt][1] = h16f((uint16_t)(a >> 16), s16);
                        acc[nt][2] = h16f((uint16_t)(e & 0xffffu), s16), acc[nt][3] = h16f((uint16_t)(e >> 16), s16);
                    }
                }
            } else {
                if (r == nruns) bar_sync(kBarState, kCons);   // the last run's o is complete
#pragma unroll
                for (int i = 0; i < 8; ++i) beside(i);
                if (r > nruns) break;
            }
            Four xm[5], xz[2];
            float st[5];
            cp_wait<0>();
            put_steps();
            __syncwarp();   // the lanes read what other lanes copied
#pragma unroll
            for (int k = 0; k < 5; ++k) xm[k] = in.v[warp][k][lane], st[k] = step_of(k);
#pragma unroll
            for (int k = 0; k < 2; ++k) xz[k] = in.z[warp][k][lane];
            if (r < nruns) {
                __syncwarp();   // and have them before the next rows come
                fetch(r + 3, r);
            }
            constexpr int kSig = MRows::kByte ? 8 : 16;   // one batch of sigmoids: v's eight and, where z comes as z, its eight
            float u[kSig], sg[kSig], gate[2][4];
            {
                const float4 x[5] = {MRows::f32(xm[0], st[0]), MRows::f32(xm[1], st[1]), MRows::f32(xm[2], st[2]),
                                     MRows::f32(xm[3], st[3]), MRows::f32(xm[4], st[4])};
                conv(x, u);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float4 z4 = MRows::z32(xz[k]);
                float* d = MRows::kByte ? gate[k] : u + 8 + 4 * k;
                d[0] = z4.x, d[1] = z4.y, d[2] = z4.z, d[3] = z4.w;
            }
            sigm_n(u, sg);
#pragma unroll
            for (int e = 8; e < kSig; ++e) gate[e / 4 - 2][e % 4] = sg[e];
            put_v(r + 2, cp, u, sg);
            const float4 nw = *reinterpret_cast<const float4*>(&sm.nw[4 * lane]);
            float rv[2][4];
#pragma unroll
            for (int k = 0; k < 2; ++k) gated_norm(ov[k], ss[k], nw, gate[k], rv[k]);
            out.take(rv);
            if (__builtin_expect(!L.qm8, 0)) {
                // no run before the first: no row below `end`
                const size_t rw = (size_t)(row0 + (r - 1) * kRun + t), end = r ? (size_t)(row0 + n) : 0;
#pragma unroll
                for (int k = 0; k < 2; ++k)
                    if (rw + k < end) store_row<true>(L, rw + k, h, lane, ov[k], rv[k]);
            }
            c = c == 2 ? 0 : c + 1;
        }
        bar_sync(kBarState, kCons);
        if (done && tid == 0) st_release(done, kRowsDone);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) wy_store_tile(acc[nt], Sh, nt, j0, q, s16);
    } else {
        const float dtb = bf16f(L.w.dt_bias[h]), alog = bf16f(L.w.a_log[h]);
        const int t = kHalf * (iw & 1);   // this warp's rows of a run: t .. t + 7
        const float *bh = L.b + (size_t)row0 * L.ld_b + h, *ah = L.a + (size_t)row0 * L.ld_a + h;
        Four xh[3];   // the three rows before the next run's
        // the rows of run r, and b, a of the run after it
        auto fetch = [&](int r) {
            m.copy(in.qk[iw], r * kRun + t, lane);
            if (iw == 2 && lane < kRun) {
                const int row = min((r + 1) * kRun + lane, n - 1);
                cp_async4(smem_u32(&sm.ba[(r + 1) & 1][0][lane]), bh + (size_t)row * L.ld_b);
                cp_async4(smem_u32(&sm.ba[(r + 1) & 1][1][lane]), ah + (size_t)row * L.ld_a);
            }
            cp_commit();
            load_steps(r * kRun + t - 3, 3 + kHalf);
            if (r)
#pragma unroll
                for (int k = 0; k < 3; ++k) xh[k] = m.load(r * kRun + t - 3 + k, lane);
        };
        if (iw == 2) {
            const int row = min(lane, n - 1);
            wy_gates(sm, 0, lane, bh[(size_t)row * L.ld_b], ah[(size_t)row * L.ld_a], dtb, alog, lane >= n);
        }
        // The history has to have arrived before the loop: its registers are the loop's too, and the first use of a value
        // that may still be on its way waits, in every round, for all loads that share its scoreboard. An addition waits
#pragma unroll
        for (int k = 0; k < 3; ++k)
            hh[k] = make_float4(__fadd_rn(hh[k].x, -0.f), __fadd_rn(hh[k].y, -0.f), __fadd_rn(hh[k].z, -0.f),
                                __fadd_rn(hh[k].w, -0.f));
        fetch(0);
        int c = 0;
        for (int r = 0; r < nruns; ++r) {
            const int b = r & 1;
            Four x[kHalf];
            float st[3 + kHalf];
            cp_wait<0>();
            put_steps();
            __syncwarp();
#pragma unroll
            for (int k = 0; k < kHalf; ++k) x[k] = in.qk[iw][k][lane];
#pragma unroll
            for (int k = 0; k < 3 + kHalf; ++k) st[k] = step_of(k);
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 3; ++k)
                if (r) hh[k] = MRows::f32(xh[k], st[k]);
            if (r + 1 < nruns) fetch(r + 1);
            float4 xf[kHalf];
#pragma unroll
            for (int k = 0; k < kHalf; ++k) xf[k] = MRows::f32(x[k], st[3 + k]);
            float y[kHalf][4], inv[kHalf];
            conv_silu_n(cw, hh, xf, y);
            l2_inv_n(y, inv);
            uint2 w[kHalf];
#pragma unroll
            for (int k = 0; k < kHalf; ++k) {
                const float4 o4 = iw < 2 ? q_scaled(y[k], inv[k]) : k_normed(y[k], inv[k]);
                const bool ok = r * kRun + t + k < n;   // rows past the end: 0
                w[k].x = ok ? h2(o4.x, o4.y) : 0u, w[k].y = ok ? h2(o4.z, o4.w) : 0u;
            }
            if (r >= 2) bar_sync(kBarEmpty + b, kThreads);
            uint16_t* d = iw < 2 ? &sm.qh[b][t][4 * lane] : &sm.kh[b][t][4 * lane];
#pragma unroll
            for (int k = 0; k < kHalf; ++k) *reinterpret_cast<uint2*>(d + k * wy::kLdH) = w[k];
            bar_sync(kBarProd, kProd);   // q, k, P, beta of run r are there
            if (iw == 0) {
                wy_make_m(sm, b, c, fresh(lane));
            } else if (iw == 1) {
                wy_make_t(sm, b, c, fresh(lane));
            } else if (iw == 3) {
                // the state warps came to EMPTY from run r - 2, with r of run r - 4 stored: published every kPublishRows rows.
                // By the warp that has nothing else to do here: a fence costs all lanes of a warp its time
                if (done && lane == 0 && r >= 4 && (r - 3) * kRun % kPublishRows == 0) st_release(done, (unsigned)(row0 + (r - 3) * kRun));
            }
            bar_arrive(kBarFull + b, kCons);
            c = c == 2 ? 0 : c + 1;
            if (iw == 2 && r + 1 < nruns) {   // the next run's: the last to read its place was run r - 2, past its products since EMPTY
                const float(&ba)[2][kRun] = sm.ba[(r + 1) & 1];
                wy_gates(sm, c, fresh(lane), ba[0][lane & 15], ba[1][lane & 15], dtb, alog, (r + 1) * kRun + lane >= n);
            }
        }
        cp_wait<0>();   // b and a of the run after the last one
    }
    // hist as chunk(): both CTAs of the cluster have read theirs; shift the channels this CTA owns (v of head h, q or k
    // of key head kh), the snapshot's hist first
    cluster_wait();
    const int cqk = (h & 1) ? 2048 + kh * kDim : kh * kDim;
    wy_hist(L, hist, [&](size_t row, int c) { return m_at<MZ>(L, row, c); }, row0, n, snap, h, cqk, tid);
}

cudaError_t launch(const void* f, dim3 grid, dim3 block, const Layer& L, cudaStream_t s, bool pdl, int cluster = 1,
                   size_t smem = 0) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = s;
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[2];
    int na = 0;
    if (pdl) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    if (cluster > 1) {
        at[na].id = cudaLaunchAttributeClusterDimension;
        at[na].val.clusterDim.x = cluster;
        at[na].val.clusterDim.y = 1;
        at[na].val.clusterDim.z = 1;
        ++na;
    }
    cfg.attrs = na ? at : nullptr;
    cfg.numAttrs = na;
    Layer copy = L;
    void* args[] = {&copy};
    return cudaLaunchKernelExC(&cfg, f, args);
}

}   // namespace

cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (L.ready) return cudaErrorInvalidValue;   // only prep_wide raises the handoff flags (the window would wait)
    return launch((const void*)prep_kernel, dim3(8, rows_cap), dim3(256), L, s, pdl);
}

// 32 CTAs of 4 warps (128 warps: two runs of 4 rows at a time per channel group, each warp every second run). Measured
// against the other shapes: CTAs of 4 warps beat 8 warps on the same 128 warps by ~25 us per
// layer at 128 rows with 128 replayed; 32 CTAs leave the window the rest of the SMs.
cudaError_t prep_wide(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    constexpr int P = 4, RR = 4, NW = 4, kCtas = 32;
    static_assert(kCtas * NW % 64 == 0);   // whole runs: every warp of a group steps by the same run count
    if (rows_cap <= 0) return cudaSuccess;
    if (L.max_slots > 32) return cudaErrorInvalidValue;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(std::min((rows_cap + RR - 1) / RR * (64 / NW), kCtas));
    cfg.blockDim = dim3(NW * 32);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    Layer copy = L;
    int rows = rows_cap;
    void* args[] = {&copy, &rows};
    return cudaLaunchKernelExC(&cfg, (const void*)prep_wide_kernel<P, RR, NW>, args);
}

cudaError_t window(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kWindowMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl);
}

cudaError_t commit(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kCommitMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl);
}

cudaError_t chunk(const Layer& L, cudaStream_t s, bool pdl) {
    return launch((const void*)scan_kernel<kChunkMode>, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl, 2);
}

cudaError_t chunk_wy(const Layer& L, cudaStream_t s, bool pdl) {
    if ((L.m16 != nullptr) != (L.z16 != nullptr) || (L.mz8 != nullptr) != (L.mstep != nullptr)) return cudaErrorInvalidValue;
    auto fits = [](const void* p, size_t stride) { return (reinterpret_cast<uintptr_t>(p) | stride) % 16 == 0; };   // the unit of its copies
    if (L.m16 && !(fits(L.m16, 2 * (size_t)L.ld_m16) && fits(L.z16, 2 * (size_t)L.ld_z16))) return cudaErrorInvalidValue;
    if (L.mz8 && !fits(L.mz8, (size_t)L.ld_mz8)) return cudaErrorInvalidValue;
    struct Form { const void* f; size_t smem; };
    const Form forms[] = {{(const void*)wy_kernel<kMzF32>, wy::kSmem<float4>}, {(const void*)wy_kernel<kMzF16>, wy::kSmem<uint2>},
                          {(const void*)wy_kernel<kMzRound>, wy::kSmem<float4>}, {(const void*)wy_kernel<kMzByte>, wy::kSmem<uint32_t>}};
    static const cudaError_t set = [&forms] {   // more than 48 KB of shared memory: once per kernel
        for (const Form& k : forms)
            if (const cudaError_t e = cudaFuncSetAttribute(k.f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)k.smem);
                e != cudaSuccess)
                return e;
        return cudaSuccess;
    }();
    if (set != cudaSuccess) return set;
    const Form& k = forms[L.mz8 ? kMzByte : L.m16 ? kMzF16 : L.mz_round ? kMzRound : kMzF32];
    return launch(k.f, dim3(kHeads, L.max_slots), dim3(kThreads), L, s, pdl, 2, k.smem);
}

int threads_per_column() { return 8; }

}   // namespace fp4::gdn
