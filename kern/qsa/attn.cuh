// attn.cuh - what the QSA kernels of qsa.cu and share.cu have in common: the rows of a launch, the tensor core product,
// the decode of kv8's int8 codes, the softmax of the a16 form and the way a prompt row's u is stored.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "kern/prod/k8m.cuh"
#include "kern/prod/q8g.cuh"
#include "kern/qsa/qsa.h"

namespace fp4::qsa {

constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

struct Row {
    int pos, row0, pos0, state, nrows;   // pos: the row's cell
    int anchor = -1;   // a leaf (qsa.h Slot): the window row of its parent at pos - 1; -1: not a leaf
    int delta = 0;     // rotary position minus cell (Slot::delta)
};

// The slot that owns window row r (slot table read before the wait, see Slot).
__device__ __forceinline__ bool find_row(const Slot* slots, int max_slots, int r, Row& out) {
    for (int i = 0; i < max_slots; ++i) {
        const Slot s = slots[i];
        if (s.nrows > 0 && r >= s.row0 && r < s.row0 + s.nrows) {
            out = {s.pos0 + (r - s.row0), s.row0, s.pos0, s.state, s.nrows, s.anchor - 1, s.delta};
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((uint32_t)(e + 127) << 23); }   // -126..127

// Cells of a row: T = pos + 1 tokens; dense while its complete groups cg <= budget.
__device__ __forceinline__ bool row_dense(int pos, int budget) { return ((pos + 1) >> 2) <= budget; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t mov_t(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ float gate_out(float o, float l, float g) {
    return __fmul_rn(__fdiv_rn(o, l), __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g))));
}

constexpr float kLog2eScale = 0.0625f * 1.44269504088896341f;   // 1/sqrt(256) x log2(e), rounded once to f32

__device__ __forceinline__ float ex2a(float x) {   // 2^x, MUFU (ex2.approx: about 2 ulp), -inf -> +0
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcpa(float x) {   // 1 / x, MUFU (rcp.approx: 1 ulp), inf -> 0
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t ld_sh32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

__device__ __forceinline__ uint2 ld_sh64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// The decode of kv8_decode16 for one value: byte (selector 0x7540 + k picks byte k of w) -> f32 2^23 + b ->
// (2^23 + b) s + c with c = -(2^23 + 128) s, exact. M = the magic word 0x4B000000, held in a register by the caller
// (prompt_sel8_kernel), so that PRMT takes its selector as an immediate.
__device__ __forceinline__ float dec8(uint32_t w, uint32_t sel, uint32_t M, float s, float c) {
    return __fmaf_rn(__uint_as_float(__byte_perm(w, M, sel)), s, c);
}

// Byte k (0..7, a constant after unrolling) of 8 codes.
__device__ __forceinline__ float dec8b(const uint2& v, int k, uint32_t M, float s, float c) {
    return dec8(k < 4 ? v.x : v.y, 0x7540u + (uint32_t)(k & 3), M, s, c);
}

// Two values that are exact bf16 (held as f32) into one bf16x2, lo in the low half: their upper halves. The same
// bits as pack_bf16 (RN of an exact value).
__device__ __forceinline__ uint32_t pack_hi(float lo, float hi) {
    return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632u);
}

// A divisor l for quotients o / l: its reciprocal after the Newton step of div.rn's fast path. With two more steps per
// quotient that path gives the correctly rounded result for l and o in the ranges below (exponents far from f32's
// ends, no zero, nothing infinite); __fdiv_rn tests every pair and branches to a slow path, and every branch ends a
// block the scheduler cannot overlap.
struct Divisor {
    float l, r;
    __device__ __forceinline__ explicit Divisor(float l_) : l(l_) {
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(l));
        r = __fmaf_rn(r, __fmaf_rn(-l, r, 1.f), r);
    }
    __device__ __forceinline__ bool in_range() const { return l > 0x1p-60f && l < 0x1p30f; }
    __device__ __forceinline__ float operator()(float o) const {   // o / l
        const float q = __fmul_rn(o, r);
        return __fmaf_rn(r, __fmaf_rn(-l, q, o), q);
    }
};

// gate_out(o[i], l, g[i]) of 8 values, the same bits, without a branch but one per call for the rare values out of range.
__device__ __forceinline__ void gate_out8(const float (&o)[8], float l, const float (&g)[8], float (&u)[8]) {
    const Divisor by_l(l);
    float lo = 0x1p60f, hi = 0.f, top = 1.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = __fadd_rn(1.f, expf(-g[i])), a = fabsf(o[i]);   // d >= 1: 1 / d the same way, below 2^126
        lo = fminf(lo, a), hi = fmaxf(hi, a), top = fmaxf(top, d);
        u[i] = __fmul_rn(by_l(o[i]), Divisor(d)(1.f));
    }
    if (!(by_l.in_range() && lo > 0x1p-90f && hi < 0x1p60f && top < 0x1p126f)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = gate_out(o[i], l, g[i]);
    }
}

// The gates of a row for the lane's two heads, 8 adjacent dims each (the products' output columns behind the heads'
// queries), as they lie in memory: loaded apart from their use, so that a caller can ask for them well before it needs them.
struct Gates {
    uint4 v[2][2];   // [head]: 8 f32, or 8 f16 in the first (Layer::in16)
};
__device__ __forceinline__ Gates load_gates(const Layer& L, int r, int j, int w, int lane) {
    const int t = lane & 3, d0 = 64 * w + 8 * (lane >> 2);
    Gates a;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const size_t at = (size_t)r * L.ld_q + 512 * (8 * j + 2 * t + hh) + kDim + d0;
        const uint4* p = L.in16 ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(L.q) + at)
                                : reinterpret_cast<const uint4*>(L.q + at);
        a.v[hh][0] = p[0], a.v[hh][1] = L.in16 ? a.v[hh][0] : p[1];
    }
    return a;
}
__device__ __forceinline__ void gate_values(const Layer& L, const Gates& a, int hh, float (&g)[8]) {
    const uint4 x = a.v[hh][0], y = a.v[hh][1];
    const uint32_t w[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
        g[i] = L.in16 ? __half2float(__ushort_as_half((unsigned short)(w[i >> 1] >> 16 * (i & 1)))) : __uint_as_float(w[i]);
}

// ---- queries from the products' rows -------------------------------------------------------------------------------
// The kernels that share loads take a row's queries where the products left them, as the gates, and do prep_kernel's work on
// them: the RMS norm with its gain, then the rotation of the first 64 values (i with i + 32), the same operations in the
// same order, so the same bits. A warp makes four queries at once with eight lanes each. A lane has four of the query's 32
// groups of 8 values, group_of(lane, 0 .. 3): both values of a rotated pair, and two of the five exchanges of the sum.
struct QueryRow {   // as it lies in memory, loaded apart from its use (Gates)
    uint4 v[4][2];         // [group]: 8 f32, or 8 f16 in the first (Layer::in16)
    uint4 w[4];            // the gains' weights of the same values
    uint4 c[2], s[2];      // the row's rotary pairs of values 8 (lane & 3) .. + 7
};
__device__ __forceinline__ int group_of(int lane, int i) { return (lane & 3) | (lane & 4) << 1 | (i & 1) << 2 | (i >> 1) << 4; }
__device__ __forceinline__ QueryRow load_query(const Layer& L, int r, int h, int lane) {
    QueryRow a;
    const size_t at = (size_t)r * L.ld_q + 512 * h + 8 * group_of(lane, 0);
    const uint16_t* w = L.w.q_norm + 8 * group_of(lane, 0);
    const float* rot = L.rot + (size_t)r * L.ld_rot + 8 * (lane & 3);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = 8 * group_of(0, i);
        const uint4* p = L.in16 ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(L.q) + at + d)
                                : reinterpret_cast<const uint4*>(L.q + at + d);
        a.v[i][0] = p[0], a.v[i][1] = L.in16 ? a.v[i][0] : p[1];
        a.w[i] = *reinterpret_cast<const uint4*>(w + d);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) a.c[i] = reinterpret_cast<const uint4*>(rot)[i], a.s[i] = reinterpret_cast<const uint4*>(rot + 32)[i];
    return a;
}
// y[i][k]: pair(a, b) of values 2 k and 2 k + 1 of the lane's group i.
template <class Pair>
__device__ __forceinline__ void make_query(const Layer& L, const QueryRow& q, int lane, Pair pair, uint32_t (&y)[4][4]) {
    auto word = [](const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
    float x[4][8], s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
            x[i][e] = L.in16 ? __half2float(__ushort_as_half((unsigned short)(word(q.v[i][0], e >> 1) >> 16 * (e & 1))))
                             : __uint_as_float(word(q.v[i][e >> 2], e & 3));
        s[i] = __fmul_rn(x[i][0], x[i][0]);
#pragma unroll
        for (int e = 1; e < 8; ++e) s[i] = __fmaf_rn(x[i][e], x[i][e], s[i]);
    }
    float a = __fadd_rn(s[0], s[2]), b = __fadd_rn(s[1], s[3]);   // the groups 16 apart, then 8, 4, 2, 1
    a = __fadd_rn(a, __shfl_xor_sync(kFull, a, 4)), b = __fadd_rn(b, __shfl_xor_sync(kFull, b, 4));
    a = __fadd_rn(a, b);
    a = __fadd_rn(a, __shfl_xor_sync(kFull, a, 2));
    a = __fadd_rn(a, __shfl_xor_sync(kFull, a, 1));
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(a, 1.f / kDim), 1e-6f)));
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t w = word(q.w[i], e >> 1);
            x[i][e] = __fmul_rn(__fmul_rn(x[i][e], inv), __fadd_rn(1.f, __uint_as_float(e & 1 ? w & 0xffff0000u : w << 16)));
        }
    if (!(lane & 4))   // groups 0 .. 7
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float c = __uint_as_float(word(q.c[e >> 2], e & 3)), z = __uint_as_float(word(q.s[e >> 2], e & 3));
            const float lo = x[0][e], hi = x[1][e];
            x[0][e] = __fsub_rn(__fmul_rn(lo, c), __fmul_rn(hi, z));
            x[1][e] = __fadd_rn(__fmul_rn(hi, c), __fmul_rn(lo, z));
        }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) y[i][k] = pair(x[i][2 * k], x[i][2 * k + 1]);
}
// The lane's part of query h as B fragments of bf16 pairs, to[step of 16 dims][lane]: lane 4 h + t has dims 2 t, + 1 and
// 2 t + 8, + 9 of a step.
__device__ __forceinline__ void put_query(uint2 (*to)[32], int h, int lane, const uint32_t (&y)[4][4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int g = group_of(lane, i);
#pragma unroll
        for (int k = 0; k < 4; ++k) reinterpret_cast<uint32_t*>(&to[g >> 1][4 * h + k])[g & 1] = y[i][k];
    }
}

// 8 adjacent values of row r from column c on (p: their bf16 pairs) as codes with a whole-number step per 64 values
// (Layer::qm8; k8m.cuh). A group is the 8 lanes g of one t.
__device__ __forceinline__ void store_q8m(const Layer& L, int r, size_t c, int g, const uint32_t (&p)[4]) {
    namespace k8m = kern::k8m;
    float a = fmaxf(k8m::amax4(p[0], p[1]), k8m::amax4(p[2], p[3]));
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t m = k8m::step(a, L.qu8.per);
    const float inv = k8m::inverse(m, L.qu8.per_unit);
    if (g == 0) L.qm8[(c >> 6) * L.ld_qm8 + r] = k8m::step16(m);
    *reinterpret_cast<uint2*>(L.q8 + (size_t)r * L.ld_q8 + c) = make_uint2(k8m::codes4(p[0], p[1], inv), k8m::codes4(p[2], p[3], inv));
}

// Dims d0 .. d0 + 7 of head h of row r's u, d0 = 64 w + 8 g: one 16-byte store (out16) or two (f32), instead of one 2- or
// 4-byte access per value 32 bytes apart (8 requests per sector). The roundings are store_u's. Alignment: d0 is a
// multiple of 8, and every caller's ld_q, ld_out and ld_out16 is a multiple of 8 (12,352 / 8,192 / 9,856 and 4,096) on
// buffers aligned to 256 bytes.
__device__ __forceinline__ void put_u(const Layer& L, int r, int h, int d0, int g, const float (&u)[8]) {
    const size_t c = (size_t)kDim * h + d0;
    if (L.q8) {   // W8A8 o_proj: codes and scales of store_u's bf16 values (q8g.cuh); a group is lanes g 0-3 or 4-7 of one t
        namespace q8g = kern::q8g;
        uint32_t p[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = pack_bf16(u[2 * i], u[2 * i + 1]);
        if (L.qm8) return store_q8m(L, r, c, g, p);
        float a = fmaxf(q8g::amax4(p[0], p[1]), q8g::amax4(p[2], p[3]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
        const q8g::Coder8 cd(a);
        if ((g & 3) == 0) L.qs8[(size_t)r * (kOut / 32) + (c >> 5)] = cd.p;
        *reinterpret_cast<uint2*>(L.q8 + (size_t)r * L.ld_q8 + q8g::byte_of((int)c)) =
            make_uint2(cd.codes4(p[0], p[1]), cd.codes4(p[2], p[3]));
    } else if (L.out16) {
        uint32_t p[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t lo, hi;
            if (L.out16_h) {   // f16(bf16(u)), as store_u
                lo = __half_as_ushort(__float2half_rn(__bfloat162float(__float2bfloat16_rn(u[2 * i]))));
                hi = __half_as_ushort(__float2half_rn(__bfloat162float(__float2bfloat16_rn(u[2 * i + 1]))));
            } else {
                lo = __bfloat16_as_ushort(__float2bfloat16_rn(u[2 * i]));
                hi = __bfloat16_as_ushort(__float2bfloat16_rn(u[2 * i + 1]));
            }
            p[i] = lo | (hi << 16);
        }
        *reinterpret_cast<uint4*>(L.out16 + (size_t)r * L.ld_out16 + c) = make_uint4(p[0], p[1], p[2], p[3]);
    } else {
        float4* op = reinterpret_cast<float4*>(L.out + (size_t)r * L.ld_out + c);
        op[0] = make_float4(u[0], u[1], u[2], u[3]);
        op[1] = make_float4(u[4], u[5], u[6], u[7]);
    }
}

// A selecting row's u from prompt_sel8's accumulators: warp w's rows are dims 64 w + 8 g + 2 jj (acc[jj][hh]) and
// + 1 (acc[jj][2 + hh]), heads 8 j + 2 t + hh. A lane thus holds 8 adjacent dims d0 .. d0 + 7 (d0 = 64 w + 8 g) of each
// of its two heads.
__device__ __forceinline__ void store_sel8_u(const Layer& L, int r, int j, int w, int lane, const float (&acc)[4][4],
                                             float L0, float L1, const Gates& gate) {
    const int g = lane >> 2, t = lane & 3, d0 = 64 * w + 8 * g;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float gv[8], o[8], u[8];
        gate_values(L, gate, hh, gv);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) o[2 * jj] = acc[jj][hh], o[2 * jj + 1] = acc[jj][2 + hh];
        gate_out8(o, hh ? L1 : L0, gv, u);
        put_u(L, r, 8 * j + 2 * t + hh, d0, g, u);
    }
}
__device__ __forceinline__ void store_sel8_u(const Layer& L, int r, int j, int w, int lane, const float (&acc)[4][4],
                                             float L0, float L1) {
    store_sel8_u(L, r, j, w, lane, acc, L0, L1, load_gates(L, r, j, w, lane));
}

template <class... P, class... A>
inline cudaError_t launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, bool pdl, A&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cfg.attrs = pdl ? attr : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<A&&>(args)...);
}

}   // namespace fp4::qsa
