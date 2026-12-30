// stream8.cu - the group selection of a prompt chunk by scores in whole numbers (Layer::sel8): stream.cu's way through the
// groups with int8 keys and queries, which the tensor cores multiply at twice the rate of f16 and half the bytes. What the
// codes give is the score: no bounds, no second look at the f32 keys, and so other groups than the exact selection's where
// two scores are within a few thousandths of each other.
//
// A row's query codes: rint(127 q / m), m the largest |q| of its four heads. A group's key codes: rint(127 k / m), m the
// largest |k| of the key, its scale m / (127 x 16). The score P of a row and a group is the sum of relu(q_h . k) over the
// heads, whole numbers without an error, times the key's scale, rounded once; its code (lists.cuh) keeps 11 bits of it.
// Selected are the budget groups of the largest codes, ties to the lower group. Nothing else plays a part: neither the
// chunk nor the order the groups come in.
#include "kern/qsa/lists.cuh"

#include <cstddef>

namespace fp4::qsa {
namespace {

constexpr int kBlock = 64;             // groups in a stage of the ring
constexpr int kPitch = kIdxDim + 16;   // bytes per key row in shared memory: 8 consecutive rows in 8 bank groups
constexpr int kTiles = kBlock / 16;
constexpr float kKeyUnit = 1.f / (127.f * 16.f);

struct Shared {
    int8_t key[kStages][kBlock][kPitch];                // the ring: group keys, their scales
    float scale[kStages][kBlock];
    unsigned long long full[kStages], empty[kStages];   // its barriers
    alignas(16) uint32_t spare[kWarps][64];             // counts for the cuts while the ring runs
    int cg[kRows], seq[kRows];                          // the rows' groups (0: selects nothing), sequences (-1: none, done)
    uint32_t len[kRows][kSlices];                       // entries of a row's lists
    int now, top, low, off;                             // the pass: sequence, its rows' most and fewest groups, its keys' place
    int last;
};
static_assert((kStages - kSampleStages) * sizeof(int8_t[kBlock][kPitch]) >= (size_t)kRows * kBins * 2);
constexpr int kWork = (int)(offsetof(Shared, full) / 4) / kWarps & ~3;   // words per warp of the ring, free between two passes

// The keys in L.kg16, which has room for twice as many groups in this form: the codes [groups][128], then the scales. A
// sequence's groups begin at a multiple of a block.
__device__ __forceinline__ int room(const Layer& L) { return (int)((kg16_cap(L) + 32LL) * 256 / (kIdxDim + 4)) & ~(kBlock - 1); }
__device__ __forceinline__ int blocks_of(int groups) { return (groups + kBlock - 1) & ~(kBlock - 1); }
__device__ __forceinline__ int offset_of(const Layer& L, int state) {
    int off = 0;
    for (int i = 0; i < L.max_slots; ++i) {
        const Slot s = L.slots[i];
        if (s.nrows <= 0) continue;
        if (s.state == state) break;
        const int G = (s.pos0 + s.nrows) >> 2;
        if (G > L.budget) off += blocks_of(G);
    }
    return off;
}

// D = A (16 x 32) B (32 x 8), + D
__device__ __forceinline__ void mma_first(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
__device__ __forceinline__ void mma_next(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}

// rint(x[i] inv) of four values as bytes: 1.5 x 2^23 added in one rounding leaves the whole number in the low byte
__device__ __forceinline__ uint32_t codes4(const float (&x)[4], float inv) {
    auto c = [&](float v) { return __float_as_uint(__fmaf_rn(v, inv, 12582912.f)); };
    return __byte_perm(__byte_perm(c(x[0]), c(x[1]), 0x0040u), __byte_perm(c(x[2]), c(x[3]), 0x0040u), 0x5410u);
}

// ---- the keys -----------------------------------------------------------------------------------------------------
// The codes and scales of the groups 0 .. G - 1 of every slot whose last row selects, G the groups of that row, and the
// largest |k| / 16 of them all, for the sample's bins. kg16_kernel's division of the work (qsa.cu).
constexpr int kKeyWarps = 8, kKeyBlock = 32;
__global__ void __launch_bounds__(32 * kKeyWarps) keys8_kernel(const Layer L) {
    pdl_trigger();
    __shared__ uint32_t s_m;
    if (threadIdx.x == 0) s_m = 0;
    pdl_wait();   // prep wrote the chunk's group keys (and the selection must see prep done when this kernel ends)
    const int tid = threadIdx.x, lane = tid & 31, c8 = lane & 7, gi = tid >> 3;
    const uint8_t* const from = L.pool + (size_t)L.layer * layer_bytes(L.kv8) + layer_kg(L.kv8);
    float* const scales = reinterpret_cast<float*>(L.kg16 + (size_t)room(L) * kIdxDim);
    float top = 0.f;
    int off = 0;
    for (int si = 0; si < L.max_slots; ++si) {
        const Slot sl = L.slots[si];
        if (sl.nrows <= 0) continue;
        const int G = (sl.pos0 + sl.nrows) >> 2;
        if (G <= L.budget) continue;
        const int32_t* pages = L.pages + (size_t)sl.state * L.ld_pages;
        uint8_t* const to = L.kg16 + (size_t)off * kIdxDim + 4 * c8;
        float* const scale = scales + off;
        off += blocks_of(G);
        for (int g0 = kKeyBlock * blockIdx.x; g0 < G; g0 += kKeyBlock * gridDim.x) {
            const int g = g0 + gi;
            float4 kv[4];   // dims 4 c8 + 32 i .. + 3
#pragma unroll
            for (int i = 0; i < 4; ++i) kv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (g < G) {
                const float4* p = reinterpret_cast<const float4*>(from + (size_t)pages[g >> 6] * page_bytes(L.kv8) +
                                                                  (size_t)(g & 63) * kIdxDim * 4) + c8;
#pragma unroll
                for (int i = 0; i < 4; ++i) kv[i] = __ldg(p + 8 * i);
            }
            float m = 0.f, ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                m = fmaxf(m, fmaxf(fmaxf(fabsf(kv[i].x), fabsf(kv[i].y)), fmaxf(fabsf(kv[i].z), fabsf(kv[i].w))));
                ss = __fmaf_rn(kv[i].x, kv[i].x, __fmaf_rn(kv[i].y, kv[i].y, __fmaf_rn(kv[i].z, kv[i].z, __fmaf_rn(kv[i].w, kv[i].w, ss))));
            }
#pragma unroll
            for (int o = 1; o <= 4; o <<= 1) {
                m = fmaxf(m, __shfl_xor_sync(kFull, m, o));
                ss = __fadd_rn(ss, __shfl_xor_sync(kFull, ss, o));
            }
            const float inv = m > 0.f ? __fdiv_rn(127.f, m) : 0.f;
            if (g < G) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x[4] = {kv[i].x, kv[i].y, kv[i].z, kv[i].w};
                    *reinterpret_cast<uint32_t*>(to + (size_t)g * kIdxDim + 32 * i) = codes4(x, inv);
                }
                if (c8 == 0) scale[g] = __fmul_rn(m, kKeyUnit);
                top = fmaxf(top, ss);
            }
        }
    }
    const uint32_t t = __reduce_max_sync(kFull, __float_as_uint(__fmul_rn(__fsqrt_rn(top), 0.0625f)));
    __syncthreads();
    if (lane == 0) atomicMax(&s_m, t);
    __syncthreads();
    if (tid == 0) atomicMax(StreamState(L.hist).norms, s_m);
}

// ---- a warp's work ------------------------------------------------------------------------------------------------
// Of the entries with the code v, in the order of a list, the last k of all `ties` stay, and all with a larger one: f(e, on)
// for the entries of a step, seen: such entries in the steps before
template <class F>
__device__ __forceinline__ void best_of(const uint32_t (&e)[4], uint32_t v, uint32_t k, uint32_t ties, uint32_t& seen, F f) {
    const uint32_t lt = (1u << (threadIdx.x & 31)) - 1;
    uint32_t at = seen;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = __ballot_sync(kFull, e[i] >> kGroupBits == v);
        at += __popc(b & lt), seen += __popc(b);
    }
    bool on[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = e[i] >> kGroupBits;
        on[i] = c > v || (c == v && at + k >= ties);
        at += c == v;
    }
    f(on);
}
// f(place, i) for those of a step's entries that are on, in order, places from m on
template <class F>
__device__ __forceinline__ void places(const bool (&on)[4], uint32_t& m, F f) {
    const uint32_t lt = (1u << (threadIdx.x & 31)) - 1;
    uint32_t p = m;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = __ballot_sync(kFull, on[i]);
        p += __popc(b & lt), m += __popc(b);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (on[i]) f(p++, i);
}

// Cuts a list of budget entries or more down to its best budget and returns the smallest code among them; a group that
// comes later, a lower one, still beats those of that code. h: 64 words of shared memory.
__device__ __noinline__ uint32_t cut_list(uint32_t* list, uint32_t n, uint32_t budget, uint32_t* h) {
    uint32_t k = budget, ties, seen = 0, m = 0;
    const uint32_t v = kth_word(list, n, kGroupBits, k, ties, h) >> kGroupBits;
    __syncwarp();
    each(list, n, [&](uint32_t, const uint32_t (&e)[4]) {
        best_of(e, v, k, ties, seen, [&](const bool (&on)[4]) { places(on, m, [&](uint32_t p, int i) { list[p] = e[i]; }); });
    });
    __syncwarp();
    return v;
}

// The selection of one row from its lists (newest first, budget entries or more, at most kSteps steps; zeros up to a whole
// step behind each), into sel. gate: no list has a code below it. wk: kWork words of shared memory.
constexpr uint32_t kSteps = 16, kFine = 1024;
static_assert(kFine <= kWork);
__device__ __forceinline__ void choose(const uint32_t* list, const uint32_t (&len)[kSlices], uint32_t gate, uint32_t budget,
                                       uint32_t* wk, int32_t* sel) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t s0 = steps_of(len[0]), s1 = s0 + steps_of(len[1]), steps = s1 + steps_of(len[2]);
    uint32_t e[kSteps][4];
#pragma unroll
    for (uint32_t k = 0; k < kSteps; ++k) {
        const uint32_t from = k >= s1 ? part_at(2) - kStep * s1 : k >= s0 ? part_at(1) - kStep * s0 : 0u;   // step k's list
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (k < steps) x = *reinterpret_cast<const uint4*>(list + kStep * k + from + 4 * lane);
        e[k][0] = x.x, e[k][1] = x.y, e[k][2] = x.z, e[k][3] = x.w;
    }
    // v, the budget-th largest code: counts of the kFine codes from the gate's on, or, where that is no help, first of
    // 16 codes each
    uint32_t v, k, ties, base = gate, sh = 0;
    if (base <= 1) base = 0, sh = 4;
    for (;;) {
        clear(wk, kFine);
#pragma unroll
        for (uint32_t i = 0; i < kSteps; ++i)
            if (i < steps) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = e[i][j] >> kGroupBits;
                    if (c && c >= base) add_to(wk + min((c - base) >> sh, kFine - 1), 1u);
                }
            }
        __syncwarp();
        uint32_t sum = 0, above;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 x = reinterpret_cast<const uint4*>(wk)[8 * (31 - lane) + i];
            sum += x.x + x.y + x.z + x.w;
        }
        const uint32_t b = (uint32_t)kth_bin<32>(sum, budget, above, [&](int i) { return wk[i]; });
        k = budget - above, ties = wk[b];
        __syncwarp();
        if (sh) base = b << 4, sh = 0;
        else if (b == kFine - 1) base = 0, sh = 4;
        else { v = base + b; break; }
    }
    uint32_t seen = 0, m = 0;
#pragma unroll
    for (uint32_t i = 0; i < kSteps; ++i)
        if (i < steps)
            best_of(e[i], v, k, ties, seen, [&](const bool (&on)[4]) {
                places(on, m, [&](uint32_t p, int j) { sel[budget - 1 - p] = (int32_t)(e[i][j] & kGroupMask); });
            });
}

// ---- the kernel -------------------------------------------------------------------------------------------------
// CTA (x, y): rows rb + 64 x .. . Warp w holds the query codes of 8 rows in registers (mma B fragments); blocks of 64
// groups' keys pass through a ring in shared memory. The last CTAs of a launch, which would leave SMs idle, are split:
// kSlices CTAs (y) share the groups, and the one that ends last selects.
__global__ void __launch_bounds__(32 * kWarps, 2) stream8_kernel(const Layer L, int rows) {
    pdl_trigger();
    extern __shared__ __align__(16) Shared dsm[];
    Shared& sh = dsm[0];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, slice = blockIdx.y;
    // lane (g, t): the B fragments of row 8 w + g, the results of rows 8 w + 2 t, + 1
    const int r0 = kRows * blockIdx.x + 8 * w, r = r0 + g;
    Row row;
    const bool found = r < rows && find_row(L.slots, L.max_slots, r, row);
    const int cgr = found ? (row.pos + 1) >> 2 : 0, own = cgr > L.budget ? cgr : 0;
    if (t == 0) sh.cg[8 * w + g] = own, sh.seq[8 * w + g] = own ? row.state : -1;
    __syncthreads();
    int cg = 0;
    for (int i = 0; i < kRows; ++i) cg = max(cg, sh.cg[i]);
    pdl_wait();
    if (cg == 0) return;
    const StreamState S(L.hist);
    // the blocks past the last full set of CTAs that run at once, if they are few and deep enough
    const int live = (min(rows, L.slots[0].row0 + L.slots[0].nrows) + kRows - 1) / kRows, set = live / kPlaces * kPlaces;
    const bool split = L.max_slots == 1 && gridDim.y == kSlices && (int)blockIdx.x >= set && live - set <= kSplit &&
                       cg > kSplitMin;
    if (slice > 0 && !split) return;

    uint32_t qf[kIdxHeads][4][2];   // row r's codes of dims 32 kk + 16 i + 4 t .. + 3
    int first[2];                   // the first bins of rows 8 w + 2 t + j
    {
        const uint16_t* const qp = reinterpret_cast<const uint16_t*>(L.iq) + (size_t)r * kIdxHeads * kIdxDim + 4 * t;
        uint2 q[kIdxHeads][8];
        float m = 0.f, norms = 0.f;
#pragma unroll
        for (int i = 0; i < 8 * kIdxHeads; ++i) {
            uint2& v = q[i >> 3][i & 7];
            v = own ? *reinterpret_cast<const uint2*>(qp + 16 * i) : make_uint2(0u, 0u);
        }
        auto values = [](uint2 v, float (&x)[4]) {
            x[0] = f16_val(v.x & 0xffffu), x[1] = f16_val(v.x >> 16), x[2] = f16_val(v.y & 0xffffu), x[3] = f16_val(v.y >> 16);
        };
        float x[4];
#pragma unroll
        for (int i = 0; i < 8 * kIdxHeads; ++i) {
            values(q[i >> 3][i & 7], x);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
        }
        m = fmaxf(m, __shfl_xor_sync(kFull, m, 1)), m = fmaxf(m, __shfl_xor_sync(kFull, m, 2));
        const float inv = m > 0.f ? __fdiv_rn(127.f, m) : 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                values(q[h][i], x);
                qf[h][i >> 1][i & 1] = codes4(x, inv);
#pragma unroll
                for (int k = 0; k < 4; ++k) ss = __fmaf_rn(x[k], x[k], ss);
            }
            ss = __fadd_rn(ss, __shfl_xor_sync(kFull, ss, 1)), ss = __fadd_rn(ss, __shfl_xor_sync(kFull, ss, 2));
            norms = __fadd_rn(norms, __fsqrt_rn(ss));
        }
        const int f = first_of(norms * inv * __uint_as_float(__ldcg(S.norms)));
#pragma unroll
        for (int j = 0; j < 2; ++j) first[j] = __shfl_sync(kFull, f, 8 * t + 4 * j);
    }
    // a row's list, or its slices' parts and their lengths
    auto row_list = [&](int i) { return L.lists + (size_t)i * L.ld_lists; };
    int32_t* const sel0 = L.sel + (size_t)r0 * kBudget;
    const uint32_t tm = 0x11111111u << t, over = tm & ~((2u << lane) - 1u);   // a result row's lanes, those with larger g
    const uint32_t ring = smem_u32(&sh.key[0][0][0]), rings = smem_u32(&sh.scale[0][0]);
    uint32_t* const wk = reinterpret_cast<uint32_t*>(&sh) + w * kWork;
    const uint8_t* const codes = L.kg16;
    const float* const scales = reinterpret_cast<const float*>(L.kg16 + (size_t)room(L) * kIdxDim);

    // A pass: the rows of one sequence that are not done, from the first row on. One that a start threshold cost a group
    // of its best goes again without one.
    bool gated = true, alone = !split;   // alone: all the groups in this CTA
    for (;;) {
        __syncthreads();
        if (tid == 0) {
            int now = -1, top = 0, low = 0;
            for (int i = 0; i < kRows; ++i) {
                if (sh.seq[i] < 0 || (now >= 0 && sh.seq[i] != now)) continue;
                low = now < 0 ? sh.cg[i] : min(low, sh.cg[i]), top = max(top, sh.cg[i]), now = sh.seq[i];
            }
            sh.now = now, sh.top = top, sh.low = low, sh.off = now >= 0 ? offset_of(L, now) : 0;
        }
        __syncthreads();
        const int now = sh.now, top = sh.top, low = sh.low;
        if (now < 0) break;
        const uint8_t* const keys = codes + (size_t)sh.off * kIdxDim;
        const float* const scale = scales + sh.off;
        const int in = own && sh.seq[8 * w + g] == now ? own : 0;
        const Sample sm = sample_for(top);
        const uint32_t full = (alone ? kParts : part_words(slice)) - 96;   // entries from which on a list is cut
        const int part = alone ? 0 : part_at(slice);
        uint32_t* const mine = row_list(r0 + 2 * t) + part;
        const int blocks = (top + kBlock - 1) / kBlock, b0 = alone ? 0 : blocks * (kSlices - 1 - slice) / kSlices,
                  b1 = alone ? blocks : blocks * (kSlices - slice) / kSlices;
        uint32_t lim[2];         // the groups of the result rows in this pass
        float th[2];             // P below: not kept (NaN: a row that is not in the pass, nothing is); P is never NaN
        uint32_t n[2];           // entries of their lists
        uint32_t gate[2] = {0u, 0u};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            lim[j] = (uint32_t)__shfl_sync(kFull, in, 8 * t + 4 * j);
            th[j] = lim[j] ? 0.f : __uint_as_float(0x7fc00000u), n[j] = 0u;
        }
        // The blocks [b0, b1) from the newest down, or, sampling, the blocks of the sample
        auto run = [&](auto what) {
            constexpr bool sampling = decltype(what)::value;
            constexpr uint32_t R = sampling ? kSampleStages : kStages, A = kAhead;
            const uint32_t taken = (uint32_t)low >> sm.lg & ~15u;   // the sample's groups
            const uint32_t nb = sampling ? (taken + kBlock - 1) / kBlock : (uint32_t)(b1 - b0);
            uint32_t* const cnt = reinterpret_cast<uint32_t*>(sh.key[kSampleStages]) + (8 * w + 2 * t) * (kBins / 2);
            __syncthreads();
            if (tid == 0)
                for (int i = 0; i < kStages; ++i) bar_init(&sh.full[i], 32 * kWarps), bar_init(&sh.empty[i], kWarps);
            if (sampling) clear(reinterpret_cast<uint32_t*>(sh.key[kSampleStages]) + 8 * w * (kBins / 2), 8 * kBins / 2);
            __syncthreads();
            // Block p into stage p % R of the ring. Thread tid copies two 16-byte pieces, one of key tid >> 3 and one of
            // key 32 + (tid >> 3), the first 64 threads a scale each; a stage is free once every warp has done with the
            // block it held.
            auto issue = [&](uint32_t p) {
                const uint8_t *a, *b;
                const float* c;
                if constexpr (sampling) {
                    auto from = [&](uint32_t k) { return max(sample_group(low, sm.lg, kBlock * p + k), 0); };
                    a = keys + (size_t)from(tid >> 3) * kIdxDim + 16 * (tid & 7);
                    b = keys + (size_t)from(32 + (tid >> 3)) * kIdxDim + 16 * (tid & 7);
                    c = scale + from(tid & 63);
                } else {
                    const int g0 = (b1 - 1 - (int)p) * kBlock;
                    a = keys + (size_t)g0 * kIdxDim + 16 * tid, b = a + 32 * kIdxDim, c = scale + g0 + (tid & 63);
                }
                const uint32_t st = p % R, turn = p / R;
                if (turn) bar_wait(&sh.empty[st], (turn - 1) & 1);
                const uint32_t to = ring + st * (uint32_t)sizeof(sh.key[0]) + (uint32_t)((tid >> 3) * kPitch + 16 * (tid & 7));
                cp_async16(to, a, true);
                cp_async16(to + 32 * kPitch, b, true);
                if (tid < kBlock) cp_async4(rings + st * (uint32_t)sizeof(sh.scale[0]) + 4 * tid, c);
                bar_cp_arrive(&sh.full[st]);
            };
            for (uint32_t p = 0; p < A && p < nb; ++p) issue(p);
            // The scores of a tile: acc[h][e], head h's product of key g + 8 (e >> 1) and row 2 t + (e & 1), ks: the two
            // keys' scales. A sum below 2^23 beside the exponent of 2^23 is the float 2^23 + sum: one FMA makes P of it.
            auto scores = [&](const int (&acc)[kIdxHeads][4], const float (&ks)[2], float (&x)[2][2]) {
                static_assert(kIdxHeads * kIdxDim * 127 * 127 < 1 << 23);
                const float off[2] = {__fmul_rn(ks[0], -8388608.f), __fmul_rn(ks[1], -8388608.f)};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int s = 0x4B000000;
#pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h) s += max(acc[h][e], 0);
                    x[e >> 1][e & 1] = __fmaf_rn(__int_as_float(s), ks[e >> 1], off[e >> 1]);
                }
            };
            // a tile's scores x[u][j] (key 8 u + g of the 16 from group gp on, row 2 t + j): the groups at or above the
            // threshold go to the rows' lists in descending order, a sample's are counted
            auto keep = [&](const float (&x)[2][2], int gp) {
                if constexpr (sampling) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int j = e & 1, bin = min((int)(code_of(x[e >> 1][j]) >> 5) - first[j], kBins - 1);
                        if (gp >= 0 && lim[j] && bin >= 0) add_to(cnt + j * (kBins / 2) + (bin >> 1), 1u << ((bin & 1) << 4));
                    }
                } else {
                    bool on[2][2], any = false;
#pragma unroll
                    for (int e = 0; e < 4; ++e) any |= on[e >> 1][e & 1] = x[e >> 1][e & 1] >= th[e & 1];
                    if (!__any_sync(kFull, any)) return;
                    uint32_t at[2][2], v[2][2];
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int u = 1; u >= 0; --u) {
                            const uint32_t q = (uint32_t)(gp + 8 * u + g);
                            on[u][j] = on[u][j] && q < lim[j];
                            const uint32_t b = __ballot_sync(kFull, on[u][j]);
                            at[u][j] = n[j] + __popc(b & over) + (j ? (uint32_t)L.ld_lists : 0u);
                            n[j] += __popc(b & tm);
                            v[u][j] = code_of(x[u][j]) << kGroupBits | q;
                        }
#pragma unroll
                    for (int e = 0; e < 4; ++e) put_if(on[e >> 1][e & 1], mine + at[e >> 1][e & 1], v[e >> 1][e & 1]);
                }
            };
            uint32_t i = 0;
            while (i < nb) {
                // A tile's scores are dealt with while the tensor cores work on the first half of the next tile's products.
                int acc[kIdxHeads][4] = {};
                float x[2][2], ks[2] = {0.f, 0.f};
                int gp = -64;   // the tile's first group; none yet
                bool cut = false;
                do {
                    const uint32_t st = i % R;
                    bar_wait(&sh.full[st], i / R & 1);
                    const uint32_t kb = ring + st * (uint32_t)sizeof(sh.key[0]) +
                                        (uint32_t)(((lane & 7) + 8 * ((lane >> 3) & 1)) * kPitch + 16 * (lane >> 4));
#pragma unroll
                    for (int mt = kTiles - 1; mt >= 0; --mt) {
                        const uint32_t ka = kb + mt * 16 * kPitch;
                        uint32_t a[4];
                        int next[kIdxHeads][4];
                        ldsm_x4(a, ka);
#pragma unroll
                        for (int h = 0; h < kIdxHeads; ++h) mma_first(next[h], a, qf[h][0]);
                        ldsm_x4(a, ka + 32);
#pragma unroll
                        for (int h = 0; h < kIdxHeads; ++h) mma_next(next[h], a, qf[h][1]);
                        scores(acc, ks, x), keep(x, gp);
                        ks[0] = sh.scale[st][16 * mt + g], ks[1] = sh.scale[st][16 * mt + 8 + g];
#pragma unroll
                        for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[h][e] = next[h][e];
                        if (mt == 1 && i + A < nb) issue(i + A);
#pragma unroll
                        for (int kk = 2; kk < 4; ++kk) {
                            ldsm_x4(a, ka + 32 * kk);
#pragma unroll
                            for (int h = 0; h < kIdxHeads; ++h) mma_next(acc[h], a, qf[h][kk]);
                        }
                        gp = sampling ? (kBlock * i + 16 * mt < taken ? 0 : -64) : (b1 - 1 - (int)i) * kBlock + 16 * mt;
                    }
                    __syncwarp();
                    if (lane == 0) bar_arrive(&sh.empty[st]);
                    ++i;
                    if constexpr (!sampling) cut = __any_sync(kFull, max(n[0], n[1]) > full);
                } while (i < nb && !cut);
                scores(acc, ks, x), keep(x, gp);
                if (!cut) continue;
                __syncwarp();
                for (int q = 0; q < 8; ++q) {   // row r0 + q
                    const int j = q & 1, src = q >> 1;
                    const uint32_t nq = __shfl_sync(kFull, n[j], src);
                    if (nq <= full) continue;
                    const float least = code_lo(cut_list(row_list(r0 + q) + part, nq, L.budget, sh.spare[w]));
                    if (t == src) n[j] = L.budget, th[j] = fmaxf(th[j], least);
                }
            }
            __syncwarp();
        };
        if (gated && top > kSampleMin) {
            run(Is<true>{});
            for (int q = 0; q < 8; ++q) {
                const int j = q & 1, src = q >> 1;
                const uint32_t* const c = reinterpret_cast<const uint32_t*>(sh.key[kSampleStages]) + (8 * w + q) * (kBins / 2);
                const uint32_t* const hi = c + kBins / 2 - 2 - 2 * lane;   // the lane's 4 bins
                uint32_t none;
                const int b = kth_bin<4>((hi[0] & 0xffffu) + (hi[0] >> 16) + (hi[1] & 0xffffu) + (hi[1] >> 16), sm.kth, none,
                                         [&](int i) { return c[i >> 1] >> ((i & 1) << 4) & 0xffffu; });
                if (t == src && lim[j] && b >= 0) gate[j] = (uint32_t)max(first[j] + b, 0) << 5, th[j] = code_lo(gate[j]);
            }
        }
        run(Is<false>{});
        for (int q = 0; q < 8; ++q) end_list(row_list(r0 + q) + part, __shfl_sync(kFull, n[q & 1], q >> 1));
        if (g == 0)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t* const len = sh.len[8 * w + 2 * t + j];
                len[0] = n[j], len[1] = len[2] = 0u;
            }
        if (!alone) {   // the slices join: the last one selects
            if (g == 0)
#pragma unroll
                for (int j = 0; j < 2; ++j) row_list(r0 + 2 * t + j)[kParts + slice] = n[j];
            __threadfence();
            __syncthreads();
            if (tid == 0) sh.last = atomicAdd(S.done + (r0 >> 6), 1u) == (uint32_t)kSlices - 1;
            __syncthreads();
            if (!sh.last) return;
            __threadfence();
            if (tid < kRows)
#pragma unroll
                for (int s = 0; s < kSlices; ++s) sh.len[tid][s] = row_list(r0 - 8 * w + tid)[kParts + s];
        }
        __syncthreads();   // the ring's memory is the warps' from here on
        bool again = false;
        for (int q = 0; q < 8; ++q) {
            const int rq = 8 * w + q;
            if (sh.seq[rq] != now) continue;
            const uint32_t len[kSlices] = {sh.len[rq][0], sh.len[rq][1], sh.len[rq][2]};
            uint32_t* const list = row_list(r0 + q);
            int32_t* const sel = sel0 + q * kBudget;
            if (len[0] + len[1] + len[2] < (uint32_t)L.budget) {
                if (gated) {   // the start threshold was too high
                    again = true;
                    continue;
                }
                // without one only scores that are no numbers can be missing (keys with an infinity, which prep never writes):
                // any groups, so that the loop ends
                for (uint32_t i = lane; i < (uint32_t)L.budget; i += 32) sel[i] = (int32_t)i;
                __syncwarp();
                if (lane == 0) sh.seq[rq] = -1;
                continue;
            }
            if (steps_of(len[0]) + steps_of(len[1]) + steps_of(len[2]) <= kSteps)
                choose(list, len, __shfl_sync(kFull, gate[q & 1], q >> 1), L.budget, wk, sel);
            else {   // the lists into one, cut
                uint32_t n1 = len[0];
#pragma unroll
                for (int s = 1; s < kSlices; ++s) n1 = join(list + part_at(s), len[s], list, n1, 1u);
                cut_list(list, n1, L.budget, wk);
                for (uint32_t i = lane; i < (uint32_t)L.budget; i += 32) sel[L.budget - 1 - i] = (int32_t)(list[i] & kGroupMask);
            }
            __syncwarp();
            if (lane == 0) sh.seq[rq] = -1;
        }
        gated = !__syncthreads_or(again), alone |= !gated;
    }
}

}   // namespace

cudaError_t group_keys8(const Layer& L, cudaStream_t s, bool pdl) {   // up to 1,024 CTAs of 32 groups, a grid-stride loop beyond
    const int kc = kg16_cap(L);
    return launch(keys8_kernel, dim3(kc < 1024 * kKeyBlock ? (kc + kKeyBlock - 1) / kKeyBlock : 1024), dim3(32 * kKeyWarps), 0, s,
                  pdl, L);
}

cudaError_t select_stream8(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    static const cudaError_t attr = [] {
        cudaError_t r = cudaFuncSetAttribute(stream8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Shared));
        if (r == cudaSuccess)
            r = cudaFuncSetAttribute(stream8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return r;
    }();
    if (attr != cudaSuccess) return attr;
    if (L.lists == nullptr || L.ld_lists < kPromptList || L.ld_lists % 4 || rows_cap > kStreamCap) return cudaErrorInvalidValue;
    return launch(stream8_kernel, dim3((rows_cap + kRows - 1) / kRows, L.max_slots == 1 ? kSlices : 1), dim3(32 * kWarps),
                  sizeof(Shared), s, pdl, L, rows_cap);
}

}   // namespace fp4::qsa
