// stream.cu - the group selection of a prompt chunk while its scores stream by (prompt()). A CTA runs 64 rows over the
// groups of their sequence, newest first, and a row keeps only the groups that can still be among its best, by a
// threshold from a sample of the groups. Only those short lists go to memory; when the groups are through, each warp
// selects for its 8 rows.
#include "kern/qsa/lists.cuh"

#include <cstddef>

namespace fp4::qsa {
namespace {

constexpr int kBlock = 32;            // groups in a stage of the ring
constexpr int kPitch = kIdxDim + 8;   // f16 per key row in shared memory (272 B: 8 consecutive rows in 8 bank groups)

struct Shared {
    uint16_t key[kStages][kBlock][kPitch];              // the ring: f16 group keys
    unsigned long long full[kStages], empty[kStages];   // its barriers
    alignas(16) uint32_t spare[kWarps][64];             // counts for the cuts while the ring runs
    int cg[kRows], seq[kRows];                          // the rows' groups (0: selects nothing), sequences (-1: none, done)
    uint32_t len[kRows][kSlices];                 // entries of a row's lists
    int now, top, low, off;                             // the pass: sequence, its rows' most and fewest groups, its keys' place
    int last;
};
static_assert((kStages - kSampleStages) * sizeof(uint16_t[kBlock][kPitch]) >= (size_t)kRows * kBins * 2);
constexpr int kWork = (int)(offsetof(Shared, full) / 4) / kWarps & ~3;   // words per warp of the ring, free between two passes

// ---- bounds ---------------------------------------------------------------------------------------------------
// P = the f16 product sum of a (row, group): the rounded-down sum of relu(D_h) over the 4 heads, D_h the mma of the f16
// query and key. Em >= the pair's error term for every group of the row: A1 M1 + A2 M2 + 2^-98, rounded up, with the row's
// A1, A2 and the largest B1, B2 of the chunk's groups (the terms and the proof: above bound16_kernel, qsa.cu). Then, s the
// exact score:
//   s >= (1 - 2^-22) P - Em
//   s <= (1 + 2^-22) (P (1 - 2^-23)^-3 + Em) <= (P + Em) (1 + 2^-20)
// v <= the budget-th largest code of any set of the row's groups: budget groups have s >= L = (1 - 2^-22) lo(v) - Em, so
// a group with s < L is not selected. P < drop(v) gives s < L: (P + Em) (1 + 2^-20) < L (1 - 2^-19) (1 + 2^-20) < L.
// A NaN or infinite Em (infinite f16 inputs): -inf, nothing is dropped.
__device__ __forceinline__ float drop(uint32_t v, float em) {
    const float l = __fmaf_rd(code_lo(v), 1.f - 0x1p-22f, -em);
    return __fadd_rd(__fmul_rd(l, 1.f - 0x1p-19f), -em);
}
// The largest score of the groups with codes below c, the smallest of those from c on.
__device__ __forceinline__ float most_below(uint32_t c, float em) {
    return __fmul_ru(__fadd_ru(code_lo(c), em), 1.f + 0x1p-19f);
}
__device__ __forceinline__ float least_from(uint32_t c, float em) { return __fmaf_rd(code_lo(c), 1.f - 0x1p-22f, -em); }
// v = the budget-th largest code: codes from here on are "sure": s > H, H >= the score of every group with a code <= v;
// at most budget - 1 groups have a larger code than v, so fewer than budget groups can rank before it.
__device__ __forceinline__ uint32_t sure_from(uint32_t v, float em) {
    const float h = __fmul_ru(__fadd_ru(code_hi(v), em), 1.f + 0x1p-19f);
    return code_of(__fmul_ru(__fadd_ru(h, em), 1.f + 0x1p-21f)) + 1;   // lo(c) > (H + Em) / (1 - 2^-22)
}

// ---- a warp's work ------------------------------------------------------------------------------------------------
struct Keys {   // the f32 group keys of a sequence
    const uint8_t* base;
    const int32_t* pages;
    bool kv8;
    __device__ __forceinline__ uint32_t page(uint32_t g) const { return (uint32_t)__ldg(pages + (g >> 6)); }
    __device__ __forceinline__ const float4* at(uint32_t g, uint32_t page) const {
        return reinterpret_cast<const float4*>(base + (size_t)page * page_bytes(kv8) + (size_t)(g & 63) * kIdxDim * 4);
    }
};
struct Query {   // a row's f32 index queries, as the 8 lanes that score a group use them
    float4 v[kIdxHeads][4];
    __device__ __forceinline__ explicit Query(const float* iq) {
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
            for (int m = 0; m < 4; ++m)
                v[h][m] = __ldg(reinterpret_cast<const float4*>(iq + h * kIdxDim + 4 * ((threadIdx.x & 7) + 8 * m)));
    }
    __device__ __forceinline__ const float4& operator()(int h, int m) const { return v[h][m]; }
};
// put(i, s): the exact scores s of the groups whose keys lie at key(i), i < n, nullptr: none; put runs in one lane
template <class Key, class Put>
__device__ __forceinline__ void exact_scores(const Query& q, uint32_t n, Key key, Put put) {
    const uint32_t lane = threadIdx.x & 31;
    constexpr int U = 2;   // 4 U groups at once
    for (uint32_t i0 = 0; i0 < n; i0 += 4 * U) {
        const float4* p[U];
        bool any = false;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t i = i0 + 4 * u + (lane >> 3);
            p[u] = i < n ? key(i) : nullptr;
            any |= p[u] != nullptr;
        }
        if (!__any_sync(kFull, any)) continue;
        float4 kk[U][4];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int m = 0; m < 4; ++m) kk[u][m] = p[u] ? __ldg(p[u] + (lane & 7) + 8 * m) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float x = exact_8(q, kk[u]);
            if ((lane & 7) == 0 && p[u]) put(i0 + 4 * u + (lane >> 3), x);
        }
    }
    __syncwarp();
}

// Cuts a list of more than budget entries down to the groups that can be among its best budget, by their codes. h: 64 words
// of shared memory.
struct Cut {
    uint32_t v, n;   // the budget-th largest code before, how many entries are left
};
__device__ __noinline__ Cut cut_list(uint32_t* list, uint32_t n, float em, uint32_t budget, uint32_t* h) {
    uint32_t k = budget, ties;
    const uint32_t v = kth_word(list, n, kGroupBits, k, ties, h) >> kGroupBits;
    return {v, join(list, n, list, 0, code_of(drop(v, em)) << kGroupBits)};
}

// Cuts such a list further, to its best budget groups, by exact scores wherever the bounds leave the order open, ties to
// the lower group (the later entry); they stay in order. For lists that stay long and those that choose cannot take
// (near-ties without end, infinite bounds). h: 64 words of shared memory, tmp: c.n words of device memory.
__device__ __noinline__ void settle(const float* iq, const Keys K, uint32_t* list, Cut c, float em, uint32_t budget,
                                    uint32_t* h, uint32_t* tmp) {
    const uint32_t lane = threadIdx.x & 31, lt = (1u << lane) - 1, n = c.n, hi = sure_from(c.v, em);
    // tmp: ~0 sure, else the exact score's bits + 1
    for (uint32_t i = lane; i < n; i += 32) tmp[i] = ~0u;
    __syncwarp();
    exact_scores(Query(iq), n,
                 [&](uint32_t i) -> const float4* {
                     const uint32_t e = list[i], g = e & kGroupMask;
                     return (e >> kGroupBits) < hi ? K.at(g, K.page(g)) : nullptr;
                 },
                 [&](uint32_t i, float x) { tmp[i] = __float_as_uint(x) + 1u; });
    uint32_t k = budget, ties;
    const uint32_t least = kth_word(tmp, n, 0, k, ties, h);
    uint32_t seen = 0;
    each(tmp, n, [&](uint32_t at, const uint32_t (&s)[4]) {   // the last k of the ties stay
        uint32_t idx = seen;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = __ballot_sync(kFull, s[i] == least);
            idx += __popc(b & lt);
            seen += __popc(b);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool eq = s[i] == least;
            if (at + i < n && (s[i] < least || (eq && idx + k < ties))) list[at + i] = 0u;
            idx += eq;
        }
    });
    join(list, n, list, 0, 1u);
}

// The selection of one row from its lists (newest first; zeros up to a whole step behind each), into sel. gate: every
// group with a P below it was dropped. kDone, or why not: kGate, a dropped group may be among the best; kTies, too many
// entries or too many within the bounds of each other. wk: kWork words of shared memory.
enum { kDone, kGate, kTies };
constexpr uint32_t kSteps = 16, kFine = 1024, kRoom = 960, kNear = 256;   // choose takes lists of at most kSteps steps
static_assert(kRoom + kNear + kNear / 2 <= kWork && kFine <= kWork);
__device__ __forceinline__ int choose(const float* iq, const Keys& K, const uint32_t* list, const uint32_t (&len)[kSlices],
                                      float gate, float em, uint32_t budget, uint32_t* wk, int32_t* sel) {
    const uint32_t lane = threadIdx.x & 31, lt = (1u << lane) - 1;
    if (len[0] + len[1] + len[2] < budget) return kGate;
    const uint32_t s0 = steps_of(len[0]), s1 = s0 + steps_of(len[1]), steps = s1 + steps_of(len[2]);
    if (steps > kSteps) return kTies;
    uint32_t e[kSteps][4];   // the entries stay in registers until those out of question are gone
#pragma unroll
    for (uint32_t k = 0; k < kSteps; ++k) {
        const uint32_t from = k >= s1 ? part_at(2) - kStep * s1 : k >= s0 ? part_at(1) - kStep * s0 : 0u;   // step k's list
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (k < steps) x = *reinterpret_cast<const uint4*>(list + kStep * k + from + 4 * lane);
        e[k][0] = x.x, e[k][1] = x.y, e[k][2] = x.z, e[k][3] = x.w;
    }
    // v, the budget-th largest code: counts of the kFine codes from the gate's on, or, where that is no help, first of
    // 16 codes each
    uint32_t v, base = code_of(gate), sh = 0;
    if (base == 1) base = 0, sh = 4;
    for (;;) {
        clear(wk, kFine);
#pragma unroll
        for (uint32_t k = 0; k < kSteps; ++k)
            if (k < steps) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = e[k][i] >> kGroupBits;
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
        __syncwarp();
        if (sh) base = b << 4, sh = 0;
        else if (b == kFine - 1) base = 0, sh = 4;
        else { v = base + b; break; }
    }
    const float dv = drop(v, em);
    if (gate > dv) return kGate;
    const uint32_t lo = code_of(dv), hi = sure_from(v, em);
    uint32_t m = 0;
#pragma unroll
    for (uint32_t k = 0; k < kSteps; ++k)
        if (k < steps) keep_from(lo << kGroupBits, e[k], m, [&](uint32_t p, uint32_t x) { if (p < kRoom) wk[p] = x; });
    if (m > kRoom) return kTies;
    // Codes below lo are out, from hi on in. Of those between, first only the ones within a little more than Em of v get
    // their exact scores: the bounds are ten times the real errors, so v lies close to the budget-th best score, and
    // against that one the bounds of the others mostly decide.
    const Query q(iq);
    const float w = 1.15f * em;
    uint32_t b0 = max(lo, code_of(code_lo(v) - w)), b1 = min(hi, code_of(code_hi(v) + w) + 1);
    int* const score = reinterpret_cast<int*>(wk + kRoom);
    uint16_t* const place = reinterpret_cast<uint16_t*>(wk + kRoom + kNear);
    uint32_t nu;
    for (;;) {
        nu = 0;
        uint32_t sure = 0;
        __syncwarp();
        for (uint32_t i0 = 0; i0 < m; i0 += 32) {
            const uint32_t i = i0 + lane, code = i < m ? wk[i] >> kGroupBits : 0u;
            const bool open = code >= b0 && code < b1;
            const uint32_t b = __ballot_sync(kFull, open), p = nu + __popc(b & lt);
            if (open && p < kNear) place[p] = (uint16_t)i;
            nu += __popc(b);
            sure += __popc(__ballot_sync(kFull, code >= b1));
        }
        if (nu > kNear - 16) return kTies;
        __syncwarp();
        for (uint32_t i = lane; i < nu; i += 32) score[i] = (int)K.page(wk[place[i]] & kGroupMask);   // until it has its score
        __syncwarp();
        exact_scores(q, nu, [&](uint32_t i) { return K.at(wk[place[i]] & kGroupMask, (uint32_t)score[i]); },
                     [&](uint32_t i, float x) { score[i] = __float_as_int(x); });
        if (lane < 16) score[nu + lane] = -1;
        __syncwarp();
        // the best k by exact score, ties to the lower group (the later entry); a place gets its top bit: not among them
        const uint32_t k = budget - sure;
        int least = -1;
        for (uint32_t i0 = 0; i0 < nu; i0 += 32) {
            const uint32_t i = i0 + lane;
            const int s = i < nu ? score[i] : -1;
            uint32_t before = 0;
            for (uint32_t j = 0; j < nu; j += 16) {
                int4 o[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) o[u] = reinterpret_cast<const int4*>(score + j)[u];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c[4] = {o[u].x, o[u].y, o[u].z, o[u].w};
#pragma unroll
                    for (int x = 0; x < 4; ++x) before += c[x] > s || (c[x] == s && j + 4 * u + x > i);
                }
            }
            if (i < nu && before >= k) place[i] |= 0x8000u;
            const uint32_t b = __ballot_sync(kFull, i < nu && before == k - 1);
            if (b) least = __shfl_sync(kFull, s, __ffs(b) - 1);
        }
        __syncwarp();
        const float last = __int_as_float(least);   // no such entry: a NaN
        if ((b1 == hi || least_from(b1, em) > last) && (b0 == lo || most_below(b0, em) < last)) break;
        b0 = lo, b1 = hi;
    }
    for (uint32_t i = lane; i < nu; i += 32)
        if (place[i] & 0x8000u) wk[place[i] & 0x7fffu] = 0u;
    __syncwarp();
    uint32_t done = 0;
    for (uint32_t i0 = 0; i0 < m; i0 += 32) {
        const uint32_t i = i0 + lane, x = i < m ? wk[i] : 0u, b = __ballot_sync(kFull, (x >> kGroupBits) >= b0);
        if ((x >> kGroupBits) >= b0) sel[(int)budget - 1 - (int)(done + __popc(b & lt))] = (int32_t)(x & kGroupMask);
        done += __popc(b);
    }
    return kDone;
}

// ---- the kernel -------------------------------------------------------------------------------------------------
// CTA (x, y): rows rb + 64 x .. . Warp w holds the f16 index queries of 8 rows in registers (mma B fragments); blocks of
// 32 groups' f16 keys pass through a ring in shared memory. The last CTAs of a launch, which would leave SMs idle, are
// split: kSlices CTAs (y) share the groups, and the one that ends last selects.
__global__ void __launch_bounds__(32 * kWarps, 2) stream_kernel(const Layer L, int rows) {
    pdl_trigger();
    __shared__ __align__(16) Shared sh;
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

    const float* const qp = L.iq + (size_t)r * kIdxHeads * kIdxDim + 2 * t;
    float em[2];     // the error terms of rows 8 w + 2 t + j
    int first[2];    // their first bins
    {
        float a1 = 0.f, a2 = 0.f;
        for (int h = 0; h < kIdxHeads; ++h) {
            float ss = 0x1p-100f, sd = 0x1p-100f;
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const float2 v = own ? *reinterpret_cast<const float2*>(qp + h * kIdxDim + 8 * kk) : make_float2(0.f, 0.f);
                const float d0 = __fsub_rn(v.x, f16_val(f16_bits(v.x))), d1 = __fsub_rn(v.y, f16_val(f16_bits(v.y)));
                ss = __fmaf_ru(v.y, v.y, __fmaf_ru(v.x, v.x, ss));
                sd = __fmaf_ru(d1, d1, __fmaf_ru(d0, d0, sd));
            }
            for (int o = 1; o <= 2; o <<= 1) {
                ss = __fadd_ru(ss, __shfl_xor_sync(kFull, ss, o));
                sd = __fadd_ru(sd, __shfl_xor_sync(kFull, sd, o));
            }
            const float dn = __fsqrt_ru(sd), an = __fadd_ru(__fsqrt_ru(ss), dn);
            a1 = h ? __fadd_ru(a1, dn) : dn;
            a2 = h ? __fadd_ru(a2, an) : an;
        }
        const float m1 = __uint_as_float(__ldcg(S.norms)), m2 = __uint_as_float(__ldcg(S.norms + 1));
        const float e = __fmaf_ru(a2, m2, __fmaf_ru(a1, m1, 0x1p-98f)), ev = e == e ? e : INFINITY;
        const int f = first_of(a2 * m1);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            em[j] = __shfl_sync(kFull, ev, 8 * t + 4 * j), first[j] = __shfl_sync(kFull, f, 8 * t + 4 * j);
    }
    // a row's list, or its slices' parts and their lengths
    auto row_list = [&](int i) { return L.lists + (size_t)i * L.ld_lists; };
    int32_t* const sel0 = L.sel + (size_t)r0 * kBudget;
    const uint32_t tm = 0x11111111u << t, over = tm & ~((2u << lane) - 1u);   // a result row's lanes, those with larger g
    const uint32_t ring = smem_u32(&sh.key[0][0][0]);
    uint32_t* const wk = reinterpret_cast<uint32_t*>(&sh) + w * kWork;

    // A pass: the rows of one sequence that are not done, from the first row on. One that a start threshold cost a group
    // that may be among its best goes again without one.
    bool gated = true, alone = !split;   // alone: all the groups in this CTA
    for (;;) {
        __syncthreads();
        if (tid == 0) {
            int now = -1, top = 0, low = 0;
            for (int i = 0; i < kRows; ++i) {
                if (sh.seq[i] < 0 || (now >= 0 && sh.seq[i] != now)) continue;
                low = now < 0 ? sh.cg[i] : min(low, sh.cg[i]), top = max(top, sh.cg[i]), now = sh.seq[i];
            }
            sh.now = now, sh.top = top, sh.low = low, sh.off = now >= 0 ? kg16_offset(L, now) : 0;
        }
        __syncthreads();
        const int now = sh.now, top = sh.top, low = sh.low;
        if (now < 0) break;
        const uint8_t* const keys = L.kg16 + (size_t)sh.off * 256;
        const Keys K{L.pool + (size_t)L.layer * layer_bytes(L.kv8) + layer_kg(L.kv8), L.pages + (size_t)now * L.ld_pages,
                     L.kv8};
        const int in = own && sh.seq[8 * w + g] == now ? own : 0;
        // settle's words in device memory: the list of a row that needs none any more, else the selections still to come
        const uint32_t rest = __ballot_sync(kFull, t == 0 && sh.seq[8 * w + g] < 0);
        uint32_t* const tmp = rest ? row_list(r0 + ((__ffs(rest) - 1) >> 2)) : reinterpret_cast<uint32_t*>(sel0);
        const Sample sm = sample_for(top);
        const uint32_t full = (alone ? kParts : part_words(slice)) - 64;   // entries from which on a list is cut
        const int part = alone ? 0 : part_at(slice);
        uint32_t* const mine = row_list(r0 + 2 * t) + part;
        const int blocks = (top + kBlock - 1) / kBlock, b0 = alone ? 0 : blocks * (kSlices - 1 - slice) / kSlices,
                  b1 = alone ? blocks : blocks * (kSlices - slice) / kSlices;
        uint32_t lim[2];         // the groups of the result rows in this pass
        float th[2];             // P below: not kept (NaN: a row that is not in the pass, nothing is); P is never NaN
        uint32_t n[2];           // entries of their lists
        float gate[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            lim[j] = (uint32_t)__shfl_sync(kFull, in, 8 * t + 4 * j);
            th[j] = lim[j] ? -INFINITY : __uint_as_float(0x7fc00000u), n[j] = 0u;
        }
        // The blocks [b0, b1) from the newest down, or, sampling, the blocks of the sample
        auto run = [&](auto what) {
            constexpr bool sampling = decltype(what)::value;
            constexpr uint32_t R = sampling ? kSampleStages : kStages, A = kAhead;
            const uint32_t nb = sampling ? (uint32_t)low >> (sm.lg + 5) : (uint32_t)(b1 - b0);
            uint32_t* const cnt = reinterpret_cast<uint32_t*>(sh.key[kSampleStages]) + (8 * w + 2 * t) * (kBins / 2);
            __syncthreads();
            if (tid == 0)
                for (int i = 0; i < kStages; ++i) bar_init(&sh.full[i], 32 * kWarps), bar_init(&sh.empty[i], kWarps);
            if (sampling) clear(reinterpret_cast<uint32_t*>(sh.key[kSampleStages]) + 8 * w * (kBins / 2), 8 * kBins / 2);
            __syncthreads();
            // Block p into stage p % R of the ring. Thread tid copies two 16-byte pieces, one of key tid >> 4 and one of
            // key 16 + (tid >> 4); a stage is free once every warp has done with the block it held.
            auto issue = [&](uint32_t p) {
                const uint8_t *a, *b;
                if constexpr (sampling) {
                    auto from = [&](uint32_t k) { return keys + (size_t)sample_group(low, sm.lg, k) * 256 + 16 * (tid & 15); };
                    a = from(kBlock * p + (tid >> 4)), b = from(kBlock * p + 16 + (tid >> 4));
                } else {
                    a = keys + (size_t)(b1 - 1 - (int)p) * (kBlock * 256) + 16 * tid, b = a + 4096;
                }
                const uint32_t st = p % R, turn = p / R;
                if (turn) bar_wait(&sh.empty[st], (turn - 1) & 1);
                const uint32_t to = ring + st * (uint32_t)sizeof(sh.key[0]) +
                                    (uint32_t)((tid >> 4) * kPitch * 2 + 16 * (tid & 15));
                cp_async16(to, a, true);
                cp_async16(to + 16 * kPitch * 2, b, true);
                bar_cp_arrive(&sh.full[st]);
            };
            for (uint32_t p = 0; p < A && p < nb; ++p) issue(p);
            // acc[h][e]: head h's product of key g + 8 (e >> 1) and row 2 t + (e & 1)
            auto sums = [&](const float (&acc)[kIdxHeads][4], float (&x)[2][2]) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float s = fmaxf(acc[0][e], 0.f);
#pragma unroll
                    for (int h = 1; h < kIdxHeads; ++h) s = __fadd_rd(s, fmaxf(acc[h][e], 0.f));
                    x[e >> 1][e & 1] = s;
                }
            };
            // half a block's product sums x[u][j] (key 8 u + g of the 16 from group gp on, row 2 t + j): the groups at or
            // above the threshold go to the rows' lists in descending order, a sample's are counted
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
                // The queries' registers are half of what a warp has: it takes them again after each cut.
                uint32_t qf[kIdxHeads][8][2];
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        const float2 v = own ? *reinterpret_cast<const float2*>(qp + h * kIdxDim + 8 * kk)
                                             : make_float2(0.f, 0.f);
                        qf[h][kk >> 1][kk & 1] = f16_bits(v.x) | f16_bits(v.y) << 16;
                    }
                // Half a block's sums are dealt with while the tensor cores work on the next half.
                float acc[kIdxHeads][4] = {}, x[2][2];
                int gp = -64;   // the half block's first group; none yet
                bool cut = false;
                do {
                    const uint32_t st = i % R;
                    bar_wait(&sh.full[st], i / R & 1);
                    const uint32_t kb = ring + st * (uint32_t)sizeof(sh.key[0]) +
                                        (uint32_t)(((lane & 7) + 8 * ((lane >> 3) & 1)) * kPitch * 2 + 16 * (lane >> 4));
#pragma unroll
                    for (int mt = 1; mt >= 0; --mt) {
                        const uint32_t ka = kb + mt * 16 * kPitch * 2;
                        uint32_t a[2][4];
                        ldsm_x4(a[0], ka);
                        ldsm_x4(a[1], ka + 32);
                        sums(acc, x);
#pragma unroll
                        for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[h][e] = 0.f;
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                            for (int h = 0; h < kIdxHeads; ++h) mma_f16(acc[h], a[kk], qf[h][kk][0], qf[h][kk][1]);
                        keep(x, gp);
                        if (mt == 0 && i + A < nb) issue(i + A);
#pragma unroll
                        for (int kk = 2; kk < 8; ++kk) {
                            ldsm_x4(a[kk & 1], ka + 32 * kk);
#pragma unroll
                            for (int h = 0; h < kIdxHeads; ++h) mma_f16(acc[h], a[kk & 1], qf[h][kk][0], qf[h][kk][1]);
                        }
                        gp = sampling ? 0 : (b1 - 1 - (int)i) * kBlock + 16 * mt;
                    }
                    __syncwarp();
                    if (lane == 0) bar_arrive(&sh.empty[st]);
                    ++i;
                    if constexpr (!sampling) cut = __any_sync(kFull, max(n[0], n[1]) > full);
                } while (i < nb && !cut);
                sums(acc, x), keep(x, gp);
                if (!cut) continue;
                __syncwarp();
                for (int q = 0; q < 8; ++q) {   // row r0 + q
                    const int j = q & 1, src = q >> 1;
                    const uint32_t nq = __shfl_sync(kFull, n[j], src);
                    if (nq <= full) continue;
                    const float eq = __shfl_sync(kFull, em[j], src);
                    uint32_t* const list = row_list(r0 + q) + part;
                    Cut c = cut_list(list, nq, eq, L.budget, sh.spare[w]);
                    if (c.n > (L.budget + full) / 2) {   // a list that stays long would be cut again and again
                        settle(L.iq + (size_t)(r0 + q) * kIdxHeads * kIdxDim, K, list, c, eq, L.budget, sh.spare[w],
                               tmp + part);
                        c.n = L.budget;
                    }
                    if (t == src) n[j] = c.n, th[j] = fmaxf(th[j], drop(c.v, eq));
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
                if (t == src && lim[j] && b >= 0) gate[j] = th[j] = code_lo((uint32_t)max(first[j] + b, 0) << 5);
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
            uint32_t len[kSlices] = {sh.len[rq][0], sh.len[rq][1], sh.len[rq][2]};
            const float eq = __shfl_sync(kFull, em[q & 1], q >> 1), gq = __shfl_sync(kFull, gate[q & 1], q >> 1);
            const float* const iq = L.iq + (size_t)(r0 + q) * kIdxHeads * kIdxDim;
            uint32_t* const list = row_list(r0 + q);
            int32_t* const sel = sel0 + q * kBudget;
            Cut c{0u, 0u};
            auto one_list = [&] {   // the lists into one, cut by its codes
                uint32_t n1 = len[0];
#pragma unroll
                for (int s = 1; s < kSlices; ++s) n1 = join(list + part_at(s), len[s], list, n1, 1u);
                c = cut_list(list, n1, eq, L.budget, wk);
                len[0] = c.n, len[1] = len[2] = 0u;
            };
            if (steps_of(len[0]) + steps_of(len[1]) + steps_of(len[2]) > kSteps) one_list(), end_list(list, c.n);
            int how = choose(iq, K, list, len, gq, eq, L.budget, wk, sel);
            if (how == kTies) {
                one_list();
                if (gq > drop(c.v, eq)) how = kGate;
                else {
                    settle(iq, K, list, c, eq, L.budget, wk, q ? row_list(r0 + q - 1) : tmp);
                    for (uint32_t i = lane; i < L.budget; i += 32) sel[L.budget - 1 - i] = (int32_t)(list[i] & kGroupMask);
                }
            }
            __syncwarp();
            if (how == kGate) again = true;
            else if (lane == 0) sh.seq[rq] = -1;
        }
        gated = !__syncthreads_or(again), alone |= !gated;
    }
}

}   // namespace

cudaError_t select_stream(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    if (L.lists == nullptr || L.ld_lists < kPromptList || L.ld_lists % 4 || rows_cap > kStreamCap) return cudaErrorInvalidValue;
    return launch(stream_kernel, dim3((rows_cap + kRows - 1) / kRows, L.max_slots == 1 ? kSlices : 1), dim3(32 * kWarps), 0,
                  s, pdl, L, rows_cap);
}

}   // namespace fp4::qsa
