// lists.cuh - what the two group selections of a prompt chunk have in common (stream.cu by exact scores, stream8.cu by scores
// in whole numbers): how the rows and groups are divided, the ring's barriers, the rows' short lists of groups in device
// memory and the search for the k-th largest of their scores. For the anonymous namespace of each.
#pragma once

#include "kern/qsa/stream.cuh"

namespace fp4::qsa {
namespace {

constexpr int kWarps = 8, kRows = kStreamRows;
constexpr int kStages = 5, kAhead = 2;   // blocks in the ring, blocks copied ahead
constexpr int kPlaces = 2 * gpu::kSMs;   // CTAs that run at once
constexpr int kSlices = 3;               // CTAs that share the groups of a split block of rows
constexpr int kSplit = 64;               // the most blocks of a launch that are split
constexpr int kSplitMin = 8192;          // groups from which on they are
constexpr int kSampleMin = 1024;         // groups from which on a sample pays
// Slice s of a split row has its own part of the row's list, the newest groups' the largest: most of a text's best groups
// are near its end. The parts' lengths lie behind the last one.
constexpr int kParts = 4096;
__device__ __forceinline__ int part_at(int s) { return s ? 1024 * (s + 1) : 0; }
__device__ __forceinline__ int part_words(int s) { return s ? 1024 : 2048; }
static_assert(kParts + kSlices <= kPromptList);
constexpr int kBins = 128;            // the sample's counts per row, 32 bins per octave
constexpr int kSampleStages = 3;      // the ring while the sample runs; the counts lie in its other stages
static_assert(kRows == 8 * kWarps);

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void bar_init(unsigned long long* b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bar_cp_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(unsigned long long* b, uint32_t parity) {
    const uint32_t a = smem_u32(b);
    uint32_t ok;
    do {
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(a), "r"(parity)
            : "memory");
    } while (!ok);
}
__device__ __forceinline__ void add_to(uint32_t* w, uint32_t v) {
    asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(smem_u32(w)), "r"(v) : "memory");
}
__device__ __forceinline__ void put_if(bool on, uint32_t* p, uint32_t v) {   // no branch around the store
    asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.global.u32 [%0], %1;\n}" ::"l"(p), "r"(v), "r"((uint32_t)on)
                 : "memory");
}

// A list keeps P as a code: the f32 bits of P cut to 10 mantissa bits (rounded down), counted from 1.0, 14 bits:
// code 1 stands for all of [0, 1 + 2^-9), the largest for everything from 65504 up, 0 for no entry. lo(c) <= P < hi(c).
constexpr int kOne = 127 << 10, kTop = 16383, kGroupBits = 18;
constexpr uint32_t kGroupMask = (1u << kGroupBits) - 1;
__device__ __forceinline__ uint32_t code_of(float p) {
    return (uint32_t)min(max((__float_as_int(p) >> 13) - kOne, 1), kTop);   // a negative p (a bound): 1
}
__device__ __forceinline__ float code_lo(uint32_t c) { return c > 1 ? __uint_as_float((c + kOne) << 13) : 0.f; }
__device__ __forceinline__ float code_hi(uint32_t c) {
    return c < (uint32_t)kTop ? __uint_as_float((c + 1 + kOne) << 13) : INFINITY;
}
// The sample's bins: 32 codes each. Bin b of a row stands for the codes (first + b) << 5 .., first by the row's norm
// product: bin 127 starts 2 octaves below it (no score there: |cos| of real keys is far smaller) and takes everything
// above, too.
__device__ __forceinline__ int first_of(float norms) { return (int)(code_of(norms) >> 5) - 64 - (kBins - 1); }

// ---- a warp's work ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void clear(uint32_t* h, int n) {   // n words from a 16-byte boundary on, n % 4 == 0
    __syncwarp();
    for (int i = threadIdx.x & 31; i < n / 4; i += 32) reinterpret_cast<uint4*>(h)[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();
}
// Every lane holds a count, lane 0 of the highest values: the lane that holds the k-th largest, or -1 if there are fewer.
// above: what lies over the lanes, then over the one found.
__device__ __forceinline__ int kth_lane(uint32_t c, uint32_t k, uint32_t& above) {
    const int lane = threadIdx.x & 31;
    uint32_t incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o) incl += t;
    }
    const uint32_t at = __ballot_sync(kFull, above + incl >= k);
    if (!at) return -1;
    const int l = __ffs(at) - 1;
    above += __shfl_sync(kFull, incl - c, l);
    return l;
}
// The same for 32 E bins with the counts get(bin); sum: those of the lane's E bins 32 E - 1 - E lane - (0 .. E - 1).
template <int E, class Get>
__device__ __forceinline__ int kth_bin(uint32_t sum, uint32_t k, uint32_t& above, Get get) {
    above = 0;
    const int l = kth_lane(sum, k, above);
    if (l < 0) return -1;
    const int lane = threadIdx.x & 31, top = 32 * E - 1 - E * l;
    return top - kth_lane(lane < E ? get(top - lane) : 0u, k, above);
}

// Entry of a list: code << 18 | group; a list is in descending order of the groups. Full warps only.
constexpr uint32_t kStep = 128;   // entries a warp loads at once, 16 bytes per lane
__device__ __forceinline__ uint32_t steps_of(uint32_t n) { return (n + kStep - 1) / kStep; }
__device__ __forceinline__ void end_list(uint32_t* list, uint32_t n) {   // zeros behind it, up to a whole step
    for (uint32_t i = n + (threadIdx.x & 31); i < steps_of(n) * kStep; i += 32) list[i] = 0u;
    __syncwarp();
}

// f(i, e) for the entries e = list[i .. i + 4) of each lane, 4 steps at a time (past n: 0)
template <class F>
__device__ __forceinline__ void each(const uint32_t* list, uint32_t n, F f) {
    const uint32_t lane = threadIdx.x & 31;
    constexpr int A = 4;
    for (uint32_t b = 0; b < n; b += kStep * A) {
        uint4 v[A];
#pragma unroll
        for (int u = 0; u < A; ++u) {
            const uint32_t i = b + kStep * u + 4 * lane;
            v[u] = i < n ? *reinterpret_cast<const uint4*>(list + i) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < A; ++u) {
            const uint32_t i = b + kStep * u + 4 * lane;
            const uint32_t e[4] = {v[u].x, i + 1 < n ? v[u].y : 0u, i + 2 < n ? v[u].z : 0u, i + 3 < n ? v[u].w : 0u};
            f(i, e);
        }
    }
}
// put(place, entry) for those of a step's entries that are >= lo, in order, places from m on
template <class Put>
__device__ __forceinline__ void keep_from(uint32_t lo, const uint32_t (&e)[4], uint32_t& m, Put put) {
    const uint32_t lt = (1u << (threadIdx.x & 31)) - 1;
    uint32_t p = m;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = __ballot_sync(kFull, e[i] >= lo);
        p += __popc(b & lt);
        m += __popc(b);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (e[i] >= lo) put(p++, e[i]);
}
// The entries of a list that are >= lo, from place m of `to` on (which may be the list itself: the places never overtake
// the entries already loaded); returns the place after the last.
__device__ __forceinline__ uint32_t join(const uint32_t* list, uint32_t n, uint32_t* to, uint32_t m, uint32_t lo) {
    __syncwarp();
    each(list, n, [&](uint32_t, const uint32_t (&e)[4]) { keep_from(lo, e, m, [&](uint32_t p, uint32_t x) { to[p] = x; }); });
    __syncwarp();
    return m;
}

// The k-th largest of n words (0: none), of their bits from `low` on (a multiple of 6); ties: how many words have its
// value, k: which of them it is from the top.
__device__ __noinline__ uint32_t kth_word(const uint32_t* words, uint32_t n, int low, uint32_t& k, uint32_t& ties,
                                          uint32_t* h) {
    uint32_t pre = 0, mask = 0;
    for (int sh = 30; sh >= low; sh -= 6) {
        clear(h, 64);
        each(words, n, [&](uint32_t, const uint32_t (&e)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (e[i] && (e[i] & mask) == pre) add_to(h + ((e[i] >> sh) & 63u), 1u);
        });
        __syncwarp();
        const int hi = 63 - 2 * (int)(threadIdx.x & 31);
        uint32_t above;
        const uint32_t b = (uint32_t)kth_bin<2>(h[hi] + h[hi - 1], k, above, [&](int i) { return h[i]; });
        k -= above;
        ties = h[b];
        pre |= b << sh, mask |= 63u << sh;
        __syncwarp();
    }
    return pre;
}

template <bool B>
struct Is {
    static constexpr bool value = B;
};

}   // namespace
}   // namespace fp4::qsa
