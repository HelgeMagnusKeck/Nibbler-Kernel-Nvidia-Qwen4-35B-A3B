// moe_sum_experts.cuh - part of moe.cu (included inside its anonymous namespace, by moe_sum.cuh): the routed experts of a prompt
// chunk in the k4x2 form (moe_a8.cuh) whose outputs are summed in the L2 cache. One launch runs every gate+up job (h as k4x2
// rows), another the down jobs of one part of the tokens and one pass of outputs (w y into the slab).
//
// A job is a tile: 256 weight rows (16 m16 tiles) x up to 128 columns, the rows of the chunk that chose the expert. What such a
// product costs, in time and in power, is mostly the way of its factors from the L2 into shared memory: a tile this wide and
// high takes 32 bytes a product, one of 128 x 64 twice that. One CTA an SM runs for the whole launch, its 4 x 2 warps with 64
// rows x 64 columns of a job each: their sums fill the SM's registers. The jobs are claimed from a counter, two ahead, so that
// no SM waits for another one at the end.
//
// The K steps (64 values) of all the jobs run through a ring of 4 slots in shared memory, and no step has a barrier of the CTA.
// A slot has two mbarriers: `full` ends a phase when the copies of all the threads have landed in it, `left` when each warp has
// its last fragments of it in registers. One step after leaving a slot a warp waits for the others to leave it too and copies
// its share of the slot's next step, 3 steps ahead of its own: of the next job at the end of this one. Every warp leaves and
// fills every slot, also one that has no column in the job, so nobody can wait for ever.
#pragma once

namespace a8 {

constexpr int kSumBM = 256, kSumBN = 128;   // a tile's rows and columns

// The sums are whole numbers in 16 bits, so that a slab that fits the cache holds many tokens and outputs. They count in steps of the
// token's own (SumStep). A pair's size is the measure of what it can add: w |h|' |W|, with |W| the length of the longest row of the
// expert's down matrix and |h|' that of the vector of h's largest values, one of each block of 16, which gate+up has at hand. Every
// pair of a token gets a share of the 16 bits in proportion to its size, wide enough for kSumRoom sizes, and adds
// half + rint(w y / step), held inside 0 .. 2 half: half is its share. So the kMoeTopK numbers of a word cannot leave 16 bits at any
// time, whatever the values are, and four words are one 64-bit add. The reader takes off the halves of the token's pairs.
constexpr float kSumRoom = 2.f;        // |h|' is at most |h| and at least a quarter of it, so a product could reach 4 sizes. The largest
                                       // of 7.5 10^9 in 11,700 tokens of text was 0.78
constexpr float kSumShare = 32750.f;   // the halves of a token's pairs together: with a half of at least 1 each below 2^15
struct SumSlot {
    uint32_t tok;   // the pair's token inside its part; 2 half in the upper 16 bits
    float w;        // its weight over 2 half steps
};
struct SumStep {
    float step, zero;   // zero: the halves of the token's pairs
};

// L2 eviction policies, and cp.async of 16 bytes with one
__device__ __forceinline__ uint64_t l2_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t l2_normal() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t l2_last() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, bool valid, uint64_t pol) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst), "l"(src),
                 "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else   // CUDA 13.0's ptxas gives this copy with a hint operands that nothing has set (kern/hc/device.cuh): without it, the same bits
    (void)pol;
    tilecore::cp16(dst, src, valid);
#endif
}

struct SumParams {
    const uint8_t* codes;   // the layer's gate+up or down weights: codes; scales as sc5 codes with the raw bytes of the tiles
    const uint8_t* scales;  // that have none in raw, or (sc5 false) as bytes, raw = scales; weight_scale_2
    const uint8_t* raw;
    const float* scale2;
    bool sc5;
    const ExpertTile* qt;   // the launch's tiles of kSumBN columns, and how many
    const int* nq;
    int* next;              // the jobs claimed so far: 0 before the launch
    const uint8_t* xq;      // gate+up: x's rows, slot -> pair
    const int* spair;
    uint8_t* hq;            // [slots] h's rows: gate+up writes them, down reads them
    uint32_t* size;         // [slots] gate+up adds the square of a pair's |h|' in units of sh^2; 0 before the launch
    const SumSlot* tw;      // down: [slots]; the slab [tokens of a part][gw] for the outputs 128 m0 .. 128 (m0 + ms) - 1
    uint16_t* slab;
    int m0, ms, gw;
    float sx, sh, r6h, rh2;   // the units of x and h, RN(1 / (6 sh)), 1 / sh^2
};

namespace ring {

constexpr int kWarpsM = 4, kWarps = 8, kThreads = 32 * kWarps, kM16 = 4, kN8 = 8;   // a warp: kM16 m16 tiles x kN8 n8 tiles
constexpr int kCodesA = kSumBM * 32, kSlot = kCodesA + kSumBN * 64;                // a step: the weights' codes, the columns'
// The block scales of 4 steps, two of them: 256 bytes an m16 tile (raw, or 16-byte entries of the sc5 code), 32 a column
constexpr int kScalesA = kSumBM * 16, kScales = kScalesA + kSumBN * 32;
constexpr int kOffScales = 4 * kSlot, kOffTable = kOffScales + 2 * kScales;
// the table: down two jobs' SumSlots; gate+up q and 1 / q of h's 128 scale bytes, then two jobs' pairs. Behind it two jobs' header
// words of their tiles' scales and their experts' weight_scale_2, a ring of 4 jobs, and the tile and number of the job claimed last
constexpr int kOffHead = kOffTable + 2048, kOffScale2 = kOffHead + 128, kOffJobs = kOffScale2 + 16, kOffClaim = kOffJobs + 64;
constexpr int kOffSource = kOffClaim + 32;   // [kThreads] 32 bytes: the thread's Source
constexpr int kOffBars = kOffSource + kThreads * 32, kBytes = kOffBars + 80;   // full [4], left [4], next
static_assert(kCodesA / 16 == 2 * kThreads && kSumBN * 64 / 16 == 2 * kThreads);

__device__ __forceinline__ void bar_init(uint32_t bar, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// The thread arrives when its cp.async up to here have landed
__device__ __forceinline__ void bar_copies(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
                 ::"r"(bar), "r"(parity) : "memory");
}
// Predicated instructions instead of branches: the epilogue is straight-line code
__device__ __forceinline__ void st32_if(void* p, uint32_t v, bool ok) {
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %2, 0;\n @p st.global.b32 [%0], %1;\n}"
                 ::"l"(p), "r"(v), "r"(static_cast<int>(ok)) : "memory");
}
__device__ __forceinline__ void st8_if(void* p, uint32_t v, bool ok) {
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %2, 0;\n @p st.global.b8 [%0], %1;\n}"
                 ::"l"(p), "r"(v), "r"(static_cast<int>(ok)) : "memory");
}
__device__ __forceinline__ void add32_if(void* p, uint32_t v, bool ok) {
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %2, 0;\n @p red.relaxed.gpu.global.add.u32 [%0], %1;\n}"
                 ::"l"(p), "r"(v), "r"(static_cast<int>(ok)) : "memory");
}
__device__ __forceinline__ void add64_if(void* p, uint32_t lo, uint32_t hi, uint64_t pol, bool ok) {
    asm volatile("{\n .reg .pred p;\n .reg .b64 v;\n setp.ne.s32 p, %4, 0;\n mov.b64 v, {%1, %2};\n"
                 " @p red.relaxed.gpu.global.add.L2::cache_hint.u64 [%0], v, %3;\n}"
                 ::"l"(p), "r"(lo), "r"(hi), "l"(pol), "r"(static_cast<int>(ok)) : "memory");
}

// threadIdx.x read anew: the compiler would keep what follows from the first one in registers over the K loop, which has none left
__device__ __forceinline__ int tid_anew() {
    int r;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r) :: "memory");
    return r;
}
// 16 bytes of shared memory, read anew at each use
__device__ __forceinline__ ulonglong2 lds16(uint32_t src) {
    ulonglong2 v;
    asm volatile("ld.volatile.shared.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "r"(src) : "memory");
    return v;
}
// a b + c held inside 0 .. 1 (0 for a NaN)
__device__ __forceinline__ float fma_sat(float a, float b, float c) {
    float r;
    asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

}  // namespace ring

template <bool DOWN>
__global__ void __launch_bounds__(ring::kThreads, 1) sum_experts_kernel(SumParams p) {
    using namespace ring;
    using tilecore::sfor;
    constexpr int K = DOWN ? kMoeInner : kMoeHidden, GROUPS = K / 256, TILES = DOWN ? kMoeHidden / 16 : 2 * kMoeInner / 16;
    constexpr int CODES = K / 64 * 512, SCALES = sc5::tile_bytes(K), ROW = DOWN ? kA4H : kA4X;   // bytes of an m16 tile, of a row
    static_assert((DOWN ? kMoeDnCodeBytes : kMoeGuCodeBytes) == static_cast<size_t>(TILES) * CODES &&
                  (DOWN ? kMoeDnSc5Bytes : kMoeGuSc5Bytes) == static_cast<size_t>(TILES) * SCALES);
    static_assert(GROUPS % 2 == 0, "every job's phases of the slots begin with parity 0");
    static_assert(kMoeExperts * TILES <= 0x8000, "raw scales: every m16 tile's number fits a header word");
    constexpr std::true_type yes{};
    constexpr std::false_type no{};
    extern __shared__ __align__(16) uint8_t sm[];
    ptx::pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, wm = w % kWarpsM, wn = w / kWarpsM;
    const uint32_t sb = tilecore::smem_addr(sm), full = sb + kOffBars, left = full + 32, next = full + 64;
    if (tid < 9) bar_init(full + 8 * tid, tid < 4 ? kThreads : tid < 8 ? kWarps : 1);
    if constexpr (!DOWN) {
        if (tid < 128) {
            const float q = __fmul_rn(__half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(tid) & 0xffffu))), p.sh);
            reinterpret_cast<float2*>(sm + kOffTable)[tid] = make_float2(q, q > 0.f ? __frcp_rn(q) : 0.f);
        }
    }
    ptx::pdl_wait();
    const int G = static_cast<int>(gridDim.x), per = (DOWN ? p.ms * 128 : 2 * kMoeInner) / kSumBM, J = *p.nq * per;
    if (static_cast<int>(blockIdx.x) >= J) return;
    // What a pass reads once leaves the L2 first (gate+up's weights serve several tiles, x's rows several experts), the slab stays
    const uint64_t pol = DOWN ? l2_first() : l2_normal(), keep = l2_last();

    // A job: its first slot, its number of columns (0: no job), how many of them the first half has (a half: the columns of one row of
    // warps; the halves share the n8 tiles evenly), its first m16 tile of all the layer's
    auto job_of = [&](const uint4& T, int i) {
        const uint32_t n = min(T.z - T.y, static_cast<uint32_t>(kSumBN));
        return make_uint4(T.w + T.y, n, (((n + 7) >> 3) + 1) / 2 * 8, T.x * TILES + (DOWN ? 8 * p.m0 : 0) + i % per * (kSumBM / 16));
    };
    auto job_at = [&](int i) {
        return i < J ? job_of(*reinterpret_cast<const uint4*>(p.qt + i / per), i) : make_uint4(0u, 0u, 0u, 0u);
    };
    // What lives longer than a few steps and is not a sum lies in shared memory: the sums and one step's fragments fill the registers
    uint4* const jobs = reinterpret_cast<uint4*>(sm + kOffJobs);
    // A thread's 16-byte pieces of a job's first step: of the weights' codes (two, kWarps tiles apart) and of column tid / 4 of the
    // first half; of that column of the second half, and its m16 tile's scales. Bit 0 of an address: the column exists; the scales are raw
    const uint32_t me = sb + kOffSource + tid * 32;
    auto set_source = [&](const uint4& T, uint32_t head, int pair0, int pair1) {
        const uint32_t c = tid >> 2;
        const uint8_t* b0 = (DOWN ? p.hq + static_cast<size_t>(T.x + c) * ROW : p.xq + static_cast<size_t>(pair0 >> 3) * ROW) +
                            (tid & 3) * 16;
        const uint8_t* b1 = DOWN ? b0 + T.z * ROW : p.xq + static_cast<size_t>(pair1 >> 3) * ROW + (tid & 3) * 16;
        const uint8_t* a = p.codes + static_cast<size_t>(T.w + w) * CODES + lane * 16;
        const bool raw = !p.sc5 || (head & sc5::kEsc) != 0;
        const uint32_t tile = T.w + (tid >> 4);
        const uint8_t* e = raw ? p.raw + static_cast<size_t>(p.sc5 ? head & 0x7fffu : tile) * K + (tid & 15) * 16
                               : p.scales + static_cast<size_t>(tile) * SCALES;
        ulonglong2* m = reinterpret_cast<ulonglong2*>(sm + kOffSource) + 2 * tid;
        m[0] = make_ulonglong2(reinterpret_cast<uint64_t>(a), reinterpret_cast<uint64_t>(b0) | (c < min(T.y, T.z)));
        m[1] = make_ulonglong2(reinterpret_cast<uint64_t>(b1) | (c + T.z < T.y), reinterpret_cast<uint64_t>(e) | raw);
    };
    // Job j's words that its source needs: asked for one job ahead
    auto ask = [&](const uint4& T, int j) {
        if ((tid & 15) == 0)
            tilecore::cp4(sb + kOffHead + (j & 1) * 64 + (tid >> 4) * 4, p.scales + static_cast<size_t>(T.w + (tid >> 4)) * SCALES, p.sc5);
        if constexpr (!DOWN)
            if (tid < kSumBN)
                tilecore::cp4(sb + kOffTable + 1024 + (j & 1) * 512 + tid * 4, p.spair + T.x + tid, tid < static_cast<int>(T.y));
    };
    // What its end needs: only when no warp is at the end of the job before it any more
    auto ask_end = [&](const uint4& T, int j) {
        if (tid == 0) tilecore::cp4(sb + kOffScale2 + (j & 1) * 4, p.scale2 + T.w / TILES, true);
        if constexpr (DOWN)
            if (tid < kSumBN) tilecore::cp8(sb + kOffTable + (j & 1) * 1024 + tid * 8, p.tw + T.x + tid, tid < static_cast<int>(T.y));
    };
    // Step i of group kg into slot i
    auto copies = [&](auto ii, int kg) {
        constexpr int i = decltype(ii)::value;
        const uint32_t d = sb + i * kSlot + tid * 16;
        const ulonglong2 m0 = lds16(me), m1 = lds16(me + 16);
        const uint8_t* a = reinterpret_cast<const uint8_t*>(m0.x) + kg * 2048 + i * 512;
        const uint8_t *b0 = reinterpret_cast<const uint8_t*>(m0.y & ~1ull), *b1 = reinterpret_cast<const uint8_t*>(m1.x & ~1ull);
        const bool ok0 = (m0.y & 1) != 0, ok1 = (m1.x & 1) != 0;
        cp16h(d, a, true, pol);
        cp16h(d + kThreads * 16, a + kWarps * CODES, true, pol);
        cp16h(d + kCodesA, b0 + kg * 256 + i * 64, ok0, pol);
        cp16h(d + kCodesA + kThreads * 16, b1 + kg * 256 + i * 64, ok1, pol);
        if constexpr (i == 0) {   // the scales of 4 steps: a thread has 16 bytes of one half's column
            const uint32_t e = sb + kOffScales + (kg & 1) * kScales;
            const int e16 = tid & 15;
            const uint8_t* s = reinterpret_cast<const uint8_t*>(m1.y & ~1ull);
            if (m1.y & 1) {
                tilecore::cp16(e + tid * 16, s + kg * 256, true);
            } else {
                tilecore::cp8(e + tid * 16, s + sc5::nib_off(kg, e16), true);
                tilecore::cp4(e + tid * 16 + 8, s + sc5::pl_off(K, kg, e16), true);
                tilecore::cp4(e + tid * 16 + 12, s + 4 * (e16 >> 2), true);
            }
            cp16h(e + kScalesA + (tid >> 2) * 32 + ((tid >> 1) & 1) * (kSumBN * 16) + (tid & 1) * 16,
                  ((tid & 2) ? b1 - 32 : b0) + K + kg * 32, (tid & 2) ? ok1 : ok0, l2_normal());
        }
        bar_copies(full + 8 * i);
    };

    // Which weight pieces (16 bytes: row g' of an m16 tile and row g' + 8, a quarter of the step) lane (g, t) puts into its row g of
    // the mi-th product: any row can stand in any row of a product, so a lane takes pieces whose outputs lie side by side where
    // they go: g' = 4 (g % 2) + mi of one m16 tile.
    // Down: tile g / 2 of the warp's 4; the outputs g' = 4 (g % 2) .. + 3 are one 64-bit word of the slab, those 8 further another.
    // Gate+up (row g' = gate, g' + 8 = up of a unit): tile 8 (wm / 2) + 4 (g / 4) + 2 (wm % 2) + g / 2 % 2 of the job: units of
    // one half word, the 4 lanes g / 4 hold one block of 16.
    const int tl0 = DOWN ? 4 * wm + (g >> 1) : 8 * (wm >> 1) + 4 * (g >> 2) + 2 * (wm & 1) + ((g >> 1) & 1);
    const int gp0 = 4 * (g & 1);
    auto off_a = [](int mi) { return mi * 64; };
    auto off_s = [](int mi) { return mi * 32; };
    const uint8_t* la = sm + tl0 * 512 + (gp0 * 4 + t) * 16;
    const uint8_t* ls = sm + kOffScales + tl0 * 256 + gp0 * 32;
    const uint8_t* lb = sm + kCodesA + (wn * 64 + g) * 64 + t * 16;
    const uint8_t* lr = sm + kOffScales + kScalesA + (wn * 64 + g) * 32;
    const uint32_t sel = (t & 1) ? 0x7362u : 0x5140u, hsel0 = (t & 1) * 0x1111u, hsel1 = hsel0 + 0x2222u;

    float cur[kM16][kN8][4];
    {
        const int b = static_cast<int>(blockIdx.x);
        const uint4 T = job_at(b);
        if (tid == 0) jobs[0] = T, jobs[1] = job_at(G + b);
        ask(T, 0), ask_end(T, 0);
        int pair[2] = {};
        if constexpr (!DOWN) {
            const int last = static_cast<int>(T.x + T.y) - 1;
            pair[0] = p.spair[min(static_cast<int>(T.x) + (tid >> 2), last)];
            pair[1] = p.spair[min(static_cast<int>(T.x + T.z) + (tid >> 2), last)];
        }
        set_source(T, p.sc5 ? sc5::ld4(p.scales + static_cast<size_t>(T.w + (tid >> 4)) * SCALES) : 0u, pair[0], pair[1]);
    }
    __syncthreads();   // the barriers are set up
    sfor<3>([&](auto ii) { copies(ii, 0); });
    if (lane == 0) bar_arrive(left + 24);   // slot 3 is free
    for (int j = 0;; ++j) {   // the j-th job of this CTA
        const bool more = jobs[(j + 1) & 3].y != 0;
        int claimed = 0;   // the job after the next one
        if (more) {
            ask(jobs[(j + 1) & 3], j + 1);
            if (tid == 0) claimed = 2 * G + atomicAdd(p.next, 1);
        }
        // the warp's columns: the first one and how many
        auto columns = [&](const uint4& T) {
            return wn ? make_int2(T.z, max(static_cast<int>(T.y - T.z), 0)) : make_int2(0, min(T.y, T.z));
        };
        const int na = (columns(jobs[j & 3]).y + 7) >> 3;   // the warp's n8 tiles
#pragma unroll
        for (int mi = 0; mi < kM16; ++mi)
#pragma unroll
            for (int ni = 0; ni < kN8; ++ni) cur[mi][ni][0] = cur[mi][ni][1] = cur[mi][ni][2] = cur[mi][ni][3] = 0.f;

        auto leave = [&](int slot) {
            __syncwarp();
            if (lane == 0) bar_arrive(left + 8 * slot);
        };
        // At step i of group kg: the slot of the step before gets that step of the next group; in the last one, of the next job
        auto refill = [&](auto ii, int kg, auto last) {
            constexpr int i = decltype(ii)::value, s = (i + 3) & 3;
            constexpr bool LAST = decltype(last)::value;
            if constexpr (LAST && i == 0)
                if (tid == 0 && more) {
                    *reinterpret_cast<int*>(sm + kOffClaim + 16) = claimed;
                    tilecore::cp16(sb + kOffClaim, p.qt + claimed / per, claimed < J);
                }
            if constexpr (LAST && i > 0)
                if (!more) return;
            bar_wait(left + 8 * s, kg & 1);
            if constexpr (LAST && i == 1) {
                const uint4 T = jobs[(j + 1) & 3];
                const int* pair = reinterpret_cast<const int*>(sm + kOffTable + 1024 + (~j & 1) * 512) + (tid >> 2);
                set_source(T, *reinterpret_cast<const uint32_t*>(sm + kOffHead + (~j & 1) * 64 + (tid >> 4) * 4), DOWN ? 0 : pair[0],
                           DOWN ? 0 : pair[min(T.z, 64u)]);
                ask_end(T, j + 1);
            }
            copies(std::integral_constant<int, s>{}, i == 0 ? kg : LAST ? 0 : kg + 1);
        };
        // The K loop of NN n8 tiles; ESC: some lanes' m16 tiles have raw scales (raw: this one's)
        auto run = [&](auto nn, auto esc, bool raw) {
            constexpr int NN = decltype(nn)::value;
            constexpr bool ESC = decltype(esc)::value;
            uint32_t A[kM16][4], A2[kM16][4], S[kM16][4], S2[kM16][4];   // this step's fragments and those of the next one
            uint4 B[NN], B2;
            uint2 Q[NN], Q2;
            auto load_a = [&](int slot, uint32_t (&a)[kM16][4]) {
#pragma unroll
                for (int mi = 0; mi < kM16; ++mi) {
                    const uint4 v = *reinterpret_cast<const uint4*>(la + slot * kSlot + off_a(mi));
                    a[mi][0] = v.x, a[mi][1] = v.y, a[mi][2] = v.z, a[mi][3] = v.w;
                }
            };
            auto load_b = [&](int ni, int slot, int kg, uint4& b, uint2& q) {   // both terms' codes and scales
                b = *reinterpret_cast<const uint4*>(lb + slot * kSlot + ni * 512);
                q = *reinterpret_cast<const uint2*>(lr + (kg & 1) * kScales + ni * 256 + slot * 8);
            };
            auto load_s = [&](int kg, uint32_t (&s)[kM16][4]) {   // the scale words of 4 steps (sc5.h expand_entry, two rows at once)
#pragma unroll
                for (int mi = 0; mi < kM16; ++mi) {
                    const uint8_t* l = ls + (kg & 1) * kScales + off_s(mi);
                    const uint4 a = *reinterpret_cast<const uint4*>(l), c = *reinterpret_cast<const uint4*>(l + 16);
                    const uint32_t x = __byte_perm(a.x, c.x, sel), y = __byte_perm(a.y, c.y, sel), z0 = __byte_perm(a.z, c.z, sel);
                    const uint32_t z = z0 >> (4 * (kg & 1)), b = __byte_perm(a.w, 0u, (mi & 1) ? hsel1 : hsel0);
                    s[mi][0] = b + ((x & 0x0F0F0F0Fu) | ((z << 4) & 0x10101010u));
                    s[mi][1] = b + (((x >> 4) & 0x0F0F0F0Fu) | ((z << 3) & 0x10101010u));
                    s[mi][2] = b + ((y & 0x0F0F0F0Fu) | ((z << 2) & 0x10101010u));
                    s[mi][3] = b + (((y >> 4) & 0x0F0F0F0Fu) | ((z << 1) & 0x10101010u));
                    if constexpr (ESC) {
                        const uint32_t w3 = __byte_perm(a.w, c.w, sel);
                        s[mi][0] = raw ? x : s[mi][0], s[mi][1] = raw ? y : s[mi][1];
                        s[mi][2] = raw ? z0 : s[mi][2], s[mi][3] = raw ? w3 : s[mi][3];
                    }
                }
            };
            // Step i of group kg. Behind the loads of a fragment stand the 8 products of the n8 tile before it
            auto step = [&](auto ii, int kg, auto last, auto more_steps) {
                constexpr int i = decltype(ii)::value, n = (i + 1) & 3;
                constexpr bool NEXT = decltype(more_steps)::value;
                sfor<NN>([&](auto kk) {
                    constexpr int ni = decltype(kk)::value;
                    if constexpr (ni + 1 < NN) {
                        load_b(ni + 1, i, kg, B[ni + 1], Q[ni + 1]);
                        if constexpr (ni + 2 == NN) leave(i);
                    } else if constexpr (NEXT) {
                        const int k2 = i == 3 ? kg + 1 : kg;
                        bar_wait(full + 8 * n, k2 & 1);
                        load_a(n, A2), load_b(0, n, k2, B2, Q2);
                        if constexpr (i == 3) load_s(k2, S2);
                        if constexpr (NN == 1) leave(n);
                    }
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) mma_fp4(cur[mi][ni], A[mi], B[ni].x, B[ni].y, S[mi][i], Q[ni].x);
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) mma_fp4(cur[mi][ni], A[mi], B[ni].z, B[ni].w, S[mi][i], Q[ni].y);
                    if constexpr (ni == (NN > 1 ? 1 : 0)) refill(ii, kg, last);
                });
                if constexpr (NEXT) {
                    B[0] = B2, Q[0] = Q2;
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi)
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            A[mi][q] = A2[mi][q];
                            if constexpr (i == 3) S[mi][q] = S2[mi][q];
                        }
                }
            };
            load_a(0, A), load_s(0, S), load_b(0, 0, 0, B[0], Q[0]);
            if constexpr (NN == 1) leave(0);
#pragma unroll 1
            for (int kg = 0; kg < GROUPS - 1; ++kg) sfor<4>([&](auto ii) { step(ii, kg, no, yes); });
            sfor<3>([&](auto ii) { step(ii, GROUPS - 1, yes, yes); });
            step(std::integral_constant<int, 3>{}, GROUPS - 1, yes, no);
        };
        bar_wait(full, 0);
        if (na > 0) {
            const uint32_t* head = reinterpret_cast<const uint32_t*>(sm + kOffHead + (j & 1) * 64) + tl0;
            const bool raw = !p.sc5 || (head[0] & sc5::kEsc) != 0;
            if (__ballot_sync(0xffffffffu, raw)) run(std::integral_constant<int, kN8>{}, yes, raw);
            else sfor<kN8>([&](auto k) {
                if (na == decltype(k)::value + 1) run(std::integral_constant<int, decltype(k)::value + 1>{}, no, false);
            });
        } else {   // no column of its own: the warp's part of the copies
            auto idle = [&](int kg, auto last) {
                sfor<4>([&](auto ii) {
                    constexpr int i = decltype(ii)::value;
                    if (kg + i > 0) bar_wait(full + 8 * i, kg & 1);
                    leave(i);
                    refill(ii, kg, last);
                });
            };
#pragma unroll 1
            for (int kg = 0; kg < GROUPS - 1; ++kg) idle(kg, no);
            idle(GROUPS - 1, yes);
        }
        if (tid == 0 && more) {
            const int c = *reinterpret_cast<const int*>(sm + kOffClaim + 16);
            jobs[(j + 2) & 3] = c < J ? job_of(*reinterpret_cast<const uint4*>(sm + kOffClaim), c) : make_uint4(0u, 0u, 0u, 0u);
            bar_arrive(next);
        }

        // The outputs of NE n8 tiles: straight-line code, so half of them where the job has no more
        auto store = [&](auto ne) {
            constexpr int NE = decltype(ne)::value;
            const int tid = tid_anew();
            const int lane = tid & 31, g = lane >> 2, t = lane & 3, wm = (tid >> 5) % kWarpsM;
            const uint4 T = jobs[j & 3];
            const int2 mine = columns(T);
            const int c0 = mine.x + 2 * t, cend = mine.x + mine.y, m16 = T.w % TILES - (DOWN ? 8 * p.m0 : 0);   // m16: in the pass
            const float sc = __fmul_rn(*reinterpret_cast<const float*>(sm + kOffScale2 + (j & 1) * 4), DOWN ? p.sh : p.sx);
            if constexpr (!DOWN) {
                // h = f16(silu(c g) (c u)) as two NVFP4 terms. A lane holds 4 units of a half word, the 4 lanes g / 4 a block.
                float v[NE][2][4];
#pragma unroll
                for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                    for (int q = 0; q < 2; ++q)
#pragma unroll
                        for (int mi = 0; mi < kM16; ++mi)
                            v[ni][q][mi] = h16r(k4x2::silu_fast(__fmul_rn(sc, cur[mi][ni][q])) * __fmul_rn(sc, cur[mi][ni][q + 2]));
                const float2* tab = reinterpret_cast<const float2*>(sm + kOffTable);
                uint32_t nib[NE][2], kbs[NE];
#pragma unroll
                for (int term = 0; term < 2; ++term) {
                    float a[NE][2];
#pragma unroll
                    for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                        for (int q = 0; q < 2; ++q)
                            a[ni][q] = fmaxf(fmaxf(fabsf(v[ni][q][0]), fabsf(v[ni][q][1])), fmaxf(fabsf(v[ni][q][2]), fabsf(v[ni][q][3])));
#pragma unroll
                    for (int o = 4; o <= 8; o <<= 1)
#pragma unroll
                        for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                            for (int q = 0; q < 2; ++q) a[ni][q] = fmaxf(a[ni][q], __shfl_xor_sync(0xffffffffu, a[ni][q], o));
                    if (term == 0) {
                        // The pairs' sizes: the squares of the blocks' largest values, added as whole numbers and rounded up, so that a
                        // pair has the same size in every chunk. The 4 lanes of a block share its columns, the warp's two blocks a share.
                        float b[2 * NE];
#pragma unroll
                        for (int k = 0; k < 2 * NE; ++k) b[k] = a[k >> 1][k & 1];
#pragma unroll
                        for (int k = 0; k < NE; ++k) b[k] = (g & 2) ? b[k + NE] : b[k];
#pragma unroll
                        for (int k = 0; k < NE / 2; ++k) b[k] = (g & 1) ? b[k + NE / 2] : b[k], b[k] = __fmul_rn(b[k], b[k]);
                        const bool up = g >= 4;
                        const int k0 = (g & 3) * (NE / 2) + (up ? NE / 4 : 0);
#pragma unroll
                        for (int k = 0; k < NE / 4; ++k) {
                            const float give = up ? b[k] : b[k + NE / 4], keep = up ? b[k + NE / 4] : b[k];
                            const float part = __fmul_rn(keep + __shfl_xor_sync(0xffffffffu, give, 16), p.rh2);
                            const int c = c0 + ((k0 + k) >> 1) * 8 + ((k0 + k) & 1);
                            add32_if(p.size + T.x + c, min(__float2uint_ru(part), (1u << 28) - 1), c < cend);
                        }
                    }
#pragma unroll
                    for (int ni = 0; ni < NE; ++ni) {
                        const uint32_t kb = k4x2::e4m3x2_from_f32(__fmul_rn(a[ni][0], p.r6h), __fmul_rn(a[ni][1], p.r6h));
                        kbs[ni] = term == 0 ? kb : kbs[ni] | kb << 16;
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const float2 u = tab[(kb >> (8 * q)) & 0x7fu];
                            const uint32_t c = e2m1x4(__fmul_rn(v[ni][q][0], u.y), __fmul_rn(v[ni][q][1], u.y),
                                                      __fmul_rn(v[ni][q][2], u.y), __fmul_rn(v[ni][q][3], u.y));
                            nib[ni][q] = term == 0 ? c : nib[ni][q] | c << 16;
                            if (term == 0) k4_residual(c, u.x, v[ni][q][0], v[ni][q][1]), k4_residual(c >> 8, u.x, v[ni][q][2], v[ni][q][3]);
                        }
                    }
                }
                // even g stores term 0's word (its own half and lane g + 1's), odd g term 1's
                const uint32_t half = (g & 1) ? 0x3276u : 0x5410u;
                const int st = m16 / 8 + (wm >> 1), blk = 2 * (g >> 2) + (wm & 1);
                uint8_t* h = p.hq + static_cast<size_t>(T.x + c0) * kA4H;
                uint8_t* hw = h + st * 64 + (2 * (wm & 1) + ((g >> 1) & 1)) * 16 + (g & 1) * 8 + (g >> 2) * 4;
                uint8_t* hs = h + (g & 1) * kA4H + kMoeInner + st * 8 + 4 * ((g >> 1) & 1) + blk;
#pragma unroll
                for (int ni = 0; ni < NE; ++ni) {
#pragma unroll
                    for (int q = 0; q < 2; ++q)
                        st32_if(hw + (ni * 8 + q) * kA4H, __byte_perm(nib[ni][q], __shfl_xor_sync(0xffffffffu, nib[ni][q], 4), half),
                                c0 + ni * 8 + q < cend);
                    st8_if(hs + ni * 8 * kA4H, kbs[ni] >> (8 * (g & 3)), c0 + ni * 8 + (g & 1) < cend);
                }
            } else {
                // x -> 2 half (1/2 + x w / (2 half step)), rounded to a whole number by the sum with 1.5 2^23: the low 16 bits of that
                // float are the number. A lane holds two words of 4 outputs, both of one m16 tile. It gives one of them to the lane with
                // the same rows of the neighbour tile for one of that tile's: so an addition of the warp fills whole sectors of 32
                // bytes, one tile's in the first and the other's in the second, and the cache takes them in half the time.
                const SumSlot* tw = reinterpret_cast<const SumSlot*>(sm + kOffTable + (j & 1) * 1024) + c0;
                const int tl0 = 4 * wm + (g >> 1), gp0 = 4 * (g & 1);
                const bool odd = (tl0 & 1) != 0;
                uint16_t* o0 = p.slab + 16 * (m16 + (tl0 & ~1)) + gp0 + (odd ? 8 : 0);
#pragma unroll
                for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const bool ok = c0 + ni * 8 + q < cend;
                        const SumSlot ts = tw[ni * 8 + q];
                        const float f = __fmul_rn(ts.w, sc), wide = static_cast<float>(ts.tok >> 16);
                        uint16_t* o = o0 + static_cast<size_t>(ok ? ts.tok & 0xffffu : 0u) * static_cast<uint32_t>(p.gw);
                        auto word = [&](float x) { return __float_as_uint(__fmaf_rn(fma_sat(x, f, 0.5f), wide, 12582912.f)); };
                        uint32_t lo[2], hi[2];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            lo[h] = __byte_perm(word(cur[0][ni][q + 2 * h]), word(cur[1][ni][q + 2 * h]), 0x5410);
                            hi[h] = __byte_perm(word(cur[2][ni][q + 2 * h]), word(cur[3][ni][q + 2 * h]), 0x5410);
                        }
                        const uint32_t l = __shfl_xor_sync(0xffffffffu, odd ? lo[0] : lo[1], 8);
                        const uint32_t h = __shfl_xor_sync(0xffffffffu, odd ? hi[0] : hi[1], 8);
                        add64_if(o, odd ? l : lo[0], odd ? h : hi[0], keep, ok);
                        add64_if(o + 16, odd ? lo[1] : l, odd ? hi[1] : h, keep, ok);
                    }
            }
        };
        if (na > kN8 / 2) store(std::integral_constant<int, kN8>{});
        else if (na > 0) store(std::integral_constant<int, kN8 / 2>{});
        if (!more) break;
        bar_wait(next, j & 1);
    }
}

}  // namespace a8
