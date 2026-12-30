// moe_sum.cuh - part of moe.cu (included inside its anonymous namespace): the k4x2 routed experts of a prompt chunk summed
// in the L2 cache (MoeLayer::ysum), so that their outputs y never go to memory. The chunk's tokens run in parts, the
// outputs of a part in passes; a pass is one launch of the experts' down jobs, which add w y of every (token, expert) pair
// as whole numbers in 16 bits (a8::SumSlot) into a slab that fits the cache, and the shared down of the same outputs, which adds
// the slab's sums.
#pragma once

#include "kern/moe/moe_sum_experts.cuh"

constexpr int kSumSlab = 4 << 20;      // most words of the slab: 8 MiB, a third of the L2 (beside it pass h and the weights)
constexpr int kSumPartRows = 8192;     // tokens of a part. Every part reads the down weights again and every pass its part's h:
                                       // fewer tokens a part cost more of the former, more tokens (narrower passes) of the latter

// The slab, and the counters and sizes behind cnt, to zero.
__global__ void __launch_bounds__(256) s_clear_kernel(int4* slab, int n16, int* cnt, int ncnt) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int tid = blockIdx.x * 256 + threadIdx.x;
    for (int i = tid; i < ncnt; i += gridDim.x * 256) cnt[i] = 0;
    for (int i = tid; i < n16; i += gridDim.x * 256) slab[i] = make_int4(0, 0, 0, 0);
}

// One CTA, thread e = expert: its slots (experts ascending, the parts of the tokens one after the other inside), its gate+up
// tiles over all of them (qt) and its down tiles per part (qd, cap of them a part).
__global__ void __launch_bounds__(256) s_plan_kernel(const int* cnt, int* cur, int parts, ExpertTile* qt, int* nq, ExpertTile* qd,
                                                     int* nqd, int cap) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    constexpr int BN = a8::kSumBN;
    __shared__ int sc[256];
    const int e = threadIdx.x;
    auto before = [&](int v) {   // the sum of v over the experts before e; over all of them in sc[255] (Hillis-Steele)
        sc[e] = v;
        __syncthreads();
        for (int o = 1; o < 256; o <<= 1) {
            const int a = e >= o ? sc[e - o] : 0;
            __syncthreads();
            sc[e] += a;
            __syncthreads();
        }
        return sc[e] - v;
    };
    int c = 0;
    for (int t = 0; t < parts; ++t) c += cnt[t * kMoeExperts + e];
    int base = before(c);
    __syncthreads();
    const int tiles = (c + BN - 1) / BN, q0 = before(tiles);
    if (e == 255) *nq = sc[255];
    for (int k = 0; k < tiles; ++k) qt[q0 + k] = {e, k * BN, c, base};
    for (int t = 0; t < parts; ++t) {
        const int ct = cnt[t * kMoeExperts + e], nt = (ct + BN - 1) / BN;
        __syncthreads();
        const int d0 = before(nt);
        if (e == 255) nqd[t] = sc[255];
        for (int k = 0; k < nt; ++k) qd[t * cap + d0 + k] = {e, k * BN, ct, base};
        cur[t * kMoeExperts + e] = base;
        base += ct;
    }
}

// Every pair gets a slot inside its expert's range of its part.
__global__ void __launch_bounds__(256) s_scatter_kernel(const int* idx, int ncap, const int* n_live, int T, int* cur, int* spair,
                                                        int* slot) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap, p = blockIdx.x * 256 + threadIdx.x;
    if (p >= n * kMoeTopK) return;
    const int s = atomicAdd(cur + (p >> 3) / T * kMoeExperts + idx[p], 1);
    spair[s] = p, slot[p] = s;
}

// Once every pair's h is there: the tokens' steps, and what the down jobs need of a pair (a8::SumSlot). The sizes are added in the
// order of the ranks: a token's step is the same in every chunk.
__global__ void __launch_bounds__(256) s_step_kernel(const int* idx, const float* wts, const int* slot, const uint32_t* size,
                                                     const float* dn_len, float sh, int ncap, const int* n_live, int T, a8::SumSlot* tw,
                                                     a8::SumStep* step) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap, t = blockIdx.x * 256 + threadIdx.x;
    if (t >= n) return;
    int s[kMoeTopK];
    float w[kMoeTopK], b[kMoeTopK], sum = 0.f;
    for (int r = 0; r < kMoeTopK; ++r) {
        const int p = t * kMoeTopK + r;
        s[r] = slot[p], w[r] = wts[p];
        b[r] = w[r] * (sqrtf(static_cast<float>(size[s[r]])) * sh * dn_len[idx[p]]);
        sum += b[r];
    }
    sum = fmaxf(sum, 1e-30f);   // a token whose h are all 0
    const float u = sum * (a8::kSumRoom / a8::kSumShare);
    int zero = 0;
    for (int r = 0; r < kMoeTopK; ++r) {
        const int half = max(static_cast<int>(b[r] / sum * a8::kSumShare), 1);
        zero += half;
        tw[s[r]] = {static_cast<uint32_t>(t % T) | static_cast<uint32_t>(half) << 17, w[r] / (u * static_cast<float>(2 * half))};
    }
    step[t] = {u, static_cast<float>(zero)};
}

// moe_down_lengths: CTA e, expert e: a warp takes every 8th m16 tile, a lane the quarter of its rows g and g + 8 that a product's
// lane (g, t) holds
__global__ void __launch_bounds__(256) s_length_kernel(const uint8_t* codes, const uint8_t* scales, const uint8_t* raw, bool coded,
                                                       const float* scale2, float* out) {
    constexpr int K = kMoeInner, TILES = kMoeHidden / 16;
    __shared__ float top[8];
    const int e = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    // the squares of 8 codes under one block scale
    auto squares = [](uint32_t c, uint32_t scale) {
        float a = 0.f;
        for (int i = 0; i < 8; ++i, c >>= 4) {
            const uint32_t m = c & 7u;   // E2M1: 0, .5, 1, 1.5, 2, 3, 4, 6
            const float v = m < 4 ? 0.5f * m : m == 7 ? 6.f : static_cast<float>(m - 2);
            a += v * v;
        }
        const float s = __half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(scale & 0xffu) & 0xffffu)));
        return a * (s * s);
    };
    float most = 0.f;
    for (int i = w; i < TILES; i += 8) {
        const size_t tile = static_cast<size_t>(e) * TILES + i;
        float a = 0.f, b = 0.f;
        for (int q = 0; q < K / 256; ++q) {
            uint4 s;
            if (coded) {
                const uint4 c = sc5::load(scales + tile * sc5::tile_bytes(K), K, q, g, t);
                s = sc5::escaped(c) ? *reinterpret_cast<const uint4*>(sc5::raw(raw, c, K, q, g, t)) : sc5::expand(c);
            } else {
                s = *reinterpret_cast<const uint4*>(scales + tile * K + q * 256 + (2 * g + (t >> 1)) * 16);
            }
            const uint32_t sw[4] = {s.x, s.y, s.z, s.w};
            for (int j = 0; j < 4; ++j) {
                const uint4 c = *reinterpret_cast<const uint4*>(codes + tile * (K * 8) + (4 * q + j) * 512 + lane * 16);
                a += squares(c.x, sw[j]) + squares(c.z, sw[j] >> 8), b += squares(c.y, sw[j] >> 16) + squares(c.w, sw[j] >> 24);
            }
        }
        for (int o = 1; o <= 2; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o), b += __shfl_xor_sync(0xffffffffu, b, o);
        most = fmaxf(most, fmaxf(a, b));
    }
    for (int o = 4; o <= 16; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    if (lane == 0) top[w] = most;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int i = 0; i < 8; ++i) most = fmaxf(most, top[i]);
    out[e] = sqrtf(most) * scale2[e];
}

// The shared expert's down of the outputs 128 m0 .. for the tokens t0 .. t0 + n - 1, plus their finished sums from the slab,
// whose words it clears for the next pass. O: the outputs as f32, or (uint16_t) rounded once to bf16.
template <int FMT, class O>
struct SharedSumT : DenseJobs {
    const uint8_t* w;
    const float* scale;   // as SharedGuT
    const uint16_t* hs;
    const float* lg;
    uint16_t* slab;
    const a8::SumStep* step;   // by the token of the chunk
    int gw, m0, t0;
    O* out;
    int ldo;
    const uint8_t* s = nullptr;   // NVFP4
    float scale2 = 1.f;
    __device__ int jobs() {
        n = n_live ? max(min(*n_live - t0, n), 0) : n;
        n_live = nullptr;
        return DenseJobs::jobs();
    }
    __device__ Job job(int i) const {
        Job j = DenseJobs::job(i);
        j.m16_0 += 8 * m0;
        return j;
    }
    __device__ bool m16_valid(const Job&, int m16) const { return m16 < 128; }
    __device__ TileRef tile(const Job&, int m16) const { return shared_tile<FMT>(w, s, kMoeHidden, kMoeInner, m16); }
    __device__ const uint16_t* xrow(const Job&, int c) const { return c < n ? hs + static_cast<size_t>(t0 + c) * kMoeInner : nullptr; }
    static constexpr bool kTileOut = true;
    template <class G>
    __device__ __forceinline__ void tile_out(const Job& j, int wm, int wn, int g, int t, const float (&cur)[G::kMI][G::kNI][4]) const {
        // every load first (the row scales too: behind a store they would be loaded again for every value), then the CTA clears its
        // part of the slab, then the outputs
        uint16_t v[G::kMI][G::kNI][4];
        const uint64_t keep = a8::l2_last(), away = a8::l2_first();   // the slab stays, the outputs leave
        auto ld = [&](const uint16_t* a) {
            uint16_t r;
            asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(r) : "l"(a), "l"(keep));
            return r;
        };
        float z[G::kNI][2];
        a8::SumStep u[G::kNI][2];
        const int c0 = j.n0 + wn * G::kNI * 8 + 2 * t, r0 = 16 * (j.m16_0 - 8 * m0 + wm * G::kMI) + g;
        float sc[G::kMI][2];
#pragma unroll
        for (int mi = 0; mi < G::kMI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) sc[mi][h] = FMT != kNVFP4 && scale ? scale[128 * m0 + r0 + 16 * mi + 8 * h] : 1.f;
#pragma unroll
        for (int ni = 0; ni < G::kNI; ++ni)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int c = min(c0 + ni * 8 + q, n - 1);
                z[ni][q] = lg[static_cast<size_t>(t0 + c) * kMoeLogitsLd + kMoeExperts], u[ni][q] = step[t0 + c];
                const uint16_t* a = slab + static_cast<size_t>(c) * gw + r0;
#pragma unroll
                for (int mi = 0; mi < G::kMI; ++mi) v[mi][ni][q] = ld(a + 16 * mi), v[mi][ni][q + 2] = ld(a + 16 * mi + 8);
            }
        __syncthreads();
        for (int i = threadIdx.x; i < G::BN * (G::BM / 8); i += blockDim.x) {
            const int c = j.n0 + i / (G::BM / 8);
            if (c < n)
                asm volatile("st.global.L2::cache_hint.v4.s32 [%0], {%1, %1, %1, %1}, %2;" ::"l"(slab + static_cast<size_t>(c) * gw + 16 * (j.m16_0 - 8 * m0) + 8 * (i % (G::BM / 8))),
                             "r"(0), "l"(keep) : "memory");
        }
#pragma unroll
        for (int ni = 0; ni < G::kNI; ++ni)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int c = c0 + ni * 8 + q;
                if (sizeof(O) == 4 && c >= n) continue;   // (bf16: every lane of the warp takes part in the exchange of rows)
                const float gate = sigmoid(z[ni][q]);
                O* o = out + static_cast<size_t>(t0 + c) * ldo + 128 * m0 + r0;
#pragma unroll
                for (int mi = 0; mi < G::kMI; ++mi) {
                    float x[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        x[h] = cur[mi][ni][q + 2 * h];
                        if constexpr (FMT == kNVFP4) x[h] = scale2 * x[h];
                        else if (scale) x[h] *= sc[mi][h];
                        x[h] = __fmaf_rn(gate, x[h], __fmul_rn(static_cast<float>(v[mi][ni][q + 2 * h]) - u[ni][q].zero, u[ni][q].step));
                    }
                    if constexpr (sizeof(O) == 2) {
                        const uint32_t p = bf16_pair(g, x[0], x[1]);
                        if (c < n) asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" ::"l"(o + 16 * mi - g + pair_row(g)), "r"(p), "l"(away) : "memory");
                    } else {
                        asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(o + 16 * mi), "f"(x[0]), "l"(away) : "memory");
                        asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(o + 16 * mi + 8), "f"(x[1]), "l"(away) : "memory");
                    }
                }
            }
    }
};

// The parts and passes of a chunk, and where their plan and the slab lie: in y, which this form does not need.
struct SumPlan {
    int T, parts, gw, cap;   // rows of a part, parts, outputs of a pass, tiles of a part at most
    uint16_t* slab;          // [T][gw]
    int* cnt;                // [parts][256] pairs per expert, then
    int* next;               // [1 + parts * passes] the jobs that each launch of the experts has claimed, then
    uint32_t* size;          // [ncap * 8] a8::SumParams
    int ncnt;                // all three
    int* cur;                // [parts][256] the scatter's cursors
    int* slot;               // [ncap * 8] pair -> slot
    a8::SumSlot* tw;         // [ncap * 8]
    a8::SumStep* step;       // [ncap]
    ExpertTile* qd;          // [parts][cap]
    int* nqd;                // [parts]
    size_t slab_words;
    bool ok;
};
SumPlan sum_plan(int ncap, const MoePromptScratch& s) {
    SumPlan q{};
    q.T = std::min(ncap, kSumPartRows);
    q.parts = (ncap + q.T - 1) / q.T;
    q.gw = kMoeHidden;
    while (q.gw > a8::kSumBM && static_cast<long long>(q.T) * q.gw > kSumSlab) q.gw /= 2;
    q.cap = q.T * kMoeTopK / a8::kSumBN + kMoeExperts;
    uint8_t* b = reinterpret_cast<uint8_t*>(s.y);
    auto take = [&](size_t bytes) {
        uint8_t* p = b;
        b += align256(bytes);
        return p;
    };
    q.slab_words = static_cast<size_t>(q.T) * q.gw;
    q.slab = reinterpret_cast<uint16_t*>(take(q.slab_words * 2));
    const int launches = 1 + q.parts * (kMoeHidden / q.gw);
    q.ncnt = q.parts * kMoeExperts + launches + ncap * kMoeTopK;
    q.cnt = reinterpret_cast<int*>(take(static_cast<size_t>(q.ncnt) * 4)), q.next = q.cnt + q.parts * kMoeExperts;
    q.size = reinterpret_cast<uint32_t*>(q.next + launches);
    q.cur = reinterpret_cast<int*>(take(static_cast<size_t>(q.parts) * kMoeExperts * 4));
    q.slot = reinterpret_cast<int*>(take(static_cast<size_t>(ncap) * kMoeTopK * 4));
    q.tw = reinterpret_cast<a8::SumSlot*>(take(static_cast<size_t>(ncap) * kMoeTopK * sizeof(a8::SumSlot)));
    q.step = reinterpret_cast<a8::SumStep*>(take(static_cast<size_t>(ncap) * sizeof(a8::SumStep)));
    q.qd = reinterpret_cast<ExpertTile*>(take(static_cast<size_t>(q.parts) * q.cap * sizeof(ExpertTile)));
    q.nqd = reinterpret_cast<int*>(take(static_cast<size_t>(q.parts) * 4));
    q.ok = b <= reinterpret_cast<uint8_t*>(s.y) + static_cast<size_t>(s.nmax) * kMoeTopK * kMoeHidden * 2;
    return q;
}

// Before the routing, which counts into cnt.
cudaError_t sum_clear(const SumPlan& q, cudaStream_t st, bool pdl) {
    return launch(s_clear_kernel, kSMs * 2, 256, 0, st, pdl, reinterpret_cast<int4*>(q.slab), static_cast<int>(q.slab_words / 8), q.cnt,
                  q.ncnt);
}

// Everything behind the routing: slots and tiles, x's k4x2 rows, the experts' gate+up, the tokens' steps, then per pass the down
// jobs and the shared down. join: called before the first kernel that reads s.hs.
template <class O, class Join>
cudaError_t sum_passes(const MoeLayer& L, const SumPlan& q, const uint16_t* xh, int ld16, O* out, int ldo, int ncap,
                       const int* n_live, const MoePromptScratch& s, cudaStream_t st, bool pdl, Join&& join) {
    if (!(L.sx > 0.f) || !(L.sh > 0.f) || !L.dn_len) return cudaErrorInvalidValue;
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    const int P = ncap * kMoeTopK;
    cudaError_t e;
    if ((e = launch(s_plan_kernel, 1, 256, 0, st, pdl, static_cast<const int*>(q.cnt), q.cur, q.parts, static_cast<ExpertTile*>(s.qt), s.nq, q.qd, q.nqd, q.cap)) != cudaSuccess) return e;
    if ((e = launch(s_scatter_kernel, (P + 255) / 256, 256, 0, st, pdl, static_cast<const int*>(s.idx), ncap, n_live, q.T, q.cur, s.spair,
                    q.slot)) != cudaSuccess) return e;
    if (!L.x4_ready && (e = moe_a4_rows(xh, ld16, ncap, n_live, L.sx, s.xq, st, pdl)) != cudaSuccess) return e;
    a8::SumParams p{};
    p.sc5 = L.sc5 != 0, p.xq = s.xq, p.spair = s.spair, p.hq = reinterpret_cast<uint8_t*>(s.h);
    p.size = q.size, p.tw = q.tw, p.slab = q.slab, p.gw = q.gw, p.ms = q.gw / 128;
    p.sx = L.sx, p.sh = L.sh, p.r6h = k4x2::sixth(L.sh), p.rh2 = 1.f / (L.sh * L.sh), p.next = q.next;
    auto experts = [&](auto down) {
        constexpr bool DOWN = decltype(down)::value;
        auto* k = a8::sum_experts_kernel<DOWN>;
        static const cudaError_t fits = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, a8::ring::kBytes);
        if (fits != cudaSuccess) return fits;
        const cudaError_t r = launch(k, kSMs, a8::ring::kThreads, a8::ring::kBytes, st, pdl, p);
        ++p.next;
        return r;
    };
    const bool k8 = L.sh_gu8.w != nullptr, w4 = L.sh_gu4.w != nullptr;
    auto sum = [&](auto fmt, int t, int m0) {
        constexpr int FMT = decltype(fmt)::value;
        SharedSumT<FMT, O> d{};
        d.t0 = t * q.T, d.n = std::min(q.T, ncap - d.t0), d.n_live = n_live, d.bm16 = 4, d.mt = d.gm = q.gw / 64;
        const int grid = std::min(d.mt * ((d.n + kTileBN - 1) / kTileBN), kSMs);
        d.w = FMT == kInt8 ? L.sh_dn8.w : u8(L.sh_down), d.scale = k8 ? L.sh_dn8.scale : nullptr;
        if constexpr (FMT == kNVFP4) d.w = u8(L.sh_dn4.w), d.s = u8(L.sh_dn4.s), d.scale2 = L.sh_dn4.scale2;
        d.hs = s.hs, d.lg = s.logits, d.slab = q.slab, d.step = q.step, d.gw = q.gw, d.m0 = m0, d.out = out, d.ldo = ldo;
        return tilecore::launch<TileCfg<FMT, FMT == kNVFP4 ? 2 : 4>>(d, kMoeInner, grid, st, pdl);
    };
    p.codes = u8(L.gu_codes), p.scales = u8(L.gu_scales), p.raw = L.sc5 ? u8(L.gu_ovf) : p.scales, p.scale2 = L.gu_scale2;
    p.qt = static_cast<const ExpertTile*>(s.qt), p.nq = s.nq;
    if ((e = experts(std::false_type{})) != cudaSuccess) return e;   // gate+up
    if ((e = launch(s_step_kernel, (ncap + 255) / 256, 256, 0, st, pdl, static_cast<const int*>(s.idx), static_cast<const float*>(s.w),
                    static_cast<const int*>(q.slot), static_cast<const uint32_t*>(q.size), L.dn_len, L.sh, ncap, n_live, q.T, q.tw,
                    q.step)) != cudaSuccess) return e;
    p.codes = u8(L.dn_codes), p.scales = u8(L.dn_scales), p.raw = L.sc5 ? u8(L.dn_ovf) : p.scales, p.scale2 = L.dn_scale2;
    for (int t = 0; t < q.parts; ++t)
        for (p.m0 = 0; p.m0 < kMoeHidden / 128; p.m0 += p.ms) {
            p.qt = q.qd + static_cast<size_t>(t) * q.cap, p.nq = q.nqd + t;
            if ((e = experts(std::true_type{})) != cudaSuccess) return e;
            if (t + p.m0 == 0 && (e = join()) != cudaSuccess) return e;
            e = w4 ? sum(std::integral_constant<int, kNVFP4>{}, t, p.m0)
                : k8 ? sum(std::integral_constant<int, kInt8>{}, t, p.m0) : sum(std::integral_constant<int, kBF16>{}, t, p.m0);
            if (e != cudaSuccess) return e;
        }
    return cudaSuccess;
}
