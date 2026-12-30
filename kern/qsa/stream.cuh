// stream.cuh - what prompt() and its group keys (qsa.cu), the group selection of a prompt chunk (stream.cu) and their test
// share: the selection's words in L.hist, its sample, the places of the f16 group keys, the arithmetic of the scores.
#pragma once

#include "kern/qsa/attn.cuh"

namespace fp4::qsa {

constexpr int kStreamRows = 64;                                    // rows of a CTA
constexpr int kStreamCap = kStreamRows * (int)(kPromptHist - 4);   // the most rows of a chunk that StreamState has room for

// L.hist of prompt(), kPromptHist words, zeroed by prep
struct StreamState {
    uint32_t *norms, *done;   // [2] the largest B1, B2 of the chunk's groups, f32 bits | [rows / 64] slices that are through
    __host__ __device__ explicit StreamState(uint32_t* w) : norms(w), done(w + 4) {}
};

// The sample behind a row's start threshold: single groups, one of every 2^lg at a scattered place (a text's own period
// must not meet the sample's); the kth-largest of their codes is the threshold. Of the budget best about budget >> lg are
// in the sample, so with kth that far above it the threshold lies under the budget-th best but for one row in 10^7 or so
// (that row goes again).
struct Sample {
    int lg, kth;
};
__host__ __device__ __forceinline__ Sample sample_for(int groups) {
    return groups <= 32768 ? Sample{4, 64} : groups <= 65536 ? Sample{5, 44} : Sample{6, 28};
}
// The sample's k-th group of `groups` (the fewest a row of the CTA has), from the newest back
__host__ __device__ __forceinline__ int sample_group(int groups, int lg, uint32_t k) {
    return groups - 1 - (int)(k << lg) - (int)(k * 0x9E3779B1u >> (32 - lg));
}

// The f16 group keys of a chunk's sequences in L.kg16: room, the place of a sequence's first
__host__ __device__ __forceinline__ int kg16_cap(const Layer& L) { return L.kg16_groups > 0 ? L.kg16_groups : L.ld_scores; }
__device__ __forceinline__ int kg16_offset(const Layer& L, int state) {
    int off = 0;
    for (int i = 0; i < L.max_slots; ++i) {
        const Slot s = L.slots[i];
        if (s.nrows <= 0) continue;
        if (s.state == state) break;
        const int G = (s.pos0 + s.nrows) >> 2;
        if (G > L.budget) off += G;
    }
    return off;
}

// ---- f16 forms of the index queries and group keys, their product ------------------------------------------------
__device__ __forceinline__ uint32_t f16_bits(float x) {   // RN, f16 subnormals -> 0
    const uint32_t h = __half_as_ushort(__float2half_rn(x));
    return (h & 0x7c00u) ? h : 0u;
}
__device__ __forceinline__ float f16_val(uint32_t h) { return __half2float(__ushort_as_half((unsigned short)h)); }

// The exact score of one group by 8 lanes (c = lane & 7): score_kernel's chains (chain l = dims 4 l .. 4 l + 3, mul + 3
// FMA) and its butterfly's tree over them (level 1 adds chains l and l + 16, then distances 8, 4, 2, 1). Lane c holds the
// chains c + 8 m (m = 0..3) and builds levels 1 and 2 alone (m = 0, 2 and 1, 3 are the pairs at distance 16, then the two
// sums the pair at distance 8: each addition is one of the butterfly's, between the same two values, a + b == b + a);
// levels 3-5 are the butterfly's own xor steps 4, 2, 1 across the 8 lanes. Then ReLU, heads in order: the same bits as
// every other path (score_twin), in all 8 lanes. q(h, m), kk[m]: chain c + 8 m of the row's index query of head h, of the
// group's key.
template <class Q>
__device__ __forceinline__ float exact_8(const Q& q, const float4 (&kk)[4]) {
    float d[kIdxHeads];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        float v[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 x = q(h, m);
            float a = __fmul_rn(x.x, kk[m].x);
            a = __fmaf_rn(x.y, kk[m].y, a);
            a = __fmaf_rn(x.z, kk[m].z, a);
            v[m] = __fmaf_rn(x.w, kk[m].w, a);
        }
        d[h] = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) d[h] = __fadd_rn(d[h], __shfl_xor_sync(kFull, d[h], o));
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float x = d[h] > 0.f ? d[h] : 0.f;
        sc = h ? __fadd_rn(sc, x) : x;
    }
    return sc;
}

// Every selecting row's groups into L.sel, after kg16_kernel wrote the f16 keys and the state's norms.
cudaError_t select_stream(const Layer& L, int rows_cap, cudaStream_t s, bool pdl);
// The two kernels of Layer::sel8 in place of kg16_kernel and select_stream (stream8.cu).
cudaError_t group_keys8(const Layer& L, cudaStream_t s, bool pdl);
cudaError_t select_stream8(const Layer& L, int rows_cap, cudaStream_t s, bool pdl);

}   // namespace fp4::qsa
