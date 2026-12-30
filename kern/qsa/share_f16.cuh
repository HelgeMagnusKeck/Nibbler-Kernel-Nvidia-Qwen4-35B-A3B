// share_f16.cuh - share_kernel's attention in f16 instead of bf16 (Layer::kvf16; included by share.cu, whose lists and runs
// it uses). The division of the work is the same: warps 0..3 score a tile each, warps 4..7 add up 64 dims each, one chunk
// of 64 cells apart. What is different:
// - The stored codes become operands with half the instructions: a matrix load gives every lane the bytes of its operands,
//   two instructions make a pair of f16 values of a pair of codes (half.cuh). The cells keep their exact values: |k| < 49
//   and |v| < 222 for any input, by the model's weights, so their exponents e stay below 2. Only a head's v that are all
//   below 0.001 (e < -16) count as 0: of v's scales the ring has room for the upper byte.
// - q and P are rounded to 11 bits instead of 8.
// - f16 ends at 65504, so the weights are divided by what suits the layer, and rows it does not suit are done again (fits).
#pragma once

namespace f16 {

using half::as_half2, half::bits_of, half::pair_of, half::zero_of, half::code_pair, half::both, half::exp2_of, half::kSelLo, half::kSelHi;

// A piece of codes, 64 bytes of each of a tile's 16 cells (rows), is 1 KB in a slot of a warp's ring. A row's 64 bytes stay
// together there, in the half of a line of 128 bytes: a line that comes from the L2 for 64 bytes is written once, not once
// for each place they go to. Their four parts q of 16 bytes stand in an order that differs from row to row, so that a
// matrix load finds the same part of 8 rows in 8 different banks.
__device__ __forceinline__ uint32_t row_at(int r, int q) {
    return 128 * ((r & 1) + 2 * (r >> 2)) + 64 * (r >> 1 & 1) + 16 * (q ^ (r & 1) ^ (r >> 1 & 2));
}
// Both loads: lane l names row l & 15 of part l >> 4 (+ 2). It gets of the first part in a[0] row g (as stored: bytes
// 4 t .. 4 t + 3; ld_cols: byte g of the rows 4 t .. 4 t + 3), in a[1] row g + 8, and the same of the second in a[2], a[3].
__device__ __forceinline__ void ld_rows(uint32_t* a, uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(at) : "memory");
}
__device__ __forceinline__ void ld_cols(uint32_t* a, uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(at) : "memory");
}
// The copies: lane l has part l & 3 of cell l >> 2 & 1 of entry l >> 3, and in the second instruction the same of the cell
// after next, which lies kNext bytes further in the slot.
template <int kFrom, int kNext>
__device__ __forceinline__ void copy_piece(uint32_t to, const uint8_t* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1+%2], 16;" ::"r"(to), "l"(from), "n"(kFrom));
    asm volatile("cp.async.cg.shared.global [%0+%3], [%1+%2], 16;" ::"r"(to), "l"(from), "n"(kFrom + 2 * (int)kCell8), "n"(kNext));
    cp_commit();
}

struct Shared {
    uint4 q[4][8][32];        // the rows' queries times log2(e) / 16 as B fragments: [row][32 dims][lane], two steps of 16 dims
    uint2 p[2][4][4][32];     // chunk z's P fragments in p[z & 1]: [row][tile][lane]
    uint32_t ent[4][16];      // chunk z's entries in ent[z & 3]
    uint4 vs[2][4][4];        // chunk z's V scales in vs[z & 1]: [64 dims][entry of a tile][tile], of 4 cells the upper bytes of 2^e
    float ref[4][8];          // minus the reference of each row and head
    int4 runs[4];             // the CTA's runs: first position, state, first chunk row, rows
    int nl, last, nc0;        // the union's tiles, its room - 1, the cells of the open group that exist
    uint32_t e0;              // the open group's entry, tile nl (0: none)
};
static_assert(sizeof(Shared) + kShSmem <= 50176, "two CTAs per SM");

// What every lane has alike is made so for the compiler too (redux.sync gives a uniform register): a branch on it keeps
// the warp together, and the syncs behind it cost nothing.
__device__ __forceinline__ uint32_t uniform(uint32_t x) { return __reduce_or_sync(kFull, x); }

// P = 2^(x - ref), x = the score times log2(e). The sums l of P (in f32, before P is rounded) show at the end of a run
// whether f16 was wide enough: every P is below f16's end if l is, and what the P below f16's normal numbers (2^-14)
// lose is at most 2^-25 each, all 2,048 of them together less than 2^-7 l from l = 2^-7 on. Rows with another l
// are done once more, with the reference that makes l 16 to 32. The first reference is a guess: l grows with the position
// p about as p does, so it is log2 p rounded down (the same for all rows of a run) and what suits the layer and the head.
// Only the number of second passes depends on it, on real text 0 to 2 % of the runs. A third one is for a first l beyond
// f32's ends, 0 or infinite: it says only which way to go, 131 or 124 powers of two, and |x| stays below 220.
__constant__ const int8_t kRefs[kLayers][kHeads] = {
    {5, 4, 1, 4, -2, 5, 1, 2, 4, 4, -4, 2, -4, 1, 1, 5},
    {3, 5, 4, -5, -3, 5, 7, 3, 4, 8, 3, 4, 0, 7, 2, 3},
    {4, -1, 6, 7, 6, 4, 7, 7, 7, 5, 5, 6, 5, 8, 1, 0},
    {8, 10, 8, 9, 4, 8, 7, 10, 8, 6, 8, 8, 10, 9, 4, 4},
    {5, 6, 7, 7, 8, 7, 1, 6, 6, 6, 6, 7, 9, 8, 7, 7},
    {8, 7, 8, 7, 7, 5, 9, 5, 5, 7, 7, 4, 7, 7, 2, 8},
    {6, 6, 7, 6, 4, 7, 8, 5, 0, 5, 7, 4, 7, 7, 2, 5},
    {6, 0, 6, 5, 6, 7, 6, 6, 3, 6, 3, 5, 4, 2, 6, 6},
    {2, 2, -1, 1, 1, 3, 1, 3, 3, 3, 3, 3, 0, 3, 4, 3},
    {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8},   // the last layer attends for a read's last rows only
};
constexpr float kLeast = 0x1p-7f, kMost = 65504.f;
constexpr int kPasses = 3;
__device__ __forceinline__ bool fits(float l) { return l >= kLeast && l < kMost; }

struct Plan {   // of a run, what the loops need all the time (the rest is in shared memory: registers are short there)
    int which, nch;   // its number, its chunks
    uint32_t ring;    // the warp's first slot
};
__device__ __forceinline__ float sum_of(const Plan& P, const Shared& sh, int q, int h) {   // of P: [row][head], one part per score warp
    const float4 f = reinterpret_cast<const float4*>(&sh.p[P.nch & 1][0][0][0])[8 * q + h];
    return __fadd_rn(__fadd_rn(f.x, f.y), __fadd_rn(f.z, f.w));
}
__device__ __forceinline__ uint32_t misfits(const Plan& P, const Shared& sh, int lane) {   // the run's rows with such a sum
    const int4 v = sh.runs[P.which];
    const int q = lane >> 3, qa = v.x & 3;
    return uniform(q >= qa && q < qa + v.w && !fits(sum_of(P, sh, q, lane & 7)) ? 1u << q : 0u);
}
__device__ __forceinline__ const uint8_t* codes_at(const uint8_t* b, uint32_t x) { return b + (unsigned long long)(x >> 4) * kGroupBytes; }

// Dims d .. d + 3 of the query of row r's head h: as they lie in memory (four f32, or with Layer::qn16 what the next one
// makes of them, in .xy), and times log2(e) / 16 as two pairs of f16.
__device__ __forceinline__ uint4 load_q4(const Layer& L, int r, int h, int d) {
    const float* q = L.qn + (size_t)r * kHeads * kDim;
    const int at = kDim * h + d;
    if (!L.qn16) return *reinterpret_cast<const uint4*>(q + at);
    const uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(q) + at);
    return make_uint4(v.x, v.y, 0u, 0u);
}
__device__ __forceinline__ uint2 pairs_q4(const Layer& L, uint4 v) {
    if (L.qn16) return make_uint2(v.x, v.y);
    auto x = [](uint32_t bits) { return __fmul_rn(__uint_as_float(bits), kLog2eScale); };
    return make_uint2(pair_of(x(v.x), x(v.y)), pair_of(x(v.z), x(v.w)));
}

// Warps 0..3: tile w of every chunk.
__device__ __forceinline__ void scores(const Layer& L, const Plan& P, uint32_t first, Shared& sh) {   // first: a thread's entry of the chunks 0 .. 2
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, j = blockIdx.y;
    const uint32_t M = 0x64646464u + ((uint32_t)L.layer >> 8);   // in a register, as in prompt_sel8
    // Row r of a product is cell 4 (r >> 1 & 3) + (r & 1) + 2 (r >> 3): so a lane's two rows are cells of one entry, and P
    // transposed is what the value half's cells need (k positions 2t, 2t + 1, 8 + 2t, 9 + 2t: cells 4t .. 4t + 3).
    const int ca = g & 1, mine = 4 * w + (lane >> 3), vp = (lane >> 1) & 3, cv = 2 * (lane & 1);   // its rows: cells ca, ca + 2
    const uint32_t rl = row_at(lane & 15, lane >> 4), ru = rl ^ 32, rc = row_at(2 * (lane >> 3) + ca, t);
    const uint8_t* lay = L.pool + (size_t)L.layer * kLayerBytes8;
    const uint8_t* kb = lay + (size_t)(j * kPageTokens + ca) * kCell8 + 16 * t;
    const uint8_t* eb = lay + kLayerKe8 + (size_t)(j * kPageTokens) * kKv8Exps;
    auto raw_entry = [&](int i) { return __ldcg(reinterpret_cast<const uint32_t*>(L.iq) + (size_t)sh.runs[P.which].z * kBudget + min(i, sh.last)); };
    auto entry_of = [&](uint32_t raw, int i) {
        const uint32_t x = i < 4 * sh.nl ? raw : i == 4 * sh.nl ? sh.e0 : 0u;
        return (x & 15u) ? x : 0u;
    };
    float y[4][2] = {};
    uint32_t todo = 15u;   // rows
    for (int pass = 0;; ++pass) {
        if (tid < 48) sh.ent[tid >> 4][tid & 15] = pass ? entry_of(raw_entry(tid), tid) : first;
        __syncthreads();
        uint32_t s0 = P.ring, s1 = P.ring + kShPiece, s2 = P.ring + 2 * kShPiece;   // the slots of the next three pieces
        const uint8_t* src = kb;
        uint32_t nx0 = 0, nx1 = 0;   // the K exponents of the lane's rows, V's of cells cv, cv + 1 of its entry: a chunk ahead
        uint2 nv = {};
        auto open_chunk = [&](int z) {   // past the end: entry 0, the first group of the pool's first page
            const uint32_t* xs = sh.ent[z & 3];
            const uint32_t gi = xs[mine] >> 4;
            src = kb + (unsigned long long)gi * kGroupBytes;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(eb + (unsigned long long)(gi / kPageGroups) * (kPageBytes8 - kPageGroups * kGroup * kKv8Exps) +
                                                                  (unsigned long long)gi * (kGroup * kKv8Exps));
            nx0 = __ldcg(p + ca), nx1 = __ldcg(p + ca + 2);
            nv = __ldcg(reinterpret_cast<const uint2*>(p + (kLayerVe8 - kLayerKe8) / 4 + cv));
        };
        open_chunk(0);
        copy_piece<0, 512>(s0 + rc, src), copy_piece<64, 512>(s1 + rc, src), copy_piece<128, 512>(s2 + rc, src);
        __syncwarp();
        const uint32_t wu = uniform((uint32_t)w);
        for (int z = 0; z < P.nch; ++z) {
            const int ni = 16 * (z + 2) + (lane & 15);   // warp 0: the entries of chunk z + 2, in shared memory before the barrier
            uint32_t next = 0;
            if (wu == 0) next = raw_entry(ni);
            const uint32_t xe = sh.ent[z & 3][mine], act = uniform(xe & todo);
            uint32_t ex0 = nx0, ex1 = nx1, va = xe, vb = xe;
            uint2 ev = nv;
            if (z + 2 >= P.nch) {   // the last tiles. Cells that do not exist: any finite scale (their P is 0); the open group's rows
                const bool op = 4 * z + w == sh.nl;
                const int nc = (xe & 15u) ? op ? sh.nc0 : 4 : 0;
                ex0 = ca < nc ? ex0 : 0u, ex1 = ca + 2 < nc ? ex1 : 0u;
                ev.x = cv < nc ? ev.x : 0u, ev.y = cv + 1 < nc ? ev.y : 0u;
                if (op) va &= 15u << ca, vb &= 15u << (ca + 2);
            }
            reinterpret_cast<uint16_t*>(&sh.vs[z & 1][vp][lane >> 3])[2 * w + (lane & 1)] =
                (uint16_t)__byte_perm(pair_of(exp2_of(ev.x, vp), exp2_of(ev.y, vp)), 0u, 0x4431u);
            uint2* pz = &sh.p[z & 1][0][w][lane];
            float s[4][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // 128 dims at a time
                uint32_t c[4][4], a[8][4];
                cp_wait<2>();   // the oldest piece is in its slot; for every lane: ldmatrix.sync brings the warp together
                if (h == 0) ld_rows(c[0], s0 + rl), ld_rows(c[1], s0 + ru), copy_piece<192, 512>(s0 + rc, src);
                else ld_rows(c[0], s2 + rl), ld_rows(c[1], s2 + ru), copy_piece<64, 512>(s2 + rc, src);
                cp_wait<2>();
                if (h == 0) ld_rows(c[2], s1 + rl), ld_rows(c[3], s1 + ru), open_chunk(z + 1), copy_piece<0, 512>(s1 + rc, src);
                else ld_rows(c[2], s0 + rl), ld_rows(c[3], s0 + ru), copy_piece<128, 512>(s0 + rc, src);
                const uint32_t f0 = pair_of(exp2_of(ex0, 2 * h), exp2_of(ex0, 2 * h + 1)), z0 = zero_of(f0);
                const uint32_t f1 = pair_of(exp2_of(ex1, 2 * h), exp2_of(ex1, 2 * h + 1)), z1 = zero_of(f1);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t* b = c[m >> 1] + 2 * (m & 1);
                    const uint32_t e0 = m < 4 ? both<0>(f0) : both<1>(f0), o0 = m < 4 ? both<0>(z0) : both<1>(z0);
                    const uint32_t e1 = m < 4 ? both<0>(f1) : both<1>(f1), o1 = m < 4 ? both<0>(z1) : both<1>(z1);
                    a[m][0] = code_pair(b[0], kSelLo, M, e0, o0), a[m][2] = code_pair(b[0], kSelHi, M, e0, o0);
                    a[m][1] = code_pair(b[1], kSelLo, M, e1, o1), a[m][3] = code_pair(b[1], kSelHi, M, e1, o1);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (act >> q & 1u) {
                        if (h == 0) {   // a cell the row did not select: P = 2^-inf
                            constexpr float kNone = -__builtin_huge_valf();
                            const bool b0 = va >> q & 1u, b1 = vb >> q & 1u;
                            const float2 r = *reinterpret_cast<const float2*>(&sh.ref[q][2 * t]);
                            s[q][0] = b0 ? r.x : kNone, s[q][1] = b0 ? r.y : kNone;
                            s[q][2] = b1 ? r.x : kNone, s[q][3] = b1 ? r.y : kNone;
                        }
                        float s2[4] = {0.f, 0.f, 0.f, 0.f};   // a second sum, so that no product waits for the one before it
                        const uint4* f = &sh.q[q][4 * h][lane];
                        const uint4 f0 = f[0], f1 = f[32], f2 = f[64], f3 = f[96];
                        mma_f16(s[q], a[0], f0.x, f0.y), mma_f16(s2, a[4], f2.x, f2.y);
                        mma_f16(s[q], a[1], f0.z, f0.w), mma_f16(s2, a[5], f2.z, f2.w);
                        mma_f16(s[q], a[2], f1.x, f1.y), mma_f16(s2, a[6], f3.x, f3.y);
                        mma_f16(s[q], a[3], f1.z, f1.w), mma_f16(s2, a[7], f3.z, f3.w);
#pragma unroll
                        for (int i = 0; i < 4; ++i) s[q][i] = __fadd_rn(s[q][i], s2[i]);
                        if (h == 1) {
                            float r[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) r[i] = ex2a(s[q][i]);
                            y[q][0] = __fadd_rn(y[q][0], __fadd_rn(r[0], r[2]));
                            y[q][1] = __fadd_rn(y[q][1], __fadd_rn(r[1], r[3]));
                            pz[128 * q] = make_uint2(pair_of(r[0], r[1]), pair_of(r[2], r[3]));
                        }
                    } else if (h == 0) s[q][0] = s[q][1] = s[q][2] = s[q][3] = 0.f;   // written on every path: else its registers stay taken all through the kernel
                }
            }
            const uint32_t sx = s0;
            s0 = s1, s1 = s2, s2 = sx;
            if (wu == 0) {
                next = entry_of(next, ni);
                if (lane < 16) sh.ent[(z + 2) & 3][lane] = next;
            }
            __syncthreads();   // P and V scales of chunk z and the entries of chunk z + 2 are in; p[(z + 1) & 1] is free
        }
        float* part = reinterpret_cast<float*>(&sh.p[P.nch & 1][0][0][0]);
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float v = y[q][h];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, o));
                if (lane < 4) part[4 * (8 * q + 2 * t + h) + w] = v;
            }
        cp_wait<0>();
        __syncthreads();
        if (pass == kPasses - 1) return;
        todo = misfits(P, sh, lane);
        if (!todo) return;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (todo >> q & 1u) y[q][0] = y[q][1] = 0.f;
        if (w == 0) {
            const float l = sum_of(P, sh, lane >> 3, lane & 7);
            if (!fits(l)) sh.ref[lane >> 3][lane & 7] -= (float)((int)(__float_as_uint(l) >> 23) - 127 - 4);
        }
        __syncthreads();   // the sums are read
    }
}

// Warps 4..7: dims 64 i8 .. 64 i8 + 63 of every tile.
__device__ __forceinline__ void values(const Layer& L, const Plan& P, uint8_t* dsm, Shared& sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, j = blockIdx.y, i8 = w - 4;
    const uint32_t M = 0x64646464u + ((uint32_t)L.layer >> 8);
    const uint32_t rl = row_at(lane & 15, lane >> 4), ru = rl ^ 32, rc = row_at(4 * (lane >> 3) + (g & 1), t);
    // kLayerV8 by uniform(): as a constant it would be added anew for each copy, whose instruction has no room for it.
    const uint8_t* vb = L.pool + (size_t)L.layer * kLayerBytes8 + uniform((uint32_t)kLayerV8) + (size_t)(j * kPageTokens + (g & 1)) * kCell8 + 64 * i8 + 16 * t;
    auto tile = [&](const uint32_t* xc, int p, uint32_t slot) { copy_piece<0, 64>(slot + rc, codes_at(vb, xc[4 * p + (lane >> 3)])); };
    auto gates = [&](int q) {
        const int4 v = sh.runs[P.which];
        const int qa = v.x & 3;
        return load_gates(L, v.z + min(max(q, qa), qa + v.w - 1) - qa, j, i8, lane);
    };
    float acc[4][4][4] = {};
    Gates ahead;
    uint32_t todo = 15u;
    for (int pass = 0;; ++pass) {
        __syncthreads();
        uint32_t s0 = P.ring, s1 = P.ring + kShPiece, s2 = P.ring + 2 * kShPiece;
        tile(sh.ent[0], 0, s0), tile(sh.ent[0], 1, s1), tile(sh.ent[0], 2, s2);
        for (int z = 0; z < P.nch; ++z) {
            __syncthreads();   // P and V scales of chunk z are in
            const uint32_t *xc = sh.ent[z & 3], *xn = sh.ent[(z + 1) & 3];
            const uint32_t act = uniform((xc[lane & 15] & todo) << (4 * (g & 3)));   // the rows of the 4 tiles
            const uint4 vs = sh.vs[z & 1][i8][t];
            const uint2* pz = &sh.p[z & 1][0][0][lane];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t v[2][4], a[4][4];
                const uint32_t at = k == 0 || k == 3 ? s0 : k == 1 ? s1 : s2;
                cp_wait<2>();
                ld_cols(v[0], at + rl), ld_cols(v[1], at + ru);
                tile(k ? xn : xc, (k + 3) & 3, at);
                const uint32_t e = k == 0 ? vs.x : k == 1 ? vs.y : k == 2 ? vs.z : vs.w;
                const uint32_t sl = __byte_perm(e, 0u, 0x1404u), su = __byte_perm(e, 0u, 0x3424u), zl = zero_of(sl), zu = zero_of(su);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t* b = v[m >> 1] + 2 * (m & 1);
                    a[m][0] = code_pair(b[0], kSelLo, M, sl, zl), a[m][2] = code_pair(b[0], kSelHi, M, su, zu);
                    a[m][1] = code_pair(b[1], kSelLo, M, sl, zl), a[m][3] = code_pair(b[1], kSelHi, M, su, zu);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (act & (1u << (4 * k + q))) {
                        const uint2 r = pz[128 * q + 32 * k], f = make_uint2(mov_t(r.x), mov_t(r.y));
#pragma unroll
                        for (int m = 0; m < 4; ++m) mma_f16(acc[q][m], a[m], f.x, f.y);
                    }
            }
            const uint32_t sx = s0;
            s0 = s1, s1 = s2, s2 = sx;
        }
        ahead = gates(0);
        cp_wait<0>();   // the ring is free
        __syncthreads();
        if (pass == kPasses - 1) break;
        todo = misfits(P, sh, lane);
        if (!todo) break;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (todo >> q & 1u)
#pragma unroll
                for (int m = 0; m < 4; ++m) acc[q][m][0] = acc[q][m][1] = acc[q][m][2] = acc[q][m][3] = 0.f;
        __syncthreads();
    }
    // A lane's sums of a head are 8 dims apart (dims 16 m + g and 16 m + 8 + g of block m); gates, scales and codes want 8
    // neighbours in a lane: they change places in the ring, 64 floats per head, a pair of heads shifted against the next.
    float* turn = reinterpret_cast<float*>(dsm + w * kShRing);
    const int4 v = sh.runs[P.which];
    const int qa = v.x & 3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const Gates gq = ahead;
        if (q < 3) ahead = gates(q + 1);
        if (q < qa || q >= qa + v.w) continue;
        __syncwarp();
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) turn[64 * (2 * t + (i & 1)) + ((16 * m + 8 * (i >> 1) + g) ^ (8 * t))] = acc[q][m][i];
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // u = o / l x sigmoid(gate) = o / (l + l e^-gate)
            const float l = sum_of(P, sh, q, 2 * t + h);
            const float4* f = reinterpret_cast<const float4*>(turn + 64 * (2 * t + h) + 8 * (g ^ t));
            const float4 f0 = f[0], f1 = f[1];
            const float o[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            float gv[8], x[8];
            gate_values(L, gq, h, gv);
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = __fmul_rn(o[i], rcpa(__fmaf_rn(l, ex2a(__fmul_rn(gv[i], -1.44269504088896341f)), l)));
            put_u(L, v.z + q - qa, 8 * j + 2 * t + h, 64 * i8 + 8 * g, g, x);
        }
    }
}

__device__ __forceinline__ void run(const Layer& L, int which, uint8_t* dsm, Shared& sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, j = blockIdx.y;
    const int4 u = sh.runs[which];
    const int r0 = u.z, qa = u.x & 3, qb = qa + u.w - 1, open = u.x >> 2;
    Plan P;
    P.which = which;
    const int cap = u.w * kBudget;
    const uint32_t* list = reinterpret_cast<const uint32_t*>(L.iq) + (size_t)r0 * kBudget;   // run_list
    // Every load of the start is issued before the first value is looked at (share_run).
    const uint32_t last = __ldcg(list + cap - 1);
    const int newest = __ldcg(L.sel + (size_t)(r0 + qb - qa) * kBudget + kBudget - 1);
    const int opage = __ldcg(L.pages + (size_t)u.y * L.ld_pages + (open >> 6));
    const uint32_t first = __ldcg(list + min(min(tid, 47), cap - 1));
    uint4 qv[8];
    const int qn = 4 * w + (lane >> 3);   // the lane's query: head qn % 8 of row qn / 8 (a row that is not there: any row)
    QueryRow qr;
    if (L.rot) qr = load_query(L, r0 + min(max(qn >> 3, qa), qb) - qa, 8 * j + (qn & 7), lane);
    else
#pragma unroll
    for (int i = 0; i < 8; ++i) {   // blocks of 16 dims n and n + 1 for n = 2 (w + 8 i), of the run's 64
        const int n = 2 * (w + 8 * (i >> 1)) + (i & 1), q = min(max(n >> 4, qa), qb);
        qv[i] = load_q4(L, r0 + q - qa, 8 * j + g, 16 * (n & 15) + 4 * t);
    }
    const int nl = (((last & kListEnd) ? (int)((last & ~kListEnd) >> 4) : cap) + 3) >> 2;
    int nc0 = min(qb, 2) + 1;
    uint32_t e0 = 0, rows = qa < 3 ? (8u - (1u << qa)) & ((2u << qb) - 1u) : 0u;
    if (qb == 3 && newest == open) rows |= 8u, nc0 = 4;
    if (rows) e0 = entry(opage, open, rows);
    P.nch = (int)uniform((nl + (e0 ? 1 : 0) + 3) >> 2);
    P.ring = uniform(smem_u32(dsm) + w * kShRing);
    uint32_t qy[4][4];
    if (L.rot) make_query(L, qr, lane, [](float a, float b) { return pair_of(__fmul_rn(a, kLog2eScale), __fmul_rn(b, kLog2eScale)); }, qy);
    __syncthreads();   // sh is free
    if (L.rot) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // group n is half n / 2 % 2 of step n / 4, in lanes 4 h + 2 (n % 2) and the next one
            const int n = group_of(lane, i);
            uint4* to = &sh.q[qn >> 3][n >> 2][4 * (qn & 7) + 2 * (n & 1)];
            reinterpret_cast<uint2*>(to)[n >> 1 & 1] = make_uint2(qy[i][0], qy[i][1]);
            reinterpret_cast<uint2*>(to + 1)[n >> 1 & 1] = make_uint2(qy[i][2], qy[i][3]);
        }
    } else
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // k positions 2t, 2t + 1 of a step hold dims 4t, 4t + 1; 8 + 2t, 9 + 2t dims 4t + 2, 4t + 3
        const int m = w + 8 * i;
        const uint2 a = pairs_q4(L, qv[2 * i]), b = pairs_q4(L, qv[2 * i + 1]);
        sh.q[m >> 3][m & 7][lane] = make_uint4(a.x, a.y, b.x, b.y);
    }
    if (tid == 0) sh.nl = nl, sh.last = cap - 1, sh.nc0 = nc0, sh.e0 = e0;
    if (tid < 32) sh.ref[tid >> 3][tid & 7] = -(float)(L.p_ref ? L.p_ref : kRefs[L.layer][8 * j + (tid & 7)] + 31 - __clz(u.x));
    const uint32_t x = tid < 4 * nl ? first : tid == 4 * nl ? e0 : 0u;
    if (w < 4) scores(L, P, (x & 15u) ? x : 0u, sh);
    else values(L, P, dsm, sh);
}

__global__ void __launch_bounds__(32 * kShWarps, 2) share_f16_kernel(const Layer L) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ Shared sh;
    if (threadIdx.x < 4) {   // in shared memory: registers are short in the loops
        const Run u = run_at(L, 4 * blockIdx.x + threadIdx.x);
        sh.runs[threadIdx.x] = make_int4(u.row.pos, u.row.state, u.r0, u.m);
    }
    pdl_wait();
    __syncthreads();
    for (int i = 0; i < 4; ++i)
        if (sh.runs[i].w) run(L, i, dsm, sh);
}

}   // namespace f16
