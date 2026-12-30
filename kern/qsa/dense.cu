// dense.cu - prompt rows that attend every cell they see (the first 2,051 positions of a sequence), kv8 pages, the a16
// form (Layer::kvall): 8 neighbouring rows want the same cells but for the last few, so a CTA loads and decodes every
// cell once for all of them.
#include "kern/qsa/attn.cuh"

namespace fp4::qsa {
namespace {

constexpr int kBlockRows = 8;
constexpr int kEdge = kGroup * kBudget + kGroup - 1;   // 2,051: the first position that selects (row_dense)

// A block: the consecutive chunk rows of one slot at positions 8 k .. 8 k + 7 that attend everything, 1 to 8 of them.
// Row q = pos mod 8.
struct Block {
    int pos, state, m, pad;   // the first row's position, its slot's state, the rows of the block (0: none starts here)
};
__device__ __forceinline__ Block block_at(const Layer& L, int r) {
    Block u{0, 0, 0, 0};
    Row row;
    if (!find_row(L.slots, L.max_slots, r, row) || row.pos >= kEdge) return u;
    const int q = row.pos & (kBlockRows - 1);
    if (q && r > row.row0) return u;
    u.pos = row.pos, u.state = row.state;
    u.m = min(min(kBlockRows - q, kEdge - row.pos), row.row0 + row.nrows - r);
    return u;
}

// CTA (key/value head, 8 chunk rows, the last ones first: they have the most cells), 16 warps. The cells go through in
// chunks of 128, 8 tiles of 16 in ascending order. Warps 0..7 score: warp w decodes the K cells of tile w once and
// multiplies them with the queries of the 8 rows. Warps 8..15 add up: warp 8 + v decodes dims 32 v .. 32 v + 31 of the V
// cells of all 8 tiles and adds V^T P for the 8 rows. The two halves work one chunk apart, P between them in two
// buffers, one barrier per chunk. The arithmetic is share_kernel's (share.cu), but a row's tiles are its own cells
// 0 .. pos in order: its bits depend on no other row. Only the last tile has cells that some of the rows do not see.
// A row that is not in the block goes along with its neighbour's numbers and is not stored; blocks that are not full are
// rare.
// The tensor cores are the limit, and a warp's own chain of loads and decoding keeps them waiting: what 16 products need
// is loaded first, then decoded, then the products follow. While both halves want the cores, the one with the longer run
// of products gets more of them. That should be the scores, which have the probabilities to compute behind them: their
// 16 products go in one run, those of the values in two of 8.
// Loads: every warp streams its own pieces of 512 B of codes through a ring of 4 slots: one is read, two are on their
// way, and the one read before is free once every lane has come to the next piece's wait. The queries and the gates come
// from memory, not from the L2: while warps 8..15 wait for the first scores, they fetch the block's gates and the queries
// of a block that starts when about this one ends into the L2.
constexpr int kDnWarps = 16, kDnTiles = 8, kDnCells = 16 * kDnTiles;
constexpr uint32_t kDnPiece = 512, kDnRing = 4 * kDnPiece;
struct DenseShared {
    union {
        uint2 q[kBlockRows][16][32];              // the rows' queries as B fragments: [row][k-step][lane]
        uint32_t gate[kBlockRows][8][kDim / 2];   // after the last score: sigmoid(gate) as f16 pairs: [row][head][dims]
    };
    uint2 p[2][kDnTiles][kBlockRows][32];   // chunk z's P fragments in p[z & 1]: [tile][row][lane]
    uint32_t vex[2][kDnCells];              // the V exponent words of chunk z's cells in vex[z & 1]
    const uint8_t* blk[16];                 // this layer's block of every page of the slot that is read
    Block at[kBlockRows];                   // the block that starts at each chunk row of the CTA
};
constexpr size_t kDnSmem = (size_t)kDnWarps * kDnRing + sizeof(DenseShared);   // 99,584 B: one CTA per SM

__device__ __forceinline__ float rcp_approx(float x) {   // 1 / x, MUFU (about 1 ulp)
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// u at column c of row r into out16 or out, a value at a time, as prompt_dense stores it
__device__ __forceinline__ void store_u4(const Layer& L, int r, int c, float u) {
    const __nv_bfloat16 b = __float2bfloat16_rn(u);
    if (L.out16) L.out16[(size_t)r * L.ld_out16 + c] = L.out16_h ? __half_as_ushort(__float2half_rn(__bfloat162float(b))) : __bfloat16_as_ushort(b);
    else L.out[(size_t)r * L.ld_out + c] = u;
}
__device__ __forceinline__ uint32_t sigmoid2(float a, float b) {   // as f16: 2^-12, an eighth of what rounding u costs
    constexpr float kLog2e = 1.44269504088896341f;
    const __half2 h = __floats2half2_rn(rcp_approx(__fadd_rn(1.f, ex2a(__fmul_rn(a, -kLog2e)))),
                                        rcp_approx(__fadd_rn(1.f, ex2a(__fmul_rn(b, -kLog2e)))));
    return *reinterpret_cast<const uint32_t*>(&h);
}
// Four neighbouring values of the products' q rows from value `at` on, as they are stored: f32, or f16 (Layer::in16) in
// the first two words; and their sigmoids, two in a word.
__device__ __forceinline__ uint4 load_in4(const Layer& L, size_t at) {
    if (!L.in16) return __ldcg(reinterpret_cast<const uint4*>(L.q + at));
    const uint2 h = __ldcg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(L.q) + at));
    return make_uint4(h.x, h.y, 0u, 0u);
}
__device__ __forceinline__ uint2 sigmoid4(const Layer& L, const uint4& v) {
    if (!L.in16)
        return make_uint2(sigmoid2(__uint_as_float(v.x), __uint_as_float(v.y)), sigmoid2(__uint_as_float(v.z), __uint_as_float(v.w)));
    auto at = [](uint32_t h) { return __half2float(__ushort_as_half((unsigned short)h)); };
    return make_uint2(sigmoid2(at(v.x & 0xffffu), at(v.x >> 16)), sigmoid2(at(v.y & 0xffffu), at(v.y >> 16)));
}

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// u of the block's rows (r0 + q, q = qa .. qb) into the form Layer asks for: a lane has dims d0 .. d0 + 3 of heads h0 and
// h0 + 1 of every row. Every step goes over all 16 of them before the next step begins, without a branch between: the
// latency of one shuffle or load is the time of the others.
__device__ __forceinline__ void store_block(const Layer& L, int r0, int qa, int qb, int h0, int d0,
                                            const float (&u)[kBlockRows][2][4]) {
    namespace q8g = kern::q8g;
    auto in = [&](int q) { return q >= qa && q <= qb; };
    if (!L.q8) {
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                if (in(q))
#pragma unroll
                    for (int m = 0; m < 4; ++m) store_u4(L, r0 + q, kDim * (h0 + h) + d0 + m, u[q][h][m]);
        return;
    }
    uint32_t p[kBlockRows][2][2];   // W8A8 o_proj: the bytes and scales of prod8g_quantize for these bf16 values (q8g.cuh)
    float a[kBlockRows][2];
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            p[q][h][0] = pack_bf16(u[q][h][0], u[q][h][1]), p[q][h][1] = pack_bf16(u[q][h][2], u[q][h][3]);
            a[q][h] = q8g::amax4(p[q][h][0], p[q][h][1]);
        }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1)   // over the group's 32 dims
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
            for (int h = 0; h < 2; ++h) a[q][h] = fmaxf(a[q][h], __shfl_xor_sync(kFull, a[q][h], o));
    // The scale 2^e, the smallest >= amax / 127: amax is a bf16 value and 127 the largest one below 128, so e is amax's
    // exponent - 6, and one more when a step of its last place carries. A code is the low byte of 1.5 2^23 + f 2^-e.
    // Below 2^-119 (2^e or 2^-e no normal number) q8g's own way.
    bool rare = false;
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) rare = rare | ((a[q][h] > 0.f) & (a[q][h] < 0x1p-119f));
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t b = __float_as_uint(a[q][h]), sb = b ? ((b + 0x10000u) & 0x7f800000u) - (6u << 23) : 0u;
            const float inv = __uint_as_float(0x7f000000u - sb);
            auto code = [&](float f) { return __float_as_uint(__fmaf_rn(f, inv, 0x1.8p23f)); };
            uint32_t c = __byte_perm(__byte_perm(code(q8g::lo16(p[q][h][0])), code(q8g::hi16(p[q][h][0])), 0x0040u),
                                     __byte_perm(code(q8g::lo16(p[q][h][1])), code(q8g::hi16(p[q][h][1])), 0x0040u), 0x5410u);
            float sc = __uint_as_float(sb);
            if (rare) sc = q8g::scale(a[q][h]), c = q8g::codes4(q8g::Coder(sc), p[q][h][0], p[q][h][1]);
            const int k = kDim * (h0 + h) + d0;
            if (in(q)) *reinterpret_cast<uint32_t*>(L.q8 + (size_t)(r0 + q) * L.ld_q8 + q8g::byte_of(k)) = c;
            if (in(q) && (d0 & 31) == 0) L.qs8[(size_t)(r0 + q) * (kOut / 32) + (k >> 5)] = sc;
        }
}

// The same as codes with a whole-number step per 64 values (Layer::qm8, k8m.cuh). A group is the lanes of one t in two
// neighbouring warps, so its largest value goes from warp to warp in `top`, [row][head][warp].
__device__ __forceinline__ void store_block64(const Layer& L, int r0, int qa, int qb, int h0, int d0,
                                              const float (&u)[kBlockRows][2][4], float (&top)[kBlockRows][8][8]) {
    namespace k8m = kern::k8m;
    const int v8 = d0 >> 5;
    uint32_t p[kBlockRows][2][2];
    float a[kBlockRows][2];
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            p[q][h][0] = pack_bf16(u[q][h][0], u[q][h][1]), p[q][h][1] = pack_bf16(u[q][h][2], u[q][h][3]);
            a[q][h] = k8m::amax4(p[q][h][0], p[q][h][1]);
        }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1)
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
            for (int h = 0; h < 2; ++h) a[q][h] = fmaxf(a[q][h], __shfl_xor_sync(kFull, a[q][h], o));
    if ((d0 & 31) == 0)
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
            for (int h = 0; h < 2; ++h) top[q][(h0 & 7) + h][v8] = a[q][h];
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t m = k8m::step(fmaxf(a[q][h], top[q][(h0 & 7) + h][v8 ^ 1]), L.qu8.per);
            const uint32_t c = k8m::codes4(p[q][h][0], p[q][h][1], k8m::inverse(m, L.qu8.per_unit));
            const int k = kDim * (h0 + h) + d0;
            if (q < qa || q > qb) continue;
            *reinterpret_cast<uint32_t*>(L.q8 + (size_t)(r0 + q) * L.ld_q8 + k) = c;
            if ((d0 & 63) == 0) L.qm8[(size_t)(k >> 6) * L.ld_qm8 + r0 + q] = k8m::step16(m);
        }
}

__device__ __forceinline__ void attend_block(const Layer& L, const Block& u, int r0, uint8_t* dsm, DenseShared& sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, j = blockIdx.x;
    const int qa = u.pos & 7, qb = qa + u.m - 1, last = u.pos + u.m - 1;   // last: the last row's position
    const int lt = last >> 4, nch = lt / kDnTiles + 1;                     // the last tile, the chunks
    const uint32_t M = 0x4B000000u + ((uint32_t)L.layer >> 8);             // in a register, as in prompt_sel8
    auto chunk_row = [&](int q) { return r0 + min(max(q, qa), qb) - qa; };
    // warp w: k-step w of every row's queries, a lane 4 adjacent dims of head g, as f32 or as bf16 pairs (Layer::qn16)
    uint4 qv[kBlockRows];
    const int qn = 4 * w + (lane >> 3);   // the lane's query: head qn % 8 of row qn / 8
    QueryRow qw;
    if (L.rot) qw = load_query(L, chunk_row(qn >> 3), 8 * j + (qn & 7), lane);
    else
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q) {
        const float* qr = L.qn + (size_t)chunk_row(q) * kHeads * kDim;
        const int d = (8 * j + g) * kDim + 16 * w + 4 * t;
        if (L.qn16) {
            const uint2 v = __ldcg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qr) + d));
            qv[q] = make_uint4(v.x, v.y, 0u, 0u);
        } else {
            qv[q] = __ldcg(reinterpret_cast<const uint4*>(qr + d));
        }
    }
    if (tid <= last >> 8)
        sh.blk[tid] = L.pool + (size_t)__ldcg(L.pages + (size_t)u.state * L.ld_pages + tid) * kPageBytes8 +
                      (size_t)L.layer * kLayerBytes8;
    __syncthreads();
    auto put_queries = [&] {   // dims 4 t, + 1 and + 2, + 3 are lanes 2 (t & 1) and + 1 of the fragment, its half t >> 1
        if (L.rot) {
            uint32_t qy[4][4];
            make_query(L, qw, lane, [](float a, float b) { return pack_bf16(a, b); }, qy);
            put_query(sh.q[qn >> 3], qn & 7, lane, qy);
        } else
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q) {
            uint32_t* to = reinterpret_cast<uint32_t*>(&sh.q[q][w][4 * g + 2 * (t & 1)]) + (t >> 1);
            const uint4 v = qv[q];
            to[0] = L.qn16 ? v.x : pack_bf16(__uint_as_float(v.x), __uint_as_float(v.y));
            to[2] = L.qn16 ? v.y : pack_bf16(__uint_as_float(v.z), __uint_as_float(v.w));
        }
        __syncthreads();
    };

    const uint32_t ring = smem_u32(dsm) + w * kDnRing;
    const uint8_t* ringp = dsm + w * kDnRing;
    auto arrive = [] {   // the oldest piece in flight is in its slot, for every lane; all have read the one before it
        cp_wait<2>();
        __syncwarp();
    };
    // a lane copies 16 of a cell's 32 bytes in a piece; where they go keeps the lanes that read together in different banks
    const int cl = lane >> 1, half = lane & 1;

    if (w < kDnTiles) {   // ---- scores: tile w of every chunk
        const uint32_t selA = 0x7540u + 2 * (t & 1), selB = selA + 1;
        const uint32_t to = ring + 32 * cl + 16 * (half ^ ((cl >> 2) & 1));
        const uint8_t* rp[2] = {ringp + 32 * g + 4 * (t >> 1) + 4 * (g & 4),    // where dims 0 .. 15 and 16 .. 31 of a
                                ringp + 32 * g + 4 * (t >> 1) + 4 * (~g & 4)};  // piece's cells g and g + 8 are
        const uint8_t* src = nullptr;   // the lane's cell of the tile whose pieces are being issued
        bool ok = false;
        uint32_t ex0 = 0, ex1 = 0, nx0 = 0, nx1 = 0;   // K exponents of cells g and g + 8: this chunk's, the next one's
        uint32_t vx0 = 0, vx1 = 0, nv0 = 0, nv1 = 0;   // V exponents of the same cells
        constexpr int kToV = (int)((kLayerVe8 - kLayerKe8) / 4);
        auto open_chunk = [&](int z) {   // a tile past the last one: nothing is copied
            const int tile = kDnTiles * z + w, p = 16 * tile;
            ok = p + cl <= last;
            nv0 = nv1 = 0;   // a cell that does not exist: exponent 0, so that its zero-filled codes are finite (times P = 0)
            if (tile > lt) return;
            const uint8_t* b = sh.blk[tile >> 4];
            const int c = j * kPageTokens + (p & (kPageTokens - 1));
            src = b + (size_t)(c + cl) * kCell8 + 16 * half;
            const uint32_t* e = reinterpret_cast<const uint32_t*>(b + kLayerKe8) + c + g;
            nx0 = __ldcg(e), nx1 = __ldcg(e + 8);
            if (p + g <= last) nv0 = __ldcg(e + kToV);
            if (p + g + 8 <= last) nv1 = __ldcg(e + 8 + kToV);
        };
        auto issue = [&](int k) {   // dims 32 k .. 32 k + 31 of the opened chunk's tile
            cp_async16(to + kDnPiece * (k & 3), src + 32 * k, ok);
            cp_commit();
        };
        float y[kBlockRows][2];
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q) y[q][0] = y[q][1] = 0.f;
        open_chunk(0);
        issue(0), issue(1), issue(2);
        put_queries();
        for (int z = 0; z < nch; ++z) {
            if (z == 0) ex0 = nx0, ex1 = nx1, vx0 = nv0, vx1 = nv1;
            const int tile = kDnTiles * z + w;
            const bool act = tile <= lt;
            float s[kBlockRows][4];
#pragma unroll
            for (int q = 0; q < kBlockRows; ++q) s[q][0] = s[q][1] = s[q][2] = s[q][3] = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                arrive();
                if (act) {
                    uint32_t x[2][4], a[2][4];   // k-steps 2 k and 2 k + 1: codes and values, cells g, g + 8 in turn
                    uint2 f[2][kBlockRows];
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int m = 0; m < 4; ++m) x[i][m] = ld_sh32(rp[i] + kDnPiece * (k & 3) + 256 * (m & 1) + 8 * (m >> 1));
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int q = 0; q < kBlockRows; ++q) f[i][q] = sh.q[q][2 * k + i][lane];
                    const int eb = 24 - 8 * (k >> 1);   // an exponent serves 64 dims
                    const float sa = pow2f((int)(ex0 << eb) >> 24), sb = pow2f((int)(ex1 << eb) >> 24);
                    const float ca = __fmul_rn(-8388736.f, sa), cb = __fmul_rn(-8388736.f, sb);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int m = 0; m < 4; ++m)
                            a[i][m] = m & 1 ? pack_hi(dec8(x[i][m], selA, M, sb, cb), dec8(x[i][m], selB, M, sb, cb))
                                            : pack_hi(dec8(x[i][m], selA, M, sa, ca), dec8(x[i][m], selB, M, sa, ca));
                    __syncwarp();   // no decoding between the products
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int q = 0; q < kBlockRows; ++q) mma_bf16(s[q], a[i], f[i][q].x, f[i][q].y);
                }
                if (k == 5) open_chunk(z + 1);
                issue((k + 3) & 7);
            }
            if (t == 0) sh.vex[z & 1][16 * w + g] = vx0, sh.vex[z & 1][16 * w + g + 8] = vx1;
            ex0 = nx0, ex1 = nx1, vx0 = nv0, vx1 = nv1;
            if (act) {
#pragma unroll
                for (int q = 0; q < kBlockRows; ++q) {
                    const int end = tile < lt ? 15 : (last & 8) + q;   // the row's last cell of the tile
                    const bool b0 = g <= end, b1 = g + 8 <= end;
                    const float a0 = b0 ? ex2a(__fmaf_rn(s[q][0], kLog2eScale, -16.f)) : 0.f;
                    const float a1 = b0 ? ex2a(__fmaf_rn(s[q][1], kLog2eScale, -16.f)) : 0.f;
                    const float a2 = b1 ? ex2a(__fmaf_rn(s[q][2], kLog2eScale, -16.f)) : 0.f;
                    const float a3 = b1 ? ex2a(__fmaf_rn(s[q][3], kLog2eScale, -16.f)) : 0.f;
                    const uint32_t p0 = pack_bf16(a0, a1), p1 = pack_bf16(a2, a3);
                    y[q][0] = __fadd_rn(y[q][0], __fadd_rn(__uint_as_float(p0 << 16), __uint_as_float(p1 << 16)));
                    y[q][1] = __fadd_rn(y[q][1], __fadd_rn(__uint_as_float(p0 & 0xffff0000u), __uint_as_float(p1 & 0xffff0000u)));
                    sh.p[z & 1][w][q][lane] = make_uint2(mov_t(p0), mov_t(p1));
                }
            }
            __syncthreads();   // P and V exponents of chunk z are in; p[(z + 1) & 1] is free
        }
        cp_wait<0>();
        // head w's gates of every row: dims 4 lane .. + 3 and 128 more
        uint4 ga[kBlockRows][2];
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q) {
            const size_t at = (size_t)chunk_row(q) * L.ld_q + 512 * (8 * j + w) + kDim + 4 * lane;
            ga[q][0] = load_in4(L, at), ga[q][1] = load_in4(L, at + 128);
        }
        // the sums of P per row and head, one part per warp, into the free buffer of P: [row][head][warp]
        float* part = reinterpret_cast<float*>(&sh.p[nch & 1][0][0][0]);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1)
#pragma unroll
            for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
                for (int h = 0; h < 2; ++h) y[q][h] = __fadd_rn(y[q][h], __shfl_xor_sync(kFull, y[q][h], o));
        if (lane < 4)
#pragma unroll
            for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
                for (int h = 0; h < 2; ++h) part[(8 * q + 2 * t + h) * 8 + w] = y[q][h];
#pragma unroll
        for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
            for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(&sh.gate[q][w][2 * lane + 64 * i]) = sigmoid4(L, ga[q][i]);
        __syncthreads();
        if (L.q8 && L.qm8) __syncthreads();   // store_block64's
        return;
    }

    // ---- values: dims 32 v8 .. 32 v8 + 31 of every tile
    const int v8 = w - kDnTiles, d0 = 32 * v8 + 4 * g;
    const uint32_t to = ring + 32 * (cl ^ ((cl >> 2) & 1)) + 16 * half;
    const int le = (last - cl) >> 4;   // the last tile whose cell cl exists
    const uint8_t* src = nullptr;      // the lane's cell of the first tile of the chunk whose pieces are being issued
    auto open_chunk = [&](int z) {
        const int p = kDnCells * z + cl;
        src = sh.blk[min(z, nch - 1) / 2] + kLayerV8 + (size_t)(j * kPageTokens + (p & (kPageTokens - 1))) * kCell8 + 32 * v8 +
              16 * half;
    };
    auto issue = [&](int z, int kb) {   // tile kb of the opened chunk z
        cp_async16(to + kDnPiece * (kb & 3), src + 16 * kCell8 * kb, kDnTiles * z + kb <= le);
        cp_commit();
    };
    open_chunk(0);
    issue(0, 0), issue(0, 1), issue(0, 2);
    put_queries();
    if (const int r1 = r0 - kBlockRows * 24; r1 >= 0 && L.rot) {
        const int qb = L.in16 ? 2 : 4;   // bytes of a value
        const uint8_t* at = reinterpret_cast<const uint8_t*>(L.q) + ((size_t)(r1 + v8) * L.ld_q + 512 * 8 * j) * qb;
        if (32 * lane < kDim * qb)
#pragma unroll
            for (int i = 0; i < 8; ++i) prefetch_l2(at + 32 * lane + 512 * qb * i);
    } else if (r1 >= 0) {   // 48 blocks of either head later: the SM's next one
        const int qb = L.qn16 ? 2 : 4;   // bytes of a value
        const uint8_t* at = reinterpret_cast<const uint8_t*>(L.qn + (size_t)(r1 + v8) * kHeads * kDim) + 8 * j * kDim * qb;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < 2 * qb) prefetch_l2(at + 32 * lane + 1024 * i);
    }
    const int vb = L.in16 ? 2 : 4;   // bytes of a value
    const uint8_t* gates = reinterpret_cast<const uint8_t*>(L.q) + ((size_t)chunk_row(v8) * L.ld_q + 512 * 8 * j + kDim) * vb;
    if (32 * lane < kDim * vb)
#pragma unroll
        for (int i = 0; i < 8; ++i) prefetch_l2(gates + 32 * lane + 512 * vb * i);
    float acc[kBlockRows][2][4];
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int m = 0; m < 2; ++m) acc[q][m][0] = acc[q][m][1] = acc[q][m][2] = acc[q][m][3] = 0.f;
    // the lane's cells of a piece: 2 t and 2 t + 8 at rp[0], 2 t + 1 and 2 t + 9 at rp[1]
    const uint8_t* rp[2] = {ringp + 4 * g + 32 * (2 * t + (t >> 1)), ringp + 4 * g + 32 * (2 * t + 1 - (t >> 1))};
    for (int z = 0; z < nch; ++z) {
        __syncthreads();   // P and V exponents of chunk z are in
        const signed char* ex = reinterpret_cast<const signed char*>(&sh.vex[z & 1][2 * t]) + (v8 >> 1);
        const uint2* fp = &sh.p[z & 1][0][0][lane];
#pragma unroll
        for (int kb = 0; kb < kDnTiles; ++kb) {
            if (kDnTiles * z + kb > lt) break;
            arrive();
            uint32_t v[4], a[2][4];
            int e[4];
            uint2 f[kBlockRows];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = ld_sh32(rp[i & 1] + kDnPiece * (kb & 3) + 256 * (i >> 1));
                e[i] = ex[4 * (16 * kb + (i & 1) + 8 * (i >> 1))];
            }
#pragma unroll
            for (int q = 0; q < kBlockRows; ++q) f[q] = fp[32 * (kBlockRows * kb + q)];
            const float s[4] = {pow2f(e[0]), pow2f(e[1]), pow2f(e[2]), pow2f(e[3])};
            const float c[4] = {__fmul_rn(-8388736.f, s[0]), __fmul_rn(-8388736.f, s[1]), __fmul_rn(-8388736.f, s[2]),
                                __fmul_rn(-8388736.f, s[3])};
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t lo = 0x7540u + 2 * m, hi = lo + 1;
                a[m][0] = pack_hi(dec8(v[0], lo, M, s[0], c[0]), dec8(v[1], lo, M, s[1], c[1]));
                a[m][1] = pack_hi(dec8(v[0], hi, M, s[0], c[0]), dec8(v[1], hi, M, s[1], c[1]));
                a[m][2] = pack_hi(dec8(v[2], lo, M, s[2], c[2]), dec8(v[3], lo, M, s[3], c[3]));
                a[m][3] = pack_hi(dec8(v[2], hi, M, s[2], c[2]), dec8(v[3], hi, M, s[3], c[3]));
            }
#pragma unroll
            for (int q = 0; q < kBlockRows; ++q) mma_bf16(acc[q][0], a[0], f[q].x, f[q].y);
            __syncwarp();
#pragma unroll
            for (int q = 0; q < kBlockRows; ++q) mma_bf16(acc[q][1], a[1], f[q].x, f[q].y);
            if (kb == 5) open_chunk(z + 1);
            issue(kb < 5 ? z : z + 1, (kb + 3) & 7);
        }
    }
    cp_wait<0>();
    __syncthreads();   // the sums of P and the gates are in
    const float* part = reinterpret_cast<const float*>(&sh.p[nch & 1][0][0][0]);
    float uu[kBlockRows][2][4];
#pragma unroll
    for (int q = 0; q < kBlockRows; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4* pp = reinterpret_cast<const float4*>(part + (8 * q + 2 * t + h) * 8);
            const float4 pa = pp[0], pb = pp[1];
            const float il = rcp_approx(__fadd_rn(__fadd_rn(__fadd_rn(pa.x, pa.y), __fadd_rn(pa.z, pa.w)),
                                            __fadd_rn(__fadd_rn(pb.x, pb.y), __fadd_rn(pb.z, pb.w))));
            const uint2 sg = *reinterpret_cast<const uint2*>(&sh.gate[q][2 * t + h][d0 / 2]);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t gw = m ? sg.y : sg.x;
                const __half2 gh = *reinterpret_cast<const __half2*>(&gw);
                uu[q][h][2 * m] = __fmul_rn(__fmul_rn(acc[q][m][h], il), __half2float(__low2half(gh)));
                uu[q][h][2 * m + 1] = __fmul_rn(__fmul_rn(acc[q][m][2 + h], il), __half2float(__high2half(gh)));
            }
        }
    if (L.q8 && L.qm8)   // the last chunk's P has been read by now
        store_block64(L, r0 - qa, qa, qb, 8 * j + 2 * t, d0, uu, *reinterpret_cast<float(*)[kBlockRows][8][8]>(&sh.p[(nch - 1) & 1][0][0][0]));
    else store_block(L, r0 - qa, qa, qb, 8 * j + 2 * t, d0, uu);
}

__global__ void __launch_bounds__(32 * kDnWarps, 1) dense8_kernel(const Layer L, int blocks) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    DenseShared& sh = *reinterpret_cast<DenseShared*>(dsm + (size_t)kDnWarps * kDnRing);
    const int base = kBlockRows * (blocks - 1 - (int)blockIdx.y);
    if (threadIdx.x < kBlockRows) sh.at[threadIdx.x] = block_at(L, base + threadIdx.x);
    pdl_wait();
    for (int i = 0; i < kBlockRows; ++i) {   // several slots' rows may begin in one CTA (a joint chunk)
        __syncthreads();   // sh.at is in; the block before is done with sh
        const Block u = sh.at[i];
        if (u.m) attend_block(L, u, base + i, dsm, sh);
    }
}

}   // namespace

cudaError_t prompt_dense8(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    static const cudaError_t attr = [] {
        const cudaError_t r = cudaFuncSetAttribute(dense8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDnSmem);
        return r != cudaSuccess ? r
                                : cudaFuncSetAttribute(dense8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                       cudaSharedmemCarveoutMaxShared);
    }();
    if (attr != cudaSuccess) return attr;
    if (!L.kv8 || !L.a16 || L.budget != kBudget) return cudaErrorInvalidValue;
    const int nb = (rows_cap + kBlockRows - 1) / kBlockRows;
    return launch(dense8_kernel, dim3(kKvHeads, nb), dim3(32 * kDnWarps), kDnSmem, s, pdl, L, nb);
}

}   // namespace fp4::qsa
