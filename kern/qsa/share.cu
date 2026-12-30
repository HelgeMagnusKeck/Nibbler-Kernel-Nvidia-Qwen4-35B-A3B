// share.cu - prompt rows that select, kv8 pages, the a16 form, with shared loads (Layer::kvshare): the rows of one
// group of positions want about half of each other's cells, so the union of their selections is loaded and decoded once
// and every row takes from it exactly the cells it selected. Two kernels: share_list_kernel makes the unions,
// share_kernel attends.
#include "kern/qsa/attn.cuh"
#include "kern/qsa/half.cuh"

namespace fp4::qsa {
namespace {

// A run: the consecutive chunk rows of one slot at the positions of one group (pos / 4) that select, 1 to 4 of them.
// Row q = pos mod 4 is bit q of every mask. Blocks at group boundaries, not at chunk rows: a row's neighbours, and so
// its bits, do not depend on where a chunk begins, unless it begins inside a group.
struct Run {
    Row row;     // the first row
    int r0, m;   // its chunk row, the rows of the run (0: none starts here)
};
__device__ __forceinline__ Run run_at(const Layer& L, int r) {
    Run u;
    u.r0 = r, u.m = 0;
    if (!find_row(L.slots, L.max_slots, r, u.row) || row_dense(u.row.pos, L.budget)) return u;
    const int p = u.row.pos, q = p & 3;
    if (q && r > u.row.row0 && !row_dense(p - 1, L.budget)) return u;
    u.m = min(4 - q, u.row.row0 + u.row.nrows - r);
    return u;
}

// The union of a run as a list of entries, one per group, in the space of the run's index queries (Layer::iq holds as
// many words per row as a selection; nothing reads the queries once the chunk's last selection is made):
//   bits 0..3 the rows that selected the group, 4..31 its place in the pool: page * kPageGroups + the group within the
//   page, so that its cells' codes lie at that times 4 cells of kCell8 bytes.
// The groups of the same rows stand together (15 classes in Gray code order), ascending inside a class. A tile of 4
// entries (16 cells, what one product takes) is then wanted by all of its rows, but for the few tiles where two
// classes meet: the products of the rows' masked cells, which a list in the order of the positions would cost
// (1.6 times a row's own), are 1 % this way. The list is padded with 0 to a multiple of 4 and does not hold the open
// group; its length is in the last word of the space, unless the list fills it.
constexpr uint32_t kGroupBytes = kGroup * (uint32_t)kCell8, kPageGroups = (uint32_t)(kPageBytes8 / kGroupBytes);
static_assert(kPageBytes8 % kGroupBytes == 0, "a page is a whole number of groups of codes");
__device__ __forceinline__ uint32_t entry(int page, int group, uint32_t rows) {
    return ((uint32_t)page * kPageGroups + (uint32_t)(group & 63)) << 4 | rows;
}
constexpr uint32_t kListEnd = 0x80000000u;   // the last word: this | length << 4 (its low bits name no row; an entry
                                             // has this bit only in a pool of more than 128 GiB)
__device__ __forceinline__ uint32_t* run_list(const Layer& L, const Run& u) {
    static_assert(kIdxHeads * kIdxDim == kBudget, "a row's index queries have room for its selection");
    return reinterpret_cast<uint32_t*>(L.iq) + (size_t)u.r0 * kBudget;
}

constexpr int kListWarps = kBudget / 32;
struct ListShared {
    int32_t s[4][kBudget];           // the rows' selections
    uint32_t cnt[16][kListWarps];    // members of a class per warp
};

__device__ __forceinline__ void list_run(const Layer& L, const Run& u, ListShared& sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int qa = u.row.pos & 3, qb = qa + u.m - 1, open = u.row.pos >> 2, cap = u.m * kBudget;
    int v[4], rk[4] = {0, 0, 0, 0};
    uint32_t mask[4], lr[4] = {0, 0, 0, 0};
    __syncthreads();   // sh is free
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[q] = -1;
        if (q < qa || q > qb) continue;
        v[q] = __ldcg(L.sel + (size_t)(u.r0 + q - qa) * kBudget + tid);
        sh.s[q][tid] = v[q];
    }
    __syncthreads();
    // the rows that share each of this thread's groups; the lowest of them keeps it
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        mask[q] = 0;
        if (q < qa || q > qb || v[q] == open) continue;   // only row 3 can have selected the group it closes
        uint32_t m = 1u << q;
        for (int o = qa; o <= qb; ++o) {
            if (o == q) continue;
            int p = 0;
            for (int st = kBudget / 2; st > 0; st >>= 1)
                if (sh.s[o][p + st - 1] < v[q]) p += st;
            if (sh.s[o][p] == v[q]) m |= 1u << o;
        }
        mask[q] = (m & ((1u << q) - 1)) ? 0u : m;
    }
    // counting sort by class; stable, so ascending inside a class (its members all come from its lowest row)
#pragma unroll
    for (int c = 0; c < 15; ++c) {
        const uint32_t mk = (uint32_t)(c + 1) ^ ((uint32_t)(c + 1) >> 1);
        const int q = (mk & 1) ? 0 : (mk & 2) ? 1 : (mk & 4) ? 2 : 3;
        const bool mine = mask[q] == mk;
        const unsigned bal = __ballot_sync(kFull, mine);
        if (mine) lr[q] = __popc(bal & ((1u << lane) - 1)), rk[q] = c;
        if (lane == 0) sh.cnt[c][w] = __popc(bal);
    }
    if (lane == 0) sh.cnt[15][w] = 0;
    __syncthreads();
    uint32_t before = 0, all = 0;
    if (lane < 16)
        for (int i = 0; i < kListWarps; ++i) {
            const uint32_t x = sh.cnt[lane][i];
            before += i < w ? x : 0u;
            all += x;
        }
    uint32_t upto = all;   // lane c: the members of the classes 0..c
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_up_sync(kFull, upto, o);
        if (lane >= o) upto += x;
    }
    const int n = (int)__shfl_sync(kFull, upto, 31);
    const uint32_t start = upto - all + before;
    uint32_t* list = run_list(L, u);
    const int32_t* pages = L.pages + (size_t)u.row.state * L.ld_pages;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t at = __shfl_sync(kFull, start, rk[q]) + lr[q];
        if (mask[q]) list[at] = entry(pages[v[q] >> 6], v[q], mask[q]);
    }
    if (tid < 3 && n + tid < ((n + 3) & ~3) && n + tid < cap - 1) list[n + tid] = 0u;
    if (tid == 3 && n < cap) list[cap - 1] = kListEnd | (uint32_t)n << 4;
}

__global__ void __launch_bounds__(kBudget) share_list_kernel(const Layer L) {
    pdl_trigger();
    __shared__ ListShared sh;
    Run u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = run_at(L, 4 * blockIdx.x + i);
    pdl_wait();
    for (int i = 0; i < 4; ++i)
        if (u[i].m) list_run(L, u[i], sh);
}

// ---------------------------------------------------------------------------------------------------------------
// share_kernel: CTA (4 chunk rows, key/value head), 8 warps. The union goes through in chunks of 64 cells, 4 tiles of
// 16. Warps 0..3 score: warp w decodes the K cells of tile w once and multiplies them with the queries of every row
// that wants the tile. Warps 4..7 add up: warp 4 + i decodes dims 64 i .. 64 i + 63 of the V cells of all 4 tiles and
// adds V^T P for every row. The two halves work one chunk apart, P between them in two buffers, one barrier per chunk.
// The arithmetic is the a16 form's (qsa.cu, prompt_sel8: q and P once in bf16, ex2.approx), with two differences:
// - The sums run over the union's order, chunk after chunk, into one accumulator per value.
// - No maximum: P = 2^(x - 16) with x = the score times log2(e). |x| stays below 109: |q . k| / 16 <= 16 gq gk for
//   vectors of 256 values normalised to length 16 with the norms' largest gains gq, gk, and gq gk <= 4.71 in every
//   layer of the model. So P lies between 2^-125 and 2^93, where f32 and bf16 have their full precision, and a row's
//   sums of up to 2,051 cells have room for |V| up to 2^23. The 16 divides out. That saves the merge of every chunk
//   and two exchanges. It also leaves the heaviest cell a rounded P where a form with the maximum has exactly 1, so
//   the row is divided by the sum of the rounded P's: the weights then add up to 1, and what the errors of P have in
//   common divides out.
// Loads: every warp streams its own pieces of 1 KB of codes through a ring of 3 slots, two ahead (prompt_sel8's way).
constexpr int kShWarps = 8;
constexpr uint32_t kShPiece = 1024, kShRing = 3 * kShPiece;
constexpr size_t kShSmem = (size_t)kShWarps * kShRing;   // 24,576 B dynamic, 49,920 B in all: 2 CTAs per SM

struct ShareShared {
    uint2 q[4][16][32];       // the rows' queries as B fragments: [row][k-step][lane]
    uint2 p[2][4][4][32];     // chunk z's P fragments in p[z & 1]: [row][tile][lane]
    uint32_t ent[4][16];      // chunk z's entries in ent[z & 3]
    uint32_t vex[2][kChunk];  // the V exponent words of chunk z's cells in vex[z & 1]
};

// Dims d and d + 1 of the query of row r's head h: as they lie in memory (two f32, or with Layer::qn16 the pair of bf16 in
// .x), and as that pair.
__device__ __forceinline__ uint2 load_q2(const Layer& L, int r, int h, int d) {
    const float* q = L.qn + (size_t)r * kHeads * kDim;
    const int at = kDim * h + d;
    if (L.qn16) return make_uint2(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(q) + at), 0u);
    return *reinterpret_cast<const uint2*>(q + at);
}
__device__ __forceinline__ uint32_t pair_q2(const Layer& L, uint2 v) {
    return L.qn16 ? v.x : pack_bf16(__uint_as_float(v.x), __uint_as_float(v.y));
}

__device__ __forceinline__ void share_run(const Layer& L, const Run& u, uint8_t* dsm, ShareShared& sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, j = blockIdx.y;
    const int qa = u.row.pos & 3, qb = qa + u.m - 1, open = u.row.pos >> 2, cap = u.m * kBudget;
    const uint32_t* list = run_list(L, u);
    const uint32_t M = 0x4B000000u + ((uint32_t)L.layer >> 8);   // in a register, as in prompt_sel8
    // Every load of the start is issued before the first value is looked at: a load whose value is tested or converted
    // right behind it costs its whole way to the L2, and there are 20 of them.
    const uint32_t last = __ldcg(list + cap - 1);
    const int newest = __ldcg(L.sel + (size_t)(u.r0 + qb - qa) * kBudget + kBudget - 1);   // the last row's newest group
    const int opage = __ldcg(L.pages + (size_t)u.row.state * L.ld_pages + (open >> 6));
    auto raw_entry = [&](int i) { return __ldcg(list + min(i, cap - 1)); };   // word i of the list, whatever it is
    const uint32_t first = raw_entry(min(tid, 47));
    uint2 qv[8][2];
    const int qn = 4 * w + (lane >> 3);   // the lane's query: head qn % 8 of row qn / 8 (a row that is not there: any row)
    QueryRow qr;
    if (L.rot) qr = load_query(L, u.r0 + min(max(qn >> 3, qa), qb) - qa, 8 * j + (qn & 7), lane);
    else
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = min(max((w + 8 * i) >> 4, qa), qb), d = 16 * ((w + 8 * i) & 15) + 2 * t;   // a row that is not there: any row
        qv[i][0] = load_q2(L, u.r0 + q - qa, 8 * j + g, d), qv[i][1] = load_q2(L, u.r0 + q - qa, 8 * j + g, d + 8);
    }
    // the list's length, and the open group's entry, which follows it as a tile of its own (tile nl). Row q < 3 sees its
    // cells 0..q, row 3 all four if it selected the group; nc0 of them exist.
    const int n = (last & kListEnd) ? (int)((last & ~kListEnd) >> 4) : cap, nl = (n + 3) >> 2;
    uint32_t e0 = 0;
    int nc0 = min(qb, 2) + 1;
    {
        uint32_t rows = qa < 3 ? (8u - (1u << qa)) & ((2u << qb) - 1u) : 0u;
        if (qb == 3 && newest == open) rows |= 8u, nc0 = 4;
        if (rows) e0 = entry(opage, open, rows);
    }
    const int nch = (nl + (e0 ? 1 : 0) + 3) >> 2;
    auto entry_of = [&](uint32_t raw, int i) {   // entry i of the union from raw_entry(i), 0 past its end
        const uint32_t x = i < 4 * nl ? raw : i == 4 * nl ? e0 : 0u;
        return (x & 15u) ? x : 0u;
    };
    uint32_t qy[4][4];
    if (L.rot) make_query(L, qr, lane, [](float a, float b) { return pack_bf16(a, b); }, qy);
    __syncthreads();   // the run before is done with sh
    if (L.rot) put_query(sh.q[qn >> 3], qn & 7, lane, qy);
    else
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sh.q[(w + 8 * i) >> 4][(w + 8 * i) & 15][lane] = make_uint2(pair_q2(L, qv[i][0]), pair_q2(L, qv[i][1]));
    if (tid < 48) sh.ent[tid >> 4][tid & 15] = entry_of(first, tid);
    __syncthreads();

    const uint8_t* lay = L.pool + (size_t)L.layer * kLayerBytes8;
    auto codes = [](const uint8_t* b, uint32_t x) { return b + (unsigned long long)(x >> 4) * kGroupBytes; };
    const uint32_t ring = smem_u32(dsm) + w * kShRing;
    const uint8_t* ringp = dsm + w * kShRing;
    auto arrive = [] {   // the oldest piece in flight is in its slot, for every lane of the warp
        cp_wait<2>();
        __syncwarp();
    };
    const int cl0 = lane >> 2, cl1 = cl0 + 8, cc = cl0 & 3, col = lane & 3;   // a lane copies 16 B of two cells of a tile
    auto exists = [&](uint32_t x, int tile) { return (x & 15u) != 0 && (tile != nl || cc < nc0); };   // cell cc of entry x

    if (w < 4) {   // ---- scores: tile w of every chunk
        const uint8_t* kb = lay + (size_t)(j * kPageTokens + cc) * kCell8 + 16 * col;
        const uint8_t* eb = lay + kLayerKe8 + (size_t)(j * kPageTokens + cc) * kKv8Exps;
        const uint32_t selA = 0x7540u + 2 * (t & 1), selB = selA + 1;
        const uint8_t *src0 = kb, *src1 = kb;   // of the chunk whose pieces are being issued
        bool ok0 = false, ok1 = false;
        uint32_t ex0 = 0, ex1 = 0, nx0 = 0, nx1 = 0;   // K exponents of the lane's cells g and g + 8: this chunk's, the next one's
        uint32_t vx0 = 0, vx1 = 0, nv0 = 0, nv1 = 0;   // V exponents of the same cells
        auto exps = [&](uint32_t x) {   // the K exponent word of cell cc of entry x (V's kLayerVe8 - kLayerKe8 after it)
            const uint32_t gi = x >> 4, page = gi / kPageGroups;
            return reinterpret_cast<const uint32_t*>(eb + (unsigned long long)page * (kPageBytes8 - kPageGroups * kGroup * kKv8Exps) +
                                                     (unsigned long long)gi * (kGroup * kKv8Exps));
        };
        constexpr int kToV = (int)((kLayerVe8 - kLayerKe8) / 4);
        auto open_chunk = [&](int z) {   // past the end: entries 0, nothing is copied
            const uint32_t x0 = sh.ent[z & 3][4 * w + (lane >> 4)], x1 = sh.ent[z & 3][4 * w + (lane >> 4) + 2];
            ok0 = exists(x0, 4 * z + w), ok1 = exists(x1, 4 * z + w);
            src0 = codes(kb, x0), src1 = codes(kb, x1);
            const uint32_t *p0 = exps(x0), *p1 = exps(x1);
            nx0 = __ldcg(p0), nx1 = __ldcg(p1), nv0 = __ldcg(p0 + kToV), nv1 = __ldcg(p1 + kToV);
        };
        auto issue = [&](int k, uint32_t slot) {   // dims 64 k .. 64 k + 63 of the opened chunk's tile
            const uint32_t dst = ring + slot + ((col ^ ((cl0 >> 1) & 3)) << 4);
            cp_async16(dst + 64 * cl0, src0 + 64 * k, ok0);
            cp_async16(dst + 64 * cl1, src1 + 64 * k, ok1);
            cp_commit();
        };
        float y[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) y[q][0] = y[q][1] = 0.f;
        open_chunk(0);
        issue(0, 0), issue(1, kShPiece), issue(2, 2 * kShPiece);
        uint32_t slot = 0;
        for (int z = 0; z < nch; ++z) {
            uint32_t next = 0;   // the entries of chunk z + 2: loaded here, in shared memory before the barrier
            const int ni = 16 * (z + 2) + lane;
            if (w == 0) next = raw_entry(ni);
            if (z == 0) ex0 = nx0, ex1 = nx1, vx0 = nv0, vx1 = nv1;
            const uint4 x = *reinterpret_cast<const uint4*>(&sh.ent[z & 3][4 * w]);
            const uint32_t act = x.x | x.y | x.z | x.w;
            float s[4][4];
#pragma unroll
            for (int q = 0; q < 4; ++q) s[q][0] = s[q][1] = s[q][2] = s[q][3] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                arrive();
                if (act & 15u) {
                    const float sa = pow2f((int)(ex0 << (24 - 8 * k)) >> 24), sb = pow2f((int)(ex1 << (24 - 8 * k)) >> 24);
                    const float ca = __fmul_rn(-8388736.f, sa), cb = __fmul_rn(-8388736.f, sb);
                    const uint8_t* rp = ringp + slot + g * 64 + 4 * (t >> 1);
                    uint32_t a[4][4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int o = (i ^ ((g >> 1) & 3)) << 4;
                        const uint32_t x0 = ld_sh32(rp + o), x2 = ld_sh32(rp + o + 8);
                        const uint32_t y0 = ld_sh32(rp + 512 + o), y2 = ld_sh32(rp + 512 + o + 8);
                        a[i][0] = pack_hi(dec8(x0, selA, M, sa, ca), dec8(x0, selB, M, sa, ca));
                        a[i][1] = pack_hi(dec8(y0, selA, M, sb, cb), dec8(y0, selB, M, sb, cb));
                        a[i][2] = pack_hi(dec8(x2, selA, M, sa, ca), dec8(x2, selB, M, sa, ca));
                        a[i][3] = pack_hi(dec8(y2, selA, M, sb, cb), dec8(y2, selB, M, sb, cb));
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q)   // one region per row, not one per product: each costs a warp sync
                        if (act >> q & 1u) {
                            __syncwarp();   // makes the region a branch: predicated, products that are off still take their time
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint2 f = sh.q[q][4 * k + i][lane];
                                mma_bf16(s[q], a[i], f.x, f.y);
                            }
                        }
                }
                __syncwarp();
                if (k == 1) open_chunk(z + 1);
                issue((k + 3) & 3, slot);
                slot = slot == 2 * kShPiece ? 0 : slot + kShPiece;
            }
            if (t == 0) {   // a cell that does not exist: exponent 0, so that its zero-filled codes are finite (times P = 0)
                sh.vex[z & 1][16 * w + g] = exists(lane >> 4 ? x.y : x.x, 4 * z + w) ? vx0 : 0u;
                sh.vex[z & 1][16 * w + g + 8] = exists(lane >> 4 ? x.w : x.z, 4 * z + w) ? vx1 : 0u;
            }
            ex0 = nx0, ex1 = nx1, vx0 = nv0, vx1 = nv1;
            if (act & 15u) {
                uint32_t v0 = lane >> 4 ? x.y : x.x, v1 = lane >> 4 ? x.w : x.z;   // the rows that attend cells g, g + 8
                if (4 * z + w == nl) v0 &= 15u << cc;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (act >> q & 1u) {
                        const bool b0 = v0 >> q & 1u, b1 = v1 >> q & 1u;
                        const float a0 = b0 ? ex2a(__fmaf_rn(s[q][0], kLog2eScale, -16.f)) : 0.f;
                        const float a1 = b0 ? ex2a(__fmaf_rn(s[q][1], kLog2eScale, -16.f)) : 0.f;
                        const float a2 = b1 ? ex2a(__fmaf_rn(s[q][2], kLog2eScale, -16.f)) : 0.f;
                        const float a3 = b1 ? ex2a(__fmaf_rn(s[q][3], kLog2eScale, -16.f)) : 0.f;
                        const uint32_t p0 = pack_bf16(a0, a1), p1 = pack_bf16(a2, a3);
                        y[q][0] = __fadd_rn(y[q][0], __fadd_rn(__uint_as_float(p0 << 16), __uint_as_float(p1 << 16)));
                        y[q][1] = __fadd_rn(y[q][1], __fadd_rn(__uint_as_float(p0 & 0xffff0000u), __uint_as_float(p1 & 0xffff0000u)));
                        sh.p[z & 1][q][w][lane] = make_uint2(mov_t(p0), mov_t(p1));
                    }
            }
            if (w == 0 && lane < 16 && z > 0) sh.ent[(z + 2) & 3][lane] = entry_of(next, ni);
            __syncthreads();   // P and V exponents of chunk z and the entries of chunk z + 2 are in; p[(z + 1) & 1] is free
        }
        // the sums of P per row and head, one part per warp, into the free buffer of P
        float* part = reinterpret_cast<float*>(&sh.p[nch & 1][0][0][0]);
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float v = y[q][h];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, o));
                if (lane < 4) part[(4 * q + w) * 8 + 2 * t + h] = v;
            }
        __syncthreads();
        return;
    }

    // ---- values: dims 64 i .. 64 i + 63 of every tile
    const int i8 = w - 4;
    const uint8_t* vb = lay + kLayerV8 + (size_t)(j * kPageTokens + cc) * kCell8 + 64 * i8 + 16 * col;
    const uint32_t ds0 = 64 * (cl0 ^ ((cl0 >> 1) & 1)) + 16 * col, ds1 = 64 * (cl1 ^ ((cl1 >> 1) & 1)) + 16 * col;
    auto issue = [&](const uint32_t* xc, int p, uint32_t slot) {   // tile p of the union; xc: the entries of its chunk
        const uint32_t* xp = xc + 4 * (p & 3) + (lane >> 4);
        const uint32_t x0 = xp[0], x1 = xp[2];
        cp_async16(ring + slot + ds0, codes(vb, x0), exists(x0, p));
        cp_async16(ring + slot + ds1, codes(vb, x1), exists(x1, p));
        cp_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[q][m][0] = acc[q][m][1] = acc[q][m][2] = acc[q][m][3] = 0.f;
    issue(sh.ent[0], 0, 0), issue(sh.ent[0], 1, kShPiece), issue(sh.ent[0], 2, 2 * kShPiece);
    uint32_t slot = 0;
    for (int z = 0; z < nch; ++z) {
        __syncthreads();   // P and V exponents of chunk z are in
        const uint32_t *xc = sh.ent[z & 3], *xn = sh.ent[(z + 1) & 3];
        const signed char* ex = reinterpret_cast<const signed char*>(sh.vex[z & 1]) + i8;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            arrive();
            const uint4 x = *reinterpret_cast<const uint4*>(xc + 4 * kb);
            const uint32_t act = x.x | x.y | x.z | x.w;
            if (act & 15u) {
                const uint8_t* sp = ringp + slot + 8 * g;
                uint2 v[4];
                float s[4], c[4];
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const int cl = 2 * t + (a & 1) + 8 * (a >> 1);
                    v[a] = ld_sh64(sp + 64 * (cl ^ ((cl >> 1) & 1)));
                    s[a] = pow2f(ex[4 * (16 * kb + cl)]);
                    c[a] = __fmul_rn(-8388736.f, s[a]);
                }
                uint32_t a[4][4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a[m][0] = pack_hi(dec8b(v[0], 2 * m, M, s[0], c[0]), dec8b(v[1], 2 * m, M, s[1], c[1]));
                    a[m][1] = pack_hi(dec8b(v[0], 2 * m + 1, M, s[0], c[0]), dec8b(v[1], 2 * m + 1, M, s[1], c[1]));
                    a[m][2] = pack_hi(dec8b(v[2], 2 * m, M, s[2], c[2]), dec8b(v[3], 2 * m, M, s[3], c[3]));
                    a[m][3] = pack_hi(dec8b(v[2], 2 * m + 1, M, s[2], c[2]), dec8b(v[3], 2 * m + 1, M, s[3], c[3]));
                }
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (act >> q & 1u) {
                        __syncwarp();   // a branch, as above
                        const uint2 f = sh.p[z & 1][q][kb][lane];
#pragma unroll
                        for (int m = 0; m < 4; ++m) mma_bf16(acc[q][m], a[m], f.x, f.y);
                    }
            }
            __syncwarp();
            issue(kb ? xn : xc, 4 * z + kb + 3, slot);
            slot = slot == 2 * kShPiece ? 0 : slot + kShPiece;
        }
    }
    auto gates = [&](int q) { return load_gates(L, u.r0 + min(max(q, qa), qb) - qa, j, i8, lane); };
    Gates ahead = gates(0);   // a row ahead of its use
    __syncthreads();
    const float* part = reinterpret_cast<const float*>(&sh.p[nch & 1][0][0][0]);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const Gates gq = ahead;
        if (q < 3) ahead = gates(q + 1);
        if (q < qa || q > qb) continue;
        float l[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float* pp = part + 4 * q * 8 + 2 * t + h;
            l[h] = __fadd_rn(__fadd_rn(pp[0], pp[8]), __fadd_rn(pp[16], pp[24]));
        }
        store_sel8_u(L, u.r0 + q - qa, j, i8, lane, acc[q], l[0], l[1], gq);
    }
}

__global__ void __launch_bounds__(32 * kShWarps, 2) share_kernel(const Layer L) {
    pdl_trigger();
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ ShareShared sh;
    Run u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = run_at(L, 4 * blockIdx.x + i);
    pdl_wait();
    for (int i = 0; i < 4; ++i)
        if (u[i].m) share_run(L, u[i], dsm, sh);
}

#include "kern/qsa/share_f16.cuh"

}   // namespace

cudaError_t prompt_share(const Layer& L, int rows_cap, cudaStream_t s, bool pdl) {
    static const cudaError_t attr = [] {
        cudaError_t r = cudaSuccess;
        for (auto f : {share_kernel, f16::share_f16_kernel}) {
            if (r == cudaSuccess) r = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kShSmem);
            if (r == cudaSuccess) r = cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        return r;
    }();
    if (attr != cudaSuccess) return attr;
    if (!L.kv8 || !L.a16 || L.budget != kBudget || !L.iq) return cudaErrorInvalidValue;
    const int nb = (rows_cap + 3) / 4;
    cudaError_t e = launch(share_list_kernel, dim3(nb), dim3(kBudget), 0, s, pdl, L);
    if (e != cudaSuccess) return e;
    return launch(L.kvf16 ? f16::share_f16_kernel : share_kernel, dim3(nb, kKvHeads), dim3(32 * kShWarps), kShSmem, s, pdl, L);
}

}   // namespace fp4::qsa
