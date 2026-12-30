// k8_tests.cu - K8 (kern/prod/k8.h) on real checkpoint matrices: the load-time quantization against a host
// recomputation (every code byte and scale), the 1..32-row product bit for bit against K0 (prod()) on the expanded
// weights times the row scale, every launch shape, f32 and bf16 rows, the many-row paths (32-row slices, int8 tiles in
// every shape) and n_live in a PDL graph bit for bit against the 32-row product, the error against a double sum of the
// original BF16 weights, and the read speed of a PDL graph of K8 products next to K0's.
//   qwen4_k8_tests            all checks + speed
//   qwen4_k8_tests check  checks only
//   qwen4_k8_tests speed  speed only
//   qwen4_k8_tests occ [rounds]
//       1..32 rows: launch shapes and CTAs per SM (Prod8Launch) against one CTA per SM, interleaved
//   qwen4_k8_tests a8g [N ..]  W8A8 groups (prod8g_*): checks against the host, then speed (a8gcheck: checks only)
//   qwen4_k8_tests a8r [N ..]  one scale per row (k8r.h): the same (a8rcheck: checks only)
//   qwen4_k8_tests a8m [N ..]  a whole-number step per 64 values (k8m.h): the same, speed on GDN out_proj (a8mcheck, a8mspeed: one of the two)
//   qwen4_k8_tests stg [rounds]
//       W8A8 groups, the staged kernel (Prod8Launch::staged) == the loop bit for bit (caps, G4, n_live, row0, PDL
//       graph), then loop / staged / staged G4 at 8-32 rows (stgcheck: checks only; stg3: GDN out_proj only)
//   qwen4_k8_tests tiles [N ..]
//       prompt-chunk speed (default N = 1,024 and 4,096): K8 int8 tiles in shapes 1-3 against the exact form (K0 tiles
//       on the BF16 weights, their K-plan and default shape) and expanded K8 (expansion to bf16 + K0 tiles of shape 1);
//       median of 10 graph runs, TFLOPS = 2 M K N / t
#include "gpu/chip.h"
#include "kern/prod/k8.h"
#include "kern/prod/k8m.cuh"
#include "kern/prod/k8m.h"
#include "kern/prod/k8r.h"
#include "kern/prod/prod.h"
#include "kern/prod/prod_core.cuh"
#include "kern/prod/ptx.cuh"
#include "tests/kern/prod/kt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace fp4::kern;

namespace {

int g_fail = 0;

struct Mat {
    std::string name;
    int M, K;
    std::vector<uint16_t> w;    // BF16 as shipped
    uint8_t* w8 = nullptr;      // device codes + scales
    float* scale = nullptr;
    std::vector<uint8_t> h8;    // host copy of the codes
    std::vector<float> hs;      // host scales
    uint16_t* e16 = nullptr;    // device: the expanded matrix (bf16 of q)
    int gated = 0;              // the first rows: 8 gate rows, their 8 up rows, and so on (k8r.h k8r_gated)
    K8Matrix k8() const { return K8Matrix{M, K, prod8_chains(M, K), w8, scale}; }
    ProdMatrix k0() const { return ProdMatrix{WFmt::bf16, M, K, prod8_chains(M, K), e16, nullptr, 1.f}; }
    ProdMatrix k0s() const { return ProdMatrix{WFmt::bf16, M, K, prod_chains(WFmt::bf16, M, K), e16, nullptr, 1.f}; }
};

// Several tensors stacked by rows (the engine's fused GDN in_proj [a; b; qkv; z]).
Mat load_stack(const kt::Ckpt& ck, const std::string& name, const std::vector<std::pair<std::string, int>>& parts, int K) {
    Mat m{name, 0, K};
    for (const auto& [t, rows] : parts) {
        std::vector<uint8_t> raw = ck.read(t);
        if (raw.size() != static_cast<size_t>(rows) * K * 2) {
            std::printf("FAIL %s has %zu bytes\n", t.c_str(), raw.size());
            std::exit(1);
        }
        m.w.resize(static_cast<size_t>(m.M + rows) * K);
        std::memcpy(m.w.data() + static_cast<size_t>(m.M) * K, raw.data(), raw.size());
        m.M += rows;
    }
    return m;
}

Mat load_mat(const kt::Ckpt& ck, const std::string& name, int M, int K) {
    Mat m{name, M, K};
    std::vector<uint8_t> raw = ck.read(name);
    if (raw.size() != static_cast<size_t>(M) * K * 2) {
        std::printf("FAIL %s has %zu bytes\n", name.c_str(), raw.size());
        std::exit(1);
    }
    m.w.resize(static_cast<size_t>(M) * K);
    std::memcpy(m.w.data(), raw.data(), raw.size());
    return m;
}

// Quantize on the GPU, compare with the host's own quantization, build the expanded matrix.
void quantize(Mat& m) {
    uint16_t* src = kt::dev_upload(m.w);
    CK(cudaMalloc(&m.w8, k8_bytes(m.M, m.K)));
    m.scale = reinterpret_cast<float*>(m.w8 + static_cast<size_t>(m.M) * m.K);
    CK(prod8_quantize(src, m.M, m.K, m.w8, m.scale, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaFree(src));
    m.h8 = kt::dev_download(m.w8, static_cast<size_t>(m.M) * m.K);
    m.hs = kt::dev_download(m.scale, static_cast<size_t>(m.M));
    size_t bad_c = 0, bad_s = 0;
    std::vector<uint16_t> e(static_cast<size_t>(m.M) * m.K);
    for (int r = 0; r < m.M; ++r) {
        float amax = 0;
        for (int c = 0; c < m.K; ++c) amax = std::max(amax, std::fabs(kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c])));
        const float s = amax / 127.0f;
        if (std::memcmp(&s, &m.hs[r], 4) != 0) ++bad_s;
        for (int c = 0; c < m.K; ++c) {
            const float v = kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c]);
            int q = s > 0 ? static_cast<int>(std::nearbyint(v / s)) : 0;
            q = std::max(-127, std::min(127, q));
            if (m.h8[k8_offset(r, c, m.K)] != static_cast<uint8_t>(q + 128)) ++bad_c;
            e[static_cast<size_t>(r) * m.K + c] = kt::f_to_bf16(static_cast<float>(q));
        }
    }
    std::printf("CHECK %-48s quantization: %zu scales and %zu codes differ from the host: %s\n", m.name.c_str(), bad_s,
                bad_c, bad_s || bad_c ? "FAIL" : "ok");
    if (bad_s || bad_c) ++g_fail;
    m.e16 = kt::dev_upload(e);
}

bool same_bits(const float* a, const float* b, size_t n, size_t* bad) {
    *bad = 0;
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, 4) != 0) ++*bad;
    return *bad == 0;
}

void check(Mat& m) {
    const int M = m.M, K = m.K, N = 32;
    kt::Rng rng{0x1234567ull + static_cast<uint64_t>(M) * 31 + K};
    std::vector<float> x(static_cast<size_t>(N) * K);
    for (float& v : x) v = static_cast<float>(rng.gauss() * 1.5);
    std::vector<uint16_t> x16(x.size());
    for (size_t i = 0; i < x.size(); ++i) x16[i] = kt::f_to_bf16(x[i]);
    float* dx = kt::dev_upload(x);
    uint16_t* dx16 = kt::dev_upload(x16);
    float *y8, *yk;
    CK(cudaMalloc(&y8, static_cast<size_t>(N) * M * 4));
    CK(cudaMalloc(&yk, static_cast<size_t>(N) * M * 4));
    const K8Matrix k8 = m.k8();
    // K0 on the expanded weights, scaled on the host: the definition of K8's bits
    CK(prod(m.k0(), XFmt::f32, dx, K, yk, M, N, nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());
    std::vector<float> ref = kt::dev_download(yk, static_cast<size_t>(N) * M);
    for (int i = 0; i < N; ++i)
        for (int r = 0; r < M; ++r) ref[static_cast<size_t>(i) * M + r] *= m.hs[r];
    // error of the K8 product against a double sum of the original BF16 weights (bf16-rounded x), rows 0..3
    double err = 0, mag = 0;
    for (int i = 0; i < 4; ++i)
        for (int r = 0; r < M; ++r) {
            double s = 0;
            for (int c = 0; c < K; ++c)
                s += static_cast<double>(kt::bf16_to_f(m.w[static_cast<size_t>(r) * K + c])) * kt::bf16_to_f(x16[static_cast<size_t>(i) * K + c]);
            const double d = ref[static_cast<size_t>(i) * M + r] - s;
            err += d * d, mag += s * s;
        }
    int bad_cases = 0;
    size_t bad = 0;
    int cases = 0;
    const int S = K / 64 / k8.chains;
    for (int n : {1, 2, 3, 5, 8, 11, 16, 32})
        for (int G : {2, 4, 8})
            for (int groups : {0, 1, 2})
                for (int xf = 0; xf < 2; ++xf) {
                    if (S % G || (groups && k8.chains * groups > 8)) continue;
                    CK(cudaMemset(y8, 0xFF, static_cast<size_t>(N) * M * 4));
                    CK(prod8(k8, xf ? XFmt::x16 : XFmt::f32, xf ? static_cast<const void*>(dx16) : dx, K, y8, M, n, nullptr,
                             nullptr, false, 0, Prod8Launch{groups, G}));
                    CK(cudaDeviceSynchronize());
                    const std::vector<float> y = kt::dev_download(y8, static_cast<size_t>(n) * M);
                    ++cases;
                    if (!same_bits(y.data(), ref.data(), y.size(), &bad)) {
                        if (++bad_cases <= 3)
                            std::printf("  %s: n %d G %d groups %d %s: %zu values differ\n", m.name.c_str(), n, G, groups,
                                        xf ? "bf16 rows" : "f32 rows", bad);
                    }
                }
    std::printf("CHECK %-48s 1..32 rows == K0 on the expanded weights x scale, %d shapes: %s (rel. error vs BF16 %.2e)\n",
                m.name.c_str(), cases, bad_cases ? "FAIL" : "ok", std::sqrt(err / mag));
    if (bad_cases) ++g_fail;

    // many rows: slices and tiles against 32-row slices of prod8
    const int NM = 1000;
    std::vector<uint16_t> xr(static_cast<size_t>(NM) * K);
    for (auto& v : xr) v = kt::f_to_bf16(static_cast<float>(rng.gauss()));
    uint16_t* dxr = kt::dev_upload(xr);
    float *yr, *yt;
    CK(cudaMalloc(&yr, static_cast<size_t>(NM) * M * 4));
    CK(cudaMalloc(&yt, static_cast<size_t>(NM) * M * 4));
    for (int r0 = 0; r0 < NM; r0 += 32)
        CK(prod8(k8, XFmt::x16, dxr, K, yr, M, std::min(32, NM - r0), nullptr, nullptr, false, r0));
    CK(cudaDeviceSynchronize());
    const std::vector<float> want = kt::dev_download(yr, static_cast<size_t>(NM) * M);
    uint16_t* w16;
    CK(cudaMalloc(&w16, prod8_rows_scratch(k8)));
    int* nl;
    CK(cudaMalloc(&nl, 4));
    bad_cases = 0, cases = 0;
    for (int n : {33, 64, 100, 256, 1000})
        for (int loop : {32, 1 << 30})
            for (int shape = 0; shape <= (loop == 32 ? 3 : 0); ++shape) {
                if (loop > 32 && n > 256) continue;
                CK(cudaMemset(yt, 0xFF, static_cast<size_t>(NM) * M * 4));
                CK(prod8_rows(k8, dxr, K, yt, M, n, nullptr, nullptr, false, nullptr, Prod8RowsLaunch{loop, shape}));
                CK(cudaDeviceSynchronize());
                const std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(n) * M);
                ++cases;
                if (!same_bits(y.data(), want.data(), y.size(), &bad) && ++bad_cases <= 3)
                    std::printf("  %s: %d rows (%s, shape %d): %zu values differ\n", m.name.c_str(), n,
                                loop == 32 ? "tiles" : "slices", shape, bad);
            }
    // the expanded form (expansion to bf16 + the K0 tiles with the K8 K-plan) gives the same bits
    {
        CK(prod8_expand(k8, w16, nullptr, false));
        ProdMatrix e{WFmt::bf16, M, K, k8.chains, w16, nullptr, 1.f};
        CK(cudaMemset(yt, 0xFF, static_cast<size_t>(NM) * M * 4));
        CK(prod_rows_tiles(e, dxr, K, yt, M, NM, nullptr, nullptr, false, ProdTileLaunch{1}));
        CK(cudaDeviceSynchronize());
        std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(NM) * M);
        for (int i = 0; i < NM; ++i)
            for (int r = 0; r < M; ++r) y[static_cast<size_t>(i) * M + r] *= m.hs[r];
        ++cases;
        if (!same_bits(y.data(), want.data(), y.size(), &bad) && ++bad_cases <= 3)
            std::printf("  %s: expansion + K0 tiles: %zu values differ\n", m.name.c_str(), bad);
    }
    // n_live in a PDL graph: 700 live of a 1024-row capacity, tiles and slices
    for (int loop : {32, 1 << 30}) {
        const int live = loop == 32 ? 700 : 90, cap = loop == 32 ? 1000 : 128;
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(yt, 0xFF, static_cast<size_t>(NM) * M * 4));
        kt::run_graph_once([&](cudaStream_t s) { CK(prod8_rows(k8, dxr, K, yt, M, cap, nl, s, true, nullptr, Prod8RowsLaunch{loop})); });
        const std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(cap) * M);
        size_t extra = 0;
        for (size_t i = static_cast<size_t>(live) * M; i < y.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &y[i], 4);
            if (u != 0xFFFFFFFFu) ++extra;
        }
        ++cases;
        if ((!same_bits(y.data(), want.data(), static_cast<size_t>(live) * M, &bad) || extra) && ++bad_cases <= 3)
            std::printf("  %s: n_live %d of %d (%s): %zu values differ, %zu written beyond\n", m.name.c_str(), live, cap,
                        loop == 32 ? "tiles" : "slices", bad, extra);
    }
    std::printf("CHECK %-48s many rows (slices, tiles, n_live in a graph), %d cases == 32-row products: %s\n",
                m.name.c_str(), cases, bad_cases ? "FAIL" : "ok");
    if (bad_cases) ++g_fail;
    // behind a row gate (prod.h RowGate): a writer publishes the rows 8 at a time, the gated tiles wait for them; in
    // a PDL graph twice in a row (the words are zeroed by the product) and in stream order; all rows and 700 of 1000
    {
        uint16_t* dst;
        unsigned* words;
        CK(cudaMalloc(&dst, static_cast<size_t>(NM) * K * 2));
        CK(cudaMalloc(&words, 64 * 4));
        CK(cudaMemset(words, 0, 64 * 4));
        int gcases = 0, gbad = 0;
        for (int shape : {1, 3})
            for (int live : {NM, 700})
                for (int rep = 0; rep < 3; ++rep) {
                    const bool pdl = rep < 2;
                    CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
                    const RowGate gate{words, 32, words + 32};
                    ++gcases;
                    if (!kt::gate_case(dxr, dst, K, M, NM, live, yt, want.data(), words, pdl,
                                       [&](cudaStream_t s, bool p) {
                                           CK(prod8_rows(k8, dst, K, yt, M, NM, nl, s, p, nullptr,
                                                         Prod8RowsLaunch{64, shape}, &gate));
                                       },
                                       &bad) &&
                        ++gbad <= 3)
                        std::printf("  %s: gated, shape %d, %d live, %s: %zu values or words differ\n", m.name.c_str(),
                                    shape, live, pdl ? "PDL graph" : "stream order", bad);
                }
        std::printf("CHECK %-48s behind a row gate (writer + gated tiles, %d cases) == 32-row products: %s\n",
                    m.name.c_str(), gcases, gbad ? "FAIL" : "ok");
        if (gbad) ++g_fail;
        CK(cudaFree(dst));
        CK(cudaFree(words));
    }
    CK(cudaFree(dx));
    CK(cudaFree(dx16));
    CK(cudaFree(dxr));
    CK(cudaFree(y8));
    CK(cudaFree(yk));
    CK(cudaFree(yr));
    CK(cudaFree(yt));
    CK(cudaFree(w16));
    CK(cudaFree(nl));
}

// Speed: a PDL graph of P products, each on its own copy (>= 512 MB of distinct weights), GB/s of weight bytes.
void speed(Mat& m) {
    const size_t b8 = k8_bytes(m.M, m.K), b0 = static_cast<size_t>(m.M) * m.K * 2;
    const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1)), P0 = static_cast<int>(std::max<size_t>(2, 512000000 / b0 + 1));
    uint8_t *p8, *p0;
    CK(cudaMalloc(&p8, b8 * P8));
    CK(cudaMalloc(&p0, b0 * P0));
    for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
    for (int i = 0; i < P0; ++i) CK(cudaMemcpy(p0 + b0 * i, m.e16, b0, cudaMemcpyDeviceToDevice));
    float *x, *y;
    CK(cudaMalloc(&x, 32ull * m.K * 4));
    CK(cudaMemset(x, 0, 32ull * m.K * 4));
    CK(cudaMalloc(&y, 32ull * m.M * 4));
    const double raw = kt::raw_read_gbs(p8, b8 * P8);
    std::printf("SPEED %-40s raw read %.0f GB/s; GB/s (%% of raw) K8 | K0:", m.name.c_str(), raw);
    for (int N : {1, 2, 4, 8, 16, 32}) {
        K8Matrix k = m.k8();
        const kt::Timing t8 = kt::time_graph([&](cudaStream_t s) {
            for (int i = 0; i < P8; ++i) {
                k.w = p8 + b8 * i;
                k.scale = reinterpret_cast<const float*>(k.w + static_cast<size_t>(m.M) * m.K);
                CK(prod8(k, XFmt::f32, x, m.K, y, m.M, N, nullptr, s, true));
            }
        });
        ProdMatrix k0 = m.k0s();
        const kt::Timing t0 = kt::time_graph([&](cudaStream_t s) {
            for (int i = 0; i < P0; ++i) {
                k0.w = p0 + b0 * i;
                CK(prod(k0, XFmt::f32, x, m.K, y, m.M, N, nullptr, s, true));
            }
        });
        const double g8 = static_cast<double>(b8) * P8 / t8.best_ms / 1e6, g0 = static_cast<double>(b0) * P0 / t0.best_ms / 1e6;
        std::printf("  N=%d %.0f (%.0f%%) %.1f us | %.0f (%.0f%%) %.1f us", N, g8, 100 * g8 / raw, 1000 * t8.best_ms / P8, g0,
                    100 * g0 / raw, 1000 * t0.best_ms / P0);
    }
    std::printf("\n");
    CK(cudaFree(p8));
    CK(cudaFree(p0));
    CK(cudaFree(x));
    CK(cudaFree(y));
}

// Prompt-chunk speed at N rows: TFLOPS of the K8 int8 tiles (shapes 1-3), of the exact form (K0 tiles on the BF16
// weights with their K-plan and prod.cu's default shape) and of expanded K8 (expand + K0 tiles, shape 1).
void tiles(Mat& m, const std::vector<int>& ns) {
    const int nmax = *std::max_element(ns.begin(), ns.end());
    uint16_t* w0 = kt::dev_upload(m.w);
    uint16_t *x, *w16;
    float* y;
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * m.K);
    kt::Rng rng{77};
    for (auto& v : hx) v = kt::f_to_bf16(static_cast<float>(rng.gauss()));
    x = kt::dev_upload(hx);
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * m.M * 4));
    CK(cudaMalloc(&w16, prod8_rows_scratch(m.k8())));
    const ProdMatrix s1{WFmt::bf16, m.M, m.K, prod_chains(WFmt::bf16, m.M, m.K), w0, nullptr, 1.f};
    const ProdMatrix e{WFmt::bf16, m.M, m.K, m.k8().chains, w16, nullptr, 1.f};
    for (int N : ns) {
        const double fl = 2.0 * m.M * m.K * N;
        auto tf = [&](const std::function<void(cudaStream_t)>& f) {
            constexpr int P = 4;   // calls per graph
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int i = 0; i < P; ++i) f(s);
            });
            return fl * P / (t.median_ms * 1e-3) / 1e12;
        };
        std::vector<std::function<void(cudaStream_t)>> v;
        v.push_back([&](cudaStream_t s) { CK(prod_rows_tiles(s1, x, m.K, y, m.M, N, nullptr, s, true, {})); });
        v.push_back([&](cudaStream_t s) {
            CK(prod8_expand(m.k8(), w16, s, true));
            CK(prod_rows_tiles(e, x, m.K, y, m.M, N, nullptr, s, true, ProdTileLaunch{1}));
        });
        v.push_back([&](cudaStream_t s) {   // K0 tiles of shape 3 on the expanded weights with the K8 K-plan
            CK(prod_rows_tiles(e, x, m.K, y, m.M, N, nullptr, s, true, ProdTileLaunch{3}));
        });
        for (int shape = 0; shape <= 3; ++shape)
            v.push_back([&, shape](cudaStream_t s) {
                CK(prod8_rows(m.k8(), x, m.K, y, m.M, N, nullptr, s, true, nullptr, Prod8RowsLaunch{64, shape}));
            });
        // rounds interleaved (the machine's speed drifts), median per form
        constexpr int R = 5;
        std::vector<std::vector<double>> r(v.size());
        for (int k = 0; k < R; ++k)
            for (size_t i = 0; i < v.size(); ++i) r[i].push_back(tf(v[i]));
        auto med = [&](size_t i) {
            std::sort(r[i].begin(), r[i].end());
            return r[i][R / 2];
        };
        std::printf("TILES %-44s N=%d TFLOPS (median of %d rounds): BF16 %.1f | K8 expanded, shape 1 %.1f | already expanded, "
                    "shape 3 %.1f | K8 tiles default %.1f, s1 %.1f s2 %.1f s3 %.1f\n",
                    m.name.c_str(), N, R, med(0), med(1), med(2), med(3), med(4), med(5), med(6));
    }
    CK(cudaFree(w0));
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(w16));
}

// The bf16 outputs of W8A8 groups (k8.h Y16::bf16), for a matrix of 2 chains: the f32 ones rounded once, nothing written past the
// live rows, without a gate and behind one, in the tiles of few and of many rows; where no tiles run they are refused.
void bf16_outputs(const Mat& m, const uint16_t* x, int8_t* q, float* xs, float* y, int nmax) {
    const K8Matrix k = m.k8();
    const int most = std::min(nmax, 1100);
    int* nl;
    uint16_t* dst;
    unsigned* words;
    CK(cudaMalloc(&nl, 4));
    CK(cudaMalloc(&dst, static_cast<size_t>(most) * m.K * 2));
    CK(cudaMalloc(&words, 64 * 4));
    CK(cudaMemset(words, 0, 64 * 4));
    const RowGate gin{words, 32, words + 32}, gout{words + 40, 16, words + 56};
    const Y16 o{reinterpret_cast<uint16_t*>(y), m.M, 0, true};
    int cases = 0, bad_cases = 0;
    for (int N : {100, most}) {
        const size_t ny = static_cast<size_t>(N) * m.M;
        CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));
        CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, nullptr, true));
        CK(cudaDeviceSynchronize());
        const std::vector<float> f = kt::dev_download(y, ny);
        std::vector<uint16_t> want(ny);
        for (size_t i = 0; i < ny; ++i) want[i] = kt::f_to_bf16(f[i]);
        for (int live : {N, N - 33})
            for (int way = 0; way < 4; ++way) {
                const bool gated = way >= 2, pdl = way % 2 == 0;
                size_t bad = 0;
                CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
                if (gated) {   // (the helper compares bytes: two bf16 values as one f32)
                    CK(cudaMemset(q, 0x55, static_cast<size_t>(N) * m.K));
                    kt::gate_case(x, dst, m.K, m.M / 2, N, live, y, reinterpret_cast<const float*>(want.data()), words, pdl,
                                  [&](cudaStream_t s, bool p) {
                                      CK(prod8g_quantize_gated(dst, m.K, m.K, q, m.K, xs, N, nl, gin, gout, s, p));
                                      CK(prod8g_rows(k, q, m.K, xs, nullptr, 0, N, nl, s, p, {}, &gout, o));
                                  },
                                  &bad);
                } else {
                    CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));
                    CK(cudaMemset(y, 0xff, ny * 4));
                    auto call = [&](cudaStream_t s) { CK(prod8g_rows(k, q, m.K, xs, nullptr, 0, N, nl, s, pdl, {}, nullptr, o)); };
                    if (pdl) kt::run_graph_once(call);
                    else call(nullptr);
                    CK(cudaDeviceSynchronize());
                    const std::vector<uint16_t> got = kt::dev_download(reinterpret_cast<const uint16_t*>(y), 2 * ny);
                    for (size_t i = 0; i < got.size(); ++i) bad += got[i] != (i < static_cast<size_t>(live) * m.M ? want[i] : 0xffffu);
                }
                ++cases;
                if (bad) {
                    ++bad_cases;
                    std::printf("  bf16 outputs, %d of %d rows live, %s, %s: %zu values differ\n", live, N, gated ? "behind a gate" : "no gate",
                                pdl ? "PDL graph" : "stream order", bad);
                    CK(cudaMemset(words, 0, 64 * 4));
                }
            }
    }
    ++cases;
    if (prod8g_rows(k, q, m.K, xs, nullptr, 0, 64, nl, nullptr, true, {}, nullptr, o) != cudaErrorInvalidValue)
        ++bad_cases, std::printf("  bf16 outputs of 64 rows (32-row loops): not refused\n");
    CK(cudaDeviceSynchronize());
    std::printf("CHECK %-48s W8A8 groups, bf16 outputs == the f32 ones rounded once (100 and %d rows): %d cases: %s\n", m.name.c_str(), most, cases,
                bad_cases ? "FAIL" : "ok");
    if (bad_cases) ++g_fail;
    CK(cudaFree(nl));
    CK(cudaFree(dst));
    CK(cudaFree(words));
}

// W8A8 groups (prod8g_*): the quantization against the host (every code in group order and every group scale), every
// tile shape, the 1..32-row loop (launch shapes, f32 rows), slices, n_live and the gated path against a host
// recomputation of the defined arithmetic (per chain: groups ascending, acc += float(s_G) p_G; the pairwise tree; the
// row scale), bit for bit; then the speed against the K8 tiles.
float pow2_at_least_h(float v) {
    int ex;
    const float f = std::frexp(v, &ex);
    return std::ldexp(1.f, f == 0.5f ? ex - 1 : ex);
}
void a8g(Mat& m, const std::vector<int>& ns, bool check_only) {
    const int nmax = std::max(*std::max_element(ns.begin(), ns.end()), 100), kg = m.K / 32;
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * m.K);
    kt::Rng rng{91};
    for (auto& v : hx) v = kt::f_to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 8.0 : 1.0)));
    for (int c = 0; c < m.K; ++c) hx[static_cast<size_t>(5) * m.K + c] = 0;   // an all-zero row
    for (int c = 32; c < 64; ++c) hx[static_cast<size_t>(6) * m.K + c] = 0;   // an all-zero group
    for (int c = 64; c < 96; ++c) hx[static_cast<size_t>(7) * m.K + c] = kt::f_to_bf16(1e-30f * (c - 80));   // tiny
    for (int c = 96; c < 128; ++c) hx[static_cast<size_t>(8) * m.K + c] = kt::f_to_bf16(1e-37f * (c - 110));   // subnormal p
    uint16_t* x = kt::dev_upload(hx);
    int8_t* q;
    float *xs, *y;
    CK(cudaMalloc(&q, static_cast<size_t>(nmax) * m.K));
    CK(cudaMalloc(&xs, static_cast<size_t>(nmax) * kg * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * m.M * 4));
    const K8Matrix k = m.k8();
    {
        const int N = 100;
        CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> hq(static_cast<size_t>(N) * m.K);
        CK(cudaMemcpy(hq.data(), q, hq.size(), cudaMemcpyDeviceToHost));
        const std::vector<float> hs = kt::dev_download(xs, static_cast<size_t>(N) * kg);
        std::vector<int8_t> aq(static_cast<size_t>(N) * m.K);   // host codes, natural k order
        std::vector<float> ap(static_cast<size_t>(N) * kg);
        size_t bad_q = 0;
        for (int n = 0; n < N; ++n)
            for (int G = 0; G < kg; ++G) {
                const uint16_t* v = hx.data() + static_cast<size_t>(n) * m.K + 32 * G;
                float a = 0;
                for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(kt::bf16_to_f(v[i])));
                const float p = a > 0 ? pow2_at_least_h(a / 127.0f) : 0.f;
                ap[static_cast<size_t>(n) * kg + G] = p;
                if (std::memcmp(&p, &hs[static_cast<size_t>(n) * kg + G], 4)) ++bad_q;
                for (int i = 0; i < 32; ++i) {
                    int qq = p > 0 ? static_cast<int>(std::nearbyint(kt::bf16_to_f(v[i]) / p)) : 0;
                    qq = std::max(-127, std::min(127, qq));
                    const int kk = 32 * G + i, w = kk & 63;
                    aq[static_cast<size_t>(n) * m.K + kk] = static_cast<int8_t>(qq);
                    const size_t pos = (kk & ~63) + 16 * ((w >> 3) & 3) + 8 * (w >> 5) + (w & 7);
                    if (hq[static_cast<size_t>(n) * m.K + pos] != qq) ++bad_q;
                }
            }
        std::vector<int8_t> wq(static_cast<size_t>(m.M) * m.K);
        for (int r = 0; r < m.M; ++r)
            for (int c = 0; c < m.K; ++c) wq[static_cast<size_t>(r) * m.K + c] = static_cast<int8_t>(static_cast<int>(m.h8[k8_offset(r, c, m.K)]) - 128);
        const int C = k.chains, S = m.K / 64 / C;
        std::vector<float> ref(static_cast<size_t>(N) * m.M);
        for (int n = 0; n < N; ++n)
            for (int r = 0; r < m.M; ++r) {
                const int8_t* a = aq.data() + static_cast<size_t>(n) * m.K;
                const int8_t* b = wq.data() + static_cast<size_t>(r) * m.K;
                float part[8];
                for (int c = 0; c < C; ++c) {
                    float acc = 0.f;
                    for (int G = 2 * c * S; G < 2 * (c + 1) * S; ++G) {
                        int s = 0;
                        for (int i = 32 * G; i < 32 * G + 32; ++i) s += a[i] * b[i];
                        const volatile float prod = static_cast<float>(s) * ap[static_cast<size_t>(n) * kg + G];   // exact
                        acc = acc + prod;
                    }
                    part[c] = acc;
                }
                for (int st = 1; st < C; st *= 2)
                    for (int i = 0; i + st < C; i += 2 * st) part[i] = part[i] + part[i + st];
                ref[static_cast<size_t>(n) * m.M + r] = part[0] * m.hs[r];
            }
        int bad_shapes = 0;
        for (int shape = 1; shape <= 6; ++shape) {
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, nullptr, false, Prod8RowsLaunch{64, shape}));
            CK(cudaDeviceSynchronize());
            const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
            size_t bad = 0;
            same_bits(hy.data(), ref.data(), hy.size(), &bad);
            if (bad) ++bad_shapes, std::printf("  shape %d: %zu values differ\n", shape, bad);
        }
        int cases = 0;
        {
            std::vector<float> xf(static_cast<size_t>(N) * m.K);
            for (size_t i = 0; i < xf.size(); ++i) xf[i] = kt::bf16_to_f(hx[i]);
            float* dxf = kt::dev_upload(xf);
            int8_t* q2;
            float* xs2;
            int* nl;
            CK(cudaMalloc(&q2, static_cast<size_t>(N) * m.K));
            CK(cudaMalloc(&xs2, static_cast<size_t>(N) * kg * 4));
            CK(cudaMalloc(&nl, 4));
            const int live = 77;
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(prod8g_quantize(XFmt::f32, dxf, m.K, m.K, q2, m.K, xs2, N, nullptr, nullptr, false));
            CK(cudaDeviceSynchronize());
            std::vector<int8_t> hq2(hq.size());
            CK(cudaMemcpy(hq2.data(), q2, hq2.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(hq2.data(), hq.data(), hq.size()) || kt::dev_download(xs2, static_cast<size_t>(N) * kg) != hs) ++bad_q;
            // decode windows (<= 64 rows) take a warp per 256-value step (k8.cu quant_g32s_kernel): the same codes and
            // scales as the warp per row above, bf16 and f32 rows, with and without n_live (rows past it stay untouched)
            for (int n : {1, 5, 8, 17, 32, 64})
                for (int f32 = 0; f32 < 2; ++f32)
                    for (int lv : {n, (n + 1) / 2}) {
                        CK(cudaMemset(q2, 0x55, static_cast<size_t>(N) * m.K));
                        CK(cudaMemset(xs2, 0x55, static_cast<size_t>(N) * kg * 4));
                        CK(cudaMemcpy(nl, &lv, 4, cudaMemcpyHostToDevice));
                        CK(prod8g_quantize(f32 ? XFmt::f32 : XFmt::x16, f32 ? static_cast<const void*>(dxf) : x, m.K, m.K,
                                           q2, m.K, xs2, n, lv < n ? nl : nullptr, nullptr, false));
                        CK(cudaDeviceSynchronize());
                        CK(cudaMemcpy(hq2.data(), q2, static_cast<size_t>(n) * m.K, cudaMemcpyDeviceToHost));
                        const std::vector<float> hs2 = kt::dev_download(xs2, static_cast<size_t>(n) * kg);
                        const size_t live_q = static_cast<size_t>(lv) * m.K, live_s = static_cast<size_t>(lv) * kg;
                        bool bad = std::memcmp(hq2.data(), hq.data(), live_q) || std::memcmp(hs2.data(), hs.data(), live_s * 4);
                        for (size_t i = live_q; i < static_cast<size_t>(n) * m.K; ++i) bad |= hq2[i] != 0x55;
                        if (bad) ++bad_q, std::printf("  split quantize: %d rows (%d live), %s: differs\n", n, lv, f32 ? "f32" : "bf16");
                    }
            // the comparisons below read q2 / xs2 of all N rows again, and live rows from nl
            CK(prod8g_quantize(XFmt::f32, dxf, m.K, m.K, q2, m.K, xs2, N, nullptr, nullptr, false));
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            auto cmp = [&](int rows, const char* what) {
                CK(cudaDeviceSynchronize());
                const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
                size_t bad = 0, extra = 0;
                for (size_t i = 0; i < hy.size(); ++i) {
                    if (i < static_cast<size_t>(rows) * m.M) bad += std::memcmp(&hy[i], &ref[i], 4) != 0;
                    else extra += !std::isnan(hy[i]);
                }
                ++cases;
                if (bad || extra) ++bad_shapes, std::printf("  %s, %d rows: %zu differ, %zu written beyond\n", what, rows, bad, extra);
            };
            for (int n : {1, 3, 8, 13, 16, 24, 32})
                // (the default takes the staged rows from 24 rows; the explicit loop shapes keep the loop)
                for (Prod8Launch L : {Prod8Launch{}, Prod8Launch{1, 2, 2, -1}, Prod8Launch{0, 4, 1, -1},
                                      Prod8Launch{0, 8, 2, -1}, Prod8Launch{0, 0, 0, -1}}) {
                    if (L.G && (m.K / 64 / k.chains) % L.G) continue;
                    CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
                    CK(prod8g(k, q2, m.K, xs2, y, m.M, n, nullptr, nullptr, false, 0, L));
                    cmp(n, "prod8g");
                }
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nullptr, nullptr, false, Prod8RowsLaunch{128, 0}));
            cmp(N, "slices");
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, Prod8RowsLaunch{128, 0}));
            cmp(live, "slices, n_live");
            for (int shape : {1, 3, 4, 6}) {
                CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
                CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, Prod8RowsLaunch{64, shape}));
                cmp(live, "tiles, n_live");
            }
            // f16 outputs (k8.h Y16) in the place of the f32 ones, as the engine has them: the rows before `from` as f32,
            // the others the f32 values rounded once, nothing beyond the live rows
            if (k.chains == 2 && m.M > 64)
                for (int from : {0, 64})
                    for (int lv : {N, live}) {
                        CK(cudaMemcpy(nl, &lv, 4, cudaMemcpyHostToDevice));
                        CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
                        const Y16 o{reinterpret_cast<uint16_t*>(y + from), 2 * m.M, from};
                        CK(prod8g_tma_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, o));
                        CK(cudaDeviceSynchronize());
                        const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
                        size_t bad = 0;
                        for (int n = 0; n < N; ++n) {
                            const float* row = &hy[static_cast<size_t>(n) * m.M];
                            const float* want = &ref[static_cast<size_t>(n) * m.M];
                            std::vector<uint16_t> h(2 * static_cast<size_t>(m.M - from));
                            std::memcpy(h.data(), row + from, h.size() * 2);
                            for (int r = 0; r < from; ++r)
                                bad += n < lv ? std::memcmp(&row[r], &want[r], 4) != 0 : !std::isnan(row[r]);
                            for (size_t i = 0; i < h.size(); ++i) {
                                const size_t r = from + i;
                                bad += h[i] != (n < lv && r < static_cast<size_t>(m.M) ? kt::f_to_f16(want[r]) : 0xffffu);
                            }
                        }
                        ++cases;
                        if (bad) ++bad_shapes, std::printf("  f16 outputs from row %d, %d live: %zu differ\n", from, lv, bad);
                    }
            {   // only the TMA tiles write them: every other way refuses
                const Y16 o{reinterpret_cast<uint16_t*>(y), 2 * m.M, 0};
                ++cases;
                if (prod8g_rows(k, q2, m.K, xs2, y, m.M, N < 1024 ? N : 64, nl, nullptr, true, {}, nullptr, o) != cudaErrorInvalidValue)
                    ++bad_shapes, std::printf("  f16 outputs of a small chunk: not refused\n");
                CK(cudaDeviceSynchronize());
            }
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            {
                uint16_t* dst;
                unsigned* words;
                CK(cudaMalloc(&dst, static_cast<size_t>(N) * m.K * 2));
                CK(cudaMalloc(&words, 64 * 4));
                CK(cudaMemset(words, 0, 64 * 4));
                const RowGate gin{words, 32, words + 32}, gout{words + 40, 16, words + 56};
                for (int shape : {1, 3, 6})
                    for (int lv : {N, live})
                        for (int rep = 0; rep < 3; ++rep) {
                            const bool pdl = rep < 2;
                            CK(cudaMemcpy(nl, &lv, 4, cudaMemcpyHostToDevice));
                            size_t bad = 0;
                            const bool ok = kt::gate_case(x, dst, m.K, m.M, N, lv, y, ref.data(), words, pdl,
                                                          [&](cudaStream_t s, bool p) {
                                                              CK(prod8g_quantize_gated(dst, m.K, m.K, q2, m.K, xs2, N, nl,
                                                                                       gin, gout, s, p));
                                                              CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nl, s, p,
                                                                             Prod8RowsLaunch{64, shape}, &gout));
                                                          },
                                                          &bad);
                            std::vector<unsigned> wv(64);
                            CK(cudaMemcpy(wv.data(), words, 64 * 4, cudaMemcpyDeviceToHost));
                            for (unsigned w : wv) bad += w != 0;
                            ++cases;
                            if (!ok || bad) {
                                ++bad_shapes;
                                std::printf("  gated: shape %d, %d live, %s: %zu values or words differ\n", shape, lv,
                                            pdl ? "PDL graph" : "stream order", bad);
                                CK(cudaMemset(words, 0, 64 * 4));
                            }
                        }
                CK(cudaFree(dst));
                CK(cudaFree(words));
            }
            CK(cudaFree(dxf));
            CK(cudaFree(q2));
            CK(cudaFree(xs2));
            CK(cudaFree(nl));
        }
        double e2 = 0, r2 = 0;
        for (int n = 8; n < 16; ++n)
            for (int r = 0; r < m.M; ++r) {
                double d = 0;
                for (int c = 0; c < m.K; ++c)
                    d += static_cast<double>(kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c])) * kt::bf16_to_f(hx[static_cast<size_t>(n) * m.K + c]);
                const double e = ref[static_cast<size_t>(n) * m.M + r] - d;
                e2 += e * e, r2 += d * d;
            }
        std::printf("CHECK %-48s W8A8 groups: quantization %zu differ, 6 tile shapes + %d loop/slice/gated cases == "
                    "host: %s; rel. rms error vs BF16 %.2f %%\n", m.name.c_str(), bad_q, cases,
                    bad_q || bad_shapes ? "FAIL" : "ok", 100 * std::sqrt(e2 / r2));
        if (bad_q || bad_shapes) ++g_fail;
    }
    if (k.chains == 2 && m.M >= 512) bf16_outputs(m, x, q, xs, y, nmax);
    if (!check_only)
        for (int N : ns) {
            const double fl = 2.0 * m.M * m.K * N;
            auto tf = [&](const std::function<void(cudaStream_t)>& f) {
                constexpr int P = 4;
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int i = 0; i < P; ++i) f(s);
                });
                return fl * P / (t.median_ms * 1e-3) / 1e12;
            };
            std::vector<std::pair<std::string, std::function<void(cudaStream_t)>>> v;
            v.push_back({"K8 tiles", [&](cudaStream_t s) { CK(prod8_rows(k, x, m.K, y, m.M, N, nullptr, s, true, nullptr, {})); }});
            v.push_back({"grp q+A8", [&](cudaStream_t s) {
                             CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s, true));
                             CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true));
                         }});
            v.push_back({"quant", [&](cudaStream_t s) { CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s, true)); }});
            for (int shape = 1; shape <= 6; ++shape)
                v.push_back({"grp s" + std::to_string(shape),
                             [&, shape](cudaStream_t s) { CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true, Prod8RowsLaunch{64, shape})); }});
            if (m.M > 64 && prod8g_y16_ok(k, N))
                v.push_back({"grp s6 f16 from row 64", [&](cudaStream_t s) {
                                 CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true, {}, nullptr,
                                                Y16{reinterpret_cast<uint16_t*>(y + 64), 2 * m.M, 64}));
                             }});
            if (k.chains == 2 && m.M >= 512)
                v.push_back({"grp default", [&](cudaStream_t s) { CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true)); }}),
                    v.push_back({"grp default bf16", [&](cudaStream_t s) {
                                     CK(prod8g_rows(k, q, m.K, xs, nullptr, 0, N, nullptr, s, true, {}, nullptr,
                                                    Y16{reinterpret_cast<uint16_t*>(y), m.M, 0, true}));
                                 }});
            constexpr int R = 5;
            std::vector<std::vector<double>> r(v.size());
            for (int it = 0; it < R; ++it)
                for (size_t i = 0; i < v.size(); ++i) r[i].push_back(tf(v[i].second));
            std::printf("A8G %-43s N=%d C%d TFLOPS-equiv (median of %d):", m.name.c_str(), N, k.chains, R);
            for (size_t i = 0; i < v.size(); ++i) {
                std::sort(r[i].begin(), r[i].end());
                const double t = r[i][R / 2];
                if (v[i].first == "quant") std::printf(" | quant %.1f us", fl / t / 1e6);
                else std::printf(" | %s %.1f", v[i].first.c_str(), t);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    CK(cudaFree(x));
    CK(cudaFree(q));
    CK(cudaFree(xs));
    CK(cudaFree(y));
}

// Layer `layer`'s shared expert, gate_proj and up_proj interleaved by 8 rows as the engine does, and its router behind them.
Mat load_gated(const kt::Ckpt& ck, int layer) {
    const std::string p = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    const Mat g = load_mat(ck, p + "shared_expert.gate_proj.weight", 512, 2048), u = load_mat(ck, p + "shared_expert.up_proj.weight", 512, 2048),
              e = load_mat(ck, p + "gate.weight", 256, 2048);
    Mat m{"layer " + std::to_string(layer) + " shared expert gate + up, router", 1280, 2048};
    m.gated = 1024;
    m.w.resize(static_cast<size_t>(m.M) * m.K);
    for (size_t r = 0; r < static_cast<size_t>(m.gated); ++r)
        std::memcpy(&m.w[r * m.K], &(r & 8 ? u : g).w[(r / 16 * 8 + r % 8) * m.K], static_cast<size_t>(m.K) * 2);
    std::memcpy(&m.w[static_cast<size_t>(m.gated) * m.K], e.w.data(), e.w.size() * 2);
    return m;
}
// silu(gate) up of the pairs y[2 i], y[2 i + 1] with the arithmetic of the gated tiles
__global__ void gated_kernel(const float* y, uint16_t* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = static_cast<uint16_t>(ptx::pack_bf16(__fmul_rn(ptx::silu_fast(y[2 * i]), y[2 * i + 1]), 0.f));
}

// One scale per row behind the transform (k8r.h): the codes and scales of the weights and of the rows against the host, the
// product against a host recomputation bit for bit (chunks around a tile's 256 rows, live counts below the chunk with
// nothing written beyond, f16 outputs, a PDL graph with the row pass in front) and its error against the original weights
// beside the one of the groups of 32; the rows' product with one more row (RowDot) against the host's; a gated matrix also
// through k8r_gated, without and with the plain rows behind the gated ones, against the same arithmetic on the host's sums,
// and that against doubles; then the speed against the groups' tiles.
float rotated_codes_h(const uint16_t* x, int K, int8_t* q) {   // returns the largest transformed value
    std::vector<float> v(K);
    for (int i = 0; i < K; ++i) v[i] = kt::bf16_to_f(x[i]);
    for (int b = 0; b < K; b += 256)   // the order of wht.cuh transform<5>: neighbours first
        for (int s = 1; s < 256; s <<= 1)
            for (int i = b; i < b + 256; ++i)
                if (!(i & s)) {
                    const float c = v[i], d = v[i + s];
                    v[i] = c + d, v[i + s] = c - d;
                }
    float am = 0.f;
    for (float f : v) am = std::max(am, std::fabs(f));
    const float inv = am > 0.f ? 127.0f / am : 0.f;
    for (int i = 0; i < K; ++i) {
        const float p = v[i] * inv;
        q[i] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::nearbyint(p)))));
    }
    return am;
}
void a8r(Mat& m, const std::vector<int>& ns, bool check_only) {
    constexpr int B = 100, kCap = 600;   // B different rows, repeated
    if (m.K != 2048) return;
    const int nmax = check_only ? kCap : std::max(*std::max_element(ns.begin(), ns.end()), kCap);
    const size_t K = m.K, M = m.M;
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * K);
    kt::Rng rng{77};
    for (size_t i = 0; i < B * K; ++i) hx[i] = kt::f_to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 8.0 : 1.0)));
    for (size_t c = 0; c < K; ++c) hx[5 * K + c] = 0, hx[7 * K + c] = kt::f_to_bf16(1e-30f * (static_cast<int>(c % 32) - 15));   // zeros; tiny
    hx[6 * K + 300] = kt::f_to_bf16(1000.f);   // one value far above the others
    for (size_t n = B; n < static_cast<size_t>(nmax); ++n) std::memcpy(&hx[n * K], &hx[n % B * K], K * 2);
    uint16_t* x = kt::dev_upload(hx);
    uint16_t* src = kt::dev_upload(m.w);
    uint8_t* w8;
    int8_t* q;
    float *xs, *y;
    int* nl;
    CK(cudaMalloc(&w8, k8_bytes(m.M, m.K)));
    CK(cudaMalloc(&q, static_cast<size_t>(nmax) * K));
    CK(cudaMalloc(&xs, static_cast<size_t>(nmax) * (K / 32) * 4));   // room for the groups' scales too (speed)
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * M * 4));
    CK(cudaMalloc(&nl, 4));
    float* scale = reinterpret_cast<float*>(w8 + M * K);
    CK(k8r_quantize(src, m.M, m.K, w8, scale, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaFree(src));
    K8Matrix k{m.M, m.K, 1, w8, scale};
    k.rot = 256;
    {
        const std::vector<uint8_t> dw = kt::dev_download(w8, M * K);
        const std::vector<float> ds = kt::dev_download(scale, M);
        std::vector<int8_t> wq(M * K), aq(B * K);
        std::vector<float> ps(B);
        size_t bad_w = 0, bad_q = 0;
        for (size_t r = 0; r < M; ++r) {
            const float s = rotated_codes_h(&m.w[r * K], m.K, &wq[r * K]) / 127.0f * (1.0f / 256);
            bad_w += std::memcmp(&s, &ds[r], 4) != 0;
            for (size_t c = 0; c < K; ++c)
                bad_w += static_cast<int8_t>(dw[k8_offset(static_cast<int>(r), static_cast<int>(c), m.K)]) != wq[r * K + c];
        }
        for (size_t n = 0; n < B; ++n) ps[n] = rotated_codes_h(&hx[n * K], m.K, &aq[n * K]) / 127.0f;
        auto rows_case = [&](int cap, int live) {   // the row pass: live rows == the host, nothing beyond them
            CK(cudaMemset(q, 0x55, static_cast<size_t>(kCap) * K));
            CK(cudaMemset(xs, 0x55, static_cast<size_t>(kCap) * 4));
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(k8r_rows(x, m.K, m.K, q, m.K, xs, cap, live < cap ? nl : nullptr, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<int8_t> dq = kt::dev_download(q, static_cast<size_t>(kCap) * K);
            const std::vector<float> dp = kt::dev_download(xs, static_cast<size_t>(kCap));
            float none;
            std::memset(&none, 0x55, 4);
            for (size_t n = 0; n < kCap; ++n) {
                const bool on = n < static_cast<size_t>(live);
                bad_q += std::memcmp(&dp[n], on ? &ps[n % B] : &none, 4) != 0;
                for (size_t c = 0; c < K; ++c) bad_q += dq[n * K + c] != (on ? aq[n % B * K + c] : 0x55);
            }
        };
        rows_case(1, 1), rows_case(300, 77), rows_case(kCap, kCap);
        size_t bad_d = 0;
        {
            const uint16_t* wv = &m.w[(M - 1) * K];
            const std::vector<uint16_t> hv(wv, wv + K);
            uint16_t* dv = kt::dev_upload(hv);
            float* dd;
            CK(cudaMalloc(&dd, static_cast<size_t>(kCap) * 3 * 4));
            CK(cudaMemset(dd, 0x55, static_cast<size_t>(kCap) * 3 * 4));
            const int live = 77;
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(k8r_rows(x, m.K, m.K, q, m.K, xs, 300, nl, nullptr, false, false, RowDot{dv, dd, 3}));
            CK(cudaDeviceSynchronize());
            const std::vector<uint32_t> got = kt::dev_download(reinterpret_cast<uint32_t*>(dd), static_cast<size_t>(kCap) * 3);
            for (size_t n = 0; n < kCap; ++n) {
                float s = 0.f;   // the order of wht.cuh warp_dot: eight in a row, the lanes as a tree, the blocks in a row
                for (size_t b = 0; b < K; b += 256) {
                    float lane[32], next[32];
                    for (size_t l = 0; l < 32; ++l) {
                        lane[l] = 0.f;
                        for (size_t i = b + 8 * l; i < b + 8 * l + 8; ++i)
                            lane[l] = std::fma(kt::bf16_to_f(hx[n * K + i]), kt::bf16_to_f(hv[i]), lane[l]);
                    }
                    for (size_t o = 1; o < 32; o <<= 1) {
                        for (size_t l = 0; l < 32; ++l) next[l] = lane[l] + lane[l ^ o];
                        std::memcpy(lane, next, sizeof lane);
                    }
                    s += lane[0];
                }
                for (size_t i = 0; i < 3; ++i) {
                    uint32_t want;
                    std::memcpy(&want, &s, 4);
                    bad_d += got[3 * n + i] != (i == 0 && n < static_cast<size_t>(live) ? want : 0x55555555u);
                }
            }
            if (bad_d) std::printf("  the rows' product with one more row: %zu values differ\n", bad_d);
            CK(cudaFree(dv));
            CK(cudaFree(dd));
        }
        std::vector<float> ref(B * M);
        std::vector<int> sums(B * M);
        for (size_t n = 0; n < B; ++n)
            for (size_t r = 0; r < M; ++r) {
                int s = 0;
                for (size_t c = 0; c < K; ++c) s += static_cast<int>(aq[n * K + c]) * wq[r * K + c];
                sums[n * M + r] = s;
                const float a = static_cast<float>(s) * ps[n];
                ref[n * M + r] = a * ds[r];
            }
        int cases = 0, bad_cases = 0;
        auto cmp = [&](int live, int from, const char* what) {   // from < M: f16 rows from there on
            CK(cudaDeviceSynchronize());
            const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(kCap) * M);
            size_t bad = 0;
            std::vector<uint16_t> h(2 * (M - from));
            for (size_t n = 0; n < kCap; ++n) {
                const float *row = &hy[n * M], *want = &ref[n % B * M];
                const bool on = n < static_cast<size_t>(live);
                for (int r = 0; r < from; ++r) bad += on ? std::memcmp(&row[r], &want[r], 4) != 0 : !std::isnan(row[r]);
                if (h.empty()) continue;
                std::memcpy(h.data(), row + from, h.size() * 2);
                for (size_t i = 0; i < h.size(); ++i)
                    bad += h[i] != (on && i < M - from ? kt::f_to_f16(want[from + i]) : 0xffffu);
            }
            ++cases;
            if (bad) ++bad_cases, std::printf("  %s, %d live: %zu values differ\n", what, live, bad);
        };
        struct Case {
            int cap, live;
        };
        for (const Case c : {Case{1, 1}, Case{8, 3}, Case{64, 64}, Case{255, 255}, Case{256, 256}, Case{257, 257}, Case{kCap, kCap},
                             Case{kCap, 77}, Case{kCap, 256}, Case{kCap, 513}, Case{kCap, 0}})
            for (const int from : {m.M, 0, 64}) {
                if (from == 64 && m.M <= 64) continue;
                CK(cudaMemset(y, 0xff, static_cast<size_t>(kCap) * M * 4));
                CK(cudaMemcpy(nl, &c.live, 4, cudaMemcpyHostToDevice));
                const Y16 o = from < m.M ? Y16{reinterpret_cast<uint16_t*>(y + from), 2 * m.M, from} : Y16{};
                CK(k8r_prod(k, q, m.K, xs, y, m.M, c.cap, c.live < c.cap ? nl : nullptr, nullptr, false, o));
                cmp(c.live, from, from == m.M ? "f32 outputs" : "f16 outputs");
            }
        // Bytes (Y8) from a turned matrix: the first 64 outputs of an odd number of 64s as f32, the last third as gates
        if (m.M % 64 == 0) {
            const int from = m.M % 128, nb = m.M - from, gates = nb / 3 * 2 & ~63, groups = nb / kY8Group, ld = nb + 16, cap2 = kCap + 8;
            uint8_t *wt, *by;
            uint16_t* st;
            uint16_t* again = kt::dev_upload(m.w);
            CK(cudaMalloc(&wt, k8_bytes(m.M, m.K)));
            CK(cudaMalloc(&by, static_cast<size_t>(kCap) * ld));
            CK(cudaMalloc(&st, static_cast<size_t>(cap2) * groups * 2));
            K8Matrix kb{m.M, m.K, 1, wt, reinterpret_cast<const float*>(wt + M * K)};
            kb.rot = 256, kb.turned = from;
            CK(k8r_quantize(again, m.M, m.K, wt, reinterpret_cast<float*>(wt + M * K), nullptr, from));
            std::vector<uint8_t> first;   // the codes of the first B rows: every other case must repeat them
            for (const Case c : {Case{kCap, kCap}, Case{1, 1}, Case{8, 3}, Case{257, 257}, Case{kCap, 513}, Case{kCap, 0}}) {
                CK(cudaMemset(y, 0xff, static_cast<size_t>(kCap) * 64 * 4));
                CK(cudaMemset(by, 0x55, static_cast<size_t>(kCap) * ld));
                CK(cudaMemset(st, 0x55, static_cast<size_t>(cap2) * groups * 2));
                CK(cudaMemcpy(nl, &c.live, 4, cudaMemcpyHostToDevice));
                CK(k8r_prod(kb, q, m.K, xs, from ? y : nullptr, from ? 64 : 0, c.cap, c.live < c.cap ? nl : nullptr, nullptr, false, {},
                            Y8{by, ld, st, cap2, gates}));
                CK(cudaDeviceSynchronize());
                const std::vector<uint8_t> hb = kt::dev_download(by, static_cast<size_t>(kCap) * ld);
                const std::vector<uint16_t> hs = kt::dev_download(st, static_cast<size_t>(cap2) * groups);
                const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(kCap) * 64);
                if (first.empty()) first.assign(hb.begin(), hb.begin() + static_cast<ptrdiff_t>(B * ld));
                size_t bad = 0, far = 0;
                for (size_t n = 0; n < kCap; ++n) {
                    const bool on = n < static_cast<size_t>(c.live);
                    const uint8_t* row = &hb[n * ld];
                    for (int r = 0; r < from; ++r) bad += on ? std::memcmp(&hy[n * 64 + r], &ref[n % B * M + r], 4) != 0 : !std::isnan(hy[n * 64 + r]);
                    if (on) bad += std::memcmp(row, &first[n % B * ld], ld) != 0;
                    for (int i = on ? nb : 0; i < ld; ++i) bad += row[i] != 0x55;
                    for (int gr = 0; gr < groups; ++gr) {
                        const uint16_t step = hs[static_cast<size_t>(gr) * cap2 + n];
                        const bool gate = gr * kY8Group >= gates;
                        if (!on || gate) bad += step != 0x5555u;
                        if (!on || n >= B) continue;
                        const size_t at = from + static_cast<size_t>(gr) * kY8Group;
                        float v[kY8Group], am = 0.f;   // without the row's scale, as the kernel has them
                        for (int i = 0; i < kY8Group; ++i) v[i] = static_cast<float>(sums[n * M + at + i]) * ds[at + i], am = std::max(am, std::fabs(v[i]));
                        if (gate) {
                            for (int i = 0; i < kY8Group; ++i)   // tanh.approx: within 2^-11
                                far += std::fabs(row[at - from + i] - 255.0 / (1.0 + std::exp(-double(v[i]) * ps[n]))) > 0.57;
                            continue;
                        }
                        uint32_t bits;
                        std::memcpy(&bits, &am, 4);
                        bits = ((bits >> 16) + 1) << 16;
                        float s;
                        std::memcpy(&s, &bits, 4);
                        s = s * ps[n] * (1.f / 127);
                        std::memcpy(&bits, &s, 4);
                        bits = s > 1e-30f ? (bits + 0xffffu) & 0xffff0000u : 0u;
                        bad += step != bits >> 16;
                        std::memcpy(&s, &bits, 4);
                        for (int i = 0; i < kY8Group; ++i) {
                            const int code = row[at - from + i] - 128;
                            far += code == -128 || std::fabs(code - (bits ? double(v[i]) * ps[n] / s : 0.0)) > 0.5001;
                        }
                    }
                }
                ++cases;
                if (bad || far) ++bad_cases, std::printf("  byte outputs, %d live: %zu values differ, %zu not the nearest code\n", c.live, bad, far);
            }
            CK(cudaFree(again));
            CK(cudaFree(wt));
            CK(cudaFree(by));
            CK(cudaFree(st));
        }
        for (const int live : {kCap, 300}) {   // behind the row pass, in a graph
            CK(cudaMemset(y, 0xff, static_cast<size_t>(kCap) * M * 4));
            CK(cudaMemset(q, 0x55, static_cast<size_t>(kCap) * K));
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            kt::run_graph_once([&](cudaStream_t s) {
                CK(k8r_rows(x, m.K, m.K, q, m.K, xs, kCap, nl, s));
                CK(k8r_prod(k, q, m.K, xs, y, m.M, kCap, nl, s));
            });
            cmp(live, m.M, "PDL graph");
        }
        if (m.gated) {
            const size_t H = m.gated / 2, R = M - m.gated;   // outputs of the unit, plain rows behind it
            K8Matrix k1 = k;                                 // the unit alone
            k1.M = m.gated;
            std::vector<float> gu(2 * B * H);
            for (size_t n = 0; n < B; ++n)
                for (size_t i = 0; i < H; ++i)
                    for (size_t k2 = 0; k2 < 2; ++k2) gu[2 * (n * H + i) + k2] = ref[n * M + i / 8 * 16 + i % 8 + 8 * k2];
            float* dg = kt::dev_upload(gu);
            uint16_t* dh;
            CK(cudaMalloc(&dh, kCap * H * 2));
            gated_kernel<<<static_cast<int>(B * H + 255) / 256, 256>>>(dg, dh, static_cast<int>(B * H));
            CK(cudaDeviceSynchronize());
            const std::vector<uint16_t> want = kt::dev_download(dh, B * H);
            size_t off = 0, far = 0;   // against doubles: another bf16, more than the next one
            for (size_t i = 0; i < B * H; ++i) {
                const double g = gu[2 * i], h = g / (1.0 + std::exp(-g)) * gu[2 * i + 1];
                const int d = std::abs(static_cast<int>(want[i]) - static_cast<int>(kt::f_to_bf16(static_cast<float>(h))));
                off += d != 0, far += d > 1;
            }
            auto cmp_h = [&](int live, bool more, const char* what) {
                CK(cudaDeviceSynchronize());
                const std::vector<uint16_t> h = kt::dev_download(dh, kCap * H);
                const std::vector<float> hy = kt::dev_download(y, kCap * (R + 8));
                size_t bad = 0;
                for (size_t n = 0; n < kCap; ++n) {
                    const bool on = n < static_cast<size_t>(live);
                    for (size_t i = 0; i < H; ++i) bad += h[n * H + i] != (on ? want[n % B * H + i] : 0xffffu);
                    for (size_t i = 0; i < R + 8; ++i) {   // stride R + 8: the last 8 stay untouched
                        const float f = hy[n * (R + 8) + i];
                        bad += on && more && i < R ? std::memcmp(&f, &ref[n % B * M + m.gated + i], 4) != 0 : !std::isnan(f);
                    }
                }
                ++cases;
                if (bad) ++bad_cases, std::printf("  %s%s, %d live: %zu values differ\n", what, more ? ", rows behind it" : "", live, bad);
            };
            auto gated = [&](bool more, int cap, const int* live, cudaStream_t s, bool pdl) {
                return k8r_gated(more ? k : k1, q, m.K, xs, dh, static_cast<int>(H), cap, live, s, pdl,
                                 more ? MoreRows{y, static_cast<int>(R) + 8, m.gated} : MoreRows{});
            };
            auto clear = [&] {
                CK(cudaMemset(dh, 0xff, kCap * H * 2));
                CK(cudaMemset(y, 0xff, kCap * (R + 8) * 4));
            };
            CK(k8r_rows(x, m.K, m.K, q, m.K, xs, kCap, nullptr, nullptr, false));   // the graph before left 300 rows
            for (const Case c : {Case{1, 1}, Case{8, 3}, Case{255, 255}, Case{256, 256}, Case{257, 257}, Case{kCap, kCap}, Case{kCap, 77},
                                 Case{kCap, 513}, Case{kCap, 0}})
                for (const bool more : {false, true}) {
                    clear();
                    CK(cudaMemcpy(nl, &c.live, 4, cudaMemcpyHostToDevice));
                    CK(gated(more, c.cap, c.live < c.cap ? nl : nullptr, nullptr, false));
                    cmp_h(c.live, more, "gated");
                }
            for (const int live : {kCap, 300})
                for (const bool more : {false, true}) {
                    clear();
                    CK(cudaMemset(q, 0x55, static_cast<size_t>(kCap) * K));
                    CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
                    kt::run_graph_once([&](cudaStream_t s) {
                        CK(k8r_rows(x, m.K, m.K, q, m.K, xs, kCap, nl, s));
                        CK(gated(more, kCap, nl, s, true));
                    });
                    cmp_h(live, more, "gated, PDL graph");
                }
            CK(cudaFree(dg));
            CK(cudaFree(dh));
            if (far) ++bad_cases;
            std::printf("  gated outputs against doubles: %zu of %zu one bf16 step away, %zu more\n", off - far, B * H, far);
        }
        double e2 = 0, g2 = 0, r2 = 0;   // rows 8..15 against double sums of the original weights; the groups of 32 beside it
        CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, 16, nullptr, nullptr, false));
        CK(prod8g(m.k8(), q, m.K, xs, y, m.M, 16, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        const std::vector<float> hg = kt::dev_download(y, 16 * M);
        for (size_t n = 8; n < 16; ++n)
            for (size_t r = 0; r < M; ++r) {
                double d = 0;
                for (size_t c = 0; c < K; ++c) d += static_cast<double>(kt::bf16_to_f(m.w[r * K + c])) * kt::bf16_to_f(hx[n * K + c]);
                e2 += (ref[n * M + r] - d) * (ref[n * M + r] - d), g2 += (hg[n * M + r] - d) * (hg[n * M + r] - d), r2 += d * d;
            }
        const bool fail = bad_w || bad_q || bad_d || bad_cases;
        std::printf("CHECK %-48s one scale per row: weights %zu, rows %zu codes or scales, %zu products with one more row differ from "
                    "the host, %d of %d product cases: %s; rel. rms error vs BF16 %.2f %% (groups of 32: %.2f %%)\n", m.name.c_str(),
                    bad_w, bad_q, bad_d, bad_cases, cases, fail ? "FAIL" : "ok", 100 * std::sqrt(e2 / r2), 100 * std::sqrt(g2 / r2));
        if (fail) ++g_fail;
    }
    if (!check_only)
        for (const int N : ns) {
            const double fl = 2.0 * m.M * m.K * N;
            constexpr int P = 4, R = 5;
            std::vector<std::pair<std::string, std::function<void(cudaStream_t)>>> v;
            v.push_back({"groups' tiles", [&](cudaStream_t s) { CK(prod8g_rows(m.k8(), q, m.K, xs, y, m.M, N, nullptr, s, true)); }});
            v.push_back({"row tiles", [&](cudaStream_t s) { CK(k8r_prod(k, q, m.K, xs, y, m.M, N, nullptr, s)); }});
            if (m.M > 64)
                v.push_back({"row tiles, f16 from row 64", [&](cudaStream_t s) {
                                 CK(k8r_prod(k, q, m.K, xs, y, m.M, N, nullptr, s, true, Y16{reinterpret_cast<uint16_t*>(y + 64), 2 * m.M, 64}));
                             }});
            K8Matrix k1 = k;
            k1.M = m.gated;
            if (m.gated) {
                v.push_back({"gated rows alone", [&](cudaStream_t s) {
                                 CK(k8r_gated(k1, q, m.K, xs, reinterpret_cast<uint16_t*>(y), m.gated / 2, N, nullptr, s));
                             }});
                v.push_back({"gated and plain row tiles", [&](cudaStream_t s) {
                                 float* f = y + static_cast<size_t>(N) * m.gated / 4;   // behind the unit's bf16 outputs
                                 CK(k8r_gated(k, q, m.K, xs, reinterpret_cast<uint16_t*>(y), m.gated / 2, N, nullptr, s, true,
                                              MoreRows{f, m.M - m.gated, m.gated}));
                             }});
            }
            v.push_back({"groups' codes", [&](cudaStream_t s) { CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s)); }});
            v.push_back({"row codes", [&](cudaStream_t s) { CK(k8r_rows(x, m.K, m.K, q, m.K, xs, N, nullptr, s)); }});
            std::vector<std::vector<double>> t(v.size());
            for (int it = 0; it < R; ++it)
                for (size_t i = 0; i < v.size(); ++i)
                    t[i].push_back(kt::time_graph([&](cudaStream_t s) {
                                       for (int j = 0; j < P; ++j) v[i].second(s);
                                   }, 4).median_ms * 1000 / P);
            std::printf("A8R %-43s N=%d (median of %d):", m.name.c_str(), N, R);
            for (size_t i = 0; i < v.size(); ++i) {
                std::sort(t[i].begin(), t[i].end());
                std::printf(" | %s %.1f us", v[i].first.c_str(), t[i][R / 2]);
                if (v[i].first.find("tiles") != std::string::npos) std::printf(" (%.1f TFLOPS)", fl / t[i][R / 2] / 1e6);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    CK(cudaFree(x));
    CK(cudaFree(w8));
    CK(cudaFree(q));
    CK(cudaFree(xs));
    CK(cudaFree(y));
    CK(cudaFree(nl));
}

// Whole-number steps per 64 values (k8m.h): the reciprocal behind the codes for every step there is, codes and steps of the row
// pass and the product (every shape, f32 and BF16 outputs, chunks around a tile's rows, live counts below the chunk with nothing
// written beyond, behind a writer that publishes its rows bit by bit) against the host, bit for bit; the unit made from the
// weights against the rows that make the sums as large as they can get; the error beside the one of the groups of 32; then the
// speed against the groups' tiles, in SM cycles and in time.
__global__ void inverse_kernel(float* out) {
    for (int m = threadIdx.x + 1; m < 65536; m += blockDim.x) out[m] = k8m::inverse(static_cast<uint32_t>(m), 1.f);
}
// A writer as the scan is one: CTA w copies its share of every row's codes and steps, 8 rows at a time, and publishes them.
__global__ void codes_writer_kernel(const int8_t* sq, int8_t* q, const uint16_t* sm, uint16_t* qm, int ldm, int K, int rows, unsigned* done, int ns) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int w = blockIdx.x, cols = K / gridDim.x, G = K / 64;
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int nr = min(8, rows - r0);
        for (int i = threadIdx.x; i < nr * cols; i += blockDim.x) {
            const size_t o = static_cast<size_t>(r0 + i / cols) * K + static_cast<size_t>(w) * cols + i % cols;
            q[o] = sq[o];
        }
        for (int i = threadIdx.x; i < nr * G; i += blockDim.x) {
            const int gr = i % G;
            if (gr % static_cast<int>(gridDim.x) == w) qm[static_cast<size_t>(gr) * ldm + r0 + i / G] = sm[static_cast<size_t>(gr) * ldm + r0 + i / G];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned v = r0 + 8 >= rows ? kRowsDone : static_cast<unsigned>(r0 + nr);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(done + w), "r"(v) : "memory");
        }
        if (ns > 0) __nanosleep(ns);
    }
    if (rows <= 0 && threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(done + w), "r"(kRowsDone) : "memory");
}
// A writer that has finished: a gated product behind it never waits
__global__ void open_gate_kernel(unsigned* done, int n) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    for (int i = threadIdx.x; i < n; i += blockDim.x) done[i] = kRowsDone;
}
// The cycle counter and the time of every SM (one CTA fits on each)
__global__ void stamp_kernel(unsigned long long* out) {
    extern __shared__ uint8_t fill[];
    if (threadIdx.x) return;
    unsigned sm;
    unsigned long long t;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    fill[0] = 1;
    out[2 * sm] = clock64(), out[2 * sm + 1] = t;
    __nanosleep(3000);
}
struct Cycles {
    double mcyc = 0, us = 0;
};
// f(stream, i) for i < calls in one graph between two stamps, `reps` times; the median per call
Cycles time_cycles(const std::function<void(cudaStream_t, int)>& f, int calls, int reps) {
    constexpr int kSm = 256;
    unsigned long long* st;
    CK(cudaMalloc(&st, 2 * 2 * kSm * 8));
    CK(cudaFuncSetAttribute(stamp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 90000));
    CK(cudaDeviceSynchronize());
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    stamp_kernel<<<fp4::gpu::kSMs, 32, 90000, s>>>(st);
    CK(cudaGetLastError());
    for (int i = 0; i < calls; ++i) f(s, i);
    stamp_kernel<<<fp4::gpu::kSMs, 32, 90000, s>>>(st + 2 * kSm);
    CK(cudaGetLastError());
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    std::vector<double> cy, us;
    for (int r = 0; r < reps; ++r) {
        CK(cudaMemset(st, 0, 2 * 2 * kSm * 8));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        const std::vector<unsigned long long> h = kt::dev_download(st, 2 * 2 * kSm);
        std::vector<double> c;
        unsigned long long t0 = ~0ull, t1 = 0;
        for (int i = 0; i < kSm; ++i) {
            const unsigned long long c0 = h[2 * i], c1 = h[2 * (kSm + i)];
            if (h[2 * i + 1]) t0 = std::min(t0, h[2 * i + 1]);
            if (h[2 * (kSm + i) + 1]) t1 = std::max(t1, h[2 * (kSm + i) + 1]);
            if (c0 && c1 > c0) c.push_back(static_cast<double>(c1 - c0));
        }
        if (c.empty()) continue;
        std::sort(c.begin(), c.end());
        cy.push_back(c[c.size() / 2] / calls / 1e6), us.push_back(static_cast<double>(t1 - t0) / calls / 1e3);
    }
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(s));
    CK(cudaFree(st));
    if (cy.empty()) return {};
    std::sort(cy.begin(), cy.end()), std::sort(us.begin(), us.end());
    return {cy[cy.size() / 2], us[us.size() / 2]};
}
void a8m(Mat& m, const std::vector<int>& ns, bool check, bool speed) {
    constexpr int B = 100, kCap = 600, kCalls = 4;   // B different rows, repeated
    if (m.K % 2048) return;
    const int nmax = !speed ? kCap : std::max(*std::max_element(ns.begin(), ns.end()), kCap), ldm = (nmax + 7) & ~7;
    const size_t K = m.K, M = m.M, G = K / 64;
    const StepUnit u(1.f / 8192);
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * K);
    kt::Rng rng{78};
    for (size_t i = 0; i < B * K; ++i) hx[i] = kt::f_to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 8.0 : 1.0)));
    for (size_t c = 0; c < K; ++c) hx[5 * K + c] = 0, hx[7 * K + c] = kt::f_to_bf16(1e-30f * (static_cast<int>(c % 32) - 15));   // zeros; tiny
    for (size_t c = 64; c < 128; ++c) hx[6 * K + c] = 0;                                                                             // a group of zeros
    hx[8 * K + 300] = kt::f_to_bf16(100.f);                                                                                          // one value far above the others
    for (size_t n = B; n < static_cast<size_t>(nmax); ++n) std::memcpy(&hx[n * K], &hx[n % B * K], K * 2);
    uint16_t* x = kt::dev_upload(hx);
    int8_t *q, *q0;
    uint16_t *qm, *qm0;
    float *xs, *y;
    int* nl;
    unsigned* words;
    CK(cudaMalloc(&q, static_cast<size_t>(nmax) * K));
    CK(cudaMalloc(&q0, static_cast<size_t>(kCap) * K));
    CK(cudaMalloc(&qm, static_cast<size_t>(ldm) * G * 2));
    CK(cudaMalloc(&qm0, static_cast<size_t>(ldm) * G * 2));
    CK(cudaMalloc(&xs, static_cast<size_t>(nmax) * (K / 32) * 4));   // the groups' scales (speed, error)
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * M * 4));
    CK(cudaMalloc(&nl, 4));
    CK(cudaMalloc(&words, kCalls * 64 * 4));
    CK(cudaMemset(words, 0, kCalls * 64 * 4));
    const K8Matrix k = m.k8();
    const RowGate gate{words, 32, words + 32};
    const Y16 yb{reinterpret_cast<uint16_t*>(y), m.M, 0, true};
    if (check) {
        float* inv;
        CK(cudaMalloc(&inv, 65536 * 4));
        inverse_kernel<<<1, 256>>>(inv);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        const std::vector<float> hi = kt::dev_download(inv, 65536);
        CK(cudaFree(inv));
        size_t bad_i = 0, bad_q = 0;
        for (int i = 1; i < 65536; ++i) bad_i += hi[i] != 1.f / static_cast<float>(i);
        std::vector<int8_t> aq(B * K), wq(M * K);
        std::vector<uint16_t> am(B * G);
        for (size_t n = 0; n < B; ++n)
            for (size_t gr = 0; gr < G; ++gr) {
                const uint16_t* v = &hx[n * K + 64 * gr];
                float a = 0.f;
                for (int i = 0; i < 64; ++i) a = std::max(a, std::fabs(kt::bf16_to_f(v[i])));
                const volatile float p = a * u.per;
                const int st = std::max(1, static_cast<int>(std::ceil(p)));
                am[n * G + gr] = static_cast<uint16_t>(std::min(st, 65535));
                const float iv = 1.f / static_cast<float>(st) * u.per_unit;
                for (int i = 0; i < 64; ++i)
                    aq[n * K + 64 * gr + i] = static_cast<int8_t>(std::nearbyint(static_cast<double>(kt::bf16_to_f(v[i])) * iv));
            }
        for (size_t r = 0; r < M; ++r)
            for (size_t c = 0; c < K; ++c) wq[r * K + c] = static_cast<int8_t>(static_cast<int>(m.h8[k8_offset(static_cast<int>(r), static_cast<int>(c), m.K)]) - 128);
        auto rows_case = [&](int cap, int live) {   // the row pass: live rows == the host, nothing beyond them
            CK(cudaMemset(q, 0x55, static_cast<size_t>(kCap) * K));
            CK(cudaMemset(qm, 0x55, static_cast<size_t>(ldm) * G * 2));
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(k8m_rows(x, m.K, m.K, u, q, m.K, qm, ldm, cap, live < cap ? nl : nullptr, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<int8_t> dq = kt::dev_download(q, static_cast<size_t>(kCap) * K);
            const std::vector<uint16_t> dm = kt::dev_download(qm, static_cast<size_t>(ldm) * G);
            for (size_t n = 0; n < kCap; ++n) {
                const bool on = n < static_cast<size_t>(live);
                for (size_t gr = 0; gr < G; ++gr) bad_q += dm[gr * ldm + n] != (on ? am[n % B * G + gr] : 0x5555);
                for (size_t c = 0; c < K; ++c) bad_q += dq[n * K + c] != (on ? aq[n % B * K + c] : 0x55);
            }
        };
        rows_case(1, 1), rows_case(300, 77), rows_case(kCap, kCap);
        CK(cudaMemcpy(q0, q, static_cast<size_t>(kCap) * K, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(qm0, qm, static_cast<size_t>(ldm) * G * 2, cudaMemcpyDeviceToDevice));
        std::vector<float> ref(B * M);
        int64_t top = 0;
        for (size_t n = 0; n < B; ++n)
            for (size_t r = 0; r < M; ++r) {
                int64_t s = 0;
                for (size_t gr = 0; gr < G; ++gr) {
                    int d = 0;
                    for (size_t c = 64 * gr; c < 64 * gr + 64; ++c) d += static_cast<int>(aq[n * K + c]) * wq[r * K + c];
                    s += static_cast<int64_t>(d) * am[n * G + gr];
                }
                top = std::max<int64_t>(top, s < 0 ? -s : s);
                const float f = m.hs[r] * u.unit;
                ref[n * M + r] = static_cast<float>(static_cast<int32_t>(s)) * f;
            }
        std::vector<uint16_t> ref16(B * M);
        for (size_t i = 0; i < B * M; ++i) ref16[i] = kt::f_to_bf16(ref[i]);
        int cases = 0, bad_cases = 0;
        auto cmp = [&](int live, const char* what, int shape, bool b16) {
            CK(cudaDeviceSynchronize());
            const std::vector<float> hy = b16 ? std::vector<float>() : kt::dev_download(y, static_cast<size_t>(kCap) * M);
            const std::vector<uint16_t> hb = b16 ? kt::dev_download(yb.p, static_cast<size_t>(kCap) * M) : std::vector<uint16_t>();
            const std::vector<unsigned> wv = kt::dev_download(words, 64);
            size_t bad = 0;
            for (size_t n = 0; n < kCap; ++n)
                for (size_t r = 0; r < M; ++r) {
                    const size_t i = n * M + r, j = n % B * M + r;
                    const bool on = n < static_cast<size_t>(live);
                    if (b16) bad += hb[i] != (on ? ref16[j] : 0xffff);
                    else bad += on ? std::memcmp(&hy[i], &ref[j], 4) != 0 : !std::isnan(hy[i]);
                }
            for (unsigned w : wv) bad += w != 0;
            ++cases;
            if (bad && ++bad_cases <= 8) std::printf("  %s, shape %d%s, %d live: %zu values or words differ\n", what, shape, b16 ? ", BF16" : "", live, bad);
            if (bad) CK(cudaMemset(words, 0, 64 * 4));
        };
        struct Case {
            int cap, live;
        };
        const Case cs[] = {{1, 1}, {8, 3}, {64, 64}, {128, 128}, {255, 255}, {256, 256}, {257, 257}, {kCap, kCap}, {kCap, 77}, {kCap, 256}, {kCap, 513}, {kCap, 0}};
        for (const Case& c : cs)
            for (const int shape : {1, 2})
                for (const bool b16 : {false, true}) {
                    CK(cudaMemset(y, 0xff, static_cast<size_t>(kCap) * M * 4));
                    CK(cudaMemcpy(nl, &c.live, 4, cudaMemcpyHostToDevice));
                    CK(k8m_prod(k, q0, m.K, qm0, ldm, u, b16 ? nullptr : y, m.M, c.cap, c.live < c.cap ? nl : nullptr, nullptr, false, nullptr,
                                b16 ? yb : Y16{}, shape));
                    cmp(c.live, "no gate", shape, b16);
                }
        for (const Case& c : cs)
            for (const int shape : {1, 2})
                for (const int form : {0, 1, 3}) {   // bit 0: a PDL graph, bit 1: BF16 rows
                    const bool graph = form & 1, b16 = form & 2;
                    CK(cudaMemset(q, 0x55, static_cast<size_t>(kCap) * K));
                    CK(cudaMemset(qm, 0x55, static_cast<size_t>(ldm) * G * 2));
                    CK(cudaMemset(y, 0xff, static_cast<size_t>(kCap) * M * 4));
                    CK(cudaMemcpy(nl, &c.live, 4, cudaMemcpyHostToDevice));
                    CK(cudaDeviceSynchronize());
                    auto rec = [&](cudaStream_t s) {
                        codes_writer_kernel<<<32, 128, 0, s>>>(q0, q, qm0, qm, ldm, m.K, c.live, words, 3000);
                        CK(cudaGetLastError());
                        CK(k8m_prod(k, q, m.K, qm, ldm, u, b16 ? nullptr : y, m.M, c.cap, c.live < c.cap ? nl : nullptr, s, graph, &gate,
                                    b16 ? yb : Y16{}, shape));
                    };
                    if (graph) kt::run_graph_once(rec);
                    else rec(nullptr);
                    cmp(c.live, graph ? "behind a writer, PDL graph" : "behind a writer, stream order", shape, b16);
                }
        for (const int live : {kCap, 300}) {   // behind the row pass, in a graph
            CK(cudaMemset(y, 0xff, static_cast<size_t>(kCap) * M * 4));
            CK(cudaMemset(q, 0x55, static_cast<size_t>(kCap) * K));
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            kt::run_graph_once([&](cudaStream_t s) {
                CK(k8m_rows(x, m.K, m.K, u, q, m.K, qm, ldm, kCap, nl, s));
                CK(k8m_prod(k, q, m.K, qm, ldm, u, y, m.M, kCap, nl, s));
            });
            cmp(live, "behind the row pass, PDL graph", 0, false);
        }
        // The unit: limits that differ by a factor of 4 within a block, the bound against the host's, and with the unit made
        // from it the row that drives a weight row's sum to the bound: its codes' exact sum fits in 32 bits, not in 30.
        int bad_u = 0;
        double worst[2] = {0, 0}, gain = 0;
        void* work;
        CK(cudaMalloc(&work, kUnitWork));
        for (const int n : {128, 256}) {
            std::vector<float> lim(K);
            for (float& l : lim) l = static_cast<float>(3.0 * std::exp2(2.0 * rng.uni()));
            StepUnit un;
            float got = 0.f;
            CK(k8m_unit(k, lim, n, work, nullptr, &un, &got));
            double want = 0;
            size_t at = 0;
            for (size_t r = 0; r < M; ++r) {
                double v = 0;
                for (size_t b0 = 0; b0 < K; b0 += n) {
                    double a2 = 0, q2 = 0, t = 0;
                    for (size_t c = b0; c < b0 + n; ++c) {
                        const double w = wq[r * K + c];
                        a2 += w * lim[c] * w * lim[c], q2 += w * w, t = std::max(t, static_cast<double>(lim[c]));
                    }
                    v += std::sqrt(a2) * (1 + 1.0 / 256) + std::sqrt(q2) * t * 8 / 254;
                }
                if (v > want) want = v, at = r;
            }
            int64_t sum = 0;
            for (size_t b0 = 0; b0 < K; b0 += n) {
                double a2 = 0;
                for (size_t c = b0; c < b0 + n; ++c) a2 += std::pow(static_cast<double>(wq[at * K + c]) * lim[c], 2);
                for (size_t g0 = b0; g0 < b0 + n; g0 += 64) {
                    float x64[64], a = 0.f;
                    for (int i = 0; i < 64; ++i) {
                        x64[i] = kt::bf16_to_f(kt::f_to_bf16(static_cast<float>(wq[at * K + g0 + i] * static_cast<double>(lim[g0 + i]) * lim[g0 + i] / std::sqrt(a2))));
                        a = std::max(a, std::fabs(x64[i]));
                    }
                    const volatile float p = a * un.per;
                    const int st = std::max(1, static_cast<int>(std::ceil(p)));
                    for (int i = 0; i < 64; ++i) sum += static_cast<int64_t>(std::nearbyint(x64[i] * static_cast<double>(1.f / st * un.per_unit))) * wq[at * K + g0 + i] * st;
                }
            }
            worst[n / 256] = static_cast<double>(sum) / 2147483648.0;
            bad_u += std::fabs(got / want - 1) > 1e-5 || sum >= 2147483648ll || sum < 1073741824ll / 100 * 95;
        }
        {   // the gain of the first 256 weight rows against 200 steps of the power method, which come from below
            std::vector<float> d(K);
            for (float& v : d) v = static_cast<float>(0.5 + rng.uni());
            uint16_t* da = kt::dev_upload(std::vector<uint16_t>(m.w.begin(), m.w.begin() + 256 * K));
            float got = 0.f;
            CK(k8m_gain(da, d, work, nullptr, &got));
            CK(cudaFree(da));
            std::vector<double> a(256 * K), v(256, 1.0), t(K);
            for (size_t i = 0; i < 256 * K; ++i) a[i] = static_cast<double>(kt::bf16_to_f(m.w[i])) * d[i % K];
            double g2 = 0;
            for (int it = 0; it < 200; ++it) {
                std::fill(t.begin(), t.end(), 0.0);
                for (size_t i = 0; i < 256; ++i)
                    for (size_t c = 0; c < K; ++c) t[c] += v[i] * a[i * K + c];
                double len = 0;
                for (size_t i = 0; i < 256; ++i) {
                    v[i] = 0;
                    for (size_t c = 0; c < K; ++c) v[i] += a[i * K + c] * t[c];
                    len += v[i] * v[i];
                }
                g2 = std::sqrt(len);
                for (double& e : v) e /= g2;
            }
            gain = got / std::sqrt(g2);
            bad_u += !(gain > 0.9999 && gain < 1.19);
        }
        CK(cudaFree(work));
        double e2 = 0, g2 = 0, r2 = 0;   // rows 9..16 against double sums of the original weights; the groups of 32 beside it
        CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, 17, nullptr, nullptr, false));
        CK(prod8g(k, q, m.K, xs, y, m.M, 17, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        const std::vector<float> hg = kt::dev_download(y, 17 * M);
        for (size_t n = 9; n < 17; ++n)
            for (size_t r = 0; r < M; ++r) {
                double d = 0;
                for (size_t c = 0; c < K; ++c) d += static_cast<double>(kt::bf16_to_f(m.w[r * K + c])) * kt::bf16_to_f(hx[n * K + c]);
                e2 += (ref[n * M + r] - d) * (ref[n * M + r] - d), g2 += (hg[n * M + r] - d) * (hg[n * M + r] - d), r2 += d * d;
            }
        std::printf("CHECK %-48s whole-number steps: %zu reciprocals, %zu codes or steps differ from the host, %d of %d product cases, %d of 3 "
                    "units: %s; the largest sums a unit allows %.2f and %.2f of 32 bits, here 2^%.1f; gain x %.3f; rel. rms error vs BF16 %.2f %% (groups of 32: %.2f %%)\n",
                    m.name.c_str(), bad_i, bad_q, bad_cases, cases, bad_u, bad_i || bad_q || bad_cases || bad_u ? "FAIL" : "ok", worst[0], worst[1],
                    std::log2(static_cast<double>(top)), gain, 100 * std::sqrt(e2 / r2), 100 * std::sqrt(g2 / r2));
        std::fflush(stdout);
        if (bad_i || bad_q || bad_cases || bad_u) ++g_fail;
    }
    if (speed)
        for (const int N : ns) {
            const double fl = 2.0 * m.M * m.K * N;
            CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));   // for its scales
            CK(k8m_rows(x, m.K, m.K, u, q, m.K, qm, ldm, N, nullptr, nullptr, false));
            CK(cudaDeviceSynchronize());
            std::vector<std::pair<std::string, std::function<void(cudaStream_t, int)>>> v;
            // a gate per call: with programmatic launches a call starts while the one before still counts in its own
            auto open = [&](cudaStream_t s, int i) {
                CK(prodcore::launch(open_gate_kernel, 1, 32, 0, s, true, words + 64 * i, 32));
                return RowGate{words + 64 * i, 32, words + 64 * i + 32};
            };
            const bool gated = N > 64;   // below, the groups of 32 are a loop over the rows, which takes no gate
            if (gated)
                v.push_back({"groups of 32, gated", [&](cudaStream_t s, int i) {
                                 const RowGate g = open(s, i);
                                 CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true, {}, &g));
                             }});
            v.push_back({"groups of 32", [&](cudaStream_t s, int) { CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true)); }});
            if (gated) {
                for (const int shape : {1, 2})
                    v.push_back({"steps, gated, shape " + std::to_string(shape), [&, shape](cudaStream_t s, int i) {
                                     const RowGate g = open(s, i);
                                     CK(k8m_prod(k, q, m.K, qm, ldm, u, y, m.M, N, nullptr, s, true, &g, {}, shape));
                                 }});
                v.push_back({"steps, gated, to BF16", [&](cudaStream_t s, int i) {
                                 const RowGate g = open(s, i);
                                 CK(k8m_prod(k, q, m.K, qm, ldm, u, nullptr, 0, N, nullptr, s, true, &g, yb));
                             }});
            }
            for (const int shape : {1, 2})
                v.push_back({"steps, shape " + std::to_string(shape), [&, shape](cudaStream_t s, int) {
                                 CK(k8m_prod(k, q, m.K, qm, ldm, u, y, m.M, N, nullptr, s, true, nullptr, {}, shape));
                             }});
            constexpr int R = 5;
            std::vector<std::vector<double>> c(v.size()), t(v.size());
            for (int it = 0; it < R; ++it)
                for (size_t j = 0; j < v.size(); ++j) {
                    const size_t i = (j + it * 3) % v.size();
                    const Cycles z = time_cycles(v[i].second, kCalls, 3);
                    c[i].push_back(z.mcyc), t[i].push_back(z.us);
                }
            std::printf("A8M %s N=%d, median of %d rounds: M cycles, us, GHz, products per cycle and SM; against the first of its kind\n", m.name.c_str(), N, R);
            for (size_t i = 0; i < v.size(); ++i) {
                std::sort(c[i].begin(), c[i].end()), std::sort(t[i].begin(), t[i].end());
                const double cy = c[i][R / 2], us = t[i][R / 2];
                const size_t b = gated && v[i].first.find("gated") == std::string::npos ? 1 : 0;
                std::printf("  %-28s %7.3f  %8.1f  %5.2f  %.3f  %+6.1f %% cycles  %+6.1f %% time   [%.3f .. %.3f]\n", v[i].first.c_str(), cy, us, cy * 1000 / us,
                            fl / 8192 / (cy * 1e6) / fp4::gpu::kSMs, 100 * (cy / c[b][R / 2] - 1), 100 * (us / t[b][R / 2] - 1), c[i].front(), c[i].back());
            }
            std::fflush(stdout);
        }
    CK(cudaFree(x));
    CK(cudaFree(q));
    CK(cudaFree(q0));
    CK(cudaFree(qm));
    CK(cudaFree(qm0));
    CK(cudaFree(xs));
    CK(cudaFree(y));
    CK(cudaFree(nl));
    CK(cudaFree(words));
}

// W8A8 groups at 1..32 rows with the staged rows (k8.cu stg8) against the per-tile loop: every value bit for bit (n =
// 1..32, caps of 1 and 3 clusters, so a cluster runs several tile groups, n_live, row0, a PDL graph), rows past n
// untouched; then (unless check_only) the time per call of both in a PDL graph over >= 512 MB of weight copies, the
// forms interleaved over `rounds` rounds, median of each round's best of 5 graph runs.
void stg(Mat& m, int rounds, bool check_only) {
    const int kg = m.K / 32, N = 64;
    const K8Matrix k = m.k8();
    std::vector<uint16_t> hx(static_cast<size_t>(N) * m.K);
    kt::Rng rng{4242};
    for (auto& v : hx) v = kt::f_to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 8.0 : 1.0)));
    for (int c = 32; c < 64; ++c) hx[static_cast<size_t>(6) * m.K + c] = 0;   // an all-zero group
    uint16_t* x = kt::dev_upload(hx);
    int8_t* q;
    float *xs, *yr, *yt;
    int* nl;
    CK(cudaMalloc(&q, static_cast<size_t>(N) * m.K));
    CK(cudaMalloc(&xs, static_cast<size_t>(N) * kg * 4));
    CK(cudaMalloc(&yr, static_cast<size_t>(N) * m.M * 4));
    CK(cudaMalloc(&yt, static_cast<size_t>(N) * m.M * 4));
    CK(cudaMalloc(&nl, 4));
    CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));
    const Prod8Launch loop{0, 0, 0, -1};
    if (!prod8g_staged_fits(k, 32)) {
        std::printf("STG %-44s C%d: the staged form does not fit (K / 64 / chains = %d)\n", m.name.c_str(), k.chains,
                    m.K / 64 / k.chains);
    } else {
        // reference: the loop on all 64 rows as two 32-row calls
        CK(cudaMemset(yr, 0xff, static_cast<size_t>(N) * m.M * 4));
        CK(prod8g(k, q, m.K, xs, yr, m.M, 32, nullptr, nullptr, false, 0, loop));
        CK(prod8g(k, q, m.K, xs, yr, m.M, 32, nullptr, nullptr, false, 32, loop));
        CK(cudaDeviceSynchronize());
        const std::vector<float> ref = kt::dev_download(yr, static_cast<size_t>(N) * m.M);
        int cases = 0, bad_cases = 0;
        // rows r0 .. r0 + n - 1 must equal the reference, every other value must stay 0xffffffff
        auto cmp = [&](int r0, int n, const char* what) {
            CK(cudaDeviceSynchronize());
            const std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(N) * m.M);
            size_t bad = 0, extra = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                const size_t row = i / m.M;
                if (row >= static_cast<size_t>(r0) && row < static_cast<size_t>(r0 + n)) bad += std::memcmp(&y[i], &ref[i], 4) != 0;
                else {
                    uint32_t u;
                    std::memcpy(&u, &y[i], 4);
                    extra += u != 0xffffffffu;
                }
            }
            ++cases;
            if ((bad || extra) && ++bad_cases <= 5)
                std::printf("  %s: %s, rows %d..%d: %zu differ, %zu written beyond\n", m.name.c_str(), what, r0, r0 + n - 1,
                            bad, extra);
        };
        for (int n = 1; n <= 32; ++n)
            for (int cap : {0, 1, 3, -4}) {   // -4: 4 steps per weight load
                CK(cudaMemset(yt, 0xff, static_cast<size_t>(N) * m.M * 4));
                CK(prod8g(k, q, m.K, xs, yt, m.M, n, nullptr, nullptr, false, 0,
                          Prod8Launch{0, cap < 0 ? 4 : 0, 0, 1, cap < 0 ? 0 : cap}));
                cmp(0, n, cap > 0 ? "cap" : cap < 0 ? "staged G4" : "staged");
            }
        // n_live (read after the wait), row0 (a slice of a larger live count), in stream order and in a PDL graph
        struct Live {
            int r0, ncap, live;
        };
        for (const Live c : {Live{0, 32, 21}, Live{0, 32, 5}, Live{0, 16, 40}, Live{8, 24, 29}, Live{32, 32, 50}, Live{16, 16, 3}})
            for (int pdl = 0; pdl < 2; ++pdl) {
                CK(cudaMemcpy(nl, &c.live, 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(yt, 0xff, static_cast<size_t>(N) * m.M * 4));
                auto call = [&](cudaStream_t s) {
                    CK(prod8g(k, q, m.K, xs, yt, m.M, c.ncap, nl, s, pdl != 0, c.r0, Prod8Launch{0, 0, 0, 1}));
                };
                if (pdl) kt::run_graph_once(call);
                else call(nullptr);
                cmp(c.r0, std::max(0, std::min(c.ncap, c.live - c.r0)), pdl ? "n_live, PDL graph" : "n_live");
            }
        std::printf("CHECK %-48s W8A8 groups, staged rows (C%d): %d cases == the loop: %s\n", m.name.c_str(), k.chains,
                    cases, bad_cases ? "FAIL" : "ok");
        if (bad_cases) ++g_fail;
    }
    if (!check_only && prod8g_staged_fits(k, 32)) {
        const size_t b8 = k8_bytes(m.M, m.K);
        const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1));
        uint8_t* p8;
        CK(cudaMalloc(&p8, b8 * P8));
        for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
        const double floor_us = static_cast<double>(b8) / 272e3;   // the weight bytes at 272 GB/s
        for (int n : {8, 16, 24, 32}) {
            const Prod8Launch forms[3] = {loop, Prod8Launch{0, 0, 0, 1}, Prod8Launch{0, 4, 0, 1}};
            std::vector<double> t[3];
            for (int r = 0; r < rounds; ++r)
                for (int f = 0; f < 3; ++f) {
                    K8Matrix kk = k;
                    const kt::Timing tm = kt::time_graph([&](cudaStream_t s) {
                        for (int i = 0; i < P8; ++i) {
                            kk.w = p8 + b8 * i;
                            kk.scale = reinterpret_cast<const float*>(kk.w + static_cast<size_t>(m.M) * m.K);
                            CK(prod8g(kk, q, m.K, xs, yt, m.M, n, nullptr, s, true, 0, forms[f]));
                        }
                    }, 5);
                    t[f].push_back(1000.0 * tm.best_ms / P8);
                }
            for (auto& v : t) std::sort(v.begin(), v.end());
            const double a = t[0][rounds / 2], b = t[1][rounds / 2], b4 = t[2][rounds / 2];
            std::printf("STG %-44s C%d N=%-2d loop %.2f us, staged %.2f us (%+.1f %%), staged G4 %.2f us (%+.1f %%); floor "
                        "%.2f us\n", m.name.c_str(), k.chains, n, a, b, 100.0 * (b / a - 1), b4, 100.0 * (b4 / a - 1), floor_us);
            std::fflush(stdout);
        }
        CK(cudaFree(p8));
    }
    CK(cudaFree(x));
    CK(cudaFree(q));
    CK(cudaFree(xs));
    CK(cudaFree(yr));
    CK(cudaFree(yt));
    CK(cudaFree(nl));
}

// Sweep: chains (the K-plan: legal for any fixed choice), steps per load, groups per CTA; us per product.
void sweep(Mat& m) {
    const size_t b8 = k8_bytes(m.M, m.K);
    const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1));
    uint8_t* p8;
    CK(cudaMalloc(&p8, b8 * P8));
    for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
    float *x, *y;
    CK(cudaMalloc(&x, 32ull * m.K * 4));
    CK(cudaMemset(x, 0, 32ull * m.K * 4));
    CK(cudaMalloc(&y, 32ull * m.M * 4));
    for (int N : {1, 8, 16}) {
        std::printf("SWEEP %-40s N=%d:", m.name.c_str(), N);
        for (int C : {1, 2, 4, 8})
            for (int G : {2, 4, 8})
                for (int groups : {1, 2, 4, 8}) {
                    const int S = m.K / 64 / C;
                    if (S % G || C * groups > 8 || S < 2) continue;
                    K8Matrix k = m.k8();
                    k.chains = C;
                    const kt::Timing t8 = kt::time_graph([&](cudaStream_t s) {
                        for (int i = 0; i < P8; ++i) {
                            k.w = p8 + b8 * i;
                            k.scale = reinterpret_cast<const float*>(k.w + static_cast<size_t>(m.M) * m.K);
                            CK(prod8(k, XFmt::f32, x, m.K, y, m.M, N, nullptr, s, true, 0, Prod8Launch{groups, G}));
                        }
                    });
                    std::printf(" C%dG%dR%d %.1f", C, G, groups, 1000 * t8.best_ms / P8);
                }
        std::printf("\n");
    }
    CK(cudaFree(p8));
    CK(cudaFree(x));
    CK(cudaFree(y));
}

// CTAs per SM and launch shape at the matrix's own K-plan (bits fixed): each candidate against one CTA per SM,
// interleaved over `rounds` rounds, median of each round's best of 5 graph runs. Rows below 16 as f32, from 16 as bf16
// (the engine's kX16Rows).
void occ(Mat& m, int rounds) {
    const size_t b8 = k8_bytes(m.M, m.K);
    const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1));
    uint8_t* p8;
    CK(cudaMalloc(&p8, b8 * P8));
    for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
    float *x, *y;
    CK(cudaMalloc(&x, 32ull * m.K * 4));
    CK(cudaMemset(x, 0, 32ull * m.K * 4));
    CK(cudaMalloc(&y, 32ull * m.M * 4));
    const K8Matrix k0 = m.k8();
    const int C = k0.chains, S = m.K / 64 / C, dg = C >= 8 ? 1 : 8 / C;
    struct Cfg {
        const char* name;
        Prod8Launch L;
    };
    std::vector<Cfg> cfgs = {{"one/SM", {dg, 2, 1}}, {"free", {dg, 2, 2}}, {"g1", {1, 2, 2}}};
    if (dg > 2) cfgs.push_back({"g2", {2, 2, 2}});
    if (S % 4 == 0) cfgs.push_back({"G4", {dg, 4, 2}}), cfgs.push_back({"g1G4", {1, 4, 2}});
    for (int N : {1, 2, 4, 8, 16, 24, 32}) {
        const XFmt xf = N >= 16 ? XFmt::x16 : XFmt::f32;
        std::vector<std::vector<double>> t(cfgs.size());
        for (int r = 0; r < rounds; ++r)
            for (size_t c = 0; c < cfgs.size(); ++c) {
                K8Matrix k = k0;
                const kt::Timing tm = kt::time_graph([&](cudaStream_t s) {
                    for (int i = 0; i < P8; ++i) {
                        k.w = p8 + b8 * i;
                        k.scale = reinterpret_cast<const float*>(k.w + static_cast<size_t>(m.M) * m.K);
                        CK(prod8(k, xf, x, m.K, y, m.M, N, nullptr, s, true, 0, cfgs[c].L));
                    }
                }, 5);
                t[c].push_back(1000.0 * tm.best_ms / P8);
            }
        std::printf("OCC %-40s C%d N=%-2d", m.name.c_str(), C, N);
        double base = 0;
        for (size_t c = 0; c < cfgs.size(); ++c) {
            std::sort(t[c].begin(), t[c].end());
            const double med = t[c][t[c].size() / 2];
            if (c == 0) base = med;
            std::printf("  %s %.2f us", cfgs[c].name, med);
            if (c) std::printf(" (%+.1f%%)", 100.0 * (base / med - 1));
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    CK(cudaFree(p8));
    CK(cudaFree(x));
    CK(cudaFree(y));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    kt::Ckpt ck(FP4_REPO_DIR);
    std::vector<Mat> mats;
    const std::string g0 = "model.language_model.layers.0.linear_attn.";
    mats.push_back(load_stack(ck, "layer 0 GDN in_proj [a; b; qkv; z] (fused)",
                              {{g0 + "in_proj_a.weight", 32}, {g0 + "in_proj_b.weight", 32}, {g0 + "in_proj_qkv.weight", 8192},
                               {g0 + "in_proj_z.weight", 4096}},
                              2048));
    mats.push_back(load_mat(ck, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 8192, 2048));
    mats.push_back(load_mat(ck, "model.language_model.layers.0.linear_attn.out_proj.weight", 2048, 4096));
    mats.push_back(load_mat(ck, "model.language_model.layers.3.self_attn.k_proj.weight", 512, 2048));
    mats.push_back(load_mat(ck, "model.language_model.layers.3.self_attn.o_proj.weight", 2048, 4096));
    for (Mat& m : mats) quantize(m);
    if (mode == "all" || mode == "check")
        for (Mat& m : mats) check(m);
    if (mode == "all" || mode == "speed")
        for (Mat& m : mats) speed(m);
    if (mode == "sweep")
        for (Mat& m : mats) sweep(m);
    if (mode == "occ")
        for (Mat& m : mats) occ(m, argc > 2 ? std::atoi(argv[2]) : 5);
    if (mode == "a8g" || mode == "a8gcheck" || mode == "a8g1") {   // W8A8 groups: a8g [N ..]; a8gcheck; a8g1: first matrix
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {4096, 8192};
        for (size_t i = 0; i < (mode == "a8g1" ? 1 : mats.size()); ++i) a8g(mats[i], ns, mode == "a8gcheck");
    }
    if (mode == "a8r" || mode == "a8rcheck") {
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {4096, 8192};
        mats.push_back(load_gated(ck, 0));
        quantize(mats.back());
        for (Mat& m : mats) a8r(m, ns, mode == "a8rcheck");
    }
    if (mode == "a8m" || mode == "a8mcheck" || mode == "a8mspeed") {   // checks on every matrix, speed on out_proj
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {8192, 16384};
        for (size_t i = 0; i < mats.size(); ++i)
            if (mode != "a8mspeed" || i == 2) a8m(mats[i], ns, mode != "a8mspeed", mode != "a8mcheck" && i == 2);
    }
    if (mode == "stg" || mode == "stgcheck" || mode == "stg3") {   // staged W8A8 groups: stg [rounds]; stg3: out_proj only
        const int rounds = argc > 2 ? std::atoi(argv[2]) : 5;
        for (size_t i = 0; i < mats.size(); ++i)
            if (mode != "stg3" || i == 2) stg(mats[i], rounds, mode == "stgcheck");
    }
    if (mode == "tiles" || mode == "tiles1") {   // tiles1: the first matrix only (profilers)
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {1024, 4096};
        for (size_t i = 0; i < (mode == "tiles1" ? 1 : mats.size()); ++i) tiles(mats[i], ns);
    }
    std::printf("RESULT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
