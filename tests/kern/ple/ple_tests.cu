// ple_tests - layer 1's PLE block (kern/ple): gather from a full-size mapped table, the K/V products of kern/prod
// and the mix kernel against gen_ple.py's float64 reference (hash rows exact, including a worked example; e exact; K,
// V, H' within bounds), then the window rules: the same rows in windows with rejected drafts, and two sequences in one
// window, bit for bit equal to token-by-token decode, with a ring full of NaN before each run (no zeroing needed);
// windows of 32 rows and prompt chunks equal it too. Speed for 1, 8 and 32 rows. Exit 1 on any mismatch.
//   mix [most rows [ring rows]]      only the mix, without the table: made-up chunks of up to that many rows (16,384), one
//                                    sequence or up to 16, against windows of 32 rows, output rows and rings bit for bit
//   mixtime [most rows [ring rows]]  its times (mix+time: both)
// Linux: QWEN4_PIN_MODE=register pins the table as the server's arena does there (mmap, pages faulted in by 16
// threads, cudaHostRegister; QWEN4_PIN_HUGE=1 asks for huge pages), so the gather can be timed in both modes
// default cudaHostAlloc, as on Windows.
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>

#include <string_view>
#endif

#include "kern/ple/ple.h"
#include "kern/prod/prod.h"
#include "tests/kern/fixture.h"

using namespace fp4;

namespace {

const std::string P = "model.language_model.layers.1.ple.";
constexpr int kSlots = 2, kRing = 41;   // 9 + the largest window
constexpr int kCap = 144;               // rows of the test buffers (prompt chunks of up to 144 rows)

std::vector<uint16_t> as16(const std::vector<uint8_t>& v) {
    std::vector<uint16_t> o(v.size() / 2);
    std::memcpy(o.data(), v.data(), v.size());
    return o;
}

struct Dev {
    ple::Weights w{};
    kern::ProdMatrix key{}, value{};
    uint8_t* table = nullptr;   // device pointer of the mapped table
    ple::Consts c{};
    // window buffers
    ple::Row* rows = nullptr;
    int32_t* nrows = nullptr;
    float *R = nullptr, *y = nullptr, *w_in = nullptr, *K = nullptr, *V = nullptr, *ring = nullptr;
    uint16_t* e = nullptr;
    int32_t* g = nullptr;
    void* work = nullptr;
};

// ncap 16: the small calls (gather, prod, mix); up to 32: the window calls; above: the prompt-chunk calls.
void products(const Dev& d, cudaStream_t s, bool pdl, const int32_t* nrows, int ncap) {
    if (ncap <= 32) {
        CK(kern::prod(d.key, kern::XFmt::x16, d.e, ple::kHidden, d.K, ple::kWidth, ncap, nrows, s, pdl));
        CK(kern::prod(d.value, kern::XFmt::x16, d.e, ple::kHidden, d.V, ple::kHidden, ncap, nrows, s, pdl));
    } else {
        CK(kern::prod_rows(d.key, kern::XFmt::x16, d.e, ple::kHidden, d.K, ple::kWidth, ncap, nrows, s, pdl));
        CK(kern::prod_rows(d.value, kern::XFmt::x16, d.e, ple::kHidden, d.V, ple::kHidden, ncap, nrows, s, pdl));
    }
}

void enqueue(const Dev& d, cudaStream_t s, bool pdl, const ple::Row* rows, const int32_t* nrows, float* R,
             const float* y, const float* w_in, int ncap = ple::kMaxRows, int ring_rows = kRing) {
    const ple::Gather ga{d.table, d.c, rows, nrows, d.e, d.g};
    const ple::Mix mx{d.w, rows, nrows, R, y, w_in, d.K, d.V, d.ring, ring_rows, d.work};
    if (ncap == ple::kMaxRows) CK(ple::gather(ga, s, pdl));
    else CK(ple::gather_rows(ga, ncap, s, pdl));
    products(d, s, pdl, nrows, ncap);
    if (ncap == ple::kMaxRows) CK(ple::mix(mx, s, pdl));
    else CK(ple::mix_rows(mx, ncap, s, pdl));
}

struct Out {
    std::vector<float> R, K, V;
    std::vector<uint16_t> e;
    std::vector<int32_t> g;
};

// One pass over fixture rows `idx` (in that order, with their slots); returns the outputs per window row.
Out run(const Dev& d, const fix::Fixture& fx, const std::vector<int>& idx, cudaStream_t s, int ncap = ple::kMaxRows,
        int ring_rows = kRing) {
    const int W = (int)idx.size();
    const auto& rows = fx.get("rows");
    std::vector<ple::Row> hr(W);
    std::vector<float> R(W * ple::kWidth), y(W * ple::kHidden), w(W * 4);
    for (int j = 0; j < W; ++j) {
        const int i = idx[j];
        const int32_t* r = rows.as<int32_t>() + 5 * i;
        hr[j] = {r[0], r[1], r[2], r[3], r[4]};
        std::memcpy(&R[j * ple::kWidth], fx.get("R").as<float>() + (size_t)i * ple::kWidth, ple::kWidth * 4);
        std::memcpy(&y[j * ple::kHidden], fx.get("y").as<float>() + (size_t)i * ple::kHidden, ple::kHidden * 4);
        std::memcpy(&w[j * 4], fx.get("w").as<float>() + i * 4, 16);
    }
    CK(cudaMemcpy(d.rows, hr.data(), W * sizeof(ple::Row), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.nrows, &W, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.R, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.y, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.w_in, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    enqueue(d, s, true, d.rows, d.nrows, d.R, d.y, d.w_in, ncap, ring_rows);
    CK(cudaStreamSynchronize(s));
    Out o;
    o.R = fix::to_host(d.R, (size_t)W * ple::kWidth);
    o.K = fix::to_host(d.K, (size_t)W * ple::kWidth);
    o.V = fix::to_host(d.V, (size_t)W * ple::kHidden);
    o.e = fix::to_host(d.e, (size_t)W * ple::kHidden);
    o.g = fix::to_host(d.g, (size_t)W * ple::kHeads);
    return o;
}

void nan_ring(const Dev& d) { CK(cudaMemset(d.ring, 0xFF, (size_t)kSlots * kRing * ple::kWidth * 4)); }

// ---- The mix alone, on made-up rows: chunks of any size, one sequence or several, against windows of 32 rows. ----------
__global__ void made_up(float* p, const size_t n, const unsigned seed, const float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned long long h = (i + 1) * 0x9E3779B97F4A7C15ull ^ ((unsigned long long)seed << 40);
        h ^= h >> 31, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 27, h *= 0x94D049BB133111EBull, h ^= h >> 31;
        const float u = (float)(int)(h & 0xFFFFFF) / 8388608.f - 1.f;       // [-1, 1)
        p[i] = scale * u * ((h >> 56) == 0 ? 24.f : 1.f);                   // one in 256 far out
    }
}
__global__ void round_rows(const float* p, uint16_t* q, const size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const __nv_bfloat16 b = __float2bfloat16_rn(p[i]);
        q[i] = *reinterpret_cast<const uint16_t*>(&b);
    }
}
struct MixRows {
    static constexpr int kS = 16;   // slots
    int n = 0, ring_rows = 0;
    ple::Weights w{};
    ple::Row* rows = nullptr;
    int32_t* nrows = nullptr;
    float *R0 = nullptr, *R = nullptr, *y = nullptr, *w_in = nullptr, *K0 = nullptr, *K = nullptr, *V = nullptr, *ring0 = nullptr, *ring = nullptr;
    uint16_t *R160 = nullptr, *R16 = nullptr, *y16 = nullptr;
    void* work = nullptr;
    cudaStream_t s = nullptr;
    template <class T>
    static void get(T*& p, size_t count) { CK(cudaMalloc(&p, count * sizeof(T))); }
    void open(int n_, int ring_rows_, const ple::Weights& w_) {
        n = n_, ring_rows = ring_rows_, w = w_;
        const size_t N = (size_t)n;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        get(rows, N), get(nrows, 1), get(y, N * ple::kHidden), get(w_in, N * 4), get(V, N * ple::kHidden);
        get(R0, N * ple::kWidth), get(R, N * ple::kWidth), get(K0, N * ple::kWidth), get(K, N * ple::kWidth);
        get(R160, N * ple::kWidth), get(R16, N * ple::kWidth), get(y16, N * ple::kHidden);
        get(ring0, (size_t)kS * ring_rows * ple::kWidth), get(ring, (size_t)kS * ring_rows * ple::kWidth);
        CK(cudaMalloc(&work, ple::workspace_bytes()));
        CK(cudaMemset(work, 0, ple::workspace_bytes()));
        auto fill = [&](float* p, size_t c, unsigned seed, float scale) { made_up<<<96, 256, 0, s>>>(p, c, seed, scale); };
        fill(R0, N * ple::kWidth, 1, 3.f), fill(y, N * ple::kHidden, 2, 2.f), fill(K0, N * ple::kWidth, 3, 1.5f);
        fill(V, N * ple::kHidden, 4, 1.f), fill(w_in, N * 4, 5, 1.f), fill(ring0, (size_t)kS * ring_rows * ple::kWidth, 6, 2.f);
        round_rows<<<96, 256, 0, s>>>(R0, R160, N * ple::kWidth);
        round_rows<<<96, 256, 0, s>>>(y, y16, N * ple::kHidden);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(s));
    }
    // The rows of the sequences (slot, first position, count), one after the other; what the mix overwrites is made anew.
    struct Seq {
        int slot, pos, rows;
    };
    void reset(bool r16, int live) {
        const size_t W = (size_t)ple::kWidth;
        if (r16) CK(cudaMemcpyAsync(R16, R160, live * W * 2, cudaMemcpyDeviceToDevice, s));
        else CK(cudaMemcpyAsync(R, R0, live * W * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(K, K0, live * W * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(ring, ring0, (size_t)kS * ring_rows * W * 4, cudaMemcpyDeviceToDevice, s));
    }
    int set(const std::vector<Seq>& q) {
        std::vector<ple::Row> hr;
        for (const Seq& x : q)
            for (int j = 0; j < x.rows; ++j) hr.push_back({0, 0, 0, x.pos + j, x.slot});
        const int live = (int)hr.size();
        CK(cudaMemcpy(rows, hr.data(), hr.size() * sizeof(ple::Row), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(nrows, &live, 4, cudaMemcpyHostToDevice));
        return live;
    }
    ple::Mix mix(bool r16, bool with_y, int base, bool half_y = false) {   // half_y: y as BF16 rows
        const size_t b = (size_t)base;
        ple::Mix m{w, rows + b, nrows, r16 ? nullptr : R + b * ple::kWidth, with_y && !half_y ? y + b * ple::kHidden : nullptr, w_in + b * 4,
                   K + b * ple::kWidth, V + b * ple::kHidden, ring, ring_rows, work};
        m.R16 = r16 ? R16 + b * ple::kWidth : nullptr, m.y16 = with_y && half_y ? y16 + b * ple::kHidden : nullptr;
        return m;
    }
    struct Result {
        std::vector<uint8_t> R;
        std::vector<float> ring;
    };
    Result result(bool r16, int live) {
        CK(cudaStreamSynchronize(s));
        Result o;
        const size_t bytes = (size_t)live * ple::kWidth * (r16 ? 2 : 4);
        o.R.resize(bytes);
        CK(cudaMemcpy(o.R.data(), r16 ? (const void*)R16 : (const void*)R, bytes, cudaMemcpyDeviceToHost));
        o.ring = fix::to_host(ring, (size_t)kS * ring_rows * ple::kWidth);
        return o;
    }
    Result windows(bool r16, bool with_y, int live) {
        reset(r16, live);
        CK(cudaStreamSynchronize(s));
        for (int b = 0; b < live; b += 32) {
            const int w32 = std::min(32, live - b);
            CK(cudaMemcpyAsync(nrows, &w32, 4, cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
            CK(ple::mix_rows(mix(r16, with_y, b), 32, s, true));
        }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(nrows, &live, 4, cudaMemcpyHostToDevice));
        return result(r16, live);
    }
    void chunk(bool r16, bool with_y, int cap, bool half_y = false) { CK(ple::mix_rows(mix(r16, with_y, 0, half_y), cap, s, true)); }
};

// Rows whose outputs differ, and slots' ring rows that differ.
std::pair<int, int> differing(const MixRows::Result& a, const MixRows::Result& b, int live, bool r16) {
    int bad = 0, ring = 0;
    const size_t rb = (size_t)ple::kWidth * (r16 ? 2 : 4);
    for (int j = 0; j < live; ++j) bad += std::memcmp(&a.R[j * rb], &b.R[j * rb], rb) != 0;
    for (size_t i = 0; i < a.ring.size(); i += ple::kWidth) ring += std::memcmp(&a.ring[i], &b.ring[i], ple::kWidth * 4) != 0;
    return {bad, ring};
}
// The live rows in one chunk of `cap` against the windows' result; BF16 streams: with y in f32 and in BF16 rows.
std::pair<int, int> chunk_against(MixRows& m, const MixRows::Result& want, bool r16, bool with_y, int live, int cap) {
    std::pair<int, int> sum{0, 0};
    for (bool half_y : {false, true}) {
        if (half_y && !(r16 && with_y)) continue;
        m.reset(r16, live);
        m.chunk(r16, with_y, cap, half_y);
        const auto [bad, ring] = differing(m.result(r16, live), want, live, r16);
        sum.first += bad, sum.second += ring;
    }
    return sum;
}

// Folds a result into a hash of all of them: two builds of the mix can be compared by it.
void add_hash(uint64_t& h, const MixRows::Result& r) {
    auto add = [&](const void* p, size_t bytes) {
        const uint64_t* q = static_cast<const uint64_t*>(p);
        for (size_t i = 0; i < bytes / 8; ++i) h = (h ^ q[i]) * 0x100000001B3ull, h ^= h >> 29;
    };
    add(r.R.data(), r.R.size()), add(r.ring.data(), r.ring.size() * 4);
}

constexpr int kWalk = 129;   // from so many rows on mix_rows takes them all in one kernel (kWindowsMost in ple.cu)

int mix_alone(fix::Checks& ck, const ple::Weights& w, int most, bool time, int ring_rows) {
    MixRows m;
    m.open(most, ring_rows, w);
    using Seq = MixRows::Seq;
    std::mt19937 rng(3);
    if (!time) {
        uint64_t hash = 0xCBF29CE484222325ull;
        for (bool r16 : {false, true}) {
            for (int n : {33, 40, 64, 100, 255, 1000, 1024, 4096, 8192, 16384}) {
                if (n > most) continue;
                for (int pos : {0, 5, 1003}) {
                    if (n > 4096 && pos != 5) continue;
                    const std::vector<Seq> q{{3, pos, n}};
                    const int live = m.set(q), cap = pos == 5 ? n : std::min(most, pos == 0 ? n + 17 : std::max(n + 17, kWalk));
                    const auto want = m.windows(r16, pos != 1003, live);
                    add_hash(hash, want);
                    const auto [bad, ring] = chunk_against(m, want, r16, pos != 1003, live, cap);
                    ck.check(bad == 0 && ring == 0, "mix, %s streams, %5d rows from position %4d in a chunk of %5d: %d rows and %d ring rows differ from windows of 32",
                             r16 ? "BF16" : "f32", n, pos, cap, bad, ring);
                }
            }
            for (int k = 0; k < 12; ++k) {   // several sequences in one chunk
                std::vector<Seq> q;
                int total = 0;
                const int seqs = k < 4 ? 2 + k : 16, longest = k & 1 ? 12 : k & 2 ? 60 : 400;
                std::vector<int> order(MixRows::kS);
                for (int i = 0; i < MixRows::kS; ++i) order[i] = i;
                std::shuffle(order.begin(), order.end(), rng);
                for (int i = 0; i < seqs; ++i) {
                    const Seq x{order[i], (int)(rng() % (i & 1 ? 12 : 5000)), 1 + (int)(rng() % longest)};
                    if (total + x.rows > most) break;
                    q.push_back(x), total += x.rows;
                }
                const int spare = (int)(rng() % 64), live = m.set(q), cap = std::min(most, std::max(k & 1 ? kWalk : 33, total + spare));
                const auto want = m.windows(r16, true, live);
                add_hash(hash, want);
                const auto [bad, ring] = chunk_against(m, want, r16, true, live, cap);
                ck.check(bad == 0 && ring == 0, "mix, %s streams, %2d sequences of 1 to %3d rows, %4d rows in a chunk of %4d: %d rows and %d ring rows differ",
                         r16 ? "BF16" : "f32", (int)q.size(), longest, live, cap, bad, ring);
            }
        }
        std::printf("RESULT mix: hash of the windows' rows and rings %016llx\n", (unsigned long long)hash);
        return ck.failed;
    }
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    for (bool r16 : {true, false})
        for (int n : {40, 64, 96, 128, 256, 1024, 4096, 16384}) {
            if (n > most || (!r16 && n > 4096)) continue;
            for (bool one : {true, false}) {
                if (!one && n > 4096) continue;
                std::vector<Seq> q;
                const int k = one ? 1 : std::min(16, std::max(2, n / 128));
                for (int i = 0; i < k; ++i) q.push_back({i, 777 * i, n / k});
                const int live = m.set(q);
                std::vector<double> us;
                const int reps = n >= 4096 ? 9 : 25, calls = n >= 4096 ? 1 : 8;
                cudaGraphExec_t ge;
                cudaGraph_t gr;
                CK(cudaStreamBeginCapture(m.s, cudaStreamCaptureModeThreadLocal));
                for (int c = 0; c < calls; ++c) m.chunk(r16, true, n, r16);   // as the engine's long prompts: y in BF16 beside BF16 streams
                CK(cudaStreamEndCapture(m.s, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                for (int r = 0; r < reps + 1; ++r) {
                    m.reset(r16, live);
                    CK(cudaEventRecord(ea, m.s));
                    CK(cudaGraphLaunch(ge, m.s));
                    CK(cudaEventRecord(eb, m.s));
                    CK(cudaEventSynchronize(eb));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, ea, eb));
                    if (r) us.push_back(1e3 * ms / calls);
                }
                std::sort(us.begin(), us.end());
                std::printf("RESULT mix %s %5d rows, %2d sequence(s)  best %8.1f us  median %8.1f us\n", r16 ? "BF16" : "f32 ", n, k, us.front(), us[us.size() / 2]);
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(gr));
            }
        }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    fix::Fixture fx;
    if (!fx.load(FP4_REPO_DIR "/tests/kern/ple/data/ple_cases.bin")) {
        std::fprintf(stderr, "fixture missing: run tests/kern/ple/gen_ple.py\n");
        return 1;
    }
    fix::Checks ck;
    Dev d;
    CK(ple::setup());

    // Constants from the checkpoint, compared with the fixture (which gen_ple.py checked against its own computation).
    {
        auto m = fix::read_tensor(P + "ple_embedding.layer_multipliers");
        auto pv = fix::read_tensor(P + "ple_embedding.ngram_heads_vocab_sizes");
        auto ov = fix::read_tensor(P + "ple_embedding.ngram_heads_offsets");
        auto sc = fix::read_tensor(P + "ple_embedding.ngram_embedding.weight_scale");
        std::memcpy(d.c.m, m.data(), 24);
        std::memcpy(d.c.P, pv.data(), 128);
        std::memcpy(d.c.O, ov.data(), 128);
        std::memcpy(&d.c.scale, sc.data(), 4);
        const bool same = std::memcmp(d.c.m, fx.get("m").data.data(), 24) == 0 &&
                          std::memcmp(d.c.P, fx.get("P").data.data(), 128) == 0 &&
                          std::memcmp(d.c.O, fx.get("O").data.data(), 128) == 0 && d.c.scale == 21.0f / 4096.0f;
        ck.check(same, "constants from the checkpoint equal the fixture's (m, P, O, scale 21 * 2^-12)");
    }
    // Weights.
    auto up = [](const std::string& n) { return fix::to_device(as16(fix::read_tensor(n))); };
    auto matrix = [&](const std::string& name, int M) {
        kern::ProdMatrix m{};
        m.fmt = kern::WFmt::bf16, m.M = M, m.K = ple::kHidden, m.w = up(name);
        m.chains = kern::prod_chains(kern::WFmt::bf16, M, ple::kHidden);
        return m;
    };
    d.key = matrix(P + "key_proj.weight", ple::kWidth);
    d.value = matrix(P + "value_proj.weight", ple::kHidden);
    d.w = {up(P + "norm_key.weight"), up(P + "norm_query.weight"), up(P + "norm_conv.weight"), up(P + "conv1d.weight")};

    if (argc > 1 && std::strncmp(argv[1], "mix", 3) == 0) {   // mix [rows [ring rows]] or mixtime ..: the mix alone, without the table
        const int most = argc > 2 ? std::atoi(argv[2]) : 16384, rr = argc > 3 ? std::atoi(argv[3]) : 48;
        const bool time = std::strstr(argv[1], "time") != nullptr;
        if (!time || std::strchr(argv[1], '+')) mix_alone(ck, d.w, most, false, rr);
        if (time) mix_alone(ck, d.w, most, true, rr);
        std::printf("%d checks, %d failed\n", ck.run, ck.failed);
        return ck.failed ? 1 : 0;
    }
    // The table: full size in mapped host memory, only the fixture's rows written.
    const size_t table_bytes = ple::kTableRows * ple::kRowBytes;
    uint8_t* host_table = nullptr;
    bool registered = false;
    {
        cudaEvent_t t0;
        auto a = std::chrono::steady_clock::now();
#ifndef _WIN32
        const char* pm = std::getenv("QWEN4_PIN_MODE");
        registered = pm && std::string_view(pm) == "register";
        if (registered) {
            const char* hg = std::getenv("QWEN4_PIN_HUGE");
            const bool huge = hg && std::string_view(hg) == "1";
            void* m = mmap(nullptr, table_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED) return std::printf("mmap of the table failed\n"), 1;
            if (huge) (void)madvise(m, table_bytes, MADV_HUGEPAGE);
            host_table = static_cast<uint8_t*>(m);
            std::vector<std::thread> th;
            const size_t per = (table_bytes / 16 + 4095) & ~size_t(4095);
            for (size_t i = 0; i < 16; ++i)
                th.emplace_back([=] {
                    for (size_t o = std::min(table_bytes, per * i); o < std::min(table_bytes, per * (i + 1)); o += 4096)
                        reinterpret_cast<volatile uint8_t*>(host_table)[o] = 0;
                });
            for (auto& t : th) t.join();
            CK(cudaHostRegister(host_table, table_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
            std::printf("table: registered mmap (QWEN4_PIN_MODE=register%s)\n", huge ? ", huge pages" : "");
        }
#endif
        if (!registered) CK(cudaHostAlloc(&host_table, table_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        auto b = std::chrono::steady_clock::now();
        std::printf("table: %zu bytes of mapped host memory in %.2f s\n", table_bytes, std::chrono::duration<double>(b - a).count());
        (void)t0;
    }
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.table), host_table, 0));
    const auto& rows = fx.get("rows");
    const int n = (int)rows.dims[0];
    const int32_t* G = fx.get("g").as<int32_t>();
    const uint8_t* trows = fx.get("trows").as<uint8_t>();
    for (int i = 0; i < n * ple::kHeads; ++i) std::memcpy(host_table + (size_t)G[i] * ple::kRowBytes, trows + (size_t)i * 128, 128);

    CK(cudaMalloc(&d.rows, kCap * sizeof(ple::Row)));
    CK(cudaMalloc(&d.nrows, 4));
    CK(cudaMalloc(&d.R, kCap * ple::kWidth * 4));
    CK(cudaMalloc(&d.y, kCap * ple::kHidden * 4));
    CK(cudaMalloc(&d.w_in, kCap * 16));
    CK(cudaMalloc(&d.K, kCap * ple::kWidth * 4));
    CK(cudaMalloc(&d.V, kCap * ple::kHidden * 4));
    CK(cudaMalloc(&d.e, kCap * ple::kHidden * 2));
    CK(cudaMalloc(&d.g, kCap * ple::kHeads * 4));
    CK(cudaMalloc(&d.ring, (size_t)kSlots * kRing * ple::kWidth * 4));
    CK(cudaMalloc(&d.work, ple::workspace_bytes()));
    CK(cudaMemset(d.work, 0, ple::workspace_bytes()));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // ---- Token by token (W = 1), every real row, against float64. ----------------------------------------------
    const int32_t* real = fx.get("real").as<int32_t>();
    const uint16_t* E = fx.get("e").as<uint16_t>();
    const double* Kr = fx.get("K").as<double>();
    const double* Vr = fx.get("V").as<double>();
    const double* Ka = fx.get("Kabs").as<double>();
    const double* Va = fx.get("Vabs").as<double>();
    const double* Hp = fx.get("Hp").as<double>();
    const double* Drms = fx.get("Drms").as<double>();
    nan_ring(d);
    std::vector<std::vector<float>> single(n);
    int g_bad = 0, g_known_bad = 0, e_bad = 0, rows_done = 0;
    double k_err = 0, v_err = 0, h_err = 0;
    for (int i = 0; i < n; ++i) {
        if (!real[i]) continue;
        Out o = run(d, fx, {i}, s);
        single[i] = o.R;
        ++rows_done;
        for (int h = 0; h < 16; ++h) {
            g_bad += o.g[h] != G[i * 16 + h];
            if (i < 9) g_known_bad += o.g[h] != G[i * 16 + h];
        }
        for (int k = 0; k < ple::kHidden; ++k) e_bad += o.e[k] != E[(size_t)i * ple::kHidden + k];
        for (int k = 0; k < ple::kWidth; ++k)
            k_err = std::max(k_err, std::fabs(o.K[k] - Kr[(size_t)i * ple::kWidth + k]) / Ka[(size_t)i * ple::kWidth + k]);
        for (int k = 0; k < ple::kHidden; ++k)
            v_err = std::max(v_err, std::fabs(o.V[k] - Vr[(size_t)i * ple::kHidden + k]) / Va[(size_t)i * ple::kHidden + k]);
        for (int k = 0; k < ple::kWidth; ++k) {
            const double err = std::fabs(o.R[k] - Hp[(size_t)i * ple::kWidth + k]) / Drms[i];
            h_err = std::isnan(err) ? 1e30 : std::max(h_err, err);
        }
    }
    ck.check(g_known_bad == 0, "hash rows of the worked example (rows 0-8): %d of 144 differ", g_known_bad);
    ck.check(g_bad == 0, "hash rows of all %d token-by-token rows: %d of %d differ", rows_done, g_bad, rows_done * 16);
    ck.check(e_bad == 0, "e (BF16 of scale * E4M3) from the mapped table: %d of %d values differ", e_bad, rows_done * 2048);
    // At most 128 chained k16 mma, each truncating by up to 3.9 x 2^-24 of its sum |p|: 128 * 4 * 2^-24.
    const double chain = 128 * 4 * std::ldexp(1.0, -24);
    ck.check(k_err < chain && v_err < chain, "K, V vs float64: largest error %.2e, %.2e of sum |p| (mma truncation bound %.2e)", k_err, v_err, chain);
    // H': the products' truncation passes through the norms into G and N.
    ck.check(h_err < 1e-4, "H' vs float64 over %d rows (2 sequences, conv history from the ring): largest error %.2e of RMS(D) (bound 1e-4)", rows_done, h_err);

    // ---- Windows on sequence 1 (rows 9..32 = positions 0..23; rows 33..35 = rejected drafts at 13..15). -----------
    auto compare = [&](const Out& o, const std::vector<int>& idx, int keep) {
        int bad = 0;
        for (int j = 0; j < keep; ++j)
            bad += std::memcmp(&o.R[(size_t)j * ple::kWidth], single[idx[j]].data(), ple::kWidth * 4) != 0;
        return bad;
    };
    {
        nan_ring(d);
        int bad = 0;
        std::vector<int> a, b, c;
        for (int p = 0; p < 8; ++p) a.push_back(9 + p);
        for (int p = 8; p < 13; ++p) b.push_back(9 + p);
        for (int k = 0; k < 3; ++k) b.push_back(33 + k);   // drafts at 13..15, rejected: keep 5 of 8
        for (int p = 13; p < 24; ++p) c.push_back(9 + p);   // 11 rows
        bad += compare(run(d, fx, a, s), a, 8);
        bad += compare(run(d, fx, b, s), b, 5);
        bad += compare(run(d, fx, c, s), c, 11);
        ck.check(bad == 0, "windows 8 + 8 (3 rejected) + 11 rows equal token by token, bit for bit (%d of 24 rows differ)", bad);
        // Whole sequence 0 in one window of 9, and sequence 1 as one window of 16 then 8.
        nan_ring(d);
        std::vector<int> s0, s1a, s1b;
        for (int p = 0; p < 9; ++p) s0.push_back(p);
        for (int p = 0; p < 16; ++p) s1a.push_back(9 + p);
        for (int p = 16; p < 24; ++p) s1b.push_back(9 + p);
        bad = compare(run(d, fx, s0, s), s0, 9) + compare(run(d, fx, s1a, s), s1a, 16) + compare(run(d, fx, s1b, s), s1b, 8);
        ck.check(bad == 0, "windows of 9, 16 and 8 rows equal token by token, bit for bit (%d of 33 rows differ)", bad);
        // Two sequences interleaved in one window of 8.
        nan_ring(d);
        std::vector<int> mixw = {0, 9, 1, 10, 2, 11, 3, 12};
        bad = compare(run(d, fx, mixw, s), mixw, 8);
        ck.check(bad == 0, "two slots interleaved in one window equal token by token, bit for bit (%d of 8 rows differ)", bad);
        // Windows of 32 rows (mix_rows, one kernel): sequence 1 whole and sequence 0's first 8 rows, interleaved.
        nan_ring(d);
        std::vector<int> w32;
        for (int p = 0; p < 24; ++p) {
            w32.push_back(9 + p);
            if (p < 8) w32.push_back(p);
        }
        bad = compare(run(d, fx, w32, s, 32), w32, 32);
        nan_ring(d);
        std::vector<int> w20(w32.begin(), w32.begin() + 20);
        bad += compare(run(d, fx, w20, s, 32), w20, 20);
        ck.check(bad == 0, "windows of 32 and of 20 rows in a 32-row call equal token by token, bit for bit (%d of 52 rows differ)", bad);
        // Prompt chunks: both sequences whole, one after the other, 33 live rows in a call of 40 (two windows) and of 144
        // (one kernel for all rows).
        std::vector<int> all;
        for (int p = 0; p < 24; ++p) all.push_back(9 + p);
        for (int p = 0; p < 9; ++p) all.push_back(p);
        nan_ring(d);
        bad = compare(run(d, fx, all, s, 40), all, 33);
        nan_ring(d);
        bad += compare(run(d, fx, all, s, kCap), all, 33);
        ck.check(bad == 0, "prompt chunks of 33 rows, two sequences, equal token by token, bit for bit (%d of 66 rows differ)", bad);
        // BF16 streams (Mix::R16): y as BF16 rows (Mix::y16) against the f32 rows they were rounded from. The run above left
        // the rows' control words, V and y in the buffers; what it left in K serves as key products and as streams.
        uint16_t *R16 = nullptr, *y16 = nullptr;
        CK(cudaMalloc(&R16, (size_t)kCap * ple::kWidth * 2));
        CK(cudaMalloc(&y16, (size_t)kCap * ple::kHidden * 2));
        CK(kern::prod_round_rows(kern::WFmt::bf16, d.y, ple::kHidden, y16, ple::kHidden, ple::kHidden, 33, nullptr, s, false));
        const auto k0 = fix::to_host(d.K, (size_t)33 * ple::kWidth);
        auto mixed16 = [&](bool y_bf16, int ncap) {
            CK(cudaMemcpy(d.K, k0.data(), k0.size() * 4, cudaMemcpyHostToDevice));   // (a chunk leaves other values there)
            CK(cudaMemset(R16, 0xFF, (size_t)kCap * ple::kWidth * 2));
            CK(kern::prod_round_rows(kern::WFmt::bf16, d.K, ple::kWidth, R16, ple::kWidth, ple::kWidth, 33, nullptr, s, false));   // any streams do
            nan_ring(d);
            ple::Mix mx{d.w, d.rows, d.nrows, nullptr, y_bf16 ? nullptr : d.y, d.w_in, d.K, d.V, d.ring, kRing, d.work};
            mx.R16 = R16, mx.y16 = y_bf16 ? y16 : nullptr;
            CK(ple::mix_rows(mx, ncap, s, true));
            CK(cudaStreamSynchronize(s));
            return std::pair{fix::to_host(R16, (size_t)kCap * ple::kWidth), fix::to_host(reinterpret_cast<const uint32_t*>(d.ring), (size_t)kSlots * kRing * ple::kWidth)};
        };
        for (int ncap : {33, kCap}) {
            const auto a = mixed16(false, ncap), b16 = mixed16(true, ncap);
            size_t rd = 0, sd = 0, nan = 0;
            for (size_t i = 0; i < a.first.size(); ++i) rd += a.first[i] != b16.first[i], nan += i < k0.size() && (a.first[i] & 0x7F80) == 0x7F80;
            for (size_t i = 0; i < a.second.size(); ++i) sd += a.second[i] != b16.second[i];
            ck.check(rd == 0 && sd == 0 && nan == 0, "BF16 streams, 33 rows in a chunk of %d: y as BF16 rows gives the bits of the f32 rows (%zu stream values, %zu ring "
                     "values differ, %zu not finite)", ncap, rd, sd, nan);
        }
        CK(cudaFree(R16));
        CK(cudaFree(y16));
    }
    // The persistent grid (gather_grid) and the 5- and 4-bit tables (Gather::values), all against the fixture's hash rows.
    // Their rows reuse the table's memory: the timing below fills it anew.
    std::vector<uint16_t> hv(256 * 32);   // any values do: the kernel only looks them up
    std::mt19937 vr(11);
    for (auto& v : hv) v = static_cast<uint16_t>(vr());
    const uint16_t* values = fix::to_device(hv);
    {
        std::vector<ple::Row> hr(n);
        for (int i = 0; i < n; ++i) {
            const int32_t* r = rows.as<int32_t>() + 5 * i;
            hr[i] = {r[0], r[1], r[2], r[3], r[4]};
        }
        CK(cudaMemcpy(d.rows, hr.data(), n * sizeof(ple::Row), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.nrows, &n, 4, cudaMemcpyHostToDevice));
        auto gathered = [&](const ple::Gather& a, bool grid) {
            CK(cudaMemset(d.e, 0xFF, (size_t)n * ple::kHidden * 2));
            if (grid) CK(ple::gather_grid(a, kCap, 3, s, false));
            else CK(ple::gather_rows(a, kCap, s, true));
            CK(cudaStreamSynchronize(s));
            return fix::to_host(d.e, (size_t)n * ple::kHidden);
        };
        ple::Gather a{d.table, d.c, d.rows, d.nrows, d.e, d.g};
        const std::vector<uint16_t> e8 = gathered(a, false);
        ck.check(gathered(a, true) == e8, "gather_grid of %d rows equals gather_rows, bit for bit", n);
        // The host's copies of the table rows (stage_rows) through the grid, which then needs neither table nor rows.
        uint8_t* staged = nullptr;
        const size_t staged_bytes = (size_t)n * ple::kHeads * ple::kRowBytes;
        CK(cudaHostAlloc(&staged, staged_bytes, cudaHostAllocMapped));
        auto from_host = [&](ple::Gather b, int row) {
            std::memset(staged, 0x5A, staged_bytes);
            ple::stage_rows(b.c, host_table, row, hr.data(), n, staged);
            b.staged = staged, b.table = nullptr, b.rows = nullptr, b.g = nullptr;
            return gathered(b, true);
        };
        ck.check(from_host(a, ple::kRowBytes) == e8, "%d rows staged by the host give the same e, bit for bit", n);
        a.values = values;
        for (int bits : {5, 4}) {
            const int row = ple::code_row_bytes(bits), heads = bits == 5 ? 4 : 8;
            for (int i = 0; i < n * ple::kHeads; ++i)
                for (int b = 0; b < row; ++b) host_table[(size_t)G[i] * row + b] = static_cast<uint8_t>((G[i] * 2654435761u + b * 40503u) >> 13);
            std::vector<uint16_t> want((size_t)n * ple::kHidden);
            for (int i = 0; i < n * ple::kHeads; ++i) {
                const uint8_t* r = host_table + (size_t)G[i] * row;
                for (int k = 0; k < 128; ++k) {
                    const int fifth = bits == 5 ? r[heads + 64 + k / 8] >> (k & 7) & 1 : 0;
                    want[(size_t)i * 128 + k] = hv[((size_t)r[k * heads / 128] << bits) + 16 * fifth + (r[heads + k / 2] >> (4 * (k & 1)) & 15)];
                }
            }
            a.bits = bits;
            CK(cudaMemset(d.g, 0xFF, (size_t)n * 16 * 4));
            const bool rows_ok = gathered(a, false) == want, grid_ok = gathered(a, true) == want;
            const std::vector<int32_t> gc = fix::to_host(d.g, (size_t)n * 16);
            ck.check(rows_ok && grid_ok && std::memcmp(gc.data(), G, gc.size() * 4) == 0,
                     "%d-bit table: e of %d rows equals the host's look-up, gather_rows and gather_grid, and the hash rows match", bits, n);
            ck.check(from_host(a, row) == want, "%d-bit table: %d rows staged by the host give the same e", bits, n);
        }
    }
    // nrows = 0: nothing written.
    {
        std::vector<float> before = fix::to_host(d.R, (size_t)kCap * ple::kWidth);
        const int zero = 0;
        CK(cudaMemcpy(d.nrows, &zero, 4, cudaMemcpyHostToDevice));
        for (int ncap : {ple::kMaxRows, 32, kCap}) enqueue(d, s, true, d.rows, d.nrows, d.R, d.y, d.w_in, ncap);
        CK(cudaStreamSynchronize(s));
        std::vector<float> after = fix::to_host(d.R, (size_t)kCap * ple::kWidth);
        ck.check(std::memcmp(before.data(), after.data(), before.size() * 4) == 0, "nrows = 0 writes nothing (16, 32, 144 rows)");
    }
    if (ck.failed) {
        std::printf("%d checks, %d failed\n", ck.run, ck.failed);
        return 1;
    }

    // ---- Speed: a graph of `reps` passes, each with its own random rows (all over the 19 GiB table). ---------------
    const int reps = quick ? 16 : 48;
    std::mt19937 rng(7);
    const double prod_bytes = 2.0 * ple::kWidth * ple::kHidden + 2.0 * ple::kHidden * ple::kHidden;
    std::printf("byte model: products %.0f B = %.1f us at 280 GB/s; gather ~3.3 us per 16 rows (lab/memory)\n", prod_bytes, prod_bytes / 280e3);
    for (int W : {1, 8, 32}) {
        const int cap = W <= ple::kMaxRows ? ple::kMaxRows : 32;
        std::vector<ple::Row> hr((size_t)reps * cap);
        for (int k = 0; k < reps; ++k)
            for (int j = 0; j < cap; ++j)
                hr[(size_t)k * cap + j] = {(int32_t)(rng() % 248320), (int32_t)(rng() % 248320), (int32_t)(rng() % 248320), 100 + 7 * k + j, j % kSlots};
        ple::Row* drows = fix::to_device(hr);
        int32_t* dn = nullptr;
        CK(cudaMalloc(&dn, 4));
        CK(cudaMemcpy(dn, &W, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d.ring, 0, (size_t)kSlots * kRing * ple::kWidth * 4));
        for (int part = 0; part < 4; ++part) {
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < reps; ++k) {
                const ple::Row* rr = drows + (size_t)k * cap;
                if (part == 0) enqueue(d, s, true, rr, dn, d.R, d.y, d.w_in, cap);
                if (part == 1) CK(ple::gather_rows({d.table, d.c, rr, dn, d.e, nullptr}, cap, s, true));
                if (part == 2) products(d, s, true, dn, cap);
                if (part == 3) CK(ple::mix_rows({d.w, rr, dn, d.R, d.y, d.w_in, d.K, d.V, d.ring, kRing, d.work}, cap, s, true));
            }
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            // Fresh random rows before every launch: the gathers meet cold TLB entries and L2, as in decode.
            cudaEvent_t ea, eb;
            CK(cudaEventCreate(&ea));
            CK(cudaEventCreate(&eb));
            std::vector<double> ms;
            for (int rep = 0; rep < (quick ? 7 : 17); ++rep) {
                for (auto& r : hr) r.id = (int32_t)(rng() % 248320), r.prev1 = (int32_t)(rng() % 248320), r.prev2 = (int32_t)(rng() % 248320);
                CK(cudaMemcpy(drows, hr.data(), hr.size() * sizeof(ple::Row), cudaMemcpyHostToDevice));
                CK(cudaEventRecord(ea, s));
                CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(eb, s));
                CK(cudaEventSynchronize(eb));
                float f = 0;
                CK(cudaEventElapsedTime(&f, ea, eb));
                if (rep >= 2) ms.push_back(f);
            }
            std::sort(ms.begin(), ms.end());
            const std::pair<double, double> t{ms.front(), ms[ms.size() / 2]};
            CK(cudaEventDestroy(ea));
            CK(cudaEventDestroy(eb));
            static const char* nm[] = {"whole block", "gather", "K+V (prod)", "mix"};
            std::printf("RESULT ple rows %d  %-13s best %7.2f us  median %7.2f us per pass (PDL graph)", W, nm[part],
                        1e3 * t.first / reps, 1e3 * t.second / reps);
            if (part == 2) std::printf("  %.1f GB/s", prod_bytes / (1e3 * t.first / reps) / 1e3);
            std::printf("\n");
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
        CK(cudaFree(drows));
        CK(cudaFree(dn));
    }
    // ---- The gather by table form: windows as in a decode round, and 8,192 rows of a prompt chunk by the GPU alone and by
    // the host with the GPU behind it (as the engine does it). ------------------------------------------------------
    {
        std::vector<std::thread> th;   // any bytes, so that scales and codes differ from row to row
        for (size_t i = 0; i < 8; ++i)
            th.emplace_back([=] {
                uint64_t x = 0x9E3779B97F4A7C15ull * (i + 1);
                auto* p = reinterpret_cast<uint64_t*>(host_table);
                const size_t words = table_bytes / 8;
                for (size_t o = words / 8 * i; o < (i == 7 ? words : words / 8 * (i + 1)); ++o)
                    x ^= x << 13, x ^= x >> 7, x ^= x << 17, p[o] = x & 0x7E7E7E7E7E7E7E7Eull;
            });
        for (auto& t : th) t.join();
        constexpr int kChunk = 8192;
        uint16_t* e_big = nullptr;
        ple::Row* drows = nullptr;
        CK(cudaMalloc(&e_big, (size_t)kChunk * ple::kHidden * 2));
        CK(cudaMalloc(&drows, (size_t)kChunk * sizeof(ple::Row)));
        std::vector<ple::Row> hr(kChunk);
        uint8_t* staged = nullptr;
        CK(cudaHostAlloc(&staged, (size_t)kChunk * ple::kHeads * ple::kRowBytes, cudaHostAllocMapped));
        cudaEvent_t ea, eb;
        CK(cudaEventCreate(&ea));
        CK(cudaEventCreate(&eb));
        for (int W : {1, 8, 32, kChunk, -kChunk})   // -kChunk: staged
            for (int bits : {8, 5, 4}) {
                const int n = std::abs(W), calls = n == kChunk ? 1 : 32;   // each call its own rows
                CK(cudaMemcpy(d.nrows, &n, 4, cudaMemcpyHostToDevice));
                ple::Gather a{d.table, d.c, drows, d.nrows, e_big, nullptr};
                a.values = bits < 8 ? values : nullptr, a.bits = bits, a.staged = W < 0 ? staged : nullptr;
                std::vector<double> us, host_us;
                for (int rep = 0; rep < 14; ++rep) {
                    for (auto& r : hr) r = {(int32_t)(rng() % 248320), (int32_t)(rng() % 248320), (int32_t)(rng() % 248320), 0, 0};
                    CK(cudaMemcpy(drows, hr.data(), hr.size() * sizeof(ple::Row), cudaMemcpyHostToDevice));
                    if (W < 0) {
                        const auto t0 = std::chrono::steady_clock::now();
                        ple::stage_rows(d.c, host_table, bits < 8 ? ple::code_row_bytes(bits) : ple::kRowBytes, hr.data(), n, staged);
                        host_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    }
                    cudaGraph_t gr;
                    cudaGraphExec_t ge;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    for (int k = 0; k < calls; ++k) {
                        a.rows = drows + (size_t)k * n;
                        if (n == kChunk) CK(ple::gather_grid(a, n, 192, s, false));
                        else CK(ple::gather_rows(a, n, s, true));
                    }
                    CK(cudaStreamEndCapture(s, &gr));
                    CK(cudaGraphInstantiate(&ge, gr, 0));
                    CK(cudaEventRecord(ea, s));
                    CK(cudaGraphLaunch(ge, s));
                    CK(cudaEventRecord(eb, s));
                    CK(cudaEventSynchronize(eb));
                    float f = 0;
                    CK(cudaEventElapsedTime(&f, ea, eb));
                    if (rep >= 2) us.push_back(1e3 * f / calls);
                    CK(cudaGraphExecDestroy(ge));
                    CK(cudaGraphDestroy(gr));
                }
                std::sort(us.begin(), us.end());
                std::printf("RESULT gather %-7s %4d rows%s  best %8.2f us  median %8.2f us", bits == 8 ? "as E4M3" : bits == 5 ? "5-bit" : "4-bit", n,
                            W < 0 ? " (staged)" : n == kChunk ? " (grid)" : "", us.front(), us[us.size() / 2]);
                std::sort(host_us.begin(), host_us.end());
                if (W < 0) std::printf(", and the host before it best %8.2f us  median %8.2f us", host_us.front(), host_us[host_us.size() / 2]);
                std::printf("\n");
            }
    }
#ifndef _WIN32
    if (registered) {
        CK(cudaHostUnregister(host_table));
        munmap(host_table, table_bytes);
    }
#endif
    if (!registered) CK(cudaFreeHost(host_table));
    std::printf("%d checks, %d failed\n", ck.run, ck.failed);
    return ck.failed ? 1 : 0;
}
