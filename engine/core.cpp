// core.cpp - the forward pass: load and placement, the engine's buffers in the arena, slot state, the round recorded
// once per window bucket (1, 2, 4, 8, 16, 32 rows) and captured as CUDA graphs with PDL in every kernel - with the
// DFlash 2 taps, ring commit and drafter block - the prompt chunk graphs, the launch with a spin wait on the mapped
// done word, the debug graph of ref_match, the per-family profile and the state fingerprints of the identity tests.
#include "names.h"
#include "engine/core.h"

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <fcntl.h>

#include "engine/sha256_linux.h"
#endif

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <thread>
#include <vector>

#include "engine/kernels.h"
#include "engine/log.h"
#include "engine/memplan.h"
#include "engine/ngram_ssd.h"
#include "sdk/nvidia/arena.h"
#include "sdk/nvidia/device.h"
#include "gpu/kernels.h"
#include "gpu/read_speed.h"
#include "sdk/nvidia/stream.h"
#include "sdk/nvidia/vmm.h"
#include "kern/draft/draft.h"
#include "kern/gdn/gdn.h"
#include "kern/hc/hc.h"
#include "kern/head/head.h"
#include "kern/head/head2.h"
#include "kern/moe/moe.h"
#include "kern/ple/ple.h"
#include "kern/prod/k8.h"
#include "kern/prod/k8m.h"
#include "kern/prod/k8r.h"
#include "kern/prod/mx8.h"
#include "kern/prod/prod.h"
#include "kern/qsa/qsa.h"
#include "load/loader.h"
#include "load/ngram_codes.h"

namespace fp4::engine {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr int kH = 2048, kW = 8192;
constexpr int kRows = kMaxWide;                                // rows of the largest window (a wide copy round): the
                                                               // control block's and head results' row arrays; the row
                                                               // buffers are sized for Impl::rows_max
constexpr int kWS = kMaxWindowSlots;
// The draft tree: leaves are QSA slot entries of their own right after the window's slots, at
// most kLeafCap in a window; the QSA kernels take up to 32 entries. A window's slots and leaves never exceed its rows
// (every slot has >= 1 row, every leaf is a row), so they always fit.
constexpr int kQsaSlots = 32;
constexpr int kLeafCap = 16;
static_assert(kWS <= kQsaSlots && kMaxWindow <= kQsaSlots);   // a wide window holds one slot and no leaves
constexpr int kGdnProj = 32 + 32 + gdn::kQkv + gdn::kValue;   // [a | b | qkv | z] = 12,352 outputs
constexpr int kOffA = 0, kOffB = 32, kOffM = 64, kOffZ = 64 + gdn::kQkv;
constexpr int kX16Rows = 16;                                  // windows from this many rows feed 16-bit product rows
constexpr int kRingRows = 48;                                  // PLE ring rows per slot (>= 9 + kMaxWindow);
                                                               // with wide copy rounds 9 + wide (Impl::ring_rows)
constexpr size_t kExpertBytes = 1769472;                       // one routed expert: codes + scales of gate, up, down
constexpr int kTapLd = kern::kDraftTapWidth;                   // a row of taps: [5][2048] f32
constexpr int kMaxChunk = kChunkBuckets[kChunkBucketCount - 1];
// A snapshot point at most this far before a read's end is taken inside the chunk that covers it: the rings are
// positional and the rows past the point must not push out what a resume at the point reads (PLE ring: 9 rows back;
// DFlash ring: kDraftReach back, 2,064 cells).
constexpr int kSnapReach = 16;
// taps of the prompt's last kDraftReach positions (and, with a snapshot inside the read, those of the point's)
constexpr int kRingTapRows = 2048 + 32;
constexpr int kRingCalls = kRingTapRows / kern::kDraftMaxCommit;   // ring commit calls of 32 rows
constexpr int kRingGraphs = 8;                                 // 1, 2, 4, .. 64 calls, then kRingCalls
constexpr int ring_calls(int j) { return std::min(1 << j, kRingCalls); }
// Ring graphs from this many calls on run one pass (tests/kern/draft commitspeed: 64 rows 173 us as 32-row calls,
// 199-229 as one pass; 128 rows 324 against 239)
constexpr int kRingPassMin = 4;
// Joint chunks: the pieces of up to kJointSlots reads in one prompt chunk of at most kJointRows rows (the ring commit
// after it takes the taps of every row: kRingTapRows), in the NVFP4 form.
constexpr int kJointSlots = 16;
constexpr int kJointRows = 2048;
static_assert(kJointRows <= kRingTapRows && kJointSlots <= kQsaSlots);
// Joint chunks in the K8 form may hold more rows (kJointK8Rows): the taps' buffer then holds all of them, and the ring
// commit takes this many at a time.
constexpr int kRingSpan = 2048;
constexpr int kRingSpans = kMaxChunk / kRingSpan;
// Joint K8 chunks of up to this many rows run as one graph, larger ones as the parts of their bucket.
constexpr int kJointWhole = 256;
static_assert(kRingSpan == ring_calls(kRingGraphs - 2) * kern::kDraftMaxCommit);
// qsa::prompt's f16 group keys with joint chunks: at least this many groups (4.2 MB), so that several sequences whose
// rows select share the scratch even when max_context is short (ld_scores = max_context / 4 holds one sequence's)
constexpr int kJointKeys = 16384;
// Prompt chunks of at most this many rows run the shared expert's gate+up on a graph branch (kern/moe moe.h
// MoePromptScratch::side): the routed experts start without waiting for it, about 25 us earlier in each layer. From the
// next bucket on it takes every SM, the routing behind the router waits until it has ended, and the branch gains nothing.
constexpr int kMoeSideRows = 256;
// The GDN row gate's words per layer (cgate): the scan's progress, 32 per slot of the chunk (gdn::Layer::done), then
// out_proj's exits, the gated quantization's progress (16) and its exits (prod.h RowGate).
constexpr int kGateWords = 32 * kJointSlots + 32;
constexpr int kGateExit = 32 * kJointSlots, kGateQuant = kGateExit + 8, kGateQuantExit = kGateQuant + 16;
static_assert(kGateQuantExit < kGateWords);
// Chunk-path layouts of the QSA products inside the GDN projection buffer (row stride kGdnProj).
constexpr int kCq = 0, kCk = qsa::kQg, kCv = kCk + qsa::kKv, kCik = kCv + qsa::kKv;
static_assert(kAcceptRows == kRows && kAcceptCand == kTopK && kAcceptStops == kMaxStopIds);
static_assert(kAcceptGoOn == kFinishNone && kAcceptStop == kFinishStop && kAcceptLength == kFinishLength);
static_assert(kRingRows >= 9 + kMaxWindow);
static_assert(kCik + qsa::kIk <= kGdnProj);
static_assert(kW * 4 + kH * 2 <= kGdnProj * 4);   // layer 0's PLE: K [rows][8192] f32, then e [rows][2048] BF16
// qsa::prompt's lists: the row's columns from k on, which nothing reads once prep has made the row's cells and keys
static_assert(kGdnProj - kCk >= qsa::kPromptList && kCk % 4 == 0 && kGdnProj % 4 == 0);
static_assert(kRingTapRows % kern::kDraftMaxCommit == 0 && ring_calls(kRingGraphs - 1) == kRingCalls &&
              (1 << (kRingGraphs - 2)) < kRingCalls);
static_assert(kDraftReach + kSnapReach <= kRingTapRows);
static_assert(kDraftReach + kSnapReach < kern::kDraftRingCells);   // the point's reach and the read's end share the ring
static_assert(9 + kSnapReach <= kRingRows);
static_assert(sizeof(kern::DraftCommitRow) == 8 && sizeof(kern::DraftSlot) == 16);
static_assert(kern::kDraftAlt == kDraftAlt);

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// KV pages as a bitmap: the lowest and highest page and the count without an allocation.
struct PageSet {
    std::vector<uint64_t> w;
    int n = 0;
    void reset(int pages) { w.assign((static_cast<size_t>(pages) + 63) / 64, 0), n = 0; }
    bool has(int p) const { return (w[static_cast<size_t>(p) >> 6] >> (p & 63)) & 1; }
    void add(int p) {
        if (!has(p)) w[static_cast<size_t>(p) >> 6] |= 1ull << (p & 63), ++n;
    }
    void del(int p) {
        if (has(p)) w[static_cast<size_t>(p) >> 6] &= ~(1ull << (p & 63)), --n;
    }
    int lowest() const {
        for (size_t i = 0; i < w.size(); ++i)
            if (w[i]) return static_cast<int>(i * 64) + std::countr_zero(w[i]);
        return -1;
    }
    int highest() const {
        for (size_t i = w.size(); i-- > 0;)
            if (w[i]) return static_cast<int>(i * 64) + 63 - std::countl_zero(w[i]);
        return -1;
    }
    int size() const { return n; }
};
// The pool's free pages that have memory under them. The fixed pool hands out the page freed last (a stack); the
// on-demand pool its lowest one, so the pages in use stay low and the memory of the free top can go back (kv_trim:
// pages straddle the 8 MiB chunks, a chunk goes only when no page on it has memory).
struct FreeList {
    bool lowest_first = false;
    std::vector<int> stack;   // the fixed pool (reserved for every page: a release allocates nothing)
    PageSet set;              // the on-demand pool
    int size() const { return lowest_first ? set.size() : static_cast<int>(stack.size()); }
    void push(int p) {
        if (lowest_first) set.add(p);
        else stack.push_back(p);
    }
    int pop() {
        if (lowest_first) {
            const int p = set.lowest();
            set.del(p);
            return p;
        }
        const int p = stack.back();
        stack.pop_back();
        return p;
    }
};
// On-demand KV memory (docs/memory.md): the chunk the pool maps at a time (a map costs ~30 us + ~2 us per MiB on the
// host and a fresh chunk's zeroing ~65 us + ~22.5 us per MiB on the GPU, so 8 MiB rather than the driver's 2 MiB: 6.8
// against 18 us of host time per MiB), the memory a grow maps beyond the need (maps come in batches), and the free
// memory an idle engine keeps (kv_trim gives back what lies above kKvTrimHigh, down to kKvKeep).
constexpr size_t kKvChunk = 8ull << 20;
constexpr double kKvGrowStep = 256.0 * 1048576.0, kKvKeep = 256.0 * 1048576.0, kKvTrimHigh = 1024.0 * 1048576.0;

std::string lname(int l, std::string_view rest) { return std::format("model.language_model.layers.{}.{}", l, rest); }

// Kernel families of the profile (bit mask of what record() enqueues).
enum : unsigned { kHc = 1, kGdn = 2, kQsa = 4, kMoe = 8, kPle = 16, kHead = 32, kDraft = 64, kAll = 127 };
constexpr int kFamilies = 7;

int chunk_bucket_index(int rows, int cap) {
    for (int b = 0; b < kChunkBucketCount && kChunkBuckets[b] <= cap; ++b)
        if (rows <= kChunkBuckets[b]) return b;
    return -1;
}

int bucket_index(int rows) {
    for (int b = 0; b < kBucketCount; ++b)
        if (rows <= kBuckets[b]) return b;
    return -1;
}

// Per-round values the host writes before each launch (mapped memory, so no graph node changes). The accept
// kernel writes the keep fields of gslot / qslot inside the round, in the device copy (ctl_gpu) every kernel reads.
struct Control {
    int32_t nrows;                  // live rows of the window
    int32_t dc_n;                   // rows the DFlash 2 ring commit reads (nrows; kept ones land, by ring_end)
    int32_t ds_n;                   // slots of the drafter block: the window's first ds_n slots (0: none)
    int32_t nl;                     // leaves of the window (draft tree): entries of `leaf`
    int32_t ds_n2;                  // a many-row window drafting for more than kDraftSlotsPerCall slots: those beyond
                                    // the first call's (its second draft_round call)
    int32_t pad[11];
    int32_t ids[kRows];             // the window's tokens (hc kEmbed, accept)
    gdn::Slot gslot[kWS];
    qsa::Slot qslot[kQsaSlots];     // the window's slots, then one entry per leaf (from the window's slot count on)
    LeafRow leaf[kLeafCap];         // the leaves' PLE rings (kernels.h leaf_ring)
    ple::Row prow[kRows];
    AcceptSlot acc[kWS];
    kern::DraftCommitRow drow[kRows];   // ring and position of every window row
    int32_t hfull[kRows];           // two-plane head (head2): 1 = the row needs the full two-plane pass (logprobs)
    int32_t hk[kRows];              // two-plane head: the row's own top-k (greedy rows without penalties: 1)
    kern::DraftSample dsamp[kWS];   // speculative sampling: per drafted slot, draw the drafts from q (WindowIn::spec)
    int32_t hn[kRows / 32];         // a wide window (more than 32 rows): live rows of each 32-row head slice
    int32_t dcn[kRows / 32];        // ... and of each 32-row DFlash ring commit slice
    int32_t dgroups[64];            // [slot] the script groups its drafter rounds scan (DraftModel::groups_on)
};
static_assert(offsetof(Control, ids) % 16 == 0 && offsetof(Control, gslot) % 16 == 0 && offsetof(Control, prow) % 16 == 0);

// Per-chunk values of the prompt path, mapped, copied to device memory by the chunk graph's first kernel.
// Images: ids >= kVocab name row id - kVocab of the staging rows (emb_x) instead of an
// embedding row; pos3_on = 1: the QSA prep kernel takes every row's own and group-start (t, h, w) from pos3
// (mrope.h kPos3Words) instead of pos + qslot delta.
struct ChunkControl {
    int32_t nrows;                  // live rows of the chunk
    int32_t tap_off;                // taps of row r go to ring tap row r + tap_off (if in [0, kRingTapRows))
    int32_t pos3_on;                // 1: the rows' positions are pos3's (a media span touches the chunk)
    int32_t snap;                   // k > 0: the job's snapshot point follows row k - 1 (= gslot[0].snap; snapshot_tail)
    int32_t pad[12];
    // the chunk's sequences: entry 0 for a read's chunk; up to kJointSlots for a joint chunk (the joint graphs look at
    // all of them, an entry with nrows 0 is no sequence)
    gdn::Slot gslot[kJointSlots];
    qsa::Slot qslot[kJointSlots];
    int32_t ids[kMaxChunk];
    ple::Row prow[kMaxChunk];
    int32_t pos3[kMaxChunk][kPos3Words];
};
static_assert(offsetof(ChunkControl, ids) % 16 == 0 && offsetof(ChunkControl, prow) % 16 == 0 &&
              offsetof(ChunkControl, pos3) % 16 == 0);

// The lazy GDN commit's flush: one entry per slot whose kept rows still wait (nrows 0,
// pkeep > 0), mapped, copied to device memory by the flush graph's first kernel. Indexed 0.. (not by slot).
constexpr int kFlushSlots = 64;   // = the largest opt.slots
struct FlushControl {
    gdn::Slot gslot[kFlushSlots];
};

// The ring commit after a chunked prompt: rows of call c are drow[32 c ..], cnt[c] of them live; n = all live rows
// (the one-pass commit).
struct RingControl {
    int32_t n;
    int32_t cnt[kRingCalls];
    kern::DraftCommitRow drow[kRingTapRows];
};

// What the head writes for the host and the accept (mapped), row-major per window row.
struct HeadHost {
    int32_t argmax[kRows];
    float max_logit[kRows];
    float lse[kRows];
    int32_t top_id[kRows * kTopK];
    float top_logit[kRows * kTopK];
    float top_logprob[kRows * kTopK];
};

// Debug taps (device): what step_debug copies back (row 0 of a 1-row pass).
struct Taps {
    float* stream0;   // [8192]
    float* R;         // [40][8192] streams before layer l's MoE write
    float* Y;         // [40][2048] layer l's MoE output
    float* w_attn;    // [40][4]
    float* w_mlp;     // [40][4]
    float* idx;       // [40][8] (int bits)
    float* wts;       // [40][8]
    float* h;         // [2048]
};

struct GdnLayer {
    bool fused = false;
    bool k8 = false;                          // kStageGdn: in8 and out8 replace in and out
    bool w4 = false;                          // dense_w4: in is an NVFP4 matrix, in8 unused (out: out.fmt nvfp4,
                                              // or out8 with QWEN4_W4_SKIP=gdn_out; k8: in8 or out8 has weights)
    kern::K8Matrix in8{}, out8{};
    kern::StepUnit out_unit;                  // prompt_out64: of the steps of out8's rows
    kern::ProdMatrix in;                      // fused [a; b; qkv; z]
    kern::ProdMatrix a, b, qkv, z;            // when the four are not contiguous
    kern::ProdMatrix out;
    gdn::Layer L{};
    gdn::Layer Lc{};                          // the prompt chunk form (gdn::chunk)
    gdn::Layer Lf{};                          // the flush form (window kernel on FlushControl entries)
};

struct QsaLayer {
    kern::ProdMatrix q, k, v, ik, o;
    // kStageAttnQ/K/V/O: each of q8, k8m, v8, o8 that has weights (w != nullptr) replaces q, k, v, o
    kern::K8Matrix q8{}, k8m{}, v8{}, o8{};
    kern::K8Matrix in8{};                     // prompt_wht: [q; k; v; index], the K8 prompt chunks' one input product
    kern::StepUnit o_unit;                    // prompt_out64: of the steps of o8's rows
    qsa::Layer L{};
    qsa::Layer Lc{};                          // the prompt chunk form (qsa::prompt)
};

// Score mode: per-chunk inputs and outputs in mapped memory, chunk_cap rows.
struct ScoreIo {
    int32_t* ctl = nullptr;      // [0] has_gather, [1 + b] live rows of head block b
    int32_t* next = nullptr;     // [cap]
    int32_t* gather = nullptr;   // [cap][kScoreTop]
    int32_t* top_id = nullptr;   // [cap][kScoreTop]
    float* top_lp = nullptr;     // [cap][kScoreTop]
    float* rest = nullptr;       // [cap]
    float* next_lp = nullptr;    // [cap]
    float* g_lp = nullptr;       // [cap][kScoreTop]
    float* g_rest = nullptr;     // [cap]
    int32_t* force = nullptr;    // [kLayers][cap][8] routed experts to use (row r: -1 at [r][0] = its own choice)
    int32_t* experts = nullptr;  // [kLayers][cap][8] the routed experts every row used
};
static_assert(kScoreTop == kScoreK);
constexpr int kScoreBlocks = kChunkBuckets[kChunkBucketCount - 1] / kScoreBlock;
// ScoreIo::ctl: [0] has_gather, [1 + b] live rows of head block b, [kScoreSub + q] live rows of 32-row group q
constexpr int kScoreSub = 1 + kScoreBlocks, kScoreCtlWords = 640;
static_assert(kScoreSub + kChunkBuckets[kChunkBucketCount - 1] / 32 <= kScoreCtlWords);

// convert_stage2: the model layers whose o_proj (kStageAttnO) and shared expert (kStageShared)
// become K8, bit l = layer l. o_proj: attention layers 3, 7, 23, 27, 31, 35, 39 (not 11, 15, 19); shared: 0..19.
constexpr uint64_t kAttnOLayers = (1ull << 3) | (1ull << 7) | (1ull << 23) | (1ull << 27) | (1ull << 31) | (1ull << 35) | (1ull << 39);
constexpr uint64_t kSharedLayers = (1ull << 20) - 1;
// prompt_wht: the layers whose shared gate+up has a copy for rows with one scale each: all whose MoE block a prompt runs (not
// the last one's, record_chunk tail_dead)
constexpr uint64_t kWhtShared = (1ull << (kLayers - 1)) - 1;
// dense_w4: the hashes of the side files with every dense_w4 matrix (CoreOptions::w4_file; any of them is accepted) and
// the matrix types that stay K8 / BF16 for quality. All the files pass the quality test (tests/gate) with this skip
// list.
struct W4Known { const char* sha; const char* what; };
constexpr W4Known kW4Known[] = {
    // fitted on a corpus that is not published
    {"41af76fd3ac89f615076513b78aaef3896560e353fb019b520fde64052456bf3", "own corpus"},
    // fitted on publishable text only
    {"5c2bc46f42e4836af9ee2988d58f532e0ede9373112c968990c3d8aa89870417", "public text, first edition"},
    // fitted on publishable text only, 2.8M tokens of it: the file to download
    {"7c48f3905f74ca8b83eb083b028b1a5b640f305d33f3d1b35b853142af11ef3b", "public text, third edition"},
};
constexpr uint64_t kK4x1Layers = (1ull << kLayers) - 1;   // prompt_k4x1's layers, bit l = layer l
constexpr float kK4x1TwoMin = 0.17f;   // its pairs with a routing weight from here on keep two terms
constexpr const char* kW4DefaultSkip = "gdn_out,shared,attn_o@11,attn_o@15,attn_o@19";

// The auto KV pool and the auto snapshot pool: memplan.h (kKvAuto*, kSnapAuto*), sized in configure().

kern::ProdMatrix bf16_matrix(const void* w, int M, int K) {
    return kern::ProdMatrix{kern::WFmt::bf16, M, K, kern::prod_chains(kern::WFmt::bf16, M, K), w, nullptr, 1.f};
}

// The drafter's hot ids: 128K of them keep the accepted drafts on code and cover other languages better than 96K, whose
// shorter scan does not pay for its lost drafts. Every round scans those of them that any text may hold (100K), and of
// the other ids the groups of the scripts its conversation is in; the prompt's ids outside both are scored one
// by one.
constexpr int kDraftVocab = 131072;
constexpr int kHeadApproxDefault = 128;
// QWEN4_DRAFT_VOCAB_ORDER=<file>: int32 ids, most wanted first (experiments); unset: kern/draft/hot_vocab.inc.
std::vector<int> draft_vocab_order() {
    std::vector<int> v;
    const char* e = std::getenv("QWEN4_DRAFT_VOCAB_ORDER");
    if (!e || !*e) return v;
    if (FILE* f = std::fopen(e, "rb")) {
        int x;
        while (std::fread(&x, 4, 1, f) == 1) v.push_back(x);
        std::fclose(f);
    }
    return v;
}

// CTAs of a prompt chunk's n-gram gather
constexpr int kGatherCtas = 4 * gpu::kSMs;

// Two events of a fork and join inside a stream capture; they only carry dependencies (no timing).
struct ForkEvents {
    cudaEvent_t fork = nullptr, join = nullptr;
    ForkEvents() = default;
    ForkEvents(const ForkEvents&) = delete;
    ForkEvents& operator=(const ForkEvents&) = delete;
    ~ForkEvents() {
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
    }
};

// Test only (tests/engine/reopen_tests): QWEN4_TEST_OPEN_OOM=arena|graphs makes the next
// start fail there with an out-of-memory, as a full share would, and clears the variable, so the server's retry
// (engine.cpp) opens a second engine in the process. One getenv per start; unset, nothing changes.
bool test_open_oom(std::string_view at) {
    const char* e = std::getenv("QWEN4_TEST_OPEN_OOM");
    if (!e || at != e) return false;
#ifdef _WIN32
    _putenv_s("QWEN4_TEST_OPEN_OOM", "");
#else
    unsetenv("QWEN4_TEST_OPEN_OOM");
#endif
    return true;
}

}  // namespace

// The longest a prompt chunk's graph may take before the engine calls it hung (Impl::launch).
constexpr double kChunkTimeoutMs = 120000.0;

struct Core::Impl {
    ~Impl();
    CoreOptions opt;
    gpu::DeviceInfo dev;
    std::unique_ptr<gpu::Arena> arena;
    gpu::Stream stream;
    std::unique_ptr<load::Weights> w;
    gpu::DoneWord done;
    std::string report;
    double load_s = 0, relayout_s = 0, convert_s = 0;
    unsigned stage2g = 0;                     // format groups in effect (kStage*)
    int moe_yfmt = kern::kMoeYf32;            // the y format the MoE prompt scratch is sized for (moe_y: f16)
    double k8_freed = 0;                      // BF16 bytes the int8 forms no longer use (left in place)
    // The expert scale codes: relayout() re-codes each layer's routed expert scales as sc5 codes in place
    // (MoeLayer::sc5); off only when the KV pool is too small a scratch (sc5_layer); the counts for the report
    bool sc5 = true;
    int sc5_layers = 0;
    size_t sc5_raw = 0, sc5_coded = 0, sc5_esc_gu = 0, sc5_esc_dn = 0;
    std::string sc5_note;
    bool w4 = false;                          // dense_w4 (kStageDenseW4): the K8 groups as NVFP4 (convert_w4)
    double w4_k8 = 0, w4_bytes = 0;           // dense_w4: bytes per pass of those matrices as K8 and as NVFP4
    double w4_bf16 = 0;                       // dense_w4: of those, matrices that were BF16 (v, index q/k, o 11/15/19): BF16 bytes
    int w4_count = 0, w4_file_count = 0;
    int w4_kept = 0;                          // dense_w4: matrices QWEN4_W4_SKIP keeps K8 (w4_skip)
    std::string w4_skip_list;                 // dense_w4: the skip list in effect (QWEN4_W4_SKIP or kW4DefaultSkip)
    // prompt_k8 (CoreOptions::prompt_k8, QWEN4_PROMPT_K8): the dense_w4 matrices that were K8 keep that form too
    // (behind their NVFP4 bytes, in the same BF16 tensor: no extra memory); prompt chunks run K8 (+ dense_a8), windows
    // and score mode NVFP4 (QWEN4_SCORE_FORM=prompt: score mode on K8, tests/gate)
    bool prompt_k8 = false, score_k8 = false;
    // prompt_r16 (CoreOptions::prompt_r16, QWEN4_PROMPT_R16=1): the K8 prompt chunks keep the streams in BF16 (cR16,
    // hc.h Read::R16, ple.h Mix::R16) and round the blocks' outputs y to BF16; every other chunk graph keeps f32.
    // cr16_only: no graph uses f32 streams (no NVFP4 chunks, score mode on K8), so the streams buffer has BF16 size;
    // else it has f32 size and the K8 chunks use its first half.
    bool prompt_r16 = false, cr16_only = false, r16_asked = false;
    // prompt_hc2 (CoreOptions::prompt_hc2, QWEN4_PROMPT_HC2): the hc reads of the prompt_r16 chunks at
    // hc::Read::hc2 = this level (kHc2Level when on, 0 off)
    int hc2 = 0, hc2_asked = 0;
    // y is rounded where it is written and kept as BF16 rows (cY16, hc.h Read::y16, ple.h Mix::y16): the bits of rounding it
    // where it is read, at half the bytes. Which chunk graphs: chunk_y16. Off where a writer of y has only an f32 form.
    bool prompt_y16 = false;
    // prompt_k8_min: reads shorter than this run NVFP4 chunks (g_chunk4 / g_part4, the
    // windows' bits). K8 saves ~5 % of the read, a few ms below 4K tokens, while a short prompt read on K8 changes
    // the text the model writes and measured 4 % fewer drafter tokens per round on new code.
    int k8_min = 0, chunk4_graphs = 0;
    // prompt_gdnc (CoreOptions::prompt_gdnc, QWEN4_PROMPT_GDNC): prompt chunks run the GDN scan in chunked
    // (WY) form on tensor cores (gdn::chunk_wy, f16 operands); windows keep the serial scan. Score graphs follow it
    // only with QWEN4_SCORE_FORM=prompt (score_prompt), so the decode form stays the windows' arithmetic
    bool gdnc = false, score_prompt = false;
    // prompt_mz16 (CoreOptions::prompt_mz16, QWEN4_PROMPT_MZ16): chunk_wy reads m and z rounded to f16, written as f16
    // rows by the input product (kern::Y16) or rounded by the scan where the chunk is too small for that; the attention
    // reads all of [q; k; v; index] as f16 rows where they are one product (prompt_wht)
    bool mz16_asked = false, mz16 = false;
    // prompt_wht (CoreOptions::prompt_wht, QWEN4_PROMPT_WHT): the K8 copies of in_proj and of [q; k; v; index] are k8r.h's
    // (K8Matrix::rot), so the rows in front of them get one scale each; so are the copies of the shared experts' gate+up in the
    // layers of wht_shared (bit l = layer l; 0 without wht; convert_stage2 clears a layer it finds no room for), with the
    // router's rows behind them in the layers of wht_router. Those are sh_gur, for the K8 chunks' MoeLayer::sh_gur only: every
    // other graph runs the layer's own form
    bool wht_asked = false, wht = false;
    uint64_t wht_shared = 0, wht_router = 0;
    kern::K8Matrix sh_gur[kLayers]{};
    // prompt_mz8 (CoreOptions::prompt_mz8, QWEN4_PROMPT_MZ8): in_proj's K8 copies are turned (K8Matrix::turned) and give the scan
    // m and z in bytes (gdn::Layer::mz8)
    bool mz8_asked = false, mz8 = false;
    // The ends of BF16 tensors whose smaller forms (convert_stage2) need less: room for such copies, no memory on top
    std::vector<std::span<uint8_t>> spare;
    uint8_t* spare_take(size_t bytes);
    // prompt_out64 (CoreOptions::prompt_out64, QWEN4_PROMPT_OUT64): out_proj's and o_proj's K8 products of the K8 prompt chunks
    // take rows with a whole-number step per 64 values (kern/prod/k8m.h)
    bool out64_asked = false, out64 = false;
    // prompt_k4x2 (CoreOptions::prompt_k4x2, QWEN4_PROMPT_K4X2): the K8 prompt chunks run the routed experts as k4x2
    // (MoeLayer::a4: x and h as two NVFP4 terms on mxf4nvf4); every other graph keeps the layers' own form (moe_a8 in
    // the server's set), decode included. On by default: faster long reads, and closer to f16 activations than moe_a8
    bool k4x2 = true;
    // prompt_k4x1 (CoreOptions::prompt_k4x1, default off): bit l = layer l's experts on one term in those chunks
    uint64_t k4x1 = 0;
    // prompt_ysum (CoreOptions::prompt_ysum, default off): the experts' outputs are summed in the L2 in those chunks
    bool ysum = false;
    // prompt_a16 (CoreOptions::prompt_a16, QWEN4_PROMPT_A16=1): the K8 prompt chunks' selecting rows attend with q and
    // P rounded once to bf16 and ex2.approx (qsa::Layer::a16, kv8 only); windows, the NVFP4 chunks and score mode's
    // decode form keep the exact form
    bool a16 = false, a16_asked = false;
    // prompt_kvshare (CoreOptions::prompt_kvshare, QWEN4_PROMPT_KVSHARE=1): those rows load the union of up to 4
    // neighbours' selections once (qsa::Layer::kvshare); only where a16 acts
    bool kvshare = false, kvshare_asked = false;
    // prompt_kvall (CoreOptions::prompt_kvall, QWEN4_PROMPT_KVALL=1): the rows that attend everything share too
    // (qsa::Layer::kvall); only where kvshare acts
    bool kvall = false, kvall_asked = false;
    bool kvf16 = false, kvf16_asked = false;   // prompt_kvf16 (CoreOptions, QWEN4_PROMPT_KVF16=1): in f16 (qsa::Layer::kvf16)
    bool sel8 = false, sel8_asked = false;     // prompt_sel8 (CoreOptions, QWEN4_PROMPT_SEL8=1): int8 scores (qsa::Layer::sel8)
    int pk8_count = 0;                        // matrices with both forms
    double pk8_bytes = 0;                     // their K8 bytes (per prompt pass)
    bool w4_skip_env = false;                 // the skip list is QWEN4_W4_SKIP's
    // dense_w4 side file (CoreOptions::w4_file, w4_open): calibrated NVFP4 values of the dense matrices
    std::unique_ptr<model::TensorIndex> w4_index;
    std::FILE* w4_fp = nullptr;
    std::string w4_note;                      // what came from where (startup report)
    // The side file's SHA-256 takes ~0.5 s: w4_open starts it on a thread of its own beside the plan, the pinning and
    // the load, w4_check takes the result after the load. Until then dense_w4 counts as on; a file w4_check
    // refuses fails this start, and Core::open starts again with the file refused, so the form is exactly the one
    // without it.
    std::string w4_hash_got;                  // written by the thread, read after its join
    double w4_hash_s = 0;                     // the hash's own time
    std::string w4_refused;                   // Core::open's second start: why the first one refused the file
    std::string w4_late;                      // set by w4_check when it refuses the file
    std::jthread w4_hash;                     // after what it writes: joined before those go
    struct W4Part {
        std::string name;                     // tensor prefix in the side file; empty: RTN (to nearest) from BF16
        int rows = 0;
    };
    // dense_w4 calibration (QWEN4_W4_HESS=<dir>, debug, default off): H = X^T X (f32, upper 128-tiles) of every
    // dense_w4 matrix input over the prompt chunks' rows; hess_dump writes them to <dir>
    struct Hess {
        int layer = 0, K = 0;
        const char* what = "";               // gdn_in, gdn_out, attn_in (q / k / v / index q/k), attn_o, sh_in, sh_down
        float* H = nullptr;                  // [K][K] device
    };
    std::vector<Hess> hess;
    std::string hess_dir;
    unsigned long long* hess_n = nullptr;     // [hess.size()] rows accumulated (device)
    // index into hess (-1: not captured) of layer l's input (0), output-projection input (1), shared expert input (2)
    // and shared expert down input hs (3)
    int hess_at[kLayers][4];
    Result<void> hess_init();
    // QWEN4_DUMP_QSA=<dir> (debug, default off): the prompt chunks copy the index queries of every
    // 64th position of attention layers kQdumpLayer into qdump (device, [qdump_rows][512] each); qsa_dump writes them
    // and the slot's group keys of those layers to <dir>
    static constexpr int kQdumpLayers = 3;
    static constexpr int kQdumpLayer[kQdumpLayers] = {0, 4, 8};   // model layers 3, 19, 35 (39 keeps no queries)
    std::string qdump_dir;
    float* qdump[kQdumpLayers]{};
    int qdump_rows = 0;
    int32_t* qsel_dump[10]{};       // the last chunk's selections of every attention layer ([chunk rows][512]) and its slot
    int32_t* qsel_slot = nullptr;
    bool null_weight = false;                 // QWEN4_GATE_NULL: one weight changed by its last bit (quality noise)
    kern::Head2 head2m{};                     // kStageHead: lm_head as two int16 planes + this table
    float2* head2_table = nullptr;
    double hc_e4_bytes = 0;                   // kStageHc: bytes of the 81 modules' reads after conversion
    // score mode
    float* slogits = nullptr;                 // [kScoreBlock][kVocab]
    ScoreIo sio{}, sio_dev{};
    gpu::Graph g_score[kChunkBucketCount];

    // layers
    std::vector<model::LayerKind> kind;
    hc::Module hc_attn[kLayers]{}, hc_mlp[kLayers]{}, hc_mixer{};
    int gdn_index[kLayers]{}, qsa_index[kLayers]{};
    std::vector<GdnLayer> gdn;                // 30
    std::vector<QsaLayer> qsa;                // 10
    kern::MoeLayer moe[kLayers]{};
    kern::ProdMatrix ple_key, ple_value;
    ple::Gather ple_gather{};
    // --ngram-ssd: the page cache and the staged rows the windows' gather reads ([rows][16][128], mapped)
    std::unique_ptr<NgramSsd> ngram;
    uint8_t* stage_w = nullptr;            // host view, kRows rows
    const uint8_t* stage_w_dev = nullptr;
    // A prompt chunk's rows of the n-gram table, put there by the host (launch_chunk; --ngram-ssd before the launch):
    // [chunk_cap][16][ngram_row()], mapped, 32 MiB for 16,384 rows. None with the table in the block (tables_gpu): the
    // chunks' gather then reads it itself.
    uint8_t* stage_c = nullptr;            // host view
    const uint8_t* stage_c_dev = nullptr;
    const uint8_t* ngram_host = nullptr;   // the table, where it lies in the computer's memory
    int ngram_row() const { return opt.ngram_bits < 8 ? ple::code_row_bytes(opt.ngram_bits) : ple::kRowBytes; }
    ple::Mix ple_mix{};
    const void* lm_head = nullptr;
    const uint16_t* embed = nullptr;

    // row buffers, [kRows][..] each
    float *R = nullptr, *X = nullptr, *Y = nullptr, *Wv = nullptr;
    float *proj = nullptr, *qs = nullptr, *stage = nullptr, *r = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *ik = nullptr, *qn = nullptr, *iq = nullptr, *scores = nullptr;
    int32_t* sel = nullptr;
    uint32_t* hist = nullptr;
    float *part_o = nullptr, *part_ml = nullptr, *rwin = nullptr, *u = nullptr;
    void* moe_base = nullptr;
    kern::MoeScratch moe_s{};
    uint16_t* ple_e = nullptr;
    // 16-bit copies of the product inputs for windows of kX16Rows rows and more (prod.h XFmt::x16: above 8 rows the f32
    // rows, read by every tile from L2, slow the products down): X16 = bf16(mixed) of the attention reads, Z16 =
    // bf16 of the GDN output r / the attention output u. The same values as the rounding inside the products.
    uint16_t *X16 = nullptr, *Z16 = nullptr;
    uint16_t* X16h = nullptr;                 // dense_w4: f16(mixed) of the attention reads (the NVFP4 in-projections)
    // dense_a8 (kStageDenseA8): int8 activation rows + their scales for the K8 products, windows (Q8 [kRows][4096],
    // QS) and prompt chunks (cq8 [chunk_cap][4096], cqs), out_proj / o_proj too. A power-of-two scale per 32
    // values (k8.h prod8g: QS / cqs [rows][128]).
    bool a8 = false;
    // prompt_qfuse: with a8, gdn::chunk / chunk_wy and qsa::prompt write out_proj's / o_proj's input as cq8 / cqs
    // themselves (gdn::Layer::q8, qsa::Layer::q8), hc::read_chunk the input products' and the experts' k4x2 rows
    // (hc::Read::q8, x4; its hc2 >= 3 forms only): no quantization pass.
    // QWEN4_QFUSE=0 (the passes) / gdn / attn / hc (only that producer): forward_tests prompt qfuse compares the forms
    bool qfuse = true, qfuse_gdn = true, qfuse_attn = true, qfuse_hc = true;
    int8_t *Q8 = nullptr, *cq8 = nullptr;
    float *QS = nullptr, *cqs = nullptr;
    float *ple_K = nullptr, *ple_V = nullptr, *ring = nullptr;
    void *ple_work = nullptr, *hc_work = nullptr, *head_scratch = nullptr;
    float* logits = nullptr;                  // [kRows][kVocab]
    uint16_t* head_x16w = nullptr;            // wide copy rounds with the approximate head: f16 rows of the screen
    float* head_pmax = nullptr;               // ... and its maxima per 128 ids (head2_screen_rows' pmax)
    float* gdn_state = nullptr;               // [slots][30][gfl]
    // CoreOptions::gdn16 (Ultra mode, default off): S of the GDN states (slots, snapshots, staging) in 16 bits,
    // gdn::kS16Bf16 / kS16F16 (gdn::Layer::s16), set first thing in init(); gfl = floats of one layer's state block.
    int gdn16 = 0;
    size_t gfl = gdn::kStateFloats;
    // CoreOptions::gdn_log: rows of a slot's log (0: off), and the logs [slots][30][gdn_log][kLogFloats]
    int gdn_log = 0;
    float* gdn_logs = nullptr;
    uint8_t* kv_pool = nullptr;
    int kv_pages = 0;
    // Key16 (CoreOptions::qsa_key16, QWEN4_QSA_KEY16): the f16 copy of the group keys, one qsa::kK16Page block per KV
    // page plus one for the leaves (block kv_pages); decode windows select from it (bound16 + pick, the same groups as
    // score + select). Its bytes count in kv_gib (kv_page_cost)
    bool key16 = false;
    uint8_t* ikey16 = nullptr;
    // On-demand KV memory (CoreOptions::kv_on_demand; off: the fixed pool in the block): the pool's and the Key16
    // copy's addresses reserved at start (kv_vm, the copy at kv_k16_off), memory mapped only under the pages that have
    // it ("backed"): every page in use, the free pages of free_pages. chunk_ref: the backed pages (and the leaves'
    // Key16 block) on each chunk. kv_grow_failed: when a map last failed (no new try for a second; the cache makes room
    // meanwhile).
    std::unique_ptr<gpu::VirtualRange> kv_vm;
    size_t kv_k16_off = 0;
    std::vector<int> chunk_ref;
    PageSet free_unbacked;
    bool kv_vmm = false;
    Clock::time_point kv_grow_failed{};
    bool kv_grow_fail_said = false;
    std::string kv_map_error;
    size_t kv_map_cap = 0;                    // test only (Core::set_kv_map_cap): maps beyond fail as out of memory
    bool kv_auto = false;                    // CoreOptions::kv_gib 0: the pool sized from the free share (kKvAuto*)
    // The memory plan (memplan.h, configure()): the machine's numbers it was made from, its choice, and the block's
    // bytes besides the weights (with the pool). plan_only: Core::plan, no CUDA; device_before: the bytes the server
    // takes before the engine that the counters do not show yet (Core::plan: the vision tower).
    SystemMemory sys;
    PoolPlan pool;
    size_t block_mine = 0;
    bool planned = false;
    bool plan_only = false;
    double device_before = 0;
    double pinned_tables = 0, pinned_buffers = 0, weights_device = 0, engine_device = 0;
    double device_tables = 0;   // the gather tables in the block (CoreOptions::tables_gpu), else 0
    double graph_bytes = 0;     // graph_estimate(): the device bytes init()'s CUDA graphs will take (the plan keeps them)
    std::array<double, kEngineParts> dry_parts{};   // the last dry layout's bytes by EnginePart (Core::plan)
    bool kv8 = false;                        // kStageKv8: int8 KV pages (qsa.h), fixed at start
    int kvq = 0;                              // tests/gate: kv8's values in BF16 pages (QWEN4_KV8_EMU=<group>), 0 = off
    // QWEN4_GATE_DFAKE (tests/gate, score mode in the prompt form): the K8 chunk products in another number format,
    // emulated. dfa: the activation form (kern::kFake*), dfw: their weights as MXFP8 values in BF16 instead of NVFP4 +
    // K8 (dfw_m: those matrices); dq16 [chunk_cap][4096] the emulated rows
    int dfa = 0;
    bool dfw = false, dfw_bf = false;   // dfw_bf: the BF16 weights kept as they are (a check of the path)
    std::vector<const void*> dfw_m;
    uint16_t* dq16 = nullptr;
    size_t page_b = qsa::kPageBytes;          // bytes of one KV page in this format
    float* tail = nullptr;                    // [slots][kTailFloats]
    int32_t* force_dev = nullptr;             // device view of the forced routing (debug graph)
    Taps taps{};
    int ld_scores = 0, ld_pages = 0;
    int kg16_groups = 0;                      // the groups ckg16 holds: ld_scores, kJointKeys at least with joint chunks
    // test hooks
    float *snap_gdn = nullptr, *snap_tail = nullptr;   // [slots][..]
    uint8_t* snap_ring = nullptr;             // [slots][ring kv + tags] (drafter)
    unsigned long long* hash_acc = nullptr;   // device [8]
    struct Saved {
        bool valid = false;
        int pos = 0, prev1 = 0, prev2 = 0;
        int delta = 0, media_end = 0;
    };
    std::vector<Saved> saved;

    // DFlash 2
    bool drafter = false;
    kern::DraftModel dmodel{};
    kern::DraftRings rings{};
    void* draft_scratch = nullptr;
    void* draft_screen = nullptr;             // the fast drafter's head screen, in script groups
    int32_t* extra_host = nullptr;            // mapped [slots][kDraftExtra] + [slots]: each slot's prompt ids outside
    int32_t* extra_dev = nullptr;             // the script groups it scans (DraftModel::extra; null: no prompt chunks)
    std::vector<int8_t> id_group, id_speaks;  // [vocab] the drafter's script groups (draft_vocab_groups)
    struct PromptIds {                        // a slot's prompt ids outside script group 0, first come, at most
        std::vector<int32_t> ids;             // kDraftExtra of a group
        int count[kern::kDraftGroups + 1]{};
        int listed = 0;                       // the groups extra_host's list was made for (0: to be made)
    };
    std::vector<PromptIds> prompt_ids;        // [slots]
    int head_approx = 0;                      // QWEN4_HEAD_APPROX=C: the head's screen (head2.h Head2::approx)
    void* head_screen = nullptr;              // its NVFP4 copy of the whole head (draft_screen_bytes(0), 286 MB)
    bool head3 = false;                       // CoreOptions::head3: that copy in 3 bits (kern::kScreen3Bytes, 207 MB)
    float* dtaps = nullptr;                   // [kRows][kTapLd] the window's taps (f16: the NVFP4 drafter reads them)
    // Tests only (test_hooks and QWEN4_CUT_TAP=<layer>): `mixed` of that layer's attention read for
    // every row of a window, [N][2048] f32 (Core::cut_taps). Off: no buffer, no launch.
    int cut_tap = -1;
    float* cut_taps = nullptr;
    float* taps_ring = nullptr;               // [kRingTapRows][kTapLd] taps of a chunked prompt's last positions (same)
    // The read's ring commit as one pass over all rows (the same cells): its work (draft_commit_rows_bytes) in
    // taps_ring's upper half, which the f16 taps leave free. The 128-row windows' commit takes the same pass and work.
    // QWEN4_RING_PASS=0 (read once at open): 32-row calls in both.
    bool ring_pass = true;
    void* ring_work = nullptr;
    int32_t* ring_end = nullptr;              // device [slots]: written by accept
    int32_t* dslot = nullptr;                 // device [kWS][4]: DraftSlot of the next block, written by accept
    kern::DraftQ* qtab = nullptr;             // device [slots]: the sampled drafts' q rows (speculative sampling)
    int32_t* dout_ids_host = nullptr;         // mapped [kWS][7]
    int32_t* dout_ids_dev = nullptr;
    float* dout_q_host = nullptr;             // mapped [kWS][7]
    float* dout_q_dev = nullptr;
    int32_t* dout_alt_host = nullptr;         // mapped [kWS][kDraftAlt]: the first position's alternatives (tree)
    int32_t* dout_alt_dev = nullptr;
    float* dout_altq_host = nullptr;          // mapped [kWS][kDraftAlt]
    float* dout_altq_dev = nullptr;

    // prompt chunks: buffers for chunk_cap rows
    int chunk_cap = 0, chunk_graphs = 0;
    float *cR = nullptr, *cX = nullptr, *cY = nullptr, *cWv = nullptr, *cproj = nullptr;
    uint16_t* cR16 = nullptr;                 // prompt_r16: cR's bytes as BF16 streams [chunk_cap][8192]
    uint16_t* cY16 = nullptr;                 // chunk_y16: cY's bytes as BF16 rows [chunk_cap][2048]
    int y32_rows = 0;                         // the f32 rows cY has room for (chunk_y32_rows)
    float *cqn = nullptr, *ciq = nullptr, *crwin = nullptr;
    int32_t* csel = nullptr;
    uint32_t* chist = nullptr;
    uint8_t* ckg16 = nullptr;                 // qsa::prompt's f16 group keys (scratch_kg16, required)
    uint16_t* cx16 = nullptr;                 // [chunk_cap][4096] 16-bit product inputs
    unsigned* cgate = nullptr;                // [30][kGateWords] GDN row-gate words: scan progress [32 per slot], out_proj exits; dense_a8: quantization progress [16], exits
    unsigned* gdn_ready = nullptr;            // wide: [30][rows_max][gdn::kReadyFlags] GDN row handoff (gdn.h Layer::ready)
    // Windows of 33..64 rows: the dense NVFP4 products by prod_rows_mid's forms; its partial sums and counters (sized
    // for o_proj, 2048 x 4096, the one shape that takes a partial-sum form). QWEN4_MID=0 (tests) keeps prod_rows'
    // tiles.
    bool mid = false;
    float* mid_part = nullptr;
    int* mid_ctr = nullptr;
    size_t mid_part_bytes = 0;
    static constexpr int kMidCounters = 256;
    // Windows of 33..64 rows: the MoE by moe() on its decode kernels (a scratch of kMoeMidRows rows) instead of
    // moe_prompt (the same bits). QWEN4_MOE_MID=0 (tests) keeps moe_prompt there.
    bool moe_mid = false;
    // Decode windows of more than 32 rows and prompt chunks of up to kMoeSideRows: the shared expert's gate+up on a graph
    // branch beside the router and the routed experts; QWEN4_MOE_SIDE=0 (tests) keeps it in line
    gpu::Stream moe_side;
    ForkEvents moe_ev;
    uint16_t* emb_x = nullptr;                // [chunk_cap][2048] BF16: a chunk's image rows (ids >= kVocab)
    float *cple_K = nullptr, *cple_V = nullptr;   // a chunk's PLE rows of layer 0: K and e in cproj
    uint16_t* cple_e = nullptr;
    void *hc_cwork = nullptr, *moe_pbase = nullptr;
    // Shared prompt scratch: cproj, cX, emb_x, qsa's qn / iq / sel, cple_V and the MoE prompt scratch in one region, by
    // phase (share_plan). QWEN4_SCRATCH_SHARE=0 (read once at open) and QWEN4_W4_HESS: separate buffers.
    // share_note: why not, for the start report.
    bool scratch_share = true;
    size_t share_bytes = 0, share_saved = 0;
    std::string share_note;
    kern::MoePromptScratch moe_ps{};
    // A snapshot inside a chunk: the 30 GDN states, then the TAIL, at the job's snapshot point, written by gdn::chunk
    // and snapshot_tail; copied into a pool entry by snapshot_save_staged
    float* stage_snap = nullptr;
    ChunkControl* cctl = nullptr;             // mapped host view
    ChunkControl* cctl_dev = nullptr;
    ChunkControl* cctl_gpu = nullptr;         // device copy
    RingControl* rctl = nullptr;
    RingControl* rctl_dev = nullptr;
    RingControl* rctl_gpu = nullptr;
    FlushControl* fctl = nullptr;             // mapped host view (lazy GDN commit)
    FlushControl* fctl_dev = nullptr;
    FlushControl* fctl_gpu = nullptr;         // device copy

    // mapped
    Control* ctl = nullptr;                   // host view; ctl_dev for kernels
    Control* ctl_dev = nullptr;
    Control* ctl_gpu = nullptr;               // device copy, made by each round's first kernel: what the kernels read
    int32_t* pages_host = nullptr;            // [slots][ld_pages]
    int32_t* pages_dev = nullptr;
    HeadHost* head_host = nullptr;
    HeadHost* head_dev = nullptr;
    AcceptOut* acc_host = nullptr;            // [kWS]
    AcceptOut* acc_dev = nullptr;
    int32_t* history_host = nullptr;          // [slots][max_context] tokens by position (device penalties)
    int32_t* history_dev = nullptr;
    int32_t* force_host = nullptr;            // [40][8], mapped; force_dev points at its device view
    int32_t* xstat_host = nullptr;            // QWEN4_TRIM_STATS: [40][32][8] every row's experts, mapped
    int32_t* xstat_dev = nullptr;
    uint8_t* route_host = nullptr;            // [32][40][8] every row's routed experts of the last full window, mapped
    int32_t* mask_host = nullptr;             // [kMaxWindow][kHead2MaskLd] masked rows' ids (WindowIn::allow), mapped;
    int32_t* mask_dev = nullptr;              // the head's prep reads a row's list only when hfull says masked
    uint32_t* bits_host = nullptr;            // [kMaxWindow][kMaskWords] bitmask rows (WindowIn::allow), mapped;
    uint32_t* bits_dev = nullptr;             // read by prep only for rows hfull marks kHead2Bits(Full)
    uint8_t* route_dev = nullptr;             // (written by the MoE's top-k kernel: MoeLayer::route)

    // graphs: per bucket the prompt form (no head), the full round (head, accept, commits) and the full round with
    // the drafter block for 1 slot; per chunk bucket the prompt chunk, whole and in parts; the
    // ring commit after a chunked prompt (1 .. 64 calls)
    gpu::Graph g_body[kBucketCount], g_full[kBucketCount], g_draft[kBucketCount], g_debug;
    gpu::Graph g_dtier[kDraftTiers][kBucketCount];   // tiers 1..: the drafter block for 2..4, 5..8, 9..16 slots
    int draft_tiers = 1;                      // tiers built (the slots and multi_draft decide)
    gpu::Graph g_chunk[kChunkBucketCount], g_ring[kRingGraphs];
    // Layer 0 up to its n-gram rows, the start of every chunk (launch_chunk): one graph per form of a chunk and bucket, the
    // same for the whole chunk and its first part
    enum ChunkForm { kChunk8, kChunk4, kChunkScore, kChunkJoint4, kChunkJoint8, kChunkForms };
    gpu::Graph g_first[kChunkForms][kChunkBucketCount];
    gpu::Graph g_part[kChunkBucketCount][kLayers];   // part p of bucket b: layers [p part_l[b], ...), part_n[b] of them
    gpu::Graph g_chunk4[kChunkBucketCount], g_part4[kChunkBucketCount][kLayers];   // prompt_k8_min: NVFP4 chunks
    // joint chunks: the NVFP4 chunk of every bucket up to the one that holds kJointRows rows, whole, over up
    // to joint_slots sequences; joint_b1: one past the last built (0: none)
    gpu::Graph g_joint[kChunkBucketCount];
    int joint_b1 = 0, joint_slots = 0;
    // joint chunks in the K8 form (CoreOptions::joint_k8), up to joint_k8_rows rows (0: off): the small buckets whole,
    // the others only as parts; and the ring commits of their rows from i x kRingSpan on
    gpu::Graph g_jointk[kChunkBucketCount], g_jointk_part[kChunkBucketCount][kLayers], g_ring_at[kRingSpans];
    int joint_k8_rows = 0;
    bool joint_nv4 = false;                   // the NVFP4 joint chunks are built: some reads take that form
    int tap_cap = kRingTapRows;               // rows taps_ring holds
    // chunk parts (core.h kPartRowLayers): layers per part and parts per bucket (0: no part graphs), the rows of a
    // chunk read in parts, the position beyond which single-layer parts fall back to the next smaller bucket
    int part_l[kChunkBucketCount]{}, part_n[kChunkBucketCount]{};
    int part_rows = 0, part_far = kPartFarPos;
    int part_force = 0;   // Core::set_part_chunk (measurement only): 0, or the part chunk's rows
    gpu::Graph g_flush;                       // the lazy GDN commit's flush: 30 window kernels on FlushControl
    // wide copy rounds (CoreOptions::wide, core.h kMaxWide): one-slot decode windows of 64 / 128 rows, without and with
    // the drafter block for that slot
    gpu::Graph g_wide[kWideBucketCount], g_wided[kWideBucketCount];
    // Many-row windows of several slots: the same 64 / 128-row forms with several slots' rows (2..8 each at 16..32
    // slots); g_wide serves them without the drafter block, g_wided with it for one slot, these tiers (1..: 2..4, 5..8,
    // 9..16 drafted slots) for more
    gpu::Graph g_widet[kDraftTiers][kWideBucketCount];
    gpu::Graph g_wide2[kWideBucketCount];     // ... 17..32 drafted slots: two draft_round calls of 16 (one call of 32
                                              // measured no faster)
    bool multi_wide = false;                  // they are built: wide rows and more than one slot (tiers: multi_draft)
    bool multi_two = false;                   // g_wide2 is built: multi_wide, every tier and more than 16 slots
    int wide = 0;                             // CoreOptions::wide in effect (0 off, 64, 128)
    int rows_max = kMaxWindow;                // rows the row buffers hold: wide, else kMaxWindow
    int ring_rows = kRingRows;                // PLE ring rows per slot: >= 9 + rows_max (positional)
    // Lazy GDN commit: every window stages its rows in buffer stage_buf ^ 1 of the double
    // buffer; the kept rows of the last window wait in buffer stage_buf until the slot's next window (or a flush)
    // replays them. Invariant: every pending row is from the last window (fill() flushes the others into it).
    int stage_buf = 0;
    bool have_parts = false, have_multi = false;
    int ws = kWS;                             // slot entries the round kernels look at: min(slots, kWS)
    int leaf_cap = 0;                         // leaves a window may hold: min(2 ws, kLeafCap); QSA entries <= kQsaSlots
    uint8_t* leaf_kv = nullptr;               // QSA cells of the leaves, qsa::kLeafKvBytes per layer
    size_t kernels_full = 0;

    // slots
    struct SlotState {
        int pos = 0;
        int prev1 = ple::kEos, prev2 = ple::kEos;
        std::vector<int> pages;     // one reference each
        // lazy GDN commit: kept rows of the slot's last window not yet in its GDN state (gdn::Slot pkeep, prow0, palt)
        int pkeep = 0, prow0 = 0, palt = 1;
        // GDN log: committed rows in the slot's log, before the pending ones (S in the state block is
        // the state before them); nlog_next: what the window filled now leaves there (-1: the window does not touch it)
        int nlog = 0, nlog_next = -1;
        // images: text cells sit at cell + delta (qsa::Slot::delta of every window entry);
        // media_end: the end of the last span read, a window row's group start must not lie below it
        int delta = 0, media_end = 0;
    };
    std::vector<SlotState> slot;
    FreeList free_pages;            // free pages with memory under them (the fixed pool: every free page)
    std::vector<int> page_ref;      // [kv_pages]

    // snapshots: pinned mapped host pool
    uint8_t* snap_pool = nullptr;
    size_t snap_bytes = 0;
    size_t snap_off_tail = 0, snap_off_ple = 0, snap_off_dkv = 0, snap_off_dtag = 0;
    std::vector<SnapshotInfo> snap_info;

    // host tier (CoreOptions::host_cache_gib): host_n blocks of page_b bytes in pinned mapped
    // Windows RAM (with Key16 each block's copy of the ikey16 block too, behind them), copies on copy_stream after
    // host_main (the main stream's work so far), fences as events in order
    double host_gib = 0;
    uint8_t* host_pool = nullptr;
    uint8_t* host_k16 = nullptr;              // Key16: each block's copy of its page's ikey16 block (host_n x kK16Page)
    int host_n = 0;
    gpu::Stream copy_stream;
    cudaEvent_t host_main = nullptr;
    std::vector<std::pair<uint64_t, cudaEvent_t>> host_fences;   // pending, oldest first
    std::vector<cudaEvent_t> host_spare;
    uint64_t host_next = 1, host_upto = 0;
    std::string host_error;                   // a failed copy (host_wait reports it)
    std::vector<void*> host_dst;              // the pieces of one batch (host_batch)
    std::vector<const void*> host_src;
    std::vector<size_t> host_len;
    bool host_sync = false;                   // Core::set_host_wait: copies may hold the host (host to host plain)
    Result<void> host_order();
    Result<void> host_batch(bool h2h);
    Result<void> host_pages(std::span<const int> pages, std::span<const int> blocks, bool put);
    Result<void> host_snap(int e, std::span<const int> blocks, bool put);
    void host_poll();

    // the step-wise prompt read (prompt_start / prompt_run)
    struct PromptJob {
        int slot = -1;
        std::vector<int32_t> tokens;
        int i = 0;          // tokens whose chunks are complete
        int part = 0;       // next part of the current chunk (0: the chunk has not started)
        int c = 0, b = 0;   // rows and bucket of the current chunk
        int end = 0, ring_base = 0;
        bool w4 = false;    // prompt_k8_min: this read runs the NVFP4 chunk graphs
        // images (MediaPlan): every span of the sequence and its device rows; empty: text only
        std::vector<MediaSpan> spans;
        std::vector<const uint16_t*> rows;
        int snap = -1;      // position of the snapshot taken inside the read (-1: none), see Staged
    } job;
    // the joint K8 chunk in progress (prompt_joint_start / prompt_joint_run); n = 0: none
    struct JointJob {
        int n = 0, total = 0, b = 0, part = 0;
    } jjob;
    struct JointPiece {
        int slot = 0, rows = 0;
        int32_t prev1 = -1, prev2 = -1;   // the slot's last ids after the piece
    } jpiece[kJointSlots];                    // the pieces of the joint chunk that runs, in row order
    // The snapshot a finished read took inside its chunks (stage_snap holds its GDN states and TAIL): valid until the
    // slot moves, is reset or resumed, or the next read starts. The rings are the slot's own (positional).
    struct Staged {
        bool valid = false;
        int slot = -1, end = 0;   // the read's slot and end (the slot's position when it may be saved)
        int pos = 0, prev1 = 0, prev2 = 0, delta = 0, media_end = 0;
    } staged, staging;            // staging: the values of the read in progress
    // Exact repeats (end_save_begin / end_save_finish): per slot, the entry being written around its first
    // decode window after a read
    struct EndSave {
        int entry = -1;           // -1: none pending
        int windows = 0;          // windows of the slot since end_save_begin
        bool ok = true;           // false: a window stored the slot's GDN state, or it was not the first
        bool ring = false;        // the DFlash ring is in the entry already (copied before a window of many rows)
        SnapshotInfo info;        // the slot at the read's end
    };
    std::vector<EndSave> end_save;   // [slots]
    bool have_logits = false;
    int logit_rows = 0, last_bucket = 0;
    double launch_us = 0, wait_us = 0;

    // byte model per family
    double fam_bytes[kFamilies]{};
    int fam_kernels[kFamilies]{};

    Result<void> init();
    Result<load::LoadPlan> configure();
    double graph_estimate() const;
    MemoryReport memory() const;      // what the plan counted: Core::plan, Core::memory
    void snap_layout();
    Result<void> layout(bool dry, size_t* total);
    Result<void> relayout();
    Result<void> sc5_layer(int l, const load::ExpertLayer& ex);
    Result<void> convert_stage2();
    // gu8: the parts are gate and up of the shared expert, rows interleaved by 8 (moe_interleave_gate_up) on the device
    Result<void> convert_w4(const kern::ProdMatrix& m, kern::ProdMatrix* out, const std::vector<W4Part>& parts = {},
                            bool gu8 = false);
    Result<void> w4_open();
    Result<void> w4_check();
    bool w4_skip(std::string_view type, int layer) const;
    std::string w4_skip_note() const;
    Result<bool> w4_side(const kern::ProdMatrix& m, const std::vector<W4Part>& parts, kern::ProdMatrix* out, bool gu8);
    Result<void> do_score(int s, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                          std::span<const uint8_t> force, ScoreRows* out, const MediaPlan* media = nullptr);
    Result<void> describe_layers();
    Result<void> record(int rows, bool full, bool debug, unsigned families, int draft_slots = 0);
    bool chunk_y16(int rows, bool score, bool nv4) const;
    int chunk_y32_rows() const;
    // joint: the chunk's rows may be the pieces of several sequences (ChunkControl's slot tables, up to joint_slots),
    // in the NVFP4 form read whole
    Result<void> record_chunk(int rows, int l0 = 0, int l1 = kLayers, bool score = false, bool nv4 = false, bool joint = false);
    Result<void> record_ring(int calls, int tap0 = 0);
    Result<void> record_flush();
    // Lazy GDN commit: replays the pending rows of slot s (-1: of every slot) into its GDN state, so the state holds
    // every committed row (before anything reads the state directly: snapshots, fingerprints, prompt chunks).
    Result<void> flush(int s);
    Result<void> map_pages(int s, int upto);
    int alloc_page();
    void release_page(int p);
    // on-demand KV memory (kv_vm)
    Result<void> kv_reserve();
    void kv_init_pages();
    template <class F> void page_chunks(int p, F&& fn) const;
    bool back_page(int p);
    void unback_page(int p);
    int kv_room(int need);
    void kv_trim_to(int keep);
    bool scratch_fits(double bytes);
    size_t pool_block_bytes() const;
    std::string kv_why() const { return kv_map_error.empty() ? std::string() : ": " + kv_map_error; }
    Result<void> do_prompt(int s, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, int nv4 = -1);
    Result<void> job_start(int s, std::span<const int32_t> tokens, int nv4 = -1, const MediaPlan* media = nullptr,
                           int snap = -1);
    Result<void> do_prompt_joint(std::span<const JointSeq> seqs);
    Result<int> joint_fill(std::span<const JointSeq> seqs, int cap);
    Result<void> joint_end(int ns, int total);
    Result<void> joint_start(std::span<const JointSeq> seqs);
    Result<void> joint_run(int parts, bool* finished);
    bool in_joint(int s) const {
        return std::any_of(jpiece, jpiece + jjob.n, [s](const JointPiece& p) { return p.slot == s; });
    }
    void extra_add(int s, std::span<const int32_t> tokens);
    void script_groups(int s);
    Result<void> job_fill_chunk(int cap);
    int job_part_cap() const;
    void job_end_chunk();
    Result<void> job_ring();
    Result<void> job_run(int parts, int* read, bool* finished);
    Result<void> do_snapshot_save(int s, int e);
    Result<void> do_snapshot_save_staged(int s, int e);
    Result<void> snap_copy(int s, int e, const float* gdn_src, const float* tail_src);
    Result<bool> do_end_save_begin(int s, int e);
    Result<bool> do_end_save_finish(int s);
    Result<void> end_save_ring(int s);
    Result<void> do_resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt);
    // Waits up to `timeout_ms` for the graph's done word: a round takes milliseconds, so 5 s means a hang; a prompt
    // chunk deep in a long read takes seconds (its selection scans every group before it: more than 5 s for one chunk
    // in a read of 1M tokens), so chunks get kChunkTimeoutMs.
    Result<void> launch(const gpu::Graph& g, double timeout_ms = 5000.0);
    Result<void> launch_chunk(const gpu::Graph& first, const gpu::Graph& rest);
    bool broken = false;   // a launch did not end
    Result<int> fill(std::span<const WindowIn> in, Mode mode);
    void collect(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out);
    Result<void> run_window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, const gpu::Graph* g);
    Result<void> do_reset(int s);
    Result<void> do_profile(int s, int reps, Profile* out, std::span<const int32_t> window);
    Result<void> do_fingerprint(int s, Fingerprint* out);
    void read_row(int row, StepResult* out) const;
    // Tests: the slot's drafter ring (cells and tags) to (save) or from its snapshot.
    Result<void> copy_ring(int s, bool save) {
        uint8_t* kv = reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes;
        uint8_t* tg = reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes;
        uint8_t* sk = snap_ring + static_cast<size_t>(s) * (kern::kDraftRingKvBytes + kern::kDraftRingTagBytes);
        uint8_t* st = sk + kern::kDraftRingKvBytes;
        FP4_CUDA(cudaMemcpyAsync(save ? sk : kv, save ? kv : sk, kern::kDraftRingKvBytes, cudaMemcpyDeviceToDevice, stream.get()));
        FP4_CUDA(cudaMemcpyAsync(save ? st : tg, save ? tg : st, kern::kDraftRingTagBytes, cudaMemcpyDeviceToDevice, stream.get()));
        return {};
    }
};

// ------------------------------------------------------------------------------------------------ start-up

// Everything decided before a byte is allocated: the options, the load plan (file headers only), the block's buffers
// (a dry layout) and the memory plan (memplan.h) from `sys`. No CUDA call, so Core::plan runs it without a context.
// pool.ok false: the plan's error says why the machine has no room (the caller decides what to do with it).
Result<load::LoadPlan> Core::Impl::configure() {
    if (opt.slots < 1 || opt.slots > 64) return fail("slots must be 1..64, not {}", opt.slots);
    if (opt.max_context < 256 || opt.max_context % 256) return fail("max_context must be a multiple of 256");
    load::LoadOptions lo;
    lo.main_dir = std::filesystem::path(opt.model_dir);
    drafter = opt.drafter;
    if (drafter) lo.drafter_dir = std::filesystem::path(opt.drafter_dir);
    else lo.drafter_dir.clear();
    // the gather tables in the block (CoreOptions::tables_gpu)
    lo.tables_device = opt.tables_gpu;
    lo.skip_ngram = opt.ngram_ssd;
    if (const char* e = std::getenv("QWEN4_NGRAM_BITS"); opt.ngram_bits == 0) opt.ngram_bits = e ? std::atoi(e) : 8;
    if (opt.ngram_bits != 8 && opt.ngram_bits != 5 && opt.ngram_bits != 4) return fail("the n-gram table is kept in 8, 5 or 4 bits, not {}", opt.ngram_bits);
    if (opt.ngram_bits != 8 && opt.ngram_ssd) return fail("--ngram-bits {} and --ngram-ssd exclude each other: the table on the SSD is read as it is in the files", opt.ngram_bits);
    lo.ngram_bits = opt.ngram_bits;
    // 16-bit GDN state (CoreOptions::gdn16, Ultra mode): before anything is sized by gfl (layout, snap_layout)
    gdn16 = opt.gdn16 > 0 ? (opt.gdn16 == 2 ? gdn::kS16F16 : gdn::kS16Bf16) : 0;
    if (opt.gdn16 < 0)
        if (const char* e = std::getenv("QWEN4_GDN16"); e && *e && std::string_view(e) != "0") {
            if (e[0] == 'h' || e[0] == 'H') gdn16 = gdn::kS16F16;
            else if (e[0] == '1' || e[0] == 'b' || e[0] == 'B') gdn16 = gdn::kS16Bf16;
            else return fail("QWEN4_GDN16: {} (0, 1 / b bf16, h f16)", e);
        }
    gfl = gdn::state_floats(gdn16);
    // the GDN log (CoreOptions::gdn_log): before layout sizes the logs
    gdn_log = opt.gdn_log >= 0 ? opt.gdn_log : kGdnLogDefault;
    if (opt.gdn_log < 0)
        if (const char* e = std::getenv("QWEN4_GDN_LOG"); e && *e) gdn_log = std::atoi(e);
    if (gdn_log == 1 || gdn_log < 0 || gdn_log > kGdnLogMax) return fail("gdn_log: {} (0 off, 2..{})", gdn_log, kGdnLogMax);
    chunk_cap = 0;
    for (int b = 0; b < kChunkBucketCount; ++b)
        if (kChunkBuckets[b] <= opt.prompt_chunk) chunk_cap = kChunkBuckets[b], chunk_graphs = b + 1;
    if (opt.prompt_chunk > 0 && chunk_cap != opt.prompt_chunk)
        return fail("prompt_chunk must be 0 or one of 64, 256, 1024, 4096, 8192, 16384, not {}", opt.prompt_chunk);
    // joint chunks: several slots, the chunk path; QWEN4_JOINT_READ=0 (Batch's switch for joint reads)
    // builds none. Not in score mode (its chunks are one sequence's by design).
    joint_slots = 0;
    if (chunk_cap > 0 && opt.slots > 1 && !opt.score) {
        const char* e = std::getenv("QWEN4_JOINT_READ");
        if (!(e && e[0] == '0')) joint_slots = std::min(kJointSlots, opt.slots);
    }
    ws = std::min(opt.slots, kWS);   // a window holds distinct slots < opt.slots: kernels never look further
    leaf_cap = std::min(2 * ws, kLeafCap);
    have_multi = drafter && opt.multi_draft;
    draft_tiers = 1;
    if (have_multi)   // tier t serves kDraftTier[t - 1] + 1 .. kDraftTier[t] slots
        while (draft_tiers < kDraftTiers && kDraftTier[draft_tiers - 1] < std::min(opt.slots, kMaxWindowSlots)) ++draft_tiers;
    have_parts = chunk_cap > 0 && opt.chunk_parts;
    static_assert(kLayers % kChunkParts == 0);
    if (have_parts) {   // the part layout (core.h kPartRowLayers)
        int n = opt.part_layers;
        if (n < 0) {
            n = std::clamp(kPartRowLayers / chunk_cap, 1, kPartLayersMax);
            if (const char* e = std::getenv("QWEN4_PART_LAYERS"); e && *e) {
                char* end = nullptr;
                const long pl = std::strtol(e, &end, 10);
                if (*end || pl < 0 || pl > kLayers)
                    return fail("QWEN4_PART_LAYERS: {} (layers per part, 1..{}; 0: 4-layer parts of 4,096-row chunks)", e,
                                kLayers);
                n = static_cast<int>(pl);
            }
        }
        if (n > kLayers) return fail("part_layers must be -1 or 0..{}, not {}", kLayers, n);
        if (n == 0) {   // parts of 4 layers, chunks of at most kPartChunk rows
            for (int b = 0; b < chunk_graphs && kChunkBuckets[b] <= kPartChunk; ++b)
                part_l[b] = kLayers / kChunkParts, part_rows = kChunkBuckets[b];
        } else {
            // the largest bucket within the row-layer budget at n layers per part (at least the smallest bucket)
            part_rows = kChunkBuckets[0];
            for (int b = 1; b < chunk_graphs; ++b)
                if (kChunkBuckets[b] * n <= kPartRowLayers) part_rows = kChunkBuckets[b];
            // smaller buckets (a read's last chunk): more layers per part in the same budget, at most kPartLayersMax
            const int budget = part_rows * n;
            for (int b = 0; b < chunk_graphs && kChunkBuckets[b] <= part_rows; ++b)
                part_l[b] = std::max(n, std::min(kPartLayersMax, budget / kChunkBuckets[b]));
        }
        for (int b = 0; b < chunk_graphs; ++b)
            if (part_l[b] > 0) part_n[b] = (kLayers + part_l[b] - 1) / part_l[b];
        if (const char* e = std::getenv("QWEN4_PART_FAR"); e && *e) {
            char* end = nullptr;
            const long far_pos = std::strtol(e, &end, 10);
            if (*end || far_pos < 0 || far_pos > (1 << 24)) return fail("QWEN4_PART_FAR: {} (a position, 0: never)", e);
            part_far = static_cast<int>(far_pos);
        }
    }
    if (opt.snapshots < -1 || opt.snapshots > 4096) return fail("snapshots must be -1 (auto) or 0..4096, not {}", opt.snapshots);
    const bool snap_auto = opt.snapshots < 0;
    if (snap_auto) opt.snapshots = kSnapAuto;   // more below if the KV pool grows and the RAM has room
    stage2g = (opt.stage2 < 0 ? stage2_from_env() : static_cast<unsigned>(opt.stage2)) & (kStageAvailable | kStageDenseA8 | kStageDenseW4);
    a8 = (stage2g & kStageDenseA8) != 0;
    w4 = (stage2g & kStageDenseW4) != 0;
    // QWEN4_HEAD_APPROX=C: the two-plane head screens with an NVFP4 copy of the head and takes every result from the
    // exact values of the C best screened ids; default 128, 0: the exact head. Requests that want logprobs and score
    // mode always use the exact head.
    // CoreOptions::head3: a coarser copy, so twice the ids rescored.
    head3 = opt.head3 > 0;
    if (opt.head3 < 0)
        if (const char* e = std::getenv("QWEN4_HEAD3"); e && *e) head3 = e[0] == '1';
    head_approx = head3 ? kern::kHead2Approx3 : kHeadApproxDefault;
    if (const char* e = std::getenv("QWEN4_HEAD_APPROX"); e && *e) {
        head_approx = std::atoi(e);
        if (head_approx < 0 || head_approx > kern::kHead2ApproxMax)
            return fail("QWEN4_HEAD_APPROX: {} (0..{})", e, kern::kHead2ApproxMax);
    }
    FP4_TRY(w4_open());   // may switch dense_w4 off (no valid side file): before anything is sized for it (plan_only:
                          // the file's presence, no hash)
    if (opt.prompt_k8 >= 0) prompt_k8 = w4 && opt.prompt_k8 > 0;
    else {
        const char* e = std::getenv("QWEN4_PROMPT_K8");
        prompt_k8 = w4 && !(e && std::string_view(e) == "0");
    }
    k8_min = opt.prompt_k8_min;
    if (k8_min < 0) {
        k8_min = kPromptK8MinDefault;
        if (const char* e = std::getenv("QWEN4_PROMPT_K8_MIN"); e && *e) {
            char* end = nullptr;
            const long nv = std::strtol(e, &end, 10);
            if (*end || nv < 0 || nv > (1 << 24)) return fail("QWEN4_PROMPT_K8_MIN: {} (tokens, 0 = K8 for every read)", e);
            k8_min = static_cast<int>(nv);
        }
    }
    if (opt.prompt_gdnc >= 0) gdnc = opt.prompt_gdnc > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_GDNC"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_GDNC: {} (0, 1)", e);
        gdnc = std::string_view(e) == "1";
    }
    if (opt.prompt_mz16 >= 0) mz16_asked = opt.prompt_mz16 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_MZ16"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_MZ16: {} (0, 1)", e);
        mz16_asked = std::string_view(e) == "1";
    }
    mz16 = mz16_asked && gdnc && prompt_k8;
    if (opt.prompt_wht >= 0) wht_asked = opt.prompt_wht > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_WHT"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_WHT: {} (0, 1)", e);
        wht_asked = std::string_view(e) == "1";
    }
    wht = wht_asked && prompt_k8 && a8;
    wht_shared = wht_router = wht ? kWhtShared : 0;   // the variables: for measuring
    for (const auto& [name, layers] : {std::pair{"QWEN4_PROMPT_WHT_SHARED", &wht_shared}, std::pair{"QWEN4_PROMPT_WHT_ROUTER", &wht_router}})
        if (const char* e = std::getenv(name); wht && e && *e) {
            char* end = nullptr;
            const uint64_t mask = std::strtoull(e, &end, 0);
            if (*end || mask >> kLayers) return fail("{}: {} (0, 1 or a mask of layers, 0x...)", name, e);
            *layers = mask == 1 ? kWhtShared : mask;
        }
    wht_router &= wht_shared;
    if (opt.prompt_mz8 >= 0) mz8_asked = opt.prompt_mz8 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_MZ8"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_MZ8: {} (0, 1)", e);
        mz8_asked = std::string_view(e) == "1";
    }
    mz8 = mz8_asked && mz16 && wht;
    if (opt.prompt_out64 >= 0) out64_asked = opt.prompt_out64 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_OUT64"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_OUT64: {} (0, 1)", e);
        out64_asked = std::string_view(e) == "1";
    }
    out64 = out64_asked && prompt_k8 && a8;
    if (opt.prompt_k4x2 >= 0) k4x2 = opt.prompt_k4x2 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_K4X2"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_K4X2: {} (0, 1)", e);
        k4x2 = std::string_view(e) == "1";
    }
    if (opt.prompt_k4x1 >= 0) k4x1 = opt.prompt_k4x1 ? kK4x1Layers : 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_K4X1"); e && *e) {
        char* end = nullptr;
        const uint64_t mask = std::strtoull(e, &end, 0);
        if (*end || mask >> kLayers) return fail("QWEN4_PROMPT_K4X1: {} (0, 1 or a mask of layers, 0x...)", e);
        k4x1 = mask == 1 ? kK4x1Layers : mask;
    }
    if (!k4x2 || !prompt_k8) k4x1 = 0;
    if (opt.prompt_ysum >= 0) ysum = opt.prompt_ysum > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_YSUM"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_YSUM: {} (0, 1)", e);
        ysum = std::string_view(e) == "1";
    }
    if (!k4x2 || !prompt_k8 || k4x1 == kK4x1Layers) ysum = false;
    if (const char* e = std::getenv("QWEN4_SCORE_FORM"); e && *e) {
        if (std::string_view(e) != "prompt" && std::string_view(e) != "decode")
            return fail("QWEN4_SCORE_FORM: {} (prompt, decode)", e);
        score_prompt = std::string_view(e) == "prompt";
        score_k8 = prompt_k8 && score_prompt;
    }
    if (opt.prompt_a16 >= 0) a16_asked = opt.prompt_a16 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_A16"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_A16: {} (0, 1)", e);
        a16_asked = std::string_view(e) == "1";
    }
    if (opt.prompt_kvshare >= 0) kvshare_asked = opt.prompt_kvshare > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_KVSHARE"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_KVSHARE: {} (0, 1)", e);
        kvshare_asked = std::string_view(e) == "1";
    }
    if (opt.prompt_kvall >= 0) kvall_asked = opt.prompt_kvall > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_KVALL"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_KVALL: {} (0, 1)", e);
        kvall_asked = std::string_view(e) == "1";
    }
    if (opt.prompt_kvf16 >= 0) kvf16_asked = opt.prompt_kvf16 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_KVF16"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_KVF16: {} (0, 1)", e);
        kvf16_asked = std::string_view(e) == "1";
    }
    if (opt.prompt_sel8 >= 0) sel8_asked = opt.prompt_sel8 > 0;
    else if (const char* e = std::getenv("QWEN4_PROMPT_SEL8"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_PROMPT_SEL8: {} (0, 1)", e);
        sel8_asked = std::string_view(e) == "1";
    }
    if (opt.prompt_r16 >= 0) r16_asked = opt.prompt_r16 > 0;
    else {
        const char* e = std::getenv("QWEN4_PROMPT_R16");
        r16_asked = e && std::string_view(e) == "1";
    }
    prompt_r16 = prompt_k8 && r16_asked;
    if (opt.prompt_hc2 >= 0) {
        if (opt.prompt_hc2 > 1) return fail("prompt_hc2: {} (0 off, 1 on)", opt.prompt_hc2);
        hc2_asked = opt.prompt_hc2 ? hc::kHc2Level : 0;
    } else if (const char* e = std::getenv("QWEN4_PROMPT_HC2"); e && *e) {
        const std::string_view hv(e);
        if (hv != "0" && hv != "1" && hv != "3") return fail("QWEN4_PROMPT_HC2: {} (0, 1, 3)", e);
        hc2_asked = hv == "1" ? hc::kHc2Level : hv == "3" ? 3 : 0;   // 3: the level before
    }
    hc2 = prompt_r16 ? hc2_asked : 0;
    // the NVFP4 chunks (k8_min > 0) and score mode's decode form read f32 streams
    cr16_only = prompt_r16 && k8_min == 0 && (!opt.score || score_k8);
    // the NVFP4 joint chunks join only reads that run NVFP4 chunks (shorter than k8_min): with every read K8 none ever
    // joins, and with prompt_r16 the streams' buffer is BF16-sized only, so none is built
    joint_nv4 = joint_slots > 1 && !(prompt_k8 && k8_min == 0);
    {
        int jk = opt.joint_k8;
        if (jk < 0) {
            jk = 0;
            if (const char* e = std::getenv("QWEN4_JOINT_K8"); e && *e) {
                char* end = nullptr;
                const long nv = std::strtol(e, &end, 10);
                if (*end || nv < 0 || nv > kMaxChunk || (nv > 1 && nv < 256))
                    return fail("QWEN4_JOINT_K8: {} (0, 1 or the most rows of a chunk, 256..{})", e, kMaxChunk);
                jk = static_cast<int>(nv);
            }
        }
        if (jk > 0 && prompt_k8 && joint_slots > 1) joint_k8_rows = std::min(jk == 1 ? kJointK8Rows : jk, chunk_cap);
        tap_cap = std::max(kRingTapRows, joint_k8_rows);
    }
    if (!joint_nv4 && joint_k8_rows == 0) joint_slots = 0;
    if (const char* e = std::getenv("QWEN4_SCRATCH_SHARE"); e && std::string_view(e) == "0") {
        scratch_share = false;
        share_note = "QWEN4_SCRATCH_SHARE=0";
    }
    if (const char* e = std::getenv("QWEN4_RING_PASS"); e && std::string_view(e) == "0") ring_pass = false;   // 32-row calls
    if (const char* e = std::getenv("QWEN4_W4_HESS"); e && *e && scratch_share) {   // hacc reads xb and hs: kept apart
        scratch_share = false;
        share_note = "QWEN4_W4_HESS";
    }
    if (const char* e = std::getenv("QWEN4_QFUSE"); e && *e) {   // a test's: the forms compared
        const std::string_view qv(e);
        if (qv != "0" && qv != "1" && qv != "gdn" && qv != "attn" && qv != "hc") return fail("QWEN4_QFUSE: {} (0, 1, gdn, attn, hc)", e);
        qfuse = qv != "0";
        if (qfuse && qv != "1") qfuse_gdn = qv == "gdn", qfuse_attn = qv == "attn", qfuse_hc = qv == "hc";
    }
    qfuse = qfuse && a8;
    // y as f16 halves the routed y of the MoE prompt scratch (256 MiB at 8,192 rows). The stage-1 runs of tests/gate
    // (QWEN4_GATE_NULL / QWEN4_GATE_FAKEQ, convert_stage2) drop moe_y after the layout: f32 size for them.
    {
        const char* fq = std::getenv("QWEN4_GATE_FAKEQ");
        const bool gate_stage1 = std::getenv("QWEN4_GATE_NULL") || (fq && *fq);
        moe_yfmt = (stage2g & kStageMoeY) && !gate_stage1 ? kern::kMoeYf16 : kern::kMoeYf32;
    }
    if (opt.score && !chunk_cap) return fail("score mode needs the prompt chunk path (prompt_chunk > 0)");
    wide = opt.wide;
    if (wide != 0 && wide != 64 && wide != 128) return fail("wide must be 0, 64 or 128 rows, not {}", wide);
    if (wide && !chunk_cap) return fail("wide copy rounds need the prompt chunk path (prompt_chunk > 0)");
    // Ultra mode
    if (opt.ultra_accept_k < 0 || opt.ultra_accept_k > kTopK ||
        (opt.ultra_accept_k > 0 && !(opt.ultra_accept_alpha > 0.0 && opt.ultra_accept_alpha <= 1.0)))
        return fail("ultra_accept: k must be 0..{} and alpha in (0, 1], not {}, {}", kTopK, opt.ultra_accept_k,
                    opt.ultra_accept_alpha);
    if (opt.ultra_accept_sampled_k < 0 || opt.ultra_accept_sampled_k > kTopK ||
        (opt.ultra_accept_sampled_k > 0 &&
         !(opt.ultra_accept_sampled_alpha > 0.0 && opt.ultra_accept_sampled_alpha <= 1.0)))
        return fail("ultra_accept_sampled: k must be 0..{} and alpha in (0, 1], not {}, {}", kTopK,
                    opt.ultra_accept_sampled_k, opt.ultra_accept_sampled_alpha);
    rows_max = wide ? wide : kMaxWindow;
    ring_rows = std::max(kRingRows, 9 + rows_max);
    {   // many-row windows of several slots: on with the wide rows unless switched off (the same bits either way)
        int mw = opt.multi_wide;
        if (mw < 0)
            if (const char* e = std::getenv("QWEN4_MULTI_WIDE"); e && *e) mw = std::atoi(e) != 0 ? 1 : 0;
        multi_wide = wide > 0 && opt.slots > 1 && mw != 0;
        multi_two = multi_wide && draft_tiers == kDraftTiers && opt.slots > kDraftSlotsPerCall;
    }
    {   // 33..64-row windows: prod_rows_mid for the dense NVFP4 products (the same bits as the tiles)
        const char* e = std::getenv("QWEN4_MID");
        mid = rows_max > kMaxWindow && !(e && e[0] == '0' && !e[1]);
        const char* m = std::getenv("QWEN4_MOE_MID");
        moe_mid = rows_max > kMaxWindow && !(m && m[0] == '0' && !m[1]);
    }
    host_gib = opt.host_cache_gib;
    if (!(host_gib >= 0 && host_gib <= 1024)) return fail("host_cache_gib must be 0..1024 GiB, not {}", host_gib);
    if (opt.snapshots == 0) host_gib = 0;   // the host tier keeps conversations of the cache, which needs snapshots
    auto plan = load::make_plan(lo);
    if (!plan) return fail_with("plan", plan.error());
    ld_pages = opt.max_context / 256;
    ld_scores = (opt.max_context / 4 + 3) & ~3;
    kg16_groups = joint_slots > 1 ? std::max(ld_scores, kJointKeys) : ld_scores;
    if (const char* fq = std::getenv("QWEN4_GATE_FAKEQ"); std::getenv("QWEN4_GATE_NULL") || (fq && *fq))
        stage2g &= ~kStageKv8;   // the stage-1 runs of tests/gate (they drop stage 2 after the layout): BF16 pages
    kv8 = (stage2g & kStageKv8) != 0;
    a16 = a16_asked && prompt_k8 && kv8;   // prompt_a16 has only a kv8 form (qsa prompt_sel8)
    // the shared loads have only the a16 form (qsa prompt_share); the dump reads the index queries they overwrite, and
    // which sel8 has in f16
    const char* qd_env = std::getenv("QWEN4_DUMP_QSA");
    kvshare = kvshare_asked && a16 && !(qd_env && *qd_env);
    sel8 = sel8_asked && a16 && !(qd_env && *qd_env);
    kvall = kvall_asked && kvshare;
    kvf16 = kvf16_asked && kvshare;
    if (const char* e = std::getenv("QWEN4_KV8_EMU"); e && *e && !kv8) {   // tests/gate: kv8's values in BF16 pages
        kvq = std::atoi(e);
        if (kvq != 8 && kvq != 16 && kvq != 32 && kvq != 64 && kvq != 128 && kvq != 256)
            return fail("QWEN4_KV8_EMU must be a group size 8..256 (a power of two), not {}", e);
    }
    // [mx8|i8g32|cp][w|bf]: the activation form (cp: a plain copy, a check), then w = MXFP8 weights, bf = BF16 weights
    if (const char* e = std::getenv("QWEN4_GATE_DFAKE"); e && *e) {
        std::string_view df = e;
        dfa = df.starts_with("mx8") ? kern::kFakeMx8 : df.starts_with("i8g32") ? kern::kFakeI8G
            : df.starts_with("cp") ? kern::kFakeCopy : kern::kFakeNone;
        df.remove_prefix(dfa == kern::kFakeMx8 ? 3 : dfa == kern::kFakeI8G ? 5 : dfa == kern::kFakeCopy ? 2 : 0);
        dfw = df == "w" || df == "bf", dfw_bf = df == "bf";
        if ((!dfw && !df.empty()) || (!dfw && !dfa)) return fail("QWEN4_GATE_DFAKE must be [mx8|i8g32|cp][w|bf], not {}", e);
        if (!opt.score) return fail("QWEN4_GATE_DFAKE needs score mode");
        wht = mz8 = out64 = false, wht_shared = wht_router = 0;   // it emulates the K8 products' rows
    }
    {   // before the layout, which sizes cY by it. With every K8 matrix kept out of dense_w4 no matrix has both forms, and
        // prompt_k8 goes off once the weights are there
        bool both = false;
        for (int l = 0; l < kLayers; ++l) both = both || !w4_skip("gdn_in", l);
        prompt_y16 = prompt_r16 && both && hc2 >= 3 && a8 && (stage2g & kStageGdn) && moe_yfmt == kern::kMoeYf16 && !dfa && !dfw;
    }
    page_b = qsa::page_bytes(kv8);
    if (opt.qsa_key16 >= 0) key16 = opt.qsa_key16 > 0;
    else if (const char* e = std::getenv("QWEN4_QSA_KEY16"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_QSA_KEY16: {} (0, 1)", e);
        key16 = std::string_view(e) == "1";
    }
    // on-demand KV memory: CoreOptions::kv_on_demand
    kv_vmm = opt.kv_on_demand > 0;
    if (const char* e = std::getenv("QWEN4_KV_VMM"); opt.kv_on_demand < 0 && e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("QWEN4_KV_VMM: {} (0, 1)", e);
        kv_vmm = std::string_view(e) == "1";
    }
    // bytes of the pool per page: the KV page, and with Key16 its copy's block (kept inside kv_gib)
    const double kv_page_cost = static_cast<double>(page_b) + (key16 ? static_cast<double>(qsa::kK16Page) : 0.0);
    // The block without the pool (a dry layout with no pages: the pool is pages x kv_page_cost on top), the pinned
    // RAM besides the snapshot pool (the plan's mapped regions: n-gram table and embedding, ~20.3 GiB; the loader's
    // read ring, the token history and the small regions), then the plan.
    kv_pages = 0;
    size_t mine0 = 0;
    FP4_TRY(layout(true, &mine0));
    snap_layout();
    weights_device = static_cast<double>(plan->device_bytes());
    pinned_tables = static_cast<double>(plan->mapped_bytes());   // 0 with the tables in the block (tables_gpu)
    device_tables = plan->options.tables_device ? static_cast<double>(plan->table_bytes()) : 0.0;
    pinned_buffers = static_cast<double>(plan->options.slots) * plan->options.block_bytes +
                     static_cast<double>(opt.slots) * opt.max_context * 4 + 64.0 * 1024 * 1024 +
                     (opt.ngram_ssd || !opt.tables_gpu ? static_cast<double>(chunk_cap) * ple::kHeads * ngram_row() : 0.0);   // stage_c
    graph_bytes = graph_estimate();
    PoolAsk ask;
    ask.device_fixed = weights_device + static_cast<double>(mine0) + static_cast<double>(16ull << 20);
    ask.graph_bytes = graph_bytes;
    ask.device_before = device_before;
    ask.page_cost = kv_page_cost;
    ask.pinned_tables = pinned_tables;
    ask.tables_movable = plan->options.tables_device ? 0.0 : static_cast<double>(plan->table_bytes());
    ask.pinned_buffers = pinned_buffers;
    ask.pinned_host = host_gib * kGiB;
    ask.host_plain = opt.ngram_ssd ? static_cast<double>(opt.ngram_cache_mib) * 1048576.0 : 0.0;   // the page cache
    ask.snapshot_bytes = static_cast<double>(snap_bytes);
    ask.kv_gib = opt.kv_gib > 0 ? opt.kv_gib : 0.0;
    ask.snapshots = snap_auto ? -1 : opt.snapshots;
    if (opt.kv_auto_max > 0) ask.kv_auto_max = opt.kv_auto_max;
    if (opt.snapshots_auto_max > 0) ask.snapshots_auto_max = opt.snapshots_auto_max;
    ask.slots = opt.slots;
    ask.context = opt.max_context;
    ask.snap_stride = opt.snap_stride > 0;
    pool = plan_pool(sys, ask);
    kv_auto = pool.kv_auto;
    opt.kv_gib = pool.kv_gib;
    opt.snapshots = pool.snapshots;   // at least kSnapAutoMin when auto: the dry layout's snapshot staging stays right
    kv_pages = pool.kv_pages;
    planned = true;
    if (!pool.ok) return plan;
    if (static_cast<double>(kv_pages) * page_b < 433.0 * 1024 * 1024)
        return fail("kv_gib {} is too small (the expert re-layout borrows 433 MiB of the pool)", opt.kv_gib);
    FP4_TRY(layout(true, &block_mine));   // the block with the pool
    engine_device = static_cast<double>(block_mine) + static_cast<double>(16ull << 20);
    return plan;
}

// The device memory init()'s graphs take in the share, from the graphs these options build (the same loops as init()).
// Measured by the free memory before and after each one: an instantiated graph takes ~2.6 KiB per node and
// ~0.4 MiB of its own (2 MiB steps): 36 graphs with 40,400 nodes 120 MiB, 108 with 77,430 234 MiB, 155 with 125,300
// 390 MiB. The node counts below are upper bounds of what a start captures: a round 510-661 nodes, a prompt chunk of R rows
// with its start 960-1,050 up to 256 rows and about 550 + 1.38 R above (1,963 at 1,024, 11,861 at 8,192, 23,173 at 16,384;
// 0.3 R fewer with hyper-connection level 4), its parts together ~5 % more, the ring commits ~1,100, the flush ~520. With
// margin: 2.75 KiB, 0.5 MiB and 32 MiB for the rest.
double Core::Impl::graph_estimate() const {
    constexpr double kNode = 2.75 * 1024, kGraph = 0.5 * 1024 * 1024, kBase = 32.0 * 1024 * 1024;
    constexpr double kRound = 700;
    auto chunk_nodes = [](int rows) { return std::max(1100.0, 560.0 + 1.39 * rows); };
    double graphs = 0, nodes = 0;
    auto add = [&](double n, double g = 1) { nodes += n, graphs += g; };
    for (int b = 0; b < kBucketCount; ++b) {
        add(2 * kRound, 2);   // the round and its prompt form
        if (!drafter) continue;
        add(kRound);
        for (int t = 1; t < draft_tiers && kBuckets[b] > kDraftTier[t - 1]; ++t) add(kRound);
    }
    for (int b = 0; wide && b < kWideBucketCount && kWideBuckets[b] <= wide; ++b) add(kRound * (drafter ? 2 : 1), drafter ? 2 : 1);
    for (int b = 0; multi_wide && b < kWideBucketCount && kWideBuckets[b] <= wide; ++b)   // several slots' drafter tiers
        for (int t = 1; t < draft_tiers + (multi_two ? 1 : 0); ++t) add(kRound);
    auto add_chunk = [&](int b) {
        add(chunk_nodes(kChunkBuckets[b]), 2);   // its start and the rest
        if (part_n[b] > 0) add(1.05 * chunk_nodes(kChunkBuckets[b]), part_n[b]);
    };
    for (int b = 0; b < chunk_graphs; ++b) {
        add_chunk(b);
        if (opt.score) add(chunk_nodes(kChunkBuckets[b]), 2);
    }
    for (int b = 0; prompt_k8 && k8_min > 0 && b < chunk_graphs && (b == 0 || kChunkBuckets[b - 1] < k8_min); ++b) add_chunk(b);
    for (int b = 0; joint_nv4 && b < chunk_graphs && (b == 0 || kChunkBuckets[b - 1] < kJointRows); ++b)
        add(chunk_nodes(kChunkBuckets[b]), 2);
    for (int b = 0; b < chunk_graphs && (b == 0 ? 0 : kChunkBuckets[b - 1]) < joint_k8_rows; ++b)
        add(1.05 * chunk_nodes(kChunkBuckets[b]), 1 + (kChunkBuckets[b] > kJointWhole ? std::max(part_n[b], 1) : 1));
    if (drafter && chunk_graphs) add(1100, kRingGraphs);
    for (int i = 1; drafter && i * kRingSpan < joint_k8_rows; ++i) add(300);   // 64 commits, in one pass or one by one
    add(550);   // the GDN flush
    if (opt.debug) add(kRound);
    return kBase + graphs * kGraph + nodes * kNode;
}

Result<void> Core::Impl::init() {
    const auto t0 = Clock::now();
    // Where the start's time goes, step by step.
    std::string steps;
    double step_at = 0;
    auto step = [&](const char* what) {
        const double now = seconds_since(t0);
        steps += std::format(" {} {:.2f};", what, now - step_at);
        step_at = now;
    };
    auto d = gpu::attach();
    if (!d) return std::unexpected(d.error());
    dev = *d;
    // An open that failed before in this thread (the server's retry after an out-of-memory) may have left its error in
    // the last-error slot, where a later cudaGetLastError() would find it.
    (void)cudaGetLastError();
    // The kernels' own start-up first: whatever device memory it takes (hc::setup: ~38 MB)
    // then counts before the plan and the arena, whose placement check expects the dedicated counter to grow by the
    // arena alone.
    FP4_CUDA(hc::setup());
    FP4_CUDA(ple::setup());
    auto sm = gpu::system_memory();
    if (!sm) return std::unexpected(sm.error());
    sys = *sm;
    step("gpu");
    auto plan = configure();
    if (!plan) return std::unexpected(plan.error());
    if (!pool.ok) return std::unexpected(Error{pool.error});   // a sentence for people: no prefix
    step("plan");
    const size_t weights = plan->device_bytes();
    const size_t mine = block_mine - (kv_vmm ? pool_block_bytes() : 0);   // on demand: the pool lies apart (kv_reserve)
    if (test_open_oom("arena")) return fail("out of memory (QWEN4_TEST_OPEN_OOM=arena, a test)");
    // The block's first write (1.08 s for 44 GiB) runs on the GPU while the host pins the snapshot pool
    // and the loader's tables; the loader waits for it before its first conversion
    auto a = gpu::Arena::create(weights + mine + (16ull << 20), true);
    if (!a) return std::unexpected(a.error());   // its messages are for people (the share too small): no prefix
    arena = std::move(*a);
    step("arena");
    if (opt.snapshots > 0) {   // snapshot pool: pinned here, beside the block's write, rather than in layout()
        auto ms = arena->mapped(snap_bytes * static_cast<size_t>(opt.snapshots), "mapped: snapshot pool");
        if (!ms) return std::unexpected(ms.error());
        snap_pool = static_cast<uint8_t*>(ms->host);
    }
    step("snapshot pool");
    auto st = gpu::Stream::create(dev.priority_greatest);
    if (!st) return std::unexpected(st.error());
    stream = std::move(*st);
    auto lw = load::load(std::move(*plan), *arena, stream.get());
    if (!lw) return fail_with("load", lw.error());
    w = std::move(*lw);
    load_s = w->stats().total_s;
    step("load");
    FP4_TRY(w4_check());   // the side file's hash ran beside the plan, the pinning and the load
    step("side file");
    if (kv_vmm) FP4_TRY(kv_reserve());
    FP4_TRY(layout(false, nullptr));
    kv_init_pages();
    auto dw = gpu::DoneWord::create(*arena);
    if (!dw) return std::unexpected(dw.error());
    done = *dw;
    FP4_TRY(describe_layers());
    step("buffers");
    FP4_TRY(relayout());
    step("re-layout");
    FP4_TRY(convert_stage2());
    if (drafter) FP4_CUDA(kern::draft_rings_clear(rings, -1, stream.get()));
    step("stage 2");
    kv_trim_to(0);   // the start-up scratch's memory goes back before the check: no pool memory until a request
    auto pl = arena->verify();
    if (!pl) return std::unexpected(pl.error());
    if (!pl->ok) return fail("placement check failed:\n{}", pl->report);

    slot.resize(static_cast<size_t>(opt.slots));
    end_save.resize(static_cast<size_t>(opt.slots));
    saved.resize(static_cast<size_t>(opt.slots));
    for (int s = 0; s < opt.slots; ++s) FP4_TRY(do_reset(s));
    FP4_TRY(hess_init());   // before the chunk graphs, which record its accumulations
    if (const char* e = std::getenv("QWEN4_DUMP_QSA"); e && *e && chunk_cap) {   // before the chunk graphs too
        qdump_dir = e;
        qdump_rows = opt.max_context / 64;
        for (float*& qd : qdump) {
            FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&qd), static_cast<size_t>(qdump_rows) * 512 * 4));
            FP4_CUDA(cudaMemsetAsync(qd, 0, static_cast<size_t>(qdump_rows) * 512 * 4, stream.get()));
        }
        for (int32_t*& sd : qsel_dump) FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&sd), static_cast<size_t>(chunk_cap) * 512 * 4));
        FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&qsel_slot), sizeof(qsa::Slot)));
        log_detail(std::format("QWEN4_DUMP_QSA: index queries of every 64th position, layers 0, 4, 8, dump to {}", e));
    }

    // What the start queued on the legacy stream (kern::moe_scratch's cudaMemset of its arrival counter; layout's and
    // hess_init's zeroing runs on the engine's stream) and on the engine's stream: done before the
    // graphs are captured. The engine's streams are non-blocking and never wait for the legacy stream.
    FP4_CUDA(cudaDeviceSynchronize());

    // the small prompt chunks' and wide windows' MoE branch: a stream and two events the captures fork and join through; the
    // graphs hold only the edges
    const char* moe_side_env = std::getenv("QWEN4_MOE_SIDE");
    if (chunk_cap && !(moe_side_env && moe_side_env[0] == '0' && !moe_side_env[1])) {
        auto ss = gpu::Stream::create(dev.priority_greatest);
        if (!ss) return std::unexpected(ss.error());
        moe_side = std::move(*ss);
        FP4_CUDA(cudaEventCreateWithFlags(&moe_ev.fork, cudaEventDisableTiming));
        FP4_CUDA(cudaEventCreateWithFlags(&moe_ev.join, cudaEventDisableTiming));
    }

    step("slots");
    // A graph that finds no device memory: which one, what the share had free, what to do. The message keeps
    // CUDA's "out of memory", so the server's retry with smaller automatic pools still sees it (memplan.h
    // memory_failure). No start without graphs: the engine has no such mode.
    auto graph_fail = [&](std::string_view what, const Error& e) -> std::unexpected<Error> {
        if (!memory_failure(e.message)) return fail_with(what, e);
        const double share = static_cast<double>(gpu::device().share_bytes);
        auto used = gpu::share_used();
        const double free_now = used ? std::max(0.0, share - static_cast<double>(*used)) : -1.0;
        const std::string free_text =
            free_now < 0 ? std::string() : std::format(", and {:.2f} GiB of the {:.2f} GiB {} were free when this one failed",
                                                       free_now / kGiB, share / kGiB,
#ifdef _WIN32
                                                       "share"
#else
                                                       "the GPU allocates from"
#endif
                                                       );
        return fail("{}: {}. The CUDA graphs are built after the model's block, in the GPU's memory: about {:.2f} GiB were "
                    "planned for them{}. {}",
                    what, e.message, graph_bytes / kGiB, free_text,
#ifdef _WIN32
                    "Give the GPU a larger memory share (NVIDIA app > System > Advanced > GPU memory, then restart the "
                    "computer), close other programs that use the GPU, or start with less: a smaller --kv-gib, --context, "
                    "--slots or --prompt-chunk (--plan shows what a start needs)"
#else
                    "Close other programs that use the memory, or start with less: a smaller --kv-gib, --context, --slots "
                    "or --prompt-chunk (--plan shows what a start needs)"
#endif
        );
    };

    // graphs: one per bucket and form, built and uploaded once
    const auto tg = Clock::now();
    if (test_open_oom("graphs"))
        return graph_fail("capturing the 1-row round", Error{"out of memory (QWEN4_TEST_OPEN_OOM=graphs, a test)"});
    size_t nodes_body = 0, nodes_full = 0, nodes_draft = 0, nodes_chunk = 0;
    for (int b = 0; b < kBucketCount; ++b) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll); });
        if (!g) return graph_fail(std::format("capturing the {}-row round", kBuckets[b]), g.error());
        g_full[b] = std::move(*g);
        auto gb = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], false, false, kAll); });
        if (!gb) return graph_fail(std::format("capturing the {}-row prompt round", kBuckets[b]), gb.error());
        g_body[b] = std::move(*gb);
        nodes_full += g_full[b].nodes(), nodes_body += g_body[b].nodes();
        if (drafter) {
            auto gd = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll, 1); });
            if (!gd) return graph_fail(std::format("capturing the {}-row round with the drafter", kBuckets[b]), gd.error());
            g_draft[b] = std::move(*gd);
            nodes_draft += g_draft[b].nodes();
            // the drafter block for 2..4, 5..8 and 9..16 slots, one draft_round call each; a tier needs a
            // bucket that holds one row of each of its slots
            for (int t = 1; t < draft_tiers && kBuckets[b] > kDraftTier[t - 1]; ++t) {
                auto gt = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll, kDraftTier[t]); });
                if (!gt) return graph_fail(std::format("capturing a round with the {}-slot drafter", kDraftTier[t]), gt.error());
                g_dtier[t][b] = std::move(*gt);
                nodes_draft += g_dtier[t][b].nodes();
            }
        }
    }
    for (int b = 0; wide && b < kWideBucketCount && kWideBuckets[b] <= wide; ++b) {   // wide copy rounds
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(kWideBuckets[b], true, false, kAll); });
        if (!g) return graph_fail(std::format("capturing the {}-row wide round", kWideBuckets[b]), g.error());
        g_wide[b] = std::move(*g);
        nodes_full += g_wide[b].nodes();
        if (drafter) {
            auto gd = gpu::Graph::capture(stream.get(), [&] { return record(kWideBuckets[b], true, false, kAll, 1); });
            if (!gd) return graph_fail(std::format("capturing the {}-row wide round with the drafter", kWideBuckets[b]), gd.error());
            g_wided[b] = std::move(*gd);
            nodes_draft += g_wided[b].nodes();
            // several slots (multi_wide): the drafter block for 2..4, 5..8, 9..16 of them, as the narrow tiers
            for (int t = 1; multi_wide && t < draft_tiers; ++t) {
                auto gt = gpu::Graph::capture(stream.get(), [&] { return record(kWideBuckets[b], true, false, kAll, kDraftTier[t]); });
                if (!gt) return graph_fail(std::format("capturing a {}-row round with the {}-slot drafter", kWideBuckets[b], kDraftTier[t]),
                                           gt.error());
                g_widet[t][b] = std::move(*gt);
                nodes_draft += g_widet[t][b].nodes();
            }
            if (multi_two) {
                auto g2 = gpu::Graph::capture(stream.get(), [&] { return record(kWideBuckets[b], true, false, kAll, kDraftSlotsMany); });
                if (!g2) return graph_fail(std::format("capturing a {}-row round with the {}-slot drafter", kWideBuckets[b], kDraftSlotsMany),
                                           g2.error());
                g_wide2[b] = std::move(*g2);
                nodes_draft += g_wide2[b].nodes();
            }
        }
    }
    auto capture_first = [&](ChunkForm form, int b, bool score, bool nv4, bool joint) -> Result<void> {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, 0, score, nv4, joint); });
        if (!g) return graph_fail(std::format("capturing the start of the {}-row prompt chunk", kChunkBuckets[b]), g.error());
        nodes_chunk += g->nodes();
        g_first[form][b] = std::move(*g);
        return {};
    };
    for (int b = 0; b < chunk_graphs; ++b) {
        FP4_TRY(capture_first(kChunk8, b, false, false, false));
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b]); });
        if (!g) return graph_fail(std::format("capturing the {}-row prompt chunk", kChunkBuckets[b]), g.error());
        g_chunk[b] = std::move(*g);
        nodes_chunk += g_chunk[b].nodes();
        if (opt.score) {   // the same chunk with the head on every row
            FP4_TRY(capture_first(kChunkScore, b, true, false, false));
            auto gs = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, true); });
            if (!gs) return graph_fail("capturing a score chunk", gs.error());
            g_score[b] = std::move(*gs);
        }
        for (int part = 0; part < part_n[b]; ++part) {   // the same chunk as part_n[b] sub-graphs
            const int l0 = part * part_l[b], l1 = std::min(kLayers, l0 + part_l[b]);
            auto gp = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], l0, l1); });
            if (!gp) return graph_fail("capturing a prompt chunk part", gp.error());
            g_part[b][part] = std::move(*gp);
            nodes_chunk += g_part[b][part].nodes();
        }
    }
    // prompt_k8_min: the NVFP4 chunk (and its parts) of every bucket a read shorter than k8_min can use
    chunk4_graphs = 0;
    for (int b = 0; prompt_k8 && k8_min > 0 && b < chunk_graphs && (b == 0 || kChunkBuckets[b - 1] < k8_min); ++b) {
        FP4_TRY(capture_first(kChunk4, b, false, true, false));
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, false, true); });
        if (!g) return graph_fail(std::format("capturing the {}-row NVFP4 prompt chunk", kChunkBuckets[b]), g.error());
        g_chunk4[b] = std::move(*g);
        nodes_chunk += g_chunk4[b].nodes();
        for (int part = 0; part < part_n[b]; ++part) {
            const int l0 = part * part_l[b], l1 = std::min(kLayers, l0 + part_l[b]);
            auto gp = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], l0, l1, false, true); });
            if (!gp) return graph_fail("capturing an NVFP4 prompt chunk part", gp.error());
            g_part4[b][part] = std::move(*gp);
            nodes_chunk += g_part4[b][part].nodes();
        }
        chunk4_graphs = b + 1;
    }
    // joint chunks: the whole NVFP4 chunk over up to joint_slots sequences, every bucket up to the one that holds
    // kJointRows rows; no parts (a joint chunk is read whole, as the reads it joins would be)
    joint_b1 = 0;
    for (int b = 0; joint_nv4 && b < chunk_graphs && (b == 0 || kChunkBuckets[b - 1] < kJointRows); ++b) {
        FP4_TRY(capture_first(kChunkJoint4, b, false, true, true));
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, false, true, true); });
        if (!g) return graph_fail(std::format("capturing the {}-row joint prompt chunk", kChunkBuckets[b]), g.error());
        g_joint[b] = std::move(*g);
        nodes_chunk += g_joint[b].nodes();
        joint_b1 = b + 1;
    }
    // joint chunks in the K8 form: a chunk of more than kJointWhole rows only as its bucket's parts, which cost one
    // launch each when nobody decodes between them
    for (int b = 0; b < chunk_graphs && (b == 0 ? 0 : kChunkBuckets[b - 1]) < joint_k8_rows; ++b) {
        FP4_TRY(capture_first(kChunkJoint8, b, false, false, true));
        const int np = kChunkBuckets[b] > kJointWhole ? part_n[b] : 0;
        for (int part = 0; part < std::max(np, 1); ++part) {
            const int l0 = np ? part * part_l[b] : 0, l1 = np ? std::min(kLayers, l0 + part_l[b]) : kLayers;
            auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], l0, l1, false, false, true); });
            if (!g) return graph_fail(std::format("capturing the {}-row joint K8 prompt chunk", kChunkBuckets[b]), g.error());
            nodes_chunk += g->nodes();
            (np ? g_jointk_part[b][part] : g_jointk[b]) = std::move(*g);
        }
    }
    for (int i = 1; drafter && i * kRingSpan < joint_k8_rows; ++i) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_ring(ring_calls(kRingGraphs - 2), i * kRingSpan); });
        if (!g) return graph_fail("capturing a joint chunk's ring commit", g.error());
        g_ring_at[i] = std::move(*g);
    }
    if (drafter && chunk_graphs)
        for (int j = 0; j < kRingGraphs; ++j) {
            if (ring_calls(j) * kern::kDraftMaxCommit > kDraftReach + 1 && !stage_snap) break;   // only a snapshot read
            auto g = gpu::Graph::capture(stream.get(), [&] { return record_ring(ring_calls(j)); });
            if (!g) return graph_fail("capturing the ring commit", g.error());
            g_ring[j] = std::move(*g);
        }
    {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_flush(); });
        if (!g) return graph_fail("capturing the GDN flush", g.error());
        g_flush = std::move(*g);
    }
    kernels_full = g_full[0].nodes();
    if (opt.debug) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(1, true, true, kAll); });
        if (!g) return graph_fail("capturing the debug pass", g.error());
        g_debug = std::move(*g);
    }
    FP4_TRY(stream.sync());
    const double graph_s = seconds_since(tg);
    step("graphs");

    report = gpu::describe(dev);
    report += std::format("load {:.2f} s ({:.2f} GB/s), expert re-layout {:.2f} s, start-up total {:.2f} s, graphs {:.2f} s: "
                          "{} buckets, 1-row round {} nodes, 32-row round {} nodes; all rounds {} + prompt forms {} + "
                          "drafter rounds {} + prompt chunks {} nodes{}\n",
                          load_s, w->stats().gbps(), relayout_s, seconds_since(t0), graph_s, kBucketCount,
                          g_full[0].nodes(), g_full[kBucketCount - 1].nodes(), nodes_full, nodes_body,
                          nodes_draft, nodes_chunk, opt.debug ? std::format(", debug {} nodes", g_debug.nodes()) : std::string());
    report += "start steps (s):" + steps + "\n";
    report += "load steps (s since the load began):" + w->stats().steps() + "\n";
#ifndef _WIN32
    // Which way the weights came off the disk (O_DIRECT, or what stood in for it): the first thing to look at when a
    // load on a DGX Spark is slow or fills the page cache
    if (!w->stats().read_path.empty()) report += "load read path: " + w->stats().read_path + "\n";
    // How the ~20 GiB of pinned memory came to be and how long it took (6.5 s of a DGX Spark's load)
    if (!w->stats().pin_how.empty())
        report += std::format("load pinning: {}: {:.2f} s{}\n", w->stats().pin_how, w->stats().mapped_alloc_s,
                              w->stats().pin_how.find("beside") != std::string::npos
                                  ? std::format(", the reads waited {:.3f} s for it", w->stats().pin_wait_s)
                                  : std::string());
#endif
    report += std::format("precision: {}{}{}\n", stage_name(stage2g),
                          null_weight ? " with one weight changed by one ulp (QWEN4_GATE_NULL)" : "",
                          stage2g ? std::format(", converted in {:.2f} s, {:.2f} GB of BF16 bytes left unused in place", convert_s,
                                              k8_freed / 1e9)
                                : std::string());
    if (!w4_count && !w4_kept) report += w4_note;   // dense_w4 off: the warning (no valid side file) or --no-w4's line
    else
        report += w4_note + std::format("dense_w4: {} matrices as NVFP4 ({} from the side file, {} by RTN at load), "
                                        "{:.1f} MB per pass (before {:.1f} MB: K8, BF16 {:.1f} MB){}\n", w4_count,
                                        w4_file_count, w4_count - w4_file_count, w4_bytes / 1e6, w4_k8 / 1e6,
                                        w4_bf16 / 1e6, w4_skip_note());
    if (w4_count || w4_kept)
        report += prompt_k8 ? std::format("prompt_k8: {} of them also K8 for prompt chunks ({:.1f} MB, behind the NVFP4 "
                                          "bytes in place: no extra memory); windows NVFP4, score mode {}\n",
                                          pk8_count, pk8_bytes / 1e6, score_k8 ? "K8 (QWEN4_SCORE_FORM=prompt)" : "NVFP4")
                            : std::string("prompt_k8: off (prompt chunks NVFP4 like the windows, exact)\n");
    if (prompt_r16)
        report += std::format("prompt_r16: the K8 prompt chunks keep the streams in BF16 ({}; y rounded to BF16 where {}), "
                              "the NVFP4 chunks and windows f32\n",
                              cr16_only ? "streams buffer at BF16 size" : "in the f32 streams buffer",
                              prompt_y16 ? "written" : "read");
    if (sc5_layers) {
        const double ex_bytes = static_cast<double>(sc5_layers) * kern::kMoeExperts *
                                (kern::kMoeGuCodeBytes + kern::kMoeDnCodeBytes + kern::kMoeGuScaleBytes + kern::kMoeDnScaleBytes);
        report += std::format("expert scales: sc5 codes in {} of {} layers, {:.1f} MB -> {:.1f} MB ({:.2f} % of the gate+up "
                              "tiles and {:.2f} % of the down tiles kept as E4M3 beside them; the same bits, {:.2f} % fewer "
                              "routed expert bytes per read; {:.0f} MB of the scale region unused){}\n",
                              sc5_layers, kLayers, sc5_raw / 1e6, sc5_coded / 1e6,
                              100.0 * sc5_esc_gu / (64.0 * kern::kMoeExperts * sc5_layers),
                              100.0 * sc5_esc_dn / (128.0 * kern::kMoeExperts * sc5_layers),
                              100.0 * (sc5_raw - sc5_coded) / ex_bytes, (sc5_raw - sc5_coded) / 1e6,
                              sc5_note.empty() ? "" : ";" + sc5_note);
    } else
        report += std::format("expert scales: E4M3 as loaded (sc5 {})\n", sc5_note.empty() ? "off" : sc5_note);
    if (gdn16)
        report += std::format("gdn16: the GDN states are kept in {} ({:.1f} MB per slot and per snapshot instead of "
                              "{:.1f}; lossy, Ultra mode)\n", gdn16 == gdn::kS16F16 ? "f16" : "bf16",
                              30.0 * gfl * 4 / 1e6, 30.0 * gdn::kStateBytes / 1e6);
    report += gdn_log ? std::format("gdn log: decode rows replayed from a log of {} rows per slot, the GDN state stored "
                                    "when it is full ({:.1f} MB per slot; same bits)\n",
                                    gdn_log, 30.0 * gdn_log * gdn::kLogFloats * 4 / 1e6)
                      : std::string("gdn log: off (the GDN state stored every round)\n");
    if (hc2)
        report += std::format("prompt_hc2: the hc reads of those chunks run the faster kernels (level {})\n", hc2);
    else if (hc2_asked)
        report += "prompt_hc2: off (it needs prompt_r16)\n";
    if (chunk_cap && a16_asked && (!prompt_k8 || !kv8))
        report += std::format("prompt_a16: off, it runs in the K8 prompt chunks on kv8 pages only ({} is off)\n",
                              !kv8 ? "kv8" : "prompt_k8");
    else if (chunk_cap && a16_asked)
        report += std::format("prompt_a16: the K8 prompt chunks (reads of {} tokens and more) attend with q and P rounded "
                              "once to bf16 and ex2.approx (score mode {}); windows and shorter reads keep the exact "
                              "form, so those long reads are not the windows' bits\n",
                              k8_min, score_k8 ? "too (QWEN4_SCORE_FORM=prompt)" : "keeps the exact form");
    if (chunk_cap && kvshare)
        report += "prompt_kvshare: in those chunks the rows of one group of positions load the union of their selections once\n";
    else if (chunk_cap && kvshare_asked)
        report += "prompt_kvshare: off, it needs prompt_a16 in effect and no QWEN4_DUMP_QSA\n";
    if (chunk_cap && kvall)
        report += "prompt_kvall: in those chunks the rows that attend everything share their cells too\n";
    else if (chunk_cap && kvall_asked)
        report += "prompt_kvall: off, it needs prompt_kvshare in effect\n";
    if (chunk_cap && kvf16)
        report += "prompt_kvf16: in those chunks the rows that select attend in f16, with 11 bits of q and P instead of 8\n";
    else if (chunk_cap && kvf16_asked)
        report += "prompt_kvf16: off, it needs prompt_kvshare in effect\n";
    if (chunk_cap && sel8)
        report += "prompt_sel8: in those chunks the groups are chosen by scores of int8 keys and queries\n";
    else if (chunk_cap && sel8_asked)
        report += "prompt_sel8: off, it needs prompt_a16 in effect and no QWEN4_DUMP_QSA\n";
    if (chunk_cap && gdnc && !prompt_k8)
        report += "prompt_gdnc: off, it runs in the K8 prompt chunks only and prompt_k8 is off\n";
    else if (chunk_cap && gdnc)
        report += std::format("prompt_gdnc: the K8 prompt chunks (reads of {} tokens and more) run the GDN scan in chunked "
                              "form on tensor cores (16 rows at a time, f16 operands, f32 sums and state; score mode {}); "
                              "windows and shorter reads keep the serial scan, so those long reads are not the windows' "
                              "bits\n",
                              k8_min, score_k8 ? "too (QWEN4_SCORE_FORM=prompt)" : "keeps the serial scan");
    if (chunk_cap && mz16)
        report += std::format("prompt_mz16: the GDN input product hands the scan of those chunks m and z in f16{}\n",
                              wht ? ", the attention's product all its rows" : "");
    else if (chunk_cap && mz16_asked)
        report += "prompt_mz16: off (it needs prompt_gdnc and prompt_k8)\n";
    if (chunk_cap && wht)
        report += std::format("prompt_wht: in those chunks the input products of both attentions run on int8 rows with one scale "
                              "each, and the shared expert's gate+up in {} layers, with the router in {} (copies in unused bytes, "
                              "{:.1f} MB)\n",
                              std::popcount(wht_shared), std::popcount(wht_router),
                              (std::popcount(wht_shared) * static_cast<double>(kern::k8_bytes(1024, kH)) +
                               std::popcount(wht_router) * static_cast<double>(kern::k8_bytes(kern::kMoeExperts, kH))) / 1e6);
    else if (chunk_cap && wht_asked)
        report += "prompt_wht: off (it needs prompt_k8 and dense_a8, and no QWEN4_GATE_DFAKE)\n";
    if (chunk_cap && mz8)
        report += "prompt_mz8: in those chunks the GDN input product hands the scan m in int8 codes and z as its sigmoid in bytes\n";
    else if (chunk_cap && mz8_asked)
        report += "prompt_mz8: off (it needs prompt_mz16 and prompt_wht)\n";
    if (chunk_cap && out64)
        report += "prompt_out64: in those chunks the K8 forms of the GDN out_proj and of o_proj run on int8 rows with a whole-number "
                  "step per 64 values\n";
    else if (chunk_cap && out64_asked)
        report += "prompt_out64: off (it needs prompt_k8 and dense_a8, and no QWEN4_GATE_DFAKE)\n";
    if (chunk_cap && k4x2)
        report += prompt_k8 ? std::format("prompt_k4x2: the K8 prompt chunks (reads of {} tokens and more) run the routed "
                                          "experts' x and h as two NVFP4 terms on mxf4nvf4 (score mode {}); decode, "
                                          "windows and shorter reads keep the layers' form\n",
                                          k8_min, score_k8 ? "too (QWEN4_SCORE_FORM=prompt)" : "keeps the layers' form")
                            : std::string("prompt_k4x2: off, it runs in the K8 prompt chunks only and prompt_k8 is off\n");
    if (chunk_cap && k4x1)
        report += std::format("prompt_k4x1: {} of {} layers' experts run on one term there, two from routing weight {} on (layer "
                              "mask {:#x}; lossy)\n", std::popcount(k4x1), kLayers, kK4x1TwoMin, k4x1);
    if (chunk_cap && ysum)
        report += "prompt_ysum: those experts' outputs are summed as whole numbers in the L2 cache, not stored as f16 (other last "
                  "bits, the same ones in every such chunk)\n";
    // The kernel forms this start runs. The TMA tiles are off when the driver gives no tensor-map encoder (k8tma.cu),
    // prompt_qfuse without dense_a8.
    {
        const int pp = qsa::pick_parts_now();
        report += std::format("kernel forms: K8 prompt tiles on TMA {}, prompt_qfuse {}, pick partitions {}\n",
                              kern::prod8g_tma_enabled() ? "on" : "off", qfuse ? "on" : "off",
                              pp < 0 ? "on" : pp == 0 ? "off" : std::format("{} per row", pp));
    }
    std::string parts_note;
    if (have_parts) {
        const int pb = chunk_bucket_index(part_rows, part_rows);
        parts_note = std::format(", chunk parts: {}-row chunks in {} parts of {} layers{}", part_rows, part_n[pb], part_l[pb],
                                 part_far > 0 && part_l[pb] == 1 && pb > 0
                                     ? std::format(" ({} rows beyond position {})", kChunkBuckets[pb - 1], part_far)
                                     : std::string());
    }
    report += std::format("slots {}, context {} per slot, KV pool {} pages = {} tokens ({:.2f} GiB{}, {} {} B per token{}), "
                          "snapshot pool {} x {:.1f} MiB = {:.2f} GiB pinned{}{}\n",
                          opt.slots, opt.max_context, kv_pages, kv_pages * 256, kv_pages * double(page_b) / kGiB,
                          std::string(kv_auto ? " auto" : "") +
                              (kv_vm ? std::format(", memory mapped on demand in {} MiB chunks (--kv-on-demand)",
                                                   kKvChunk >> 20)
                                     : std::string()),
                          kv8 ? "int8" : "BF16", page_b / 256,
                          kvq ? std::format(", values rounded to kv8 with groups of {} (QWEN4_KV8_EMU)", kvq)
                          : key16 ? std::format(", + key16 copy {:.2f} GiB ({} B per token; decode selects from it)",
                                                (kv_pages + 1) * double(qsa::kK16Page) / kGiB, qsa::kK16Page / 256)
                                  : std::string(),
                          opt.snapshots, snap_bytes / 1048576.0, opt.snapshots * double(snap_bytes) / kGiB,
                          parts_note, have_multi ? ", multi-slot drafter" : "");
#ifdef _WIN32
    report += std::format("memory plan: {}; the machine: share {:.2f} GiB ({:.2f} used), shared GPU memory {:.2f} GiB "
                          "({:.2f} used), Windows RAM {:.2f} GiB ({:.2f} free)\n",
                          pool.why, sys.share / kGiB, sys.share_used / kGiB, sys.shared_segment / kGiB,
                          sys.shared_used / kGiB, sys.ram_total / kGiB, sys.ram_free / kGiB);
#else
    // Linux has two cases; the line says which one was taken (gpu::system_memory decides it: sdk/nvidia/device.h).
    report += sys.unified
                  ? std::format("memory plan: {}; the machine: UNIFIED memory (the GPU allocates from the RAM), {:.2f} GiB, "
                                "{:.2f} free\n",
                                pool.why, sys.ram_total / kGiB, sys.ram_free / kGiB)
                  : std::format("memory plan: {}; the machine: NOT unified memory (the GPU's memory is apart from this "
                                "system's RAM, as under WSL): GPU memory {:.2f} GiB ({:.2f} used) as CUDA reports it, RAM "
                                "{:.2f} GiB ({:.2f} free)\n",
                                pool.why, sys.share / kGiB, sys.share_used / kGiB, sys.ram_total / kGiB, sys.ram_free / kGiB);
#endif
    if (host_n)
        report += std::format("host tier: {} blocks = {} tokens ({:.2f} GiB pinned Windows RAM{}), a snapshot takes {} blocks\n",
                              host_n, static_cast<int64_t>(host_n) * 256,
                              host_n * double(page_b + (host_k16 ? qsa::kK16Page : 0)) / kGiB,
                              host_k16 ? ", with each page's Key16 copy" : "", (snap_bytes + page_b - 1) / page_b);
    if (chunk_cap)
        report += share_bytes ? std::format("prompt scratch: one shared region of {:.1f} MiB for {} rows (projections, attention, "
                                            "MoE, PLE value, tap and image rows; {:.1f} MiB less than apart; "
                                            "QWEN4_SCRATCH_SHARE=0: apart)\n",
                                            share_bytes / 1048576.0, chunk_cap, share_saved / 1048576.0)
                              : std::format("prompt scratch: separate buffers ({})\n", share_note);
    report += "placement:\n" + pl->report;
    report += "budget:\n" + arena->budget();
    return {};
}

// One snapshot entry: [GDN states | TAIL | PLE ring | DFlash ring kv | tags], 4 KiB aligned pieces.
void Core::Impl::snap_layout() {
    auto al = [](size_t b) { return (b + 4095) & ~size_t{4095}; };
    size_t o = al(static_cast<size_t>(30) * (gfl * 4));
    snap_off_tail = o;
    o += al(qsa::kTailFloats * 4);
    snap_off_ple = o;
    o += al(static_cast<size_t>(ring_rows) * kW * 4);
    snap_off_dkv = o;
    if (drafter) o += al(kern::kDraftRingKvBytes);
    snap_off_dtag = o;
    if (drafter) o += al(kern::kDraftRingTagBytes);
    snap_bytes = o;
}

namespace {

// Shared prompt scratch: chunk buffers whose lifetimes never meet take one region. The phases of one layer in
// record_chunk, in stream order; every kernel touches activations only after its PDL wait, so a phase's first write
// comes after the phase before has ended (the gated out_proj keeps the chain transitive: its last CTA waits, kern/prod
// prod.h RowGate):
//   kPhRead  the attention hc read and its tap rows; the score chunks' final mixer read and head (cX); before layer
//            0 also the image rows' copy, queued on the stream ahead of the graph (emb_x)
//   kPhProd  the attention in-products: write cproj, read cx16 / cq8 or the MoE scratch's xh (NVFP4 q / k)
//   kPhCore  gdn::chunk and out_proj, or qsa::prompt (qn, iq, sel; the dead end's prep) and o_proj: read cproj
//   kPhMlp   the MLP hc read and the MoE block (score chunks: the expert copy of idx)
//   kPhPle   layer 0's PLE: the n-gram rows behind the key product's in cproj (cple_e, cple_K), value product (cple_V), mix
// Nothing in the region lives across a layer's end, so the part graphs (cut at layer ends) carry nothing in it (cR,
// cY, cWv, crwin, which do, stay apart), and nothing in it is read across chunks. The MoE scratch's plan words
// (logits .. qdone: cnt must stay zero between calls) live in every phase and are never shared. Windows never touch any of
// these buffers.
enum : unsigned { kPhRead = 1, kPhProd = 2, kPhCore = 4, kPhMlp = 8, kPhPle = 16, kPhAll = 31 };

struct SharePlan {
    size_t bytes = 0, separate = 0;   // the region, and the same buffers allocated apart
    size_t moe = 0, proj = 0, x = 0, emb = 0, qn = 0, iq = 0, sel = 0, ple_v = 0;   // byte offsets in the region
    std::string error;                // not empty: no valid plan (the separate buffers then)
};

size_t align256(size_t b) { return (b + 255) & ~size_t{255}; }

SharePlan share_plan(int cap, int yfmt) {
    SharePlan p;
    const size_t C = static_cast<size_t>(cap);
    // the MoE scratch's own carve at a made-up base, for its offsets only (moe_prompt_scratch only adds)
    constexpr std::uintptr_t kBase = std::uintptr_t{1} << 40;
    const kern::MoePromptScratch ms = kern::moe_prompt_scratch(reinterpret_cast<void*>(kBase), cap, yfmt);
    auto rel = [&](const void* q) { return static_cast<size_t>(reinterpret_cast<std::uintptr_t>(q) - kBase); };
    const size_t mb = align256(kern::moe_prompt_scratch_bytes(cap, yfmt));
    const size_t o_xh = rel(ms.xh), o_plan = rel(ms.logits), o_tail = rel(ms.spair);
    // the carve this plan expects: xb, xh | logits, idx, w, cnt, cursor, nq, qt, qdone | spair, h, y, hs, xq
    bool order = rel(ms.xb) == 0 && 0 < o_xh && o_xh < o_plan && o_plan < o_tail && o_tail < mb;
    for (const void* q : {static_cast<const void*>(ms.idx), static_cast<const void*>(ms.w), static_cast<const void*>(ms.cnt),
                          static_cast<const void*>(ms.cursor), static_cast<const void*>(ms.nq),
                          static_cast<const void*>(ms.qt), static_cast<const void*>(ms.qdone)})
        order = order && rel(q) >= o_plan && rel(q) < o_tail;
    for (const void* q : {static_cast<const void*>(ms.h), static_cast<const void*>(ms.y), static_cast<const void*>(ms.hs),
                          static_cast<const void*>(ms.xq)})
        order = order && rel(q) >= o_tail && rel(q) < mb;
    if (!order) {
        p.error = "the MoE prompt scratch is carved in another order than share_plan expects (kern/moe moe.h)";
        return p;
    }
    const size_t b_proj = align256(C * kGdnProj * 4), b_x = align256(C * kH * 4), b_emb = align256(C * kH * 2);
    const size_t b_qn = align256(qsa::scratch_qn(cap) * 4), b_iq = align256(qsa::scratch_iq(cap) * 4);
    const size_t b_sel = align256(C * qsa::kBudget * 4), b_v = align256(C * kH * 4), b_q = b_qn + b_iq + b_sel;
    p.separate = b_proj + b_x + b_emb + b_qn + b_iq + b_sel + b_v + mb;
    // cproj over the MoE tail (spair .. xq: the routed h and y, hs, xq); cX and emb_x at its start (dead before the
    // products write it); cple_V over xb, xh (dead between layer 0's MoE and layer 1's attention read); qn, iq, sel
    // behind cproj in the tail if it has room (y as f32), else ending where xh ends and reaching back before xb
    if (mb - o_tail >= b_proj + b_q) {
        p.moe = 0;
        p.qn = o_tail + b_proj;
    } else {
        p.moe = b_q > o_plan ? b_q - o_plan : 0;
        p.qn = p.moe + o_plan - b_q;
    }
    p.iq = p.qn + b_qn, p.sel = p.iq + b_iq;
    p.proj = p.moe + o_tail;
    p.x = p.proj, p.emb = p.x + b_x;
    p.ple_v = p.moe;
    p.bytes = std::max({p.moe + mb, p.proj + b_proj, p.emb + b_emb, p.sel + b_sel, p.ple_v + b_v});
    // the check: no two pieces that live in one phase share a byte
    struct Piece {
        const char* name;
        size_t off, bytes;
        unsigned ph;
    };
    const Piece pc[] = {
        {"MoE xb", p.moe, o_xh, kPhMlp},
        {"MoE xh", p.moe + o_xh, o_plan - o_xh, kPhRead | kPhProd | kPhMlp},
        {"MoE plan words", p.moe + o_plan, o_tail - o_plan, kPhAll},
        {"MoE tail", p.moe + o_tail, mb - o_tail, kPhMlp},
        {"cproj", p.proj, b_proj, kPhProd | kPhCore | kPhPle},
        {"cX", p.x, b_x, kPhRead},
        {"emb_x", p.emb, b_emb, kPhRead},
        {"qn", p.qn, b_qn, kPhCore},
        {"iq", p.iq, b_iq, kPhCore},
        {"sel", p.sel, b_sel, kPhCore},
        {"cple_V", p.ple_v, b_v, kPhPle},
    };
    for (size_t i = 0; i < std::size(pc); ++i) {
        if (pc[i].off % 256 || pc[i].off + pc[i].bytes > p.bytes) {
            p.error = std::format("{} lies outside the region or unaligned", pc[i].name);
            return p;
        }
        for (size_t j = i + 1; j < std::size(pc); ++j)
            if ((pc[i].ph & pc[j].ph) && pc[i].off < pc[j].off + pc[j].bytes && pc[j].off < pc[i].off + pc[i].bytes) {
                p.error = std::format("{} and {} overlap in a phase where both live", pc[i].name, pc[j].name);
                return p;
            }
    }
    return p;
}

}  // namespace

// The engine's own buffers, in the arena after the weights (dry: only the total).
Result<void> Core::Impl::layout(bool dry, size_t* total) {
    size_t sum = 0;
    Result<void> err{};
    if (dry) dry_parts = {};
    auto take = [&](size_t bytes, std::string_view tag) -> void* {
        bytes = (bytes + 255) & ~size_t{255};
        if (dry) {
            sum += bytes;
            // --plan's parts of the block (MemoryReport::engine_parts), by the tag's first word
            const int part = tag == "KV pool: key16 copy" ? kPartKey16
                             : tag.starts_with("KV pool") ? kPartKv
                             : tag.starts_with("prompt:") ? kPartPrompt
                             : tag.starts_with("slots:")  ? kPartSlots
                             : tag.starts_with("drafter:") ? kPartDrafter
                             : tag.starts_with("engine:") ? kPartRows
                                                          : kPartOther;
            dry_parts[part] += static_cast<double>(bytes);
            return nullptr;
        }
        auto s = arena->device(bytes, 256, tag);
        if (!s) {
            if (err) err = std::unexpected(s.error());
            return nullptr;
        }
        return s->ptr;
    };
    auto f = [&](size_t n, std::string_view tag) { return static_cast<float*>(take(n * 4, tag)); };
    const int S = opt.slots;
    const size_t N = static_cast<size_t>(rows_max);
    R = f(N * kW, "engine: row buffers");
    X = f(N * kH, "engine: row buffers");
    Y = f(N * kH, "engine: row buffers");
    Wv = f(N * 4, "engine: row buffers");
    proj = f(N * kGdnProj, "engine: row buffers");
    qs = f(N * 2048, "engine: row buffers");
    stage = f(2 * 30 * N * gdn::kRowFloats, "engine: GDN staging");   // two buffers per layer (lazy commit)
    if (rows_max > kMaxWindow)
        gdn_ready = static_cast<unsigned*>(take(30 * N * gdn::kReadyFlags * 4, "engine: GDN staging"));
    r = f(N * gdn::kValue, "engine: row buffers");
    q = f(N * qsa::kQg, "engine: row buffers");
    k = f(N * qsa::kKv, "engine: row buffers");
    v = f(N * qsa::kKv, "engine: row buffers");
    ik = f(N * qsa::kIk, "engine: row buffers");
    qn = f(qsa::scratch_qn(rows_max), "engine: row buffers");
    iq = f(qsa::scratch_iq(rows_max), "engine: row buffers");
    scores = f(N * static_cast<size_t>(ld_scores), "engine: row buffers");
    sel = static_cast<int32_t*>(take(N * qsa::kBudget * 4, "engine: row buffers"));
    hist = static_cast<uint32_t*>(take(qsa::scratch_hist(rows_max) * 4, "engine: row buffers"));
    part_o = f(qsa::scratch_part_o(rows_max), "engine: row buffers");
    part_ml = f(qsa::scratch_part_ml(rows_max), "engine: row buffers");
    rwin = f(qsa::kLayers * qsa::scratch_rwin(rows_max), "engine: row buffers");
    u = f(N * qsa::kOut, "engine: row buffers");
    moe_base = take(kern::moe_scratch_bytes(moe_mid ? kern::kMoeMidRows : kMaxWindow), "engine: scratch");
    ple_e = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    X16 = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    if (w4) X16h = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    Z16 = static_cast<uint16_t*>(take(N * std::max(gdn::kValue, qsa::kOut) * 2, "engine: row buffers"));
    if (a8) {
        Q8 = static_cast<int8_t*>(take(N * std::max(gdn::kValue, qsa::kOut), "engine: row buffers"));
        QS = f(N * std::max(gdn::kValue, qsa::kOut) / 32, "engine: row buffers");   // groups: [N][4096 / 32]
    }
    ple_K = f(N * kW, "engine: row buffers");
    ple_V = f(N * kH, "engine: row buffers");
    ple_work = take(ple::workspace_bytes(), "engine: scratch");
    hc_work = take(hc::workspace_bytes(), "engine: scratch");
    head_scratch = take(std::max(kern::head_scratch_bytes(), stage2g & kStageHead ? kern::head2_scratch_bytes() : size_t{0}),
                        "engine: scratch");
    if (stage2g & kStageHead) head2_table = static_cast<float2*>(take(kern::head2_table_bytes(), "engine: head table"));
    if ((stage2g & kStageHead) && head_approx > 0)
        head_screen = take(head3 ? kern::kScreen3Bytes : kern::draft_screen_bytes(0), "engine: head screen (approx)");
    // wide copy rounds: the approximate head's screen of all rows at once reads f16 rows from here (head2_screen_rows)
    if (wide && (stage2g & kStageHead) && head_approx > 0)
        head_x16w = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    if (wide && (stage2g & kStageHead) && head_approx > 0) head_pmax = f(N * kern::kHead2Pieces, "engine: row buffers");
    if (mid && w4) {   // prod_rows_mid's one-chain form for o_proj: 4 MB of partial sums
        mid_part_bytes = kern::prod_rows_mid_part_bytes({kern::WFmt::nvfp4, 2048, 4096, 8}, 2 * kMaxWindow);
        mid_part = f(mid_part_bytes / 4, "engine: scratch");
        mid_ctr = static_cast<int*>(take(kMidCounters * 4, "engine: scratch"));
    }
    logits = f(N * kVocab, "engine: logits");
    ctl_gpu = static_cast<Control*>(take(sizeof(Control), "engine: control copy"));
    fctl_gpu = static_cast<FlushControl*>(take(sizeof(FlushControl), "engine: control copy"));
    force_dev = nullptr;
    if (opt.test_hooks)
        if (const char* e = std::getenv("QWEN4_CUT_TAP"); e && *e) {
            cut_tap = std::clamp(std::atoi(e), 0, kLayers - 1);
            cut_taps = f(N * kH, "test: cut taps");
        }
    if (drafter) {
        dtaps = f(N * kTapLd, "drafter: taps");
        draft_scratch = take(kern::draft_scratch_bytes(kDraftTier[draft_tiers - 1]), "drafter: scratch");
        draft_screen = take(kern::draft_screen_bytes(kDraftVocab), "drafter: head screen");
        rings.kv = static_cast<uint16_t*>(take(static_cast<size_t>(S) * kern::kDraftRingKvBytes, "slots: drafter rings"));
        rings.tag = static_cast<int*>(take(static_cast<size_t>(S) * kern::kDraftRingTagBytes, "slots: drafter rings"));
        rings.count = S;
        ring_end = static_cast<int32_t*>(take(static_cast<size_t>(S) * 4, "drafter: ring ends"));
        dslot = static_cast<int32_t*>(take(kWS * 16, "drafter: block slots"));
        qtab = static_cast<kern::DraftQ*>(take(static_cast<size_t>(S) * sizeof(kern::DraftQ), "drafter: sampled drafts"));
        // f16 taps of tap_cap rows, then the commit's work
        if (chunk_cap) taps_ring = f(static_cast<size_t>(tap_cap + kRingTapRows) * kTapLd / 2, "drafter: prompt taps");
        static_assert(kern::draft_commit_rows_bytes(kRingTapRows) + 256 <= static_cast<size_t>(kRingTapRows) * kTapLd * 2);
        ring_work = taps_ring ? reinterpret_cast<uint8_t*>(taps_ring) + static_cast<size_t>(tap_cap) * kTapLd * 2 : nullptr;
    }
    if (chunk_cap) {   // prompt chunks
        const size_t C = static_cast<size_t>(chunk_cap);
        // shared prompt scratch (share_plan): cX, cproj, cqn, ciq, csel, cple_V, emb_x and the MoE scratch in one
        // region below; apart with QWEN4_SCRATCH_SHARE=0, QWEN4_W4_HESS or no valid plan
        const SharePlan sp = scratch_share ? share_plan(chunk_cap, moe_yfmt) : SharePlan{};
        const bool share = scratch_share && sp.error.empty();
        if (scratch_share && !share) share_note = "no valid plan: " + sp.error;
        share_bytes = share ? sp.bytes : 0, share_saved = share ? sp.separate - sp.bytes : 0;
        cR = f(cr16_only ? C * kW / 2 : C * kW, "prompt: streams");   // cr16_only: BF16 streams only
        cR16 = reinterpret_cast<uint16_t*>(cR);
        if (!share) cX = f(C * kH, "prompt: rows");
        y32_rows = chunk_y32_rows();   // the rest of the chunks keep BF16 rows in it
        cY = f(std::max(C / 2, static_cast<size_t>(y32_rows)) * kH, "prompt: rows");
        cY16 = reinterpret_cast<uint16_t*>(cY);
        cWv = f(C * 4, "prompt: rows");
        if (!share) cproj = f(C * kGdnProj, "prompt: products");   // GDN [a|b|qkv|z]; QSA q|k|v|ik; PLE K, e
        // bf16 rows of the products' inputs: hc's mixed rows, and GDN r / QSA u straight from gdn::chunk and
        // qsa::prompt (Layer::out16: rounded once in their epilogues, no f32 rows, no prod_round_rows pass)
        cx16 = static_cast<uint16_t*>(take(C * gdn::kValue * 2, "prompt: products"));
        if (dfa) dq16 = static_cast<uint16_t*>(take(C * std::max(gdn::kValue, qsa::kOut) * 2, "gate emulation"));
        if (a8) {
            cq8 = static_cast<int8_t*>(take(C * std::max(gdn::kValue, qsa::kOut), "prompt: products"));
            cqs = f(C * std::max(gdn::kValue, qsa::kOut) / 32, "prompt: products");
        }
        cgate = static_cast<unsigned*>(take(30 * kGateWords * 4, "prompt: control copy"));
        if (!share) {
            cqn = f(qsa::scratch_qn(chunk_cap), "prompt: attention");
            ciq = f(qsa::scratch_iq(chunk_cap), "prompt: attention");
            csel = static_cast<int32_t*>(take(C * qsa::kBudget * 4, "prompt: attention"));
        }
        crwin = f(qsa::kLayers * qsa::scratch_rwin(chunk_cap), "prompt: attention");
        chist = static_cast<uint32_t*>(take(qsa::kPromptHist * 4, "prompt: attention"));
        ckg16 = static_cast<uint8_t*>(take(qsa::scratch_kg16(kg16_groups), "prompt: attention"));
        if (!share) cple_V = f(C * kH, "prompt: PLE");
        if (!share) emb_x = static_cast<uint16_t*>(take(C * kH * 2, "prompt: image rows"));
        hc_cwork = take(hc::chunk_workspace_bytes(chunk_cap), "prompt: scratch");
        if (share) {
            uint8_t* sb = static_cast<uint8_t*>(take(sp.bytes, "prompt: shared scratch"));
            auto at = [&](size_t o) -> void* { return sb ? sb + o : nullptr; };
            moe_pbase = at(sp.moe);
            cproj = static_cast<float*>(at(sp.proj));
            cX = static_cast<float*>(at(sp.x));
            emb_x = static_cast<uint16_t*>(at(sp.emb));
            cqn = static_cast<float*>(at(sp.qn));
            ciq = static_cast<float*>(at(sp.iq));
            csel = static_cast<int32_t*>(at(sp.sel));
            cple_V = static_cast<float*>(at(sp.ple_v));
        } else {
            moe_pbase = take(kern::moe_prompt_scratch_bytes(chunk_cap, moe_yfmt), "prompt: MoE scratch");
        }
        cctl_gpu = static_cast<ChunkControl*>(take(sizeof(ChunkControl), "prompt: control copy"));
        if (opt.score) slogits = f(static_cast<size_t>(kScoreBlock) * kVocab, "score: logits");
        rctl_gpu = static_cast<RingControl*>(take(sizeof(RingControl), "prompt: control copy"));
        // 65.9 MB: a snapshot point near a read's end costs no piece of its own
        if (opt.snapshots > 0)
            stage_snap = f(static_cast<size_t>(30) * gfl + qsa::kTailFloats, "prompt: snapshot staging");
    }
    ring = f(static_cast<size_t>(S + leaf_cap) * ring_rows * kW, "slots: PLE rings");   // + the leaves' spare rings
    leaf_kv = static_cast<uint8_t*>(take(qsa::kLayers * qsa::kLeafKvBytes, "engine: draft tree cells"));
    tail = f(static_cast<size_t>(S) * qsa::kTailFloats, "slots: TAIL");
    gdn_state = f(static_cast<size_t>(S) * 30 * gfl, "slots: GDN states");
    if (gdn_log) gdn_logs = f(static_cast<size_t>(S) * 30 * gdn_log * gdn::kLogFloats, "slots: GDN logs");
    if (kv_vm && !dry) {   // on demand (kv_reserve): the reserved range, nothing of the block (the dry layout counts it)
        kv_pool = kv_vm->base();
        ikey16 = key16 ? kv_vm->base() + kv_k16_off : nullptr;
    } else {
        kv_pool = static_cast<uint8_t*>(take(static_cast<size_t>(kv_pages) * page_b, "KV pool"));
        if (key16) ikey16 = static_cast<uint8_t*>(take(static_cast<size_t>(kv_pages + 1) * qsa::kK16Page, "KV pool: key16 copy"));
    }
    if (opt.test_hooks) {
        snap_gdn = f(static_cast<size_t>(S) * 30 * gfl, "test: saved states");
        snap_tail = f(static_cast<size_t>(S) * qsa::kTailFloats, "test: saved states");
        if (drafter)
            snap_ring = static_cast<uint8_t*>(take(static_cast<size_t>(S) * (kern::kDraftRingKvBytes + kern::kDraftRingTagBytes),
                                                   "test: saved states"));
        hash_acc = static_cast<unsigned long long*>(take(64, "test: hashes"));
    }
    if (opt.debug) {
        taps.stream0 = f(kW, "debug taps");
        taps.R = f(kLayers * kW, "debug taps");
        taps.Y = f(kLayers * kH, "debug taps");
        taps.w_attn = f(kLayers * 4, "debug taps");
        taps.w_mlp = f(kLayers * 4, "debug taps");
        taps.idx = f(kLayers * 8, "debug taps");
        taps.wts = f(kLayers * 8, "debug taps");
        taps.h = f(kH, "debug taps");
    }
    if (dry) {
        *total = sum;
        return {};
    }
    if (!err) return err;
    moe_s = kern::moe_scratch(moe_base, moe_mid ? kern::kMoeMidRows : kMaxWindow);
    if (chunk_cap) {
        // PLE's K [rows][8192] and behind it e [rows][2048] BF16 fit the projection buffer (layer 0's PLE runs after its block)
        cple_K = cproj, cple_e = reinterpret_cast<uint16_t*>(cproj + static_cast<size_t>(chunk_cap) * kW);
        moe_ps = kern::moe_prompt_scratch(moe_pbase, chunk_cap, moe_yfmt);
        // the x16 form of moe_prompt starts from zero counters (on the engine's stream like every start-time write)
        FP4_CUDA(cudaMemsetAsync(moe_ps.cnt, 0, kern::kMoeExperts * 4, stream.get()));
    }
    FP4_CUDA(cudaMemsetAsync(ple_work, 0, ple::workspace_bytes(), stream.get()));
    FP4_CUDA(cudaMemsetAsync(hc_work, 0, hc::workspace_bytes(), stream.get()));
    if (cgate) FP4_CUDA(cudaMemsetAsync(cgate, 0, 30 * kGateWords * 4, stream.get()));   // the row gate's words start at zero (prod.h RowGate)
    if (gdn_ready)   // the wide windows' row flags start at zero; each window leaves them so (gdn.h Layer::ready)
        FP4_CUDA(cudaMemsetAsync(gdn_ready, 0, static_cast<size_t>(30) * rows_max * gdn::kReadyFlags * 4, stream.get()));
    if (mid_ctr)   // prod_rows_mid's counters start at zero; each call leaves them so (prod.h)
        FP4_CUDA(cudaMemsetAsync(mid_ctr, 0, kMidCounters * 4, stream.get()));

    // mapped: control, page table, head results, accept results, token history, forced routing
    auto m1 = arena->mapped(sizeof(Control), "mapped: control");
    if (!m1) return std::unexpected(m1.error());
    ctl = static_cast<Control*>(m1->host), ctl_dev = static_cast<Control*>(m1->dev);
    std::memset(ctl, 0, sizeof(Control));
    auto m2 = arena->mapped(static_cast<size_t>(S) * ld_pages * 4, "mapped: page table");
    if (!m2) return std::unexpected(m2.error());
    pages_host = static_cast<int32_t*>(m2->host), pages_dev = static_cast<int32_t*>(m2->dev);
    std::memset(pages_host, 0, static_cast<size_t>(S) * ld_pages * 4);
    auto m3 = arena->mapped(sizeof(HeadHost), "mapped: head results");
    if (!m3) return std::unexpected(m3.error());
    head_host = static_cast<HeadHost*>(m3->host), head_dev = static_cast<HeadHost*>(m3->dev);
    auto m5 = arena->mapped(sizeof(AcceptOut) * kWS, "mapped: accept results");
    if (!m5) return std::unexpected(m5.error());
    acc_host = static_cast<AcceptOut*>(m5->host), acc_dev = static_cast<AcceptOut*>(m5->dev);
    std::memset(acc_host, 0, sizeof(AcceptOut) * kWS);
    auto m6 = arena->mapped(static_cast<size_t>(S) * opt.max_context * 4, "mapped: token history");
    if (!m6) return std::unexpected(m6.error());
    history_host = static_cast<int32_t*>(m6->host), history_dev = static_cast<int32_t*>(m6->dev);
    std::memset(history_host, 0, static_cast<size_t>(S) * opt.max_context * 4);
    auto m4 = arena->mapped(kLayers * 8 * 4, "mapped: forced routing");
    if (!m4) return std::unexpected(m4.error());
    force_host = static_cast<int32_t*>(m4->host), force_dev = static_cast<int32_t*>(m4->dev);
    for (int i = 0; i < kLayers * 8; ++i) force_host[i] = -1;
    {   // the route copy (Core::routes): 10 KB the top-k kernels of the full windows write beside their idx
        auto m9 = arena->mapped(static_cast<size_t>(kRows) * kLayers * 8, "mapped: routes");
        if (!m9) return std::unexpected(m9.error());
        route_host = static_cast<uint8_t*>(m9->host), route_dev = static_cast<uint8_t*>(m9->dev);
        std::memset(route_host, 0, static_cast<size_t>(kRows) * kLayers * 8);
    }
    if (stage2g & kStageHead) {   // masked rows: 257 KB, read only for rows that have a list
        static_assert(kMaxMaskIds == kern::kHead2MaxCand);
        auto m10 = arena->mapped(static_cast<size_t>(kMaxWindow) * kern::kHead2MaskLd * 4, "mapped: masks");
        if (!m10) return std::unexpected(m10.error());
        mask_host = static_cast<int32_t*>(m10->host), mask_dev = static_cast<int32_t*>(m10->dev);
        // bitmask rows: 993 KB, read only for rows that have a bitmask
        static_assert(kMaskWords == kern::kHead2BitsLd);
        auto m11 = arena->mapped(static_cast<size_t>(kMaxWindow) * kMaskWords * 4, "mapped: bitmasks");
        if (!m11) return std::unexpected(m11.error());
        bits_host = static_cast<uint32_t*>(m11->host), bits_dev = static_cast<uint32_t*>(m11->dev);
    }
    if (const char* e = std::getenv("QWEN4_TRIM_STATS"); e && *e) {
        auto m8 = arena->mapped(kLayers * kMaxWindow * 8 * 4, "mapped: expert stats");
        if (!m8) return std::unexpected(m8.error());
        xstat_host = static_cast<int32_t*>(m8->host), xstat_dev = static_cast<int32_t*>(m8->dev);
    }
    if (drafter) {
        constexpr size_t kA = kern::kDraftAlt;
        auto m7 = arena->mapped(kWS * (kDraftCount + kA) * 8, "mapped: drafts");
        if (!m7) return std::unexpected(m7.error());
        dout_ids_host = static_cast<int32_t*>(m7->host), dout_ids_dev = static_cast<int32_t*>(m7->dev);
        dout_q_host = reinterpret_cast<float*>(dout_ids_host + kWS * kDraftCount);
        dout_q_dev = reinterpret_cast<float*>(dout_ids_dev + kWS * kDraftCount);
        dout_alt_host = dout_ids_host + 2 * kWS * kDraftCount, dout_alt_dev = dout_ids_dev + 2 * kWS * kDraftCount;
        dout_altq_host = reinterpret_cast<float*>(dout_alt_host + kWS * kA);
        dout_altq_dev = reinterpret_cast<float*>(dout_alt_dev + kWS * kA);
        std::memset(dout_ids_host, 0, kWS * (kDraftCount + kA) * 8);
        FP4_CUDA(cudaMemsetAsync(ring_end, 0, static_cast<size_t>(S) * 4, stream.get()));
        FP4_CUDA(cudaMemsetAsync(dslot, 0, kWS * 16, stream.get()));
        FP4_CUDA(cudaMemsetAsync(qtab, 0, static_cast<size_t>(S) * sizeof(kern::DraftQ), stream.get()));
    }
    {   // snapshot pool (snap_layout)
        snap_layout();
        snap_info.assign(static_cast<size_t>(opt.snapshots), SnapshotInfo{});
        if (opt.snapshots > 0 && !snap_pool) {   // init() pins it before the load (beside the block's write)
            auto ms = arena->mapped(snap_bytes * static_cast<size_t>(opt.snapshots), "mapped: snapshot pool");
            if (!ms) return std::unexpected(ms.error());
            snap_pool = static_cast<uint8_t*>(ms->host);
        }
    }
    if (host_gib > 0) {   // host tier: blocks of one KV page, a copy stream, events
        // Key16: the copy of the index keys (ikey16, one block per page id beside the pool) goes out and back with its
        // page; a page restored into another id would otherwise be selected from that id's old copy. The blocks' copies
        // sit behind the blocks, inside host_cache_gib.
        const size_t blk = page_b + (ikey16 ? qsa::kK16Page : 0);
        host_n = static_cast<int>(std::min(host_gib * kGiB / static_cast<double>(blk), 2.0e9));
        if (host_n > 0) {
            auto mh = arena->mapped(static_cast<size_t>(host_n) * blk, "mapped: host tier (conversation cache)");
            if (!mh) return std::unexpected(mh.error());
            host_pool = static_cast<uint8_t*>(mh->host);
            if (ikey16) host_k16 = host_pool + static_cast<size_t>(host_n) * page_b;
            auto cs = gpu::Stream::create(0);   // the lowest priority: copies give way to the rounds' kernels
            if (!cs) return std::unexpected(cs.error());
            copy_stream = std::move(*cs);
            FP4_CUDA(cudaEventCreateWithFlags(&host_main, cudaEventDisableTiming));
        }
    }
    {
        auto mf = arena->mapped(sizeof(FlushControl), "mapped: control");
        if (!mf) return std::unexpected(mf.error());
        fctl = static_cast<FlushControl*>(mf->host), fctl_dev = static_cast<FlushControl*>(mf->dev);
        std::memset(fctl, 0, sizeof(FlushControl));
    }
    if (chunk_cap) {
        auto m8 = arena->mapped(sizeof(ChunkControl), "mapped: prompt control");
        if (!m8) return std::unexpected(m8.error());
        cctl = static_cast<ChunkControl*>(m8->host), cctl_dev = static_cast<ChunkControl*>(m8->dev);
        std::memset(cctl, 0, sizeof(ChunkControl));
        if (opt.score) {
            const size_t C = static_cast<size_t>(chunk_cap), K = kScoreTop;
            const size_t words = kScoreCtlWords + C + C * K + C * K + C * K + C + C + C * K + C + 2 * kLayers * C * 8;
            auto ms = arena->mapped(words * 4, "mapped: score rows");
            if (!ms) return std::unexpected(ms.error());
            std::memset(ms->host, 0, words * 4);
            auto carve = [&](void* base) {
                ScoreIo o;
                int32_t* p = static_cast<int32_t*>(base);
                o.ctl = p, p += kScoreCtlWords;
                o.next = p, p += C;
                o.gather = p, p += C * K;
                o.top_id = p, p += C * K;
                o.top_lp = reinterpret_cast<float*>(p), p += C * K;
                o.rest = reinterpret_cast<float*>(p), p += C;
                o.next_lp = reinterpret_cast<float*>(p), p += C;
                o.g_lp = reinterpret_cast<float*>(p), p += C * K;
                o.g_rest = reinterpret_cast<float*>(p), p += C;
                o.force = p, p += kLayers * C * 8;
                o.experts = p;
                return o;
            };
            sio = carve(ms->host), sio_dev = carve(ms->dev);
            std::memset(sio.force, 0xFF, kLayers * C * 8 * 4);   // free routing
        }
        auto m9 = arena->mapped(sizeof(RingControl), "mapped: prompt control");
        if (!m9) return std::unexpected(m9.error());
        rctl = static_cast<RingControl*>(m9->host), rctl_dev = static_cast<RingControl*>(m9->dev);
        std::memset(rctl, 0, sizeof(RingControl));
        // the slots' prompt ids outside the script groups they scan
        const size_t xb = static_cast<size_t>(S) * (kern::kDraftExtra + 1) * 4;
        auto mx = arena->mapped(xb, "mapped: drafter prompt ids");
        if (!mx) return std::unexpected(mx.error());
        extra_host = static_cast<int32_t*>(mx->host), extra_dev = static_cast<int32_t*>(mx->dev);
        std::memset(extra_host, 0, xb);
    }
    return {};
}

// Weight pointers and the kernels' layer descriptors.
Result<void> Core::Impl::describe_layers() {
    const model::TextConfig& c = w->plan().config;
    if (c.layers != kLayers || c.hidden != kH || c.vocab != kVocab) return fail("unexpected config sizes");
    kind = c.layer_kind;
    auto ptr = [&](const std::string& name, uint64_t bytes = 0) -> Result<const void*> {
        const load::WeightRef* r = w->find(name);
        if (!r || !r->ptr) return fail("tensor {} not loaded", name);
        if (bytes && r->info->bytes != bytes) return fail("tensor {} has {} bytes, expected {}", name, r->info->bytes, bytes);
        return static_cast<const void*>(r->ptr);
    };
#define GET(var, name, bytes)                         \
    const void* var;                                  \
    {                                                 \
        auto p_ = ptr(name, bytes);                   \
        if (!p_) return std::unexpected(p_.error());  \
        var = *p_;                                    \
    }
    auto u16 = [](const void* p) { return static_cast<const uint16_t*>(p); };
    auto hcmod = [&](const std::string& base, bool inject, hc::Module* m) -> Result<void> {
        GET(norm, base + ".hc_norm.weight", kW * 2);
        GET(down, base + ".input_mix_weight_down.weight", 256ull * kW * 2);
        GET(up, base + ".input_mix_weight_up.weight", 256ull * kW * 2);
        m->norm = u16(norm), m->down = u16(down), m->up = u16(up), m->inject = nullptr;
        fam_bytes[0] += kW * 2 + 2.0 * 256 * kW * 2;
        if (inject) {
            GET(inj, base + ".block_inject_weight.weight", 4ull * kW * 2);
            m->inject = u16(inj);
            fam_bytes[0] += 4.0 * kW * 2;
        }
        return {};
    };
    std::fill(std::begin(fam_bytes), std::end(fam_bytes), 0.0);
    for (int l = 0; l < kLayers; ++l) {
        FP4_TRY(hcmod(lname(l, "attn_hyper_connection"), true, &hc_attn[l]));
        FP4_TRY(hcmod(lname(l, "mlp_hyper_connection"), true, &hc_mlp[l]));
    }
    FP4_TRY(hcmod("model.language_model.hyper_connection_mixer", false, &hc_mixer));

    int ng = 0, nq = 0;
    gdn.clear(), qsa.clear();
    for (int l = 0; l < kLayers; ++l) {
        if (kind[l] == model::LayerKind::gdn) {
            gdn_index[l] = ng++;
            GdnLayer g;
            GET(pa, lname(l, "linear_attn.in_proj_a.weight"), 32ull * kH * 2);
            GET(pb, lname(l, "linear_attn.in_proj_b.weight"), 32ull * kH * 2);
            GET(pqkv, lname(l, "linear_attn.in_proj_qkv.weight"), 1ull * gdn::kQkv * kH * 2);
            GET(pz, lname(l, "linear_attn.in_proj_z.weight"), 1ull * gdn::kValue * kH * 2);
            GET(po, lname(l, "linear_attn.out_proj.weight"), 1ull * kH * gdn::kValue * 2);
            GET(pconv, lname(l, "linear_attn.conv1d.weight"), 8192ull * 4 * 2);
            GET(palog, lname(l, "linear_attn.A_log"), 64);
            GET(pdt, lname(l, "linear_attn.dt_bias"), 64);
            GET(pnorm, lname(l, "linear_attn.norm.weight"), 256);
            const auto* ba = static_cast<const uint8_t*>(pa);
            // [a; b; qkv; z] stored back to back: one canonical product of 12,352 rows (its own K-plan)
            g.fused = static_cast<const uint8_t*>(pb) == ba + 32 * kH * 2 &&
                      static_cast<const uint8_t*>(pqkv) == ba + 64 * kH * 2 &&
                      static_cast<const uint8_t*>(pz) == ba + (64ull + gdn::kQkv) * kH * 2;
            g.in = bf16_matrix(pa, kGdnProj, kH);
            g.a = bf16_matrix(pa, 32, kH);
            g.b = bf16_matrix(pb, 32, kH);
            g.qkv = bf16_matrix(pqkv, gdn::kQkv, kH);
            g.z = bf16_matrix(pz, gdn::kValue, kH);
            g.out = bf16_matrix(po, kH, gdn::kValue);
            gdn::Layer& L = g.L;
            L.w = {u16(pconv), u16(palog), u16(pdt), u16(pnorm)};
            L.m = proj + kOffM, L.ld_m = kGdnProj;
            L.z = proj + kOffZ, L.ld_z = kGdnProj;
            L.b = proj + kOffB, L.ld_b = kGdnProj;
            L.a = proj + kOffA, L.ld_a = kGdnProj;
            L.state_base = gdn_state + static_cast<size_t>(gdn_index[l]) * gfl;
            L.state_stride = 30 * gfl;
            L.s16 = gdn16;
            L.stage = stage + static_cast<size_t>(gdn_index[l]) * rows_max * gdn::kRowFloats;
            L.stage_b = L.stage + static_cast<size_t>(30) * rows_max * gdn::kRowFloats;
            if (gdn_log) {   // slot-major as the states: [slot][layer][row]
                L.log = gdn_logs + static_cast<size_t>(gdn_index[l]) * gdn_log * gdn::kLogFloats;
                L.log_stride = static_cast<size_t>(30) * gdn_log * gdn::kLogFloats;
            }
            L.qs = qs;
            L.out = r, L.ld_out = gdn::kValue;
            L.o_debug = nullptr;
            L.slots = ctl_gpu->gslot;
            L.max_slots = ws;
            if (chunk_cap) {   // the chunk form: one sequence, in place, no staging
                gdn::Layer& C = g.Lc;
                C = L;
                C.m = cproj + kOffM, C.z = cproj + kOffZ, C.b = cproj + kOffB, C.a = cproj + kOffA;
                C.stage = nullptr, C.qs = nullptr, C.out = nullptr;
                C.out16 = cx16, C.ld_out16 = gdn::kValue;
                C.slots = cctl_gpu->gslot, C.max_slots = 1;
                C.snap = stage_snap ? stage_snap + static_cast<size_t>(gdn_index[l]) * gfl : nullptr;
            }
            g.Lf = L;
            g.Lf.slots = fctl_gpu->gslot, g.Lf.max_slots = opt.slots;
            gdn.push_back(g);
            fam_bytes[1] += (double)kGdnProj * kH * 2 + (double)kH * gdn::kValue * 2 + 8192.0 * 8 + 64 + 64 + 256 +
                            2.0 * (gfl * 4);
        } else {
            qsa_index[l] = nq++;
            QsaLayer a;
            GET(pq, lname(l, "self_attn.q_proj.weight"), 1ull * qsa::kQg * kH * 2);
            GET(pk, lname(l, "self_attn.k_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pv, lname(l, "self_attn.v_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pik, lname(l, "self_attn.indexer.index_qk_proj.weight"), 1ull * qsa::kIk * kH * 2);
            GET(po, lname(l, "self_attn.o_proj.weight"), 1ull * kH * qsa::kOut * 2);
            GET(nq_, lname(l, "self_attn.q_norm.weight"), 512);
            GET(nk_, lname(l, "self_attn.k_norm.weight"), 512);
            GET(niq, lname(l, "self_attn.indexer.q_layernorm.weight"), 256);
            GET(nik, lname(l, "self_attn.indexer.k_layernorm.weight"), 256);
            a.q = bf16_matrix(pq, qsa::kQg, kH);
            a.k = bf16_matrix(pk, qsa::kKv, kH);
            a.v = bf16_matrix(pv, qsa::kKv, kH);
            a.ik = bf16_matrix(pik, qsa::kIk, kH);
            a.o = bf16_matrix(po, kH, qsa::kOut);
            qsa::Layer& L = a.L;
            L.layer = qsa_index[l];
            L.budget = qsa::kBudget;
            L.w = {u16(nq_), u16(nk_), u16(niq), u16(nik)};
            L.q = q, L.ld_q = qsa::kQg;
            L.k = k, L.ld_k = qsa::kKv;
            L.v = v, L.ld_v = qsa::kKv;
            L.ik = ik, L.ld_ik = qsa::kIk;
            L.pool = kv_pool, L.pages = pages_dev, L.ld_pages = ld_pages;
            L.tail = tail;
            L.qn = qn, L.iq = iq, L.scores = scores, L.ld_scores = ld_scores, L.sel = sel, L.hist = hist;
            L.part_o = part_o, L.part_ml = part_ml;
            L.rwin = rwin + static_cast<size_t>(qsa_index[l]) * qsa::scratch_rwin(rows_max);
            L.out = u, L.ld_out = qsa::kOut;
            L.slots = ctl_gpu->qslot, L.max_slots = std::min(kQsaSlots, ws + leaf_cap);
            L.leaf_kv = leaf_kv + static_cast<size_t>(qsa_index[l]) * qsa::kLeafKvBytes;
            L.kv8 = kv8, L.kvq = kvq;
            L.ikey16 = ikey16, L.ikey16_leaf = kv_pages;   // nullptr unless Key16 (the chunk form below writes the copy too)
            if (chunk_cap) {   // the chunk form (qsa::prompt): its own scratch for chunk_cap rows
                qsa::Layer& C = a.Lc;
                C = L;
                C.q = cproj + kCq, C.ld_q = kGdnProj;
                C.k = cproj + kCk, C.ld_k = kGdnProj;
                C.v = cproj + kCv, C.ld_v = kGdnProj;
                C.ik = cproj + kCik, C.ld_ik = kGdnProj;
                C.qn = cqn, C.iq = ciq, C.scores = nullptr, C.sel = csel, C.hist = chist, C.kg16 = ckg16;
                C.lists = reinterpret_cast<uint32_t*>(cproj + kCk), C.ld_lists = kGdnProj;
                C.part_o = nullptr, C.part_ml = nullptr;
                C.rwin = crwin + static_cast<size_t>(qsa_index[l]) * qsa::scratch_rwin(chunk_cap);
                C.out = nullptr, C.out16 = cx16, C.ld_out16 = qsa::kOut;
                C.slots = cctl_gpu->qslot, C.max_slots = 1;
                C.leaf_kv = nullptr;
                // images: the rows' (t, h, w) from the chunk control when pos3_on (windows: none, pos + delta)
                C.pos3 = &cctl_gpu->pos3[0][0], C.pos3_on = &cctl_gpu->pos3_on;
            }
            qsa.push_back(a);
            fam_bytes[2] += ((double)qsa::kQg + 2 * qsa::kKv + qsa::kIk) * kH * 2 + (double)kH * qsa::kOut * 2 + 1536;
        }
        // MoE (codes and scales get their moe layout in relayout())
        GET(prouter, lname(l, "mlp.gate.weight"), 256ull * kH * 2);
        GET(pgate, lname(l, "mlp.shared_expert_gate.weight"), 1ull * kH * 2);
        GET(psg, lname(l, "mlp.shared_expert.gate_proj.weight"), 512ull * kH * 2);
        GET(psu, lname(l, "mlp.shared_expert.up_proj.weight"), 512ull * kH * 2);
        GET(psd, lname(l, "mlp.shared_expert.down_proj.weight"), 1ull * kH * 512 * 2);
        if (static_cast<const uint8_t*>(psu) != static_cast<const uint8_t*>(psg) + 512ull * kH * 2)
            return fail("layer {}: shared expert gate_proj and up_proj are not stored back to back", l);
        const load::ExpertLayer ex = w->experts(l);
        kern::MoeLayer& M = moe[l];
        M.router = prouter, M.gate_vec = pgate, M.sh_gu = psg, M.sh_down = psd;
        M.gu_codes = ex.codes, M.gu_scales = ex.scales;
        M.dn_codes = ex.codes + kern::kMoeGuCodeBytes * kern::kMoeExperts;
        M.dn_scales = ex.scales + kern::kMoeGuScaleBytes * kern::kMoeExperts;
        M.gu_scale2 = ex.scale2;                                  // rewritten as [gu 256 | dn 256 | dn_len 256]
        M.dn_scale2 = ex.scale2 + kern::kMoeExperts;
        M.dn_len = ex.scale2 + 2 * kern::kMoeExperts;
        M.force = nullptr;
        // k4x2's units (prompt_k4x2): the input_scale of gate/up and of down, one value per layer (checked)
        if (ex.input_scale_host.size() >= 3ull * kern::kMoeExperts) {
            M.sx = ex.input_scale_host[0], M.sh = ex.input_scale_host[2];
            for (int e = 0; e < kern::kMoeExperts && k4x2; ++e)
                if (ex.input_scale_host[3 * e] != M.sx || ex.input_scale_host[3 * e + 1] != M.sx ||
                    ex.input_scale_host[3 * e + 2] != M.sh)
                    return fail("prompt_k4x2: layer {} expert {}: input_scale not one value per layer", l, e);
        }
        if (k4x2 && !(M.sx > 0.f && M.sh > 0.f)) return fail("prompt_k4x2: layer {}: no expert input_scale", l);
        fam_bytes[3] += (256.0 + 1 + 1024 + 2048.0 * 512 / 2048) * kH * 2 + 8.0 * kExpertBytes;
    }
    // PLE (layer c.ple_layer)
    {
        const int l = c.ple_layer;
        GET(pk, lname(l, "ple.key_proj.weight"), 8192ull * kH * 2);
        GET(pv, lname(l, "ple.value_proj.weight"), 1ull * kH * kH * 2);
        GET(pnk, lname(l, "ple.norm_key.weight"), kW * 2);
        GET(pnq, lname(l, "ple.norm_query.weight"), kW * 2);
        GET(pnc, lname(l, "ple.norm_conv.weight"), kW * 2);
        GET(pconv, lname(l, "ple.conv1d.weight"), 8192ull * 4 * 2);
        ple_key = bf16_matrix(pk, kW, kH);
        ple_value = bf16_matrix(pv, kH, kH);
        ple::Consts cs{};
        auto host = [&](const std::string& name, void* dst, size_t bytes) -> Result<void> {
            const load::WeightRef* r = w->find(name);
            if (!r || !r->host || r->info->bytes != bytes) return fail("constant {} not available on the host", name);
            std::memcpy(dst, r->host, bytes);
            return {};
        };
        FP4_TRY(host(lname(l, "ple.ple_embedding.layer_multipliers"), cs.m, 24));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_heads_vocab_sizes"), cs.P, 128));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_heads_offsets"), cs.O, 128));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_embedding.weight_scale"), &cs.scale, 4));
        const load::Region& tbl = w->plan().regions[w->plan().ngram_region];
        if (opt.ngram_ssd) {
            auto ngo = NgramSsd::open(w->plan().main, w->plan().config, cs, opt.ngram_cache_mib);
            if (!ngo) return std::unexpected(ngo.error());
            ngram = std::move(*ngo);
            auto sw = arena->mapped(static_cast<size_t>(kRows) * ple::kHeads * ple::kRowBytes, "mapped: n-gram staging (windows)");
            if (!sw) return std::unexpected(sw.error());
            stage_w = static_cast<uint8_t*>(sw->host), stage_w_dev = static_cast<const uint8_t*>(sw->dev);
            std::memset(stage_w, 0, static_cast<size_t>(kRows) * ple::kHeads * ple::kRowBytes);
            if (opt.verbose)
                log_detail(std::format("n-gram table on the SSD: {} MiB page cache, {:.1f} GiB not pinned", opt.ngram_cache_mib,
                                       ple::kTableRows * ple::kRowBytes / kGiB));
        } else if (tbl.bytes != ple::kTableRows * ngram_row()) {
            return fail("n-gram table has {} bytes", tbl.bytes);
        } else {
            ngram_host = static_cast<const uint8_t*>(tbl.host);
        }
        if (chunk_cap > 0 && (ngram || ngram_host)) {
            const size_t bytes = static_cast<size_t>(chunk_cap) * ple::kHeads * ngram_row();
            auto sc = arena->mapped(bytes, "mapped: n-gram staging (prompt)");
            if (!sc) return std::unexpected(sc.error());
            stage_c = static_cast<uint8_t*>(sc->host), stage_c_dev = static_cast<const uint8_t*>(sc->dev);
            std::memset(stage_c, 0, bytes);
        }
        if (opt.ngram_bits < 8) {   // the values of its codes, from the checkpoint's own weight_scale
            std::vector<uint16_t> values(size_t{256} << opt.ngram_bits);
            load::ngram_code_values(opt.ngram_bits, cs.scale, values.data());
            void* dst = w->plan().regions[w->plan().ngram_values].ptr;
            FP4_CUDA(cudaMemcpyAsync(dst, values.data(), values.size() * 2, cudaMemcpyHostToDevice, stream.get()));
            FP4_CUDA(cudaStreamSynchronize(stream.get()));   // values ends here
            ple_gather.values = static_cast<const uint16_t*>(dst);
            ple_gather.bits = opt.ngram_bits;
        }
        ple_gather.table = static_cast<const uint8_t*>(tbl.ptr);
        ple_gather.c = cs;
        ple_gather.rows = ctl_gpu->prow;
        ple_gather.nrows = &ctl_gpu->nrows;
        ple_gather.e = ple_e;
        ple_gather.g = nullptr;
        ple::Mix& m = ple_mix;
        m.w = {u16(pnk), u16(pnq), u16(pnc), u16(pconv)};
        m.rows = ctl_gpu->prow;
        m.nrows = &ctl_gpu->nrows;
        m.R = R;
        m.y = Y;
        m.w_in = Wv;
        m.K = ple_K;
        m.V = ple_V;
        m.ring = ring;
        m.ring_rows = ring_rows;
        m.work = ple_work;
        fam_bytes[4] = (8192.0 + 2048) * kH * 2 + 3.0 * kW * 2 + 8192.0 * 8 + 16 * 128;
    }
    GET(phead, "lm_head.weight", 1ull * kVocab * kH * 2);
    lm_head = phead;
    fam_bytes[5] = (double)kVocab * kH * 2;
    fam_bytes[6] = drafter ? 2048.0 * 10240 * 2 + 5.0 * 2 * 256 * 2048 * 2 : 0;   // ring commit: fc, k, v
    GET(pemb, "model.language_model.embed_tokens.weight", 1ull * kVocab * kH * 2);
    embed = u16(pemb);
#undef GET
    if (drafter) {   // DFlash 2 as shipped
        kern::DraftWeights dw{};
        Result<void> err{};
        auto D = [&](const std::string& name) -> const uint16_t* {
            const load::WeightRef* r = w->find_drafter(name);
            if (!r || !r->ptr) {
                if (err) err = fail("drafter tensor {} not loaded", name);
                return nullptr;
            }
            return static_cast<const uint16_t*>(r->ptr);
        };
        dw.fc = D("fc.weight");
        dw.hidden_norm = D("hidden_norm.weight");
        for (int l = 0; l < kern::kDraftLayers; ++l) {
            const std::string p = std::format("layers.{}.", l);
            kern::DraftLayerWeights& y = dw.layer[l];
            y.input_norm = D(p + "input_layernorm.weight");
            y.attn_conv_base = D(p + "attention_conv.base_kernel");
            y.attn_conv_proj = D(p + "attention_conv.kernel_projection.weight");
            y.q_proj = D(p + "self_attn.q_proj.weight");
            y.k_proj = D(p + "self_attn.k_proj.weight");
            y.v_proj = D(p + "self_attn.v_proj.weight");
            y.q_norm = D(p + "self_attn.q_norm.weight");
            y.k_norm = D(p + "self_attn.k_norm.weight");
            y.o_proj = D(p + "self_attn.o_proj.weight");
            y.post_norm = D(p + "post_attention_layernorm.weight");
            y.mlp_conv_base = D(p + "mlp_conv.base_kernel");
            y.mlp_conv_proj = D(p + "mlp_conv.kernel_projection.weight");
            y.gate_proj = D(p + "mlp.gate_proj.weight");
            y.up_proj = D(p + "mlp.up_proj.weight");
            y.down_proj = D(p + "mlp.down_proj.weight");
        }
        dw.norm = D("norm.weight");
        dw.hidden_proj = D("candidate_selector.hidden_projection.weight");
        dw.pred_codebook = D("candidate_selector.predecessor_codebook");
        dw.succ_codebook = D("candidate_selector.successor_codebook");
        dw.embed = embed;
        dw.lm_head = static_cast<const uint16_t*>(lm_head);
        if (!err) return err;
        dmodel = kern::draft_model(dw);
        dmodel.scratch_slots = kDraftTier[draft_tiers - 1];
        // The fast drafter (screened head, NVFP4 matrices, tensor-core attention): drafts only, never output tokens,
        // so only the share of accepted drafts judges it. Before any capture.
        const std::vector<int> order = draft_vocab_order();
        FP4_CUDA(kern::draft_screen_build(dmodel, draft_screen, stream.get(), kDraftVocab, order.data(),
                                          static_cast<int>(order.size())));
        if (dmodel.hot) {   // fill() chooses each slot's script groups: the host needs every id's
            std::vector<int> ids(static_cast<size_t>(dmodel.screen.M));
            FP4_CUDA(cudaMemcpy(ids.data(), dmodel.hot, ids.size() * 4, cudaMemcpyDeviceToHost));
            id_group.resize(kVocab), id_speaks.resize(kVocab);
            kern::draft_vocab_groups(dmodel, ids.data(), id_group.data(), id_speaks.data());
            dmodel.groups_on = ctl_gpu->dgroups;
            prompt_ids.resize(static_cast<size_t>(rings.count));
            if (extra_host) {
                dmodel.extra = extra_dev;
                dmodel.extra_n = extra_dev + static_cast<size_t>(rings.count) * kern::kDraftExtra;
            }
        }
        FP4_CUDA(kern::draft_compress(dmodel, draft_scratch, stream.get()));
    }
    if (ng != 30 || nq != qsa::kLayers) return fail("layer plan: {} GDN and {} attention layers", ng, nq);
    return {};
}

// The routed experts and the shared expert into the forms kern/moe reads (one copy, in place). The KV pool is
// the scratch: nothing lives there before the first request.
Result<void> Core::Impl::relayout() {
    const auto t = Clock::now();
    const int E = kern::kMoeExperts;
    if (kv_vm && !scratch_fits(433.0 * 1024 * 1024))   // on demand: memory under the scratch's pages
        return fail("the expert re-layout's 433 MiB of the KV pool{}", kv_why());
    std::vector<float> s2(2ull * E);
    for (int l = 0; l < kLayers; ++l) {
        const load::ExpertLayer ex = w->experts(l);
        if (ex.code_stride != 1572864 || ex.scale_stride != 196608 || ex.down_codes != kern::kMoeGuCodeBytes ||
            ex.down_scales != kern::kMoeGuScaleBytes)
            return fail("layer {}: unexpected expert layout of the loader", l);
        FP4_CUDA(relayout_experts(const_cast<uint8_t*>(ex.codes), const_cast<uint8_t*>(ex.scales), E, kv_pool,
                                  stream.get()));
        if (sc5) FP4_TRY(sc5_layer(l, ex));
        // weight_scale_2 [e][gate, up, down] -> [gate 256 | down 256], and the lengths of the longest down rows (MoeLayer::dn_len)
        // where up's were; gate == up is what moe assumes
        for (int e = 0; e < E; ++e) {
            const float g = ex.scale2_host[3 * e], up = ex.scale2_host[3 * e + 1], dn = ex.scale2_host[3 * e + 2];
            if (g != up) return fail("layer {} expert {}: gate and up weight_scale_2 differ ({} vs {})", l, e, g, up);
            s2[e] = g, s2[E + e] = dn;
        }
        FP4_CUDA(cudaMemcpyAsync(const_cast<float*>(ex.scale2), s2.data(), s2.size() * 4, cudaMemcpyHostToDevice, stream.get()));
        FP4_CUDA(kern::moe_down_lengths(moe[l], const_cast<float*>(moe[l].dn_len), stream.get()));
        FP4_CUDA(cudaStreamSynchronize(stream.get()));   // s2 is reused, the scratch too
        FP4_CUDA(interleave_shared(static_cast<uint16_t*>(const_cast<void*>(moe[l].sh_gu)), kv_pool, stream.get()));
    }
    FP4_TRY(stream.sync());
    relayout_s = seconds_since(t);
    return {};
}

// Layer l's routed expert scales (gate+up then down, NVFP4 fragment order, as relayout_experts left them) re-coded in
// their own place as sc5 codes (kern/prod/sc5.h): the coded tiles, then the escaped tiles' E4M3 bytes. The encoder
// writes into the KV pool (scratch, as relayout's), the result is copied back over the E4M3 bytes (one copy of every
// weight) and decoded again by the kernels' own device code against the loaded bytes: a layer whose codes do not
// give every byte back keeps its E4M3 scales (and the report says so). The bytes freed stay unused in the region.
Result<void> Core::Impl::sc5_layer(int l, const load::ExpertLayer& ex) {
    constexpr size_t E = kern::kMoeExperts;
    constexpr size_t gu_raw = kern::kMoeGuScaleBytes * E, dn_raw = kern::kMoeDnScaleBytes * E, raw = gu_raw + dn_raw;
    constexpr size_t gu_c = kern::kMoeGuSc5Bytes * E, coded = gu_c + kern::kMoeDnSc5Bytes * E;
    constexpr int gu_tiles = 64 * static_cast<int>(E), dn_tiles = 128 * static_cast<int>(E);
    // scratch: the E4M3 bytes, the codes, the escape tables at their largest (every tile), the encoder's work words
    const size_t need = raw + coded + raw + (static_cast<size_t>(dn_tiles) + 4) * 4;
    if (!scratch_fits(static_cast<double>(need))) {
        sc5_note = std::format("off: the KV pool ({:.0f} MB) is smaller than the {:.0f} MB the encoder needs as scratch{}",
                               static_cast<double>(kv_pages) * page_b / 1e6, need / 1e6, kv_why());
        sc5 = false;
        return {};
    }
    uint8_t* Ss = const_cast<uint8_t*>(ex.scales);
    uint8_t* K3s = kv_pool;
    uint8_t* Cs = K3s + raw;
    uint8_t* Og = Cs + coded;
    uint8_t* Od = Og + gu_raw;
    int* work = reinterpret_cast<int*>(Od + dn_raw);
    int* cnt = work + dn_tiles;   // escaped gate+up tiles, escaped down tiles, words that do not decode
    cudaStream_t st = stream.get();
    FP4_CUDA(cudaMemcpyAsync(K3s, Ss, raw, cudaMemcpyDeviceToDevice, st));
    FP4_CUDA(cudaMemsetAsync(cnt, 0, 4 * sizeof(int), st));
    FP4_CUDA(kern::sc5_encode(K3s, kern::kMoeHidden, gu_tiles, Cs, Og, work, cnt, st));
    FP4_CUDA(kern::sc5_encode(K3s + gu_raw, kern::kMoeInner, dn_tiles, Cs + gu_c, Od, work, cnt + 1, st));
    int h[3] = {0, 0, 0};
    FP4_CUDA(cudaMemcpyAsync(h, cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost, st));
    FP4_CUDA(cudaStreamSynchronize(st));
    const size_t og = static_cast<size_t>(h[0]) * kern::kMoeHidden, od = static_cast<size_t>(h[1]) * kern::kMoeInner;
    if (coded + og + od > raw) {   // cannot happen with these checkpoints (a few % of the tiles escape)
        sc5_note += std::format(" layer {} keeps its E4M3 scales ({} of {} gate+up tiles escape);", l, h[0], gu_tiles);
        return {};
    }
    FP4_CUDA(cudaMemcpyAsync(Ss, Cs, coded, cudaMemcpyDeviceToDevice, st));
    FP4_CUDA(cudaMemcpyAsync(Ss + coded, Og, og, cudaMemcpyDeviceToDevice, st));
    FP4_CUDA(cudaMemcpyAsync(Ss + coded + og, Od, od, cudaMemcpyDeviceToDevice, st));
    FP4_CUDA(kern::sc5_verify(Ss, Ss + coded, K3s, kern::kMoeHidden, gu_tiles, cnt + 2, st));
    FP4_CUDA(kern::sc5_verify(Ss + gu_c, Ss + coded + og, K3s + gu_raw, kern::kMoeInner, dn_tiles, cnt + 2, st));
    FP4_CUDA(cudaMemcpyAsync(h + 2, cnt + 2, sizeof(int), cudaMemcpyDeviceToHost, st));
    FP4_CUDA(cudaStreamSynchronize(st));
    if (h[2] != 0) {   // a bug: the E4M3 bytes back, the layer stays as loaded
        FP4_CUDA(cudaMemcpyAsync(Ss, K3s, raw, cudaMemcpyDeviceToDevice, st));
        FP4_CUDA(cudaStreamSynchronize(st));
        sc5_note += std::format(" layer {} keeps its E4M3 scales ({} scale words did not decode: a bug);", l, h[2]);
        return {};
    }
    kern::MoeLayer& M = moe[l];
    M.sc5 = 1;
    M.gu_scales = Ss, M.dn_scales = Ss + gu_c, M.gu_ovf = Ss + coded, M.dn_ovf = Ss + coded + og;
    ++sc5_layers;
    sc5_raw += raw, sc5_coded += coded + og + od, sc5_esc_gu += static_cast<size_t>(h[0]), sc5_esc_dn += static_cast<size_t>(h[1]);
    return {};
}

namespace {

// Host E4M3 / E2M1 of the dense_w4 side file's RTN rows (the GDN in_proj_a / _b rows it does not hold): the same rule
// as draft.cu's quantiser (screen_scale without search, e2m1_code).
float e4m3_host(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(static_cast<float>(m), -9);
    return b & 0x80 ? -v : v;
}
int e4m3_rn_host(float x) {   // x >= 0: the nearest E4M3 byte (ties to the even byte), saturating at 448
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7E;
    int best = 0;
    float bd = INFINITY;
    for (int b = 0; b <= 0x7E; ++b) {
        const float d = std::fabs(e4m3_host(b) - x);
        if (d < bd || (d == bd && !(b & 1))) bd = d, best = b;
    }
    return best;
}
uint32_t e2m1_host(float x) {
    const float a = std::fabs(x);
    const uint32_t m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
    return (x < 0.f && m ? 8u : 0u) | m;
}

#ifdef _WIN32
// SHA-256 of a file (Windows CNG), lower-case hex; empty on failure.
std::string sha256_file(const std::filesystem::path& p) {
    std::FILE* f = _wfopen(p.c_str(), L"rb");
    if (!f) return {};
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    std::string hex;
    if (BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0)) &&
        BCRYPT_SUCCESS(BCryptCreateHash(alg, &h, nullptr, 0, nullptr, 0, 0))) {
        std::vector<uint8_t> buf(16u << 20);
        bool ok = true;
        for (size_t n; ok && (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;)
            ok = BCRYPT_SUCCESS(BCryptHashData(h, buf.data(), static_cast<ULONG>(n), 0));
        uint8_t d[32];
        if (ok && BCRYPT_SUCCESS(BCryptFinishHash(h, d, 32, 0)))
            for (uint8_t b : d) hex += std::format("{:02x}", b);
    }
    if (h) BCryptDestroyHash(h);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    std::fclose(f);
    return hex;
}
#else
// SHA-256 of a file (our own, on the Arm SHA2 instructions: sha256_linux.h), lower-case hex; empty on failure.
std::string sha256_file(const std::filesystem::path& p) { return sha256_file_hex(p); }
#endif

}  // namespace

// dense_w4 side file: a safetensors file with calibrated NVFP4 values of the dense matrices (GPTQ; names of the BF16
// tensors they replace: <name>.weight U8 [N][K/2] (low nibble = even column), .weight_scale E4M3 [N][K/16],
// .weight_scale_2 F32), CoreOptions::w4_file. Checked by SHA-256 (QWEN4_W4_SHA256, default any of kW4Known). A missing
// or unreadable file or a wrong checksum turns dense_w4 OFF (K8 as without it, a WARNING line in the start log): the
// server never runs matrices rounded to nearest (RTN) without a side file. In a checked file a matrix it lacks is made
// by RTN.
// QWEN4_W4_SKIP=<type>[@a[-b]],...: those matrices stay K8 under dense_w4; unset: kW4DefaultSkip; `none`: nothing.
// Types gdn_in (the fused in_proj), gdn_out, attn_q, attn_k, attn_o, shared (gate+up and down); and attn_v, attn_ik
// (the index q/k projection), attn_o of layers 11, 15, 19: those stay BF16; a..b model layers (0..39), every layer of
// the type without them. Calls with an unknown type are refused by w4_open.
static bool w4_skip_parse(std::string_view s, std::string_view type, int layer, std::string* bad) {
    static constexpr std::string_view kTypes[] = {"gdn_in", "gdn_out", "attn_q", "attn_k", "attn_o",
                                                  "attn_v", "attn_ik", "shared"};
    bool hit = false;
    for (size_t a0 = 0; a0 < s.size();) {
        size_t a1 = s.find(',', a0);
        if (a1 == std::string_view::npos) a1 = s.size();
        std::string_view tok = s.substr(a0, a1 - a0);
        a0 = a1 + 1;
        if (tok.empty()) continue;
        int lo = 0, hi = 1 << 20;
        if (const size_t at = tok.find('@'); at != std::string_view::npos) {
            const std::string r(tok.substr(at + 1));
            lo = hi = std::atoi(r.c_str());
            if (const size_t d = r.find('-'); d != std::string::npos) hi = std::atoi(r.c_str() + d + 1);
            tok = tok.substr(0, at);
        }
        if (bad && std::find(std::begin(kTypes), std::end(kTypes), tok) == std::end(kTypes)) *bad = std::string(tok);
        if (tok == type && layer >= lo && layer <= hi) hit = true;
    }
    return hit;
}

bool Core::Impl::w4_skip(std::string_view type, int layer) const {
    return w4 && !w4_skip_list.empty() && w4_skip_parse(w4_skip_list, type, layer, nullptr);
}

std::string Core::Impl::w4_skip_note() const {
    if (!w4 || w4_skip_list.empty()) return {};
    return std::format("; {}{}: {} matrices stay K8 (BF16 ones stay BF16)", w4_skip_env ? "QWEN4_W4_SKIP=" : "skip ",
                       w4_skip_list, w4_kept) + (w4_skip_env ? "" : " (default)");
}

// At open, before the layout (so a refused file leaves exactly the form without dense_w4, X16h included): the skip
// list, then the side file. dense_w4 runs only with a checked file: a missing one switches it off here, a wrong one
// (w4_check, after the arena) makes Core::open start again with it switched off here.
Result<void> Core::Impl::w4_open() {
    if (!w4) return {};
    if (opt.w4_off) {   // --no-w4: off on purpose, so no file is looked for and nothing is wrong
        w4 = false;
        stage2g &= ~kStageDenseW4;
        w4_note = "dense_w4: off (--no-w4): the side file is not read, the dense matrices stay K8 / BF16\n";
        return {};
    }
    const char* sk = std::getenv("QWEN4_W4_SKIP");
    w4_skip_env = sk != nullptr;
    w4_skip_list = !sk ? kW4DefaultSkip : std::string_view(sk) == "none" ? "" : sk;
    if (!w4_skip_list.empty()) {
        std::string bad;
        w4_skip_parse(w4_skip_list, "", -1, &bad);
        if (!bad.empty()) return fail("QWEN4_W4_SKIP: {} (none, or gdn_in, gdn_out, attn_q, attn_k, attn_o, attn_v, attn_ik, shared, each [@a[-b]])", bad);
    }
    const std::filesystem::path p(opt.w4_file);
    auto off = [&](const std::string& why) -> Result<void> {
        w4 = false;
        stage2g &= ~kStageDenseW4;
        w4_index.reset();
        if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
        w4_note = std::format("dense_w4: off: {}: the dense matrices stay K8 / BF16\n", why);
        // a plan comes before every start and says it in its own fields
        if (!plan_only)
            log_warning("the dense layers run without their 4-bit side file: {}. Writing is about 13-20 % slower and long "
                        "prompts are read more slowly. --w4-file names the file, --no-w4 starts without it on purpose", why);
        return {};
    };
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return off(std::format("side file {} not found", p.string()));
    if (plan_only) return {};   // Core::plan: the sizes do not depend on the hash, and hashing takes seconds
    if (!w4_refused.empty()) return off(w4_refused);   // Core::open's second start: w4_check refused the file
    // The hash beside the plan, the pinning and the load; w4_check takes it. On Linux the thread would otherwise share
    // the pinned launch thread's one core (gpu::unpin_helper_thread).
    const auto t = Clock::now();
    w4_hash = std::jthread([this, p, t] {
        gpu::unpin_helper_thread();
        w4_hash_got = sha256_file(p);
        w4_hash_s = seconds_since(t);
    });
    return {};
}

// After the load: the side file's checksum from w4_open's thread (waited for if it is not done yet), then its index and
// the file itself. Nothing before reads the file. A refused file fails this start with w4_late set; Core::open then
// starts again with the file refused.
Result<void> Core::Impl::w4_check() {
    if (!w4_hash.joinable()) return {};   // dense_w4 off, or the second start
    const auto t = Clock::now();
    w4_hash.join();
    const double waited = seconds_since(t);
    const std::filesystem::path p(opt.w4_file);
    const char* es = std::getenv("QWEN4_W4_SHA256");
    auto off = [&](std::string why) -> Result<void> {
        w4_index.reset();
        if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
        w4_late = std::move(why);
        return fail("dense_w4: {} (the start begins again without the side file)", w4_late);
    };
    const std::string& got = w4_hash_got;
    std::string what, want;
    if (es && *es) {
        want = es;
        if (got == want) what = "QWEN4_W4_SHA256";
    } else {
        for (const W4Known& known : kW4Known) {
            want += (want.empty() ? "" : " or ") + std::string(known.sha, 8) + "...";
            if (got == known.sha) what = known.what;
        }
    }
    if (what.empty())
        return off(std::format("side file {}: sha256 {} is not {}", p.string(), got.empty() ? "(unreadable)" : got, want));
    auto idx = model::TensorIndex::open(p.parent_path());
    if (!idx) return off(std::format("side file {}: {}", p.string(), idx.error().message));
    w4_index = std::make_unique<model::TensorIndex>(std::move(*idx));
#ifdef _MSC_VER
    w4_fp = _wfopen(p.c_str(), L"rb");
#else
    w4_fp = std::fopen(p.c_str(), "rb");
#endif
    if (!w4_fp) return off(std::format("side file {} cannot be opened", p.string()));
    w4_note = std::format("dense_w4: side file {} ({}, sha256 checked in {:.2f} s beside the start, waited {:.2f} s)\n",
                          p.string(), what, w4_hash_s, waited);
    return {};
}

// The matrix's rows from the side file: parts in row order, each a file tensor (all of one matrix sharing one
// weight_scale_2) or RTN rows (empty name: quantised here from the BF16 rows with the file's scale2; false if one of
// their blocks would saturate). Natural layout -> fragment order (prod_nvfp4_layout) -> over the BF16 bytes.
// false (with a line in w4_note): something does not fit, the caller makes the matrix by RTN.
Result<bool> Core::Impl::w4_side(const kern::ProdMatrix& m, const std::vector<W4Part>& parts, kern::ProdMatrix* out,
                                  bool gu8) {
    const int M = m.M, K = m.K;
    auto no = [&](const std::string& why) -> Result<bool> {
        w4_note += std::format("dense_w4: {}x{} ({}): {}: RTN\n", M, K, parts.empty() ? "" : parts.back().name, why);
        return false;
    };
    auto rd = [&](const model::TensorInfo* ti, void* dst) {
#ifdef _MSC_VER
        return _fseeki64(w4_fp, static_cast<long long>(ti->offset), SEEK_SET) == 0 &&
               std::fread(dst, 1, ti->bytes, w4_fp) == ti->bytes;
#else
        return fseeko(w4_fp, static_cast<off_t>(ti->offset), SEEK_SET) == 0 &&
               std::fread(dst, 1, ti->bytes, w4_fp) == ti->bytes;
#endif
    };
    FP4_TRY(stream.sync());   // earlier conversions run on the stream; the copies below are plain cudaMemcpy
    float s2 = 0.f;
    for (const W4Part& p : parts) {
        if (p.name.empty()) continue;
        const model::TensorInfo* t2 = w4_index->find(p.name + ".weight_scale_2");
        if (!t2 || t2->dtype != model::DType::f32 || t2->bytes != 4) return no("no weight_scale_2");
        float sv2 = 0.f;
        if (!rd(t2, &sv2)) return no("read error");
        if (s2 != 0.f && sv2 != s2) return no("weight_scale_2 differs between the parts");
        s2 = sv2;
    }
    if (!(s2 > 0.f)) return no("no file part");
    std::vector<uint8_t> codes(static_cast<size_t>(M) * K / 2), scales(static_cast<size_t>(M) * K / 16);
    std::vector<uint16_t> bf;
    int row = 0;
    for (const W4Part& p : parts) {
        uint8_t* c = codes.data() + static_cast<size_t>(row) * K / 2;
        uint8_t* sc = scales.data() + static_cast<size_t>(row) * K / 16;
        if (!p.name.empty()) {
            const model::TensorInfo* tw = w4_index->find(p.name + ".weight");
            const model::TensorInfo* ts = w4_index->find(p.name + ".weight_scale");
            if (!tw || tw->dtype != model::DType::u8 || tw->ndim != 2 || tw->shape[0] != p.rows || tw->shape[1] != K / 2)
                return no(std::format("{}.weight missing or not U8 [{}][{}]", p.name, p.rows, K / 2));
            if (!ts || ts->dtype != model::DType::f8_e4m3 || ts->ndim != 2 || ts->shape[0] != p.rows || ts->shape[1] != K / 16)
                return no(std::format("{}.weight_scale missing or not E4M3 [{}][{}]", p.name, p.rows, K / 16));
            if (!rd(tw, c) || !rd(ts, sc)) return no("read error");
        } else {   // RTN rows with the file's scale2 (the device rows are still BF16 here)
            bf.resize(static_cast<size_t>(p.rows) * K);
            FP4_CUDA(cudaMemcpy(bf.data(), static_cast<const uint16_t*>(m.w) + static_cast<size_t>(row) * K, bf.size() * 2,
                                cudaMemcpyDeviceToHost));
            for (int rr = 0; rr < p.rows; ++rr)
                for (int b = 0; b < K / 16; ++b) {
                    float x[16], a = 0.f;
                    for (int j = 0; j < 16; ++j) {
                        x[j] = std::bit_cast<float>(static_cast<uint32_t>(bf[static_cast<size_t>(rr) * K + 16 * b + j]) << 16);
                        a = std::max(a, std::fabs(x[j]));
                    }
                    const float want = a / 6.f / s2;
                    if (want > 448.f) return no(std::format("RTN rows would saturate (block amax {} > 6 x 448 x scale2)", a));
                    const int sb = e4m3_rn_host(want);
                    const float sv = e4m3_host(sb) * s2;
                    sc[static_cast<size_t>(rr) * K / 16 + b] = static_cast<uint8_t>(sb);
                    for (int j = 0; j < 16; j += 2) {
                        const uint32_t lo = sv > 0.f ? e2m1_host(x[j] / sv) : 0u, hi = sv > 0.f ? e2m1_host(x[j + 1] / sv) : 0u;
                        c[static_cast<size_t>(rr) * K / 2 + 8 * b + j / 2] = static_cast<uint8_t>(lo | hi << 4);
                    }
                }
        }
        row += p.rows;
    }
    if (row != M) return no(std::format("parts hold {} rows, not {}", row, M));
    if (gu8) {   // [gate; up] -> fused row 16 i + j = gate row 8 i + j, 16 i + 8 + j = up row 8 i + j (the device's order)
        if (parts.size() != 2 || parts[0].rows != M / 2 || parts[1].rows != M / 2 || M % 16) return no("not gate + up");
        const std::vector<uint8_t> c0 = codes, s0 = scales;
        const size_t cb = static_cast<size_t>(K) / 2, sb = static_cast<size_t>(K) / 16;
        for (int fr = 0; fr < M; ++fr) {
            const int src = (fr & 8) ? M / 2 + 8 * (fr >> 4) + (fr & 7) : 8 * (fr >> 4) + (fr & 7);
            std::memcpy(codes.data() + fr * cb, c0.data() + src * cb, cb);
            std::memcpy(scales.data() + fr * sb, s0.data() + src * sb, sb);
        }
    }
    std::vector<uint8_t> cf(codes.size()), sf(scales.size());
    kern::prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
    uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
    // On the engine's stream, then waited for: a plain cudaMemcpy runs on the legacy stream, which the engine's
    // non-blocking streams do not wait for, and from pageable memory it may return before its DMA has landed. It can
    // land so late that a second engine of the process reads whole prompts with BF16 bytes still in the scales of the
    // last matrix converted here (measured).
    FP4_CUDA(cudaMemcpyAsync(dst, cf.data(), cf.size(), cudaMemcpyHostToDevice, stream.get()));
    FP4_CUDA(cudaMemcpyAsync(dst + cf.size(), sf.data(), sf.size(), cudaMemcpyHostToDevice, stream.get()));
    FP4_TRY(stream.sync());
    *out = kern::ProdMatrix{kern::WFmt::nvfp4, M, K, kern::prod_chains(kern::WFmt::nvfp4, M, K), dst, dst + cf.size(), s2};
    return true;
}

// dense_w4 calibration (QWEN4_W4_HESS=<dir>, a debug switch, default off): one f32 H = X^T X per input of a dense_w4
// matrix (GDN in_proj input and out_proj input, attention q/k/v/index input and o_proj input, all 40 layers: 3.35 GB of
// device memory outside the arena; also the shared expert's input (gate+up, sh_in) and its hs (down,
// sh_down) in the layers whose shared expert is K8, 0..19), accumulated by the prompt chunk graphs (record_chunk,
// prompt and score alike) from the bf16 rows the products read. Needs the bf16 rows, so not with dense_w4 itself
// (calibrate on the server's set without it: the upstream values are the BF16 / K8 ones).
// QWEN4_W4_HESS_SET=<what>,... captures only those kinds (gdn_in, gdn_out, attn_in, attn_o, sh_in, sh_down).
// Core::hess_dump writes the matrices.
Result<void> Core::Impl::hess_init() {
    const char* e = std::getenv("QWEN4_W4_HESS");
    if (!e || !*e) return {};
    if (w4) return fail("QWEN4_W4_HESS: calibrate without dense_w4 (its rows are f16)");
    if (!chunk_cap) return fail("QWEN4_W4_HESS needs the prompt chunk path");
    hess_dir = e;
    const char* hs = std::getenv("QWEN4_W4_HESS_SET");
    const std::string set = hs && *hs ? std::string(",") + hs + "," : std::string();
    auto add = [&](int l, int which, int K, const char* w) {
        hess_at[l][which] = -1;
        if (!set.empty() && set.find(std::string(",") + w + ",") == std::string::npos) return;
        hess_at[l][which] = static_cast<int>(hess.size());
        hess.push_back({l, K, w, nullptr});
    };
    for (int l = 0; l < kLayers; ++l) {
        const bool g = kind[l] == model::LayerKind::gdn;
        add(l, 0, kH, g ? "gdn_in" : "attn_in");
        add(l, 1, g ? gdn::kValue : qsa::kOut, g ? "gdn_out" : "attn_o");
        hess_at[l][2] = hess_at[l][3] = -1;
        if (moe[l].sh_gu8.w) {   // the K8 shared expert (kStageShared): its inputs are the bf16 xb and hs
            add(l, 2, kH, "sh_in");
            add(l, 3, kern::kMoeInner, "sh_down");
        }
    }
    if (hess.empty()) return fail("QWEN4_W4_HESS_SET={} selects nothing", hs ? hs : "");
    size_t total = 0;
    for (Hess& h : hess) {
        const size_t b = static_cast<size_t>(h.K) * h.K * 4;
        FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&h.H), b));
        FP4_CUDA(cudaMemsetAsync(h.H, 0, b, stream.get()));
        total += b;
    }
    FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&hess_n), hess.size() * 8));
    FP4_CUDA(cudaMemsetAsync(hess_n, 0, hess.size() * 8, stream.get()));
    log_detail(std::format("QWEN4_W4_HESS: {} input Hessians, {:.2f} GB, dump to {}", hess.size(), total / 1e9, e));
    return {};
}

// dense_w4: one BF16 matrix -> NVFP4 in place (codes, then the E4M3 scales, in the tensor's own bytes; NVFP4 fragment
// order of kern/prod). From the side file when one is open (w4_side, `parts`); else with draft.h nvfp4_compress: scale2
// = amax / (6 448), per 16 values e4m3(amax_16 / 6 / scale2), codes rounded to the nearest E2M1 value
// (QWEN4_W4_SEARCH=1: the drafter's +-1 scale search by squared error). No kernel depends on where they came from.
Result<void> Core::Impl::convert_w4(const kern::ProdMatrix& m, kern::ProdMatrix* out, const std::vector<W4Part>& parts,
                                     bool gu8) {
    if (m.fmt != kern::WFmt::bf16 || m.M % 16 || m.K % 256) return fail("dense_w4: {}x{} cannot be NVFP4", m.M, m.K);
    if (w4_index && !parts.empty()) {
        const int M = m.M, K = m.K;
        auto sr = w4_side(m, parts, out, gu8);
        if (!sr) return std::unexpected(sr.error());
        if (*sr) {
            w4_k8 += static_cast<double>(kern::k8_bytes(M, K));
            w4_bytes += static_cast<double>(M) * K * 9 / 16;
            ++w4_count, ++w4_file_count;
            return {};
        }
    }
    const size_t need = static_cast<size_t>(m.M) * m.K / 16 * 9 + 256;
    if (!scratch_fits(static_cast<double>(need))) return fail("KV pool too small for the conversion{}", kv_why());
    static const bool search = [] {
        const char* e = std::getenv("QWEN4_W4_SEARCH");
        return e && std::string_view(e) == "1";
    }();
    FP4_CUDA(kern::nvfp4_compress(static_cast<const uint16_t*>(m.w), m.M, m.K, kv_pool, stream.get(), out, search));
    w4_k8 += static_cast<double>(kern::k8_bytes(m.M, m.K));
    w4_bytes += static_cast<double>(m.M) * m.K * 9 / 16;
    ++w4_count;
    return {};
}

// `bytes` of the tensors' unused ends (Impl::spare), 256-byte aligned; nullptr: none is that long.
uint8_t* Core::Impl::spare_take(size_t bytes) {
    for (std::span<uint8_t>& s : spare) {
        const size_t skip = (256 - reinterpret_cast<uintptr_t>(s.data()) % 256) % 256;
        if (s.size() < skip + bytes) continue;
        uint8_t* p = s.data() + skip;
        s = s.subspan(skip + bytes);
        return p;
    }
    return nullptr;
}

// Stage 2 (CoreOptions::stage2): the selected groups' BF16 matrices become K8 matrices in place - codes and row scales
// in the first k8_bytes of the tensor's own bytes (one copy; the rest of the BF16 bytes goes to `spare`). The quantization
// writes to the KV pool (nothing lives there before the first request), then the result is copied over the tensor.
Result<void> Core::Impl::convert_stage2() {
    const auto t = Clock::now();
    cudaStream_t cs = stream.get();
    auto convert = [&](const kern::ProdMatrix& m, kern::K8Matrix* out) -> Result<void> {
        const size_t b8 = kern::k8_bytes(m.M, m.K);
        if (!scratch_fits(static_cast<double>(b8))) return fail("KV pool too small for the conversion{}", kv_why());
        uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
        FP4_CUDA(kern::prod8_quantize(static_cast<const uint16_t*>(m.w), m.M, m.K, kv_pool,
                                      reinterpret_cast<float*>(kv_pool + static_cast<size_t>(m.M) * m.K), cs));
        FP4_CUDA(cudaMemcpyAsync(dst, kv_pool, b8, cudaMemcpyDeviceToDevice, cs));
        *out = kern::K8Matrix{m.M, m.K, kern::prod8_chains(m.M, m.K), dst,
                              reinterpret_cast<const float*>(dst + static_cast<size_t>(m.M) * m.K)};
        k8_freed += static_cast<double>(m.M) * m.K * 2 - static_cast<double>(b8);
        spare.emplace_back(dst + b8, static_cast<size_t>(m.M) * m.K * 2 - b8);
        return {};
    };
    // prompt_k8: one BF16 matrix -> NVFP4 (convert_w4, the front of its bytes) AND K8 (behind it, at the next 256 B:
    // 9/16 + 1 of the BF16 2 bytes per value, so both fit in place). K8 is quantized first (into the KV pool, behind
    // what convert_w4's RTN path uses there), then copied behind the NVFP4 bytes: the same values as convert() gives.
    // rot: the K8 copy for rows with one scale each (prompt_wht); more: BF16 matrices of the same K (M % 16 == 0, unchanged
    // here) whose rows follow m's in it, as far as m's bytes have room; turned: K8Matrix::turned
    auto both = [&](const kern::ProdMatrix& m, kern::ProdMatrix* out4, kern::K8Matrix* out8, const std::vector<W4Part>& parts,
                    bool rot = false, std::initializer_list<const kern::ProdMatrix*> more = {}, int turned = -1) -> Result<void> {
        const int M = m.M, K = m.K;
        if (dfw) {   // QWEN4_GATE_DFAKE: the matrix stays BF16 with its MXFP8 values (score mode: prompt form only)
            if (!dfw_bf) FP4_CUDA(kern::mx8_fake_weights(static_cast<uint16_t*>(const_cast<void*>(m.w)), M, K, cs));
            FP4_TRY(stream.sync());
            *out4 = m, *out8 = kern::K8Matrix{};
            dfw_m.push_back(m.w);
            ++pk8_count;
            return {};
        }
        int M8 = M;
        for (const kern::ProdMatrix* x : more) M8 += x->M;
        const size_t mk = static_cast<size_t>(M) * K, mk8 = static_cast<size_t>(M8) * K, b8 = kern::k8_bytes(M8, K);
        const size_t at = (mk / 16 * 9 + 255) / 256 * 256, so = (mk / 16 * 9 + 256 + 255) / 256 * 256;
        if (at + b8 > mk * 2) return fail("prompt_k8: {}x{}: NVFP4 + K8 do not fit in the BF16 bytes", M8, K);
        if (!scratch_fits(static_cast<double>(so + b8))) return fail("KV pool too small for the conversion{}", kv_why());
        uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
        int r8 = 0;   // K8 keeps 16 rows together, so a matrix behind another starts at its first row's bytes
        auto rows8 = [&](const kern::ProdMatrix& x) -> cudaError_t {
            const int r = r8;
            r8 += x.M;
            const auto* w = static_cast<const uint16_t*>(x.w);
            uint8_t* w8 = kv_pool + so + static_cast<size_t>(r) * K;
            float* scale = reinterpret_cast<float*>(kv_pool + so + mk8) + r;
            return rot ? kern::k8r_quantize(w, x.M, K, w8, scale, cs, turned) : kern::prod8_quantize(w, x.M, K, w8, scale, cs);
        };
        FP4_CUDA(rows8(m));
        for (const kern::ProdMatrix* x : more) FP4_CUDA(rows8(*x));
        FP4_TRY(convert_w4(m, out4, parts));   // syncs the stream before it writes (w4_side) / runs on it (RTN)
        FP4_CUDA(cudaMemcpyAsync(dst + at, kv_pool + so, b8, cudaMemcpyDeviceToDevice, cs));
        FP4_TRY(stream.sync());
        *out8 = kern::K8Matrix{M8, K, kern::prod8_chains(M8, K), dst + at, reinterpret_cast<const float*>(dst + at + mk8),
                               rot ? 256 : 0, rot ? turned : -1};
        ++pk8_count, pk8_bytes += static_cast<double>(b8);
        spare.emplace_back(dst + at + b8, mk * 2 - at - b8);
        return {};
    };
    if (const char* nv = std::getenv("QWEN4_GATE_NULL"); nv && !gdn.empty()) {
        // QWEN4_GATE_NULL (tests/gate): stage 1 with one ulp of one weight changed, to measure
        // the noise floor of the quality test. 1: the first GDN layer's in_proj_a row 0, column 0; n > 1: a weight
        // of a GDN in_proj (a, b, qkv, z) picked by a hash of n
        const int nsel = std::max(1, std::atoi(nv));
        size_t layer = 0, off = 0;
        if (nsel > 1) {
            uint64_t h = static_cast<uint64_t>(nsel) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
            layer = h % gdn.size();
            h *= 0x94D049BB133111EBull, h ^= h >> 31;
            off = h % (static_cast<size_t>(gdn[layer].fused ? kGdnProj : 32) * kH);
        }
        uint16_t u1 = 0;
        auto* w0 = static_cast<uint16_t*>(const_cast<void*>(gdn[layer].fused ? gdn[layer].in.w : gdn[layer].a.w)) + off;
        FP4_CUDA(cudaMemcpy(&u1, w0, 2, cudaMemcpyDeviceToHost));
        u1 ^= 1;
        FP4_CUDA(cudaMemcpyAsync(w0, &u1, 2, cudaMemcpyHostToDevice, cs));   // on the engine's stream (w4_side)
        FP4_TRY(stream.sync());
        stage2g = 0, w4 = false;
        null_weight = true;
    }
    if (const char* fq = std::getenv("QWEN4_GATE_FAKEQ"); fq && *fq) {
        // QWEN4_GATE_FAKEQ (tests/gate): stage 1 with parts of the K8 groups replaced by their int8-row values
        // (K8's amax / 127 scale and RN codes, q * s rounded back to BF16): which part of a group costs the quality.
        // A list of gdn.ab (in_proj_a and _b), gdn.qkvz, gdn.out, attn.qkv, attn.q, attn.k, attn.v, attn.o. The attn
        // parts take options: .gN a power-of-two scale 2^-e per N values of a row (e <= 15, the largest with
        // amax_group 2^e <= amax_row: the group form of kv8 and dense_a8), .bB codes of B bits (default 8), .dK the
        // scale times 1 + K / 1000 (the same precision, other roundings), @a-b or @a only attention layers a..b (0..9).
        const std::string parts = std::string(",") + fq + ",";
        auto has = [&](const std::string& p) { return parts.find("," + p + ",") != std::string::npos; };
        std::vector<uint16_t> buf;
        auto fake = [&](const void* w, size_t row0, size_t rows, size_t K, size_t group = 0, int bits = 8,
                        float stretch = 1.f) -> Result<void> {
            const float lv = static_cast<float>((1 << (bits - 1)) - 1);
            auto* p = static_cast<uint16_t*>(const_cast<void*>(w)) + row0 * K;
            buf.resize(rows * K);
            FP4_CUDA(cudaMemcpy(buf.data(), p, buf.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < rows; ++r) {
                uint16_t* row = buf.data() + r * K;
                auto f = [](uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); };
                float amax = 0.f;
                for (size_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(f(row[c])));
                const float s = amax / lv * stretch;
                const size_t gs = group ? group : K;
                for (size_t g0 = 0; g0 < K && s > 0.f; g0 += gs) {
                    float ga = 0.f;
                    for (size_t c = g0; c < g0 + gs; ++c) ga = std::max(ga, std::fabs(f(row[c])));
                    int e = 0;
                    while (group && e < 15 && ga > 0.f && std::ldexp(ga, e + 1) <= amax) ++e;
                    const float sg = std::ldexp(s, -e);
                    for (size_t c = g0; c < g0 + gs; ++c) {
                        const float q = std::clamp(std::nearbyint(f(row[c]) / sg), -lv, lv);
                        const uint32_t u = std::bit_cast<uint32_t>(q * sg);
                        row[c] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // RN to bf16
                    }
                }
            }
            FP4_CUDA(cudaMemcpyAsync(p, buf.data(), buf.size() * 2, cudaMemcpyHostToDevice, cs));   // the engine's stream (w4_side)
            return stream.sync();
        };
        for (const GdnLayer& g : gdn) {
            if (has("gdn.ab")) {
                FP4_TRY(fake(g.a.w, 0, 32, kH));
                FP4_TRY(fake(g.b.w, 0, 32, kH));
            }
            if (has("gdn.qkvz")) {
                FP4_TRY(fake(g.qkv.w, 0, gdn::kQkv, kH));
                FP4_TRY(fake(g.z.w, 0, gdn::kValue, kH));
            }
            if (has("gdn.out")) FP4_TRY(fake(g.out.w, 0, kH, gdn::kValue));
        }
        for (size_t li = 0; li < qsa.size(); ++li) {
            const QsaLayer& a = qsa[li];
            if (has("attn.qkv")) {
                FP4_TRY(fake(a.q.w, 0, static_cast<size_t>(a.q.M), static_cast<size_t>(a.q.K)));
                FP4_TRY(fake(a.k.w, 0, static_cast<size_t>(a.k.M), static_cast<size_t>(a.k.K)));
                FP4_TRY(fake(a.v.w, 0, static_cast<size_t>(a.v.M), static_cast<size_t>(a.v.K)));
            }
            for (size_t a0 = 1; a0 < parts.size();) {   // the tokens attn.<q|k|v|o>[.gN][.bB][@a[-b]]
                const size_t a1 = parts.find(',', a0);
                const std::string tok = parts.substr(a0, a1 - a0);
                a0 = a1 + 1;
                if (tok.size() < 6 || !tok.starts_with("attn.") || (tok.size() > 6 && tok[6] != '.' && tok[6] != '@')) continue;
                const kern::ProdMatrix* m = tok[5] == 'q' ? &a.q : tok[5] == 'k' ? &a.k : tok[5] == 'v' ? &a.v : tok[5] == 'o' ? &a.o : nullptr;
                if (!m) continue;
                size_t group = 0;
                int bits = 8, lo = 0, hi = 9;
                if (const size_t g = tok.find(".g"); g != std::string::npos) group = std::strtoul(tok.c_str() + g + 2, nullptr, 10);
                if (const size_t b = tok.find(".b"); b != std::string::npos) bits = std::atoi(tok.c_str() + b + 2);
                float stretch = 1.f;   // .dK: the scale times 1 + K / 1000 (another rounding of the same precision)
                if (const size_t d = tok.find(".d"); d != std::string::npos) stretch = 1.f + std::atoi(tok.c_str() + d + 2) / 1000.f;
                if (const size_t at = tok.find('@'); at != std::string::npos) {
                    lo = hi = std::atoi(tok.c_str() + at + 1);
                    if (const size_t d = tok.find('-', at); d != std::string::npos) hi = std::atoi(tok.c_str() + d + 1);
                }
                if (static_cast<int>(li) < lo || static_cast<int>(li) > hi || bits < 2 || bits > 16 || (group && m->K % group)) continue;
                FP4_TRY(fake(m->w, 0, static_cast<size_t>(m->M), static_cast<size_t>(m->K), group, bits, stretch));
            }
        }
        stage2g = 0, w4 = false;
        null_weight = true;
    }
    if (stage2g & kStageGdn) {
        bool all_fused = true;
        for (const GdnLayer& g : gdn) all_fused = all_fused && g.fused;
        if (!all_fused) stage2g &= ~kStageGdn;   // the K8 path needs [a; b; qkv; z] back to back (this checkpoint has it)
        else {
            for (int l = 0; l < kLayers; ++l) {
                if (kind[l] != model::LayerKind::gdn) continue;
                GdnLayer& g = gdn[gdn_index[l]];
                // dense_w4: NVFP4 instead of K8 (in / out become NVFP4 matrices), each unless QWEN4_W4_SKIP keeps it
                // K8 (then in8 / out8 hold it and the other one is NVFP4); the side file has in_proj_qkv and _z
                // (one scale2), not _a / _b: those rows by RTN with that scale2
                const double in_mk = (double)kGdnProj * kH, out_mk = (double)kH * gdn::kValue;
                // (a side file may hold _a and _b too, with the same scale2: then those rows come from it as well)
                if (w4 && !w4_skip("gdn_in", l)) {
                    const std::string na = lname(l, "linear_attn.in_proj_a"), nb = lname(l, "linear_attn.in_proj_b");
                    const bool ab = w4_index && w4_index->find(na + ".weight") && w4_index->find(nb + ".weight");
                    std::vector<W4Part> parts;
                    if (ab) parts = {{na, 32}, {nb, 32}};
                    else parts = {{"", 64}};
                    parts.push_back({lname(l, "linear_attn.in_proj_qkv"), gdn::kQkv});
                    parts.push_back({lname(l, "linear_attn.in_proj_z"), gdn::kValue});
                    if (prompt_k8) FP4_TRY(both(g.in, &g.in, &g.in8, parts, wht, {}, mz8 ? kOffM : -1));   // in8: prompt chunks only
                    else FP4_TRY(convert_w4(g.in, &g.in, parts));
                    g.w4 = true;
                    fam_bytes[1] -= in_mk * (2 - 9.0 / 16);
                } else {
                    FP4_TRY(convert(g.in, &g.in8));
                    w4_kept += w4;
                    fam_bytes[1] -= in_mk - 4.0 * kGdnProj;
                }
                if (w4 && !w4_skip("gdn_out", l)) {
                    if (prompt_k8) FP4_TRY(both(g.out, &g.out, &g.out8, {{lname(l, "linear_attn.out_proj"), kH}}));
                    else FP4_TRY(convert_w4(g.out, &g.out, {{lname(l, "linear_attn.out_proj"), kH}}));
                    g.Lc.out16_h = true;   // prompt chunks: r as f16(bf16(r)), decode's Z16 rows (round_z)
                    fam_bytes[1] -= out_mk * (2 - 9.0 / 16);
                } else {
                    FP4_TRY(convert(g.out, &g.out8));
                    w4_kept += w4;
                    fam_bytes[1] -= out_mk - 4.0 * kH;
                }
                g.k8 = g.in8.w || g.out8.w;
            }
        }
    }
    // The model layers whose part a group converts (bit l = layer l): o_proj and the shared expert only where
    // tests/gate measured them harmless (their forced delta NLL is spread over the layers, about +0.001 to +0.004 per
    // layer for o_proj in layers 11-19 and +0.0026 for the shared expert of layers 20-39).
    // tests/gate: QWEN4_GATE_LAYERS=a-b (or a) converts the attn parts and the shared expert in layers a..b instead.
    uint64_t mask_qkv = ~0ull, mask_o = kAttnOLayers, mask_shared = kSharedLayers;
    if (const char* gl = std::getenv("QWEN4_GATE_LAYERS"); gl && *gl) {
        const int lo = std::atoi(gl);
        const char* d = std::strchr(gl, '-');
        const int hi = d ? std::atoi(d + 1) : lo;
        uint64_t m = 0;
        for (int l = std::max(lo, 0); l <= std::min(hi, kLayers - 1); ++l) m |= 1ull << l;
        mask_qkv = mask_o = mask_shared = m;
    }
    if (out64 && !scratch_fits(static_cast<double>(kern::kUnitWork))) return fail("KV pool too small for the conversion{}", kv_why());
    auto floats = [&](const uint16_t* p, size_t n, std::vector<float>* f) -> Result<void> {
        std::vector<uint16_t> h(n);
        FP4_CUDA(cudaMemcpyAsync(h.data(), p, n * 2, cudaMemcpyDeviceToHost, cs));
        FP4_TRY(stream.sync());
        f->resize(n);
        for (size_t i = 0; i < n; ++i) (*f)[i] = std::bit_cast<float>(static_cast<uint32_t>(h[i]) << 16);
        return {};
    };
    // prompt_out64: how long a value row of a head can get, while v_proj is BF16. A block's input is a quarter of the sum of four
    // streams of mean square 1, times hc_norm's gains and gates below 1. A quarter on top for what v_proj's
    // quantized forms, their rows and the stored 8-bit values add.
    std::vector<float> vlen(2 * qsa.size(), 0.f);
    for (int l = 0; out64 && (stage2g & kStageAttnO) && l < kLayers; ++l) {
        if (kind[l] == model::LayerKind::gdn || !(mask_o >> l & 1)) continue;
        const kern::ProdMatrix& vp = qsa[qsa_index[l]].v;
        std::vector<float> gain, d(kH);
        FP4_TRY(floats(hc_attn[l].norm, kW, &gain));
        for (int i = 0; i < kH; ++i) {
            float sq = 0.f;
            for (int c = i; c < kW; c += kH) sq += (1.f + gain[c]) * (1.f + gain[c]);
            d[i] = std::sqrt(sq);
        }
        for (int j = 0; j < 2; ++j) {
            float* len = &vlen[2 * qsa_index[l] + j];
            FP4_TRY(gpu::check(kern::k8m_gain(static_cast<const uint16_t*>(vp.w) + static_cast<size_t>(j) * (vp.M / 2) * kH, d, kv_pool, cs, len),
                               "k8m_gain"));
            *len *= 1.25f * std::sqrt(static_cast<float>(kW)) / 4;
        }
    }
    // prompt_wht: q, k, v and index of a layer as one matrix for the K8 prompt chunks, where all four become NVFP4 for the
    // other forms (k and v are BF16 until their own turn below, index too)
    auto one_in8 = [&](const QsaLayer& a, int l) {
        constexpr unsigned qk = kStageAttnQ | kStageAttnK;
        return wht && w4 && prompt_k8 && (stage2g & (qk | kStageAttnV)) == qk && !w4_skip("attn_q", l) && !w4_skip("attn_k", l) &&
               !w4_skip("attn_v", l) && !w4_skip("attn_ik", l) && a.v.fmt == kern::WFmt::bf16 && a.ik.fmt == kern::WFmt::bf16;
    };
    if (stage2g & kStageAttn) {   // each part on its own (q, k, v, o), so tests/gate can judge them one by one
        auto part = [&](unsigned bit, kern::ProdMatrix QsaLayer::*bf, kern::K8Matrix QsaLayer::*k8, uint64_t mask) -> Result<void> {
            if (!(stage2g & bit)) return {};
            for (int l = 0; l < kLayers; ++l) {
                if (kind[l] == model::LayerKind::gdn || !(mask >> l & 1)) continue;
                QsaLayer& a = qsa[qsa_index[l]];
                const kern::ProdMatrix& m = a.*bf;
                const double mk = static_cast<double>(m.M) * m.K;
                const char* skip_t = bit == kStageAttnQ ? "attn_q" : bit == kStageAttnK ? "attn_k" : "attn_o";
                if ((bit == kStageAttnQ || bit == kStageAttnK) && one_in8(a, l)) {
                    // prompt_wht: all four input matrices' rows as one K8 copy in q's place, beside its NVFP4 form
                    if (bit == kStageAttnQ)
                        FP4_TRY(both(m, &a.q, &a.in8, {{lname(l, "self_attn.q_proj"), m.M}}, true, {&a.k, &a.v, &a.ik}));
                    else FP4_TRY(convert_w4(m, &a.k, {{lname(l, "self_attn.k_proj"), m.M}}));
                    fam_bytes[2] -= mk * (2 - 9.0 / 16);
                    continue;
                }
                if (w4 && bit != kStageAttnV && w4_skip(skip_t, l)) ++w4_kept;   // QWEN4_W4_SKIP: stays K8
                else if (w4 && bit != kStageAttnV) {   // dense_w4: the BF16 matrix becomes an NVFP4 one, no K8
                    const char* nm = bit == kStageAttnQ ? "self_attn.q_proj" : bit == kStageAttnK ? "self_attn.k_proj"
                                                                                                  : "self_attn.o_proj";
                    if (prompt_k8)   // k8: prompt chunks
                        FP4_TRY(both(m, &(a.*bf), &(a.*k8), {{lname(l, nm), m.M}}, wht && bit != kStageAttnO));
                    else FP4_TRY(convert_w4(m, &(a.*bf), {{lname(l, nm), m.M}}));
                    if (bit == kStageAttnO) {
                        a.Lc.out16_h = true;   // prompt chunks: u as f16(bf16(u))
                        // decode windows: the merge writes f16(bf16(u)) into Z16 itself (no round_z pass before o_proj)
                        a.L.out16 = Z16, a.L.ld_out16 = qsa::kOut, a.L.out16_h = true;
                    }
                    fam_bytes[2] -= mk * (2 - 9.0 / 16);
                    continue;
                }
                fam_bytes[2] -= mk - 4.0 * m.M;
                FP4_TRY(convert(a.*bf, &(a.*k8)));
            }
            return {};
        };
        FP4_TRY(part(kStageAttnQ, &QsaLayer::q, &QsaLayer::q8, mask_qkv));
        FP4_TRY(part(kStageAttnK, &QsaLayer::k, &QsaLayer::k8m, mask_qkv));
        FP4_TRY(part(kStageAttnV, &QsaLayer::v, &QsaLayer::v8, mask_qkv));
        FP4_TRY(part(kStageAttnO, &QsaLayer::o, &QsaLayer::o8, mask_o));
    }
    // dense_w4, the rest: the attention matrices still BF16 after the groups above - v_proj (attn_v is not in the
    // server's set), the index q/k projection and o_proj of the layers outside kAttnOLayers (11, 15, 19) - as NVFP4
    // too, in every attention layer. QWEN4_W4_SKIP types attn_v, attn_ik, attn_o (@11 etc.) leave those BF16.
    if (w4) {
        const kern::K8Matrix none{};
        for (int l = 0; l < kLayers; ++l) {
            if (kind[l] == model::LayerKind::gdn) continue;
            QsaLayer& a = qsa[qsa_index[l]];
            auto one = [&](kern::ProdMatrix& m, const kern::K8Matrix& m8, const char* nm, const char* tag) -> Result<bool> {
                if (w4_skip(tag, l) || m.fmt != kern::WFmt::bf16 || m8.w) return false;
                if (std::find(dfw_m.begin(), dfw_m.end(), m.w) != dfw_m.end()) return false;   // QWEN4_GATE_DFAKE: stays BF16
                const double mk = static_cast<double>(m.M) * m.K;
                std::vector<W4Part> parts;
                if (nm) parts.push_back({lname(l, nm), m.M});
                const size_t k8b = kern::k8_bytes(m.M, m.K);
                FP4_TRY(convert_w4(m, &m, parts));
                fam_bytes[2] -= mk * (2 - 9.0 / 16);
                w4_k8 += mk * 2 - static_cast<double>(k8b);   // the bytes before: BF16, not K8
                w4_bf16 += mk * 2;
                return true;
            };
            FP4_TRY(one(a.v, a.v8, "self_attn.v_proj", "attn_v"));
            FP4_TRY(one(a.ik, none, "self_attn.indexer.index_qk_proj", "attn_ik"));
            auto o = one(a.o, a.o8, "self_attn.o_proj", "attn_o");
            if (!o) return std::unexpected(o.error());
            if (*o) {
                a.Lc.out16_h = true;   // prompt chunks: u as f16(bf16(u))
                // decode windows: the merge writes f16(bf16(u)) into Z16 itself (no round_z pass before o_proj)
                a.L.out16 = Z16, a.L.ld_out16 = qsa::kOut, a.L.out16_h = true;
            }
        }
    }
    if (out64) {
        int lo = 0, hi = -99;
        auto unit_of = [&](const kern::K8Matrix& m, const std::vector<float>& lim, int n, kern::StepUnit* to) -> Result<void> {
            FP4_TRY(gpu::check(kern::k8m_unit(m, lim, n, kv_pool, cs, to), "k8m_unit"));
            const int e = std::ilogb(to->unit);
            lo = std::min(lo, e), hi = std::max(hi, e);
            return {};
        };
        for (GdnLayer& g : gdn) {
            if (!g.out8.w) continue;
            std::vector<float> nw, lim(gdn::kValue);   // a head of the scan's output: of mean square 1, times norm.weight and a gate below 1
            FP4_TRY(floats(g.L.w.norm, gdn::kDim, &nw));
            for (int i = 0; i < gdn::kValue; ++i) lim[i] = std::sqrt(static_cast<float>(gdn::kDim)) * std::fabs(nw[i % gdn::kDim]);
            FP4_TRY(unit_of(g.out8, lim, gdn::kDim, &g.out_unit));
        }
        for (size_t i = 0; i < qsa.size(); ++i) {
            if (!qsa[i].o8.w) continue;
            std::vector<float> lim(qsa::kOut);   // a head of the attention's: a mean of value rows, times a gate below 1
            for (int c = 0; c < qsa::kOut; ++c) lim[c] = vlen[2 * i + c / (qsa::kOut / 2)];
            FP4_TRY(unit_of(qsa[i].o8, lim, qsa::kOut / qsa::kHeads, &qsa[i].o_unit));
        }
        log_detail(std::format("prompt_out64: the steps' units are 2^{} to 2^{}", lo, hi));
    }
    // prompt_wht: the copies of the shared experts' gate+up (and the router behind it), made of the BF16 rows before the loop
    // below replaces them. In the unused ends of the tensors converted so far; a layer that finds no room there keeps the form
    // it has, like one whose shared expert becomes NVFP4.
    for (int l = 0; l < kLayers; ++l) {
        if (!(wht_shared >> l & 1)) continue;
        const kern::MoeLayer& M = moe[l];
        const bool nv = w4 && (stage2g & kStageShared) && (mask_shared >> l & 1) && !w4_skip("shared", l);
        const bool router = wht_router >> l & 1;
        const int m = router ? kern::kMoeGurRouter : 1024;
        uint8_t* p = nv ? nullptr : spare_take(kern::k8_bytes(m, kH));
        if (!p) {
            wht_shared &= ~(1ull << l), wht_router &= wht_shared;
            continue;
        }
        float* sc = reinterpret_cast<float*>(p + static_cast<size_t>(m) * kH);
        FP4_CUDA(kern::k8r_quantize(static_cast<const uint16_t*>(M.sh_gu), 1024, kH, p, sc, cs));
        if (router)
            FP4_CUDA(kern::k8r_quantize(static_cast<const uint16_t*>(M.router), kern::kMoeExperts, kH, p + 1024ull * kH, sc + 1024, cs));
        sh_gur[l] = kern::K8Matrix{m, kH, 1, p, sc, 256};
    }
    if (stage2g & kStageShared) {   // shared expert gate+up (interleaved by relayout) and down as K8, with the BF16
                                    // K-plans of moe_plans()
        const kern::MoePlans pl = kern::moe_plans();
        for (int l = 0; l < kLayers; ++l) {
            if (!(mask_shared >> l & 1)) continue;
            kern::MoeLayer& M = moe[l];
            const double mk = 1024.0 * kH + static_cast<double>(kH) * kern::kMoeInner;
            if (w4 && !w4_skip("shared", l)) {   // dense_w4: NVFP4 instead of K8, gate/up rows interleaved like the
                                                 // relayout; K-plans 8, 2
                FP4_TRY(convert_w4(bf16_matrix(M.sh_gu, 1024, kH), &M.sh_gu4,
                                   {{lname(l, "mlp.shared_expert.gate_proj"), 512}, {lname(l, "mlp.shared_expert.up_proj"), 512}},
                                   true));
                FP4_TRY(convert_w4(bf16_matrix(M.sh_down, kH, kern::kMoeInner), &M.sh_dn4,
                                   {{lname(l, "mlp.shared_expert.down_proj"), kH}}));
                if (M.sh_gu4.chains != 8 || M.sh_dn4.chains != 2)
                    return fail("dense_w4: shared expert K-plans {} {}", M.sh_gu4.chains, M.sh_dn4.chains);
                fam_bytes[3] -= mk * (2 - 9.0 / 16);
                continue;
            }
            w4_kept += 2 * w4;   // gate+up and down
            FP4_TRY(convert(bf16_matrix(M.sh_gu, 1024, kH), &M.sh_gu8));
            FP4_TRY(convert(bf16_matrix(M.sh_down, kH, kern::kMoeInner), &M.sh_dn8));
            M.sh_gu8.chains = pl.sh_gu, M.sh_dn8.chains = pl.sh_down;
            fam_bytes[3] -= mk - 4.0 * (1024 + kH);
        }
    }
    if (stage2g & kStageMoeY)   // y as f16 in every layer, decode and prompt paths alike (MoeLayer::yfmt)
        for (int l = 0; l < kLayers; ++l) moe[l].yfmt = kern::kMoeYf16;
    if (stage2g & kStageMoeA8)   // W4A8 routed experts in every layer, decode and prompt alike (MoeLayer::a8; 2 = the
        for (int l = 0; l < kLayers; ++l) moe[l].a8 = 2;   // prompt tile shape measured fastest: 4 warps x 32 rows)
    if (stage2g & kStageHc) {   // E4M3 + a power-of-two scale per 32 (kern/hc e4m3.cu), in place
        auto conv = [&](hc::Module& m) -> Result<void> {
            FP4_CUDA(hc::convert_e4m3(m, kv_pool, cs));
            hc_e4_bytes += static_cast<double>(hc::read_bytes(m));
            return {};
        };
        if (!scratch_fits(static_cast<double>(hc::e4m3_scratch_bytes())))
            return fail("KV pool too small for the conversion{}", kv_why());
        for (int l = 0; l < kLayers; ++l) {
            FP4_TRY(conv(hc_attn[l]));
            FP4_TRY(conv(hc_mlp[l]));
        }
        FP4_TRY(conv(hc_mixer));
        fam_bytes[0] = hc_e4_bytes;
    }
    if (stage2g & kStageHead) {   // two int16 planes in the BF16 head's bytes (kern/head head2.h), after the
                                  // drafter's screen was built from the BF16 head (load)
        kern::ProdMatrix screen{};
        if (head_approx > 0 && head_screen && head3) {   // the approximate head's 3-bit copy, from BF16
            FP4_CUDA(kern::head2_screen3_build(lm_head, head_screen, cs, &screen));
        } else if (head_approx > 0 && (stage2g & kStageHead) && head_screen) {   // its NVFP4 copy, from BF16
            kern::DraftModel tmp{};
            tmp.w.lm_head = static_cast<const uint16_t*>(lm_head);
            FP4_CUDA(kern::draft_screen_build(tmp, head_screen, cs, 0));
            screen = tmp.screen;
        }
        FP4_CUDA(kern::head2_convert(const_cast<void*>(lm_head), head2_table, cs));
        head2m = kern::Head2{lm_head, head2_table};
        if (drafter) dmodel.head2 = head2m;   // the drafter's rescoring stays exact
        fam_bytes[5] = static_cast<double>(kVocab) * kH + kern::head2_table_bytes();   // pass 1: the high plane
        if (screen.M) {
            head2m.screen = screen, head2m.approx = head_approx, head2m.exact_full = true;
            const double sb = static_cast<double>(head3 ? kern::kScreen3Bytes : kern::draft_screen_bytes(0));
            fam_bytes[5] = sb + kern::head2_table_bytes();
            log_detail(std::format("head approx: C = {} ({} screen {:.1f} MB, the C best ids rescored exactly)", head_approx,
                                   head3 ? "3-bit" : "NVFP4", sb / 1e6));
        }
    }
    FP4_TRY(stream.sync());
#ifndef _WIN32
    // The side file went through the page cache twice (the hash, then the matrices above) and nothing reads it again:
    // out of the cache with it, 0.76 GB that on a DGX Spark the GPU's own allocations would first have to win back.
    if (w4_fp) ::posix_fadvise(::fileno(w4_fp), 0, 0, POSIX_FADV_DONTNEED);
#endif
    if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
    w4_index.reset();
    if (w4_count || w4_kept)   // also without verbose (gate_run): the variant and its bytes belong in every log
        log_detail(std::format("dense_w4: {} matrices as NVFP4 ({} from the side file), {:.1f} MB per pass (before {:.1f} MB: "
                               "K8, BF16 {:.1f} MB){}", w4_count, w4_file_count, w4_bytes / 1e6, w4_k8 / 1e6, w4_bf16 / 1e6,
                               w4_skip_note()));
    prompt_k8 = prompt_k8 && pk8_count > 0;
    out64 = out64 && prompt_k8;
    mz8 = mz8 && prompt_k8;
    if (!prompt_k8) k4x1 = 0, ysum = false;
    score_k8 = score_k8 && prompt_k8;
    if (!prompt_k8) k8_min = 0, joint_k8_rows = 0;
    prompt_r16 = prompt_r16 && prompt_k8;
    prompt_y16 = prompt_y16 && prompt_r16;
    // the buffers were sized for BF16 rows (layout) and the chunks now need f32
    if ((cr16_only && !prompt_r16) || chunk_y32_rows() > y32_rows)
        return fail("prompt_r16: prompt_k8 went off after the buffers were sized for BF16 streams; start without "
                    "prompt_r16");
    if (prompt_r16)
        log_detail(std::format("prompt_r16: K8 prompt chunks keep the streams in BF16 (y rounded to BF16 where {})",
                               prompt_y16 ? "written" : "read"));
    else if (r16_asked)
        log_detail("prompt_r16: off (it needs prompt_k8, which is off)");
    hc2 = prompt_r16 ? hc2 : 0;
    if (hc2) log_detail(std::format("prompt_hc2: the K8 prompt chunks' hc reads run the faster kernels (level {})", hc2));
    else if (hc2_asked) log_detail("prompt_hc2: off (it needs prompt_r16 and prompt_k8)");
    if (kvshare) log_detail("prompt_kvshare: neighbouring rows of the K8 prompt chunks load the union of their selections once");
    else if (kvshare_asked) log_detail("prompt_kvshare: off (it needs prompt_a16 in effect and no QWEN4_DUMP_QSA)");
    if (kvall) log_detail("prompt_kvall: the rows of the K8 prompt chunks that attend everything share their cells too");
    else if (kvall_asked) log_detail("prompt_kvall: off (it needs prompt_kvshare in effect)");
    if (kvf16) log_detail("prompt_kvf16: the rows of the K8 prompt chunks that select attend in f16");
    else if (kvf16_asked) log_detail("prompt_kvf16: off (it needs prompt_kvshare in effect)");
    if (sel8) log_detail("prompt_sel8: the rows of the K8 prompt chunks choose their groups by int8 scores");
    else if (sel8_asked) log_detail("prompt_sel8: off (it needs prompt_a16 in effect and no QWEN4_DUMP_QSA)");
    if (k4x2)
        log_detail(prompt_k8 ? "prompt_k4x2: K8 prompt chunks run the routed experts as k4x2 (two NVFP4 terms)"
                             : "prompt_k4x2: off (it needs prompt_k8, which is off)");
    if (k4x1)
        log_detail(std::format("prompt_k4x1: one term in {} layers (mask {:#x}), two from routing weight {:g} on",
                               std::popcount(k4x1), k4x1, static_cast<double>(kK4x1TwoMin)));
    if (ysum) log_detail("prompt_ysum: the k4x2 experts' outputs are summed in the L2 cache");
    if (wht)
        log_detail(std::format("prompt_wht: int8 rows with one scale each for the GDN input product, q and k, the shared gate+up in "
                               "{} layers, the router in {}", std::popcount(wht_shared), std::popcount(wht_router)));
    if (w4_count || w4_kept)
        log_detail(prompt_k8 ? std::format("prompt_k8: {} matrices also K8 for prompt chunks ({:.1f} MB in place), score mode {}",
                                           pk8_count, pk8_bytes / 1e6, score_k8 ? "K8" : "NVFP4")
                             : std::string("prompt_k8: off"));
    if (prompt_k8)
        log_detail(std::format("prompt_k8: reads of fewer than {} tokens run NVFP4 chunks (--prompt-k8-min)", k8_min));
    convert_s = seconds_since(t);
    return {};
}

// ------------------------------------------------------------------------------------------------ the round

// Enqueues one round for `rows` = the bucket's row capacity (the live rows come from the mapped
// control block). full: final mixer, head, accept and the GDN commit; without it the prompt form (every row kept, GDN
// in place, no head). debug: the 1-row ref_match pass with taps and forced routing (no accept, no drafter).
// families: profile. With the drafter: the taps of layers 20, 24, .., 36 and the ring commit of the window's rows
// (kept rows only, by ring_end from the accept); draft_slots: then the DFlash 2 block for the window's first slots.
Result<void> Core::Impl::record(int rows, bool full, bool debug, unsigned fam, int draft_slots) {
    cudaStream_t s = stream.get();
    const int* nlive = &ctl_gpu->nrows;
    const bool with_drafter = drafter && !debug && (fam & kDraft);
    // A wide copy round (rows > kMaxWindow, one slot, no leaves): the row-parallel parts run
    // their many-row forms, whose rows have the window kernels' bits (hc read_chunk, prod_rows / prod8*_rows,
    // moe_prompt, head2 in 32-row slices, draft_commit in 32-row slices); GDN, QSA, PLE and the accept run their window
    // forms on all rows, so the lazy commit keeps exactly the accepted rows.
    const bool many = rows > kMaxWindow;
    if (many && (debug || !full || !chunk_cap || rows > rows_max)) return fail("record: a {}-row window", rows);
    // Its K8 products run the int8 tiles from 33 rows (prompt chunks: from k8_loop_rows + 1): two 32-row slices would
    // read every K8 matrix twice (a 64-row round 48.3 ms, with the tiles 46.6; same bits, k8.h).
    const int wide_loop = kMaxWindow;
    auto count = [&](int f, int n) { fam_kernels[f] += n; };
    std::fill(std::begin(fam_kernels), std::end(fam_kernels), 0);
    static_assert(sizeof(Control) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(ctl_dev), reinterpret_cast<int32_t*>(ctl_gpu),
                        static_cast<int>(sizeof(Control) / 4), s));
    // the draft tree: a leaf needs 3 rows (anchor, row 1, the leaf); its PLE ring gets the slot's tap rows
    const bool tree = full && !debug && rows >= 4 && !many && leaf_cap > 0 && (fam & kPle);
    if (tree)
        FP4_CUDA(leaf_ring(ctl_gpu->leaf, &ctl_gpu->nl, leaf_cap, ring, ring_rows, kW, false, &ctl_gpu->qslot[0].take,
                           sizeof(qsa::Slot) / 4, s));
    // Windows of kX16Rows rows and more feed the BF16 and K8 products 16-bit rows: the attention reads write X16
    // beside X, the GDN output r and the attention output u are rounded into Z16 (one small kernel each).
    const bool x16 = rows >= kX16Rows && !debug;
    using kern::XFmt;
    // a product of the attention read's rows (X / X16) or of Z (r or u, rounded into Z16 first by round_z)
    // (ldy 0: the matrix's own M)
    // dense_a8: the K8 products quantize their input rows once into Q8 / QS (the attention read's rows once for
    // q, k, v; hc_read and every Z input start a new quantization), then the int8 loop (prod8g).
    bool q8x = false;   // Q8 holds the current attention read's rows
    auto prodx = [&](const kern::ProdMatrix& m, const kern::K8Matrix* m8, bool from_z, const float* xf, float* y,
                     int ldy = 0) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4) {
            // dense_w4 (NVFP4, f16 rows): the attention read's f32 rows, rounded to f16 in the product (RN: the values
            // hc's mixed_f16 writes in prompt chunks); r / u as f16(bf16(z)) in Z16 (round_z), what prompt chunks make
            // of gdn::chunk's / qsa::prompt's bf16 rows (prod_round_rows_bh)
            if (many) {   // x16 is on: Z16 / X16h hold the f16 rows
                const uint16_t* xh = from_z ? Z16 : X16h;
                // 33..64 rows: the form measured fastest for the shape (prod.h prod_rows_mid), the slices' live rows
                // from hn
                if (mid && rows <= 2 * kMaxWindow && kern::prod_rows_mid_part_bytes(m, rows) <= mid_part_bytes &&
                    kern::prod_rows_mid_counters(m) <= kMidCounters)
                    return gpu::check(kern::prod_rows_mid(m, xh, m.K, y, ldy ? ldy : m.M, rows, nlive, ctl_gpu->hn,
                                                          mid_part, mid_ctr, s),
                                      "prod_rows_mid (w4)");
                return gpu::check(kern::prod_rows(m, XFmt::x16, xh, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                                  "prod_rows (w4, wide)");
            }
            return gpu::check(from_z ? kern::prod(m, XFmt::x16, Z16, m.K, y, ldy ? ldy : m.M, rows, nlive, s)
                                     : x16 && X16h ? kern::prod(m, XFmt::x16, X16h, m.K, y, ldy ? ldy : m.M, rows, nlive, s)
                                                   : kern::prod(m, XFmt::f32, xf, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                              "prod (w4)");
        }
        const void* xp = x16 ? static_cast<const void*>(from_z ? Z16 : X16) : static_cast<const void*>(xf);
        const XFmt xfmt = x16 ? XFmt::x16 : XFmt::f32;
        if (m8 && m8->w && a8) {
            if (from_z || !q8x) {
                // r / u straight from their f32 rows (round_z skips them): the quantization rounds them to bf16 itself,
                // RN, the values prod_round_rows would have written (k8.h)
                const bool zf = from_z && x16;
                FP4_TRY(gpu::check(kern::prod8g_quantize(zf ? XFmt::f32 : xfmt, zf ? static_cast<const void*>(xf) : xp,
                                                         m8->K, m8->K, Q8, m8->K, QS, rows, nlive, s, true),
                                   "prod8g_quantize"));
                q8x = !from_z;
            }
            if (many)
                return gpu::check(kern::prod8g_rows(*m8, Q8, m8->K, QS, y, ldy ? ldy : m8->M, rows, nlive, s, true,
                                                    kern::Prod8RowsLaunch{wide_loop}, nullptr),
                                  "prod8g_rows (wide)");
            return gpu::check(kern::prod8g(*m8, Q8, m8->K, QS, y, ldy ? ldy : m8->M, rows, nlive, s, true, 0, kern::Prod8Launch{}),
                              "prod8g");
        }
        if (many && m8 && m8->w)   // bf16 rows (X16, or Z16 from round_z)
            return gpu::check(kern::prod8_rows(*m8, static_cast<const uint16_t*>(xp), m8->K, y, ldy ? ldy : m8->M, rows, nlive, s,
                                               true, nullptr, kern::Prod8RowsLaunch{wide_loop}),
                              "prod8_rows (wide)");
        if (many) return gpu::check(kern::prod_rows(m, xfmt, xp, m.K, y, ldy ? ldy : m.M, rows, nlive, s), "prod_rows (wide)");
        if (m8 && m8->w) return gpu::check(kern::prod8(*m8, xfmt, xp, m8->K, y, ldy ? ldy : m8->M, rows, nlive, s), "prod8");
        return gpu::check(kern::prod(m, xfmt, xp, m.K, y, ldy ? ldy : m.M, rows, nlive, s), "prod");
    };
    // (not for an 8-bit product with int8 rows: prodx quantizes the f32 rows directly)
    auto round_z = [&](const float* z, int K, const kern::K8Matrix& next, const kern::ProdMatrix& m) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4)   // dense_w4: f16(bf16(z)) at every row count (prodx)
            return gpu::check(kern::prod_round_rows_bh(XFmt::f32, z, K, Z16, K, K, rows, nlive, s), "prod_round_rows_bh");
        if (!x16 || (next.w && a8)) return {};
        return gpu::check(kern::prod_round_rows(kern::WFmt::bf16, z, K, Z16, K, K, rows, nlive, s), "prod_round_rows");
    };
    auto hc_read = [&](const hc::Module& m, hc::Source src, bool attn = false) -> Result<void> {
        if (!(fam & kHc)) return {};
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = R, rd.y = Y, rd.w_in = Wv, rd.emb = embed;
        rd.ids = ctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = X, rd.w_out = Wv, rd.nrows = nlive, rd.work = hc_work;
        if (attn && x16) rd.mixed_bf16 = X16;
        if (attn && x16 && X16h) rd.mixed_f16 = X16h;
        count(0, 1);
        q8x = false;
        if (many) {   // the chunk read: the same bits per row as read_window (hc.h), its own workspace
            rd.work = hc_cwork;
            return gpu::check(hc::read_chunk(rd, rows, s), "hc::read_chunk (wide)");
        }
        return gpu::check(hc::read_window(rd, rows, s), "hc::read_window");
    };
    auto tap = [&](TapPiece a, TapPiece b = {}, TapPiece c = {}) -> Result<void> {
        return gpu::check(engine::tap(a, b, c, s), "tap");
    };
    int tap_k = 0;
    for (int l = 0; l < kLayers; ++l) {
        FP4_TRY(hc_read(hc_attn[l], l == 0 ? hc::Source::kEmbed : l == 1 ? hc::Source::kStreams : hc::Source::kFold, true));
        if (debug) {
            FP4_TRY(tap({Wv, taps.w_attn + 4 * l, 4}, l == 0 ? TapPiece{R, taps.stream0, kW} : TapPiece{}));
        }
        if (cut_taps && l == cut_tap) FP4_CUDA(tap_rows(X, cut_taps, kH, nlive, rows, nullptr, rows, s));
        if (with_drafter && tap_k < 5 && l == kern::kDraftTapLayers[tap_k]) {   // DFlash 2 tap k: `mixed` of this read
            FP4_CUDA(tap_rows(X, reinterpret_cast<uint16_t*>(dtaps) + tap_k * kH, kTapLd, nlive, rows, nullptr, rows, s));
            count(6, 1);
            ++tap_k;
        }
        if (kind[l] == model::LayerKind::gdn) {
            if (fam & kGdn) {
                const GdnLayer& g = gdn[gdn_index[l]];
                if (g.k8 || g.fused) {
                    FP4_TRY(prodx(g.in, &g.in8, false, X, proj, kGdnProj));
                    count(1, 1);
                } else {
                    FP4_TRY(prodx(g.a, nullptr, false, X, proj + kOffA, kGdnProj));
                    FP4_TRY(prodx(g.b, nullptr, false, X, proj + kOffB, kGdnProj));
                    FP4_TRY(prodx(g.qkv, nullptr, false, X, proj + kOffM, kGdnProj));
                    FP4_TRY(prodx(g.z, nullptr, false, X, proj + kOffZ, kGdnProj));
                    count(1, 4);
                }
                // a wide round: prep_wide hands each row to the window as it lands (-21 us per layer at 128 rows).
                // Graphs whose drafter block serves 2..32 slots only ever run windows of several slots, where prep() is
                // faster (16 x 4 rows: 336 against 355 us per round); g_wide and g_wided also run one-slot wide copy
                // rounds and keep prep_wide.
                if (many && draft_slots <= 1) {
                    gdn::Layer Lw = g.L;
                    Lw.ready = gdn_ready + static_cast<size_t>(gdn_index[l]) * rows_max * gdn::kReadyFlags;
                    FP4_CUDA(gdn::prep_wide(Lw, rows, s));
                    FP4_CUDA(gdn::window(Lw, s));
                } else {
                    FP4_CUDA(gdn::prep(g.L, rows, s));
                    FP4_CUDA(gdn::window(g.L, s));
                }
                FP4_TRY(round_z(r, gdn::kValue, g.out8, g.out));
                FP4_TRY(prodx(g.out, &g.out8, true, r, Y, kH));
                count(1, x16 && !(g.out8.w && a8) ? 4 : 3);
            }
        } else if (fam & kQsa) {
            const QsaLayer& a = qsa[qsa_index[l]];
            // a part converted to K8 runs prod8, the others their BF16 product
            FP4_TRY(prodx(a.q, &a.q8, false, X, q));
            FP4_TRY(prodx(a.k, &a.k8m, false, X, k));
            FP4_TRY(prodx(a.v, &a.v8, false, X, v));
            FP4_TRY(prodx(a.ik, nullptr, false, X, ik));
            FP4_CUDA(qsa::forward(a.L, rows, s));
            if (!a.L.out16) FP4_TRY(round_z(u, qsa::kOut, a.o8, a.o));   // out16: the merge wrote Z16
            FP4_TRY(prodx(a.o, &a.o8, true, u, Y));
            count(2, x16 && !(a.o8.w && a8) ? 11 : 10);
        }
        FP4_TRY(hc_read(hc_mlp[l], hc::Source::kFold));
        if (debug) FP4_TRY(tap({Wv, taps.w_mlp + 4 * l, 4}));
        if (fam & kMoe) {
            kern::MoeLayer M = moe[l];
            if (debug) M.force = force_dev + 8 * l;
            if (many && moe_mid && rows <= kern::kMoeMidRows) {   // 33..64 rows: moe() on its 64-row scratch (no route copy)
                FP4_CUDA(kern::moe(M, X, kH, Y, kH, rows, nlive, moe_s, s));
                count(3, 4);
            } else if (many) {   // moe_prompt equals moe() per row; no route copy (the model view skips wide rounds)
                kern::MoePromptScratch mps = moe_ps;   // the shared expert's gate+up on its branch (moe_side)
                if (moe_side.get()) mps.side = moe_side.get(), mps.fork = moe_ev.fork, mps.join = moe_ev.join;
                FP4_CUDA(kern::moe_prompt(M, X, kH, Y, kH, rows, nlive, mps, s));
                count(3, 8);
            } else {
                if (full && !debug) M.route = route_dev + 8 * l, M.route_ld = kLayers * 8;   // [row][layer][rank]
                FP4_CUDA(kern::moe(M, X, kH, Y, kH, rows, nlive, moe_s, s));
                count(3, 4);   // start (router + top-k + shared gate+up), routed gate+up, down, shared down
            }
            if (xstat_dev && full && !debug && !many)
                FP4_TRY(tap({reinterpret_cast<const float*>(moe_s.idx), reinterpret_cast<float*>(xstat_dev) + l * kMaxWindow * 8,
                             rows * 8}));
        }
        if (debug) {
            FP4_TRY(tap({R, taps.R + static_cast<size_t>(l) * kW, kW}, {Y, taps.Y + static_cast<size_t>(l) * kH, kH},
                        {moe_s.w, taps.wts + 8 * l, 8}));
            FP4_TRY(tap({reinterpret_cast<const float*>(moe_s.idx), taps.idx + 8 * l, 8}));
        }
        if (l == 0 && (fam & kPle)) {
            ple::Gather g = ple_gather;
            g.rows = ctl_gpu->prow, g.nrows = nlive, g.e = ple_e, g.staged = stage_w_dev;
            FP4_CUDA(ple::gather_rows(g, rows, s));
            if (many) {
                FP4_CUDA(kern::prod_rows(ple_key, kern::XFmt::x16, ple_e, kH, ple_K, kW, rows, nlive, s));
                FP4_CUDA(kern::prod_rows(ple_value, kern::XFmt::x16, ple_e, kH, ple_V, kH, rows, nlive, s));
            } else {
                FP4_CUDA(kern::prod(ple_key, kern::XFmt::x16, ple_e, kH, ple_K, kW, rows, nlive, s));
                FP4_CUDA(kern::prod(ple_value, kern::XFmt::x16, ple_e, kH, ple_V, kH, rows, nlive, s));
            }
            ple::Mix m = ple_mix;
            m.rows = ctl_gpu->prow, m.nrows = nlive;
            FP4_CUDA(ple::mix_rows(m, rows, s));
            count(4, 4);
        }
    }
    if (full) {
        FP4_TRY(hc_read(hc_mixer, hc::Source::kFold));
        if (debug) FP4_TRY(tap({X, taps.h, kH}));
        if (fam & kHead) {
            kern::HeadOut ho;
            ho.logits = logits, ho.ldl = kVocab;
            ho.argmax = head_dev->argmax, ho.max_logit = head_dev->max_logit, ho.lse = head_dev->lse;
            ho.top_id = head_dev->top_id, ho.top_logit = head_dev->top_logit, ho.top_logprob = head_dev->top_logprob;
            if (many) {   // the head in 32-row slices: a row's bits never depend on the other rows (head2.h)
                // The approximate head's screen (286 MB) once for all rows, not once per slice: the same y per row
                // (head2_screen_rows), then each slice skips its own screen product.
                const bool screened = (stage2g & kStageHead) && head2m.approx > 0 && head_x16w;
                if (screened)
                    FP4_CUDA(kern::head2_screen_rows(head2m, X, kH, rows, nlive, logits, kVocab, head_x16w, s, true, head_pmax));
                for (int g = 0; g * 32 < rows; ++g) {
                    const size_t r0 = static_cast<size_t>(g) * 32;
                    kern::HeadOut hs = ho;
                    hs.logits = logits + r0 * kVocab;
                    hs.argmax = head_dev->argmax + r0, hs.max_logit = head_dev->max_logit + r0, hs.lse = head_dev->lse + r0;
                    hs.top_id = head_dev->top_id + r0 * kTopK, hs.top_logit = head_dev->top_logit + r0 * kTopK;
                    hs.top_logprob = head_dev->top_logprob + r0 * kTopK;
                    if (stage2g & kStageHead)
                        FP4_CUDA(kern::head2(head2m, kern::XFmt::f32, X + r0 * kH, kH, 32, &ctl_gpu->hn[g], kTopK,
                                             ctl_gpu->hk + r0, ctl_gpu->hfull + r0, hs, nullptr, head_scratch, s, true,
                                             screened, nullptr, nullptr,
                                             screened ? head_pmax + r0 * kern::kHead2Pieces : nullptr));
                    else
                        FP4_CUDA(kern::head(lm_head, kern::XFmt::f32, X + r0 * kH, kH, 32, &ctl_gpu->hn[g], kTopK, hs,
                                            head_scratch, s));
                }
                count(5, rows / 32 * (screened ? 9 : 10) + (screened ? 2 : 0));
            } else if (stage2g & kStageHead) {
                if (debug)
                    FP4_CUDA(kern::head2_full(head2m, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ho, head_scratch, s, true,
                                              ctl_gpu->hfull));
                else
                    FP4_CUDA(kern::head2(head2m, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ctl_gpu->hk, ctl_gpu->hfull, ho,
                                         nullptr, head_scratch, s, true, false, mask_dev, bits_dev));
                count(5, head2m.approx ? 10 : 9);
            } else {
                FP4_CUDA(kern::head(lm_head, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ho, head_scratch, s));
                count(5, 3);
            }
            if (!debug) {
                AcceptArgs a;
                a.slots = ctl_gpu->acc, a.max_slots = ws, a.ids = ctl_gpu->ids;
                a.argmax = head_dev->argmax, a.top_id = head_dev->top_id, a.top_logit = head_dev->top_logit;
                a.history = history_dev, a.ld_history = opt.max_context;
                a.gdn_keep = &ctl_gpu->gslot[0].keep, a.gdn_stride = sizeof(gdn::Slot) / 4;
                a.qsa_keep = &ctl_gpu->qslot[0].keep, a.qsa_stride = sizeof(qsa::Slot) / 4;
                a.out = acc_dev;
                if (drafter) a.ring_end = ring_end, a.draft_slot = dslot, a.qtab = qtab;
                a.gdn_take = &ctl_gpu->gslot[0].take, a.qsa_take = &ctl_gpu->qslot[0].take;
                a.drow = reinterpret_cast<int32_t*>(ctl_gpu->drow);
                if (opt.ultra_accept_k > 0)   // Ultra mode's lossy acceptance (greedy rows; kernels.h)
                    a.relax_k = opt.ultra_accept_k, a.relax_lnalpha = static_cast<float>(std::log(opt.ultra_accept_alpha));
                if (opt.ultra_accept_sampled_k > 0)   // ... and of sampled rows
                    a.relax_s_k = opt.ultra_accept_sampled_k,
                    a.relax_s_alpha = static_cast<float>(opt.ultra_accept_sampled_alpha);
                FP4_CUDA(accept(a, s));
                count(5, 1);
                if (tree)   // a kept leaf's PLE ring row into its slot's ring
                    FP4_CUDA(leaf_ring(ctl_gpu->leaf, &ctl_gpu->nl, leaf_cap, ring, ring_rows, kW, true,
                                       &ctl_gpu->qslot[0].take, sizeof(qsa::Slot) / 4, s));
            }
        }
        // No GDN commit here: the kept rows are replayed by the slot's next window (lazy commit) or a flush.
    }
    if (fam & kQsa) {
        // TAIL commit; it reads keep (written by the accept) after griddepcontrol.wait.
        qsa::Commit cm{ctl_gpu->qslot, ws, tail, rwin, qsa::scratch_rwin(rows_max), leaf_kv, qsa::kLeafKvBytes, kv_pool,
                       pages_dev, ld_pages, kv8};
        cm.ikey16 = ikey16, cm.ikey16_leaf = kv_pages;   // Key16: a kept leaf's copy too
        FP4_CUDA(qsa::commit(cm, s));
        count(2, 1);
    }
    if (with_drafter) {
        // DFlash 2 ring commit of the window's rows: in a round only rows below ring_end (the kept ones) land;
        // the prompt form keeps every row.
        // A wide round commits in 32-row slices (kDraftMaxCommit; rows are independent and gated by ring_end), a
        // 128-row one as one pass (as the read's ring commit, kRingPassMin: fc and k|v read once, not per slice;
        // every row's cells as the slices'), all live rows from dc_n; its work in ring_work, which only the read's
        // ring graph uses besides, on the same stream.
        if (many && ring_pass && rows >= kRingPassMin * kern::kDraftMaxCommit) {
            FP4_CUDA(kern::draft_commit_rows(dmodel, rings, reinterpret_cast<const uint16_t*>(dtaps), kTapLd, ctl_gpu->drow, rows,
                                             &ctl_gpu->dc_n, full ? ring_end : nullptr, ring_work, draft_scratch, s));
            count(6, 8);
        } else {
            for (int c = 0; c * kern::kDraftMaxCommit < rows; ++c) {
                const int r0 = c * kern::kDraftMaxCommit, nc = std::min(rows - r0, kern::kDraftMaxCommit);
                const int* cnt = many ? &ctl_gpu->dcn[c] : &ctl_gpu->dc_n;
                // f16 taps: the fc product reads them once per CTA
                FP4_CUDA(kern::draft_commit(dmodel, rings, reinterpret_cast<const uint16_t*>(dtaps) + static_cast<size_t>(r0) * kTapLd,
                                            kTapLd, ctl_gpu->drow + r0, nc, cnt, full ? ring_end : nullptr, draft_scratch, s));
            }
            count(6, 13);
        }
        // The block for the first draft_slots slots' new anchors -> drafts and shares (mapped): one draft_round call
        // for all of them (kern/draft: above 4 slots its products run as tiles, each weight read once), the live
        // count from ds_n.
        // More than kDraftSlotsPerCall (a many-row window of several slots): a second call for the slots beyond,
        // its count from ds_n2; a slot's drafts have the same bits for any call size (draft.h).
        if (full && draft_slots > 0) {
            const int n1 = std::min(draft_slots, kDraftSlotsPerCall);
            kern::DraftOut o{dout_ids_dev, dout_q_dev, dout_alt_dev, dout_altq_dev, ctl_gpu->dsamp, qtab};
            FP4_CUDA(kern::draft_round(dmodel, rings, reinterpret_cast<const kern::DraftSlot*>(dslot), n1,
                                       &ctl_gpu->ds_n, o, draft_scratch, s));
            count(6, 92);
            if (draft_slots > n1) {
                constexpr size_t h = kDraftSlotsPerCall;
                kern::DraftOut o2{dout_ids_dev + h * kDraftCount, dout_q_dev + h * kDraftCount, dout_alt_dev + h * kDraftAlt,
                                  dout_altq_dev + h * kDraftAlt, ctl_gpu->dsamp + h, qtab};
                FP4_CUDA(kern::draft_round(dmodel, rings, reinterpret_cast<const kern::DraftSlot*>(dslot) + h,
                                           draft_slots - n1, &ctl_gpu->ds_n2, o2, draft_scratch, s));
                count(6, 92);
            }
        }
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// Whether a chunk graph keeps y, the output of a block, as BF16 rows: the K8 chunks with BF16 streams, except those of so few
// rows that their K8 products are decode's 32-row loops (k8_loop_rows), which write f32.
bool Core::Impl::chunk_y16(int rows, bool score, bool nv4) const {
    return prompt_y16 && !nv4 && (!score || score_k8) && rows > std::max(opt.k8_loop_rows, 32);
}

// The rows of the largest chunk graph that keeps y in f32, among those init() captures.
int Core::Impl::chunk_y32_rows() const {
    int most = 0;
    for (int b = 0; b < chunk_graphs; ++b) {
        const int rows = kChunkBuckets[b], before = b ? kChunkBuckets[b - 1] : 0;
        const bool nv4 = (prompt_k8 && before < k8_min) || (joint_nv4 && before < kJointRows);
        if (nv4 || !chunk_y16(rows, false, false) || (opt.score && !chunk_y16(rows, true, false))) most = rows;
    }
    return most;
}

// One prompt chunk of `rows` = the bucket's capacity: layer by layer over the whole chunk with the chunk
// kernels (hc::read_chunk, prod_rows tiles, gdn::chunk, qsa::prompt, moe_prompt, PLE gather_grid / mix_rows), every
// row kept, no head; then the TAIL commit. With the drafter, the taps of the rows that belong to the prompt's last
// kDraftReach positions go to taps_ring (ChunkControl::tap_off); record_ring() commits them.
// Layers l0 .. l1 - 1 only: one part of a chunk read in sub-graphs; the streams and the other chunk buffers carry
// the rows from one part to the next, and the TAIL commit runs with the last part.
// l1 == 0: only layer 0 up to its n-gram rows. A graph from l0 == 0 on goes on from there: launch_chunk runs the two.
Result<void> Core::Impl::record_chunk(int rows, int l0, int l1, bool score, bool nv4, bool joint) {
    // prompt_k8: a matrix with both forms runs its K8 form here (score mode: NVFP4, the windows' form, unless
    // QWEN4_SCORE_FORM=prompt; nv4: the NVFP4 chunks of short reads, prompt_k8_min); nvfp4(m, m8): this chunk runs m
    // as NVFP4
    const bool pk8 = prompt_k8 && !nv4 && (!score || score_k8);
    // prompt_r16: the K8 chunks keep the streams in BF16 (cR16). Every reader and writer of the streams in this graph
    // takes the same form: the hc reads (hc.h Read::R16) and layer 0's PLE mix (ple.h Mix::R16), which round y to BF16.
    // Nothing of R or y crosses a chunk's border (the next chunk starts from the embedding), only the part graphs of one
    // chunk carry them.
    const bool r16 = prompt_r16 && pk8;
    if (!r16 && cr16_only) return fail("record_chunk: f32 streams in a BF16-sized buffer (prompt_r16)");
    // chunk_y16: every writer of y stores it rounded to BF16 (yb, yo) and the same readers take it so. A writer that has
    // only f32 outputs gets no rows (y32) and refuses.
    const bool y16 = chunk_y16(rows, score, nv4);
    if (!y16 && rows > y32_rows) return fail("record_chunk: {} rows of y in f32, room for {}", rows, y32_rows);
    float* const y32 = y16 ? nullptr : cY;
    uint16_t* const yb = y16 ? cY16 : nullptr;
    const kern::Y16 yo{yb, kH, 0, true};
    if (joint && score) return fail("record_chunk: score mode reads one sequence");
    // the slot tables the kernels scan: a joint chunk's sequences, else the one
    const int ms = joint ? joint_slots : 1;
    cudaStream_t s = stream.get();
    const int* nlive = &cctl_gpu->nrows;
    static_assert(sizeof(ChunkControl) % 4 == 0);
    const bool first = l1 == 0;
    if (first || l0 > 0)   // (a graph that goes on in layer 0 finds the copy of the one before it)
        FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(cctl_dev), reinterpret_cast<int32_t*>(cctl_gpu),
                            static_cast<int>(sizeof(ChunkControl) / 4), s));
    using kern::XFmt;
    // The read writes `mixed` already rounded for the products that read it (hc::Read::mixed_bf16 / mixed_f16, the
    // same values as prod_round_rows): bf16 rows into cx16 (GDN / QSA input products, the score head) or bf16 + f16
    // rows into the MoE scratch; the f32 rows (cX) only where a tap reads them.
    // what cq8 / cqs hold of the current hc read's rows: int8 rows with a scale per 32 values, or one per row (K8Matrix::rot)
    enum class Codes { none, groups, rows } cq8x = Codes::none;
    const uint16_t* cxh = nullptr;   // dense_w4: f16 rows of the current product input (NVFP4 matrices read these)
    // q8: also the K8 products' int8 rows into cq8 / cqs (xb nullptr: their bf16 rows are then nowhere in memory), with
    // one scale per row where q8_row. x4_s > 0: the routed experts' k4x2 rows with this unit into the MoE scratch's xq (xh
    // nullptr)
    // zw: the MoE block's gate vector, whose products with the rows go where the router's logits will be
    auto hc_read = [&](const hc::Module& m, hc::Source src, bool f32, uint16_t* xb, uint16_t* xh, bool q8 = false,
                       bool q8_row = false, float x4_s = 0.f, const void* zw = nullptr) -> Result<void> {
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = r16 ? nullptr : cR, rd.y = y32, rd.w_in = cWv, rd.emb = embed;
        rd.R16 = r16 ? cR16 : nullptr, rd.y16 = yb;
        rd.hc2 = r16 ? hc2 : 0;   // prompt_hc2: the faster chunk kernels (hc.h Read::hc2)
        rd.emb_x = emb_x;   // image rows: ids >= kVocab (job_fill_chunk)
        rd.ids = cctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = f32 ? cX : nullptr, rd.w_out = cWv, rd.nrows = nlive, rd.work = hc_cwork;
        if (&m != &hc_mixer) rd.mixed_off = &cctl_gpu->tap_off;   // the taps want the prompt's last rows, the score head every row
        rd.mixed_bf16 = xb, rd.mixed_f16 = xh;
        if (q8) rd.q8 = cq8, rd.qs8 = cqs, rd.q8_row = q8_row;
        if (x4_s > 0.f) rd.x4 = moe_ps.xq, rd.x4_s = x4_s;
        if (zw) rd.dot_w = static_cast<const uint16_t*>(zw), rd.dot = moe_ps.logits + kern::kMoeExperts, rd.ld_dot = kern::kMoeLogitsLd;
        cq8x = !q8 ? Codes::none : q8_row ? Codes::rows : Codes::groups;
        cxh = xh;
        return gpu::check(hc::read_chunk(rd, rows, s), "hc::read_chunk");
    };
    // QWEN4_GATE_DFAKE (score mode, K8 chunks): the candidates' input rows (cx16) in the emulated form into dq16 (dfa),
    // and their products on those rows: K8 weights with bf16 activations, or (dfw) the BF16 matrices holding MXFP8
    // values on the BF16 product's tiles. No row gate behind the scan (the rows are rounded first).
    const bool dfake = score && pk8 && (dfa || dfw);
    const bool dfake8 = dfake && !dfw;   // the K8 products too (mx8, i8g32); with dfw gdn out_proj stays W8A8
    // prompt_qfuse: the scan / the attention write out_proj's / o_proj's int8 group rows into cq8 / cqs themselves
    // (the bytes quant8 would make of their bf16 rows; no bf16 rows then, so not while hacc or QWEN4_GATE_DFAKE read
    // them)
    const bool qf = qfuse && !dfake8 && hess.empty();
    const bool qf_hc = qf && qfuse_hc && !dfake && r16 && hc2 >= 3;   // the hc reads too (hc.h Read::q8, x4)
    const uint16_t* dfx = dfa ? dq16 : cx16;
    auto fake_rows = [&](int K) -> Result<void> {
        if (!dfa) return {};
        return gpu::check(kern::mx8_fake_rows(dfa, cx16, K, dq16, K, K, rows, nlive, s), "mx8_fake_rows");
    };
    auto prod16 = [&](const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
        if (dfake && dfw && std::find(dfw_m.begin(), dfw_m.end(), m.w) != dfw_m.end()) {
            FP4_TRY(fake_rows(m.K));
            return gpu::check(kern::prod_rows(m, XFmt::x16, dfx, m.K, y, ldy, rows, nlive, s), "prod_rows (dfake)");
        }
        if (m.fmt == kern::WFmt::nvfp4)
            return gpu::check(kern::prod_rows(m, XFmt::x16, cxh, m.K, y, ldy, rows, nlive, s), "prod_rows (w4)");
        return gpu::check(kern::prod_rows(m, XFmt::x16, cx16, m.K, y, ldy, rows, nlive, s), "prod_rows");
    };
    // dense_w4's out_proj / o_proj: gdn::chunk / qsa::prompt wrote their input rows into cx16 as f16(bf16(r / u))
    // (Layer::out16_h), the rows decode makes from the f32 r / u (prod_round_rows_bh); then the NVFP4 tiles
    auto prod4o = [&](const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
        cxh = cx16;
        return prod16(m, y, ldy);
    };
    // K8 reads the same bf16 rows (same rounding, k8.h); above k8_loop_rows rows its int8 tiles (no scratch)
    // dense_a8: cx16 quantized once into cq8 / cqs (per hc read, and per GDN r / QSA u), then the int8 tiles
    auto quant8 = [&](int K) -> Result<void> {
        return gpu::check(kern::prod8g_quantize(XFmt::x16, cx16, K, K, cq8, K, cqs, rows, nlive, s, true),
                          "prod8g_quantize");
    };
    auto prod8d = [&](const kern::K8Matrix& m, float* y, int ldy) -> Result<void> {   // dfake: K8 x emulated rows
        FP4_TRY(fake_rows(m.K));
        return gpu::check(kern::prod8_rows(m, dfx, m.K, y, ldy, rows, nlive, s, true, nullptr,
                                           kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                          "prod8_rows (dfake)");
    };
    // mz: prompt_mz16's f16 outputs (only where prod8g_y16_ok says so; prompt_wht's product: always)
    auto prod8x = [&](const kern::K8Matrix& m, float* y, int ldy, const kern::Y16& mz = {}, const kern::Y8& mzb = {}) -> Result<void> {
        if (dfake8) return prod8d(m, y, ldy);
        if (m.rot) {   // prompt_wht
            if (cq8x != Codes::rows)
                FP4_TRY(gpu::check(kern::k8r_rows(cx16, m.K, m.K, cq8, m.K, cqs, rows, nlive, s), "k8r_rows"));
            cq8x = Codes::rows;
            return gpu::check(kern::k8r_prod(m, cq8, m.K, cqs, y, ldy, rows, nlive, s, true, mz, mzb), "k8r_prod");
        }
        if (a8) {
            if (cq8x != Codes::groups) FP4_TRY(quant8(m.K));
            cq8x = Codes::groups;
            return gpu::check(kern::prod8g_rows(m, cq8, m.K, cqs, y, ldy, rows, nlive, s, true,
                                                kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr, mz),
                              "prod8g_rows");
        }
        return gpu::check(kern::prod8_rows(m, cx16, m.K, y, ldy, rows, nlive, s, true, nullptr,
                                           kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                          "prod8_rows");
    };
    // prompt_out64: the out_proj / o_proj rows as codes with a whole-number step per 64 values, the steps (a quarter of the group
    // scales' bytes) in cqs' place
    const bool o64 = out64 && pk8;
    uint16_t* const cqm = reinterpret_cast<uint16_t*>(cqs);
    auto prod64 = [&](const kern::K8Matrix& m, const kern::StepUnit& u, const kern::RowGate* gate) -> Result<void> {
        cq8x = Codes::none;
        return gpu::check(kern::k8m_prod(m, cq8, m.K, cqm, rows, u, y32, kH, rows, nlive, s, true, gate, yo), "k8m_prod");
    };
    // the out_proj / o_proj input (r / u in cx16): a new quantization
    auto prod8o = [&](const kern::K8Matrix& m, const kern::StepUnit& u) -> Result<void> {
        if (dfake8) return prod8d(m, y32, kH);
        if (o64) {
            FP4_TRY(gpu::check(kern::k8m_rows(cx16, m.K, m.K, u, cq8, m.K, cqm, rows, rows, nlive, s), "k8m_rows"));
            return prod64(m, u, nullptr);
        }
        FP4_TRY(quant8(m.K));
        cq8x = Codes::none;
        return gpu::check(kern::prod8g_rows(m, cq8, m.K, cqs, y32, kH, rows, nlive, s, true,
                                            kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr, yo),
                          "prod8g_rows (out)");
    };
    // QWEN4_W4_HESS (hess_init): H += X^T X of the bf16 rows in cx16 (the layer's input, which = 0, or the input of
    // its out_proj / o_proj, which = 1) or in the MoE scratch (the shared expert's xb, which = 2, and hs, which = 3)
    auto hacc = [&](int l, int which, int K, const uint16_t* x = nullptr) -> Result<void> {
        if (hess.empty()) return {};
        const int i = hess_at[l][which];
        if (i < 0) return {};
        return gpu::check(hess_accum(x ? x : cx16, K, K, nlive, rows, hess[i].H, hess_n + i, s), "hess_accum");
    };
    int tap_k = 0;
    while (tap_k < 5 && kern::kDraftTapLayers[tap_k] < l0) ++tap_k;
    auto nvfp4 = [&](const kern::ProdMatrix& m, const kern::K8Matrix& m8) {
        return m.fmt == kern::WFmt::nvfp4 && !(pk8 && m8.w);
    };
    const kern::K8Matrix no8{};
    // The gate+up on its branch reads the rows of the MLP hc read (xb or xh) and writes hs, and the shared down waits for
    // it: nothing of the branch outlives the MoE block, so the shared scratch's phases (share_plan) hold.
    kern::MoePromptScratch mps = moe_ps;
    mps.xr = cq8, mps.xrs = cqs;   // free from the last attention product's end to the next layer's read
    if (moe_side.get() && rows <= kMoeSideRows) mps.side = moe_side.get(), mps.fork = moe_ev.fork, mps.join = moe_ev.join;
    // The dead end: without the head (score mode) nothing reads the streams cR, the block outputs cY or the MoE scratch
    // after a chunk graph that ends with the last layer (the next chunk starts from the embedding, the taps are layers
    // 20..36, PLE folds after layer 0). So the last attention layer only writes its K, V cells, raw index keys and
    // group keys (qsa::prep's KV-only form, the same kernel and bits as qsa::prompt's prep) and skips q, the attention
    // output, o_proj, the MLP read and the MoE block. Kept whole while QWEN4_W4_HESS collects (hacc reads u, xb and
    // hs).
    const bool tail_dead = !score && l1 == kLayers && hess.empty();
    for (int l = l0; l < (first ? 1 : l1); ++l) {
        if (l == 0 && !first) {   // the n-gram rows and what is left of layer 0
            ple::Gather pg = ple_gather;
            pg.rows = cctl_gpu->prow, pg.nrows = nlive, pg.e = cple_e, pg.staged = stage_c_dev;
            FP4_CUDA(ple::gather_grid(pg, rows, kGatherCtas, s));
            FP4_CUDA(kern::prod_rows(ple_key, XFmt::x16, cple_e, kH, cple_K, kW, rows, nlive, s));
            FP4_CUDA(kern::prod_rows(ple_value, XFmt::x16, cple_e, kH, cple_V, kH, rows, nlive, s));
            // (one sequence, or a joint chunk's one after the other: each one's rows are neighbours, as mix_rows wants them)
            ple::Mix m = ple_mix;
            m.rows = cctl_gpu->prow, m.nrows = nlive;
            m.R = r16 ? nullptr : cR, m.y = y32, m.w_in = cWv, m.K = cple_K, m.V = cple_V;
            m.R16 = r16 ? cR16 : nullptr, m.y16 = yb;   // prompt_r16: the hc reads' BF16 streams
            FP4_CUDA(ple::mix_rows(m, rows, s));
            continue;
        }
        const bool tap = drafter && tap_k < 5 && l == kern::kDraftTapLayers[tap_k];
        // dense_w4: the NVFP4 in-projections read f16 rows: a GDN layer's only product is in_proj (f16 into cx16, no
        // bf16 rows); an attention layer's q / k (NVFP4) read f16 rows in the MoE scratch's xh (free until the MLP
        // read), its v / index key (BF16 or K8) the bf16 rows in cx16
        uint16_t *xb = cx16, *xh = nullptr;
        if (kind[l] == model::LayerKind::gdn ? nvfp4(gdn[gdn_index[l]].in, gdn[gdn_index[l]].in8) : false) xb = nullptr, xh = cx16;
        else if (kind[l] != model::LayerKind::gdn) {
            const QsaLayer& a = qsa[qsa_index[l]];
            if (!(pk8 && a.in8.w) && (nvfp4(a.q, a.q8) || nvfp4(a.k, a.k8m) || nvfp4(a.v, a.v8) || nvfp4(a.ik, no8)))
                xh = moe_ps.xh;
        }
        // the int8 rows straight from the read, where only K8 products would read the bf16 ones
        auto reads_bf16 = [&](const kern::ProdMatrix& m, const kern::K8Matrix& m8) {
            return m.fmt != kern::WFmt::nvfp4 && !m8.w;
        };
        bool q8 = qf_hc && xb, q8_row = false;
        if (kind[l] == model::LayerKind::gdn) {
            const kern::K8Matrix& in8 = gdn[gdn_index[l]].in8;
            q8 = q8 && in8.w, q8_row = in8.rot != 0;
        } else {
            const QsaLayer& a = qsa[qsa_index[l]];
            const bool one = pk8 && a.in8.w;   // nothing but in8 reads the rows
            q8_row = (one ? a.in8 : a.q8).rot != 0;
            const auto other = [&](const kern::K8Matrix& m8) { return m8.w && (m8.rot != 0) != q8_row; };   // the read makes one kind
            if (!one && (reads_bf16(a.q, a.q8) || reads_bf16(a.k, a.k8m) || reads_bf16(a.v, a.v8) || reads_bf16(a.ik, no8) ||
                         other(a.q8) || other(a.k8m) || other(a.v8)))
                q8 = false;
        }
        FP4_TRY(hc_read(hc_attn[l], l == 0 ? hc::Source::kEmbed : l == 1 ? hc::Source::kStreams : hc::Source::kFold, tap,
                        q8 ? nullptr : xb, xh, q8, q8_row));
        FP4_TRY(hacc(l, 0, kH));
        if (tap) {
            FP4_CUDA(tap_rows(cX, reinterpret_cast<uint16_t*>(taps_ring) + tap_k * kH, kTapLd, nlive, rows,
                              &cctl_gpu->tap_off, tap_cap, s));
            ++tap_k;
        }
        if (kind[l] == model::LayerKind::gdn) {
            const GdnLayer& g = gdn[gdn_index[l]];
            // prompt_mz16: m and z as f16 rows in the place of the f32 ones (each row's first half of it, the same row
            // stride), so cproj and the shared scratch keep their layout; a and b stay f32
            const bool k8in = g.in8.w && !nvfp4(g.in, g.in8), mz = mz16 && pk8;
            const bool mzr = mz && k8in && a8 && !dfake8 && (g.in8.rot || kern::prod8g_y16_ok(g.in8, rows));
            const bool mzb = mzr && g.in8.turned >= 0;   // prompt_mz8: m and z in bytes, rows packed: [a|b] f32, the bytes, m's steps
            const kern::Y16 mzo = mzr && !mzb ? kern::Y16{reinterpret_cast<uint16_t*>(cproj + kOffM), 2 * kGdnProj, kOffM} : kern::Y16{};
            kern::Y8 mzc;
            if (mzb) {
                mzc.p = reinterpret_cast<uint8_t*>(cproj + static_cast<size_t>(rows) * kOffM), mzc.ld = gdn::kQkv + gdn::kValue;
                mzc.step = reinterpret_cast<uint16_t*>(mzc.p + static_cast<size_t>(rows) * mzc.ld), mzc.ld_step = rows;
                mzc.gates = gdn::kQkv;
            }
            if (k8in) {
                FP4_TRY(prod8x(g.in8, cproj, mzb ? kOffM : kGdnProj, mzo, mzc));
            } else if (g.fused) {
                FP4_TRY(prod16(g.in, cproj, kGdnProj));
            } else {
                FP4_TRY(prod16(g.a, cproj + kOffA, kGdnProj));
                FP4_TRY(prod16(g.b, cproj + kOffB, kGdnProj));
                FP4_TRY(prod16(g.qkv, cproj + kOffM, kGdnProj));
                FP4_TRY(prod16(g.z, cproj + kOffZ, kGdnProj));
            }
            // out_proj behind the scan (row gate): the scan publishes its finished rows, the product's first tiles run
            // on the 16 SMs the scan leaves free. The tile paths only (the K8 32-row slices of small chunks wait for
            // the whole scan).
            unsigned* gw = cgate + static_cast<size_t>(gdn_index[l]) * kGateWords;
            // W8A8 out_proj: behind the scan too, through a gated quantization (prod8g_quantize_gated publishes its
            // progress in words kGateQuant.. of the layer's gate block, its product's exits in word kGateQuantExit)
            const bool o4 = nvfp4(g.out, g.out8);   // prompt_k8: out8 (K8) instead of the NVFP4 out
            const kern::K8Matrix& go8 = o4 ? no8 : g.out8;
            const bool out8 = go8.w && a8;
            const bool gq8 = out8 && qf && qfuse_gdn;   // the scan writes cq8 / cqs (gdn::Layer::q8)
            // (dense_w4: the NVFP4 tiles behind the gate, prod_rows_gated, on the f16 rows the scan writes)
            const bool gated = !dfake8 && rows > (go8.w ? std::max(opt.k8_loop_rows, 32) : 32) && !(out8 && o64 && !gq8);
            gdn::Layer Lc = g.Lc;
            Lc.max_slots = ms;
            if (gated) Lc.done = gw;
            Lc.out16_h = Lc.out16_h && o4;   // the K8 out reads bf16 rows
            if (gq8) Lc.q8 = cq8, Lc.ld_q8 = g.out8.K, Lc.qs8 = cqs;
            if (gq8 && o64) Lc.qm8 = cqm, Lc.ld_qm8 = rows, Lc.qu8 = g.out_unit;
            if (mzb) {
                Lc.ld_a = Lc.ld_b = kOffM;
                Lc.mz8 = mzc.p, Lc.ld_mz8 = mzc.ld, Lc.mstep = mzc.step, Lc.ld_mstep = mzc.ld_step;
            } else if (mzr) Lc.m16 = mzo.p, Lc.ld_m16 = mzo.ld, Lc.z16 = mzo.p + gdn::kQkv, Lc.ld_z16 = mzo.ld;
            else Lc.mz_round = mz;   // the same bits from the f32 rows
            // prompt_gdnc: the chunked (WY) form on tensor cores, same Layer, same outputs, other arithmetic; only in
            // the K8 chunks (pk8: reads of prompt_k8_min tokens and more, score mode with QWEN4_SCORE_FORM=prompt),
            // so short reads keep the windows' bits: a short read in another form changes the text written after it,
            // and the drafter kept 4.5 % fewer tokens per round in a test (prompt_k8_min)
            if (gdnc && pk8) FP4_CUDA(gdn::chunk_wy(Lc, s));
            else FP4_CUDA(gdn::chunk(Lc, s));   // r as bf16 rows into cx16 (out16)
            // the scan's words: one per (slot, value head); a joint chunk's finished slots hold kRowsDone, so the
            // smallest word is how far every slot whose rows a tile holds has come
            const kern::RowGate rg{gw, gdn::kHeads * ms, gw + kGateExit};
            if (o4 && !gated) {
                FP4_TRY(prod4o(g.out, y32, kH));
            } else if (gq8 && o64) {
                FP4_TRY(prod64(g.out8, g.out_unit, gated ? &rg : nullptr));
            } else if (gq8) {   // behind the scan's own row gate when gated: its rows are the codes
                cq8x = Codes::none;
                FP4_TRY(gpu::check(kern::prod8g_rows(g.out8, cq8, g.out8.K, cqs, y32, kH, rows, nlive, s, true,
                                                     kern::Prod8RowsLaunch{opt.k8_loop_rows}, gated ? &rg : nullptr, yo),
                                   "prod8g_rows (out_proj, q8)"));
            } else if (out8 && gated) {
                const kern::RowGate qg{gw + kGateQuant, 16, gw + kGateQuantExit};
                FP4_TRY(gpu::check(kern::prod8g_quantize_gated(cx16, g.out8.K, g.out8.K, cq8, g.out8.K, cqs, rows, nlive, rg,
                                                               qg, s, true),
                                   "prod8g_quantize_gated"));
                cq8x = Codes::none;
                FP4_TRY(gpu::check(kern::prod8g_rows(g.out8, cq8, g.out8.K, cqs, y32, kH, rows, nlive, s, true,
                                                     kern::Prod8RowsLaunch{opt.k8_loop_rows}, &qg, yo),
                                   "prod8g_rows (out_proj)"));
            } else if (out8) {
                FP4_TRY(prod8o(g.out8, g.out_unit));
            } else if (go8.w) {
                FP4_TRY(gpu::check(kern::prod8_rows(g.out8, cx16, g.out8.K, y32, kH, rows, nlive, s, true, nullptr,
                                                    kern::Prod8RowsLaunch{opt.k8_loop_rows}, gated ? &rg : nullptr),
                                   "prod8_rows (out_proj)"));
            } else if (gated) {
                FP4_TRY(gpu::check(kern::prod_rows_gated(g.out, cx16, g.out.K, y32, kH, rows, nlive, s, true, rg),
                                   "prod_rows_gated (out_proj)"));
            } else {
                FP4_TRY(prod16(g.out, y32, kH));
            }
            FP4_TRY(hacc(l, 1, gdn::kValue));
        } else {
            const QsaLayer& a = qsa[qsa_index[l]];
            auto pq = [&](const kern::K8Matrix& m8, const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
                return m8.w && !nvfp4(m, m8) ? prod8x(m8, y, ldy) : prod16(m, y, ldy);
            };
            const bool one = pk8 && a.in8.w;   // prompt_wht: q, k, v and index in one product, their columns side by side
            // prompt_mz16: those as f16 rows, each in the first half of its f32 row's place
            const bool in16 = one && mz16;
            auto half = [&](int c) { return reinterpret_cast<uint16_t*>(cproj) + c; };
            auto in_rows = [&](qsa::Layer& L) {
                if (!in16) return;
                auto at = [&](int c) { return reinterpret_cast<const float*>(half(c)); };
                L.in16 = true, L.q = at(kCq), L.k = at(kCk), L.v = at(kCv), L.ik = at(kCik);
                L.ld_q = L.ld_k = L.ld_v = L.ld_ik = 2 * kGdnProj;
            };
            if (tail_dead && l == kLayers - 1 && !tap) {
                // k, v and the index key as below (the first K8 product quantizes the same cx16 rows q would have)
                if (one) {
                    kern::K8Matrix kvi = a.in8;
                    kvi.M -= kCk, kvi.w += static_cast<size_t>(kCk) * kvi.K, kvi.scale += kCk;
                    FP4_TRY(prod8x(kvi, cproj + kCk, kGdnProj, in16 ? kern::Y16{half(kCk), 2 * kGdnProj, 0} : kern::Y16{}));
                } else {
                    FP4_TRY(pq(a.k8m, a.k, cproj + kCk, kGdnProj));
                    FP4_TRY(pq(a.v8, a.v, cproj + kCv, kGdnProj));
                    FP4_TRY(prod16(a.ik, cproj + kCik, kGdnProj));
                }
                qsa::Layer Lk = a.Lc;
                Lk.max_slots = ms;
                in_rows(Lk);
                // KV only: no queries, no index queries; no histogram (qsa::prep zeroes rows_cap rows, chist is prompt()'s)
                Lk.qn = nullptr, Lk.iq = nullptr, Lk.hist = nullptr;
                FP4_CUDA(qsa::prep(Lk, rows, s));
                continue;
            }
            if (one) {
                FP4_TRY(prod8x(a.in8, cproj + kCq, kGdnProj, in16 ? kern::Y16{half(kCq), 2 * kGdnProj, 0} : kern::Y16{}));
            } else {
                FP4_TRY(pq(a.q8, a.q, cproj + kCq, kGdnProj));
                FP4_TRY(pq(a.k8m, a.k, cproj + kCk, kGdnProj));
                FP4_TRY(pq(a.v8, a.v, cproj + kCv, kGdnProj));
                FP4_TRY(prod16(a.ik, cproj + kCik, kGdnProj));
            }
            const bool o4 = nvfp4(a.o, a.o8);   // prompt_k8: o8 (K8) instead of the NVFP4 o_proj
            qsa::Layer Lc = a.Lc;
            Lc.max_slots = ms;
            in_rows(Lc);
            if (joint) Lc.kg16_groups = kg16_groups;   // the selecting sequences' keys side by side (ckg16 holds them)
            Lc.out16_h = Lc.out16_h && o4;     // the K8 o_proj reads bf16 rows
            Lc.a16 = a16 && pk8;               // prompt_a16: only the K8 chunks (as prompt_gdnc), kv8 pages only
            Lc.kvshare = kvshare && Lc.a16;    // prompt_kvshare: overwrites ciq, dead once the rows have selected
            Lc.kvall = kvall && Lc.kvshare;    // prompt_kvall
            Lc.qn16 = Lc.kvshare;              // the same bits, half the bytes of the queries
            Lc.kvf16 = kvf16 && Lc.kvshare;    // prompt_kvf16
            Lc.sel8 = sel8 && Lc.a16;          // prompt_sel8
            if (Lc.kvshare) Lc.rot = cqn, Lc.ld_rot = qsa::kHeads * qsa::kDim;   // in the place of the queries they save
            const bool aq8 = qf && qfuse_attn && !o4 && a.o8.w;   // the attention writes cq8 / cqs (qsa::Layer::q8)
            if (aq8) Lc.q8 = cq8, Lc.ld_q8 = a.o8.K, Lc.qs8 = cqs;
            if (aq8 && o64) Lc.qm8 = cqm, Lc.ld_qm8 = rows, Lc.qu8 = a.o_unit;
            FP4_CUDA(qsa::prompt(Lc, rows, s));   // u as bf16 rows into cx16 (out16)
            for (int qi = 0; qi < kQdumpLayers; ++qi)
                if (qdump[qi] && !score && !joint && qsa_index[l] == kQdumpLayer[qi])
                    FP4_CUDA(dump_iq(Lc.iq, nlive, rows, &cctl_gpu->qslot[0].pos0, qdump[qi], qdump_rows, s));
            if (qsel_slot && !score && !joint) {
                FP4_CUDA(copy_words(Lc.sel, qsel_dump[qsa_index[l]], rows * 512, s));
                FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(&cctl_gpu->qslot[0]), qsel_slot,
                                    static_cast<int>(sizeof(qsa::Slot) / 4), s));
            }
            if (y16 && (o4 || !a.o8.w)) {   // no K8 form: the bf16 or f16 rows in cx16
                FP4_TRY(gpu::check(kern::prod_rows_bf16(a.o, cx16, a.o.K, yb, kH, rows, nlive, s), "prod_rows_bf16 (o_proj)"));
            } else if (o4) FP4_TRY(prod4o(a.o, y32, kH));
            else if (aq8 && o64) FP4_TRY(prod64(a.o8, a.o_unit, nullptr));
            else if (aq8) {
                cq8x = Codes::none;
                FP4_TRY(gpu::check(kern::prod8g_rows(a.o8, cq8, a.o8.K, cqs, y32, kH, rows, nlive, s, true,
                                                     kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr, yo),
                                   "prod8g_rows (o_proj, q8)"));
            } else if (a.o8.w && a8) FP4_TRY(prod8o(a.o8, a.o_unit));
            else if (a.o8.w && dfake8) FP4_TRY(prod8d(a.o8, y32, kH));
            else if (a.o8.w) {
                FP4_TRY(gpu::check(kern::prod8_rows(a.o8, cx16, a.o8.K, y32, kH, rows, nlive, s, true, nullptr,
                                                    kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                                   "prod8_rows (o_proj)"));
            } else FP4_TRY(prod16(a.o, y32, kH));
            FP4_TRY(hacc(l, 1, qsa::kOut));
        }
        kern::MoeLayer M = moe[l];
        // prompt_k4x2 / k4x1: the K8 chunks only
        M.a4 = !(k4x2 && pk8) ? 0 : (k4x1 >> l & 1) ? 2 : 1, M.two_min = kK4x1TwoMin;
        M.ysum = ysum && M.a4 == 1;
        M.x4_ready = qf_hc && M.a4 == 1 && !M.sh_gu4.w;   // (an NVFP4 shared expert reads the f16 rows)
        if (pk8) M.sh_gur = sh_gur[l];
        M.xr_ready = M.x4_ready && M.sh_gur.w;   // prompt_wht: the shared gate+up's int8 rows too
        const bool no_xb = M.xr_ready && M.sh_gur.M == kern::kMoeGurRouter;   // and the router reads them: nobody the bf16 rows
        FP4_TRY(hc_read(hc_mlp[l], hc::Source::kFold, false, no_xb ? nullptr : moe_ps.xb, M.x4_ready ? nullptr : moe_ps.xh, M.xr_ready,
                        true, M.x4_ready ? M.sx : 0.f, no_xb ? M.gate_vec : nullptr));
        FP4_TRY(hacc(l, 2, kH, moe_ps.xb));
        if (score) {   // score mode: routing given per row (or its own), the experts used recorded
            M.force = sio_dev.force + static_cast<size_t>(l) * chunk_cap * 8;
            FP4_CUDA(kern::moe_prompt(M, moe_ps.xb, moe_ps.xh, kH, y32, kH, rows, nlive, mps, s, true, yb));
            FP4_CUDA(copy_words(moe_ps.idx, sio_dev.experts + static_cast<size_t>(l) * chunk_cap * 8, rows * 8, s));
        } else {
            FP4_CUDA(kern::moe_prompt(M, moe_ps.xb, moe_ps.xh, kH, y32, kH, rows, nlive, mps, s, true, yb));
        }
        FP4_TRY(hacc(l, 3, kern::kMoeInner, moe_ps.hs));   // the shared expert's hs (bf16 for the K8 one)
    }
    if (first) return {};
    if (l1 == kLayers) {
        // a snapshot point inside this chunk (ChunkControl::snap > 0): its TAIL, from the slot's TAIL before the
        // commit below changes it (the GDN states were stored by gdn::chunk)
        if (stage_snap && !score && !joint)
            FP4_CUDA(snapshot_tail(&cctl_gpu->snap, &cctl_gpu->qslot[0].pos0, &cctl_gpu->qslot[0].state, tail, crwin,
                               qsa::scratch_rwin(chunk_cap), stage_snap + static_cast<size_t>(30) * gfl, s));
        qsa::Commit cm{cctl_gpu->qslot, ms, tail, crwin, qsa::scratch_rwin(chunk_cap)};
        cm.kv8 = kv8;
        FP4_CUDA(qsa::commit(cm, s));
    }
    if (score) {
        // Score mode: the final mixer and the head product on every row (the decode path's bits), in blocks of
        // kScoreBlock rows, then the selection. f32 rows too when the two-plane head reads them (cX below)
        FP4_TRY(hc_read(hc_mixer, hc::Source::kFold, (stage2g & kStageHead) != 0, cx16, nullptr));
        const kern::ProdMatrix head = kern::head_matrix(lm_head);
        for (int b = 0; b * kScoreBlock < rows; ++b) {
            const int hb = std::min(kScoreBlock, rows - b * kScoreBlock);
            const int32_t* bl = sio_dev.ctl + 1 + b;
            const uint16_t* xb = cx16 + static_cast<size_t>(b) * kScoreBlock * kH;
            if (stage2g & kStageHead) {   // the two-plane head's full pass (the decode path's full rows)
                // from the f32 rows, as decode: the head rounds them once to f16. The bf16 rows of cx16 would be
                // rounded twice (f32 -> bf16 -> f16) and give other logits than decode (gate_probe identity)
                const float* xf = cX + static_cast<size_t>(b) * kScoreBlock * kH;
                kern::HeadOut ho;
                ho.ldl = kVocab;
                ho.argmax = head_dev->argmax, ho.max_logit = head_dev->max_logit, ho.lse = head_dev->lse;
                ho.top_id = head_dev->top_id, ho.top_logit = head_dev->top_logit, ho.top_logprob = head_dev->top_logprob;
                kern::Head2 hx = head2m;   // score mode wants exact log-probabilities: never the approximate head
                hx.approx = 0, hx.screen = {};
                for (int g = 0; g * 32 < hb; ++g) {
                    ho.logits = slogits + static_cast<size_t>(g) * 32 * kVocab;
                    FP4_CUDA(kern::head2_full(hx, XFmt::f32, xf + static_cast<size_t>(g) * 32 * kH, kH,
                                              std::min(32, hb - 32 * g), sio_dev.ctl + kScoreSub + b * (kScoreBlock / 32) + g,
                                              1, ho, head_scratch, s));
                }
            } else {
                FP4_TRY(gpu::check(kern::prod_rows(head, XFmt::x16, xb, kH, slogits, kVocab, hb, bl, s), "prod_rows (head)"));
            }
            const size_t r0 = static_cast<size_t>(b) * kScoreBlock, k0 = r0 * kScoreTop;
            ScoreArgs sa;
            sa.logits = slogits, sa.ldl = kVocab, sa.vocab = kVocab, sa.ncap = hb, sa.n_live = bl;
            sa.next = sio_dev.next + r0, sa.has_gather = sio_dev.ctl, sa.gather = sio_dev.gather + k0;
            sa.top_id = sio_dev.top_id + k0, sa.top_lp = sio_dev.top_lp + k0, sa.rest = sio_dev.rest + r0;
            sa.next_lp = sio_dev.next_lp + r0, sa.g_lp = sio_dev.g_lp + k0, sa.g_rest = sio_dev.g_rest + r0;
            FP4_CUDA(score_select(sa, s));
        }
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// The DFlash 2 ring commit after a chunked prompt: `calls` commits of 32 rows of taps_ring (rows and live counts
// from the mapped RingControl), the first of them row tap0.
Result<void> Core::Impl::record_ring(int calls, int tap0) {
    cudaStream_t s = stream.get();
    static_assert(sizeof(RingControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(rctl_dev), reinterpret_cast<int32_t*>(rctl_gpu),
                        static_cast<int>(sizeof(RingControl) / 4), s));
    constexpr int kc = kern::kDraftMaxCommit;
    const uint16_t* rows = reinterpret_cast<const uint16_t*>(taps_ring) + static_cast<size_t>(tap0) * kTapLd;
    if (ring_pass && calls >= kRingPassMin) {   // one pass, fc and k|v read once instead of `calls` times
        FP4_CUDA(kern::draft_commit_rows(dmodel, rings, rows, kTapLd, rctl_gpu->drow,
                                         calls * kc, &rctl_gpu->n, nullptr, ring_work, draft_scratch, s));
    } else {
        for (int c = 0; c < calls; ++c) {
            FP4_CUDA(kern::draft_commit(dmodel, rings, rows + static_cast<size_t>(c) * kc * kTapLd, kTapLd,
                                        rctl_gpu->drow + c * kc, kc, &rctl_gpu->cnt[c], nullptr, draft_scratch, s));
        }
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// The lazy GDN commit's flush: the window kernel of every GDN layer on the FlushControl entries (nrows 0: they only
// replay their pending rows into S and hist).
Result<void> Core::Impl::record_flush() {
    cudaStream_t s = stream.get();
    static_assert(sizeof(FlushControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(fctl_dev), reinterpret_cast<int32_t*>(fctl_gpu),
                        static_cast<int>(sizeof(FlushControl) / 4), s));
    for (const GdnLayer& g : gdn) FP4_CUDA(gdn::window(g.Lf, s));
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

Result<void> Core::Impl::flush(int s) {
    int n = 0;
    for (int i = 0; i < opt.slots; ++i) {
        SlotState& st = slot[static_cast<size_t>(i)];
        if ((s >= 0 && i != s) || (st.pkeep <= 0 && st.nlog <= 0)) continue;
        end_save[static_cast<size_t>(i)].ok = false;   // S moves past the read's end
        gdn::Slot& g = fctl->gslot[n++];
        g = gdn::Slot{0, 0, i, 0, 0, 0, 0, stage_buf ^ 1, st.pkeep, st.prow0, st.palt, {}};
        g.nlog = st.nlog;   // the GDN log is replayed first and S stored (lput 0): S then holds every committed row
    }
    if (n == 0) return {};
    for (int i = n; i < opt.slots; ++i) fctl->gslot[i] = gdn::Slot{};
    FP4_TRY(launch(g_flush));
    for (int i = 0; i < opt.slots; ++i)
        if (s < 0 || i == s) slot[static_cast<size_t>(i)].pkeep = 0, slot[static_cast<size_t>(i)].nlog = 0;
    return {};
}

Result<void> Core::Impl::launch(const gpu::Graph& g, double timeout_ms) {
    done.reset(0);
    std::atomic_thread_fence(std::memory_order_seq_cst);   // the control block is written before the launch
    const auto t0 = Clock::now();
    FP4_TRY(g.launch(stream.get()));
    const auto t1 = Clock::now();
    // A prompt chunk takes up to a second: the thread sleeps meanwhile, which leaves the GPU more of the power they
    // share. QWEN4_NAPS=0: it spins (looked up here, so that a test can change it from read to read).
    bool naps = timeout_ms == kChunkTimeoutMs;
    if (const char* e = naps ? std::getenv("QWEN4_NAPS") : nullptr; e && *e) naps = e[0] != '0';
    auto waited = done.wait(1, stream.get(), timeout_ms, naps);
    if (!waited) broken = true;   // the GPU may still be at it: nothing may follow
    launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    wait_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    return waited;
}

// The first graphs of a prompt chunk: its start (layer 0 up to its n-gram rows), then the rest of the chunk or of its first
// part. Between the two launches the host gathers the rows for the second, in about a third of the time the GPU needs for the
// first (6 of 17 ms for 8,192 rows), so the GPU never waits for them. Its own walks through the table (14 ms) would hold up
// the first kernels of layer 0, which need page walks too (ple.h stage_rows).
Result<void> Core::Impl::launch_chunk(const gpu::Graph& first, const gpu::Graph& rest) {
    std::atomic_thread_fence(std::memory_order_seq_cst);   // the control block is written before the launch
    FP4_TRY(first.launch(stream.get()));
    if (ngram_host) ple::stage_rows(ple_gather.c, ngram_host, ngram_row(), cctl->prow, cctl->nrows, stage_c);
    // QWEN4_CHUNK_APART=1: one graph at a time, for a tracer (CUPTI's stopped for good with a second one launched meanwhile)
    if (const char* e = std::getenv("QWEN4_CHUNK_APART"); e && *e == '1') FP4_TRY(stream.sync());
    auto ran = launch(rest, kChunkTimeoutMs);
    if (!ran) broken = true;   // also where this launch itself failed: the first graph may still be at it
    return ran;
}

// Writes the row table of a window into the mapped control block; returns the number of rows.
Result<int> Core::Impl::fill(std::span<const WindowIn> in, Mode mode) {
    if (in.empty() || in.size() > static_cast<size_t>(kWS)) return fail("a window holds 1..{} slots, not {}", kWS, in.size());
    Control& c = *ctl;
    int n = 0, nl = 0;
    // a many-row decode window (CoreOptions::wide) may hold up to rows_max rows: one slot without leaves or speculative
    // acceptance (a wide copy round), or several slots with multi_wide whose rows have no leaves and no masks (the
    // many-row graphs have no leaf rings and pass no masks to the head); every other window at most kMaxWindow. A
    // prompt window may be as wide (joint prompt reads: short reads of several slots in one
    // window): the many-row graph's head and accept run on its rows too, the accept keeps every row (kAcceptAll) and
    // nobody reads those logits; the rows have the narrow windows' bits
    bool wide_ok = wide > 0 && (mode == Mode::decode || mode == Mode::prompt) &&
                   (in.size() == 1 ? !(in[0].spec & kSpecAccept) : multi_wide);
    for (const WindowIn& wi : in) wide_ok = wide_ok && wi.leaves.empty() && (in.size() == 1 || wi.allow.empty());
    const int cap = wide_ok ? rows_max : kMaxWindow;
    for (int i = 0; i < kWS; ++i) c.gslot[i] = gdn::Slot{}, c.acc[i] = AcceptSlot{}, c.dsamp[i] = kern::DraftSample{};
    for (SlotState& st : slot) st.nlog_next = -1;
    for (int i = 0; i < kQsaSlots; ++i) c.qslot[i] = qsa::Slot{};
    for (size_t i = 0; i < in.size(); ++i) {
        const WindowIn& wi = in[i];
        const int s = wi.slot;
        if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
        for (size_t j = 0; j < i; ++j)
            if (in[j].slot == s) return fail("slot {} twice in one window", s);
        const int W = static_cast<int>(wi.tokens.size());
        const int NL = static_cast<int>(wi.leaves.size());
        if (W < 1 || n + W + NL > cap) return fail("a window holds 1..{} rows", cap);
        if (NL > 0) {   // the draft tree: leaves beside row 1
            if (mode != Mode::decode || W < 2 || wi.force_keep >= 0 || NL > gdn::kMaxLeaves)
                return fail("leaves need a decode window of >= 2 rows without force_keep, at most {}", gdn::kMaxLeaves);
            if (nl + NL > leaf_cap) return fail("a window holds at most {} leaves", leaf_cap);
            for (int32_t t : wi.leaves)
                if (t < 0 || t >= kVocab || t == wi.tokens[1]) return fail("leaf id {} out of range or equal to row 1", t);
            if (NL == 2 && wi.leaves[0] == wi.leaves[1]) return fail("two equal leaves");
        }
        SlotState& st = slot[s];
        if (st.pos + W > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, W);
        // images: a window row sits at cell + delta on all axes and rotates its group key
        // at (cell & ~3) + delta - right only when no image row lies at or after its group start
        if ((st.pos & ~3) < st.media_end)
            return fail("slot {}: window rows from {} are within 4 cells of an image ending at {} (a prompt chunk with "
                        "the media plan reads them)", s, st.pos, st.media_end);
        for (int32_t t : wi.tokens)
            if (t < 0 || t >= kVocab) return fail("token id {} out of range", t);
        if (wi.force_keep > W) return fail("force_keep {} > {} rows", wi.force_keep, W);
        FP4_TRY(map_pages(s, st.pos + W));
        int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
        for (int j = 0; j < W; ++j) {
            const int32_t t = wi.tokens[static_cast<size_t>(j)];
            hist_row[st.pos + j] = t;
            c.ids[n + j] = t;
            const int32_t p1 = j >= 1 ? wi.tokens[static_cast<size_t>(j) - 1] : st.prev1;
            const int32_t p2 = j >= 2 ? wi.tokens[static_cast<size_t>(j) - 2] : j == 1 ? st.prev1 : st.prev2;
            c.prow[n + j] = ple::Row{t, p1, p2, st.pos + j, s};
        }
        for (int j = 0; j < W; ++j) c.drow[n + j] = kern::DraftCommitRow{s, st.pos + j};
        const bool decode = mode == Mode::decode;
        {   // two-plane head: logprob rows run the full pass; greedy rows without penalties screen for their top 1.
            // CoreOptions::head_exact: every row runs the full pass (a screened row's top-k equals the full pass's by
            // construction, tests/kern/head/head2_tests, but its logits row holds pass-1 scores).
            const DecodeParams hp = wi.decode ? *wi.decode : DecodeParams{};
            const bool full = mode == Mode::score || wi.full_head || opt.head_exact;
            const bool greedy1 = decode && hp.temperature <= 0.f && hp.presence == 0.f && hp.frequency == 0.f &&
                                 hp.repetition == 1.f;
            // Ultra mode's lossy acceptance compares a greedy row's draft with its first ultra_accept_k candidates
            const int gk = opt.ultra_accept_k > 0 ? std::min(opt.ultra_accept_k, kTopK) : 1;
            for (int j = 0; j < W + NL; ++j) c.hfull[n + j] = full ? 1 : 0, c.hk[n + j] = greedy1 ? gk : kTopK;
            // Masked rows. A list: a screened row whose candidates are the listed ids; its logprobs (want info) come
            // from the masked distribution, which needs every rank; otherwise its top-k as a free row's. A bitmask:
            // screened within the mask, or the full pass with every other id at -inf when the row wants logprobs (exact
            // lse over the allowed ids).
            if (!wi.allow.empty()) {
                if (wi.allow.size() != static_cast<size_t>(W + NL)) return fail("allow: {} masks for {} rows", wi.allow.size(), W + NL);
                if (!decode || !mask_host || n + W + NL > kMaxWindow)
                    return fail("masked rows need a decode window of <= {} rows and the two-plane head", kMaxWindow);
                for (int j = 0; j < W + NL; ++j) {
                    const RowMask& rm = wi.allow[static_cast<size_t>(j)];
                    if (rm.bits) {   // 31 KB a row; prep copies them into the head's scratch
                        std::memcpy(bits_host + static_cast<size_t>(n + j) * kMaskWords, rm.bits, static_cast<size_t>(kMaskWords) * 4);
                        c.hfull[n + j] = full ? kern::kHead2BitsFull : kern::kHead2Bits;
                        continue;
                    }
                    const std::span<const int32_t> l = rm.ids;
                    if (l.empty()) continue;
                    if (l.size() > static_cast<size_t>(kMaxMaskIds)) return fail("allow: {} ids in one row", l.size());
                    int32_t* m = mask_host + static_cast<size_t>(n + j) * kern::kHead2MaskLd;
                    for (int32_t t : l)
                        if (t < 0 || t >= kVocab) return fail("allow: token id {} out of range", t);
                    m[0] = static_cast<int32_t>(l.size());
                    std::memcpy(m + 1, l.data(), l.size() * 4);
                    c.hfull[n + j] = kern::kHead2Masked;
                    if (full) c.hk[n + j] = kTopK;
                }
            }
        }
        for (int j = 0; j < NL; ++j) {   // leaf rows after the slot's chain: position p + 1, children of row 0
            const int lr = n + W + j, lk = nl + j;
            const int32_t t = wi.leaves[static_cast<size_t>(j)];
            c.ids[lr] = t;
            c.prow[lr] = ple::Row{t, wi.tokens[0], st.prev1, st.pos + 1, opt.slots + lk};
            c.drow[lr] = kern::DraftCommitRow{s, st.pos + 1};
            c.qslot[in.size() + static_cast<size_t>(lk)] = qsa::Slot{lr, 1, st.pos + 1, 0, s, n + 1, 0, {}};
            c.qslot[in.size() + static_cast<size_t>(lk)].delta = st.delta;
            c.leaf[lk] = LeafRow{s, st.pos + 1, lr, static_cast<int32_t>(i), opt.slots + lk, {}};
        }
        // A decode slot with one row commits in place unless it keeps nothing (cancel); more rows: replay.
        // With the GDN log every decode row is replayed (its store is what the log saves).
        const bool inplace = !decode || (W == 1 && wi.force_keep != 0 && !gdn_log);
        // exact repeats: the slot's first window after end_save_begin. In place it stores S past the read's end; more
        // rows than the DFlash ring's spare cells may land on cells within the point's reach: the ring goes first.
        if (EndSave& es = end_save[static_cast<size_t>(s)]; es.entry >= 0 && es.windows == 0) {
            if (inplace) es.ok = false;
            else if (!es.ring && W > kern::kDraftRingCells - kDraftReach) FP4_TRY(end_save_ring(s));
        }
        // lazy commit: the window stages its rows in buffer stage_buf ^ 1 and first replays the slot's pending rows
        c.gslot[i] = gdn::Slot{n, W + NL, s, inplace ? gdn::kInPlace : 0, decode ? 0 : W, NL, 0, stage_buf ^ 1,
                               st.pkeep, st.prow0, st.palt, {}};
        {   // the GDN log, replayed before the pending rows; they join it while it has room, else S is stored
            const bool put = gdn_log > 0 && !inplace && st.nlog + st.pkeep < gdn_log;
            c.gslot[i].nlog = st.nlog, c.gslot[i].lput = put ? 1 : 0;
            st.nlog_next = put ? st.nlog + st.pkeep : 0;   // an in-place slot stores S at its end
        }
        c.qslot[i] = qsa::Slot{n, W, st.pos, decode ? 0 : W, s, 0, 0, {}};
        c.qslot[i].delta = st.delta;
        AcceptSlot& a = c.acc[i];
        a.row0 = n, a.nrows = W + NL, a.pos0 = st.pos, a.state = s, a.nleaf = NL;
        a.mode = !decode ? kAcceptAll : wi.force_keep >= 0 ? kAcceptForced : kAcceptMatch;
        a.force_keep = wi.force_keep;
        const DecodeParams dp = wi.decode ? *wi.decode : DecodeParams{};
        a.budget = std::max(1, dp.budget);
        a.n_stop = static_cast<int32_t>(std::min<size_t>(dp.stop_ids.size(), kMaxStopIds));
        for (int j = 0; j < a.n_stop; ++j) a.stop[j] = dp.stop_ids[static_cast<size_t>(j)];
        a.temperature = dp.temperature, a.top_p = dp.top_p, a.min_p = dp.min_p, a.top_k = dp.top_k;
        a.presence = dp.presence, a.frequency = dp.frequency, a.repetition = dp.repetition, a.last_n = dp.last_n;
        a.seed_lo = static_cast<uint32_t>(dp.seed), a.seed_hi = static_cast<uint32_t>(dp.seed >> 32);
        // speculative sampling: sampled decode slots only; the accept by the rule needs >= 2 rows
        const bool sampled = decode && dp.temperature > 0.f;
        if ((wi.spec & kSpecAccept) && !(sampled && wi.force_keep < 0 && W >= 2 && drafter))
            return fail("speculative acceptance needs a sampled decode window of >= 2 rows");
        a.spec = wi.spec & kSpecAccept ? kSpecRs : 0;
        if (wi.draft && (wi.spec & kSpecDraw) && sampled)
            c.dsamp[i] = kern::DraftSample{1, a.seed_lo, a.seed_hi, dp.temperature, dp.top_p, dp.min_p, dp.top_k, {}};
        n += W + NL;
        nl += NL;
    }
    // Lazy commit: slots outside this window with pending rows get an entry with no rows that only replays them (the
    // window overwrites the other buffer next time); without a free entry they are flushed first.
    {
        int e = static_cast<int>(in.size());
        for (int s = 0; s < opt.slots; ++s) {
            SlotState& st = slot[static_cast<size_t>(s)];
            if (st.pkeep <= 0) continue;
            bool inside = false;
            for (const WindowIn& wi : in) inside |= wi.slot == s;
            if (inside) continue;
            end_save[static_cast<size_t>(s)].ok = false;   // its replay stores S
            if (e < ws) {   // with its GDN log, and S stored (a log row only replayed here would be replayed again)
                c.gslot[e] = gdn::Slot{0, 0, s, 0, 0, 0, 0, stage_buf ^ 1, st.pkeep, st.prow0, st.palt, {}};
                c.gslot[e++].nlog = st.nlog;
                st.nlog_next = 0;
            } else {
                FP4_TRY(flush(s));
            }
        }
    }
    c.nrows = n;
    c.dc_n = n;
    c.nl = nl;
    for (int g = 0; g < kRows / 32; ++g) c.hn[g] = c.dcn[g] = std::clamp(n - 32 * g, 0, 32);
    int nd = 0;
    while (mode == Mode::decode && nd < static_cast<int>(in.size()) && in[static_cast<size_t>(nd)].draft) ++nd;
    for (size_t i = static_cast<size_t>(nd); i < in.size(); ++i)
        if (mode == Mode::decode && in[i].draft) return fail("the drafted slots must come first in a window");
    c.ds_n = nd, c.ds_n2 = std::max(0, nd - kDraftSlotsPerCall);
    if (nd && !drafter) return fail("a drafted window needs the drafter (CoreOptions::drafter)");
    if (nd > 1 && !have_multi) return fail("{} drafted slots in one window need CoreOptions::multi_draft", nd);
    const int nd_max = n > kMaxWindow && multi_two ? kDraftSlotsMany : kDraftSlotsPerCall;
    if (nd > nd_max) return fail("{} drafted slots in a {}-row window: at most {}", nd, n, nd_max);
    for (int i = 0; i < nd; ++i) script_groups(in[static_cast<size_t>(i)].slot);
    if (ngram) FP4_TRY(ngram->prepare(c.prow, c.nrows, stage_w));   // --ngram-ssd: the window's table rows, staged
    return n;
}

// After the done word: what each slot kept and emitted; the slots advance.
void Core::Impl::collect(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out) {
    // lazy commit: the window replayed every pending row (its slots' and the flush entries'); its own kept rows of
    // non-in-place slots now wait in the buffer it staged them in
    stage_buf ^= 1;
    for (SlotState& st : slot) {
        st.pkeep = 0;
        if (st.nlog_next >= 0) st.nlog = st.nlog_next;   // the GDN log as the window left it
        st.nlog_next = -1;
    }
    for (size_t i = 0; i < in.size(); ++i) {
        const WindowIn& wi = in[i];
        const int W = static_cast<int>(wi.tokens.size());
        WindowOut o{};
        if (mode == Mode::decode) {
            const AcceptOut& a = acc_host[i];
            const int NL = static_cast<int>(wi.leaves.size());
            o.keep = std::clamp(a.keep, 0, W);
            o.emitted = std::clamp(a.emitted, 0, W);
            o.finish = a.finish;
            o.taken = NL > 0 && a.take >= 1 && a.take <= NL && o.keep == 2 ? a.take : 0;
            std::copy(a.token, a.token + o.emitted, o.token);
            std::copy(a.choice, a.choice + W + NL, o.choice);
        } else {
            o.keep = W;
        }
        if (mode == Mode::decode && wi.draft) {   // drafted slots come first: entry i has pass slot i
            o.drafted = true;
            std::copy(dout_ids_host + i * kDraftCount, dout_ids_host + (i + 1) * kDraftCount, o.draft);
            std::copy(dout_q_host + i * kDraftCount, dout_q_host + (i + 1) * kDraftCount, o.draft_q);
            std::copy(dout_alt_host + i * kDraftAlt, dout_alt_host + (i + 1) * kDraftAlt, o.alt);
            std::copy(dout_altq_host + i * kDraftAlt, dout_altq_host + (i + 1) * kDraftAlt, o.alt_q);
        }
        SlotState& st = slot[wi.slot];
        if (EndSave& es = end_save[static_cast<size_t>(wi.slot)]; es.entry >= 0 && ++es.windows > 1) es.ok = false;   // not the first
        for (int j = 0; j < o.keep; ++j) {
            const int32_t t = j == 1 && o.taken ? wi.leaves[static_cast<size_t>(o.taken) - 1] : wi.tokens[static_cast<size_t>(j)];
            st.prev2 = st.prev1, st.prev1 = t;
        }
        if (o.taken)   // the kept leaf holds position p + 1 (fill wrote row 1's token there)
            history_host[static_cast<size_t>(wi.slot) * opt.max_context + st.pos + 1] = wi.leaves[static_cast<size_t>(o.taken) - 1];
        st.pos += o.keep;
        const gdn::Slot& g = ctl->gslot[i];
        if (!(g.flags & gdn::kInPlace) && o.keep > 0) st.pkeep = o.keep, st.prow0 = g.row0, st.palt = o.taken ? W + o.taken - 1 : 1;
        if (i < out.size()) out[i] = o;
    }
}

Result<void> Core::Impl::run_window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, const gpu::Graph* g) {
    if (out.size() < in.size()) return fail("window: {} results for {} slots", out.size(), in.size());
    auto n = fill(in, mode);
    if (!n) return std::unexpected(n.error());
    if (mode == Mode::prompt)
        for (const WindowIn& wi : in) extra_add(wi.slot, wi.tokens);
    if (*n > kMaxWindow) {   // a many-row window (fill checked it: a decode window, n <= rows_max)
        const int wb = *n <= kWideBuckets[0] ? 0 : 1;
        if (!g) {
            const int nd = ctl->ds_n;
            int t = 0;
            while (t + 1 < kDraftTiers && nd > kDraftTier[t]) ++t;
            g = nd == 0 ? &g_wide[wb] : nd == 1 ? &g_wided[wb] : nd > kDraftSlotsPerCall ? &g_wide2[wb] : &g_widet[t][wb];
            if (nd > 1 && nd <= kDraftSlotsPerCall && t >= draft_tiers)
                return fail("no drafter graph for {} slots in a {}-row window", nd, kWideBuckets[wb]);
        }
        if (g->nodes() == 0) return fail("no graph for a {}-row window", kWideBuckets[wb]);
        FP4_TRY(launch(*g));
        collect(in, mode, out);
        last_bucket = kWideBuckets[wb];
        // a prompt window's head wrote over the last round's logits without being asked for them
        have_logits = mode != Mode::prompt, logit_rows = *n;
        return {};
    }
    const int b = bucket_index(*n);
    if (!g) {
        const int nd = ctl->ds_n;
        int t = 0;
        while (t + 1 < kDraftTiers && nd > kDraftTier[t]) ++t;
        g = mode == Mode::prompt ? &g_body[b]
            : nd == 0            ? &g_full[b]
            : nd == 1            ? &g_draft[b]
                                 : &g_dtier[t][b];
        if (nd > 1 && (t >= draft_tiers || g->nodes() == 0)) return fail("no drafter graph for {} slots in a {}-row window", nd, kBuckets[b]);
    }
    FP4_TRY(launch(*g));
    collect(in, mode, out);
    last_bucket = kBuckets[b];
    if (mode != Mode::prompt) have_logits = true, logit_rows = *n;
    return {};
}

// A free page of the pool with one reference, or -1. The on-demand pool maps memory under more pages when
// none is left (the batch and the cache have asked kv_room for what a read or a round needs before, so this one only
// serves direct callers: tests, the runner).
int Core::Impl::alloc_page() {
    if (free_pages.size() == 0 && kv_room(1) == 0) return -1;
    const int p = free_pages.pop();
    page_ref[static_cast<size_t>(p)] = 1;
    return p;
}

void Core::Impl::release_page(int p) {
    if (p < 0 || p >= kv_pages || page_ref[static_cast<size_t>(p)] <= 0) return;
    if (--page_ref[static_cast<size_t>(p)] == 0) free_pages.push(p);   // its memory stays until kv_trim
}

// ---- on-demand KV memory (docs/memory.md) ---------------------------------------------------------------------------
size_t Core::Impl::pool_block_bytes() const {
    auto up = [](size_t b) { return (b + 255) & ~size_t{255}; };
    return up(static_cast<size_t>(kv_pages) * page_b) + (key16 ? up(static_cast<size_t>(kv_pages + 1) * qsa::kK16Page) : 0);
}

// The addresses of the pool and its Key16 copy (one past the pool's pages: the leaves' block, mapped for good), at
// init before layout() hands them out. Kernels and graphs see a plain pointer, as with the pool in the block.
Result<void> Core::Impl::kv_reserve() {
    const size_t kv_bytes = (static_cast<size_t>(kv_pages) * page_b + kKvChunk - 1) / kKvChunk * kKvChunk;
    kv_k16_off = kv_bytes;
    const size_t total = kv_bytes + (key16 ? static_cast<size_t>(kv_pages + 1) * qsa::kK16Page : 0);
    auto vr = gpu::VirtualRange::reserve(total, kKvChunk);
    if (!vr)
        return fail_with("the KV pool's address range (without --kv-on-demand the pool lies in the block)", vr.error());
    kv_vm = std::move(*vr);
    chunk_ref.assign(kv_vm->chunks(), 0);
    if (key16 && !back_page(kv_pages)) return fail("the KV pool's leaf block: {}", kv_map_error);
    return {};
}

// Every page free; with kv_vm none has memory yet. At init, before the start-up scratch (scratch_fits) needs pages.
void Core::Impl::kv_init_pages() {
    page_ref.assign(static_cast<size_t>(kv_pages), 0);
    free_pages = FreeList{};
    free_pages.lowest_first = kv_vm != nullptr;
    free_pages.set.reset(kv_pages);
    free_pages.stack.reserve(kv_vm ? 0 : static_cast<size_t>(kv_pages));
    free_unbacked.reset(kv_pages);
    for (int p = kv_pages - 1; p >= 0; --p)   // the fixed pool's stack: page 0 on top
        if (kv_vm) free_unbacked.add(p);
        else free_pages.push(p);
}

// fn(chunk) for the chunks of kv_vm under page p: its KV bytes and its Key16 block (p == kv_pages: the leaves' block
// alone). The two regions start on chunk borders, so no chunk is visited twice.
template <class F>
void Core::Impl::page_chunks(int p, F&& fn) const {
    auto range = [&](size_t a, size_t bytes) {
        for (size_t c = a / kKvChunk; c <= (a + bytes - 1) / kKvChunk; ++c) fn(c);
    };
    if (p < kv_pages) range(static_cast<size_t>(p) * page_b, page_b);
    if (key16) range(kv_k16_off + static_cast<size_t>(p) * qsa::kK16Page, qsa::kK16Page);
}

// Maps the chunks under page p that no backed page holds yet, zeroed on the engine's stream (a fresh chunk reads as
// the block's pool did after Arena::create). False when a map fails (kv_map_error says why); then nothing changed.
bool Core::Impl::back_page(int p) {
    static_assert(qsa::kPageBytes / kKvChunk + 2 + qsa::kK16Page / kKvChunk + 2 <= 8, "page_chunks: at most 8 chunks a page");
    size_t fresh[8];
    int nf = 0;
    bool ok = true;
    page_chunks(p, [&](size_t c) {
        if (!ok || chunk_ref[c] > 0) return;
        if (kv_map_cap && kv_vm->mapped_bytes() + kKvChunk > kv_map_cap) {
            ok = false;
            kv_map_error = "out of memory (Core::set_kv_map_cap, a test)";
            return;
        }
        if (auto m = kv_vm->map(c); !m) {
            ok = false;
            kv_map_error = m.error().message;
            return;
        }
        fresh[nf++] = c;
    });
    for (int i = 0; ok && i < nf; ++i)
        if (cudaError_t e = cudaMemsetAsync(kv_vm->base() + fresh[i] * kKvChunk, 0, kKvChunk, stream.get()); e != cudaSuccess) {
            ok = false;
            kv_map_error = std::format("zeroing a fresh chunk: {}", cudaGetErrorString(e));
        }
    if (!ok) {
        for (int i = 0; i < nf; ++i) (void)kv_vm->unmap(fresh[i]);
        return false;
    }
    page_chunks(p, [&](size_t c) { ++chunk_ref[c]; });
    return true;
}

// Gives back the chunks under page p that no other backed page holds. Nothing queued may still touch the page.
void Core::Impl::unback_page(int p) {
    page_chunks(p, [&](size_t c) {
        if (--chunk_ref[c] == 0)
            if (auto u = kv_vm->unmap(c); !u) log_warning("the conversations' memory: {}", u.error().message);
    });
}

// Maps memory under the lowest free pages that have none until `need` free pages have it, and kKvGrowStep more (maps
// come in batches; the step may fall short). The free pages with memory, as kv_free_pages(). Short when every page
// has memory or the GPU has no memory left (a failed map: no new try for a second): the caller lets the conversation
// cache make room, as with the fixed pool when it is full. A read or a round asks before it starts, so it never runs
// out halfway (Batch::admit, Batch's rounds, ConvCache).
int Core::Impl::kv_room(int need) {
    const int have = free_pages.size();
    if (!kv_vm || have >= need || free_unbacked.size() == 0) return have;
    if (kv_grow_failed != Clock::time_point{} && seconds_since(kv_grow_failed) < 1.0) return have;
    const double cost = static_cast<double>(page_b) + (key16 ? static_cast<double>(qsa::kK16Page) : 0.0);
    const int want = std::min(have + free_unbacked.size(), need + static_cast<int>(kKvGrowStep / cost)) - have;
    int got = 0;
    for (; got < want; ++got) {
        const int p = free_unbacked.lowest();
        if (!back_page(p)) {
            kv_grow_failed = Clock::now();
            if (have + got < need && !kv_grow_fail_said) {
                kv_grow_fail_said = true;
                log_warning("the conversations' memory cannot grow beyond {:.2f} GiB of its {:.2f} GiB ({}): idle conversations "
                            "make room instead", kv_vm->mapped_bytes() / kGiB,
                            static_cast<double>(kv_vm->chunks()) * kKvChunk / kGiB, kv_map_error);
            }
            break;
        }
        free_unbacked.del(p);
        free_pages.push(p);
    }
    return free_pages.size();
}

// Gives back the memory of the highest free pages until `keep` free pages have memory (the pages in use sit low, so
// whole chunks above them go). The engine's stream finishes first, so no round still touches a page that goes (free
// pages are no slot's and no conversation's).
void Core::Impl::kv_trim_to(int keep) {
    if (!kv_vm || free_pages.size() <= keep) return;
    if (stream.get()) (void)cudaStreamSynchronize(stream.get());
    while (free_pages.size() > keep) {
        const int p = free_pages.set.highest();
        free_pages.set.del(p);
        unback_page(p);
        free_unbacked.add(p);
    }
}

// Start-up scratch in the pool (expert re-layout, conversions; no request has come yet, so every page is free): true
// when the pool's first `bytes` can be used. The on-demand pool maps the pages under them first; init gives them back
// before the placement check (kv_trim_to(0)).
bool Core::Impl::scratch_fits(double bytes) {
    if (static_cast<double>(kv_pages) * page_b < bytes) return false;
    for (int p = 0; kv_vm && p < static_cast<int>(std::ceil(bytes / page_b)); ++p)
        if (free_unbacked.has(p)) {
            if (!back_page(p)) return false;
            free_unbacked.del(p), free_pages.push(p);
        }
    return true;
}

// KV pages for every position < upto of slot s (a page per 256 positions from the shared pool).
Result<void> Core::Impl::map_pages(int s, int upto) {
    SlotState& st = slot[s];
    while (static_cast<int>(st.pages.size()) * 256 < upto) {
        const int p = alloc_page();
        if (p < 0) return fail("the KV pool is full ({} pages)", kv_pages);
        pages_host[static_cast<size_t>(s) * ld_pages + st.pages.size()] = p;
        st.pages.push_back(p);
    }
    return {};
}

// The prompt path: chunks of at most chunk_cap rows, each through the graph of the smallest bucket that
// holds it; then, with the drafter, the ring commit of the last kDraftReach positions read here.
Result<void> Core::Impl::do_prompt(int s, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, int nv4) {
    FP4_TRY(job_start(s, tokens, nv4));
    for (;;) {
        int read = 0;
        bool finished = false;
        const int before = job.i;
        if (auto res = job_run(0, &read, &finished); !res) {
            job.slot = -1;
            return res;
        }
        if (finished) break;
        if (read != before && progress && !progress(read)) {   // stopped by the caller (empty message)
            job.slot = -1;
            return fail("");
        }
    }
    return {};
}

Result<void> Core::Impl::job_start(int s, std::span<const int32_t> tokens, int nv4, const MediaPlan* media, int snap) {
    if (!chunk_cap) return fail("the core was opened without the prompt chunk path");
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (job.slot >= 0) return fail("a prompt read (slot {}) is still in progress", job.slot);
    if (jjob.n) return fail("a joint prompt chunk is still in progress");
    const int n = static_cast<int>(tokens.size());
    SlotState& st = slot[s];
    if (st.pos + n > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, n);
    if (snap >= 0 && (!stage_snap || snap <= st.pos || snap >= st.pos + n || st.pos + n - snap > kSnapReach))
        return fail("a snapshot at {} cannot be taken inside the read of {} .. {} (reach {})", snap, st.pos, st.pos + n,
                    stage_snap ? kSnapReach : 0);
    staged.valid = false;   // its rings are about to change
    end_save[static_cast<size_t>(s)] = EndSave{};   // so is the state a pending save copies
    for (int32_t t : tokens)
        if (t < 0 || t >= kVocab) return fail("token id {} out of range", t);
    job.spans.clear(), job.rows.clear();
    if ((!media || media->spans.empty()) && (st.pos & ~3) < st.media_end)
        return fail("slot {}: a read from {} is within 4 cells of an image ending at {}: it needs the media plan", s, st.pos,
                    st.media_end);
    if (media && !media->spans.empty()) {   // images
        const std::span<const MediaSpan> sp = media->spans;
        std::string why;
        if (!spans_valid(sp, opt.max_context, &why)) return fail("{}", why);
        if (media->rows.size() != sp.size()) return fail("media: {} row pointers for {} spans", media->rows.size(), sp.size());
        // the slot's state must be this sequence's: its delta and media end at the read's start
        if (st.delta != mrope_delta(sp, st.pos) || st.media_end != engine::media_end(sp, st.pos))
            return fail("media: slot {} at {} has rope delta {} and media end {}, the plan {} and {}", s, st.pos, st.delta,
                        st.media_end, mrope_delta(sp, st.pos), engine::media_end(sp, st.pos));
        for (size_t sk = 0; sk < sp.size(); ++sk) {
            const int a = std::max(sp[sk].cell, st.pos), b = std::min(span_end(sp[sk]), st.pos + n);
            if (a >= b) continue;
            if (!media->rows[sk]) return fail("media: span {} (cells {} .. {}) has no rows", sk, sp[sk].cell, span_end(sp[sk]) - 1);
            if (sp[sk].gh == 0) continue;   // the test form (mrope.h): any ids
            for (int c = a; c < b; ++c) {
                const int32_t t = tokens[static_cast<size_t>(c - st.pos)];
                if (t != kImagePad && t != kVideoPad) return fail("media: cell {} of span {} holds id {}, not a pad", c, sk, t);
            }
        }
        job.spans.assign(sp.begin(), sp.end());
        job.rows.assign(media->rows.begin(), media->rows.end());
    }
    FP4_TRY(map_pages(s, st.pos + n));
    FP4_TRY(flush(s));   // the chunk kernel reads S and hist directly
    job.slot = s;
    job.tokens.assign(tokens.begin(), tokens.end());
    job.i = 0, job.part = 0, job.c = 0, job.b = 0;
    job.end = st.pos + n;
    job.w4 = chunk4_graphs > 0 && (nv4 < 0 ? n < k8_min : nv4 > 0);
    // positions whose taps the ring needs: the read's last kDraftReach, and with a snapshot inside the read those
    // the snapshot's position reads back (what a read cut at the point commits; at most kRingTapRows in all)
    job.snap = snap;
    job.ring_base = std::max(st.pos, (snap >= 0 ? snap : job.end) - kDraftReach);
    if (snap >= 0) {
        const auto tok = [&](int p) -> int {   // the id at position p (snap - 2 may lie before the read)
            return p >= st.pos ? tokens[static_cast<size_t>(p - st.pos)] : p == st.pos - 1 ? st.prev1 : st.prev2;
        };
        staging = Staged{false, s, job.end, snap, tok(snap - 1), tok(snap - 2),
                         job.spans.empty() ? st.delta : mrope_delta(job.spans, snap),
                         job.spans.empty() ? st.media_end : engine::media_end(job.spans, snap)};
    }
    extra_add(s, tokens);
    return {};
}

// The slot's prompt ids that its drafter rounds may have to score one by one (script_groups).
void Core::Impl::extra_add(int s, std::span<const int32_t> tokens) {
    if (!dmodel.extra) return;
    PromptIds& p = prompt_ids[static_cast<size_t>(s)];
    p.listed = 0;
    for (int32_t t : tokens) {
        if (t < 0 || t >= kVocab || t == kImagePad || t == kVideoPad) continue;
        const int g = id_group[static_cast<size_t>(t)];
        if (g == 0 || p.count[g] >= kern::kDraftExtra || std::find(p.ids.begin(), p.ids.end(), t) != p.ids.end()) continue;
        p.ids.push_back(t);
        ++p.count[g];
    }
}

// Before a window that drafts for slot s (fill has written its first token): the script groups the slot's rows scan,
// from its last tokens, and the prompt ids outside them, first come, at most kDraftExtra, in the mapped list the pass
// reads (no pass is in flight here). An id is in one of the two at most: twice among the candidates would count twice in
// the drafts' distribution.
void Core::Impl::script_groups(int s) {
    if (!dmodel.hot) return;
    const int32_t* h = history_host + static_cast<size_t>(s) * opt.max_context;
    const int end = slot[static_cast<size_t>(s)].pos + 1, n = std::min(end, kern::kDraftTextWindow);
    const int on = kern::draft_text_groups(id_speaks.data(), h + end - n, n);
    ctl->dgroups[s] = on;
    PromptIds& p = prompt_ids[static_cast<size_t>(s)];
    if (!dmodel.extra || p.listed == on) return;
    int32_t* ids = extra_host + static_cast<size_t>(s) * kern::kDraftExtra;
    int m = 0;
    for (size_t i = 0; i < p.ids.size() && m < kern::kDraftExtra; ++i)
        if (!(on >> id_group[static_cast<size_t>(p.ids[i])] & 1)) ids[m++] = p.ids[i];
    extra_host[static_cast<size_t>(rings.count) * kern::kDraftExtra + s] = m;
    p.listed = on;
}

// The control block of the job's next chunk (rows i .. i + c - 1 of its tokens at the slot's position, c <= cap).
Result<void> Core::Impl::job_fill_chunk(int cap) {
    const int s = job.slot;
    SlotState& st = slot[s];
    const int n = static_cast<int>(job.tokens.size());
    const int c = std::min(cap, n - job.i);
    job.c = c;
    job.b = chunk_bucket_index(c, cap);
    int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
    ChunkControl& cc = *cctl;
    const int pos0 = st.pos;
    // images: when a span touches the chunk (a row's own or group-start cell is an image
    // row, or D changes inside it) every row's (t, h, w) comes from the table; else all rows sit at cell + D
    const bool media = !job.spans.empty();
    const bool table = media && media_touches(job.spans, pos0, pos0 + c);
    cc.nrows = c;
    cc.tap_off = pos0 - job.ring_base;
    cc.pos3_on = table ? 1 : 0;
    cc.gslot[0] = gdn::Slot{0, c, s, gdn::kInPlace, c, {}};
    // the job's snapshot point in (pos0, pos0 + c]: gdn::chunk and snapshot_tail take the state after row k - 1
    cc.snap = job.snap > pos0 && job.snap <= pos0 + c ? job.snap - pos0 : 0;
    cc.gslot[0].snap = cc.snap;
    cc.qslot[0] = qsa::Slot{0, c, pos0, c, s, {}};
    cc.qslot[0].delta = table ? 0 : media ? mrope_delta(job.spans, pos0) : st.delta;
    if (table) mrope_rows(job.spans, pos0, c, cc.pos3);
    const int32_t* tok = job.tokens.data() + job.i;
    for (int j = 0; j < c; ++j) {
        const int32_t t = tok[j];
        hist_row[pos0 + j] = t;
        cc.ids[j] = t;
        const int32_t p1 = j >= 1 ? tok[j - 1] : st.prev1;
        const int32_t p2 = j >= 2 ? tok[j - 2] : j == 1 ? st.prev1 : st.prev2;
        cc.prow[j] = ple::Row{t, p1, p2, pos0 + j, s};
    }
    // image rows: row j reads staging row j (id kVocab + j); the staging copy runs on the stream before the chunk's
    // graph (window graphs never read emb_x; the next chunk's copy is queued after this chunk's graphs)
    for (size_t sk = 0; sk < job.spans.size(); ++sk) {
        const MediaSpan& m = job.spans[sk];
        const int a = std::max(m.cell, pos0), b = std::min(span_end(m), pos0 + c);
        if (a >= b) continue;
        for (int x = a; x < b; ++x) cc.ids[x - pos0] = kVocab + (x - pos0);
        FP4_CUDA(cudaMemcpyAsync(emb_x + static_cast<size_t>(a - pos0) * kH, job.rows[sk] + static_cast<size_t>(a - m.cell) * kH,
                                 static_cast<size_t>(b - a) * kH * 2, cudaMemcpyDeviceToDevice, stream.get()));
    }
    if (ngram) {   // --ngram-ssd: the chunk's table rows, staged before its first graph runs layer 0
        if (!stage_c || c > chunk_cap) return fail("ngram-ssd: a {}-row chunk without its staging", c);
        FP4_TRY(ngram->prepare(cc.prow, c, stage_c));
    }
    return {};
}

void Core::Impl::job_end_chunk() {
    SlotState& st = slot[job.slot];
    for (int j = std::max(0, job.c - 2); j < job.c; ++j)
        st.prev2 = st.prev1, st.prev1 = job.tokens[static_cast<size_t>(job.i + j)];   // the real ids (pads), not cc.ids
    st.pos += job.c;
    job.i += job.c;
    job.part = 0;
    last_bucket = kChunkBuckets[job.b];
    if (!job.spans.empty()) st.delta = mrope_delta(job.spans, st.pos), st.media_end = engine::media_end(job.spans, st.pos);
}

// The DFlash 2 ring commit of the read's last kDraftReach positions.
Result<void> Core::Impl::job_ring() {
    if (!drafter) return {};
    const int s = job.slot;
    const int nk = job.end - job.ring_base;
    if (nk <= 0) return {};
    if (nk > kRingTapRows) return fail("the ring commit of {} positions (at most {})", nk, kRingTapRows);
    int j = 0;
    while (ring_calls(j) * kern::kDraftMaxCommit < nk) ++j;
    RingControl& rc = *rctl;
    rc.n = nk;
    for (int c = 0; c < kRingCalls; ++c) rc.cnt[c] = std::clamp(nk - c * kern::kDraftMaxCommit, 0, kern::kDraftMaxCommit);
    for (int i = 0; i < nk; ++i) rc.drow[i] = kern::DraftCommitRow{s, job.ring_base + i};
    return launch(g_ring[j]);
}

// The rows of the job's next chunk when it is read in parts (the other slots' rounds wait for one part): part_rows,
// or the next smaller bucket when part_rows runs single-layer parts and the chunk would end beyond part_far.
int Core::Impl::job_part_cap() const {
    int b = chunk_bucket_index(part_rows, part_rows);
    if (part_force > 0) return kChunkBuckets[chunk_bucket_index(std::min(part_force, part_rows), part_rows)];
    if (b > 0 && part_far > 0 && part_l[b] == 1 && slot[job.slot].pos + part_rows > part_far) --b;
    return kChunkBuckets[b];
}

// One step of the job: the whole next chunk (parts <= 0 or no part graphs) or up to `parts` sub-graphs of it; the
// ring commit when the last chunk is done.
Result<void> Core::Impl::job_run(int parts, int* read, bool* finished) {
    if (job.slot < 0) return fail("no prompt read in progress");
    const int n = static_cast<int>(job.tokens.size());
    *finished = false;
    if (job.i < n) {
        if (job.part == 0) FP4_TRY(job_fill_chunk(parts > 0 && have_parts ? job_part_cap() : chunk_cap));
        const int np = part_n[job.b];   // the chunk's sub-graphs (0: the bucket has none)
        if (parts <= 0 && job.part != 0) parts = np;   // a chunk begun in parts ends in parts
        const gpu::Graph& start = g_first[job.w4 ? kChunk4 : kChunk8][job.b];
        if (parts <= 0 || np == 0) {
            if (job.part != 0) return fail("a prompt chunk is half read");
            if (job.w4 && job.b >= chunk4_graphs) return fail("an NVFP4 prompt chunk of {} rows (prompt_k8_min {})", job.c, k8_min);
            FP4_TRY(launch_chunk(start, job.w4 ? g_chunk4[job.b] : g_chunk[job.b]));
            job_end_chunk();
        } else {
            for (int done_parts = 0; done_parts < parts && job.part < np; ++done_parts) {
                if (job.w4 && job.b >= chunk4_graphs) return fail("an NVFP4 prompt chunk of {} rows (prompt_k8_min {})", job.c, k8_min);
                const gpu::Graph& g = job.w4 ? g_part4[job.b][job.part] : g_part[job.b][job.part];
                FP4_TRY(job.part == 0 ? launch_chunk(start, g) : launch(g, kChunkTimeoutMs));
                ++job.part;
            }
            if (job.part == np) job_end_chunk();
        }
    }
    *read = job.i;
    if (job.i >= n && job.part == 0) {
        FP4_TRY(job_ring());
        if (job.snap >= 0) staged = staging, staged.valid = true;   // stage_snap and the rings now hold the point's state
        job.slot = -1;
        *finished = true;
    }
    return {};
}

// Joint chunks: the pieces of several slots' reads in one chunk, each slot's rows consecutive (the joint graphs' slot
// tables), then the ring commit of every row. Per slot the same steps as job_start, job_fill_chunk, job_end_chunk and
// job_ring for a read of that piece alone.
// The checks (at most `cap` rows), the slots made ready and the control block; returns the rows.
Result<int> Core::Impl::joint_fill(std::span<const JointSeq> seqs, int cap) {
    if (job.slot >= 0) return fail("a prompt read (slot {}) is still in progress", job.slot);
    if (jjob.n) return fail("a joint prompt chunk is still in progress");
    const int ns = static_cast<int>(seqs.size());
    if (ns < 1 || ns > joint_slots) return fail("a joint chunk of {} sequences (1 .. {})", ns, joint_slots);
    int total = 0, keys = 0;
    for (int i = 0; i < ns; ++i) {
        const int s = seqs[i].slot, n = static_cast<int>(seqs[i].tokens.size());
        if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
        for (int j = 0; j < i; ++j)
            if (seqs[j].slot == s) return fail("slot {} twice in a joint chunk", s);
        const SlotState& st = slot[s];
        if (n < 1 || n > kDraftReach) return fail("a joint piece of {} tokens (1 .. {})", n, kDraftReach);
        if (st.pos + n > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, n);
        if ((st.pos & ~3) < st.media_end)
            return fail("slot {}: a joint piece from {} is within 4 cells of an image ending at {}", s, st.pos, st.media_end);
        for (int32_t t : seqs[i].tokens)
            if (t < 0 || t >= kVocab) return fail("token id {} out of range", t);
        total += n;
        keys += Core::joint_keys_of(st.pos + n);
    }
    if (total > cap) return fail("a joint chunk of {} rows (at most {})", total, cap);
    if (keys > kg16_groups) return fail("a joint chunk whose selecting pieces take {} group keys (at most {})", keys, kg16_groups);
    staged.valid = false;   // the rings are about to change
    for (const JointSeq& sq : seqs) {
        const SlotState& st = slot[sq.slot];
        FP4_TRY(map_pages(sq.slot, st.pos + static_cast<int>(sq.tokens.size())));
        FP4_TRY(flush(sq.slot));   // the chunk kernel reads S and hist directly
        end_save[static_cast<size_t>(sq.slot)] = EndSave{};   // the state a pending save copies changes
        extra_add(sq.slot, sq.tokens);
    }
    ChunkControl& cc = *cctl;
    cc.nrows = total;
    cc.tap_off = 0;   // chunk row r = ring tap row r: every row's taps go to the ring commit
    cc.pos3_on = 0, cc.snap = 0;
    for (int i = 0; i < kJointSlots; ++i) cc.gslot[i] = gdn::Slot{}, cc.qslot[i] = qsa::Slot{};
    int row0 = 0;
    for (int i = 0; i < ns; ++i) {
        const int s = seqs[i].slot, n = static_cast<int>(seqs[i].tokens.size());
        const SlotState& st = slot[s];
        cc.gslot[i] = gdn::Slot{row0, n, s, gdn::kInPlace, n, {}};
        cc.qslot[i] = qsa::Slot{row0, n, st.pos, n, s, {}};
        cc.qslot[i].delta = st.delta;
        int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
        const int32_t* tok = seqs[i].tokens.data();
        for (int j = 0; j < n; ++j) {
            const int32_t t = tok[j];
            hist_row[st.pos + j] = t;
            cc.ids[row0 + j] = t;
            const int32_t p1 = j >= 1 ? tok[j - 1] : st.prev1;
            const int32_t p2 = j >= 2 ? tok[j - 2] : j == 1 ? st.prev1 : st.prev2;
            cc.prow[row0 + j] = ple::Row{t, p1, p2, st.pos + j, s};
        }
        jpiece[i] = JointPiece{s, n, tok[n - 1], n >= 2 ? tok[n - 2] : st.prev1};
        row0 += n;
    }
    if (ngram) {   // --ngram-ssd: the chunk's table rows, staged before its graph runs layer 0
        if (!stage_c || total > chunk_cap) return fail("ngram-ssd: a {}-row chunk without its staging", total);
        FP4_TRY(ngram->prepare(cc.prow, total, stage_c));
    }
    return total;
}

// After the chunk's graphs: every row's ring commit and the slots' positions and last ids.
Result<void> Core::Impl::joint_end(int ns, int total) {
    RingControl& rc = *rctl;
    int row = 0, span = 0, n = 0;   // rows before the span, the span, rows in it
    for (int i = 0; i < ns; ++i) {
        SlotState& st = slot[jpiece[i].slot];
        for (int j = 0; drafter && j < jpiece[i].rows; ++j) {
            rc.drow[n++] = kern::DraftCommitRow{jpiece[i].slot, st.pos + j};
            if (n < kRingSpan && row + n < total) continue;
            rc.n = n;
            for (int c = 0; c < kRingCalls; ++c) rc.cnt[c] = std::clamp(n - c * kern::kDraftMaxCommit, 0, kern::kDraftMaxCommit);
            int g = 0;
            while (ring_calls(g) * kern::kDraftMaxCommit < n) ++g;
            FP4_TRY(launch(span == 0 ? g_ring[g] : g_ring_at[span]));
            row += n, n = 0, ++span;
        }
        st.prev1 = jpiece[i].prev1, st.prev2 = jpiece[i].prev2;
        st.pos += jpiece[i].rows;
    }
    return {};
}

// The NVFP4 form, whole.
Result<void> Core::Impl::do_prompt_joint(std::span<const JointSeq> seqs) {
    if (joint_b1 == 0) return fail("the core was opened without joint prompt chunks");
    auto total = joint_fill(seqs, std::min(kJointRows, kChunkBuckets[joint_b1 - 1]));
    if (!total) return std::unexpected(total.error());
    int b = 0;
    while (kChunkBuckets[b] < *total) ++b;
    FP4_TRY(launch_chunk(g_first[kChunkJoint4][b], g_joint[b]));
    last_bucket = kChunkBuckets[b];
    return joint_end(static_cast<int>(seqs.size()), *total);
}

// The K8 form, in steps.
Result<void> Core::Impl::joint_start(std::span<const JointSeq> seqs) {
    if (joint_k8_rows == 0) return fail("the core was opened without joint K8 prompt chunks");
    auto total = joint_fill(seqs, joint_k8_rows);
    if (!total) return std::unexpected(total.error());
    jjob = JointJob{static_cast<int>(seqs.size()), *total, 0, 0};
    while (kChunkBuckets[jjob.b] < *total) ++jjob.b;
    return {};
}

Result<void> Core::Impl::joint_run(int parts, bool* finished) {
    if (jjob.n == 0) return fail("no joint prompt chunk in progress");
    *finished = false;
    const int np = kChunkBuckets[jjob.b] > kJointWhole ? part_n[jjob.b] : 0;
    const gpu::Graph& start = g_first[kChunkJoint8][jjob.b];
    if (np == 0) {
        FP4_TRY(launch_chunk(start, g_jointk[jjob.b]));
    } else {
        for (int i = 0; (parts <= 0 || i < parts) && jjob.part < np; ++i, ++jjob.part) {
            const gpu::Graph& g = g_jointk_part[jjob.b][jjob.part];
            FP4_TRY(jjob.part == 0 ? launch_chunk(start, g) : launch(g, kChunkTimeoutMs));
        }
        if (jjob.part < np) return {};
    }
    last_bucket = kChunkBuckets[jjob.b];
    const int ns = jjob.n;
    jjob.n = 0;
    *finished = true;
    return joint_end(ns, jjob.total);
}

// Score mode: the prompt path chunk by chunk through the score graphs; per chunk the next ids and the gather
// rows go to mapped memory, the results come back from it.
Result<void> Core::Impl::do_score(int s, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                                  std::span<const uint8_t> force, ScoreRows* out, const MediaPlan* media) {
    if (!opt.score) return fail("the core was opened without score mode");
    const size_t n = tokens.size(), K = kScoreTop, E = static_cast<size_t>(kLayers) * 8, C = static_cast<size_t>(chunk_cap);
    if (!gather.empty() && gather.size() != n * K) return fail("score: {} gather ids for {} positions", gather.size(), n);
    if (!force.empty() && force.size() != n * E) return fail("score: {} forced experts for {} positions", force.size(), n);
    FP4_TRY(job_start(s, tokens, -1, media));
    out->top_id.assign(n * K, 0), out->top_lp.assign(n * K, 0), out->rest.assign(n, 0), out->next_lp.assign(n, 0);
    out->gather_lp.assign(gather.empty() ? 0 : n * K, 0), out->gather_rest.assign(gather.empty() ? 0 : n, 0);
    out->experts.assign(n * E, 0);
    std::memset(sio.force, 0xFF, kLayers * C * 8 * 4);   // free routing unless given
    while (job.i < static_cast<int>(n)) {
        if (auto e = job_fill_chunk(chunk_cap); !e) {
            job.slot = -1;
            return e;
        }
        const int c = job.c, i0 = job.i;
        sio.ctl[0] = gather.empty() ? 0 : 1;
        for (int b = 0; b < kScoreBlocks; ++b) sio.ctl[1 + b] = std::clamp(c - b * kScoreBlock, 0, kScoreBlock);
        for (int g = 0; kScoreSub + g < kScoreCtlWords; ++g) sio.ctl[kScoreSub + g] = std::clamp(c - g * 32, 0, 32);
        for (int j = 0; j < c; ++j) sio.next[j] = static_cast<size_t>(i0 + j + 1) < n ? tokens[static_cast<size_t>(i0 + j + 1)] : -1;
        if (!gather.empty()) std::memcpy(sio.gather, gather.data() + static_cast<size_t>(i0) * K, static_cast<size_t>(c) * K * 4);
        if (!force.empty())
            for (int j = 0; j < c; ++j)
                for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l)
                    for (int ek = 0; ek < 8; ++ek)
                        sio.force[(l * C + static_cast<size_t>(j)) * 8 + static_cast<size_t>(ek)] =
                            force[(static_cast<size_t>(i0 + j)) * E + l * 8 + static_cast<size_t>(ek)];
        if (auto e = launch_chunk(g_first[kChunkScore][job.b], g_score[job.b]); !e) {
            job.slot = -1;
            return e;
        }
        if (const char* dh = std::getenv("QWEN4_DUMP_H"); dh && *dh && (stage2g & kStageHead)) {
            // QWEN4_DUMP_H (for head2_study approx): append the chunk's final f32 rows h (the head's input) to the file
            std::vector<float> hb(static_cast<size_t>(c) * kH);
            FP4_CUDA(cudaMemcpy(hb.data(), cX, hb.size() * 4, cudaMemcpyDeviceToHost));
            if (FILE* f = std::fopen(dh, "ab")) std::fwrite(hb.data(), 4, hb.size(), f), std::fclose(f);
        }
        const size_t o = static_cast<size_t>(i0);
        std::memcpy(out->top_id.data() + o * K, sio.top_id, static_cast<size_t>(c) * K * 4);
        std::memcpy(out->top_lp.data() + o * K, sio.top_lp, static_cast<size_t>(c) * K * 4);
        std::memcpy(out->rest.data() + o, sio.rest, static_cast<size_t>(c) * 4);
        std::memcpy(out->next_lp.data() + o, sio.next_lp, static_cast<size_t>(c) * 4);
        if (!gather.empty()) {
            std::memcpy(out->gather_lp.data() + o * K, sio.g_lp, static_cast<size_t>(c) * K * 4);
            std::memcpy(out->gather_rest.data() + o, sio.g_rest, static_cast<size_t>(c) * 4);
        }
        for (int j = 0; j < c; ++j)
            for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l)
                for (int ek = 0; ek < 8; ++ek)
                    out->experts[(o + static_cast<size_t>(j)) * E + l * 8 + static_cast<size_t>(ek)] =
                        static_cast<uint8_t>(sio.experts[(l * C + static_cast<size_t>(j)) * 8 + static_cast<size_t>(ek)]);
        job_end_chunk();
    }
    auto e = job_ring();
    job.slot = -1;
    return e;
}

// ------------------------------------------------------------------------------------------------ snapshots

Result<void> Core::Impl::do_snapshot_save(int s, int e) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    if ((job.slot == s && job.part != 0) || in_joint(s)) return fail("slot {} is in the middle of a prompt chunk", s);
    FP4_TRY(flush(s));
    const SlotState& st = slot[s];
    FP4_TRY(snap_copy(s, e, gdn_state + static_cast<size_t>(s) * 30 * gfl,
                      tail + static_cast<size_t>(s) * qsa::kTailFloats));
    snap_info[static_cast<size_t>(e)] = SnapshotInfo{true, st.pos, st.prev1, st.prev2, st.delta, st.media_end};
    return {};
}

// The snapshot a finished read took inside its chunks: the GDN states and the TAIL from stage_snap, the rings from the
// slot. The rings are positional: the at most kSnapReach rows read past the point pushed out nothing a resume at the
// point reads (kSnapReach), and the DFlash ring holds the point's reach (job_start's ring_base); the cells past the
// point are written again before anything reads them.
Result<void> Core::Impl::do_snapshot_save_staged(int s, int e) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    if (!staged.valid || staged.slot != s || slot[s].pos != staged.end || job.slot >= 0)
        return fail("slot {} has no snapshot taken inside its last read", s);
    FP4_TRY(snap_copy(s, e, stage_snap, stage_snap + static_cast<size_t>(30) * gfl));
    const Staged& g = staged;
    snap_info[static_cast<size_t>(e)] = SnapshotInfo{true, g.pos, g.prev1, g.prev2, g.delta, g.media_end};
    staged.valid = false;
    return {};
}

// Exact repeats: the read's end into entry e, around the slot's first decode window. Only TAIL goes now (that window's
// commit changes it); queued, nothing waits: the first token is not held up.
Result<bool> Core::Impl::do_end_save_begin(int s, int e) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    const SlotState& st = slot[s];
    end_save[static_cast<size_t>(s)] = EndSave{};
    if (job.slot == s || st.pkeep > 0 || st.nlog > 0) return false;   // not at the end of a read: no save
    snap_info[static_cast<size_t>(e)] = SnapshotInfo{};   // empty until end_save_finish
    end_save[static_cast<size_t>(s)] = EndSave{e, 0, true, false, SnapshotInfo{true, st.pos, st.prev1, st.prev2, st.delta, st.media_end}};
    FP4_CUDA(cudaMemcpyAsync(snap_pool + static_cast<size_t>(e) * snap_bytes + snap_off_tail,
                             tail + static_cast<size_t>(s) * qsa::kTailFloats, qsa::kTailFloats * 4, cudaMemcpyDefault,
                             stream.get()));
    return true;
}

// The DFlash ring before a first window whose kept rows could reach cells within the point's reach.
Result<void> Core::Impl::end_save_ring(int s) {
    EndSave& es = end_save[static_cast<size_t>(s)];
    uint8_t* dst = snap_pool + static_cast<size_t>(es.entry) * snap_bytes;
    cudaStream_t cs = stream.get();
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dkv, reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                             kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dtag, reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                             kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    es.ring = true;
    return {};
}

// After the slot's first decode window: S and the conv history are still the read's (the window staged its rows and
// stored none), the PLE ring's 9 rows below the point untouched (ring_rows >= 9 + rows_max), and the DFlash ring's
// cells within reach too (only its kept rows landed, at most kDraftRingCells - kDraftReach of them, or the ring went
// first). Queued behind the window; the next round waits for the copy, the first token did not.
Result<bool> Core::Impl::do_end_save_finish(int s) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    EndSave& es = end_save[static_cast<size_t>(s)];
    const EndSave got = es;
    es = EndSave{};
    if (got.entry < 0 || got.windows != 1 || !got.ok) return false;
    uint8_t* dst = snap_pool + static_cast<size_t>(got.entry) * snap_bytes;
    cudaStream_t cs = stream.get();
    FP4_CUDA(cudaMemcpyAsync(dst, gdn_state + static_cast<size_t>(s) * 30 * gfl, 30 * (gfl * 4), cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_ple, ring + static_cast<size_t>(s) * ring_rows * kW,
                             static_cast<size_t>(ring_rows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter && !got.ring) {
        es.entry = got.entry;   // end_save_ring's target
        FP4_TRY(end_save_ring(s));
        es = EndSave{};
    }
    snap_info[static_cast<size_t>(got.entry)] = got.info;
    return true;
}

// One pool entry: the given GDN states and TAIL, the slot's PLE ring and DFlash ring (cells and tags); waits for the copy.
Result<void> Core::Impl::snap_copy(int s, int e, const float* gdn_src, const float* tail_src) {
    cudaStream_t cs = stream.get();
    uint8_t* dst = snap_pool + static_cast<size_t>(e) * snap_bytes;
    FP4_CUDA(cudaMemcpyAsync(dst, gdn_src, 30 * (gfl * 4), cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_tail, tail_src, qsa::kTailFloats * 4, cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_ple, ring + static_cast<size_t>(s) * ring_rows * kW,
                             static_cast<size_t>(ring_rows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter) {
        FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dkv, reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                                 kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
        FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dtag, reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                                 kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    }
    return stream.sync();
}

Result<void> Core::Impl::do_resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots || !snap_info[static_cast<size_t>(e)].valid) return fail("snapshot entry {} is empty", e);
    if (job.slot == s || in_joint(s)) return fail("slot {} is reading a prompt", s);
    const SnapshotInfo si = snap_info[static_cast<size_t>(e)];
    const int need = (si.pos + 255) / 256;
    if (static_cast<int>(history.size()) < si.pos) return fail("resume: {} history tokens for position {}", history.size(), si.pos);
    if (static_cast<int>(pages.size()) < need) return fail("resume: {} pages for position {}", pages.size(), si.pos);
    if (si.pos >= opt.max_context) return fail("resume: position {} beyond the context", si.pos);
    for (int i = 0; i < need; ++i)
        if (pages[static_cast<size_t>(i)] < 0 || pages[static_cast<size_t>(i)] >= kv_pages ||
            page_ref[static_cast<size_t>(pages[static_cast<size_t>(i)])] <= 0)
            return fail("resume: page {} is not in use", pages[static_cast<size_t>(i)]);
    FP4_TRY(do_reset(s));
    extra_add(s, history.subspan(0, static_cast<size_t>(si.pos)));
    SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    const uint8_t* src = snap_pool + static_cast<size_t>(e) * snap_bytes;
    FP4_CUDA(cudaMemcpyAsync(gdn_state + static_cast<size_t>(s) * 30 * gfl, src, 30 * (gfl * 4),
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(tail + static_cast<size_t>(s) * qsa::kTailFloats, src + snap_off_tail, qsa::kTailFloats * 4,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(ring + static_cast<size_t>(s) * ring_rows * kW, src + snap_off_ple,
                             static_cast<size_t>(ring_rows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter) {
        FP4_CUDA(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                                 src + snap_off_dkv, kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
        FP4_CUDA(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                                 src + snap_off_dtag, kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    }
    // pages: the slot's references (taken or adopted); the page of position pos, if partly filled and shared, is copied
    for (int i = 0; i < need; ++i) {
        const int p = pages[static_cast<size_t>(i)];
        if (!adopt) ++page_ref[static_cast<size_t>(p)];
        st.pages.push_back(p);
    }
    if (adopt)
        for (size_t i = static_cast<size_t>(need); i < pages.size(); ++i) release_page(pages[i]);
    if (si.pos % 256 && page_ref[static_cast<size_t>(st.pages.back())] > 1) {
        const int fresh = alloc_page();
        if (fresh < 0) {
            for (int p : st.pages) release_page(p);
            st.pages.clear();
            return fail("the KV pool is full ({} pages)", kv_pages);
        }
        FP4_CUDA(cudaMemcpyAsync(kv_pool + static_cast<size_t>(fresh) * page_b,
                                 kv_pool + static_cast<size_t>(st.pages.back()) * page_b, page_b,
                                 cudaMemcpyDeviceToDevice, cs));
        if (ikey16)   // Key16: the copy mirrors the page
            FP4_CUDA(cudaMemcpyAsync(ikey16 + static_cast<size_t>(fresh) * qsa::kK16Page,
                                     ikey16 + static_cast<size_t>(st.pages.back()) * qsa::kK16Page, qsa::kK16Page,
                                     cudaMemcpyDeviceToDevice, cs));
        release_page(st.pages.back());
        st.pages.back() = fresh;
    }
    for (size_t i = 0; i < st.pages.size(); ++i) pages_host[static_cast<size_t>(s) * ld_pages + i] = st.pages[i];
    std::memcpy(history_host + static_cast<size_t>(s) * opt.max_context, history.data(), static_cast<size_t>(si.pos) * 4);
    st.pos = si.pos, st.prev1 = si.prev1, st.prev2 = si.prev2;
    st.delta = si.rope_delta, st.media_end = si.media_end;
    return stream.sync();
}

// ------------------------------------------------------------------------------------------------ host tier

// The copy stream starts after everything queued on the main stream so far (a page an idle conversation holds was
// written by a round or chunk that may still be finishing); the wait is on the GPU, the host goes on.
Result<void> Core::Impl::host_order() {
    if (!host_n) return fail("the host tier is off (host_cache_gib 0)");
    FP4_CUDA(cudaEventRecord(host_main, stream.get()));
    FP4_CUDA(cudaStreamWaitEvent(copy_stream.get(), host_main, 0));
    return {};
}

// KV pages to blocks (put) or back; a run of pages that steps as its blocks do (both up or both down by one) is one
// copy (the conversation cache matches pages and blocks by rank, so a conversation is usually a few runs).
Result<void> Core::Impl::host_pages(std::span<const int> pages, std::span<const int> blocks, bool put) {
    if (pages.size() != blocks.size()) return fail("host tier: {} pages for {} blocks", pages.size(), blocks.size());
    for (size_t i = 0; i < pages.size(); ++i)
        if (pages[i] < 0 || pages[i] >= kv_pages || blocks[i] < 0 || blocks[i] >= host_n)
            return fail("host tier: page {} / block {} out of range", pages[i], blocks[i]);
    host_dst.clear(), host_src.clear(), host_len.clear();
    for (size_t i = 0; i < pages.size();) {
        size_t j = i + 1;
        const int step = j < pages.size() ? pages[j] - pages[i] : 0;
        if ((step == 1 || step == -1) && blocks[j] - blocks[i] == step)
            while (j < pages.size() && pages[j] - pages[j - 1] == step && blocks[j] - blocks[j - 1] == step) ++j;
        const size_t lo = step < 0 && j > i + 1 ? j - 1 : i;   // the run's lowest page, with the lowest block
        uint8_t* pg = kv_pool + static_cast<size_t>(pages[lo]) * page_b;
        uint8_t* bl = host_pool + static_cast<size_t>(blocks[lo]) * page_b;
        host_dst.push_back(put ? bl : pg), host_src.push_back(put ? pg : bl), host_len.push_back((j - i) * page_b);
        if (host_k16) {   // Key16: the pages' copies of the index keys travel with them
            uint8_t* pk = ikey16 + static_cast<size_t>(pages[lo]) * qsa::kK16Page;
            uint8_t* bk = host_k16 + static_cast<size_t>(blocks[lo]) * qsa::kK16Page;
            host_dst.push_back(put ? bk : pk), host_src.push_back(put ? pk : bk), host_len.push_back((j - i) * qsa::kK16Page);
        }
        i = j;
    }
    return host_batch(false);
}

// The copies in host_dst / host_src / host_len on the copy stream, after the main stream's work so far. Measured
// (tests/engine/hostcache_tests copy): plain cudaMemcpyAsync copies run at 120-130 GB/s, one
// cudaMemcpyBatchAsync call at 58-62 GB/s however few and large its pieces are; a plain call costs ~25 us of the host's
// time, and a plain host-to-host copy (h2h: the snapshot entries) is fully synchronous (the host waits for the copy
// stream's earlier work and the copy). So: device <-> host plain when the pieces are few (pages and blocks matched by
// rank: 2-8 for 47K tokens), host <-> host plain when the caller waits anyway (host_sync); else one batch call, which
// never holds the host.
Result<void> Core::Impl::host_batch(bool h2h) {
    FP4_TRY(host_order());
    if (host_dst.empty()) return {};
    constexpr size_t kPlainMax = 32;   // plain device <-> host calls: at most ~1 ms of the host's time
    if (h2h ? host_sync : host_dst.size() <= kPlainMax) {
        for (size_t i = 0; i < host_dst.size(); ++i)
            FP4_CUDA(cudaMemcpyAsync(host_dst[i], host_src[i], host_len[i], cudaMemcpyDefault, copy_stream.get()));
    } else {
        cudaMemcpyAttributes at{};
        at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        at.flags = cudaMemcpyFlagPreferOverlapWithCompute;
        size_t idx = 0;
        FP4_CUDA(cudaMemcpyBatchAsync(host_dst.data(), host_src.data(), host_len.data(), host_dst.size(), &at, &idx, 1,
                                      copy_stream.get()));
    }
    return {};
}

// A snapshot entry to blocks (put) or back, one block per page_b bytes of the entry; neighbouring blocks are one copy.
Result<void> Core::Impl::host_snap(int e, std::span<const int> blocks, bool put) {
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    const size_t nb = (snap_bytes + page_b - 1) / page_b;
    if (blocks.size() != nb) return fail("host tier: a snapshot takes {} blocks, not {}", nb, blocks.size());
    for (int b : blocks)
        if (b < 0 || b >= host_n) return fail("host tier: block {} out of range", b);
    uint8_t* entry = snap_pool + static_cast<size_t>(e) * snap_bytes;
    host_dst.clear(), host_src.clear(), host_len.clear();
    for (size_t i = 0; i < nb;) {
        size_t j = i + 1;
        while (j < nb && blocks[j] == blocks[j - 1] + 1) ++j;
        const size_t off = i * page_b, len = std::min(j * page_b, snap_bytes) - off;
        uint8_t* bl = host_pool + static_cast<size_t>(blocks[i]) * page_b;
        host_dst.push_back(put ? bl : entry + off), host_src.push_back(put ? entry + off : bl), host_len.push_back(len);
        i = j;
    }
    return host_batch(true);
}

// Moves host_upto past every fence whose event has fired (in order); a failed copy is kept in host_error.
void Core::Impl::host_poll() {
    size_t n = 0;
    for (; n < host_fences.size(); ++n) {
        const cudaError_t got = cudaEventQuery(host_fences[n].second);
        if (got == cudaErrorNotReady) break;
        if (got != cudaSuccess && host_error.empty()) host_error = std::string("host tier copy: ") + cudaGetErrorString(got);
        host_upto = host_fences[n].first;
        host_spare.push_back(host_fences[n].second);
    }
    host_fences.erase(host_fences.begin(), host_fences.begin() + static_cast<std::ptrdiff_t>(n));
}

void Core::Impl::read_row(int row, StepResult* out) const {
    const HeadHost& h = *head_host;
    out->argmax = h.argmax[row], out->max_logit = h.max_logit[row], out->lse = h.lse[row];
    std::memcpy(out->top_id, h.top_id + static_cast<size_t>(row) * kTopK, sizeof out->top_id);
    std::memcpy(out->top_logit, h.top_logit + static_cast<size_t>(row) * kTopK, sizeof out->top_logit);
    std::memcpy(out->top_logprob, h.top_logprob + static_cast<size_t>(row) * kTopK, sizeof out->top_logprob);
}

Result<void> Core::Impl::do_reset(int s) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (job.slot == s) job.slot = -1;   // a read in progress is dropped with the slot's content
    if (in_joint(s)) return fail("slot {} is in the middle of a joint prompt chunk", s);
    if (staged.slot == s) staged.valid = false;
    SlotState& st = slot[s];
    for (int p : st.pages) release_page(p);
    st = SlotState{};
    end_save[static_cast<size_t>(s)] = EndSave{};   // a pending save goes with the content
    FP4_CUDA(cudaMemsetAsync(gdn_state + static_cast<size_t>(s) * 30 * gfl, 0, 30 * (gfl * 4),
                             stream.get()));
    if (drafter) FP4_CUDA(kern::draft_rings_clear(rings, s, stream.get()));
    if (dmodel.hot) prompt_ids[static_cast<size_t>(s)] = PromptIds{};
    return {};
}

Result<void> Core::Impl::do_profile(int s, int reps, Profile* out, std::span<const int32_t> window) {
    FP4_TRY(flush(-1));   // the timed graphs are launched again and again with one control block: nothing pending
    FP4_TRY(do_reset(s));
    // a few real tokens first, so every buffer the family graphs read holds the values of a real pass
    const int32_t warm[4] = {248045, 846, 198, 9419};
    WindowOut wo[1];
    for (int32_t t : warm) {
        const WindowIn wi{s, std::span<const int32_t>(&t, 1)};
        FP4_TRY(run_window(std::span(&wi, 1), Mode::score, wo, nullptr));
    }
    const int32_t timed = 1814;   // the timed passes all compute this position again
    const int rows = window.empty() ? 1 : static_cast<int>(window.size());
    const WindowIn wi{s, window.empty() ? std::span<const int32_t>(&timed, 1) : window};
    auto n = fill(std::span(&wi, 1), window.empty() ? Mode::score : Mode::decode);
    if (!n) return std::unexpected(n.error());
    for (int j = 0; j < rows; ++j) ctl->hfull[j] = 0, ctl->hk[j] = 1;   // the head as for greedy decode rows (screened)
    auto timer = gpu::EventTimer::create();
    if (!timer) return std::unexpected(timer.error());
    auto time_graph = [&](const gpu::Graph& g) -> Result<double> {
        std::vector<double> ms;
        for (int i = 0; i < reps; ++i) {
            FP4_TRY(timer->start(stream.get()));
            FP4_TRY(g.launch(stream.get()));
            FP4_TRY(timer->stop(stream.get()));
            auto m = timer->ms();
            if (!m) return std::unexpected(m.error());
            ms.push_back(*m);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    if (rows > 1) {   // a decode window: its own graphs (the families with the head, no body graph)
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(rows, true, false, kAll); });
        if (!g) return fail_with("capturing the profiled window", g.error());
        auto full = time_graph(*g);
        if (!full) return std::unexpected(full.error());
        out->pass_ms = *full, out->body_ms = 0;
        out->kernels = static_cast<int>(g->nodes());
    } else {
        auto full = time_graph(g_full[0]);
        if (!full) return std::unexpected(full.error());
        auto body = time_graph(g_body[0]);
        if (!body) return std::unexpected(body.error());
        out->pass_ms = *full, out->body_ms = *body;
        out->kernels = static_cast<int>(g_full[0].nodes());
    }
    out->families.clear();
    const char* names[kFamilies] = {"hyper-connections (81 reads)", "Gated DeltaNet (30 layers)",
                                    "attention QSA (10 layers + commit)", "MoE (40 layers, 8 experts)",
                                    "PLE / n-gram (layer 1)", "head (lm_head + top-k + accept)",
                                    "DFlash 2 taps + ring commit"};
    out->bytes = 0;
    for (int f = 0; f < kFamilies; ++f) {
        if (f == 6 && !drafter) continue;
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(rows, true, false, 1u << f); });
        if (!g) return fail_with("capturing a family graph", g.error());
        const int nk = fam_kernels[f];
        auto ms = time_graph(*g);
        if (!ms) return std::unexpected(ms.error());
        out->families.push_back({names[f], nk, *ms, fam_bytes[f]});
        out->bytes += fam_bytes[f];
    }
    // The machine's measured read rate, same process, same memory: plain reads of 1 GiB at 8 places in the device
    // block (the weights and buffers), the best one (best of 3 each). The plain-read ceiling of this chip is 278-286
    // GB/s. One read of the whole block is slower (195-244 GB/s, tests/load/placement --probe); chained chunked reads
    // with PDL reach 2-4 % more.
    {
        const auto* base = static_cast<const uint8_t*>(arena->device_base());
        const size_t used = arena->device_used() & ~size_t{4095};
        const size_t piece = std::min(size_t{1} << 30, used);
        out->read_gbps = 0;
        for (int i = 0; i < 8; ++i) {
            const size_t off = ((used - piece) / 7 * i) & ~size_t{4095};
            auto g = gpu::read_gbps(base + off, piece, stream.get(), 3);
            if (!g) return std::unexpected(g.error());
            out->read_gbps = std::max(out->read_gbps, *g);
        }
    }
    FP4_TRY(stream.sync());
    return do_reset(s);
}

Result<void> Core::Impl::do_fingerprint(int s, Fingerprint* out) {
    if (!opt.test_hooks) return fail("the core was opened without test hooks");
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    FP4_TRY(flush(s));
    const SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    FP4_CUDA(cudaMemsetAsync(hash_acc, 0, 64, cs));
    FP4_CUDA(hash_add(gdn_state + static_cast<size_t>(s) * 30 * gfl, 30 * gfl, 0, hash_acc + 0, cs));
    // TAIL: only the entries of the open group's committed positions 4 floor(pos/4) .. pos-1 mean anything
    for (int l = 0; l < qsa::kLayers; ++l)
        for (int p = st.pos & ~3; p < st.pos; ++p)
            FP4_CUDA(hash_add(tail + static_cast<size_t>(s) * qsa::kTailFloats + (static_cast<size_t>(l) * 4 + (p & 3)) * qsa::kIdxDim,
                              qsa::kIdxDim, (uint64_t(l) * 4 + (p & 3)) << 32, hash_acc + 1, cs));
    // KV: K and V cells of positions < pos, group keys of the complete groups, every layer
    for (size_t pi = 0; pi * 256 < static_cast<size_t>(st.pos); ++pi) {
        const int cells = std::min(256, st.pos - static_cast<int>(pi) * 256);
        const int groups = std::clamp(st.pos / 4 - static_cast<int>(pi) * 64, 0, 64);
        const uint8_t* page = kv_pool + static_cast<size_t>(st.pages[pi]) * page_b;
        for (int l = 0; l < qsa::kLayers; ++l) {
            const uint8_t* blk = page + static_cast<size_t>(l) * qsa::layer_bytes(kv8);
            const uint64_t salt = (static_cast<uint64_t>(pi) * 16 + l) << 36;
            for (int h = 0; h < qsa::kKvHeads; ++h) {
                if (kv8) {   // codes and exponents (4 per cell: one word)
                    const size_t off = static_cast<size_t>(h) * qsa::kPageTokens;
                    FP4_CUDA(hash_add(blk + off * qsa::kCell8, cells * qsa::kCell8 / 4, salt | (uint64_t(h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerV8 + off * qsa::kCell8, cells * qsa::kCell8 / 4,
                                      salt | (uint64_t(2 + h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerKe8 + off * qsa::kKv8Exps, cells, salt | (uint64_t(5 + h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerVe8 + off * qsa::kKv8Exps, cells, salt | (uint64_t(7 + h) << 32), hash_acc + 2, cs));
                    continue;
                }
                const size_t off = static_cast<size_t>(h) * qsa::kPageTokens * qsa::kCellBytes;
                FP4_CUDA(hash_add(blk + qsa::kLayerK + off, cells * qsa::kCellBytes / 4, salt | (uint64_t(h) << 32), hash_acc + 2, cs));
                FP4_CUDA(hash_add(blk + qsa::kLayerV + off, cells * qsa::kCellBytes / 4, salt | (uint64_t(2 + h) << 32), hash_acc + 2, cs));
            }
            FP4_CUDA(hash_add(blk + qsa::layer_kg(kv8), static_cast<size_t>(groups) * qsa::kIdxDim, salt | (uint64_t(4) << 32), hash_acc + 2, cs));
        }
    }
    for (int p = std::max(0, st.pos - 9); p < st.pos; ++p)
        FP4_CUDA(hash_add(ring + (static_cast<size_t>(s) * ring_rows + p % ring_rows) * kW, kW, uint64_t(p) << 32, hash_acc + 3, cs));
    if (drafter)
        FP4_CUDA(hash_ring(rings.kv, rings.tag, s, std::max(0, st.pos - kDraftReach), st.pos, hash_acc + 5, cs));
    unsigned long long h[6];
    FP4_CUDA(cudaMemcpyAsync(h, hash_acc, sizeof h, cudaMemcpyDeviceToHost, cs));
    FP4_TRY(stream.sync());
    out->gdn = h[0], out->tail = h[1], out->kv = h[2], out->ring = h[3], out->draft = h[5];
    out->pos = st.pos, out->prev1 = st.prev1, out->prev2 = st.prev2;
    return {};
}

// ------------------------------------------------------------------------------------------------ Core

// Here rather than in ~Core: an open that fails (Core::open, and engine.cpp's retry with smaller pools after an
// out-of-memory) ends through this destructor alone, with start-up work possibly still queued on the stream (load
// conversions, stage-2 copies, graph uploads). It ends before the arena and the mapped memory it writes are freed.
Core::Impl::~Impl() {
    if (stream.get()) cudaStreamSynchronize(stream.get());
    if (moe_side.get()) cudaStreamSynchronize(moe_side.get());
    if (copy_stream.get()) {   // host tier: copies in flight end before their memory goes
        cudaStreamSynchronize(copy_stream.get());
        for (auto& f : host_fences) cudaEventDestroy(f.second);
        for (cudaEvent_t e : host_spare) cudaEventDestroy(e);
        if (host_main) cudaEventDestroy(host_main);
    }
}

Core::Core(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Core::~Core() = default;

std::unique_ptr<Core> Core::open(const CoreOptions& options, std::string* error, OpenInfo* info) {
    auto impl = std::make_unique<Impl>();
    impl->opt = options;
    auto r = impl->init();
    if (!r && !impl->w4_late.empty()) {
        // The side file's hash, worked out beside the start, refused the file after the plan had counted it in: the
        // whole start again with the file refused from the beginning (the form without dense_w4, the warning), the
        // first one's memory freed before the second asks for its own. A wrong file costs one start more (its load
        // included).
        const std::string why = impl->w4_late;
        impl.reset();
        impl = std::make_unique<Impl>();
        impl->opt = options;
        impl->w4_refused = why;
        r = impl->init();
    }
    if (info) {
        info->planned = impl->planned;
        info->kv_gib = impl->pool.kv_gib, info->kv_auto = impl->pool.kv_auto;
        info->snapshots = impl->pool.snapshots, info->snapshots_auto = impl->pool.snapshots_auto;
    }
    if (!r) {
        if (error) *error = r.error().message;
        return nullptr;
    }
    if (options.verbose) log_detail(impl->report);
    return std::unique_ptr<Core>(new Core(std::move(impl)));
}

bool Core::plan(const CoreOptions& options, double device_before, const SystemMemory& machine, MemoryReport* out,
                std::string* error) {
    auto impl = std::make_unique<Impl>();
    impl->opt = options;
    impl->plan_only = true;
    impl->device_before = device_before;
    impl->sys = machine;
    auto lp = impl->configure();
    if (!lp) {
        if (error) *error = lp.error().message;
        return false;
    }
    *out = impl->memory();
    return true;
}

MemoryReport Core::Impl::memory() const {
    const Impl& m = *this;
    MemoryReport n;
    n.system = m.sys;
    n.pool = m.pool;
    n.device_weights = m.weights_device;
    n.device_tables = m.device_tables;
    n.engine_parts = m.dry_parts;
    if (!m.pool.ok) {   // the last dry layout had no pool: the planned pool's bytes (with Key16's copy) as the KV part
        double rest = m.pool.device_bytes - m.weights_device - static_cast<double>(16ull << 20);
        for (double x : n.engine_parts) rest -= x;
        n.engine_parts[kPartKv] += std::max(0.0, rest);
    }
    // without the pool's final layout (a plan that failed): the block less the weights
    n.device_engine = m.pool.ok ? m.engine_device : m.pool.device_bytes - m.weights_device;
    n.device_before = device_before;
    n.device_graphs = m.graph_bytes;
    n.pinned_tables = m.pinned_tables, n.pinned_buffers = m.pinned_buffers, n.pinned_host = m.host_gib * kGiB;
    n.host_ngram_cache = m.opt.ngram_ssd ? static_cast<double>(m.opt.ngram_cache_mib) * 1048576.0 : 0.0;
    n.pinned_snapshots = static_cast<double>(m.pool.snapshots) * static_cast<double>(m.snap_bytes);
    n.kv_tokens = m.pool.kv_pages * 256;
    n.max_context = m.opt.max_context, n.slots = m.opt.slots;
    n.dense_w4 = m.w4;
    return n;
}

MemoryReport Core::memory() const { return impl_->memory(); }

int Core::pin_launch_thread() {
    auto r = gpu::pin_launch_thread();
    return r ? *r : -1;
}

int Core::slots() const { return impl_->opt.slots; }
bool Core::has_drafter() const { return impl_->drafter; }
bool Core::broken() const { return impl_->broken; }
bool Core::masks() const { return impl_->mask_host != nullptr; }
int Core::prompt_chunk() const { return impl_->chunk_cap; }

bool Core::hess_dump(std::string* error) {
    Impl& m = *impl_;
    auto bad = [&](std::string w) {
        if (error) *error = std::move(w);
        return false;
    };
    if (m.hess.empty()) return bad("QWEN4_W4_HESS was not set at open");
    if (cudaStreamSynchronize(m.stream.get()) != cudaSuccess) return bad("stream");
    std::vector<unsigned long long> n(m.hess.size());
    if (cudaMemcpy(n.data(), m.hess_n, n.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of the counts");
    std::error_code ec;
    std::filesystem::create_directories(m.hess_dir, ec);
    std::string js = "[\n";
    std::vector<float> h;
    for (size_t i = 0; i < m.hess.size(); ++i) {
        const Impl::Hess& e = m.hess[i];
        h.resize(static_cast<size_t>(e.K) * e.K);
        if (cudaMemcpy(h.data(), e.H, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of H");
        const std::string name = std::format("L{:02}_{}.f32", e.layer, e.what);
        std::FILE* f = std::fopen((std::filesystem::path(m.hess_dir) / name).string().c_str(), "wb");
        if (!f || std::fwrite(h.data(), 4, h.size(), f) != h.size()) {
            if (f) std::fclose(f);
            return bad("cannot write " + name);
        }
        std::fclose(f);
        js += std::format("  {{\"file\": \"{}\", \"layer\": {}, \"what\": \"{}\", \"K\": {}, \"rows\": {}}}{}\n", name, e.layer,
                          e.what, e.K, n[i], i + 1 < m.hess.size() ? "," : "");
    }
    js += "]\n";
    std::FILE* f = std::fopen((std::filesystem::path(m.hess_dir) / "hess.json").string().c_str(), "wb");
    if (!f) return bad("cannot write hess.json");
    std::fwrite(js.data(), 1, js.size(), f);
    std::fclose(f);
    return true;
}

// QWEN4_DUMP_QSA: per dumped layer a (attention index) <dir>/iq_a<a>.f32 = int32 {64, rows, 4, 128} then
// [rows][4][128] f32, row i the index queries of position 64 i (zeros where no chunk row sat there; rows below
// position 2,052 hold stale values: they do not select), and <dir>/kg_a<a>.f32 = int32 {groups, 128, pos, 0} then
// [groups][128] f32, the slot's group keys of its complete groups.
bool Core::qsa_dump(int slot, std::string* error) {
    Impl& m = *impl_;
    auto bad = [&](std::string w) {
        if (error) *error = std::move(w);
        return false;
    };
    if (m.qdump_dir.empty()) return bad("QWEN4_DUMP_QSA was not set at open");
    if (slot < 0 || slot >= m.opt.slots) return bad("slot");
    if (cudaStreamSynchronize(m.stream.get()) != cudaSuccess) return bad("stream");
    std::error_code ec;
    std::filesystem::create_directories(m.qdump_dir, ec);
    const int pos = m.slot[static_cast<size_t>(slot)].pos, groups = pos / 4;
    auto write = [&](const std::string& name, const int32_t (&hdr)[4], const std::vector<float>& v) {
        std::FILE* f = std::fopen((std::filesystem::path(m.qdump_dir) / name).string().c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fwrite(hdr, 4, 4, f) == 4 && std::fwrite(v.data(), 4, v.size(), f) == v.size();
        std::fclose(f);
        return ok;
    };
    std::vector<float> v;
    for (int k = 0; k < Impl::kQdumpLayers; ++k) {
        const int a = Impl::kQdumpLayer[k];
        const int rows = std::min(m.qdump_rows, (pos + 63) / 64);
        v.resize(static_cast<size_t>(rows) * 512);
        if (cudaMemcpy(v.data(), m.qdump[k], v.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of iq");
        if (!write(std::format("iq_a{}.f32", a), {64, rows, 4, 128}, v)) return bad("cannot write iq");
        v.assign(static_cast<size_t>(groups) * 128, 0.0f);
        const size_t page_b = qsa::page_bytes(m.kv8);
        const size_t off = static_cast<size_t>(a) * qsa::layer_bytes(m.kv8) + qsa::layer_kg(m.kv8);
        for (int p = 0; p * 64 < groups; ++p) {
            const int id = m.slot[static_cast<size_t>(slot)].pages[static_cast<size_t>(p)];
            const int n = std::min(64, groups - p * 64);
            if (cudaMemcpy(v.data() + static_cast<size_t>(p) * 64 * 128, m.kv_pool + static_cast<size_t>(id) * page_b + off,
                           static_cast<size_t>(n) * 128 * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return bad("copy of KG");
        }
        if (!write(std::format("kg_a{}.f32", a), {groups, 128, pos, 0}, v)) return bad("cannot write KG");
    }
    // the last chunk's selections: <dir>/sel_a<a>.i32 = int32 {pos0, rows, 512, 0} then [rows][512]
    qsa::Slot sl{};
    if (cudaMemcpy(&sl, m.qsel_slot, sizeof sl, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of the slot");
    for (int a = 0; a < 9; ++a) {   // the last attention layer selects nothing in a chunk
        v.resize(static_cast<size_t>(sl.nrows) * 512);
        if (cudaMemcpy(v.data(), m.qsel_dump[a], v.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of sel");
        if (!write(std::format("sel_a{}.i32", a), {sl.pos0, sl.nrows, 512, 0}, v)) return bad("cannot write sel");
    }
    return true;
}

int Core::max_context() const { return impl_->opt.max_context; }
int Core::kv_tokens() const { return impl_->kv_pages * 256; }
int Core::rope_delta(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].delta : 0;
}
int Core::media_end(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].media_end : 0;
}
int Core::position(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].pos : 0;
}

int Core::wide_rows() const { return impl_->wide; }
int Core::multi_rows() const { return impl_->multi_wide ? impl_->wide : kMaxWindow; }
int Core::multi_drafts() const { return impl_->multi_two ? kDraftSlotsMany : kDraftSlotsPerCall; }
int Core::leaf_capacity() const {
    return impl_->leaf_cap;
}
double Core::last_launch_us() const { return impl_->launch_us; }
double Core::last_wait_us() const { return impl_->wait_us; }
double Core::load_seconds() const { return impl_->load_s; }
std::string Core::startup_report() const { return impl_->report; }
int Core::last_bucket() const { return impl_->last_bucket; }

static bool fail_out(const Error& e, std::string* error) {
    if (error) *error = e.message;
    return false;
}

unsigned Core::stage2() const { return impl_->stage2g; }
bool Core::prompt_k8() const { return impl_->prompt_k8; }
bool Core::prompt_r16() const { return impl_->prompt_r16; }
int Core::prompt_hc2() const { return impl_->hc2; }
bool Core::prompt_mz16() const { return impl_->mz16; }
bool Core::prompt_wht() const { return impl_->wht; }
bool Core::prompt_mz8() const { return impl_->mz8; }
bool Core::prompt_out64() const { return impl_->out64; }
bool Core::prompt_qfuse() const { return impl_->qfuse; }
int Core::prompt_k8_min() const { return impl_->prompt_k8 ? impl_->k8_min : 0; }
bool Core::ngram_on() const { return impl_->ngram != nullptr; }
void Core::ngram_totals(uint64_t* requested, uint64_t* hit, uint64_t* reads, uint64_t* wait_us) const {
    NgramSsdTotals t{};
    if (impl_->ngram) impl_->ngram->totals(&t);
    *requested = t.pages_requested, *hit = t.pages_hit, *reads = t.ssd_reads, *wait_us = t.wait_us;
}

bool Core::score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, ScoreRows* out,
                 std::string* error) {
    return score(slot, tokens, gather, {}, out, error);
}

bool Core::score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                 std::span<const uint8_t> force, ScoreRows* out, std::string* error, const MediaPlan* media) {
    if (!out) return fail_out(Error{"score: no output"}, error);
    if (auto r = impl_->do_score(slot, tokens, gather, force, out, media); !r) return fail_out(r.error(), error);
    return true;
}

unsigned stage2_from_env() {
    if (const char* e = std::getenv("QWEN4_STAGE2")) {
        unsigned m = 0;
        std::string_view v(e);
        for (size_t a = 0; a < v.size();) {
            size_t b = v.find(',', a);
            if (b == std::string_view::npos) b = v.size();
            const std::string_view w = v.substr(a, b - a);
            if (w == "gdn") m |= kStageGdn;
            else if (w == "attn") m |= kStageAttn;
            else if (w == "attn_q") m |= kStageAttnQ;
            else if (w == "attn_k") m |= kStageAttnK;
            else if (w == "attn_v") m |= kStageAttnV;
            else if (w == "attn_o") m |= kStageAttnO;
            else if (w == "shared") m |= kStageShared;
            else if (w == "hc") m |= kStageHc;
            else if (w == "head") m |= kStageHead;
            else if (w == "moe_y") m |= kStageMoeY;
            else if (w == "kv8") m |= kStageKv8;
            else if (w == "moe_a8") m |= kStageMoeA8;
            else if (w == "dense_a8") m |= kStageDenseA8;
            else if (w == "dense_w4") m |= kStageDenseW4;
            a = b + 1;
        }
        return m;
    }
    if (const char* e = std::getenv("QWEN4_STAGE")) return std::atoi(e) == 2 ? kStageAvailable : 0u;
    return kStageDefault;
}

unsigned serve_stage2() {
    unsigned m = kStageServe;
    if (const char* e = std::getenv("QWEN4_KV8"); e && *e) m = e[0] == '0' ? m & ~kStageKv8 : m | kStageKv8;
    return m;
}

std::string stage_name(unsigned g) {
    if (!g) return "stage 1";
    std::string s = "stage 2 (";
    // all four attention parts print as "attn", fewer as their own names
    const bool attn = (g & kStageAttn) == kStageAttn;
    const std::pair<unsigned, const char*> names[] = {
        {kStageGdn, "gdn"},         {attn ? kStageAttn : kStageAttnQ, attn ? "attn" : "attn_q"},
        {attn ? 0u : kStageAttnK, "attn_k"}, {attn ? 0u : kStageAttnV, "attn_v"}, {attn ? 0u : kStageAttnO, "attn_o"},
        {kStageShared, "shared"},   {kStageHc, "hc"}, {kStageHead, "head"}, {kStageMoeY, "moe_y"},
        {kStageKv8, "kv8"}, {kStageMoeA8, "moe_a8"}, {kStageDenseA8, "dense_a8"}, {kStageDenseW4, "dense_w4"}};
    bool first = true;
    for (const auto& [bit, name] : names)
        if (g & bit) s += std::string(first ? "" : ", ") + name, first = false;
    return s + ")";
}

bool Core::reset(int slot, std::string* error) {
    if (auto r = impl_->do_reset(slot); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::step(int slot, int token, bool logits, StepResult* out, std::string* error) {
    Impl& m = *impl_;
    const int32_t t = token;
    const WindowIn wi{slot, std::span<const int32_t>(&t, 1)};
    WindowOut wo[1];
    if (auto r = m.run_window(std::span(&wi, 1), logits ? Mode::score : Mode::prompt, wo, nullptr); !r)
        return fail_out(r.error(), error);
    if (logits && out) m.read_row(0, out);
    return true;
}

bool Core::prompt(int slot, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, std::string* error,
                  int nv4) {
    if (auto r = impl_->do_prompt(slot, tokens, progress, nv4); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::prompt_start(int slot, std::span<const int32_t> tokens, std::string* error, int w4, const MediaPlan* media,
                        int snap) {
    if (auto r = impl_->job_start(slot, tokens, w4, media, snap); !r) return fail_out(r.error(), error);
    return true;
}
int Core::snapshot_reach() const { return impl_->stage_snap ? kSnapReach : 0; }

bool Core::prompt_run(int parts, int* read, bool* finished, std::string* error) {
    int rd = 0;
    bool fin = false;
    if (auto r = impl_->job_run(parts, &rd, &fin); !r) {
        impl_->job.slot = -1;
        return fail_out(r.error(), error);
    }
    if (read) *read = rd;
    if (finished) *finished = fin;
    return true;
}

void Core::prompt_abort() { impl_->job.slot = -1; }
int Core::prompt_slot() const { return impl_->job.slot; }
bool Core::prompt_parts() const { return impl_->have_parts; }
bool Core::prompt_mid_chunk() const { return impl_->job.slot >= 0 && impl_->job.part != 0; }
void Core::set_part_chunk(int rows) { impl_->part_force = rows; }
bool Core::prompt_joint(std::span<const JointSeq> seqs, std::string* error) {
    if (auto r = impl_->do_prompt_joint(seqs); !r) return fail_out(r.error(), error);
    return true;
}
int Core::joint_rows() const {
    const Impl& m = *impl_;
    return m.joint_b1 > 0 ? std::min(kJointRows, kChunkBuckets[m.joint_b1 - 1]) : 0;
}
int Core::joint_slots() const { return impl_->joint_b1 > 0 || impl_->joint_k8_rows > 0 ? impl_->joint_slots : 0; }
int Core::joint_k8_rows() const { return impl_->joint_k8_rows; }
bool Core::prompt_joint_start(std::span<const JointSeq> seqs, std::string* error) {
    if (auto r = impl_->joint_start(seqs); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::prompt_joint_run(int parts, bool* finished, std::string* error) {
    bool fin = false;
    if (auto r = impl_->joint_run(parts, &fin); !r) {
        impl_->jjob.n = 0;
        return fail_out(r.error(), error);
    }
    if (finished) *finished = fin;
    return true;
}
void Core::prompt_joint_abort() { impl_->jjob.n = 0; }
int Core::joint_keys_of(int end) {   // qsa kg16_kernel: the groups of the piece's last row when they select
    const int g = end >> 2;
    return g > qsa::kBudget ? g : 0;
}
int Core::joint_keys(int end) const { return joint_keys_of(end); }
int Core::joint_key_cap() const { return impl_->kg16_groups; }

int Core::kv_free_pages() const { return impl_->free_pages.size(); }
bool Core::kv_on_demand() const { return impl_->kv_vm != nullptr; }
int Core::kv_unused_pages() const { return impl_->free_pages.size() + impl_->free_unbacked.size(); }
int Core::kv_room(int need) { return impl_->kv_room(need); }
void Core::kv_trim() {
    Impl& m = *impl_;
    if (!m.kv_vm) return;
    const double cost = static_cast<double>(m.page_b) + (m.key16 ? static_cast<double>(qsa::kK16Page) : 0.0);
    if (static_cast<double>(m.free_pages.size()) * cost > kKvTrimHigh) m.kv_trim_to(static_cast<int>(kKvKeep / cost));
}
void Core::set_kv_map_cap(double gib) {
    impl_->kv_map_cap = static_cast<size_t>(gib * kGiB);
    impl_->kv_grow_failed = Clock::time_point{};   // the next kv_room tries at once
}
double Core::kv_mapped_gib() const {
    return impl_->kv_vm ? static_cast<double>(impl_->kv_vm->mapped_bytes()) / kGiB
                        : static_cast<double>(impl_->pool_block_bytes()) / kGiB;
}
std::span<const int> Core::slot_pages(int slot) const {
    if (slot < 0 || slot >= impl_->opt.slots) return {};
    return impl_->slot[static_cast<size_t>(slot)].pages;
}
void Core::retain_pages(std::span<const int> pages) {
    for (int p : pages)
        if (p >= 0 && p < impl_->kv_pages && impl_->page_ref[static_cast<size_t>(p)] > 0) ++impl_->page_ref[static_cast<size_t>(p)];
}
void Core::release_pages(std::span<const int> pages) {
    for (int p : pages) impl_->release_page(p);
}
std::vector<int> Core::take_pages(int n) {
    impl_->kv_room(n);
    std::vector<int> v;
    for (int p; static_cast<int>(v.size()) < n && (p = impl_->alloc_page()) >= 0;) v.push_back(p);
    return v;
}
int Core::page_refs(int page) const {
    return page >= 0 && page < impl_->kv_pages ? impl_->page_ref[static_cast<size_t>(page)] : 0;
}

int Core::host_blocks() const { return impl_->host_n; }
size_t Core::host_block_bytes() const { return impl_->page_b; }
int Core::host_snapshot_blocks() const {
    return static_cast<int>((impl_->snap_bytes + impl_->page_b - 1) / impl_->page_b);
}
bool Core::host_put_pages(std::span<const int> pages, std::span<const int> blocks, std::string* error) {
    if (auto r = impl_->host_pages(pages, blocks, true); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::host_get_pages(std::span<const int> blocks, std::span<const int> pages, std::string* error) {
    if (auto r = impl_->host_pages(pages, blocks, false); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::host_put_snapshot(int entry, std::span<const int> blocks, std::string* error) {
    if (auto r = impl_->host_snap(entry, blocks, true); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::host_get_snapshot(std::span<const int> blocks, const SnapshotInfo& info, int entry, std::string* error) {
    if (auto r = impl_->host_snap(entry, blocks, false); !r) return fail_out(r.error(), error);
    impl_->snap_info[static_cast<size_t>(entry)] = info;
    return true;
}
bool Core::host_fence(uint64_t* fence, std::string* error) {
    Impl& m = *impl_;
    if (!m.host_n) return fail_out(Error{"the host tier is off (host_cache_gib 0)"}, error);
    cudaEvent_t e = nullptr;
    if (!m.host_spare.empty()) {
        e = m.host_spare.back();
        m.host_spare.pop_back();
    } else if (const cudaError_t c = cudaEventCreateWithFlags(&e, cudaEventDisableTiming); c != cudaSuccess) {
        return fail_out(Error{std::string("cudaEventCreate: ") + cudaGetErrorString(c)}, error);
    }
    if (const cudaError_t c = cudaEventRecord(e, m.copy_stream.get()); c != cudaSuccess) {
        m.host_spare.push_back(e);
        return fail_out(Error{std::string("cudaEventRecord: ") + cudaGetErrorString(c)}, error);
    }
    m.host_fences.emplace_back(m.host_next, e);
    *fence = m.host_next++;
    return true;
}
bool Core::host_done(uint64_t fence) {
    Impl& m = *impl_;
    if (fence <= m.host_upto) return true;
    m.host_poll();
    return fence <= m.host_upto;
}
bool Core::host_wait(uint64_t fence, std::string* error) {
    Impl& m = *impl_;
    while (fence > m.host_upto && !m.host_fences.empty()) {
        cudaEventSynchronize(m.host_fences.front().second);   // its error, if any, comes from the query in host_poll
        m.host_poll();
    }
    if (!m.host_error.empty()) return fail_out(Error{m.host_error}, error);
    return true;
}
void Core::set_host_wait(bool on) { impl_->host_sync = on; }
uint8_t* Core::host_block(int block) const {
    const Impl& m = *impl_;
    return block >= 0 && block < m.host_n ? m.host_pool + static_cast<size_t>(block) * m.page_b : nullptr;
}
uint8_t* Core::host_block_k16(int block) const {
    const Impl& m = *impl_;
    return m.host_k16 && block >= 0 && block < m.host_n ? m.host_k16 + static_cast<size_t>(block) * qsa::kK16Page : nullptr;
}
size_t Core::host_k16_bytes() const { return impl_->host_k16 ? qsa::kK16Page : 0; }
// Everything here changes the bits a prompt read leaves in the pages and the snapshot entries, or where they lie:
// the forms are those in effect (after configure), not the options asked for.
std::string Core::cache_fingerprint() const {
    const Impl& m = *impl_;
    std::string s = std::format("stage2 {:#x}; key16 {}; prompt_k8 {} min {} r16 {} hc2 {} gdnc {} a16 {} k4x2 {} qfuse {}; "
                                "chunk {}; gdn16 {}; w4 ",
                                m.stage2g, m.key16 ? 1 : 0, m.prompt_k8 ? 1 : 0, m.prompt_k8 ? m.k8_min : 0,
                                m.prompt_r16 ? 1 : 0, m.hc2, m.gdnc ? 1 : 0, m.a16 ? 1 : 0, m.k4x2 ? 1 : 0, m.qfuse ? 1 : 0,
                                m.opt.prompt_chunk, m.gdn16);
    s += m.w4 ? std::format("{} skip {}", m.w4_hash_got, m.w4_skip_list) : std::string("off");
    if (m.mz16) s += "; mz16";   // only when on
    if (m.wht) s += "; wht";
    if (m.wht_shared) s += std::format("; wht shared {:#x} router {:#x}", m.wht_shared, m.wht_router);
    if (m.mz8) s += "; mz8";
    if (m.out64) s += "; out64";
    if (m.k4x1) s += std::format("; k4x1 {:#x} two {}", m.k4x1, kK4x1TwoMin);   // only when on
    if (m.kvshare) s += "; kvshare";
    if (m.kvall) s += "; kvall";
    if (m.kvf16) s += "; kvf16";
    if (m.sel8) s += "; sel8";
    if (m.ysum) s += "; ysum";
    s += std::format("; page {} k16 {}; snapshot {} tail {} ple {} dkv {} dtag {} ring {} gdn {} drafter {}", m.page_b,
                     m.host_k16 ? qsa::kK16Page : 0, m.snap_bytes, m.snap_off_tail, m.snap_off_ple, m.snap_off_dkv,
                     m.snap_off_dtag, m.ring_rows, m.gfl, m.drafter ? 1 : 0);
    // The bytes of a row name the form. Only with the option.
    if (m.opt.ngram_bits < 8) s += std::format("; ngram{}", ple::code_row_bytes(m.opt.ngram_bits));
    return s;
}

int Core::snapshot_count() const { return impl_->opt.snapshots; }
size_t Core::snapshot_bytes() const { return impl_->snap_bytes; }
SnapshotInfo Core::snapshot_info(int entry) const {
    return entry >= 0 && entry < impl_->opt.snapshots ? impl_->snap_info[static_cast<size_t>(entry)] : SnapshotInfo{};
}
bool Core::snapshot_save(int slot, int entry, std::string* error) {
    if (auto r = impl_->do_snapshot_save(slot, entry); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::snapshot_save_staged(int slot, int entry, std::string* error) {
    if (auto r = impl_->do_snapshot_save_staged(slot, entry); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::end_save_begin(int slot, int entry, bool* begun, std::string* error) {
    auto r = impl_->do_end_save_begin(slot, entry);
    if (!r) return fail_out(r.error(), error);
    *begun = *r;
    return true;
}
bool Core::end_save_finish(int slot, bool* saved, std::string* error) {
    auto r = impl_->do_end_save_finish(slot);
    if (!r) return fail_out(r.error(), error);
    *saved = *r;
    return true;
}
void Core::end_save_drop(int slot) {
    if (slot >= 0 && slot < impl_->opt.slots) impl_->end_save[static_cast<size_t>(slot)] = Impl::EndSave{};
}
bool Core::resume(int slot, int entry, std::span<const int32_t> history, std::span<const int> pages, bool adopt,
                  std::string* error) {
    if (auto r = impl_->do_resume(slot, entry, history, pages, adopt); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, std::string* error) {
    if (auto r = impl_->run_window(in, mode, out, nullptr); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::row_result(int row, StepResult* out, std::string* error) const {
    if (!impl_->have_logits || row < 0 || row >= impl_->logit_rows)
        return fail_out(Error{std::format("no logits for row {}", row)}, error);
    impl_->read_row(row, out);
    return true;
}

int Core::last_experts(std::string* error) const {
    int n = -1;
    // a many-row window that ran moe_prompt: its routing (layer 39); 33..64 rows on moe() count like the narrow ones
    const bool prompt_moe = !(impl_->moe_mid && impl_->last_bucket <= kern::kMoeMidRows);
    if (impl_->last_bucket > kMaxWindow && prompt_moe && impl_->have_logits) {
        std::vector<int32_t> idx(static_cast<size_t>(impl_->logit_rows) * 8);
        if (auto r = gpu::check(cudaMemcpy(idx.data(), impl_->moe_ps.idx, idx.size() * 4, cudaMemcpyDeviceToHost), "reading idx");
            !r) {
            fail_out(r.error(), error);
            return -1;
        }
        bool used[256] = {};
        n = 0;
        for (int32_t e : idx)
            if (e >= 0 && e < 256 && !used[e]) used[e] = true, ++n;
        return n;
    }
    if (auto r = gpu::check(cudaMemcpy(&n, impl_->moe_s.nexp, 4, cudaMemcpyDeviceToHost), "reading nexp"); !r) {
        fail_out(r.error(), error);
        return -1;
    }
    return n;
}

const int32_t* Core::expert_stats() const { return impl_->xstat_host; }

const uint8_t* Core::routes() const { return impl_->route_host; }

bool Core::read_logits(float* dst, std::string* error) const { return read_logits_row(0, dst, error); }

bool Core::read_logits_row(int row, float* dst, std::string* error) const {
    if (!impl_->have_logits || row < 0 || row >= impl_->logit_rows)
        return fail_out(Error{std::format("no logits for row {}", row)}, error);
    if (auto r = gpu::check(cudaMemcpy(dst, impl_->logits + static_cast<size_t>(row) * kVocab, kVocab * 4,
                                       cudaMemcpyDeviceToHost),
                            "reading logits");
        !r)
        return fail_out(r.error(), error);
    return true;
}

bool Core::save_state(int slot, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (slot < 0 || slot >= m.opt.slots) return fail_out(Error{"slot out of range"}, error);
    if (auto f = m.flush(slot); !f) return fail_out(f.error(), error);
    const Impl::SlotState& st = m.slot[slot];
    cudaStream_t s = m.stream.get();
    const size_t gs = static_cast<size_t>(slot) * 30 * m.gfl, ts = static_cast<size_t>(slot) * qsa::kTailFloats;
    auto r = gpu::check(cudaMemcpyAsync(m.snap_gdn + gs, m.gdn_state + gs, 30 * (m.gfl * 4), cudaMemcpyDeviceToDevice, s),
                        "saving the state");
    if (r) r = gpu::check(cudaMemcpyAsync(m.snap_tail + ts, m.tail + ts, qsa::kTailFloats * 4, cudaMemcpyDeviceToDevice, s),
                          "saving the TAIL");
    if (r && m.drafter) r = m.copy_ring(slot, true);
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    m.saved[slot] = {true, st.pos, st.prev1, st.prev2, st.delta, st.media_end};
    return true;
}

bool Core::restore_state(int slot, std::string* error) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.opt.slots || !m.saved[slot].valid) return fail_out(Error{"no saved state for this slot"}, error);
    Impl::SlotState& st = m.slot[slot];
    cudaStream_t s = m.stream.get();
    const size_t gs = static_cast<size_t>(slot) * 30 * m.gfl, ts = static_cast<size_t>(slot) * qsa::kTailFloats;
    auto r = gpu::check(cudaMemcpyAsync(m.gdn_state + gs, m.snap_gdn + gs, 30 * (m.gfl * 4), cudaMemcpyDeviceToDevice, s),
                        "restoring the state");
    if (r) r = gpu::check(cudaMemcpyAsync(m.tail + ts, m.snap_tail + ts, qsa::kTailFloats * 4, cudaMemcpyDeviceToDevice, s),
                          "restoring the TAIL");
    if (r && m.drafter) r = m.copy_ring(slot, false);
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    const Impl::Saved& sv = m.saved[slot];
    st.pos = sv.pos, st.prev1 = sv.prev1, st.prev2 = sv.prev2;   // pages stay: KV is position-addressed
    st.delta = sv.delta, st.media_end = sv.media_end;
    st.pkeep = 0, st.nlog = 0;   // the saved state holds every committed row
    m.end_save[static_cast<size_t>(slot)] = Impl::EndSave{};   // the state is replaced
    return true;
}

bool Core::fingerprint(int slot, Fingerprint* out, std::string* error) {
    if (auto r = impl_->do_fingerprint(slot, out); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::logits_hash(int row, uint64_t* out, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.have_logits || row < 0 || row >= m.logit_rows) return fail_out(Error{std::format("no logits for row {}", row)}, error);
    cudaStream_t s = m.stream.get();
    unsigned long long h = 0;
    auto r = gpu::check(cudaMemsetAsync(m.hash_acc + 4, 0, 8, s), "hash");
    if (r) r = gpu::check(hash_add(m.logits + static_cast<size_t>(row) * kVocab, kVocab, 0, m.hash_acc + 4, s), "hash");
    if (r) r = gpu::check(cudaMemcpyAsync(&h, m.hash_acc + 4, 8, cudaMemcpyDeviceToHost, s), "hash");
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    *out = h;
    return true;
}

bool Core::draft_q(int slot, DraftQView* out, std::string* error) {
    static_assert(sizeof(DraftQView) == sizeof(kern::DraftQ) && kern::kDraftCand == 16 && kern::kDraftDrafts == kDraftCount);
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.qtab || slot < 0 || slot >= m.opt.slots) return fail_out(Error{"no sampled drafts for this slot"}, error);
    auto r = gpu::check(cudaMemcpy(out, m.qtab + slot, sizeof(DraftQView), cudaMemcpyDeviceToHost), "draft_q");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::cut_taps(int rows, float* out, std::string* error) {
    Impl& m = *impl_;
    if (!m.cut_taps) return fail_out(Error{"no cut taps (test_hooks and QWEN4_CUT_TAP)"}, error);
    auto r = gpu::check(cudaMemcpy(out, m.cut_taps, static_cast<size_t>(rows) * kH * 4, cudaMemcpyDeviceToHost), "cut_taps");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::draft_lattice(int s, int32_t* cand, float* lattice, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.draft_scratch || s < 0 || s >= kDraftTier[m.draft_tiers - 1]) return fail_out(Error{"no drafter pass slot"}, error);
    const kern::DraftDebug d = kern::draft_debug(m.draft_scratch, kDraftTier[m.draft_tiers - 1]);
    constexpr size_t kRow7 = kern::kDraftDrafts * kern::kDraftCand;
    auto r = gpu::check(cudaMemcpy(cand, d.cand + s * kRow7, kRow7 * 4, cudaMemcpyDeviceToHost), "draft_lattice");
    if (r) r = gpu::check(cudaMemcpy(lattice, d.lattice + s * kRow7 * kern::kDraftCand, kRow7 * kern::kDraftCand * 4,
                                     cudaMemcpyDeviceToHost), "draft_lattice");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::step_debug(int slot, int token, const int* force, StepResult* out, DebugResult* dbg, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.debug) return fail_out(Error{"the core was opened without debug"}, error);
    for (int i = 0; i < kLayers * 8; ++i) m.force_host[i] = force ? force[i] : -1;
    const int32_t t = token;
    const WindowIn wi{slot, std::span<const int32_t>(&t, 1)};
    WindowOut wo[1];
    if (auto r = m.run_window(std::span(&wi, 1), Mode::score, wo, &m.g_debug); !r) return fail_out(r.error(), error);
    if (out) m.read_row(0, out);
    if (!dbg) return true;
    std::vector<float> R(static_cast<size_t>(kLayers) * kW), Y(static_cast<size_t>(kLayers) * kH), wa(kLayers * 4),
        wm(kLayers * 4), idx(kLayers * 8);
    dbg->streams.assign(41ull * kW, 0.f);
    dbg->weights.assign(kLayers * 8, 0.f);
    dbg->h.assign(kH, 0.f);
    auto get = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, m.stream.get());
    };
    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = get(dbg->streams.data(), m.taps.stream0, kW * 4);
    if (e == cudaSuccess) e = get(R.data(), m.taps.R, R.size() * 4);
    if (e == cudaSuccess) e = get(Y.data(), m.taps.Y, Y.size() * 4);
    if (e == cudaSuccess) e = get(wa.data(), m.taps.w_attn, wa.size() * 4);
    if (e == cudaSuccess) e = get(wm.data(), m.taps.w_mlp, wm.size() * 4);
    if (e == cudaSuccess) e = get(idx.data(), m.taps.idx, idx.size() * 4);
    if (e == cudaSuccess) e = get(dbg->weights.data(), m.taps.wts, dbg->weights.size() * 4);
    if (e == cudaSuccess) e = get(dbg->h.data(), m.taps.h, kH * 4);
    if (e == cudaSuccess) e = cudaStreamSynchronize(m.stream.get());
    if (e != cudaSuccess) return fail_out(Error{std::string("reading the debug taps: ") + cudaGetErrorString(e)}, error);
    // stream after layer l = R + w_mlp * Y (the fold the next read does, bit for bit: fmaf in f32)
    for (int l = 0; l < kLayers; ++l)
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < kH; ++d) {
                const size_t i = static_cast<size_t>(c) * kH + d;
                dbg->streams[(l + 1ull) * kW + i] = std::fmaf(wm[4 * l + c], Y[static_cast<size_t>(l) * kH + d], R[static_cast<size_t>(l) * kW + i]);
            }
    dbg->experts.resize(kLayers * 8);
    std::memcpy(dbg->experts.data(), idx.data(), idx.size() * 4);
    dbg->inject.resize(kLayers * 8);
    for (int l = 0; l < kLayers; ++l)
        for (int c = 0; c < 4; ++c) dbg->inject[8 * l + c] = wa[4 * l + c], dbg->inject[8 * l + 4 + c] = wm[4 * l + c];
    return true;
}

bool Core::profile(int slot, int reps, Profile* out, std::string* error, std::span<const int32_t> window) {
    if (auto r = impl_->do_profile(slot, reps, out, window); !r) return fail_out(r.error(), error);
    return true;
}

}  // namespace fp4::engine
