// engine.cpp - fp4::Engine (engine/engine_api.h) on the core: one launch thread owns the GPU and runs a Batch
// (batch.h): a request per slot at once, more wait in the queue; prompts are matched against the conversation cache and
// only the rest is read, in chunk parts interleaved with the decode rounds of the others; every round decodes all
// running requests in one window with DFlash 2 / prompt-lookup drafts and the device accept (generate.h). Each request
// talks to its Sink. Cancel is honoured between rounds. The thinking's ends (ThinkControl: wrap-up at the budget, close
// at a loop or an end token, a forced call's opening after </think>) are written by the Generator as forced rows of the
// next round, in the same pass.
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>

#include "names.h"
#include "engine/batch.h"
#include "engine/cache.h"
#include "engine/core.h"
#include "engine/disk_store.h"
#include "engine/generate.h"
#include "engine/log.h"
#include "sdk/api/kernel.h"
#include "sdk/json/writer.h"
#include "sdk/nvidia/device.h"
#include "engine/engine_api.h"
#include "engine/routes.h"

namespace fp4 {
namespace {

using Clock = std::chrono::steady_clock;

// Snapshot pool entries (~77 MB of pinned host memory each): -1 lets the core choose (32, or 64 with an auto KV pool
// that grew and pinned room to spare, fewer when it is short; memplan.h kSnapAuto*).
constexpr int kDefaultSnapshots = -1;

// Snapshots along long reads at the server's default: one per 8,192-token prompt chunk; a new question on a 104K
// document then reads 6K tokens instead of all of it.
constexpr int kDefaultSnapStride = 8192;

// The longer prompt slice while nobody watches the writers: off by default, because an agent's stream a person watches
// would pause beside a long read. The option agent-slice-ms turns it on; 600 brings the first token of 8 agents from
// 18.5 to 4.0 s.
constexpr double kAgentSliceMs = 0;

// Ultra mode's rule: lossy acceptance of a greedy row's draft in its top 3 with at least a tenth of the best's
// probability (one request 5.6 % faster, four and eight 11-13 %).
constexpr int kUltraAcceptK = 3;
constexpr double kUltraAcceptAlpha = 0.1;
// The same rule for sampled rows' drafts the exact test refused, on the row's own (temperature, top-p) distribution.
constexpr int kUltraAcceptSampledK = 3;
constexpr double kUltraAcceptSampledAlpha = 0.1;

// A start that runs out of memory with auto pools tries again with smaller ones, at most this many times: the memory
// plan works from what Windows says, and a machine can still have less than it says (128 GB with an 80 GiB share: the
// first kernel after the pinned allocations failed with 64 snapshots and ran with 32).
constexpr int kMemoryRetries = 2;

// The disk store reads and writes through the host tier's blocks. Without the option host-cache-gib it takes this much:
// a 128K-token kv8 conversation with its 4 snapshots (1.82 GiB) fits, and so do the stop's copies.
constexpr double kDiskHostTierGib = 2;

// The core's options for the server's settings (Engine::open and Engine::plan).
engine::CoreOptions core_options(const Settings& s) {
    engine::CoreOptions o;
    o.model_dir = s.model_dir, o.drafter_dir = s.drafter_dir, o.w4_file = s.w4_file;
    o.w4_off = !s.w4;   // the option w4 is off
    o.slots = std::clamp(s.slots, 1, engine::kMaxWindowSlots);
    o.max_context = std::max(256, s.max_context / 256 * 256);
    o.kv_gib = s.kv_gib > 0 ? s.kv_gib : 0.0;   // 0: auto (memplan.h kKvAuto*)
    if (s.prompt_chunk > 0) o.prompt_chunk = s.prompt_chunk;   // Core::open refuses a non-bucket
    // What the server has a setting for is decided here in full, so the core never looks for that setting's variable:
    // the variables are for programs that open a core themselves. The core's own defaults stay off, so those programs
    // keep their forms.
    // tables-gpu is the 64 GB machines' start (docs/memory.md): there the share has well under 1 GiB to spare, so the
    // two defaults that cost room, wide copy rounds (+0.49 GiB at one slot) and Key16 (5.3 % of the pool's tokens),
    // stay off unless asked for.
    const bool tight = s.tables_gpu;
    // These forms of the 8-bit prompt path have no setting: on, unless a measurement takes one out by its variable, which the
    // core then reads (-1). a16 acts only with kv8, and without dense_w4 (the option w4 off) the path and its forms are
    // off (core.cpp configure).
    auto on_unless = [](const char* var) {
        const char* e = std::getenv(var);
        return e && *e ? -1 : 1;
    };
    o.prompt_r16 = on_unless("QWEN4_PROMPT_R16");
    o.prompt_hc2 = on_unless("QWEN4_PROMPT_HC2");
    o.prompt_gdnc = on_unless("QWEN4_PROMPT_GDNC");
    // prompt_k4x2 stays -1: the core's own default is on (QWEN4_PROMPT_K4X2=0 off)
    o.prompt_a16 = on_unless("QWEN4_PROMPT_A16");
    // Ultra mode's: one-term expert activations in long reads, but for a token's weightiest experts (the MoE block is
    // 12 to 15 % faster per chunk)
    o.prompt_k4x1 = s.prompt_k4x1 ? 1 : 0;
    o.prompt_kvshare = s.prompt_kvshare != 0 ? 1 : 0;   // acts with a16
    o.prompt_kvall = o.prompt_kvshare ? on_unless("QWEN4_PROMPT_KVALL") : 0;
    o.prompt_kvf16 = o.prompt_kvshare ? on_unless("QWEN4_PROMPT_KVF16") : 0;
    o.prompt_sel8 = on_unless("QWEN4_PROMPT_SEL8");
    o.prompt_ysum = s.prompt_ysum != 0 ? 1 : 0;         // not in the layers k4x1 takes
    // Off beside k4x1: that form alone is already coarser than tests/gate allows, and this one adds a little to it
    o.prompt_mz16 = s.prompt_mz16 >= 0 ? s.prompt_mz16 : o.prompt_k4x1 > 0 ? 0 : 1;
    o.prompt_wht = s.prompt_wht != 0 ? 1 : 0;           // acts on the 8-bit prompt copies only
    o.prompt_out64 = o.prompt_wht ? on_unless("QWEN4_PROMPT_OUT64") : 0;
    o.prompt_mz8 = o.prompt_mz16 > 0 && o.prompt_wht ? on_unless("QWEN4_PROMPT_MZ8") : 0;
    o.wide = s.copy_wide >= 0 ? s.copy_wide : tight ? 0 : 128;
    o.host_cache_gib = std::max(0.0, s.host_cache_gib);
    if (!s.kv_disk_dir.empty() && o.host_cache_gib <= 0) o.host_cache_gib = kDiskHostTierGib;
    o.qsa_key16 = s.qsa_key16 >= 0 ? s.qsa_key16 : tight ? 0 : 1;
    o.tables_gpu = s.tables_gpu;
    o.kv_on_demand = s.kv_on_demand;      // the KV pool's memory on demand (off by default)
    o.ngram_ssd = s.ngram_ssd;            // the n-gram table on the SSD (off by default)
    o.ngram_cache_mib = s.ngram_cache_mib;
    o.ngram_bits = s.ngram_bits > 0 ? s.ngram_bits : 8;   // the n-gram table in 5 or 4 bits, 8: as stored
    // 16-bit GDN state (Ultra mode): 31.5 MB less per slot and snapshot, faster rounds with several requests
    o.gdn16 = s.gdn16 ? 1 : 0;
    o.head3 = s.head3;                    // the head's screen in 3 bits (off by default)
    o.prompt_k8_min = s.prompt_k8_min >= 0 ? s.prompt_k8_min : engine::kPromptK8MinDefault;
    // Joint 8-bit chunks take pieces of up to kDraftReach tokens. Where no prompt that short is read in 8 bits, their
    // 80 MiB would buy nothing.
    o.joint_k8 = s.joint_k8 >= 0 ? s.joint_k8 : o.slots > 1 && o.prompt_k8_min <= engine::kDraftReach && !tight ? 1 : 0;
    // stage-2 groups: the served set (core.h kStageServe), with kv8 unless the setting turns it off; a measurement
    // chooses its own with QWEN4_STAGE2 / QWEN4_STAGE
    const unsigned groups = engine::kStageServe | (s.kv8 != 0 ? engine::kStageKv8 : 0u);
    o.stage2 = (std::getenv("QWEN4_STAGE2") || std::getenv("QWEN4_STAGE")) ? -1 : static_cast<int>(groups);
    o.snapshots = s.snapshots >= 0 ? std::min(s.snapshots, 4096) : kDefaultSnapshots;
    // snapshots along long reads: the core sizes the auto snapshot pool by the stride, the batch takes it from here
    o.snap_stride = s.snap_stride >= 0 ? s.snap_stride : kDefaultSnapStride;
    o.chunk_parts = o.slots > 1;
    o.multi_draft = o.slots > 1;
    if (s.ultra_accept) o.ultra_accept_k = kUltraAcceptK, o.ultra_accept_alpha = kUltraAcceptAlpha;
    if (s.ultra_accept_sampled)
        o.ultra_accept_sampled_k = kUltraAcceptSampledK, o.ultra_accept_sampled_alpha = kUltraAcceptSampledAlpha;
    return o;
}

// QWEN4_TRACE=<file> (measurement only, off by default): one line per launch-thread iteration, appended to the file
// whenever the batch falls idle, so no round waits for the file. It shows the host time of a round besides the GPU's.
class LoopTrace {
public:
    void open() {
        const char* p = std::getenv("QWEN4_TRACE");
        if (!p || !*p) return;
        path_ = p;
        on_ = true;
        rows_.reserve(1 << 16);
        origin_ = last_end_ = Clock::now();
    }
    bool on() const { return on_; }
    // The start of an iteration; woke: after waiting for work (the idle time is not counted).
    void top(bool woke) {
        if (!on_) return;
        t0_ = Clock::now();
        if (woke) last_end_ = t0_;
    }
    void before_step(uint64_t rounds) {
        if (!on_) return;
        t1_ = Clock::now();
        rounds0_ = rounds;
        sink_us_ = 0;
        tokens_ = 0;
    }
    void after_step() {
        if (on_) t2_ = Clock::now();
    }
    // One line per finished request, written with the rows (the request's prompt read and rounds).
    void request(const engine::BatchDone& d) {
        if (!on_) return;
        notes_.push_back({rows_.size(), std::format("# request prompt {} cached {} read {} generated {} rounds {} prompt_ms {:.1f} "
                                                    "decode_ms {:.1f} finish {} drafts {} kept {} edit_kept {} "
                                                    "edit_learnt {} corpus_kept {}",
                                                    d.prompt_tokens, d.cached, d.prompt_tokens - d.cached, d.generated,
                                                    d.rounds, d.prompt_ms, d.decode_ms, d.finish, d.drafts_offered,
                                                    d.drafts_accepted, d.edit_accepted, d.edit_learnt, d.corpus_accepted)});
    }
    void sink(Clock::time_point since, int tokens) {
        if (!on_) return;
        sink_us_ += us(since, Clock::now());
        tokens_ += tokens;
    }
    void end(const engine::Core& core, const engine::Batch& batch) {
        if (!on_) return;
        const auto t3 = Clock::now();
        const bool decode = batch.rounds() != rounds0_;
        rows_.push_back({us(origin_, t1_) / 1000.0, us(last_end_, t0_), us(t0_, t1_), us(t1_, t2_),
                         decode ? core.last_launch_us() : 0.0, decode ? core.last_wait_us() : 0.0, sink_us_,
                         us(t2_, t3), decode ? batch.last_round_rows() : 0, tokens_});
        last_end_ = t3;
        if (!batch.busy()) dump();
    }

private:
    struct Row {
        double t_ms, between_us, take_us, step_us, launch_us, wait_us, sink_us, publish_us;
        int rows, tokens;
    };
    static double us(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }
    void dump() {
        if (FILE* f = std::fopen(path_.c_str(), "ab")) {
            // between: from the end of the last iteration to the start of this one; take: new requests into the
            // batch; step: Batch::step, of which launch + wait are the round's graph launch and spin wait (rows 0:
            // no decode round); sink: the Sink::tokens calls inside the step; publish: the status snapshot.
            std::fprintf(f, "# t_ms rows tokens between_us take_us step_us launch_us wait_us sink_us publish_us\n");
            size_t k = 0;
            for (size_t i = 0; i <= rows_.size(); ++i) {
                for (; k < notes_.size() && notes_[k].first <= i; ++k) std::fprintf(f, "%s\n", notes_[k].second.c_str());
                if (i == rows_.size()) break;
                const Row& r = rows_[i];
                std::fprintf(f, "%.3f %d %d %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n", r.t_ms, r.rows, r.tokens,
                             r.between_us, r.take_us, r.step_us, r.launch_us, r.wait_us, r.sink_us, r.publish_us);
            }
            std::fclose(f);
        }
        rows_.clear();
        notes_.clear();
    }

    bool on_ = false;
    std::string path_;
    std::vector<Row> rows_;
    std::vector<std::pair<size_t, std::string>> notes_;   // (rows before it, text)
    Clock::time_point origin_, last_end_, t0_, t1_, t2_;
    uint64_t rounds0_ = 0;
    double sink_us_ = 0;
    int tokens_ = 0;
};

struct Request {
    SlotId id = 0;
    std::vector<int32_t> ids;
    std::vector<engine::MediaInput> media;   // images (RequestSpec::media), checked by submit()
    Sampling sampling;
    int32_t max_tokens = 0;
    std::vector<int32_t> stop_ids;
    int32_t top_logprobs = -1;
    engine::ThinkConfig think;
    std::string salt;                        // RequestSpec::cache_salt
    bool cache = true;                       // RequestSpec::cache_prompt
    std::vector<int32_t> prediction;         // RequestSpec::prediction, at most the context's length
    std::vector<int32_t> unnumbered;         // RequestSpec::unnumbered
    std::vector<int32_t> views;              // RequestSpec::views
    std::shared_ptr<const chat::CallNames> names;   // RequestSpec::call_names
    bool names_now = false;
    RequestSpec::GrammarSpec grammar;               // RequestSpec::grammar
    bool think_open = false;                        // RequestSpec::think.thinking, also without ThinkControl
    bool one_call = false;                          // RequestSpec::one_call, where the Generator can follow it
    bool watched = true;                            // RequestSpec::watched
    Sink* sink = nullptr;
    std::atomic<bool> cancel{false};
    Clock::time_point submitted;
    uint64_t batch_id = 0;
    Finish fin;
};

class RealEngine final : public Engine {
public:
    explicit RealEngine(const Settings& s) : settings_(s) {}
    ~RealEngine() override {
        {
            std::lock_guard lock(mu_);
            quit_ = true;
            for (auto& r : live_) r->cancel = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    Result<void> start() {
        std::promise<std::string> ready;
        auto fut = ready.get_future();
        thread_ = std::thread([this, &ready] { run(ready); });
        std::string err = fut.get();
        if (!err.empty()) {
            if (thread_.joinable()) thread_.join();
            return std::unexpected(Error{err});
        }
        return {};
    }

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override {
        if (!sink) return std::unexpected(Error{"no sink"});
        if (spec.ids.empty()) return std::unexpected(Error{"empty prompt"});
        auto r = std::make_shared<Request>();
        r->id = next_id_.fetch_add(1);
        r->ids.assign(spec.ids.begin(), spec.ids.end());
        r->media.reserve(spec.media.size());
        for (const MediaRows& m : spec.media)
            r->media.push_back(engine::MediaInput{engine::MediaSpan{m.cell, m.gh, m.gw}, m.key, m.rows, m.owner});
        if (std::string why; !engine::media_check(r->ids, r->media, &why)) return std::unexpected(Error{why});
        r->sampling = spec.sampling;
        r->max_tokens = spec.max_tokens;
        r->stop_ids.assign(spec.stop_ids.begin(), spec.stop_ids.end());
        r->top_logprobs = std::min(spec.top_logprobs, kMaxTopLogprobs);
        r->salt.assign(spec.cache_salt);
        r->cache = spec.cache_prompt;
        // the prediction (lookup drafts copy from it): more than the context holds could never be written
        r->prediction.assign(spec.prediction.begin(),
                             spec.prediction.begin() + std::min<ptrdiff_t>(std::ssize(spec.prediction), settings_.max_context));
        r->unnumbered.assign(spec.unnumbered.begin(), spec.unnumbered.end());   // drawn from the prompt, so it fits
        r->views.assign(spec.views.begin(), spec.views.end());
        r->names = spec.call_names, r->names_now = spec.call_names_now;
        // structured output: the device masks rows only with the two-plane head; a request the engine cannot keep inside
        // its grammar is refused rather than answered unconstrained
        if (spec.grammar.program) {
            if (!masks_) return std::unexpected(Error{"structured output needs the two-plane head (masked rows); this engine runs without it"});
            if (spec.grammar.start == RequestSpec::GrammarSpec::Start::on_trigger &&
                (spec.grammar.trigger < 0 || spec.grammar.trigger >= engine::kVocab))
                return std::unexpected(Error{"structured output: the grammar's trigger id is out of range"});
            r->grammar = spec.grammar;
            r->think_open = spec.think.thinking;
        }
        if (think_control_ && spec.think.thinking) {
            engine::ThinkConfig& t = r->think;
            t.thinking = true;
            t.budget = std::max(0, spec.think.budget);
            t.loop_tokens = std::max(0, spec.think.loop_tokens);
            t.wrap.assign(spec.think.wrap.begin(), spec.think.wrap.end());
            t.close.assign(spec.think.close.begin(), spec.think.close.end());
            t.after.assign(spec.think.after.begin(), spec.think.after.end());
        }
        // the Generator knows where the thinking ends only through ThinkControl; without it a </tool_call> inside
        // an open thinking would end the request
        r->one_call = spec.one_call && (!spec.think.thinking || r->think.thinking);
        r->watched = spec.watched;
        r->sink = sink;
        r->submitted = Clock::now();
        {
            std::lock_guard lock(mu_);
            if (failed_) return std::unexpected(Error{"the engine has failed and must be started again (see its log)"});
            if (quit_) return std::unexpected(Error{"the engine is stopping"});
            incoming_.push_back(r);
            live_.push_back(r);
        }
        cv_.notify_one();
        return r->id;
    }

    void cancel(SlotId id) override {
        std::lock_guard lock(mu_);
        for (auto& r : live_)
            if (r->id == id) r->cancel = true;
    }

    StatusSnapshot status() const override {
        std::lock_guard lock(snap_mu_);
        return snap_;
    }

    bool think_control() const override { return think_control_; }

    size_t routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const override {
        return routes_.read(since, out, read);
    }

private:
    void run(std::promise<std::string>& ready) {
        engine::Core::pin_launch_thread();
        engine::CoreOptions o = core_options(settings_);
        std::string err, first_err;
        const auto began = Clock::now();
        for (int attempt = 0;; ++attempt) {
            engine::OpenInfo info;
            core_ = engine::Core::open(o, &err, &info);
            if (core_) break;
            // Out of memory with an auto pool: the same start with smaller auto pools (half the KV pool, half the
            // snapshots, never below memplan's floor and minimum); anything else, or nothing left to shrink, fails.
            const double kv_next = std::max(engine::kKvAutoFloorGiB, std::floor(info.kv_gib / 2));
            const int snap_next = std::max(engine::kSnapAutoMin, info.snapshots / 2);
            const bool shrinks = (info.kv_auto && kv_next < info.kv_gib) || (info.snapshots_auto && snap_next < info.snapshots);
            if (attempt >= kMemoryRetries || !info.planned || !engine::memory_failure(err) || !shrinks) {
                // A retry can fail otherwise: after a 19 GiB cudaHostAlloc failed for want of RAM, the same call in the
                // retry says "resource already mapped (208)", probably for what the first try left half pinned. The
                // first failure is the cause, the second one only follows from it.
                if (!first_err.empty() && !engine::memory_failure(err))
                    err = std::format("{}; the start with a smaller conversation cache then failed too ({}). Free some "
                                      "memory (close other programs) and start again, or start with less: a smaller "
                                      "--kv-gib, --snapshots or --context (--plan shows what a start needs)",
                                      first_err, err);
                ready.set_value(err.empty() ? std::string("the engine did not start") : err);
                return;
            }
            if (first_err.empty()) first_err = err;
            if (info.kv_auto) o.kv_auto_max = kv_next;
            if (info.snapshots_auto) o.snapshots_auto_max = snap_next;
            log_warning("the start ran out of memory ({}); it begins again with less room for conversations: at most {:.0f} GiB "
                        "(was {:.2f}) and {} snapshots (was {})",
                        err, info.kv_auto ? kv_next : info.kv_gib, info.kv_gib,
                        info.snapshots_auto ? snap_next : info.snapshots, info.snapshots);
        }
        n_ctx_ = std::min(core_->max_context(), core_->kv_tokens());
        dense_w4_ = (core_->stage2() & engine::kStageDenseW4) != 0;
        masks_ = core_->masks();
        say_loaded(std::chrono::duration<double>(Clock::now() - began).count());
        cache_ = std::make_unique<engine::ConvCache>(*core_);
        if (!settings_.kv_disk_dir.empty()) open_disk(o);
        const bool ultra_gdn16 = settings_.ultra && o.gdn16 > 0;
        const bool ultra_k4x1 = settings_.ultra && o.prompt_k4x1 > 0 && core_->prompt_k8();   // nothing to do without K8 chunks
        if (o.ultra_accept_k > 0 || o.ultra_accept_sampled_k > 0 || ultra_gdn16 || ultra_k4x1) {
            std::string u;
            if (o.ultra_accept_k > 0)
                u += std::format("lossy acceptance (greedy rows keep a draft in their top {} with p >= {:g} x the best's)",
                                 o.ultra_accept_k, o.ultra_accept_alpha);
            if (o.ultra_accept_sampled_k > 0)
                u += std::format("{}lossy acceptance of sampled rows (top {}, p >= {:g} x the best's)",
                                 u.empty() ? "" : ", ", o.ultra_accept_sampled_k, o.ultra_accept_sampled_alpha);
            if (ultra_gdn16) u += std::format("{}16-bit GDN state", u.empty() ? "" : ", ");
            if (ultra_k4x1) u += std::format("{}one-term experts in long reads", u.empty() ? "" : ", ");
            log_info("ultra mode: {}", u);
        } else if (settings_.ultra) {
            log_info("ultra mode is on with each of its parts off");
        }
        engine::BatchConfig bc;
        bc.snap_stride = o.snap_stride;
        if (bc.snap_stride > 0 && core_->prompt_chunk() > 0)
            log_detail(std::format("snap_stride {} (snapshots every {} tokens of a long read, and at the cached prefix's end)",
                                   bc.snap_stride,
                                   (bc.snap_stride + core_->prompt_chunk() - 1) / core_->prompt_chunk() * core_->prompt_chunk()));
        // prompt work between two decode rounds; 0: one chunk part per round
        bc.prompt_slice_ms = std::clamp(settings_.prompt_slice_ms, 0.0, 60000.0);
        if (bc.prompt_slice_ms > 0)
            log_detail(std::format("prompt_slice_ms {:.0f} (while others write, a prompt read goes on for up to that long "
                                   "between two decode rounds)", bc.prompt_slice_ms));
        // the agent slice: the same, only while no writer is watched
        bc.agent_slice_ms = std::clamp(settings_.agent_slice_ms < 0 ? kAgentSliceMs : settings_.agent_slice_ms, 0.0, 60000.0);
        if (bc.agent_slice_ms > bc.prompt_slice_ms)
            log_detail(std::format("agent_slice_ms {:.0f} (while no writing request is watched, a prompt read goes on for up "
                                   "to that long between two decode rounds; a chat's rounds never wait for it)",
                                   bc.agent_slice_ms));
        // the cross-request copy corpus (off by default)
        bc.copy_corpus_mib = std::clamp(settings_.copy_corpus_mib, 0, 4096);
        // read ahead: on by default, QWEN4_READ_AHEAD=0 off
        const char* ra = std::getenv("QWEN4_READ_AHEAD");
        bc.read_ahead = !(ra && ra[0] == '0');
        if (settings_.turns) bc.wanted = [t = settings_.turns] { return t->wanted(); };
        batch_ = std::make_unique<engine::Batch>(*core_, cache_.get(), bc);
        if (const engine::CopyCorpus* c = batch_->corpus())
            log_detail(std::format("copy corpus {:.0f} MiB ({} tokens of earlier requests' new prompt text and replies as "
                                   "lookup drafts for later ones; not for requests with a cache_salt)",
                                   static_cast<double>(c->memory()) / 1048576.0, c->capacity()));
        batch_->set_routes(&routes_);
        trace_.open();
        publish();   // before ready: the server reads the context size from the first status, once
        ready.set_value(std::string());
        bool ahead_ran = false;   // read ahead since the last request: the trace counts that time as idle
        // Held as long as there is work; without one nothing of this thread runs on the GPU.
        std::optional<nibbler::Turn> turn;
        for (;;) {
            std::vector<std::shared_ptr<Request>> fresh;
            bool woke = false;
            trace_.top(false);
            {
                std::unique_lock lock(mu_);
                if (incoming_.empty() && !quit_ && !batch_->busy() && batch_->ahead_pending()) {
                    // nothing to do but read ahead: one chunk part, then look for requests again
                    if (turn && settings_.turns && settings_.turns->wanted()) turn.reset();
                    if (!turn) {
                        if (auto free = nibbler::Turn::if_free(settings_.turns)) turn.emplace(std::move(*free));
                    }
                    if (!turn) {   // another engine works: look again in a while
                        cv_.wait_for(lock, std::chrono::milliseconds(50), [&] { return quit_ || !incoming_.empty(); });
                        continue;
                    }
                    lock.unlock();
                    std::string e;
                    if (!batch_->ahead_step(&e)) log_error("{}", e);
                    if (core_->broken()) break;
                    ahead_ran = true;
                    continue;
                }
                if (incoming_.empty() && !batch_->busy()) {
                    lock.unlock();
                    core_->kv_trim();   // on-demand KV memory: free pages' memory goes back while nothing runs
                    turn.reset();
                    publish();
                    lock.lock();
                    if (quit_ && incoming_.empty()) break;
                    cv_.wait(lock, [&] { return quit_ || !incoming_.empty(); });
                    woke = true;
                }
                fresh.assign(incoming_.begin(), incoming_.end());
                incoming_.clear();
            }
            if (woke || ahead_ran) trace_.top(true);
            ahead_ran = false;
            for (auto& r : fresh) add(r);
            trace_.before_step(batch_->rounds());
            if (batch_->busy()) {
                if (!turn) turn.emplace(settings_.turns);
                std::string e;
                if (!batch_->step(&e)) log_error("{}", e);
                if (core_->broken()) break;
                ++round_;
            }
            trace_.after_step();
            publish();
            trace_.end(*core_, *batch_);
            if (turn) turn->pass();
        }
        if (core_->broken()) give_up();
        if (disk_ && !core_->broken()) {   // the stop: the cached conversations to the disk store, after the last request
            const auto t0 = Clock::now();
            std::string note;
            cache_->disk_save(&note);
            log_info("conversations on the disk: {} in {:.2f} s", note, std::chrono::duration<double>(Clock::now() - t0).count());
        }
        batch_.reset();
        cache_.reset();
        disk_.reset();
        core_.reset();
    }

    // What a start tells its user: what runs, how long it took, and where the memory went.
    void say_loaded(double seconds) const {
        const engine::MemoryReport m = core_->memory();
        constexpr double kGiB = 1 << 30;
        log_info("loaded in {:.1f} s: the model{}{}", seconds, core_->has_drafter() ? " with its drafter" : "",
                 dense_w4_ ? ", the dense layers in 4 bits" : ", the dense layers in 8 and 16 bits");
        const double pool = m.engine_parts[engine::kPartKv] + m.engine_parts[engine::kPartKey16];
        std::string ram = std::format("{:.1f} GiB of pinned RAM", m.pool.pinned_bytes / kGiB);
        if (m.pool.snapshots > 0) ram += std::format(", {:.1f} of them for {} snapshots", m.pinned_snapshots / kGiB, m.pool.snapshots);
        log_info("the model's memory: {:.1f} GiB of the GPU's, {:.1f} of them for {} tokens of conversations; {}",
                 (m.pool.device_bytes + m.device_graphs) / kGiB, pool / kGiB, m.kv_tokens, ram);
    }

    // A round did not end: whatever still waits fails, and submit() refuses from now on.
    void give_up() {
        log_error("the engine stopped: a round did not end");
        std::vector<std::shared_ptr<Request>> waiting;
        {
            std::lock_guard lock(mu_);
            failed_ = true;
            waiting.assign(incoming_.begin(), incoming_.end());
            incoming_.clear(), live_.clear();
        }
        for (const auto& r : waiting) {
            Finish f;
            f.request = r->id;
            f.reason = FinishReason::error, f.clocks = false;
            f.prompt_tokens = static_cast<int32_t>(r->ids.size());
            f.error = "the engine failed (see its log)";
            r->sink->done(f);
        }
        publish();
    }

    // The disk store: its folder's index; the fingerprint names everything a stored KV page and snapshot depend on, so
    // a file made by another model, side file, form or server version is deleted here.
    void open_disk(const engine::CoreOptions& o) {
        if (!cache_->host_enabled()) {
            log_warning("no conversations on the disk: that needs snapshots and RAM for them (--snapshots, --host-cache-gib)");
            return;
        }
        const auto t0 = Clock::now();
        const std::string fp = std::format("nibbler {}; format {}; checkpoint {}; drafter {}; {}", settings_.version,
                                           engine::kDiskVersion, engine::model_identity(o.model_dir),
                                           core_->has_drafter() ? engine::model_identity(o.drafter_dir) : std::string("none"),
                                           core_->cache_fingerprint());
        const engine::DiskLayout layout{core_->host_block_bytes(), core_->host_k16_bytes(), core_->snapshot_bytes()};
        const double gib = std::clamp(settings_.kv_disk_gib, 0.0, 65536.0);
        std::string err;
        disk_ = engine::DiskStore::open(settings_.kv_disk_dir, fp, layout,
                                        static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0), &err);
        if (!disk_) {
            log_warning("no conversations on the disk: {}", err);
            return;
        }
        cache_->set_disk(disk_.get());
        log_info("conversations on the disk: {}: {}, up to {:.1f} GiB ({:.2f} s)", settings_.kv_disk_dir, disk_->note(), gib,
                 std::chrono::duration<double>(Clock::now() - t0).count());
    }

    void add(const std::shared_ptr<Request>& r) {
        engine::BatchRequest b;
        b.prompt = r->ids;
        b.media = std::move(r->media);
        engine::GenConfig& cfg = b.cfg;
        cfg.sampling.temperature = r->sampling.temperature, cfg.sampling.top_p = r->sampling.top_p;
        cfg.sampling.min_p = r->sampling.min_p, cfg.sampling.top_k = r->sampling.top_k, cfg.sampling.seed = r->sampling.seed;
        cfg.sampling.presence = r->sampling.pen.presence, cfg.sampling.frequency = r->sampling.pen.frequency;
        cfg.sampling.repetition = r->sampling.pen.repetition, cfg.sampling.last_n = r->sampling.pen.last_n;
        cfg.stop_ids = r->stop_ids;
        cfg.max_tokens = r->max_tokens;
        cfg.n_ctx = n_ctx_;
        cfg.think = r->think;
        cfg.one_call = r->one_call;
        cfg.prediction = std::move(r->prediction);
        cfg.unnumbered = std::move(r->unnumbered);
        cfg.views = std::move(r->views);
        // a forced call's name: the device's masked rows need the two-plane head
        if (r->names && !r->names->empty() && core_->masks()) cfg.names = r->names, cfg.names_now = r->names_now;
        // structured output: the program and where it starts
        if (r->grammar.program) {
            using S = RequestSpec::GrammarSpec::Start;
            cfg.grammar = r->grammar.program;
            cfg.grammar_start = r->grammar.start == S::after_think  ? engine::GrammarStart::after_think
                                : r->grammar.start == S::on_trigger ? engine::GrammarStart::on_trigger
                                                                    : engine::GrammarStart::now;
            cfg.grammar_trigger = r->grammar.trigger;
            cfg.grammar_think = r->think_open;
        }
        // the server samples with speculative sampling (about 7 % faster in think mode; a seed does not repeat the
        // text); QWEN4_SPEC=match gives seed-exact output
        cfg.spec = std::getenv("QWEN4_SPEC") ? -1 : 1;
        b.want_info = r->top_logprobs >= 0;
        b.route_tag = r->id;
        b.salt = r->salt;
        b.cache = r->cache;
        b.watched = r->watched;
        r->fin.prompt_tokens = static_cast<int32_t>(r->ids.size());
        const auto t0 = Clock::now();
        b.cancelled = [r] { return r->cancel.load(std::memory_order_relaxed); };
        b.progress = [r, t0, last = std::make_shared<int>(-1000)](int done, int total, int cached) {
            if (done - *last < 256 && done < total - 1) return;
            *last = done;
            Progress pg{total, cached, done, std::chrono::duration<double, std::milli>(Clock::now() - t0).count()};
            r->sink->progress(pg);
        };
        b.tokens = [this, r](const engine::Round& rd) {
            infos_.clear();
            if (r->top_logprobs >= 0)
                for (size_t j = 0; j < rd.tokens.size(); ++j) {
                    if (!rd.forced.empty() && rd.forced[j]) {   // written by the engine itself: no logprobs
                        infos_.push_back(TokenInfo{});
                        continue;
                    }
                    const engine::StepResult& res = rd.info[j];
                    TokenInfo info;
                    info.logprob = -INFINITY;
                    for (int i = 0; i < engine::kTopK; ++i)
                        if (res.top_id[i] == rd.tokens[j]) info.logprob = res.top_logprob[i];
                    // a masked row may list fewer ids than asked for: its ranks past them are id -1
                    info.n_top = 0;
                    for (int i = 0; i < r->top_logprobs && res.top_id[i] >= 0; ++i, ++info.n_top)
                        info.top_ids[i] = res.top_id[i], info.top_logprobs[i] = res.top_logprob[i];
                    infos_.push_back(info);
                }
            const auto sent = trace_.on() ? Clock::now() : Clock::time_point();
            r->sink->tokens(rd.tokens, infos_);
            const int n = static_cast<int>(rd.tokens.size());
            trace_.sink(sent, n);
            r->fin.predicted_n += n, r->fin.decoded_n += n;
        };
        b.done = [this, r](const engine::BatchDone& d) {
            Finish f = r->fin;
            f.request = r->id, f.slot = d.slot;
            f.cached_tokens = d.cached;
            f.prompt_ms = std::max(0.0, d.prompt_ms);
            f.predicted_ms = d.decode_ms;
            f.draft_n = static_cast<int32_t>(d.drafts_offered), f.draft_accepted = static_cast<int32_t>(d.drafts_accepted);
            f.prediction_accepted = static_cast<int32_t>(d.prediction_accepted);
            f.edit_accepted = static_cast<int32_t>(d.edit_accepted);
            f.corpus_accepted = static_cast<int32_t>(d.corpus_accepted);
            f.divergence = d.divergence;
            switch (d.finish) {
            case engine::kFinishStop: f.reason = FinishReason::stop; break;
            case engine::kFinishLength: f.reason = FinishReason::length; break;
            case engine::kDoneCancelled: f.reason = FinishReason::cancelled; break;
            default:
                f.reason = FinishReason::error;
                f.error = "the engine failed (see its log)";
                if (!d.error.empty())
                    log_error("request {}: {}", r->id, d.error);
            }
            if (d.slot < 0) f.clocks = false;
            {
                std::lock_guard lock(mu_);
                std::erase(live_, r);
            }
            std::erase(running_, r);
            trace_.request(d);
            r->sink->done(f);
        };
        r->batch_id = batch_->add(std::move(b));
        running_.push_back(r);
    }

    void publish() {
        StatusSnapshot s;
        s.round = round_;
        s.n_ctx = n_ctx_;
        s.total_slots = batch_ ? batch_->slots() : 0;
        if (core_ && core_->ngram_on()) {
            s.ngram_ssd = true;
            core_->ngram_totals(&s.ngram_pages, &s.ngram_hits, &s.ngram_reads, &s.ngram_us);
        }
        {
            std::lock_guard lock(mu_);
            s.failed = failed_;
            s.queued = static_cast<int32_t>(incoming_.size()) + (batch_ ? batch_->queued() : 0);
        }
        for (int i = 0; batch_ && i < batch_->slots() && i < kMaxSlots; ++i) {
            const engine::Batch::SlotView v = batch_->view(i);
            if (v.id == 0) continue;
            SlotStatus& st = s.slots[static_cast<size_t>(i)];
            for (const auto& r : running_)
                if (r->batch_id == v.id) st.request = r->id;
            st.state = v.state == engine::Batch::State::decoding ? SlotState::decoding : SlotState::prefill;
            st.prompt_tokens = v.prompt;
            st.prefill_done = v.read;
            st.reused = v.cached;
            st.generated = v.generated;
            st.max_tokens = v.max_tokens;
            st.ctx_used = v.pos;
            st.tok_s = static_cast<float>(v.tok_s);
            st.draft_len = v.tokens_per_round;
            st.drafts_offered = v.drafts_offered, st.drafts_accepted = v.drafts_accepted;
            st.ttft_s = v.ttft_ms >= 0 ? v.ttft_ms / 1000.0 : -1.0;
            st.prompt_ms = v.prompt_ms;
            st.read_ms = v.read_ms;
        }
        if (cache_) {   // a walk over the cache's conversations and snapshot entries (a few hundred), no allocation
            const engine::ConvCache::Stats c = cache_->stats();
            s.cache.conversations = c.conversations, s.cache.idle = c.idle;
            s.cache.snapshots_used = c.snapshots_used, s.cache.snapshots = c.snapshots;
            s.cache.lookups = c.lookups, s.cache.hits = c.hits, s.cache.tokens_reused = c.tokens_reused;
            s.cache.evictions = c.evictions, s.cache.snapshots_taken = c.snapshots_taken;
            s.cache.takeovers = c.takeovers, s.cache.forks = c.forks, s.cache.evictions_snapshots = c.evictions_snapshots;
            s.cache.evictions_pages = c.evictions_pages, s.cache.evictions_branched = c.evictions_branched;
            s.cache.snapshots_thinned = c.snapshots_thinned, s.cache.snapshots_dropped = c.snapshots_dropped;
            s.cache.host_conversations = c.host_conversations, s.cache.host_saves = c.host_saves;
            s.cache.host_restores = c.host_restores;
            s.cache.divergences = c.divergences, s.cache.divergence_tokens_lost = c.divergence_tokens_lost;
            s.cache.divergence_last_at = c.divergence_last_at, s.cache.divergence_last_ideal = c.divergence_last_ideal;
            s.cache.ahead_reads = c.ahead_reads, s.cache.ahead_tokens = c.ahead_tokens, s.cache.ahead_hits = c.ahead_hits;
            s.cache.ahead_used = c.ahead_used, s.cache.ahead_cancelled = c.ahead_cancelled;
            s.cache.ahead_dropped = c.ahead_dropped;
            if (batch_) s.cache.ahead_ms = batch_->ahead_ms(), s.cache.ahead_part_max_ms = batch_->ahead_part_max_ms();
        }
        s.dense_w4 = dense_w4_;
        std::lock_guard lock(snap_mu_);
        snap_ = s;
    }

    Settings settings_;
    // QWEN4_THINK_CONTROL=0 (measurement only): the engine does not end the thinking
    const bool think_control_ = [] {
        const char* e = std::getenv("QWEN4_THINK_CONTROL");
        return !(e && e[0] == '0');
    }();
    LoopTrace trace_;
    server::RouteLog routes_;   // the model view: filled by the batch while someone reads it
    std::unique_ptr<engine::Core> core_;
    std::unique_ptr<engine::ConvCache> cache_;
    std::unique_ptr<engine::DiskStore> disk_;   // the option kv-disk-gib (null: off)
    std::unique_ptr<engine::Batch> batch_;
    int n_ctx_ = 0;
    uint64_t round_ = 0;
    std::vector<TokenInfo> infos_;
    std::vector<std::shared_ptr<Request>> running_;   // in the batch (launch thread only)
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Request>> incoming_;
    std::vector<std::shared_ptr<Request>> live_;      // submitted and not done (cancel)
    bool quit_ = false;
    bool failed_ = false;                             // under mu_: a round did not end
    std::atomic<uint64_t> next_id_{1};
    mutable std::mutex snap_mu_;
    StatusSnapshot snap_;
    bool dense_w4_ = true;   // the side file in use (set once after Core::open): StatusSnapshot::dense_w4
    bool masks_ = false;     // Core::masks() (set once after Core::open, before submit can run): structured output works
};

}  // namespace

Engine::Plan Engine::plan(const Settings& s, double device_before, const nibbler::HeldMemory* freed) {
    engine::MemoryReport r;
    std::string err;
    // The driver first: a start on a driver older than this build's CUDA fails before the memory matters.
    const auto driver = gpu::check_driver();
    auto machine = gpu::system_memory(freed);
    bool made = false;
    if (!driver) err = driver.error().message;
    else if (!machine) err = machine.error().message;
    else made = engine::Core::plan(core_options(s), device_before, *machine, &r, &err);
    std::string out(16384, '\0');
    json::Writer w(out.data(), out.size());
    auto sys = [&](const SystemMemory& m) {
        w.key("system").begin_object();
        w.key("gpuShare").unsigned_integer(m.share).key("gpuShareUsed").unsigned_integer(m.share_used);
        w.key("sharedGpuMemory").unsigned_integer(m.shared_segment).key("sharedGpuMemoryUsed").unsigned_integer(m.shared_used);
        w.key("ramTotal").unsigned_integer(m.ram_total).key("ramFree").unsigned_integer(m.ram_free);
        w.key("ramInstalled").unsigned_integer(m.ram_installed);
#ifndef _WIN32
        // Linux only: which of the two cases gpu::system_memory took. true: one pool for the GPU and the RAM (the DGX
        // Spark); false: the GPU's memory apart (WSL).
        w.key("unified").boolean(m.unified);
#endif
        w.end_object();
    };
    w.begin_object().key("format").integer(1);
    if (!made) {
        w.key("ok").boolean(false).key("error").string(err);
        if (machine) sys(*machine);
    } else {
        const engine::PoolPlan& p = r.pool;
        w.key("ok").boolean(p.ok).key("error").string(p.error);
        sys(r.system);
        w.key("need").begin_object();
        w.key("device").number(p.device_bytes + r.device_before).key("deviceWeights").number(r.device_weights);
        w.key("deviceTables").number(r.device_tables);   // of deviceWeights: the tables with the option tables-gpu,
                                                         // else 0
        w.key("deviceEngine").number(r.device_engine).key("deviceVision").number(r.device_before);
        // not in "device": the share must have these free above it too (the CUDA graphs, the driver's headroom; the
        // plan's ok and advice count them, memplan.h)
        w.key("deviceGraphs").number(r.device_graphs).key("deviceHeadroom").number(engine::kKvAutoHeadroomGiB * 1073741824.0);
        // deviceEngine by what sizes it (core.h EnginePart; docs/memory.md)
        w.key("engineRows").number(r.engine_parts[engine::kPartRows]);
        w.key("enginePrompt").number(r.engine_parts[engine::kPartPrompt]);
        w.key("engineSlots").number(r.engine_parts[engine::kPartSlots]);
        w.key("engineDrafter").number(r.engine_parts[engine::kPartDrafter]);
        w.key("engineKvPool").number(r.engine_parts[engine::kPartKv]);
        w.key("engineKey16").number(r.engine_parts[engine::kPartKey16]);
        w.key("engineOther").number(r.engine_parts[engine::kPartOther]);
        w.key("pinned").number(p.pinned_bytes).key("pinnedTables").number(r.pinned_tables);
        w.key("pinnedSnapshots").number(r.pinned_snapshots).key("pinnedHostTier").number(r.pinned_host);
        w.key("pinnedBuffers").number(r.pinned_buffers).key("hostNgramCache").number(r.host_ngram_cache);
        w.key("freeShare").number(p.free_share).key("pinnedRoom").number(std::isfinite(p.pinned_room) ? p.pinned_room : -1.0);
        w.end_object();
        w.key("plan").begin_object();
        w.key("kvGib").number(p.kv_gib).key("kvAuto").boolean(p.kv_auto).key("kvTokens").integer(r.kv_tokens);
        w.key("snapshots").integer(p.snapshots).key("snapshotsAuto").boolean(p.snapshots_auto);
        w.key("context").integer(r.max_context).key("slots").integer(r.slots);
        w.key("w4").boolean(r.dense_w4);   // dense_w4 on: the option w4 off or a missing side file turn it off
        w.key("why").string(p.why);
        w.end_object();
        w.key("advice").begin_object();
        w.key("minShareGb").integer(p.advice.min_gb).key("maxShareGb").integer(p.advice.max_gb);
        w.key("installedGib").number(p.advice.installed_gib).key("text").string(p.advice_text);
        w.end_object();
        // what this start has for the options without a default, by their keys (docs/kernel-interface.md of the server);
        // without dense_w4 long prompts have no fast form, and so none of its parts
        const engine::CoreOptions o = core_options(s);
        const auto value = [&](const char* key, const std::string& text) { w.key(key).string(text); };
        const auto part = [&](const char* key, bool on) { value(key, on && r.dense_w4 ? "on" : "off"); };
        w.key("options").begin_object();
        value("kvGib", std::format("{:.3g}", p.kv_gib));
        value("snapshots", std::format("{}", p.snapshots));
        value("snapStride", std::format("{}", o.snap_stride));
        value("promptChunk", std::format("{}", o.prompt_chunk));
        value("promptK8Min", std::format("{}", o.prompt_k8_min));
        part("jointK8", o.joint_k8 > 0);
        part("promptKvshare", o.prompt_kvshare > 0 && s.kv8 != 0);
        part("promptMz16", o.prompt_mz16 > 0);
        part("promptYsum", o.prompt_ysum > 0 && o.prompt_k4x1 <= 0);
        part("promptWht", o.prompt_wht > 0);
        value("copyWide", o.wide > 0 ? std::format("{}", o.wide) : "off");
        value("qsaKey16", o.qsa_key16 > 0 ? "on" : "off");
        w.end_object();
    }
    w.end_object();
    Plan plan;
    if (!w.ok()) {
        plan.error = "the plan did not fit its buffer";
        return plan;
    }
    out.resize(w.size());
    plan.json = std::move(out);
    plan.error = !made ? err : r.pool.ok ? std::string() : r.pool.error;
    plan.ok = made && r.pool.ok;
    if (made) {
        plan.pool = r.engine_parts[engine::kPartKv] + r.engine_parts[engine::kPartKey16];
        plan.device = r.pool.device_bytes + r.device_before + r.device_graphs - plan.pool;
        plan.pinned = r.pool.pinned_bytes;
        plan.pool_tokens = r.kv_tokens, plan.context = std::min(r.max_context, r.kv_tokens), plan.slots = r.slots;
    }
    return plan;
}

Result<std::unique_ptr<Engine>> Engine::open(const Settings& s) {
    auto e = std::make_unique<RealEngine>(s);
    if (auto r = e->start(); !r) return std::unexpected(r.error());
    return std::unique_ptr<Engine>(std::move(e));
}

}  // namespace fp4
