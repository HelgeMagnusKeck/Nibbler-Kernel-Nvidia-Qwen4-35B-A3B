// engine_api.h - the border between the kernel's interface (kernel/engine.cpp) and the engine: what a request hands the
// engine, how generated tokens come back (a Sink, called on the launch thread), and the status snapshot. Implemented by
// engine.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "chat/call_names.h"
#include "chat/chat.h"
#include "engine/constraint.h"
#include "names.h"
#include "sdk/api/kernel.h"

namespace nibbler {
class Turns;   // sdk/api/kernel.h
}

namespace fp4 {

// No exception crosses a component border: errors are fp4::Error of names.h (one sentence for a log or an HTTP 500) and
// Result<T> = std::expected<T, Error>. One definition for the whole program: the engine links qwen4_gpu, whose Error
// this is (a second struct of that name would break the one-definition rule).

// Names one submitted request for its whole life (queued, running, finished): unique per engine, never reused,
// never 0. The slot it runs in is SlotStatus's row index.
using SlotId = uint64_t;

struct Penalties {
    float presence = 0.0f;    // OpenAI presence_penalty
    float frequency = 0.0f;   // OpenAI frequency_penalty
    float repetition = 1.0f;  // repetition_penalty (1 = off)
    int32_t last_n = 64;      // window of earlier tokens the penalties look at
};

// The server always sends a seed, a random one for a request without. temperature 0 = greedy. top_k <= 0: every token.
struct Sampling {
    float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    Penalties pen;
};

inline constexpr int kMaxTopLogprobs = 20;

// Per generated token, only when the request asked for logprobs (RequestSpec::top_logprobs >= 0): the natural
// log-probability of the written token and of the n_top most likely ones (most likely first, ties to the lower id), all
// from the f32 logits row before temperature and penalties.
struct TokenInfo {
    float logprob = 0.0f;
    int32_t n_top = 0;
    std::array<int32_t, kMaxTopLogprobs> top_ids{};
    std::array<float, kMaxTopLogprobs> top_logprobs{};
};

// The ends of the thinking the engine writes itself, as rows of its next round; read only when Engine::think_control()
// is true. Ids the engine writes on its own are delivered through Sink::tokens like generated ones (TokenInfo logprob
// 0, n_top 0), count against max_tokens and in Finish::predicted_n, and are read by the model before it goes on.
// "Inside the thinking": from the start (when `thinking`) until a </think> (248069) is written.
struct ThinkControl {
    bool thinking = false;                // the prompt ends inside an open <think>
    int32_t budget = 0;                   // > 0: after this many tokens inside the thinking the engine writes `wrap`
    std::span<const int32_t> wrap;        // the wrap-up; ends with </think>
    std::span<const int32_t> close;       // a bare </think>: written in place of an end token (248046, 248044) the
                                          // model writes inside the thinking (that end token is not delivered), and
                                          // after `loop_tokens` equal tokens in a row inside the thinking
    int32_t loop_tokens = 0;              // > 0: the repeat limit
    std::span<const int32_t> after;       // written right after every </think> (the model's, `wrap`'s or `close`'s):
                                          // the opening of a forced tool call
};

// One image, or one frame group of a video, in the prompt: the tower's rows that replace the pad tokens ids[cell ..
// cell + gh * gw - 1] (all 248056 for an image, all 248057 for a video group), row j at merged grid cell (j / gw, j %
// gw) (row-major). gh, gw: the merged grid (patches / 2 each way).
struct MediaRows {
    int32_t cell = 0;                             // index of the first pad in RequestSpec::ids
    int32_t gh = 0, gw = 0;
    uint64_t key = 0;                             // a hash of the content and its preprocessing: equal keys = equal rows
                                                  // (the conversation cache's identity of these cells)
    const uint16_t* rows = nullptr;               // device memory, [gh * gw][2048] BF16, complete (no work pending)
    std::shared_ptr<const void> owner;            // keeps `rows` alive: the engine holds it until the request is done
};

// What the server hands the engine. The spans need to live only during submit(): the engine copies what it keeps.
struct RequestSpec {
    std::span<const int32_t> ids;                 // the whole prompt (qwen4_chat), forced call opening included
    std::span<const chat::Segment> segments;      // its segments (qwen4_chat; empty for a raw completion)
    Sampling sampling;
    int32_t max_tokens = 0;                       // > 0: the server has already fitted it into the context
    std::span<const int32_t> stop_ids;            // besides the two end tokens 248046 and 248044, which always stop
    int32_t top_logprobs = -1;                    // < 0: no TokenInfo; 0..20: logprob plus that many alternatives
    ThinkControl think;                           // read only when Engine::think_control() is true
    // Images and video frame groups, ascending cell, not overlapping; empty: text only. With media, every pad in ids
    // must lie in one of them, and the prompt must end at least 4 tokens after the last (the generation prompt always
    // does); submit() refuses a list that breaks these rules.
    std::span<const MediaRows> media;
    // The request's cache_salt: the conversation cache only shares cells between requests with the same salt. Empty: no
    // salt (requests without one share with each other, never with salted ones).
    std::string_view cache_salt;
    // cache_prompt: false reads the whole prompt cold and leaves nothing in the conversation cache (no match, no
    // snapshots, the conversation is not kept), so a benchmark's cold reads do not push real conversations out.
    bool cache_prompt = true;
    // OpenAI's `prediction` (predicted outputs), tokenized: text the answer is expected to repeat largely (an edited
    // file). The engine's prompt-lookup drafts copy from it as from the prompt; drafts are only checked against the
    // tokens the model chooses, so the tokens never change. Empty: none.
    std::span<const int32_t> prediction;
    // The prompt's line-numbered file views (agents' read tools) without their numbers, tokenized, pieces separated by
    // -1 (text/line_numbers.h): more text for the lookup drafts to copy from, since the model writes such a file back
    // without the numbers. Like the prediction it changes drafts only. Empty: none.
    std::span<const int32_t> unnumbered;
    // The prompt's diff and JSON views (text/copy_views.h): its lines after '+', '-' and ' ' when it names a diff, its
    // text JSON-escaped when the answer is JSON; pieces separated by -1. Copies the lookup takes only where they match
    // longer than anything else, so a reply in the prompt's own form keeps copying from the prompt. Drafts only. Empty:
    // none.
    std::span<const int32_t> views;
    // A forced tool call's name (tool_choice "required" with several tools; chat/call_names.h): after the opening
    // "<tool_call>\n<function" the model's tokens must spell "=" + one of these names + ">", the device only chooses
    // among them. call_names_now: ids end with the opening; else the opening is think.after (the engine's
    // ThinkControl), and the constraint starts once that has been written. Null or empty: none. Immutable; the engine
    // keeps the pointer until the request is done.
    std::shared_ptr<const chat::CallNames> call_names;
    bool call_names_now = false;
    // Structured output (constraint.h): rows the grammar covers are masked to the ids its State allows. start: now (the
    // grammar begins right after the prompt), after_think (where the answer begins: once the thinking's end and
    // think.after have been written, by the model or by ThinkControl), on_trigger (right after the model writes
    // `trigger`, which itself is written freely; when the State is done() the request writes freely again until the
    // next trigger: a strict tool's call, trigger <tool_call>, the grammar ending with </tool_call>). Null program:
    // none. Immutable; the engine keeps the pointer until the request is done.
    struct GrammarSpec {
        enum class Start : uint8_t { now, after_think, on_trigger };
        std::shared_ptr<const grammar::Program> program;
        Start start = Start::now;
        int32_t trigger = -1;
    };
    GrammarSpec grammar;
    // One call wanted (parallel_tool_calls false, or a named tool_choice): outside the thinking the engine ends the
    // request at the model's first </tool_call> (FinishReason::stop; the id is delivered, like an end token, and not
    // fed), so the conversation cache holds the reply as the next turn's template writes it and that turn continues in
    // place instead of resuming from a snapshot. Inside the thinking </tool_call> is text; without ThinkControl the
    // engine does not follow the thinking and applies this only to requests whose prompt does not end inside an open
    // <think>. False: no such stop.
    bool one_call = false;
    // Someone watches the tokens arrive (a chat that streams; not an agent or a client that waits for the whole answer:
    // the server decides). While a watched request writes, other requests' prompt reads never hold its rounds back for
    // longer than one chunk part (Settings::agent_slice_ms acts only while no writer is watched). Scheduling only: the
    // tokens are the same either way.
    bool watched = true;
};

enum class FinishReason : uint8_t {
    stop,       // an end token or a stop id: it was delivered as the last id
    length,     // max_tokens reached, or the context is full
    cancelled,  // cancel(): nothing was delivered after the round the flag was latched in
    error,      // the engine failed; Finish::error says why
};

// Where a request's prompt left the cached conversation it continues before the point the model's own text reached: a
// client that sends earlier turns back changed, or a template that renders them other than the model wrote them, makes
// the cache match only up to the first difference, and the rest is read again. The engine fills it in for every request
// whose lookup found such a conversation; the option cache-trace writes it to a file (the snippets are conversation
// text).
struct CacheDivergence {
    static constexpr int kBefore = 4, kSnip = 16;
    int32_t ideal = -1;           // < 0: none. The conversation's length: its prompt + the reply the model wrote (all
                                  // but the last token, which the next turn reads again): where a client that sends
                                  // everything back unchanged resumes
    int32_t at = 0;               // the first position where the prompt's ids differ from the conversation's
    int32_t prompt = 0;           // the conversation's own prompt length: at >= prompt lies in its last reply
    int32_t end = 0;              // where the conversation's text ends in the new prompt (its last tokens found again
                                  // after `at`; else min(ideal, prompt size)): the part a client that changed nothing
                                  // would not have had read
    int32_t resume = 0;           // where the read restarted (the cache's snapshot at or before `at`)
    int32_t lost = 0;             // end - resume: tokens read again that the cache held before the change
    // ids from at - before_n: the conversation's and the new prompt's (equal for the first before_n)
    int32_t before_n = 0, cached_n = 0, fresh_n = 0;
    std::array<int32_t, kSnip> cached{}, fresh{};
};

// The divergence of `prompt` from a cached conversation (`cached`, whose own prompt had `conv_prompt` ids) given their
// common prefix `lcp` (the cache's match computes it anyway). None (ideal -1) when the prompt continues the whole
// conversation, or is a prefix of it (a retry), or is not this conversation's next turn: then the difference lies
// before the conversation's last reply and that reply's last ids do not come back later in the prompt (another
// conversation that shares a system prompt, an edit that threw the rest away). Costs nothing on the normal path; on a
// divergence one scan of the prompt for the reply's last ids. resume and lost are the caller's.
inline CacheDivergence cache_divergence(std::span<const int32_t> cached, int32_t conv_prompt,
                                        std::span<const int32_t> prompt, int32_t lcp) {
    CacheDivergence d;
    const auto n = static_cast<int32_t>(cached.size()), p = static_cast<int32_t>(prompt.size());
    if (lcp >= n || lcp >= p || n <= 0) return d;
    constexpr int32_t kTail = 12;   // the reply's last ids: long enough not to turn up by chance in other text
    const int32_t k = std::min(kTail, n - lcp - 1);
    int32_t end = -1;
    if (k >= 8) {
        const std::span<const int32_t> tail = cached.subspan(static_cast<size_t>(n - k));
        for (int32_t q = lcp + 1; q + k <= p && end < 0; ++q)
            if (prompt[static_cast<size_t>(q)] == tail[0] &&
                std::equal(tail.begin(), tail.end(), prompt.begin() + q))
                end = q + k;
    }
    if (end < 0) {
        if (lcp < conv_prompt) return d;   // not this conversation's next turn (see above)
        end = std::min(n, p);
    }
    d.ideal = n, d.at = lcp, d.prompt = conv_prompt, d.end = end;
    d.before_n = std::min(lcp, CacheDivergence::kBefore);
    const int32_t from = lcp - d.before_n;
    d.cached_n = std::min(n - from, CacheDivergence::kSnip);
    d.fresh_n = std::min(p - from, CacheDivergence::kSnip);
    std::copy_n(cached.begin() + from, d.cached_n, d.cached.begin());
    std::copy_n(prompt.begin() + from, d.fresh_n, d.fresh.begin());
    return d;
}

// The end of a request with the engine's own clocks: prompt_ms covers the read of the prompt tokens that were not
// cached; predicted_ms runs from the start of decoding to the end; decoded_n is the engine's own count for the rates
// (equal to predicted_n unless the request was cut).
struct Finish {
    FinishReason reason = FinishReason::stop;
    SlotId request = 0;             // the number submit() gave it
    int32_t slot = -1;              // the row it ran in, -1 if it never got one
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;      // taken from the conversation cache
    int32_t predicted_n = 0;        // ids delivered through tokens()
    int32_t decoded_n = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    int32_t draft_n = 0, draft_accepted = 0;
    int32_t prediction_accepted = 0;  // of draft_accepted: drafts copied from RequestSpec::prediction and kept
    bool clocks = true;             // false: no timings are reported for this request
    const char* error = nullptr;    // FinishReason::error: a static sentence
    CacheDivergence divergence{};   // where the prompt left the conversation it continues
    int32_t edit_accepted = 0;      // of draft_accepted: kept in rounds that drafted from edit copy's proposals
    int32_t corpus_accepted = 0;    // of draft_accepted: drafts copied from the copy corpus and kept
};

// While the prompt is read: tokens processed so far (the cached part counted in), out of total.
struct Progress {
    int32_t total = 0;
    int32_t cached = 0;
    int32_t processed = 0;
    double ms = 0.0;                // since the read began
};

// One per request, owned by the server. Every call is made on the launch thread and must not block (the server
// copies and wakes its connection thread). Order: progress* (only while the prompt is read), tokens*, done once.
// After done() returns the engine never touches the Sink again.
class Sink {
public:
    virtual void progress(const Progress&) {}
    // ids of one round (1 to 32, up to 128 in a wide copy round); info has one entry per id when logprobs were asked,
    // else it is empty.
    virtual void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) = 0;
    virtual void done(Finish why) = 0;

protected:
    ~Sink() = default;
};

enum class SlotState : uint8_t { idle, prefill, decoding };

// One row of the snapshot the launch thread publishes after each round.
struct SlotStatus {
    SlotId request = 0;             // 0: idle
    SlotState state = SlotState::idle;
    int32_t prompt_tokens = 0;
    int32_t prefill_done = 0;       // position in the prompt (cached part counted in)
    int32_t reused = 0;             // prompt tokens from the cache
    int32_t generated = 0;
    int32_t max_tokens = 0;
    int32_t ctx_used = 0;
    float tok_s = 0.0f;             // current writing speed
    float draft_len = 0.0f;         // mean tokens per round so far
    int64_t drafts_offered = 0, drafts_accepted = 0;
    double ttft_s = -1.0;           // engine clock from submit to the first token, < 0 before it
    double prompt_ms = -1.0;        // < 0 while the prompt is read
    double read_ms = 0.0;           // engine time the prompt has been read for, up to prefill_done's last move
};

inline constexpr int kMaxSlots = 64;

// The conversation cache's counters (engine/cache.h ConvCache::Stats): how often a request found a resume point and how
// many prompt tokens that saved, how many conversations had to go, and how full the snapshot pool is. A pool that stays
// full while evictions climb wants more snapshots (the option snapshots) or a larger KV pool (kv-gib). All zero without
// a cache.
struct CacheStatus {
    int32_t conversations = 0, idle = 0;          // kept now (idle: no request on them)
    int32_t snapshots_used = 0, snapshots = 0;    // entries of the snapshot pool in use, the pool's size
    int64_t lookups = 0, hits = 0;                // requests matched against the cache, those that resumed
    int64_t tokens_reused = 0;                    // prompt tokens not read again (the resume points' positions)
    int64_t evictions = 0;                        // conversations dropped (or moved to the host tier) for room
    int64_t snapshots_taken = 0;
    // why (ConvCache::Stats): hits in place / branched; evictions for a snapshot entry / KV pages, and of those the
    // conversations a later request had branched off; older snapshots let go inside a conversation; entries a full
    // pool took from idle conversations instead of evicting one (each keeps the one its next turn resumes from)
    int64_t takeovers = 0, forks = 0, evictions_snapshots = 0, evictions_pages = 0, evictions_branched = 0;
    int64_t snapshots_thinned = 0, snapshots_dropped = 0;
    int32_t host_conversations = 0;               // host tier (the option host-cache-gib): conversations kept there now
    int64_t host_saves = 0, host_restores = 0;    // copies out and back
    // requests that left the conversation they continue before its ideal point, the tokens that cost
    // (CacheDivergence::lost, summed), and the newest one's positions (-1: none yet)
    int64_t divergences = 0, divergence_tokens_lost = 0;
    int32_t divergence_last_at = -1, divergence_last_ideal = -1;
    // read ahead: replies read again while the engine idled, in the form a client that drops the thinking sends them
    // back, and the tokens read; requests that resumed from one and the tokens it spared them; reads a request stopped;
    // ones dropped unused; the time the kept ones took, and the longest chunk part one ran (the longest a request that
    // came during a read ahead waited for it)
    int64_t ahead_reads = 0, ahead_tokens = 0, ahead_hits = 0, ahead_used = 0, ahead_cancelled = 0, ahead_dropped = 0;
    double ahead_ms = 0, ahead_part_max_ms = 0;
};

// A copy, cheap enough to take for every status request (about 5 KB, no allocation).
struct StatusSnapshot {
    uint64_t round = 0;             // rounds run since start
    bool failed = false;            // a round did not end: submit() refuses, the engine must be closed
    int32_t n_ctx = 0;
    int32_t total_slots = 0;        // rows of `slots` that are in use
    int32_t queued = 0;             // submitted requests waiting for a slot
    std::array<SlotStatus, kMaxSlots> slots{};
    CacheStatus cache{};
    bool dense_w4 = true;           // false when the dense W4 side file is not in use (the option w4 off, or the file
                                    // missing or wrong)
    // the option ngram-ssd (all 0 without it): 4 KiB table pages requested, served from the page cache, read from the
    // SSD, and the host microseconds spent staging rows, since start
    bool ngram_ssd = false;
    uint64_t ngram_pages = 0, ngram_hits = 0, ngram_reads = 0, ngram_us = 0;
};

struct Settings {
    nibbler::Turns* turns = nullptr;   // the GPU's, while other engines are open too; null: it is this engine's alone
    std::string model_dir;          // the checkpoint folder
    std::string drafter_dir;        // the DFlash 2 drafter folder
    std::string w4_file;            // the dense_w4 side file
    bool w4 = true;                 // false: dense_w4 off on purpose (CoreOptions::w4_off): the side file is not opened
                                    // or hashed, no warning; the dense matrices stay K8 / BF16 as without the file.
                                    // Wins over w4_file
    int32_t max_context = 524288;
    int32_t slots = 8;
    double kv_gib = 0;              // the KV pool (the conversation cache) in GiB; 0: auto, from the free GPU share
    int32_t prompt_chunk = 0;       // largest prompt chunk in rows; 0: the engine's default (8,192). 16,384 reads long
                                    // prompts in half as many chunks for ~1.2 GB more GPU memory (the KV pool gets less)
    int32_t kv8 = -1;               // the conversation cache as 8-bit codes (kStageKv8): long prompts read faster and
                                    // 1.86x the context fits, writing speed about the same; 1 on, 0 off (16-bit), -1: on
    // The 8-bit prompt path's forms (CoreOptions::prompt_r16, prompt_hc2, prompt_gdnc, prompt_k4x2 and, with kv8,
    // prompt_a16) have no setting: they are on (engine.cpp core_options), and a QWEN4_PROMPT_* variable takes one of
    // them out for a measurement.
    int32_t copy_wide = -1;         // wide copy rounds (CoreOptions::wide): after a confirmed copy from the prompt a
                                    // one-slot round may verify up to this many rows (0 off, 64, 128): with 128
                                    // rewrites and edits +8-61 %, other writing unchanged; greedy the same tokens,
                                    // sampled the same distribution; -1: 128 (0 with tables_gpu)
    double prompt_slice_ms = 0;     // prompt work between two decode rounds while other slots write
                                    // (BatchConfig::prompt_slice_ms): the reading slot goes on with further chunk parts
                                    // until this many ms have passed; 0: one chunk part per decode round, the default.
                                    // Larger: long prompts queued behind writers get their first token sooner, the
                                    // writers write less meanwhile
    double agent_slice_ms = -1;     // the agent slice (BatchConfig::agent_slice_ms): the same, but only while no
                                    // writing request is watched (RequestSpec::watched), so chats never stutter beside
                                    // a read and agents get their first token sooner; 0 off, -1: the engine's default
                                    // (off; 600 recommended for coding agents)
    int32_t snap_stride = -1;      // snapshots along long reads (BatchConfig::snap_stride): a snapshot
                                    // every this many tokens of a read and where a prompt leaves the cached prefix, so
                                    // a new question about the same long document resumes near its end (0 off);
                                    // -1: 8,192
    double host_cache_gib = 0;      // the conversation cache's host tier (CoreOptions::host_cache_gib): GiB of pinned
                                    // RAM for conversations evicted from the GPU pool, copied back instead of read
                                    // again, same tokens; 0 off, the default
    int32_t qsa_key16 = -1;         // Key16 (CoreOptions::qsa_key16): an f16 copy of the attention index keys (660 B
                                    // per token inside the KV pool) from which decode selects the same keys with fewer
                                    // bytes: faster writing at long context, same tokens; 1 on, 0 off, -1: on (off
                                    // with tables_gpu)
    int32_t prompt_k8_min = -1;     // prompts of this many tokens and more read on the 8-bit path (CoreOptions::
                                    // prompt_k8_min; 0: every prompt): lower reads short prompts faster, writing speed
                                    // about the same; -1: 4,096
    int32_t snapshots = -1;         // the snapshot pool's entries (CoreOptions::snapshots): resume points of the
                                    // conversation cache, 74.4 MiB of pinned RAM each; 0 none; -1: auto (memplan.h
                                    // kSnapAuto*)
    bool tables_gpu = false;        // the gather tables (embedding, n-gram table, drafter codebooks, ~20.3 GiB) in the
                                    // GPU share instead of pinned RAM (CoreOptions::tables_gpu): experimental, for 64
                                    // GB machines, whose GPU maps too little of Windows' RAM; same tokens; off by
                                    // default
    bool kv_on_demand = false;      // the KV pool's memory mapped as conversations need it
                                    // (engine::CoreOptions::kv_on_demand): less GPU memory held, the same tokens; off
                                    // by default (a program that fills the GPU later can leave the pool short)
    bool ngram_ssd = false;         // the PLE n-gram table stays on the SSD (engine::CoreOptions::ngram_ssd)
    int32_t ngram_cache_mib = 1024; // its page cache
    int32_t ngram_bits = 8;         // the PLE n-gram table in 5 or 4 bits (engine::CoreOptions::ngram_bits): 6.6 / 8.3
                                    // GiB less, lossy, not with ngram_ssd; 8 as stored
    int32_t prompt_mz16 = -1;       // the inputs of long reads' attentions in f16 (engine::CoreOptions::prompt_mz16): 1
                                    // on, 0 off, -1: on, but not beside prompt_k4x1
    int32_t prompt_kvshare = -1;    // long reads load neighbouring tokens' attention cells once
                                    // (engine::CoreOptions::prompt_kvshare): 1 on, 0 off, -1: on
    int32_t prompt_ysum = -1;       // long reads add up the experts' outputs in the L2 (engine::CoreOptions::prompt_ysum):
                                    // 1 on, 0 off, -1: on
    int32_t prompt_wht = -1;        // long reads' 8-bit products with one scale per token (engine::CoreOptions::prompt_wht):
                                    // 1 on, 0 off, -1: on
    int32_t joint_k8 = -1;          // prompts in the 8-bit form share chunks (engine::CoreOptions::joint_k8): 1 on, 0
                                    // off, -1: on where some can (several slots, prompt_k8_min below 2,048), but not
                                    // with tables_gpu
    bool head3 = false;             // the output head's screen in 3 bits (engine::CoreOptions::head3); off by default
    // Ultra mode: lossy speed options behind one master switch, all off by default. `ultra` is for the log; the parts are
    // what acts.
    bool ultra = false;
    bool ultra_accept = false;          // lossy acceptance of greedy requests' drafts (CoreOptions::ultra_accept_k)
    bool ultra_accept_sampled = false;  // ... and of sampled requests' (CoreOptions::ultra_accept_sampled_k)
    bool gdn16 = false;                 // the GDN state in 16 bits (CoreOptions::gdn16)
    bool prompt_k4x1 = false;           // long reads' experts with one-term activations (CoreOptions::prompt_k4x1)
    // The cross-request copy corpus (engine::BatchConfig::copy_corpus_mib): MiB of a ring of what earlier requests read
    // and wrote, as lookup drafts for later ones (the same tokens; a timing side channel between users, so off by
    // default; requests with a cache_salt stay out); 0 off
    int32_t copy_corpus_mib = 0;
    // The disk store: a folder where a clean stop writes the cached conversations and a later start reads them back
    // through the host tier (which it turns on with kDiskHostTierGib when host_cache_gib is 0); empty: off, the default
    // (it stores what users wrote). The same tokens. kv_disk_gib: the most the folder holds
    std::string kv_disk_dir;
    double kv_disk_gib = 8;
    std::string version;            // the server's version (part of the disk store's fingerprint)
};

// The model view: per token a decode round ran through the model, the 8 routed experts each of the 40 MoE layers chose
// for it, in rank order (rank 0 = largest probability). What a record shows is "the experts that processed token X":
// the experts whose outputs led to the token after X. So a request's records are its last prompt token, then every
// written token but the last (which is never run through the model); a record arrives one round after its token was
// written when it was a round's last token.
inline constexpr int kRouteLayers = 40, kRouteExperts = 256, kRouteTopK = 8;
struct RouteRecord {
    uint64_t seq = 0;               // global, increasing by 1 per record, from 1
    SlotId request = 0;             // the request (submit()'s id)
    int32_t slot = 0;               // the row it ran in (SlotStatus's index)
    int32_t token = 0;              // the token the experts processed
    uint8_t experts[kRouteLayers][kRouteTopK]{};
};
// What a read of the route log came to.
struct RouteRead {
    uint64_t next = 1;              // the seq to ask with next time
    bool dropped = false;           // records between `since` and the first returned one are gone (or since was ahead)
};
inline constexpr size_t kRouteFresh = 64;   // since = 0: at most the newest this many (a new viewer starts live)

class Engine {
public:
    virtual ~Engine() = default;

    // Loads, verifies placement, builds graphs.
    static Result<std::unique_ptr<Engine>> open(const Settings&);
    // What a start with these settings would take on this machine as it is now. No CUDA context, no weights read.
    // `device_before`: device bytes that are taken before the engine. `freed`: memory in use that counts as free
    // (nibbler::Start); null: none.
    struct Plan {
        bool ok = false;
        std::string error;                      // !ok: why the start would fail, a sentence with what to do
        double device = 0, pool = 0, pinned = 0;   // bytes: the engine without its KV pool, the pool, pinned memory
        int32_t pool_tokens = 0, context = 0, slots = 0;
        std::string json;                       // all of it by part, with the machine's own figures
    };
    static Plan plan(const Settings&, double device_before, const nibbler::HeldMemory* freed);

    // Any thread. Queued for the launch thread; the sink must live until its done() has returned.
    virtual Result<SlotId> submit(const RequestSpec&, Sink*) = 0;
    // Any thread, any time, also after done(): sets the request's cancel flag. Unknown ids are ignored.
    virtual void cancel(SlotId) = 0;
    // Any thread: a copy of the snapshot the launch thread published last.
    virtual StatusSnapshot status() const = 0;
    // true if submit() honours RequestSpec::think; else the model ends its thinking alone.
    virtual bool think_control() const { return false; }
    // The model view: the route records after `since` (since = 0: the newest kRouteFresh), oldest first, at most
    // out.size(); any thread, never blocks the launch thread. A read also tells the engine someone is watching: it may
    // record routes only while it was read in the last 2 s. The default: no routes.
    virtual size_t routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const {
        (void)out;
        if (read) *read = RouteRead{since ? since : 1, false};
        return 0;
    }
};

}  // namespace fp4
