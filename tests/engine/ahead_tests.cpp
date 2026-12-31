// ahead_tests.cpp - reading ahead (Batch::ahead_step): after a reply with thinking the engine reads the answer again
// while it idles, in the form a client that drops the thinking sends back, and that client's next turn finds it. Once with
// every prompt in the fast form (the default) and once with short ones in the exact form (prompt_k8_min 4,096). There the
// next turn's reply is also that of a cold read. And what lets it read in pieces: in both forms a read in pieces of 256
// tokens leaves the state of one long read. Loads the model twice (NIBBLER_MODELS set).
#include <algorithm>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "sdk/nvidia/device.h"
#include "engine/batch.h"
#include "engine/cache.h"
#include "engine/core.h"
#include "tests/devdirs.h"
#include "text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;

namespace {

struct Reply {
    std::vector<int32_t> tokens;
    engine::BatchDone done;
    int reads = 0;   // steps of reading ahead after it
    bool ok = false;
};

// One request in a batch of its own, then all the reading ahead it leads to.
Reply ask(engine::Core& core, engine::ConvCache* cache, const std::vector<int32_t>& prompt, int max_tokens) {
    engine::BatchConfig bc;
    bc.slots = 2;
    bc.read_ahead = true;
    engine::Batch batch(core, cache, bc);
    Reply o;
    bool done = false;
    engine::BatchRequest r;
    r.prompt = prompt;
    r.cfg.max_tokens = max_tokens;
    r.tokens = [&](const engine::Round& rd) { o.tokens.insert(o.tokens.end(), rd.tokens.begin(), rd.tokens.end()); };
    r.done = [&](const engine::BatchDone& d) { o.done = d, done = true; };
    batch.add(std::move(r));
    std::string err;
    while (!done)
        if (!batch.step(&err)) return std::printf("ERROR: %s\n", err.c_str()), o;
    for (; batch.ahead_pending() && o.reads < 10000; ++o.reads)
        if (!batch.ahead_step(&err)) return std::printf("ERROR: %s\n", err.c_str()), o;
    o.ok = o.done.finish != engine::kDoneError && !batch.ahead_pending();
    return o;
}

}  // namespace

int main() {
    if (auto d = nibbler::gpu::start(); !d) return std::printf("ERROR: %s\n", d.error().message.c_str()), 1;
    std::string err;
    text::Tokenizer tok;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    auto ids = [&](const std::string& s) {
        std::vector<int32_t> v;
        tok.encode_with_special(s, v);
        return v;
    };
    const std::vector<int32_t> prompt = ids("<|im_start|>user\nExplain in about 400 words how a B-tree finds, inserts and "
                                            "deletes keys.<|im_end|>\n<|im_start|>assistant\n<think>");
    engine::Core::pin_launch_thread();
    Checks ck;
    for (const int k8_min : {-1, 4096}) {
        auto o = ::fp4::model::dev_options<engine::CoreOptions>();   // the server's form (engine/engine.cpp core_options)
        o.slots = 2;
        o.max_context = 16384;
        o.kv_gib = 1;
        o.snapshots = 16;
        o.test_hooks = true;
        o.chunk_parts = true;
        o.verbose = false;
        o.stage2 = static_cast<int>(engine::serve_stage2() | engine::kStageKv8);
        o.qsa_key16 = 1;
        o.prompt_r16 = o.prompt_hc2 = o.prompt_gdnc = o.prompt_a16 = 1;
        o.prompt_k8_min = k8_min;
        o.joint_k8 = k8_min < 0;
        auto core = engine::Core::open(o, &err);
        if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
        const char* form = k8_min < 0 ? "default" : "prompt_k8_min 4096";
        std::printf("%s: prompts of %d tokens and more in the fast form\n", form, core->prompt_k8_min());
        ck.expect(k8_min >= 0 || core->prompt_k8_min() == 0, "the default is not the fast form for all: %d", core->prompt_k8_min());
        std::vector<int32_t> kept;   // the conversation without its thinking
        {
            engine::ConvCache cache(*core);
            const Reply r = ask(*core, &cache, prompt, 6000);
            if (!r.ok) return 1;
            const auto close = std::find(r.tokens.begin(), r.tokens.end(), tok.special_id("</think>"));
            if (r.done.finish != engine::kFinishStop || close == r.tokens.end()) return std::printf("ERROR: the reply did not end by itself\n"), 1;
            kept = prompt;
            kept.insert(kept.end(), close, r.tokens.end());
            const std::vector<int32_t> end = ids("<|im_end|>\n");
            if (kept.back() == end.front()) kept.pop_back();
            kept.insert(kept.end(), end.begin(), end.end());
            const engine::ConvCache::Stats st = cache.stats();
            std::printf("  a reply of %zu tokens, its answer %zd; %d steps ahead, %lld read ahead\n", r.tokens.size(),
                        r.tokens.end() - close, r.reads, static_cast<long long>(st.ahead_tokens));
            ck.expect(st.ahead_reads == 1, "%s: %lld answers read ahead, expected 1", form, static_cast<long long>(st.ahead_reads));
            std::vector<int32_t> next = kept;
            const std::vector<int32_t> more = ids("<|im_start|>user\nWhich node size would you take?<|im_end|>\n<|im_start|>assistant\n<think>");
            next.insert(next.end(), more.begin(), more.end());
            const Reply hit = ask(*core, &cache, next, 48), cold = ask(*core, nullptr, next, 48);
            if (!hit.ok || !cold.ok) return 1;
            std::printf("  the next turn: %d of %zu tokens cached, first token after %.1f ms (cold %.1f), reply %s\n", hit.done.cached,
                        next.size(), hit.done.ttft_ms, cold.done.ttft_ms, hit.tokens == cold.tokens ? "equal" : "another");
            ck.expect(hit.done.cached == static_cast<int>(kept.size()), "%s: the next turn found %d tokens, expected %zu", form,
                      hit.done.cached, kept.size());
            if (k8_min > 0) ck.expect(hit.tokens == cold.tokens, "%s: another reply than after a cold read", form);
            cache.make_room(1 << 30);
        }
        // the same tokens read as one piece and in pieces of 256, from the same place
        engine::Fingerprint fp[2];
        const std::span<const int32_t> all = kept;
        for (int pieces = 0; pieces < 2; ++pieces) {
            const size_t from = 21, step = pieces ? 256 : all.size();
            if (!core->reset(0, &err) || !core->prompt(0, all.first(from), nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            for (size_t a = from; a < all.size(); a += step)
                if (!core->prompt(0, all.subspan(a, std::min(step, all.size() - a)), nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            if (!core->fingerprint(0, &fp[pieces], &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        }
        std::printf("  %zu tokens in one piece and in pieces of 256: state %s\n", all.size(), fp[0] == fp[1] ? "equal" : "DIFFERS");
        ck.expect(fp[0] == fp[1], "%s: pieces of 256 tokens leave another state", form);
        core->reset(0, &err);
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
