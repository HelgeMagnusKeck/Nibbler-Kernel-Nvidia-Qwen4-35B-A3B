// kvroom_tests.cpp - prompts that arrive together while the KV pool is full: reads that share a window or a chunk need
// pages for all of them. On a small pool, fixed and on demand, with idle conversations in it and only a few pages free:
//   1. four short prompts at once, one page each, with one page free (joint chunks; joint windows in the second run);
//   2. four longer ones at once with room for one (joint chunks: of ~500 tokens in the NVFP4 form on the fixed pool, of
//      ~1,900 in the K8 form on the other): idle conversations go, and every request writes the tokens it writes when
//      the pool has room for all;
//   3. three of those with nothing idle to evict and room for one: the batch goes on, the first one is answered, and
//      only a request without room ends with an error.
// Loads the model twice. NIBBLER_MODELS set.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "engine/batch.h"
#include "engine/cache.h"
#include "engine/core.h"
#include "sdk/nvidia/device.h"
#include "tests/devdirs.h"
#include "tests/forward/common.h"
#include "text/tokenizer.h"

using namespace fp4;
using namespace fp4::ftest;

namespace {

struct Reply {
    std::vector<int32_t> tokens;
    std::string error;
    bool done = false;
};

// The prompts at once through one Batch. False when the batch itself failed, which ends every request.
bool run(engine::Core& core, engine::ConvCache& cache, const std::vector<std::vector<int32_t>>& prompts, std::vector<Reply>& out,
         const char* what, uint64_t* joined = nullptr) {
    engine::BatchConfig bc;
    engine::Batch batch(core, &cache, bc);
    out.assign(prompts.size(), {});
    size_t left = prompts.size();
    for (size_t i = 0; i < prompts.size(); ++i) {
        engine::BatchRequest r;
        r.prompt = prompts[i];
        r.cfg.max_tokens = 16;
        r.cfg.sampling.temperature = 0.0f;
        r.tokens = [&out, i](const engine::Round& rd) { out[i].tokens.insert(out[i].tokens.end(), rd.tokens.begin(), rd.tokens.end()); };
        r.done = [&out, &left, i](const engine::BatchDone& d) {
            if (d.finish == engine::kDoneError) out[i].error = d.error.empty() ? "?" : d.error;
            out[i].done = true, --left;
        };
        batch.add(std::move(r));
    }
    while (left > 0) {
        std::string err;
        if (!batch.step(&err)) return std::printf("  %s: the batch failed: %s\n", what, err.c_str()), false;
    }
    if (joined) *joined = batch.joint_windows() + batch.joint_chunks();
    std::printf("  %-22s %llu joint windows, %llu joint chunks, %lld evictions so far\n", what,
                static_cast<unsigned long long>(batch.joint_windows()), static_cast<unsigned long long>(batch.joint_chunks()),
                static_cast<long long>(cache.stats().evictions));
    return true;
}

// `n` tokens of a source file from token `from` on, as a question of its own.
std::vector<int32_t> prompt(const text::Tokenizer& tok, const std::vector<int32_t>& source, int k, size_t from, size_t n) {
    std::vector<int32_t> ids;
    tok.encode_with_special("<|im_start|>user\n" + std::to_string(k) + ": ", ids);
    ids.insert(ids.end(), source.begin() + static_cast<std::ptrdiff_t>(from), source.begin() + static_cast<std::ptrdiff_t>(from + n));
    tok.encode_with_special("\nWhat is this?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ids);
    return ids;
}

bool run_all(const text::Tokenizer& tok, const std::vector<int32_t>& source, bool on_demand, Checks& ck) {
    auto o = ::fp4::model::dev_options<engine::CoreOptions>();
    o.kv_on_demand = on_demand;
    o.slots = 4;
    o.max_context = 8192;
    o.kv_gib = 0.5;
    if (on_demand) {   // the server's precision and wide windows, every read in the K8 form
        o.stage2 = static_cast<int>(engine::kStageServe | engine::kStageKv8);
        o.prompt_k8_min = 0, o.joint_k8 = 1, o.wide = 128;
        o.prompt_r16 = o.prompt_hc2 = o.prompt_gdnc = o.prompt_a16 = o.qsa_key16 = 1;
    }
    o.snapshots = 16;
    o.chunk_parts = true;
    o.multi_draft = true;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), false;
    engine::ConvCache cache(*core);
    std::printf("%s: %d pages\n", on_demand ? "on demand" : "fixed pool", core->kv_tokens() / 256);
    const size_t length = on_demand ? 1880 : 480;
    std::vector<std::vector<int32_t>> small, large, idle;
    for (int k = 0; k < 4; ++k) {
        small.push_back(prompt(tok, source, k, static_cast<size_t>(k) * 40, 8));
        large.push_back(prompt(tok, source, k, 1000 + static_cast<size_t>(k) * 1900, length));
        idle.push_back(prompt(tok, source, 10 + k, 9000 + static_cast<size_t>(k) * 2000, 1880));
    }
    // the same with room for all: a read that shares chunks may be cut where it alone would not be, so not one by one
    std::vector<Reply> roomy_small, roomy_large, r;
    if (!run(*core, cache, small, roomy_small, "four short, room")) return false;
    if (!run(*core, cache, large, roomy_large, "four long, room")) return false;
    std::vector<int> held;
    // idle conversations in the pool, then all but `free` of the free pages taken away (and no more memory to be had)
    auto fill = [&](bool with_idle, int free) {
        core->release_pages(held);
        held.clear();
        core->set_kv_map_cap(0);
        cache.make_room(core->kv_tokens() / 256);   // everything idle goes
        for (const auto& p : idle)
            if (with_idle && !run(*core, cache, {p}, r, "idle")) return false;
        held = core->take_pages(core->kv_tokens() / 256);   // every free page; then a few back
        const std::vector<int> back(held.end() - free, held.end());
        held.resize(held.size() - static_cast<size_t>(free));
        core->release_pages(back);
        ck.expect(core->kv_free_pages() == free, "%d pages free, expected %d", core->kv_free_pages(), free);
        return true;
    };
    auto pressed = [&](const std::vector<std::vector<int32_t>>& p, const std::vector<Reply>& roomy, int free, const char* what) {
        if (!fill(true, free)) return false;
        const int64_t before = cache.stats().evictions;
        uint64_t together = 0, *joined = &together;
        const bool ok = run(*core, cache, p, r, what, joined);
        ck.expect(ok, "%s: the batch failed", what);
        for (size_t k = 0; k < r.size(); ++k)
            ck.expect(r[k].done && r[k].error.empty() && r[k].tokens == roomy[k].tokens, "%s: request %zu: %s", what, k,
                      r[k].error.empty() ? "other tokens than with room" : r[k].error.c_str());
        ck.expect(cache.stats().evictions > before, "%s: no idle conversation went", what);
        ck.expect(together > 0, "%s: no read shared a window or a chunk", what);
        return true;
    };
    if (!pressed(small, roomy_small, 1, "four short, full")) return false;
    size_t longest = 0;
    for (const auto& p : large) longest = std::max(longest, p.size());
    const int room = static_cast<int>(longest + engine::kMaxWindow + 255) / 256;   // what a read asks for when it opens
    if (!pressed(large, roomy_large, room, "four long, full")) return false;
    if (!fill(false, room)) return false;
    ck.expect(run(*core, cache, {large[0], large[1], large[2]}, r, "three, room for one"), "room for one: the batch failed");
    int answered = 0;
    for (size_t k = 0; k < r.size(); ++k) {
        answered += r[k].done && r[k].error.empty() && !r[k].tokens.empty();
        if (!r[k].error.empty()) std::printf("    request %zu: %s\n", k, r[k].error.c_str());
    }
    ck.expect(answered >= 1, "room for one: no request was answered");
    core->release_pages(held);
    return true;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (auto d = nibbler::gpu::start(); !d) return std::printf("ERROR: %s\n", d.error().message.c_str()), 1;
    text::Tokenizer tok;
    std::string err, text;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    std::vector<int32_t> source;
    if (!read_file(std::string(FP4_REPO_DIR) + "/engine/core.cpp", text)) return std::printf("ERROR: cannot read the source file\n"), 1;
    tok.encode_with_special(text, source);
    Checks ck;
    for (const bool on_demand : {false, true})
        if (!run_all(tok, source, on_demand, ck)) return 1;
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
