// pictures_identity.cpp - pictures and a video through the loaded model, by the interface's own functions: the front
// makes the prompt, the engine prepares it and answers. The rows the model reads must be the vision tower's own for the
// same patches, bit for bit, whether they are new, from the cache or made without it; the answers must name what is in
// the picture; the model is loaded twice, and the second one must answer like the first and leave no memory behind.
// GPU: about 25 s for two loads and six short requests.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>

#include "kernel/engine.h"
#include "kernel/vision.h"
#include "tests/devdirs.h"
#include "sdk/nvidia/device.h"
#include "sdk/nvidia/stream.h"
#include "tests/kernel/pictures.h"
#include "vision/tower.h"

using namespace nibbler;
using namespace qwen4;
using namespace mediatest;

namespace {

bool expect(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    return check(ok, what);
}

class Wait final : public Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        std::lock_guard lock(mutex_);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
    }
    void done(const Finish& f) override {
        std::lock_guard lock(mutex_);
        finish_ = f, error_ = f.error, over_ = true;
        wake_.notify_all();
    }
    void wait() {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return over_; });
    }
    std::vector<int32_t> ids_;
    Finish finish_;
    std::string error_;

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool over_ = false;
};

struct Reply {
    bool ok = false;
    std::vector<int32_t> ids;
    std::string text;
};
Reply answer(const QwenFront& front, Engine& engine, const Prompt& prompt, bool cache, std::span<const int32_t> more = {}) {
    Wait w;
    const Request r{.prompt = &prompt, .more = more, .max_tokens = 120 - static_cast<int32_t>(more.size()),
                    .sampling = {.temperature = 0, .top_p = 0.95f, .top_k = 20, .seed = 42}, .cache = cache};
    Reply out;
    const auto id = engine.submit(r, &w);
    if (!id) return std::printf("  %s\n", id.error().message.c_str()), out;
    w.wait();
    out.ids = w.ids_;
    out.ok = w.finish_.reason == FinishReason::stop || w.finish_.reason == FinishReason::length;
    if (!out.ok) std::printf("  the request failed: %s\n", w.error_.c_str());
    for (const int32_t t : out.ids)
        if (!front.special(t)) out.text += front.token_bytes(t);
    std::printf("  %d prompt tokens (%d cached) in %.0f ms, %zu written, tokens %016llx\n", w.finish_.prompt_tokens,
                w.finish_.cached_tokens, w.finish_.prompt_ms, out.ids.size(),
                static_cast<unsigned long long>(fnv1a(out.ids.data(), out.ids.size() * 4)));
    return out;
}

// The rows as the engine reads them.
std::vector<uint16_t> rows_of(const QwenPrompt& p) {
    std::vector<uint16_t> all;
    for (const auto& r : p.rows) {
        const size_t at = all.size(), n = static_cast<size_t>(r.gh * r.gw) * kRowWidth;
        all.resize(at + n);
        if (cudaMemcpy(all.data() + at, r.rows, n * 2, cudaMemcpyDefault) != cudaSuccess) return {};
    }
    return all;
}

// The same rows from a tower of the test's own.
std::vector<uint16_t> rows_of(fp4::vision::Tower& tower, cudaStream_t stream, const Media& media, const fp4::media::Plan& plan) {
    std::vector<int32_t> groups;
    std::vector<fp4::vision::Grid> grids;
    for (int32_t g = 0; g < plan.grid.t; ++g) groups.push_back(g), grids.push_back({1, plan.grid.h, plan.grid.w});
    const auto patches = fp4::media::read_patches(media, plan, groups);
    if (!patches) return {};
    const auto n = tower.encode(patches->values.get(), false, grids, stream);
    if (!n) return {};
    std::vector<uint16_t> rows(static_cast<size_t>(*n) * kRowWidth);
    cudaMemcpyAsync(rows.data(), tower.output(), rows.size() * 2, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) return {};
    return rows;
}

// As the kernel's open() does it.
std::unique_ptr<Engine> open(const Start& start) {
    const auto t = std::chrono::steady_clock::now();
    const auto s = settings(start);
    const auto v = vision_settings(*start.options);
    if (!s || !v) return std::printf("%s\n", (s ? v.error() : s.error()).message.c_str()), nullptr;
    auto encoder = open_encoder(s->model_dir, *v);
    if (!encoder) return std::printf("the vision tower: %s\n", encoder.error().message.c_str()), nullptr;
    auto e = open_engine(*s, *start.front, std::make_unique<Vision>(std::move(*encoder)));
    if (!e) return std::printf("the engine: %s\n", e.error().message.c_str()), nullptr;
    std::printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    return std::move(*e);
}

int run() {
    const std::string folder = fp4::model::dev_model_dir();
    Golden golden;
    if (!golden.load(QWEN4_MEDIA_DATA "golden.bin")) return std::printf("cannot read golden.bin\n"), 1;
    const FakeMedia shapes = shapes_media(), clip = clip_media(golden, 0x172b3394aa5fb924);
    const Media* const media[] = {&shapes, &clip};

    Options o(options());
    for (const auto& [name, value] : {std::pair<std::string, std::string>{"drafter", fp4::model::dev_drafter_dir()},
                                      {"w4-file", fp4::model::dev_w4_file()}, {"slots", "2"}, {"context", "16384"}})
        if (const auto r = o.set(name, value); !r) return std::printf("%s\n", r.error().message.c_str()), 1;
    Start start{.folder = folder, .options = &o};
    const auto front = QwenFront::open(start, 1048576);
    if (!front) return std::printf("%s\n", front.error().message.c_str()), 1;
    start.front = front->get();
    const auto prompt = [&](const std::string& request) {
        auto p = (*front)->chat(request, {.media = media});
        if (!p) std::printf("%s\n", p.error().message.c_str()), std::exit(1);
        return std::move(*p);
    };
    const std::string about_shapes =
        ask(picture_part(0) + "," + text_part("Describe the shapes in this picture: their colours and which is on the left."),
            R"(,"max_tokens":120,"seed":42,"temperature":0,"chat_template_kwargs":{"enable_thinking":false})");
    const std::string about_clip =
        ask(video_part(1) + "," + text_part("Describe this video in one sentence."),
            R"(,"max_tokens":120,"seed":42,"temperature":0,"chat_template_kwargs":{"enable_thinking":false})");

    // What must arrive at the model, from a tower that is gone before the model is loaded.
    std::vector<uint16_t> want_shapes, want_clip;
    {
        const auto p = prompt(about_shapes), q = prompt(about_clip);
        auto stream = gpu::Stream::create();
        if (!stream) return std::printf("%s\n", stream.error().message.c_str()), 1;
        const int patches = static_cast<int>(vision_settings(o)->patch_rows());
        auto tower = fp4::vision::Tower::load({.model_dir = std::u8string(folder.begin(), folder.end()), .max_rows = patches}, stream->get());
        if (!tower) return std::printf("the vision tower: %s\n", tower.error().message.c_str()), 1;
        const auto need = fp4::vision::Tower::need(patches), has = (*tower)->memory();
        expect(need.weights == has.weights && need.workspace == has.workspace,
               std::format("the plan knows the tower's memory: {} MiB", (has.weights + has.workspace) >> 20));
        want_shapes = rows_of(**tower, stream->get(), shapes, static_cast<QwenPrompt&>(*p).media[0].plan);
        want_clip = rows_of(**tower, stream->get(), clip, static_cast<QwenPrompt&>(*q).media[0].plan);
    }
    expect(want_shapes.size() == size_t{240} * kRowWidth && want_clip.size() == size_t{60} * kRowWidth, "the tower's own rows: 240 and 60");

    const uint64_t held = gpu::held().device;
    Reply first;
    for (const char* load : {"first", "second"}) {
        auto engine = open(start);
        if (!expect(engine != nullptr, std::format("the {} load", load))) return 1;
        const auto prepared = [&](const std::string& request, bool cache, const std::vector<uint16_t>& want, const char* what) {
            auto p = prompt(request);
            const auto r = engine->prepare(*p, cache);
            if (!r) std::printf("  %s\n", r.error().message.c_str());
            expect(r && !want.empty() && rows_of(static_cast<QwenPrompt&>(*p)) == want, std::string(what) + ": the tower's rows, bit for bit");
            return p;
        };
        {   // read cold both times, so the replies must be equal
            const auto p = prepared(about_shapes, false, want_shapes, "without the cache");
            const Reply r = answer(**front, *engine, *p, false);
            expect(r.ok, "an answer");
            if (first.ids.empty()) first = r, std::printf("  \"%s\"\n", r.text.c_str());
            else expect(r.ids == first.ids, "token for token the first load's");
            std::string low = r.text;
            std::ranges::transform(low, low.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
            expect(has(low, "red") && has(low, "blue") && has(low, "circle") && (has(low, "square") || has(low, "rectangle")),
                   "it names red, blue, circle and square");
        }
        if (load == std::string_view("first")) {
            const auto p = prepared(about_shapes, true, want_shapes, "into the cache");
            const Reply r = answer(**front, *engine, *p, true);
            const int reads = shapes.reads;
            const auto q = prepared(about_shapes, true, want_shapes, "from the cache");
            expect(shapes.reads == reads, "and no pixel was read for it");
            const Reply s = answer(**front, *engine, *q, true);
            expect(r.ok && s.ok, "two answers");
            std::printf("  note: with the conversation cache the reply is %s, sent again %s\n", r.ids == first.ids ? "the same" : "another",
                        s.ids == first.ids ? "the same" : "another");

            // the server continues a reply it has cut
            const std::span<const int32_t> begin(first.ids.data(), std::min<size_t>(first.ids.size(), 8));
            const Reply t = answer(**front, *engine, *q, false, begin);
            std::vector<int32_t> whole(begin.begin(), begin.end());
            whole.insert(whole.end(), t.ids.begin(), t.ids.end());
            expect(t.ok, "a reply continued behind its first 8 tokens");
            std::printf("  note: together it is %s\n", whole == first.ids ? "the same reply" : "another reply");

            const auto v = prepared(about_clip, true, want_clip, "a video");
            const Reply u = answer(**front, *engine, *v, true);
            expect(u.ok && !u.text.empty(), "an answer about it");
            std::printf("  \"%s\"\n", u.text.c_str());
            const std::string extras = engine->extras();
            const size_t at = extras.find("\"vision\"");
            expect(at != extras.npos && has(extras, "\"prompts\":4") && has(extras, "\"cache_hits\":1,") && has(extras, "\"cache_misses\":5"),
                   "the counts: 4 prompts, 1 hit, 5 misses");
            if (at != extras.npos) std::printf("  %s\n", extras.substr(at).c_str());
        }
        engine.reset();
        expect(gpu::held().device == held, "closing it gives all its memory back");
    }
    return 0;
}

}  // namespace

int main() {
    if (const auto d = gpu::start(); !d) return std::printf("ERROR: %s\n", d.error().message.c_str()), 1;
    const int stopped = run();
    std::printf("pictures_identity: %d checks, %d failed\nRESULT %s\n", checks, failed, stopped || failed ? "FAIL" : "PASS");
    return stopped || failed ? 1 : 0;
}
