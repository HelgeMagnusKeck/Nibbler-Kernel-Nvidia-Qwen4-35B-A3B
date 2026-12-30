// kernel.cpp - what the server learns from this kernel file: its name and options, the GPUs it runs on, the folders it
// can load, and how to start it.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "engine/log.h"
#include "gpu/chip.h"
#include "kernel/cache_trace.h"
#include "kernel/engine.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "kernel/version.h"
#include "sdk/nvidia/device.h"

namespace qwen4 {

using namespace nibbler;

namespace {

// The library's lines to the server's log while the result lives. The long ones, which explain a start in full, only with
// QWEN4_VERBOSE=1: they are for those who measure.
std::unique_ptr<fp4::LogTo> log_to(Host* host) {
    if (!host) return nullptr;
    const char* verbose = std::getenv("QWEN4_VERBOSE");
    return std::make_unique<fp4::LogTo>(
        [host](fp4::LogLevel level, std::string_view line) {
            host->log(level == fp4::LogLevel::error     ? Host::Level::error
                      : level == fp4::LogLevel::warning ? Host::Level::warning
                                                        : Host::Level::info,
                      line);
        },
        verbose && *verbose && *verbose != '0');
}

}  // namespace

// tests/kernel asks it about GPUs that this computer does not have.
Result<> runs_on(const Device& d) {
    if (d.arch != "12.1")
        return fail("this kernel is built for compute capability 12.1 (NVIDIA N1X and GB10); {} has {}", d.name, d.arch);
    if (fp4::gpu::kSMs > 48 && d.units < fp4::gpu::kSMs)
        return fail("this kernel is built for {} SMs; {} has {}", fp4::gpu::kSMs, d.name, d.units);
    return {};
}

namespace {

Result<Model> probe(std::string_view folder) {
    const std::filesystem::path path = std::filesystem::path(std::u8string(folder.begin(), folder.end())) / "config.json";
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("{} has no config.json", folder);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    json::Document doc;
    if (!doc.parse(text)) return fail("config.json is not JSON: {}", json::message(doc.error().code));
    const json::Value& root = doc.root();
    const json::Value& model = root["text_config"];
    if (root["model_type"].as_string() != "qwen4_moe")
        return fail("the model is a '{}', not a 'qwen4_moe'", root["model_type"].as_string());
    if (model["num_hidden_layers"].as_int64() != fp4::kRouteLayers || model["hidden_size"].as_int64() != 2048 ||
        model["num_experts"].as_int64() != fp4::kRouteExperts)
        return fail("this kernel runs Qwen4-35B-A3B; the model has another size");
    if (root["quantization_config"].is_null())
        return fail("this kernel needs the model in NVFP4; the folder has it unquantized");
    return Model{"qwen4-35b-a3b", static_cast<int32_t>(model["max_position_embeddings"].as_int64())};
}

Result<std::unique_ptr<Front>> front(const Start& start) {
    const auto model = probe(start.folder);
    if (!model) return std::unexpected(model.error());
    auto f = QwenFront::open(start, model->max_context);
    if (!f) return std::unexpected(f.error());
    return std::move(*f);
}

Result<Need> plan(const Start& start) {
    const auto log = log_to(start.host);
    const auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    const auto v = vision_settings(*start.options);
    if (!v) return std::unexpected(v.error());
    const fp4::Engine::Plan p = fp4::Engine::plan(*s, static_cast<double>(v->device_bytes()), start.freed);
    // It is about the driver or the memory there is now, not about the options.
    if (!p.ok) return fail(Fault::busy, "{}", p.error);
    Need n;
    n.device_fixed = static_cast<uint64_t>(p.device);
    n.pool_want = static_cast<uint64_t>(p.pool);
    n.pool_min = std::min<uint64_t>(n.pool_want, 1ull << 30);
    n.pool_per_token = p.pool_tokens > 0 ? static_cast<uint64_t>(p.pool / p.pool_tokens) : 0;
    n.pinned = static_cast<uint64_t>(p.pinned);
    n.context = p.context, n.slots = p.slots;
    n.abilities = kAbilities;
    n.abilities.pictures = n.abilities.videos = v->on;
    n.detail = p.json;
    return n;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    const auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    const auto v = vision_settings(*start.options);
    if (!v) return std::unexpected(v.error());
    auto log = log_to(start.host);
    std::unique_ptr<CacheTrace> trace;
    if (const std::string_view file = start.options->text("cache-trace"); !file.empty()) {
        auto t = CacheTrace::open(file, static_cast<const QwenFront&>(*start.front).tokenizer());
        if (!t) return std::unexpected(t.error());
        trace = std::move(*t);
    }
    // The tower first: the engine sizes the conversations' memory by what is left.
    std::unique_ptr<Vision> vision;
    if (v->on) {
        auto encoder = open_encoder(s->model_dir, *v);
        if (!encoder)
            return fail(encoder.error().fault, "the vision tower did not start: {} (--no-vision starts without it, for text only)",
                        encoder.error().message);
        vision = std::make_unique<Vision>(std::move(*encoder), start.turns);
        fp4::log_info("vision tower: {}", vision->description());
    }
    return open_engine(*s, *start.front, std::move(vision), std::move(trace), std::move(log));
}

const Kernel kernel = {
    .name = "qwen4",
    .version = kVersion,
    .commit = kCommit,
    .options = options(),
    .gpu = &fp4::gpu::kNvidia,
    .runs_on = runs_on,
    .probe = probe,
    .front = front,
    .plan = plan,
    .open = open,
};

}  // namespace
}  // namespace qwen4

NIBBLER_KERNEL(qwen4::kernel)
