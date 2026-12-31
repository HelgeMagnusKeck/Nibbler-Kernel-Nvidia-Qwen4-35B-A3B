// settings.cpp - this kernel's options and the settings made from them (settings.h).
#include "kernel/settings.h"

#include <filesystem>

#include "kernel/version.h"
#include "media/media.h"
#include "model/paths.h"
#include "vision/tower.h"

namespace qwen4 {

using namespace nibbler;

namespace {

namespace fs = std::filesystem;

constexpr OptionKind kFlag = OptionKind::flag, kInt = OptionKind::integer, kReal = OptionKind::real;

// An option without a default leaves the choice to the engine; its help says what that is.
constexpr Option kOptions[] = {
    Option{"context", "context", "tokens one conversation may have, prompt and reply together", kInt, "524288"}
        .titled("Context length"),
    Option{"slots", "slots", "requests that run at the same time, 1 to 32", kInt, "8"}.titled("Requests at once"),
    Option{"drafter", "drafter", "the DFlash 2 drafter's folder (dflash2, beside the model's folder)", OptionKind::path}
        .titled("Drafter"),
    Option{"w4", "w4", "the dense layers in 4 bits, from the side file: faster replies and long prompts", kFlag, "on"}
        .titled("Dense layers in 4 bits"),
    Option{"w4-file", "w4File", "that side file (w4/dense-nvfp4.safetensors, beside the model's folder)", OptionKind::path}
        .titled("File of the 4-bit layers"),

    Option{"kv-gib", "kvGib", "GiB of GPU memory for the conversations (what is free, at most 16)", kReal}
        .titled("Memory for conversations (GiB)"),
    Option{"kv8", "kv8",
           "keep the conversations in 8 bits: 1.82 times as many tokens fit, long prompts are read faster", kFlag,
           "on"}.titled("Conversations in 8 bits"),
    Option{"kv-on-demand", "kvOnDemand", "take the conversations' GPU memory only when they need it", kFlag, "off"}
        .titled("Conversation memory on demand"),
    Option{"snapshots", "snapshots",
           "points a conversation can go on from, 74 MiB of RAM each (by the slots and the free RAM)", kInt}
        .titled("Resume points"),
    Option{"snap-stride", "snapStride", "such a point every this many tokens of a long prompt; 0: none (8192)", kInt}
        .titled("Tokens between resume points"),
    Option{"host-cache-gib", "hostCacheGib", "GiB of RAM for conversations that no longer fit in the GPU's memory",
           kReal, "0"}
        .titled("RAM for conversations (GiB)"),
    Option{"kv-disk-gib", "kvDiskGib", "GiB on the disk for conversations that outlive the server", kReal, "0"}
        .titled("Disk for conversations (GiB)"),
    Option{"cache-trace", "cacheTrace",
           "a file that gets a line, with some of the conversation's text, whenever a conversation is "
           "read again because the client sent it back changed", OptionKind::path}.titled("Log of changed conversations"),

    Option{"prompt-chunk", "promptChunk", "tokens of a prompt read in one go (8192); 16384 needs 1.2 GB more", kInt}
        .titled("Tokens read in one go"),
    Option{"prompt-k8-min", "promptK8Min", "prompts from this length on are read in 8 bits (0: all); 4096 reads shorter "
           "ones in the form replies are written in, at about half the speed", kInt}
        .titled("Shortest prompt read in 8 bits"),
    Option{"joint-k8", "jointK8", "those prompts are read together when they are short (on unless prompt-k8-min is above 2047; "
           "off with tables-gpu)", kFlag, {}, {}, true}
        .titled("Short prompts in 8 bits read together"),
    Option{"prompt-kvshare", "promptKvshare", "long prompts: neighbouring tokens load their attention cells together (on)",
           kFlag, {}, {}, true}
        .titled("Attention cells loaded together for prompts"),
    Option{"prompt-mz16", "promptMz16", "long prompts: the inputs of both attentions in 16 bits (on; off with prompt-k4x1)",
           kFlag, {}, {}, true}
        .titled("Linear attention inputs in 16 bits for prompts"),
    Option{"prompt-ysum", "promptYsum", "long prompts: the experts' outputs are added up in the GPU's cache (on)", kFlag, {}, {},
           true}
        .titled("Experts added up in the cache for prompts"),
    Option{"prompt-wht", "promptWht", "long prompts: dense products in 8 bits with one scale per token (on)", kFlag, {}, {},
           true}
        .titled("One scale per token in 8-bit products for prompts"),
    Option{"prompt-slice-ms", "promptSliceMs",
           "milliseconds a prompt may be read between two rounds of other requests; 0: one step",
           kReal, "0"}.titled("Reading beside other replies (ms)"),
    Option{"agent-slice-ms", "agentSliceMs", "the same while nobody watches the other replies; 600 suits coding agents",
           kReal, "0"}
        .titled("The same for agents (ms)"),

    Option{"copy-wide", "copyWide",
           "rewrites and edits: tokens checked at once while a reply copies from the prompt (128; off with tables-gpu)",
           OptionKind::choice, {}, "128|64|off"}
        .titled("Wide copy rounds"),
    Option{"copy-corpus", "copyCorpusMib",
           "MiB of earlier requests' text to draft from; users can tell by the speed what others "
           "wrote", kInt, "0"}.titled("Drafts from earlier requests (MiB)"),
    Option{"qsa-key16", "qsaKey16", "a smaller copy of the attention's index: faster long conversations (on; off with tables-gpu)",
           kFlag}
        .titled("Smaller attention index"),

    Option{"vision", "vision", "read pictures and videos; without it the model takes 1.6 GiB less", kFlag, "on"}
        .titled("Pictures and videos"),
    Option{"image-max-pixels", "imageMaxPixels",
           "larger pictures are made smaller: 65536 to 4194304 (2048 x 2048, 4096 tokens)", kInt,
           "4194304"}.titled("Largest picture (pixels)"),
    Option{"image-cache-mib", "imageCacheMib", "MiB of GPU memory for pictures already read, 4 KiB per token", kInt, "512"}
        .titled("Memory for pictures (MiB)"),

    Option{"unknown-calls-as-text", "unknownCallsAsText",
           "a call to a function the request does not offer is part of the answer's "
           "text", kFlag, "off"}.titled("Unknown calls as text"),

    Option{"tables-gpu", "tablesGpu", "the 20 GiB of lookup tables in the GPU's memory instead of pinned RAM", kFlag, "off"}
        .titled("Lookup tables on the GPU"),
    Option{"ngram-ssd", "ngramSsd", "leave the 19 GiB n-gram table on the disk", kFlag, "off"}
        .titled("N-gram table on the disk"),
    Option{"ngram-cache-mib", "ngramCacheMib", "with ngram-ssd: MiB of RAM to cache it", kInt, "1024"}
        .titled("RAM for that table (MiB)"),
    Option{"ngram-bits", "ngramBits", "the n-gram table's precision; 5 and 4 save 6.6 and 8.3 GiB of RAM",
           OptionKind::choice, "8",
           "8|5|4", true}.titled("N-gram table precision (bits)"),

    Option{"head3", "head3", "a smaller first pass over the vocabulary: slightly faster", kFlag, "off", {}, true}
        .titled("Smaller first vocabulary pass"),
    // Ultra mode's parts: each by itself, and only with it.
    Option{"ultra", "ultra", "speed before exactness: replies can differ from the model's own, and small slips are possible",
           kFlag, "off", {}, true}
        .titled("Ultra mode"),
    Option{"ultra-accept", "ultraAccept", "a draft that is nearly the model's best token is kept", kFlag, "on", {}, true}
        .titled("Keep likely drafts")
        .under("ultra"),
    Option{"ultra-accept-sampled", "ultraAcceptSampled", "the same for replies with a temperature", kFlag, "on", {}, true}
        .titled("Keep likely drafts with a temperature")
        .under("ultra"),
    Option{"gdn16", "gdn16", "the linear attention's state in 16 bits: faster with several requests, 31 MB less for each",
           kFlag, "on", {}, true}
        .titled("Linear attention state in 16 bits")
        .under("ultra"),
    Option{"prompt-k4x1", "promptK4x1", "long prompts are read faster, with coarser inputs for the experts", kFlag, "on", {}, true}
        .titled("Coarser expert inputs for prompts")
        .under("ultra"),
};

fs::path path_of(std::string_view s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string text_of(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

Result<> between(std::string_view name, double v, double low, double high) {
    if (v >= low && v <= high) return {};
    return fail("{} is {}: {} to {} are possible", name, v, low, high);
}

}  // namespace

std::span<const Option> options() { return kOptions; }

int64_t VisionSettings::patch_rows() const {   // at least a video's largest group
    return std::max<int64_t>(max_pixels / (fp4::media::kPatch * fp4::media::kPatch), 4096);
}

uint64_t VisionSettings::device_bytes() const {
    if (!on) return 0;
    const fp4::vision::MemoryUse tower = fp4::vision::Tower::need(static_cast<int>(patch_rows()));
    return tower.weights + tower.workspace + static_cast<uint64_t>(cache_rows) * kRowWidth * 2;
}

Result<VisionSettings> vision_settings(const Options& o) {
    VisionSettings v;
    v.on = o.flag("vision");
    v.max_pixels = o.integer("image-max-pixels");
    NIBBLER_TRY(between("image-max-pixels", static_cast<double>(v.max_pixels), fp4::media::kImageMinPixels, 4'194'304));
    const int64_t mib = o.integer("image-cache-mib");
    NIBBLER_TRY(between("image-cache-mib", static_cast<double>(mib), 16, 65536));
    v.cache_rows = (mib << 20) / (kRowWidth * 2);
    return v;
}

Result<fp4::Settings> settings(const Start& start) {
    const Options& o = *start.options;
    // -1 leaves an option to the engine.
    const auto number = [&](std::string_view name) {
        return o.is_set(name) ? static_cast<int32_t>(std::clamp<int64_t>(o.integer(name), 0, INT32_MAX)) : -1;
    };
    const auto choice = [&](std::string_view name) { return o.is_set(name) ? int32_t{o.flag(name)} : -1; };

    NIBBLER_TRY(between("context", static_cast<double>(o.integer("context")), 256, 1048576));
    NIBBLER_TRY(between("slots", static_cast<double>(o.integer("slots")), 1, 32));
    NIBBLER_TRY(between("ngram-cache-mib", static_cast<double>(o.integer("ngram-cache-mib")), 64, 65536));
    NIBBLER_TRY(between("copy-corpus", static_cast<double>(o.integer("copy-corpus")), 0, 4096));
    NIBBLER_TRY(between("kv-disk-gib", o.real("kv-disk-gib"), 0, 65536));
    NIBBLER_TRY(between("prompt-slice-ms", o.real("prompt-slice-ms"), 0, 60000));
    NIBBLER_TRY(between("agent-slice-ms", o.real("agent-slice-ms"), 0, 60000));

    fp4::Settings s;
    s.turns = start.turns;
    const fs::path folder = path_of(start.folder);
    fs::path beside = folder.lexically_normal();
    if (!beside.has_filename()) beside = beside.parent_path();   // "models/qwen/"
    beside = beside.parent_path();
    const auto file = [&](std::string_view name, const char* usual) {
        return o.text(name).empty() ? beside / usual : path_of(o.text(name));
    };
    const fs::path drafter = file("drafter", "dflash2");
    if (const std::string missing = fp4::model::missing_file(folder, drafter); !missing.empty()) return fail("{}", missing);
    s.model_dir = text_of(folder);
    s.drafter_dir = text_of(drafter);
    s.w4 = o.flag("w4");
    if (s.w4) s.w4_file = text_of(file("w4-file", "w4/dense-nvfp4.safetensors"));

    s.max_context = static_cast<int32_t>(o.integer("context"));
    s.slots = static_cast<int32_t>(o.integer("slots"));
    s.kv_gib = start.pool > 0 ? static_cast<double>(start.pool) / (1 << 30) : o.real("kv-gib");
    s.kv8 = o.flag("kv8");
    s.kv_on_demand = o.flag("kv-on-demand");
    s.snapshots = number("snapshots");
    s.snap_stride = number("snap-stride");
    s.host_cache_gib = std::max(0.0, o.real("host-cache-gib"));
    if (o.real("kv-disk-gib") > 0 && !start.store.empty()) {
        s.kv_disk_dir = start.store;
        s.kv_disk_gib = o.real("kv-disk-gib");
    }
    s.prompt_chunk = std::max(0, number("prompt-chunk"));
    s.prompt_k8_min = number("prompt-k8-min");
    s.prompt_slice_ms = o.real("prompt-slice-ms");
    s.agent_slice_ms = o.real("agent-slice-ms");
    s.copy_wide = o.is_set("copy-wide") ? o.text("copy-wide") == "128" ? 128 : o.text("copy-wide") == "64" ? 64 : 0 : -1;
    s.copy_corpus_mib = static_cast<int32_t>(o.integer("copy-corpus"));
    s.qsa_key16 = choice("qsa-key16");
    s.tables_gpu = o.flag("tables-gpu");
    s.ngram_ssd = o.flag("ngram-ssd");
    s.ngram_cache_mib = static_cast<int32_t>(o.integer("ngram-cache-mib"));
    s.ngram_bits = o.text("ngram-bits") == "5" ? 5 : o.text("ngram-bits") == "4" ? 4 : 8;
    if (s.ngram_ssd && s.ngram_bits != 8) return fail("ngram-ssd leaves the table as it is on the disk: ngram-bits must be 8");
    s.head3 = o.flag("head3");
    s.prompt_mz16 = choice("prompt-mz16");
    s.prompt_kvshare = choice("prompt-kvshare");
    s.prompt_ysum = choice("prompt-ysum");
    s.prompt_wht = choice("prompt-wht");
    s.joint_k8 = choice("joint-k8");
    s.ultra = o.flag("ultra");
    s.ultra_accept = s.ultra && o.flag("ultra-accept");
    s.ultra_accept_sampled = s.ultra && o.flag("ultra-accept-sampled");
    s.gdn16 = s.ultra && o.flag("gdn16");
    s.prompt_k4x1 = s.ultra && o.flag("prompt-k4x1");
    s.version = kVersion;
    return s;
}

}  // namespace qwen4
