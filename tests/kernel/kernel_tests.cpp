// kernel_tests.cpp - the part of the kernel that faces the server: which GPUs and folders it accepts and what it says
// about the others, the options, prompts with a forced tool call, replies as the server's events, where the library's
// lines go, and the trace of conversations that were read again.
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <thread>

#include "engine/log.h"
#include "kernel/cache_trace.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "tests/devdirs.h"

using namespace nibbler;
using namespace qwen4;

extern "C" const NibKernel* nibbler_kernel(void);
namespace qwen4 {
Result<> runs_on(const Device& d);
}

namespace {

int g_checks = 0, g_failed = 0;
void check(bool ok, std::string_view what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
}
bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

NibStr str(std::string_view s) { return {s.data(), s.size()}; }
NibError into(std::string& s) {
    return {&s, [](void* to, int32_t, NibStr why) { static_cast<std::string*>(to)->assign(why.data, why.size); }};
}

void gpus() {
    const auto runs = [](int major, int minor, int sms, std::string& why) {
        const auto r = qwen4::runs_on({.arch = std::format("{}.{}", major, minor), .name = "the GPU", .units = sms});
        why = r ? "" : r.error().message;
        return r.has_value();
    };
    std::string why;
    check(runs(12, 1, 48, why), "runs on N1X and GB10");
    check(!runs(12, 0, 170, why) && has(why, "12.1") && has(why, "the GPU has 12.0"), "refuses a desktop Blackwell: " + why);
    check(!runs(8, 9, 36, why) && has(why, "8.9"), "refuses an RTX 40 card");
}

void folders(const std::string& model) {
    const auto probe = [](std::string_view folder, NibModel& m, std::string& why) {
        why.clear();
        m = {.size = sizeof m};
        return nibbler_kernel()->probe(str(folder), &m, into(why)) != 0;
    };
    NibModel m;
    std::string why;
    check(probe(model, m, why) && m.max_context == 1048576, "knows its model: " + why);
    const auto folder = std::filesystem::temp_directory_path() / "qwen4-kernel-tests";
    std::filesystem::create_directories(folder);
    const auto other = [&](const char* config) {
        std::ofstream(folder / "config.json") << config;
        return probe(folder.string(), m, why);
    };
    check(!other(R"({"model_type":"llama"})") && has(why, "'llama'"), "refuses another model: " + why);
    check(!other(R"({"model_type":"qwen4_moe","text_config":{"num_hidden_layers":60}})") && has(why, "size"),
          "refuses another size: " + why);
    check(!other(R"({"model_type":"qwen4_moe","text_config":{"num_hidden_layers":40,"hidden_size":2048,"num_experts":256}})") &&
              has(why, "NVFP4"), "refuses the unquantized model: " + why);
    check(!other("{"), "refuses a broken config.json");
    std::filesystem::remove_all(folder);
    check(!probe(folder.string(), m, why) && has(why, "config.json"), "refuses a folder without config.json");
}

void option_table(const std::string& model) {
    const std::string drafter = fp4::model::dev_drafter_dir();
    const auto make = [&](std::initializer_list<std::pair<const char*, const char*>> set, uint64_t pool = 0) {
        Options o(options());
        if (const auto r = o.set("drafter", drafter); !r) check(false, r.error().message);
        for (const auto& [name, value] : set)
            if (const auto r = o.set(name, value); !r) check(false, r.error().message);
        Start s;
        s.folder = model, s.options = &o, s.pool = pool;
        return settings(s);
    };
    const auto d = make({});
    check(d.has_value(), "the defaults make a start");
    if (!d) return std::printf("%s\n", d.error().message.c_str()), void();
    check(d->max_context == 524288 && d->slots == 8 && d->kv8 == 1 && d->kv_gib == 0 && d->w4 && !d->ultra, "the defaults");
    check(d->copy_wide == -1 && d->snapshots == -1 && d->snap_stride == -1 && d->qsa_key16 == -1 && d->prompt_mz16 == -1 &&
              d->prompt_kvshare == -1 && d->prompt_ysum == -1 && d->prompt_wht == -1 && d->joint_k8 == -1 && d->prompt_k8_min == -1 &&
              d->prompt_chunk == 0,
          "what is not set is the engine's to choose");
    check(d->ngram_bits == 8 && !d->ngram_ssd && d->kv_disk_dir.empty(), "tables as stored, nothing on the disk");
    const Options untouched(options());
    const auto v = vision_settings(untouched);
    check(v && v->on && v->max_pixels == 4194304 && v->cache_rows == 131072 && v->patch_rows() == 16384 &&
              v->device_bytes() > (3ull << 29), "pictures are on, up to 2048 x 2048, with 512 MiB for the cache");
    const auto e = make({{"copy-wide", "off"}, {"qsa-key16", "off"}, {"prompt-ysum", "off"}, {"kv8", "off"}, {"w4", "off"},
                         {"snapshots", "0"}}, 3ull << 30);
    check(e && e->copy_wide == 0 && e->qsa_key16 == 0 && e->prompt_ysum == 0 && e->kv8 == 0 && !e->w4 && e->w4_file.empty() &&
              e->snapshots == 0 && e->kv_gib == 3,
          "what is set arrives, and the server's grant is the pool");
    const auto wide = make({{"copy-wide", "64"}}), wider = make({{"copy-wide", "128"}});
    check(wide && wider && wide->copy_wide == 64 && wider->copy_wide == 128, "wide copy rounds of 64 and 128 rows");
    // Ultra's parts: none without it, all with it, and each can be left out.
    const auto parts = [](const Result<fp4::Settings>& s) {
        return !s ? -1 : s->ultra_accept + 2 * s->ultra_accept_sampled + 4 * s->gdn16 + 8 * s->prompt_k4x1;
    };
    check(parts(d) == 0 && parts(make({{"ultra", "on"}})) == 15, "ultra turns on its parts");
    check(parts(make({{"gdn16", "on"}, {"prompt-k4x1", "on"}, {"ultra-accept", "on"}})) == 0, "without ultra they do nothing");
    check(parts(make({{"ultra", "on"}, {"ultra-accept", "off"}})) == 14 &&
              parts(make({{"ultra", "on"}, {"ultra-accept-sampled", "off"}})) == 13 &&
              parts(make({{"ultra", "on"}, {"gdn16", "off"}})) == 11 && parts(make({{"ultra", "on"}, {"prompt-k4x1", "off"}})) == 7,
          "each part can be left out");
    int in_ultra = 0;
    for (const Option& o : options()) {
        in_ultra += o.section == "ultra";
        bool flag = o.section.empty();
        for (const Option& of : options()) flag |= of.name == o.section && of.kind == OptionKind::flag;
        check(flag, std::format("the section of {} is a flag", o.name));
    }
    check(in_ultra == 4, "ultra is a section of four parts");
    const auto refused = [&](std::initializer_list<std::pair<const char*, const char*>> set, std::string_view says) {
        const auto r = make(set);
        check(!r && has(r.error().message, says), says);
    };
    refused({{"slots", "33"}}, "slots is 33");
    refused({{"context", "2000000"}}, "context");
    refused({{"ngram-ssd", "on"}, {"ngram-bits", "4"}}, "ngram-ssd");
    refused({{"drafter", "no such folder"}}, "no such folder");
}

struct Text {
    std::string reasoning, content, calls;   // a call as name(arguments), "..." behind an unfinished one
    int events = 0;
};
Text read(const QwenFront& f, const Prompt& p, std::string_view reply, bool end) {
    Text t;
    std::string streamed;
    const auto parser = f.parser(p);
    std::vector<Event> events;
    std::vector<int32_t> ids;
    f.encode(reply, true, ids);
    if (end) ids.push_back(kEndOfTurn);
    const auto take = [&] {
        for (const Event& e : events) {
            ++t.events;
            switch (e.kind) {
            case EventKind::reasoning: t.reasoning += e.text; break;
            case EventKind::content: t.content += e.text; break;
            case EventKind::tool_start: t.calls += e.name, streamed.clear(); break;
            case EventKind::tool_args: streamed += e.text; break;
            case EventKind::tool_end:
                t.calls += "(" + streamed + ")" + (e.complete ? "" : "...");
                check(!e.name.empty() && !e.text.empty(), "a call's end repeats its name and arguments");
                break;
            }
        }
        events.clear();
    };
    bool over = false;
    for (const int32_t id : ids) {
        over = parser->push(id, events);
        take();
    }
    check(over == end, "the end token ends the reply, and nothing else");
    if (!over) parser->finish(events), take();
    return t;
}

constexpr std::string_view kTools =
    R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},)"
    R"({"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{}}}}])";

void prompts(const QwenFront& f) {
    const auto chat = [&](std::string_view more) {
        std::string r = R"({"messages":[{"role":"user","content":"Hello"}])";
        if (!more.empty()) r += "," + std::string(more);
        return f.chat(r + "}", {});
    };
    const auto of = [](const Result<std::unique_ptr<Prompt>>& p) -> const QwenPrompt& {
        return static_cast<const QwenPrompt&>(**p);
    };
    const auto plain = chat({});
    check(plain && (*plain)->thinking && (*plain)->effort == "high" && (*plain)->after_thinking.empty() &&
              !of(plain).rendered.segments.empty(), "a plain request thinks");
    if (!plain) return;
    const Text t = read(f, **plain, "I greet.</think>\n\nHello! \xF0\x9F\x98\x80", true);
    check(has(t.reasoning, "I greet.") && has(t.content, "Hello! \xF0\x9F\x98\x80") && t.calls.empty(), "thinking, then the answer");

    const auto quiet = chat(R"("reasoning_effort":"off")");
    check(quiet && !(*quiet)->thinking && (*quiet)->effort == "off", "effort off does not think");

    const std::string named = R"("tool_choice":{"type":"function","function":{"name":"read_file"}},)" + std::string(kTools);
    const auto now = chat(R"("reasoning_effort":"off",)" + named);
    check(now && !of(now).opening.empty() && (*now)->ids.size() > of(now).opening.size() &&
              std::ranges::equal((*now)->ids.last(of(now).opening.size()), of(now).opening) && !of(now).names,
          "a named call without thinking opens at the end of the prompt");
    if (now) {
        const Text c = read(f, **now, "<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>", true);
        check(c.calls == R"(read_file({"path":"a.txt"}))" && c.content.empty(), "and the reply has the whole call: " + c.calls);
        const Text cut = read(f, **now, "<parameter=path>\na.t", false);
        check(cut.calls.starts_with("read_file(") && cut.calls.ends_with("..."), "a reply cut inside its call says so");
    }
    const auto later = chat(named);
    check(later && (*later)->thinking && std::ranges::equal((*later)->after_thinking, of(later).opening) &&
              !of(later).opening.empty(), "with thinking the opening comes after it");
    const auto any = chat(R"("tool_choice":"required",)" + std::string(kTools));
    check(any && of(any).names && of(any).names->names().size() == 2, "a required call among several is held to their names");
    if (plain) {
        const auto free = chat(kTools);
        const Text c = free ? read(f, **free, "Hm.</think>\n\n<tool_call>\n<function=list_files>\n</function>\n</tool_call>", true)
                            : Text{};
        check(c.calls == "list_files({})", "a call the model makes by itself: " + c.calls);
    }

    const auto edit = chat(R"("prediction":{"type":"content","content":"int main() {}"})");
    check(edit && !of(edit).prediction.empty(), "the client's prediction is kept for the drafts");
    const auto numbered = f.chat(R"({"messages":[{"role":"user","content":"1\tint a;\n2\tint b;\n3\tint c;\nMake a diff."}]})", {});
    check(numbered && !of(numbered).unnumbered.empty() && !of(numbered).views.empty(), "so are other forms of the prompt");
    const auto listing = f.prompt("1\tint a;\n2\tint b;\n3\tint c;\n", false);
    check(listing && !of(listing).unnumbered.empty(), "also of a prompt that is no chat");

    check(!f.chat("{", {}) && !f.chat(R"({"messages":[{"role":"nobody","content":"x"}]})", {}), "broken requests are refused");
    const auto picture = f.chat(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}]})", {});
    check(!picture && has(picture.error().message, "image 1 of the request"), "a picture the server did not take in is refused");
    const auto shown = f.chat(R"({"messages":[{"role":"user","content":"Hello"}]})", {.open_reply = false, .want_text = true});
    check(shown && !(*shown)->thinking && has((*shown)->text, "Hello"), "a prompt as text, without the opening of a reply");

    const auto raw = f.prompt("<|im_start|>x", true);
    const auto literal = f.prompt("<|im_start|>x", false);
    check(raw && literal && (*raw)->ids.size() == 2 && (*literal)->ids.size() > 2, "control tokens as tokens or as text");
    check(!f.prompt("", true) && !f.prompt("<|image_pad|>", true), "empty prompts and picture tokens are refused");
    const int32_t good[] = {1, 2, 3}, bad[] = {1, 248320};
    check(f.prompt(good) && !f.prompt(bad), "token ids are checked");
    check(f.special(kEndOfTurn) && !f.special(5) && f.token_bytes(kEndOfTurn) == "<|im_end|>", "control tokens have names");

    // the front serves many connections at once
    std::vector<std::thread> threads;
    std::vector<int> same(8);
    for (int& s : same)
        threads.emplace_back([&] {
            const auto p = chat(R"("tool_choice":"required",)" + std::string(kTools));
            s = p && std::ranges::equal((*p)->ids, (*any)->ids);
        });
    for (auto& th : threads) th.join();
    check(std::ranges::count(same, 1) == 8, "eight threads get the same prompt");
}

// The lines without a LogTo go to stderr, which nobody here reads; with one, nothing does.
void logging() {
    using fp4::LogLevel;
    std::vector<std::string> outer, inner;
    const auto into_list = [](std::vector<std::string>& to) {
        return [&to](LogLevel l, std::string_view line) { to.push_back(std::to_string(static_cast<int>(l)) + std::string(line)); };
    };
    {
        const fp4::LogTo a(into_list(outer), false);
        fp4::log_info("{} GiB", 3);
        fp4::log_detail("a table\n");
        {
            const fp4::LogTo b(into_list(inner), true);
            fp4::log_warning("careful");
            fp4::log_detail("one\n\ntwo\nthree");
        }
        fp4::log_error("over");
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([] { for (int i = 0; i < 100; ++i) fp4::log_info("line"); });
        for (auto& t : threads) t.join();
    }
    check(outer.size() == 402 && outer[0] == "03 GiB" && outer[1] == "2over", "whole lines with their level, no details");
    check(inner == std::vector<std::string>{"1careful", "0one", "0", "0two", "0three"},
          "the newest gets the lines, details cut into lines");
}

void cache_trace(const QwenFront& f) {
    const auto ids = [&](std::string_view text) {
        std::vector<int32_t> v;
        f.encode(text, true, v);
        return v;
    };
    const std::string question = "<|im_start|>user\nName a colour.<|im_end|>\n<|im_start|>assistant\n";
    const std::string next = "<|im_end|>\n<|im_start|>user\nAnd another one.<|im_end|>\n<|im_start|>assistant\n";
    const auto prompt = ids(question), had = ids(question + "Sure:\t\"dark green\" is a colour that many people like.");
    const auto changed = ids(question + "Sure:\t\"dark blue\" is a colour that many people like." + next);
    const auto same = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        return static_cast<int32_t>(std::ranges::mismatch(a, b).in1 - a.begin());
    };
    fp4::Finish finish;
    finish.request = 7, finish.slot = 2;
    finish.divergence = fp4::cache_divergence(had, static_cast<int32_t>(prompt.size()), changed, same(had, changed));
    const std::string line = divergence_line(f.tokenizer(), finish.divergence, 7, 2);
    check(has(line, "request 7 (slot 2)") && has(line, "in its last reply") && has(line, "cached \" green") && has(line, "new \" blue") &&
              has(line, "\\\"dark|") && !has(line, "\n"), "the trace shows both texts: " + line);

    const auto file = std::filesystem::temp_directory_path() / u8"qwen4 kernel_tests \u00e4.txt";
    const std::u8string name = file.u8string();
    const std::string path(name.begin(), name.end());
    std::filesystem::remove(file);
    for (int k = 0; k < 2; ++k) {
        const auto trace = CacheTrace::open(path, f.tokenizer());
        check(trace.has_value(), "the trace's file opens");
        if (!trace) return;
        (*trace)->add(finish);
        (*trace)->add(fp4::Finish{});
    }
    std::ifstream in(file, std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    in.close();
    check(text == line + "\n" + line + "\n", "a line per changed conversation, added to what the file has");
    std::filesystem::remove(file);
    const auto bad = CacheTrace::open(path + "/no/such/folder", f.tokenizer());
    check(!bad && has(bad.error().message, "cache-trace"), "a file that cannot be written is an error");
}

// What becomes of a call to a function the request does not offer
void strange_calls(const QwenFront& f, const std::string& model) {
    constexpr std::string_view kStrange = "<tool_call>\n<function=terminal>\n</function>\n</tool_call>";
    constexpr std::string_view kThought = "<tool_call>\n<function=I should list the folder first>\n</function>\n</tool_call>";
    Options as_text(qwen4::options());
    check(as_text.set("unknown-calls-as-text", "on").has_value(), "the option for calls as text");
    const auto texts = QwenFront::open({.folder = model, .options = &as_text}, 1048576);
    if (!texts) return check(false, texts.error().message);
    const auto reply = [&](const QwenFront& front, std::string_view more, std::string_view written) {
        const auto p = front.chat(R"({"messages":[{"role":"user","content":"List the folder."}],"reasoning_effort":"off")" +
                                  (more.empty() ? std::string() : "," + std::string(more)) + "}", {});
        if (p) return read(front, **p, written, true);
        check(false, p.error().message);
        return Text{};
    };
    const auto is_call = [](const Text& t) { return t.calls == "terminal({})" && t.content.empty(); };
    const auto is_text = [](const Text& t, std::string_view s) { return t.calls.empty() && t.content == s; };
    check(is_call(reply(f, kTools, kStrange)), "a call to a function that is not offered is a call");
    check(is_text(reply(**texts, kTools, kStrange), kStrange), "with unknown-calls-as-text it is text");
    check(is_text(reply(f, {}, kStrange), kStrange), "without tools it is text");
    check(is_text(reply(f, R"("tool_choice":"none",)" + std::string(kTools), kStrange), kStrange), "with tool_choice none too");
    check(is_text(reply(f, kTools, kThought), kThought), "what is no function name is text");
    // a call inside the thinking of a request that forces its call
    const auto p = f.chat(R"({"messages":[{"role":"user","content":"x"}],"tool_choice":{"type":"function","function":{"name":"read_file"}},)" +
                          std::string(kTools) + "}", {});
    if (!p) return check(false, p.error().message);
    const Text t = read(f, **p, "<tool_call>\n<function=list_files>\n</function>\n</tool_call> no.</think>\n\n<tool_call>\n<function=read_file>\n"
                                "<parameter=path>\na\n</parameter>\n</function>\n</tool_call>", true);
    check(t.calls == R"(read_file({"path":"a"}))" && has(t.reasoning, "<function=list_files>"), "a call in the thinking of a forced one is thinking: " + t.calls);
}

}  // namespace

int main() {
    const std::string model = fp4::model::dev_model_dir();
    gpus();
    folders(model);
    option_table(model);
    const Options options(qwen4::options());
    const auto front = QwenFront::open({.folder = model, .options = &options}, 1048576);
    check(front.has_value(), "the front opens");
    logging();
    if (front) prompts(**front), cache_trace(**front), strange_calls(**front, model);
    else std::printf("%s\n", front.error().message.c_str());
    std::printf("kernel_tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
