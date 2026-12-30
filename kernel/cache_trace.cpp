// cache_trace.cpp - the lines of the option cache-trace (cache_trace.h).
#include "kernel/cache_trace.h"

#include <filesystem>
#include <format>
#include <span>

namespace qwen4 {

using namespace nibbler;

namespace {

// ids as text for a part of a line: controls, quotes and backslashes escaped, a picture's cells as <media>. At most
// `max` bytes, cut at a character's start; `tail` keeps the end.
std::string snippet(const fp4::text::Tokenizer& tokenizer, std::span<const int32_t> ids, size_t max, bool tail) {
    std::string raw;
    for (size_t i = 0; i < ids.size();) {   // text ids decoded in runs: a character split over ids stays whole
        size_t j = i;
        while (j < ids.size() && ids[j] >= 0 && ids[j] < tokenizer.vocab_size()) ++j;
        if (j > i) tokenizer.decode(ids.subspan(i, j - i), raw);
        if (j < ids.size()) raw += "<media>", ++j;
        i = j;
    }
    if (raw.size() > max) {
        size_t cut = tail ? raw.size() - max : max;
        while (cut > 0 && cut < raw.size() && (static_cast<unsigned char>(raw[cut]) & 0xC0) == 0x80) tail ? ++cut : --cut;
        raw = tail ? raw.substr(cut) : raw.substr(0, cut);
    }
    std::string out;
    for (const char c : raw) {
        switch (c) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) out += std::format("\\x{:02x}", static_cast<unsigned char>(c));
            else out += c;
        }
    }
    return out;
}

}  // namespace

std::string divergence_line(const fp4::text::Tokenizer& tokenizer, const fp4::CacheDivergence& d, uint64_t request, int slot) {
    const std::span<const int32_t> cached(d.cached.data(), static_cast<size_t>(d.cached_n));
    const std::span<const int32_t> fresh(d.fresh.data(), static_cast<size_t>(d.fresh_n));
    const size_t was = std::min(static_cast<size_t>(d.before_n), cached.size());
    const size_t now = std::min(static_cast<size_t>(d.before_n), fresh.size());
    return std::format(
        "request {} (slot {}): the conversation has {} tokens, the prompt differs at {} ({}, its own prompt had {}), reading "
        "starts at {}, the conversation's text ends at {}: {} tokens read again; at \"{}|\": cached \"{}\", new \"{}\" (ids {} / {})",
        request, slot, d.ideal, d.at, d.at >= d.prompt ? "in its last reply" : "in the history", d.prompt, d.resume, d.end, d.lost,
        snippet(tokenizer, cached.first(was), 24, true), snippet(tokenizer, cached.subspan(was), 40, false),
        snippet(tokenizer, fresh.subspan(now), 40, false), was < cached.size() ? cached[was] : -1,
        now < fresh.size() ? fresh[now] : -1);
}

Result<std::unique_ptr<CacheTrace>> CacheTrace::open(std::string_view file, const fp4::text::Tokenizer& tokenizer) {
    std::ofstream out(std::filesystem::path(std::u8string(file.begin(), file.end())), std::ios::binary | std::ios::app);
    if (!out) return fail("cache-trace: {} cannot be written", file);
    return std::unique_ptr<CacheTrace>(new CacheTrace(std::move(out), tokenizer));
}

void CacheTrace::add(const fp4::Finish& f) {
    if (f.divergence.ideal < 0) return;
    out_ << divergence_line(tokenizer_, f.divergence, f.request, f.slot) << '\n' << std::flush;
}

}  // namespace qwen4
