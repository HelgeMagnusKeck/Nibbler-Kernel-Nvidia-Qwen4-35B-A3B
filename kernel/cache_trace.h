// cache_trace.h - why a conversation was read again: for every request that left the cached conversation it continues, a
// line that says where and by which text. The option cache-trace names the file.
#pragma once

#include <fstream>
#include <memory>
#include <string>
#include <string_view>

#include "engine/engine_api.h"
#include "sdk/api/kernel.h"
#include "text/tokenizer.h"

namespace qwen4 {

// The line for one request, without its end. The text around the difference is the conversation's own.
std::string divergence_line(const fp4::text::Tokenizer& tokenizer, const fp4::CacheDivergence& d, uint64_t request, int slot);

class CacheTrace {
public:
    // Appends to the file. `tokenizer` must outlive the trace.
    static nibbler::Result<std::unique_ptr<CacheTrace>> open(std::string_view file, const fp4::text::Tokenizer& tokenizer);

    // From one thread, the engine's. Nothing for a request that went on where its conversation ended.
    void add(const fp4::Finish& f);

private:
    CacheTrace(std::ofstream out, const fp4::text::Tokenizer& tokenizer) : out_(std::move(out)), tokenizer_(tokenizer) {}

    std::ofstream out_;
    const fp4::text::Tokenizer& tokenizer_;
};

}  // namespace qwen4
