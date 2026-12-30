// paths.h - the names of the model's files. Header-only and standard library only.
#pragma once

#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <system_error>

namespace fp4::model {

// The checkpoint's shards are model-00001-of-NNNNN.safetensors .. model-NNNNN-of-NNNNN.safetensors: 4 in NVIDIA's.
// NNNNN is read from the folder (the tests' references were made on an 11-shard copy with the same tensors); kShards
// only names the files when none is there.
inline constexpr int kShards = 4;

// NNNNN of the first model-00001-of-NNNNN.safetensors in dir; kShards when there is none.
inline int shard_count(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
#ifdef _WIN32
        const std::wstring n = it->path().filename().wstring();
#else
        // The name's bytes widened one to one: wstring() converts from UTF-8 on Linux and throws for a file name
        // that is not UTF-8. The shard names are ASCII, and no other name can match them this way.
        const std::string bytes = it->path().filename().string();
        const std::wstring n(bytes.begin(), bytes.end());
#endif
        constexpr std::wstring_view head = L"model-00001-of-", tail = L".safetensors";
        if (n.size() != head.size() + 5 + tail.size() || !n.starts_with(head) || !n.ends_with(tail)) continue;
        int k = 0;
        for (wchar_t c : n.substr(head.size(), 5)) {
            if (c < L'0' || c > L'9') { k = -1; break; }
            k = k * 10 + (c - L'0');
        }
        if (k > 0) return k;
    }
    return kShards;
}

// The first file of the checkpoint or the drafter that is not there, as a sentence; empty when all are there.
inline std::string missing_file(const std::filesystem::path& checkpoint, const std::filesystem::path& drafter) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto name = [](const fs::path& p) {
        const std::u8string s = p.u8string();
        return std::string(s.begin(), s.end());
    };
    const auto lacks = [&](const fs::path& dir, std::string_view file, const char* what) -> std::string {
        if (fs::is_regular_file(dir / file, ec)) return {};
        return std::format("the {} in {} is incomplete: {} is missing", what, name(dir), file);
    };
    for (const char* f : {"config.json", "tiktoken.model", "tokenizer_config.json"})
        if (auto s = lacks(checkpoint, f, "checkpoint"); !s.empty()) return s;
    const int n = shard_count(checkpoint);
    for (int k = 1; k <= n; ++k)
        if (auto s = lacks(checkpoint, std::format("model-{:05}-of-{:05}.safetensors", k, n), "checkpoint"); !s.empty()) return s;
    if (drafter.empty()) return {};
    for (const char* f : {"config.json", "model.safetensors"})
        if (auto s = lacks(drafter, f, "drafter"); !s.empty()) return s;
    return {};
}

}  // namespace fp4::model
