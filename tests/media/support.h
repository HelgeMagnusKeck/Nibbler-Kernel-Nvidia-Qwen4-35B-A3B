// support.h - for the tests of pictures and videos: checks, the golden data (make_golden.py), and pictures and videos
// whose frames are made or stored instead of decoded.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "names.h"
#include "sdk/api/kernel.h"

namespace mediatest {

inline int checks = 0, failed = 0;
inline bool check(bool ok, std::string_view what) {
    ++checks;
    if (!ok && ++failed <= 30) std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
    return ok;
}
inline bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

inline uint64_t fnv1a(const void* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// golden.bin: "NBMG", the number of arrays, and for each [u32 name length][name][u32 type][u32 dims][i64 each][data]
struct Array {
    std::vector<int64_t> dims;
    std::vector<uint8_t> data;
    template <class T>
    std::span<const T> as() const { return {reinterpret_cast<const T*>(data.data()), data.size() / sizeof(T)}; }
};
class Golden {
public:
    bool load(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        const auto number = [&](auto& v) { return std::fread(&v, sizeof v, 1, f) == 1; };
        char magic[4];
        uint32_t n = 0;
        bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "NBMG", 4) == 0 && number(n);
        for (uint32_t i = 0; ok && i < n; ++i) {
            constexpr size_t kBytes[] = {1, 4, 4, 8, 8};   // u8, i32, f32, i64, f64
            uint32_t length = 0, type = 0, dims = 0;
            ok = number(length);
            std::string name(length, '\0');
            ok = ok && std::fread(name.data(), 1, length, f) == length && number(type) && number(dims) && type < 5;
            if (!ok) break;
            Array a;
            a.dims.resize(dims);
            size_t bytes = kBytes[type];
            for (int64_t& d : a.dims) ok = ok && number(d), bytes *= static_cast<size_t>(d);
            a.data.resize(ok ? bytes : 0);
            ok = ok && std::fread(a.data.data(), 1, bytes, f) == bytes;
            arrays_[name] = std::move(a);
        }
        std::fclose(f);
        return ok;
    }
    const Array& operator[](const std::string& name) const {
        static const Array none;
        const auto it = arrays_.find(name);
        check(it != arrays_.end(), "golden.bin has " + name);
        return it == arrays_.end() ? none : it->second;
    }

private:
    std::map<std::string, Array> arrays_;
};

// A picture or video whose frames `make` gives by their number.
class FakeMedia final : public nibbler::Media {
public:
    using Make = std::function<std::vector<uint8_t>(int64_t)>;
    FakeMedia(int w, int h, uint64_t hash, Make make) : make_(std::move(make)) { width = w, height = h, content = hash; }
    FakeMedia(int w, int h, uint64_t hash, int64_t count, double rate, Make make) : FakeMedia(w, h, hash, std::move(make)) {
        kind = nibbler::MediaKind::video, frames = count, fps = rate;
    }
    nibbler::Result<> read(std::span<const int64_t> numbers,
                           const std::function<void(std::span<const uint8_t>)>& frame) const override {
        ++reads;
        asked.assign(numbers.begin(), numbers.end());
        if (!error.empty()) return nibbler::fail("{}", error);
        for (const int64_t n : numbers)
            if (n < ends) frame(make_(n));
        return {};
    }
    mutable int reads = 0;
    mutable std::vector<int64_t> asked;   // by the last read
    std::string error;                    // what read() fails with
    int64_t ends = INT64_MAX;             // the first frame that cannot be decoded

private:
    Make make_;
};

// A pattern that depends on `seed`.
inline std::vector<uint8_t> pattern(int w, int h, uint32_t seed) {
    std::vector<uint8_t> rgb;
    rgb.reserve(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (int y = h - 1; y >= 0; --y)
        for (int x = 0; x < w; ++x) {
            const uint32_t v = (static_cast<uint32_t>(x) * 7u + static_cast<uint32_t>(y) * 13u) ^ (seed * 2654435761u);
            rgb.push_back(static_cast<uint8_t>(x * 255 / std::max(1, w - 1)));
            rgb.push_back(static_cast<uint8_t>(v >> 8));
            rgb.push_back(static_cast<uint8_t>(v));
        }
    return rgb;
}
inline FakeMedia pattern_media(int w, int h, uint32_t seed, uint64_t hash) {
    return {w, h, hash, [=](int64_t) { return pattern(w, h, seed); }};
}

// The golden data's clip: 30 frames of 160 x 120, 10 a second. Only the six the sampling takes are stored; the others
// are black, so reading a wrong one shows.
inline FakeMedia clip_media(const Golden& g, uint64_t hash) {
    const Array &frames = g["clip/frames"], &numbers = g["clip/indices"];
    const auto meta = g["clip/meta"].as<double>();
    return {160, 120, hash, static_cast<int64_t>(meta[0]), meta[1], [&frames, &numbers](int64_t n) {
                constexpr size_t kBytes = 160 * 120 * 3;
                const auto all = numbers.as<int64_t>();
                for (size_t i = 0; i < all.size(); ++i)
                    if (all[i] == n) return std::vector<uint8_t>(frames.data.begin() + static_cast<ptrdiff_t>(i * kBytes),
                                                                 frames.data.begin() + static_cast<ptrdiff_t>((i + 1) * kBytes));
                return std::vector<uint8_t>(kBytes);
            }};
}

}  // namespace mediatest
