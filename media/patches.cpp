// patches.cpp - decoded frames become the vision tower's input (media.h): resize, 8 bits to float in one table lookup,
// and the patch rows in the order the tower was trained with.
#include <array>
#include <cstring>

#include "media/internal.h"

#pragma fp_contract(off)

namespace fp4::media {

namespace detail {

const float* normalize_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        const float m = 127.5f;   // mean and deviation 0.5, times 255
        for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = (static_cast<float>(i) - m) / m;
        return t;
    }();
    return table.data();
}

void write_patches(std::span<const uint8_t* const> frames, int w, int h, float* out) {
    const float* lut = normalize_table();
    const int gh = h / kPatch, gw = w / kPatch;
    const int steps = static_cast<int>(frames.size()) / kTemporalPatch;
    const size_t stride = static_cast<size_t>(w) * 3;
    // One unit of work: one row of windows of one step in time, two patch rows of the picture.
    const int units = steps * (gh / kMerge);
    const int64_t rows_per_unit = int64_t{kMerge} * gw;
    const auto work = [&](int u0, int u1) {
        for (int u = u0; u < u1; ++u) {
            const int step = u / (gh / kMerge), bh = u % (gh / kMerge);
            float* row = out + (int64_t{step} * gh * gw + int64_t{bh} * rows_per_unit) * kRowValues;
            for (int bw = 0; bw < gw / kMerge; ++bw) {
                for (int mh = 0; mh < kMerge; ++mh) {
                    for (int mw = 0; mw < kMerge; ++mw, row += kRowValues) {
                        const size_t y0 = static_cast<size_t>(bh * kMerge + mh) * kPatch;
                        const size_t x0 = static_cast<size_t>(bw * kMerge + mw) * kPatch;
                        for (int t = 0; t < kTemporalPatch; ++t) {
                            const uint8_t* frame = frames[static_cast<size_t>(step * kTemporalPatch + t)];
                            const bool again = t > 0 && frame == frames[static_cast<size_t>(step * kTemporalPatch)];
                            for (int c = 0; c < 3; ++c) {
                                float* dst = row + c * (kTemporalPatch * kPatch * kPatch) + t * kPatch * kPatch;
                                if (again) {   // a picture: the values just written
                                    std::memcpy(dst, dst - t * kPatch * kPatch, sizeof(float) * kPatch * kPatch);
                                    continue;
                                }
                                const uint8_t* src = frame + y0 * stride + x0 * 3 + static_cast<size_t>(c);
                                for (int y = 0; y < kPatch; ++y, src += stride, dst += kPatch)
                                    for (int x = 0; x < kPatch; ++x) dst[x] = lut[src[3 * x]];
                            }
                        }
                    }
                }
            }
        }
    };
    // 6 KB are written per patch row: a thread per 512 rows
    const int64_t rows = int64_t{units} * rows_per_unit;
    parallel_ranges(units, std::max(1, std::min(max_threads(), static_cast<int>(rows / 512) + 1)), work);
}

}  // namespace detail

namespace {

// Frames in RGB at the plan's size, one after the other.
struct Frames {
    std::vector<uint8_t> rgb;
    size_t got = 0;   // how many came
};

Result<Frames> read_frames(const nibbler::Media& media, Size size, std::span<const int64_t> numbers) {
    Frames f;
    const size_t source = static_cast<size_t>(media.width) * static_cast<size_t>(media.height) * 3;
    const size_t each = static_cast<size_t>(size.width) * static_cast<size_t>(size.height) * 3;
    f.rgb.resize(each * numbers.size());
    size_t wrong = 0;
    const auto r = media.read(numbers, [&](std::span<const uint8_t> rgb) {   // resized as they come: a long video never
        if (f.got == numbers.size()) return;                                 // lies in memory at its full size
        if (rgb.size() != source) {
            wrong = rgb.size();
            return;
        }
        detail::resize_rgb(rgb.data(), media.width, media.height, f.rgb.data() + f.got * each, size.width, size.height);
        ++f.got;
    });
    if (!r) return std::unexpected(r.error());
    if (wrong) return fail(nibbler::Fault::broken, "a frame has {} bytes, not the {} of {} x {} pixels", wrong, source, media.width, media.height);
    return f;
}

}  // namespace

Result<Patches> read_patches(const nibbler::Media& media, const Plan& plan, std::span<const int32_t> groups) {
    const size_t each = static_cast<size_t>(plan.size.width) * static_cast<size_t>(plan.size.height) * 3;
    // The frames the groups need, each number once; a video's numbers ascend, and only its last can stand twice.
    const auto needed = [](std::span<const int64_t> all, std::vector<int64_t>& numbers) {
        for (const int64_t n : all)
            if (numbers.empty() || numbers.back() != n) numbers.push_back(n);
    };
    std::vector<int64_t> numbers;
    for (const int32_t g : groups) needed(std::span(plan.frames).subspan(static_cast<size_t>(g) * kTemporalPatch, kTemporalPatch), numbers);
    auto frames = read_frames(media, plan.size, numbers);
    if (!frames) return std::unexpected(frames.error());
    if (frames->got < numbers.size() && groups.size() < static_cast<size_t>(plan.grid.t)) {
        // The video ends early. What stands in is the last frame of all that can be decoded, not of these.
        numbers.clear();
        needed(plan.frames, numbers);
        frames = read_frames(media, plan.size, numbers);
        if (!frames) return std::unexpected(frames.error());
    }
    if (frames->got == 0) return fail("no frame of it could be decoded");

    std::vector<const uint8_t*> at;
    for (const int32_t g : groups)
        for (int k = 0; k < kTemporalPatch; ++k) {
            const int64_t number = plan.frames[static_cast<size_t>(g) * kTemporalPatch + static_cast<size_t>(k)];
            const auto i = static_cast<size_t>(std::ranges::lower_bound(numbers, number) - numbers.begin());
            at.push_back(frames->rgb.data() + std::min(i, frames->got - 1) * each);
        }
    Patches p;
    p.rows = plan.group_rows() * static_cast<int64_t>(groups.size());
    p.values = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(p.rows) * kRowValues);
    detail::write_patches(at, plan.size.width, plan.size.height, p.values.get());
    return p;
}

}  // namespace fp4::media
