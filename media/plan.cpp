// plan.cpp - the rules of the model's processor for sizes, frames and times (media.h). The arithmetic is Python's, in
// doubles and with halves rounded to even, because a size that differs by one step is another prompt.
#include <algorithm>
#include <cmath>
#include <format>

#include "media/internal.h"

#pragma fp_contract(off)

namespace fp4::media {

namespace detail {

namespace {

constexpr int kF = kFactor;
// Without a frame rate the processor takes this one.
constexpr double kUsualFps = 24;

int64_t round_to_factor(int64_t x) { return static_cast<int64_t>(std::nearbyint(static_cast<double>(x) / kF)) * kF; }
int64_t shrink(int64_t x, double beta) {
    return std::max<int64_t>(kF, static_cast<int64_t>(std::floor(static_cast<double>(x) / beta / kF)) * kF);
}
int64_t enlarge(int64_t x, double beta) {
    return static_cast<int64_t>(std::ceil(static_cast<double>(x) * beta / kF)) * kF;
}
double known(double fps) { return fps > 0 && std::isfinite(fps) ? fps : kUsualFps; }

// h and w brought into the limits, where every pixel counts `frames` times.
Result<Size> fit(int64_t frames, int64_t h, int64_t w, int64_t min_pixels, int64_t max_pixels, int width, int height) {
    if (static_cast<double>(std::max(h, w)) / static_cast<double>(std::min(h, w)) > 200)
        return fail("{} x {} pixels are too narrow: one side may be at most 200 times the other", width, height);
    int64_t hb = round_to_factor(h), wb = round_to_factor(w);
    const auto all = static_cast<double>(frames * h * w);
    if (frames * hb * wb > max_pixels) {
        const double beta = std::sqrt(all / static_cast<double>(max_pixels));
        hb = shrink(h, beta), wb = shrink(w, beta);
    } else if (frames * hb * wb < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / all);
        hb = enlarge(h, beta), wb = enlarge(w, beta);
    }
    if (hb < kF || wb < kF) return fail("{} x {} pixels are too few", width, height);
    if (hb > 1'000'000 || wb > 1'000'000) return fail("{} x {} pixels are too narrow", width, height);
    return Size{static_cast<int>(wb), static_cast<int>(hb)};
}

}  // namespace

Result<Size> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels) {
    if (height <= 0 || width <= 0) return fail("it has {} x {} pixels", width, height);
    return fit(1, height, width, min_pixels, max_pixels, width, height);
}

Result<Size> smart_resize_video(int frames, int height, int width, int64_t min_pixels, int64_t max_pixels) {
    if (frames < kTemporalPatch) return fail("a video needs at least {} frames, and this one has {}", kTemporalPatch, frames);
    if (height <= 0 || width <= 0) return fail("it has {} x {} pixels", width, height);
    int64_t h = height, w = width;
    if (h < kF || w < kF) {   // tiny frames grow until the short side has 32 pixels
        const double s = std::max(static_cast<double>(kF) / static_cast<double>(h), static_cast<double>(kF) / static_cast<double>(w));
        h = static_cast<int64_t>(static_cast<double>(h) * s);
        w = static_cast<int64_t>(static_cast<double>(w) * s);
    }
    const int64_t even = (int64_t{frames} + kTemporalPatch - 1) / kTemporalPatch * kTemporalPatch;
    return fit(even, h, w, min_pixels, max_pixels, width, height);
}

int64_t video_pixel_budget(int frames, const VideoOptions& o) {
    if (!o.cap_pixels_per_frame || frames <= 0) return o.max_pixels;
    const int64_t cap = int64_t{o.max_frame_tokens} * kF * kF;
    const int64_t per_frame =
        std::max(std::min(cap, o.max_pixels / frames), static_cast<int64_t>(static_cast<double>(o.min_pixels) * 1.05));
    return per_frame * frames;
}

std::vector<int64_t> sample_frames(int64_t total, double fps, const VideoOptions& o) {
    if (total <= 0) return {};
    const double wanted = static_cast<double>(total) / known(fps) * o.fps;
    int64_t n = wanted >= 9.0e18 ? INT64_MAX : static_cast<int64_t>(wanted);
    n = std::min({std::max<int64_t>(n, o.min_frames), int64_t{o.max_frames}, total});
    if (n <= 0) return {};
    // evenly from the first to the last frame, as numpy.linspace(0, total - 1, n).round() does it
    std::vector<int64_t> frames(static_cast<size_t>(n), 0);
    if (n > 1) {
        const double step = static_cast<double>(total - 1) / static_cast<double>(n - 1);
        for (int64_t i = 0; i < n; ++i)
            frames[static_cast<size_t>(i)] = static_cast<int64_t>(std::nearbyint(static_cast<double>(i) * step));
        frames.back() = total - 1;
    }
    return frames;
}

std::vector<double> timestamps(std::span<const int64_t> frames, double fps) {
    std::vector<double> out;
    for (size_t i = 0; i < frames.size(); i += kTemporalPatch) {
        const int64_t last = frames[std::min(i + kTemporalPatch - 1, frames.size() - 1)];
        out.push_back((static_cast<double>(frames[i]) / known(fps) + static_cast<double>(last) / known(fps)) / 2);
    }
    return out;
}

std::string timestamp_text(double seconds) { return std::format("<{:.1f} seconds>", seconds); }

}  // namespace detail

namespace {

Plan plan_of(Size size, int groups) {
    Plan p;
    p.size = size;
    p.grid = {groups, size.height / kPatch, size.width / kPatch};
    return p;
}

}  // namespace

Result<Plan> plan_image(int width, int height, const ImageOptions& o) {
    const auto size = detail::smart_resize(height, width, o.min_pixels, o.max_pixels);
    if (!size) return std::unexpected(size.error());
    Plan p = plan_of(*size, 1);
    p.frames = {0, 0};
    return p;
}

Result<Plan> plan_video(int width, int height, int64_t frames, double fps, const VideoOptions& o) {
    std::vector<int64_t> sampled = detail::sample_frames(frames, fps, o);
    const int n = static_cast<int>(sampled.size());
    const auto size = detail::smart_resize_video(n, height, width, o.min_pixels, detail::video_pixel_budget(n, o));
    if (!size) return std::unexpected(size.error());
    Plan p = plan_of(*size, (n + kTemporalPatch - 1) / kTemporalPatch);
    for (const double t : detail::timestamps(sampled, fps)) p.stamps.push_back(detail::timestamp_text(t));
    if (sampled.size() % 2) sampled.push_back(sampled.back());
    p.frames = std::move(sampled);
    return p;
}

}  // namespace fp4::media
