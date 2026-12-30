// internal.h - the pieces of media/ that its files share and its tests reach directly.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "media/media.h"

namespace fp4::media::detail {

// ---- plan.cpp: the rules one by one

// The size a picture is resized to: multiples of 32, the pixels within [min, max], the aspect kept.
Result<Size> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels);
// The same for a video, whose limits count the pixels of all its frames.
Result<Size> smart_resize_video(int frames, int height, int width, int64_t min_pixels, int64_t max_pixels);
// The most pixels all frames may have, with the cap per frame.
int64_t video_pixel_budget(int frames, const VideoOptions& options);
std::vector<int64_t> sample_frames(int64_t total, double fps, const VideoOptions& options);
// The middle of each pair of frames, in seconds.
std::vector<double> timestamps(std::span<const int64_t> frames, double fps);
std::string timestamp_text(double seconds);

// ---- resize.cpp

// How many threads the resize and the patches may take (8, a test sets fewer).
void set_max_threads(int threads);
int max_threads();

// Splits [0, n) into ranges over up to `threads` threads, the calling one among them.
template <class F>
void parallel_ranges(int n, int threads, F&& f) {
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) {
        if (n > 0) f(0, n);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads - 1));
    const int per = (n + threads - 1) / threads;
    for (int t = 1; t < threads; ++t) {
        const int lo = t * per, hi = std::min(n, lo + per);
        if (lo >= hi) break;
        pool.emplace_back([&f, lo, hi] { f(lo, hi); });
    }
    f(0, std::min(n, per));
    for (auto& th : pool) th.join();
}

// Resizes an RGB picture as torchvision does on the processor (bicubic with antialias), bit for bit: the width first,
// then the height, 16-bit fixed-point weights, each pass rounded and clamped to 8 bits.
void resize_rgb(const uint8_t* src, int src_w, int src_h, uint8_t* dst, int dst_w, int dst_h);

// The weights of one pass.
struct ResizeTaps {
    int precision = 0;              // fixed-point bits of the weights
    int stride = 0;                 // weights per output index, zeros at the end
    std::vector<int32_t> first;     // the first input index of each output index
    std::vector<int32_t> count;     // the weights it uses
    std::vector<int16_t> weights;   // out_size x stride
};
ResizeTaps resize_taps(int in_size, int out_size);

// ---- patches.cpp

// (x - 127.5) / 127.5 in float32 for every byte.
const float* normalize_table();
// The patch rows of an even number of RGB frames of w x h, both multiples of 32.
void write_patches(std::span<const uint8_t* const> frames, int w, int h, float* out);

}  // namespace fp4::media::detail
