// media_tests.cpp - media/ against the golden data: the size of pictures and videos, which frames count and what their
// times are, the resize and the patch rows bit for bit, a clip from its frames to its patches, videos that end early,
// and the time a picture takes.
#include <chrono>
#include <cmath>

#include "media/internal.h"
#include "tests/media/support.h"

using namespace fp4::media;
using namespace mediatest;

namespace {

Golden g;

void section(const char* name, const std::string& what) {
    static int checks0 = 0, failed0 = 0;
    std::printf("%s: %d checks, %d failed (%s)\n", name, checks - checks0, failed - failed0, what.c_str());
    checks0 = checks, failed0 = failed;
}

void sizes() {
    const auto images = g["rules/image"].as<int32_t>();
    for (size_t i = 0; i + 6 <= images.size(); i += 6) {
        const int32_t* r = images.data() + i;
        const auto s = detail::smart_resize(r[0], r[1], r[2], r[3]);
        check(r[4] < 0 ? !s : s && s->height == r[4] && s->width == r[5],
              std::format("a picture of {} x {} with {} to {} pixels", r[1], r[0], r[2], r[3]));
    }
    const auto videos = g["rules/video"].as<int32_t>();
    for (size_t i = 0; i + 8 <= videos.size(); i += 8) {
        const int32_t* r = videos.data() + i;
        const VideoOptions o{.min_pixels = r[3], .max_pixels = r[4], .cap_pixels_per_frame = r[5] != 0};
        const auto s = detail::smart_resize_video(r[0], r[1], r[2], o.min_pixels, detail::video_pixel_budget(r[0], o));
        check(r[6] < 0 ? !s : s && s->height == r[6] && s->width == r[7],
              std::format("a video of {} frames of {} x {}, cap {}", r[0], r[2], r[1], r[5]));
    }
    const auto takes = [](int w, int h, int rw, int rh, int tokens) {
        const auto p = plan_image(w, h);
        check(p && p->size.width == rw && p->size.height == rh && p->group_rows() / 4 == tokens && p->grid.t == 1 &&
                  p->frames == std::vector<int64_t>{0, 0} && p->stamps.empty(),
              std::format("{} x {} becomes {} x {}, {} tokens", w, h, rw, rh, tokens));
    };
    takes(1920, 1080, 1920, 1088, 2040);
    takes(4000, 3000, 4000, 3008, 11750);
    takes(40, 23, 352, 224, 77);
    const auto narrow = plan_image(10, 2500), empty = plan_image(0, 10);
    check(!narrow && has(narrow.error().message, "10 x 2500") && !empty, "a picture 250 times as long as wide is refused");
    const auto still = plan_video(100, 100, 1, 25);
    check(!still && has(still.error().message, "2 frames"), "so is a video of one frame");
    section("sizes", std::format("{} pictures, {} videos", images.size() / 6, videos.size() / 8));
}

void sampling() {
    const auto rows = g["sample/rows"].as<int64_t>();
    const auto rates = g["sample/fps"].as<double>(), times = g["sample/timestamps"].as<double>();
    const auto numbers = g["sample/indices"].as<int32_t>();
    size_t at = 0, time_at = 0;
    for (size_t i = 0; i < rates.size(); ++i) {
        const auto n = static_cast<size_t>(rows[2 * i + 1]);
        const auto frames = detail::sample_frames(rows[2 * i], rates[i], {});
        check(std::ranges::equal(frames, numbers.subspan(at, n)), std::format("which of {} frames at {} a second", rows[2 * i], rates[i]));
        check(std::ranges::equal(detail::timestamps(frames, rates[i]), times.subspan(time_at, (n + 1) / 2)), "and their times");
        at += n, time_at += (n + 1) / 2;
    }
    // as Python's "%.1f" prints them
    const std::pair<double, const char*> texts[] = {{0.25, "<0.2 seconds>"}, {0.35, "<0.3 seconds>"}, {1.45, "<1.4 seconds>"},
                                                    {2.6, "<2.6 seconds>"},  {0.05, "<0.1 seconds>"}, {1234.55, "<1234.5 seconds>"},
                                                    {0.0, "<0.0 seconds>"},  {9.95, "<9.9 seconds>"}};
    for (const auto& [t, text] : texts) check(detail::timestamp_text(t) == text, text);
    section("sampling", std::format("{} videos", rates.size()));
}

// make_golden.py's synth() of 1000 x 700 without noise
std::vector<uint8_t> large_source() {
    constexpr int w = 1000, h = 700;
    std::vector<uint8_t> rgb;
    const double cy = h * 0.45, cx = w * 0.6, radius = h * 0.3;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int c[3] = {x * 255 / (w - 1), y * 255 / (h - 1), (x * 3 + y * 5) % 97 * 255 / 96};
            if ((y - cy) * (y - cy) + (x - cx) * (x - cx) < radius * radius) c[0] = 250, c[1] = 30, c[2] = 60;
            if (y > h * 0.7 && y < h * 0.85 && x % 3 < 2) c[0] = c[1] = c[2] = x % 3 ? 255 : 0;
            for (const int v : c) rgb.push_back(static_cast<uint8_t>(v));
        }
    return rgb;
}

bool same_as_bytes(std::span<const float> got, std::span<const uint8_t> bytes) {
    const float* table = detail::normalize_table();
    bool same = got.size() == bytes.size();
    for (size_t i = 0; same && i < got.size(); ++i) same = std::memcmp(&got[i], &table[bytes[i]], 4) == 0;
    return same;
}

void patches() {
    check(std::memcmp(g["norm/table"].data.data(), detail::normalize_table(), 1024) == 0, "bytes to floats");
    // 64 x 32 needs no resize: every value in its place
    const std::vector<uint8_t>& exact = g["exact/source"].data;
    const uint8_t* const twice[2] = {exact.data(), exact.data()};
    const uint8_t* const pair[2] = {exact.data(), g["exact/frame2"].data.data()};
    std::vector<float> out(8 * kRowValues);
    detail::write_patches(twice, 64, 32, out.data());
    check(same_as_bytes(out, g["exact/patch_bytes"].data), "the order of a picture's patches");
    detail::write_patches(pair, 64, 32, out.data());
    check(same_as_bytes(out, g["exact/video_patch_bytes"].data), "the order of two frames in a patch");

    for (const std::string name : {"down", "up", "large"}) {
        const bool large = name == "large";
        const std::vector<uint8_t> source = large ? large_source() : g[name + "/source"].data;
        const int w = large ? 1000 : static_cast<int>(g[name + "/source"].dims[1]);
        const int h = large ? 700 : static_cast<int>(g[name + "/source"].dims[0]);
        const auto limits = g[name + "/limits"].as<int64_t>(), grid = g[name + "/grid"].as<int64_t>();
        const auto plan = plan_image(w, h, {limits[0], limits[1]});
        if (!check(plan && plan->grid.t == grid[0] && plan->grid.h == grid[1] && plan->grid.w == grid[2], name + ": the grid")) continue;
        std::vector<uint8_t> small(static_cast<size_t>(plan->size.width) * static_cast<size_t>(plan->size.height) * 3);
        detail::resize_rgb(source.data(), w, h, small.data(), plan->size.width, plan->size.height);
        check(small == g[name + "/resized"].data, name + ": every pixel of the resize");
        const FakeMedia media(w, h, 1, [&](int64_t) { return source; });
        const int32_t group[] = {0};
        for (const int threads : {1, 8}) {
            detail::set_max_threads(threads);
            const auto p = read_patches(media, *plan, group);
            check(p && p->rows == plan->group_rows() &&
                      fnv1a(p->values.get(), static_cast<size_t>(p->rows) * kRowValues * 4) == g[name + "/patch_hash"].as<uint64_t>()[0],
                  name + ": every value of the patches");
        }
        check(media.asked == std::vector<int64_t>{0} && media.reads == 2, "a picture is decoded once");
    }
    for (const auto& [from, to] : {std::pair{1000, 96}, {23, 96}, {4000, 37}, {100, 99}}) {
        const auto t = detail::resize_taps(from, to);
        bool one = true;
        for (size_t i = 0; i < static_cast<size_t>(to); ++i) {
            int sum = 0;
            for (int j = 0; j < t.count[i]; ++j) sum += t.weights[i * static_cast<size_t>(t.stride) + static_cast<size_t>(j)];
            one = one && std::abs(sum - (1 << t.precision)) <= t.count[i];
        }
        check(one, "the weights of a resize add up to one");
    }
    section("patches", "order, resize and values, bit for bit");
}

void video() {
    for (const std::string name : {"clip/default", "clip/small"}) {
        const FakeMedia clip = clip_media(g, 1);
        const auto limits = g[name + "/limits"].as<int64_t>(), grid = g[name + "/grid"].as<int64_t>();
        const auto plan = plan_video(clip.width, clip.height, clip.frames, clip.fps,
                                     {.min_pixels = limits[0], .max_pixels = limits[1], .cap_pixels_per_frame = limits[2] != 0});
        if (!check(plan && plan->grid.t == grid[0] && plan->grid.h == grid[1] && plan->grid.w == grid[2] &&
                       std::ranges::equal(plan->frames, g["clip/indices"].as<int64_t>()) &&
                       plan->stamps == std::vector<std::string>{"<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"},
                   name + ": the plan"))
            continue;
        const int32_t all[] = {0, 1, 2}, some[] = {0, 2};
        const auto p = read_patches(clip, *plan, all);
        if (!check(p && fnv1a(p->values.get(), static_cast<size_t>(p->rows) * kRowValues * 4) == g[name + "/patch_hash"].as<uint64_t>()[0],
                   name + ": every value of the patches"))
            continue;
        // two of the three groups: the same rows, and only their frames are decoded
        const auto part = read_patches(clip, *plan, some);
        const auto group = static_cast<size_t>(plan->group_rows()) * kRowValues;
        check(part && clip.asked == std::vector<int64_t>{0, 6, 23, 29} && part->rows == 2 * plan->group_rows() &&
                  std::memcmp(part->values.get(), p->values.get(), group * 4) == 0 &&
                  std::memcmp(part->values.get() + group, p->values.get() + 2 * group, group * 4) == 0,
              name + ": two of its groups");
    }
    // the end cannot be decoded: frame 12 stands for 17, 23 and 29, whichever groups are asked for
    FakeMedia cut = clip_media(g, 1);
    cut.ends = 13;
    const auto plan = plan_video(cut.width, cut.height, cut.frames, cut.fps);
    Plan last = *plan;
    last.frames = {0, 6, 12, 12, 12, 12};
    const int32_t all[] = {0, 1, 2}, end[] = {2};
    const auto want = read_patches(cut, last, all), got = read_patches(cut, *plan, all), only = read_patches(cut, *plan, end);
    const auto group = static_cast<size_t>(plan->group_rows()) * kRowValues;
    check(want && got && std::memcmp(want->values.get(), got->values.get(), 3 * group * 4) == 0, "a video that ends early");
    check(want && only && std::memcmp(want->values.get() + 2 * group, only->values.get(), group * 4) == 0, "its last group alone");
    cut.ends = 0;
    check(!read_patches(cut, *plan, all), "a video without a frame");
    cut.error = "the file is broken";
    const auto broken = read_patches(cut, *plan, all);
    check(!broken && broken.error().message == "the file is broken", "what the decoder says is passed on");
    const FakeMedia wrong(20, 20, 1, [](int64_t) { return std::vector<uint8_t>(10); });
    const int32_t first[] = {0};
    const auto bytes = read_patches(wrong, *plan_image(20, 20), first);
    check(!bytes && bytes.error().fault == nibbler::Fault::broken, "a frame of the wrong size");

    // an odd number of frames: the last one stands twice and is decoded once
    const auto odd = plan_video(160, 120, 30, 10, {.fps = 1.5, .min_frames = 5});
    const FakeMedia clip = clip_media(g, 1);
    check(odd && odd->grid.t == 3 && odd->frames.size() == 6 && odd->frames[4] == 29 && odd->frames[5] == 29 && odd->stamps.size() == 3 &&
              read_patches(clip, *odd, all) && clip.asked.size() == 5,
          "five frames");
    section("video", "a clip bit for bit, parts of it, ends that are missing");
}

void speed() {
    for (const auto& [w, h] : {std::pair{1920, 1080}, {4000, 3000}}) {
        const std::vector<uint8_t> rgb = pattern(w, h, 1);
        const FakeMedia media(w, h, 1, [&](int64_t) { return rgb; });
        const auto plan = plan_image(w, h, {.max_pixels = 4'194'304});
        const int32_t group[] = {0};
        double best = 1e9;
        for (int i = 0; i < 3; ++i) {
            const auto t = std::chrono::steady_clock::now();
            (void)read_patches(media, *plan, group);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        std::printf("speed: %d x %d to %d patches in %.1f ms\n", w, h, static_cast<int>(plan->group_rows()), best);
    }
}

}  // namespace

int main() {
    if (!g.load(QWEN4_MEDIA_DATA "golden.bin")) return std::printf("cannot read %sgolden.bin\n", QWEN4_MEDIA_DATA), 1;
    sizes();
    sampling();
    patches();
    video();
    speed();
    std::printf("media_tests: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
