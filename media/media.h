// media.h - pictures and videos as the vision tower reads them, the way the model's own processor makes its input: which
// frames of a video count, at what size, and the patch rows cut from them. The frames come decoded and upright from
// nibbler::Media. A plan needs no pixels, so it also says how many tokens a picture takes. Any thread.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "names.h"
#include "sdk/api/kernel.h"

namespace fp4::media {

inline constexpr int kPatch = 16;          // pixels along a patch's side
inline constexpr int kTemporalPatch = 2;   // frames in a patch
inline constexpr int kMerge = 2;           // 2 x 2 patches become one token
inline constexpr int kFactor = kPatch * kMerge;                           // sizes are multiples of 32
inline constexpr int kRowValues = 3 * kTemporalPatch * kPatch * kPatch;   // 1536 floats in a patch row

// Patches along time (t), height (h) and width (w).
struct Grid {
    int t = 0, h = 0, w = 0;
};

struct Size {
    int width = 0, height = 0;
};

// ---- the plan --------------------------------------------------------------------------------------------------------

inline constexpr int64_t kImageMinPixels = 65536;      // the checkpoint's processor enlarges smaller pictures,
inline constexpr int64_t kImageMaxPixels = 16777216;   // and shrinks larger ones

struct ImageOptions {
    int64_t min_pixels = kImageMinPixels;
    int64_t max_pixels = kImageMaxPixels;
};

struct VideoOptions {
    double fps = 2.0;                   // frames looked at per second,
    int min_frames = 4;                 // but at least and at most so many
    int max_frames = 768;
    int64_t min_pixels = 4096;          // all frames together
    int64_t max_pixels = 25165824;
    bool cap_pixels_per_frame = true;   // no frame gets more than max_frame_tokens
    int max_frame_tokens = 768;
};

// What the tower sees of a picture or a video. A group is what one row of patches in time covers: two frames.
struct Plan {
    Grid grid;                           // t: the groups, 1 for a picture
    Size size;                           // the frames are resized to it
    std::vector<int64_t> frames;         // two per group; a picture and an odd last frame stand twice
    std::vector<std::string> stamps;     // a video: a group's time as the prompt says it, "<1.4 seconds>"
    int64_t group_rows() const { return int64_t{grid.h} * grid.w; }   // patch rows of one group
};

// Fails for a picture without pixels and for one more than 200 times as long as wide.
Result<Plan> plan_image(int width, int height, const ImageOptions& options = {});
// `frames` and `fps` as in nibbler::Media. Fails also for a video of one frame.
Result<Plan> plan_video(int width, int height, int64_t frames, double fps, const VideoOptions& options = {});

// ---- the patches -----------------------------------------------------------------------------------------------------

// Rows of 1536 floats: channel (3), frame (2), y (16), x (16). They walk the 2 x 2 windows in reading order, and the four
// patches of a window in reading order inside it.
struct Patches {
    std::unique_ptr<float[]> values;
    int64_t rows = 0;
};

// Reads the frames of these groups (ascending) and cuts them into patches, one group after the other. A video's end that
// cannot be decoded is filled with its last good frame. Takes as long as decoding takes.
Result<Patches> read_patches(const nibbler::Media& media, const Plan& plan, std::span<const int32_t> groups);

}  // namespace fp4::media
