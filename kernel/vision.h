// vision.h - pictures and videos on the engine's side: from a prompt's media to the rows the model reads at their
// tokens. The front has planned them and widened the prompt; prepare() reads the frames, runs the vision tower for what
// the picture cache does not have, and leaves the rows with the prompt.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "kernel/front.h"
#include "kernel/settings.h"
#include "media/media.h"
#include "sdk/api/kernel.h"

namespace qwen4 {

inline constexpr int64_t kRowBytes = int64_t{kRowWidth} * 2;   // one row in BF16

// The vision tower and the memory its rows go to. One thread uses it.
class PictureEncoder {
public:
    virtual ~PictureEncoder() = default;
    // The picture cache's memory, [rows()][kRowWidth] in BF16. It goes with this object.
    virtual uint16_t* memory() const = 0;
    virtual int64_t rows() const = 0;
    // How many patch rows one call takes, all its grids together.
    virtual int64_t max_patch_rows() const = 0;
    // Encodes the grids (each t = 1: a picture or one group of a video), whose patches (media.h) lie one after the other
    // in `patches`, and writes the h / 2 * w / 2 rows of grid i to out[i], a place in memory(). They are complete when
    // it returns.
    virtual nibbler::Result<> encode(const float* patches, std::span<const fp4::media::Grid> grids,
                                     std::span<uint16_t* const> out) = 0;
    virtual std::string describe() const = 0;   // for the log and the status
};

// The tower on the GPU, on a stream of its own. Reads its weights from the model's folder.
nibbler::Result<std::unique_ptr<PictureEncoder>> open_encoder(const std::string& folder, const VisionSettings& settings);

// What a video's group or a picture is cached by, here and in the conversation cache: its content and how it is looked
// at. A picture has group 0 and frames -1.
uint64_t span_key(bool video, uint64_t content, const fp4::media::Grid& grid, int32_t group, int64_t frame0, int64_t frame1);

struct VisionStats {
    uint64_t prompts = 0, pictures = 0, videos = 0, spans = 0;   // a span: a picture or a group of a video
    uint64_t hits = 0, misses = 0, evictions = 0, full = 0;      // of the cache; full: refused for want of room
    uint64_t encoder_calls = 0, encoder_rows = 0;
    double encoder_ms = 0, read_ms = 0;                          // read: decoding, resizing, cutting into patches
    uint64_t entries = 0, rows_cached = 0, rows_used = 0, rows = 0;   // used: cached or held by a prompt
};

class Vision {
public:
    explicit Vision(std::unique_ptr<PictureEncoder> encoder, nibbler::Turns* turns = nullptr);
    // No request may be running. Prompts may still be there; their rows are gone.
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;

    // Gives `prompt` its rows (QwenPrompt::rows). `cache` false: the tower runs for all of them and nothing is kept
    // beyond the prompt. Any thread; waits for the decoding and the tower.
    nibbler::Result<> prepare(QwenPrompt& prompt, bool cache);
    // Whether prepare() of this object has given the prompt what it needs.
    bool prepared(const QwenPrompt& prompt) const;

    VisionStats stats() const;
    const std::string& description() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
