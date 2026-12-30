// settings.h - this kernel's options (what --help lists), and the settings of the engine and the vision tower made from them.
#pragma once

#include "engine/engine_api.h"
#include "sdk/api/kernel.h"

namespace qwen4 {

std::span<const nibbler::Option> options();

// The engine's settings for one start. Fails with a sentence when values contradict each other or a file is missing.
nibbler::Result<fp4::Settings> settings(const nibbler::Start& start);

inline constexpr int kRowWidth = 2048;   // values in what the vision tower gives the model per token

// What the options say about pictures and videos.
struct VisionSettings {
    bool on = true;                 // false: no tower in memory, and pictures are refused
    int64_t max_pixels = 0;         // larger pictures are made smaller
    int64_t cache_rows = 0;         // tokens of pictures the picture cache has room for
    int64_t patch_rows() const;     // the tower's work memory: patches it can take at once
    uint64_t device_bytes() const;  // what tower and cache take of the GPU's memory; 0 when off
};
nibbler::Result<VisionSettings> vision_settings(const nibbler::Options& options);

}  // namespace qwen4
