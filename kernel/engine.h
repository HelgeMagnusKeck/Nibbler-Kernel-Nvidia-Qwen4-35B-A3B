// engine.h - the engine for the server: engine/ behind the interface's Engine.
#pragma once

#include <memory>

#include "engine/engine_api.h"
#include "engine/log.h"
#include "kernel/cache_trace.h"
#include "kernel/vision.h"
#include "sdk/api/kernel.h"

namespace qwen4 {

// What this engine can do itself, besides pictures and videos: those it can when the vision tower is loaded.
inline constexpr nibbler::Abilities kAbilities = {
    .ends_thinking = true, .grammar = true, .logprobs = true, .one_call = true, .routes = true, .tools = true, .turns = true};

// `vision` null: without pictures and videos. `trace` null: none. `log`: where the engine's lines go as long as it lives,
// its end included; null: stderr.
nibbler::Result<std::unique_ptr<nibbler::Engine>> open_engine(const fp4::Settings& settings, const nibbler::Front& front,
                                                              std::unique_ptr<Vision> vision,
                                                              std::unique_ptr<CacheTrace> trace = nullptr,
                                                              std::unique_ptr<fp4::LogTo> log = nullptr);

}  // namespace qwen4
