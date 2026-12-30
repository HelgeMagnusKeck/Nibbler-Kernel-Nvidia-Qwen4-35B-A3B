// front.h - the model's text side for the server: its tokenizer and chat format behind the interface's Front.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chat/call_names.h"
#include "chat/chat.h"
#include "chat/media.h"
#include "engine/engine_api.h"
#include "kernel/settings.h"
#include "media/media.h"
#include "sdk/api/kernel.h"
#include "text/tokenizer.h"

namespace qwen4 {

inline constexpr int32_t kEndOfText = 248044, kEndOfTurn = 248046;   // both end a reply
inline constexpr int32_t kThinkOpen = 248068, kThinkClose = 248069;
inline constexpr int32_t kCallOpen = 248058, kCallClose = 248059;     // around a tool call
inline constexpr int32_t kImagePad = 248056, kVideoPad = 248057;

// A picture or a video of a prompt.
struct PromptMedia {
    std::string name;                      // for a sentence: "image 2 of the request"
    const nibbler::Media* source = nullptr;
    fp4::media::Plan plan;
};

// A rendered prompt with what the parser and the engine want to know besides the tokens.
struct QwenPrompt final : nibbler::Prompt {
    std::string request;                 // the client's JSON; `document` and `rendered` point into it
    nibbler::json::Document document;
    fp4::chat::Prompt rendered;          // segments and tools
    std::vector<int32_t> tokens;         // the prompt, with the forced call's opening when it does not think first
    std::vector<int32_t> opening;        // of a forced tool call; empty: none is forced
    bool forced_call = false;            // the request must be answered with a call
    bool strange_calls_are_text = false; // a call to a function nobody offered is text
    std::shared_ptr<const fp4::chat::CallNames> names;   // the names the forced call may have; null: it is in the opening
    // More text a reply may copy from: the client's `prediction`, and the prompt's text in the forms a reply would
    // write it (without line numbers, as a diff, inside JSON), pieces separated by -1. They change the speed only.
    std::vector<int32_t> prediction, unnumbered, views;
    // The pictures and videos, and where in `tokens` each picture and each group of a video stands.
    std::vector<PromptMedia> media;
    std::vector<fp4::chat::MediaSpan> spans;
    // What Vision::prepare() made of them (vision.h): one entry per span, with a share in the memory it points to.
    std::vector<fp4::MediaRows> rows;
    std::shared_ptr<const void> rows_from;
};

class QwenFront final : public nibbler::Front {
public:
    static nibbler::Result<std::unique_ptr<QwenFront>> open(const nibbler::Start& start, int32_t max_context);

    const nibbler::Facts& facts() const override { return facts_; }
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> chat(std::string_view request,
                                                           const nibbler::RenderOptions&) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::string_view text, bool special) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::span<const int32_t> ids) const override;
    std::unique_ptr<nibbler::Parser> parser(const nibbler::Prompt& prompt) const override;
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override;
    std::string_view token_bytes(int32_t id) const override { return tokenizer_.token_bytes(id); }
    bool special(int32_t id) const override { return tokenizer_.is_special(id); }
    const fp4::text::Tokenizer& tokenizer() const { return tokenizer_; }

private:
    QwenFront() = default;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> plain(std::vector<int32_t> tokens) const;
    // Plans the prompt's pictures and videos and gives each its place in the tokens.
    nibbler::Result<> add_media(std::span<const nibbler::Media* const> list, QwenPrompt& p) const;
    void add_drafts(const nibbler::json::Value& request, QwenPrompt& p) const;
    const fp4::chat::TokenIndex& index() const;

    fp4::text::Tokenizer tokenizer_;
    std::unique_ptr<fp4::chat::Encoder> encoder_;
    std::vector<int32_t> wrap_up_, call_opening_;
    bool strange_calls_are_text_ = false;
    VisionSettings vision_;
    nibbler::Facts facts_;
    mutable std::once_flag index_once_;                          // 50 ms, and few requests need it
    mutable std::unique_ptr<fp4::chat::TokenIndex> index_;
};

}  // namespace qwen4
