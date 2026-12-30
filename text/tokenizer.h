// The Qwen4 tokenizer: byte-pair encoding with the ranks of the checkpoint's tiktoken.model, the pre-split pattern of
// tokenization_qwen4.py and its 276 special tokens. Load once; then encode and decode from any number of threads.
// The merging, the UTF-8 checks and the UTF-8 stream are the SDK's (sdk/text).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/text/bpe.h"
#include "sdk/text/utf8.h"

namespace fp4::text {

using nibbler::text::utf8_sanitize;
using nibbler::text::utf8_valid;

using TokenId = std::int32_t;

class Tokenizer {
public:
    Tokenizer() = default;
    Tokenizer(Tokenizer&&) = default;   // no copies: pairs_ points into blob_ and offset_, which a move leaves in place
    Tokenizer& operator=(Tokenizer&&) = default;

    // Reads <model_dir>/tiktoken.model (base tokens) and <model_dir>/tokenizer_config.json (names of the special
    // tokens). False, with the reason in *error, if a file is missing or not as expected.
    bool load(std::string_view model_dir, std::string* error);

    // Appends the token ids of `text`. Special-token text is ordinary text here (how the chat format reads everything
    // a client or the model wrote). Invalid UTF-8: each maximal invalid subpart is read as U+FFFD, as Python's
    // bytes.decode("utf-8", "replace") does. Any byte sequence is accepted.
    void encode(std::string_view text, std::vector<TokenId>& out) const;

    // As encode(), but the literal text of a special token (e.g. "<|im_start|>") becomes that token. The text between
    // two special tokens is encoded as if it were the whole text. For the fixed parts of the chat format only.
    void encode_with_special(std::string_view text, std::vector<TokenId>& out) const;

    // The id of a special token by its text ("<|im_end|>"), or -1.
    TokenId special_id(std::string_view name) const;
    bool is_special(TokenId id) const { return id >= base_tokens_ && id < vocab_size_; }

    // The bytes of a base token (not always valid UTF-8 on their own) or the text of a special token. Empty for an id
    // outside the vocabulary.
    std::string_view token_bytes(TokenId id) const {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) return {};
        return {blob_.data() + offset_[id], offset_[id + 1] - offset_[id]};
    }

    // Appends the bytes of all ids (special tokens as their text). False if an id was outside the vocabulary (it adds
    // nothing). The result may be invalid UTF-8 where the ids split a character; Utf8Stream makes text of it.
    bool decode(std::span<const TokenId> ids, std::string& out) const;

    TokenId base_tokens() const { return base_tokens_; }    // 248044: ids 0 .. 248043 are byte strings
    TokenId vocab_size() const { return vocab_size_; }      // 248320: ids 248044 .. 248319 are special
    std::size_t max_token_bytes() const { return pairs_.longest(); }

private:
    void encode_valid(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const;
    void encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const;

    std::vector<char> blob_;               // bytes of every token, by id (special tokens: their text)
    std::vector<std::uint32_t> offset_;    // vocab_size_ + 1 offsets into blob_
    nibbler::text::BytePairs pairs_;       // the base tokens: bytes -> rank, and the merging
    std::vector<TokenId> special_slots_;   // text -> special id, open addressing, -1 = empty
    TokenId base_tokens_ = 0, vocab_size_ = 0;
    std::size_t special_min_ = 0, special_max_ = 0;  // shortest and longest special-token text
};

// The SDK's UTF-8 stream, fed with token ids: holds back the bytes of a character that is not complete yet, and writes
// U+FFFD for bytes that cannot become a valid character. Everything it appends is valid UTF-8.
class Utf8Stream {
public:
    explicit Utf8Stream(const Tokenizer& tokenizer) : tok_(&tokenizer) {}
    // Appends what token `id` completes (special tokens as their text; an id outside the vocabulary adds nothing).
    void push(TokenId id, std::string& out) { bytes_.push(tok_->token_bytes(id), out); }
    void push_bytes(std::string_view bytes, std::string& out) { bytes_.push(bytes, out); }
    // End of the stream: an unfinished character becomes U+FFFD.
    void finish(std::string& out) { bytes_.finish(out); }
    std::size_t pending() const { return bytes_.pending(); }   // bytes held back (0 to 3)

private:
    const Tokenizer* tok_;
    nibbler::text::Utf8Stream bytes_;
};

}  // namespace fp4::text
