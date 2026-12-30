# The tokenizer: Qwen4's byte-pair encoding (tiktoken.model ranks, the pre-split pattern, special tokens), decoding and a
# UTF-8 stream for generated tokens. Merging and UTF-8 come from the SDK (nib_text).
add_library(qwen4_text STATIC
    tokenizer.cpp
    tokenizer.h
    split.h
    unicode_tables.inc
)
target_link_libraries(qwen4_text PUBLIC nib_text)
