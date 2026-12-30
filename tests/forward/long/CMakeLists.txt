# prompt_long_tests: prompt tok/s of the chunk path at long contexts (4K .. 128K tokens).
add_executable(qwen4_prompt_long_tests prompt_long.cpp ../common.h)
target_link_libraries(qwen4_prompt_long_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_prompt_long_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
