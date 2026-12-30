# chat_tests: the encoder against recorded prompts and the generated cases (cases.json, written by gen_cases.py), the
# parser against recorded replies, round trips, hostile output, speed, the widening of media pads (media_tests.cpp) and
# the name constraint of a forced tool call (call_names_tests.cpp).
add_executable(qwen4_chat_tests
    chat_tests.cpp
    golden.cpp
    cases.cpp
    parser_tests.cpp
    speed.cpp
    media_tests.cpp
    call_names_tests.cpp
    check.h
)
target_link_libraries(qwen4_chat_tests PRIVATE qwen4_chat)
target_compile_definitions(qwen4_chat_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
