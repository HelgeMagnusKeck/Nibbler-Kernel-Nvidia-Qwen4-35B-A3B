# media_tests: sizes, sampling, resize and patches against the golden data (make_golden.py). No GPU, no model files.
add_executable(qwen4_media_tests media_tests.cpp support.h)
target_link_libraries(qwen4_media_tests PRIVATE qwen4_media)
target_compile_definitions(qwen4_media_tests PRIVATE QWEN4_MEDIA_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/")
