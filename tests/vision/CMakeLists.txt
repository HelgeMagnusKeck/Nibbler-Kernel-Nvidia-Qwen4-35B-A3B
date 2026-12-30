# Vision tower tests: vision_kernels (each own kernel against float64, random data), vision_tower (GPU tower against
# the numpy reference's golden file) and vision_bench (ms per image and device memory). All open a CUDA context.
add_executable(qwen4_vision_kernels kernels_test.cpp)
target_link_libraries(qwen4_vision_kernels PRIVATE qwen4_vision)

add_executable(qwen4_vision_tower tower_test.cpp golden.h)
target_link_libraries(qwen4_vision_tower PRIVATE qwen4_vision)
target_compile_definitions(qwen4_vision_tower PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

add_executable(qwen4_vision_bench bench.cpp)
target_link_libraries(qwen4_vision_bench PRIVATE qwen4_vision)
