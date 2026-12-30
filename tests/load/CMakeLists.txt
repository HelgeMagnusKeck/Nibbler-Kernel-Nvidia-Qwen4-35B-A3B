# Load tests: load_placement (where the weights land), load_tensors (every tensor against the files). Both need the GPU.
add_executable(qwen4_load_placement placement.cpp common.h)
target_link_libraries(qwen4_load_placement PRIVATE qwen4_load)

add_executable(qwen4_load_tensors tensors.cpp common.h)
target_link_libraries(qwen4_load_tensors PRIVATE qwen4_load)
target_compile_definitions(qwen4_load_tensors PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# The read queue alone (no GPU unless --pinned): blocks against the mapped file, the end of a file, the Linux fallbacks.
add_executable(qwen4_load_reader reader.cpp common.h)
target_link_libraries(qwen4_load_reader PRIVATE qwen4_load)
