# vision_tests: the engine's image path - injection identity (a text read through a test-form media span gives the
# plain read's bits), the reference fixtures (score mode with forced routing, decode windows after the image), the
# conversation cache with images. Loads the model.
add_executable(qwen4_vision_tests vision_tests.cpp ../common.h)
target_link_libraries(qwen4_vision_tests PRIVATE qwen4_engine nib_json qwen4_text CUDA::cudart_static)
target_compile_definitions(qwen4_vision_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
