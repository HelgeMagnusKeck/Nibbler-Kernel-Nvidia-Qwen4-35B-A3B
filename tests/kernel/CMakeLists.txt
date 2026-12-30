# What faces the server (kernel/), as a library: the tests see the classes behind the kernel file's one function.
add_library(qwen4_kernel_parts STATIC ../../kernel/kernel.cpp ../../kernel/settings.cpp ../../kernel/front.cpp
            ../../kernel/engine.cpp ../../kernel/vision.cpp ../../kernel/encoder.cpp ../../kernel/cache_trace.cpp)
target_link_libraries(qwen4_kernel_parts PUBLIC qwen4_engine qwen4_media qwen4_vision nib_kernel)

# kernel_tests: the GPUs and folders it accepts, the options, prompts with forced calls, replies as the server's events.
# pictures_tests: prompts with pictures and videos, and the picture cache with an encoder on the processor.
# Both without a GPU; they need the model's configuration and tokenizer.
# pictures_identity: pictures and a video through the loaded model. GPU.
foreach(name kernel_tests pictures_tests pictures_identity)
    add_executable(qwen4_${name} ${name}.cpp)
    target_link_libraries(qwen4_${name} PRIVATE qwen4_kernel_parts)
    target_compile_definitions(qwen4_${name} PRIVATE QWEN4_MEDIA_DATA="${QWEN4_DIR}/tests/media/data/")
endforeach()
