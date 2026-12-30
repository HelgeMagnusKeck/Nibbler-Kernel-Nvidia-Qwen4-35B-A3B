# The model description: config.json values, the safetensors tensor index, the layer plan, the matrix description.
# Standard library, Win32 and nib_json only (names.h is header-only).
add_library(qwen4_model STATIC
    config.cpp
    safetensors.cpp
    model.h
)
target_link_libraries(qwen4_model PUBLIC nib_json)
