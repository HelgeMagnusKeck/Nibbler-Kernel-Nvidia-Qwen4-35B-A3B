# From the frames of a picture or a video to the vision tower's input: sizes, sampling, resize, patches. CPU only.
add_library(qwen4_media STATIC
    plan.cpp
    resize.cpp
    patches.cpp
    media.h
    internal.h
)
target_link_libraries(qwen4_media PUBLIC nib_api)
