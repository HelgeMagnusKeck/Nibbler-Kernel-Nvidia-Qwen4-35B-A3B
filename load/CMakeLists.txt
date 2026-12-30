# The loader: safetensors -> device block and mapped host memory, unbuffered overlapped reads, conversion on the GPU
# (routed experts into fragment order). Needs qwen4_gpu and qwen4_model.
if(WIN32)
    set(qwen4_load_reader reader.cpp)
else()
    set(qwen4_load_reader reader_linux.cpp)
endif()
add_library(qwen4_load STATIC
    plan.cpp
    loader.cpp
    ${qwen4_load_reader}
    convert.cu
    ngram_codes.cpp
    loader.h
    reader.h
    convert.h
    fragment.h
    ngram_codes.h
)
target_link_libraries(qwen4_load PUBLIC qwen4_gpu qwen4_model)
