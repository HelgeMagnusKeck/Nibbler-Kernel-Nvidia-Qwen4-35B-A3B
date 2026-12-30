# The vision tower: the model.visual.* weights from the checkpoint, all steps on our own kernels (the products in
# gemm.cu). Needs qwen4_gpu, qwen4_model.
add_library(qwen4_vision STATIC
    tower.cpp
    kernels.cu
    attention.cu
    gemm.cu
    tower.h
    kernels.h
)
target_link_libraries(qwen4_vision PUBLIC qwen4_gpu qwen4_model)
