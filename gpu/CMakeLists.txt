# This kernel's own part of the GPU helpers: facts of its chip (chip.h), the kernel that ends a round and the
# read-speed probe (kernels.cu, read_speed.cpp), and the broken kernel forms that measure what a part costs (probe.h).
add_library(qwen4_gpu STATIC kernels.cu read_speed.cpp kernels.h chip.h probe.h probe.cuh)
target_link_libraries(qwen4_gpu PUBLIC nib_nvidia)
