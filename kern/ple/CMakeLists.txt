# qwen4_kern_ple: layer 1's PLE block: n-gram gather and the mix kernel (gate, norms, conv over the
# position ring, H'). The key/value products between them are fp4::kern::prod (kern/prod).
# Uses kern/hc/device.cuh (shared device helpers of the hc and ple families).
add_library(qwen4_kern_ple STATIC ple.cu ple.h stage.cpp)
target_link_libraries(qwen4_kern_ple PUBLIC CUDA::cudart_static)
target_compile_options(qwen4_kern_ple PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xptxas=-v>)
