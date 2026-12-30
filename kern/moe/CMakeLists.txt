# qwen4_kern_moe: the MoE block for windows and prompt chunks (router, top-8, routed NVFP4 experts, shared expert,
# combine) as PDL kernels built on qwen4_kern_prod's products.
# --fmad=false: every product and epilogue must contract the same way in every kernel.
add_library(qwen4_kern_moe STATIC moe.cu moe.h k4x2.cuh moe_sum.cuh moe_sum_experts.cuh)
target_link_libraries(qwen4_kern_moe PUBLIC qwen4_kern_prod)
target_compile_options(qwen4_kern_moe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
