# qwen4_kern_prod: the matrix products (BF16, NVFP4 and int8 weights in fragment order) for 1..32 rows and for prompt
# chunks, as host launches (prod.h, k8.h) and as device building blocks for other kernel families (prod_core.cuh).
# --fmad=false: no device code may contract differently in two kernels.
add_library(qwen4_kern_prod STATIC prod.cu layout.cpp k8.cu k8r.cu k8m.cu k8tma.cu mx8.cu sc5.cu prod.h prod_core.cuh tile_core.cuh rows_core.cuh ptx.cuh k8.h k8r.h k8m.h k8m.cuh k8_core.cuh tma.cuh wht.cuh mx8.h sc5.h)
target_link_libraries(qwen4_kern_prod PUBLIC CUDA::cudart_static)
target_compile_options(qwen4_kern_prod PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
