# qwen4_kern_draft: the DFlash 2 drafter on the GPU: commit into the rings, block of 8 rows through
# 5 layers, candidates through qwen4_kern_head, selector lattice and greedy walk. Products through qwen4_kern_prod.
# --fmad=false: the same contraction in every kernel.
add_library(qwen4_kern_draft STATIC draft.cu rows.cu draft.h)
target_link_libraries(qwen4_kern_draft PUBLIC qwen4_kern_head qwen4_kern_prod)
target_compile_options(qwen4_kern_draft PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
