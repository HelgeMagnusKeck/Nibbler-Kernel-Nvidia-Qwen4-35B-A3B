# The QSA kernel family: the full-attention layers' norms, rotation, KV append, indexer (group keys, scores, top-k)
# and attention over the selected cells. CUDA runtime only.
add_library(qwen4_kern_qsa STATIC qsa.cu share.cu dense.cu stream.cu stream8.cu attn.cuh half.cuh share_f16.cuh
            stream.cuh lists.cuh qsa.h)
# No contraction by the compiler; every FMA is an explicit __fmaf_rn, so all paths share one arithmetic.
target_compile_options(qwen4_kern_qsa PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
