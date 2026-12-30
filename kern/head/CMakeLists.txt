# qwen4_kern_head: the output head for 1..32 rows: head.cu the full BF16 lm_head product through qwen4_kern_prod, then
# argmax, log-sum-exp and top-k with log-probabilities per row; head2.cu the two-plane head; screen3.cu its 3-bit screen.
# --fmad=false: the same contraction in every kernel.
add_library(qwen4_kern_head STATIC head.cu head.h head2.cu head2.h screen3.cu)
target_link_libraries(qwen4_kern_head PUBLIC qwen4_kern_prod)
target_compile_options(qwen4_kern_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
