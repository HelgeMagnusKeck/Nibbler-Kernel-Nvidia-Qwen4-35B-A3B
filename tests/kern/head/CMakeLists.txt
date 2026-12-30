# kern_head_tests: qwen4_kern_head on the real lm_head: logits against a CPU double sum, selection against a CPU sort,
# the tie rule, row identity, a PDL graph, and time per call against the byte model.
add_executable(qwen4_kern_head_tests head_tests.cu)
target_link_libraries(qwen4_kern_head_tests PRIVATE qwen4_kern_head)
target_compile_options(qwen4_kern_head_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_kern_head_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# kern_head2_tests: the screened head (head2.h): conversion against the host reference, head_screen (screened top-K ==
# full two-plane top-K), logit error against the BF16 head and float64, row identity, fallback rows, speed per pass.
add_executable(qwen4_kern_head2_tests head2_tests.cu)
target_link_libraries(qwen4_kern_head2_tests PRIVATE qwen4_kern_head qwen4_kern_draft)
target_compile_options(qwen4_kern_head2_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_kern_head2_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# head2_study: host only, no GPU: survivors of a lighter head screen (NVFP4 / 2-bit) under provable bounds.
add_executable(qwen4_head2_study head2_study.cu)
target_link_libraries(qwen4_head2_study PRIVATE qwen4_kern_head)
target_compile_definitions(qwen4_head2_study PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
