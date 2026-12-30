# kern_prod_tests: qwen4_kern_prod against a CPU double sum on real checkpoint matrices, row identity, PDL chains, and
# speed against the byte model. kt.h is shared with tests/kern/moe and tests/kern/head.
add_executable(qwen4_kern_prod_tests prod_tests.cu kt.h)
target_link_libraries(qwen4_kern_prod_tests PRIVATE qwen4_kern_prod)
target_compile_options(qwen4_kern_prod_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_kern_prod_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
