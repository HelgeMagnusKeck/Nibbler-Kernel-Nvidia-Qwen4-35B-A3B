# kern_moe_tests: qwen4_kern_moe on the real weights of layers 0 and 20 against gen_moe.py's numpy reference
# (data/moe_L*.bin), row identity, a PDL graph, and time per layer against the byte model.
add_executable(qwen4_kern_moe_tests moe_tests.cu)
target_link_libraries(qwen4_kern_moe_tests PRIVATE qwen4_kern_moe)
target_compile_options(qwen4_kern_moe_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_kern_moe_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
