# kern_gdn_tests: the Gated DeltaNet kernels against an FP64 reference (fixtures from make_fixture.py), window and
# commit bit-identity with single rows, a CPU twin of the step, then us per layer and state GB/s. qwen4_kern_prod: the
# passes over rows whose bytes the prompt scan writes itself.
add_executable(qwen4_kern_gdn_tests kern_gdn_tests.cu)
target_link_libraries(qwen4_kern_gdn_tests PRIVATE qwen4_kern_gdn qwen4_kern_prod)
target_compile_options(qwen4_kern_gdn_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_kern_gdn_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
