# kern_hc_tests: hyper-connection reads on real checkpoint modules against gen_hc.py's float64 reference, row
# identity across window sizes, speed per read. Fixture: data/hc_cases.bin (python -I tests/kern/hc/gen_hc.py).
add_executable(qwen4_kern_hc_tests hc_tests.cu ../fixture.h)
target_link_libraries(qwen4_kern_hc_tests PRIVATE qwen4_kern_hc qwen4_kern_moe qwen4_kern_prod)
target_compile_definitions(qwen4_kern_hc_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
