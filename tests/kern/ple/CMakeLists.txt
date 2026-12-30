# kern_ple_tests: layer 1's PLE block on real checkpoint weights and n-gram rows in a full-size (19.07 GiB) mapped
# host table, with the K/V products of kern/prod, against gen_ple.py's float64 reference; token-by-token vs windows with rejected rows and two slots,
# bit for bit; speed for 1 and 8 rows. Fixture: data/ple_cases.bin (python -I -B tests/kern/ple/gen_ple.py).
add_executable(qwen4_kern_ple_tests ple_tests.cu ../fixture.h)
target_link_libraries(qwen4_kern_ple_tests PRIVATE qwen4_kern_ple qwen4_kern_prod)
target_compile_definitions(qwen4_kern_ple_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
