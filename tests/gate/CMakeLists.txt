# The quality gate and the tests of the faster forms' kernels.
# k8_tests: K8 (kern/prod/k8.h) on real checkpoint matrices - quantization, bit identity against K0 on the
# expanded weights, many-row paths, speed. Reads the checkpoint directly (tests/kern/prod/kt.h).
add_executable(qwen4_k8_tests k8_tests.cu)
target_link_libraries(qwen4_k8_tests PRIVATE qwen4_kern_prod)
target_compile_options(qwen4_k8_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_k8_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# gate_run: the engine in score mode over a set of texts -> a score file. Loads the model.
add_executable(qwen4_gate_run gate_run.cpp)
target_link_libraries(qwen4_gate_run PRIVATE qwen4_engine nib_json)
target_compile_definitions(qwen4_gate_run PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# gate_probe: checks of the gate's tooling (score mode == decode path, fresh state per document) and traces of the
# decode path (free or forced routing) behind the gate's bounds. Loads the model.
add_executable(qwen4_gate_probe gate_probe.cpp)
target_link_libraries(qwen4_gate_probe PRIVATE qwen4_engine nib_json)
target_compile_definitions(qwen4_gate_probe PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# moe8_tests: the MoE block with the shared expert as K8 (kStageShared) on layer 0: exact scale path,
# row identity in moe() and moe_prompt(), error against BF16, speed. Reads the checkpoint directly (kt.h).
add_executable(qwen4_moe8_tests moe8_tests.cu)
target_link_libraries(qwen4_moe8_tests PRIVATE qwen4_kern_moe qwen4_kern_prod)
target_compile_options(qwen4_moe8_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_moe8_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# w4_calib: calibration statistics for the 4-bit side file (QWEN4_W4_HESS): a text corpus through the prompt chunks,
# then the input Hessians of every matrix in it to a folder. Loads the model.
add_executable(qwen4_w4_calib w4_calib.cpp)
target_link_libraries(qwen4_w4_calib PRIVATE qwen4_engine qwen4_text)
