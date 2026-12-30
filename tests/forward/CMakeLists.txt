# forward_tests: the whole forward pass - ref_match against the reference fixtures (forced and free routing),
# golden_safe on tests/golden, the free greedy run through fp4::Engine, the window identity of the decode round and
# drafted == undrafted output (window_tests.cpp), the prompt path's identity and speed (prompt_tests.cpp), the
# conversation cache and parallel requests (batch_tests.cpp), the engine's own ends of the thinking (think_tests.cpp).
# Loads the model.
add_executable(qwen4_forward_tests forward_tests.cpp window_tests.cpp prompt_tests.cpp batch_tests.cpp think_tests.cpp common.h)
target_link_libraries(qwen4_forward_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_forward_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# tree_tests: the draft tree - output with leaves in every drafted round equals undrafted output, single and parallel,
# and the state after a request equals the drafted run without leaves.
add_executable(qwen4_tree_tests tree_tests.cpp common.h)
target_link_libraries(qwen4_tree_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_tree_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# spec_tests: speculative sampling (the rule "rs") - the accept rule's token frequencies against the target's
# distribution on synthetic rows (stat, no model), block verification's completed sequences against the target (block,
# no model), the drafter's draws against its q (draw), the option through Batch with the cache (engine).
add_executable(qwen4_spec_tests spec_tests.cpp common.h)
target_link_libraries(qwen4_spec_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_spec_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
