# kern_draft_tests: qwen4_kern_draft on the real drafter, lm_head and embedding against a numpy reference on real
# target taps (fixture data/draft_cases.bin): ring cells, h, candidates, selector, drafts; slots batched equal each
# alone; commit groupings equal; graph = plain launches; time per pass against the byte model.
add_executable(qwen4_kern_draft_tests draft_tests.cu ../fixture.h)
target_link_libraries(qwen4_kern_draft_tests PRIVATE qwen4_kern_draft)
target_compile_options(qwen4_kern_draft_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(qwen4_kern_draft_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# draft_probe: the drafter inside the engine (one-row greedy rounds with the block in every round): drafts kept per
# block and the tokens per round of a loop that always offers 7. Loads the model.
add_executable(qwen4_draft_probe draft_probe.cpp)
target_link_libraries(qwen4_draft_probe PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_draft_probe PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# think_probe: drafts while the model thinks ("think, then code" prompts, sampled like the server): drafts offered /
# kept and tok/s while it thinks and while it answers (gen), or every draft slot tested (all7). Loads the model.
add_executable(qwen4_think_probe think_probe.cpp)
target_link_libraries(qwen4_think_probe PRIVATE qwen4_engine qwen4_text)
# batch_probe: several requests at once through engine::Batch (up to 16): total tok/s, drafts kept, rows per round
# (speed), the round-time table T(slots, rows) of the batch planner (rounds), and decode after a long prompt (long:
# raw/14 of tests/golden); lattice / cutdata: data for a study of cutting the draft tree after layer 5. Loads the model.
add_executable(qwen4_batch_probe batch_probe.cpp)
target_link_libraries(qwen4_batch_probe PRIVATE qwen4_engine qwen4_text nib_json)
target_compile_definitions(qwen4_batch_probe PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# tree_sim: replays think_probe trace files (the drafter's output at every position) under the window rule with and
# without a draft tree at the first position; a model of the round time, no GPU.
add_executable(qwen4_tree_sim tree_sim.cpp)
target_link_libraries(qwen4_tree_sim PRIVATE qwen4_engine)
