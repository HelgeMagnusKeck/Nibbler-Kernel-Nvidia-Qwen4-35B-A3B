# engine_mrope_tests: the three-axis positions of engine/mrope.cpp against a reference's (mrope_cases.txt), the chunk
# table, the cache keys. CPU only, no model.
add_executable(qwen4_engine_mrope_tests mrope_tests.cpp)
target_link_libraries(qwen4_engine_mrope_tests PRIVATE qwen4_engine_mrope)
target_compile_definitions(qwen4_engine_mrope_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_memplan_tests: the start's memory plan (engine/memplan.h) on made-up machines: the auto KV and snapshot
# pools, the pinned-RAM test against the free RAM and the GPU's shared segment, the GPU share advice, the retry rule.
# CPU only, no model.
add_executable(qwen4_engine_memplan_tests memplan_tests.cpp)
target_link_libraries(qwen4_engine_memplan_tests PRIVATE qwen4_engine_memplan)

# engine_sha256_tests (Linux only): the Linux build's SHA-256 (engine/sha256_linux.h) on the standard's example
# messages, every length and split against a plain C++ SHA-256, the speed; with a file name, that file's checksum.
# CPU only, no model.
if(NOT WIN32)
    add_executable(qwen4_engine_sha256_tests sha256_tests.cpp)
    target_link_libraries(qwen4_engine_sha256_tests PRIVATE qwen4_engine_sha256)
endif()

# engine_readorder_tests: the read order (engine/read_order.h): shortest rest first, ties by arrival, the ageing cap
# against a stream of shorter reads, the sibling that leads a shared prefix, the mean wait against arrival order, on a
# model of the batch's reads. CPU only, no model.
add_executable(qwen4_engine_readorder_tests readorder_tests.cpp)
target_link_libraries(qwen4_engine_readorder_tests PRIVATE nib_nvidia)

# engine_routes_tests: the model view's host parts (engine/route_rows.h, engine/routes.h): which window row's
# experts belong to which token, and the route log's since rules, ring and seqlocks. CPU only, no model.
add_executable(qwen4_engine_routes_tests routes_tests.cpp)
target_link_libraries(qwen4_engine_routes_tests PRIVATE nib_nvidia)

# engine_media_tests: a GPU smoke test of the image path of the Core: the test form's bit identity, a real grid read in
# pieces, chunks and windows to the same state, the refusals. Loads the model: --model-dir and --w4-file.
add_executable(qwen4_engine_media_tests media_tests.cpp)
target_link_libraries(qwen4_engine_media_tests PRIVATE qwen4_engine CUDA::cudart_static)

# engine_vision_probe: a measurement, not a test - the engine's sensitivity on a vision fixture (tests/forward/fixtures)
# to its KV cell format and to one-step moves of the image rows (KL per region and cell). Loads the model.
add_executable(qwen4_engine_vision_probe vision_probe.cpp)
target_link_libraries(qwen4_engine_vision_probe PRIVATE qwen4_engine nib_json CUDA::cudart_static)
target_compile_definitions(qwen4_engine_vision_probe PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_wide_tests: wide copy rounds - on a Core with 128-row rounds, every request's tokens and the slot's state equal
# those of the same request in rounds of at most 32 rows, greedy and sampled, through Generator::round and
# engine::Batch. Loads the model.
add_executable(qwen4_engine_wide_tests wide_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_wide_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_engine_wide_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_salt_tests: RequestSpec::cache_salt through fp4::Engine - different salts never share cached cells
# (Finish::cached_tokens 0), the same salt and unsalted repeats do, greedy replies equal cold and cached; and
# RequestSpec::cache_prompt false reads cold and keeps nothing. Loads the model.
add_executable(qwen4_engine_salt_tests salt_tests.cpp)
target_link_libraries(qwen4_engine_salt_tests PRIVATE qwen4_engine qwen4_text)

# engine_hostcache_tests: the conversation cache's host tier: copy rates (no model); a conversation resumed from pinned
# RAM gives the same tokens and state as one resumed from the GPU pool; time to first token and the decode speed of
# another request while a restore runs; evict: a full snapshot pool gives single entries of idle conversations before
# whole ones. Loads the model (except copy).
add_executable(qwen4_engine_hostcache_tests hostcache_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_hostcache_tests PRIVATE qwen4_engine nib_json qwen4_text CUDA::cudart_static)
target_compile_definitions(qwen4_engine_hostcache_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_predict_tests: RequestSpec::prediction - lookup: PromptLookup's side text (no model); engine: an edit with and
# without the prediction through fp4::Engine gives the same tokens (greedy, and sampled with a fixed seed under
# QWEN4_SPEC=match), counts the kept drafts from it, and the conversation cache keeps the real tokens. The engine part
# loads the model.
add_executable(qwen4_engine_predict_tests predict_tests.cpp)
target_link_libraries(qwen4_engine_predict_tests PRIVATE qwen4_engine qwen4_text)

# engine_lookup_tests: the lookup policy learning from rounds it did not draft: WindowPolicy::judge against the
# policy's own update, and the trap it ends (a 16+ class that one refusal left below 8-row DFlash rounds). CPU only, no
# model.
add_executable(qwen4_engine_lookup_tests lookup_tests.cpp)
target_link_libraries(qwen4_engine_lookup_tests PRIVATE qwen4_engine)

# engine_ngram_ssd_tests: --ngram-ssd. `cpu`: the staged rows equal the file's rows (no GPU); `gpu --ssd 0|1 --out F`
# then `compare A B`: the table pinned and on the SSD give the same logits bits and tokens.
add_executable(qwen4_engine_ngram_ssd_tests ngram_ssd_tests.cpp)
target_link_libraries(qwen4_engine_ngram_ssd_tests PRIVATE qwen4_engine qwen4_text CUDA::cudart_static)
target_compile_definitions(qwen4_engine_ngram_ssd_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_snapvictim_tests: which snapshot entry a full pool gives up before a whole idle conversation
# (engine/snap_victim.h, ConvCache::alloc_snap): the ranks, the entry each idle conversation keeps, what
# is never taken, and a model of the cache's bookkeeping with 12 agents on 32 entries. CPU only, no model.
add_executable(qwen4_engine_snapvictim_tests snapvictim_tests.cpp)
target_link_libraries(qwen4_engine_snapvictim_tests PRIVATE nib_nvidia)

# engine_reopen_tests: engines opened after the first in one process - the server's retry after a start out of memory
# (QWEN4_TEST_OPEN_OOM=graphs|arena makes the first start fail) and a plain second Engine::open read 8,192 / 4,096 /
# 1,000 tokens and write 8 greedy tokens with the first engine's tokens, logprobs and alternatives, bit for bit. Loads
# the model.
add_executable(qwen4_engine_reopen_tests reopen_tests.cpp)
target_link_libraries(qwen4_engine_reopen_tests PRIVATE qwen4_engine qwen4_text)
target_compile_definitions(qwen4_engine_reopen_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_grammar_tests: structured output's masks with toy grammars: `cpu` the toys against a brute-force scan (no GPU);
# `single` Generator::round on one slot (every token allowed, the toy's text, drafts kept, greedy / rs / match,
# logprobs, after_think, on_trigger, call names, costs); `batch` a constrained and a free slot, the free one as alone;
# `rsdist` a measurement of rs against match under a mask; `ultra` single with ultra's lossy acceptance and block
# verification. Loads the model (except cpu).
add_executable(qwen4_engine_grammar_tests grammar_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_grammar_tests PRIVATE qwen4_engine nib_json qwen4_text qwen4_chat CUDA::cudart_static)
target_compile_definitions(qwen4_engine_grammar_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")

# engine_diskcache_tests: the conversation cache's disk store through fp4::Engine: `identity` - the turn after a
# restart from the stored conversation gives the tokens, logprobs and cached count of the same turn without the restart;
# files of another fingerprint, short or damaged ones are deleted. `speed N` - the stop's time, the file size, the first
# token after the restart from the store and cold. Loads the model twice.
add_executable(qwen4_engine_diskcache_tests diskcache_tests.cpp)
target_link_libraries(qwen4_engine_diskcache_tests PRIVATE qwen4_engine qwen4_text)
target_compile_definitions(qwen4_engine_diskcache_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# engine_kvvmm_tests: on-demand KV memory (CoreOptions::kv_on_demand) - no pool memory after the start, memory that
# grows with the pages and goes back with kv_trim, a read that finishes by evicting idle conversations when the pool
# may not grow (Core::set_kv_map_cap), and the same tokens, cached counts and states as the fixed pool (the default) bit
# for bit. Loads the model twice.
add_executable(qwen4_engine_kvvmm_tests kvvmm_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_kvvmm_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_engine_kvvmm_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# engine_kvroom_tests: prompts that arrive together while the pool is full - the reads that share a window or a chunk make
# room for all their pages; without room only a request ends, never the batch. Loads the model twice.
add_executable(qwen4_engine_kvroom_tests kvroom_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_kvroom_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_engine_kvroom_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# engine_ahead_tests: reading ahead - after a reply with thinking the next turn of a client that drops the thinking finds
# the answer in the cache, with every prompt in the fast form and with short ones in the exact one; pieces of 256 tokens
# leave the state of one long read. Loads the model twice.
add_executable(qwen4_engine_ahead_tests ahead_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_ahead_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_engine_ahead_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
# engine_repeat_tests: exact repeats - on a Core in the server's form, a prompt sent again resumes from the entry its
# first read left at its end (P - 1 tokens cached) with that read's tokens and state, greedy and sampled with a seed,
# and the no-cache read's; with such entries off it reads the rest again. Prints the time to the first token of a
# repeat, on and off. Loads the model.
add_executable(qwen4_engine_repeat_tests repeat_tests.cpp ../forward/common.h)
target_link_libraries(qwen4_engine_repeat_tests PRIVATE qwen4_engine nib_json qwen4_text)
target_compile_definitions(qwen4_engine_repeat_tests PRIVATE FP4_REPO_DIR="${QWEN4_DIR}")
