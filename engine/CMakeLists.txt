# qwen4_engine: the engine - forward pass and decode round for windows of 1..32 rows, one CUDA graph per bucket with PDL
# (core.cpp), the engine's own small kernels incl. the accept (kernels.cu), the host sampler, prompt-lookup drafts
# (lookup.cpp), edit copy (edit_copy.cpp), the cross-request copy corpus (corpus.cpp), one request on a slot
# (generate.cpp), the conversation cache (cache.cpp) and its disk store (cache_disk.cpp, disk_store.cpp), several
# requests at once (batch.cpp), fp4::Engine of engine/engine_api.h (engine.cpp) and where the library's lines go
# (log.cpp).
# qwen4_engine_mrope: the three-axis positions of images and video and their cache keys (mrope.h), pure host code
add_library(qwen4_engine_mrope STATIC mrope.cpp mrope.h)
# qwen4_engine_memplan: the start's memory plan (memplan.h): pool sizes, the pinned-RAM test, the GPU share advice; pure
# host code, so its tests run without CUDA
add_library(qwen4_engine_memplan STATIC memplan.cpp memplan.h)
target_link_libraries(qwen4_engine_memplan PUBLIC nib_nvidia)

# qwen4_engine_sha256 (Linux only): SHA-256 on the Arm SHA2 instructions for the side file's checksum (sha256_linux.h);
# Windows asks CNG (bcrypt) in core.cpp. A library of its own, so its test runs without CUDA.
if(NOT WIN32)
    add_library(qwen4_engine_sha256 STATIC sha256_linux.cpp sha256_linux.h)
endif()

add_library(qwen4_engine STATIC core.cpp kernels.cu score.cu sampler.cpp lookup.cpp edit_copy.cpp corpus.cpp policy.cpp generate.cpp
            cache.cpp cache_disk.cpp disk_store.cpp batch.cpp engine.cpp log.cpp log.h
            core.h kernels.h sampler.h cache.h disk_store.h batch.h ngram_ssd.h ngram_ssd.cpp
            lookup.h edit_copy.h corpus.h policy.h generate.h)
target_link_libraries(qwen4_engine PUBLIC qwen4_engine_mrope qwen4_engine_memplan qwen4_load qwen4_kern_prod qwen4_kern_hc qwen4_kern_gdn qwen4_kern_qsa qwen4_kern_moe
                      qwen4_kern_ple qwen4_kern_head qwen4_kern_draft qwen4_chat)
if(NOT WIN32)
    target_link_libraries(qwen4_engine PUBLIC qwen4_engine_sha256)
endif()
target_compile_options(qwen4_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
