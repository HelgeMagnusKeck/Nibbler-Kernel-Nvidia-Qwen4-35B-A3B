# qwen4_kern_hc: the hyper-connection reads: one kernel per read with the write folded in, embedding
# rows into the four streams, the final mixer; three paths with the same bits per row: hc.cu (up to 8 rows),
# window.cu (up to 32 rows), chunk.cu (prompt chunks); e4m3.cu: the 8-bit weight format. --fmad=false: every fused
# multiply-add is written out.
add_library(qwen4_kern_hc STATIC hc.cu window.cu chunk.cu e4m3.cu hc.h chunk_fold.cuh common.cuh device.cuh)
target_compile_options(qwen4_kern_hc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xptxas=-v>)
