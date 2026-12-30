// read_speed.h - how fast the GPU reads a piece of memory.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "names.h"

namespace fp4::gpu {

// Reads `bytes` at `p` with every SM and nothing else, `reps` times after a warm-up, and returns the best rate in GB/s.
Result<double> read_gbps(const void* p, size_t bytes, cudaStream_t stream, int reps = 5);

}  // namespace fp4::gpu
