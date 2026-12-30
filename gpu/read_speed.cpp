// read_speed.cpp - how fast the GPU reads a piece of memory: tells where it lies, and what a pass can cost at best.
#include <algorithm>

#include "gpu/kernels.h"
#include "gpu/read_speed.h"
#include "sdk/nvidia/device.h"
#include "sdk/nvidia/stream.h"

namespace fp4::gpu {

Result<double> read_gbps(const void* p, size_t bytes, cudaStream_t stream, int reps) {
    auto timer = EventTimer::create();
    if (!timer) return std::unexpected(timer.error());
    double best = 1e30;
    for (int r = 0; r <= reps; ++r) {
        FP4_TRY(timer->start(stream));
        FP4_CUDA(enqueue_read(p, bytes, device().sms, stream));
        FP4_TRY(timer->stop(stream));
        auto ms = timer->ms();
        if (!ms) return std::unexpected(ms.error());
        if (r > 0) best = std::min(best, *ms);   // run 0 warms up
    }
    FP4_CUDA(cudaStreamSynchronize(stream));
    return static_cast<double>(bytes) / (best * 1e6);
}

}  // namespace fp4::gpu
