// encoder.cpp - the vision tower as the picture cache uses it (vision.h): vision/ on a stream of its own, and the picture
// cache's memory on the GPU.
#include <format>
#include <vector>

#include "kernel/vision.h"
#include "sdk/nvidia/device.h"
#include "sdk/nvidia/stream.h"
#include "vision/tower.h"

namespace qwen4 {

using namespace nibbler;
namespace vision = fp4::vision;

namespace {

class GpuEncoder final : public PictureEncoder {
public:
    static Result<std::unique_ptr<PictureEncoder>> open(const std::string& folder, const VisionSettings& s) {
        static_assert(vision::kOut == kRowWidth && fp4::media::kRowValues == vision::kRow);
        NIBBLER_TRY(gpu::attach());
        std::unique_ptr<GpuEncoder> e(new GpuEncoder);
        auto stream = gpu::Stream::create();   // the engine's rounds go first: their stream has the highest priority
        if (!stream) return std::unexpected(stream.error());
        e->stream_ = std::move(*stream);
        vision::TowerOptions o;
        o.model_dir = std::u8string(folder.begin(), folder.end());
        o.max_rows = static_cast<int>(s.patch_rows());
        auto tower = vision::Tower::load(o, e->stream_.get());
        if (!tower) return std::unexpected(tower.error());
        e->tower_ = std::move(*tower);
        e->rows_ = s.cache_rows;
        const int64_t bytes = s.cache_rows * kRowBytes;
        NIBBLER_CUDA(cudaMalloc(&e->memory_, static_cast<size_t>(bytes)));
        const vision::MemoryUse m = e->tower_->memory();
        e->held_ = static_cast<int64_t>(m.weights + m.workspace) + bytes;
        gpu::note_held(e->held_, 0);
        return e;
    }
    ~GpuEncoder() override {
        (void)stream_.sync();
        if (memory_) cudaFree(memory_);
        gpu::note_held(-held_, 0);
    }

    uint16_t* memory() const override { return static_cast<uint16_t*>(memory_); }
    int64_t rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return tower_->max_rows(); }
    std::string describe() const override {
        constexpr double kGiB = 1 << 30;
        const vision::MemoryUse m = tower_->memory();
        return std::format("weights {:.2f} GiB, work memory {:.2f} GiB for {} patches, picture cache {} MiB, loaded in {:.1f} s",
                           static_cast<double>(m.weights) / kGiB, static_cast<double>(m.workspace) / kGiB, tower_->max_rows(),
                           rows_ * kRowBytes >> 20, tower_->load_seconds());
    }

    Result<> encode(const float* patches, std::span<const fp4::media::Grid> grids, std::span<uint16_t* const> out) override {
        grids_.clear();
        for (const auto& g : grids) grids_.push_back({g.t, g.h, g.w});
        const auto rows = tower_->encode(patches, false, grids_, stream_.get());
        if (!rows) return std::unexpected(rows.error());
        const uint16_t* from = tower_->output();   // valid until the next call: copied to their places in the cache
        for (size_t i = 0; i < grids_.size(); ++i) {
            const int64_t n = vision::tokens_of(grids_[i]);
            NIBBLER_CUDA(cudaMemcpyAsync(out[i], from, static_cast<size_t>(n * kRowBytes), cudaMemcpyDeviceToDevice, stream_.get()));
            from += n * kRowWidth;
        }
        return stream_.sync();   // `patches` is the caller's, and the engine reads rows that are complete
    }

private:
    GpuEncoder() = default;
    gpu::Stream stream_;
    std::unique_ptr<vision::Tower> tower_;
    void* memory_ = nullptr;
    int64_t rows_ = 0, held_ = 0;
    std::vector<vision::Grid> grids_;
};

}  // namespace

Result<std::unique_ptr<PictureEncoder>> open_encoder(const std::string& folder, const VisionSettings& settings) {
    return GpuEncoder::open(folder, settings);
}

}  // namespace qwen4
