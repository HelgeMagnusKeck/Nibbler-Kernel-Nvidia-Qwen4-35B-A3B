// vision.cpp - the picture cache, the thread the vision tower runs on, and the way from a prompt's media to its rows
// (vision.h). The cache is one block of the GPU's memory, handed out first-fit. A piece belongs to whoever holds it: the
// cache, and every prompt that uses it, so what a running request reads is never given away.
#include "kernel/vision.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "sdk/sys/linux.h"
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "chat/hash.h"

namespace qwen4 {

using namespace nibbler;
namespace media = fp4::media;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// ---- the memory ------------------------------------------------------------------------------------------------------

// Which rows are free. It outlives the memory as long as somebody still holds a piece.
struct Pool {
    std::mutex mutex;
    int64_t rows = 0, used = 0;
    std::map<int64_t, int64_t> free;   // first row -> how many

    int64_t take(int64_t n) {   // the first row; -1: no piece is large enough
        std::lock_guard lock(mutex);
        const auto it = std::ranges::find_if(free, [&](const auto& piece) { return piece.second >= n; });
        if (it == free.end()) return -1;
        const auto [first, size] = *it;
        free.erase(it);
        if (size > n) free.emplace(first + n, size - n);
        used += n;
        return first;
    }
    void give(int64_t first, int64_t n) {
        std::lock_guard lock(mutex);
        used -= n;
        auto it = free.emplace(first, n).first;
        if (const auto next = std::next(it); next != free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free.erase(next);
        }
        if (it != free.begin()) {
            if (const auto before = std::prev(it); before->first + before->second == it->first) {
                before->second += it->second;
                free.erase(it);
            }
        }
    }
};

// A piece of the memory; it goes back with its last owner, on whatever thread that is.
struct Block {
    Block(std::shared_ptr<Pool> from, int64_t first_row, int64_t n, uint16_t* at)
        : pool(std::move(from)), first(first_row), rows(n), data(at) {}
    ~Block() { pool->give(first, rows); }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    std::shared_ptr<Pool> pool;
    int64_t first, rows;
    uint16_t* data;
};

// Blocks by key, the latest used first. One that a prompt holds is never dropped: it would free nothing.
class Cache {
public:
    Cache(std::shared_ptr<Pool> pool, uint16_t* memory) : pool_(std::move(pool)), memory_(memory) {}

    std::shared_ptr<Block> find(uint64_t key) {
        std::lock_guard lock(mutex_);
        const auto it = entries_.find(key);
        if (it == entries_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second.at);
        return it->second.block;
    }

    // Room for `n` rows, dropping what was not used for the longest time. Null when all of it is in use.
    std::shared_ptr<Block> allocate(int64_t n) {
        std::lock_guard lock(mutex_);
        for (;;) {
            if (const int64_t first = pool_->take(n); first >= 0)
                return std::make_shared<Block>(pool_, first, n, memory_ + first * kRowWidth);
            auto victim = order_.end();
            for (auto it = order_.end(); it != order_.begin() && victim == order_.end();)
                if (entries_.at(*--it).block.use_count() == 1) victim = it;
            if (victim == order_.end()) {
                ++full_;
                return nullptr;
            }
            const auto entry = entries_.find(*victim);
            rows_ -= entry->second.block->rows;
            entries_.erase(entry);
            order_.erase(victim);
            ++evictions_;
        }
    }

    // Keeps `block` under `key` and returns it, or the one another prompt has put there meanwhile.
    std::shared_ptr<Block> insert(uint64_t key, std::shared_ptr<Block> block) {
        std::lock_guard lock(mutex_);
        if (const auto it = entries_.find(key); it != entries_.end()) {
            order_.splice(order_.begin(), order_, it->second.at);
            return it->second.block;
        }
        order_.push_front(key);
        rows_ += block->rows;
        entries_.emplace(key, Entry{block, order_.begin()});
        return block;
    }

    void add_to(VisionStats& s) const {
        std::lock_guard lock(mutex_);
        s.entries = entries_.size(), s.rows_cached = static_cast<uint64_t>(rows_);
        s.evictions = evictions_, s.full = full_;
        std::lock_guard pool_lock(pool_->mutex);
        s.rows_used = static_cast<uint64_t>(pool_->used), s.rows = static_cast<uint64_t>(pool_->rows);
    }

private:
    struct Entry {
        std::shared_ptr<Block> block;
        std::list<uint64_t>::iterator at;
    };
    std::shared_ptr<Pool> pool_;
    uint16_t* memory_;
    mutable std::mutex mutex_;
    std::list<uint64_t> order_;
    std::unordered_map<uint64_t, Entry> entries_;
    int64_t rows_ = 0;
    uint64_t evictions_ = 0, full_ = 0;
};

// ---- the thread ------------------------------------------------------------------------------------------------------

// The encoder runs on this one thread; prepare() hands it a call and waits.
class Worker {
public:
    Worker(PictureEncoder& encoder, Turns* turns) : encoder_(encoder), turns_(turns), thread_([this] { loop(); }) {}
    ~Worker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }

    Result<> run(const float* patches, std::span<const media::Grid> grids, std::span<uint16_t* const> out) {
        Call call{patches, grids, out, {}, false};
        std::unique_lock lock(mutex_);
        calls_.push_back(&call);
        wake_.notify_all();
        wake_.wait(lock, [&] { return call.done; });
        return std::move(call.result);
    }

private:
    struct Call {
        const float* patches;
        std::span<const media::Grid> grids;
        std::span<uint16_t* const> out;
        Result<> result;
        bool done;
    };
    void loop() {
#ifdef _WIN32
        SetThreadDescription(GetCurrentThread(), L"nibbler-vision");
#else
        sys::name_thread("nibbler-vision");
#endif
        std::unique_lock lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || !calls_.empty(); });
            if (calls_.empty()) return;
            Call* call = calls_.front();
            calls_.pop_front();
            lock.unlock();
            Result<> r;
            {
                Turn turn(turns_);
                r = encoder_.encode(call->patches, call->grids, call->out);
            }
            lock.lock();
            call->result = std::move(r);
            call->done = true;
            wake_.notify_all();
        }
    }

    PictureEncoder& encoder_;
    Turns* const turns_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Call*> calls_;
    bool stop_ = false;
    std::thread thread_;
};

}  // namespace

uint64_t span_key(bool video, uint64_t content, const media::Grid& grid, int32_t group, int64_t frame0, int64_t frame1) {
    const uint64_t words[8] = {content,
                               video ? 1u : 0u,
                               static_cast<uint64_t>(grid.t),
                               static_cast<uint64_t>(grid.h),
                               static_cast<uint64_t>(grid.w),
                               static_cast<uint64_t>(group),
                               static_cast<uint64_t>(frame0),
                               static_cast<uint64_t>(frame1)};
    return fp4::chat::hash64(words, sizeof words);
}

struct Vision::Impl {
    std::unique_ptr<PictureEncoder> encoder;   // the last to go
    std::string description;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    std::unique_ptr<Cache> cache;
    std::unique_ptr<Worker> worker;
    mutable std::mutex mutex;   // for stats
    VisionStats stats;

    // Everything one call of prepare() counts, added at its end whatever the outcome.
    struct Count {
        Impl& vision;
        VisionStats s;
        ~Count() {
            std::lock_guard lock(vision.mutex);
            VisionStats& to = vision.stats;
            to.prompts += s.prompts, to.pictures += s.pictures, to.videos += s.videos, to.spans += s.spans;
            to.hits += s.hits, to.misses += s.misses;
            to.encoder_calls += s.encoder_calls, to.encoder_rows += s.encoder_rows;
            to.encoder_ms += s.encoder_ms, to.read_ms += s.read_ms;
        }
    };

    // Makes the rows of the spans `missing` of one picture or video, in blocks of their own.
    Result<> encode(const QwenPrompt& p, uint32_t k, std::span<const size_t> missing,
                    std::vector<std::shared_ptr<Block>>& blocks, VisionStats& count) {
        const PromptMedia& m = p.media[k];
        const int64_t patch_rows = m.plan.group_rows();
        if (patch_rows > encoder->max_patch_rows())
            return fail("it takes {} patches, more than the {} the model was loaded for: send it smaller, or start the server "
                        "with a larger --image-max-pixels", patch_rows, encoder->max_patch_rows());
        for (const size_t s : missing) {
            blocks[s] = cache->allocate(patch_rows / 4);
            if (!blocks[s])
                return fail(Fault::busy, "the picture cache is full with the pictures of running requests: try again when they "
                                         "are done, or start the server with a larger --image-cache-mib");
        }
        std::vector<int32_t> groups;
        for (const size_t s : missing) groups.push_back(static_cast<int32_t>(p.spans[s].group));
        auto t = Clock::now();
        const auto patches = media::read_patches(*m.source, m.plan, groups);
        count.read_ms += ms_since(t);
        if (!patches) return fail_with("it could not be read", patches.error());

        // Groups that follow each other go through the tower together, as many as fit.
        const auto most = static_cast<size_t>(encoder->max_patch_rows() / patch_rows);
        std::vector<media::Grid> grids;
        std::vector<uint16_t*> out;
        for (size_t i = 0, n = 0; i < missing.size(); i += n) {
            grids.clear(), out.clear();
            for (n = 0; i + n < missing.size() && n < most && groups[i + n] == groups[i] + static_cast<int32_t>(n); ++n) {
                grids.push_back({1, m.plan.grid.h, m.plan.grid.w});
                out.push_back(blocks[missing[i + n]]->data);
            }
            t = Clock::now();
            const auto r = worker->run(patches->values.get() + static_cast<int64_t>(i) * patch_rows * media::kRowValues, grids, out);
            count.encoder_ms += ms_since(t);
            ++count.encoder_calls;
            if (!r) return fail(Fault::broken, "the vision tower failed: {}", r.error().message);
            count.encoder_rows += n * static_cast<uint64_t>(patch_rows / 4);
        }
        return {};
    }
};

Vision::Vision(std::unique_ptr<PictureEncoder> encoder, Turns* turns) : impl_(std::make_unique<Impl>()) {
    Impl& v = *impl_;
    v.encoder = std::move(encoder);
    v.description = v.encoder->describe();
    v.pool->rows = v.encoder->rows();
    v.pool->free.emplace(0, v.pool->rows);
    v.cache = std::make_unique<Cache>(v.pool, v.encoder->memory());
    v.worker = std::make_unique<Worker>(*v.encoder, turns);
}

Vision::~Vision() = default;

bool Vision::prepared(const QwenPrompt& p) const { return p.rows.size() == p.spans.size() && p.rows_from == impl_->pool; }
const std::string& Vision::description() const { return impl_->description; }

Result<> Vision::prepare(QwenPrompt& p, bool cache) {
    Impl& v = *impl_;
    p.rows.clear();
    p.rows_from.reset();
    if (p.spans.empty()) return {};
    const auto& last = p.spans.back();
    if (static_cast<size_t>(last.cell) + static_cast<size_t>(last.gh) * static_cast<size_t>(last.gw) + 4 > p.tokens.size())
        return fail("the prompt ends right after a picture: it needs at least 4 tokens of text behind the last picture or video");

    int64_t rows = 0;
    for (const auto& s : p.spans) rows += int64_t{s.gh} * s.gw;
    if (rows > v.pool->rows)
        return fail("the request's pictures and videos take {} tokens ({} MiB), more than the picture cache holds ({} tokens): "
                    "send fewer or smaller ones, or start the server with a larger --image-cache-mib",
                    rows, (rows * kRowBytes + (1 << 20) - 1) >> 20, v.pool->rows);

    Impl::Count count{v, {}};
    count.s.prompts = 1, count.s.spans = p.spans.size();
    std::vector<uint64_t> keys;
    std::vector<std::shared_ptr<Block>> blocks;
    for (const auto& s : p.spans) {
        const PromptMedia& m = p.media[s.media];
        const bool video = m.source->kind == MediaKind::video;
        const int64_t* frames = m.plan.frames.data() + 2 * size_t{s.group};
        keys.push_back(span_key(video, m.source->content, m.plan.grid, static_cast<int32_t>(s.group), video ? frames[0] : -1,
                                video ? frames[1] : -1));
        blocks.push_back(cache ? v.cache->find(keys.back()) : nullptr);
        ++(blocks.back() ? count.s.hits : count.s.misses);
    }
    for (uint32_t k = 0; k < p.media.size(); ++k) {
        ++(p.media[k].source->kind == MediaKind::video ? count.s.videos : count.s.pictures);
        std::vector<size_t> missing;
        for (size_t s = 0; s < p.spans.size(); ++s)
            if (p.spans[s].media == k && !blocks[s]) missing.push_back(s);
        if (missing.empty()) continue;
        if (const auto r = v.encode(p, k, missing, blocks, count.s); !r) return fail_with(p.media[k].name, r.error());
        if (cache)
            for (const size_t s : missing) blocks[s] = v.cache->insert(keys[s], std::move(blocks[s]));
    }
    for (size_t s = 0; s < p.spans.size(); ++s)
        p.rows.push_back({static_cast<int32_t>(p.spans[s].cell), p.spans[s].gh, p.spans[s].gw, keys[s], blocks[s]->data, blocks[s]});
    p.rows_from = v.pool;
    return {};
}

VisionStats Vision::stats() const {
    VisionStats s;
    {
        std::lock_guard lock(impl_->mutex);
        s = impl_->stats;
    }
    impl_->cache->add_to(s);
    return s;
}

}  // namespace qwen4
