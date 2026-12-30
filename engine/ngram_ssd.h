// ngram_ssd.h - the PLE n-gram table on the SSD (the option ngram-ssd): a 4 KiB page cache over the
// checkpoint's shard files, unbuffered reads from a pool of reader threads, and assembly of the 16 rows per token into
// a caller-owned staging buffer that the GPU's staged gather reads. No CUDA here: the page cache is plain aligned host
// memory; only the staging buffer, owned by the engine (mapped), is read by the GPU. Layer 1 never runs without its
// rows: prepare() returns only when every page it needs is resident and every row is assembled.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>

#include "names.h"
#include "kern/ple/ple.h"

namespace fp4::model {
class TensorIndex;
struct TextConfig;
}  // namespace fp4::model

namespace fp4::engine {

// Totals since open and the last prepare() call.
struct NgramSsdTotals {
    uint64_t pages_requested = 0;   // 4 KiB page touches (a spanning row counts 2)
    uint64_t pages_hit = 0;         // served from the cache
    uint64_t ssd_reads = 0;         // 4 KiB pages read from the files
    uint64_t wait_us = 0;           // host time inside prepare() (hash, reads, assembly)
    uint64_t last_requested = 0;    // the same four for the last prepare() call
    uint64_t last_hit = 0;
    uint64_t last_reads = 0;
    uint64_t last_wait_us = 0;
};

class NgramSsd {
public:
    // idx/cfg: the checkpoint (headers only, never read by this class); c: the PLE hash constants the engine
    // already holds; cache_mib: the page cache in MiB (256 pages per MiB, 64..65536). Fails when the shards are
    // not all there, differ in size or do not add up to ple::kTableRows.
    static Result<std::unique_ptr<NgramSsd>> open(const model::TensorIndex& idx, const model::TextConfig& cfg,
                                                  const ple::Consts& c, int cache_mib);
    ~NgramSsd();

    NgramSsd(const NgramSsd&) = delete;
    NgramSsd& operator=(const NgramSsd&) = delete;

    // Hashes rows[0..n) (Row{id,prev1,prev2}), brings every 4 KiB page they touch into the cache (unbuffered reads by
    // the reader threads, all waited on), and writes the 16 rows of row j, 128 bytes each, to staging + j * 2048 + h *
    // 128. On an error the staging is incomplete and the caller must not launch.
    Result<void> prepare(const ple::Row* rows, int n, uint8_t* staging);

    void totals(NgramSsdTotals* out) const;
    int pages() const;   // cache slots (cache_mib * 256)

private:
    NgramSsd() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::engine
