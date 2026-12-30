// stage.cpp - the host's side of the gather: the hash of ple.cu's kernels, and table rows copied out of the table for
// Gather::staged.
#include "kern/ple/ple.h"

#include <algorithm>
#include <cstring>
#ifdef _WIN32
#include <intrin.h>
#endif

namespace fp4::ple {
namespace {

inline void prefetch_line(const uint8_t* p) {
#ifdef _WIN32
    __prefetch(p);
#else
    __builtin_prefetch(p);
#endif
}

}  // namespace

// Heads 0-7 hash (id, prev1), heads 8-15 (id, prev1, prev2), where prev2 is EOS when prev1 is EOS. Same arithmetic as the
// device hash in ple.cu (table_row).
void table_rows(const Consts& c, const Row& r, uint64_t (&g)[kHeads]) {
    const uint64_t x0 = static_cast<uint32_t>(r.id), c1 = static_cast<uint32_t>(r.prev1);
    const uint64_t c2 = r.prev1 == kEos ? static_cast<uint64_t>(kEos) : static_cast<uint32_t>(r.prev2);
    const uint64_t mixed2 = (x0 * c.m[0]) ^ (c1 * c.m[1]);
    const uint64_t mixed3 = mixed2 ^ (c2 * c.m[2]);
    for (int h = 0; h < 8; ++h) g[h] = mixed2 % c.P[h] + c.O[h];
    for (int h = 8; h < kHeads; ++h) g[h] = mixed3 % c.P[h] + c.O[h];
}

void stage_rows(const Consts& c, const uint8_t* table, int row_bytes, const Row* rows, int n, uint8_t* staged) {
    // Nearly every table row lies on a page of its own. The rows of kAhead tokens are asked for before the first of them is
    // copied, so that their page walks and cache misses run side by side.
    constexpr int kAhead = 16;
    const size_t rb = static_cast<size_t>(row_bytes);
    uint64_t g[kAhead][kHeads];
    for (int j0 = 0; j0 < n; j0 += kAhead) {
        const int m = std::min(kAhead, n - j0);
        for (int j = 0; j < m; ++j) {
            table_rows(c, rows[j0 + j], g[j]);
            for (const uint64_t r : g[j]) {
                const uint8_t* p = table + r * rb;
                prefetch_line(p), prefetch_line(p + rb / 2), prefetch_line(p + rb - 1);   // every line of it
            }
        }
        for (int j = 0; j < m; ++j)
            for (const uint64_t r : g[j]) std::memcpy(staged, table + r * rb, rb), staged += rb;
    }
}

}  // namespace fp4::ple
