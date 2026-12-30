// PLE block of layer 1 with the n-gram embedding: three launches per pass (windows of up to 32 rows;
// prompt chunks of any size with stage_rows and gather_grid, prod_rows and mix_rows),
//   gather  ids -> 16 table rows per row (a hash of its last three ids) -> e, BF16 [rows][2048]
//   K, V    the two BF16 products on e (key_proj 8192 x 2048, value_proj 2048 x 2048): fp4::kern::prod
//           (kern/prod) with XFmt::x16 rows, n_live = nrows
//   mix     folds layer 0's MoE write into the streams (H = R + w y), gate, norms, the dilated causal conv over a
//           position ring, H' = H + (G + silu(A)) back into R.
// Rows are independent and their bits do not depend on the window; the ring by position needs no undo for rejected
// rows and no zeroing.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::ple {

inline constexpr int kHidden = 2048;
inline constexpr int kWidth = 8192;       // 4 streams
inline constexpr int kHeads = 16;         // 8 pair heads, 8 triple heads
inline constexpr int kRowBytes = 128;     // one table row: 128 E4M3 values
constexpr int code_scale_bytes(int bits) { return bits == 5 ? 4 : 8; }   // of a row of a 5- or 4-bit table (Gather::values)
constexpr int code_row_bytes(int bits) { return code_scale_bytes(bits) + 16 * bits; }
inline constexpr int kMaxRows = 16;       // rows per gather() / mix() call
inline constexpr int kMaxWindow = 32;     // rows per window call of mix_rows (one kernel, grid barrier)
inline constexpr int32_t kEos = 248044;   // the id that cuts the context and stands for "before the start"
inline constexpr uint64_t kTableRows = 160003584ull;   // the 128 shards joined in numeric order

// From the checkpoint: layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets, weight_scale.
struct Consts {
    uint64_t m[3];
    uint64_t P[kHeads];
    uint64_t O[kHeads];
    float scale;
};

// One row of the pass. prev1, prev2: the ids of positions pos - 1 and pos - 2 of the same sequence (from the
// window or the slot's committed ids; kEos before the start). The kernel applies the EOS cut itself.
struct Row {
    int32_t id, prev1, prev2;
    int32_t pos;    // position in the sequence, from 0
    int32_t slot;   // ring of the sequence
};

struct Gather {
    const uint8_t* table;    // [kTableRows][128] E4M3 (mapped host memory), shard k at rows k * 1250028 ..
    Consts c;
    const Row* rows;         // device or mapped
    const int32_t* nrows;    // live rows, read after the PDL wait (clamped to the call's cap)
    uint16_t* e;             // out: [rows][2048] BF16 bits of scale * E4M3 (exact in f32, rounded once)
    int32_t* g;              // optional out (tests): [rows][16] table rows
    // [rows][16][row bytes]: the table rows of every row, put there by the host (stage_rows; the option ngram-ssd). Non-null:
    // the hash is skipped and they come from here instead of `table` (the same bytes).
    const uint8_t* staged = nullptr;
    // A table in 5 or 4 bits (option ngram-bits): `table` holds rows of code_row_bytes(bits), 4
    // (5 bits) or 8 scale bytes (one per 32 or 16 values), the low 4 bits of the 128 codes (value i in byte i / 2, even i
    // in the low nibble) and, of 5, the fifth bits (value i in bit i % 8 of byte i / 8). values [256 << bits] is the BF16
    // value of every scale byte and code. c.scale is not read. nullptr: E4M3.
    const uint16_t* values = nullptr;
    int bits = 8;
};
cudaError_t gather(const Gather& a, cudaStream_t stream, bool pdl = true);   // up to kMaxRows rows
// Up to ncap rows (any ncap >= 1: windows and prompt chunks), one CTA per row.
cudaError_t gather_rows(const Gather& a, int ncap, cudaStream_t stream, bool pdl = true);
// The same rows and bits with a grid of up to `ctas` CTAs that walk the rows (4 rows in flight per thread): prompt chunks. The
// form that reads staged rows of a 5- or 4-bit table.
cudaError_t gather_grid(const Gather& a, int ncap, int ctas, cudaStream_t stream, bool pdl = true);

// The host's side (stage.cpp). A row's 16 table rows lie on as many pages, and the GPU walks to pages in the computer's memory
// nearly one after the other (9-10 M table rows/s, whatever the grid): for a prompt chunk one CPU core is faster.
void table_rows(const Consts& c, const Row& r, uint64_t (&g)[kHeads]);   // the hash of the kernels: their numbers
// The table rows (row_bytes each) of rows[0 .. n) from the table in host memory to staged [n][16][row_bytes], by the calling
// thread.
void stage_rows(const Consts& c, const uint8_t* table, int row_bytes, const Row* rows, int n, uint8_t* staged);

struct Weights {             // BF16 bits as stored
    const uint16_t* norm_key;     // [8192], gain - 1
    const uint16_t* norm_query;   // [8192]
    const uint16_t* norm_conv;    // [8192]
    const uint16_t* conv;         // conv1d.weight [8192][1][4]
};

struct Mix {
    Weights w;
    const Row* rows;
    const int32_t* nrows;
    float* R;                // [rows][8192] streams before layer 0's MoE write; out: H' (layer 1's input streams)
    const float* y;          // [rows][2048] layer 0's MoE output (nullptr: R already holds H)
    const float* w_in;       // [rows][4] its injection weights (the w_out of layer 0's MoE read)
    float* K;                // [rows][8192] key_proj(e), f32; a call of more than ring_rows - 9 rows leaves other values in it
    const float* V;          // [rows][2048] value_proj(e), f32
    float* ring;             // [slots][ring_rows][8192] N by position; never needs zeroing
    int32_t ring_rows;       // >= 9 + the largest window (41 for 32 rows); more rows per call may come than the ring has
    void* work;              // workspace_bytes(), zeroed once (grid barrier)
    // The engine's 8-bit prompt chunks (as hc.h Read::R16): the streams as BF16 bits [rows][8192]
    // (16-byte aligned) in place of R, which is then not touched. H = bf16(fma(w_in, bf16(y), R)) (y null: H = R),
    // H' rounded once (RN) to BF16 when stored; the rest in f32 as without it. Other bits than with R. nullptr: R in f32.
    uint16_t* R16 = nullptr;
    const uint16_t* y16 = nullptr;   // with R16: y as BF16 bits [rows][2048] (16-byte aligned) in place of y
};
size_t workspace_bytes();
cudaError_t setup();         // once, before capture: checks that the grids with a barrier are resident as a whole
cudaError_t mix(const Mix& a, cudaStream_t stream, bool pdl = true);   // up to kMaxRows rows
// Up to ncap rows. ncap <= kMaxWindow: one kernel, the rows of the slots in any order as long as each slot's come in
// position order. Larger ncap (wide windows, prompt chunks): the rows of a slot must be neighbours with consecutive
// positions; a few windows up to 4 kMaxWindow rows, else one kernel that reads every row once, and a second one that
// brings the last ring_rows positions of each slot into its ring if the call may hold more. Same bits per row.
cudaError_t mix_rows(const Mix& a, int ncap, cudaStream_t stream, bool pdl = true);

}  // namespace fp4::ple
