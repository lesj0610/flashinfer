/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Host-only scratch layout of the SM90 FP4 MoE (no CUDA): the one place of the byte counts that
// fp4_moe_sm90.cu (run), prep.cuh (the prep workspace) and the CUTLASS binding's workspace size
// query for SM90 NVFP4 share.
#pragma once

#include <cstddef>
#include <cstdint>

namespace flashinfer {
namespace fp4_sm90 {
namespace moe_layout {

constexpr size_t kAlign = 256;
constexpr int kPrepChunk = 1024;   // routing entries per prep sort CTA
constexpr int kMaxSkLocks = 1024;  // 512 locks for GEMM1 + 512 locks for GEMM2 (4 KiB total)
// Bytes a query adds so that a 128 B aligned buffer holds the scratch from a kAlign boundary.
constexpr size_t kQueryLead = 128;
constexpr int kMinN = 8, kMaxN = 256;  // n bounds of supported tactics
// Every N supported by fp4_moe_sm90.cu's kShapes[] (including non-power-of-two N).
constexpr int kQueryNs[] = {8, 16, 24, 32, 40, 48, 64, 72, 80, 88, 96, 112, 128, 256};

inline size_t align_up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

inline int max_tiles_of(int rows, int n, int num_local_experts) {
  const int bound = (rows + n - 1) / n + num_local_experts;
  return bound < rows ? bound : rows;
}

// B tile bytes of one GEMM: max_tiles n-tiles x ceil(K / 128) K tiles x n rows x 256 B (FP16 / BF16
// B), or x 128 B for the e4m3 B of the k32 wgmma (Cfg::kQ8; b_tile_byte8).
inline size_t b_tiles_bytes(int max_tiles, int k, int n, bool q8 = false) {
  return size_t(max_tiles) * size_t((k + 127) / 128) * size_t(n) * (q8 ? 128 : 256);
}

// Dynamic sort chunk size for routed multi-CTA prep: smaller chunks (256 / 512) increase SM
// parallelism and collapse prep_scatter to 1-2 rounds on mid-batch sizes (M=256..2048), while
// keeping num_chunks <= 64 on large batches.
inline int prep_chunk_size(int64_t total) {
  if (total <= 8192) return 256;
  if (total <= 16384) return 512;
  return kPrepChunk;
}

// Monotonically non-decreasing upper bound on the chunk count for any routed call with <= total
// expanded rows, so a workspace sized for max_tokens safely serves every smaller token count.
inline int64_t prep_workspace_chunks(int64_t total) {
  if (total <= 0) return 0;
  int64_t const c_min = (total + 255) / 256;
  int64_t const c_cap = c_min < 32 ? c_min : 32;
  int64_t const c_big = (total + kPrepChunk - 1) / kPrepChunk;
  return c_big > c_cap ? c_big : c_cap;
}

// Bytes of the prep workspace of a routed prep: int32 per (sort chunk, local expert).
inline size_t prep_workspace_bytes(int tokens, int top_k, int num_local_experts) {
  int64_t const total = int64_t(tokens) * top_k;
  int64_t const chunks = prep_workspace_chunks(total);
  return size_t(chunks * num_local_experts) * sizeof(int32_t);
}

// The tile list of GEMM1 and of GEMM1's B tiles (n = n1) is the first set of arrays; the second set
// (expert_tile_base2 .. num_tiles2) is GEMM2's own list when n2 != n1 and takes no bytes otherwise.
struct Layout {
  size_t expert_offset, expert_tile_base, permuted_src, tile_expert, tile_n0, num_tiles;
  size_t tok1, tok2, x_tiles, act, x2_tiles, prep;
  size_t expert_tile_base2, tile_expert2, tile_n02, num_tiles2;
  size_t sk_locks, sk_buf, sk_buf_bytes;
  size_t total;
};

// Wait-free Stream-K partial-accumulator scratch bytes:
// Each partial slice (bid, sk_idx) writes private slot (bid + sk_idx) < active_g + sk_tiles - 1,
// where active_g <= min(sk_tiles * k_units, grid_max). Bound active_g by min(bound_tiles * max_k,
// kMaxPerGemm) and sk_tiles by min(bound_tiles, kMaxPerGemm), capped at kCap (32 MiB), without
// assuming a fixed GPU SM count.
inline size_t sk_partials_bytes(int max_tiles, int max_tiles2, int hidden, int inter, int n1,
                                int n2) {
  const int mt = max_tiles > max_tiles2 ? max_tiles : max_tiles2;
  if (mt <= 0) return 0;
#if defined(FP4_SM90_W4A16) || (defined(FP4_SM90_F16) && FP4_SM90_F16 == 0)
  const int k_unit = 128;
#else
  const int k_unit = (n1 >= 24 || n2 >= 24) ? 64 : 128;
#endif
  const int max_k = ((hidden > inter ? hidden : inter) + k_unit - 1) / k_unit;
  if (max_k < 2) return 0;
  const int max_m = (2 * inter > hidden ? 2 * inter : hidden);
  const size_t max_m_tiles = size_t((max_m + 127) / 128);
  const size_t bound_tiles = size_t(mt) * max_m_tiles;
  constexpr size_t kMaxPerGemm = size_t(kMaxSkLocks / 2);
  const size_t sk_tiles = bound_tiles < kMaxPerGemm ? bound_tiles : kMaxPerGemm;
  const size_t prod_k = bound_tiles * size_t(max_k);
  const size_t active_g = prod_k < kMaxPerGemm ? prod_k : kMaxPerGemm;
  const size_t sk_slots = active_g + sk_tiles - 1;
  const size_t max_n = size_t(n1 > n2 ? n1 : n2);
  const size_t raw = sk_slots * size_t(256) * max_n * sizeof(float);
  constexpr size_t kCap = size_t(32) * 1024 * 1024;
  return raw < kCap ? raw : kCap;
}

// n1 / n2: the n of GEMM1 / GEMM2. x_tiles are n1 tiles, act and x2_tiles (GEMM2's B tiles) n2
// tiles.
inline Layout make_layout(int64_t tokens_, int64_t top_k_, int64_t num_local_experts_,
                          int64_t hidden_, int64_t inter_, int64_t n1_, int64_t n2_,
                          bool per_token) {
  const int tokens = static_cast<int>(tokens_), top_k = static_cast<int>(top_k_);
  const int num_local_experts = static_cast<int>(num_local_experts_);
  const int k = static_cast<int>(hidden_), inter = static_cast<int>(inter_);
  const int n = static_cast<int>(n1_), n2 = static_cast<int>(n2_);
  const bool cross = n != n2;
  const int max_tiles = max_tiles_of(tokens * top_k, n, num_local_experts);
  const int max_tiles2 = max_tiles_of(tokens * top_k, n2, num_local_experts);
  const size_t rows = size_t(tokens) * top_k;
  const size_t experts = size_t(num_local_experts) + 1;
  Layout l{};
  size_t at = 0;
  auto take = [&at](size_t bytes) {
    const size_t off = at;
    at += align_up(bytes);
    return off;
  };
  l.expert_offset = take(experts * 4);
  l.expert_tile_base = take(experts * 4);
  l.permuted_src = take(rows * 4);
  l.tile_expert = take(size_t(max_tiles) * 4);
  l.tile_n0 = take(size_t(max_tiles) * 4);
  l.num_tiles = take(4);
#if defined(FP4_SM90_W4A16)
  // W4A16 (BF16 activations, no token scales): no tok1 region; tok2 holds the routing weight
  // of each GEMM2 row under kW4a16FusedFinalize
  l.tok1 = at;
  l.tok2 = take(per_token ? rows * 4 : 0);
#else
  l.tok1 = take(per_token ? rows * 4 : 0);
  l.tok2 = take(per_token ? rows * 4 : 0);
#endif
  l.x_tiles = take(b_tiles_bytes(max_tiles, k, n));
  // per token: BF16 GEMM1 rows for row_quant; per tensor: GEMM2 B tiles written by GEMM1
  l.act = take(per_token ? rows * size_t(inter) * 2 : b_tiles_bytes(max_tiles2, inter, n2));
  l.x2_tiles = take(per_token ? b_tiles_bytes(max_tiles2, inter, n2) : 0);
  l.prep = take(prep_workspace_bytes(tokens, top_k, num_local_experts));
  l.expert_tile_base2 = take(cross ? experts * 4 : 0);
  l.tile_expert2 = take(cross ? size_t(max_tiles2) * 4 : 0);
  l.tile_n02 = take(cross ? size_t(max_tiles2) * 4 : 0);
  l.num_tiles2 = take(cross ? 4 : 0);
  l.sk_locks = take(tokens > 0 ? size_t(kMaxSkLocks) * sizeof(int32_t) : 0);
  l.sk_buf_bytes = tokens > 0 ? sk_partials_bytes(max_tiles, max_tiles2, k, inter, n, n2) : 0;
  l.sk_buf = take(l.sk_buf_bytes);
  l.total = at;
  return l;
}

// Raw-code boundary (Cfg::kRaw): one routed GEMM of a call that takes pre-quantized NVFP4
// activations, so G1 (k = hidden) and G2 (k = intermediate) each have their own layout. Beside the
// B tiles, the E4M3 activation scales sit in compact tiles of n * 8 bytes per (n-tile, K tile).
// An e4m3 (Cfg::kQ8) tile keeps four u16 scales and a flag per row and K tile instead (b_sa_byte8).
inline size_t sa_tiles_bytes(int max_tiles, int k, int n, bool q8 = false) {
  return size_t(max_tiles) * size_t((k + 127) / 128) * size_t(n) * (q8 ? 9 : 8);
}

struct LayoutRaw {
  size_t expert_offset, expert_tile_base, permuted_src, tile_expert, tile_n0, num_tiles;
  size_t tok, x_tiles, sa_tiles, prep, total;
};

// tok: FP32 per expanded row (the gathered per-row scale of the activations), when with_tok.
inline LayoutRaw make_layout_raw(int64_t tokens_, int64_t top_k_, int64_t num_local_experts_,
                                 int64_t k_, int64_t n_, bool with_tok, bool q8 = false) {
  const int tokens = static_cast<int>(tokens_), top_k = static_cast<int>(top_k_);
  const int num_local_experts = static_cast<int>(num_local_experts_);
  const int k = static_cast<int>(k_), n = static_cast<int>(n_);
  const int max_tiles = max_tiles_of(tokens * top_k, n, num_local_experts);
  const size_t rows = size_t(tokens) * top_k;
  const size_t experts = size_t(num_local_experts) + 1;
  LayoutRaw l{};
  size_t at = 0;
  auto take = [&at](size_t bytes) {
    const size_t off = at;
    at += align_up(bytes);
    return off;
  };
  l.expert_offset = take(experts * 4);
  l.expert_tile_base = take(experts * 4);
  l.permuted_src = take(rows * 4);
  l.tile_expert = take(size_t(max_tiles) * 4);
  l.tile_n0 = take(size_t(max_tiles) * 4);
  l.num_tiles = take(4);
  l.tok = take(with_tok ? rows * 4 : 0);
  l.x_tiles = take(b_tiles_bytes(max_tiles, k, n, q8));
  l.sa_tiles = take(sa_tiles_bytes(max_tiles, k, n, q8));
  l.prep = take(prep_workspace_bytes(tokens, top_k, num_local_experts));
  l.total = at;
  return l;
}

// A caller's buffer of one call: the layout, then src_permuted (int32 [rows]) and y
// ([rows, hidden] of out_bytes), each kAlign-aligned, when the call does not return them.
struct Scratch {
  size_t src_off, y_off, end;
};

inline Scratch scratch_layout(size_t layout_bytes, size_t rows, size_t hidden, size_t out_bytes,
                              bool carve_src, bool carve_y) {
  Scratch s{};
  size_t at = align_up(layout_bytes);
  s.src_off = at;
  if (carve_src) at += align_up(rows * 4);
  s.y_off = at;
  if (carve_y) at += align_up(rows * hidden * out_bytes);
  s.end = at;
  return s;
}

// The bytes that hold every execution variant a query's inputs do not tell apart: each pair
// (n1, n2), per-token or per-tensor, src_permuted and y both carved, plus kQueryLead.
inline size_t query_bytes(int64_t max_tokens, int64_t top_k, int64_t num_local_experts,
                          int64_t hidden, int64_t inter, int64_t out_bytes) {
  size_t most = 0;
  for (int n1 : kQueryNs) {
    for (int n2 : kQueryNs) {
      for (int per_token = 0; per_token < 2; ++per_token) {
        const Layout l = make_layout(max_tokens, top_k, num_local_experts, hidden, inter, n1, n2,
                                     per_token != 0);
        const Scratch s = scratch_layout(l.total, size_t(max_tokens) * size_t(top_k),
                                         size_t(hidden), size_t(out_bytes), true, true);
        if (s.end > most) most = s.end;
      }
    }
  }
  return kQueryLead + most;
}

}  // namespace moe_layout
}  // namespace fp4_sm90
}  // namespace flashinfer
