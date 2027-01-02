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
// Weight (A) side of the SM90 FP4 GEMM: kernel row -> native physical row, scale and code byte
// offsets of every AFmt, the A part of a pipeline stage, the producer loads and the consumer
// fragment reads.
//
// Kernel rows. Non-gated: kernel row = logical row q. Gated GEMM1: in each 16-row group b, row t
// (t < 8) is gate[i] and row t + 8 is up[i] with i = 8 * b + t, so one thread's rows g and g + 8
// of a wgmma fragment are the gate / up pair of the same output column.
//
// Stage A layout (kernel rows r in [0, CTA_M) of the tile starting at kernel row m0):
//   codes  CTA_M rows x 64 bytes (K 128), 64-byte swizzle (TMA CU_TENSOR_MAP_SWIZZLE_64B, box
//          inner = swizzle span): 16-byte chunk j of tile row rho sits at rho * 64 +
//          ((j ^ ((rho >> 1) & 3)) << 4). Tile row rho = a_smem_row(r) is the TMA fill order
//          (TRTLLM rows are loaded in logical order through a 5D view of the row permutation).
//   scales CTA_M * 8 bytes. Row r's scales of this K tile at r * 8 (E4M3: 8 bytes, UE8M0: 4).
//   (n2)   the producer re-stages the above into 64-row blocks of 4608 bytes (blocked layout):
//          [0, 4096) codes: warp w at w * 1024, plane p at + p * 512, lane l at + l * 16, word i
//          = W8 of k16 step 4p + i; [4096, 4608) scales: warp w at + w * 128, group g at + g * 16,
//          bytes 2s / 2s + 1 = scale of rows g / g + 8 for k16 step s (UE8M0: 32-block s).
#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "fp4_sm90/params.cuh"
#include "fp4_sm90/wgmma.cuh"
#include "tvm_ffi_utils.h"

#ifndef FP4_SM90_HD
#define FP4_SM90_HD __host__ __device__ __forceinline__
#endif

namespace flashinfer {
namespace fp4_sm90 {

// ---------------------------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------------------------
FP4_SM90_HD constexpr bool afmt_trtllm(AFmt f) {
  return f == AFmt::kNvfp4TrtllmShuffled || f == AFmt::kMxfp4TrtllmShuffled ||
         f == AFmt::kMxfp8TrtllmShuffled || f == AFmt::kMxfp8TrtllmBlocked;
}

FP4_SM90_HD constexpr bool afmt_sf128x4(AFmt f) {
  return f == AFmt::kNvfp4TrtllmShuffled || f == AFmt::kNvfp4Swz128x4 ||
         f == AFmt::kMxfp4TrtllmShuffled || f == AFmt::kMxfp4Swz128x4 || afmt_fp8(f);
}

// TRTLLM row permutation (physical row of logical row q) and its inverse.
FP4_SM90_HD int trtllm_perm(int q) { return (q / 32) * 32 + 8 * (q % 4) + (q % 32) / 4; }
FP4_SM90_HD int trtllm_perm_inv(int p) { return (p / 32) * 32 + 4 * (p % 8) + (p % 32) / 8; }

// Gated kernel row -> (h, i): h = 1 gate (rows 0-7 of a 16-row group), 0 up (rows 8-15).
FP4_SM90_HD int gated_half(int r) { return (r & 15) < 8 ? 1 : 0; }
FP4_SM90_HD int gated_index(int r) { return 8 * (r >> 4) + (r & 7); }

// (i / g, i % g) for i >= 0, g > 0. The shipped pair_g values (16, 64) are powers of two, which
// take a shift and a mask instead of the integer division.
FP4_SM90_HD void group_split(int i, int g, int& q, int& rem) {
  if ((g & (g - 1)) == 0) {
#ifdef __CUDA_ARCH__
    q = i >> __popc(g - 1);
#else
    q = i >> __builtin_popcount(g - 1);
#endif
    rem = i & (g - 1);
  } else {
    q = i / g;
    rem = i - q * g;
  }
}

// Physical row of logical gated row (h, i) under `pair`.
FP4_SM90_HD int pair_phys_row(Pair pair, int half_rows, int pair_g, int h, int i) {
  switch (pair) {
    case Pair::kUpGateHalves:
      return h * half_rows + i;
    case Pair::kTrtllmW31:
      return trtllm_perm(2 * i + h);
    case Pair::kGroupInterleave: {
      int q, rem;
      group_split(i, pair_g, q, rem);
      return q * 2 * pair_g + h * pair_g + rem;
    }
    default:
      return -1;
  }
}

// Physical row of absolute kernel row r, -1 when it has none (past the logical rows).
FP4_SM90_HD int a_phys_row(const ASrc& a, AFmt f, bool gated, int r) {
  if (r < 0 || r >= a.rows) return -1;
  int p;
  if (gated) {
    const int i = gated_index(r);
    if (i >= a.half_rows) return -1;
    p = pair_phys_row(a.pair, a.half_rows, a.pair_g, gated_half(r), i);
  } else {
    p = afmt_trtllm(f) ? trtllm_perm(r) : r;
  }
  return p < a.rows_phys ? p : -1;
}

// Tile row (0 .. cta_m) that holds kernel row r of a tile (TMA / fallback fill order).
FP4_SM90_HD int a_smem_row(Pair pair, int pair_g, bool gated, int cta_m, int r) {
  if (!gated) return r;
  const int h = gated_half(r), i = gated_index(r);
  switch (pair) {
    case Pair::kTrtllmW31:
      return 2 * i + h;  // logical order q = 2i + h
    case Pair::kUpGateHalves:
      return h * (cta_m / 2) + i;  // up box, then gate box
    case Pair::kGroupInterleave:
      return (i / pair_g) * 2 * pair_g + h * pair_g + i % pair_g;
    default:
      return r;
  }
}

// ---------------------------------------------------------------------------------------------
// Scale and code byte offsets (per expert; add e * sf_expert_stride / e * codes_expert_stride).
// ---------------------------------------------------------------------------------------------
// Physical scale columns (layout pitch) and the columns that hold data of logical K.
FP4_SM90_HD int a_sf_cols(const ASrc& a, AFmt f) {
  return (a.k_phys + sf_block(f) - 1) / sf_block(f);
}
FP4_SM90_HD int a_sf_cols_valid(const ASrc& a, AFmt f) {
  return (a.k + sf_block(f) - 1) / sf_block(f);
}

FP4_SM90_HD int64_t sf128x4_offset(int r, int c, int cols) {
  return int64_t(r / 128) * ((cols + 3) / 4) * 512 + int64_t(c / 4) * 512 + (r % 32) * 16 +
         ((r % 128) / 32) * 4 + c % 4;
}

FP4_SM90_HD int64_t sf128x4_expert_bytes(int rows, int cols) {
  return int64_t((rows + 127) / 128 * 128) * ((cols + 3) / 4 * 4);
}

// a_sf_offset = a_sf_row_off(p) + a_sf_col_off(c): the row term does not depend on the K tile, so
// the producer computes it once per tile (ASfRows) and adds the column term per stage. A column
// index c that is a multiple of 4 keeps c % 4 = 0, which the 128x4 row term never carries.
FP4_SM90_HD int64_t a_sf_row_off(const ASrc& a, AFmt f, int p) {
  if (afmt_sf128x4(f)) {
    return int64_t(p / 128) * ((a_sf_cols(a, f) + 3) / 4) * 512 + (p % 32) * 16 +
           ((p % 128) / 32) * 4;
  }
  return int64_t(p) * a_sf_cols(a, f);  // linear [N, K / 16]
}

// Largest a_sf_row_off over the physical rows (508 is the largest in-block term of the 128x4
// layout).
FP4_SM90_HD int64_t a_sf_row_off_max(const ASrc& a, AFmt f) {
  const int64_t last = a.rows_phys > 0 ? a.rows_phys - 1 : 0;
  if (afmt_sf128x4(f)) return (last / 128) * ((a_sf_cols(a, f) + 3) / 4) * 512 + 508;
  return last * a_sf_cols(a, f);
}

FP4_SM90_HD int64_t a_sf_col_off(AFmt f, int c) {
  return afmt_sf128x4(f) ? int64_t(c / 4) * 512 + c % 4 : int64_t(c);
}

FP4_SM90_HD int64_t a_sf_offset(const ASrc& a, AFmt f, int p, int c) {
  return a_sf_row_off(a, f, p) + a_sf_col_off(f, c);
}

// Code bytes per physical row: two FP4 values or one FP8 value per byte. K-blocked formats: per
// row of one 128-value K block.
FP4_SM90_HD int64_t a_row_bytes(const ASrc& a, AFmt f) {
  if (afmt_kblocked(f)) return 128;
  return afmt_fp8(f) ? a.k_phys : a.k_phys / 2;
}

FP4_SM90_HD int64_t a_code_offset(const ASrc& a, AFmt f, int p, int k2) {
  return int64_t(p) * a_row_bytes(a, f) + k2;
}

// ---------------------------------------------------------------------------------------------
// Load modes (a function of ASrc only, so host and kernel agree).
// ---------------------------------------------------------------------------------------------
enum class ACodeLoad : uint8_t {
  kTma = 0,        // 3D map {row bytes, rows, expert}, one CTA_M-row box
  kTmaHalves = 1,  // Pair::kUpGateHalves: up map + gate map, two CTA_M / 2-row boxes
  kTmaTrtllm = 2,  // 5D view {bytes, q % 4, (q % 32) / 4, q / 32, expert} of the row permutation
  kCpAsync = 3,    // row bytes not a multiple of 16 or unaligned base: producer cp.async 8 B
};

enum class ASfLoad : uint8_t {
  kCp4 = 0,    // producer cp.async 4 B (128x4 words, aligned linear rows)
  kBytes = 1,  // linear SF with a pitch not a multiple of 4: byte loads + st.shared + arrive
};

// A table entry (ASfRows) that stands for no row.
constexpr uint32_t kSfNoRow = 0xFFFFFFFFu;

FP4_SM90_HD ACodeLoad a_code_load(const ASrc& a, AFmt f, bool gated) {
  const int64_t rb = a_row_bytes(a, f);
  const bool aligned = rb % 16 == 0 && (reinterpret_cast<uintptr_t>(a.codes) & 15) == 0 &&
                       a.codes_expert_stride % 16 == 0;
  if (!aligned) return ACodeLoad::kCpAsync;
  if (gated && a.pair == Pair::kUpGateHalves) return ACodeLoad::kTmaHalves;
  if (afmt_trtllm(f)) return ACodeLoad::kTmaTrtllm;
  return ACodeLoad::kTma;
}

FP4_SM90_HD ASfLoad a_sf_load(const ASrc& a, AFmt f) {
  if (f == AFmt::kNvfp4LinearSf &&
      (a_sf_cols(a, f) % 4 != 0 || (reinterpret_cast<uintptr_t>(a.sf) & 3) != 0 ||
       a.sf_expert_stride % 4 != 0)) {
    return ASfLoad::kBytes;
  }
  return ASfLoad::kCp4;
}

// kCp4 scales whose row terms, in 4-byte units, do not fit the 32-bit table below kSfNoRow (row
// terms of 16 GiB and more): the table keeps the physical row and the producer forms the row term
// with the 64-bit a_sf_row_off per stage. Narrower scales keep the unit table, whose entry is
// exact because every unit is at most the largest row term / 4.
FP4_SM90_HD bool a_sf_wide(const ASrc& a, AFmt f) {
  return a_sf_load(a, f) == ASfLoad::kCp4 && (a_sf_row_off_max(a, f) >> 2) >= int64_t(kSfNoRow);
}

FP4_SM90_HD bool a_code_load_is_tma(ACodeLoad m) {
  return m == ACodeLoad::kTma || m == ACodeLoad::kTmaHalves || m == ACodeLoad::kTmaTrtllm;
}

// AFmt::kNvfp4Swz128x4 scale bulk-copy eligibility: each 128-row x 8-scale (K=128) tile is a
// single contiguous, 16-byte-aligned 1024 B slice in 128x4-swizzled order when physical rows are
// bijective with tile rows (non-gated or Pair::kGroupInterleave with pair_g dividing 64), or for
// Pair::kUpGateHalves when half_rows is a multiple of 128 (with cta_m == 128, cta_n <= 32 loading
// both 128-row up/gate SF blocks and indexing the active 64-row half via a_sf_sub).
FP4_SM90_HD bool a_sf_bulk_ok(const ASrc& a, AFmt f, bool gated, int cta_m, int cta_n = 0,
                              bool k64 = false) {
  if (f != AFmt::kNvfp4Swz128x4) return false;
  if (a.rows_phys < a.rows || (a.rows % cta_m) != 0 || (a.rows_phys % 128) != 0) return false;
  if ((a.k % (k64 ? 64 : 128)) != 0 || a.k_phys != a.k) return false;
  if (((reinterpret_cast<uintptr_t>(a.sf) & 15u) != 0) || ((a.sf_expert_stride & 15) != 0)) {
    return false;
  }
  if (!gated) return true;
  if (a.pair == Pair::kUpGateHalves) {
    return ((a.half_rows % 128) == 0) &&
           (((cta_m / 2) % 128) == 0 || (cta_m == 128 && cta_n > 0 && cta_n <= 32));
  }
  return (a.pair == Pair::kGroupInterleave) && (a.pair_g > 0) && (a.pair_g <= 64) &&
         ((64 % a.pair_g) == 0);
}

// Stage A layout (forward-declared helpers below depend on ASmem<Cfg>::kSfHalfPair128).
template <class Cfg>
struct ASmem {
  static constexpr int kRowBytes = Cfg::kWideRow ? 128 : (Cfg::kK64 ? 32 : 64);
  static constexpr int kSfRowBytes = Cfg::kK256 ? 16 : (Cfg::kK64 ? 4 : 8);
  static constexpr int kCodeBytes = Cfg::kCtaM * kRowBytes;
  static constexpr int kSfOff = kCodeBytes;
  // Gated CTA_M == 128 (N <= 32) Pair::kUpGateHalves bulk-copies one 128-row SF block per half
  // (up + gate = 2 blocks) so 128x{8,16} K256 / 2-CTA G1 stay on the TMA+bulk fast path without
  // shrinking 128x256 S=3 stages.
  static constexpr bool kSfHalfPair128 = (Cfg::kCtaM == 128) && (Cfg::kN <= 32) &&
                                         epi_gated(Cfg::kEpi) &&
                                         (Cfg::kAFmt == AFmt::kNvfp4Swz128x4) &&
                                         (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw;
  static constexpr int kSfBytes =
      kSfHalfPair128 ? (2 * (Cfg::kK256 ? 2048 : 1024)) : (Cfg::kCtaM * kSfRowBytes);
  static constexpr int kNativeBytes = kCodeBytes + kSfBytes;
  static constexpr int kBlockBytes = 4608;  // (n2) 64 rows x K 128
  static constexpr int kPrepackOff = kNativeBytes;
  static constexpr int kPrepackBytes = Cfg::kCtaM / 64 * kBlockBytes;
  static constexpr int kBytes = kNativeBytes + (Cfg::kAPath == APath::kN2 ? kPrepackBytes : 0);
  static_assert(kNativeBytes % 1024 == 0 && kBytes % 1024 == 0, "stage A keeps 1024-byte steps");
};

template <class Cfg>
FP4_SM90_HD uint32_t a_sf_bulk_tx(const ASrc& a, bool has_hi = true) {
  const uint32_t blk_bytes = Cfg::kK256 ? (has_hi ? 2048u : 1024u) : (Cfg::kK64 ? 512u : 1024u);
  if constexpr (ASmem<Cfg>::kSfHalfPair128) {
    return (a.pair == Pair::kUpGateHalves ? 2u : 1u) * blk_bytes;
  }
  return uint32_t(Cfg::kCtaM / 128) * blk_bytes;
}

template <class Cfg>
FP4_SM90_HD uint32_t a_sf_sub(const ASrc& a, bool sf_bulk, int m0) {
  if constexpr (ASmem<Cfg>::kSfHalfPair128) {
    return (sf_bulk && a.pair == Pair::kUpGateHalves) ? uint32_t((m0 & 128) >> 4) : 0u;
  }
  return 0u;
}

template <class Cfg>
__device__ __forceinline__ void a_issue_sf_bulk(const ASrc& a, uint32_t dst_sf, int e, int m0,
                                                int kt, uint32_t bar, bool has_hi = true) {
  const int64_t row_blk_stride = int64_t((a_sf_cols(a, Cfg::kAFmt) + 3) / 4) * 512;
  constexpr uint32_t kDstStep = Cfg::kK256 ? 2048u : (Cfg::kK64 ? 512u : 1024u);
  const uint32_t blk_bytes = Cfg::kK256 ? (has_hi ? 2048u : 1024u) : (Cfg::kK64 ? 512u : 1024u);
  const uint8_t* base = a.sf + int64_t(e) * a.sf_expert_stride +
                        int64_t(kt * (Cfg::kK256 ? 4 : (Cfg::kK64 ? 1 : 2))) * 512;
  if constexpr (ASmem<Cfg>::kSfHalfPair128) {
    if (a.pair == Pair::kUpGateHalves) {
      const int up_blk = (m0 >> 1) >> 7;
      const int gate_blk = (a.half_rows + (m0 >> 1)) >> 7;
      ptx::bulk_g2s(dst_sf, base + int64_t(up_blk) * row_blk_stride, blk_bytes, bar);
      ptx::bulk_g2s(dst_sf + kDstStep, base + int64_t(gate_blk) * row_blk_stride, blk_bytes, bar);
      return;
    }
  }
  constexpr int kBlks = Cfg::kCtaM / 128;
#pragma unroll
  for (int mb = 0; mb < kBlks; ++mb) {
    int row_blk = (m0 >> 7) + mb;
    if constexpr (epi_gated(Cfg::kEpi) && kBlks >= 2) {
      constexpr int kHalfBlks = kBlks / 2;
      if (a.pair == Pair::kUpGateHalves) {
        const int r_row = (mb < kHalfBlks ? 0 : a.half_rows) + (m0 >> 1) + (mb % kHalfBlks) * 128;
        row_blk = r_row >> 7;
      }
    }
    ptx::bulk_g2s(dst_sf + uint32_t(mb) * kDstStep, base + int64_t(row_blk) * row_blk_stride,
                  blk_bytes, bar);
  }
}

// ---------------------------------------------------------------------------------------------
// Smem layout of the A codes of a stage: 32-byte rows (SWIZZLE_32B) for FP4 K=64, 64-byte rows
// (SWIZZLE_64B) for FP4 K=128, or 128-byte rows (SWIZZLE_128B) for FP4 K=256 and FP8 K=128.
// Every producer (TMA, cp.async) and consumer goes through a_code_row_base_rb / a_code_row_xor_rb.
template <int kRowBytes>
FP4_SM90_HD uint32_t a_code_row_base_rb(int rho) {
  static_assert(kRowBytes == 32 || kRowBytes == 64 || kRowBytes == 128, "row bytes");
  return uint32_t(rho) * uint32_t(kRowBytes);
}
template <int kRowBytes>
FP4_SM90_HD uint32_t a_code_row_xor_rb(int rho) {
  static_assert(kRowBytes == 32 || kRowBytes == 64 || kRowBytes == 128, "row bytes");
  if constexpr (kRowBytes == 128) return uint32_t(rho & 7);
  if constexpr (kRowBytes == 64) return uint32_t((rho >> 1) & 3);
  return uint32_t((rho >> 2) & 1);
}
template <int kRowBytes>
FP4_SM90_HD uint32_t a_code_chunk_rb(int rho, int j) {
  return a_code_row_base_rb<kRowBytes>(rho) +
         ((a_code_row_xor_rb<kRowBytes>(rho) ^ uint32_t(j)) << 4);
}

// Byte offset of the (swizzle-free) base of tile row rho, and the XOR term of its chunk index.
template <bool kWideRow = false>
FP4_SM90_HD uint32_t a_code_row_base(int rho) {
  return a_code_row_base_rb<kWideRow ? 128 : 64>(rho);
}
template <bool kWideRow = false>
FP4_SM90_HD uint32_t a_code_row_xor(int rho) {
  return a_code_row_xor_rb<kWideRow ? 128 : 64>(rho);
}

// (ASmem<Cfg> is defined above a_sf_bulk_tx / a_issue_sf_bulk.)

// Byte offset of 16-byte chunk j (0..3 for 64-byte rows, 0..7 for 128-byte rows) of tile row rho
// (1024-aligned).
template <bool kWideRow = false>
FP4_SM90_HD uint32_t a_code_chunk(int rho, int j) {
  return a_code_chunk_rb<kWideRow ? 128 : 64>(rho, j);
}

// ---------------------------------------------------------------------------------------------
// Producer loads of one stage (expert e, kernel rows [m0, m0 + CTA_M), K tile kt)
// ---------------------------------------------------------------------------------------------
// TMA modes of a_code_load(): kTmaHalves when `halves`, otherwise kTmaTrtllm or kTma by format
// (only the runtime bit is passed so the producer keeps no mode register across its loop).
template <class Cfg>
__device__ __forceinline__ void a_issue_tma(bool halves, const CUtensorMap* map0,
                                            const CUtensorMap* map1, uint32_t dst, int e, int m0,
                                            int kt, uint32_t bar) {
  constexpr int kStep = ASmem<Cfg>::kRowBytes;
  if (halves) {
    ptx::tma_3d(dst, map0, kt * kStep, m0 / 2, e, bar);
    ptx::tma_3d(dst + uint32_t(Cfg::kCtaM / 2) * uint32_t(kStep), map1, kt * kStep, m0 / 2, e, bar);
  } else if constexpr (afmt_kblocked(Cfg::kAFmt)) {
    ptx::tma_5d(dst, map0, 0, 0, 0, m0 / 32, kt, bar);  // one expert, K block kt
  } else if constexpr (afmt_trtllm(Cfg::kAFmt)) {
    ptx::tma_5d(dst, map0, kt * kStep, 0, 0, m0 / 32, e, bar);
  } else {
    if constexpr (Cfg::kCtaM > 256) {
      ptx::tma_3d(dst, map0, kt * kStep, m0, e, bar);
      ptx::tma_3d(dst + uint32_t(256) * uint32_t(kStep), map0, kt * kStep, m0 + 256, e, bar);
    } else {
      ptx::tma_3d(dst, map0, kt * kStep, m0, e, bar);
    }
  }
}

// Codes through cp.async (kCpAsync: 8-byte pieces into the swizzled tile). Missing rows / K are
// zero-filled.
template <class Cfg>
__device__ __forceinline__ void a_codes_cp_async(const ASrc& a, uint32_t dst, int e, int m0, int kt,
                                                 int tid) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr int kStep = ASmem<Cfg>::kRowBytes;
  constexpr int kPieces = kStep / 8;
  constexpr int kShift = (kStep == 128) ? 4 : ((kStep == 64) ? 3 : 2);
  const int64_t rb = a_row_bytes(a, Cfg::kAFmt);
  const uint8_t* base = a.codes + int64_t(e) * a.codes_expert_stride;
  int64_t k0 = int64_t(kt) * kStep;
  if constexpr (afmt_kblocked(Cfg::kAFmt)) {
    base += int64_t(kt) * a.rows_phys * rb;
    k0 = kt * 128 < a.k_phys ? 0 : rb;  // past the last K block: zero-filled
  }
#pragma unroll 1
  for (int it = tid; it < Cfg::kCtaM * kPieces; it += 128) {
    const int r = it >> kShift, h8 = it & (kPieces - 1);
    const int p = a_phys_row(a, Cfg::kAFmt, kGated, m0 + r);
    const int64_t k2 = k0 + 8 * h8;
    const bool ok = p >= 0 && k2 < rb;
    const int rho = a_smem_row(a.pair, a.pair_g, kGated, Cfg::kCtaM, r);
    ptx::cp_async_8(dst + a_code_chunk_rb<kStep>(rho, h8 >> 1) + uint32_t(h8 & 1) * 8u,
                    ok ? base + int64_t(p) * rb + k2 : a.codes, ok ? 8u : 0u);
  }
}

// Row terms of the scale offsets of the items a producer thread loads (item tid + 128 * u of the
// CTA_M * kWords words of a stage), kSfNoRow for a row without data. They depend on the tile only,
// so the producer builds them once per tile. A 32-bit entry zero-extends for free; an int64 table,
// or an int32 one that has to be sign extended, takes twice the registers of the 40-register
// producer. The entry is the row term in the unit of the load mode:
//   kCp4         row term / 4 bytes (every row term of the 128x4 layout and of a linear layout
//                with 4-byte aligned rows is a multiple of 4), widened by a shift that folds into
//                the address add. a_sf_wide() is false: the largest unit is below kSfNoRow,
//   kCp4 + kWide the physical row p (p < 2^31); the stage forms the 64-bit row term from it,
//   kBytes       the physical row p, whose row term the byte loop forms per load.
// The kCp4 unit is a_sf_row_off(p) / 4 written in 32-bit terms (an int64 shift would keep the
// 64-bit multiply a uint32 truncation lets the compiler narrow): exact while the row term stays
// below kSfNoRow units, which a_sf_wide() decides.
FP4_SM90_HD uint32_t a_sf_row_unit4(const ASrc& a, AFmt f, int p) {
  const uint32_t up = uint32_t(p);
  if (afmt_sf128x4(f)) {
    return (up / 128u) * (uint32_t((a_sf_cols(a, f) + 3) / 4) * 128u) + (up % 32u) * 4u +
           (up % 128u) / 32u;
  }
  return up * uint32_t(a_sf_cols(a, f) / 4);  // linear [N, K / 16], pitch a multiple of 4
}

template <bool kWide>
FP4_SM90_HD uint32_t a_sf_row_unit(const ASrc& a, AFmt f, ASfLoad mode, int p) {
  return mode == ASfLoad::kCp4 && !kWide ? a_sf_row_unit4(a, f, p) : uint32_t(p);
}

FP4_SM90_HD uint64_t a_sf_row_term_cp4(uint32_t unit) { return uint64_t(unit) << 2; }

// Row term of a table entry that holds the physical row.
FP4_SM90_HD uint64_t a_sf_row_term_phys(const ASrc& a, AFmt f, uint32_t unit) {
  return uint64_t(a_sf_row_off(a, f, int(unit)));
}

template <class Cfg>
struct ASfRows {
  static constexpr int kWords =
      (sf_block(Cfg::kAFmt) == 32 || Cfg::kK64) ? 1 : (Cfg::kK256 ? 4 : 2);
  static constexpr int kItems = Cfg::kCtaM * kWords;
  static constexpr int kTrips = (kItems + 127) / 128;
  static_assert(128 % kWords == 0, "a thread keeps one word column over its items");
  static constexpr uint32_t kNoRow = kSfNoRow;
  uint32_t off[kTrips];
};

template <class Cfg, bool kWide>
__device__ __forceinline__ ASfRows<Cfg> a_sf_rows(const ASrc& a, ASfLoad mode, int m0, int tid) {
  using R = ASfRows<Cfg>;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  R t;
#pragma unroll
  for (int u = 0; u < R::kTrips; ++u) {
    const int it = tid + 128 * u;
    const int p = it < R::kItems ? a_phys_row(a, Cfg::kAFmt, kGated, m0 + it / R::kWords) : -1;
    t.off[u] = p >= 0 ? a_sf_row_unit<kWide>(a, Cfg::kAFmt, mode, p) : R::kNoRow;
  }
  return t;
}

// Scales of the stage in kernel-row order. kBytes mode returns after
// its st.shared; the caller then arrives on the stage barrier.
template <class Cfg, bool kWide>
__device__ __forceinline__ void a_sf_load_stage(const ASrc& a, ASfLoad mode,
                                                const ASfRows<Cfg>& rows, uint32_t dst, int e,
                                                int kt, int tid) {
  using R = ASfRows<Cfg>;
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kColsPerTile = Cfg::kTileK / sf_block(kF);
  constexpr int kSfRowBytes = ASmem<Cfg>::kSfRowBytes;
  const int j = tid % R::kWords;
  const int c0 = kt * kColsPerTile + 4 * j;
  int nv = a_sf_cols_valid(a, kF) - c0;
  nv = nv < 0 ? 0 : (nv > 4 ? 4 : nv);
  const uint8_t* base = a.sf + int64_t(e) * a.sf_expert_stride;
  const uint8_t* base_col = base + a_sf_col_off(kF, c0);
  // Item tid + 128 * u: row (tid / kWords) + (128 / kWords) * u, word column j.
  const uint32_t d0 = dst + uint32_t(kSfRowBytes * (tid / R::kWords) + 4 * j);
#pragma unroll
  for (int u = 0; u < R::kTrips; ++u) {
    if (R::kItems % 128 != 0 && tid + 128 * u >= R::kItems) break;
    const uint32_t off = rows.off[u];
    const int n = off != R::kNoRow ? nv : 0;
    const uint32_t d = d0 + uint32_t(u * (kSfRowBytes * (128 / R::kWords)));
    if (mode == ASfLoad::kCp4) {
      ptx::cp_async_4(
          d,
          n > 0 ? base_col + (kWide ? a_sf_row_term_phys(a, kF, off) : a_sf_row_term_cp4(off))
                : a.sf,
          uint32_t(n));
    } else {
      uint32_t word = 0;
      for (int b = 0; b < n; ++b) {
        word |= uint32_t(__ldg(base + a_sf_row_term_phys(a, kF, off) + a_sf_col_off(kF, c0 + b)))
                << (8 * b);
      }
      ptx::sts32(d, word);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Consumer reads
// ---------------------------------------------------------------------------------------------
// W8 of k16 step 2 * (chunk index) + (i / 2) from 16-byte chunks of rows g (c0) and g + 8 (c1):
// byte q of words i, i + 1 of both rows, then nibbles 1 <-> 4 and 3 <-> 6 swapped.
FP4_SM90_HD uint32_t w8_from_bytes(uint32_t p) {
  const uint32_t t = ((p >> 12) ^ p) & 0x0000F0F0u;
  return p ^ t ^ (t << 12);
}

FP4_SM90_HD uint32_t sel_q(int q) {
  const uint32_t u = uint32_t(q & 3);
  return u | ((u + 4) << 4) | (u << 8) | ((u + 4) << 12);
}

__device__ __forceinline__ uint32_t u4_word(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

__device__ __forceinline__ uint32_t p_from_rows(const uint4& c0, const uint4& c1, int i,
                                                uint32_t selq) {
  const uint32_t x = ptx::prmt(u4_word(c0, i), u4_word(c1, i), selq);          // [B0 B1 . .]
  const uint32_t y = ptx::prmt(u4_word(c0, i + 1), u4_word(c1, i + 1), selq);  // [B2 B3 . .]
  return ptx::prmt(x, y, 0x5410u);                                             // [B0 B1 B2 B3]
}

__device__ __forceinline__ uint32_t p_from_half_rows(const uint2& h0, const uint2& h1,
                                                     uint32_t selq) {
  const uint32_t x = ptx::prmt(h0.x, h1.x, selq);
  const uint32_t y = ptx::prmt(h0.y, h1.y, selq);
  return ptx::prmt(x, y, 0x5410u);
}

__device__ __forceinline__ uint32_t w8_from_rows(const uint4& c0, const uint4& c1, int i,
                                                 uint32_t selq) {
  return w8_from_bytes(p_from_rows(c0, c1, i, selq));
}

// Scale pairs of one K tile: sf[k] holds the 16-bit pairs (row g byte, row g + 8 byte) of
// index 2k (low half) and 2k + 1; the index is the k16 step (E4M3) or 32-block (UE8M0).
template <AFmt AF>
__device__ __forceinline__ uint32_t sf_pair(const uint32_t (&sf)[4], int s) {
  const int idx = sf_kind(AF) == SfKind::kUE8M0 ? (s >> 1) : s;
  return (sf[idx >> 1] >> (16 * (idx & 1))) & 0xFFFFu;
}

// Per-thread offsets for one m64 block (blk = consumer warpgroup * CTA_M / 128 + mi), warp w.
struct AFragRows {
  uint32_t c0, c1;    // native: tile row base of rows g / g + 8; (n2): lane
  uint32_t x0, x1;    // native: swizzle term of the two rows
  uint32_t sf0, sf1;  // scale byte offsets of the two rows (or (n2) group offset in sf0)
};

template <class Cfg>
__device__ __forceinline__ AFragRows a_frag_init(Pair pair, int pair_g, int blk, int w, int lane,
                                                 bool sf_bulk = false) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  const int g = lane >> 2;
  const int r0 = 64 * blk + 16 * w + g, r1 = r0 + 8;
  AFragRows f;
  if constexpr (Cfg::kAPath == APath::kN2) {
    const uint32_t b = uint32_t(ASmem<Cfg>::kPrepackOff + blk * ASmem<Cfg>::kBlockBytes);
    f.c0 = b + uint32_t(w * 1024 + lane * 16);
    f.c1 = f.c0 + 512u;
    f.x0 = f.x1 = 0;
    f.sf0 = b + uint32_t(4096 + w * 128 + g * 16);
    f.sf1 = 0;
  } else {
    const int rho0 = a_smem_row(pair, pair_g, kGated, Cfg::kCtaM, r0);
    const int rho1 = a_smem_row(pair, pair_g, kGated, Cfg::kCtaM, r1);
    constexpr int kRB = ASmem<Cfg>::kRowBytes;
    f.c0 = a_code_row_base_rb<kRB>(rho0);
    f.c1 = a_code_row_base_rb<kRB>(rho1);
    f.x0 = a_code_row_xor_rb<kRB>(rho0);
    f.x1 = a_code_row_xor_rb<kRB>(rho1);
    if (sf_bulk) {
      constexpr int kBlkBytes = Cfg::kK256 ? 2048 : (Cfg::kK64 ? 512 : 1024);
      if constexpr (ASmem<Cfg>::kSfHalfPair128) {
        if (pair == Pair::kUpGateHalves) {
          // rho0 = 64 + i (gate, block 1), rho1 = i (up, block 0), i in [0..63]; m0's active
          // 64-row half within the 128-row SF block adds a_sf_sub (0 or 8 B) in a_load_sf.
          const int i0 = rho0 & 63, i1 = rho1 & 63;
          f.sf0 = uint32_t(ASmem<Cfg>::kSfOff + (rho0 >> 6) * kBlkBytes + (i0 % 32) * 16 +
                           (i0 / 32) * 4);
          f.sf1 = uint32_t(ASmem<Cfg>::kSfOff + (rho1 >> 6) * kBlkBytes + (i1 % 32) * 16 +
                           (i1 / 32) * 4);
        } else {
          f.sf0 = uint32_t(ASmem<Cfg>::kSfOff + (rho0 / 128) * kBlkBytes + (rho0 % 32) * 16 +
                           ((rho0 % 128) / 32) * 4);
          f.sf1 = uint32_t(ASmem<Cfg>::kSfOff + (rho1 / 128) * kBlkBytes + (rho1 % 32) * 16 +
                           ((rho1 % 128) / 32) * 4);
        }
      } else {
        f.sf0 = uint32_t(ASmem<Cfg>::kSfOff + (rho0 / 128) * kBlkBytes + (rho0 % 32) * 16 +
                         ((rho0 % 128) / 32) * 4);
        f.sf1 = uint32_t(ASmem<Cfg>::kSfOff + (rho1 / 128) * kBlkBytes + (rho1 % 32) * 16 +
                         ((rho1 % 128) / 32) * 4);
      }
    } else {
      f.sf0 = uint32_t(ASmem<Cfg>::kSfOff + r0 * ASmem<Cfg>::kSfRowBytes);
      f.sf1 = uint32_t(ASmem<Cfg>::kSfOff + r1 * ASmem<Cfg>::kSfRowBytes);
    }
  }
  return f;
}

// Scale words of a K tile half `kh` (0 for K=128; 0/1 for K=256) for one m64 block (stage base st).
template <class Cfg>
__device__ __forceinline__ void a_load_sf(uint32_t st, const AFragRows& f, uint32_t (&sf)[4],
                                          bool sf_bulk = false, int kh = 0, uint32_t sf_sub = 0u) {
  constexpr AFmt kF = Cfg::kAFmt;
  if constexpr (Cfg::kAPath == APath::kN2) {
    const uint4 v = ptx::lds128(st + f.sf0);
    sf[0] = v.x;
    sf[1] = v.y;
    sf[2] = v.z;
    sf[3] = v.w;
  } else if constexpr (sf_kind(kF) == SfKind::kUE8M0) {
    const uint32_t u = ptx::lds32(st + f.sf0), v = ptx::lds32(st + f.sf1);
    sf[0] = ptx::prmt(u, v, 0x5140u);
    sf[1] = ptx::prmt(u, v, 0x7362u);
    sf[2] = sf[3] = 0;
  } else {
    const uint32_t off = sf_bulk ? ((Cfg::kK256 ? uint32_t(kh * 1024) : 0u) + sf_sub)
                                 : (Cfg::kK256 ? uint32_t(kh * 8) : 0u);
    const uint32_t hi_off = sf_bulk ? 512u : 4u;
    const uint32_t p0 = st + f.sf0 + off, p1 = st + f.sf1 + off;
    const uint32_t u0 = ptx::lds32(p0), v0 = ptx::lds32(p1);
    const uint32_t u1 = ptx::lds32(p0 + hi_off), v1 = ptx::lds32(p1 + hi_off);
    sf[0] = ptx::prmt(u0, v0, 0x5140u);
    sf[1] = ptx::prmt(u0, v0, 0x7362u);
    sf[2] = ptx::prmt(u1, v1, 0x5140u);
    sf[3] = ptx::prmt(u1, v1, 0x7362u);
  }
}

// Per-chunk (2 k16 steps: 2*g2 and 2*g2 + 1) scale loader for rolled kSlimChunk (K == 128, !kN2):
// E4M3 returns [row0(2*g2), row1(2*g2), row0(2*g2+1), row1(2*g2+1)] (low16=even, high16=odd);
// UE8M0 returns [row0(g2), row1(g2), 0, 0] in low16 (shared by both steps of the k32 chunk).
template <class Cfg>
__device__ __forceinline__ uint32_t a_load_sf_chunk(uint32_t st, const AFragRows& f, bool sf_bulk,
                                                    int g2) {
  constexpr AFmt kF = Cfg::kAFmt;
  static_assert(Cfg::kAPath != APath::kN2 && !Cfg::kK256,
                "a_load_sf_chunk: native K=128 path only");
  if constexpr (sf_kind(kF) == SfKind::kUE8M0) {
    const uint32_t u = ptx::lds_u8(st + f.sf0 + uint32_t(g2));
    const uint32_t v = ptx::lds_u8(st + f.sf1 + uint32_t(g2));
    return u | (v << 8);
  } else {
    const uint32_t off =
        (uint32_t(g2 & 1) << 1) + (sf_bulk ? (uint32_t(g2 >> 1) << 9) : (uint32_t(g2 >> 1) << 2));
    const uint32_t u = ptx::lds_u16(st + f.sf0 + off);
    const uint32_t v = ptx::lds_u16(st + f.sf1 + off);
    return ptx::prmt(u, v, 0x5140u);
  }
}

// Native code chunk j (steps 2j, 2j + 1) of row g (r = 0) or g + 8 (r = 1): stage byte offset.
FP4_SM90_HD uint32_t a_chunk_offset(const AFragRows& f, int r, int j) {
  return r == 0 ? f.c0 + ((f.x0 ^ uint32_t(j)) << 4) : f.c1 + ((f.x1 ^ uint32_t(j)) << 4);
}

// Scale words for K=64 (4 E4M3 scales per row = 1 LDS.32 per row, 2 words packed as sf[0..1]).
template <class Cfg>
__device__ __forceinline__ void a_load_sf_k64(uint32_t st, const AFragRows& f, uint32_t (&sf)[2],
                                              bool sf_bulk = false, uint32_t sf_sub = 0u) {
  const uint32_t off = sf_bulk ? sf_sub : 0u;
  const uint32_t u0 = ptx::lds32(st + f.sf0 + off);
  const uint32_t v0 = ptx::lds32(st + f.sf1 + off);
  sf[0] = ptx::prmt(u0, v0, 0x5140u);
  sf[1] = ptx::prmt(u0, v0, 0x7362u);
}

// Recompute swizzle offset directly from row base c (eliminates live x0/x1 regs and prevents
// ptxas from hoisting 12..16 precomputed swizzled chunk offsets onto the stack).
// Since c = rho << 5 (32B), rho << 6 (64B), or rho << 7 (128B), (c >> 3) & mask equals row_xor
// << 4.
template <int kRowBytes>
FP4_SM90_HD uint32_t a_chunk_offset_from_base_rb(uint32_t c, int j) {
  static_assert(kRowBytes == 32 || kRowBytes == 64 || kRowBytes == 128, "row bytes");
  constexpr uint32_t kMask = (kRowBytes == 128) ? 0x70u : ((kRowBytes == 64) ? 0x30u : 0x10u);
  return c + (((c >> 3) & kMask) ^ (uint32_t(j) << 4));
}

template <bool kWideRow = false>
FP4_SM90_HD uint32_t a_chunk_offset_from_base(uint32_t c, int j) {
  return a_chunk_offset_from_base_rb<kWideRow ? 128 : 64>(c, j);
}

// kRecompute rebuilds the chunk addresses at every load instead of letting the compiler hold all of
// them in registers across the K loop (the 2-CTA/SM and 4-WG consumers have no room for that).
template <bool kRecompute = false, int kRowBytes = 64>
__device__ __forceinline__ void a_load_chunk_rb(uint32_t st, const AFragRows& rows, int j,
                                                uint4& c0, uint4& c1) {
  if constexpr (kRecompute) {
    uint32_t b0 = rows.c0, b1 = rows.c1;
    asm volatile("" : "+r"(b0), "+r"(b1));
    c0 = ptx::lds128(st + a_chunk_offset_from_base_rb<kRowBytes>(b0, j));
    c1 = ptx::lds128(st + a_chunk_offset_from_base_rb<kRowBytes>(b1, j));
  } else {
    c0 = ptx::lds128(st + a_chunk_offset(rows, 0, j));
    c1 = ptx::lds128(st + a_chunk_offset(rows, 1, j));
  }
}

template <bool kRecompute = false, bool kWideRow = false>
__device__ __forceinline__ void a_load_chunk(uint32_t st, const AFragRows& rows, int j, uint4& c0,
                                             uint4& c1) {
  a_load_chunk_rb<kRecompute, kWideRow ? 128 : 64>(st, rows, j, c0, c1);
}

// Per-step 8-byte half-chunk load (reduces live A-code registers from 16 to 4 for register-tight
// 4-WG CTA_M == 512 N >= 40 and 2-CTA N == 24 tiles).
template <bool kRecompute = false, bool kWideRow = false>
__device__ __forceinline__ void a_load_half_chunk(uint32_t st, const AFragRows& rows, int s,
                                                  uint2& h0, uint2& h1) {
  const uint32_t sub = uint32_t(s & 1) * 8u;
  if constexpr (kRecompute) {
    uint32_t b0 = rows.c0, b1 = rows.c1;
    asm volatile("" : "+r"(b0), "+r"(b1));
    h0 = ptx::lds64(st + a_chunk_offset_from_base<kWideRow>(b0, s >> 1) + sub);
    h1 = ptx::lds64(st + a_chunk_offset_from_base<kWideRow>(b1, s >> 1) + sub);
  } else {
    h0 = ptx::lds64(st + a_chunk_offset(rows, 0, s >> 1) + sub);
    h1 = ptx::lds64(st + a_chunk_offset(rows, 1, s >> 1) + sub);
  }
}

// W8 of k16 step s of one m64 block read without the mainloop's prefetching (tests, same words).
template <class Cfg>
__device__ __forceinline__ uint32_t a_read_w8(uint32_t st, const AFragRows& f, int s,
                                              uint32_t selq) {
  if constexpr (Cfg::kAPath == APath::kN2) {
    const uint4 v = ptx::lds128(st + (s < 4 ? f.c0 : f.c1));
    return u4_word(v, s & 3);
  } else {
    uint4 c0, c1;
    a_load_chunk(st, f, s >> 1, c0, c1);
    return w8_from_rows(c0, c1, (s & 1) * 2, selq);
  }
}

// ---------------------------------------------------------------------------------------------
// (n2) producer re-staging of one stage: native (stage base st) -> 64-row blocks at kPrepackOff.
// Item (blk, w, g, j) writes steps 2j, 2j + 1 of lanes 4g .. 4g + 3 and their scale pairs.
// ---------------------------------------------------------------------------------------------
template <class Cfg>
__device__ __forceinline__ void a_prepack(uint32_t st, Pair pair, int pair_g, int tid) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kItems = Cfg::kCtaM / 64 * 128;
  const uint32_t sf_native = st + uint32_t(ASmem<Cfg>::kSfOff);
#pragma unroll 1
  for (int it = tid; it < kItems; it += 128) {
    const int j = it & 3, g = (it >> 2) & 7, w = (it >> 5) & 3, blk = it >> 7;
    const int r0 = 64 * blk + 16 * w + g, r1 = r0 + 8;
    const uint32_t ob = st + uint32_t(ASmem<Cfg>::kPrepackOff + blk * ASmem<Cfg>::kBlockBytes);
    const uint32_t code_dst = ob + uint32_t(w * 1024 + (j >> 1) * 512 + (j & 1) * 8);
    const int rho0 = a_smem_row(pair, pair_g, kGated, Cfg::kCtaM, r0);
    const int rho1 = a_smem_row(pair, pair_g, kGated, Cfg::kCtaM, r1);
    const uint4 c0 = ptx::lds128(st + a_code_chunk(rho0, j));
    const uint4 c1 = ptx::lds128(st + a_code_chunk(rho1, j));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t sq = sel_q(q);
      ptx::sts64(code_dst + uint32_t((4 * g + q) * 16), w8_from_rows(c0, c1, 0, sq),
                 w8_from_rows(c0, c1, 2, sq));
    }
    const uint32_t sf_dst = ob + uint32_t(4096 + w * 128 + g * 16);
    if constexpr (sf_kind(kF) == SfKind::kUE8M0) {
      ptx::sts16(sf_dst + uint32_t(2 * j),
                 ptx::lds_u8(sf_native + uint32_t(r0 * 8 + j)) |
                     (ptx::lds_u8(sf_native + uint32_t(r1 * 8 + j)) << 8));
    } else {
      const uint32_t u = ptx::lds_u16(sf_native + uint32_t(r0 * 8 + 2 * j));
      const uint32_t v = ptx::lds_u16(sf_native + uint32_t(r1 * 8 + 2 * j));
      ptx::sts32(sf_dst + uint32_t(4 * j), ptx::prmt(u, v, 0x5140u));
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Host: tensor maps of the A codes (map0, map1; zeroed when unused).
// ---------------------------------------------------------------------------------------------
inline PFN_cuTensorMapEncodeTiled_v12000 fp4_sm90_encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 5))
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault,
                                     &status);
#else
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status);
#endif
    TVM_FFI_CHECK(status == cudaDriverEntryPointSuccess && ptr != nullptr, RuntimeError)
        << "cuTensorMapEncodeTiled is unavailable from the CUDA driver";
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

inline void encode_a_map_rb(CUtensorMap* map, const void* base, uint32_t rank,
                            const cuuint64_t* dims, const cuuint64_t* strides,
                            const cuuint32_t* box, const char* what, int row_bytes = 64) {
  const cuuint32_t elem[5] = {1, 1, 1, 1, 1};
  const CUtensorMapSwizzle swz =
      (row_bytes == 128)
          ? CU_TENSOR_MAP_SWIZZLE_128B
          : ((row_bytes == 32) ? CU_TENSOR_MAP_SWIZZLE_32B : CU_TENSOR_MAP_SWIZZLE_64B);
  const CUresult r = fp4_sm90_encode_tiled()(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void*>(base), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_CHECK(r == CUDA_SUCCESS, RuntimeError)
      << "cuTensorMapEncodeTiled failed for the SM90 FP4 " << what << " map, CUresult "
      << static_cast<int>(r);
}

inline void encode_a_map(CUtensorMap* map, const void* base, uint32_t rank, const cuuint64_t* dims,
                         const cuuint64_t* strides, const cuuint32_t* box, const char* what,
                         bool wide_row = false) {
  encode_a_map_rb(map, base, rank, dims, strides, box, what, wide_row ? 128 : 64);
}

inline void make_a_tmaps_rb(const ASrc& a, AFmt f, bool gated, int cta_m, CUtensorMap* map0,
                            CUtensorMap* map1, int row_bytes = 64) {
  std::memset(map0, 0, sizeof(CUtensorMap));
  std::memset(map1, 0, sizeof(CUtensorMap));
  const ACodeLoad mode = a_code_load(a, f, gated);
  if (!a_code_load_is_tma(mode)) return;
  const cuuint64_t rb = cuuint64_t(a_row_bytes(a, f));
  const cuuint32_t box_k = cuuint32_t(row_bytes);
  const bool moe = a.codes_expert_stride != 0;
  const cuuint64_t experts = moe ? cuuint64_t(a.num_experts) : 1;
  const cuuint64_t estride = moe ? cuuint64_t(a.codes_expert_stride) : rb * cuuint64_t(a.rows_phys);
  if (mode == ACodeLoad::kTma) {
    const cuuint64_t dims[3] = {rb, cuuint64_t(a.rows_phys), experts};
    const cuuint64_t strides[2] = {rb, estride};
    const cuuint32_t box_m = cta_m > 256 ? 256u : cuuint32_t(cta_m);
    const cuuint32_t box[3] = {box_k, box_m, 1};
    encode_a_map_rb(map0, a.codes, 3, dims, strides, box, "weight code", row_bytes);
  } else if (mode == ACodeLoad::kTmaHalves) {
    const cuuint64_t dims[3] = {rb, cuuint64_t(a.half_rows), experts};
    const cuuint64_t strides[2] = {rb, estride};
    const cuuint32_t box[3] = {box_k, cuuint32_t(cta_m / 2), 1};
    encode_a_map_rb(map0, a.codes, 3, dims, strides, box, "weight code (up half)", row_bytes);
    encode_a_map_rb(map1, a.codes + int64_t(a.half_rows) * int64_t(rb), 3, dims, strides, box,
                    "weight code (gate half)", row_bytes);
  } else {
    // Box element (b, c, a) is physical row 8b + c + 32a = P(q) for q = 32a + 4c + b, so the
    // box lands in shared memory in logical row order. The fifth dimension is the expert, or
    // the K block of a K-blocked format (one expert).
    const bool blocked = afmt_kblocked(f);
    const cuuint64_t dims[5] = {rb, 4, 8, cuuint64_t(a.rows_phys / 32),
                                blocked ? cuuint64_t(a.k_phys / 128) : experts};
    const cuuint64_t strides[4] = {8 * rb, rb, 32 * rb, estride};
    const cuuint32_t box[5] = {box_k, 4, 8, cuuint32_t(cta_m / 32), 1};
    encode_a_map_rb(map0, a.codes, 5, dims, strides, box, "weight code (TRTLLM rows)", row_bytes);
  }
}

inline void make_a_tmaps(const ASrc& a, AFmt f, bool gated, int cta_m, CUtensorMap* map0,
                         CUtensorMap* map1, bool wide_row = false) {
  make_a_tmaps_rb(a, f, gated, cta_m, map0, map1, wide_row ? 128 : 64);
}

}  // namespace fp4_sm90
}  // namespace flashinfer
