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
// Non-warp-specialized 2-CTA/SM WGMMA kernel (256 threads = 2 warp groups, no setmaxnreg,
// cp.async + __syncthreads() + fence.proxy.async + wgmma.mma_async RS).
//
// Targets H100 SM90 memory-bound / medium-N MoE regimes (M=16..1024) where 384-thread
// warp-specialized CTAs are stuck at 1 CTA/SM and leave producer threads idle on G2.
// With <= 128 registers/thread and <= 116,224 B dynamic SMEM/CTA, 2 CTAs reside per SM (264 CTAs).
//
// All 256 threads cooperate on:
//   - A codes (cp.async.cg.16, bank-conflict-free swizzle for K=64 and K=128)
//   - A scales (cp.async.ca.4, SF128x4 / linear)
//   - B activations: on-the-fly NVFP4 gather (tiled == 2), compressed NVFP4 G2 tiles (tiled == 4),
//     or FP16/BF16 SW128 B tiles (tiled == 1).
// Epilogue staging reuses SMEM base 0 after cp_async_wait_all() + __syncthreads() (0 extra bytes).
#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>

#include "fp4_sm90/a_layout.cuh"
#include "fp4_sm90/dequant.cuh"
#include "fp4_sm90/epilogue.cuh"
#include "fp4_sm90/mainloop.cuh"
#include "fp4_sm90/params.cuh"
#include "fp4_sm90/wgmma.cuh"

namespace flashinfer {
namespace fp4_sm90 {
namespace wgmma2 {

constexpr size_t kSmemLimitWgmma2 = size_t(kSmemLimit) / 2u;  // 116,224 B per CTA -> 2 CTA/SM

// Stage count chosen per (CTA_M, N) to fit <= 116,224 B and stay distinct from WS modes 0/1.
template <int CTA_M, int N>
constexpr int wgmma2_stages() {
  if constexpr (CTA_M == 256 && N == 8) return 4;   // K=128, 82,944 B (mode0=11, mode1=5)
  if constexpr (CTA_M == 256 && N == 16) return 4;  // K=128, 91,136 B (mode0=10, mode1=5)
  if constexpr (CTA_M == 256 && N == 24) return 5;  // K=64,  62,464 B (mode0=9,  mode1=4)
  if constexpr (CTA_M == 256 && N == 48) return 4;  // K=64,  62,464 B (mode0=7)
  if constexpr (CTA_M == 256 && N == 72) return 4;  // K=64,  74,752 B (mode0=6)
  if constexpr (CTA_M == 256 && N == 80) return 4;  // K=64,  82,944 B (mode0=5)
  return 0;
}

template <class Cfg>
struct W2Plan {
  static constexpr int kTileK = Cfg::kTileK;  // 64 or 128
  static constexpr int kARowBytes = kTileK / 2;
  static constexpr int kASfRowBytes = kTileK / 16;
  static constexpr int kCodeBytes = Cfg::kCtaM * kARowBytes;
  static constexpr int kSfOff = kCodeBytes;
  static constexpr int kSfBytes = Cfg::kCtaM * kASfRowBytes;
  static constexpr int kBOff = kSfOff + kSfBytes;
  static constexpr int kBBytes = Cfg::kN * kTileK * 2;
  static constexpr int kStageBytes = (kBOff + kBBytes + 1023) / 1024 * 1024;
  static_assert(kTileK == 64 || kTileK == 128, "wgmma2 supports K_TILE in {64, 128}");
};

template <class Cfg>
constexpr size_t wgmma2_smem_bytes() {
  using P = W2Plan<Cfg>;
  constexpr size_t kPipe = size_t(Cfg::kStages) * size_t(P::kStageBytes);
  constexpr int kEpi = epi_staging_bytes<Cfg>();
  constexpr size_t kEpiSz = kEpi > 0 ? size_t(kEpi) : 0u;
  return size_t(1024) + (kPipe > kEpiSz ? kPipe : kEpiSz);
}

// Single source of truth for A-code SMEM swizzle used by both producer and consumer.
//   K=64 : 32B/row, 2x 16B chunks, xor = (rho >> 2) & 1 -> bank-conflict-free LDS.128 across g=0..7
//   K=128: 64B/row, 4x 16B chunks, xor = (rho >> 1) & 3 (identical to a_code_chunk<false>)
template <int kTileK>
FP4_SM90_HD uint32_t w2_a_row_base(int rho) {
  return uint32_t(rho) * (kTileK == 64 ? 32u : 64u);
}
template <int kTileK>
FP4_SM90_HD uint32_t w2_a_row_xor(int rho) {
  return (kTileK == 64) ? uint32_t((rho >> 2) & 1) : uint32_t((rho >> 1) & 3);
}
template <int kTileK>
FP4_SM90_HD uint32_t w2_a_chunk(int rho, int j) {
  return w2_a_row_base<kTileK>(rho) + ((w2_a_row_xor<kTileK>(rho) ^ uint32_t(j)) << 4);
}

// Packed fragment descriptors (2 regs per m64 block instead of 6):
//   c01 : lo16 = (c0 | x0), hi16 = (c1 | x1) (c0, c1 are 32B-aligned < 32768; x0, x1 in 0..3)
//   sf01: lo16 = sf0, hi16 = sf1 (both < 65536)
struct W2AFrag {
  uint32_t c01, sf01;
};

template <class Cfg>
__device__ __forceinline__ W2AFrag w2_frag_init(Pair pair, int pair_g, int blk, int w, int lane) {
  constexpr int kTileK = Cfg::kTileK;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  static_assert(W2Plan<Cfg>::kCodeBytes <= 32768 &&
                    (W2Plan<Cfg>::kSfOff + W2Plan<Cfg>::kSfBytes) <= 65536,
                "W2AFrag 16-bit offset packing overflow");
  const int g = lane >> 2;
  const int r0 = 64 * blk + 16 * w + g;
  const int r1 = r0 + 8;
  const int rho0 = a_smem_row(pair, pair_g, kGated, Cfg::kCtaM, r0);
  const int rho1 = a_smem_row(pair, pair_g, kGated, Cfg::kCtaM, r1);
  const uint32_t c0 = w2_a_row_base<kTileK>(rho0) | w2_a_row_xor<kTileK>(rho0);
  const uint32_t c1 = w2_a_row_base<kTileK>(rho1) | w2_a_row_xor<kTileK>(rho1);
  const uint32_t sf0 = uint32_t(W2Plan<Cfg>::kSfOff + r0 * W2Plan<Cfg>::kASfRowBytes);
  const uint32_t sf1 = uint32_t(W2Plan<Cfg>::kSfOff + r1 * W2Plan<Cfg>::kASfRowBytes);
  return W2AFrag{(c0 & 0xFFFFu) | ((c1 & 0xFFFFu) << 16),
                 (sf0 & 0xFFFFu) | ((sf1 & 0xFFFFu) << 16)};
}

template <class Cfg>
__device__ __forceinline__ void w2_load_sf(uint32_t st, const W2AFrag& f, uint32_t (&sf)[4]) {
  const uint32_t sf0 = f.sf01 & 0xFFFFu;
  const uint32_t sf1 = f.sf01 >> 16;
  if constexpr (Cfg::kTileK == 64) {
    const uint32_t u = ptx::lds32(st + sf0);
    const uint32_t v = ptx::lds32(st + sf1);
    sf[0] = ptx::prmt(u, v, 0x5140u);
    sf[1] = ptx::prmt(u, v, 0x7362u);
  } else {
    const uint2 u = ptx::lds64(st + sf0);
    const uint2 v = ptx::lds64(st + sf1);
    sf[0] = ptx::prmt(u.x, v.x, 0x5140u);
    sf[1] = ptx::prmt(u.x, v.x, 0x7362u);
    sf[2] = ptx::prmt(u.y, v.y, 0x5140u);
    sf[3] = ptx::prmt(u.y, v.y, 0x7362u);
  }
}

// Single-step scale pair load for kTileK == 64 (used by kSingleMi to avoid holding sf[4][4] live).
template <class Cfg>
__device__ __forceinline__ uint16_t w2_load_sf_step(uint32_t st, const W2AFrag& f, int s) {
  const uint32_t sf0 = (f.sf01 & 0xFFFFu) + uint32_t(s);
  const uint32_t sf1 = (f.sf01 >> 16) + uint32_t(s);
  return uint16_t(ptx::lds_u8(st + sf0) | (ptx::lds_u8(st + sf1) << 8));
}

__device__ __forceinline__ void w2_load_chunk(uint32_t st, const W2AFrag& f, int j, uint4& c0,
                                              uint4& c1) {
  const uint32_t lo = f.c01 & 0xFFFFu;
  const uint32_t hi = f.c01 >> 16;
  c0 = ptx::lds128(st + (lo & ~31u) + (((lo & 3u) ^ uint32_t(j)) << 4));
  c1 = ptx::lds128(st + (hi & ~31u) + (((hi & 3u) ^ uint32_t(j)) << 4));
}

template <class Cfg, bool kRecompA>
__device__ __forceinline__ void w2_issue_stage(
    const GemmArgs& g, uint32_t st, int e, int m0, int tile_t, int kt, int b_k_tiles128, int tid,
    const uint8_t* a_codes_e, const uint8_t* a_sf_e, int64_t code_rb,
    const int (&a_p)[(Cfg::kCtaM * (Cfg::kTileK / 32)) / 256],
    const uint32_t (&sf_row)[(Cfg::kCtaM * (Cfg::kTileK / 64) + 255) / 256],
    const int (&b_tok)[(Cfg::kN + (256 / (Cfg::kTileK / 16)) - 1) / (256 / (Cfg::kTileK / 16))]) {
  using P = W2Plan<Cfg>;
  constexpr int kTileK = Cfg::kTileK;
  constexpr int kN = Cfg::kN;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kChunksPerRow = kTileK / 32;  // 2 (K=64) or 4 (K=128)
  constexpr int kATrips = (Cfg::kCtaM * kChunksPerRow) / 256;
  constexpr int kSfWords = kTileK / 64;       // 1 (K=64) or 2 (K=128)
  constexpr int kSfTrips = (Cfg::kCtaM * kSfWords + 255) / 256;
  constexpr int kBBlocks = kTileK / 16;       // 4 (K=64) or 8 (K=128)
  constexpr int kBRowStride = 256 / kBBlocks;  // 64 (K=64) or 32 (K=128)
  constexpr int kBRowIters = (kN + kBRowStride - 1) / kBRowStride;

  // 1) A codes: 256 threads issue cp.async.cg.16
  const int c_idx = tid & (kChunksPerRow - 1);
  const int r_base = tid / kChunksPerRow;
  constexpr int kRStep = 256 / kChunksPerRow;
  const int64_t k2 = int64_t(kt) * P::kARowBytes + int64_t(c_idx) * 16;
  const bool a_k_ok = k2 < code_rb;
#pragma unroll
  for (int u = 0; u < kATrips; ++u) {
    const int r = r_base + u * kRStep;
    const int p = kRecompA ? a_phys_row(g.a, kF, kGated, m0 + r) : a_p[u];
    const bool ok = (p >= 0) && a_k_ok;
    const uint8_t* src = ok ? (a_codes_e + int64_t(p) * code_rb + k2) : g.a.codes;
    const int rho = a_smem_row(g.a.pair, g.a.pair_g, kGated, Cfg::kCtaM, r);
    ptx::cp_async_16(st + w2_a_chunk<kTileK>(rho, c_idx), src, ok ? 16u : 0u);
  }

  // 2) A scales: 256 threads issue cp.async.ca.4
  const int j_sf = tid % kSfWords;
  const int c0_sf = kt * (kTileK / 16) + 4 * j_sf;
  int nv_sf = a_sf_cols_valid(g.a, kF) - c0_sf;
  nv_sf = nv_sf < 0 ? 0 : (nv_sf > 4 ? 4 : nv_sf);
  const uint8_t* sf_col = a_sf_e + a_sf_col_off(kF, c0_sf);
  const int r_sf_base = tid / kSfWords;
  constexpr int kSfRStep = 256 / kSfWords;
  const uint32_t sf_d0 = st + uint32_t(P::kSfOff + r_sf_base * P::kASfRowBytes + 4 * j_sf);
#pragma unroll
  for (int u = 0; u < kSfTrips; ++u) {
    uint32_t off;
    if constexpr (kRecompA) {
      const int r = r_sf_base + u * kSfRStep;
      const int p = (r < Cfg::kCtaM) ? a_phys_row(g.a, kF, kGated, m0 + r) : -1;
      off = (p >= 0) ? a_sf_row_unit<Cfg::kWide>(g.a, kF, ASfLoad::kCp4, p) : kSfNoRow;
    } else {
      off = sf_row[u];
    }
    const uint32_t d = sf_d0 + uint32_t(u * (P::kASfRowBytes * kSfRStep));
    const uint32_t nbytes = (off != kSfNoRow) ? uint32_t(nv_sf) : 0u;
    const uint8_t* src = (nbytes != 0u)
                             ? (sf_col + (Cfg::kWide ? a_sf_row_term_phys(g.a, kF, off)
                                                     : a_sf_row_term_cp4(off)))
                             : g.a.sf;
    ptx::cp_async_4(d, src, nbytes);
  }

  // 3) B activations: all 256 threads cooperate
  const uint32_t b_st = st + uint32_t(P::kBOff);
  if (g.b.tiled == 1) {
    const int kt128 = (kTileK == 64) ? (kt >> 1) : kt;
    const int kh = (kTileK == 64) ? (kt & 1) : 0;
    const uint8_t* src =
        static_cast<const uint8_t*>(g.b.x) + b_tile_byte(tile_t, b_k_tiles128, kt128, kh, kN, 0, 0);
    for (int off = tid * 16; off < P::kBBytes; off += 256 * 16) {
      ptx::cp_async_16(b_st + uint32_t(off), src + off, 16u);
    }
  } else {
    const int j = tid & (kBBlocks - 1);
    const int rb = tid / kBBlocks;
    const bool flip = (j & 4) != 0;
    const uint32_t base_off =
        uint32_t((j >> 2) * kN * 128 + rb * 128 + ((((j & 3) * 2) ^ (rb & 7)) << 4));
    if constexpr (!epi_gemm2(Cfg::kEpi)) {
      // G1: tiled == 2 (on-the-fly NVFP4 gather from global/L2)
      const int jg = kt * kBBlocks + j;
      const bool k_ok = jg < (g.b.k >> 4);
#pragma unroll
      for (int i = 0; i < kBRowIters; ++i) {
        const int r = rb + i * kBRowStride;
        if (r < kN) {
          const int tok = b_tok[i];
          const bool ok = (tok >= 0) && k_ok;
          uint64_t codes = 0;
          uint32_t s = 0;
          if (ok) {
            const uint8_t* xrow = static_cast<const uint8_t*>(g.b.x) + int64_t(tok) * g.b.x_ld;
            codes = __ldg(reinterpret_cast<const uint64_t*>(xrow + int64_t(jg) * 8));
            const int64_t sf_off =
                g.b.x_sf_swz
                    ? tensorrt_llm::kernels::get_sf_out_offset_128x4(tok, jg, g.b.x_sf_cols)
                    : (int64_t(tok) * g.b.x_sf_cols + jg);
            const uint8_t sfb = __ldg(g.b.sa + sf_off);
            s = dq::mul_f16x2(dq::cvt_e4m3x2_f16x2(uint32_t(sfb) | (uint32_t(sfb) << 8)),
                              dq::kF16x2_2p7);
          }
          const uint32_t addr_lo = b_st + base_off + uint32_t(i * kBRowStride * 128);
          const uint32_t a_first = flip ? (addr_lo ^ 16u) : addr_lo;
          const uint32_t a_second = flip ? addr_lo : (addr_lo ^ 16u);
          uint4 v;
          if (ok) {
            dequant8_f16_bytes_fold7(flip ? uint32_t(codes >> 32) : uint32_t(codes), s, v);
          } else {
            v = {0u, 0u, 0u, 0u};
          }
          ptx::sts128(a_first, v);
          if (ok) {
            dequant8_f16_bytes_fold7(flip ? uint32_t(codes) : uint32_t(codes >> 32), s, v);
          } else {
            v = {0u, 0u, 0u, 0u};
          }
          ptx::sts128(a_second, v);
        }
      }
    } else {
      // G2: tiled == 4 (compressed NVFP4 GEMM2 B tiles)
      const int kt128 = (kTileK == 64) ? (kt >> 1) : kt;
      const int j128 = (kTileK == 64) ? (((kt & 1) << 2) | j) : j;
      const bool k_ok = (kt128 < b_k_tiles128) && (kt128 * 128 + j128 * 16 < g.b.k);
      const int64_t tkt = int64_t(tile_t) * b_k_tiles128 + kt128;
      const uint8_t* const cb_base = static_cast<const uint8_t*>(g.b.x) + tkt * kN * 64 + j128 * 8;
      const uint8_t* const sf_base = g.b.sa + tkt * kN * 8 + j128;
#pragma unroll
      for (int i = 0; i < kBRowIters; ++i) {
        const int r = rb + i * kBRowStride;
        if (r < kN) {
          uint64_t codes = 0;
          uint32_t s = 0;
          if (k_ok) {
            codes = __ldg(reinterpret_cast<const uint64_t*>(cb_base + int64_t(r) * 64));
            const uint8_t sfb = __ldg(sf_base + int64_t(r) * 8);
            s = dq::mul_f16x2(dq::cvt_e4m3x2_f16x2(uint32_t(sfb) | (uint32_t(sfb) << 8)),
                              dq::kF16x2_2p7);
          }
          const uint32_t addr_lo = b_st + base_off + uint32_t(i * kBRowStride * 128);
          const uint32_t a_first = flip ? (addr_lo ^ 16u) : addr_lo;
          const uint32_t a_second = flip ? addr_lo : (addr_lo ^ 16u);
          uint4 v;
          if (k_ok) {
            dequant8_f16_bytes_fold7(flip ? uint32_t(codes >> 32) : uint32_t(codes), s, v);
          } else {
            v = {0u, 0u, 0u, 0u};
          }
          ptx::sts128(a_first, v);
          if (k_ok) {
            dequant8_f16_bytes_fold7(flip ? uint32_t(codes) : uint32_t(codes >> 32), s, v);
          } else {
            v = {0u, 0u, 0u, 0u};
          }
          ptx::sts128(a_second, v);
        }
      }
    }
  }

  ptx::cp_async_commit_group();
}

template <class Cfg>
__device__ __forceinline__ void wgmma2_loop(const GemmArgs& g, uint32_t smem, int tid) {
  using P = W2Plan<Cfg>;
  using Epi = Epilogue<EpiCfg<Cfg>>;
  constexpr int kTileK = Cfg::kTileK;
  constexpr int kSteps = kTileK / 16;  // 4 (K=64) or 8 (K=128)
  constexpr int kN = Cfg::kN;
  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr int kAcc = Cfg::kAccPerThread;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kS = Cfg::kStages;
  constexpr int kChunksPerRow = kTileK / 32;
  constexpr int kATrips = (Cfg::kCtaM * kChunksPerRow) / 256;
  constexpr int kSfWords = kTileK / 64;
  constexpr int kSfTrips = (Cfg::kCtaM * kSfWords + 255) / 256;
  constexpr int kBBlocks = kTileK / 16;
  constexpr int kBRowStride = 256 / kBBlocks;
  constexpr int kBRowIters = (kN + kBRowStride - 1) / kBRowStride;
  // Register-tier selection (verified on sm_90a for <= 128 regs, 0 spills, 2 CTA/SM):
  //   kSingleMi   : 512x24         -> per-mi sf + c0,c1 + areg[4] + wait<0> + recompute A rows
  //   kSingleAReg : 256x72, 256x80 -> single-buffered areg + per-mi chunk + wait<0>
  //   kStreamChunk: 256x8, 256x48  -> double-buffered areg + per-mi chunk + wait<1>
  //   kSingleCh   : 256x16         -> double-buffered areg + single-buffered ch + wait<1>
  //   otherwise   : 256x24         -> double-buffered areg + double-buffered ch + wait<1>
  constexpr bool kSingleMi = (kM64 >= 4);
  constexpr bool kSingleAReg = !kSingleMi && (kAcc >= 72);
  constexpr bool kStreamChunk = !kSingleMi && !kSingleAReg && (kN == 8 || kAcc == 48);
  constexpr bool kSingleCh = !kSingleMi && !kSingleAReg && !kStreamChunk && (kTileK == 128);
  constexpr bool kRecompA = (kSingleMi || kAcc >= 80 || (Cfg::kCtaM == 256 && kN == 48));
  using Mma = ptx::WgmmaRS<kN, true>;

  static_assert(kS >= 3, "wgmma2 requires at least 3 stages");
  static_assert(sf_kind(kF) == SfKind::kE4M3, "wgmma2 supports NVFP4 (E4M3 scales)");

  ptx::pdl_wait();
  const int wg = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const uint32_t selq = sel_q(lane & 3);

  W2AFrag fr[kM64];
#pragma unroll
  for (int mi = 0; mi < kM64; ++mi) {
    fr[mi] = w2_frag_init<Cfg>(g.a.pair, g.a.pair_g, wg * kM64 + mi, warp, lane);
  }

  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + kTileK - 1) / kTileK;
  const int b_k_tiles128 = (g.b.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  const int64_t code_rb = g.a.k_phys >> 1;

  const int r_base = tid / kChunksPerRow;
  const int r_step = 256 / kChunksPerRow;
  const int r_sf_base = tid / kSfWords;
  const int r_sf_step = 256 / kSfWords;
  const int rb_b = tid / kBBlocks;

#pragma unroll 1
  for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
    const TileInfo ti = tile_info<Cfg>(g, tile, m_tiles);
    const uint8_t* const a_codes_e = g.a.codes + int64_t(ti.e) * g.a.codes_expert_stride;
    const uint8_t* const a_sf_e = g.a.sf + int64_t(ti.e) * g.a.sf_expert_stride;

    int a_p[kATrips];
    uint32_t sf_row[kSfTrips];
    if constexpr (!kRecompA) {
#pragma unroll
      for (int u = 0; u < kATrips; ++u) {
        const int r = r_base + u * r_step;
        a_p[u] = a_phys_row(g.a, kF, kGated, ti.m0 + r);
      }
#pragma unroll
      for (int u = 0; u < kSfTrips; ++u) {
        const int r = r_sf_base + u * r_sf_step;
        const int p = (r < Cfg::kCtaM) ? a_phys_row(g.a, kF, kGated, ti.m0 + r) : -1;
        sf_row[u] = (p >= 0) ? a_sf_row_unit<Cfg::kWide>(g.a, kF, ASfLoad::kCp4, p) : kSfNoRow;
      }
    }

    int b_tok[kBRowIters];
#pragma unroll
    for (int i = 0; i < kBRowIters; ++i) b_tok[i] = -1;
    if constexpr (!epi_gemm2(Cfg::kEpi)) {
      if (g.b.tiled == 2) {
#pragma unroll
        for (int i = 0; i < kBRowIters; ++i) {
          const int r = rb_b + i * kBRowStride;
          if (r < kN && r < ti.n_valid) {
            b_tok[i] = __ldg(g.b.permuted_src + ti.n0 + r) / g.b.top_k;
          }
        }
      }
    }

    // Prologue: pre-fill up to (kS - 1) pipeline stages.
    const int n_pre = (kS - 1) < k_tiles ? (kS - 1) : k_tiles;
#pragma unroll 1
    for (int kt = 0; kt < n_pre; ++kt) {
      const uint32_t st = smem + uint32_t((kt % kS) * P::kStageBytes);
      w2_issue_stage<Cfg, kRecompA>(g, st, ti.e, ti.m0, ti.t, kt, b_k_tiles128, tid, a_codes_e,
                                    a_sf_e, code_rb, a_p, sf_row, b_tok);
    }

    float acc[kAcc];
#pragma unroll
    for (int i = 0; i < kAcc; ++i) acc[i] = 0.f;
    ptx::fence_operands(acc);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = kt % kS;
      const uint32_t st = smem + uint32_t(cur * P::kStageBytes);
      if (kt + (kS - 1) < k_tiles) {
        ptx::cp_async_wait_group<kS - 2>();
      } else {
        ptx::cp_async_wait_group<0>();
      }
      ptx::fence_proxy_async_smem();
      __syncthreads();

      if (kt + (kS - 1) < k_tiles) {
        const int nxt = kt + (kS - 1);
        const uint32_t nxt_st = smem + uint32_t((nxt % kS) * P::kStageBytes);
        w2_issue_stage<Cfg, kRecompA>(g, nxt_st, ti.e, ti.m0, ti.t, nxt, b_k_tiles128, tid,
                                      a_codes_e, a_sf_e, code_rb, a_p, sf_row, b_tok);
      }

      const uint32_t b_st = st + uint32_t(P::kBOff);
      const uint64_t b_d0 = ptx::b_desc<kN>(b_st, 0);
      const uint64_t b_d1 = (kTileK == 128) ? ptx::b_desc<kN>(b_st, 4) : b_d0;

      if constexpr (kSingleMi) {
        static_for<0, kM64>([&](auto mi_c) {
          constexpr int mi = decltype(mi_c)::value;
          uint32_t a_mi[4];
          static_for<0, kSteps>([&](auto step) {
            constexpr int s = decltype(step)::value;
            const uint64_t desc = (s < 4 ? b_d0 : b_d1) + uint64_t((s & 3) * 2);
            uint4 c0, c1;
            w2_load_chunk(st, fr[mi], s >> 1, c0, c1);
            const uint32_t p = p_from_rows(c0, c1, (s & 1) * 2, selq);
            const uint16_t sfp = w2_load_sf_step<Cfg>(st, fr[mi], s);
            dq_nvfp4_bytes<0>(p, sfp, a_mi);
            ptx::wgmma_fence();
            Mma::template run<mi * (kN / 2)>(acc, a_mi, desc);
            ptx::wgmma_commit();
            ptx::wgmma_wait<0>();
          });
        });
      } else if constexpr (kSingleAReg) {
        uint32_t sf[kM64][4];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) w2_load_sf<Cfg>(st, fr[mi], sf[mi]);
        uint32_t areg[kM64][4];
        static_for<0, kSteps>([&](auto step) {
          constexpr int s = decltype(step)::value;
          const uint64_t desc = (s < 4 ? b_d0 : b_d1) + uint64_t((s & 3) * 2);
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            uint4 c0, c1;
            w2_load_chunk(st, fr[mi], s >> 1, c0, c1);
            const uint32_t p = p_from_rows(c0, c1, (s & 1) * 2, selq);
            dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[mi]);
          }
          ptx::wgmma_fence();
          static_for<0, kM64>([&](auto mi_c) {
            constexpr int mi = decltype(mi_c)::value;
            Mma::template run<mi * (kN / 2)>(acc, areg[mi], desc);
          });
          ptx::wgmma_commit();
          ptx::wgmma_wait<0>();
        });
      } else if constexpr (kStreamChunk) {
        uint32_t sf[kM64][4];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) w2_load_sf<Cfg>(st, fr[mi], sf[mi]);
        uint32_t areg[2][kM64][4];
        static_for<0, kSteps>([&](auto step) {
          constexpr int s = decltype(step)::value;
          const uint64_t desc = (s < 4 ? b_d0 : b_d1) + uint64_t((s & 3) * 2);
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            uint4 c0, c1;
            w2_load_chunk(st, fr[mi], s >> 1, c0, c1);
            const uint32_t p = p_from_rows(c0, c1, (s & 1) * 2, selq);
            dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[s & 1][mi]);
          }
          ptx::wgmma_fence();
          static_for<0, kM64>([&](auto mi_c) {
            constexpr int mi = decltype(mi_c)::value;
            Mma::template run<mi * (kN / 2)>(acc, areg[s & 1][mi], desc);
          });
          ptx::wgmma_commit();
          ptx::wgmma_wait<1>();
        });
        ptx::wgmma_wait<0>();
      } else if constexpr (kSingleCh) {
        uint32_t sf[kM64][4];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) w2_load_sf<Cfg>(st, fr[mi], sf[mi]);
        uint32_t areg[2][kM64][4];
        uint4 ch[kM64][2];
        static_for<0, kSteps>([&](auto step) {
          constexpr int s = decltype(step)::value;
          if constexpr ((s & 1) == 0) {
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              w2_load_chunk(st, fr[mi], s >> 1, ch[mi][0], ch[mi][1]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            const uint32_t p = p_from_rows(ch[mi][0], ch[mi][1], (s & 1) * 2, selq);
            dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[s & 1][mi]);
          }
          const uint64_t desc = (s < 4 ? b_d0 : b_d1) + uint64_t((s & 3) * 2);
          ptx::wgmma_fence();
          static_for<0, kM64>([&](auto mi_c) {
            constexpr int mi = decltype(mi_c)::value;
            Mma::template run<mi * (kN / 2)>(acc, areg[s & 1][mi], desc);
          });
          ptx::wgmma_commit();
          ptx::wgmma_wait<1>();
        });
        ptx::wgmma_wait<0>();
      } else {
        uint32_t sf[kM64][4];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) w2_load_sf<Cfg>(st, fr[mi], sf[mi]);
        uint32_t areg[2][kM64][4];
        uint4 ch[2][kM64][2];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) w2_load_chunk(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
        static_for<0, kSteps>([&](auto step) {
          constexpr int s = decltype(step)::value;
          if constexpr ((s & 1) == 0 && (s + 2) < kSteps) {
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              w2_load_chunk(st, fr[mi], (s >> 1) + 1, ch[((s >> 1) + 1) & 1][mi][0],
                            ch[((s >> 1) + 1) & 1][mi][1]);
            }
          }
          constexpr int cbuf = (s >> 1) & 1;
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            const uint32_t p = p_from_rows(ch[cbuf][mi][0], ch[cbuf][mi][1], (s & 1) * 2, selq);
            dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[s & 1][mi]);
          }
          const uint64_t desc = (s < 4 ? b_d0 : b_d1) + uint64_t((s & 3) * 2);
          ptx::wgmma_fence();
          static_for<0, kM64>([&](auto mi_c) {
            constexpr int mi = decltype(mi_c)::value;
            Mma::template run<mi * (kN / 2)>(acc, areg[s & 1][mi], desc);
          });
          ptx::wgmma_commit();
          ptx::wgmma_wait<1>();
        });
        ptx::wgmma_wait<0>();
      }
    }

    ptx::cp_async_wait_all();
    ptx::fence_operands(acc);
    __syncthreads();
    // Epilogue reuses SMEM base 0 (disjoint in time from the K-loop stages above).
    Epi::apply(acc, g, ti.e, ti.m0, ti.t, ti.n0, ti.n_valid, wg, warp, lane, smem);
    __syncthreads();
  }
  ptx::pdl_launch_dependents();
}

}  // namespace wgmma2
}  // namespace fp4_sm90
}  // namespace flashinfer
