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
// 4-warp (128-thread) K=256 S=2 non-WS cp.async.cg.16 mma.sync.m16n8k16 kernel for small-N
// (N in {8, 16}) NVFP4 (FP16) GEMMs. Uses 8 threads per weight row (128 B/row full cache-line
// coalescing) and contiguous 2048 B SF128x4 scale block loads.
//
// SMEM per stage (K_TILE = 256, 2 stages):
//   A_codes: CTA_M * 128 B (16B XOR swizzled: chunk16 = c16 ^ (slot & 7))
//   A_sf   : CTA_M * 16 B  (16 E4M3 scale bytes per row for K=256)
//   B_f16  : N * 264 * 2 B (padded stride 264 FP16 = 528 B, 16B aligned, bank-conflict-free LDS)
// Epilogue reuses the base of SMEM after cp_async_wait_all() + __syncthreads() (0 extra bytes).
//
// Occupancy on H100 (228 KB SMEM): 128x8/16 -> 4 CTA/SM (45.3 / 53.8 KB),
//                                  256x8/16 -> 2 CTA/SM (82.2 / 90.6 KB).
// For gated G1, warp w owns matching (gate, up) m16 pairs in registers, avoiding any SMEM
// gate/up exchange or extra barrier before activation.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "fp4_sm90/a_layout.cuh"
#include "fp4_sm90/dequant.cuh"
#include "fp4_sm90/epilogue.cuh"
#include "fp4_sm90/params.cuh"
#include "fp4_sm90/wgmma.cuh"

namespace flashinfer {
namespace fp4_sm90 {
namespace mma4 {

constexpr int kMma4KT = 256;
constexpr int kMma4Stages = 2;
constexpr int kMma4BStride = 264;  // FP16 elements per N row (528 B, 132 banks % 32 == 4)
constexpr int kSmemLimitMma4 = 96 * 1024;

template <int CTA_M, int N>
constexpr size_t mma4_stage_bytes() {
  return (size_t(CTA_M) * 128u + size_t(CTA_M) * 16u + size_t(N) * kMma4BStride * 2u + 127u) &
         ~size_t(127u);
}

template <class Cfg>
constexpr size_t mma4_smem_bytes() {
  return size_t(Cfg::kStages) * mma4_stage_bytes<Cfg::kCtaM, Cfg::kN>();
}

// Dequant 4 packed row bytes p = [B0, B1, B2, B3] (B0/B2=row g, B1/B3=row g+8) with 2 E4M3 scales
// into wgmma/mma.sync A fragment registers a[0..3] (fold7: E2M1 * sf * 2^-7).
__device__ __forceinline__ void dq_nvfp4_bytes_fold7_any(uint32_t p, uint16_t sf2,
                                                         uint32_t (&a)[4]) {
  const uint32_t z = dq::cvt_e4m3x2_f16x2(sf2);
  dq::apply_pair_f16_bytes<false>(p, dq::mul_f16x2(z, dq::kF16x2_2p7), 0u, a);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float (&d)[4], const uint32_t (&a)[4],
                                                     const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void red_add_bf16x8_any(void* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ptx::red_add_bf16x8(dst, v);
#else
  __nv_bfloat162* const p = reinterpret_cast<__nv_bfloat162*>(dst);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 bv;
    std::memcpy(&bv, &w[i], sizeof(bv));
    atomicAdd(&p[i], bv);
  }
#endif
}

// Physical weight row for SMEM `slot` in [0, CTA_M), or -1 if out of bounds.
// Gated layout: slot in [0, CTA_M/2) holds gate logical rows (h=1),
// [CTA_M/2, CTA_M) holds up logical rows (h=0).
template <int CTA_M, bool kGated>
__device__ __forceinline__ int slot_phys_row(const ASrc& a, int m0, int slot) {
  if constexpr (!kGated) {
    const int pr = m0 + slot;
    return (pr < a.rows && pr < a.rows_phys) ? pr : -1;
  } else {
    constexpr int kHalf = CTA_M / 2;
    const bool is_up = slot >= kHalf;
    const int log_r = is_up ? (slot - kHalf) : slot;
    const int out_r = (m0 >> 1) + log_r;
    if (out_r >= a.half_rows) return -1;
    const int pr = pair_phys_row(a.pair, a.half_rows, a.pair_g, is_up ? 0 : 1, out_r);
    return (pr >= 0 && pr < a.rows_phys) ? pr : -1;
  }
}

template <class T>
__device__ __forceinline__ void store16_row(T* dst, int c0, int ncols, const uint4& o0,
                                            const uint4& o1) {
  if (c0 + 16 <= ncols && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    reinterpret_cast<uint4*>(dst)[0] = o0;
    reinterpret_cast<uint4*>(dst)[1] = o1;
  } else {
    const uint32_t w[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (c0 + i < ncols) {
        reinterpret_cast<uint16_t*>(dst)[i] = uint16_t(w[i >> 1] >> (16 * (i & 1)));
      }
    }
  }
}

template <class Cfg, class T, int kPairs, int kUpDim, int kN8>
__device__ __forceinline__ void mma4_epilogue(const float (&acc)[kPairs][kUpDim][kN8][4],
                                              const GemmArgs& g, uint32_t smem, int tid, int warp,
                                              int lg, int lq, int e, int m0, int n_tile, int n0,
                                              int p_end, int b_tiled) {
  constexpr int kCtaM = Cfg::kCtaM;
  constexpr int kN = Cfg::kN;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kGemm2 = epi_gemm2(Cfg::kEpi);
  constexpr bool kFqNvfp4 = epi_fq(Cfg::kEpi) == Fq::kNvfp4;
  constexpr uint8_t kRecipe = epi_recipe(Cfg::kEpi);
  constexpr int kHalf = kCtaM / 2;

  const float alpha = g.epi.alpha != nullptr ? __ldg(g.epi.alpha + e) : 1.f;
  const float acc_scale = (!kGemm2 && b_tiled == 2) ? (128.f * 128.f) : 128.f;
  const float a_eff = alpha * acc_scale;
  const int ncols = kGated ? (g.a.rows >> 1) : g.a.rows;
  const int kp = ((ncols + 127) / 128) * 128;
  const int64_t bias0 = int64_t(e) * g.a.rows;

  if constexpr (kGated && kFqNvfp4) {
    // G1: register-local gate*up activation -> T staging [N][kHalf] in smem -> NVFP4 SW128.
    const int act = g.epi.act;
    const epi::ActQ aq = epi::act_params(act, g.epi.act_x, g.epi.act_y, g.epi.act_z, e);
    const uint32_t st_out = smem;  // [N][kHalf] uint16_t (max 16 * 128 * 2 = 4 KB)
    const int out_m0 = m0 >> 1;
    const bool bias_f16 = g.epi.bias_f16 != 0;
    const bool bias_f32 = g.epi.bias_trtllm != 0;
    const __nv_bfloat16* const lora = static_cast<const __nv_bfloat16*>(g.epi.lora);
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
#pragma unroll
      for (int nb = 0; nb < kN8; ++nb) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = nb * 8 + 2 * lq + (i & 1);
          const int m_loc = p * 64 + warp * 16 + lg + ((i >> 1) * 8);
          const int c = out_m0 + m_loc;
          float y = 0.f;
          if (n0 + r < p_end && c < ncols) {
            float gv = epi::round_x<T>(acc[p][0][nb][i] * a_eff);
            float uv = epi::round_x<T>(acc[p][1][nb][i] * a_eff);
            if (g.epi.bias != nullptr) {
              if (bias_f32) {
                gv += __ldg(static_cast<const float*>(g.epi.bias) + bias0 +
                            trtllm_perm(2 * c + 1)) *
                      alpha;
                uv += __ldg(static_cast<const float*>(g.epi.bias) + bias0 + trtllm_perm(2 * c)) *
                      alpha;
              } else {
                const int64_t og = bias0 + int64_t(ncols) + c;
                const int64_t ou = bias0 + int64_t(c);
                if (bias_f16) {
                  gv += __half2float(__ldg(static_cast<const half*>(g.epi.bias) + og));
                  uv += __half2float(__ldg(static_cast<const half*>(g.epi.bias) + ou));
                } else {
                  gv +=
                      __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(g.epi.bias) + og));
                  uv +=
                      __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(g.epi.bias) + ou));
                }
              }
            }
            if (lora != nullptr) {
              const __nv_bfloat16* d =
                  lora + int64_t(__ldg(g.epi.lora_row + n0 + r)) * g.epi.lora_ld + c;
              uv += epi::to_f<__nv_bfloat16>(d[0]);
              gv += epi::to_f<__nv_bfloat16>(d[g.epi.lora_half]);
            }
            y = epi::act_gated<epi::kActFixed>(act, gv, uv, aq);
          }
          const uint32_t addr = st_out + uint32_t((r * kHalf + m_loc) * 2);
          epi::sts16(addr, epi::bits(epi::from_f<T>(y)));
        }
      }
    }
    __syncthreads();

    const float fq_g = g.epi.fq_global != nullptr
                           ? __ldg(g.epi.fq_global + (g.epi.fq_per_expert ? e : 0))
                           : 1.f;
    constexpr int kBlocks = kHalf / 16;  // 4 for 128, 8 for 256
    uint8_t* const outb = static_cast<uint8_t*>(g.epi.out);
    T* const act_out = static_cast<T*>(g.epi.act_out);
    const int k_tiles_out = (static_cast<int>(g.epi.out_ld) + 127) / 128;
    for (int it = tid; it < kN * kBlocks; it += 128) {
      const int r = it / kBlocks;
      const int blk = it - r * kBlocks;
      const int c0 = out_m0 + blk * 16;
      const bool ok = (n0 + r < p_end) && (c0 < ncols);
      uint4 o[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
      if (ok) {
        const uint32_t addr = st_out + uint32_t((r * kHalf + blk * 16) * 2);
        const uint4 t0 = epi::lds128(addr);
        const uint4 t1 = epi::lds128(addr + 16u);
        if (act_out != nullptr) {
          store16_row(act_out + int64_t(n0 + r) * g.epi.act_out_ld + c0, c0, ncols, t0, t1);
        }
        auto v = epi::packed16<T>(t0, t1);
        uint8_t sf = 0;
        epi::nvfp4_block<kRecipe, epi::kExact, T, T>(v, fq_g, 0.f, o, sf);
      }
      if (g.epi.out_tiled && c0 < kp) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c = c0 + 8 * u;
          *reinterpret_cast<uint4*>(
              outb + b_tile_byte(n_tile, k_tiles_out, c >> 7, (c >> 6) & 1, kN, r, c & 63)) = o[u];
        }
      } else if (ok) {
        store16_row(static_cast<T*>(g.epi.out) + int64_t(n0 + r) * g.epi.out_ld + c0, c0, ncols,
                    o[0], o[1]);
      }
    }
    // Last m-tile zeroes K padding halves past covered columns.
    if (g.epi.out_tiled && m0 + kCtaM >= g.a.rows && (out_m0 + kHalf) < kp) {
      for (int hf = (out_m0 + kHalf) >> 6; hf < (kp >> 6); ++hf) {
        uint4* dst = reinterpret_cast<uint4*>(
            outb + b_tile_byte(n_tile, k_tiles_out, hf >> 1, hf & 1, kN, 0, 0));
        for (int i = tid; i < kN * 8; i += 128) dst[i] = make_uint4(0, 0, 0, 0);
      }
    }
  } else if constexpr (kGemm2) {
    // G2: T staging [N][kCtaM] in smem (max 16 * 256 * 2 = 8 KB) -> REDG.E.ADD.BF16x8 or STG.
    constexpr bool kAllowFinRed = std::is_same_v<T, __nv_bfloat16>;
    bool fin_red = false;
    if constexpr (kAllowFinRed) fin_red = (g.epi.out_tiled == 2);
    const bool pt = g.epi.tok_scale != nullptr;
    const uint32_t st_out = smem;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
#pragma unroll
      for (int nb = 0; nb < kN8; ++nb) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = nb * 8 + 2 * lq + (i & 1);
          const int m_loc = p * 64 + warp * 16 + lg + ((i >> 1) * 8);
          const int c = m0 + m_loc;
          float y = 0.f;
          if (n0 + r < p_end && c < ncols) {
            const float rs = pt ? epi::mul_ftz(alpha, __ldg(g.epi.tok_scale + n0 + r)) : 1.f;
            float v = acc[p][0][nb][i] * (pt ? (rs * acc_scale) : a_eff);
            if (g.epi.bias != nullptr) {
              if (g.epi.bias_trtllm) {
                v += __ldg(static_cast<const float*>(g.epi.bias) + bias0 + trtllm_perm(c)) * alpha;
              } else if (g.epi.bias_f16) {
                v += __half2float(__ldg(static_cast<const half*>(g.epi.bias) + bias0 + c));
              } else {
                v += __bfloat162float(
                    __ldg(static_cast<const __nv_bfloat16*>(g.epi.bias) + bias0 + c));
              }
            }
            if constexpr (kAllowFinRed) {
              if (fin_red) {
                const float wk = epi::fin_ld_w(g.epi.fin_weights, g.epi.fin_w_dtype,
                                               __ldg(g.epi.fin_perm + n0 + r));
                v *= wk;
              }
            }
            y = v;
          }
          const uint32_t addr = st_out + uint32_t((r * kCtaM + m_loc) * 2);
          epi::sts16(addr, epi::bits(epi::from_f<T>(y)));
        }
      }
    }
    __syncthreads();

    constexpr int kChunks = kCtaM / 8;  // 16 for 128, 32 for 256
    constexpr int kRowsPerPass = 128 / kChunks;
    const bool vec_ok = (m0 + kCtaM <= ncols) && (g.epi.out_ld % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(g.epi.out) & 15) == 0);
    if (vec_ok) {
      const int r0 = tid / kChunks;
      const int ch = tid % kChunks;
#pragma unroll 1
      for (int r = r0; r < kN; r += kRowsPerPass) {
        if (n0 + r < p_end) {
          const uint4 v = epi::lds128(st_out + uint32_t((r * kCtaM + ch * 8) * 2));
          if constexpr (kAllowFinRed) {
            if (fin_red) {
              const int tok = __ldg(g.epi.fin_perm + n0 + r) / g.epi.fin_top_k;
              red_add_bf16x8_any(
                  static_cast<__nv_bfloat16*>(g.epi.out) + int64_t(tok) * g.epi.out_ld + m0 +
                      ch * 8,
                  v);
              continue;
            }
          }
          *reinterpret_cast<uint4*>(static_cast<T*>(g.epi.out) +
                                    int64_t(n0 + r) * g.epi.out_ld + m0 + ch * 8) = v;
        }
      }
    } else {
      // Scalar tail fallback (unaligned or ncols tail).
      for (int it = tid; it < kN * kCtaM; it += 128) {
        const int r = it / kCtaM;
        const int m_loc = it - r * kCtaM;
        const int c = m0 + m_loc;
        if (n0 + r < p_end && c < ncols) {
          uint16_t raw_b;
          asm volatile("ld.shared.u16 %0, [%1];"
                       : "=h"(raw_b)
                       : "r"(st_out + uint32_t((r * kCtaM + m_loc) * 2)));
          T bv;
          std::memcpy(&bv, &raw_b, sizeof(bv));
          if constexpr (kAllowFinRed) {
            if (fin_red) {
              const int tok = __ldg(g.epi.fin_perm + n0 + r) / g.epi.fin_top_k;
              __nv_bfloat16* p = static_cast<__nv_bfloat16*>(g.epi.out) +
                                 int64_t(tok) * g.epi.out_ld + c;
              atomicAdd(p, bv);
              continue;
            }
          }
          static_cast<T*>(g.epi.out)[int64_t(n0 + r) * g.epi.out_ld + c] = bv;
        }
      }
    }
  }
}

template <int kCtaM, int kN, bool kGated, bool kGemm2>
struct TileCtx {
  static constexpr int kASfLoads = kCtaM / 128;
  int n_tile, m0, e, n0, p_end, n_valid;
  const uint8_t* a_codes_e;
  const uint8_t* a_sf_e;
  const uint8_t* a_base;  // !kGated: m0+r_tid, kGated: (m0>>1)+r_tid (up half)
  bool sf_fast;
  union {
    struct {
      const uint8_t* sf_blk0_base;
      const uint8_t* sf_blk1_base;
    };
    const uint8_t* sf_src_base[kASfLoads];
  };
  uint32_t sf_ok_mask;
  union {
    int b_tok2[kGemm2 ? 1 : (kN / 8)];
    int b_tok3[kGemm2 ? 1 : (kN / 4)];
  };
};

template <class Cfg>
__device__ __forceinline__ void mma4_loop(const GemmArgs& g, uint32_t smem, int tid) {
  constexpr int kCtaM = Cfg::kCtaM;
  constexpr int kN = Cfg::kN;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kGemm2 = epi_gemm2(Cfg::kEpi);
  constexpr bool kFqNvfp4 = epi_fq(Cfg::kEpi) == Fq::kNvfp4;
  static_assert((kGated && kFqNvfp4) || kGemm2,
                "mma4 supports gated NVFP4 GEMM1 and GEMM2 only");
  static_assert(Cfg::kStages == kMma4Stages, "mma4 uses S=2 stages");
  constexpr size_t kStageBytes = mma4_stage_bytes<kCtaM, kN>();
  static_assert(kStageBytes >= size_t(kN) * size_t(kGated ? (kCtaM / 2) : kCtaM) * 2u,
                "epilogue staging fits in one stage");
  constexpr uint32_t kASfOff = uint32_t(kCtaM * 128);
  constexpr uint32_t kBOff = uint32_t(kCtaM * 144);
  constexpr int kN8 = kN / 8;
  constexpr int kHalf = kCtaM / 2;
  constexpr int kPairs = kGated ? (kHalf / 64) : (kCtaM / 64);
  constexpr int kACodeLoads = kCtaM / 16;  // 8 for 128, 16 for 256 (128B/row, 8T/row)
  constexpr int kASfLoads = kCtaM / 128;   // 1 for 128, 2 for 256
  constexpr int kBVecLoads = (kN * 32) / 128;  // 2 for N=8, 4 for N=16 (16B loads per B tile)

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lg = lane >> 2;
  const int lq = lane & 3;
  const int r_tid = tid >> 3;  // 0..15
  const int c16 = tid & 7;     // 0..7
  const uint32_t sel_pair = uint32_t(lq) | (uint32_t(4 + lq) << 4);

  const int m_tiles = (g.a.rows + kCtaM - 1) / kCtaM;
  const int k_tiles256 = (g.a.k + kMma4KT - 1) / kMma4KT;
  const int k_tiles128 = (g.a.k + 127) / 128;
  const int k_phys_half = g.a.k_phys >> 1;
  const int64_t half_code_bytes = int64_t(g.a.half_rows) * k_phys_half;
  const int sf_cols = (g.a.k_phys + 15) >> 4;
  const int sf_cols_pad = (sf_cols + 3) & ~3;
  const int sf_cols_valid = (g.a.k + 15) >> 4;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  const int b_tiled = g.b.tiled;
  const bool a_up_gate = kGated && (g.a.pair == Pair::kUpGateHalves);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ptx::pdl_wait();
#endif

  using Ctx = TileCtx<kCtaM, kN, kGated, kGemm2>;
  auto init_tile_ctx = [&](int tile) -> Ctx {
    Ctx ctx{};
    ctx.n_tile = tile / m_tiles;
    const int m_tile = tile - ctx.n_tile * m_tiles;
    ctx.m0 = m_tile * kCtaM;
    ctx.e = g.sched.tile_expert ? __ldg(g.sched.tile_expert + ctx.n_tile) : 0;
    ctx.n0 = g.sched.tile_n0 ? __ldg(g.sched.tile_n0 + ctx.n_tile) : ctx.n_tile * kN;
    ctx.p_end = g.sched.expert_offset ? __ldg(g.sched.expert_offset + ctx.e + 1) : g.b.tokens;
    ctx.n_valid = (ctx.n0 + kN <= ctx.p_end) ? kN : (ctx.p_end > ctx.n0 ? ctx.p_end - ctx.n0 : 0);

    ctx.a_codes_e =
        static_cast<const uint8_t*>(g.a.codes) + int64_t(ctx.e) * g.a.codes_expert_stride;
    ctx.a_sf_e = g.a.sf + int64_t(ctx.e) * g.a.sf_expert_stride;

    // K-invariant A code base pointer (constant row stride 16 * k_phys_half)
    if constexpr (!kGated) {
      ctx.a_base = ctx.a_codes_e + int64_t(ctx.m0 + r_tid) * k_phys_half + c16 * 16;
    } else {
      ctx.a_base = ctx.a_codes_e + int64_t((ctx.m0 >> 1) + r_tid) * k_phys_half + c16 * 16;
    }

    // Contiguous SF128x4 scale block fast path:
    //   - non-gated and gated 256x*: 2048 B blocks via cp.async.16
    //   - gated 128x*:               1024 B half-blocks via cp.async.8 (sf_half8)
    // Only write sf_blk{0,1}_base when sf_fast is true, sf_src_base otherwise (union).
    ctx.sf_fast = false;
    ctx.sf_ok_mask = 0u;
    if constexpr (!kGated) {
      ctx.sf_fast = ((g.a.k & 255) == 0) && (ctx.m0 + kCtaM <= g.a.rows) &&
                    (ctx.m0 + kCtaM <= g.a.rows_phys);
      if (ctx.sf_fast) {
        ctx.sf_blk0_base = ctx.a_sf_e + int64_t(ctx.m0 >> 7) * sf_cols_pad * 128;
        if constexpr (kCtaM == 256) {
          ctx.sf_blk1_base = ctx.a_sf_e + int64_t((ctx.m0 + 128) >> 7) * sf_cols_pad * 128;
        }
      }
    } else if constexpr (kCtaM == 256) {
      ctx.sf_fast = ((g.a.k & 255) == 0) && (g.a.pair == Pair::kUpGateHalves) &&
                    ((g.a.half_rows & 127) == 0) && ((ctx.m0 >> 1) + 128 <= g.a.half_rows) &&
                    (g.a.half_rows + (ctx.m0 >> 1) + 128 <= g.a.rows_phys);
      if (ctx.sf_fast) {
        const int r_blk0 = g.a.half_rows + (ctx.m0 >> 1);
        const int r_blk1 = ctx.m0 >> 1;
        ctx.sf_blk0_base = ctx.a_sf_e + int64_t(r_blk0 >> 7) * sf_cols_pad * 128;
        ctx.sf_blk1_base = ctx.a_sf_e + int64_t(r_blk1 >> 7) * sf_cols_pad * 128;
      }
    } else {
      ctx.sf_fast = ((g.a.k & 255) == 0) && (g.a.pair == Pair::kUpGateHalves) &&
                    ((g.a.half_rows & 63) == 0) && ((ctx.m0 >> 1) + 64 <= g.a.half_rows) &&
                    (g.a.half_rows + (ctx.m0 >> 1) + 64 <= g.a.rows_phys) &&
                    ((reinterpret_cast<uintptr_t>(g.a.sf) & 7u) == 0) &&
                    ((g.a.sf_expert_stride & 7) == 0);
      if (ctx.sf_fast) {
        const int r_g0 = g.a.half_rows + (ctx.m0 >> 1);
        const int r_u0 = ctx.m0 >> 1;
        ctx.sf_blk0_base =
            ctx.a_sf_e + int64_t(r_g0 >> 7) * sf_cols_pad * 128 + (((r_g0 >> 6) & 1) * 8);
        ctx.sf_blk1_base =
            ctx.a_sf_e + int64_t(r_u0 >> 7) * sf_cols_pad * 128 + (((r_u0 >> 6) & 1) * 8);
      }
    }
    if (!ctx.sf_fast) {
#pragma unroll
      for (int l = 0; l < kASfLoads; ++l) {
        const int slot = tid + l * 128;
        const int pr = slot_phys_row<kCtaM, kGated>(g.a, ctx.m0, slot);
        if (pr >= 0) ctx.sf_ok_mask |= (1u << l);
        ctx.sf_src_base[l] =
            (pr >= 0) ? (ctx.a_sf_e + a_sf_row_off(g.a, AFmt::kNvfp4Swz128x4, pr)) : ctx.a_sf_e;
      }
    }

    // Precompute token indices for on-the-fly MoE gathers (G1 only).
    if constexpr (!kGemm2) {
      if (b_tiled == 2) {
#pragma unroll
        for (int b = 0; b < kN / 8; ++b) {
          const int rb = (tid >> 4) + b * 8;
          ctx.b_tok2[b] =
              (rb < ctx.n_valid) ? (__ldg(g.b.permuted_src + ctx.n0 + rb) / g.b.top_k) : -1;
        }
      } else if (b_tiled == 3) {
#pragma unroll
        for (int b = 0; b < kN / 4; ++b) {
          const int rb = (tid >> 5) + b * 4;
          ctx.b_tok3[b] =
              (rb < ctx.n_valid) ? (__ldg(g.b.permuted_src + ctx.n0 + rb) / g.b.top_k) : -1;
        }
      }
    }
    return ctx;
  };

  auto issue_stage = [&](int s, const Ctx& ctx, int kt256) {
    const uint32_t st = smem + uint32_t(size_t(s) * kStageBytes);
    const int k_base = kt256 * kMma4KT;
    const int k_byte_off = kt256 * 128;
    const int rem = (g.a.k - (k_base + c16 * 32)) >> 1;
    const uint32_t base_sz = (rem > 0) ? (rem >= 16 ? 16u : uint32_t(rem)) : 0u;

    // 1. A_codes: 8 threads/row x 16 B = 128 B full cache-line coalesced cp.async.cg.16.
    if constexpr (!kGated) {
      const uint8_t* ptr = ctx.a_base + int64_t(k_byte_off);
      const int64_t row_step = int64_t(16) * k_phys_half;
#pragma unroll
      for (int l = 0; l < kACodeLoads; ++l) {
        const int slot = r_tid + l * 16;
        const int swz = c16 ^ (slot & 7);
        const uint32_t dst = st + uint32_t(slot * 128 + swz * 16);
        const int pr = ctx.m0 + slot;
        const bool ok = (pr < g.a.rows) && (pr < g.a.rows_phys) && (base_sz > 0u);
        ptx::cp_async_16(dst, ok ? ptr : ctx.a_codes_e, ok ? base_sz : 0u);
        ptr += row_step;
      }
    } else {
      constexpr int kHalfLoads = kACodeLoads / 2;
      if (a_up_gate) {
        const int64_t row_step = int64_t(16) * k_phys_half;
        const uint8_t* pu = ctx.a_base + int64_t(k_byte_off);
        const uint8_t* pg = pu + half_code_bytes;
#pragma unroll
        for (int l = 0; l < kHalfLoads; ++l) {
          const int slot = r_tid + l * 16;
          const int swz = c16 ^ (slot & 7);
          const uint32_t dst = st + uint32_t(slot * 128 + swz * 16);
          const bool ok = ((ctx.m0 >> 1) + slot < g.a.half_rows) && (base_sz > 0u);
          ptx::cp_async_16(dst, ok ? pg : ctx.a_codes_e, ok ? base_sz : 0u);
          pg += row_step;
        }
#pragma unroll
        for (int l = 0; l < kHalfLoads; ++l) {
          const int log_r = r_tid + l * 16;
          const int slot = kHalf + log_r;
          const int swz = c16 ^ (slot & 7);
          const uint32_t dst = st + uint32_t(slot * 128 + swz * 16);
          const bool ok = ((ctx.m0 >> 1) + log_r < g.a.half_rows) && (base_sz > 0u);
          ptx::cp_async_16(dst, ok ? pu : ctx.a_codes_e, ok ? base_sz : 0u);
          pu += row_step;
        }
      } else {
#pragma unroll
        for (int l = 0; l < kACodeLoads; ++l) {
          const int slot = r_tid + l * 16;
          const int swz = c16 ^ (slot & 7);
          const uint32_t dst = st + uint32_t(slot * 128 + swz * 16);
          const int pr = slot_phys_row<kCtaM, true>(g.a, ctx.m0, slot);
          const bool ok = (pr >= 0) && (base_sz > 0u);
          const uint8_t* src = ok ? (ctx.a_codes_e + int64_t(pr) * k_phys_half + k_byte_off +
                                     c16 * 16)
                                  : ctx.a_codes_e;
          ptx::cp_async_16(dst, src, ok ? base_sz : 0u);
        }
      }
    }

    // 2. A_sf: contiguous SF128x4 block cp.async.16 / half-block cp.async.8 (all 128T active).
    if (ctx.sf_fast) {
      if constexpr (kGated && kCtaM == 128) {
        const int c4 = tid >> 5;
        const int r32 = tid & 31;
        const int64_t off = int64_t(kt256) * 2048 + c4 * 512 + r32 * 16;
        ptx::cp_async_8(st + kASfOff + uint32_t(tid * 8), ctx.sf_blk0_base + off, 8u);
        ptx::cp_async_8(st + kASfOff + 1024u + uint32_t(tid * 8), ctx.sf_blk1_base + off, 8u);
      } else {
        const int64_t off = int64_t(kt256) * 2048 + tid * 16;
        ptx::cp_async_16(st + kASfOff + uint32_t(tid * 16), ctx.sf_blk0_base + off, 16u);
        if constexpr (kCtaM == 256) {
          ptx::cp_async_16(st + kASfOff + uint32_t(2048 + tid * 16), ctx.sf_blk1_base + off, 16u);
        }
      }
    } else {
      const int c4_base = kt256 * 4;
#pragma unroll
      for (int l = 0; l < kASfLoads; ++l) {
        const int slot = tid + l * 128;
        const bool row_ok = ((ctx.sf_ok_mask >> l) & 1u) != 0u;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const int sf_rem = sf_cols_valid - (c4_base + g4) * 4;
          const bool ok = row_ok && (sf_rem > 0);
          const uint32_t sz = ok ? (sf_rem >= 4 ? 4u : uint32_t(sf_rem)) : 0u;
          const uint32_t dst = st + kASfOff + uint32_t(slot * 16 + g4 * 4);
          const uint8_t* src =
              ok ? (ctx.sf_src_base[l] + int64_t(c4_base + g4) * 512) : ctx.a_sf_e;
          ptx::cp_async_4(dst, src, sz);
        }
      }
    }

    // 3. B_f16: [N][kMma4BStride] FP16
    const uint32_t b_smem = st + kBOff;
    if constexpr (!kGemm2) {
      if (b_tiled == 2) {
        // On-the-fly NVFP4 gather: N * 16 blocks of 16 FP4 values (128T -> 1 or 2 blocks/thread).
        const int j16 = tid & 15;
        const int jg = kt256 * 16 + j16;
        const bool k_ok = jg < (g.b.k >> 4);
#pragma unroll
        for (int b = 0; b < kN / 8; ++b) {
          const int r = (tid >> 4) + b * 8;
          const int tok = ctx.b_tok2[b];
          const bool ok = (tok >= 0) && k_ok;
          uint4 v0 = make_uint4(0, 0, 0, 0);
          uint4 v1 = make_uint4(0, 0, 0, 0);
          if (ok) {
            const uint8_t* xrow = static_cast<const uint8_t*>(g.b.x) + int64_t(tok) * g.b.x_ld;
            const uint64_t codes =
                __ldg(reinterpret_cast<const uint64_t*>(xrow + int64_t(jg) * 8));
            const int64_t sfo =
                g.b.x_sf_swz ? tensorrt_llm::kernels::get_sf_out_offset_128x4(
                                   tok, jg, g.b.x_sf_cols)
                             : (int64_t(tok) * g.b.x_sf_cols + jg);
            const uint8_t sfb = __ldg(g.b.sa + sfo);
            const uint32_t s_p7 =
                dq::mul_f16x2(dq::cvt_e4m3x2_f16x2(uint32_t(sfb) | (uint32_t(sfb) << 8)),
                              dq::kF16x2_2p7);
            dequant8_f16_bytes_fold7(uint32_t(codes), s_p7, v0);
            dequant8_f16_bytes_fold7(uint32_t(codes >> 32), s_p7, v1);
          }
          const uint32_t d = b_smem + uint32_t((r * kMma4BStride + j16 * 16) * 2);
          ptx::sts128(d, v0);
          ptx::sts128(d + 16u, v1);
        }
        ptx::cp_async_commit_group();
        return;
      }
      if (b_tiled == 3) {
        const int j32 = tid & 31;
        const int c_elem = j32 * 8;
        const bool k_ok = (k_base + c_elem < g.b.k);
        const uint8_t* xbase = static_cast<const uint8_t*>(g.b.x);
#pragma unroll
        for (int b = 0; b < kBVecLoads; ++b) {
          const int r = (tid >> 5) + b * 4;
          const int tok = ctx.b_tok3[b];
          const bool ok = (tok >= 0) && k_ok;
          const uint8_t* src =
              ok ? (xbase + (int64_t(tok) * g.b.x_ld + k_base + c_elem) * 2) : xbase;
          const uint32_t d = b_smem + uint32_t((r * kMma4BStride + c_elem) * 2);
          ptx::cp_async_16(d, src, ok ? 16u : 0u);
        }
        ptx::cp_async_commit_group();
        return;
      }
    }
    if (b_tiled == 1) {
      const int j32 = tid & 31;
      const int c_elem = j32 * 8;
      const bool k_ok = (k_base + c_elem < g.b.k);
      const int k128 = kt256 * 2 + (j32 >> 4);
      const int kh = (j32 >> 3) & 1;
      const int c64 = (j32 & 7) * 8;
      const uint8_t* xbase = static_cast<const uint8_t*>(g.b.x);
#pragma unroll
      for (int b = 0; b < kBVecLoads; ++b) {
        const int r = (tid >> 5) + b * 4;
        const bool ok = (r < ctx.n_valid) && k_ok;
        const uint8_t* src =
            ok ? (xbase + b_tile_byte(ctx.n_tile, k_tiles128, k128, kh, kN, r, c64)) : xbase;
        const uint32_t d = b_smem + uint32_t((r * kMma4BStride + c_elem) * 2);
        ptx::cp_async_16(d, src, ok ? 16u : 0u);
      }
    } else {
      const int j32 = tid & 31;
      const int c_elem = j32 * 8;
      const bool k_ok = (k_base + c_elem < g.b.k);
      const uint8_t* xbase = static_cast<const uint8_t*>(g.b.x);
#pragma unroll
      for (int b = 0; b < kBVecLoads; ++b) {
        const int r = (tid >> 5) + b * 4;
        const bool ok = (ctx.n0 + r < ctx.p_end) && k_ok;
        const uint8_t* src =
            ok ? (xbase + (int64_t(ctx.n0 + r) * g.b.x_ld + k_base + c_elem) * 2) : xbase;
        const uint32_t d = b_smem + uint32_t((r * kMma4BStride + c_elem) * 2);
        ptx::cp_async_16(d, src, ok ? 16u : 0u);
      }
    }
    ptx::cp_async_commit_group();
  };

  constexpr int kUpDim = kGated ? 2 : 1;
  float acc[kPairs][kUpDim][kN8][4];

  if (blockIdx.x < total && k_tiles256 > 0) {
    Ctx cur_ctx = init_tile_ctx(blockIdx.x);
    int global_it = 0;
    issue_stage(0, cur_ctx, 0);

    for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
#pragma unroll
      for (int p = 0; p < kPairs; ++p)
#pragma unroll
        for (int u = 0; u < kUpDim; ++u)
#pragma unroll
          for (int nb = 0; nb < kN8; ++nb)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[p][u][nb][i] = 0.f;

      const int epi_e = cur_ctx.e;
      const int epi_m0 = cur_ctx.m0;
      const int epi_nt = cur_ctx.n_tile;
      const int epi_n0 = cur_ctx.n0;
      const int epi_pend = cur_ctx.p_end;
      const bool cur_sf_fast = cur_ctx.sf_fast;

      for (int kt256 = 0; kt256 < k_tiles256; ++kt256, ++global_it) {
        const int cur_s = global_it & 1;
        const int next_s = cur_s ^ 1;
        const bool has_next_k = (kt256 + 1 < k_tiles256);
        const bool has_next_t = !has_next_k && (tile + gridDim.x < total);
        if (has_next_k || has_next_t) {
          int next_k = kt256 + 1;
          if (has_next_t) {
            cur_ctx = init_tile_ctx(tile + gridDim.x);
            next_k = 0;
          }
          issue_stage(next_s, cur_ctx, next_k);
          ptx::cp_async_wait_group<1>();
        } else {
          ptx::cp_async_wait_all();
        }
        __syncthreads();

        const uint32_t st = smem + uint32_t(size_t(cur_s) * kStageBytes);
        const uint32_t b_smem = st + kBOff;
        const uint32_t sf_smem = st + kASfOff;

#pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
          auto sf_off_fn = [&](int sl) -> uint32_t {
            if constexpr (kGated && kCtaM == 128) {
              if (cur_sf_fast) {
                return uint32_t(((sl >> 6) * 1024) + (g4 * 256) + ((sl & 31) * 8) +
                                (((sl >> 5) & 1) * 4));
              }
              return uint32_t(sl * 16 + g4 * 4);
            } else {
              if (cur_sf_fast) {
                return uint32_t(((sl >> 7) * 2048) + (g4 * 512) + ((sl & 31) * 16) +
                                (((sl & 127) >> 5) * 4));
              }
              return uint32_t(sl * 16 + g4 * 4);
            }
          };
          uint32_t sf_r0[kPairs][kUpDim];
          uint32_t sf_r1[kPairs][kUpDim];
#pragma unroll
          for (int p = 0; p < kPairs; ++p) {
#pragma unroll
            for (int u = 0; u < kUpDim; ++u) {
              const int s0 = (kGated ? (u * kHalf + p * 64) : (p * 64)) + warp * 16 + lg;
              const int s1 = s0 + 8;
              uint32_t v0, v1;
              asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v0) : "r"(sf_smem + sf_off_fn(s0)));
              asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v1) : "r"(sf_smem + sf_off_fn(s1)));
              sf_r0[p][u] = v0;
              sf_r1[p][u] = v1;
            }
          }

#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            const int c16_k = g4 * 2 + kp;
            uint32_t breg[2][kN8][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int k16_idx = g4 * 4 + kp * 2 + h;
#pragma unroll
              for (int nb = 0; nb < kN8; ++nb) {
                const int row = nb * 8 + lg;
                const uint32_t bo =
                    b_smem + uint32_t((row * kMma4BStride + k16_idx * 16 + 2 * lq) * 2);
                asm volatile("ld.shared.u32 %0, [%1];" : "=r"(breg[h][nb][0]) : "r"(bo));
                asm volatile("ld.shared.u32 %0, [%1];" : "=r"(breg[h][nb][1]) : "r"(bo + 16u));
              }
            }

#pragma unroll
            for (int p = 0; p < kPairs; ++p) {
#pragma unroll
              for (int u = 0; u < kUpDim; ++u) {
                const int s0 = (kGated ? (u * kHalf + p * 64) : (p * 64)) + warp * 16 + lg;
                const int s1 = s0 + 8;
                const int swz0 = c16_k ^ (s0 & 7);
                // s1 = s0 + 8 implies (s1 & 7) == (s0 & 7), so swz1 == swz0.
                const uint4 d0 = ptx::lds128(st + uint32_t(s0 * 128 + swz0 * 16));
                const uint4 d1 = ptx::lds128(st + uint32_t(s1 * 128 + swz0 * 16));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const int ks = kp * 2 + h;
                  const uint32_t d0x = (h == 0) ? d0.x : d0.z;
                  const uint32_t d0y = (h == 0) ? d0.y : d0.w;
                  const uint32_t d1x = (h == 0) ? d1.x : d1.z;
                  const uint32_t d1y = (h == 0) ? d1.y : d1.w;
                  const uint32_t packed = ptx::prmt(ptx::prmt(d0x, d1x, sel_pair),
                                                    ptx::prmt(d0y, d1y, sel_pair), 0x5410u);
                  const uint16_t sf2 = uint16_t(((sf_r0[p][u] >> (8 * ks)) & 0xFFu) |
                                                (((sf_r1[p][u] >> (8 * ks)) & 0xFFu) << 8));
                  uint32_t areg[4];
                  dq_nvfp4_bytes_fold7_any(packed, sf2, areg);
#pragma unroll
                  for (int nb = 0; nb < kN8; ++nb) {
                    mma_m16n8k16_f32_f16(acc[p][u][nb], areg, breg[h][nb]);
                  }
                }
              }
            }
          }
        }
        __syncthreads();
      }

      const uint32_t epi_smem = smem + uint32_t(size_t((global_it - 1) & 1) * kStageBytes);
      if (g.epi.out_f16) {
        mma4_epilogue<Cfg, half, kPairs, kUpDim, kN8>(
            acc, g, epi_smem, tid, warp, lg, lq, epi_e, epi_m0, epi_nt, epi_n0, epi_pend, b_tiled);
      } else {
        mma4_epilogue<Cfg, __nv_bfloat16, kPairs, kUpDim, kN8>(
            acc, g, epi_smem, tid, warp, lg, lq, epi_e, epi_m0, epi_nt, epi_n0, epi_pend, b_tiled);
      }
      __syncthreads();
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ptx::pdl_launch_dependents();
#endif
}

}  // namespace mma4
}  // namespace fp4_sm90
}  // namespace flashinfer
