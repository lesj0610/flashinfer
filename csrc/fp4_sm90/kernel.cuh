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
// SM90 FP4 GEMM kernel (warp-specialized, persistent) and its host entry points:
//   fp4_sm90_gemm_smem_bytes<Cfg>()  dynamic shared memory of a configuration (callers drop the
//                                    configurations above Cfg::kSmemBudget)
//   launch_fp4_sm90_gemm<Cfg>()      argument checks, A tensor maps, launch on `stream` (WideCfg
//                                    when the scale row terms exceed the 32-bit unit table)
// CTA: warp group 0 producer (setmaxnreg.dec 40; 56 for N <= 32, 80 for K256, 32 for CTA_M == 512),
// warp groups 1..kConsumerWarpGroups consumers (setmaxnreg.inc 232; 200 for N <= 32, 112 for
// CTA_M == 512). Tile t * m_tiles + m_tile, grid min(work, kMinBlocks * num_sms). Cfg::kTwoCta:
// non-warp-specialized 256-thread CTA (2 consumer WGs, 128 regs/thread, half smem), 2 CTAs per SM.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fp4_sm90/a_layout.cuh"
#include "fp4_sm90/mainloop.cuh"
#include "fp4_sm90/params.cuh"
#include "fp4_sm90/wgmma.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer {
namespace fp4_sm90 {

template <class Cfg>
constexpr size_t fp4_sm90_gemm_smem_bytes() {
  using P = SmemPlan<Cfg>;
  constexpr int kStaging = epi_staging_bytes<Cfg>();
  if constexpr (kStaging < 0) {
    return ~size_t(0) >> 1;  // no epilogue staging fits: never selected
  } else {
    return size_t(1024) + size_t(Cfg::kStages) * size_t(P::kStageBytes) + size_t(kStaging) +
           size_t(P::kBarBytes);
  }
}

template <class Cfg>
__global__ void __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocks)
    fp4_sm90_gemm(const __grid_constant__ GemmArgs args, const __grid_constant__ CUtensorMap map0,
                  const __grid_constant__ CUtensorMap map1) {
  static_assert(fp4_sm90_gemm_smem_bytes<Cfg>() <= size_t(Cfg::kSmemBudget), "shared memory");
  extern __shared__ __align__(1024) uint8_t fp4_sm90_smem[];
  const uint32_t smem = (ptx::smem_u32(fp4_sm90_smem) + 1023u) & ~1023u;
  const int tid = threadIdx.x;
  using P = SmemPlan<Cfg>;
  constexpr int kStaging = epi_staging_bytes<Cfg>();
  const uint32_t bar0 = smem + uint32_t(P::kStagingOff + kStaging);
  const Bars bars{bar0, bar0 + 8u * Cfg::kStages, bar0 + 16u * Cfg::kStages};
  if constexpr (Cfg::kTwoCta) {
    static_assert(Cfg::kThreads == 256, "non-WS 2-CTA kernel uses 256 threads (2 consumer WGs)");
    if (tid == 0) {
      constexpr bool kGated = epi_gated(Cfg::kEpi);
      constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                                  (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
      const bool a_is_tma = a_code_load_is_tma(a_code_load(args.a, Cfg::kAFmt, kGated));
      const bool sf_bulk =
          kCanSfBulk && a_is_tma && a_sf_bulk_ok(args.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN);
      const bool b_bulk = (args.b.tiled == 1);
      const bool b_fp4 = kFp4Gather<Cfg> && (args.b.tiled == 2);
      const bool fast_fp4 = two_cta_is_fast_fp4<Cfg>(args);
      const bool need_cp = !fast_fp4 && (!a_is_tma || !sf_bulk || !b_bulk);
      const bool need_sts =
          !fast_fp4 && ((!sf_bulk && a_sf_load(args.a, Cfg::kAFmt) == ASfLoad::kBytes) || b_fp4);
      const uint32_t full_count =
          1u + (fast_fp4 ? 128u : ((need_cp ? 256u : 0u) + (need_sts ? 256u : 0u)));
#pragma unroll 1
      for (int s = 0; s < Cfg::kStages; ++s) {
        ptx::mbar_init(bars.full + 8u * s, full_count);
        ptx::mbar_init(bars.empty + 8u * s, uint32_t(Cfg::kConsumerWarpGroups * 4));
      }
      ptx::fence_mbar_init();
    }
    __syncthreads();
    nonws_two_cta_loop<Cfg>(args, &map0, &map1, smem, bars, tid);
  } else {
    static_assert(Cfg::kThreads == 384 || Cfg::kThreads == 640,
                  "one producer and two or four consumer warp groups");
    if (tid == 0) {
      // full: TMA-only needs only thread 0 (expect_tx); decoupled TMA+FP4 gather (N == 8) uses
      // thread 0 (expect_tx) + 64 gather threads (Warps 1..2); otherwise thread 0 + 128 cp.async
      // noinc (+ 128 byte-loaded scale / fp4 gather stores).
      const bool tma_only = producer_is_tma_only<Cfg>(args);
      const bool tma_fp4 = !tma_only && producer_is_tma_fp4<Cfg>(args);
      const bool need_sts_arrive = !tma_only && !tma_fp4 &&
                                   ((a_sf_load(args.a, Cfg::kAFmt) == ASfLoad::kBytes) ||
                                    (kFp4Gather<Cfg> && args.b.tiled == 2));
      const uint32_t full_count =
          tma_only ? 1u : (tma_fp4 ? 65u : (129u + (need_sts_arrive ? 128u : 0u)));
#pragma unroll 1
      for (int s = 0; s < Cfg::kStages; ++s) {
        ptx::mbar_init(bars.full + 8u * s, full_count);
        // one arrival per consumer warp (8 for 2 WGs, 16 for 4 WGs)
        ptx::mbar_init(bars.empty + 8u * s, uint32_t(Cfg::kConsumerWarpGroups * 4));
        if constexpr (P::kN2) ptx::mbar_init(bars.full2 + 8u * s, 128u);
      }
      ptx::fence_mbar_init();
    }
    __syncthreads();
    if (tid < 128) {
      ptx::setmaxnreg_dec<Cfg::kProducerRegs>();
      producer_loop<Cfg>(args, &map0, &map1, smem, bars, tid);
    } else {
      ptx::setmaxnreg_inc<Cfg::kConsumerRegs>();
      const int ct = tid - 128;
      consumer_loop<Cfg>(args, smem, bars, ct >> 7, (ct >> 5) & 3, ct & 31);
    }
  }
}

// Checks of the arguments the kernel relies on (layout contracts of params.cuh).
template <class Cfg>
inline void check_fp4_sm90_gemm_args(const GemmArgs& g) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr AFmt kF = Cfg::kAFmt;
  const ASrc& a = g.a;
  const BSrc& b = g.b;
  TVM_FFI_CHECK(a.fmt == kF, ValueError) << "SM90 FP4 GEMM: weight format " << int(a.fmt)
                                         << " does not match the kernel (" << int(kF) << ")";
  TVM_FFI_CHECK(a.rows > 0 && a.k > 0 && a.rows_phys > 0, ValueError)
      << "SM90 FP4 GEMM: empty weight (rows " << a.rows << ", k " << a.k << ")";
  TVM_FFI_CHECK(a.rows_phys >= a.rows, ValueError)
      << "SM90 FP4 GEMM: physical rows " << a.rows_phys << " must be >= rows " << a.rows;
  TVM_FFI_CHECK(a.k % sf_block(kF) == 0, ValueError)
      << "SM90 FP4 GEMM: K " << a.k << " must be a multiple of the scale block " << sf_block(kF);
  TVM_FFI_CHECK(a.k_phys >= a.k && a.k_phys % 16 == 0, ValueError)
      << "SM90 FP4 GEMM: physical K " << a.k_phys << " must be >= K " << a.k
      << " and a multiple of 16";
  TVM_FFI_CHECK(a.codes != nullptr && a.sf != nullptr, ValueError)
      << "SM90 FP4 GEMM: missing weight codes or scales";
  if (kGated) {
    TVM_FFI_CHECK(a.pair != Pair::kNone && a.rows == 2 * a.half_rows, ValueError)
        << "SM90 FP4 GEMM: gated weights need a gate/up pairing and rows == 2 * half_rows";
  } else {
    TVM_FFI_CHECK(a.pair == Pair::kNone, ValueError)
        << "SM90 FP4 GEMM: non-gated weights take no gate/up pairing";
  }
  if (afmt_trtllm(kF)) {
    TVM_FFI_CHECK(a.rows_phys % 32 == 0, ValueError)
        << "SM90 FP4 GEMM: TRTLLM-shuffled weights need physical rows % 32 == 0";
    TVM_FFI_CHECK(!kGated || a.pair == Pair::kTrtllmW31, ValueError)
        << "SM90 FP4 GEMM: gated TRTLLM-shuffled weights use the w3/w1 row pairing";
  }
  if (afmt_kblocked(kF)) {
    TVM_FFI_CHECK(!kGated && a.num_experts == 1 && a.codes_expert_stride == 0 && a.k_phys == a.k &&
                      a.k % 128 == 0,
                  ValueError)
        << "SM90 FP4 GEMM: K-blocked weights are one non-gated weight with K % 128 == 0, got K "
        << a.k;
  }
  if (a.pair == Pair::kTrtllmW31) {
    TVM_FFI_CHECK(afmt_trtllm(kF), ValueError)
        << "SM90 FP4 GEMM: the w3/w1 pairing needs TRTLLM-shuffled weights";
  }
  if (a.pair == Pair::kGroupInterleave) {
    TVM_FFI_CHECK(a.pair_g > 0 && a.pair_g % 8 == 0 && (Cfg::kCtaM / 2) % a.pair_g == 0, ValueError)
        << "SM90 FP4 GEMM: group interleave size " << a.pair_g << " must divide " << Cfg::kCtaM / 2
        << " and be a multiple of 8";
  }
  const ACodeLoad cmode = a_code_load(a, kF, kGated);
  if (cmode == ACodeLoad::kCpAsync) {
    TVM_FFI_CHECK((reinterpret_cast<uintptr_t>(a.codes) & 7) == 0 && a.codes_expert_stride % 8 == 0,
                  ValueError)
        << "SM90 FP4 GEMM: weight codes must be 8-byte aligned";
  }
  if (a_sf_load(a, kF) == ASfLoad::kCp4) {
    TVM_FFI_CHECK((reinterpret_cast<uintptr_t>(a.sf) & 3) == 0 && a.sf_expert_stride % 4 == 0,
                  ValueError)
        << "SM90 FP4 GEMM: weight scales must be 4-byte aligned";
  }
  TVM_FFI_CHECK(b.x != nullptr && (reinterpret_cast<uintptr_t>(b.x) & (b.tiled == 2 ? 7 : 15)) == 0,
                ValueError)
      << "SM90 FP4 GEMM: activations must be aligned (8B for tiled == 2, 16B otherwise)";
  TVM_FFI_CHECK(b.k == a.k, ValueError)
      << "SM90 FP4 GEMM: activation K " << b.k << " != weight K " << a.k;
  if (b.tiled == 0) {
    TVM_FFI_CHECK(b.x_ld >= b.k && b.x_ld % 8 == 0, ValueError)
        << "SM90 FP4 GEMM: activation row stride " << b.x_ld << " must be >= K and % 8 == 0";
    TVM_FFI_CHECK(g.sched.expert_offset == nullptr, ValueError)
        << "SM90 FP4 GEMM: row-major activations take a single expert";
  } else if (b.tiled == 2) {
    TVM_FFI_CHECK(kFp4Gather<Cfg>, ValueError) << "SM90 FP4 GEMM: on-the-fly NVFP4 gather (tiled "
                                                  "== 2) requires kN1 FP16 non-raw non-Q8 GEMM1";
    TVM_FFI_CHECK(b.sa != nullptr && b.permuted_src != nullptr && b.top_k >= 1 && b.k % 16 == 0 &&
                      b.x_ld >= b.k / 2 && b.x_ld % 8 == 0 && b.x_sf_cols >= b.k / 16 &&
                      b.x_sf_swz <= 1,
                  ValueError)
        << "SM90 FP4 GEMM: invalid on-the-fly NVFP4 gather arguments";
    TVM_FFI_CHECK(g.sched.expert_offset != nullptr, ValueError)
        << "SM90 FP4 GEMM: on-the-fly NVFP4 gather requires an expert schedule";
  } else if (b.tiled == 3) {
    TVM_FFI_CHECK(!Cfg::kRaw && !Cfg::kQ8, ValueError)
        << "SM90 FP4 GEMM: flat MoE gather (tiled == 3) is not supported for raw/Q8";
    TVM_FFI_CHECK(b.permuted_src != nullptr && b.top_k >= 1 && b.x_ld >= b.k && b.x_ld % 8 == 0 &&
                      g.sched.expert_offset != nullptr,
                  ValueError)
        << "SM90 FP4 GEMM: invalid flat MoE gather (tiled == 3) arguments";
    const int64_t max_flat_tokens = (int64_t(b.tokens) + int64_t(b.top_k) - 1) / int64_t(b.top_k);
    TVM_FFI_CHECK(max_flat_tokens <= 0 ||
                      uint64_t(b.x_ld) <= (0xFFFFFFF0ULL / 2ULL) / uint64_t(max_flat_tokens),
                  ValueError)
        << "SM90 FP4 GEMM: flat MoE gather (tiled == 3) exceeds 32-bit byte offset range";
  }
  if constexpr (Cfg::kRaw) {
    TVM_FFI_CHECK(b.tiled == 1 && b.sa != nullptr && (reinterpret_cast<uintptr_t>(b.sa) & 15) == 0,
                  ValueError)
        << "SM90 FP4 GEMM: the raw-code path takes tiled activations with 16-byte aligned "
           "activation scales";
  }
  if constexpr (Cfg::kQ8) {
    static_assert(Cfg::kAPath == APath::kN1, "the Q8 path reads the native A stage");
    TVM_FFI_CHECK(afmt_fp8(kF) ? b.q8_c == 0 : (b.q8_c == 6 || b.q8_c == 12), ValueError)
        << "SM90 FP4 GEMM: the Q8 correction must be 0 (FP8 weights, MXFP8 x), 6 (MXFP4 weights, "
           "MXFP8 x) or 12 (MXFP4 weights and x), got "
        << int(b.q8_c);
    TVM_FFI_CHECK(a.k % 32 == 0, ValueError)
        << "SM90 FP4 GEMM: the Q8 path needs K % 32 == 0, got " << a.k;
  }
  if constexpr (Cfg::kCrossN) {
    static_assert(!epi_gemm2(Cfg::kEpi) && epi_fq(Cfg::kEpi) == Fq::kNvfp4,
                  "cross n is the NVFP4 GEMM1 epilogue");
    TVM_FFI_CHECK(g.epi.out_tiled == 1 && g.sched.expert_offset != nullptr &&
                      g.cross.expert_tile_base2 != nullptr,
                  ValueError)
        << "SM90 FP4 GEMM: cross n writes tiled output of an expert schedule and needs "
           "expert_tile_base2";
    TVM_FFI_CHECK(
        g.cross.n2_shift >= 3 && g.cross.n2_shift <= 8 && (1 << g.cross.n2_shift) != Cfg::kN,
        ValueError)
        << "SM90 FP4 GEMM: cross n needs n2 = 1 << " << g.cross.n2_shift
        << " in [8, 256] and != " << Cfg::kN;
  }
  if constexpr (epi_fq(Cfg::kEpi) == Fq::kNvfp4) {
    TVM_FFI_CHECK(g.epi.tok_scale == nullptr, ValueError)
        << "SM90 FP4 GEMM: NVFP4 epilogue quantization is per-tensor and requires null tok_scale";
    TVM_FFI_CHECK(bool(g.epi.out_f16) == Cfg::kF16, ValueError)
        << "SM90 FP4 GEMM: NVFP4 epilogue output dtype must match Cfg::kF16";
  }
  TVM_FFI_CHECK(g.sched.max_tiles >= 0, ValueError) << "SM90 FP4 GEMM: negative max_tiles";
  TVM_FFI_CHECK(g.sched.tile_expert == nullptr || g.sched.expert_offset != nullptr, ValueError)
      << "SM90 FP4 GEMM: an expert schedule needs expert_offset";
  if (g.epi.out_tiled == 2) {
    TVM_FFI_CHECK(epi_gemm2(Cfg::kEpi) && !Cfg::kRaw && !Cfg::kQ8 && !g.epi.out_f16 &&
                      g.epi.fin_perm != nullptr && g.epi.fin_top_k >= 1,
                  ValueError)
        << "SM90 FP4 GEMM: fused BF16x8 finalize (out_tiled == 2) requires non-raw/Q8 BF16 GEMM2";
  }
}

template <class Cfg>
void launch_fp4_sm90_gemm(const GemmArgs& args, int num_sms, cudaStream_t stream) {
  constexpr size_t kSmem = fp4_sm90_gemm_smem_bytes<Cfg>();
  static_assert(kSmem <= size_t(Cfg::kSmemBudget), "configuration exceeds the shared memory limit");
  check_fp4_sm90_gemm_args<Cfg>(args);
  if constexpr (!Cfg::kWide) {
    // After the argument checks: the scale row terms are only derived from a validated geometry.
    if (a_sf_wide(args.a, Cfg::kAFmt)) {
      launch_fp4_sm90_gemm<WideCfg<Cfg>>(args, num_sms, stream);
      return;
    }
  }
  const int m_tiles = (args.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int64_t tiles = int64_t(m_tiles) * args.sched.max_tiles;
  if (tiles == 0) return;
  TVM_FFI_CHECK(num_sms > 0, ValueError) << "SM90 FP4 GEMM: num_sms must be positive";
  CUtensorMap map0, map1;
  make_a_tmaps(args.a, Cfg::kAFmt, epi_gated(Cfg::kEpi), Cfg::kCtaM, &map0, &map1, Cfg::kWideRow);
  auto* kernel = fp4_sm90_gemm<Cfg>;
  cudaError_t err =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem));
  TVM_FFI_CHECK(err == cudaSuccess, RuntimeError)
      << "SM90 FP4 GEMM: cudaFuncSetAttribute failed: " << cudaGetErrorString(err);
  const int64_t max_grid = int64_t(num_sms) * Cfg::kMinBlocks;
  // When wait-free Stream-K is armed, inflate grid above tiles only when make_sk_plan will
  // actually split a single wave (tiles * 3 <= max_grid * 2 && k_units >= kMinSingleK) and within
  // what fits(tiles) accepts (g + tiles - 1 <= max_sk_slots and tiles <= max_sk_locks).
  int64_t work = tiles;
  if (args.sk.partials != nullptr && args.sk.locks != nullptr && args.sk.max_sk_slots > 0 &&
      args.sk.max_sk_locks > 0) {
    const int k_tiles = (args.a.k + 127) / 128;
    const int k_units = Cfg::kK256 ? ((k_tiles & 1) == 0 ? (k_tiles >> 1) : 1) : k_tiles;
    constexpr int kMinSingleK = (Cfg::kN <= 16) ? 3 : 4;
    if (k_units >= kMinSingleK) {
      if (tiles < max_grid) {
        if (tiles * 3 <= max_grid * 2 && tiles <= args.sk.max_sk_locks &&
            args.sk.max_sk_slots >= tiles + 1) {
          const int64_t g_cap = int64_t(args.sk.max_sk_slots) - tiles + 1;
          const int64_t sk_work = tiles * int64_t(k_units);
          const int64_t capped = sk_work < g_cap ? sk_work : g_cap;
          if (capped * 2 >= tiles * 3) work = capped;
        }
      } else if (k_units >= 4) {
        work = tiles * int64_t(k_units);
      }
    }
  }
  const int grid = int(work < max_grid ? work : max_grid);
  err = ptx::launch_kernel_pdl(kernel, dim3(grid), dim3(Cfg::kThreads), kSmem, stream, true, args,
                               map0, map1);
  TVM_FFI_CHECK(err == cudaSuccess, RuntimeError)
      << "SM90 FP4 GEMM: launch failed: " << cudaGetErrorString(err);
}

}  // namespace fp4_sm90
}  // namespace flashinfer
