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
// Producer / consumer loops of the SM90 FP4 GEMM (swap-AB: weights are the wgmma A operand in
// registers, dequantized per k16 step; tokens are the B operand in shared memory).
//
// Shared memory (base 1024-aligned):
//   stage s (kStages of them, 1024-aligned): [A: ASmem<Cfg>][B: kN rows x K 128, two SW128 halves]
//   epilogue staging (Epilogue::kStagingBytes)
//   barriers: full[kStages] (load), empty[kStages], (n2) full2[kStages] (re-staged A)
//
// Pipeline (one global counter `it` over (tile, K tile); stage it % kStages, parity it / kStages):
//   producer warp group: wait empty -> thread 0 arms full with the TMA / bulk bytes and issues
//     them; every thread issues its cp.async (scales, fallback codes, gathered B) and arrives with
//     cp.async.mbarrier.arrive.noinc. full counts 1 + 128 (+ 128 for byte-loaded scales).
//     (n2): a stage is re-staged kLag iterations after its load (wait full, re-stage, arrive
//     full2 with 128 arrivals); kLag = kStages - 2 keeps kStages - 1 loads in flight, kStages 2
//     re-stages right after the load.
//   consumer warp groups: wait full (and full2) -> fence.proxy.async (cp.async B is a generic
//     proxy write read by wgmma) -> per k16 step: dequantize into A registers, wgmma.fence,
//     mma_async per m64 block, commit, wait_group 1. A registers are double buffered by step
//     parity; the previous stage is released (empty, one arrival per warp) after the wait_group 1
//     of step 0, i.e. once its last wgmma has completed. The accumulators are read only after
//     wait_group 0.
#pragma once

#include <cuda.h>

#include <cstdint>
#include <type_traits>

#include "fp4_sm90/a_layout.cuh"
#include "fp4_sm90/dequant.cuh"
#include "fp4_sm90/epilogue.cuh"
#include "fp4_sm90/params.cuh"
#include "fp4_sm90/wgmma.cuh"

namespace flashinfer {
namespace fp4_sm90 {

template <class Cfg>
constexpr bool kFp4Gather = !Cfg::kRaw && !Cfg::kQ8 && Cfg::kF16 && !epi_gemm2(Cfg::kEpi) &&
                            Cfg::kAPath == APath::kN1 && Cfg::kN <= 16;

template <class Cfg>
struct SmemPlan {
  static constexpr bool kN2 = Cfg::kAPath == APath::kN2;
  static constexpr int kBOff = ASmem<Cfg>::kBytes;
  static constexpr int kBHalfBytes = Cfg::kN * ((Cfg::kQ8 || Cfg::kK64) ? 128 : 256);
  static constexpr int kBBytes = Cfg::kK256 ? (2 * kBHalfBytes) : kBHalfBytes;
  // Cfg::kRaw: the compact activation scales of the K tile (b_sa_byte layout, Cfg::kQ8:
  // b_sa_byte8) follow B.
  static constexpr int kSaOff = kBOff + kBBytes;
  static constexpr int kSaBytes = Cfg::kQ8 ? Cfg::kN * 9 : (Cfg::kRaw ? Cfg::kN * 8 : 0);
  static constexpr int kStageBytes = (kBOff + kBBytes + kSaBytes + 1023) / 1024 * 1024;
  static constexpr int kStagingOff = Cfg::kStages * kStageBytes;
  static constexpr int kBarsPerStage = kN2 ? 3 : 2;
  static constexpr int kBarBytes = Cfg::kStages * kBarsPerStage * 8 + 8 + (Cfg::kTwoCta ? 32 : 0);
  // (n2) re-staging lag in iterations (see above).
  static constexpr int kLag = Cfg::kStages >= 3 ? Cfg::kStages - 2 : 0;
};

// Configuration seen by the epilogue: the accumulators carry value * 2^-fold (dequant.cuh), the
// epilogue scales them by kAccScale. kStagingN is the staging chunk Nc in {32, 16, 8} (at most
// N): the largest whose total shared memory (fp4_sm90_gemm_smem_bytes, with this kernel's stage
// and barrier bytes) fits Cfg::kSmemBudget; 0 when none fits.
template <class C>
struct EpiCfg : C {
  // Raw path: the partials hold products of two FP16-embedded codes, E2M1 * E2M1 * 2^-28. Q8: the
  // accumulators hold the values (the scales are applied as exact powers of two per k32 step).
  static constexpr float kAccScale =
      C::kQ8 ? 1.f
             : (C::kRaw ? float(1u << 28) : float(1u << dq_fold_log2_fmt<C::kAFmt, C::kF16, 0>()));
  static constexpr int pick_staging_n() {
    constexpr int kWgs = C::kConsumerWarpGroups;
    constexpr int kWgCols = epi_gated(C::kEpi) ? C::kCtaM / (2 * kWgs) : C::kCtaM / kWgs;
    constexpr long kLimit = long(C::kSmemBudget);
    for (int nc = 32; nc >= 8; nc /= 2) {
      const int m = nc < C::kN ? nc : C::kN;
      const long bytes = 1024L + long(C::kStages) * SmemPlan<C>::kStageBytes +
                         long(kWgs) * kWgCols * m * 2 + SmemPlan<C>::kBarBytes;
      if (bytes <= kLimit) return m;
    }
    return 0;
  }
  static constexpr int pick_g2_staging_n() {
    constexpr bool kG2Vec =
        epi_gemm2(C::kEpi) && (epi_fq(C::kEpi) != Fq::kNvfp4) && !C::kRaw && !C::kQ8;
    if constexpr (!kG2Vec) return 8;
    constexpr int kWgs = C::kConsumerWarpGroups;
    constexpr int kWgCols = C::kCtaM / kWgs;
    constexpr long kLimit = long(C::kSmemBudget);
    for (int nc = (C::kCtaM <= 256 ? 32 : 16); nc >= 16; nc /= 2) {
      const int m = nc < C::kN ? nc : C::kN;
      const long bytes = 1024L + long(C::kStages) * SmemPlan<C>::kStageBytes +
                         long(kWgs) * kWgCols * m * 2 + SmemPlan<C>::kBarBytes;
      if (bytes <= kLimit) return m;
    }
    return 8;
  }
  static constexpr int kStagingN = pick_staging_n();
  static constexpr int kG2StagingN = pick_g2_staging_n();
};

// Epilogue staging bytes, or -1 when the epilogue has no staging chunk at this stage count (the
// configuration does not fit; Epilogue<> is not instantiated then).
template <class Cfg>
__host__ __device__ constexpr int epi_staging_bytes() {
  using E = EpiCfg<Cfg>;
  if constexpr (epi_fq(Cfg::kEpi) == Fq::kNvfp4 && epi::StagingN<E>::value == 0) {
    return -1;
  } else {
    return Epilogue<E>::kStagingBytes;
  }
}

struct Bars {
  uint32_t full, empty, full2;  // stage s at + 8 s
};

template <int I, int N, class F>
__device__ __forceinline__ void static_for(F&& f) {
  if constexpr (I < N) {
    f(std::integral_constant<int, I>{});
    static_for<I + 1, N>(f);
  }
}

// ---------------------------------------------------------------------------------------------
// Tiles
// ---------------------------------------------------------------------------------------------
struct TileInfo {
  int t;        // n-tile
  int m0;       // first kernel row
  int e;        // local expert
  int n0;       // first expanded row (token)
  int row_end;  // end of the expert's rows
  int n_valid;  // valid rows of the n-tile
};

__device__ __forceinline__ int sched_n_tiles(const Sched& s) {
  return s.num_tiles != nullptr ? __ldg(s.num_tiles) : s.max_tiles;
}

template <class Cfg>
__device__ __forceinline__ TileInfo tile_info(const GemmArgs& g, int tile, int m_tiles) {
  TileInfo ti;
  ti.t = tile / m_tiles;
  ti.m0 = (tile - ti.t * m_tiles) * Cfg::kCtaM;
  ti.e = g.sched.tile_expert != nullptr ? __ldg(g.sched.tile_expert + ti.t) : 0;
  ti.n0 = g.sched.tile_n0 != nullptr ? __ldg(g.sched.tile_n0 + ti.t) : ti.t * Cfg::kN;
  ti.row_end =
      g.sched.expert_offset != nullptr ? __ldg(g.sched.expert_offset + ti.e + 1) : g.b.tokens;
  const int v = ti.row_end - ti.n0;
  ti.n_valid = v < 0 ? 0 : (v > Cfg::kN ? Cfg::kN : v);
  return ti;
}

// ---------------------------------------------------------------------------------------------
// Wait-free Stream-K scheduling: full data-parallel waves first, then K-split across the tail wave.
// Both producer and consumer compute the identical SkPlan and iterate identical SkTasks.
// Every partial slice (bid, sk_idx) writes its own private buffer slot (bid + sk_idx) — strictly
// injective over all overlapping (bid, sk_idx) pairs — and atomically increments locks[sk_idx]
// with GPU-scope acq_rel semantics. Zero spin-waiting: progress is unconditionally guaranteed under
// any CUDA CTA scheduling order (including serialized 1-CTA-at-a-time execution). The last-arriving
// CTA resets locks[sk_idx] = 0, reduces [b_first .. b_last] in deterministic ascending K order,
// and executes Epilogue::apply.
// ---------------------------------------------------------------------------------------------
struct SkPlan {
  int dp_tiles;    // number of full DP tiles (= sk_first_tile)
  int sk_k_start;  // this CTA's first Stream-K unit index in [0, sk_tiles * k_units)
  int sk_k_end;    // this CTA's end Stream-K unit index (exclusive)
};

struct SkTask {
  int tile;
  int sk_idx;    // -1 for full DP tile, >= 0 for Stream-K tile
  int kt_start;  // in k_units
  int kt_end;    // in k_units (exclusive)
};

__device__ __forceinline__ int sk_cta_of_k(int k, int base, int extra) {
  const int split = extra * (base + 1);
  if (k < split) return k / (base + 1);
  return extra + (k - split) / base;
}

template <int kN = 128, int kTileK = 128>
__device__ __forceinline__ SkPlan make_sk_plan(int total, int k_units, const StreamK& sk,
                                               bool allow_sk = true) {
  const int g = gridDim.x;
  // Single-wave small-N (kN <= 16) allows k_units >= 3 (e.g. M=1 256x8 K256 G2 with K=768);
  // multi-wave and larger-N require k_units >= 4.
  constexpr int kMinSingleK = (kN <= 16) ? 3 : 4;
  if (!allow_sk || sk.partials == nullptr || sk.locks == nullptr || sk.max_sk_slots <= 0 ||
      sk.max_sk_locks <= 0 || total <= 0 || k_units < kMinSingleK || g <= 1) {
    return SkPlan{total, 0, 0};
  }
  const int rem = total % g;
  if (rem == 0) return SkPlan{total, 0, 0};
  auto fits = [&](int st) {
    if (st <= 0 || st > sk.max_sk_locks) return false;
    const int sk_k = st * k_units;
    const int active_g = sk_k < g ? sk_k : g;
    return (active_g + st - 1) <= sk.max_sk_slots;
  };
  int sk_tiles = 0;
  if (total < g) {
    // Single-wave regime: split whenever SM occupancy is <= 67% (matches the multi-wave
    // rem * 3 >= g * 2 DP threshold, filling idle SMs e.g. M=1 256x8 G1/G2 on 114 SMs).
    if (total * 3 > g * 2 || !fits(total)) return SkPlan{total, 0, 0};
    sk_tiles = total;
  } else {
    // Amdahl wave-tail gate: >= 5% fractional wave-tail saving ((g - rem) / ((waves+1)*g)),
    // algebraically equivalent to total <= 19 * (g - rem) (pure 32-bit, no division).
    const int idle = g - rem;
    if (k_units < 4 || rem * 3 >= g * 2 || total > 19 * idle) {
      return SkPlan{total, 0, 0};
    }
    const int cand = (rem * 10 <= g && fits(rem + g)) ? (rem + g) : rem;
    // Require >= 2 K-units/CTA and saved work >= FP32 partial HBM round-trip (CTA_M cancels):
    //   saved work per K128 unit ~ (72 + 0.8 * kN) * k_scale bytes-eq (÷8 -> (90 + kN) * k_scale)
    //   partial write+read traffic ~ 8 * kN * (1 + cand / g) bytes    (÷8 -> 10 * kN * (g + cand))
    // Since rem * 3 < g * 2 implies idle / g > 1/3, k_units >= 90 guarantees delta_k >= 30, which
    // unconditionally satisfies delta_k * (90 + kN) * g >= 30 * kN * g > 10 * kN * (g + cand).
    if (!fits(cand) || (k_units < 2 * g && cand * k_units < 2 * g)) {
      return SkPlan{total, 0, 0};
    }
    if (k_units < 90) {
      const int delta_k = (k_units * idle) / g;
      constexpr int kWorkPerUnit = ((90 + kN) * kTileK) / 128;
      if (delta_k < 30 && delta_k * kWorkPerUnit * g < (10 * kN) * (g + cand)) {
        return SkPlan{total, 0, 0};
      }
    }
    sk_tiles = cand;
  }
  const int bid = blockIdx.x;
  const int sk_total_k = sk_tiles * k_units;
  const int base = sk_total_k / g;
  const int extra = sk_total_k % g;
  const int start = bid * base + (bid < extra ? bid : extra);
  return SkPlan{total - sk_tiles, start, start + base + (bid < extra ? 1 : 0)};
}

__device__ __forceinline__ bool sk_pop_task(const SkPlan& p, int k_units, int& dp_tile, int& sk_cur,
                                            SkTask& out) {
  if (dp_tile < p.dp_tiles) {
    out.tile = dp_tile;
    out.sk_idx = -1;
    out.kt_start = 0;
    out.kt_end = k_units;
    dp_tile += gridDim.x;
    return true;
  }
  if (sk_cur < p.sk_k_end) {
    const int sk_idx = sk_cur / k_units;
    out.tile = p.dp_tiles + sk_idx;
    out.sk_idx = sk_idx;
    out.kt_start = sk_cur - sk_idx * k_units;
    const int tile_end = (sk_idx + 1) * k_units;
    out.kt_end = (p.sk_k_end < tile_end ? p.sk_k_end : tile_end) - sk_idx * k_units;
    sk_cur = sk_idx * k_units + out.kt_end;
    return true;
  }
  return false;
}

// Wait-free last-arrival FP32 partial reduction in strict deterministic ascending K order.
// Only accumulator entries belonging to valid token rows (< n_valid) are written to and read
// back from g.sk.partials, cutting small-batch Stream-K partial traffic by up to kN/n_valid (e.g.
// 8x at M=1 with kN=8, n_valid=1). Invalid rows are zero-initialized so Epilogue sees finite 0.f.
// Returns true iff this CTA is the last to arrive (or owns the full tile) and must run Epilogue.
template <class Cfg>
__device__ __forceinline__ bool sk_reduce_consumers(const GemmArgs& g, const SkPlan& plan,
                                                    const SkTask& task, int total, int k_units,
                                                    int n_valid, float (&acc)[Cfg::kAccPerThread],
                                                    uint32_t smem, int wg, int warp, int lane) {
  const bool is_first = (task.kt_start == 0);
  const bool is_last = (task.kt_end == k_units);
  if (task.sk_idx < 0 || (is_first && is_last)) return true;

  using P = SmemPlan<Cfg>;
  const uint32_t sk_flag_smem = smem + uint32_t(P::kStagingOff + epi_staging_bytes<Cfg>() +
                                                Cfg::kStages * P::kBarsPerStage * 8);

  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr int kJ = Cfg::kN / 8;
  constexpr int kGroupThreads = Cfg::kConsumerThreads / 4;
  const int lc = (lane & 3) * 2;
  const int ctid = wg * 128 + warp * 32 + lane;
  // Pack partials row-major by token row r so lanes sharing the same token row (lane % 4 == const)
  // write/read contiguous 32B sectors [0 .. n_valid * kCtaM), achieving true kN/n_valid sector
  // traffic reduction (e.g. 8x at M=1, kN=8) instead of strided 16B accesses across all sectors.
  const int ctid_g = (wg * 4 + warp) * 8 + (lane >> 2);
  const int bid = int(blockIdx.x);
  const size_t tile_elems = size_t(Cfg::kCtaM) * size_t(Cfg::kN);
  float* const my_buf = g.sk.partials + size_t(bid + task.sk_idx) * tile_elems;
#pragma unroll
  for (int j = 0; j < kJ; ++j) {
    const int r0 = 8 * j + lc;
    const bool v0 = r0 < n_valid;
    const bool v1 = (r0 + 1) < n_valid;
    if (v0 || v1) {
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) {
        const int base = (mi * kJ + j) * 4;
        if (v0) {
          const int row0_off = ((r0 * kM64 + mi) * 2) * kGroupThreads + ctid_g;
          my_buf[row0_off] = acc[base + 0];
          my_buf[row0_off + kGroupThreads] = acc[base + 2];
        }
        if (v1) {
          const int row1_off = (((r0 + 1) * kM64 + mi) * 2) * kGroupThreads + ctid_g;
          my_buf[row1_off] = acc[base + 1];
          my_buf[row1_off + kGroupThreads] = acc[base + 3];
        }
      }
    }
  }
  auto sync_cons = [&]() {
    if constexpr (Cfg::kTwoCta) {
      __syncthreads();
    } else {
      ptx::bar_sync_consumers<Cfg::kConsumerThreads>();
    }
  };
  sync_cons();

  const int sk_total_k = (total - plan.dp_tiles) * k_units;
  const int sk_base = sk_total_k / int(gridDim.x);
  const int sk_extra = sk_total_k % int(gridDim.x);
  const int b_first = sk_cta_of_k(task.sk_idx * k_units, sk_base, sk_extra);
  const int b_last = sk_cta_of_k((task.sk_idx + 1) * k_units - 1, sk_base, sk_extra);
  const int num_slices = b_last - b_first + 1;
  if (ctid == 0) {
    const int32_t old = ptx::atom_add_acq_rel_gpu_s32(g.sk.locks + task.sk_idx, 1);
    const uint32_t won = uint32_t(old == (num_slices - 1));
    if (won) ptx::st_relaxed_gpu_s32(g.sk.locks + task.sk_idx, 0);
    ptx::sts32(sk_flag_smem, won);
  }
  sync_cons();
  if (ptx::lds32(sk_flag_smem) == 0u) return false;

#pragma unroll
  for (int i = 0; i < Cfg::kAccPerThread; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int b = b_first; b <= b_last; ++b) {
    const float* const pbuf = g.sk.partials + size_t(b + task.sk_idx) * tile_elems;
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
      const int r0 = 8 * j + lc;
      const bool v0 = r0 < n_valid;
      const bool v1 = (r0 + 1) < n_valid;
      if (v0 || v1) {
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
          const int base = (mi * kJ + j) * 4;
          if (v0) {
            const int row0_off = ((r0 * kM64 + mi) * 2) * kGroupThreads + ctid_g;
            acc[base + 0] += pbuf[row0_off];
            acc[base + 2] += pbuf[row0_off + kGroupThreads];
          }
          if (v1) {
            const int row1_off = (((r0 + 1) * kM64 + mi) * 2) * kGroupThreads + ctid_g;
            acc[base + 1] += pbuf[row1_off];
            acc[base + 3] += pbuf[row1_off + kGroupThreads];
          }
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Producer
// ---------------------------------------------------------------------------------------------
// Gathered B (BSrc::tiled == 0, a single expert): 16-byte chunk c of row r -> b_tile_byte
// layout; rows past BSrc::tokens and K past BSrc::k are zero-filled.
template <class Cfg>
__device__ __forceinline__ void b_gather(const BSrc& b, uint32_t dst, int n0, int kt, int tid) {
  constexpr int kN = Cfg::kN;
  const int c = tid & 15, nb = tid >> 4;
  const int k = kt * 128 + 8 * c;
  const bool k_ok = k < b.k;
  const uint32_t d0 = dst + uint32_t((c >> 3) * kN * 128 + nb * 128 + (((c & 7) ^ nb) << 4));
  const uint8_t* x = static_cast<const uint8_t*>(b.x);
#pragma unroll 4
  for (int i = 0; i < kN / 8; ++i) {
    const int p = n0 + nb + 8 * i;
    const bool ok = k_ok && p < b.tokens;
    const uint8_t* src = x;
    if (ok) src = x + (int64_t(p) * b.x_ld + k) * 2;
    ptx::cp_async_16(d0 + uint32_t(i * 1024), src, ok ? 16u : 0u);
  }
}

// Gathered B from flat L2-warm [tokens, k] FP16/BF16 rows (BSrc::tiled == 3, MoE):
// 32-bit row byte offsets (0xFFFFFFFFu = out-of-bounds) are preloaded into 1-2 regs (off0, off1)
// per n-tile and broadcast via warp shuffle, eliminating per-stage 64-bit stride math.
template <class Cfg>
__device__ __forceinline__ void b_gather_moe(const BSrc& b, uint32_t dst, uint32_t off0,
                                             uint32_t off1, int kt, int tid) {
  constexpr int kN = Cfg::kN;
  const int c = tid & 15, nb = tid >> 4;
  const int k = kt * 128 + 8 * c;
  const bool k_ok = k < b.k;
  const uint32_t d0 = dst + uint32_t((c >> 3) * kN * 128 + nb * 128 + (((c & 7) ^ nb) << 4));
  const uint8_t* const x_k = static_cast<const uint8_t*>(b.x) + (k_ok ? int64_t(k) * 2 : 0);
#pragma unroll 4
  for (int i = 0; i < kN / 8; ++i) {
    const uint32_t off = __shfl_sync(0xFFFFFFFFu, (i < 16 ? off0 : off1), i & 15, 16);
    const bool ok = k_ok && (off != 0xFFFFFFFFu);
    const uint8_t* src = ok ? (x_k + off) : x_k;
    ptx::cp_async_16(d0 + uint32_t(i * 1024), src, ok ? 16u : 0u);
  }
}

// Gathered B for K=64 (128 threads = 16 rows x 8 16B chunks per iteration, SW128 single half).
template <class Cfg>
__device__ __forceinline__ void b_gather_k64(const BSrc& b, uint32_t dst, int n0, int kt, int tid) {
  constexpr int kN = Cfg::kN;
  const int c = tid & 7, nb = tid >> 3;  // nb in [0, 15], c in [0, 7]
  const int k = kt * 64 + 8 * c;
  const bool k_ok = k < b.k;
  const uint32_t d0 = dst + uint32_t(nb * 128 + ((c ^ (nb & 7)) << 4));
  const uint8_t* x = static_cast<const uint8_t*>(b.x);
#pragma unroll 4
  for (int i = 0; i < (kN + 15) / 16; ++i) {
    const int r = nb + 16 * i;
    if (r < kN) {
      const int p = n0 + r;
      const bool ok = k_ok && p < b.tokens;
      const uint8_t* src = ok ? (x + (int64_t(p) * b.x_ld + k) * 2) : x;
      ptx::cp_async_16(d0 + uint32_t(i * 2048), src, ok ? 16u : 0u);
    }
  }
}

template <class Cfg>
__device__ __forceinline__ void b_gather_moe_k64(const BSrc& b, uint32_t dst, uint32_t off0, int kt,
                                                 int tid) {
  constexpr int kN = Cfg::kN;
  static_assert(kN <= 128, "b_gather_moe_k64 packs up to 128 row offsets in one register");
  const int c = tid & 7, nb = tid >> 3;
  const int k = kt * 64 + 8 * c;
  const bool k_ok = k < b.k;
  const uint32_t d0 = dst + uint32_t(nb * 128 + ((c ^ (nb & 7)) << 4));
  const uint8_t* const x_k = static_cast<const uint8_t*>(b.x) + (k_ok ? int64_t(k) * 2 : 0);
#pragma unroll 4
  for (int i = 0; i < (kN + 15) / 16; ++i) {
    const uint32_t off = __shfl_sync(0xFFFFFFFFu, off0, i, 8);
    if (nb + 16 * i < kN) {
      const bool ok = k_ok && (off != 0xFFFFFFFFu);
      const uint8_t* src = ok ? (x_k + off) : x_k;
      ptx::cp_async_16(d0 + uint32_t(i * 2048), src, ok ? 16u : 0u);
    }
  }
}

// On-the-fly NVFP4 MoE gather (BSrc::tiled == 2): producer threads read packed FP4 codes + E4M3
// scales directly from activations and store dequantized FP16 values into B SMEM (SW128 layout)
// with zero extra SMEM and zero extra barriers.
template <class Cfg>
__device__ __forceinline__ void b_gather_fp4(const BSrc& b, uint32_t dst, int tok0, int tok1,
                                             int kt, int tid) {
  constexpr int kN = Cfg::kN;
  constexpr int kRowIters = (kN + 15) / 16;
  const int j = tid & 7, rb = tid >> 3;
  const int jg = (kt << 3) | j;
  const bool k_ok = jg < (b.k >> 4);
  const bool flip = (j & 4) != 0;
  const uint32_t base_off =
      uint32_t((j >> 2) * kN * 128 + rb * 128 + ((((j & 3) * 2) ^ (rb & 7)) << 4));
#pragma unroll 1
  for (int i = 0; i < kRowIters; ++i) {
    const int tok = __shfl_sync(0xFFFFFFFFu, (i < 8 ? tok0 : tok1), i & 7, 8);
    const int r = rb + 16 * i;
    if (r < kN) {
      uint64_t codes = 0;
      uint32_t s = 0;
      const bool ok = (tok >= 0) && k_ok;
      if (ok) {
        const uint8_t* xrow = static_cast<const uint8_t*>(b.x) + int64_t(tok) * b.x_ld;
        codes = __ldg(reinterpret_cast<const uint64_t*>(xrow + int64_t(jg) * 8));
        const int64_t sf_off =
            b.x_sf_swz ? tensorrt_llm::kernels::get_sf_out_offset_128x4(tok, jg, b.x_sf_cols)
                       : (int64_t(tok) * b.x_sf_cols + jg);
        const uint8_t sfb = __ldg(b.sa + sf_off);
        s = dq::mul_f16x2(dq::cvt_e4m3x2_f16x2(uint32_t(sfb) | (uint32_t(sfb) << 8)),
                          dq::kF16x2_2p7);
      }
      const uint32_t addr_lo = dst + base_off + uint32_t(i * 2048);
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
}

// (n2) re-staging of iteration j's stage.
template <class Cfg>
__device__ __forceinline__ void producer_restage(const GemmArgs& g, uint32_t smem, const Bars& bars,
                                                 int j, int tid) {
  using P = SmemPlan<Cfg>;
  const int s = j % Cfg::kStages;
  const uint32_t ph = uint32_t(j / Cfg::kStages) & 1u;
  ptx::mbar_wait(bars.full + 8u * s, ph);
  a_prepack<Cfg>(smem + uint32_t(s * P::kStageBytes), g.a.pair, g.a.pair_g, tid);
  ptx::mbar_arrive(bars.full2 + 8u * s);
}

// Producer specialization mode: keeps the hot TMA+SF-bulk paths free of dead fallback code while
// collapsing all cold (!a_tma / !sf_bulk) combinations into a single runtime-flag fallback to
// shrink per-kernel .text footprint into the SM90 L1 instruction cache.
enum class ProdMode : uint8_t { kTmaSfFlat = 0, kTmaSfFp4 = 1, kFallback = 2 };

template <class Cfg, ProdMode kMode>
__device__ __forceinline__ void producer_loop_mode(const GemmArgs& g, const CUtensorMap* map0,
                                                   const CUtensorMap* map1, uint32_t smem,
                                                   const Bars& bars, int tid) {
  using P = SmemPlan<Cfg>;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  constexpr bool kFixedSfBulk = (kMode == ProdMode::kTmaSfFlat || kMode == ProdMode::kTmaSfFp4);
  constexpr bool kFixedATma = kFixedSfBulk;
  constexpr bool kAllowBFp4 =
      (kMode == ProdMode::kTmaSfFp4) || (kMode == ProdMode::kFallback && kFp4Gather<Cfg>);
  const ACodeLoad cmode = a_code_load(g.a, Cfg::kAFmt, kGated);
  const ASfLoad smode = a_sf_load(g.a, Cfg::kAFmt);
  constexpr bool kWide = Cfg::kWide;
  const bool a_tma = kFixedATma ? true : a_code_load_is_tma(cmode);
  // In non-GEMM2 (G1/dense), all valid sf_bulk == true paths are already dispatched above
  // (tma_only for tiled == 1, tma_fp4/kTmaSfFp4 for tiled == 2, kTmaSfFlat for tiled != 2).
  // Only GEMM2 can reach kFallback with sf_bulk == true (e.g. tiled == 0 or 3 on Swz128x4).
  constexpr bool kFallbackSfBulk = kCanSfBulk && epi_gemm2(Cfg::kEpi);
  const bool sf_bulk =
      kFixedSfBulk ? true
                   : (kFallbackSfBulk && a_tma &&
                      a_sf_bulk_ok(g.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN, Cfg::kK64));
  const bool b_fp4 = (kMode == ProdMode::kTmaSfFp4) ? true : (kAllowBFp4 && (g.b.tiled == 2));
  // When A is TMA + SF is bulk (kN1 NVFP4 128x4), tiled == 1 was already dispatched to
  // producer_loop_tma_only; eliminate dead b_bulk / b_k_tiles state to keep 32-reg producers
  // spill-free.
  constexpr bool kNoBBulk = kFixedSfBulk && kCanSfBulk;
  const bool a_halves = cmode == ACodeLoad::kTmaHalves;
  [[maybe_unused]] const bool b_bulk = (!b_fp4 && !kNoBBulk) && (g.b.tiled == 1);
  const bool b_moe_flat = !b_fp4 && !Cfg::kRaw && !Cfg::kQ8 && (g.b.tiled == 3);
  ptx::pdl_wait();
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  [[maybe_unused]] const int b_k_tiles = (g.b.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  if (tid == 0 && a_tma) {
    ptx::prefetch_tmap(map0);
    if (a_halves) ptx::prefetch_tmap(map1);
  }
  int it = 0;
  if constexpr (Cfg::kK256) {
    const int k_stages = (k_tiles + 1) / 2;
    const SkPlan plan = make_sk_plan<Cfg::kN, 256>(total, k_stages, g.sk, (k_tiles & 1) == 0);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k_stages, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      ASfRows<Cfg> sf_rows{};
      if constexpr (!kFixedSfBulk) {
        if (!sf_bulk) sf_rows = a_sf_rows<Cfg, kWide>(g.a, smode, ti.m0, tid);
      }
      int tok0 = -1, tok1 = -1;
      if constexpr (kAllowBFp4) {
        if (b_fp4) {
          const int j = tid & 7, rb = tid >> 3;
          const int r0 = rb + 16 * j;
          if (r0 < ti.n_valid) tok0 = __ldg(g.b.permuted_src + ti.n0 + r0) / g.b.top_k;
        }
      }
      uint32_t m_off0 = 0xFFFFFFFFu, m_off1 = 0xFFFFFFFFu;
      if constexpr (kMode != ProdMode::kTmaSfFp4 && !Cfg::kRaw && !Cfg::kQ8) {
        if (b_moe_flat) {
          const uint32_t row_bytes = uint32_t(g.b.x_ld) * 2u;
          const int c = tid & 15, nb = tid >> 4;
          const int r0 = nb + 8 * c;
          if (r0 < ti.n_valid) {
            const int tok = __ldg(g.b.permuted_src + ti.n0 + r0) / g.b.top_k;
            if (tok >= 0) m_off0 = uint32_t(tok) * row_bytes;
          }
          if constexpr (Cfg::kN > 128) {
            const int r1 = nb + 128 + 8 * c;
            if (r1 < ti.n_valid) {
              const int tok = __ldg(g.b.permuted_src + ti.n0 + r1) / g.b.top_k;
              if (tok >= 0) m_off1 = uint32_t(tok) * row_bytes;
            }
          }
        }
      }
#pragma unroll 1
      for (int kt2 = task.kt_start; kt2 < task.kt_end; ++kt2, ++it) {
        const int kt = kt2 * 2;
        const bool has_hi = (kt + 1) < k_tiles;
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        uint32_t sf_tx = 0u;
        if constexpr (kCanSfBulk) {
          if (sf_bulk) sf_tx = a_sf_bulk_tx<Cfg>(g.a, has_hi);
        }
        const uint32_t b_tx =
            (!kNoBBulk && b_bulk) ? uint32_t(has_hi ? P::kBBytes : P::kBHalfBytes) : 0u;
        const uint32_t cur_tx = (a_tma ? uint32_t(ASmem<Cfg>::kCodeBytes) : 0u) + sf_tx + b_tx;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        if (tid == 0) {
          if (cur_tx != 0) {
            ptx::mbar_arrive_expect_tx(full, cur_tx);
          } else {
            ptx::mbar_arrive(full);
          }
          if (a_tma) a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt2, full);
          if constexpr (kCanSfBulk) {
            if (sf_bulk) {
              a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt2, full,
                                   has_hi);
            }
          }
          if constexpr (!kNoBBulk) {
            if (b_bulk) {
              const uint8_t* src = static_cast<const uint8_t*>(g.b.x) +
                                   b_tile_byte(ti.t, b_k_tiles, kt, 0, Cfg::kN, 0, 0);
              ptx::bulk_g2s(st + uint32_t(P::kBOff), src, b_tx, full);
            }
          }
        }
        if constexpr (!kFixedATma) {
          if (!a_tma) a_codes_cp_async<Cfg>(g.a, st, ti.e, ti.m0, kt2, tid);
        }
        if constexpr (!kFixedSfBulk) {
          if (!sf_bulk) {
            a_sf_load_stage<Cfg, kWide>(g.a, smode, sf_rows, st + uint32_t(ASmem<Cfg>::kSfOff),
                                        ti.e, kt2, tid);
          }
        }
        if (b_fp4) {
          if constexpr (kAllowBFp4) {
            ptx::cp_async_arrive_noinc(full);
            b_gather_fp4<Cfg>(g.b, st + uint32_t(P::kBOff), tok0, tok1, kt, tid);
            if (has_hi) {
              b_gather_fp4<Cfg>(g.b, st + uint32_t(P::kBOff + P::kBHalfBytes), tok0, tok1, kt + 1,
                                tid);
            }
            ptx::fence_proxy_async_smem();
            ptx::mbar_arrive(full);
          }
        } else {
          if constexpr (kMode != ProdMode::kTmaSfFp4) {
            if (kNoBBulk || !b_bulk) {
              if constexpr (!Cfg::kRaw && !Cfg::kQ8) {
                if (b_moe_flat) {
                  b_gather_moe<Cfg>(g.b, st + uint32_t(P::kBOff), m_off0, m_off1, kt, tid);
                  if (has_hi) {
                    b_gather_moe<Cfg>(g.b, st + uint32_t(P::kBOff + P::kBHalfBytes), m_off0, m_off1,
                                      kt + 1, tid);
                  }
                } else {
                  b_gather<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
                  if (has_hi) {
                    b_gather<Cfg>(g.b, st + uint32_t(P::kBOff + P::kBHalfBytes), ti.n0, kt + 1,
                                  tid);
                  }
                }
              } else {
                b_gather<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
                if (has_hi) {
                  b_gather<Cfg>(g.b, st + uint32_t(P::kBOff + P::kBHalfBytes), ti.n0, kt + 1, tid);
                }
              }
            }
            ptx::cp_async_arrive_noinc(full);
            if constexpr (!kFixedSfBulk) {
              if (!sf_bulk && smode == ASfLoad::kBytes) ptx::mbar_arrive(full);
            }
          }
        }
      }
    }
    ptx::cp_async_wait_all();
    if (tid == 0) ptx::pdl_launch_dependents();
  } else if constexpr (Cfg::kK64) {
    const int k64_tiles = (g.a.k + 63) / 64;
    uint32_t sf_tx_k64 = 0u;
    if constexpr (kCanSfBulk) {
      if (sf_bulk) sf_tx_k64 = a_sf_bulk_tx<Cfg>(g.a);
    }
    const uint32_t tx = (a_tma ? uint32_t(ASmem<Cfg>::kCodeBytes) : 0u) + sf_tx_k64 +
                        ((!kNoBBulk && b_bulk) ? uint32_t(P::kBBytes) : 0u);
    const SkPlan plan = make_sk_plan<Cfg::kN, 64>(total, k64_tiles, g.sk, true);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k64_tiles, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      ASfRows<Cfg> sf_rows{};
      if constexpr (!kFixedSfBulk) {
        if (!sf_bulk) sf_rows = a_sf_rows<Cfg, kWide>(g.a, smode, ti.m0, tid);
      }
      uint32_t m_off0 = 0xFFFFFFFFu;
      if constexpr (kMode != ProdMode::kTmaSfFp4 && !Cfg::kRaw && !Cfg::kQ8) {
        if (b_moe_flat) {
          const uint32_t row_bytes = uint32_t(g.b.x_ld) * 2u;
          const int c = tid & 7, nb = tid >> 3;
          const int r0 = nb + 16 * c;
          if (r0 < ti.n_valid) {
            const int tok = __ldg(g.b.permuted_src + ti.n0 + r0) / g.b.top_k;
            if (tok >= 0) m_off0 = uint32_t(tok) * row_bytes;
          }
        }
      }
#pragma unroll 1
      for (int kt = task.kt_start; kt < task.kt_end; ++kt, ++it) {
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        if (tid == 0) {
          if (tx != 0) {
            ptx::mbar_arrive_expect_tx(full, tx);
          } else {
            ptx::mbar_arrive(full);
          }
          if (a_tma) a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt, full);
          if constexpr (kCanSfBulk) {
            if (sf_bulk) {
              a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt, full);
            }
          }
          if constexpr (!kNoBBulk) {
            if (b_bulk) {
              const uint8_t* src = static_cast<const uint8_t*>(g.b.x) +
                                   b_tile_byte(ti.t, b_k_tiles, kt >> 1, kt & 1, Cfg::kN, 0, 0);
              ptx::bulk_g2s(st + uint32_t(P::kBOff), src, uint32_t(P::kBBytes), full);
            }
          }
        }
        if constexpr (!kFixedATma) {
          if (!a_tma) a_codes_cp_async<Cfg>(g.a, st, ti.e, ti.m0, kt, tid);
        }
        if constexpr (!kFixedSfBulk) {
          if (!sf_bulk) {
            a_sf_load_stage<Cfg, kWide>(g.a, smode, sf_rows, st + uint32_t(ASmem<Cfg>::kSfOff),
                                        ti.e, kt, tid);
          }
        }
        if constexpr (kMode != ProdMode::kTmaSfFp4) {
          if (kNoBBulk || !b_bulk) {
            if (b_moe_flat) {
              b_gather_moe_k64<Cfg>(g.b, st + uint32_t(P::kBOff), m_off0, kt, tid);
            } else {
              b_gather_k64<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
            }
          }
          ptx::cp_async_arrive_noinc(full);
          if constexpr (!kFixedSfBulk) {
            if (!sf_bulk && smode == ASfLoad::kBytes) ptx::mbar_arrive(full);
          }
        }
      }
    }
    ptx::cp_async_wait_all();
    if (tid == 0) ptx::pdl_launch_dependents();
  } else {
    uint32_t sf_tx_k128 = 0u;
    if constexpr (kCanSfBulk) {
      if (sf_bulk) sf_tx_k128 = a_sf_bulk_tx<Cfg>(g.a);
    }
    const uint32_t tx = (a_tma ? uint32_t(ASmem<Cfg>::kCodeBytes) : 0u) + sf_tx_k128 +
                        ((!kNoBBulk && b_bulk) ? uint32_t(P::kBBytes + P::kSaBytes) : 0u);
    const SkPlan plan = make_sk_plan<Cfg::kN, 128>(total, k_tiles, g.sk, !Cfg::kRaw && !Cfg::kQ8);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k_tiles, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      ASfRows<Cfg> sf_rows{};
      if constexpr (!kFixedSfBulk) {
        if (!sf_bulk) sf_rows = a_sf_rows<Cfg, kWide>(g.a, smode, ti.m0, tid);
      }
      int tok0 = -1, tok1 = -1;
      if constexpr (kAllowBFp4) {
        if (b_fp4) {
          const int j = tid & 7, rb = tid >> 3;
          const int r0 = rb + 16 * j;
          if (r0 < ti.n_valid) tok0 = __ldg(g.b.permuted_src + ti.n0 + r0) / g.b.top_k;
        }
      }
      uint32_t m_off0 = 0xFFFFFFFFu, m_off1 = 0xFFFFFFFFu;
      if constexpr (kMode != ProdMode::kTmaSfFp4 && !Cfg::kRaw && !Cfg::kQ8) {
        if (b_moe_flat) {
          const uint32_t row_bytes = uint32_t(g.b.x_ld) * 2u;
          const int c = tid & 15, nb = tid >> 4;
          const int r0 = nb + 8 * c;
          if (r0 < ti.n_valid) {
            const int tok = __ldg(g.b.permuted_src + ti.n0 + r0) / g.b.top_k;
            if (tok >= 0) m_off0 = uint32_t(tok) * row_bytes;
          }
          if constexpr (Cfg::kN > 128) {
            const int r1 = nb + 128 + 8 * c;
            if (r1 < ti.n_valid) {
              const int tok = __ldg(g.b.permuted_src + ti.n0 + r1) / g.b.top_k;
              if (tok >= 0) m_off1 = uint32_t(tok) * row_bytes;
            }
          }
        }
      }
#pragma unroll 1
      for (int kt = task.kt_start; kt < task.kt_end; ++kt, ++it) {
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        if (tid == 0) {
          if (tx != 0) {
            ptx::mbar_arrive_expect_tx(full, tx);
          } else {
            ptx::mbar_arrive(full);
          }
          if (a_tma) a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt, full);
          if constexpr (kCanSfBulk) {
            if (sf_bulk) {
              a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt, full);
            }
          }
          if constexpr (!kNoBBulk) {
            if (b_bulk) {
              const uint8_t* src = static_cast<const uint8_t*>(g.b.x) +
                                   (Cfg::kQ8 ? b_tile_byte8(ti.t, b_k_tiles, kt, Cfg::kN, 0, 0)
                                             : b_tile_byte(ti.t, b_k_tiles, kt, 0, Cfg::kN, 0, 0));
              ptx::bulk_g2s(st + uint32_t(P::kBOff), src, uint32_t(P::kBBytes), full);
              if constexpr (Cfg::kRaw) {
                ptx::bulk_g2s(st + uint32_t(P::kSaOff),
                              g.b.sa + (int64_t(ti.t) * b_k_tiles + kt) * P::kSaBytes,
                              uint32_t(P::kSaBytes), full);
              }
            }
          }
        }
        if constexpr (!kFixedATma) {
          if (!a_tma) a_codes_cp_async<Cfg>(g.a, st, ti.e, ti.m0, kt, tid);
        }
        if constexpr (!kFixedSfBulk) {
          if (!sf_bulk) {
            a_sf_load_stage<Cfg, kWide>(g.a, smode, sf_rows, st + uint32_t(ASmem<Cfg>::kSfOff),
                                        ti.e, kt, tid);
          }
        }
        if (b_fp4) {
          if constexpr (kAllowBFp4) {
            ptx::cp_async_arrive_noinc(full);
            b_gather_fp4<Cfg>(g.b, st + uint32_t(P::kBOff), tok0, tok1, kt, tid);
            ptx::fence_proxy_async_smem();
            ptx::mbar_arrive(full);
          }
        } else {
          if constexpr (kMode != ProdMode::kTmaSfFp4) {
            if (kNoBBulk || !b_bulk) {
              if constexpr (!Cfg::kRaw && !Cfg::kQ8) {
                if (b_moe_flat) {
                  b_gather_moe<Cfg>(g.b, st + uint32_t(P::kBOff), m_off0, m_off1, kt, tid);
                } else {
                  b_gather<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
                }
              } else {
                b_gather<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
              }
            }
            ptx::cp_async_arrive_noinc(full);
            if constexpr (!kFixedSfBulk) {
              if (!sf_bulk && smode == ASfLoad::kBytes) ptx::mbar_arrive(full);
            }
          }
        }
        if constexpr (P::kN2) {
          if (it >= P::kLag) producer_restage<Cfg>(g, smem, bars, it - P::kLag, tid);
        }
      }
    }
    if constexpr (P::kN2) {
#pragma unroll 1
      for (int j = it - P::kLag > 0 ? it - P::kLag : 0; j < it; ++j) {
        producer_restage<Cfg>(g, smem, bars, j, tid);
      }
    }
    ptx::cp_async_wait_all();
    if (tid == 0) ptx::pdl_launch_dependents();
  }
}

template <class Cfg>
__device__ __forceinline__ bool producer_is_tma_only(const GemmArgs& g) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  if constexpr (!kCanSfBulk) return false;
  return (g.b.tiled == 1) && a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, kGated)) &&
         a_sf_bulk_ok(g.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN, Cfg::kK64);
}

// Single-thread TMA-only producer (A codes TMA + SF bulk + B bulk): thread 0 issues all async
// transfers and sets expect_tx on full (arrival count 1); threads 1..127 exit immediately after
// setmaxnreg_dec, eliminating 127-thread mbarrier polling and 128 no-op cp.async arrives per stage.
template <class Cfg>
__device__ __forceinline__ void producer_loop_tma_only(const GemmArgs& g, const CUtensorMap* map0,
                                                       const CUtensorMap* map1, uint32_t smem,
                                                       const Bars& bars) {
  using P = SmemPlan<Cfg>;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  const bool a_halves = a_code_load(g.a, Cfg::kAFmt, kGated) == ACodeLoad::kTmaHalves;
  ptx::pdl_wait();
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int b_k_tiles = (g.b.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  ptx::prefetch_tmap(map0);
  if (a_halves) ptx::prefetch_tmap(map1);
  int it = 0;
  if constexpr (Cfg::kK256) {
    const int k_stages = (k_tiles + 1) / 2;
    const SkPlan plan = make_sk_plan<Cfg::kN, 256>(total, k_stages, g.sk, (k_tiles & 1) == 0);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k_stages, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
#pragma unroll 1
      for (int kt2 = task.kt_start; kt2 < task.kt_end; ++kt2, ++it) {
        const int kt = kt2 * 2;
        const bool has_hi = (kt + 1) < k_tiles;
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        const uint32_t sf_tx = a_sf_bulk_tx<Cfg>(g.a, has_hi);
        const uint32_t b_tx = uint32_t(has_hi ? P::kBBytes : P::kBHalfBytes);
        const uint32_t cur_tx = uint32_t(ASmem<Cfg>::kCodeBytes) + sf_tx + b_tx;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        ptx::mbar_arrive_expect_tx(full, cur_tx);
        a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt2, full);
        a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt2, full,
                             has_hi);
        const uint8_t* src =
            static_cast<const uint8_t*>(g.b.x) + b_tile_byte(ti.t, b_k_tiles, kt, 0, Cfg::kN, 0, 0);
        ptx::bulk_g2s(st + uint32_t(P::kBOff), src, b_tx, full);
      }
    }
  } else if constexpr (Cfg::kK64) {
    const int k64_tiles = (g.a.k + 63) / 64;
    const uint32_t tx =
        uint32_t(ASmem<Cfg>::kCodeBytes) + a_sf_bulk_tx<Cfg>(g.a) + uint32_t(P::kBBytes);
    const SkPlan plan = make_sk_plan<Cfg::kN, 64>(total, k64_tiles, g.sk, true);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k64_tiles, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
#pragma unroll 1
      for (int kt = task.kt_start; kt < task.kt_end; ++kt, ++it) {
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        ptx::mbar_arrive_expect_tx(full, tx);
        a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt, full);
        a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt, full);
        const uint8_t* src = static_cast<const uint8_t*>(g.b.x) +
                             b_tile_byte(ti.t, b_k_tiles, kt >> 1, kt & 1, Cfg::kN, 0, 0);
        ptx::bulk_g2s(st + uint32_t(P::kBOff), src, uint32_t(P::kBBytes), full);
      }
    }
  } else {
    const uint32_t tx =
        uint32_t(ASmem<Cfg>::kCodeBytes) + a_sf_bulk_tx<Cfg>(g.a) + uint32_t(P::kBBytes);
    const SkPlan plan = make_sk_plan<Cfg::kN, 128>(total, k_tiles, g.sk, true);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k_tiles, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
#pragma unroll 1
      for (int kt = task.kt_start; kt < task.kt_end; ++kt, ++it) {
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        ptx::mbar_arrive_expect_tx(full, tx);
        a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt, full);
        a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt, full);
        const uint8_t* src =
            static_cast<const uint8_t*>(g.b.x) + b_tile_byte(ti.t, b_k_tiles, kt, 0, Cfg::kN, 0, 0);
        ptx::bulk_g2s(st + uint32_t(P::kBOff), src, uint32_t(P::kBBytes), full);
      }
    }
  }
  ptx::pdl_launch_dependents();
}

template <class Cfg>
__device__ __forceinline__ bool producer_is_tma_fp4(const GemmArgs& g) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  if constexpr (!kCanSfBulk || !kFp4Gather<Cfg> || Cfg::kN != 8 || Cfg::kProducerRegs < 40) {
    return false;
  }
  return (g.b.tiled == 2) && a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, kGated)) &&
         a_sf_bulk_ok(g.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN);
}

// Decoupled TMA + on-the-fly NVFP4 B gather producer for N == 8 (M=1..4):
//   - Warp 0 (tid == 0) runs an independent TMA + SF-bulk loop (never stalls on b_gather_fp4's
//     blocking __ldg / dequant / fence.proxy.async, keeping all kStages TMA loads in flight).
//   - Warps 1..2 (tid in [32, 96), 64 threads = 8 rows x 8 k16 chunks) run a single-pass
//     FP4 dequant loop into disjoint B SMEM, then fence.proxy.async + arrive.
//   - full barrier arrival count = 1 (TMA expect_tx) + 64 (gather threads) = 65; zero cp.async.
template <class Cfg>
__device__ __forceinline__ void producer_loop_tma_fp4(const GemmArgs& g, const CUtensorMap* map0,
                                                      const CUtensorMap* map1, uint32_t smem,
                                                      const Bars& bars, int tid) {
  using P = SmemPlan<Cfg>;
  static_assert(Cfg::kN == 8, "producer_loop_tma_fp4 is specialized for N == 8");
  if (tid != 0 && (tid < 32 || tid >= 96)) return;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  ptx::pdl_wait();
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  const int k_units = Cfg::kK256 ? ((k_tiles + 1) / 2) : k_tiles;
  const SkPlan plan = make_sk_plan<Cfg::kN, Cfg::kTileK>(total, k_units, g.sk,
                                                         Cfg::kK256 ? ((k_tiles & 1) == 0) : true);
  int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
  SkTask task;
  int it = 0;
  if (tid == 0) {
    const bool a_halves = a_code_load(g.a, Cfg::kAFmt, kGated) == ACodeLoad::kTmaHalves;
    ptx::prefetch_tmap(map0);
    if (a_halves) ptx::prefetch_tmap(map1);
    if constexpr (Cfg::kK256) {
#pragma unroll 1
      while (sk_pop_task(plan, k_units, dp_tile, sk_cur, task)) {
        const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
#pragma unroll 1
        for (int kt2 = task.kt_start; kt2 < task.kt_end; ++kt2, ++it) {
          const bool has_hi = (kt2 * 2 + 1) < k_tiles;
          const int s = it % Cfg::kStages;
          const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
          const uint32_t st = smem + uint32_t(s * P::kStageBytes);
          const uint32_t full = bars.full + 8u * s;
          const uint32_t cur_tx = uint32_t(ASmem<Cfg>::kCodeBytes) + a_sf_bulk_tx<Cfg>(g.a, has_hi);
          ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
          ptx::mbar_arrive_expect_tx(full, cur_tx);
          a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt2, full);
          a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt2, full,
                               has_hi);
        }
      }
    } else {
      const uint32_t tx = uint32_t(ASmem<Cfg>::kCodeBytes) + a_sf_bulk_tx<Cfg>(g.a);
#pragma unroll 1
      while (sk_pop_task(plan, k_units, dp_tile, sk_cur, task)) {
        const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
#pragma unroll 1
        for (int kt = task.kt_start; kt < task.kt_end; ++kt, ++it) {
          const int s = it % Cfg::kStages;
          const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
          const uint32_t st = smem + uint32_t(s * P::kStageBytes);
          const uint32_t full = bars.full + 8u * s;
          ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
          ptx::mbar_arrive_expect_tx(full, tx);
          a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt, full);
          a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt, full);
        }
      }
    }
    ptx::pdl_launch_dependents();
  } else {
    const int ltid = tid - 32;
    const int j = ltid & 7, rb = ltid >> 3;
    auto gather_half = [&](uint32_t b_dst, int tok, int kt) {
      const int jg = (kt << 3) | j;
      const bool ok = (tok >= 0) && (jg < (g.b.k >> 4));
      uint64_t codes = 0;
      uint32_t s = 0;
      if (ok) {
        codes = __ldg(reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(g.b.x) +
                                                        int64_t(tok) * g.b.x_ld + int64_t(jg) * 8));
        const int64_t sf_off =
            g.b.x_sf_swz ? tensorrt_llm::kernels::get_sf_out_offset_128x4(tok, jg, g.b.x_sf_cols)
                         : (int64_t(tok) * g.b.x_sf_cols + jg);
        const uint8_t sfb = __ldg(g.b.sa + sf_off);
        s = dq::mul_f16x2(dq::cvt_e4m3x2_f16x2(uint32_t(sfb) | (uint32_t(sfb) << 8)),
                          dq::kF16x2_2p7);
      }
      const bool flip = (j & 4) != 0;
      const uint32_t addr_lo =
          b_dst + uint32_t((j >> 2) * 8 * 128 + rb * 128 + ((((j & 3) * 2) ^ (rb & 7)) << 4));
      uint4 v;
      if (ok) {
        dequant8_f16_bytes_fold7(flip ? uint32_t(codes >> 32) : uint32_t(codes), s, v);
      } else {
        v = {0u, 0u, 0u, 0u};
      }
      ptx::sts128(flip ? (addr_lo ^ 16u) : addr_lo, v);
      if (ok) {
        dequant8_f16_bytes_fold7(flip ? uint32_t(codes) : uint32_t(codes >> 32), s, v);
      } else {
        v = {0u, 0u, 0u, 0u};
      }
      ptx::sts128(flip ? addr_lo : (addr_lo ^ 16u), v);
    };
#pragma unroll 1
    while (sk_pop_task(plan, k_units, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      const int tok = (rb < ti.n_valid) ? (__ldg(g.b.permuted_src + ti.n0 + rb) / g.b.top_k) : -1;
#pragma unroll 1
      for (int ku = task.kt_start; ku < task.kt_end; ++ku, ++it) {
        const int s = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s * P::kStageBytes);
        const uint32_t full = bars.full + 8u * s;
        ptx::mbar_wait(bars.empty + 8u * s, ph ^ 1u);
        if constexpr (Cfg::kK256) {
          const int kt = ku * 2;
          gather_half(st + uint32_t(P::kBOff), tok, kt);
          if (kt + 1 < k_tiles) gather_half(st + uint32_t(P::kBOff + P::kBHalfBytes), tok, kt + 1);
        } else {
          gather_half(st + uint32_t(P::kBOff), tok, ku);
        }
        ptx::fence_proxy_async_smem();
        ptx::mbar_arrive(full);
      }
    }
  }
}

template <class Cfg>
__device__ __forceinline__ void producer_loop(const GemmArgs& g, const CUtensorMap* map0,
                                              const CUtensorMap* map1, uint32_t smem,
                                              const Bars& bars, int tid) {
  if (producer_is_tma_only<Cfg>(g)) {
    if (tid == 0) producer_loop_tma_only<Cfg>(g, map0, map1, smem, bars);
    return;
  }
  constexpr bool kUseDecoupledFp4 = kFp4Gather<Cfg> && Cfg::kN == 8 && Cfg::kProducerRegs >= 40;
  if constexpr (kUseDecoupledFp4) {
    if (producer_is_tma_fp4<Cfg>(g)) {
      producer_loop_tma_fp4<Cfg>(g, map0, map1, smem, bars, tid);
      return;
    }
  }
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  if constexpr (kCanSfBulk) {
    const bool a_is_tma = a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, kGated));
    const bool sf_bulk =
        a_is_tma && a_sf_bulk_ok(g.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN, Cfg::kK64);
    if (sf_bulk) {
      if constexpr (kFp4Gather<Cfg> && !kUseDecoupledFp4) {
        if (g.b.tiled == 2) {
          producer_loop_mode<Cfg, ProdMode::kTmaSfFp4>(g, map0, map1, smem, bars, tid);
          return;
        }
      }
      if constexpr (!epi_gemm2(Cfg::kEpi)) {
        if (g.b.tiled != 2) {
          producer_loop_mode<Cfg, ProdMode::kTmaSfFlat>(g, map0, map1, smem, bars, tid);
          return;
        }
      }
    }
  }
  producer_loop_mode<Cfg, ProdMode::kFallback>(g, map0, map1, smem, bars, tid);
}

// ---------------------------------------------------------------------------------------------
// Consumer
// ---------------------------------------------------------------------------------------------
template <class Cfg>
__device__ __forceinline__ void consumer_loop_std(const GemmArgs& g, uint32_t smem,
                                                  const Bars& bars, int wg, int warp, int lane) {
  using P = SmemPlan<Cfg>;
  using Epi = Epilogue<EpiCfg<Cfg>>;
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kN = Cfg::kN;
  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr bool kF16 = Cfg::kF16;
  using Mma = ptx::WgmmaRS<kN, kF16>;

  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  const bool sf_bulk =
      kCanSfBulk && a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, epi_gated(Cfg::kEpi))) &&
      a_sf_bulk_ok(g.a, Cfg::kAFmt, epi_gated(Cfg::kEpi), Cfg::kCtaM, Cfg::kN, Cfg::kK64);
  AFragRows fr[kM64];
#pragma unroll
  for (int mi = 0; mi < kM64; ++mi) {
    fr[mi] = a_frag_init<Cfg>(g.a.pair, g.a.pair_g, wg * kM64 + mi, warp, lane, sf_bulk);
  }
  const uint32_t selq = sel_q(lane & 3);
  const uint32_t staging = smem + uint32_t(P::kStagingOff);
  ptx::pdl_wait();
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;

  // Dispatch fence.proxy.async at compile time outside the K-loop so the inner loop has no
  // runtime branch around the fence while the previous stage's final wgmma is in flight.
  // GEMM2 (always TMA bulk) instantiates only the skip-fence loop; GEMM1 skips the consumer
  // fence for TMA bulk (tiled == 1) and producer-fenced FP4 gather (kFp4Gather && tiled == 2),
  // and keeps the consumer fence for cp.async gather (tiled == 0, 3).
  constexpr bool kAlwaysSkipProxyFence = epi_gemm2(Cfg::kEpi) && !Cfg::kRaw && !Cfg::kQ8;
  const bool need_b_proxy_fence =
      !kAlwaysSkipProxyFence && (g.b.tiled != 1) && !(kFp4Gather<Cfg> && g.b.tiled == 2);
  float acc[Cfg::kAccPerThread];
  uint32_t areg[2][kM64][4];
  int it = 0;
  if constexpr (Cfg::kK256) {
    static_assert(!P::kN2 && kF16 && sf_kind(kF) == SfKind::kE4M3,
                  "kK256 consumer requires kN1 FP16 NVFP4");
    const int k_full = k_tiles >> 1;
    const bool k_odd = (k_tiles & 1) != 0;
    const int k_stages = (k_tiles + 1) / 2;
    const SkPlan plan = make_sk_plan<Cfg::kN, 256>(total, k_stages, g.sk, !k_odd);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k_stages, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      const uint32_t sf_sub = a_sf_sub<Cfg>(g.a, sf_bulk, ti.m0);
#pragma unroll
      for (int i = 0; i < Cfg::kAccPerThread; ++i) acc[i] = 0.f;
      ptx::fence_operands(acc);
      const int k_full_end = task.kt_end <= k_full ? task.kt_end : k_full;
      const bool run_odd = k_odd && (task.kt_end > k_full);
      const uint32_t is_lane0 = uint32_t(lane == 0);
      auto run_k256_loop = [&](auto skip_fence_c) {
        constexpr bool kSkipProxyFence = decltype(skip_fence_c)::value;
        uint32_t prev_arr = 0u;
#pragma unroll 1
        for (int kt2 = task.kt_start; kt2 < k_full_end; ++kt2, ++it) {
          const int s_stage = it % Cfg::kStages;
          const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
          const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
          ptx::mbar_wait(bars.full + 8u * s_stage, ph);
          if constexpr (!kSkipProxyFence) ptx::fence_proxy_async_smem();
          const uint32_t b_st = st + uint32_t(P::kBOff);
          const uint32_t prev_empty =
              bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages);

          uint32_t sf[kM64][4];
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            a_load_sf<Cfg>(st, fr[mi], sf[mi], sf_bulk, 0, sf_sub);
          }

          constexpr bool kK256Recomp = (Cfg::kCtaM == 512);
          constexpr int kK256ChBuf = kK256Recomp ? 1 : 2;
          uint4 ch[kK256ChBuf][kM64][2];
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            a_load_chunk<kK256Recomp, true>(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
          }
          uint32_t b_lo0 = ptx::b_desc_lo<kN>(b_st, 0);
          uint32_t b_lo1 = ptx::b_desc_lo<kN>(b_st, 1);

          static_for<0, 16>([&](auto step) {
            constexpr int s = decltype(step)::value;
            constexpr int sl = s & 7;
            if constexpr (s == 8) {
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                a_load_sf<Cfg>(st, fr[mi], sf[mi], sf_bulk, 1, sf_sub);
              }
              const uint32_t b_hi = b_st + uint32_t(P::kBHalfBytes);
              b_lo0 = ptx::b_desc_lo<kN>(b_hi, 0);
              b_lo1 = ptx::b_desc_lo<kN>(b_hi, 1);
            }
            if constexpr (kK256ChBuf == 2 && (s & 1) == 0 && s < 14) {
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                a_load_chunk<false, true>(st, fr[mi], (s >> 1) + 1, ch[((s >> 1) + 1) & 1][mi][0],
                                          ch[((s >> 1) + 1) & 1][mi][1]);
              }
            } else if constexpr (kK256ChBuf == 1 && (s & 1) == 0 && s > 0) {
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                a_load_chunk<true, true>(st, fr[mi], s >> 1, ch[0][mi][0], ch[0][mi][1]);
              }
            }
            constexpr int cbuf = kK256ChBuf == 1 ? 0 : ((s >> 1) & 1);
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              const uint32_t p = p_from_rows(ch[cbuf][mi][0], ch[cbuf][mi][1], (s & 1) * 2, selq);
              dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], sl)), areg[s & 1][mi]);
            }
            const uint64_t desc =
                ptx::make_b_desc_from_lo((sl < 4 ? b_lo0 : b_lo1) + uint32_t((sl & 3) * 2));
            ptx::wgmma_fence();
            static_for<0, kM64>([&](auto mi_c) {
              constexpr int mi = decltype(mi_c)::value;
              Mma::template run<mi*(kN / 2)>(acc, areg[s & 1][mi], desc);
            });
            ptx::wgmma_commit();
            ptx::wgmma_wait<1>();
            if constexpr (s == 0) {
              ptx::mbar_arrive_if(prev_empty, prev_arr);
            }
          });
          prev_arr = is_lane0;
        }
        ptx::wgmma_wait<0>();
      };
      if (k_full_end > task.kt_start) {
        if constexpr (kAlwaysSkipProxyFence) {
          run_k256_loop(std::true_type{});
        } else if (!need_b_proxy_fence) {
          run_k256_loop(std::true_type{});
        } else {
          run_k256_loop(std::false_type{});
        }
        __syncwarp();
        if (lane == 0) {
          ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
        }
      }
      if (run_odd) {
        const int s_stage = it % Cfg::kStages;
        const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
        const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
        ptx::mbar_wait(bars.full + 8u * s_stage, ph);
        if constexpr (!kAlwaysSkipProxyFence) {
          if (need_b_proxy_fence) ptx::fence_proxy_async_smem();
        }
        const uint32_t b_st = st + uint32_t(P::kBOff);

        uint32_t sf[kM64][4];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) a_load_sf<Cfg>(st, fr[mi], sf[mi], sf_bulk, 0, sf_sub);

        uint4 ch[2][kM64][2];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) a_load_chunk(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
        const uint64_t b_d0 = ptx::b_desc<kN>(b_st, 0);
        const uint64_t b_d1 = ptx::b_desc<kN>(b_st, 4);

        static_for<0, 8>([&](auto step) {
          constexpr int s = decltype(step)::value;
          if constexpr ((s & 1) == 0 && s < 6) {
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              a_load_chunk(st, fr[mi], (s >> 1) + 1, ch[((s >> 1) + 1) & 1][mi][0],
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
            Mma::template run<mi*(kN / 2)>(acc, areg[s & 1][mi], desc);
          });
          ptx::wgmma_commit();
          ptx::wgmma_wait<1>();
        });
        ++it;
        ptx::wgmma_wait<0>();
        __syncwarp();
        if (lane == 0) {
          ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
        }
      }
      ptx::fence_operands(acc);
      if (sk_reduce_consumers<Cfg>(g, plan, task, total, k_stages, ti.n_valid, acc, smem, wg, warp,
                                   lane)) {
        Epi::apply(acc, g, ti.e, ti.m0, ti.t, ti.n0, ti.n_valid, wg, warp, lane, staging);
      }
      // Re-converge warps after per-lane epilogue branches so ptxas keeps outer tile-loop stage
      // state (`it`, `smem`, `st`, `b_lo`) in uniform registers (UR) instead of R2UR per wgmma.
      __syncwarp();
    }
  } else if constexpr (Cfg::kK64) {
    static_assert(!P::kN2 && kF16 && sf_kind(kF) == SfKind::kE4M3,
                  "kK64 consumer requires kN1 FP16 NVFP4");
    const int k64_tiles = (g.a.k + 63) / 64;
    const SkPlan plan = make_sk_plan<Cfg::kN, 64>(total, k64_tiles, g.sk, true);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k64_tiles, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      const uint32_t sf_sub = a_sf_sub<Cfg>(g.a, sf_bulk, ti.m0);
#pragma unroll
      for (int i = 0; i < Cfg::kAccPerThread; ++i) acc[i] = 0.f;
      ptx::fence_operands(acc);
      const uint32_t is_lane0 = uint32_t(lane == 0);
      auto run_k64_loop = [&](auto skip_fence_c) {
        constexpr bool kSkipProxyFence = decltype(skip_fence_c)::value;
        uint32_t prev_arr = 0u;
#pragma unroll 1
        for (int k_rem = task.kt_end - task.kt_start; k_rem > 0; --k_rem, ++it) {
          const int s_stage = it % Cfg::kStages;
          const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
          const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
          ptx::mbar_wait(bars.full + 8u * s_stage, ph);
          if constexpr (!kSkipProxyFence) {
            if constexpr (Cfg::kCtaM == 512 && Cfg::kN >= 64) {
              if (need_b_proxy_fence) ptx::fence_proxy_async_smem();
            } else {
              ptx::fence_proxy_async_smem();
            }
          }
          const uint32_t b_st = st + uint32_t(P::kBOff);
          const uint32_t prev_empty =
              bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages);
          const uint32_t b_lo0 = ptx::b_desc_lo<kN>(b_st, 0);

          constexpr bool kSlimK64 = (Cfg::kCtaM == 512 && Cfg::kN >= 40);
          if constexpr (kSlimK64) {
            // Rolled 2-chunk loop (2 k16 steps/iter, full LDS.128, per-chunk u16 scales) keeps
            // 112-reg 4-WG CTA_M == 512 N >= 40 K=64 consumers free of spills and ptxas C7512.
            const uint32_t sf_off = sf_bulk ? sf_sub : 0u;
#pragma unroll 1
            for (int g2 = 0; g2 < 2; ++g2) {
              uint32_t p_odd[kM64];
              uint32_t sf_g2[kM64];
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                uint32_t b0 = fr[mi].c0, b1 = fr[mi].c1;
                asm volatile("" : "+r"(b0), "+r"(b1));
                const uint4 c0 = ptx::lds128(st + a_chunk_offset_from_base_rb<32>(b0, g2));
                const uint4 c1 = ptx::lds128(st + a_chunk_offset_from_base_rb<32>(b1, g2));
                const uint32_t s_off = sf_off + uint32_t(g2 * 2);
                const uint32_t su = ptx::lds_u16(st + fr[mi].sf0 + s_off);
                const uint32_t sv = ptx::lds_u16(st + fr[mi].sf1 + s_off);
                sf_g2[mi] = ptx::prmt(su, sv, 0x5140u);
                const uint32_t p0 = p_from_rows(c0, c1, 0, selq);
                p_odd[mi] = p_from_rows(c0, c1, 2, selq);
                dq_nvfp4_bytes<0>(p0, uint16_t(sf_g2[mi] & 0xFFFFu), areg[0][mi]);
              }
              const uint32_t desc0_lo = b_lo0 + uint32_t(g2 * 4);
              const uint64_t desc0 = ptx::make_b_desc_from_lo(desc0_lo);
              ptx::wgmma_fence();
              static_for<0, kM64>([&](auto mi_c) {
                constexpr int mi = decltype(mi_c)::value;
                Mma::template run<mi*(kN / 2)>(acc, areg[0][mi], desc0);
              });
              ptx::wgmma_commit();
              ptx::wgmma_wait<1>();
              if (g2 == 0) {
                ptx::mbar_arrive_if(prev_empty, prev_arr);
              }
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                dq_nvfp4_bytes<0>(p_odd[mi], uint16_t(sf_g2[mi] >> 16), areg[1][mi]);
              }
              const uint64_t desc1 = ptx::make_b_desc_from_lo(desc0_lo + 2u);
              ptx::wgmma_fence();
              static_for<0, kM64>([&](auto mi_c) {
                constexpr int mi = decltype(mi_c)::value;
                Mma::template run<mi*(kN / 2)>(acc, areg[1][mi], desc1);
              });
              ptx::wgmma_commit();
              ptx::wgmma_wait<1>();
            }
          } else {
            uint32_t sf[kM64][2];
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              a_load_sf_k64<Cfg>(st, fr[mi], sf[mi], sf_bulk, sf_sub);
            }
            constexpr bool kRecomp64 = (Cfg::kCtaM == 512 && Cfg::kN >= 24);
            constexpr int kChBuf64 = kRecomp64 ? 1 : 2;
            uint4 ch[kChBuf64][kM64][2];
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              a_load_chunk_rb<kRecomp64, 32>(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
            }

            static_for<0, 4>([&](auto step) {
              constexpr int s = decltype(step)::value;
              if constexpr (kChBuf64 == 2 && s == 0) {
#pragma unroll
                for (int mi = 0; mi < kM64; ++mi) {
                  a_load_chunk_rb<false, 32>(st, fr[mi], 1, ch[1][mi][0], ch[1][mi][1]);
                }
              } else if constexpr (kChBuf64 == 1 && s == 2) {
#pragma unroll
                for (int mi = 0; mi < kM64; ++mi) {
                  a_load_chunk_rb<true, 32>(st, fr[mi], 1, ch[0][mi][0], ch[0][mi][1]);
                }
              }
              constexpr int cbuf = (kChBuf64 == 1) ? 0 : (s >> 1);
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                const uint32_t p = p_from_rows(ch[cbuf][mi][0], ch[cbuf][mi][1], (s & 1) * 2, selq);
                const uint16_t sf16 = uint16_t((sf[mi][s >> 1] >> (16 * (s & 1))) & 0xFFFFu);
                dq_nvfp4_bytes<0>(p, sf16, areg[s & 1][mi]);
              }
              const uint64_t desc = ptx::make_b_desc_from_lo(b_lo0 + uint32_t(s * 2));
              ptx::wgmma_fence();
              static_for<0, kM64>([&](auto mi_c) {
                constexpr int mi = decltype(mi_c)::value;
                Mma::template run<mi*(kN / 2)>(acc, areg[s & 1][mi], desc);
              });
              ptx::wgmma_commit();
              ptx::wgmma_wait<1>();
              if constexpr (s == 0) {
                ptx::mbar_arrive_if(prev_empty, prev_arr);
              }
            });
          }
          prev_arr = is_lane0;
        }
      };
      if constexpr (kAlwaysSkipProxyFence) {
        run_k64_loop(std::true_type{});
      } else if constexpr (Cfg::kCtaM == 512 && Cfg::kN >= 64) {
        run_k64_loop(std::false_type{});
      } else if (!need_b_proxy_fence) {
        run_k64_loop(std::true_type{});
      } else {
        run_k64_loop(std::false_type{});
      }
      ptx::wgmma_wait<0>();
      ptx::fence_operands(acc);
      __syncwarp();
      if (lane == 0) {
        ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
      }
      if (sk_reduce_consumers<Cfg>(g, plan, task, total, k64_tiles, ti.n_valid, acc, smem, wg, warp,
                                   lane)) {
        Epi::apply(acc, g, ti.e, ti.m0, ti.t, ti.n0, ti.n_valid, wg, warp, lane, staging);
      }
      __syncwarp();
    }
  } else {
    const SkPlan plan = make_sk_plan<Cfg::kN, 128>(total, k_tiles, g.sk, true);
    int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;
    SkTask task;
#pragma unroll 1
    while (sk_pop_task(plan, k_tiles, dp_tile, sk_cur, task)) {
      const TileInfo ti = tile_info<Cfg>(g, task.tile, m_tiles);
      const uint32_t sf_sub = a_sf_sub<Cfg>(g.a, sf_bulk, ti.m0);
#pragma unroll
      for (int i = 0; i < Cfg::kAccPerThread; ++i) acc[i] = 0.f;
      ptx::fence_operands(acc);
      const uint32_t is_lane0 = uint32_t(lane == 0);
      auto run_k128_loop = [&](auto skip_fence_c) {
        constexpr bool kSkipProxyFence = decltype(skip_fence_c)::value;
        uint32_t prev_arr = 0u;
#pragma unroll 1
        for (int k_rem = task.kt_end - task.kt_start; k_rem > 0; --k_rem, ++it) {
          const int s_stage = it % Cfg::kStages;
          const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
          const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
          ptx::mbar_wait(bars.full + 8u * s_stage, ph);
          if constexpr (P::kN2) ptx::mbar_wait(bars.full2 + 8u * s_stage, ph);
          if constexpr (!kSkipProxyFence) {
            if constexpr (Cfg::kCtaM == 512 && Cfg::kN >= 64) {
              if (need_b_proxy_fence) ptx::fence_proxy_async_smem();
            } else {
              ptx::fence_proxy_async_smem();
            }
          }
          const uint32_t b_st = st + uint32_t(P::kBOff);
          const uint32_t prev_empty =
              bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages);

          // Code words of this stage: (n2) 2 x LDS.128 per m64 block; native: 16-byte chunks of
          // rows g / g + 8, double buffered over chunk pairs unless register budget requires single
          // buffering or a rolled 4-chunk (2 steps/iter) loop (4-WG CTA_M == 512 N >= 40).
          constexpr bool kSlimChunk = !P::kN2 && (Cfg::kCtaM == 512 && Cfg::kN >= 40);
          [[maybe_unused]] constexpr int kChBuf =
              (kM64 >= 4 || (Cfg::kCtaM == 512 && Cfg::kN >= 24)) ? 1 : 2;
          [[maybe_unused]] constexpr bool kRecomp = (Cfg::kCtaM == 512 && Cfg::kN >= 24);

          const uint32_t b_lo0 = ptx::b_desc_lo<kN>(b_st, 0);
          const uint32_t b_lo1 = ptx::b_desc_lo<kN>(b_st, 1);

          if constexpr (kSlimChunk) {
            // Rolled 4-iteration chunk loop (each iteration runs 2 k16 steps with full LDS.128 code
            // loads and 2-deep areg[0]/areg[1] wgmma_wait<1> overlap) so ptxas never hoists
            // multi-step swizzle addresses or scale loads across the 112-reg consumer budget.
#pragma unroll 1
            for (int g2 = 0; g2 < 4; ++g2) {
              uint32_t p_odd[kM64];
              uint32_t sf_g2[kM64];
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                const uint4 c0 = ptx::lds128(st + a_chunk_offset_from_base<false>(fr[mi].c0, g2));
                const uint4 c1 = ptx::lds128(st + a_chunk_offset_from_base<false>(fr[mi].c1, g2));
                sf_g2[mi] = a_load_sf_chunk<Cfg>(st, fr[mi], sf_bulk, g2);
                const uint32_t p0 = p_from_rows(c0, c1, 0, selq);
                p_odd[mi] = p_from_rows(c0, c1, 2, selq);
                if constexpr (kF16 && sf_kind(kF) == SfKind::kE4M3) {
                  dq_nvfp4_bytes<0>(p0, uint16_t(sf_g2[mi]), areg[0][mi]);
                } else {
                  dq_step<kF, kF16, 0>(w8_from_bytes(p0), sf_g2[mi] & 0xFFFFu, areg[0][mi]);
                }
              }
              const uint32_t desc0_lo = (g2 < 2 ? b_lo0 : b_lo1) + uint32_t((g2 & 1) * 4);
              const uint64_t desc0 = ptx::make_b_desc_from_lo(desc0_lo);
              ptx::wgmma_fence();
              static_for<0, kM64>([&](auto mi_c) {
                constexpr int mi = decltype(mi_c)::value;
                Mma::template run<mi*(kN / 2)>(acc, areg[0][mi], desc0);
              });
              ptx::wgmma_commit();
              ptx::wgmma_wait<1>();
              if (g2 == 0) {
                ptx::mbar_arrive_if(prev_empty, prev_arr);
              }

#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                const uint32_t sf1 =
                    sf_kind(kF) == SfKind::kUE8M0 ? (sf_g2[mi] & 0xFFFFu) : (sf_g2[mi] >> 16);
                if constexpr (kF16 && sf_kind(kF) == SfKind::kE4M3) {
                  dq_nvfp4_bytes<0>(p_odd[mi], uint16_t(sf1), areg[1][mi]);
                } else {
                  dq_step<kF, kF16, 0>(w8_from_bytes(p_odd[mi]), sf1, areg[1][mi]);
                }
              }
              const uint64_t desc1 = ptx::make_b_desc_from_lo(desc0_lo + 2u);
              ptx::wgmma_fence();
              static_for<0, kM64>([&](auto mi_c) {
                constexpr int mi = decltype(mi_c)::value;
                Mma::template run<mi*(kN / 2)>(acc, areg[1][mi], desc1);
              });
              ptx::wgmma_commit();
              ptx::wgmma_wait<1>();
            }
          } else {
            uint32_t sf[kM64][4];
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi)
              a_load_sf<Cfg>(st, fr[mi], sf[mi], sf_bulk, 0, sf_sub);

            [[maybe_unused]] uint4 cw[kM64][2];
            uint4 ch[kChBuf][kM64][2];
            if constexpr (P::kN2) {
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                cw[mi][0] = ptx::lds128(st + fr[mi].c0);
                cw[mi][1] = ptx::lds128(st + fr[mi].c1);
              }
            } else {
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                a_load_chunk<kRecomp>(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
              }
            }

            static_for<0, 8>([&](auto step) {
              constexpr int s = decltype(step)::value;
              if constexpr (!P::kN2 && kChBuf == 2 && (s & 1) == 0 && s < 6) {
#pragma unroll
                for (int mi = 0; mi < kM64; ++mi) {
                  a_load_chunk<kRecomp>(st, fr[mi], (s >> 1) + 1, ch[((s >> 1) + 1) & 1][mi][0],
                                        ch[((s >> 1) + 1) & 1][mi][1]);
                }
              } else if constexpr (!P::kN2 && kChBuf == 1 && (s & 1) == 0 && s > 0) {
#pragma unroll
                for (int mi = 0; mi < kM64; ++mi) {
                  a_load_chunk<kRecomp>(st, fr[mi], s >> 1, ch[0][mi][0], ch[0][mi][1]);
                }
              }
              [[maybe_unused]] constexpr int cbuf = kChBuf == 1 ? 0 : ((s >> 1) & 1);
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                if constexpr (!P::kN2 && kF16 && sf_kind(kF) == SfKind::kE4M3) {
                  const uint32_t p =
                      p_from_rows(ch[cbuf][mi][0], ch[cbuf][mi][1], (s & 1) * 2, selq);
                  dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[s & 1][mi]);
                } else {
                  uint32_t w8;
                  if constexpr (P::kN2) {
                    w8 = u4_word(cw[mi][s >> 2], s & 3);
                  } else {
                    w8 = w8_from_rows(ch[cbuf][mi][0], ch[cbuf][mi][1], (s & 1) * 2, selq);
                  }
                  dq_step<kF, kF16, 0>(w8, sf_pair<kF>(sf[mi], s), areg[s & 1][mi]);
                }
              }
              const uint64_t desc =
                  ptx::make_b_desc_from_lo((s < 4 ? b_lo0 : b_lo1) + uint32_t((s & 3) * 2));
              ptx::wgmma_fence();
              static_for<0, kM64>([&](auto mi_c) {
                constexpr int mi = decltype(mi_c)::value;
                Mma::template run<mi*(kN / 2)>(acc, areg[s & 1][mi], desc);
              });
              ptx::wgmma_commit();
              ptx::wgmma_wait<1>();
              if constexpr (s == 0) {
                // The previous stage is free once the wait above retired its last wgmma; the wait
                // is .sync.aligned, so every lane of the warp is past its reads of that stage.
                ptx::mbar_arrive_if(prev_empty, prev_arr);
              }
            });
          }
          prev_arr = is_lane0;
        }
      };
      if constexpr (kAlwaysSkipProxyFence) {
        run_k128_loop(std::true_type{});
      } else if constexpr (Cfg::kCtaM == 512 && Cfg::kN >= 64) {
        // Keep single K-loop instance for 96-reg 512x64 G1 to avoid ptxas C7512 serialization.
        run_k128_loop(std::false_type{});
      } else if (!need_b_proxy_fence) {
        run_k128_loop(std::true_type{});
      } else {
        run_k128_loop(std::false_type{});
      }
      ptx::wgmma_wait<0>();
      ptx::fence_operands(acc);
      __syncwarp();
      if (lane == 0) {
        ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
      }
      if (sk_reduce_consumers<Cfg>(g, plan, task, total, k_tiles, ti.n_valid, acc, smem, wg, warp,
                                   lane)) {
        Epi::apply(acc, g, ti.e, ti.m0, ti.t, ti.n0, ti.n_valid, wg, warp, lane, staging);
      }
      // Re-converge warps after per-lane epilogue branches so ptxas keeps outer tile-loop stage
      // state (`it`, `smem`, `st`, `b_lo`) in uniform registers (UR) instead of R2UR per wgmma.
      __syncwarp();
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Raw-code consumer (Cfg::kRaw)
// ---------------------------------------------------------------------------------------------
// Per k16 step: A = the FP4 codes of the weights placed into FP16 (no scale), B = the FP4 codes of
// the tokens as FP16 (prep), wgmma with scale-d 0 gives the independent partial P of the step, and
//   acc[row, token] += P[row, token] * (sw[row, step] * sa[token, step])      (FFMA, FP32)
// with sw / sa the E4M3 scale bytes of the weight row and the token, widened to FP32. The
// accumulators carry value * 2^-28 (EpiCfg::kAccScale). The A operand of step s + 1 and the scale
// decode of step s are prepared while the wgmma of step s runs; wait_group 0 retires every step, so
// a stage is released at the end of its K tile.
template <class Cfg>
__device__ __forceinline__ void consumer_loop_raw(const GemmArgs& g, uint32_t smem,
                                                  const Bars& bars, int wg, int warp, int lane) {
  using P = SmemPlan<Cfg>;
  using Epi = Epilogue<EpiCfg<Cfg>>;
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kN = Cfg::kN;
  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr int kAcc = Cfg::kAccPerThread;
  using Mma = ptx::WgmmaRS<kN, true>;
  static_assert(Cfg::kRaw && sf_kind(kF) == SfKind::kE4M3, "raw consumer: NVFP4 weights");

  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  const bool sf_bulk =
      kCanSfBulk && a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, epi_gated(Cfg::kEpi))) &&
      a_sf_bulk_ok(g.a, Cfg::kAFmt, epi_gated(Cfg::kEpi), Cfg::kCtaM, Cfg::kN, Cfg::kK64);
  AFragRows fr[kM64];
#pragma unroll
  for (int mi = 0; mi < kM64; ++mi) {
    fr[mi] = a_frag_init<Cfg>(g.a.pair, g.a.pair_g, wg * kM64 + mi, warp, lane, sf_bulk);
  }
  const uint32_t selq = sel_q(lane & 3);
  const uint32_t staging = smem + uint32_t(P::kStagingOff);
  const uint32_t sa_lane = uint32_t(P::kSaOff + (lane & 3) * (kN / 4));
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;

  float acc[kAcc];
  float part[kAcc];
  uint32_t areg[2][kM64][4];
#pragma unroll
  for (int i = 0; i < kAcc; ++i) part[i] = 0.f;
  ptx::fence_operands(part);
  int it = 0;
#pragma unroll 1
  for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
    const TileInfo ti = tile_info<Cfg>(g, tile, m_tiles);
#pragma unroll
    for (int i = 0; i < kAcc; ++i) acc[i] = 0.f;
    ptx::fence_operands(acc);
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt, ++it) {
      const int s_stage = it % Cfg::kStages;
      const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
      const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
      ptx::mbar_wait(bars.full + 8u * s_stage, ph);
      if constexpr (P::kN2) ptx::mbar_wait(bars.full2 + 8u * s_stage, ph);
      ptx::fence_proxy_async_smem();
      const uint32_t b_st = st + uint32_t(P::kBOff);

      uint32_t sf[kM64][4];
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) a_load_sf<Cfg>(st, fr[mi], sf[mi], sf_bulk);

      uint4 cw[kM64][2];
      uint4 ch[2][kM64][2];
      if constexpr (P::kN2) {
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
          cw[mi][0] = ptx::lds128(st + fr[mi].c0);
          cw[mi][1] = ptx::lds128(st + fr[mi].c1);
        }
      } else {
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) a_load_chunk(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
      }

      // A registers of step S (raw codes of the 8 nibbles of this thread).
      auto make_a = [&](auto step) {
        constexpr int S = decltype(step)::value;
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
          uint32_t w8;
          if constexpr (P::kN2) {
            w8 = u4_word(cw[mi][S >> 2], S & 3);
          } else {
            w8 = w8_from_rows(ch[(S >> 1) & 1][mi][0], ch[(S >> 1) & 1][mi][1], (S & 1) * 2, selq);
          }
          dq_raw(w8, areg[S & 1][mi]);
        }
      };

      static_for<0, 8>([&](auto step) {
        constexpr int s = decltype(step)::value;
        if constexpr (s == 0) make_a(step);
        if constexpr (!P::kN2 && (s & 1) == 0 && s < 6) {
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            a_load_chunk(st, fr[mi], (s >> 1) + 1, ch[((s >> 1) + 1) & 1][mi][0],
                         ch[((s >> 1) + 1) & 1][mi][1]);
          }
        }
        const uint64_t desc = ptx::b_desc<kN>(b_st, s);
        ptx::wgmma_fence();
        Mma::template run<0, kAcc, 0>(part, areg[s & 1][0], desc);
        if constexpr (kM64 == 2) {
          Mma::template run<kN / 2, kAcc, 0>(part, areg[s & 1][kM64 - 1], desc);
        }
        ptx::wgmma_commit();
        if constexpr (s < 7) make_a(std::integral_constant<int, s + 1>{});

        // Scales of the step, widened to FP32 while the wgmma runs.
        float sw[kM64][2];
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
          const uint32_t z = dq::cvt_e4m3x2_f16x2(sf_pair<kF>(sf[mi], s));
          sw[mi][0] = dq::f16_to_f32(z);
          sw[mi][1] = dq::f16_to_f32(z >> 16);
        }
        uint32_t saw[kN / 16];
        const uint32_t sa_addr = st + sa_lane + uint32_t(s * kN);
        if constexpr (kN == 16) {
          saw[0] = ptx::lds32(sa_addr);
        } else if constexpr (kN == 32) {
          const uint2 v = ptx::lds64(sa_addr);
          saw[0] = v.x;
          saw[1] = v.y;
        } else {
#pragma unroll
          for (int c = 0; c < kN / 64; ++c) {
            const uint4 v = ptx::lds128(sa_addr + uint32_t(16 * c));
            saw[4 * c + 0] = v.x;
            saw[4 * c + 1] = v.y;
            saw[4 * c + 2] = v.z;
            saw[4 * c + 3] = v.w;
          }
        }
        float sa[kN / 4];
#pragma unroll
        for (int w = 0; w < kN / 16; ++w) {
          float f[4];
          dq::e4m3x4_to_f32(saw[w], f);
#pragma unroll
          for (int c = 0; c < 4; ++c) sa[4 * w + c] = f[c];
        }

        ptx::wgmma_wait<0>();
        ptx::fence_operands(part);
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
#pragma unroll
          for (int i = 0; i < kN / 8; ++i) {
#pragma unroll
            for (int jr = 0; jr < 2; ++jr) {
#pragma unroll
              for (int jc = 0; jc < 2; ++jc) {
                const int o = mi * (kN / 2) + 4 * i + 2 * jr + jc;
                acc[o] = __fmaf_rn(part[o], __fmul_rn(sw[mi][jr], sa[2 * i + jc]), acc[o]);
              }
            }
          }
        }
      });
      // Every wgmma of this stage has retired (wait_group 0 per step) and its scales are in
      // registers; the wait is .sync.aligned but the shared reads are plain, so fence the warp.
      __syncwarp();
      if (lane == 0) ptx::mbar_arrive(bars.empty + 8u * s_stage);
    }
    Epi::apply(acc, g, ti.e, ti.m0, ti.t, ti.n0, ti.n_valid, wg, warp, lane, staging);
  }
}

// ---------------------------------------------------------------------------------------------
// Q8 consumer (Cfg::kQ8): MXFP4 or MXFP8 weights x {MXFP8, MXFP4} activations, FP8 wgmma m64nNk32
// ---------------------------------------------------------------------------------------------
// Per k32 step: A = the weight codes embedded into e4m3 as they are (E2M1 * 2^-6, no scale; FP8
// weights: their bytes), B =
// the activation e4m3 bytes of prep (MXFP8 unchanged, MXFP4 embedded the same way), wgmma with
// scale-d 0 gives the independent partial P of the step. With e_w, e_a the UE8M0 bytes of the
// weight row and the token and c = BSrc::q8_c the step contributes P * 2^(e_w + e_a + c - 254):
//   fast (every e_w in [17, 231] and every e_a of the K tile in [1, 254]; one warp vote per K
//   tile; FP8 weights with an e5m2 operand: e_w <= 217, above it t can pass FLT_MAX):
//     t = P * 2^(e_w - 127 + c); acc = fma(t, 2^(e_a - 127), acc)    (t exact: an e5m2 B can make
//     it subnormal, the module has no FTZ)
//   slow (any other byte in the warp): E = e_w + e_a + c - 254 is split into two normal powers of
//     two, 2^d1 for P and 2^d2 for the fma; acc is NaN for e_w or e_a == 255 (also for P == 0).
// The accumulators hold the values (EpiCfg::kAccScale 1). The wgmma issue code is outside every
// branch: the vote is taken by all 32 lanes before the first step of the K tile, and each branch
// below is uniform per warp and reconverges before the next wgmma of the warpgroup.
template <class Cfg>
__device__ __forceinline__ void consumer_loop_q8(const GemmArgs& g, uint32_t smem, const Bars& bars,
                                                 int wg, int warp, int lane) {
  using P = SmemPlan<Cfg>;
  using Epi = Epilogue<EpiCfg<Cfg>>;
  constexpr int kN = Cfg::kN;
  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr int kAcc = Cfg::kAccPerThread;
  constexpr int kTok = kN / 4;  // tokens (accumulator columns) per thread
  using Mma = ptx::WgmmaRS8<kN>;
  static_assert(Cfg::kQ8 && !P::kN2, "q8 consumer: UE8M0 weights on the native A path");
  constexpr bool kFp8W = afmt_fp8(Cfg::kAFmt);
#if defined(FP4_SM90_Q8_E5M2) || defined(FP4_SM90_Q8_W_E5M2)
  constexpr uint32_t kMaxEw = kFp8W ? 0xD9D9D9D9u : 0xE7E7E7E7u;  // e_w bytes of the fast path
#else
  constexpr uint32_t kMaxEw = 0xE7E7E7E7u;
#endif
  using AWord = std::conditional_t<kFp8W, uint2, uint32_t>;

  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  const bool sf_bulk =
      kCanSfBulk && a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, epi_gated(Cfg::kEpi))) &&
      a_sf_bulk_ok(g.a, Cfg::kAFmt, epi_gated(Cfg::kEpi), Cfg::kCtaM, Cfg::kN, Cfg::kK64);
  AFragRows fr[kM64];
#pragma unroll
  for (int mi = 0; mi < kM64; ++mi) {
    fr[mi] = a_frag_init<Cfg>(g.a.pair, g.a.pair_g, wg * kM64 + mi, warp, lane, sf_bulk);
  }
  const uint32_t staging = smem + uint32_t(P::kStagingOff);
  const uint32_t q4 = uint32_t(lane & 3) * 4u;
  // FP8 rows: the thread's 8 bytes of k32 step S sit in 16-byte chunk 2 S + q8c at byte q8b.
  const int q8c = (lane & 3) >> 1;
  const uint32_t q8b = uint32_t(lane & 1) * 8u;
  // u16 scales of this thread's tokens (kN / 4 per step, kN / 2 bytes), then its flag bytes.
  const uint32_t sa_lane = uint32_t(P::kSaOff + (lane & 3) * (kN / 2));
  const uint32_t fl_lane = uint32_t(P::kSaOff + 8 * kN + (lane & 3) * (kN / 4));
  const uint32_t cexp = uint32_t(g.b.q8_c) << 23;
  const int cbias = int(g.b.q8_c) - 254;
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;

  float acc[kAcc];
  float part[kAcc];
  uint32_t areg[2][kM64][4];
  AWord wv[kM64][2];  // raw weight words (rows g, g + 8) of the step being prepared
#pragma unroll
  for (int i = 0; i < kAcc; ++i) part[i] = 0.f;
  ptx::fence_operands(part);
  int it = 0;
#pragma unroll 1
  for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
    const TileInfo ti = tile_info<Cfg>(g, tile, m_tiles);
#pragma unroll
    for (int i = 0; i < kAcc; ++i) acc[i] = 0.f;
    ptx::fence_operands(acc);
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt, ++it) {
      const int s_stage = it % Cfg::kStages;
      const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
      const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
      ptx::mbar_wait(bars.full + 8u * s_stage, ph);
      ptx::fence_proxy_async_smem();
      const uint32_t b_st = st + uint32_t(P::kBOff);

      // UE8M0 weight scales of the four k32 steps (byte s) of rows g (uw) and g + 8 (vw).
      uint32_t uw[kM64], vw[kM64];
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) {
        uw[mi] = ptx::lds32(st + fr[mi].sf0);
        vw[mi] = ptx::lds32(st + fr[mi].sf1);
      }

      // One vote per K tile: any weight scale outside [17, kMaxEw] or any token flag (an activation
      // scale of 0 or 255 in one of the four steps) of any lane takes the whole warp to the slow
      // path for the four steps.
      uint32_t ext = 0;
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) {
        ext |= __vcmpltu4(uw[mi], 0x11111111u) | __vcmpgtu4(uw[mi], kMaxEw);
        ext |= __vcmpltu4(vw[mi], 0x11111111u) | __vcmpgtu4(vw[mi], kMaxEw);
      }
      if constexpr (kN == 16) {
        ext |= ptx::lds32(st + fl_lane);
      } else if constexpr (kN == 32) {
        const uint2 v = ptx::lds64(st + fl_lane);
        ext |= v.x | v.y;
      } else {
#pragma unroll
        for (int c = 0; c < kN / 64; ++c) {
          const uint4 v = ptx::lds128(st + fl_lane + uint32_t(16 * c));
          ext |= v.x | v.y | v.z | v.w;
        }
      }
      const bool slow = __any_sync(0xFFFFFFFFu, ext != 0u) != 0;

      auto load_w = [&](auto step) {
        constexpr int S = decltype(step)::value;
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
          if constexpr (kFp8W) {
            wv[mi][0] = ptx::lds64(st + a_chunk_offset(fr[mi], 0, 2 * S + q8c) + q8b);
            wv[mi][1] = ptx::lds64(st + a_chunk_offset(fr[mi], 1, 2 * S + q8c) + q8b);
          } else {
            wv[mi][0] = ptx::lds32(st + a_chunk_offset(fr[mi], 0, S) + q4);
            wv[mi][1] = ptx::lds32(st + a_chunk_offset(fr[mi], 1, S) + q4);
          }
        }
      };
      // A registers of one k32 step, a0 / a1: even K (8 q + 2 i; FP4 low nibbles) of rows g / g +
      // 8, a2 / a3: odd K (8 q + 2 i + 1; FP4 high nibbles).
      auto make_a = [&](auto step) {
        constexpr int S = decltype(step)::value;
#pragma unroll
        for (int mi = 0; mi < kM64; ++mi) {
          if constexpr (kFp8W) {
            areg[S & 1][mi][0] = ptx::prmt(wv[mi][0].x, wv[mi][0].y, 0x6420u);
            areg[S & 1][mi][1] = ptx::prmt(wv[mi][1].x, wv[mi][1].y, 0x6420u);
            areg[S & 1][mi][2] = ptx::prmt(wv[mi][0].x, wv[mi][0].y, 0x7531u);
            areg[S & 1][mi][3] = ptx::prmt(wv[mi][1].x, wv[mi][1].y, 0x7531u);
          } else {
            areg[S & 1][mi][0] = dq_raw8_lo(wv[mi][0]);
            areg[S & 1][mi][1] = dq_raw8_lo(wv[mi][1]);
            areg[S & 1][mi][2] = dq_raw8_hi(wv[mi][0]);
            areg[S & 1][mi][3] = dq_raw8_hi(wv[mi][1]);
          }
        }
      };

      load_w(std::integral_constant<int, 0>{});
      make_a(std::integral_constant<int, 0>{});
      static_for<0, 4>([&](auto step) {
        constexpr int s = decltype(step)::value;
        if constexpr (s < 3) load_w(std::integral_constant<int, s + 1>{});
        const uint64_t desc = ptx::b_desc<kN>(b_st, s);
        ptx::wgmma_fence();
        Mma::template run<0, kAcc, 0>(part, areg[s & 1][0], desc);
        if constexpr (kM64 == 2) {
          Mma::template run<kN / 2, kAcc, 0>(part, areg[s & 1][kM64 - 1], desc);
        }
        ptx::wgmma_commit();
        if constexpr (s < 3) make_a(std::integral_constant<int, s + 1>{});

        // u16 activation scales (e_a << 7) of this thread's tokens for the step, loaded while the
        // wgmma runs; word i holds the tokens of columns 2 i (low half) and 2 i + 1.
        uint32_t saw[kN / 8];
        const uint32_t sa_addr = st + sa_lane + uint32_t(s * kN * 2);
        if constexpr (kN == 16) {
          const uint2 v = ptx::lds64(sa_addr);
          saw[0] = v.x;
          saw[1] = v.y;
        } else {
#pragma unroll
          for (int c = 0; c < kN / 32; ++c) {
            const uint4 v = ptx::lds128(sa_addr + uint32_t(16 * c));
            saw[4 * c + 0] = v.x;
            saw[4 * c + 1] = v.y;
            saw[4 * c + 2] = v.z;
            saw[4 * c + 3] = v.w;
          }
        }

        ptx::wgmma_wait<0>();
        ptx::fence_operands(part);
        if (slow) {
          int ewc[kM64][2];
          bool wnan[kM64][2];
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            const int eu = int((uw[mi] >> (8 * s)) & 0xFFu), ev = int((vw[mi] >> (8 * s)) & 0xFFu);
            ewc[mi][0] = eu + cbias;
            ewc[mi][1] = ev + cbias;
            wnan[mi][0] = eu == 255;
            wnan[mi][1] = ev == 255;
          }
          int ea[kTok];
#pragma unroll
          for (int w = 0; w < kN / 8; ++w) {
            ea[2 * w] = int((saw[w] >> 7) & 0xFFu);
            ea[2 * w + 1] = int(saw[w] >> 23);
          }
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
#pragma unroll
            for (int i = 0; i < kN / 8; ++i) {
#pragma unroll
              for (int jr = 0; jr < 2; ++jr) {
#pragma unroll
                for (int jc = 0; jc < 2; ++jc) {
                  const int o = mi * (kN / 2) + 4 * i + 2 * jr + jc;
                  const int e = ewc[mi][jr] + ea[2 * i + jc];
                  const int d1 = min(max(e >> 1, -100), 100);
                  const int d2 = min(max(e - d1, -126), 127);
                  const float t = __fmul_rn(part[o], __uint_as_float(uint32_t(d1 + 127) << 23));
                  const float r = __fmaf_rn(t, __uint_as_float(uint32_t(d2 + 127) << 23), acc[o]);
                  acc[o] = (wnan[mi][jr] || ea[2 * i + jc] == 255) ? __int_as_float(0x7FC00000) : r;
                }
              }
            }
          }
        } else {
          float fw[kM64][2];
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            fw[mi][0] = __uint_as_float(((uw[mi] >> (8 * s)) & 0xFFu) * 0x800000u + cexp);
            fw[mi][1] = __uint_as_float(((vw[mi] >> (8 * s)) & 0xFFu) * 0x800000u + cexp);
          }
          float fa[kTok];
#pragma unroll
          for (int w = 0; w < kN / 8; ++w) {
            fa[2 * w] = __uint_as_float(saw[w] << 16);
            fa[2 * w + 1] = __uint_as_float(saw[w] & 0xFFFF0000u);
          }
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
#pragma unroll
            for (int i = 0; i < kN / 8; ++i) {
#pragma unroll
              for (int jr = 0; jr < 2; ++jr) {
#pragma unroll
                for (int jc = 0; jc < 2; ++jc) {
                  const int o = mi * (kN / 2) + 4 * i + 2 * jr + jc;
                  acc[o] = __fmaf_rn(__fmul_rn(part[o], fw[mi][jr]), fa[2 * i + jc], acc[o]);
                }
              }
            }
          }
        }
      });
      // Every wgmma of this stage has retired (wait_group 0 per step) and its scales are in
      // registers; the wait is .sync.aligned but the shared reads are plain, so fence the warp.
      __syncwarp();
      if (lane == 0) ptx::mbar_arrive(bars.empty + 8u * s_stage);
    }
    Epi::apply(acc, g, ti.e, ti.m0, ti.t, ti.n0, ti.n_valid, wg, warp, lane, staging);
  }
}

template <class Cfg>
__device__ __forceinline__ void consumer_loop(const GemmArgs& g, uint32_t smem, const Bars& bars,
                                              int wg, int warp, int lane) {
  ptx::pdl_wait();
  if constexpr (Cfg::kQ8) {
    consumer_loop_q8<Cfg>(g, smem, bars, wg, warp, lane);
  } else if constexpr (Cfg::kRaw) {
    consumer_loop_raw<Cfg>(g, smem, bars, wg, warp, lane);
  } else {
    consumer_loop_std<Cfg>(g, smem, bars, wg, warp, lane);
  }
  ptx::pdl_launch_dependents();
}

// ---------------------------------------------------------------------------------------------
// Non-warp-specialized 256-thread 2-CTA/SM loop (Cfg::kTwoCta == true).
// All 256 threads (2 consumer warp groups) execute wgmma and participate in cp.async B gather
// (128 regs/thread via __launch_bounds__(256, 2), zero setmaxnreg, kChBuf2 double buffering
// on GEMM2 / kM64 == 1, zero proxy fence on TMA b_bulk, and next-tile prologue overlapped with
// epilogue).
// ---------------------------------------------------------------------------------------------
template <class Cfg>
__device__ __forceinline__ void b_gather_moe_256(const BSrc& b, uint32_t dst, uint32_t off0,
                                                 uint32_t off1, int kt, int tid) {
  constexpr int kN = Cfg::kN;
  const int c = tid & 15, nb = tid >> 4;  // nb in [0, 15]
  const int k = kt * 128 + 8 * c;
  const bool k_ok = k < b.k;
  const uint32_t d0 = dst + uint32_t((c >> 3) * kN * 128 + nb * 128 + (((c & 7) ^ (nb & 7)) << 4));
  const uint8_t* const x_k = static_cast<const uint8_t*>(b.x) + (k_ok ? int64_t(k) * 2 : 0);
  if (nb < kN) {
    const bool ok = k_ok && (off0 != 0xFFFFFFFFu);
    const uint8_t* src = ok ? (x_k + off0) : x_k;
    ptx::cp_async_16(d0, src, ok ? 16u : 0u);
  }
  if constexpr (kN > 16) {
    if (nb + 16 < kN) {
      const bool ok = k_ok && (off1 != 0xFFFFFFFFu);
      const uint8_t* src = ok ? (x_k + off1) : x_k;
      ptx::cp_async_16(d0 + 2048u, src, ok ? 16u : 0u);
    }
  }
}

template <class Cfg>
__device__ __forceinline__ void b_gather_256(const BSrc& b, uint32_t dst, int n0, int kt, int tid) {
  constexpr int kN = Cfg::kN;
  const int c = tid & 15, nb = tid >> 4;
  const int k = kt * 128 + 8 * c;
  const bool k_ok = k < b.k;
  const uint32_t d0 = dst + uint32_t((c >> 3) * kN * 128 + nb * 128 + (((c & 7) ^ (nb & 7)) << 4));
  const uint8_t* x = static_cast<const uint8_t*>(b.x);
  if (nb < kN) {
    const int p = n0 + nb;
    const bool ok = k_ok && (p < b.tokens);
    const uint8_t* src = ok ? (x + (int64_t(p) * b.x_ld + k) * 2) : x;
    ptx::cp_async_16(d0, src, ok ? 16u : 0u);
  }
  if constexpr (kN > 16) {
    if (nb + 16 < kN) {
      const int p = n0 + nb + 16;
      const bool ok = k_ok && (p < b.tokens);
      const uint8_t* src = ok ? (x + (int64_t(p) * b.x_ld + k) * 2) : x;
      ptx::cp_async_16(d0 + 2048u, src, ok ? 16u : 0u);
    }
  }
}

enum class TwoCtaMode : uint8_t { kTmaBulk = 0, kTmaFlat = 1, kFallback = 2 };

template <class Cfg>
__device__ __forceinline__ TwoCtaMode two_cta_mode(const GemmArgs& g) {
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  if constexpr (kCanSfBulk) {
    if (a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, kGated)) &&
        a_sf_bulk_ok(g.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN)) {
      if (g.b.tiled == 1) return TwoCtaMode::kTmaBulk;
      if constexpr (!epi_gemm2(Cfg::kEpi)) {
        if (g.b.tiled == 3) return TwoCtaMode::kTmaFlat;
      }
    }
  }
  return TwoCtaMode::kFallback;
}

template <class Cfg>
__device__ __forceinline__ uint32_t two_cta_full_count(const GemmArgs& g) {
  const TwoCtaMode mode = two_cta_mode<Cfg>(g);
  if (mode == TwoCtaMode::kTmaBulk) return 1u;
  if (mode == TwoCtaMode::kTmaFlat) return 1u + (Cfg::kN == 8 ? 128u : 256u);
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kCanSfBulk = (Cfg::kAPath == APath::kN1) && !Cfg::kQ8 && !Cfg::kRaw &&
                              (Cfg::kAFmt == AFmt::kNvfp4Swz128x4);
  const bool a_is_tma = a_code_load_is_tma(a_code_load(g.a, Cfg::kAFmt, kGated));
  const bool sf_bulk =
      kCanSfBulk && a_is_tma && a_sf_bulk_ok(g.a, Cfg::kAFmt, kGated, Cfg::kCtaM, Cfg::kN);
  const bool b_bulk = (g.b.tiled == 1);
  const bool b_fp4 = kFp4Gather<Cfg> && (g.b.tiled == 2);
  const bool need_cp = !a_is_tma || !sf_bulk || !b_bulk;
  const bool need_sts = (!sf_bulk && a_sf_load(g.a, Cfg::kAFmt) == ASfLoad::kBytes) || b_fp4;
  return 1u + (need_cp ? 256u : 0u) + (need_sts ? 256u : 0u);
}

template <class Cfg>
__device__ __forceinline__ void nonws_two_cta_fast(const GemmArgs& g, const CUtensorMap* map0,
                                                   const CUtensorMap* map1, uint32_t smem,
                                                   const Bars& bars, int tid, TwoCtaMode mode) {
  using P = SmemPlan<Cfg>;
  using Epi = Epilogue<EpiCfg<Cfg>>;
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kN = Cfg::kN;
  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kUseEmptyBar = (Cfg::kStages >= 4);
  constexpr int kPref = kUseEmptyBar ? (Cfg::kStages - 2) : (Cfg::kStages - 1);
  constexpr int kFlatThreads = (kN == 8) ? 128 : 256;
  static_assert(!Cfg::kK256 && !Cfg::kK64 && (Cfg::kCtaM == 128 || Cfg::kCtaM == 256),
                "non-WS 2-CTA loop targets K=128 with CTA_M in {128, 256}");
  static_assert(!P::kN2, "non-WS 2-CTA loop requires kAPath != kN2");
  using Mma = ptx::WgmmaRS<kN, true>;

  const int wg = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const bool is_warp0 = (wg == 0 && warp == 0);
  const bool is_flat = !epi_gemm2(Cfg::kEpi) && (mode == TwoCtaMode::kTmaFlat);
  const bool a_halves = kGated && (a_code_load(g.a, kF, kGated) == ACodeLoad::kTmaHalves);

  AFragRows fr[kM64];
#pragma unroll
  for (int mi = 0; mi < kM64; ++mi) {
    fr[mi] = a_frag_init<Cfg>(g.a.pair, g.a.pair_g, wg * kM64 + mi, warp, lane, true);
  }
  const uint32_t selq = sel_q(lane & 3);
  const uint32_t staging = smem + uint32_t(P::kStagingOff);
  // Thread-0-only 32B SMEM scratch past sk_flag_smem (bars.full2 + 0..7): holds tile-invariant
  // SF/B pointers and TMA coordinates so 0 extra registers stay live across the K-loop.
  const uint32_t t0_smem = bars.full2 + 8u;

  ptx::pdl_wait();
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int b_k_tiles = (g.b.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  if (is_warp0 && ptx::elect_one_sync()) {
    ptx::prefetch_tmap(map0);
    if constexpr (kGated) {
      if (a_halves) ptx::prefetch_tmap(map1);
    }
  }

  const uint32_t tx = uint32_t(ASmem<Cfg>::kCodeBytes) + a_sf_bulk_tx<Cfg>(g.a) +
                      (is_flat ? 0u : uint32_t(P::kBBytes));
  const SkPlan plan = make_sk_plan<Cfg::kN, 128>(total, k_tiles, g.sk, true);
  int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;

  auto prep_meta = [&](const TileInfo& ti, uint32_t& m_off0, uint32_t& m_off1) {
    if (is_warp0 && ptx::elect_one_sync()) {
      const int64_t row_blk_stride = int64_t((a_sf_cols(g.a, kF) + 3) / 4) * 512;
      const uint8_t* ebase = g.a.sf + int64_t(ti.e) * g.a.sf_expert_stride;
      const uint8_t* sf0 = nullptr;
      const uint8_t* sf1 = nullptr;
      if constexpr (ASmem<Cfg>::kSfHalfPair128) {
        if (g.a.pair == Pair::kUpGateHalves) {
          sf0 = ebase + int64_t((ti.m0 >> 1) >> 7) * row_blk_stride;
          sf1 = ebase + int64_t((g.a.half_rows + (ti.m0 >> 1)) >> 7) * row_blk_stride;
        } else {
          sf0 = ebase + int64_t(ti.m0 >> 7) * row_blk_stride;
        }
      } else if constexpr (Cfg::kCtaM == 256) {
        int b0 = ti.m0 >> 7;
        int b1 = b0 + 1;
        if constexpr (kGated) {
          if (g.a.pair == Pair::kUpGateHalves) {
            b0 = (ti.m0 >> 1) >> 7;
            b1 = (g.a.half_rows + (ti.m0 >> 1)) >> 7;
          }
        }
        sf0 = ebase + int64_t(b0) * row_blk_stride;
        sf1 = ebase + int64_t(b1) * row_blk_stride;
      } else {
        sf0 = ebase + int64_t(ti.m0 >> 7) * row_blk_stride;
      }
      const uint64_t p0 = reinterpret_cast<uint64_t>(sf0);
      const uint64_t p1 = reinterpret_cast<uint64_t>(sf1);
      ptx::sts64(t0_smem, uint32_t(p0), uint32_t(p0 >> 32));
      ptx::sts64(t0_smem + 8u, uint32_t(p1), uint32_t(p1 >> 32));
      if (!is_flat) {
        const uint64_t pb = reinterpret_cast<uint64_t>(
            static_cast<const uint8_t*>(g.b.x) + b_tile_byte(ti.t, b_k_tiles, 0, 0, kN, 0, 0));
        ptx::sts64(t0_smem + 16u, uint32_t(pb), uint32_t(pb >> 32));
      }
      const int a_m_coord = a_halves ? (ti.m0 >> 1) : ti.m0;
      ptx::sts64(t0_smem + 24u, uint32_t(a_m_coord), uint32_t(ti.e));
    }
    if constexpr (!epi_gemm2(Cfg::kEpi) && !Cfg::kRaw && !Cfg::kQ8) {
      m_off0 = m_off1 = 0xFFFFFFFFu;
      if (is_flat && (kFlatThreads == 256 || wg == 0)) {
        const uint32_t row_bytes = uint32_t(g.b.x_ld) * 2u;
        const int nb = tid >> 4;
        if (nb < ti.n_valid) {
          const int tok = __ldg(g.b.permuted_src + ti.n0 + nb) / g.b.top_k;
          if (tok >= 0) m_off0 = uint32_t(tok) * row_bytes;
        }
        if constexpr (kN > 16) {
          if (nb + 16 < ti.n_valid) {
            const int tok = __ldg(g.b.permuted_src + ti.n0 + nb + 16) / g.b.top_k;
            if (tok >= 0) m_off1 = uint32_t(tok) * row_bytes;
          }
        }
      }
    }
  };

  auto issue_tma_and_sf = [&](uint32_t st, uint32_t full, int kt) {
    const uint2 mc_e = ptx::lds64(t0_smem + 24u);
    const int a_m_coord = int(mc_e.x);
    const int e = int(mc_e.y);
    constexpr int kStep = ASmem<Cfg>::kRowBytes;
    const int k_byte = kt * kStep;
    if constexpr (kGated) {
      if (a_halves) {
        ptx::tma_3d(st, map0, k_byte, a_m_coord, e, full);
        ptx::tma_3d(st + uint32_t(Cfg::kCtaM / 2) * uint32_t(kStep), map1, k_byte, a_m_coord, e,
                    full);
      } else {
        ptx::tma_3d(st, map0, k_byte, a_m_coord, e, full);
      }
    } else {
      ptx::tma_3d(st, map0, k_byte, a_m_coord, e, full);
    }
    const int64_t sf_off = int64_t(kt) * 1024;
    const uint2 p0 = ptx::lds64(t0_smem);
    const uint8_t* sf0 = reinterpret_cast<const uint8_t*>(uint64_t(p0.x) | (uint64_t(p0.y) << 32));
    ptx::bulk_g2s(st + uint32_t(ASmem<Cfg>::kSfOff), sf0 + sf_off, 1024u, full);
    if constexpr (Cfg::kCtaM == 256) {
      const uint2 p1 = ptx::lds64(t0_smem + 8u);
      const uint8_t* sf1 =
          reinterpret_cast<const uint8_t*>(uint64_t(p1.x) | (uint64_t(p1.y) << 32));
      ptx::bulk_g2s(st + uint32_t(ASmem<Cfg>::kSfOff + 1024), sf1 + sf_off, 1024u, full);
    } else if constexpr (ASmem<Cfg>::kSfHalfPair128) {
      const uint2 p1 = ptx::lds64(t0_smem + 8u);
      const uint64_t u1 = uint64_t(p1.x) | (uint64_t(p1.y) << 32);
      if (u1 != 0u) {
        ptx::bulk_g2s(st + uint32_t(ASmem<Cfg>::kSfOff + 1024),
                      reinterpret_cast<const uint8_t*>(u1) + sf_off, 1024u, full);
      }
    }
  };

  auto issue_stage = [&](auto flat_c, int it_target, uint32_t m_off0, uint32_t m_off1, int kt) {
    constexpr bool kFlat = decltype(flat_c)::value;
    const int s = it_target % Cfg::kStages;
    [[maybe_unused]] const uint32_t ph_t = uint32_t(it_target / Cfg::kStages) & 1u;
    const uint32_t st = smem + uint32_t(s * P::kStageBytes);
    const uint32_t full = bars.full + 8u * s;
    [[maybe_unused]] const uint32_t empty = bars.empty + 8u * s;
    if constexpr (!kFlat) {
      if (is_warp0 && ptx::elect_one_sync()) {
        if constexpr (kUseEmptyBar) ptx::mbar_wait(empty, ph_t ^ 1u);
        ptx::mbar_arrive_expect_tx(full, tx);
        issue_tma_and_sf(st, full, kt);
        const uint2 pb = ptx::lds64(t0_smem + 16u);
        const uint8_t* b_base =
            reinterpret_cast<const uint8_t*>(uint64_t(pb.x) | (uint64_t(pb.y) << 32));
        ptx::bulk_g2s(st + uint32_t(P::kBOff), b_base + int64_t(kt) * int64_t(P::kBBytes),
                      uint32_t(P::kBBytes), full);
      }
    } else {
      if (kFlatThreads == 256 || wg == 0) {
        if constexpr (kUseEmptyBar) ptx::mbar_wait(empty, ph_t ^ 1u);
        if (is_warp0 && ptx::elect_one_sync()) {
          ptx::mbar_arrive_expect_tx(full, tx);
          issue_tma_and_sf(st, full, kt);
        }
        b_gather_moe_256<Cfg>(g.b, st + uint32_t(P::kBOff), m_off0, m_off1, kt, tid);
        ptx::cp_async_arrive_noinc(full);
      }
    }
  };

  auto prefetch_tile = [&](int it0, const SkTask& task, uint32_t m_off0, uint32_t m_off1) {
    const int n_kt = task.kt_end - task.kt_start;
    const int n_pref = n_kt < kPref ? n_kt : kPref;
    if constexpr (epi_gemm2(Cfg::kEpi)) {
#pragma unroll 1
      for (int p = 0; p < n_pref; ++p) {
        issue_stage(std::false_type{}, it0 + p, m_off0, m_off1, task.kt_start + p);
      }
    } else {
      if (!is_flat) {
#pragma unroll 1
        for (int p = 0; p < n_pref; ++p) {
          issue_stage(std::false_type{}, it0 + p, m_off0, m_off1, task.kt_start + p);
        }
      } else {
#pragma unroll 1
        for (int p = 0; p < n_pref; ++p) {
          issue_stage(std::true_type{}, it0 + p, m_off0, m_off1, task.kt_start + p);
        }
      }
    }
  };

  SkTask cur_task;
  if (!sk_pop_task(plan, k_tiles, dp_tile, sk_cur, cur_task)) {
    ptx::pdl_launch_dependents();
    return;
  }
  TileInfo cur_ti = tile_info<Cfg>(g, cur_task.tile, m_tiles);
  uint32_t cur_mo0 = 0xFFFFFFFFu, cur_mo1 = 0xFFFFFFFFu;
  prep_meta(cur_ti, cur_mo0, cur_mo1);

  int it = 0;
  prefetch_tile(it, cur_task, cur_mo0, cur_mo1);
  __syncwarp();

  float acc[Cfg::kAccPerThread];
  uint32_t areg[2][kM64][4];

  auto run_k_loop = [&](auto flat_c, int n_kt, uint32_t sf_sub) {
    constexpr bool kFlat = decltype(flat_c)::value;
    constexpr int kChBuf2 = (kN <= 16) ? 2 : 1;
    constexpr bool kRecomp2 = (kChBuf2 == 1);
#pragma unroll 1
    for (int k = 0; k < n_kt; ++k, ++it) {
      const int s_stage = it % Cfg::kStages;
      const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
      const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
      ptx::mbar_wait(bars.full + 8u * s_stage, ph);
      const uint32_t b_st = st + uint32_t(P::kBOff);

      uint32_t sf[kM64][4];
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) a_load_sf<Cfg>(st, fr[mi], sf[mi], true, 0, sf_sub);

      uint4 ch[kChBuf2][kM64][2];
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) {
        a_load_chunk<kRecomp2>(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
      }

#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) {
        if constexpr (kChBuf2 == 2) {
          a_load_chunk<false>(st, fr[mi], 1, ch[1][mi][0], ch[1][mi][1]);
        }
        const uint32_t p = p_from_rows(ch[0][mi][0], ch[0][mi][1], 0, selq);
        dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], 0)), areg[0][mi]);
      }

      ptx::wgmma_wait<0>();
      if constexpr (kFlat) ptx::fence_proxy_async_smem();
      if constexpr (kUseEmptyBar) {
        if (k > 0 && ptx::elect_one_sync()) {
          ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
        }
      }
      if (k + kPref < n_kt) {
        if constexpr (!kUseEmptyBar) {
          if (k > 0) __syncthreads();
        }
        issue_stage(flat_c, it + kPref, cur_mo0, cur_mo1, cur_task.kt_start + k + kPref);
      }
      const uint32_t b_lo0 = __shfl_sync(0xFFFFFFFFu, ptx::b_desc_lo<kN>(b_st, 0), 0);
      const uint32_t b_lo1 = b_lo0 + uint32_t((kN * 128) >> 4);

      static_for<0, 8>([&](auto step) {
        constexpr int s = decltype(step)::value;
        if constexpr (kChBuf2 == 2 && (s & 1) == 0 && s > 0 && s < 6) {
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            a_load_chunk<false>(st, fr[mi], (s >> 1) + 1, ch[((s >> 1) + 1) & 1][mi][0],
                                ch[((s >> 1) + 1) & 1][mi][1]);
          }
        } else if constexpr (kChBuf2 == 1 && (s & 1) == 0 && s > 0) {
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            a_load_chunk<true>(st, fr[mi], s >> 1, ch[0][mi][0], ch[0][mi][1]);
          }
        }
        if constexpr (s > 0) {
          constexpr int cbuf = kChBuf2 == 1 ? 0 : ((s >> 1) & 1);
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            const uint32_t p = p_from_rows(ch[cbuf][mi][0], ch[cbuf][mi][1], (s & 1) * 2, selq);
            dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[s & 1][mi]);
          }
        }
        const uint64_t desc =
            ptx::make_b_desc_from_lo((s < 4 ? b_lo0 : b_lo1) + uint32_t((s & 3) * 2));
        ptx::wgmma_fence();
        static_for<0, kM64>([&](auto mi_c) {
          constexpr int mi = decltype(mi_c)::value;
          Mma::template run<mi*(kN / 2)>(acc, areg[s & 1][mi], desc);
        });
        ptx::wgmma_commit();
        ptx::wgmma_wait<1>();
      });
    }
  };

#pragma unroll 1
  while (true) {
#pragma unroll
    for (int i = 0; i < Cfg::kAccPerThread; ++i) acc[i] = 0.f;
    ptx::fence_operands(acc);
    const int n_kt = cur_task.kt_end - cur_task.kt_start;
    const uint32_t sf_sub = a_sf_sub<Cfg>(g.a, true, cur_ti.m0);
    if constexpr (epi_gemm2(Cfg::kEpi)) {
      run_k_loop(std::false_type{}, n_kt, sf_sub);
    } else {
      if (!is_flat) {
        run_k_loop(std::false_type{}, n_kt, sf_sub);
      } else {
        run_k_loop(std::true_type{}, n_kt, sf_sub);
      }
    }
    ptx::wgmma_wait<0>();
    ptx::fence_operands(acc);
    if constexpr (kUseEmptyBar) {
      if (ptx::elect_one_sync()) {
        ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
      }
    }
    const TileInfo epi_ti = cur_ti;
    const SkTask epi_task = cur_task;
    const bool has_next = sk_pop_task(plan, k_tiles, dp_tile, sk_cur, cur_task);
    if (has_next) {
      cur_ti = tile_info<Cfg>(g, cur_task.tile, m_tiles);
      prep_meta(cur_ti, cur_mo0, cur_mo1);
      if constexpr (!kUseEmptyBar) __syncthreads();
      prefetch_tile(it, cur_task, cur_mo0, cur_mo1);
    } else if (is_warp0 && ptx::elect_one_sync()) {
      ptx::pdl_launch_dependents();
    }
    if (sk_reduce_consumers<Cfg>(g, plan, epi_task, total, k_tiles, epi_ti.n_valid, acc, smem, wg,
                                 warp, lane)) {
      Epi::apply(acc, g, epi_ti.e, epi_ti.m0, epi_ti.t, epi_ti.n0, epi_ti.n_valid, wg, warp, lane,
                 staging);
    }
    __syncwarp();
    if (!has_next) break;
  }
  if constexpr (!epi_gemm2(Cfg::kEpi)) {
    if (is_flat && (kFlatThreads == 256 || wg == 0)) ptx::cp_async_wait_all();
  }
}

template <class Cfg>
__device__ __forceinline__ void nonws_two_cta_fallback(const GemmArgs& g, const CUtensorMap* map0,
                                                       const CUtensorMap* map1, uint32_t smem,
                                                       const Bars& bars, int tid) {
  using P = SmemPlan<Cfg>;
  using Epi = Epilogue<EpiCfg<Cfg>>;
  constexpr AFmt kF = Cfg::kAFmt;
  constexpr int kN = Cfg::kN;
  constexpr int kM64 = Cfg::kM64PerWarpGroup;
  constexpr bool kGated = epi_gated(Cfg::kEpi);
  constexpr bool kUseEmptyBar = (Cfg::kStages >= 4);
  constexpr int kPref = kUseEmptyBar ? (Cfg::kStages - 2) : (Cfg::kStages - 1);
  using Mma = ptx::WgmmaRS<kN, true>;

  const int wg = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;

  const ACodeLoad cmode = a_code_load(g.a, kF, kGated);
  const bool a_halves = cmode == ACodeLoad::kTmaHalves;
  const ASfLoad smode = a_sf_load(g.a, kF);
  const bool a_tma = a_code_load_is_tma(cmode);
  const bool sf_bulk = a_tma && a_sf_bulk_ok(g.a, kF, kGated, Cfg::kCtaM, Cfg::kN);
  const bool b_bulk = (g.b.tiled == 1);
  const bool b_moe_flat = !Cfg::kRaw && !Cfg::kQ8 && (g.b.tiled == 3);
  const bool b_fp4 = kFp4Gather<Cfg> && (g.b.tiled == 2);
  const bool need_cp = !a_tma || !sf_bulk || !b_bulk;
  const bool need_sts = (!sf_bulk && smode == ASfLoad::kBytes) || b_fp4;
  const bool need_b_proxy_fence = !b_bulk && !b_fp4;

  AFragRows fr[kM64];
#pragma unroll
  for (int mi = 0; mi < kM64; ++mi) {
    fr[mi] = a_frag_init<Cfg>(g.a.pair, g.a.pair_g, wg * kM64 + mi, warp, lane, sf_bulk);
  }
  const uint32_t selq = sel_q(lane & 3);
  const uint32_t staging = smem + uint32_t(P::kStagingOff);

  ptx::pdl_wait();
  const int m_tiles = (g.a.rows + Cfg::kCtaM - 1) / Cfg::kCtaM;
  const int k_tiles = (g.a.k + 127) / 128;
  const int b_k_tiles = (g.b.k + 127) / 128;
  const int total = sched_n_tiles(g.sched) * m_tiles;
  if (tid == 0 && a_tma) {
    ptx::prefetch_tmap(map0);
    if (a_halves) ptx::prefetch_tmap(map1);
  }

  const uint32_t tx = (a_tma ? uint32_t(ASmem<Cfg>::kCodeBytes) : 0u) +
                      (sf_bulk ? a_sf_bulk_tx<Cfg>(g.a) : 0u) +
                      (b_bulk ? uint32_t(P::kBBytes) : 0u);
  const SkPlan plan = make_sk_plan<Cfg::kN, 128>(total, k_tiles, g.sk, true);
  int dp_tile = blockIdx.x, sk_cur = plan.sk_k_start;

  auto issue_stage = [&](int it_target, const TileInfo& ti, const ASfRows<Cfg>& sf_rows,
                         uint32_t m_off0, uint32_t m_off1, int f_tok0, int kt) {
    const int s = it_target % Cfg::kStages;
    [[maybe_unused]] const uint32_t ph_t = uint32_t(it_target / Cfg::kStages) & 1u;
    const uint32_t st = smem + uint32_t(s * P::kStageBytes);
    const uint32_t full = bars.full + 8u * s;
    [[maybe_unused]] const uint32_t empty = bars.empty + 8u * s;
    if constexpr (kUseEmptyBar) ptx::mbar_wait(empty, ph_t ^ 1u);
    if (tid == 0) {
      if (tx != 0) {
        ptx::mbar_arrive_expect_tx(full, tx);
      } else {
        ptx::mbar_arrive(full);
      }
      if (a_tma) a_issue_tma<Cfg>(a_halves, map0, map1, st, ti.e, ti.m0, kt, full);
      if (sf_bulk) {
        a_issue_sf_bulk<Cfg>(g.a, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e, ti.m0, kt, full);
      }
      if (b_bulk) {
        const uint8_t* src =
            static_cast<const uint8_t*>(g.b.x) + b_tile_byte(ti.t, b_k_tiles, kt, 0, kN, 0, 0);
        ptx::bulk_g2s(st + uint32_t(P::kBOff), src, uint32_t(P::kBBytes), full);
      }
    }
    if (!a_tma && tid < 128) a_codes_cp_async<Cfg>(g.a, st, ti.e, ti.m0, kt, tid);
    if (!sf_bulk && tid < 128) {
      a_sf_load_stage<Cfg, Cfg::kWide>(g.a, smode, sf_rows, st + uint32_t(ASmem<Cfg>::kSfOff), ti.e,
                                       kt, tid);
    }
    if constexpr (kFp4Gather<Cfg>) {
      if (b_fp4) {
        if (need_cp) ptx::cp_async_arrive_noinc(full);
        if (tid < 128) {
          b_gather_fp4<Cfg>(g.b, st + uint32_t(P::kBOff), f_tok0, -1, kt, tid);
          ptx::fence_proxy_async_smem();
        }
        ptx::mbar_arrive(full);
        return;
      }
    }
    if (!b_bulk) {
      if constexpr (!Cfg::kRaw && !Cfg::kQ8) {
        if (b_moe_flat) {
          b_gather_moe_256<Cfg>(g.b, st + uint32_t(P::kBOff), m_off0, m_off1, kt, tid);
        } else {
          b_gather_256<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
        }
      } else {
        b_gather_256<Cfg>(g.b, st + uint32_t(P::kBOff), ti.n0, kt, tid);
      }
    }
    if (need_cp) ptx::cp_async_arrive_noinc(full);
    if (need_sts) ptx::mbar_arrive(full);
  };

  auto prep_tile_meta = [&](const TileInfo& ti, ASfRows<Cfg>& sf_rows, uint32_t& m_off0,
                            uint32_t& m_off1, int& f_tok0) {
    m_off0 = m_off1 = 0xFFFFFFFFu;
    f_tok0 = -1;
    if (!sf_bulk && tid < 128) {
      sf_rows = a_sf_rows<Cfg, Cfg::kWide>(g.a, smode, ti.m0, tid);
    }
    if constexpr (kFp4Gather<Cfg>) {
      if (b_fp4 && tid < 128) {
        const int j = tid & 7, rb = tid >> 3;
        const int r0 = rb + 16 * j;
        if (r0 < ti.n_valid) f_tok0 = __ldg(g.b.permuted_src + ti.n0 + r0) / g.b.top_k;
      }
    }
    if constexpr (!Cfg::kRaw && !Cfg::kQ8) {
      if (b_moe_flat) {
        const uint32_t row_bytes = uint32_t(g.b.x_ld) * 2u;
        const int nb = tid >> 4;
        if (nb < ti.n_valid) {
          const int tok = __ldg(g.b.permuted_src + ti.n0 + nb) / g.b.top_k;
          if (tok >= 0) m_off0 = uint32_t(tok) * row_bytes;
        }
        if constexpr (kN > 16) {
          if (nb + 16 < ti.n_valid) {
            const int tok = __ldg(g.b.permuted_src + ti.n0 + nb + 16) / g.b.top_k;
            if (tok >= 0) m_off1 = uint32_t(tok) * row_bytes;
          }
        }
      }
    }
  };

  SkTask cur_task;
  if (!sk_pop_task(plan, k_tiles, dp_tile, sk_cur, cur_task)) {
    ptx::pdl_launch_dependents();
    return;
  }
  TileInfo cur_ti = tile_info<Cfg>(g, cur_task.tile, m_tiles);
  ASfRows<Cfg> cur_sf{};
  uint32_t cur_mo0 = 0xFFFFFFFFu, cur_mo1 = 0xFFFFFFFFu;
  int cur_ft0 = -1;
  prep_tile_meta(cur_ti, cur_sf, cur_mo0, cur_mo1, cur_ft0);

  int it = 0;
  {
    const int n_kt = cur_task.kt_end - cur_task.kt_start;
    const int n_pref = n_kt < kPref ? n_kt : kPref;
#pragma unroll 1
    for (int p = 0; p < n_pref; ++p) {
      issue_stage(it + p, cur_ti, cur_sf, cur_mo0, cur_mo1, cur_ft0, cur_task.kt_start + p);
    }
    __syncwarp();
  }

  float acc[Cfg::kAccPerThread];
  uint32_t areg[2][kM64][4];
#pragma unroll 1
  while (true) {
#pragma unroll
    for (int i = 0; i < Cfg::kAccPerThread; ++i) acc[i] = 0.f;
    ptx::fence_operands(acc);
    const int n_kt = cur_task.kt_end - cur_task.kt_start;
    const uint32_t sf_sub = a_sf_sub<Cfg>(g.a, sf_bulk, cur_ti.m0);
#pragma unroll 1
    for (int k = 0; k < n_kt; ++k, ++it) {
      const int s_stage = it % Cfg::kStages;
      const uint32_t ph = uint32_t(it / Cfg::kStages) & 1u;
      const uint32_t st = smem + uint32_t(s_stage * P::kStageBytes);
      ptx::mbar_wait(bars.full + 8u * s_stage, ph);
      const uint32_t b_st = st + uint32_t(P::kBOff);

      uint32_t sf[kM64][4];
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) a_load_sf<Cfg>(st, fr[mi], sf[mi], sf_bulk, 0, sf_sub);

      uint4 ch[1][kM64][2];
#pragma unroll
      for (int mi = 0; mi < kM64; ++mi) {
        a_load_chunk<true>(st, fr[mi], 0, ch[0][mi][0], ch[0][mi][1]);
        const uint32_t p = p_from_rows(ch[0][mi][0], ch[0][mi][1], 0, selq);
        dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], 0)), areg[0][mi]);
      }

      ptx::wgmma_wait<0>();
      if (need_b_proxy_fence) ptx::fence_proxy_async_smem();
      if constexpr (kUseEmptyBar) {
        if (k > 0 && ptx::elect_one_sync()) {
          ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
        }
      }
      if (k + kPref < n_kt) {
        if constexpr (!kUseEmptyBar) {
          if (k > 0) __syncthreads();
        }
        issue_stage(it + kPref, cur_ti, cur_sf, cur_mo0, cur_mo1, cur_ft0,
                    cur_task.kt_start + k + kPref);
      }
      const uint32_t b_lo0 = __shfl_sync(0xFFFFFFFFu, ptx::b_desc_lo<kN>(b_st, 0), 0);
      const uint32_t b_lo1 = b_lo0 + uint32_t((kN * 128) >> 4);

      static_for<0, 8>([&](auto step) {
        constexpr int s = decltype(step)::value;
        if constexpr ((s & 1) == 0 && s > 0) {
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            a_load_chunk<true>(st, fr[mi], s >> 1, ch[0][mi][0], ch[0][mi][1]);
          }
        }
        if constexpr (s > 0) {
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            const uint32_t p = p_from_rows(ch[0][mi][0], ch[0][mi][1], (s & 1) * 2, selq);
            dq_nvfp4_bytes<0>(p, uint16_t(sf_pair<kF>(sf[mi], s)), areg[s & 1][mi]);
          }
        }
        const uint64_t desc =
            ptx::make_b_desc_from_lo((s < 4 ? b_lo0 : b_lo1) + uint32_t((s & 3) * 2));
        ptx::wgmma_fence();
        static_for<0, kM64>([&](auto mi_c) {
          constexpr int mi = decltype(mi_c)::value;
          Mma::template run<mi*(kN / 2)>(acc, areg[s & 1][mi], desc);
        });
        ptx::wgmma_commit();
        ptx::wgmma_wait<1>();
      });
    }
    ptx::wgmma_wait<0>();
    ptx::fence_operands(acc);
    if constexpr (kUseEmptyBar) {
      if (ptx::elect_one_sync()) {
        ptx::mbar_arrive(bars.empty + 8u * uint32_t((it + Cfg::kStages - 1) % Cfg::kStages));
      }
    }
    const TileInfo epi_ti = cur_ti;
    const SkTask epi_task = cur_task;
    const bool has_next = sk_pop_task(plan, k_tiles, dp_tile, sk_cur, cur_task);
    if (has_next) {
      cur_ti = tile_info<Cfg>(g, cur_task.tile, m_tiles);
      prep_tile_meta(cur_ti, cur_sf, cur_mo0, cur_mo1, cur_ft0);
      if constexpr (!kUseEmptyBar) __syncthreads();
      const int nxt_kt = cur_task.kt_end - cur_task.kt_start;
      const int n_pref = nxt_kt < kPref ? nxt_kt : kPref;
#pragma unroll 1
      for (int p = 0; p < n_pref; ++p) {
        issue_stage(it + p, cur_ti, cur_sf, cur_mo0, cur_mo1, cur_ft0, cur_task.kt_start + p);
      }
    } else if (tid == 0) {
      ptx::pdl_launch_dependents();
    }
    if (sk_reduce_consumers<Cfg>(g, plan, epi_task, total, k_tiles, epi_ti.n_valid, acc, smem, wg,
                                 warp, lane)) {
      Epi::apply(acc, g, epi_ti.e, epi_ti.m0, epi_ti.t, epi_ti.n0, epi_ti.n_valid, wg, warp, lane,
                 staging);
    }
    __syncwarp();
    if (!has_next) break;
  }
  if (need_cp) ptx::cp_async_wait_all();
}

template <class Cfg>
__device__ __forceinline__ void nonws_two_cta_loop(const GemmArgs& g, const CUtensorMap* map0,
                                                   const CUtensorMap* map1, uint32_t smem,
                                                   const Bars& bars, int tid) {
  const TwoCtaMode mode = two_cta_mode<Cfg>(g);
  if (mode != TwoCtaMode::kFallback) {
    nonws_two_cta_fast<Cfg>(g, map0, map1, smem, bars, tid, mode);
    return;
  }
  nonws_two_cta_fallback<Cfg>(g, map0, map1, smem, bars, tid);
}

}  // namespace fp4_sm90
}  // namespace flashinfer
