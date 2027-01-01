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
// Ordered top-k sum of the MoE GEMM2 rows:
//   out[t, c] = OT(sum over slots k = 0 .. top_k - 1 in order of w[t, k] y[src_permuted[t, k], c])
// in FP32 from 0, one FMA per slot; slots without a local row (src_permuted -1) are skipped and
// a null topk_weights is weight 1. Deterministic: the order depends on neither the routing nor
// the launch. keep_unrouted: a token without a local row keeps its out row (all-to-all).
// W4A16 reference modules (FP4_SM90_W4A16_REF) follow the split-kernel reference's combine instead:
// the sum starts at +0 and takes physical slot 0's term as mul.rn(term, w) only if slot 0 is local,
// every later local slot as fma.rn(term, w, sum), explicit non-FTZ roundings (no contraction, no
// flush: -use_fast_math's fmaf is fma.rn.ftz), so a skipped slot 0 leaves +0 and a -0 term
// added to it gives +0 as in the reference. Their fused finalize (FinalizeArgs::fused: GEMM2
// already scaled each row by alpha x its weight and rounded it to BF16) sums the local rows in
// slot order from +0, each add rounded to BF16 without flushing: one of the orders of the
// add.noftz.bf16 reduction into a zeroed out of SM100's fused finalize, and deterministic.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "flashinfer/exception.h"
#include "params.cuh"
#include "wgmma.cuh"

namespace flashinfer {
namespace fp4_sm90 {
namespace fin {

constexpr int kThreads = 256;
constexpr int kSmallThreads = 64;
constexpr int kSmemMaxSlots = 16;

__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float ld1(const half* p) { return __half2float(*p); }
__device__ __forceinline__ float ldg1(const float* p) { return __ldg(p); }
__device__ __forceinline__ float ldg1(const __nv_bfloat16* p) { return __bfloat162float(__ldg(p)); }
__device__ __forceinline__ float ldg1(const half* p) { return __half2float(__ldg(p)); }

__device__ __forceinline__ void ld8(const float* p, float (&f)[8]) {
  const uint4 a = ldcs_u4(p), b = ldcs_u4(p + 4);
  f[0] = __uint_as_float(a.x), f[1] = __uint_as_float(a.y), f[2] = __uint_as_float(a.z),
  f[3] = __uint_as_float(a.w);
  f[4] = __uint_as_float(b.x), f[5] = __uint_as_float(b.y), f[6] = __uint_as_float(b.z),
  f[7] = __uint_as_float(b.w);
}
template <class T>
__device__ __forceinline__ void ld8(const T* p, float (&f)[8]) {
  const uint4 w = ldcs_u4(p);
  const T* e = reinterpret_cast<const T*>(&w);
#pragma unroll
  for (int i = 0; i < 8; ++i) f[i] = ld1(e + i);
}

__device__ __forceinline__ void st1(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void st1(half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ uint32_t pack2_out(__nv_bfloat16*, float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack2_out(half*, float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
template <class T>
__device__ __forceinline__ void st8(T* p, const float (&f)[8]) {
  const uint4 w = make_uint4(pack2_out(p, f[0], f[1]), pack2_out(p, f[2], f[3]),
                             pack2_out(p, f[4], f[5]), pack2_out(p, f[6], f[7]));
  *reinterpret_cast<uint4*>(p) = w;
}

#if defined(FP4_SM90_W4A16_REF)
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
// BF16 RN of a + b for BF16 a and b, no flush: the FP32 sum's second rounding is innocuous
// (24 >= 2 x 8 + 2 bits), so this is the BF16 add (add.noftz.bf16) of the fused reduction.
__device__ __forceinline__ float add_bf16(float a, float b) {
  float s;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(s) : "f"(a), "f"(b));
  uint16_t h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(s));
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}
#endif

// finalize_kernel reads the routed slots of a token either one at a time (S = 1) or kSlots at a
// time (S = kSlots). Read one at a time, each slot waits for two dependent global loads (row index,
// then row) before the next one starts, which is what a call with fewer blocks than one resident
// wave sees as latency. Read kSlots at a time, the chunk's src_permuted entries and weights are
// requested together, then every routed row of the chunk, and only then are the slots summed in
// order; that costs registers (fewer resident blocks) and pays off only while the grid fits in one
// wave. The summation order and arithmetic are the same for both.
constexpr int kSlots = 8;

// A row segment of V values as loaded: 16 bytes for 2-byte types, two float4 for FP32.
// Streaming loads (ld.global.cs) avoid polluting L2 with once-read GEMM2 rows.
template <class T>
struct Seg8 {
  uint4 w;
  __device__ __forceinline__ void load(const T* p) { w = ldcs_u4(p); }
  __device__ __forceinline__ void get(float (&f)[8]) const {
    const T* e = reinterpret_cast<const T*>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = ld1(e + i);
  }
};
template <>
struct Seg8<float> {
  uint4 a, b;
  __device__ __forceinline__ void load(const float* p) {
    a = ldcs_u4(p);
    b = ldcs_u4(p + 4);
  }
  __device__ __forceinline__ void get(float (&f)[8]) const {
    f[0] = __uint_as_float(a.x), f[1] = __uint_as_float(a.y), f[2] = __uint_as_float(a.z),
    f[3] = __uint_as_float(a.w);
    f[4] = __uint_as_float(b.x), f[5] = __uint_as_float(b.y), f[6] = __uint_as_float(b.z),
    f[7] = __uint_as_float(b.w);
  }
};

template <class YT, class WT, class OT, int V, int S, int kBlock = kThreads>
__global__ void __launch_bounds__(kBlock) finalize_kernel(FinalizeArgs a) {
  const YT* y = static_cast<const YT*>(a.y);
  const WT* w = static_cast<const WT*>(a.topk_weights);
  OT* out = static_cast<OT*>(a.out);
  const int hv = (a.hidden + V - 1) / V;
  const int64_t total = static_cast<int64_t>(a.tokens) * hv;
  const bool one_tok_per_cta = (hv >= kBlock) && ((hv % kBlock) == 0);
  // Warp-shuffle metadata broadcast avoids 2 __syncthreads() per token and uses 0 shared memory;
  // keep shared-memory broadcast for the register-tight S == 8, kBlock == 256 instance.
  constexpr bool kUseWarpMeta = (kBlock == kSmallThreads) || (S < kSlots);
  const bool use_warp_meta = kUseWarpMeta && one_tok_per_cta && (a.top_k <= 32);
  const bool use_smem_meta = !kUseWarpMeta && one_tok_per_cta && (a.top_k <= kSmemMaxSlots);
  const int ctas_per_tok = one_tok_per_cta ? (hv / kBlock) : 1;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  __shared__ int s_row[kSmemMaxSlots];
  __shared__ float s_wk[kSmemMaxSlots];
  using Seg = std::conditional_t<V == 8, Seg8<YT>, YT>;
  ptx::pdl_wait();
  for (int64_t base = static_cast<int64_t>(blockIdx.x) * kBlock; base < total;
       base += static_cast<int64_t>(gridDim.x) * kBlock) {
    const int64_t i = base + threadIdx.x;
    const bool active = i < total;
    int t = 0, c0 = 0;
    if (one_tok_per_cta) {
      const int64_t blk = base / kBlock;
      t = static_cast<int>(blk / ctas_per_tok);
      const int chunk = static_cast<int>(blk - static_cast<int64_t>(t) * ctas_per_tok);
      c0 = (chunk * kBlock + static_cast<int>(threadIdx.x)) * V;
      if constexpr (!kUseWarpMeta) {
        if (use_smem_meta) {
          if (static_cast<int>(threadIdx.x) < a.top_k) {
            const int64_t sidx = static_cast<int64_t>(t) * a.top_k + threadIdx.x;
            s_row[threadIdx.x] = __ldg(a.src_permuted + sidx);
            s_wk[threadIdx.x] = w != nullptr ? ldg1(w + sidx) : 1.f;
          }
          __syncthreads();
        }
      }
    } else if (active) {
      t = static_cast<int>(i / hv);
      c0 = static_cast<int>(i % hv) * V;
    }
    if (active) {
      const int64_t slot0 = static_cast<int64_t>(t) * a.top_k;
      int w_row = -1;
      float w_wk = 1.f;
      if constexpr (kUseWarpMeta) {
        if (use_warp_meta && lane < a.top_k) {
          w_row = __ldg(a.src_permuted + slot0 + lane);
          w_wk = w != nullptr ? ldg1(w + slot0 + lane) : 1.f;
        }
      }
      auto get_meta = [&](int slot, int& r_out, float& w_out) {
        if constexpr (kUseWarpMeta) {
          if (use_warp_meta) {
            r_out = __shfl_sync(0xFFFFFFFFu, w_row, slot);
            w_out = __shfl_sync(0xFFFFFFFFu, w_wk, slot);
            return;
          }
        } else if (use_smem_meta) {
          r_out = s_row[slot];
          w_out = s_wk[slot];
          return;
        }
        r_out = __ldg(a.src_permuted + slot0 + slot);
        w_out = w != nullptr ? ldg1(w + slot0 + slot) : 1.f;
      };
      float acc[V];
#pragma unroll
      for (int v = 0; v < V; ++v) acc[v] = 0.f;
      bool routed = false;
      if constexpr (S == 1) {
        for (int k = 0; k < a.top_k; ++k) {
          int row;
          float wk;
          get_meta(k, row, wk);
          if (row < 0) continue;
          routed = true;
          const YT* src = y + static_cast<int64_t>(row) * a.y_ld + c0;
          float f[V];
          if constexpr (V == 8) {
            ld8(src, f);
          } else {
            f[0] = ld1(src);
          }
#if defined(FP4_SM90_W4A16_REF)
          if (a.fused) {
#pragma unroll
            for (int v = 0; v < V; ++v) acc[v] = add_bf16(acc[v], f[v]);
            continue;
          }
#pragma unroll
          for (int v = 0; v < V; ++v) acc[v] = k == 0 ? mul_rn(f[v], wk) : fma_rn(f[v], wk, acc[v]);
#else
#pragma unroll
          for (int v = 0; v < V; ++v) acc[v] = fmaf(wk, f[v], acc[v]);
#endif
        }
      } else {
        for (int k0 = 0; k0 < a.top_k; k0 += S) {
          int row[S];
          float wk[S];
#pragma unroll
          for (int j = 0; j < S; ++j) {
            if (k0 + j < a.top_k) {
              get_meta(k0 + j, row[j], wk[j]);
            } else {
              row[j] = -1;
              wk[j] = 1.f;
            }
          }
          Seg seg[S];
#pragma unroll
          for (int j = 0; j < S; ++j) {
            if (row[j] >= 0) {
              const YT* src = y + static_cast<int64_t>(row[j]) * a.y_ld + c0;
              if constexpr (V == 8) {
                seg[j].load(src);
              } else {
                seg[j] = *src;
              }
            }
          }
#pragma unroll
          for (int j = 0; j < S; ++j) {
            if (row[j] < 0) continue;
            routed = true;
            const int k = k0 + j;
            float f[V];
            if constexpr (V == 8) {
              seg[j].get(f);
            } else {
              f[0] = ld1(&seg[j]);
            }
#if defined(FP4_SM90_W4A16_REF)
            if (a.fused) {
#pragma unroll
              for (int v = 0; v < V; ++v) acc[v] = add_bf16(acc[v], f[v]);
              continue;
            }
#pragma unroll
            for (int v = 0; v < V; ++v)
              acc[v] = k == 0 ? mul_rn(f[v], wk[j]) : fma_rn(f[v], wk[j], acc[v]);
#else
            (void)k;
#pragma unroll
            for (int v = 0; v < V; ++v) acc[v] = fmaf(wk[j], f[v], acc[v]);
#endif
          }
        }
      }
      if (routed || !a.keep_unrouted) {
        OT* dst = out + static_cast<int64_t>(t) * a.out_ld + c0;
        if constexpr (V == 8) {
          st8(dst, acc);
        } else {
          st1(dst, acc[0]);
        }
      }
    }
    if constexpr (!kUseWarpMeta) {
      if (use_smem_meta) __syncthreads();
    }
  }
  if (threadIdx.x == 0) ptx::pdl_launch_dependents();
}

// Blocks one wave of the chunked kernel holds on the current device, cached per thread.
template <class YT, class WT, class OT, int V, int kBlock = kThreads>
int one_wave_blocks() {
  thread_local int cached_dev = -1, cached_blocks = 0;
  int dev = 0;
  FLASHINFER_CHECK(cudaGetDevice(&dev) == cudaSuccess, "finalize: cudaGetDevice failed");
  if (dev != cached_dev) {
    int sms = 0, per_sm = 0;
    FLASHINFER_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess,
        "finalize: SM count query failed");
    FLASHINFER_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, finalize_kernel<YT, WT, OT, V, kSlots, kBlock>, kBlock, 0) == cudaSuccess,
        "finalize: occupancy query failed");
    cached_dev = dev;
    cached_blocks = sms * per_sm;
  }
  return cached_blocks;
}

template <class YT, class WT, class OT>
void launch_v(const FinalizeArgs& a, bool vec, cudaStream_t stream) {
  const int v = vec ? 8 : 1;
  const int hv = (a.hidden + v - 1) / v;
  const int64_t total = static_cast<int64_t>(a.tokens) * hv;
  const int grid256 =
      static_cast<int>(std::min<int64_t>((total + kThreads - 1) / kThreads, 1 << 20));
  if (vec) {
    // Small batches whose 256-thread grid under-fills the device SMs split each token across
    // 64-thread CTAs (4x more blocks) to saturate memory latency across all SMs.
    const int wave256 = one_wave_blocks<YT, WT, OT, 8, kThreads>();
    if (hv >= kSmallThreads && (hv % kSmallThreads) == 0 && grid256 < wave256) {
      const int grid64 =
          static_cast<int>(std::min<int64_t>((total + kSmallThreads - 1) / kSmallThreads, 1 << 20));
      ptx::launch_kernel_pdl(finalize_kernel<YT, WT, OT, 8, kSlots, kSmallThreads>, dim3(grid64),
                             dim3(kSmallThreads), 0, stream, true, a);
    } else if (grid256 <= wave256) {
      // Single-wave regime: issue up to kSlots loads together to hide latency.
      ptx::launch_kernel_pdl(finalize_kernel<YT, WT, OT, 8, kSlots, kThreads>, dim3(grid256),
                             dim3(kThreads), 0, stream, true, a);
    } else if (a.top_k >= 4) {
      // Multi-wave regime: S = 4 (~58 regs, 50% occupancy = 4 CTAs/SM) sustains higher HBM
      // bandwidth than S = 8 (86 regs, 25% occupancy = 2 CTAs/SM).
      ptx::launch_kernel_pdl(finalize_kernel<YT, WT, OT, 8, 4, kThreads>, dim3(grid256),
                             dim3(kThreads), 0, stream, true, a);
    } else {
      ptx::launch_kernel_pdl(finalize_kernel<YT, WT, OT, 8, 1, kThreads>, dim3(grid256),
                             dim3(kThreads), 0, stream, true, a);
    }
  } else {
    if (grid256 <= one_wave_blocks<YT, WT, OT, 1, kThreads>())
      ptx::launch_kernel_pdl(finalize_kernel<YT, WT, OT, 1, kSlots, kThreads>, dim3(grid256),
                             dim3(kThreads), 0, stream, true, a);
    else
      ptx::launch_kernel_pdl(finalize_kernel<YT, WT, OT, 1, 1, kThreads>, dim3(grid256),
                             dim3(kThreads), 0, stream, true, a);
  }
}

template <class YT, class WT>
void launch_o(const FinalizeArgs& a, bool vec, cudaStream_t stream) {
  if (a.out_f16)
    launch_v<YT, WT, half>(a, vec, stream);
  else
    launch_v<YT, WT, __nv_bfloat16>(a, vec, stream);
}

template <class YT>
void launch_w(const FinalizeArgs& a, bool vec, cudaStream_t stream) {
  switch (a.w_dtype) {
    case 0:
      return launch_o<YT, float>(a, vec, stream);
    case 1:
      return launch_o<YT, __nv_bfloat16>(a, vec, stream);
    default:
      return launch_o<YT, half>(a, vec, stream);
  }
}

}  // namespace fin

inline void launch_fp4_sm90_finalize(const FinalizeArgs& a, cudaStream_t stream) {
  FLASHINFER_CHECK(a.tokens >= 0 && a.top_k >= 1 && a.hidden >= 1, "finalize: bad shape tokens ",
                   a.tokens, " top_k ", a.top_k, " hidden ", a.hidden);
  if (a.tokens == 0) return;
  FLASHINFER_CHECK(a.y != nullptr && a.out != nullptr && a.src_permuted != nullptr,
                   "finalize: y, out and src_permuted are required");
  FLASHINFER_CHECK(a.y_dtype <= 2 && a.w_dtype <= 2, "finalize: y_dtype / w_dtype out of range");
  FLASHINFER_CHECK(a.y_ld >= a.hidden && a.out_ld >= a.hidden,
                   "finalize: y_ld and out_ld must be >= hidden");
  const bool vec = a.hidden % 8 == 0 && a.y_ld % 8 == 0 && a.out_ld % 8 == 0 &&
                   reinterpret_cast<uintptr_t>(a.y) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(a.out) % 16 == 0;
  switch (a.y_dtype) {
    case 0:
      fin::launch_w<float>(a, vec, stream);
      break;
    case 1:
      fin::launch_w<__nv_bfloat16>(a, vec, stream);
      break;
    default:
      fin::launch_w<half>(a, vec, stream);
  }
  const cudaError_t err = cudaGetLastError();
  FLASHINFER_CHECK(err == cudaSuccess, "finalize launch: ", cudaGetErrorString(err));
}

}  // namespace fp4_sm90
}  // namespace flashinfer
