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
// Epilogue of the SM90 (wgmma) FP4 GEMM: alpha, per-token scale, gate/up activation, bias and the
// optional NVFP4 quantization of the result, written row-major or as GEMM2 B tiles (params.cuh).
//
// Numerics follow the SM100+ path each entry point runs:
//  - NVFP4 output quantization (per-tensor recipes, cutlass doActivation): g = T(acc alpha), plus
//    the bias in FP32, the activation in FP32, T(y), then cvt_warp_fp16_to_fp4 under the recipe
//    with fq_global (one or the expert's) as the encode scale. The stored value is code x E4M3 SF
//    (exact in BF16/FP16); 1 / fq_global belongs to GEMM2's alpha.
//  - Per-token scales (tok_scale): T(acc x (alpha x s)) with FTZ products, the bias after the
//    rounding; Relu2 propagates NaN. GEMM2: T(acc x (alpha x s) + bias).
//  - Otherwise (W4A16, GEMM2, dense): T(act(acc alpha + bias)), no rounding before the activation.
//    W4A16's fused-finalize GEMM2 (tok_scale: routing weights): T(acc x (alpha x w)), mul.rn.
//
// Accumulators arrive with the dequantization fold already removed (dequant.cuh), unless the Cfg
// states Cfg::kAccScale.
//
// Build: -DENABLE_BF16 -DENABLE_FP8 -DFLASHINFER_FP4_SOFTWARE_CVT (FlashInfer's NVFP4 software path
// below SM100). FLASHINFER_FP4_SM90_EXACT=0/1 is the quantizer's DISABLE_FP4_QUANT_FAST_MATH
// (FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH read by the module builder); the NVFP4 epilogue needs
// it. FP4_SM90_ACT=<ActivationType>, when defined, fixes the GEMM1 activation at compile time
// (EpiArgs::act must match).
#pragma once

#if !defined(ENABLE_BF16) || !defined(ENABLE_FP8)
#error "fp4_sm90 needs -DENABLE_BF16 -DENABLE_FP8"
#endif
#if !defined(FLASHINFER_FP4_SOFTWARE_CVT)
#error \
    "fp4_sm90 needs -DFLASHINFER_FP4_SOFTWARE_CVT: cvt_warp_fp16_to_fp4 has no SM90 body without it"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>

#include "a_layout.cuh"
#include "dequant.cuh"
#include "params.cuh"
#include "tensorrt_llm/kernels/cutlass_kernels/include/common.h"
#include "tensorrt_llm/kernels/quantization_utils.cuh"
#include "wgmma.cuh"

namespace flashinfer {
namespace fp4_sm90 {
namespace epi {

namespace tk = tensorrt_llm::kernels;
using Act = tensorrt_llm::kernels::cutlass_kernels::ActivationType;

#if defined(FLASHINFER_FP4_SM90_EXACT)
constexpr bool kExactFixed = true;
constexpr bool kExact = FLASHINFER_FP4_SM90_EXACT != 0;
#else
constexpr bool kExactFixed = false;
constexpr bool kExact = false;
#endif
#if defined(FP4_SM90_ACT)
constexpr int kActFixed = FP4_SM90_ACT;
#else
constexpr int kActFixed = -1;
#endif
#if defined(FP4_SM90_W4A16_REF)
constexpr bool kW4a16 = true;
#else
constexpr bool kW4a16 = false;
#endif
// W4A16's generic module: TRT-LLM's FP32 bias in output units, as the SM8x kernels add it.
#if defined(FP4_SM90_W4A16_GENERIC)
constexpr bool kBiasOut = true;
#else
constexpr bool kBiasOut = false;
#endif

// kRecipe* bits -> the quantizer's compile-time recipe (std::false_type: standard NVFP4).
template <uint8_t R>
using RecipeCfg =
    std::conditional_t<(R & kRecipe4over6) != 0,
                       tensorrt_llm::common::NVFP44Over6Config<
                           (R & kRecipeE4m3Max256) != 0 ? 256 : 448,
                           (R & kRecipeErrMse) != 0 ? tensorrt_llm::common::NVFP44Over6ErrMode::MSE
                                                    : tensorrt_llm::common::NVFP44Over6ErrMode::MAE,
                           (R & kRecipeFastMath) != 0>,
                       std::false_type>;

// E4M3 maximum of a recipe (NVFP4RecipeSpec::e4m3Max).
__host__ __device__ constexpr float recipe_e4m3_max(uint8_t r) {
  return (r & kRecipe4over6) != 0 && (r & kRecipeE4m3Max256) != 0 ? 256.f : 448.f;
}

// 16-bit output types.
template <class T>
__device__ __forceinline__ float to_f(T v);
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float to_f<half>(half v) {
  return __half2float(v);
}
template <class T>
__device__ __forceinline__ T from_f(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}
template <>
__device__ __forceinline__ half from_f<half>(float v) {
  return __float2half_rn(v);
}
#if defined(FP4_SM90_OUT_F32)
template <>
__device__ __forceinline__ float to_f<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ float from_f<float>(float v) {
  return v;
}
#endif
__device__ __forceinline__ float fin_ld_w(const void* w, uint8_t w_dtype, int flat) {
  if (w == nullptr) return 1.f;
  if (w_dtype == 0) return __ldg(static_cast<const float*>(w) + flat);
  if (w_dtype == 1) return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(w) + flat));
  return __half2float(__ldg(static_cast<const half*>(w) + flat));
}
__device__ __forceinline__ uint16_t bits(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }
__device__ __forceinline__ uint16_t bits(half v) { return __half_as_ushort(v); }
// bits(from_f<T>(lo)) | bits(from_f<T>(hi)) << 16 in one cvt; the asm keeps the pair in one
// register instead of letting the compiler split it back into two 16-bit values.
template <class T>
__device__ __forceinline__ uint32_t bits2(float lo, float hi);
template <>
__device__ __forceinline__ uint32_t bits2<__nv_bfloat16>(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
template <>
__device__ __forceinline__ uint32_t bits2<half>(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
template <class T>
__device__ __forceinline__ float round_x(float v) {
  return to_f<T>(from_f<T>(v));
}
__device__ __forceinline__ float2 to_f2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ float2 to_f2(half2 v) { return __half22float2(v); }

// FP32 product with FTZ, as the -use_fast_math SM100+ modules compute it.
__device__ __forceinline__ float mul_ftz(float a, float b) {
  float r;
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// max(x, 0) that keeps NaN (the per-token Relu2 reference).
__device__ __forceinline__ float max0_nan(float x) {
  float r;
  asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(x));
  return r;
}
// Activation functions of the cutlass_fused_moe adaptors (CUTLASS Sigmoid / SiLu / GELU /
// GELU_taylor<float>; expf as __expf, the -use_fast_math lowering).
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigm(x); }
__device__ __forceinline__ float gelu(float x) {
  return 0.5f * x * (1.f + erff(x * 0.70710678118654752440f));
}
__device__ __forceinline__ float gelu_taylor(float z) {
  constexpr float k0 = 0.7978845608028654f;
  constexpr float k1 = k0 * 0.044715f;
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z * fmaf(k1 * z, z, k0)));
  return 0.5f * fmaf(z, t, z);
}
// tanh z as sigmoid(2 z) 2 - 1 (SituAdaptor).
__device__ __forceinline__ float tanh_sg(float z) { return sigm(z * 2.f) * 2.f + -1.f; }

// Per-expert activation parameters (ActivationParams of cutlass_fused_moe): x, y and z are
// FP32 [E_local] each; a null one keeps the adaptor default:
//   SwigluBias: alpha x 1, beta y 0, limit z inf     SwigluStep: limit z 7
//   PowLU: m x 2.5, limit z inf                      ClampedRelu2: limit z (required)
//   SiTU: beta x 4, linear beta y 25, limit z inf (TRT-LLM's: the gate from above, the linear
//   both ways)
// Swiglu, Geglu, GegluTanh and the plain activations take none (GLUAdaptor / IdentityAdaptor).
struct ActQ {
  float x, y, z;
};
__device__ __forceinline__ ActQ act_params(int act, const float* px, const float* py,
                                           const float* pz, int e) {
  ActQ q{1.f, 0.f, __int_as_float(0x7f800000)};
  if (act == int(Act::SwigluStep)) q.z = 7.f;
  if (act == int(Act::PowLU)) q.x = 2.5f;
  if (act == int(Act::Situ)) {
    q.x = 4.f;
    q.y = 25.f;
  }
  if (px != nullptr) q.x = px[e];
  if (py != nullptr) q.y = py[e];
  if (pz != nullptr) q.z = pz[e];
  return q;
}

// Gated activation of gate g and linear u. ACT < 0: the activation is read at run time.
template <int ACT>
__device__ __forceinline__ float act_gated(int act_rt, float g, float u, ActQ q) {
  const int act = ACT >= 0 ? ACT : act_rt;
  switch (act) {
    case int(Act::Swiglu):
      return silu(g) * u;
    case int(Act::Geglu):
      return gelu(g) * u;
    case int(Act::GegluTanh):
      return gelu_taylor(g) * u;
    case int(Act::SwigluBias): {
      const float gc = fminf(g, q.z);
      return gc * sigm(gc * q.x) * (fmaxf(fminf(u, q.z), -q.z) + q.y);
    }
    case int(Act::SwigluStep):
      return fminf(silu(g), q.z) * fmaxf(fminf(u, q.z), -q.z);
    case int(Act::PowLU): {
      const float s = 1.f / (1.f + __expf(-g));
      const float a = g > 0.f ? __powf(g, q.x / (sqrtf(g) + 1.f)) * s : g * s;
      return fminf(a, q.z) * fmaxf(fminf(u, q.z), -q.z);
    }
    case int(Act::Situ): {
      if (q.z != __int_as_float(0x7f800000)) {
        g = fminf(g, q.z);
        u = fmaxf(fminf(u, q.z), -q.z);
      }
      // y inf (no linear scale): the linear branch is u
      const float lin = q.y == __int_as_float(0x7f800000) ? u : tanh_sg(u * (1.f / q.y)) * q.y;
      return (tanh_sg(g * (1.f / q.x)) * sigm(g) * q.x) * lin;
    }
    default:  // not a gated activation: the host rejects it
      return __int_as_float(0x7fffffff);
  }
}

// Non-gated activation; pt: the per-token reference (Relu2 keeps NaN).
template <int ACT>
__device__ __forceinline__ float act_plain(int act_rt, float g, ActQ q, bool pt) {
  const int act = ACT >= 0 ? ACT : act_rt;
  switch (act) {
    case int(Act::Gelu):
      return gelu(g);
    case int(Act::Relu):
      return fmaxf(g, 0.f);
    case int(Act::Silu):
      return silu(g);
    case int(Act::Identity):
      return g;
    case int(Act::Relu2): {
      const float r = pt ? max0_nan(g) : fmaxf(g, 0.f);
      return mul_ftz(r, r);
    }
    case int(Act::ClampedRelu2): {
      const float t = tanhf(fmaxf(g, 0.f) * (1.f / q.z)) * q.z;
      return t * t;
    }
    default:  // gated or invalid activation: the host rejects it
      return __int_as_float(0x7fffffff);
  }
}

#if defined(FP4_SM90_W4A16_REF)
// W4A16 (BF16 activations x NVFP4 weights) epilogue arithmetic: the PTX operation order of the
// split-kernel reference (tests/moe_ep/test_helpers/w4a16_reference.py, _activation_kernel), each
// operation an explicit-rounding asm so that neither -use_fast_math's FTZ products nor FMA
// contraction change a bit. The constants not in the reference's PTX text are the host's
// (EpiArgs::w4a16_c), rounded from double to FP32 there.
namespace w4 {
__device__ __forceinline__ float mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float sub(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float fma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float min_nan(float a, float b) {
  float r;
  asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float max_nan(float a, float b) {
  float r;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float neg(float a) {
  float r;
  asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float ex2(float a) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float rcp(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
// Bit patterns of the reference's PTX immediates.
__device__ __forceinline__ float imm(uint32_t bits) { return __uint_as_float(bits); }
constexpr uint32_t kOne = 0x3F800000u, kTwo = 0x40000000u, kMinusOne = 0xBF800000u,
                   kNegTwo = 0xC0000000u, kHalf = 0x3F000000u;
constexpr uint32_t kLog2e = 0x3FB8AA3Bu;      // float(log2 e)
constexpr uint32_t kNegLog2e = 0xBFB8AA3Bu;   // float(-log2 e)
constexpr uint32_t kNeg2Log2e = 0xC038AA3Bu;  // float(-2 log2 e)
constexpr uint32_t kGeluCubic = 0x3D372713u;  // float(0.044715)
constexpr uint32_t kGeluScale = 0x3F4C422Au;  // float(0.7978845608028654)

// 1 / (1 + 2^e) for e already multiplied by its log2(e) factor: ex2, add, rcp as the reference.
__device__ __forceinline__ float sigmoid_of(float neg_scaled) {
  return rcp(add(ex2(neg_scaled), imm(kOne)));
}
// SiTU's tanh_asm: beta tanh(v / beta) as 2 / (1 + 2^(-2 log2e v / beta)) - 1.
__device__ __forceinline__ float situ_tanh(float v, float beta, float inv_beta) {
  const float x = mul(mul(v, inv_beta), imm(kNeg2Log2e));
  const float r = sub(mul(sigmoid_of(x), imm(kTwo)), imm(kOne));
  return mul(beta, r);
}

// Gated activation of gate g and linear u, ACT the module's activation; c, flags: EpiArgs.
template <int ACT>
__device__ __forceinline__ float act_gated(float g, float u, const float (&c)[4], uint8_t flags) {
  if constexpr (ACT == int(Act::Swiglu)) {
    if ((flags & kW4a16SwigluParams) != 0) {
      // c = {-alpha log2e, beta, limit}; the clamp is part of the parameterized SwiGLU only.
      g = min_nan(g, c[2]);
      u = max_nan(min_nan(u, c[2]), neg(c[2]));
      const float sg = sigmoid_of(mul(g, c[0]));
      return mul(mul(add(u, c[1]), g), sg);
    }
    const float sg = sigmoid_of(mul(g, imm(kNegLog2e)));
    return mul(u, mul(g, sg));
  } else if constexpr (ACT == int(Act::Situ)) {
    // c = {beta, 1 / beta, linear beta, 1 / linear beta}; never clamped.
    const float bounded = situ_tanh(g, c[0], c[1]);
    if ((flags & kW4a16SituLinear) != 0) u = situ_tanh(u, c[2], c[3]);
    const float sg = sigmoid_of(mul(g, imm(kNegLog2e)));
    return mul(u, mul(bounded, sg));
  } else if constexpr (ACT == int(Act::GegluTanh)) {
    float cubic = mul(g, imm(kGeluCubic));
    cubic = mul(cubic, g);
    float inner = fma(g, cubic, g);
    inner = mul(inner, imm(kGeluScale));
    float e = mul(inner, imm(kNegTwo));
    e = mul(e, imm(kLog2e));
    const float inverse = rcp(add(ex2(e), imm(kOne)));
    float bounded = fma(inverse, imm(kTwo), imm(kMinusOne));
    float half = mul(g, imm(kHalf));
    bounded = add(bounded, imm(kOne));
    half = mul(half, bounded);
    return mul(u, half);
  } else {  // not a W4A16 gated activation: the module builder and the host reject it
    return __int_as_float(0x7fffffff);
  }
}

// Non-gated activation: ReLU2 (max.f32 keeps no NaN, as the reference); Identity is GEMM2's.
template <int ACT>
__device__ __forceinline__ float act_plain(float v) {
  if constexpr (ACT == int(Act::Relu2)) {
    float r;
    asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(v));
    return mul(r, r);
  } else {  // not a W4A16 plain activation: the module builder and the host reject it
    return __int_as_float(0x7fffffff);
  }
}
}  // namespace w4
#endif

template <class T>
__device__ __forceinline__ tk::PackedVec<T, 16> packed16(uint4 a, uint4 b) {
  tk::PackedVec<T, 16> v;
  uint32_t* w = reinterpret_cast<uint32_t*>(&v);
  w[0] = a.x;
  w[1] = a.y;
  w[2] = a.z;
  w[3] = a.w;
  w[4] = b.x;
  w[5] = b.y;
  w[6] = b.z;
  w[7] = b.w;
  return v;
}

// Bit-identical to tk::fp32_to_e2m1_sw for all 2^32 float32 bit patterns (including ties-to-even,
// subnormals, +-0, +-inf, NaN), using FMA + integer rounding instead of the 7-SEL/4-ISETP ladder.
__device__ __forceinline__ uint32_t fp32_to_e2m1_ffma(float x) {
  uint32_t const bits = __float_as_uint(x);
  uint32_t const mag = bits & 0x7FFFFFFFu;
  uint32_t const lowc =
      __float_as_uint(__fmaf_rn(__uint_as_float(mag), 2.f, 8388608.f)) - 0x4B000000u;
  uint32_t const q = ((mag + 0x1FFFFFu + (mag >> 22 & 1u)) >> 22) - 252u;
  uint32_t const code = mag < 0x40000000u ? lowc : (q < 7u ? q : 7u);
  return (mag > 0x7F800000u ? 0u : (bits >> 28 & 0x8u)) | code;
}

// One 16-value NVFP4 block in one thread (cvt_warp_fp16_to_fp4 with 16 values a thread: no
// shuffles, and below SM100 bit-identical to the 8-value lane pairs). enc: encode scale;
// row_amax: the row's maximum |x| (per token) or 0. Writes code x SF as TO to o and the SF to sf.
template <uint8_t R, bool EXACT, class TI, class TO>
__device__ __forceinline__ uint64_t nvfp4_block(tk::PackedVec<TI, 16>& v, float enc, float row_amax,
                                                uint4 (&o)[2], uint8_t& sf) {
  sf = 0;
  uint64_t c;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
  if constexpr ((R & kRecipe4over6) == 0 && !EXACT) {
    auto localMax = tensorrt_llm::common::cuda_abs(v.elts[0]);
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      localMax =
          tensorrt_llm::common::cuda_max(localMax, tensorrt_llm::common::cuda_abs(v.elts[i]));
    }
    float const vecMax = float(tensorrt_llm::common::cuda_max(localMax.x, localMax.y));
    float const rcpEnc = tk::reciprocal_approximate_ftz(enc);
    float SFValue = tk::nvfp4_quantize_mul(
        enc, tk::nvfp4_quantize_mul(vecMax, tk::reciprocal_approximate_ftz(6.0f)));
#if __CUDA_ARCH__ < 890
    uint8_t const fp8SFVal = tk::fp32_to_e4m3_sw(SFValue);
    SFValue = tk::e4m3_to_fp32_sw(fp8SFVal);
#else
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    uint8_t const fp8SFVal = tmp.__x;
    SFValue = static_cast<float>(tmp);
#endif
    sf = fp8SFVal;
    float const outputScale =
        fp8SFVal != 0 ? tk::reciprocal_approximate_ftz(tk::nvfp4_quantize_mul(SFValue, rcpEnc))
                      : 0.0f;
    uint32_t lo32 = 0, hi32 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fp2 = to_f2(v.elts[i]);
      fp2.x = tk::nvfp4_quantize_mul(fp2.x, outputScale);
      fp2.y = tk::nvfp4_quantize_mul(fp2.y, outputScale);
      uint32_t const b = fp32_to_e2m1_ffma(fp2.x) | (fp32_to_e2m1_ffma(fp2.y) << 4);
      if (i < 4)
        lo32 |= b << (8 * i);
      else
        hi32 |= b << (8 * (i - 4));
    }
    c = uint64_t(lo32) | (uint64_t(hi32) << 32);
  } else
#endif
  {
    c = tk::cvt_warp_fp16_to_fp4<TI, 16, 16, false, EXACT, RecipeCfg<R>>(v, enc, &sf, row_amax);
  }
  if constexpr (std::is_same_v<TO, half>) {
    dequant16_f16_bytes(c, sf, o[0], o[1]);
  } else {
    const float s = tk::e4m3_to_fp32_sw(sf);
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const TO lo = from_f<TO>(tk::e2m1_to_fp32_sw(static_cast<uint32_t>(c >> (8 * i))) * s);
      const TO hi = from_f<TO>(tk::e2m1_to_fp32_sw(static_cast<uint32_t>(c >> (8 * i + 4))) * s);
      w[i] = bits(lo) | static_cast<uint32_t>(bits(hi)) << 16;
    }
    o[0] = make_uint4(w[0], w[1], w[2], w[3]);
    o[1] = make_uint4(w[4], w[5], w[6], w[7]);
  }
  return c;
}

__device__ __forceinline__ void wg_bar(int id) {
  asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}
__device__ __forceinline__ void sts16(uint32_t addr, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(addr), "h"(v) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

// Factor still on the accumulators when they reach the epilogue. dequant.cuh: the GEMM multiplies
// them by 2^fold (dq_fold_log2_fmt) first, so 1; a Cfg that leaves the fold to the epilogue
// states it as kAccScale (folded into alpha, exact: a power of two).
template <class C, class = void>
struct AccScale {
  static constexpr float value = 1.f;
};
template <class C>
struct AccScale<C, std::void_t<decltype(C::kAccScale)>> {
  static constexpr float value = C::kAccScale;
};

// Staging chunk Nc in {32, 16, 8} (at most N): the largest whose CTA shared memory
// (1024 alignment + stages x (A 9216 (CTA_M / 128) + B 256 N + barrier 16) + CTA_M Nc 2) fits
// kSmemLimit at Cfg::kStages; Cfg::kStagingN overrides it. 0: none fits.
template <class C, class = void>
struct StagingN {
  static constexpr int bytes(int nc) {
    return 1024 + C::kStages * (9216 * (C::kCtaM / 128) + 256 * C::kN + 16) + C::kCtaM * nc * 2;
  }
  static constexpr int pick() {
    for (int nc = 32; nc >= 8; nc /= 2) {
      const int m = nc < C::kN ? nc : C::kN;
      if (C::kN % m != 0) continue;
      if (bytes(m) <= kSmemLimit) return m;
    }
    return 0;
  }
  static constexpr int value = pick();
};
template <class C>
struct StagingN<C, std::void_t<decltype(C::kStagingN)>> {
  static constexpr int value = C::kStagingN;
};

template <class C, class = void>
struct G2StagingN {
  static constexpr int value = 8;
};
template <class C>
struct G2StagingN<C, std::void_t<decltype(C::kG2StagingN)>> {
  static constexpr int value = C::kG2StagingN;
};

// Number of consumer warp groups executing the epilogue (2 or 4 for wgmma CTAs, 1 for 128-thread
// mma.sync decode CTAs). Falls back to C::kConsumerWarpGroups when present, else 2.
template <class C, class = void>
struct EpiWgsDefault {
  static constexpr int value = 2;
};
template <class C>
struct EpiWgsDefault<C, std::void_t<decltype(C::kConsumerWarpGroups)>> {
  static constexpr int value = C::kConsumerWarpGroups;
};
template <class C, class = void>
struct EpiWgs {
  static constexpr int value = EpiWgsDefault<C>::value;
};
template <class C>
struct EpiWgs<C, std::void_t<decltype(C::kEpiWgs)>> {
  static constexpr int value = C::kEpiWgs;
};

}  // namespace epi

// Epilogue of one (m-tile, n-tile) for consumer warp group wg (warp in [0, 4), lane). acc is the
// wgmma m64nNk16 F32 fragment (params.cuh / K3 contract):
//   acc[(mi (kN / 8) + j) 4 + v], v0 = (row lane / 4, column 8 j + 2 (lane % 4)), v1 = column + 1,
//   v2 = row + 8, v3 = both; kernel row m0 + wg kCtaM / 2 + 64 mi + 16 warp + row, expanded row
//   (token) p = n0 + column, valid for p < n0 + n_valid. Gated GEMM1: rows lane / 4 and
//   lane / 4 + 8 of a 16-row group b are gate[i] and up[i], i = 8 b + lane / 4.
// Output column: gated i (m0 / 2 based), else the kernel row; rows past ASrc::rows are not
// written. out_tiled: GEMM2 B tile `tile` of out_ld K values (the output columns, or a localized
// GEMM1's full K with out at its first K tile), padding written as 0; the last m-tile also zeroes
// the K range past its columns. Otherwise row-major [p, column] (out_ld).
// Synchronization: named barrier 1 + wg (128 threads) only, for the NVFP4 staging.
// Cfg::kCrossN (NVFP4 per-tensor GEMM1 whose output tiles are n2 rows, n2 != kN): out_tiled tiles
// are written per row at their n2 place (params.cuh CrossN) and only for the rows of the tile;
// the padding rows of the n2-tiles are prep's (prep_pad), everything else is as above.
template <class Cfg>
struct Epilogue {
  static constexpr Fq kFq = epi_fq(Cfg::kEpi);
  static constexpr uint8_t kRecipe = epi_recipe(Cfg::kEpi);
  static constexpr bool kGated = epi_gated(Cfg::kEpi);
  static constexpr bool kGemm2 = epi_gemm2(Cfg::kEpi);
  static constexpr bool kFqNvfp4 = kFq == Fq::kNvfp4;
  static_assert(kFq == Fq::kNone || kFqNvfp4, "MXFP8 / FP8 epilogue quantization is M6");
  static_assert(!kGemm2 || (!kGated && kFq == Fq::kNone), "GEMM2 writes plain rows");
  static_assert(!kFqNvfp4 || epi::kExactFixed,
                "the NVFP4 epilogue needs FLASHINFER_FP4_SM90_EXACT=0/1 (module builder)");
  static_assert(!Cfg::kCrossN || (kFqNvfp4 && !kGemm2), "cross n is the NVFP4 GEMM1 epilogue");

  static constexpr int kCtaM = Cfg::kCtaM;
  static constexpr int kN = Cfg::kN;
  static constexpr int kM64 = Cfg::kM64PerWarpGroup;
  static constexpr int kJ = kN / 8;
  static constexpr float kAccScale = epi::AccScale<Cfg>::value;
  // W4A16 on TRT-LLM's MXFP4 weights: trtllm_fp4_block_scale_moe's MxE2m1 x BF16 epilogue (its
  // FP32 biases, the per-expert parameterized SwiGLU, gemm1_lora_delta); the NVFP4 W4A16 kernels
  // compile without it.
  static constexpr bool kMxW4 = epi::kW4a16 && Cfg::kAFmt == AFmt::kMxfp4TrtllmShuffled;
  static constexpr int kEpiWgs = epi::EpiWgs<Cfg>::value;
  // NVFP4 staging: per warp group kNc tokens x kWgCols output columns (16-bit), 16-byte units
  // XOR-swizzled by token.
  static constexpr int kWgCols = kGated ? kCtaM / (2 * kEpiWgs) : kCtaM / kEpiWgs;
  static constexpr int kUnits = kWgCols / 8;
  static constexpr int kBlocks = kWgCols / 16;
  static constexpr int kNc = kFqNvfp4 ? epi::StagingN<Cfg>::value : 0;
  static_assert(!kFqNvfp4 || (kNc >= 8 && kNc % 8 == 0), "no staging chunk fits");
  static constexpr bool kG2VecStore =
      kGemm2 && !kFqNvfp4 && !epi::kW4a16 && !Cfg::kRaw && !Cfg::kQ8;
  static constexpr int kG2Nc = kG2VecStore ? epi::G2StagingN<Cfg>::value : 0;
  // CTA staging bytes (all consumer warp groups), 16-byte aligned by the caller.
  static constexpr int kStagingBytes =
      kFqNvfp4 ? kEpiWgs * kWgCols * kNc * 2 : (kG2VecStore ? kEpiWgs * kWgCols * kG2Nc * 2 : 0);

  __device__ static void apply(const float (&acc)[Cfg::kAccPerThread], const GemmArgs& args,
                               int expert, int m0, int tile, int n0, int n_valid, int wg, int warp,
                               int lane, uint32_t staging_smem) {
#if defined(FP4_SM90_OUT_F32)
    // A dense module of its own (row-major FP32 output): out_f16 is not read.
    run<float>(acc, args, expert, m0, tile, n0, n_valid, wg, warp, lane, staging_smem);
#else
    if constexpr (kFqNvfp4) {
      using T = std::conditional_t<Cfg::kF16, half, __nv_bfloat16>;
      run<T>(acc, args, expert, m0, tile, n0, n_valid, wg, warp, lane, staging_smem);
    } else if (args.epi.out_f16) {
      run<half>(acc, args, expert, m0, tile, n0, n_valid, wg, warp, lane, staging_smem);
    } else {
      run<__nv_bfloat16>(acc, args, expert, m0, tile, n0, n_valid, wg, warp, lane, staging_smem);
    }
#endif
  }

 private:
  template <class T>
  __device__ static void run(const float (&acc)[Cfg::kAccPerThread], const GemmArgs& args,
                             int expert, int m0, int tile, int n0, int n_valid, int wg, int warp,
                             int lane, uint32_t staging_smem) {
    const EpiArgs& ep = args.epi;
    // The host checks ep.act against the module's FP4_SM90_ACT; the NVFP4 GEMM1 output
    // quantization runs per tensor only (per-token recipes quantize in row_quant), so
    // tok_scale is null there. No __trap() in the consumer: it caps its registers at 168.
    const int rows = args.a.rows;
    const int ncols = kGated ? rows / 2 : rows;
    const int k_tiles = (static_cast<int>(ep.out_ld) + 127) / 128;  // out_tiled
    const int kp = (ncols + 127) / 128 * 128;
    const float alpha = ep.alpha != nullptr ? ep.alpha[expert] : 1.f;
    // b_gather_fp4 (tiled == 2) emits fold7 B values (scaled by 2^-7), so fold 2^7 into acc_scale.
    const float acc_scale = (!kGemm2 && args.b.tiled == 2) ? (kAccScale * 128.f) : kAccScale;
    const float a = alpha * acc_scale;
    // alpha1 [E, 2]: the linear (up) half's own alpha (host: gated, no per-token scales)
    const float alpha_up = kGated && ep.alpha_up != nullptr ? ep.alpha_up[expert] : alpha;
    const float a_up = alpha_up * acc_scale;
    constexpr bool kAllowPt = !kFqNvfp4;
    const bool pt = kAllowPt && (ep.tok_scale != nullptr);
    const int act = ep.act;
    const epi::ActQ q = kGemm2 ? epi::ActQ{1.f, 0.f, 0.f}
                               : epi::act_params(act, ep.act_x, ep.act_y, ep.act_z, expert);
    const void* const bias = ep.bias;
    // gemm1_lora_delta: compiled into the gated GEMM1, per tensor or per token
    constexpr bool kLora = kGated && (!epi::kW4a16 || kMxW4);
    const __nv_bfloat16* const lora = kLora ? static_cast<const __nv_bfloat16*>(ep.lora) : nullptr;
    const int64_t bias0 = static_cast<int64_t>(expert) * rows;
    const int lr = lane >> 2, lc = (lane & 3) * 2;
    const int p_end = n0 + n_valid;
    // Output column of mi = 0 (gated) or mi = 0, row lane / 4 (plain).
    const int col0 =
        kGated ? (m0 >> 1) + wg * kWgCols + 8 * warp + lr : m0 + wg * kWgCols + 16 * warp + lr;
    char* const outb = static_cast<char*>(ep.out);
    // Cross n: n2-tile 0 of the expert's list, the n2 shift, and the expert row of this n-tile's
    // first row; output row p = n0 + r is row off of the expert.
    [[maybe_unused]] int cx_base = 0, cx_shift = 0, cx_off0 = 0;
    if constexpr (Cfg::kCrossN) {
      cx_base = __ldg(args.cross.expert_tile_base2 + expert);
      cx_shift = args.cross.n2_shift;
      cx_off0 = n0 - __ldg(args.sched.expert_offset + expert);
    }

    // Bias of [mi][0] gate, [mi][1] up (gated) or [mi][half] for columns + 8 half (plain). BF16
    // or FP16 (ep.bias_f16): the logical rows, gated [up; gate] halves. TRT-LLM's
    // (ep.bias_trtllm): FP32 on the weight's rows (w3/w1 interleave, shuffle) in accumulator
    // units, so x alpha (W4A16's generic module, epi::kBiasOut: output units).
    float bb[kM64][2];
#pragma unroll
    for (int mi = 0; mi < kM64; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = kGated ? col0 + 32 * mi : col0 + 64 * mi + 8 * h;
        if (bias == nullptr || c >= ncols) {
          bb[mi][h] = 0.f;
        } else if (ep.bias_trtllm) {
          const int q = kGated ? 2 * c + (h == 0 ? 1 : 0) : c;
          bb[mi][h] = static_cast<const float*>(bias)[bias0 + trtllm_perm(q)] * (epi::kBiasOut ? 1.f
                                                                                 : kGated && h == 1
                                                                                     ? alpha_up
                                                                                     : alpha);
        } else {
          const int64_t o = bias0 + (kGated && h == 0 ? int64_t(ncols) + c : int64_t(c));
          bb[mi][h] = ep.bias_f16
                          ? epi::to_f<half>(static_cast<const half*>(bias)[o])
                          : epi::to_f<__nv_bfloat16>(static_cast<const __nv_bfloat16*>(bias)[o]);
        }
      }

    // TRT-LLM's MxE2m1 x BF16 SwiGLU as its kernels: always parameterized and clamped, alpha x,
    // beta y and limit z per expert (null: 1, 0, FLT_MAX), alpha log2(e) on the device, negated.
#if defined(FP4_SM90_W4A16_REF)
    float mx_c[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (kMxW4 && kGated) {
      mx_c[0] = epi::w4::neg(epi::w4::mul(q.x, epi::w4::imm(epi::w4::kLog2e)));
      mx_c[1] = q.y;
      mx_c[2] = ep.act_z != nullptr ? q.z : FLT_MAX;
    }
#endif

    // Value before the activation (rs: alpha x s of the row, per token; up: the linear half).
    auto pre = [&](float v, float rs, bool up = false) {
#if defined(FP4_SM90_W4A16_REF)
      // (acc x 2^fold) x alpha, two explicit mul.rn: the reference's result.mul_(alpha). The
      // fused finalize's GEMM2 (tok_scale: routing weights) takes acc x (alpha x weight) (rs).
      if constexpr (kAccScale != 1.f) v = epi::w4::mul(v, kAccScale);
      return epi::w4::mul(v, pt ? rs : up ? alpha_up : alpha);
#else
      if constexpr (kGemm2) {
        return pt ? epi::mul_ftz(v * acc_scale, rs) : v * a;
      } else if constexpr (kFqNvfp4) {
        const float s = up ? a_up : a;
        return epi::round_x<T>(v * s);
      } else {
        if (pt) return epi::round_x<T>(epi::mul_ftz(v * acc_scale, rs));
        const float s = up ? a_up : a;
        return v * s;
      }
#endif
    };
    auto add_bias = [&](float x, float b) {
#if defined(FP4_SM90_W4A16_REF)
      if constexpr (!kMxW4) return x;  // the host rejects a bias on NVFP4 weights
      return bias != nullptr ? epi::w4::add(x, b) : x;
#else
      return bias != nullptr ? x + b : x;
#endif
    };
    // (n-tile row r, output column c)
    auto gated_value = [&](float gv, float uv, float rs, int mi, int r, int c) {
      float g = add_bias(pre(gv, rs), bb[mi][0]), u = add_bias(pre(uv, rs, true), bb[mi][1]);
      // The [up; gate] row of the output row's (token, slot), in output units as the
      // reference and the SM8x path add it.
      if (lora != nullptr) {
        const __nv_bfloat16* d = lora + __ldg(ep.lora_row + n0 + r) * ep.lora_ld + c;
        u += epi::to_f<__nv_bfloat16>(d[0]);
        g += epi::to_f<__nv_bfloat16>(d[ep.lora_half]);
      }
#if defined(FP4_SM90_W4A16_REF)
      if constexpr (kMxW4)
        return epi::w4::act_gated<epi::kActFixed>(g, u, mx_c, kW4a16SwigluParams);
      return epi::w4::act_gated<epi::kActFixed>(g, u, ep.w4a16_c, ep.w4a16_flags);
#else
      return epi::act_gated<epi::kActFixed>(act, g, u, q);
#endif
    };
    auto plain_value = [&](float v, float rs, int mi, int h) {
      const float x = add_bias(pre(v, rs), bb[mi][h]);
      if constexpr (kGemm2) return x;
#if defined(FP4_SM90_W4A16_REF)
      return epi::w4::act_plain<epi::kActFixed>(x);
#else
      return epi::act_plain<epi::kActFixed>(act, x, q, pt);
#endif
    };
    // One 16-bit output at (column c, n-tile row r), times GEMM1's out_scale of the expert.
    const float os = !kGemm2 && ep.out_scale != nullptr ? __ldg(ep.out_scale + expert) : 1.f;
    // W4A16: the host rejects out_scale, and y x 1 under -use_fast_math is a flushing mul.ftz
    auto scaled = [&](float y) {
      if constexpr (epi::kW4a16 || kGemm2) return y;
      return y * os;
    };
    auto put = [&](int c, int r, bool ok, float y) {
      if (ep.out_tiled) {
        if (c < kp)
          *reinterpret_cast<T*>(outb + b_tile_byte(tile, k_tiles, c >> 7, (c >> 6) & 1, kN, r,
                                                   c & 63)) = epi::from_f<T>(ok ? scaled(y) : 0.f);
      } else if (ok) {
        static_cast<T*>(ep.out)[static_cast<int64_t>(n0 + r) * ep.out_ld + c] =
            epi::from_f<T>(scaled(y));
      }
    };

    if constexpr (!kFqNvfp4) {
      constexpr bool kAllowFinRed = kG2VecStore && std::is_same_v<T, __nv_bfloat16>;
      if constexpr (kAllowFinRed) {
        static_assert(kWgCols == fin_red_wg_cols(kCtaM),
                      "fin_red_wg_cols must match GEMM2 Epilogue kWgCols");
      }
      bool fin_red = false;
      if constexpr (kAllowFinRed) fin_red = (ep.out_tiled == 2);
      bool g2_done = false;
      if constexpr (kG2VecStore) {
        const int wcol0 = m0 + wg * kWgCols;
        const bool g2_vec_ok = (!ep.out_tiled || (kAllowFinRed && fin_red)) &&
                               (wcol0 + kWgCols <= ncols) && (ep.out_ld % 8 == 0) &&
                               ((reinterpret_cast<uintptr_t>(ep.out) & 15) == 0);
        if (g2_vec_ok) {
          g2_done = true;
          const uint32_t st = staging_smem + wg * (kWgCols * kG2Nc * 2);
          const int tid = warp * 32 + lane;
          constexpr int kChunks = kWgCols / 8;
          constexpr int kJPerBlk = kG2Nc / 8;
          constexpr int kG2Chunks = (kN + kG2Nc - 1) / kG2Nc;
          const bool odd_lr = (lr & 1) != 0;
          const int col_pair_base = 16 * warp + (lr & ~1);
          auto store_g2_chunk = [&](int jb, int ch_rows) {
#pragma unroll 1
            for (int it = tid; it < ch_rows * kChunks; it += 128) {
              const int tl = it / kChunks, ch = it % kChunks;
              const int r = jb * kG2Nc + tl;
              if (n0 + r < p_end) {
                const uint32_t row = st + uint32_t(tl * (kWgCols * 2));
                const uint4 v = epi::lds128(row + ((ch ^ (tl & 7)) << 4));
                *reinterpret_cast<uint4*>(static_cast<T*>(ep.out) +
                                          static_cast<int64_t>(n0 + r) * ep.out_ld + wcol0 +
                                          ch * 8) = v;
              }
            }
          };
          constexpr bool kSplitG2Fast = !(kCtaM == 512 && kN >= 48);
          if (kSplitG2Fast && !pt && bias == nullptr && !fin_red) {
            // Common NVFP4 MoE GEMM2 fast path: hoist !pt, !bias, and !fin_red outside the
            // unrolled chunk loop to eliminate per-element predicated loads, branches, and REDG.
#pragma unroll
            for (int jb = 0; jb < kG2Chunks; ++jb) {
              epi::wg_bar(1 + wg);
#pragma unroll
              for (int jj = 0; jj < kJPerBlk; ++jj) {
                const int j = jb * kJPerBlk + jj;
                if (j < kJ) {
                  const int tl = 8 * jj + lc + (lr & 1);
                  const uint32_t row = st + uint32_t(tl * (kWgCols * 2));
#pragma unroll
                  for (int mi = 0; mi < kM64; ++mi)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                      const int idx = (mi * kJ + j) * 4 + 2 * hh;
                      const float v0 = acc[idx] * a;
                      const float v1 = acc[idx + 1] * a;
                      const float peer = __shfl_xor_sync(0xFFFFFFFFu, odd_lr ? v0 : v1, 4);
                      const float c_even = odd_lr ? peer : v0;
                      const float c_odd = odd_lr ? v1 : peer;
                      const int col_pair = 64 * mi + col_pair_base + 8 * hh;
                      ptx::sts32(row + (((col_pair >> 3) ^ (tl & 7)) << 4) + (col_pair & 7) * 2,
                                 epi::bits2<T>(c_even, c_odd));
                    }
                }
              }
              epi::wg_bar(1 + wg);
              const int ch_rows = (jb + 1) * kG2Nc <= kN ? kG2Nc : (kN - jb * kG2Nc);
              store_g2_chunk(jb, ch_rows);
            }
          } else {
#pragma unroll
            for (int jb = 0; jb < kG2Chunks; ++jb) {
              epi::wg_bar(1 + wg);
#pragma unroll
              for (int jj = 0; jj < kJPerBlk; ++jj) {
                const int j = jb * kJPerBlk + jj;
                if (j < kJ) {
                  const int r0 = 8 * j + lc;
                  const int r1 = r0 + 1;
                  const bool pv0 = n0 + r0 < p_end;
                  const bool pv1 = n0 + r1 < p_end;
                  const float rs0 = (pt && pv0) ? epi::mul_ftz(alpha, ep.tok_scale[n0 + r0]) : 0.f;
                  const float rs1 = (pt && pv1) ? epi::mul_ftz(alpha, ep.tok_scale[n0 + r1]) : 0.f;
                  float wk0 = 1.f, wk1 = 1.f;
                  if constexpr (kAllowFinRed) {
                    if (fin_red) {
                      if (pv0) {
                        wk0 = epi::fin_ld_w(ep.fin_weights, ep.fin_w_dtype,
                                            __ldg(ep.fin_perm + n0 + r0));
                      }
                      if (pv1) {
                        wk1 = epi::fin_ld_w(ep.fin_weights, ep.fin_w_dtype,
                                            __ldg(ep.fin_perm + n0 + r1));
                      }
                    }
                  }
                  const int tl = 8 * jj + lc + (lr & 1);
                  const uint32_t row = st + uint32_t(tl * (kWgCols * 2));
#pragma unroll
                  for (int mi = 0; mi < kM64; ++mi)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                      const int idx = (mi * kJ + j) * 4 + 2 * hh;
                      float v0 = scaled(plain_value(acc[idx], rs0, mi, hh));
                      float v1 = scaled(plain_value(acc[idx + 1], rs1, mi, hh));
                      if constexpr (kAllowFinRed) {
                        if (fin_red) {
                          v0 *= wk0;
                          v1 *= wk1;
                        }
                      }
                      // Transpose 2x2 (col_even/odd x tok_even/odd) across lane ^ 4 so every thread
                      // writes two adjacent columns of one token with conflict-free 32-bit STS.
                      const float peer = __shfl_xor_sync(0xFFFFFFFFu, odd_lr ? v0 : v1, 4);
                      const float c_even = odd_lr ? peer : v0;
                      const float c_odd = odd_lr ? v1 : peer;
                      const int col_pair = 64 * mi + col_pair_base + 8 * hh;
                      ptx::sts32(row + (((col_pair >> 3) ^ (tl & 7)) << 4) + (col_pair & 7) * 2,
                                 epi::bits2<T>(c_even, c_odd));
                    }
                }
              }
              epi::wg_bar(1 + wg);
              const int ch_rows = (jb + 1) * kG2Nc <= kN ? kG2Nc : (kN - jb * kG2Nc);
              if constexpr (kAllowFinRed) {
                if (fin_red) {
#pragma unroll 1
                  for (int it = tid; it < ch_rows * kChunks; it += 128) {
                    const int tl = it / kChunks, ch = it % kChunks;
                    const int r = jb * kG2Nc + tl;
                    if (n0 + r < p_end) {
                      const uint32_t row = st + uint32_t(tl * (kWgCols * 2));
                      const uint4 v = epi::lds128(row + ((ch ^ (tl & 7)) << 4));
                      const int tok = __ldg(ep.fin_perm + n0 + r) / ep.fin_top_k;
                      ptx::red_add_bf16x8(static_cast<T*>(ep.out) +
                                              static_cast<int64_t>(tok) * ep.out_ld + wcol0 +
                                              ch * 8,
                                          v);
                    }
                  }
                  continue;
                }
              }
              store_g2_chunk(jb, ch_rows);
            }
          }
        }
      }
      // The fused finalize stores whole warp groups above; a group past ncols has nothing to write.
      if (!g2_done && !fin_red) {
#pragma unroll
        for (int j = 0; j < kJ; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = 8 * j + lc + h;
            const bool pv = n0 + r < p_end;
#if defined(FP4_SM90_W4A16_REF)
            const float rs = pt && pv ? epi::w4::mul(alpha, ep.tok_scale[n0 + r]) : 0.f;
#else
            const float rs = pt && pv ? epi::mul_ftz(alpha, ep.tok_scale[n0 + r]) : 0.f;
#endif
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              if constexpr (kGated) {
                const int c = col0 + 32 * mi;
                const bool ok = pv && c < ncols;
                const float y = ok ? gated_value(acc[(mi * kJ + j) * 4 + h],
                                                 acc[(mi * kJ + j) * 4 + 2 + h], rs, mi, r, c)
                                   : 0.f;
                put(c, r, ok, y);
              } else {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  const int c = col0 + 64 * mi + 8 * hh;
                  const bool ok = pv && c < ncols;
                  const float y =
                      ok ? plain_value(acc[(mi * kJ + j) * 4 + 2 * hh + h], rs, mi, hh) : 0.f;
                  put(c, r, ok, y);
                }
              }
            }
          }
      }
    } else {
      // Stage kNc tokens of T(y) per chunk, then one thread per (token, 16-column block).
      const int wcol0 = kGated ? (m0 >> 1) + wg * kWgCols : m0 + wg * kWgCols;
      const uint32_t st = staging_smem + wg * (kUnits * 16 * kNc);
      const int tid = warp * 32 + lane;
      // 16 values from column c0 into row n0 + r of a row-major T matrix, cut at ncols.
      auto store16 = [&](T* base, int64_t ld, int c0, int r, const uint4(&o)[2]) {
        T* dst = base + static_cast<int64_t>(n0 + r) * ld + c0;
        if (c0 + 16 <= ncols && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
          reinterpret_cast<uint4*>(dst)[0] = o[0];
          reinterpret_cast<uint4*>(dst)[1] = o[1];
        } else {
          const uint32_t w[8] = {o[0].x, o[0].y, o[0].z, o[0].w, o[1].x, o[1].y, o[1].z, o[1].w};
#pragma unroll
          for (int i = 0; i < 16; ++i)
            if (c0 + i < ncols) {
              const uint16_t b = static_cast<uint16_t>(w[i / 2] >> (16 * (i % 2)));
              reinterpret_cast<uint16_t*>(dst)[i] = b;
            }
        }
      };
      auto put16 = [&](int c0, int r, bool ok, const uint4(&o)[2]) {
        if constexpr (Cfg::kCrossN) {
          // Rows of this n-tile only (o is 0 past the columns: their K padding); the rest of a
          // destination tile is not ours.
          if (n0 + r < p_end && c0 < kp) {
            const int off = cx_off0 + r;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const int c = c0 + 8 * u;
              *reinterpret_cast<uint4*>(
                  outb + b_tile_byte(cx_base + (off >> cx_shift), k_tiles, c >> 7, (c >> 6) & 1,
                                     1 << cx_shift, off & ((1 << cx_shift) - 1), c & 63)) = o[u];
            }
          }
        } else if (ep.out_tiled) {
          if (c0 < kp) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const int c = c0 + 8 * u;
              *reinterpret_cast<uint4*>(
                  outb + b_tile_byte(tile, k_tiles, c >> 7, (c >> 6) & 1, kN, r, c & 63)) = o[u];
            }
          }
        } else if (ok) {
          store16(static_cast<T*>(ep.out), ep.out_ld, c0, r, o);
        }
      };
      T* const act_out = kLora ? static_cast<T*>(ep.act_out) : nullptr;
      // T(y) of every output this thread owns, tokens h = 0 / 1 packed in one register: made
      // before the chunk loop, so the fp32 accumulators are dead when the first chunk quantizes
      // and the staged values hold half their registers. Hoist the common no-lora/no-bias/interior
      // check outside the unrolled loop so ptxas does not emit predicated-off lora/bias/bounds
      // instructions for every element.
      uint32_t yp[kGated ? kM64 * kJ : kM64 * kJ * 2];
      if constexpr (kGated) {
        if (lora == nullptr && bias == nullptr) {
          if (n0 + kN <= p_end && wcol0 + kWgCols <= ncols) {
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                const int idx = (mi * kJ + j) * 4;
                const float g0 = epi::round_x<T>(acc[idx] * a);
                const float u0 = epi::round_x<T>(acc[idx + 2] * a_up);
                const float g1 = epi::round_x<T>(acc[idx + 1] * a);
                const float u1 = epi::round_x<T>(acc[idx + 3] * a_up);
                yp[mi * kJ + j] = epi::bits2<T>(epi::act_gated<epi::kActFixed>(act, g0, u0, q),
                                                epi::act_gated<epi::kActFixed>(act, g1, u1, q));
              }
            }
          } else {
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
              const bool pv0 = n0 + 8 * j + lc < p_end, pv1 = n0 + 8 * j + lc + 1 < p_end;
#pragma unroll
              for (int mi = 0; mi < kM64; ++mi) {
                const int idx = (mi * kJ + j) * 4;
                const bool ok = wcol0 + 32 * mi + 8 * warp + lr < ncols;
                float y0 = 0.f, y1 = 0.f;
                if (ok && pv0) {
                  y0 = epi::act_gated<epi::kActFixed>(act, epi::round_x<T>(acc[idx] * a),
                                                      epi::round_x<T>(acc[idx + 2] * a_up), q);
                }
                if (ok && pv1) {
                  y1 = epi::act_gated<epi::kActFixed>(act, epi::round_x<T>(acc[idx + 1] * a),
                                                      epi::round_x<T>(acc[idx + 3] * a_up), q);
                }
                yp[mi * kJ + j] = epi::bits2<T>(y0, y1);
              }
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < kJ; ++j) {
            const bool pv0 = n0 + 8 * j + lc < p_end, pv1 = n0 + 8 * j + lc + 1 < p_end;
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
              const int idx = (mi * kJ + j) * 4;
              const int c = wcol0 + 32 * mi + 8 * warp + lr, r = 8 * j + lc;
              const bool ok = c < ncols;
              yp[mi * kJ + j] = epi::bits2<T>(
                  ok && pv0 ? gated_value(acc[idx], acc[idx + 2], 0.f, mi, r, c) : 0.f,
                  ok && pv1 ? gated_value(acc[idx + 1], acc[idx + 3], 0.f, mi, r + 1, c) : 0.f);
            }
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < kJ; ++j) {
          const bool pv0 = n0 + 8 * j + lc < p_end, pv1 = n0 + 8 * j + lc + 1 < p_end;
#pragma unroll
          for (int mi = 0; mi < kM64; ++mi) {
            const int idx = (mi * kJ + j) * 4;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const bool ok = wcol0 + 64 * mi + 16 * warp + lr + 8 * hh < ncols;
              yp[(mi * kJ + j) * 2 + hh] =
                  epi::bits2<T>(ok && pv0 ? plain_value(acc[idx + 2 * hh], 0.f, mi, hh) : 0.f,
                                ok && pv1 ? plain_value(acc[idx + 2 * hh + 1], 0.f, mi, hh) : 0.f);
            }
          }
        }
      }
      constexpr int kChChunks = (kN + kNc - 1) / kNc;
      const bool odd_lr = (lr & 1) != 0;
      const float fq_global =
          ep.fq_global != nullptr ? __ldg(ep.fq_global + (ep.fq_per_expert ? expert : 0)) : 1.f;
#pragma unroll
      for (int ch = 0; ch < kChChunks; ++ch) {
        epi::wg_bar(1 + wg);  // the previous chunk (or tile) has been read
#pragma unroll
        for (int jj = 0; jj < kNc / 8; ++jj) {
          const int j = ch * (kNc / 8) + jj;
          if (j < kJ) {
            const int tl = 8 * jj + lc + (lr & 1);
            const uint32_t row = st + tl * (kUnits * 16);
#pragma unroll
            for (int mi = 0; mi < kM64; ++mi) {
#pragma unroll
              for (int hh = 0; hh < (kGated ? 1 : 2); ++hh) {
                const int col_pair = kGated ? (32 * mi + 8 * warp + (lr & ~1))
                                            : (64 * mi + 16 * warp + (lr & ~1) + 8 * hh);
                const int i = kGated ? mi * kJ + j : (mi * kJ + j) * 2 + hh;
                const uint32_t v = yp[i];
                const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                const uint32_t pair =
                    odd_lr ? ptx::prmt(peer, v, 0x7632u) : ptx::prmt(v, peer, 0x5410u);
                ptx::sts32(row + (((col_pair >> 3) ^ (tl % kUnits)) << 4) + (col_pair & 7) * 2,
                           pair);
              }
            }
          }
        }
        epi::wg_bar(1 + wg);
        const int ch_rows = (ch + 1) * kNc <= kN ? kNc : (kN - ch * kNc);
        for (int it = tid; it < ch_rows * kBlocks; it += 128) {
          const int tl = it / kBlocks, blk = it % kBlocks;
          const int r = ch * kNc + tl, c0 = wcol0 + 16 * blk;
          const bool ok = n0 + r < p_end && c0 < ncols;
          uint4 o[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
          if (ok) {
            const uint32_t row = st + tl * (kUnits * 16);
            const int x = tl % kUnits;
            const uint4 t[2] = {epi::lds128(row + (((2 * blk) ^ x) << 4)),
                                epi::lds128(row + (((2 * blk + 1) ^ x) << 4))};
            if (act_out != nullptr) store16(act_out, ep.act_out_ld, c0, r, t);
            auto v = epi::packed16<T>(t[0], t[1]);
            uint8_t sf;
            epi::nvfp4_block<kRecipe, epi::kExact, T, T>(v, fq_global, 0.f, o, sf);
          }
          put16(c0, r, ok, o);
        }
      }
    }

    // The last m-tile zeroes GEMM2's K padding past the columns any m-tile covers (whole 64-value
    // halves: kN x 128 contiguous bytes each). Consumer warp groups share it. Cross n: the same
    // halves of the n_valid rows of this n-tile, each at its n2 place (128 contiguous bytes).
    constexpr int kEpiWgs = epi::EpiWgs<Cfg>::value;
    constexpr int kTileM = kEpiWgs == 1 ? kCtaM / 2 : kCtaM;
    constexpr int kEpiThreads = kEpiWgs * 128;
    if constexpr (Cfg::kCrossN) {
      const int cover_end = kGated ? (m0 + kTileM) >> 1 : m0 + kTileM;
      if (m0 + kTileM >= rows && cover_end < kp) {
        const int t_epi = wg * 128 + warp * 32 + lane;
        const int h0 = cover_end >> 6, nh = (kp >> 6) - h0;
        for (int i = t_epi; i < n_valid * nh * 8; i += kEpiThreads) {
          const int r = i / (nh * 8), hf = h0 + (i / 8) % nh;
          const int off = cx_off0 + r;
          *reinterpret_cast<uint4*>(outb +
                                    b_tile_byte(cx_base + (off >> cx_shift), k_tiles, hf >> 1,
                                                hf & 1, 1 << cx_shift, 0, 0) +
                                    int64_t(off & ((1 << cx_shift) - 1)) * 128 + (i % 8) * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    } else if (ep.out_tiled) {
      const int cover_end = kGated ? (m0 + kTileM) >> 1 : m0 + kTileM;
      if (m0 + kTileM >= rows && cover_end < kp) {
        const int t_epi = wg * 128 + warp * 32 + lane;
        for (int hf = cover_end >> 6; hf < kp >> 6; ++hf) {
          uint4* dst = reinterpret_cast<uint4*>(
              outb + b_tile_byte(tile, k_tiles, hf >> 1, hf & 1, kN, 0, 0));
          for (int i = t_epi; i < kN * 8; i += kEpiThreads) dst[i] = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }
};

}  // namespace fp4_sm90
}  // namespace flashinfer
