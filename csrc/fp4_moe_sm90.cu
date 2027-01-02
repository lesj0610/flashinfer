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
// SM90 (wgmma) FP4 MoE: prep -> GEMM1 -> [row_quant, token-wise recipes] -> GEMM2 -> finalize.
//
// One module per (recipe, exact, activation, f16), see gen_fp4_moe_sm90_module. The GEMM kernel
// table is split over kNumParts translation units: a part (FP4_MOE_SM90_PART defined)
// only instantiates run_gemm<variant, APath>; the main unit holds prep, row_quant, finalize and
// the TVM-FFI binding.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "fp4_sm90/kernel.cuh"
#include "fp4_sm90/moe_layout.h"
#include "fp4_sm90/params.cuh"

#if !defined(FP4_SM90_RECIPE) || !defined(FP4_SM90_ACT) || !defined(FP4_SM90_GATED) || \
    !defined(FP4_SM90_F16)
#error "fp4_moe_sm90.cu is built by gen_fp4_moe_sm90_module (module defines missing)"
#endif
#if defined(FP4_SM90_W4A16) && (FP4_SM90_RECIPE != 0 || FLASHINFER_FP4_SM90_EXACT != 0)
#error "a W4A16 module has no recipe or exact variant"
#endif
#if defined(FP4_SM90_W4A16_REF) && FP4_SM90_F16 != 0
#error "the reference W4A16 module is the BF16 one"
#endif
#if defined(FP4_SM90_MXFP4) && !defined(FP4_SM90_W4A16_REF)
#error "FP4_SM90_MXFP4 (TRT-LLM MXFP4 weights) is a reference W4A16 module's"
#endif
#if defined(FP4_SM90_Q8) && !defined(FP4_SM90_RAW)
#error "FP4_SM90_Q8 (MXFP4 weights on the e4m3 wgmma) is a raw-code module"
#endif
#if (defined(FP4_SM90_Q8_FP8W) && !defined(FP4_SM90_Q8)) || \
    (defined(FP4_SM90_Q8_W_E5M2) && !defined(FP4_SM90_Q8_FP8W))
#error "MXFP8 weights (FP4_SM90_Q8_FP8W, e5m2 ones FP4_SM90_Q8_W_E5M2) are a Q8 module's"
#endif
#if defined(FP4_SM90_RAW) && \
    (defined(FP4_SM90_W4A16) || FP4_SM90_RECIPE != 0 || FLASHINFER_FP4_SM90_EXACT != 0)
#error "a raw-code module has no recipe, exact or W4A16 variant"
#endif
#if defined(FP4_SM90_Q8) && FP4_SM90_F16 != 0
#error "the e4m3 raw-code module (Q8) is not an FP16 module"
#endif
#if defined(FP4_SM90_RAW) && !defined(FP4_SM90_Q8) && FP4_SM90_F16 == 0
#error "the NVFP4 raw-code module is FP16"
#endif

namespace flashinfer {
namespace fp4_sm90 {
namespace moe {

constexpr uint8_t kModuleRecipe = FP4_SM90_RECIPE;
constexpr int kModuleAct = FP4_SM90_ACT;
constexpr bool kModuleGated = FP4_SM90_GATED != 0;
constexpr bool kModuleF16 = FP4_SM90_F16 != 0;
#if defined(FP4_SM90_W4A16)
constexpr bool kModuleW4a16 = true;  // 16-bit activations x NVFP4 weights (run_w4a16)
#else
constexpr bool kModuleW4a16 = false;
#endif
#if defined(FP4_SM90_W4A16_REF)
constexpr bool kModuleW4a16Ref = true;
#else
constexpr bool kModuleW4a16Ref = false;
#endif
#if defined(FP4_SM90_MXFP4)
// W4A16 also takes TRT-LLM's MXFP4 weights (trtllm_fp4_block_scale_moe's MxE2m1 x BF16)
constexpr bool kModuleMxfp4 = true;
#else
constexpr bool kModuleMxfp4 = false;
#endif
#if defined(FP4_SM90_RAW)
// Raw-code module (Cfg::kRaw): NVFP4 weights x pre-quantized NVFP4 activations, FP4 codes
// embedded into FP16 as they are (fp4_moe_sm90_run_raw_g1 / _g2)
constexpr bool kModuleRaw = true;
#else
constexpr bool kModuleRaw = false;
#endif
#if defined(FP4_SM90_Q8)
// Q8 module (Cfg::kQ8): MXFP4 weights (UE8M0 SF) x MXFP8 / MXFP4 activations, e4m3 k32 partials
// with FP32 scales; GEMM1 and GEMM2 of the raw boundaries, not FP16
constexpr bool kModuleQ8 = true;
#else
constexpr bool kModuleQ8 = false;
#endif
#if defined(FP4_SM90_Q8_FP8W)
// Its MXFP8-weight variant (grouped_mm_mxfp8): 128x4 e4m3 or e5m2 weights x MXFP8 activations,
// GEMM1 only.
constexpr bool kModuleFp8W = true;
#else
constexpr bool kModuleFp8W = false;
#endif
constexpr int kActIdentity = 9;  // ActivationType.Identity
constexpr int kMaxStages = 32;

// GEMM variants: compile-time weight format and epilogue.
enum Variant : int {
  kG1TokenTrtllm = 0,   // GEMM1 -> BF16 rows (token-wise row_quant next), TRTLLM-shuffled weights
  kG1TokenSwz = 1,      // same, 128x4 weights (CuTe DSL)
  kG1TensorSwz = 2,     // GEMM1 -> NVFP4 epilogue quantization into GEMM2 B tiles (cutlass)
  kG2Trtllm = 3,        // GEMM2, TRTLLM-shuffled weights
  kG2Swz = 4,           // GEMM2, 128x4 weights
  kG1TensorTrtllm = 5,  // GEMM1 -> NVFP4 epilogue quantization, TRTLLM-shuffled weights (trtllm)
  kNumNvfp4Variants = 6,
  // MXFP4 modules only, APath kN1 only (the entry points run no other):
  kG1TokenMxTrtllm = 6,  // GEMM1 -> BF16 rows, TRTLLM-shuffled MXFP4 weights
  kG2MxTrtllm = 7,       // GEMM2, TRTLLM-shuffled MXFP4 weights
  // The Q8 module's (raw MXFP4 weights x MXFP8 / MXFP4 activations), APath kN1 only:
  kG1Q8Trtllm = 8,   // GEMM1 -> 16-bit rows, TRTLLM-shuffled MXFP4 weights
  kG1Q8Swz = 9,      // same, 128x4 weights
  kG2Q8Trtllm = 10,  // GEMM2, TRTLLM-shuffled MXFP4 weights
  kG2Q8Swz = 11,     // GEMM2, 128x4 weights
};
// Parts 0-11: variant part / 2, APath part % 2; MXFP4 modules add parts 12 and 13 (variants 6
// and 7, kN1); the Q8 module adds parts 12-15 (variants 8-11, kN1). FP4_MOE_SM90_PARTS (+
// FP4_MOE_SM90_MXFP4_PARTS / FP4_MOE_SM90_Q8_PARTS) in Python.
constexpr int kExtraPartBase = kNumNvfp4Variants * 2;
constexpr int kNumParts = kExtraPartBase + (kModuleMxfp4 ? 2 : 0) + (kModuleQ8 ? 4 : 0);
constexpr int part_variant(int part) {
  return part < kExtraPartBase ? part / 2
                               : (kModuleQ8 ? part - kExtraPartBase + kG1Q8Trtllm
                                            : part - kExtraPartBase + kG1TokenMxTrtllm);
}
constexpr APath part_apath(int part) {
  return part < kExtraPartBase ? static_cast<APath>(part % 2) : APath::kN1;
}

template <int V>
struct VariantOf {
  static constexpr bool kMx = V == kG1TokenMxTrtllm || V == kG2MxTrtllm;
  static constexpr bool kQ8 = V >= kG1Q8Trtllm;  // the Q8 module's variants
  static constexpr AFmt kA =
      kQ8 ? (kModuleFp8W ? (V == kG1Q8Trtllm ? AFmt::kMxfp8TrtllmShuffled : AFmt::kMxfp8Swz128x4)
             : (V == kG1Q8Trtllm || V == kG2Q8Trtllm) ? AFmt::kMxfp4TrtllmShuffled
                                                      : AFmt::kMxfp4Swz128x4)
          : (kMx ? AFmt::kMxfp4TrtllmShuffled
                 : ((V == kG1TokenTrtllm || V == kG2Trtllm || V == kG1TensorTrtllm)
                        ? AFmt::kNvfp4TrtllmShuffled
                        : AFmt::kNvfp4Swz128x4));
  static constexpr bool kGemm2 =
      V == kG2Trtllm || V == kG2Swz || V == kG2MxTrtllm || V == kG2Q8Trtllm || V == kG2Q8Swz;
  static constexpr Fq kFq = (V == kG1TensorSwz || V == kG1TensorTrtllm) ? Fq::kNvfp4 : Fq::kNone;
  // TRT-LLM's per-tensor path has no 4over6 recipe (as SM100): no kernels in recipe modules. The
  // MXFP4 variants are the MXFP4 modules'.
  // The raw module runs the token-wise GEMM1 and the GEMM2 only: no per-tensor epilogue
  // quantization (its GEMM2 input is the caller's).
  // The Q8 module runs the Q8 variants only, the NVFP4 raw module its four.
  static constexpr bool kBuilt =
      !(V == kG1TensorTrtllm && kModuleRecipe != 0) && (!kMx || kModuleMxfp4) &&
      (kModuleQ8 ? (kQ8 && (!kModuleFp8W || V == kG1Q8Swz || V == kG1Q8Trtllm))
                 : (!kQ8 && (!kModuleRaw || V == kG1TokenTrtllm || V == kG1TokenSwz ||
                             V == kG2Trtllm || V == kG2Swz)));
  static constexpr int kEpi =
      epi_code(kFq, kFq == Fq::kNone ? 0 : kModuleRecipe, !kGemm2 && kModuleGated, kGemm2);
};

// Tactic shapes: CTA_M in {128, 256, 512} x N in {8, ..., 256}, kM64PerWarpGroup * N / 2 <= 128.
// Non-power-of-two N ({256, 24/40/48/72/80/88/96/112}), CTA_M == 512 ({512, 8/16/24/32/40/48/64}),
// K_TILE == 256 (mode 1: {128, 8/16}, {256, 8/16/24/32/40/48/64}, {512, 8/16}), 2 CTAs/SM
// (mode 2: {128, 8/16}, {256, 8/16/24}), and K_TILE == 64 (mode 3: {512, 24/40/48/64},
// {256, 48/64/72/80/96/128}) are instantiated for kN1 FP16 non-raw, non-Q8, non-Mx, non-cross.
// {128, 24} is unused.
struct Shape {
  int cta_m, n;
  uint8_t mode;  // 0 = K=128, 1 = K=256, 2 = 2 CTAs/SM (kTwoCta), 3 = K=64 (kK64)
};
constexpr Shape kShapes[] = {
    {128, 8, 0},   {128, 16, 0},  {128, 24, 0}, {128, 32, 0}, {128, 64, 0}, {128, 128, 0},
    {128, 256, 0}, {256, 8, 0},   {256, 16, 0}, {256, 24, 0}, {256, 32, 0}, {256, 40, 0},
    {256, 48, 0},  {256, 64, 0},  {256, 72, 0}, {256, 80, 0}, {256, 88, 0}, {256, 96, 0},
    {256, 112, 0}, {256, 128, 0}, {512, 8, 0},  {512, 16, 0}, {512, 24, 0}, {512, 32, 0},
    {512, 40, 0},  {512, 48, 0},  {512, 64, 0}, {128, 8, 1},  {128, 16, 1}, {256, 8, 1},
    {256, 16, 1},  {256, 24, 1},  {256, 32, 1}, {256, 40, 1}, {256, 48, 1}, {256, 64, 1},
    {512, 8, 1},   {512, 16, 1},  {128, 8, 2},  {128, 16, 2}, {256, 8, 2},  {256, 16, 2},
    {256, 24, 2},  {512, 24, 3},  {512, 40, 3}, {512, 48, 3}, {512, 64, 3}, {256, 48, 3},
    {256, 64, 3},  {256, 72, 3},  {256, 80, 3}, {256, 96, 3}, {256, 128, 3}};
constexpr int kNumShapes = sizeof(kShapes) / sizeof(kShapes[0]);
constexpr bool all_shape_ns_in_query() {
  for (int i = 0; i < kNumShapes; ++i) {
    bool found = false;
    for (int qn : moe_layout::kQueryNs) {
      if (qn == kShapes[i].n) found = true;
    }
    if (!found) return false;
  }
  return true;
}
static_assert(all_shape_ns_in_query(), "moe_layout::kQueryNs must cover every N in kShapes[]");
constexpr bool is_pow2(int n) { return (n & (n - 1)) == 0; }

// The raw path's shapes: n >= 16 and at most 64 accumulators per consumer thread (Cfg::kRaw).
constexpr bool raw_shape(int cta_m, int n) { return n >= 16 && (cta_m / 128) * n / 2 <= 64; }

// Stage counts of the 2-CTA/SM shapes: within Cfg::kSmemBudget and distinct from the stage counts
// of the other modes of the same (cta_m, n), which the tactic tells apart by them.
constexpr int two_cta_stages(int cta_m, int n) {
  return cta_m == 128 ? (n <= 8 ? 8 : 6) : (n <= 16 ? 4 : 3);
}

// Stage counts of the K=64 shapes: intentionally compact (4-5 stages, ~85-145 KiB SMEM) to keep
// >100 KiB L1 cache for flat gather, and distinct from the mode 0/1/2 stage counts of (cta_m, n).
constexpr int k64_stages(int cta_m, int n) {
  return (cta_m == 512) ? (n <= 24 ? 4 : 5) : (n <= 96 ? 4 : 5);
}

// Largest stage count whose shared memory fits; 0 when fewer than two stages fit (shape dropped).
template <int CM, int N, int V, APath AP, uint8_t Mode = 0, int S = kMaxStages>
constexpr int max_stages() {
  if constexpr (Mode == 2) {
    // The 4over6 and exact modules' GEMM1 epilogue spills in the 2-CTA register split, so they
    // build no 2-CTA GEMM1; their pair tactics (built for both GEMMs) then have no 2-CTA entry.
    if constexpr (!VariantOf<V>::kBuilt || AP != APath::kN1 || !kModuleF16 || !kModuleGated ||
                  kModuleRaw || kModuleQ8 || VariantOf<V>::kMx || VariantOf<V>::kQ8 ||
                  !(V == kG1TensorSwz || V == kG2Swz) || VariantOf<V>::kA != AFmt::kNvfp4Swz128x4 ||
                  (V == kG1TensorSwz && (kModuleRecipe != 0 || epi::kExact))) {
      return 0;
    } else {
      constexpr int kS = two_cta_stages(CM, N);
      using C = Cfg<CM, N, kS, VariantOf<V>::kA, kModuleF16, VariantOf<V>::kEpi, AP, false, false,
                    false, false, true, false>;
      return fp4_sm90_gemm_smem_bytes<C>() <= size_t(C::kSmemBudget) ? kS : 0;
    }
  } else if constexpr (Mode == 3) {
    if constexpr (!VariantOf<V>::kBuilt || AP != APath::kN1 || !kModuleF16 || !kModuleGated ||
                  kModuleW4a16 || kModuleRaw || kModuleQ8 || VariantOf<V>::kMx ||
                  VariantOf<V>::kQ8 || !(V == kG1TensorSwz || V == kG2Swz) ||
                  VariantOf<V>::kA != AFmt::kNvfp4Swz128x4 ||
                  (V == kG1TensorSwz && (kModuleRecipe != 0 || epi::kExact))) {
      return 0;
    } else {
      constexpr int kS = k64_stages(CM, N);
      using C = Cfg<CM, N, kS, VariantOf<V>::kA, kModuleF16, VariantOf<V>::kEpi, AP, false, false,
                    false, false, false, true>;
      return fp4_sm90_gemm_smem_bytes<C>() <= size_t(C::kSmemBudget) ? kS : 0;
    }
  } else if constexpr (S < 2 || !VariantOf<V>::kBuilt ||
                       ((VariantOf<V>::kMx || VariantOf<V>::kQ8) && AP != APath::kN1) ||
                       ((CM == 512 || Mode != 0) &&
                        (AP != APath::kN1 || !kModuleF16 || kModuleRaw || kModuleQ8 ||
                         VariantOf<V>::kMx || VariantOf<V>::kQ8)) ||
                       (!is_pow2(N) && (CM < 256 || AP != APath::kN1 || kModuleRaw || kModuleQ8 ||
                                        VariantOf<V>::kQ8)) ||
                       (kModuleRaw && !raw_shape(CM, N))) {
    return 0;
  } else if constexpr (fp4_sm90_gemm_smem_bytes<
                           Cfg<CM, N, S, VariantOf<V>::kA, kModuleF16, VariantOf<V>::kEpi, AP,
                               false, kModuleRaw, false, Mode == 1, false, false>>() <=
                       size_t(kSmemLimit)) {
    return S;
  } else {
    return max_stages<CM, N, V, AP, Mode, S - 1>();
  }
}

template <int V, APath AP, int I = 0>
void stage_table(int* out) {
  if constexpr (I < kNumShapes) {
    out[I] = max_stages<kShapes[I].cta_m, kShapes[I].n, V, AP, kShapes[I].mode>();
    stage_table<V, AP, I + 1>(out);
  }
}

template <int V, APath AP, int I = 0>
int run_gemm_shape(const GemmArgs& args, int cta_m, int n, int num_sms, cudaStream_t stream,
                   int mode) {
  if constexpr (I == kNumShapes) {
    return 0;
  } else {
    constexpr int CM = kShapes[I].cta_m, N = kShapes[I].n;
    constexpr uint8_t M = kShapes[I].mode;
    constexpr int S = max_stages<CM, N, V, AP, M>();
    if (cta_m == CM && n == N && int(M) == mode) {
      if constexpr (S >= 2) {
        launch_fp4_sm90_gemm<Cfg<CM, N, S, VariantOf<V>::kA, kModuleF16, VariantOf<V>::kEpi, AP,
                                 false, kModuleRaw, false, M == 1, M == 2, M == 3>>(args, num_sms,
                                                                                    stream);
      }
      return S;
    }
    return run_gemm_shape<V, AP, I + 1>(args, cta_m, n, num_sms, stream, mode);
  }
}

template <int V, APath AP, int I = 0>
constexpr void fill_stages_ce(int (&out)[kNumShapes]) {
  if constexpr (I < kNumShapes) {
    out[I] = max_stages<kShapes[I].cta_m, kShapes[I].n, V, AP, kShapes[I].mode>();
    fill_stages_ce<V, AP, I + 1>(out);
  }
}

template <int V, APath AP>
constexpr bool unique_mode_stages() {
  int st[kNumShapes]{};
  fill_stages_ce<V, AP>(st);
  for (int i = 0; i < kNumShapes; ++i) {
    if (st[i] < 2) continue;
    for (int j = i + 1; j < kNumShapes; ++j) {
      if (st[j] < 2) continue;
      if (kShapes[i].cta_m == kShapes[j].cta_m && kShapes[i].n == kShapes[j].n && st[i] == st[j]) {
        return false;
      }
    }
  }
  return true;
}

// Launches the (cta_m, n, mode) kernel of a variant; returns its stage count (0: not instantiated).
template <int V, APath AP>
int run_gemm(const GemmArgs& args, int cta_m, int n, int num_sms, cudaStream_t stream,
             int mode = 0) {
  static_assert(unique_mode_stages<V, AP>(),
                "duplicate (cta_m, n) tactics must have distinct stage counts");
  return run_gemm_shape<V, AP>(args, cta_m, n, num_sms, stream, mode);
}

// The same shapes with Cfg::kCrossN, for the per-tensor GEMM1 of a call whose GEMM2 has another n
// (GemmArgs::cross): their own instances, so that no other kernel carries cross-n code. Same
// shared memory, so the same stage counts.
template <int V, APath AP, int I = 0>
int run_gemm_cross_shape(const GemmArgs& args, int cta_m, int n, int num_sms, cudaStream_t stream) {
  if constexpr (I == kNumShapes) {
    return 0;
  } else {
    constexpr int CM = kShapes[I].cta_m, N = kShapes[I].n;
    constexpr uint8_t M = kShapes[I].mode;
    if constexpr (M != 0 || CM == 512) {
      return run_gemm_cross_shape<V, AP, I + 1>(args, cta_m, n, num_sms, stream);
    } else {
      constexpr int S = max_stages<CM, N, V, AP, 0>();
      if (cta_m == CM && n == N) {
        if constexpr (S >= 2 && is_pow2(N)) {
          launch_fp4_sm90_gemm<
              Cfg<CM, N, S, VariantOf<V>::kA, kModuleF16, VariantOf<V>::kEpi, AP, true>>(
              args, num_sms, stream);
        }
        return is_pow2(N) ? S : 0;
      }
      return run_gemm_cross_shape<V, AP, I + 1>(args, cta_m, n, num_sms, stream);
    }
  }
}

// Returns the stage count of the (cta_m, n) kernel (0: not instantiated; GEMM1 NVFP4 epilogue
// only).
template <int V, APath AP>
int run_gemm_cross([[maybe_unused]] const GemmArgs& args, [[maybe_unused]] int cta_m,
                   [[maybe_unused]] int n, [[maybe_unused]] int num_sms,
                   [[maybe_unused]] cudaStream_t stream) {
  if constexpr (VariantOf<V>::kFq == Fq::kNvfp4) {
    return run_gemm_cross_shape<V, AP>(args, cta_m, n, num_sms, stream);
  } else {
    return 0;
  }
}

}  // namespace moe
}  // namespace fp4_sm90
}  // namespace flashinfer

#if defined(FP4_MOE_SM90_PART)

static_assert(FP4_MOE_SM90_PART >= 0 && FP4_MOE_SM90_PART < flashinfer::fp4_sm90::moe::kNumParts,
              "FP4_MOE_SM90_PART out of range");
template int
flashinfer::fp4_sm90::moe::run_gemm<flashinfer::fp4_sm90::moe::part_variant(FP4_MOE_SM90_PART),
                                    flashinfer::fp4_sm90::moe::part_apath(FP4_MOE_SM90_PART)>(
    const flashinfer::fp4_sm90::GemmArgs&, int, int, int, cudaStream_t, int);
template int flashinfer::fp4_sm90::moe::run_gemm_cross<
    flashinfer::fp4_sm90::moe::part_variant(FP4_MOE_SM90_PART),
    flashinfer::fp4_sm90::moe::part_apath(FP4_MOE_SM90_PART)>(const flashinfer::fp4_sm90::GemmArgs&,
                                                              int, int, int, cudaStream_t);

#else  // main unit

#include "fp4_sm90/finalize.cuh"
#include "fp4_sm90/prep.cuh"
#include "fp4_sm90/row_quant.cuh"
#include "tvm_ffi_utils.h"

using tvm::ffi::Array;
using tvm::ffi::Optional;

namespace flashinfer {
namespace fp4_sm90 {
namespace moe {

#if defined(FP4_MOE_SM90_SPLIT) && FP4_MOE_SM90_SPLIT
#define FP4_MOE_SM90_EXTERN(V, AP)                                                        \
  extern template int run_gemm<V, AP>(const GemmArgs&, int, int, int, cudaStream_t, int); \
  extern template int run_gemm_cross<V, AP>(const GemmArgs&, int, int, int, cudaStream_t);
#define FP4_MOE_SM90_EXTERN_V(V)     \
  FP4_MOE_SM90_EXTERN(V, APath::kN1) \
  FP4_MOE_SM90_EXTERN(V, APath::kN2)
FP4_MOE_SM90_EXTERN_V(0)
FP4_MOE_SM90_EXTERN_V(1)
FP4_MOE_SM90_EXTERN_V(2)
FP4_MOE_SM90_EXTERN_V(3)
FP4_MOE_SM90_EXTERN_V(4)
FP4_MOE_SM90_EXTERN_V(5)
#if defined(FP4_SM90_MXFP4)
FP4_MOE_SM90_EXTERN(6, APath::kN1)
FP4_MOE_SM90_EXTERN(7, APath::kN1)
#endif
#if defined(FP4_SM90_Q8)
FP4_MOE_SM90_EXTERN(8, APath::kN1)
FP4_MOE_SM90_EXTERN(9, APath::kN1)
FP4_MOE_SM90_EXTERN(10, APath::kN1)
FP4_MOE_SM90_EXTERN(11, APath::kN1)
#endif
#undef FP4_MOE_SM90_EXTERN_V
#undef FP4_MOE_SM90_EXTERN
#endif

// cross: the kCrossN kernel of the variant (GEMM1, GEMM2 with another n).
int dispatch_gemm(int variant, APath ap, bool cross, const GemmArgs& args, int cta_m, int n,
                  int num_sms, cudaStream_t stream, int mode = 0) {
#define FP4_MOE_SM90_CASE(V)                                                                    \
  case V:                                                                                       \
    if (cross) {                                                                                \
      if (mode != 0) return 0;                                                                  \
      return ap == APath::kN1 ? run_gemm_cross<V, APath::kN1>(args, cta_m, n, num_sms, stream)  \
                              : run_gemm_cross<V, APath::kN2>(args, cta_m, n, num_sms, stream); \
    }                                                                                           \
    return ap == APath::kN1 ? run_gemm<V, APath::kN1>(args, cta_m, n, num_sms, stream, mode)    \
                            : run_gemm<V, APath::kN2>(args, cta_m, n, num_sms, stream, mode);
  switch (variant) {
    FP4_MOE_SM90_CASE(0)
    FP4_MOE_SM90_CASE(1)
    FP4_MOE_SM90_CASE(2)
    FP4_MOE_SM90_CASE(3)
    FP4_MOE_SM90_CASE(4)
    FP4_MOE_SM90_CASE(5)
#if defined(FP4_SM90_MXFP4)
    case kG1TokenMxTrtllm:
      return ap == APath::kN1
                 ? run_gemm<kG1TokenMxTrtllm, APath::kN1>(args, cta_m, n, num_sms, stream)
                 : 0;
    case kG2MxTrtllm:
      return ap == APath::kN1 ? run_gemm<kG2MxTrtllm, APath::kN1>(args, cta_m, n, num_sms, stream)
                              : 0;
#endif
#if defined(FP4_SM90_Q8)
#define FP4_MOE_SM90_Q8_CASE(V) \
  case V:                       \
    return ap == APath::kN1 ? run_gemm<V, APath::kN1>(args, cta_m, n, num_sms, stream) : 0;
      FP4_MOE_SM90_Q8_CASE(kG1Q8Trtllm)
      FP4_MOE_SM90_Q8_CASE(kG1Q8Swz)
      FP4_MOE_SM90_Q8_CASE(kG2Q8Trtllm)
      FP4_MOE_SM90_Q8_CASE(kG2Q8Swz)
#undef FP4_MOE_SM90_Q8_CASE
#endif
    default:
      return 0;
  }
#undef FP4_MOE_SM90_CASE
}

void stages_of(int variant, APath ap, int* out) {
#define FP4_MOE_SM90_CASE(V) \
  case V:                    \
    return ap == APath::kN1 ? stage_table<V, APath::kN1>(out) : stage_table<V, APath::kN2>(out);
  switch (variant) {
    FP4_MOE_SM90_CASE(0)
    FP4_MOE_SM90_CASE(1)
    FP4_MOE_SM90_CASE(2)
    FP4_MOE_SM90_CASE(3)
    FP4_MOE_SM90_CASE(4)
    FP4_MOE_SM90_CASE(5)
#if defined(FP4_SM90_MXFP4)
    case kG1TokenMxTrtllm:
    case kG2MxTrtllm:
      if (ap == APath::kN1) {
        return variant == kG1TokenMxTrtllm ? stage_table<kG1TokenMxTrtllm, APath::kN1>(out)
                                           : stage_table<kG2MxTrtllm, APath::kN1>(out);
      }
      [[fallthrough]];
#endif
#if defined(FP4_SM90_Q8)
    case kG1Q8Trtllm:
    case kG1Q8Swz:
    case kG2Q8Trtllm:
    case kG2Q8Swz:
      if (ap == APath::kN1) {
        switch (variant) {
          case kG1Q8Trtllm:
            return stage_table<kG1Q8Trtllm, APath::kN1>(out);
          case kG1Q8Swz:
            return stage_table<kG1Q8Swz, APath::kN1>(out);
          case kG2Q8Trtllm:
            return stage_table<kG2Q8Trtllm, APath::kN1>(out);
          default:
            return stage_table<kG2Q8Swz, APath::kN1>(out);
        }
      }
      [[fallthrough]];
#endif
    default:
      for (int i = 0; i < kNumShapes; ++i) out[i] = 0;
  }
#undef FP4_MOE_SM90_CASE
}

// MXFP4 weights run token-wise only (W4A16): no per-tensor MXFP4 variant (-1).
int gemm1_variant(bool per_token, AFmt w1_fmt) {
  if (kModuleQ8) {  // token-wise rows only
    if (!per_token) return -1;
    return w1_fmt == AFmt::kMxfp4TrtllmShuffled || w1_fmt == AFmt::kMxfp8TrtllmShuffled
               ? kG1Q8Trtllm
               : kG1Q8Swz;
  }
  if (w1_fmt == AFmt::kMxfp4TrtllmShuffled) return per_token ? kG1TokenMxTrtllm : -1;
  if (w1_fmt == AFmt::kNvfp4TrtllmShuffled) return per_token ? kG1TokenTrtllm : kG1TensorTrtllm;
  return per_token ? kG1TokenSwz : kG1TensorSwz;
}

int gemm2_variant(AFmt w2_fmt) {
  if (kModuleQ8) return w2_fmt == AFmt::kMxfp4TrtllmShuffled ? kG2Q8Trtllm : kG2Q8Swz;
  if (w2_fmt == AFmt::kMxfp4TrtllmShuffled) return kG2MxTrtllm;
  return w2_fmt == AFmt::kNvfp4TrtllmShuffled ? kG2Trtllm : kG2Swz;
}

// The caller's per-token global scales by expanded row (NVFP4 per-token activations).
__global__ void gather_token_scale(const float* __restrict__ token_scale,
                                   const int32_t* __restrict__ permuted_src,
                                   const int32_t* __restrict__ count, int top_k, int rows,
                                   float* __restrict__ out) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < rows && p < *count) out[p] = token_scale[permuted_src[p] / top_k];
}

using moe_layout::kAlign;
using moe_layout::Layout;
using moe_layout::max_tiles_of;

PrepArgs prep_shape(int64_t tokens, int64_t top_k, int64_t num_experts, int64_t local_expert_offset,
                    int64_t num_local_experts, int64_t hidden, int64_t x_fmt, int64_t quantize,
                    int64_t n, int64_t n2) {
  PrepArgs p{};
  p.tokens = static_cast<int>(tokens);
  p.top_k = static_cast<int>(top_k);
  p.num_experts = static_cast<int>(num_experts);
  p.local_expert_offset = static_cast<int>(local_expert_offset);
  p.num_local_experts = static_cast<int>(num_local_experts);
  p.k = static_cast<int>(hidden);
  p.x_fmt = static_cast<XFmt>(x_fmt);
  p.quantize = static_cast<uint8_t>(quantize);
  p.per_token = 0;
  p.recipe = kModuleRecipe;
  p.f16 = kModuleF16;
  p.n = static_cast<int>(n);
  p.max_tiles = max_tiles_of(p.tokens * p.top_k, p.n, p.num_local_experts);
  if (n2 != n) {  // GEMM2's own n-tile list; the caller binds its outputs
    p.n2 = static_cast<int>(n2);
    p.max_tiles2 = max_tiles_of(p.tokens * p.top_k, p.n2, p.num_local_experts);
  }
  return p;
}

bool valid_n(int64_t n) { return n >= 8 && n <= 256 && (n % 8) == 0; }

// geom: fmt, pair, rows, rows_phys, k, k_phys, half_rows, pair_g, codes stride, sf stride (bytes),
// num_experts
ASrc weight_of(TensorView codes, TensorView sf, const Array<int64_t>& geom, const char* name) {
  TVM_FFI_ICHECK_EQ(geom.size(), 11) << name << ": weight geometry must hold 11 values";
  CHECK_CUDA(codes);
  CHECK_CUDA(sf);
  TVM_FFI_ICHECK(codes.dtype() == dl_uint8 && sf.dtype() == dl_uint8)
      << name << ": codes and block scales must be uint8 views";
  ASrc a{};
  a.codes = static_cast<const uint8_t*>(codes.data_ptr());
  a.sf = static_cast<const uint8_t*>(sf.data_ptr());
  a.fmt = static_cast<AFmt>(geom[0]);
  a.pair = static_cast<Pair>(geom[1]);
  a.rows = static_cast<int>(geom[2]);
  a.rows_phys = static_cast<int>(geom[3]);
  a.k = static_cast<int>(geom[4]);
  a.k_phys = static_cast<int>(geom[5]);
  a.half_rows = static_cast<int>(geom[6]);
  a.pair_g = static_cast<int>(geom[7]);
  a.codes_expert_stride = geom[8];
  a.sf_expert_stride = geom[9];
  a.num_experts = static_cast<int>(geom[10]);
  if (kModuleFp8W) {
    TVM_FFI_ICHECK(a.fmt == AFmt::kMxfp8Swz128x4 || a.fmt == AFmt::kMxfp8TrtllmShuffled)
        << name << ": the SM90 raw MXFP8-weight GEMM takes TRTLLM-shuffled or 128x4 MXFP8 weights";
    return a;
  }
  if (kModuleQ8) {
    TVM_FFI_ICHECK(a.fmt == AFmt::kMxfp4TrtllmShuffled || a.fmt == AFmt::kMxfp4Swz128x4)
        << name << ": the SM90 raw MXFP4-weight MoE takes TRTLLM-shuffled or 128x4 MXFP4 weights";
    return a;
  }
  TVM_FFI_ICHECK(a.fmt == AFmt::kNvfp4TrtllmShuffled || a.fmt == AFmt::kNvfp4Swz128x4 ||
                 (kModuleMxfp4 && a.fmt == AFmt::kMxfp4TrtllmShuffled))
      << name << ": the SM90 FP4 MoE takes NVFP4 TRTLLM-shuffled or 128x4 weights"
      << (kModuleW4a16Ref ? " (the W4A16 SwiGLU module also TRTLLM-shuffled MXFP4)" : "");
  return a;
}

// A localized launch's locality domains (SM100's LocalizedMoE::kNumDomains).
constexpr int kNumDomains = 2;

// SM100's DomainForkJoin (trtllm_fused_moe_runner.cu): fork makes the domain streams wait for the
// caller's stream, join makes it wait for them. Per-call events; under graph capture each record
// and wait is a graph edge, so the domain streams join the capture and merge back before it ends.
class DomainForkJoin {
 public:
  DomainForkJoin(cudaStream_t main, const cudaStream_t (&streams)[kNumDomains]) : main_(main) {
    for (int d = 0; d < kNumDomains; ++d) streams_[d] = streams[d];
    // A throwing constructor skips the destructor, so a failed create frees the events made so far.
    cudaError_t err = cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming);
    for (int d = 0; d < kNumDomains && err == cudaSuccess; ++d) {
      err = cudaEventCreateWithFlags(&done_[d], cudaEventDisableTiming);
    }
    if (err != cudaSuccess) destroy();
    TVM_FFI_ICHECK_EQ(err, cudaSuccess) << "cudaEventCreate";
  }
  ~DomainForkJoin() { destroy(); }
  DomainForkJoin(const DomainForkJoin&) = delete;
  DomainForkJoin& operator=(const DomainForkJoin&) = delete;

  void fork() {
    TVM_FFI_ICHECK_EQ(cudaEventRecord(ready_, main_), cudaSuccess) << "cudaEventRecord";
    for (cudaStream_t s : streams_) {
      TVM_FFI_ICHECK_EQ(cudaStreamWaitEvent(s, ready_, 0), cudaSuccess) << "cudaStreamWaitEvent";
    }
  }
  void join() {
    for (int d = 0; d < kNumDomains; ++d) {
      TVM_FFI_ICHECK_EQ(cudaEventRecord(done_[d], streams_[d]), cudaSuccess) << "cudaEventRecord";
      TVM_FFI_ICHECK_EQ(cudaStreamWaitEvent(main_, done_[d], 0), cudaSuccess)
          << "cudaStreamWaitEvent";
    }
  }
  // join() for error paths: never throws, so the original error propagates.
  void join_no_throw() noexcept {
    for (int d = 0; d < kNumDomains; ++d) {
      if (cudaEventRecord(done_[d], streams_[d]) == cudaSuccess) {
        cudaStreamWaitEvent(main_, done_[d], 0);
      }
    }
  }

 private:
  cudaStream_t main_;
  cudaStream_t streams_[kNumDomains];
  cudaEvent_t ready_{};
  cudaEvent_t done_[kNumDomains]{};

  void destroy() noexcept {
    if (ready_ != nullptr) cudaEventDestroy(ready_);
    for (cudaEvent_t done : done_) {
      if (done != nullptr) cudaEventDestroy(done);
    }
  }
};

}  // namespace moe
}  // namespace fp4_sm90
}  // namespace flashinfer

using namespace flashinfer::fp4_sm90;
using namespace flashinfer::fp4_sm90::moe;

#if !defined(FP4_SM90_RAW)
int64_t fp4_moe_sm90_workspace_bytes(int64_t tokens, int64_t top_k, int64_t num_experts,
                                     int64_t local_expert_offset, int64_t num_local_experts,
                                     int64_t hidden, int64_t inter, int64_t x_fmt, int64_t quantize,
                                     bool per_token, int64_t n1, int64_t n2) {
  TVM_FFI_ICHECK(valid_n(n1) && valid_n(n2)) << "n1 and n2 must be powers of two in [8, 256]";
  return static_cast<int64_t>(
      moe_layout::make_layout(tokens, top_k, num_local_experts, hidden, inter, n1, n2, per_token)
          .total);
}

// Offsets {src_permuted, y, end} in a caller's buffer from its 256 B aligned start: the layout of
// workspace_bytes, then src_permuted and y of the calls that do not return them.
Array<int64_t> fp4_moe_sm90_scratch(int64_t tokens, int64_t top_k, int64_t num_local_experts,
                                    int64_t hidden, int64_t inter, bool per_token, int64_t n1,
                                    int64_t n2, int64_t out_bytes, bool carve_src, bool carve_y) {
  TVM_FFI_ICHECK(valid_n(n1) && valid_n(n2)) << "n1 and n2 must be powers of two in [8, 256]";
  const size_t layout =
      moe_layout::make_layout(tokens, top_k, num_local_experts, hidden, inter, n1, n2, per_token)
          .total;
  const moe_layout::Scratch s =
      moe_layout::scratch_layout(layout, size_t(tokens) * size_t(top_k), size_t(hidden),
                                 size_t(out_bytes), carve_src, carve_y);
  return Array<int64_t>(std::vector<int64_t>{
      static_cast<int64_t>(s.src_off), static_cast<int64_t>(s.y_off), static_cast<int64_t>(s.end)});
}

#endif  // !FP4_SM90_RAW

// Tactics (cta_m, n, stages), flat. gemm 0: the shapes whose GEMM1 and GEMM2 kernels both hold 2
// or more stages (stages of GEMM1); 1: the shapes GEMM1 holds 2 or more stages of (its stages);
// 2: the same for GEMM2.
Array<int64_t> fp4_moe_sm90_tactics(bool per_token, int64_t w1_fmt, int64_t w2_fmt, int64_t a_path,
                                    int64_t gemm) {
  TVM_FFI_ICHECK(gemm >= 0 && gemm <= 2) << "gemm must be 0 (both), 1 or 2";
  const APath ap = a_path ? APath::kN2 : APath::kN1;
  int s1[kNumShapes], s2[kNumShapes];
  stages_of(gemm1_variant(per_token, static_cast<AFmt>(w1_fmt)), ap, s1);
  stages_of(gemm2_variant(static_cast<AFmt>(w2_fmt)), ap, s2);
  std::vector<int64_t> out;
  for (int i = 0; i < kNumShapes; ++i) {
    const bool ok = gemm == 0 ? s1[i] >= 2 && s2[i] >= 2 : (gemm == 1 ? s1[i] : s2[i]) >= 2;
    if (ok) {
      out.push_back(kShapes[i].cta_m);
      out.push_back(kShapes[i].n);
      out.push_back(gemm == 2 ? s2[i] : s1[i]);
    }
  }
  return Array<int64_t>(out);
}

#if !defined(FP4_SM90_RAW)
#if defined(FP4_SM90_W4A16)
void fp4_moe_sm90_run_w4a16(
#else
void fp4_moe_sm90_run(
#endif
    // activations: BF16/FP16 [T, H] or NVFP4 codes [T, H / 2] with block scales
    TensorView x, Optional<TensorView> x_sf, int64_t x_fmt, Optional<TensorView> x_global,
    int64_t quantize, Optional<TensorView> token_scale,
    // routing
    TensorView topk_ids, Optional<TensorView> topk_weights, int64_t num_experts,
    int64_t local_expert_offset, int64_t num_local_experts,
    // weights (native SM100+ layouts, uint8 views)
    TensorView w1_codes, TensorView w1_sf, Array<int64_t> w1_geom, TensorView w2_codes,
    TensorView w2_sf, Array<int64_t> w2_geom,
    // epilogues (alpha null: 1, TRT-LLM's MXFP4 x BF16 only, whose kernels apply no scale)
    Optional<TensorView> alpha1, Optional<TensorView> alpha2,
    // gated GEMM1 with alpha1 [E, 2]: FP32 [num_local_experts] of the linear (up) half, alpha1
    // the gate's
    Optional<TensorView> alpha1_up, Optional<TensorView> act_x, Optional<TensorView> act_y,
    Optional<TensorView> act_z, int64_t act, bool per_token, Optional<TensorView> fq_global,
    Optional<TensorView> bias1, Optional<TensorView> bias2,
    // per token: FP32 [num_local_experts] factor of GEMM1's 16-bit rows (null = 1)
    Optional<TensorView> out_scale1,
    // scratch and outputs
    TensorView workspace, TensorView src_permuted, TensorView y, Optional<TensorView> out,
    // fc2_input_out (per token): GEMM2's quantized input in (token, slot) order, codes
    // [>= T, top_k, I / 2], linear E4M3 scales [>= T, top_k, I / 16] and token scales
    // [>= T, top_k]
    Optional<TensorView> fc2_codes, Optional<TensorView> fc2_sf, Optional<TensorView> fc2_tok,
    // gemm1_lora_delta (gated): BF16 [T, top_k, 2 * I] by (token, slot), [up; gate]
    // with I >= the GEMM2 K, added before the activation in output units; act_out receives
    // the activation by
    // expanded row, GEMM1's output dtype [>= T * top_k, >= the GEMM2 K]
    Optional<TensorView> lora, Optional<TensorView> act_out,
    // tactic: per GEMM (cta_m, n, stages), n1 != n2 allowed
    int64_t cta_m1, int64_t n1, int64_t stages1, int64_t cta_m2, int64_t n2, int64_t stages2,
    int64_t a_path,
    // localization (SM100's localized_*): per domain its shards' w1 codes, w1 scales, w2 codes and
    // w2 scales (uint8 views) and their geometries (w1's, then w2's), the domain streams and the
    // SM count of each (0: off)
    Array<Tensor> loc_weights, Array<int64_t> loc_geom, Array<int64_t> loc_streams,
    int64_t loc_sm_count,
    // all-to-all: tokens without a local expert keep their out row
    bool keep_unrouted,
    // fuse GEMM2 BF16x8 finalize reduction directly into zeroed out
    bool fused_finalize
#if defined(FP4_SM90_W4A16)
    ,
    // W4A16 only: the activation constants (CPU FP32 [4], copied by value; null for GeGLU-tanh
    // and ReLU2) and their flags (kW4a16SwigluParams, kW4a16SituLinear, kW4a16FusedFinalize)
    Optional<TensorView> w4a16_consts, int64_t w4a16_flags
#endif
) {
  CHECK_CUDA(x);
  CHECK_CONTIGUOUS(x);
  CHECK_INPUT_AND_TYPE(topk_ids, dl_int32);
  CHECK_DIM(2, topk_ids);
  for (const Optional<TensorView>* p : {&alpha1, &alpha2, &alpha1_up}) {
    if (!p->has_value()) continue;
    CHECK_INPUT_AND_TYPE(p->value(), dl_float32);
    CHECK_DEVICE(p->value(), x);
    TVM_FFI_ICHECK_EQ(p->value().numel(), num_local_experts)
        << "alpha1 and alpha2 must be [num_local_experts]";
  }
  // W4A16 runs token-wise but has no token scales, so its GEMM1 takes the linear half's alpha too
  TVM_FFI_ICHECK(!alpha1_up.has_value() ||
                 (kModuleGated && (!per_token || kModuleW4a16) && alpha1.has_value()))
      << "alpha1 [E, 2] takes a gated activation without per-token scales";
  CHECK_INPUT_AND_TYPE(workspace, dl_uint8);
  CHECK_INPUT_AND_TYPE(src_permuted, dl_int32);
  CHECK_INPUT(y);
  // Every consumed tensor on x's device (the launches run there).
  for (const TensorView& t :
       {topk_ids, w1_codes, w1_sf, w2_codes, w2_sf, workspace, src_permuted, y}) {
    CHECK_DEVICE(t, x);
  }
  if (x_sf.has_value()) {
    CHECK_CUDA(x_sf.value());
    CHECK_DEVICE(x_sf.value(), x);
  }
  TVM_FFI_ICHECK(y.dtype() == dl_bfloat16 || y.dtype() == dl_float16) << "y must be BF16 or FP16";
  TVM_FFI_ICHECK_EQ(act, kModuleAct) << "activation " << act << " is not this module's";
  TVM_FFI_ICHECK(valid_n(n1) && valid_n(n2)) << "n1 and n2 must be powers of two in [8, 256]";
  TVM_FFI_ICHECK((cta_m1 == 128 || cta_m1 == 256 || cta_m1 == 512) &&
                 (cta_m2 == 128 || cta_m2 == 256 || cta_m2 == 512))
      << "cta_m1 and cta_m2 must be 128, 256, or 512";
  TVM_FFI_ICHECK(a_path == 0 || a_path == 1) << "a_path must be 0 (n1) or 1 (n2)";
#if defined(FP4_SM90_W4A16)
  // W4A16: 16-bit activations (no quantization, no token scales, no scale chain) x NVFP4 weights.
  // GEMM1's rows are copied (row_copy) into GEMM2's B tiles.
  TVM_FFI_ICHECK(per_token) << "W4A16 is token-wise (per_token must be true)";
  TVM_FFI_ICHECK_EQ(quantize, 0)
      << "W4A16 takes 16-bit activations as they are (quantize must be 0)";
  TVM_FFI_ICHECK(x_fmt == int64_t(kModuleF16 ? XFmt::kF16 : XFmt::kBf16) &&
                 x.dtype() == (kModuleF16 ? dl_float16 : dl_bfloat16))
      << "this W4A16 module takes a " << (kModuleF16 ? "FP16" : "BF16") << " x";
  TVM_FFI_ICHECK(y.dtype() == x.dtype()) << "W4A16 y must have x's dtype";
  TVM_FFI_ICHECK(!x_sf.has_value() && !x_global.has_value() && !token_scale.has_value())
      << "W4A16 takes no x_sf, x_global or token_scale";
  TVM_FFI_ICHECK(!out_scale1.has_value() && !fq_global.has_value())
      << "W4A16 takes no out_scale1 or fq_global";
  TVM_FFI_ICHECK(!fc2_codes.has_value() && !fc2_sf.has_value() && !fc2_tok.has_value())
      << "W4A16 takes no fc2_input_out";
  TVM_FFI_ICHECK(loc_sm_count == 0) << "W4A16 takes no localized launch";
  float w4a16_c[4] = {0.f, 0.f, 0.f, 0.f};
  uint8_t w4a16_f = 0;
#endif
#if defined(FP4_SM90_W4A16) && !defined(FP4_SM90_W4A16_REF)
  // The generic module's epilogue: biases, act_x / act_y / act_z and LoRA as the FP4 modules'
  TVM_FFI_ICHECK(w4a16_flags == 0 && !w4a16_consts.has_value())
      << "w4a16_flags / w4a16_consts are the reference module's";
#endif
#if defined(FP4_SM90_W4A16_REF)
  // The reference module (cute_dsl): the split-kernel reference's epilogue arithmetic with its
  // constants in w4a16_c.
#if !defined(FP4_SM90_MXFP4)  // else after the weights' formats, below
  TVM_FFI_ICHECK(!bias1.has_value() && !bias2.has_value()) << "W4A16 takes no biases";
  TVM_FFI_ICHECK(!act_x.has_value() && !act_y.has_value() && !act_z.has_value())
      << "W4A16 takes its activation constants in w4a16_consts, not act_x / act_y / act_z";
  TVM_FFI_ICHECK(!lora.has_value() && !act_out.has_value())
      << "W4A16 takes no gemm1_lora_delta / activation output";
#endif
  {
    constexpr bool kSwiglu = kModuleAct == int(epi::Act::Swiglu),
                   kSitu = kModuleAct == int(epi::Act::Situ);
    TVM_FFI_ICHECK(kSwiglu || kSitu || kModuleAct == int(epi::Act::GegluTanh) ||
                   kModuleAct == int(epi::Act::Relu2))
        << "W4A16 activation " << kModuleAct << " is not supported";
    const uint64_t known = (kSwiglu ? kW4a16SwigluParams
                            : kSitu ? kW4a16SituLinear
                                    : 0) |
                           kW4a16FusedFinalize;
    TVM_FFI_ICHECK(w4a16_flags >= 0 && (static_cast<uint64_t>(w4a16_flags) & ~known) == 0)
        << "w4a16_flags " << w4a16_flags << " has bits this activation does not define";
    w4a16_f = static_cast<uint8_t>(w4a16_flags);
    // The epilogue reads the constants for SiTU and the parameterized SwiGLU only.
    TVM_FFI_ICHECK_EQ(w4a16_consts.has_value(),
                      kSitu || (kSwiglu && (w4a16_f & kW4a16SwigluParams) != 0))
        << "w4a16_consts is required for SiTU and the parameterized SwiGLU only";
    if (w4a16_consts.has_value()) {
      const TensorView c = w4a16_consts.value();
      CHECK_CPU(c);
      CHECK_CONTIGUOUS(c);
      TVM_FFI_ICHECK(c.dtype() == dl_float32 && c.numel() == 4)
          << "w4a16_consts must be a CPU FP32 tensor of 4 values";
      std::memcpy(w4a16_c, c.data_ptr(), sizeof(w4a16_c));
    }
  }
#endif

  const int tokens = static_cast<int>(topk_ids.size(0));
  const int top_k = static_cast<int>(topk_ids.size(1));
  const int rows = tokens * top_k;
  const ASrc a1 = weight_of(w1_codes, w1_sf, w1_geom, "w1");
  const ASrc a2 = weight_of(w2_codes, w2_sf, w2_geom, "w2");
  const int hidden = a1.k, inter = a2.k;
#if defined(FP4_SM90_MXFP4)
  // TRT-LLM MXFP4 weights: both GEMMs', APath kN1 only (no kN2 MXFP4 kernels)
  TVM_FFI_ICHECK_EQ(a1.fmt == AFmt::kMxfp4TrtllmShuffled, a2.fmt == AFmt::kMxfp4TrtllmShuffled)
      << "w1 and w2 must both be MXFP4 or both NVFP4";
  TVM_FFI_ICHECK(a1.fmt != AFmt::kMxfp4TrtllmShuffled || a_path == 0)
      << "MXFP4 weights run a_path 0 (n1) only";
  // NVFP4 weights: cute_dsl's W4A16 (no biases, the constants in w4a16_consts). MXFP4 weights:
  // trtllm_fp4_block_scale_moe's MxE2m1 x BF16, as its kernels: no scales (alpha null or 1),
  // biases, and the SwiGLU's alpha / beta / limit per expert in act_x / act_y / act_z
  // (gemm1_alpha / beta / clamp_limit), so no w4a16 flags.
  const bool w_mx = a1.fmt == AFmt::kMxfp4TrtllmShuffled;
  TVM_FFI_ICHECK(w_mx || (!bias1.has_value() && !bias2.has_value()))
      << "W4A16 takes no biases with NVFP4 weights";
  TVM_FFI_ICHECK(w_mx || (!act_x.has_value() && !act_y.has_value() && !act_z.has_value()))
      << "W4A16 takes its activation constants in w4a16_consts, not act_x / act_y / act_z";
  TVM_FFI_ICHECK(w_mx || (!lora.has_value() && !act_out.has_value()))
      << "W4A16 takes no gemm1_lora_delta / activation output with NVFP4 weights";
  TVM_FFI_ICHECK(!w_mx || w4a16_f == 0)
      << "MXFP4 weights take their SwiGLU parameters in act_x / act_y / act_z, no w4a16 flags";
  const bool alpha_opt = w_mx;
#else
  constexpr bool alpha_opt = false;
#endif
  TVM_FFI_ICHECK(alpha_opt || (alpha1.has_value() && alpha2.has_value()))
      << "alpha1 and alpha2 are required (null: TRT-LLM's MXFP4 x BF16 only)";
#if defined(FP4_SM90_W4A16)
  // row_copy moves GEMM1's BF16 rows into GEMM2's B tiles 8 columns at a time
  TVM_FFI_ICHECK_EQ(inter % 8, 0) << "W4A16 needs an intermediate size that is a multiple of 8";
  // use_fused_finalize: GEMM2 scales each row by alpha x its FP32 routing weight (tok2) and the
  // finalize sums the BF16 rows in BF16 without weights
  const bool w4a16_fused = (w4a16_f & kW4a16FusedFinalize) != 0;
  if (w4a16_fused) {
    TVM_FFI_ICHECK(topk_weights.has_value() && out.has_value())
        << "the W4A16 fused finalize needs topk_weights and out";
    CHECK_INPUT_AND_TYPE(topk_weights.value(), dl_float32);
    CHECK_DEVICE(topk_weights.value(), x);
    TVM_FFI_ICHECK_EQ(topk_weights.value().numel(), rows)
        << "topk_weights must be [num_tokens, top_k]";
    TVM_FFI_ICHECK(out.value().dtype() == dl_bfloat16)
        << "the W4A16 fused finalize writes a BF16 out";
  }
#endif
  TVM_FFI_ICHECK_EQ(a2.rows, hidden) << "w2 rows must equal the hidden size";
  TVM_FFI_ICHECK_EQ(a1.rows, kModuleGated ? 2 * inter : inter)
      << "w1 rows must be " << (kModuleGated ? "2 * " : "") << "the intermediate size";
  TVM_FFI_ICHECK_EQ(a1.pair != Pair::kNone, kModuleGated)
      << "w1 gate/up pairing does not match the activation";
  TVM_FFI_ICHECK(a2.pair == Pair::kNone) << "w2 takes no gate/up pairing";
  TVM_FFI_ICHECK(a1.num_experts == num_local_experts && a2.num_experts == num_local_experts)
      << "w1 and w2 must hold num_local_experts experts";
  TVM_FFI_ICHECK_EQ(src_permuted.numel(), rows) << "src_permuted must be [num_tokens * top_k]";
  TVM_FFI_ICHECK(y.size(0) >= rows && y.size(1) == hidden)
      << "y must be [>= num_tokens * top_k, hidden]";
  if (per_token && !kModuleW4a16) {
    TVM_FFI_ICHECK(token_scale.has_value()) << "per-token NVFP4 needs the token scales";
    CHECK_INPUT_AND_TYPE(token_scale.value(), dl_float32);
    CHECK_DEVICE(token_scale.value(), x);
    TVM_FFI_ICHECK_EQ(token_scale.value().numel(), tokens) << "token scales must be [num_tokens]";
  }
  if (x_global.has_value()) {
    CHECK_INPUT_AND_TYPE(x_global.value(), dl_float32);
    CHECK_DEVICE(x_global.value(), x);
    TVM_FFI_ICHECK(x_global.value().numel() == 1 ||
                   (!per_token && x_global.value().numel() == num_local_experts))
        << "input global scale must be a scalar (per tensor also [num_local_experts])";
  }
  TVM_FFI_ICHECK(!quantize || x_global.has_value()) << "input quantization needs a global scale";
  if (fq_global.has_value()) {
    CHECK_INPUT_AND_TYPE(fq_global.value(), dl_float32);
    CHECK_DEVICE(fq_global.value(), x);
    TVM_FFI_ICHECK(fq_global.value().numel() == 1 ||
                   (!per_token && fq_global.value().numel() == num_local_experts))
        << "fq_global must be a scalar (per tensor also [num_local_experts])";
  }
  if (out_scale1.has_value()) {
    TVM_FFI_ICHECK(per_token) << "out_scale1 scales GEMM1's per-token rows";
    CHECK_INPUT_AND_TYPE(out_scale1.value(), dl_float32);
    CHECK_DEVICE(out_scale1.value(), x);
    TVM_FFI_ICHECK_EQ(out_scale1.value().numel(), num_local_experts)
        << "out_scale1 must be [num_local_experts]";
  }
  const bool fc2 = fc2_codes.has_value();
  TVM_FFI_ICHECK(fc2 == fc2_sf.has_value() && fc2 == fc2_tok.has_value())
      << "fc2_input_out takes codes, block scales and token scales together";
  int fq_cols = 0;
  if (fc2) {
    TVM_FFI_ICHECK(per_token) << "fc2_input_out requires per-token NvFP4";
    const TensorView c = fc2_codes.value(), sf = fc2_sf.value(), tk = fc2_tok.value();
    CHECK_INPUT_AND_TYPE(c, dl_uint8);
    CHECK_INPUT_AND_TYPE(sf, dl_uint8);
    CHECK_INPUT_AND_TYPE(tk, dl_float32);
    for (const TensorView& t : {c, sf, tk}) {
      CHECK_DEVICE(t, x);
    }
    CHECK_DIM(3, c);
    CHECK_DIM(3, sf);
    CHECK_DIM(2, tk);
    fq_cols = static_cast<int>(2 * c.size(2));
    TVM_FFI_ICHECK(fq_cols >= inter && fq_cols % 16 == 0)
        << "fc2_input_out codes must be [>= num_tokens, top_k, I / 2] with I >= the GEMM2 K "
           "and I % 16 == 0";
    TVM_FFI_ICHECK(c.size(0) >= tokens && c.size(1) == top_k && sf.size(0) >= tokens &&
                   sf.size(1) == top_k && sf.size(2) == fq_cols / 16 && tk.size(0) >= tokens &&
                   tk.size(1) == top_k)
        << "fc2_input_out tensors must be [>= num_tokens, top_k, ...] of the codes' width";
  }
  TVM_FFI_ICHECK_EQ(lora.has_value(), act_out.has_value())
      << "gemm1_lora_delta and its activation output go together";
  if (lora.has_value()) {
    TVM_FFI_ICHECK(kModuleGated) << "gemm1_lora_delta needs a gated activation";
    const TensorView d = lora.value(), o = act_out.value();
    CHECK_INPUT_AND_TYPE(d, dl_bfloat16);
    // GEMM1's output dtype: FP4 per-token rows are BF16 (row_quant reads them), W4A16's are x's
    CHECK_INPUT_AND_TYPE(o, kModuleF16 && (!per_token || kModuleW4a16) ? dl_float16 : dl_bfloat16);
    for (const TensorView& t : {d, o}) {
      CHECK_DEVICE(t, x);
    }
    CHECK_DIM(3, d);
    CHECK_DIM(2, o);
    TVM_FFI_ICHECK(d.size(0) == tokens && d.size(1) == top_k && d.size(2) % 2 == 0 &&
                   d.size(2) >= 2 * inter)
        << "gemm1_lora_delta must be [num_tokens, top_k, 2 * I] with I >= the GEMM2 K";
    TVM_FFI_ICHECK(o.size(0) >= rows && o.size(1) >= inter)
        << "the activation output must be [>= num_tokens * top_k, >= the GEMM2 K]";
  }
  // GEMM1 activation parameters (cutlass_fused_moe's ActivationParams)
  for (const Optional<TensorView>* p : {&act_x, &act_y, &act_z}) {
    if (!p->has_value()) continue;
    CHECK_INPUT_AND_TYPE(p->value(), dl_float32);
    CHECK_DEVICE(p->value(), x);
    CHECK_DIM(1, p->value());
    TVM_FFI_ICHECK_EQ(p->value().size(0), num_local_experts)
        << "activation parameters must be [num_local_experts]";
  }
  // Per-expert biases of the GEMM rows: the output dtype on the logical rows, or TRT-LLM's FP32
  // on the rows of TRT-LLM shuffled weights (accumulator units)
  for (const auto& [b, a] : {std::pair{&bias1, &a1}, std::pair{&bias2, &a2}}) {
    if (!b->has_value()) continue;
    CHECK_INPUT(b->value());
    CHECK_DEVICE(b->value(), x);
    const bool trtllm_rows =
        afmt_trtllm(a->fmt) && (a->pair == Pair::kNone || a->pair == Pair::kTrtllmW31);
    TVM_FFI_ICHECK(b->value().dtype() == y.dtype() ||
                   (b->value().dtype() == dl_float32 && trtllm_rows))
        << "biases must have the output dtype, or be FP32 on TRT-LLM shuffled weights";
    CHECK_DIM(2, b->value());
    TVM_FFI_ICHECK(b->value().size(0) == num_local_experts && b->value().size(1) == a->rows)
        << "biases must be [num_local_experts, GEMM rows]";
  }

  // A localized launch (SM100's runLocalized) runs each GEMM per domain on its stream with
  // loc_sm_count SMs: GEMM1 domain d writes the intermediate columns [d I / 2, (d + 1) I / 2) from
  // its w1 shard (rows [d I / 2, (d + 1) I / 2) of each half), GEMM2 the hidden columns
  // [d H / 2, (d + 1) H / 2) from its w2 shard, after both GEMM1s.
  const bool localized = loc_sm_count > 0;
  ASrc loc1[kNumDomains] = {}, loc2[kNumDomains] = {};
  cudaStream_t loc_stream[kNumDomains] = {};
  if (localized) {
    TVM_FFI_ICHECK(kModuleGated && !per_token && !bias1.has_value() && !bias2.has_value() &&
                   !lora.has_value())
        << "a localized launch is gated and per tensor, without biases or LoRA deltas";
    TVM_FFI_ICHECK(loc_weights.size() == 4 * kNumDomains && loc_geom.size() == 22 * kNumDomains &&
                   loc_streams.size() == kNumDomains)
        << "a localized launch takes two domains' shards, geometries and streams";
    TVM_FFI_ICHECK(hidden % 256 == 0 && inter % 256 == 0)
        << "a localized launch needs hidden and intermediate sizes that are multiples of 256";
    for (int d = 0; d < kNumDomains; ++d) {
      const Tensor w[4] = {loc_weights[4 * d], loc_weights[4 * d + 1], loc_weights[4 * d + 2],
                           loc_weights[4 * d + 3]};
      for (const Tensor& t : w) {
        CHECK_DEVICE(TensorView(t), x);
      }
      auto geom = [&](int i) {
        const auto g = loc_geom.begin() + 22 * d + 11 * i;
        return Array<int64_t>(std::vector<int64_t>(g, g + 11));
      };
      loc1[d] = weight_of(w[0], w[1], geom(0), "w1 shard");
      loc2[d] = weight_of(w[2], w[3], geom(1), "w2 shard");
      TVM_FFI_ICHECK(loc1[d].fmt == a1.fmt && loc1[d].pair == a1.pair && loc1[d].rows == inter &&
                     loc1[d].k == hidden && loc2[d].fmt == a2.fmt && 2 * loc2[d].rows == hidden &&
                     loc2[d].k == inter && loc2[d].pair == Pair::kNone &&
                     loc1[d].num_experts == num_local_experts &&
                     loc2[d].num_experts == num_local_experts)
          << "domain " << d << "'s shards must be w1's and w2's rows of the domain";
      loc_stream[d] = reinterpret_cast<cudaStream_t>(loc_streams[d]);
    }
  }

  CHECK_DIM(2, x);
  TVM_FFI_ICHECK_EQ(x.size(0), tokens) << "x must be [num_tokens, ...]";
  TVM_FFI_ICHECK(x_fmt >= int64_t(XFmt::kBf16) && x_fmt <= int64_t(XFmt::kMxfp4Swz128x4))
      << "x_fmt " << x_fmt << " is not an SM90 input format";
  if (x_fmt == int64_t(XFmt::kBf16) || x_fmt == int64_t(XFmt::kF16)) {
    TVM_FFI_ICHECK(x.dtype() == (x_fmt == int64_t(XFmt::kF16) ? dl_float16 : dl_bfloat16))
        << "x dtype does not match x_fmt " << x_fmt;
    TVM_FFI_ICHECK_EQ(x.size(1), hidden) << "x must be [num_tokens, hidden]";
  } else {
    TVM_FFI_ICHECK(x.dtype() == dl_uint8 && x_sf.has_value()) << "an FP4 x is uint8 codes + scales";
    TVM_FFI_ICHECK(!quantize) << "an FP4 x is already quantized";
    TVM_FFI_ICHECK_GE(2 * x.size(1), hidden) << "FP4 x must be [num_tokens, >= hidden / 2]";
  }
  if (out.has_value()) {
    const TensorView o = out.value();
    CHECK_CUDA(o);
    CHECK_DEVICE(o, x);
    TVM_FFI_ICHECK(o.dtype() == dl_bfloat16 || o.dtype() == dl_float16)
        << "out must be BF16 or FP16";
    TVM_FFI_ICHECK(o.size(0) == tokens && o.size(1) >= 1 && o.size(1) <= hidden &&
                   o.stride(1) == 1 && (tokens <= 1 || o.stride(0) >= o.size(1)))
        << "out must be [num_tokens, <= hidden] with unit column stride and non-overlapping rows";
    if (topk_weights.has_value()) {
      const TensorView w = topk_weights.value();
      CHECK_INPUT(w);
      CHECK_DEVICE(w, x);
      TVM_FFI_ICHECK_EQ(w.numel(), rows) << "topk_weights must be [num_tokens, top_k]";
      TVM_FFI_ICHECK(w.dtype() == dl_float32 || w.dtype() == dl_bfloat16 || w.dtype() == dl_float16)
          << "topk_weights must be FP32, BF16 or FP16";
    }
  }

  const PrepArgs shape = prep_shape(tokens, top_k, num_experts, local_expert_offset,
                                    num_local_experts, hidden, x_fmt, quantize, n1, n2);
  const Layout l =
      moe_layout::make_layout(tokens, top_k, num_local_experts, hidden, inter, n1, n2, per_token);
  TVM_FFI_ICHECK_GE(static_cast<size_t>(workspace.numel()), l.total)
      << "workspace must hold " << l.total << " bytes";
  uint8_t* ws = static_cast<uint8_t*>(workspace.data_ptr());
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ws) % kAlign, 0u)
      << "workspace must be 256 B aligned";
  auto at = [ws](size_t off) { return ws + off; };

  const APath ap = a_path ? APath::kN2 : APath::kN1;
  const int v1 = gemm1_variant(per_token, a1.fmt), v2 = gemm2_variant(a2.fmt);
  // Per GEMM: the (cta_m, n) must be a built shape and stages 0 or the module's stage count of it.
  // Duplicate (cta_m, n) entries differ by mode and stage count; stages == 0 prefers prefer_mode,
  // nonzero stages selects the matching entry and outputs its mode.
  auto check_tactic = [&](int variant, int64_t cta_m, int64_t n, int64_t stages, const char* name,
                          int prefer_mode, int& out_mode) {
    int st[kNumShapes];
    stages_of(variant, ap, st);
    int index = -1;
    int fallback = -1;
    for (int i = 0; i < kNumShapes; ++i) {
      if (kShapes[i].cta_m == cta_m && kShapes[i].n == n && st[i] >= 2) {
        if (stages == 0) {
          if (int(kShapes[i].mode) == prefer_mode) {
            index = i;
            break;
          }
          if (fallback < 0) fallback = i;
        } else if (st[i] == stages) {
          index = i;
          break;
        }
      }
    }
    if (index < 0 && stages == 0) index = fallback;
    TVM_FFI_ICHECK(index >= 0) << name << " tactic (" << cta_m << ", " << n << ", " << stages
                               << ") is not a built shape";
    out_mode = int(kShapes[index].mode);
  };
  int mode1 = 0, mode2 = 0;
  check_tactic(v1, cta_m1, n1, stages1, "GEMM1", 0, mode1);
  const int inherit_mode = (stages2 == 0 && cta_m2 == cta_m1 && n2 == n1) ? mode1 : 0;
  check_tactic(v2, cta_m2, n2, stages2, "GEMM2", inherit_mode, mode2);
  // GEMM1 of a per-tensor call writes GEMM2's B tiles: of n2 rows, by its cross-n kernel if n1 !=
  // n2 (per token, row_quant writes them and GEMM1's rows do not depend on n).
  const bool cross = n1 != n2 && !per_token;
  // Cross-n GEMM1 always runs the WS kCrossN instance; its stage count never selected a kernel
  // there. Keep accepting power-of-two pairs whose GEMM1 tactic names another mode (e.g.
  // (256,8,4) paired with (256,16,0)) and run them as mode 0. A non-power-of-two n1 or
  // CTA_M == 512 has no such instance: its mode is left as is, so modes 1 and 2 fail the check
  // below and mode 0 fails at launch with "has no kernel". kCrossN writes GEMM2's tiles as
  // n2 = 1 << shift rows, so a non-power-of-two n2 cannot be expressed and is rejected here.
  if (cross && is_pow2(static_cast<int>(n1)) && cta_m1 != 512) mode1 = 0;
  TVM_FFI_ICHECK(!cross || mode1 == 0) << "cross-n GEMM1 requires mode 0 tactic";
  TVM_FFI_ICHECK(!cross || is_pow2(static_cast<int>(n2)))
      << "cross-n GEMM1 requires a power-of-two n2, got " << n2;
  // An empty batch has nothing to launch (and the null data pointer of an empty topk_ids would
  // read as prep's dense case).
  if (tokens == 0) return;

  ffi::CUDADeviceGuard guard(x.device().device_id);
  const cudaStream_t stream = get_stream(x.device());
  int num_sms = 0;
  int l2_bytes_attr = 0;
  {
    const int dev = x.device().device_id;
    constexpr int kMaxCachedDevs = 64;
    static std::atomic<int> sms_cache[kMaxCachedDevs]{};
    static std::atomic<int> l2_cache[kMaxCachedDevs]{};
    if (dev >= 0 && dev < kMaxCachedDevs) {
      num_sms = sms_cache[dev].load(std::memory_order_acquire);
      if (num_sms > 0) {
        l2_bytes_attr = l2_cache[dev].load(std::memory_order_relaxed);
      } else {
        TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev),
                          cudaSuccess)
            << "cudaDeviceGetAttribute(SM count)";
        if (cudaDeviceGetAttribute(&l2_bytes_attr, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            l2_bytes_attr > 0) {
          l2_cache[dev].store(l2_bytes_attr, std::memory_order_relaxed);
          sms_cache[dev].store(num_sms, std::memory_order_release);
        } else {
          l2_bytes_attr = 0;
        }
      }
    } else {
      TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev),
                        cudaSuccess)
          << "cudaDeviceGetAttribute(SM count)";
      if (cudaDeviceGetAttribute(&l2_bytes_attr, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
        l2_bytes_attr = 0;
      }
    }
  }
  // Use flat L2-warm [tokens, hidden] FP16 activation gather whenever the flat footprint fits
  // inside the device L2 cache (e.g. M=8192, H=2048 -> 32 MiB <= 50 MiB L2 vs 256 MiB tiled
  // expansion at top_k=8). Cap at 0xFFFFFFF0ULL so b_gather_moe's 32-bit row byte offset never
  // overflows.
  const size_t l2_flat_raw = l2_bytes_attr > 0 ? size_t(l2_bytes_attr) : (size_t(48) * 1024 * 1024);
  const size_t l2_flat_budget = l2_flat_raw < 0xFFFFFFF0ULL ? l2_flat_raw : 0xFFFFFFF0ULL;
  TVM_FFI_ICHECK(!localized || (loc_stream[0] != loc_stream[1] && loc_stream[0] != stream &&
                                loc_stream[1] != stream))
      << "localized streams must be distinct and differ from the current stream";
  // One GEMM: plain, or localized with part(d, args) narrowing it to domain d.
  auto gemm = [&](int variant, bool cross_n, int mode, int64_t cta_m, int64_t n, const GemmArgs& g,
                  const char* name, auto part) {
    auto launch = [&](const GemmArgs& args, int sms, cudaStream_t s) {
      const int st = dispatch_gemm(variant, ap, cross_n, args, static_cast<int>(cta_m),
                                   static_cast<int>(n), sms, s, mode);
      TVM_FFI_ICHECK_GE(st, 2) << name << " tactic (" << cta_m << ", " << n
                               << ") has no kernel (fewer than 2 stages)";
    };
    if (!localized) return launch(g, num_sms, stream);
    DomainForkJoin fork_join(stream, loc_stream);
    try {
      fork_join.fork();
      for (int d = 0; d < kNumDomains; ++d) {
        GemmArgs gd = g;
        part(d, gd);
        launch(gd, static_cast<int>(loc_sm_count), loc_stream[d]);
      }
      fork_join.join();
    } catch (...) {
      fork_join.join_no_throw();
      throw;
    }
  };

  // prep: routing sort, n-tile list, activation (de)quantization into GEMM1 B tiles
  PrepArgs prep = shape;
  prep.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
  prep.x = x.data_ptr();
  prep.x_sf = x_sf.has_value() ? static_cast<const uint8_t*>(x_sf.value().data_ptr()) : nullptr;
  prep.x_ld = x.stride(0);
  // GEMM1 reads the first `hidden` columns of a wider x (valid_hidden_size); its scale rows keep
  // the full width
  prep.x_sf_cols =
      x_sf.has_value()
          ? static_cast<int>(2 * x.size(1) / (x_fmt == int64_t(XFmt::kMxfp4Swz128x4) ? 32 : 16))
          : 0;
  prep.x_global =
      x_global.has_value() ? static_cast<const float*>(x_global.value().data_ptr()) : nullptr;
  prep.x_global_per_expert = x_global.has_value() && x_global.value().numel() > 1;
  prep.expert_offset = reinterpret_cast<int32_t*>(at(l.expert_offset));
  prep.expert_tile_base = reinterpret_cast<int32_t*>(at(l.expert_tile_base));
  prep.permuted_src = reinterpret_cast<int32_t*>(at(l.permuted_src));
  prep.src_permuted = static_cast<int32_t*>(src_permuted.data_ptr());
  prep.tile_expert = reinterpret_cast<int32_t*>(at(l.tile_expert));
  prep.tile_n0 = reinterpret_cast<int32_t*>(at(l.tile_n0));
  prep.num_tiles = reinterpret_cast<int32_t*>(at(l.num_tiles));
  const bool fp4_x =
      (x_fmt == int64_t(XFmt::kNvfp4Linear) || x_fmt == int64_t(XFmt::kNvfp4Swz128x4));
  // Ultra-small batches (tokens <= 4): on-the-fly FP4 gather skips the prep_tiles launch.
  // Multi-expert batches (top_k >= 2) whose flat [tokens, hidden] FP16 footprint fits within half
  // of the device L2 cache: dequantize once into L2-warm flat rows and gather via cp.async,
  // avoiding redundant per-m-tile dequant and top_k-x expanded HBM writes.
  const size_t flat_bytes = size_t(tokens) * size_t(hidden) * 2;
  const bool g1_fp4_gather = (ap == APath::kN1 && n1 <= 16 && tokens <= 4) && kModuleF16 &&
                             !kModuleRaw && !kModuleQ8 && !quantize && fp4_x;
  const bool g1_fp4_flat =
      !g1_fp4_gather && (top_k >= 2) && (ap == APath::kN1 && cta_m1 >= 128) && kModuleF16 &&
      !kModuleRaw && !kModuleQ8 && !quantize && fp4_x && (flat_bytes <= l2_flat_budget) &&
      (moe_layout::b_tiles_bytes(shape.max_tiles, hidden, static_cast<int>(n1)) >= flat_bytes);
  const auto span = [](const TensorView& t, size_t min_bytes) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
    const size_t elem = size_t(t.dtype().bits) * size_t(t.dtype().lanes) / 8;
    int64_t lo = 0, hi = 0;
    size_t numel = 1;
    bool empty = false;
    for (int i = 0; i < t.ndim(); ++i) {
      if (t.size(i) <= 0) {
        empty = true;
        break;
      }
      numel *= size_t(t.size(i));
      const int64_t delta = (t.size(i) - 1) * t.stride(i);
      if (delta < 0)
        lo += delta;
      else
        hi += delta;
    }
    const size_t logical_bytes = empty ? 0 : (numel * elem);
    const size_t cover_bytes = logical_bytes > min_bytes ? logical_bytes : min_bytes;
    const uintptr_t start = empty ? p : static_cast<uintptr_t>(intptr_t(p) + lo * intptr_t(elem));
    const uintptr_t strided_end =
        empty ? p : static_cast<uintptr_t>(intptr_t(p) + (hi + 1) * intptr_t(elem));
    const uintptr_t logical_end = p + cover_bytes;
    return std::pair<uintptr_t, uintptr_t>{start,
                                           strided_end > logical_end ? strided_end : logical_end};
  };
  const auto ranges_disjoint = [&](const TensorView& a, const TensorView& b,
                                   size_t b_min_bytes = 0) {
    const auto [a0, a1] = span(a, 0);
    const auto [b0, b1] = span(b, b_min_bytes);
    return a1 <= b0 || b1 <= a0;
  };
  const size_t out_bytes = size_t(tokens) * size_t(hidden) * 2;
  bool out_disjoint = out.has_value();
  if (out_disjoint) {
    const TensorView o = out.value();
    const size_t w1c_bytes = size_t(num_local_experts) * size_t(a1.codes_expert_stride);
    const size_t w1s_bytes = size_t(num_local_experts) * size_t(a1.sf_expert_stride);
    const size_t w2c_bytes = size_t(num_local_experts) * size_t(a2.codes_expert_stride);
    const size_t w2s_bytes = size_t(num_local_experts) * size_t(a2.sf_expert_stride);
    const std::pair<const TensorView*, size_t> req_tensors[] = {
        {&x, 0},
        {&topk_ids, 0},
        {&w1_codes, w1c_bytes},
        {&w1_sf, w1s_bytes},
        {&w2_codes, w2c_bytes},
        {&w2_sf, w2s_bytes},
        {&workspace, l.total},
        {&src_permuted, size_t(rows) * sizeof(int32_t)},
    };
    for (const auto& [t, min_b] : req_tensors) {
      if (!ranges_disjoint(o, *t, min_b)) {
        out_disjoint = false;
        break;
      }
    }
    size_t xsf_bytes = 0;
    if (x_sf.has_value() && tokens > 0 && prep.x_sf_cols > 0) {
      if (x_fmt == int64_t(XFmt::kNvfp4Linear)) {
        xsf_bytes = size_t(tokens) * size_t(prep.x_sf_cols);
      } else if (x_fmt == int64_t(XFmt::kNvfp4Swz8x4)) {
        xsf_bytes = size_t((tokens + 7) / 8 * 8) * size_t((prep.x_sf_cols + 3) / 4 * 4);
      } else {
        xsf_bytes = size_t((tokens + 127) / 128 * 128) * size_t((prep.x_sf_cols + 3) / 4 * 4);
      }
    }
    const std::pair<const Optional<TensorView>*, size_t> opt_tensors[] = {
        {&x_sf, xsf_bytes}, {&x_global, 0},  {&token_scale, 0}, {&topk_weights, 0}, {&alpha1, 0},
        {&alpha2, 0},       {&alpha1_up, 0}, {&act_x, 0},       {&act_y, 0},        {&act_z, 0},
        {&fq_global, 0},    {&bias1, 0},     {&bias2, 0},       {&out_scale1, 0},   {&fc2_codes, 0},
        {&fc2_sf, 0},       {&fc2_tok, 0},   {&lora, 0},        {&act_out, 0},
    };
    for (const auto& [t, min_b] : opt_tensors) {
      if (out_disjoint && t->has_value() && !ranges_disjoint(o, t->value(), min_b)) {
        out_disjoint = false;
        break;
      }
    }
  }
  const int64_t out_ld =
      out.has_value() ? (tokens > 1 ? out.value().stride(0) : out.value().size(1)) : 0;
  const bool g2_fused_fin =
      !kModuleW4a16Ref && !kModuleRaw && !kModuleQ8 && !localized && fused_finalize &&
      out.has_value() && !keep_unrouted && out.value().dtype() == dl_bfloat16 &&
      out.value().size(1) == hidden && (hidden % fin_red_wg_cols(static_cast<int>(cta_m2))) == 0 &&
      (hidden % 8) == 0 && (out.value().stride(1) == 1) && (out_ld % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(out.value().data_ptr()) & 15) == 0) && out_disjoint;
  if (out.has_value() && !g2_fused_fin) {
    const TensorView o = out.value();
    const auto [o0, o1] = span(o, 0);
    const uintptr_t yp = reinterpret_cast<uintptr_t>(y.data_ptr());
    const size_t ye = size_t(y.dtype().bits) * size_t(y.dtype().lanes) / 8;
    const int64_t y_row_span = rows > 1 ? (rows - 1) * y.stride(0) : 0;
    const int64_t y_col_span = (y.size(1) - 1) * y.stride(1);
    const int64_t y_lo = (y_row_span < 0 ? y_row_span : 0) + (y_col_span < 0 ? y_col_span : 0);
    const int64_t y_hi = (y_row_span > 0 ? y_row_span : 0) + (y_col_span > 0 ? y_col_span : 0);
    const uintptr_t y0 = static_cast<uintptr_t>(intptr_t(yp) + y_lo * intptr_t(ye));
    const uintptr_t y_strided_end =
        static_cast<uintptr_t>(intptr_t(yp) + (y_hi + 1) * intptr_t(ye));
    const uintptr_t y_logical_end = yp + size_t(rows) * size_t(y.size(1)) * ye;
    const uintptr_t y1 = y_strided_end > y_logical_end ? y_strided_end : y_logical_end;
    const bool y_used_disjoint = (o1 <= y0 || y1 <= o0);
    TVM_FFI_ICHECK(y_used_disjoint &&
                   ranges_disjoint(o, src_permuted, size_t(rows) * sizeof(int32_t)) &&
                   (!topk_weights.has_value() || ranges_disjoint(o, topk_weights.value())))
        << "out must not alias y, src_permuted, or topk_weights in unfused finalize";
  }
  prep.x_tiles = g1_fp4_gather ? nullptr : at(l.x_tiles);
  prep.x_flat = g1_fp4_flat ? 1 : 0;
  const bool enable_sk = !localized && !cross && !kModuleRaw && !kModuleQ8 && l.sk_buf_bytes > 0;
  if (enable_sk) {
    prep.sk_locks = reinterpret_cast<int32_t*>(at(l.sk_locks));
    prep.sk_max_locks = moe_layout::kMaxSkLocks;
  }
  const size_t route_smem = prep_detail::route_small_smem_bytes(num_local_experts);
  const bool will_route_small = rows <= prep_detail::kRouteSmallMax && (n1 == n2) &&
                                num_local_experts <= prep_detail::kScanThreads &&
                                route_smem <= 96 * 1024;
  bool zero_done_in_prep = false;
  if (g2_fused_fin && tokens > 0) {
    // Fuse zeroing into prep only when flat + out both fit in L2 (avoiding evicting flat before
    // GEMM1 on large batches like M=8192); otherwise zero out right before GEMM2.
    if ((g1_fp4_flat && (flat_bytes + out_bytes <= l2_flat_budget)) ||
        (!g1_fp4_flat && will_route_small && int64_t(tokens) * hidden <= 128 * 1024)) {
      prep.zero_out = out.value().data_ptr();
      prep.zero_out_ld = out_ld;
      zero_done_in_prep = true;
    }
  }
  // 16-bit activations quantized per token in prep: the scales are written to the caller's
  // token_scale [tokens], which GEMM1's gather below reads by token
  prep.per_token = static_cast<uint8_t>(per_token && quantize);
  prep.tok_scale = prep.per_token ? static_cast<float*>(token_scale.value().data_ptr()) : nullptr;
  prep.workspace = at(l.prep);
  if (n1 != n2) {
    prep.expert_tile_base2 = reinterpret_cast<int32_t*>(at(l.expert_tile_base2));
    prep.tile_expert2 = reinterpret_cast<int32_t*>(at(l.tile_expert2));
    prep.tile_n02 = reinterpret_cast<int32_t*>(at(l.tile_n02));
    prep.num_tiles2 = reinterpret_cast<int32_t*>(at(l.num_tiles2));
    // per tensor, GEMM1 writes the n2-tiles row by row: prep zeroes their padding rows
    prep.act_tiles = per_token ? nullptr : at(l.act);
    prep.act_k = inter;
  }
#if defined(FP4_SM90_W4A16_POISON_CHECK)
  // debug: GEMM1's rows and GEMM2's B tiles start as the BF16 NaN pattern (see row_quant.cuh)
  {
    const int mt2 = moe_layout::max_tiles_of(rows, n2, num_local_experts);
    launch_fp4_sm90_poison_fill(at(l.act), size_t(rows) * size_t(inter) * 2, stream);
    launch_fp4_sm90_poison_fill(at(l.x2_tiles), moe_layout::b_tiles_bytes(mt2, inter, n2), stream);
  }
#endif
  launch_fp4_sm90_prep(prep, stream);

#if defined(FP4_SM90_W4A16)
  // W4A16: no token scales; under the fused finalize tok2 holds each GEMM2 row's routing weight
  // (permuted_src is the flat (token, slot) index: the gather of token scales with top_k 1)
  float* tok1 = nullptr;
  float* tok2 = w4a16_fused ? reinterpret_cast<float*>(at(l.tok2)) : nullptr;
  if (w4a16_fused && rows > 0) {
    constexpr int kThreads = 256;
    gather_token_scale<<<(rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(topk_weights.value().data_ptr()), prep.permuted_src,
        prep.expert_offset + num_local_experts, 1, rows, tok2);
    TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "gather_token_scale launch";
  }
#else
  float* tok1 = per_token ? reinterpret_cast<float*>(at(l.tok1)) : nullptr;
  float* tok2 = per_token ? reinterpret_cast<float*>(at(l.tok2)) : nullptr;
  if (per_token && rows > 0) {
    constexpr int kThreads = 256;
    gather_token_scale<<<(rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(token_scale.value().data_ptr()), prep.permuted_src,
        prep.expert_offset + num_local_experts, top_k, rows, tok1);
    TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "gather_token_scale launch";
  }
#endif

  Sched sched{};
  sched.tile_expert = prep.tile_expert;
  sched.tile_n0 = prep.tile_n0;
  sched.num_tiles = prep.num_tiles;
  sched.expert_offset = prep.expert_offset;
  sched.expert_tile_base = prep.expert_tile_base;
  sched.max_tiles = prep.max_tiles;
  // GEMM2 and row_quant: the list of n2 (the same one when n1 == n2)
  Sched sched2 = sched;
  if (n1 != n2) {
    sched2.tile_expert = prep.tile_expert2;
    sched2.tile_n0 = prep.tile_n02;
    sched2.num_tiles = prep.num_tiles2;
    sched2.expert_tile_base = prep.expert_tile_base2;
    sched2.max_tiles = prep.max_tiles2;
  }

  // GEMM1: BF16 rows (token-wise; with gemm1_lora_delta straight into act_out, which row_quant
  // then reads) or NVFP4-quantized GEMM2 B tiles (per tensor)
  const bool rows_to_act_out = per_token && act_out.has_value();
  void* const rows1 = rows_to_act_out ? act_out.value().data_ptr() : at(l.act);
  const int64_t rows1_ld = rows_to_act_out ? act_out.value().size(1) : inter;
  GemmArgs g1{};
  g1.a = a1;
  if (g1_fp4_gather) {
    g1.b.x = x.data_ptr();
    g1.b.tokens = rows;
    g1.b.k = hidden;
    g1.b.x_ld = x.stride(0);
    g1.b.tiled = 2;
    g1.b.sa = prep.x_sf;
    g1.b.x_sf_cols = prep.x_sf_cols;
    g1.b.x_sf_swz = (x_fmt == int64_t(XFmt::kNvfp4Swz128x4)) ? 1 : 0;
    g1.b.permuted_src = prep.permuted_src;
    g1.b.top_k = top_k;
  } else if (g1_fp4_flat) {
    g1.b.x = prep.x_tiles;
    g1.b.tokens = rows;
    g1.b.k = hidden;
    g1.b.x_ld = hidden;
    g1.b.tiled = 3;
    g1.b.permuted_src = prep.permuted_src;
    g1.b.top_k = top_k;
  } else {
    g1.b.x = prep.x_tiles;
    g1.b.tokens = rows;
    g1.b.k = hidden;
    g1.b.x_ld = 0;
    g1.b.tiled = 1;
  }
  auto ptr = [](const Optional<TensorView>& t) -> void* {
    return t.has_value() ? t.value().data_ptr() : nullptr;
  };
  g1.epi.alpha = static_cast<const float*>(ptr(alpha1));
  g1.epi.alpha_up = static_cast<const float*>(ptr(alpha1_up));
  g1.epi.tok_scale = tok1;
  g1.epi.act_x = static_cast<const float*>(ptr(act_x));
  g1.epi.act_y = static_cast<const float*>(ptr(act_y));
  g1.epi.act_z = static_cast<const float*>(ptr(act_z));
  g1.epi.bias = ptr(bias1);
  g1.epi.bias_f16 = y.dtype() == dl_float16;
  g1.epi.bias_trtllm = bias1.has_value() && bias1.value().dtype() == dl_float32;
  g1.epi.out = rows1;
  g1.epi.out_ld = rows1_ld;
  g1.epi.out_scale = static_cast<const float*>(ptr(out_scale1));
  g1.epi.lora = ptr(lora);
  g1.epi.lora_row = lora.has_value() ? prep.permuted_src : nullptr;
  g1.epi.lora_ld = lora.has_value() ? lora.value().size(2) : 0;
  g1.epi.lora_half = g1.epi.lora_ld / 2;
  g1.epi.act_out = ptr(act_out);
  g1.epi.act_out_ld = act_out.has_value() ? act_out.value().size(1) : 0;
  // fq_global: per tensor GEMM1's output global scale, per token the row quantization's inverse
  // global scale (null: the recipe's)
  const float* const fq_g =
      fq_global.has_value() ? static_cast<const float*>(fq_global.value().data_ptr()) : nullptr;
  g1.epi.fq_global = per_token ? nullptr : fq_g;
  g1.epi.fq_per_expert = fq_global.has_value() && fq_global.value().numel() > 1;
  g1.epi.act = static_cast<uint8_t>(act);
#if defined(FP4_SM90_W4A16)
  for (int i = 0; i < 4; ++i) g1.epi.w4a16_c[i] = w4a16_c[i];
  g1.epi.w4a16_flags = w4a16_f;
#endif
  g1.epi.fq = static_cast<uint8_t>(per_token ? Fq::kNone : Fq::kNvfp4);
  g1.epi.recipe = per_token ? 0 : kModuleRecipe;
  g1.epi.out_f16 = per_token && !kModuleW4a16 ? 0 : kModuleF16;
  g1.epi.out_tiled = per_token ? 0 : 1;
  g1.sched = sched;
  if (cross) {
    g1.cross.expert_tile_base2 = prep.expert_tile_base2;
    g1.cross.n2_shift = __builtin_ctz(static_cast<unsigned>(n2));
  }
  if (enable_sk) {
    const size_t tile_bytes = size_t(cta_m1) * size_t(n1) * sizeof(float);
    const int cap = static_cast<int>(l.sk_buf_bytes / tile_bytes);
    const int half_locks = moe_layout::kMaxSkLocks / 2;
    g1.sk.partials = reinterpret_cast<float*>(at(l.sk_buf));
    g1.sk.locks = reinterpret_cast<int32_t*>(at(l.sk_locks));
    g1.sk.max_sk_slots = cap;
    g1.sk.max_sk_locks = half_locks;
  }
  gemm(v1, cross, mode1, cta_m1, n1, g1, "GEMM1", [&](int d, GemmArgs& g) {
    g.a = loc1[d];
    // GEMM2's B tiles (n2 rows each) from K tile d I / 256 (out_ld keeps their K)
    g.epi.out = at(l.act) + int64_t(d) * (inter / 256) * 2 * n2 * 128;
  });

  // token-wise recipes: quantize GEMM1's rows into GEMM2 B tiles with per-row scales
  if (per_token) {
    RowQuantArgs rq{};
    rq.in = rows1;
    rq.in_ld = rows1_ld;
    rq.rows = rows;
    rq.cols = inter;
    rq.in_f16 = kModuleW4a16 && kModuleF16;  // row_copy keeps GEMM1's row dtype
    rq.recipe = kModuleRecipe;
    rq.out_f16 = kModuleF16;
    rq.n = static_cast<int>(n2);
    rq.gsi = fq_g;
    rq.expert_offset = prep.expert_offset;
    rq.expert_tile_base = sched2.expert_tile_base;
    rq.num_tiles = sched2.num_tiles;
    rq.out_tiles = at(l.x2_tiles);
    rq.tok_scale = tok2;
    rq.fq_codes = static_cast<uint8_t*>(ptr(fc2_codes));
    rq.fq_sf = static_cast<uint8_t*>(ptr(fc2_sf));
    rq.fq_tok = static_cast<float*>(ptr(fc2_tok));
    rq.fq_src = fc2 ? prep.permuted_src : nullptr;
    rq.fq_dst = fc2 ? prep.src_permuted : nullptr;
    rq.fq_cols = fq_cols;
#if defined(FP4_SM90_W4A16)
    launch_fp4_sm90_row_copy(rq, stream);
#if defined(FP4_SM90_W4A16_POISON_CHECK)
    launch_fp4_sm90_row_copy_check(rq, sched2.max_tiles, stream);
#endif
#else
    launch_fp4_sm90_row_quant(rq, stream);
#endif
  }

  if (g2_fused_fin && !zero_done_in_prep && tokens > 0) {
    const TensorView o = out.value();
    if (out_ld == hidden) {
      TVM_FFI_ICHECK_EQ(cudaMemsetAsync(o.data_ptr(), 0, size_t(tokens) * hidden * 2, stream),
                        cudaSuccess)
          << "fused finalize cudaMemsetAsync";
    } else {
      TVM_FFI_ICHECK_EQ(cudaMemset2DAsync(o.data_ptr(), size_t(out_ld) * 2, 0, size_t(hidden) * 2,
                                          size_t(tokens), stream),
                        cudaSuccess)
          << "fused finalize cudaMemset2DAsync";
    }
  }
  // GEMM2: per (token, slot) rows, summed by finalize
  GemmArgs g2{};
  g2.a = a2;
  g2.b.x = per_token ? at(l.x2_tiles) : at(l.act);
  g2.b.tokens = rows;
  g2.b.k = inter;
  g2.b.x_ld = 0;
  g2.b.tiled = 1;
  g2.epi.alpha = static_cast<const float*>(ptr(alpha2));
  g2.epi.tok_scale = tok2;
  g2.epi.bias = ptr(bias2);
  g2.epi.bias_f16 = y.dtype() == dl_float16;
  g2.epi.bias_trtllm = bias2.has_value() && bias2.value().dtype() == dl_float32;
  if (g2_fused_fin) {
    const TensorView o = out.value();
    g2.epi.out = o.data_ptr();
    g2.epi.out_ld = out_ld;
    g2.epi.out_f16 = 0;
    g2.epi.out_tiled = 2;
    if (topk_weights.has_value()) {
      const TensorView w = topk_weights.value();
      g2.epi.fin_weights = w.data_ptr();
      g2.epi.fin_w_dtype = w.dtype() == dl_float32 ? 0 : w.dtype() == dl_bfloat16 ? 1 : 2;
    } else {
      g2.epi.fin_weights = nullptr;
      g2.epi.fin_w_dtype = 0;
    }
    g2.epi.fin_perm = prep.permuted_src;
    g2.epi.fin_top_k = top_k;
  } else {
    g2.epi.out = y.data_ptr();
    g2.epi.out_ld = y.stride(0);
    g2.epi.out_f16 = y.dtype() == dl_float16;
    g2.epi.out_tiled = 0;
  }
  g2.epi.fq_global = nullptr;
  g2.epi.act = kActIdentity;
  g2.epi.fq = static_cast<uint8_t>(Fq::kNone);
  g2.epi.recipe = 0;
  g2.sched = sched2;
  if (enable_sk) {
    const size_t tile_bytes = size_t(cta_m2) * size_t(n2) * sizeof(float);
    const int cap = static_cast<int>(l.sk_buf_bytes / tile_bytes);
    const int half_locks = moe_layout::kMaxSkLocks / 2;
    g2.sk.partials = reinterpret_cast<float*>(at(l.sk_buf));
    g2.sk.locks = reinterpret_cast<int32_t*>(at(l.sk_locks)) + half_locks;
    g2.sk.max_sk_slots = cap;
    g2.sk.max_sk_locks = half_locks;
  }
  gemm(v2, false, mode2, cta_m2, n2, g2, "GEMM2", [&](int d, GemmArgs& g) {
    g.a = loc2[d];
    g.epi.out = static_cast<char*>(y.data_ptr()) + int64_t(d) * (hidden / 2) * 2;  // 16-bit y
  });

  if (out.has_value() && !g2_fused_fin) {
    const TensorView o = out.value();
    FinalizeArgs fin{};
    fin.y = y.data_ptr();
    fin.y_ld = y.stride(0);
    fin.y_dtype = y.dtype() == dl_float16 ? 2 : 1;
    fin.src_permuted = prep.src_permuted;
    fin.topk_weights = nullptr;
    fin.w_dtype = 0;
    if (topk_weights.has_value()) {
      const TensorView w = topk_weights.value();
      fin.topk_weights = w.data_ptr();
      fin.w_dtype = w.dtype() == dl_float32 ? 0 : w.dtype() == dl_bfloat16 ? 1 : 2;
    }
    fin.out = o.data_ptr();
    fin.out_ld = out_ld;
    fin.out_f16 = o.dtype() == dl_float16;
    fin.tokens = tokens;
    fin.top_k = top_k;
    fin.hidden = static_cast<int>(o.size(1));  // the first out columns of y
    fin.keep_unrouted = keep_unrouted;
#if defined(FP4_SM90_W4A16)
    // the fused rows already carry their weights (GEMM2's tok2)
    fin.fused = w4a16_fused;
    if (w4a16_fused) {
      fin.topk_weights = nullptr;
      fin.w_dtype = 0;
    }
#endif
    launch_fp4_sm90_finalize(fin, stream);
  }
}

#endif  // !FP4_SM90_RAW

#if defined(FP4_SM90_RAW)
// ---------------------------------------------------------------------------------------------
// Raw-code boundaries: two independent routed GEMMs of pre-quantized NVFP4 activations. The FP4
// codes enter the tensor core as FP16-embedded values (no dequantization, no scale multiply in
// prep or in the consumer); Cfg::kRaw applies sw * sa to every k16 partial. Each call builds its
// own routing schedule from topk_ids: the sort is deterministic, so GEMM1's expanded rows and
// GEMM2's correspond (src_permuted of the two calls is the same flat (token, slot) -> row map).
// ---------------------------------------------------------------------------------------------
// K granule of the raw path's scale blocks: 16 (NVFP4) or 32 (MXFP4 weights, MXFP8 / MXFP4 x).
constexpr int kRawGranule = kModuleQ8 ? 32 : 16;

int64_t fp4_moe_sm90_raw_workspace_bytes(int64_t tokens, int64_t top_k, int64_t num_local_experts,
                                         int64_t k, int64_t n, bool with_tok) {
  TVM_FFI_ICHECK(valid_n(n)) << "n must be a power of two in [8, 256]";
  return static_cast<int64_t>(
      moe_layout::make_layout_raw(tokens, top_k, num_local_experts, k, n, with_tok, kModuleQ8)
          .total);
}

// The (cta_m, n) kernel of a raw variant must be built (>= 2 stages) and stages 0 or its count.
void check_raw_tactic(int variant, APath ap, int64_t cta_m, int64_t n, int64_t stages,
                      const char* name) {
  int st[kNumShapes];
  stages_of(variant, ap, st);
  int index = -1;
  // Raw modules build mode 0 only; the K=256 and 2-CTA entries repeat (cta_m, n).
  for (int i = 0; i < kNumShapes; ++i) {
    if (kShapes[i].cta_m == cta_m && kShapes[i].n == n && kShapes[i].mode == 0) index = i;
  }
  TVM_FFI_ICHECK(index >= 0 && st[index] >= 2)
      << name << " tactic (" << cta_m << ", " << n << ") is not a built raw shape";
  TVM_FFI_ICHECK(stages == 0 || stages == st[index])
      << name << " tactic stages " << stages << " differ from the module's " << st[index];
}

const float* raw_alpha(const TensorView& alpha, const TensorView& like, int64_t num_local_experts,
                       const char* name) {
  CHECK_INPUT_AND_TYPE(alpha, dl_float32);
  CHECK_DEVICE(alpha, like);
  TVM_FFI_ICHECK_EQ(alpha.numel(), num_local_experts) << name << " must be [num_local_experts]";
  return static_cast<const float*>(alpha.data_ptr());
}

// Optional per-expert activation parameter of the raw GEMM1, FP32 [num_local_experts].
const float* raw_param(const Optional<TensorView>& p, const TensorView& like, int64_t experts,
                       const char* name) {
  return p.has_value() ? raw_alpha(p.value(), like, experts, name) : nullptr;
}

// Optional per-expert bias [num_local_experts, rows] on the weight's rows: BF16 / FP16 in output
// units (cutlass_fused_moe's), FP32 TRT-LLM's (shuffled rows, accumulator units).
void set_raw_bias(EpiArgs& epi, const Optional<TensorView>& bias, const TensorView& like,
                  int64_t experts, int64_t rows) {
  if (!bias.has_value()) return;
  const TensorView& b = bias.value();
  CHECK_CUDA(b);
  CHECK_CONTIGUOUS(b);
  CHECK_DEVICE(b, like);
  TVM_FFI_ICHECK(b.dtype() == dl_float32 || b.dtype() == dl_bfloat16 || b.dtype() == dl_float16)
      << "bias must be FP32, BF16 or FP16";
  TVM_FFI_ICHECK(b.ndim() == 2 && b.size(0) == experts && b.size(1) == rows)
      << "bias must be [" << experts << ", " << rows << "]";
  epi.bias = b.data_ptr();
  epi.bias_trtllm = b.dtype() == dl_float32;
  epi.bias_f16 = b.dtype() == dl_float16;
}

Sched raw_sched(const PrepArgs& prep) {
  Sched s{};
  s.tile_expert = prep.tile_expert;
  s.tile_n0 = prep.tile_n0;
  s.num_tiles = prep.num_tiles;
  s.expert_offset = prep.expert_offset;
  s.expert_tile_base = prep.expert_tile_base;
  s.max_tiles = prep.max_tiles;
  return s;
}

// The routed schedule arrays of a raw layout, bound to prep's outputs.
PrepArgs raw_prep_routing(const moe_layout::LayoutRaw& l, uint8_t* ws, const TensorView& topk_ids,
                          int64_t num_experts, int64_t local_expert_offset,
                          int64_t num_local_experts, int64_t k, int64_t n,
                          const TensorView& src_permuted) {
  PrepArgs p{};
  p.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
  p.tokens = static_cast<int>(topk_ids.size(0));
  p.top_k = static_cast<int>(topk_ids.size(1));
  p.num_experts = static_cast<int>(num_experts);
  p.local_expert_offset = static_cast<int>(local_expert_offset);
  p.num_local_experts = static_cast<int>(num_local_experts);
  p.k = static_cast<int>(k);
  p.f16 = kModuleF16 ? 1 : 0;
  p.n = static_cast<int>(n);
  p.max_tiles = max_tiles_of(p.tokens * p.top_k, p.n, p.num_local_experts);
  p.expert_offset = reinterpret_cast<int32_t*>(ws + l.expert_offset);
  p.expert_tile_base = reinterpret_cast<int32_t*>(ws + l.expert_tile_base);
  p.permuted_src = reinterpret_cast<int32_t*>(ws + l.permuted_src);
  p.src_permuted = static_cast<int32_t*>(src_permuted.data_ptr());
  p.tile_expert = reinterpret_cast<int32_t*>(ws + l.tile_expert);
  p.tile_n0 = reinterpret_cast<int32_t*>(ws + l.tile_n0);
  p.num_tiles = reinterpret_cast<int32_t*>(ws + l.num_tiles);
  p.workspace = ws + l.prep;
  return p;
}

// GEMM1 of a routed call, raw codes: pre-quantized NVFP4 x (codes [T, >= H / 2], E4M3 scales
// linear [T, >= H / 16] or 128x4 swizzled) -> activation rows (expert-sorted expanded rows, 16-bit)
// in rows_out, src_permuted: flat (token, slot) -> expanded row (-1: not local). lora (gated):
// gemm1_lora_delta, BF16 [T, top_k, 2 * I'] by (token, slot), [up; gate], I' >= I. No token scale
// or epilogue quantization: the caller quantizes the rows for GEMM2.
void fp4_moe_sm90_run_raw_g1(TensorView x, TensorView x_sf, int64_t x_fmt, TensorView topk_ids,
                             int64_t num_experts, int64_t local_expert_offset,
                             int64_t num_local_experts, TensorView w1_codes, TensorView w1_sf,
                             Array<int64_t> w1_geom, TensorView alpha1, int64_t act,
                             TensorView workspace, TensorView src_permuted, TensorView rows_out,
                             int64_t cta_m, int64_t n, int64_t stages, int64_t a_path,
                             bool lead_unrouted, Optional<TensorView> x_sf_row_off,
                             Optional<TensorView> act_x, Optional<TensorView> act_y,
                             Optional<TensorView> act_z, Optional<TensorView> bias,
                             Optional<TensorView> alpha1_up, Optional<TensorView> lora) {
  CHECK_CUDA(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CUDA(x_sf);
  CHECK_INPUT_AND_TYPE(topk_ids, dl_int32);
  CHECK_DIM(2, topk_ids);
  CHECK_INPUT_AND_TYPE(workspace, dl_uint8);
  CHECK_INPUT_AND_TYPE(src_permuted, dl_int32);
  CHECK_CUDA(rows_out);
  for (const TensorView& t :
       {x_sf, topk_ids, w1_codes, w1_sf, workspace, src_permuted, rows_out, alpha1}) {
    CHECK_DEVICE(t, x);
  }
  const int32_t* sf_row_off = nullptr;
  if (x_sf_row_off.has_value()) {
    TVM_FFI_ICHECK(kModuleQ8) << "x_sf_row_off: MXFP4-weight raw paths only";
    CHECK_INPUT_AND_TYPE(x_sf_row_off.value(), dl_int32);
    CHECK_DEVICE(x_sf_row_off.value(), x);
    TVM_FFI_ICHECK_EQ(x_sf_row_off.value().numel(), num_local_experts)
        << "x_sf_row_off must be [num_local_experts]";
    sf_row_off = static_cast<const int32_t*>(x_sf_row_off.value().data_ptr());
  }
  TVM_FFI_ICHECK_EQ(act, kModuleAct) << "activation " << act << " is not this module's";
  TVM_FFI_ICHECK(a_path == 0 || a_path == 1) << "a_path must be 0 (n1) or 1 (n2)";
  const float* const alpha = raw_alpha(alpha1, x, num_local_experts, "alpha1");
  TVM_FFI_ICHECK(!alpha1_up.has_value() || kModuleGated)
      << "alpha1 [E, 2] takes a gated activation";
  const float* const alpha_up = raw_param(alpha1_up, x, num_local_experts, "alpha1_up");
  const int tokens = static_cast<int>(topk_ids.size(0));
  const int top_k = static_cast<int>(topk_ids.size(1));
  const int rows = tokens * top_k;
  const ASrc a1 = weight_of(w1_codes, w1_sf, w1_geom, "w1");
  const int hidden = a1.k;
  TVM_FFI_ICHECK(hidden % kRawGranule == 0)
      << "the raw path needs a hidden size that is a multiple of " << kRawGranule;
  TVM_FFI_ICHECK(!kModuleGated || a1.rows % 2 == 0) << "a gated w1 has an even row count";
  const int inter = kModuleGated ? a1.rows / 2 : a1.rows;
  TVM_FFI_ICHECK_EQ(a1.pair != Pair::kNone, kModuleGated)
      << "w1 gate/up pairing does not match the activation";
  TVM_FFI_ICHECK(a1.num_experts == num_local_experts) << "w1 must hold num_local_experts experts";
  TVM_FFI_ICHECK_EQ(src_permuted.numel(), rows) << "src_permuted must be [num_tokens * top_k]";
  CHECK_DIM(2, x);
  TVM_FFI_ICHECK_EQ(x.size(0), tokens) << "x must be [num_tokens, ...]";
  const bool mx8_x = x_fmt == int64_t(XFmt::kMxfp8Swz128x4);
  if (kModuleFp8W) {
    TVM_FFI_ICHECK(mx8_x) << "x_fmt " << x_fmt
                          << ": the MXFP8-weight raw path takes MXFP8 (128x4 scales)";
  } else if (kModuleQ8) {
    TVM_FFI_ICHECK(x_fmt == int64_t(XFmt::kMxfp4Swz128x4) || mx8_x)
        << "x_fmt " << x_fmt << ": the MXFP4-weight raw path takes MXFP4 or MXFP8 (128x4 scales)";
  } else {
    TVM_FFI_ICHECK(x_fmt == int64_t(XFmt::kNvfp4Linear) || x_fmt == int64_t(XFmt::kNvfp4Swz128x4))
        << "x_fmt " << x_fmt << ": the raw path takes NVFP4 (linear or 128x4 scales)";
  }
  TVM_FFI_ICHECK(x.dtype() == dl_uint8) << "x is uint8 codes (FP4 pairs, or MXFP8 bytes)";
  const int64_t x_cols = mx8_x ? x.size(1) : 2 * x.size(1);  // values per row
  TVM_FFI_ICHECK_GE(x_cols, hidden) << "x must hold >= hidden values per row";
  const int64_t sf_cols = x_cols / kRawGranule;
  const int64_t sf_need = x_fmt == int64_t(XFmt::kNvfp4Linear)
                              ? int64_t(tokens) * sf_cols
                              : (int64_t(tokens) + 127) / 128 * 128 * ((sf_cols + 3) / 4 * 4);
  TVM_FFI_ICHECK_GE(x_sf.numel(), sf_need) << "x_sf is smaller than its scale layout";
  CHECK_DIM(2, rows_out);
#if defined(FP4_SM90_OUT_F32)
  TVM_FFI_ICHECK(rows_out.dtype() == dl_float32) << "rows_out must be FP32";
#else
  TVM_FFI_ICHECK(rows_out.dtype() == dl_bfloat16 || rows_out.dtype() == dl_float16)
      << "rows_out must be BF16 or FP16";
#endif
  TVM_FFI_ICHECK(rows_out.size(0) >= rows && rows_out.size(1) >= inter && rows_out.stride(1) == 1 &&
                 rows_out.stride(0) >= inter)
      << "rows_out must be [>= num_tokens * top_k, >= " << inter << "] with unit column stride";
  if (lora.has_value()) {
    TVM_FFI_ICHECK(kModuleGated) << "gemm1_lora_delta needs a gated activation";
    const TensorView d = lora.value();
    CHECK_INPUT_AND_TYPE(d, dl_bfloat16);
    CHECK_DEVICE(d, x);
    CHECK_DIM(3, d);
    TVM_FFI_ICHECK(d.size(0) == tokens && d.size(1) == top_k && d.size(2) % 2 == 0 &&
                   d.size(2) >= 2 * inter)
        << "gemm1_lora_delta must be [num_tokens, top_k, 2 * I] with I >= the GEMM2 K";
  }
  const APath ap = a_path ? APath::kN2 : APath::kN1;
  const int v1 = gemm1_variant(true, a1.fmt);
  check_raw_tactic(v1, ap, cta_m, n, stages, "GEMM1");
  const moe_layout::LayoutRaw l =
      moe_layout::make_layout_raw(tokens, top_k, num_local_experts, hidden, n, false, kModuleQ8);
  TVM_FFI_ICHECK_GE(static_cast<size_t>(workspace.numel()), l.total)
      << "workspace must hold " << l.total << " bytes";
  uint8_t* ws = static_cast<uint8_t*>(workspace.data_ptr());
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ws) % kAlign, 0u)
      << "workspace must be 256 B aligned";
  if (tokens == 0) return;

  ffi::CUDADeviceGuard guard(x.device().device_id);
  const cudaStream_t stream = get_stream(x.device());
  int num_sms = 0;
  TVM_FFI_ICHECK_EQ(
      cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, x.device().device_id),
      cudaSuccess)
      << "cudaDeviceGetAttribute(SM count)";

  PrepArgs prep = raw_prep_routing(l, ws, topk_ids, num_experts, local_expert_offset,
                                   num_local_experts, hidden, n, src_permuted);
  prep.x = x.data_ptr();
  prep.x_sf = static_cast<const uint8_t*>(x_sf.data_ptr());
  prep.x_sf_cols = static_cast<int>(sf_cols);
  prep.x_ld = x.stride(0);
  prep.x_fmt = static_cast<XFmt>(x_fmt);
  prep.raw = 1;
  prep.lead_unrouted = lead_unrouted;
  prep.x_sf_row_off = sf_row_off;
  prep.x_tiles = ws + l.x_tiles;
  prep.x_sa_tiles = ws + l.sa_tiles;
  launch_fp4_sm90_prep(prep, stream);

  GemmArgs g1{};
  g1.a = a1;
  g1.b.x = prep.x_tiles;
  g1.b.sa = prep.x_sa_tiles;
  g1.b.tokens = rows;
  g1.b.k = hidden;
  g1.b.x_ld = 0;
  g1.b.tiled = 1;
  // log2 of the e4m3 embeddings (see BSrc::q8_c)
  if (kModuleQ8) g1.b.q8_c = (mx8_x ? 0 : 6) + (kModuleFp8W ? 0 : 6);
  g1.epi.alpha = alpha;
  g1.epi.alpha_up = alpha_up;
  g1.epi.out = rows_out.data_ptr();
  g1.epi.out_ld = rows_out.stride(0);
  g1.epi.act = static_cast<uint8_t>(act);
  g1.epi.fq = static_cast<uint8_t>(Fq::kNone);
  g1.epi.out_f16 = rows_out.dtype() == dl_float16;
  g1.epi.out_tiled = 0;
  g1.epi.act_x = raw_param(act_x, x, num_local_experts, "act_x");
  g1.epi.act_y = raw_param(act_y, x, num_local_experts, "act_y");
  g1.epi.act_z = raw_param(act_z, x, num_local_experts, "act_z");
  set_raw_bias(g1.epi, bias, x, num_local_experts, a1.rows);
  if (lora.has_value()) {
    g1.epi.lora = lora.value().data_ptr();
    g1.epi.lora_row = prep.permuted_src;
    g1.epi.lora_ld = lora.value().size(2);
    g1.epi.lora_half = g1.epi.lora_ld / 2;
  }
  g1.sched = raw_sched(prep);
  TVM_FFI_ICHECK_GE(dispatch_gemm(v1, ap, false, g1, static_cast<int>(cta_m), static_cast<int>(n),
                                  num_sms, stream),
                    2)
      << "GEMM1 tactic (" << cta_m << ", " << n << ") has no kernel";
}

// GEMM2 of a routed call, raw codes: GEMM2's input as the caller quantized it, in (token, slot)
// order: codes [>= T, top_k, I / 2], linear E4M3 scales [>= T, top_k, I / 16] and optionally one
// FP32 scale per (token, slot) row (fc2_tok), applied once to that row's output. Rows are gathered
// by this call's own permuted_src with top_k 1 (the flat (token, slot) index). y: [>= T * top_k,
// hidden] by expanded row; out: the ordered top-k sum (topk_weights, keep_unrouted) when given.
void fp4_moe_sm90_run_raw_g2(TensorView fc2_codes, TensorView fc2_sf, Optional<TensorView> fc2_tok,
                             TensorView topk_ids, Optional<TensorView> topk_weights,
                             int64_t num_experts, int64_t local_expert_offset,
                             int64_t num_local_experts, TensorView w2_codes, TensorView w2_sf,
                             Array<int64_t> w2_geom, TensorView alpha2, TensorView workspace,
                             TensorView src_permuted, TensorView y, Optional<TensorView> out,
                             int64_t cta_m, int64_t n, int64_t stages, int64_t a_path,
                             bool keep_unrouted, int64_t x_fmt, Optional<TensorView> bias) {
#if defined(FP4_SM90_OUT_F32) || defined(FP4_SM90_Q8_E5M2) || defined(FP4_SM90_Q8_FP8W)
  TVM_FFI_ICHECK(false)
      << "the FP32-output, e5m2-activation and MXFP8-weight modules run GEMM1 only";
#endif
  CHECK_CUDA(fc2_codes);
  CHECK_INPUT_AND_TYPE(fc2_codes, dl_uint8);
  CHECK_INPUT_AND_TYPE(fc2_sf, dl_uint8);
  CHECK_INPUT_AND_TYPE(topk_ids, dl_int32);
  CHECK_DIM(2, topk_ids);
  CHECK_INPUT_AND_TYPE(workspace, dl_uint8);
  CHECK_INPUT_AND_TYPE(src_permuted, dl_int32);
  CHECK_INPUT(y);
  CHECK_DIM(2, y);
  for (const TensorView& t :
       {fc2_sf, topk_ids, w2_codes, w2_sf, workspace, src_permuted, y, alpha2}) {
    CHECK_DEVICE(t, fc2_codes);
  }
  TVM_FFI_ICHECK(y.dtype() == dl_bfloat16 || y.dtype() == dl_float16) << "y must be BF16 or FP16";
  TVM_FFI_ICHECK(a_path == 0 || a_path == 1) << "a_path must be 0 (n1) or 1 (n2)";
  const float* const alpha = raw_alpha(alpha2, fc2_codes, num_local_experts, "alpha2");
  const int tokens = static_cast<int>(topk_ids.size(0));
  const int top_k = static_cast<int>(topk_ids.size(1));
  const int rows = tokens * top_k;
  const ASrc a2 = weight_of(w2_codes, w2_sf, w2_geom, "w2");
  const int hidden = a2.rows, inter = a2.k;
  TVM_FFI_ICHECK(inter % kRawGranule == 0)
      << "the raw path needs an intermediate size that is a multiple of " << kRawGranule;
  TVM_FFI_ICHECK(a2.pair == Pair::kNone) << "w2 takes no gate/up pairing";
  TVM_FFI_ICHECK(a2.num_experts == num_local_experts) << "w2 must hold num_local_experts experts";
  TVM_FFI_ICHECK_EQ(src_permuted.numel(), rows) << "src_permuted must be [num_tokens * top_k]";
  TVM_FFI_ICHECK(y.size(0) >= rows && y.size(1) == hidden)
      << "y must be [>= num_tokens * top_k, hidden]";
  const bool mx8_x = x_fmt == int64_t(XFmt::kMxfp8Swz128x4);
  if (kModuleQ8) {
    TVM_FFI_ICHECK(x_fmt == int64_t(XFmt::kMxfp4Swz128x4) || mx8_x)
        << "x_fmt " << x_fmt << ": the MXFP4-weight raw path takes MXFP4 or MXFP8 (128x4 scales)";
  } else {
    TVM_FFI_ICHECK_EQ(x_fmt, int64_t(XFmt::kNvfp4Linear))
        << "the NVFP4 raw path takes NVFP4 codes with linear E4M3 scales";
  }
  CHECK_DIM(3, fc2_codes);
  const int fq_cols = static_cast<int>(mx8_x ? fc2_codes.size(2) : 2 * fc2_codes.size(2));
  TVM_FFI_ICHECK(fq_cols >= inter && fq_cols % kRawGranule == 0)
      << "fc2 codes must be [>= num_tokens, top_k, I / 2] (MXFP8: I) with I >= the GEMM2 K and "
         "I % "
      << kRawGranule << " == 0";
  TVM_FFI_ICHECK(fc2_codes.size(0) >= tokens && fc2_codes.size(1) == top_k)
      << "fc2 codes must be [>= num_tokens, top_k, ...]";
  if (kModuleQ8) {
    // 128x4-swizzled UE8M0 scales over the flat (token, slot) row index
    const int64_t sf_cols = fq_cols / kRawGranule;
    const int64_t sf_need = (int64_t(rows) + 127) / 128 * 128 * ((sf_cols + 3) / 4 * 4);
    TVM_FFI_ICHECK_GE(fc2_sf.numel(), sf_need)
        << "fc2_sf is smaller than the 128x4 scale layout of num_tokens * top_k rows";
  } else {
    CHECK_DIM(3, fc2_sf);
    TVM_FFI_ICHECK(fc2_sf.size(0) >= tokens && fc2_sf.size(1) == top_k &&
                   fc2_sf.size(2) == fq_cols / 16)
        << "fc2 scales must be [>= num_tokens, top_k, I / 16] of the codes' width";
  }
  const bool with_tok = fc2_tok.has_value();
  if (with_tok) {
    const TensorView tk = fc2_tok.value();
    CHECK_INPUT_AND_TYPE(tk, dl_float32);
    CHECK_DEVICE(tk, fc2_codes);
    CHECK_DIM(2, tk);
    TVM_FFI_ICHECK(tk.size(0) >= tokens && tk.size(1) == top_k)
        << "fc2_tok must be [>= num_tokens, top_k]";
  }
  if (out.has_value()) {
    const TensorView o = out.value();
    CHECK_CUDA(o);
    CHECK_DEVICE(o, fc2_codes);
    TVM_FFI_ICHECK(o.dtype() == dl_bfloat16 || o.dtype() == dl_float16)
        << "out must be BF16 or FP16";
    CHECK_DIM(2, o);
    TVM_FFI_ICHECK(o.size(0) == tokens && o.size(1) >= 1 && o.size(1) <= hidden &&
                   o.stride(1) == 1 && o.stride(0) >= o.size(1))
        << "out must be [num_tokens, <= hidden] with unit column stride and a row stride >= "
           "its width (rows must not overlap)";
    if (topk_weights.has_value()) {
      const TensorView w = topk_weights.value();
      CHECK_INPUT(w);
      CHECK_DEVICE(w, fc2_codes);
      TVM_FFI_ICHECK_EQ(w.numel(), rows) << "topk_weights must be [num_tokens, top_k]";
      TVM_FFI_ICHECK(w.dtype() == dl_float32 || w.dtype() == dl_bfloat16 || w.dtype() == dl_float16)
          << "topk_weights must be FP32, BF16 or FP16";
    }
  }
  const APath ap = a_path ? APath::kN2 : APath::kN1;
  const int v2 = gemm2_variant(a2.fmt);
  check_raw_tactic(v2, ap, cta_m, n, stages, "GEMM2");
  const moe_layout::LayoutRaw l =
      moe_layout::make_layout_raw(tokens, top_k, num_local_experts, inter, n, with_tok, kModuleQ8);
  TVM_FFI_ICHECK_GE(static_cast<size_t>(workspace.numel()), l.total)
      << "workspace must hold " << l.total << " bytes";
  uint8_t* ws = static_cast<uint8_t*>(workspace.data_ptr());
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ws) % kAlign, 0u)
      << "workspace must be 256 B aligned";
  if (tokens == 0) return;

  ffi::CUDADeviceGuard guard(fc2_codes.device().device_id);
  const cudaStream_t stream = get_stream(fc2_codes.device());
  int num_sms = 0;
  TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount,
                                           fc2_codes.device().device_id),
                    cudaSuccess)
      << "cudaDeviceGetAttribute(SM count)";

  // Routing schedule of this call (no B tiles), then the tiles from it: the rows are the flat
  // (token, slot) rows of the codes, so the tile build runs with top_k 1 over rows entries.
  PrepArgs route = raw_prep_routing(l, ws, topk_ids, num_experts, local_expert_offset,
                                    num_local_experts, inter, n, src_permuted);
  launch_fp4_sm90_prep(route, stream);
  PrepArgs tiles = route;
  tiles.tokens = rows;
  tiles.top_k = 1;
  tiles.x = fc2_codes.data_ptr();
  tiles.x_sf = static_cast<const uint8_t*>(fc2_sf.data_ptr());
  tiles.x_sf_cols = fq_cols / kRawGranule;
  tiles.x_ld = mx8_x ? fq_cols : fq_cols / 2;
  tiles.x_fmt = static_cast<XFmt>(x_fmt);
  tiles.raw = 1;
  tiles.tiles_only = 1;
  tiles.x_tiles = ws + l.x_tiles;
  tiles.x_sa_tiles = ws + l.sa_tiles;
  tiles.workspace = nullptr;
  launch_fp4_sm90_prep(tiles, stream);

  float* const tok = with_tok ? reinterpret_cast<float*>(ws + l.tok) : nullptr;
  if (with_tok) {
    constexpr int kThreads = 256;
    gather_token_scale<<<(rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(fc2_tok.value().data_ptr()), route.permuted_src,
        route.expert_offset + num_local_experts, 1, rows, tok);
    TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "gather_token_scale launch";
  }

  GemmArgs g2{};
  g2.a = a2;
  g2.b.x = tiles.x_tiles;
  g2.b.sa = tiles.x_sa_tiles;
  g2.b.tokens = rows;
  g2.b.k = inter;
  g2.b.x_ld = 0;
  g2.b.tiled = 1;
  if (kModuleQ8) g2.b.q8_c = mx8_x ? 6 : 12;
  g2.epi.alpha = alpha;
  g2.epi.tok_scale = tok;
  g2.epi.out = y.data_ptr();
  g2.epi.out_ld = y.stride(0);
  g2.epi.act = kActIdentity;
  g2.epi.fq = static_cast<uint8_t>(Fq::kNone);
  g2.epi.out_f16 = y.dtype() == dl_float16;
  g2.epi.out_tiled = 0;
  set_raw_bias(g2.epi, bias, fc2_codes, num_local_experts, a2.rows);
  g2.sched = raw_sched(route);
  TVM_FFI_ICHECK_GE(dispatch_gemm(v2, ap, false, g2, static_cast<int>(cta_m), static_cast<int>(n),
                                  num_sms, stream),
                    2)
      << "GEMM2 tactic (" << cta_m << ", " << n << ") has no kernel";

  if (out.has_value()) {
    const TensorView o = out.value();
    FinalizeArgs fin{};
    fin.y = y.data_ptr();
    fin.y_ld = y.stride(0);
    fin.y_dtype = y.dtype() == dl_float16 ? 2 : 1;
    fin.src_permuted = route.src_permuted;
    fin.topk_weights = nullptr;
    fin.w_dtype = 0;
    if (topk_weights.has_value()) {
      const TensorView w = topk_weights.value();
      fin.topk_weights = w.data_ptr();
      fin.w_dtype = w.dtype() == dl_float32 ? 0 : w.dtype() == dl_bfloat16 ? 1 : 2;
    }
    fin.out = o.data_ptr();
    fin.out_ld = o.stride(0);
    fin.out_f16 = o.dtype() == dl_float16;
    fin.tokens = tokens;
    fin.top_k = top_k;
    fin.hidden = static_cast<int>(o.size(1));  // the first out columns of y
    fin.keep_unrouted = keep_unrouted;
    launch_fp4_sm90_finalize(fin, stream);
  }
}
#endif  // FP4_SM90_RAW

#if defined(FP4_SM90_RAW)
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_run_raw_g1, fp4_moe_sm90_run_raw_g1);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_run_raw_g2, fp4_moe_sm90_run_raw_g2);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_raw_workspace_bytes, fp4_moe_sm90_raw_workspace_bytes);
#else
#if defined(FP4_SM90_W4A16)
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_run_w4a16, fp4_moe_sm90_run_w4a16);
#else
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_run, fp4_moe_sm90_run);
#endif
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_workspace_bytes, fp4_moe_sm90_workspace_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_scratch, fp4_moe_sm90_scratch);
#endif
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_moe_sm90_tactics, fp4_moe_sm90_tactics);

#endif  // FP4_MOE_SM90_PART
