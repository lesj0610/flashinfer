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
// Shared interface of the SM90 (wgmma) FP4 GEMM used by the FP4 MoE and dense entry points.
//
// SM90 has no public weight format of its own: every weight layout below is one that an
// SM100+ entry point already accepts, read as is. Swap-AB: weights are the wgmma A operand
// (M = weight rows, dequantized in registers), tokens are the B operand (N, BF16/FP16 in smem).
//
// The integer values of every enum here are mirrored in flashinfer/fused_moe/sm90/spec.py.
#pragma once

#include <cstdint>

// FP4_SM90_W4A16: 16-bit activations as they are (no quantization, token scales or scale chain).
// Its modules with FP4_SM90_W4A16_GENERIC keep the ordinary epilogue and finalize; without it
// (FP4_SM90_W4A16_REF) both follow the split-kernel reference's arithmetic (cute_dsl).
#if defined(FP4_SM90_W4A16) && !defined(FP4_SM90_W4A16_GENERIC)
#define FP4_SM90_W4A16_REF
#endif

namespace flashinfer {
namespace fp4_sm90 {

// SM90 opt-in dynamic shared memory per block: the configuration limit of every kernel here.
constexpr int kSmemLimit = 232448;

// ---------------------------------------------------------------------------------------------
// Weight (A) byte layouts. Per expert e, row r (physical), FP4 element k:
//   code byte  = codes + e * codes_expert_stride + r * (k_total / 2) + k / 2
//                (even k = low nibble, odd k = high nibble)
//   SF128x4(r, c; R, C) = (r / 128) * ceil(C / 4) * 512 + (c / 4) * 512 + (r % 32) * 16
//                         + ((r % 128) / 32) * 4 + c % 4
//   with C = ceil(k_total / sf_block). The 128-row tile pitch is ceil(C / 4) * 512 bytes, i.e.
//   it uses the column count padded to 4, and the expert stride is pad128(R) * pad4(C).
// Which physical row holds logical row q is given by Pair (below).
// ---------------------------------------------------------------------------------------------
enum class AFmt : uint8_t {
  // TRTLLM `trtllm_fp4_block_scale_moe`: rows permuted by P(q) = (q/32)*32 + 8*(q%4) + (q%32)/4,
  // E4M3 SF (16 values) 128x4-swizzled on the permuted rows.
  kNvfp4TrtllmShuffled = 0,
  // Rows in logical (or Pair-interleaved) order, E4M3 SF (16 values) 128x4-swizzled.
  // cutlass_fused_moe; CuTe DSL MoE (its "MMA layout" SF is a view of these same bytes);
  // dense cutlass / cudnn / cute-dsl SM10x (`mm_fp4`, `mm_bf16_fp4` cute-dsl SM10x prep).
  kNvfp4Swz128x4 = 1,
  // codes [N, K/2], E4M3 SF linear [N, K/16] (dense `mm_bf16_fp4` cudnn).
  kNvfp4LinearSf = 2,
  // MXFP4 (E8M0 SF, 32 values) with the TRTLLM row permutation. Not a 4over6 layout.
  kMxfp4TrtllmShuffled = 3,
  // MXFP4 (E8M0 SF, 32 values) codes in row order, SF 128x4-swizzled (dense `mm_fp4` cudnn /
  // cute-dsl MXFP4).
  kMxfp4Swz128x4 = 4,
  // MXFP8 weights (E4M3 bytes, UE8M0 SF, 32 values): codes [N, K] in row order, SF
  // 128x4-swizzled (the column-major `b` of `mm_mxfp8` / `grouped_mm_mxfp8`). Raw MXFP8 path.
  kMxfp8Swz128x4 = 5,
  // The same with the TRTLLM row permutation on codes and SF (`mm_mxfp8` backend "trtllm").
  kMxfp8TrtllmShuffled = 6,
  // FP8 weights as prepare_low_latency_gemm_weights lays them out, (K / 128, N, 128): K block kb
  // holds [N, 128] rows in the TRTLLM row permutation (`mm_fp8` backend "trtllm_low_latency").
  // The module reads them with UE8M0 scales of 1 (the caller's tensor-wide scale is alpha).
  kMxfp8TrtllmBlocked = 7,
};

enum class SfKind : uint8_t { kE4M3 = 0, kUE8M0 = 1 };

// FP8 (one byte per value) weight codes; every other format packs two FP4 values per byte.
__host__ __device__ constexpr bool afmt_fp8(AFmt f) {
  return f == AFmt::kMxfp8Swz128x4 || f == AFmt::kMxfp8TrtllmShuffled ||
         f == AFmt::kMxfp8TrtllmBlocked;
}

// Weight codes stored in K blocks of 128 values, (K / 128, N, 128), instead of [N, K] rows.
__host__ __device__ constexpr bool afmt_kblocked(AFmt f) { return f == AFmt::kMxfp8TrtllmBlocked; }

__host__ __device__ constexpr SfKind sf_kind(AFmt f) {
  return (f == AFmt::kMxfp4TrtllmShuffled || f == AFmt::kMxfp4Swz128x4 || afmt_fp8(f))
             ? SfKind::kUE8M0
             : SfKind::kE4M3;
}

// Number of values that share one scale byte.
__host__ __device__ constexpr int sf_block(AFmt f) {
  return sf_kind(f) == SfKind::kUE8M0 ? 32 : 16;
}

// ---------------------------------------------------------------------------------------------
// Gate/up pairing of the gated GEMM1 weight (logical row = (h, i), h = 0 up, h = 1 gate,
// i in [0, half_rows)). Non-gated weights and GEMM2 use kNone (logical row = physical row,
// before the AFmt row permutation).
// Inside the kernel a warp's 16-row group holds gate[i] at row g and up[i] at row g + 8
// (i = 8 * group + g); the A loader maps from the native rows below to that order.
// ---------------------------------------------------------------------------------------------
enum class Pair : uint8_t {
  kNone = 0,
  // [up; gate] halves: physical row = h * half_rows + i (cutlass_fused_moe).
  kUpGateHalves = 1,
  // TRTLLM w3/w1 interleave: q = 2 * i + h, then the AFmt row permutation P(q).
  // Shared by kNvfp4TrtllmShuffled and kMxfp4TrtllmShuffled.
  kTrtllmW31 = 2,
  // CuTe DSL group interleave of [up; gate] with group size g (= ASrc::pair_g; 64 by default,
  // 16 for FI swap_ab): s = (r % 2g) / g (0 up, 1 gate), i = (r / 2g) * g + r % g.
  kGroupInterleave = 3,
};

// Activation (B) source formats accepted by the prep kernel. The GEMM itself always reads
// BF16/FP16 values (exact dequantized values for FP4 inputs).
enum class XFmt : uint8_t {
  kBf16 = 0,
  kF16 = 1,
  kNvfp4Linear = 2,    // codes [T, K/2], E4M3 SF linear [T, K/16]
  kNvfp4Swz128x4 = 3,  // codes [T, K/2], E4M3 SF 128x4-swizzled
  kMxfp4Swz128x4 = 4,  // codes [T, K/2], UE8M0 SF (32 values) 128x4-swizzled
  // MXFP8 (E4M3 values, UE8M0 SF per 32) for the raw UE8M0 weight paths only (Cfg::kQ8): codes
  // [T, K] bytes, UE8M0 SF 128x4-swizzled. Not a dequantized-value format.
  kMxfp8Swz128x4 = 5,
  // NVFP4 codes [T, K/2], E4M3 SF 8x4-swizzled (tiles of 8 rows x 4 columns, the TRT-LLM dense
  // activation layout). Read by prep only.
  kNvfp4Swz8x4 = 6,
  // kMxfp8Swz128x4 with the SF 8x4-swizzled (`mm_mxfp8(..., use_8x4_sf_layout=True)`). Read by
  // prep only.
  kMxfp8Swz8x4 = 7,
};

// ---------------------------------------------------------------------------------------------
// Epilogue code (Cfg::kEpi). Compile-time part of the epilogue; runtime values are in EpiArgs.
//   bits 0-1  Fq     output quantization of the GEMM result
//   bits 2-5  recipe NVFP4 recipe of that quantization (kRecipe* bits)
//   bit  6    gated  GEMM1 with a gate/up activation
//   bit  7    gemm2  GEMM2 (writes per (token, slot) rows for the separate finalize)
// ---------------------------------------------------------------------------------------------
enum class Fq : uint8_t {
  kNone = 0,   // write BF16/FP16 (token-wise recipes quantize later in row_quant)
  kNvfp4 = 1,  // quantize to NVFP4 (16 values, E4M3 SF) and write the exact dequantized value
  kMxfp8 = 2,  // M6
  kFp8 = 3,    // M6
};

// Recipe bits, mapping to tensorrt_llm::common::NVFP44Over6Config<E4M3_MAX, ERR_MODE, FAST_MATH>.
constexpr uint8_t kRecipe4over6 = 1u << 0;      // 0: standard NVFP4 quantization
constexpr uint8_t kRecipeE4m3Max256 = 1u << 1;  // E4M3_MAX 256 (else 448)
constexpr uint8_t kRecipeErrMse = 1u << 2;      // NVFP44Over6ErrMode::MSE (else MAE)
constexpr uint8_t kRecipeFastMath = 1u << 3;    // ERR_USE_FAST_MATH
#if defined(FP4_SM90_W4A16)
// EpiArgs::w4a16_flags (the host's w4a16_flags).
constexpr uint8_t kW4a16SwigluParams = 1u << 0;  // SwiGLU with alpha / beta / limit
constexpr uint8_t kW4a16SituLinear = 1u << 1;    // SiTU with a linear beta
// use_fused_finalize: GEMM2 rows scaled by alpha x their routing weight, summed in BF16
constexpr uint8_t kW4a16FusedFinalize = 1u << 2;
#endif

__host__ __device__ constexpr int epi_code(Fq fq, uint8_t recipe, bool gated, bool gemm2) {
  return int(fq) | (int(recipe & 0xF) << 2) | (gated ? 1 << 6 : 0) | (gemm2 ? 1 << 7 : 0);
}
__host__ __device__ constexpr Fq epi_fq(int epi) { return Fq(epi & 3); }
__host__ __device__ constexpr uint8_t epi_recipe(int epi) { return uint8_t((epi >> 2) & 0xF); }
__host__ __device__ constexpr bool epi_gated(int epi) { return (epi >> 6) & 1; }
__host__ __device__ constexpr bool epi_gemm2(int epi) { return (epi >> 7) & 1; }

// ---------------------------------------------------------------------------------------------
// Runtime arguments.
// ---------------------------------------------------------------------------------------------
struct ASrc {
  const uint8_t* codes;         // FP4 codes, or FP8 bytes (afmt_fp8)
  const uint8_t* sf;            // scale bytes (E4M3 / UE8M0)
  int64_t codes_expert_stride;  // bytes; 0 for dense
  int64_t sf_expert_stride;     // bytes; 0 for dense. 128x4: pad128(rows_phys) * pad4(sf_cols)
  int rows;                     // logical rows M (gated: 2 * half_rows)
  int rows_phys;                // physical rows per expert (padding included)
  int k;                        // logical K (values per row)
  int k_phys;                   // physical K per row (padding included); row bytes: a_row_bytes()
  int half_rows;                // gated: rows of one half (physical, padding included); else 0
  int pair_g;                   // Pair::kGroupInterleave group size; else 0
  int num_experts;              // experts addressed by the codes / sf pointers (dense: 1)
  AFmt fmt;
  Pair pair;
};

struct BSrc {
  const void* x;  // BF16/FP16 activations: [tokens, k] (tiled == 0), B tiles (tiled == 1),
                  // NVFP4 packed codes [tokens, k / 2] (tiled == 2, on-the-fly MoE gather), or
                  // flat [tokens, k] FP16/BF16 MoE gather via permuted_src / top_k (tiled == 3)
  int tokens;     // expanded rows (MoE: tokens * top_k after routing) or dense M
  int k;
  int64_t x_ld;  // elements between rows of x (tiled == 0 or 3), or bytes between rows (tiled == 2)
  uint8_t tiled;  // 0: row-major, 1: SW128 B tiles, 2: on-the-fly NVFP4 MoE gather (sa = x_sf),
                  // 3: flat [tokens, k] FP16/BF16 MoE gather via permuted_src / top_k
  // Cfg::kQ8: log2 correction of the e4m3 embeddings (FP4 operands are embedded as E2M1 * 2^-6,
  // FP8 operands are exact): 0 (FP8 x FP8), 6 (one FP4 operand) or 12 (MXFP4 x MXFP4).
  uint8_t q8_c;
  uint8_t x_sf_swz;   // tiled == 2: 0 = XFmt::kNvfp4Linear, 1 = XFmt::kNvfp4Swz128x4
  int32_t x_sf_cols;  // tiled == 2: scale columns per row (>= k / 16)
  // Cfg::kRaw: x holds raw FP16-embedded FP4 codes and sa the compact E4M3 scale tiles of prep
  // (b_sa_byte layout), one (kN * 8)-byte block per (n-tile, K tile). Cfg::kQ8: x holds e4m3
  // bytes (b_tile_byte8 layout) and sa the u16 scale + flag blocks of b_sa_byte8, (kN * 9) bytes
  // per (n-tile, K tile). tiled == 2: NVFP4 activation block scales (x_sf). Null otherwise.
  const uint8_t* sa;
  const int32_t* permuted_src;  // tiled == 2 or 3: [tokens] expanded row -> token * top_k + slot
  int32_t top_k;                // tiled == 2 or 3: top_k divisor for permuted_src -> token index
};

struct EpiArgs {
  const float* alpha;  // per expert (MoE) or scalar (dense) fp32: weight global x input global
  // gated GEMM1 with alpha1 [E, 2]: per expert fp32 alpha of the linear (up) half, alpha the
  // gate's; null = alpha
  const float* alpha_up;
  const float* tok_scale;  // per expanded row fp32 (token-wise recipes); null = none
  // Activation parameters, FP32 [E_local] each (cutlass_fused_moe's SwiGLU alpha / beta /
  // limit, SiTU beta / linear beta); null = the activation's default
  const float* act_x;
  const float* act_y;
  const float* act_z;
  const void* bias;        // per expert [rows], BF16 or FP16 (bias_f16) or FP32 (bias_trtllm);
                           // null = none
  void* out;               // output
  int64_t out_ld;          // elements between output rows
  const float* out_scale;  // per expert fp32 factor of 16-bit output rows (TRT-LLM's per-token
                           // FC1 rows carry output1_scale_scalar, as SM100); null = 1
  const float* fq_global;  // device fp32 scalar or per expert (fq_per_expert): global scale of
                           // the epilogue quantization (Fq != kNone); null = 1
  // TRT-LLM's gemm1_lora_delta, read by the gated GEMM1 with the NVFP4 quantization only: BF16
  // rows of lora_ld values by token * top_k + slot (lora_row[output row]), [up; gate] lora_half
  // apart, added to the activation's inputs; null = none. act_out: the activation (before the
  // quantization) as rows of act_out_ld values by output row; null = none.
  // Overlaid with GEMM2's fused-finalize reduction fields (out_tiled == 2): no launch uses both.
  union {
    struct {
      const void* lora;
      const int32_t* lora_row;
      int64_t lora_ld;
      int64_t lora_half;
      void* act_out;
      int64_t act_out_ld;
    };
    struct {
      const void* fin_weights;  // [tokens, top_k] routing weights (null = 1)
      const int32_t* fin_perm;  // [rows] expanded row -> token * top_k + slot (permuted_src)
      int32_t fin_top_k;
      uint8_t fin_w_dtype;  // 0 fp32, 1 bf16, 2 fp16
    };
  };
  uint8_t act;            // flashinfer.tllm_enums.ActivationType value
  uint8_t fq;             // Fq (same as epi_fq(Cfg::kEpi); kept for runtime checks)
  uint8_t recipe;         // kRecipe* bits (same as epi_recipe(Cfg::kEpi))
  uint8_t out_f16;        // 1: FP16 output, 0: BF16 output
  uint8_t out_tiled;      // 1: GEMM2 input tiles (SW128); 0: row-major; 2: fused BF16x8 reduce
  uint8_t bias_f16;       // 1: FP16 bias, 0: BF16 bias
  uint8_t bias_trtllm;    // 1: TRT-LLM's FP32 bias on the weight's rows, accumulator units
                          // (W4A16's generic module: output units)
  uint8_t fq_per_expert;  // 1: fq_global is [E_local] (TRT-LLM's per-expert scalars)
#if defined(FP4_SM90_W4A16)
  // W4A16 modules: the activation constants of the host's w4a16_consts, by value (SwiGLU:
  // -alpha log2(e), beta, limit; SiTU: beta, 1 / beta, linear beta, 1 / linear beta), and
  // w4a16_flags (kW4a16SwigluParams, kW4a16SituLinear, kW4a16FusedFinalize).
  float w4a16_c[4];
  uint8_t w4a16_flags;
#endif
};

// Persistent schedule written by prep. Expanded rows p are sorted by local expert; expert e owns
// p in [expert_offset[e], expert_offset[e + 1]). Its rows are cut into n-tiles of Cfg::kN rows;
// n-tile t = expert_tile_base[e] + (p - expert_offset[e]) / kN, listed in (tile_expert, tile_n0).
// The GEMM walks t * m_tiles + m_tile with m_tiles = ceil(ASrc::rows / kCtaM). Both GEMMs of one
// MoE call share kN and this list, unless their n differ: then each GEMM gets the list of its own
// n (PrepArgs::n2 for GEMM2) over the same expert_offset.
struct Sched {
  const int32_t* tile_expert;       // [max_tiles] local expert of n-tile t; null: dense (expert 0)
  const int32_t* tile_n0;           // [max_tiles] first expanded row of n-tile t; null: t * kN
  const int32_t* num_tiles;         // device scalar: number of n-tiles; null: max_tiles
  const int32_t* expert_offset;     // [E_local + 1]; null: dense (rows [0, BSrc::tokens))
  const int32_t* expert_tile_base;  // [E_local + 1]; null: dense (t = p / kN)
  int max_tiles;
};

// B tile layout (BSrc::tiled == 1, EpiArgs::out_tiled == 1, prep and row_quant outputs):
// n-tile t, K tile kt (128 values), half kh (64 values), row r in [0, kN), value c in [0, 64):
//   byte = ((t * k_tiles + kt) * 2 + kh) * kN * 128 + r * 128 + (((c / 8) ^ (r % 8)) * 16) + (c %
//   8) * 2
// i.e. one stage of B is contiguous (kN * 256 bytes) and each 64-value half is the wgmma K-major
// 128B-swizzle layout. Rows past the expert's count and values past K are written as 0.
__host__ __device__ constexpr int64_t b_tile_byte(int t, int k_tiles, int kt, int kh, int n, int r,
                                                  int c) {
  return ((int64_t(t) * k_tiles + kt) * 2 + kh) * n * 128 + r * 128 + (((c / 8) ^ (r % 8)) * 16) +
         (c % 8) * 2;
}

// B tile layout of the Q8 path (Cfg::kQ8): one stage is a K tile of 128 e4m3 bytes per row, kN *
// 128 contiguous bytes, one wgmma K-major 128B-swizzle atom row per token r; k32 step s of the tile
// is bytes [32 s, 32 s + 32) of the row (descriptor offset 32 s). Slot c of a step holds the K
// index 8 q + 2 i + h of the step for c = 16 h + 4 q + i (the permutation the weight registers
// use).
__host__ __device__ constexpr int64_t b_tile_byte8(int t, int k_tiles, int kt, int n, int r,
                                                   int c) {
  return (int64_t(t) * k_tiles + kt) * n * 128 + r * 128 + (((c / 16) ^ (r % 8)) * 16) + (c % 16);
}

// Compact activation scale blocks of the Q8 path, (kN * 9) bytes per (n-tile t, K tile kt): four
// k32 steps of kN u16 (the bf16 bit pattern e_a << 7 of 2^(e_a - 127)), then kN flag bytes (1: an
// activation scale byte of the token's four steps is 0 or 255). The token-slot order of a step is
// that of b_sa_byte: pos(r) = ((r >> 1) & 3) * (n / 4) + (r >> 3) * 2 + (r & 1).
__host__ __device__ constexpr int b_sa_pos8(int n, int r) {
  return ((r >> 1) & 3) * (n / 4) + (r >> 3) * 2 + (r & 1);
}
__host__ __device__ constexpr int64_t b_sa_byte8(int t, int k_tiles, int kt, int n, int r,
                                                 int step) {
  return (int64_t(t) * k_tiles + kt) * n * 9 + (step * n + b_sa_pos8(n, r)) * 2;
}
__host__ __device__ constexpr int64_t b_sa_flag8(int t, int k_tiles, int kt, int n, int r) {
  return (int64_t(t) * k_tiles + kt) * n * 9 + n * 8 + b_sa_pos8(n, r);
}

// Compact activation scale tiles of the raw FP16 path, one block of n * 8 bytes per (n-tile t,
// K tile kt): the E4M3 scale of token row r (column r of the wgmma tile), k16 step kb of the K
// tile sits at kb * n + q * (n / 4) + i * 2 + j with r = 8 i + 2 q + j (q = lane % 4 of the
// accumulator fragment). A thread of quad lane q reads its n / 4 bytes of step kb contiguously.
__host__ __device__ constexpr int64_t b_sa_byte(int t, int k_tiles, int kt, int n, int r, int kb) {
  return (int64_t(t) * k_tiles + kt) * n * 8 + kb * n + ((r >> 1) & 3) * (n / 4) + (r >> 3) * 2 +
         (r & 1);
}

// GEMM1 of a MoE call whose GEMMs differ in n (Cfg::kCrossN): the epilogue writes GEMM2's B tiles,
// n2 = 1 << n2_shift rows each, directly. Output row p of expert e is row off = p -
// expert_offset[e] of the expert: row off % n2 of n2-tile expert_tile_base2[e] + off / n2.
struct CrossN {
  const int32_t* expert_tile_base2;  // [E_local + 1] first n2-tile of each expert
  int n2_shift;                      // log2(n2)
};

// Wait-free Stream-K partial-accumulator scratch and atomic arrival counters (zeroed by prep;
// null: Stream-K off). Each partial slice (bid, sk_idx) owns private slot (bid + sk_idx); the
// last-arriving CTA resets locks[sk_idx] = 0 and reduces [b_first .. b_last] in ascending K order.
struct StreamK {
  float* partials;   // [max_sk_slots, kCtaM * kN] FP32 partial accumulators
  int32_t* locks;    // [max_sk_locks] atomic arrival counters (0-initialized, self-resetting)
  int max_sk_slots;  // capacity in private partial slice slots
  int max_sk_locks;  // capacity in split tiles
};

struct GemmArgs {
  ASrc a;
  BSrc b;
  EpiArgs epi;
  Sched sched;
  // Last, so that no other member and no later kernel parameter (the tensor maps) moves.
  CrossN cross;
  StreamK sk;
};
// The kernels' tensor maps start at the 64-byte boundary at or past sizeof(GemmArgs).
static_assert(sizeof(GemmArgs) <= 384, "GemmArgs must keep the offset of the kernels' tensor maps");

// Routing sort, tile list, activation quantization / dequantization (K1 prep.cuh).
// Dense: topk_ids == null, top_k == 1, one expert.
struct PrepArgs {
  const int32_t* topk_ids;  // [tokens, top_k]
  int tokens;
  int top_k;
  int num_experts;
  int local_expert_offset;
  int num_local_experts;
  // activation input
  const void* x;        // [tokens, k] in x_fmt (FP4: packed codes [tokens, k / 2])
  const uint8_t* x_sf;  // FP4 x_fmt only
  int x_sf_cols;        // FP4 x_fmt only: scale columns of an x row (pitch, >= k / block)
  int64_t x_ld;         // elements (BF16/FP16) or bytes (FP4) between rows
  int k;
  XFmt x_fmt;
  const float* x_global;  // input global scale used by in-prep quantization; null = none
  uint8_t quantize;       // 1: quantize BF16/FP16 x with `recipe`, keep the dequantized value
  uint8_t per_token;      // 1: per-token global scale (written to tok_scale)
  uint8_t recipe;         // kRecipe* bits
  uint8_t f16;            // B element type FP16 (else BF16)
  // 1: an NVFP4 x is written as raw FP16-embedded codes (E2M1 * 2^-14, no scale applied) with its
  // E4M3 scales in x_sa_tiles (b_sa_byte layout) instead of dequantized values (Cfg::kRaw).
  uint8_t raw;
  uint8_t* x_sa_tiles;
  // 1 (MoE only): the routing schedule in expert_offset / permuted_src / tile_* is already built
  // by an earlier call; build the B tiles from it and run no routing launch. x rows are then
  // indexed by permuted_src as is (pass top_k 1, tokens = expanded rows).
  uint8_t tiles_only;
  // 1 (routed only): the unrouted entries before the first routed one take rows before expert 0's
  // (expert_offset[0] = their count); later unrouted entries take no row. With the routed entries
  // contiguous and in expert order (grouped GEMM), every routed expanded row is then its entry's
  // own index, so GEMM1 writes straight into an output in input order.
  uint8_t lead_unrouted;
  // [num_local_experts] or null (Q8 paths): the activation scales of token t of expert e are row
  // t + x_sf_row_off[e] of x_sf (grouped GEMM: each group's rows start their own 128x4 tiles).
  const int32_t* x_sf_row_off;
  int n;  // kN of the GEMMs (n-tile size)
  int max_tiles;
  uint8_t x_global_per_expert;  // 1: x_global per local expert (per tensor, MoE only)
  // outputs
  int32_t* expert_offset;     // [num_local_experts + 1]
  int32_t* expert_tile_base;  // [num_local_experts + 1]
  int32_t* permuted_src;      // [tokens * top_k] expanded row -> token * top_k + slot
  int32_t* src_permuted;  // [tokens * top_k] token * top_k + slot -> expanded row (-1: not local)
  int32_t* tile_expert;   // [max_tiles]
  int32_t* tile_n0;       // [max_tiles]
  int32_t* num_tiles;     // device scalar
  void* x_tiles;          // B tiles of GEMM1 (layout above); null when GEMM1 gathers x directly
  float* tok_scale;       // [tokens] by token, written with per_token and quantize; null = none
  void* workspace;        // scratch owned by prep
  // GEMM2's own n-tile list when its n (n2) differs from n (MoE only); n2 = 0: GEMM2 shares n and
  // the list above, and prep does no more.
  int n2;
  int max_tiles2;
  int32_t* expert_tile_base2;  // [num_local_experts + 1]
  int32_t* tile_expert2;       // [max_tiles2]
  int32_t* tile_n02;           // [max_tiles2]
  int32_t* num_tiles2;         // device scalar
  // Per tensor: GEMM2's B tiles (n2 rows each, act_k values per row), which GEMM1 writes row by
  // row; prep zeroes their padding rows, the rows past an expert's count in its last n2-tile.
  // Null: none (per token, row_quant writes those tiles whole).
  void* act_tiles;
  int act_k;
  // 1: dequantize NVFP4 input once into flat [tokens, k] FP16/BF16 rows in x_tiles (L2-warm)
  // for GEMM1's b_gather_moe (BSrc::tiled == 3).
  uint8_t x_flat;
  // Non-null: zero [tokens, k] BF16 output buffer (row stride zero_out_ld elements) inside
  // prep_route_small or prep_tiles<kFp4Flat> for GEMM2 fused BF16x8 finalize reduction.
  void* zero_out;
  int64_t zero_out_ld;
  // Non-null: zero [sk_max_locks] wait-free Stream-K arrival counters inside
  // prep_route_small / prep_scan.
  int32_t* sk_locks;
  int sk_max_locks;
};

// Token-wise quantization of the GEMM2 input after the GEMM1 epilogue (K3 row_quant.cuh).
struct RowQuantArgs {
  const void* in;  // GEMM1 activation output [expanded rows, cols], BF16/FP16 row-major
  int64_t in_ld;
  int rows;
  int cols;
  uint8_t in_f16;
  uint8_t recipe;  // kRecipe* bits
  uint8_t out_f16;
  int n;             // kN (tile size of the GEMM2 B tiles)
  const float* gsi;  // inverse global scale (device scalar); null = the recipe's 1 / (6 e4m3Max)
  const int32_t* expert_offset;
  const int32_t* expert_tile_base;
  const int32_t* num_tiles;
  void* out_tiles;   // GEMM2 B tiles (layout above)
  float* tok_scale;  // [rows] per expanded row
  // Optional caller copy of the quantized input in (token, slot) order (fc2_input_out, MoE only;
  // null = none): codes [rows, fq_cols / 2], linear E4M3 scales [rows, fq_cols / 16] and token
  // scales [rows], fq_cols >= cols with the columns past cols zero; rows of other ranks' experts
  // all zero.
  uint8_t* fq_codes;
  uint8_t* fq_sf;
  float* fq_tok;
  const int32_t* fq_src;  // [rows] expanded row -> token * top_k + slot (PrepArgs::permuted_src)
  const int32_t* fq_dst;  // [rows] token * top_k + slot -> expanded row, -1: not local
  int fq_cols;
};

// Ordered top-k sum: out[token] = sum_{slot = 0..top_k-1} w[token, slot] * y[row(token,
// slot)].
struct FinalizeArgs {
  const void* y;  // GEMM2 output [expanded rows, hidden]
  int64_t y_ld;
  uint8_t y_dtype;  // 0 fp32, 1 bf16, 2 fp16
  const int32_t* src_permuted;
  const void* topk_weights;  // [tokens, top_k]; null = 1
  uint8_t w_dtype;           // 0 fp32, 1 bf16, 2 fp16
  void* out;                 // [tokens, hidden]
  int64_t out_ld;
  uint8_t out_f16;
  int tokens;
  int top_k;
  int hidden;
  uint8_t keep_unrouted;  // 1: tokens without a local row keep their out row
#if defined(FP4_SM90_W4A16)
  uint8_t fused;  // kW4a16FusedFinalize: y rows carry their weights, summed in BF16
#endif
};

// ---------------------------------------------------------------------------------------------
// Compile-time configuration: CTA_M in {128, 256, 512}, N in {8, ..., 256},
// accumulators per consumer thread kM64PerWarpGroup * N / 2 <= 128, STAGES >= 2.
// APath selects the internal A path compared at the first build: kN1 consumers fragment
// the native stage directly, kN2 the producer re-stages it into the 64-row x K128 block layout.
// F16 is the wgmma operand type (FP16 instead of BF16); the output dtype is EpiArgs::out_f16.
// Named barriers 1..4 are reserved for consumer warp groups 0..3 epilogue staging; barrier 5 is
// the consumer-only barrier (bar_sync_consumers).
// ---------------------------------------------------------------------------------------------
enum class APath : uint8_t { kN1 = 0, kN2 = 1 };

// Columns covered by one consumer warp group in GEMM2 (shared by host fused-finalize alignment
// guard and Epilogue::kWgCols).
__host__ __device__ constexpr int fin_red_wg_cols(int cta_m) { return cta_m == 128 ? 64 : 128; }

// CROSS_N_: GEMM1 writes GEMM2's B tiles of another n (CrossN); a separate instance, so that a
// call whose GEMMs share n runs the kernels without it.
// WIDE_: the weight scale row terms do not fit the 32-bit unit table (a_sf_wide); their own
// instance again (WideCfg), chosen by the launch, so that no other kernel carries the wide decode.
// RAW_: the raw-code path (NVFP4 weights x NVFP4 activations). The wgmma operands are the FP4 codes
// embedded into FP16 as they are (E2M1 * 2^-14, no scale applied, F16_ true); every k16 step is an
// independent partial P (scale-d 0) that the FP32 accumulators take as acc += P * sw * sa, with sw
// the weight scale of the row and sa the activation scale of the token.
// With UE8M0 weight scales (MXFP4 or MXFP8 weights) RAW_ is the Q8 path (kQ8, F16_ false): MXFP8
// (or, with MXFP4 weights, MXFP4) activations, e4m3 wgmma m64nNk32 on FP4 codes embedded as they
// are (E2M1 * 2^-6) and FP8 bytes unchanged, every k32 step an independent partial P,
// acc += P * 2^(e_w + e_a + c - 254).
template <int CTA_M_, int N_, int STAGES_, AFmt AF_, bool F16_, int EPI_, APath AP_ = APath::kN1,
          bool CROSS_N_ = false, bool RAW_ = false, bool WIDE_ = false, bool K256_ = false,
          bool TWO_CTA_ = false, bool K64_ = false>
struct Cfg {
  static constexpr int kCtaM = CTA_M_;
  static constexpr int kN = N_;
  static constexpr int kStages = STAGES_;
  static constexpr AFmt kAFmt = AF_;
  static constexpr bool kF16 = F16_;
  static constexpr int kEpi = EPI_;
  static constexpr APath kAPath = AP_;
  static constexpr bool kCrossN = CROSS_N_;
  static constexpr bool kRaw = RAW_;
  static constexpr bool kWide = WIDE_;
  static constexpr bool kK256 = K256_;
  // 2 CTAs per SM: non-warp-specialized 256-thread CTA (2 consumer WGs, 128 regs/thread, half
  // dynamic shared memory, grid up to 2 * num_sms).
  static constexpr bool kTwoCta = TWO_CTA_;
  // K=64 warp-specialized mode: 32B TMA swizzle + 512B 128x4 SF bulk + single SW128 B half,
  // 4-5 stages (~85-145 KiB SMEM leaving >100 KiB L1 cache for flat gather and doubling G2
  // Stream-K granularity).
  static constexpr bool kK64 = K64_;
  static constexpr bool kQ8 = RAW_ && sf_kind(AF_) == SfKind::kUE8M0;
  // 128 weight-code bytes per row and shared-memory stage (K256 FP4, or K128 FP8) instead of 64.
  static constexpr bool kWideRow = kK256 || afmt_fp8(AF_);

  static constexpr int kTileK = kK256 ? 256 : (kK64 ? 64 : 128);
  static constexpr int kConsumerWarpGroups = (kCtaM == 512) ? 4 : 2;
  // kTwoCta uses a non-warp-specialized 256-thread CTA (2 consumer WGs, 128 regs/thread, 2 CTA/SM)
  // so every thread computes wgmma and participates in cp.async B gather without producer warp/reg
  // overhead. CTA_M == 512 uses 1 producer + 4 consumer WGs (640 threads, kM64 = 2).
  static constexpr int kProducerWarpGroups = kTwoCta ? 0 : 1;
  static constexpr int kThreads = 128 * (kProducerWarpGroups + kConsumerWarpGroups);
  static constexpr int kConsumerThreads = 128 * kConsumerWarpGroups;
  static constexpr int kMinBlocks = kTwoCta ? 2 : 1;
  // Dynamic shared memory of one CTA. 2 CTAs: 2 * (kSmemBudget + 1024 reserved) = 228 KiB.
  static constexpr int kSmemBudget = kTwoCta ? (kSmemLimit + 1024) / 2 - 1024 : kSmemLimit;
  static constexpr int kM64PerWarpGroup = (kCtaM / 64) / kConsumerWarpGroups;
  static constexpr int kAccPerThread = kM64PerWarpGroup * kN / 2;
  static constexpr int kSfBlock = sf_block(AF_);
  // Register split:
  //  - kTwoCta (256 thr, 2 CTA/SM): no setmaxnreg; __launch_bounds__(256, 2) gives 128 regs/thr.
  //  - CTA_M == 512 (640 thr, 1 CTA/SM, 96 init regs): 32 prod / 112 cons (exact H100 640-thr
  //    register pool: (96-32)*128 = 8192 == (112-96)*512 = 8192).
  //  - CTA_M <= 256 (384 thr, 1 CTA/SM, 168 init regs): 80/200 (K256), 56/200 (N <= 32, acc <= 32),
  //    40/232 otherwise.
  static constexpr int kProducerRegs =
      kTwoCta ? 0
              : (kCtaM == 512
                     ? 32
                     : ((kK256 && kN <= 32) ? 80 : ((kN <= 32 && kAccPerThread <= 32) ? 56 : 40)));
  static constexpr int kConsumerRegs =
      kTwoCta ? 128 : (kCtaM == 512 ? 112 : ((kN <= 32 && kAccPerThread <= 32) ? 200 : 232));

  static_assert(kCtaM == 128 || kCtaM == 256 || kCtaM == 512, "CTA_M must be 128, 256, or 512");
  static_assert(kN >= 8 && kN <= 256 && (kN % 8) == 0, "N must be a multiple of 8 in [8, 256]");
  static_assert(!kK256 || (!kTwoCta && !kK64 && kAPath == APath::kN1 && kF16 && !kRaw && !kQ8 &&
                           !kCrossN &&
                           ((kCtaM == 128 && kN <= 32) || (kCtaM == 256 && kN <= 64) ||
                            (kCtaM == 512 && kN <= 16))),
                "kK256 is kN1 FP16 (128x<=32, 256x<=64, or 512x<=16)");
  static_assert(!kTwoCta || (!kK64 && kAPath == APath::kN1 && kF16 && !kRaw && !kQ8 && !kCrossN &&
                             (kCtaM == 128 || kCtaM == 256) && kN <= 24),
                "kTwoCta is kN1 FP16 with CTA_M in {128, 256} and N <= 24");
  static_assert(!kK64 || (!kK256 && !kTwoCta && kAPath == APath::kN1 && kF16 && !kRaw && !kQ8 &&
                          !kCrossN && (kCtaM == 256 || kCtaM == 512) && kN >= 16 && kN <= 128),
                "kK64 is kN1 FP16 with CTA_M in {256, 512} and N in [16, 128]");
  static_assert((!kRaw && !kQ8 && !kCrossN) || (kN & (kN - 1)) == 0,
                "kRaw, kQ8 and kCrossN require power-of-two N");
  static_assert(!afmt_fp8(AF_) || (kQ8 && kAPath == APath::kN1),
                "FP8 weight codes are read by the raw e4m3 path only");
  static_assert(kAccPerThread <= 128, "accumulators per consumer thread exceed 128");
  static_assert(kStages >= 2, "at least two stages");
  static_assert(!kRaw || ((kQ8 ? !kF16 : kF16) && !kCrossN && kN >= 16 && kAccPerThread <= 64),
                "the raw path is FP16 with E4M3 weight scales or e4m3 with UE8M0 weight scales "
                "(kQ8), n >= 16 and at most 64 accumulators (the partial takes as many registers "
                "again)");
  static_assert(kTwoCta ? (kThreads == 256 && kConsumerRegs * kThreads * kMinBlocks <= 65536)
                : kCtaM == 512
                    ? (kProducerRegs * 128 + kConsumerRegs * 512 <= 96 * 640 && kConsumerRegs >= 96)
                    : (kProducerRegs * 128 + kConsumerRegs * 256 <= 168 * 384 &&
                       kConsumerRegs >= 168),
                "register file (setmaxnreg.inc must be covered by what setmaxnreg.dec releases)");
};

template <class C>
using WideCfg = Cfg<C::kCtaM, C::kN, C::kStages, C::kAFmt, C::kF16, C::kEpi, C::kAPath, C::kCrossN,
                    C::kRaw, true, C::kK256, C::kTwoCta, C::kK64>;

}  // namespace fp4_sm90
}  // namespace flashinfer
