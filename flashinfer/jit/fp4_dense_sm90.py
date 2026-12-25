"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from . import env as jit_env
from .core import JitSpec, gen_jit_spec, sm90a_nvcc_flags
from .utils import write_if_different

#: Weight formats (``fp4_sm90::AFmt`` names) a dense module is built for.
#: ``nvfp4_trtllm_shuffled`` is the dense weight of ``mm_fp4``'s ``trtllm`` backend (rows in the
#: TRT-LLM epilogue-tile shuffle).
FP4_DENSE_SM90_A_FMTS = {
    "nvfp4_trtllm_shuffled": 0,
    "nvfp4_swz128x4": 1,
    "nvfp4_linear_sf": 2,
    "mxfp4_swz128x4": 4,
    "mxfp8_swz128x4": 5,
    "mxfp8_trtllm_shuffled": 6,
    "mxfp8_trtllm_blocked": 7,
}

#: GEMM instantiation parts of ``csrc/fp4_dense_sm90.cu`` (tactic shape x APath), one source each
#: so that the wgmma kernels compile in parallel. Must match ``kNumParts`` there.
FP4_DENSE_SM90_PARTS = 22


def gen_fp4_dense_sm90_module(
    f16: bool, a_fmt: str, raw: bool = False, f32_out: bool = False
) -> JitSpec:
    """SM90 (wgmma) dense FP4 GEMM (``csrc/fp4_dense_sm90.cu``), sm_90a only.

    One module per weight (wgmma A operand) format ``a_fmt`` (a name of
    ``FP4_DENSE_SM90_A_FMTS``) and per ``f16``, the wgmma B operand type (FP16 instead of
    BF16; MX weights are BF16 only, their E8M0 scales overflow FP16). The output type is a
    runtime argument; ``f32_out`` builds a module of its own that writes the FP32 product
    instead (``mm_nvfp4_svdquant`` adds its low-rank term to it). The FP4 activation dequantization of the prep kernel runs in software
    (FLASHINFER_FP4_SOFTWARE_CVT).

    ``raw`` builds the raw-code variant for NVFP4 weights x NVFP4 x (FP16 operands): both operands
    enter the tensor core as their FP4 codes placed into FP16 bits (no value is restored), each
    k16 step gives an independent partial, and the E4M3 block scales of the weight row and of the
    token are applied to the FP32 partial. The module name and the defines differ, so it has its
    own JIT cache entry next to the value-restoring module.

    ``raw`` with MXFP4 weights (BF16 operand type, no FP16) is the e4m3 variant: the weight codes
    and an MXFP8 or MXFP4 x enter the tensor core as e4m3 bytes (k32 wgmma, no value restored and
    no conversion), and the UE8M0 scales of both sides are applied to the FP32 partial.
    MXFP8 weights (``mm_mxfp8``) exist only in this variant, with an MXFP8 x.
    """
    if a_fmt not in FP4_DENSE_SM90_A_FMTS:
        raise ValueError(
            f"unknown SM90 dense FP4 weight format {a_fmt!r}; "
            f"expected one of {sorted(FP4_DENSE_SM90_A_FMTS)}"
        )
    if f16 and a_fmt.startswith("mxfp"):
        raise ValueError(
            "SM90 dense MX weights need the BF16 wgmma operand (E8M0 scales overflow FP16)"
        )
    if a_fmt.startswith("mxfp8") and not raw:
        raise ValueError("SM90 dense MXFP8 weights have the raw e4m3 module only")
    if raw and not (f16 if a_fmt.startswith("nvfp4") else not f16):
        raise ValueError(
            "the SM90 raw-code dense module is NVFP4 weights with FP16 operands or MX weights "
            "with e4m3 operands (f16 False)"
        )
    name = f"fp4_dense_sm90_{a_fmt}" + ("_f16" if f16 else "") + ("_raw" if raw else "")
    name += "_f32out" if f32_out else ""
    defines = [
        "ENABLE_BF16",
        "ENABLE_FP8",
        "ENABLE_FP4",
        "FLASHINFER_FP4_SOFTWARE_CVT",
        "FP4_SM90_RECIPE=0",  # no in-prep quantization: one (unused) quantizer is compiled
        "FLASHINFER_FP4_SM90_EXACT=0",
        "FP4_SM90_ACT=9",  # ActivationType.Identity: the epilogue skips the run-time switch
        f"FP4_DENSE_SM90_AFMT={FP4_DENSE_SM90_A_FMTS[a_fmt]}",
        f"FP4_DENSE_SM90_F16={int(f16)}",
        f"FP4_DENSE_SM90_RAW={int(raw)}",
    ]
    if f32_out:
        defines.append("FP4_SM90_OUT_F32")
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / name
    parts = []
    for part in range(FP4_DENSE_SM90_PARTS):
        path = gen_directory / f"fp4_dense_sm90_part{part}.cu"
        write_if_different(
            path, f'#define FP4_DENSE_SM90_PART {part}\n#include "fp4_dense_sm90.cu"\n'
        )
        parts.append(path)
    nv_internal = jit_env.FLASHINFER_CSRC_DIR / "nv_internal"
    return gen_jit_spec(
        name,
        [jit_env.FLASHINFER_CSRC_DIR / "fp4_dense_sm90.cu", *parts],
        extra_cuda_cflags=sm90a_nvcc_flags + [f"-D{d}" for d in defines],
        extra_include_paths=[nv_internal, nv_internal / "include"],
        # The MX raw (Q8) per-step ``fmaf`` must be a single non-FTZ RN
        # FFMA: its product may land in the FP32 subnormal range and the
        # model relies on gradual underflow.  ``-use_fast_math`` would turn
        # every FFMA/FMUL into ``.FTZ``.
        use_fast_math=not (raw and a_fmt.startswith("mxfp")),
    )
