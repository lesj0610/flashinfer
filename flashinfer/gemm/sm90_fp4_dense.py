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

SM90 (wgmma) dense FP4 GEMM (``csrc/fp4_dense_sm90.cu``).

The SM100+ dense entry points ``mm_bf16_fp4`` and ``mm_fp4`` run on SM90 here, on the
operands in each entry point's own SM100+ format. The kernel reads the bytes the caller
prepared (``Sm90WeightView``): no call reorders a weight that SM90's preparation returned, or
caches a data pointer. Every backend name of an entry point keeps its SM100+ requirements and
reaches this module only after them.

Weight formats (``AFmt``) by entry point and backend:

* ``mm_bf16_fp4``  cudnn, blackwell-native: ``LINEAR_SF`` (uint8 ``[N, K/2]``, linear E4M3
  ``[N, K/16]``); cute-dsl (SM10x prep), cute-dsl-native, blackwell-tiled (SM90 prep):
  ``NVFP4_SWZ128X4``. cute-dsl's and blackwell-tiled's int32 ``[K/16, 2N]`` SM100+ weight is
  converted to ``LINEAR_SF`` on each call.
* ``mm_fp4`` NVFP4: ``NVFP4_SWZ128X4``, trtllm: ``NVFP4_TRTLLM_SHUFFLED``; MXFP4:
  ``MXFP4_SWZ128X4``.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, List, Optional, Tuple

import torch

from ..api_logging import _is_current_stream_capturing
from ..autotuner import AutoTuner, OptimizationProfile, TunableRunner
from ..fused_moe.sm90.spec import AFmt, Pair, Sm90WeightView, XFmt
from ..jit.fp4_dense_sm90 import gen_fp4_dense_sm90_module
from ..trtllm_low_latency_gemm import _LLGEMM_TUNING_CONFIG

__all__ = [
    "SM90_DENSE_TACTICS",
    "Sm90Fp4DenseRunner",
    "default_sm90_dense_tactic",
    "sm90_dense_weight_view",
    "sm90_fp4_dense",
    "sm90_grouped_mm_fp4",
    "sm90_grouped_mm_mxfp8",
    "sm90_bmm_mxfp8",
    "sm90_mm_bf16_fp4",
    "sm90_mm_fp4",
    "sm90_trtllm_fp8_gemm",
]

#: Tactic shapes (cta_m, n, stages); stages 0 = the most that fit shared memory, as built.
SM90_DENSE_TACTICS: Tuple[Tuple[int, int, int], ...] = tuple(
    (cta_m, n, 0)
    for cta_m in (128, 256)
    for n in (8, 16, 32, 64, 128, 256)
    if (cta_m // 128) * n // 2 <= 128
)

_DENSE_A_FMTS = {
    AFmt.NVFP4_TRTLLM_SHUFFLED: "nvfp4_trtllm_shuffled",
    AFmt.NVFP4_SWZ128X4: "nvfp4_swz128x4",
    AFmt.NVFP4_LINEAR_SF: "nvfp4_linear_sf",
    AFmt.MXFP4_SWZ128X4: "mxfp4_swz128x4",
    AFmt.MXFP8_SWZ128X4: "mxfp8_swz128x4",
    AFmt.MXFP8_TRTLLM_SHUFFLED: "mxfp8_trtllm_shuffled",
    AFmt.MXFP8_TRTLLM_BLOCKED: "mxfp8_trtllm_blocked",
}
_MXFP8_A_FMTS = (
    AFmt.MXFP8_SWZ128X4,
    AFmt.MXFP8_TRTLLM_SHUFFLED,
    AFmt.MXFP8_TRTLLM_BLOCKED,
)
_SHUFFLED_A_FMTS = (
    AFmt.NVFP4_TRTLLM_SHUFFLED,
    AFmt.MXFP8_TRTLLM_SHUFFLED,
    AFmt.MXFP8_TRTLLM_BLOCKED,
)
# values per scale byte
_BLOCK32_A_FMTS = (AFmt.MXFP4_SWZ128X4, *_MXFP8_A_FMTS)
_ACT_LAYOUTS = {
    "128x4": XFmt.NVFP4_SWZ128X4,
    "8x4": XFmt.NVFP4_SWZ8X4,
    "linear": XFmt.NVFP4_LINEAR,
}


@functools.cache
def get_fp4_dense_sm90_module(
    f16: bool, a_fmt: AFmt, raw: bool = False, f32_out: bool = False
):
    if a_fmt not in _DENSE_A_FMTS:
        raise ValueError(f"SM90 dense FP4 has no weight format {a_fmt!r}")
    spec = gen_fp4_dense_sm90_module(f16, _DENSE_A_FMTS[a_fmt], raw, f32_out)
    return spec.build_and_load()


@functools.cache
def _module_tactics(
    f16: bool, a_fmt: AFmt, a_path: int, raw: bool = False, f32_out: bool = False
) -> Tuple[Tuple[int, int, int], ...]:
    module = get_fp4_dense_sm90_module(f16, a_fmt, raw, f32_out)
    flat = list(module.fp4_dense_sm90_tactics(a_path))
    return tuple(tuple(flat[i : i + 3]) for i in range(0, len(flat), 3))


def default_sm90_dense_tactic(m: int, raw: bool = False) -> Tuple[int, int, int]:
    """Untuned tactic: CTA_M 128, n the smallest power of two in [8, 256] at least M
    ([16, 128] for the raw-code module, the n of its shapes)."""
    n, n_max = (16, 128) if raw else (8, 256)
    while n < m and n < n_max:
        n *= 2
    return (128, n, 0)


_ones_cache: dict = {}


def _ones(device: torch.device) -> torch.Tensor:
    """The fp32 scalar 1 for calls without an alpha (a constant, not derived from a weight)."""
    key = (device.type, device.index)
    value = _ones_cache.get(key)
    if value is None:
        if _is_current_stream_capturing():
            raise RuntimeError(
                "SM90 dense FP4 needs a constant on the device; run one call before "
                "capturing it in a CUDA graph."
            )
        value = _ones_cache[key] = torch.ones(1, dtype=torch.float32, device=device)
    return value


_unit_sf_cache: dict = {}


def _unit_sf(device: torch.device, nbytes: int) -> torch.Tensor:
    """At least ``nbytes`` UE8M0 scale bytes of 1.0 (127), for FP8 operands that carry no
    block scales. Sizes are powers of two and no buffer is released, so a kernel or a captured
    CUDA graph never reads freed memory."""
    size = max(1 << 20, 1 << (nbytes - 1).bit_length())
    key = (device.type, device.index, size)
    value = _unit_sf_cache.get(key)
    if value is None:
        if _is_current_stream_capturing():
            raise RuntimeError(
                "SM90 FP8 GEMM needs a constant on the device; run one call of this shape "
                "before capturing it in a CUDA graph."
            )
        # filled on a stream of its own and waited for, so any stream may read it
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            value = torch.full((size,), 127, dtype=torch.uint8, device=device)
        stream.synchronize()
        _unit_sf_cache[key] = value
    return value


def _pad(x: int, y: int) -> int:
    return -(-x // y) * y


def _flat_bytes(t: torch.Tensor, nbytes: int) -> torch.Tensor:
    """``nbytes`` bytes of ``t``'s storage from its first element, as a flat uint8 alias (no
    copy). A strided view of one dense block (the 6-D scale view of the SM10x cute-dsl
    prep) is read by its base pointer."""
    if t.is_contiguous():
        return t.view(torch.uint8).reshape(-1)
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
        t.untyped_storage(), t.storage_offset() * t.element_size(), (nbytes,), (1,)
    )


def _sf_bytes_needed(a_fmt: AFmt, rows: int, k: int) -> int:
    if a_fmt == AFmt.NVFP4_LINEAR_SF:
        return rows * (k // 16)
    block = 32 if a_fmt in _BLOCK32_A_FMTS else 16
    return _pad(rows, 128) * _pad(-(-k // block), 4)


def sm90_dense_weight_view(
    entry: str, a_fmt: AFmt, codes: torch.Tensor, sf: torch.Tensor, rows: int, k: int
) -> Sm90WeightView:
    """The ``Sm90WeightView`` of a dense weight as an SM100+ entry point prepared it (a
    description of the caller's bytes: no copy). ``codes`` holds the ``rows * k / 2`` bytes
    of uint8 ``[rows, k / 2]`` (MXFP8 formats: the ``rows * k`` bytes of e4m3
    ``[rows, k]``) and ``sf`` the scale bytes of ``a_fmt``; a layout the format does not
    describe is rejected."""
    if a_fmt not in _DENSE_A_FMTS:
        raise ValueError(f"SM90 dense FP4 has no weight format {a_fmt!r}")
    block = 32 if a_fmt in _BLOCK32_A_FMTS else 16
    if rows <= 0 or k <= 0 or k % block:
        raise ValueError(
            f"{entry}: N = {rows} and K = {k} must be positive, K % {block} == 0"
        )
    if a_fmt in _SHUFFLED_A_FMTS and rows % 32:
        raise ValueError(
            f"{entry}: a shuffled weight needs N % 32 == 0, got N = {rows}"
        )
    if not codes.is_contiguous():
        raise ValueError(f"{entry}: the packed weight must be contiguous")
    code_bytes = rows * k if a_fmt in _MXFP8_A_FMTS else rows * k // 2
    if codes.numel() * codes.element_size() != code_bytes:
        raise ValueError(
            f"{entry}: the packed weight holds {codes.numel() * codes.element_size()} bytes, "
            f"expected {code_bytes} for N = {rows}, K = {k}"
        )
    need = _sf_bytes_needed(a_fmt, rows, k)
    have = sf.numel() * sf.element_size()
    exact = a_fmt == AFmt.NVFP4_LINEAR_SF
    if (have != need) if exact else (have < need):
        raise ValueError(
            f"{entry}: the block scales hold {have} bytes, expected "
            f"{'' if exact else 'at least '}{need} for {a_fmt.name}, N = {rows}, K = {k}"
        )
    return Sm90WeightView(
        entry=entry,
        a_fmt=a_fmt,
        pair=Pair.NONE,
        codes=_flat_bytes(codes, code_bytes),
        sf=_flat_bytes(sf, need),
        num_experts=1,
        rows=rows,
        rows_phys=rows,
        k=k,
        k_phys=k,
        codes_expert_stride=0,
        sf_expert_stride=0,
    )


def _geometry(w: Sm90WeightView) -> List[int]:
    return [
        int(w.a_fmt),
        int(w.pair),
        w.rows,
        w.rows_phys,
        w.k,
        w.k_phys,
        w.half_rows,
        w.pair_g,
        w.codes_expert_stride,
        w.sf_expert_stride,
    ]


def _alpha_args(
    alpha: Optional[torch.Tensor], m: int, device: torch.device
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(scalar alpha, per-token scales or None): ``alpha`` is None, a scalar, or ``[m]``."""
    if alpha is None:
        return _ones(device), None
    if alpha.dtype != torch.float32 or alpha.device != device:
        raise ValueError(
            f"alpha must be a float32 tensor on {device}, got {alpha.dtype}"
        )
    if alpha.numel() == 1:
        return alpha.reshape(1), None
    if alpha.numel() != m:
        raise ValueError(
            f"alpha must be a scalar or one scale per row of a, got {alpha.numel()} for m = {m}"
        )
    return _ones(device), alpha.reshape(-1).contiguous()


def _run(
    a: torch.Tensor,
    a_sf: Optional[torch.Tensor],
    w: Sm90WeightView,
    alpha: Optional[torch.Tensor],
    out: torch.Tensor,
    tactic: Tuple[int, int, int],
    a_layout: str,
    a_path: int,
    raw: bool = False,
) -> None:
    m = a.shape[0]
    block_mx = w.a_fmt == AFmt.MXFP4_SWZ128X4
    fp8_w = w.a_fmt in _MXFP8_A_FMTS
    mx8 = raw and (block_mx or fp8_w) and a.dtype == torch.float8_e4m3fn
    if fp8_w and not mx8:
        raise ValueError(
            "MXFP8 weights take an MXFP8 (float8_e4m3fn) activation on the raw path"
        )
    if raw and not (a.dtype == torch.uint8 or mx8):
        raise ValueError(
            "the raw-code path takes an NVFP4 activation for NVFP4 weights, and an MXFP4 "
            "(uint8 codes) or MXFP8 (float8_e4m3fn) activation for MXFP4 weights, each "
            "with block scales"
        )
    if mx8:  # e4m3 bytes [M, K] with UE8M0 scales per 32 (raw e4m3 path)
        # 8x4-swizzled activation scales: mm_mxfp8's use_8x4_sf_layout (MXFP8 weights)
        if a_sf is None or a_layout not in (("128x4", "8x4") if fp8_w else ("128x4",)):
            raise ValueError(
                "an MXFP8 activation takes swizzled UE8M0 block scales (128x4, or 8x4 "
                "with MXFP8 weights)"
            )
        if not a.is_contiguous() or not a_sf.is_contiguous():
            raise ValueError(
                "MXFP8 activation bytes and block scales must be contiguous"
            )
        k = a.shape[1]
        f16 = False
        if a_layout == "8x4":
            x_fmt, row_pad = XFmt.MXFP8_SWZ8X4, 8
        else:
            x_fmt, row_pad = XFmt.MXFP8_SWZ128X4, 128
        need = _pad(m, row_pad) * _pad(-(-k // 32), 4)
        if a_sf.numel() * a_sf.element_size() < need:
            raise ValueError(
                f"the activation block scales hold {a_sf.numel() * a_sf.element_size()} "
                f"bytes, expected at least {need} for the {a_layout} layout"
            )
        x_sf = _flat_bytes(a_sf, need)
        a = a.view(torch.uint8)
    elif a.dtype in (torch.bfloat16, torch.float16):
        if a_sf is not None:
            raise ValueError("a 16-bit activation takes no scales")
        f16 = a.dtype == torch.float16
        x_fmt = XFmt.F16 if f16 else XFmt.BF16
        x_sf = None
        k = a.shape[1]
    else:
        if a.dtype != torch.uint8 or a_sf is None:
            raise ValueError(
                "an FP4 activation is uint8 codes [M, K / 2] with block scales"
            )
        if not a.is_contiguous() or not a_sf.is_contiguous():
            raise ValueError("FP4 activation codes and block scales must be contiguous")
        k = a.shape[1] * 2
        # NVFP4 weights: the restored values (code x E4M3 scale, exact in FP16) enter the FP16
        # tensor core; MXFP4 weights keep BF16 (E8M0 scales overflow FP16)
        f16 = not block_mx
        if block_mx:  # MXFP4 activations of an MXFP4 weight, restored by prep
            if a_layout != "128x4":
                raise ValueError("MXFP4 scales are 128x4-swizzled")
            x_fmt, block = XFmt.MXFP4_SWZ128X4, 32
        else:
            if a_layout not in _ACT_LAYOUTS:
                raise ValueError(f"unknown activation scale layout {a_layout!r}")
            x_fmt, block = _ACT_LAYOUTS[a_layout], 16
        if a_layout == "linear":
            need = m * (k // block)
        elif a_layout == "8x4":
            need = _pad(m, 8) * _pad(k // block, 4)
        else:
            need = _pad(m, 128) * _pad(-(-k // block), 4)
        if a_sf.numel() * a_sf.element_size() < need:
            raise ValueError(
                f"the activation block scales hold {a_sf.numel() * a_sf.element_size()} "
                f"bytes, expected at least {need} for the {a_layout} layout"
            )
        x_sf = _flat_bytes(a_sf, need)
    if f16 and block_mx:
        raise ValueError(
            "MXFP4 weights need the BF16 wgmma operand; use a BF16 activation"
        )
    if k != w.k:
        raise ValueError(f"a has K = {k} but the weight has K = {w.k}")
    if out.shape != (m, w.rows) or out.stride(-1) != 1:
        raise ValueError(f"out must be [{m}, {w.rows}] with contiguous rows")
    alpha_s, tok = _alpha_args(alpha, m, a.device)
    # raw: both operands enter the tensor core as FP4 codes placed into FP16 bits (NVFP4 weights)
    # or as e4m3 bytes (MXFP4 weights, BF16 module type slot unused)
    module = get_fp4_dense_sm90_module(f16, w.a_fmt, raw, out.dtype == torch.float32)
    cta_m, n, stages = tactic
    workspace = torch.empty(
        module.fp4_dense_sm90_workspace_bytes(m, k, int(x_fmt), n),
        dtype=torch.uint8,
        device=a.device,
    )
    module.fp4_dense_sm90_run(
        a,
        x_sf,
        int(x_fmt),
        w.codes,
        w.sf,
        _geometry(w),
        alpha_s,
        tok,
        workspace,
        out,
        cta_m,
        n,
        stages,
        a_path,
    )


def sm90_fp4_dense(
    a: torch.Tensor,
    a_sf: Optional[torch.Tensor],
    w: Sm90WeightView,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    *,
    tactic: Any = -1,
    out: Optional[torch.Tensor] = None,
    a_layout: str = "128x4",
    a_path: int = 0,
    raw: bool = False,
) -> torch.Tensor:
    """``out[M, N] = (a @ dequant(w)^T) * alpha`` on SM90 (wgmma, weights are the A operand).

    Parameters
    ----------
    a: torch.Tensor
        BF16/FP16 activations ``[M, K]`` (W4A16: the GEMM reads them directly), or FP4
        activations: uint8 codes ``[M, K / 2]`` (W4A4: restored to exact values by the prep
        kernel, FP16 for NVFP4 weights and BF16 for MXFP4 weights; NVFP4 for NVFP4 weights,
        MXFP4 for MXFP4 weights).
    a_sf: Optional[torch.Tensor]
        Block scales of FP4 activations in ``a_layout``, None for 16-bit ``a``.
    w: Sm90WeightView
        The weight (``sm90_dense_weight_view``); no gate/up pairing.
    alpha: Optional[torch.Tensor]
        None (1), an fp32 scalar, or an fp32 tensor with one scale per row of ``a``
        (applied in the epilogue, the per-token alpha of ``mm_fp4``).
    out_dtype: torch.dtype
        ``torch.bfloat16`` or ``torch.float16``.
    tactic: Union[int, Tuple[int, int, int]]
        ``(cta_m, n, stages)`` of the tactic table, or -1 for ``default_sm90_dense_tactic``.
    out: Optional[torch.Tensor]
        Preallocated ``[M, N]`` output of ``out_dtype``.
    a_layout: str
        ``"128x4"``, ``"8x4"`` or ``"linear"``: the NVFP4 activation scale layout.
    a_path: int
        0 or 1: the internal A path of the kernel.
    raw: bool
        NVFP4 weights x NVFP4 ``a``: the FP4 codes of both operands enter the FP16 tensor core as
        they are and the E4M3 block scales are applied to the FP32 partial of each k16 step (no
        operand value is restored). MXFP4 weights x MXFP4 (uint8 codes) or MXFP8 (float8_e4m3fn)
        ``a``: both operands enter the e4m3 tensor core (k32) as they are and the UE8M0 block
        scales are applied to the FP32 partial of each k32 step. Its tactics are the shapes of
        the module.

    Returns
    -------
    torch.Tensor
        ``[M, N]`` of ``out_dtype``.
    """
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"Unsupported output dtype: {out_dtype}; use bfloat16 or float16"
        )
    if a.ndim != 2:
        raise ValueError(f"a must be 2-D, got {tuple(a.shape)}")
    if w.pair != Pair.NONE or w.num_experts != 1:
        raise ValueError("SM90 dense FP4 takes one weight without gate/up pairing")
    if out is None:
        out = torch.empty((a.shape[0], w.rows), dtype=out_dtype, device=a.device)
    elif out.dtype != out_dtype:
        raise TypeError(f"out dtype {out.dtype} != requested out_dtype {out_dtype}")
    if tactic is None or tactic == -1:
        tactic = default_sm90_dense_tactic(a.shape[0], raw)
    _run(a, a_sf, w, alpha, out, tuple(tactic), a_layout, a_path, raw)
    return out


class Sm90Fp4DenseRunner(TunableRunner):
    """``sm90_fp4_dense`` behind one dense entry point, as an autotuner candidate: ``unpack``
    maps the entry point's ``inputs`` to ``(a, a_sf, w, alpha, a_layout)`` and ``out``;
    tactic (cta_m, n, stages)."""

    def __init__(
        self,
        key: tuple,
        unpack: Callable[
            [List[Any]],
            Tuple[
                torch.Tensor,
                Optional[torch.Tensor],
                Sm90WeightView,
                Optional[torch.Tensor],
                str,
            ],
        ],
        out_index: int,
        out_dtype_index: int,
        a_path: int = 0,
        raw: bool = False,
    ):
        self.key = key
        self.unpack = unpack
        self.out_index, self.out_dtype_index = out_index, out_dtype_index
        self.a_path = a_path
        self.raw = raw

    def __hash__(self) -> int:
        if self.raw:
            return hash((self.key, self.a_path, True))
        return hash((self.key, self.a_path))

    def get_cache_key_extras(self, inputs) -> tuple:
        extras = (self.key, inputs[0].dtype, inputs[self.out_dtype_index])
        if self.raw:
            return extras + ("raw",)
        return extras

    def get_valid_tactics(self, inputs, profile: OptimizationProfile):
        a, _, w, _, _ = self.unpack(inputs)
        return list(
            _module_tactics(
                a.dtype == torch.float16
                or (a.dtype == torch.uint8 and w.a_fmt != AFmt.MXFP4_SWZ128X4),
                w.a_fmt,
                self.a_path,
                self.raw,
                inputs[self.out_dtype_index] == torch.float32,
            )
        )

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        a, a_sf, w, alpha, a_layout = self.unpack(inputs)
        if tactic is None or tactic == -1:
            tactic = default_sm90_dense_tactic(a.shape[0], self.raw)
        out = inputs[self.out_index]
        _run(a, a_sf, w, alpha, out, tuple(tactic), a_layout, self.a_path, self.raw)
        return out


def _tune(name: str, runner: Sm90Fp4DenseRunner, config, inputs, out: torch.Tensor):
    chosen, tactic = AutoTuner.get().choose_one(name, [runner], config, inputs)
    chosen(inputs=inputs, tactic=tactic)
    return out


# ---------------------------------------------------------------------------------------------
# mm_bf16_fp4 (W4A16)
# ---------------------------------------------------------------------------------------------


# The weight format each ``mm_bf16_fp4`` backend's prepared weight has on SM90
_BF16_FP4_A_FMTS = {
    "cudnn": AFmt.NVFP4_LINEAR_SF,
    "blackwell-native": AFmt.NVFP4_LINEAR_SF,
    "cute-dsl": AFmt.NVFP4_SWZ128X4,
    "cute-dsl-native": AFmt.NVFP4_SWZ128X4,
    "blackwell-tiled": AFmt.NVFP4_SWZ128X4,
}


def _bf16_fp4_view(
    backend: str, a_fmt: AFmt, b: torch.Tensor, b_descale: torch.Tensor
) -> Sm90WeightView:
    """The weight of an ``mm_bf16_fp4`` backend's ``(b, b_descale)`` of format ``a_fmt``."""
    if b.dim() != 2 or b.dtype != torch.uint8:
        raise ValueError(
            f"{backend} expects the uint8 [N, K/2] weight; got {b.dtype} {tuple(b.shape)}"
        )
    n, k = int(b.shape[0]), int(b.shape[1]) * 2  # (N, K / 2)
    return sm90_dense_weight_view(f"mm_bf16_fp4:{backend}", a_fmt, b, b_descale, n, k)


def sm90_mm_bf16_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    *,
    backend: str,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """``mm_bf16_fp4`` on SM90 (after the backend's requirement check): the GEMM of
    ``backend``'s prepared weight, with that backend's output contract."""
    if backend == "cute-dsl" and out_dtype != torch.bfloat16:
        raise NotImplementedError(
            f"cute-dsl currently requires a bfloat16 output; got {out_dtype}."
        )
    if not a.is_contiguous():
        raise ValueError("a, b, and b_descale must be contiguous")
    a_fmt = _BF16_FP4_A_FMTS.get(backend)
    if a_fmt is None:
        raise ValueError(f"unknown mm_bf16_fp4 backend {backend!r}")
    if a_fmt == AFmt.NVFP4_SWZ128X4 and b.dtype == torch.int32:
        # The int32 [K/16, 2N] weight of an SM100+ preparation, converted on each call
        from .fp4_dense_sm8x import _canonical_of_tiled

        if b.dim() != 2 or int(b.shape[1]) % 128:
            raise ValueError(
                f"{backend} expects the int32 [K/16, N*2] weight; got {tuple(b.shape)}"
            )
        n, k = int(b.shape[1]) // 2, int(b.shape[0]) * 16
        if int(a.shape[1]) != k:
            raise ValueError(f"a.shape[1]={a.shape[1]} but prepared b encodes K={k}")
        b, b_descale = _canonical_of_tiled(b, b_descale, n, k, backend)
        a_fmt = AFmt.NVFP4_LINEAR_SF
    w = _bf16_fp4_view(backend, a_fmt, b, b_descale)
    if out is None:
        out = torch.empty((a.shape[0], w.rows), device=a.device, dtype=out_dtype)
    elif tuple(out.shape) != (a.shape[0], w.rows) or out.dtype != out_dtype:
        raise ValueError(
            f"out must have shape/dtype {(a.shape[0], w.rows)}/{out_dtype}, got "
            f"{tuple(out.shape)}/{out.dtype}"
        )
    from .gemm_bf16_fp4_cudnn import _BF16_FP4_TUNING_CONFIG

    def unpack(inputs):
        a_, b_, sf_, alpha_ = inputs[:4]
        return a_, None, _bf16_fp4_view(backend, a_fmt, b_, sf_), alpha_, "128x4"

    runner = Sm90Fp4DenseRunner(("mm_bf16_fp4", backend, int(a_fmt)), unpack, 5, 4)
    inputs = [a, b, b_descale, alpha, out_dtype, out]
    return _tune("bf16_fp4_gemm", runner, _BF16_FP4_TUNING_CONFIG, inputs, out)


# ---------------------------------------------------------------------------------------------
# mm_fp4 (W4A4)
# ---------------------------------------------------------------------------------------------


def _mm_fp4_view(
    backend: str, b: torch.Tensor, b_descale: torch.Tensor, use_nvfp4: bool
) -> Sm90WeightView:
    """The weight of ``mm_fp4``'s ``b`` (``[K / 2, N]``, the column-major view of a contiguous
    ``[N, K / 2]`` weight) and ``b_descale`` (the transposed view of the swizzled scales). The
    ``trtllm`` weight holds its rows in the TRT-LLM shuffle (``nvfp4_quantize`` ``do_shuffle``)."""
    if backend == "trtllm":
        a_fmt = AFmt.NVFP4_TRTLLM_SHUFFLED
    else:
        a_fmt = AFmt.NVFP4_SWZ128X4 if use_nvfp4 else AFmt.MXFP4_SWZ128X4
    codes = b.t()
    if not codes.is_contiguous():
        raise ValueError(
            "SM90 FP4 GEMM requires b as the column-major [K / 2, N] view of a contiguous "
            "[N, K / 2] weight (pass b_fp4.T)"
        )
    sf = b_descale.t() if b_descale.dim() == 2 else b_descale
    if not sf.is_contiguous():
        raise ValueError(
            "SM90 FP4 GEMM requires b_descale as the transposed view of the contiguous "
            "swizzled weight scales (pass b_sf.T)"
        )
    return sm90_dense_weight_view(
        f"mm_fp4:{backend}",
        a_fmt,
        codes.view(torch.uint8),
        sf,
        int(b.shape[1]),
        int(b.shape[0]) * 2,
    )


def sm90_mm_nvfp4_svdquant(
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    d: torch.Tensor,
    l1: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> None:
    """``mm_nvfp4_svdquant`` on SM90, as ``sm8x_mm_nvfp4_svdquant``: the FP32 product of the
    NVFP4 ``a`` ``(M, K/2)`` and ``b`` ``(N, K/2)`` (the FP32-output dense module), then the
    low-rank term, ``alpha`` and ``bias``, rounded once."""
    from .fp4_dense_sm8x import _nvfp4_svdquant_tuning, _svdquant_epilogue

    if out.shape[0] == 0:
        return
    acc = torch.empty(tuple(out.shape), dtype=torch.float32, device=a.device)
    sm90_mm_fp4(
        a,
        b.t(),
        a_sf.reshape(-1),
        b_sf.reshape(-1),
        _ones(a.device),
        torch.float32,
        acc,
        16,
        True,
        None,
        backends=["cutlass"],
        tuning_config=_nvfp4_svdquant_tuning(),
    )
    _svdquant_epilogue(acc, d, l1, alpha, bias, out)


def sm90_mm_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: torch.Tensor,
    block_size: int,
    use_nvfp4: bool,
    workspace_buffer: torch.Tensor,
    *,
    backends: List[str],
    tuning_config,
    use_8x4_sf_layout: bool = False,
    raw: bool = False,
) -> torch.Tensor:
    """``mm_fp4`` on SM90, after the requirement check of every name in ``backends``. All
    names of one call compute the same product on the same operands here (``trtllm``, which
    reads a shuffled weight and takes 8x4 activation scales, is never in a list with another
    name), so a call is one candidate, the first name's. The operands are the
    ``fp4_gemm`` inputs of ``mm_fp4`` (``tuning_config`` indexes them). ``raw``: the
    raw-code kernels (``sm90_fp4_dense``'s), a runner of its own cache keys; ``mm_fp4`` does
    not pass it."""
    backend = backends[0]
    a_layout = "8x4" if use_8x4_sf_layout else "128x4"

    def unpack(inputs):
        a_, b_, sfa_, sfb_, alpha_ = inputs[:5]
        return (
            a_.view(torch.uint8),
            sfa_,
            _mm_fp4_view(backend, b_, sfb_, use_nvfp4),
            alpha_,
            a_layout,
        )

    _mm_fp4_view(backend, b, b_descale, use_nvfp4)  # operand check before tuning
    # The key tells the module and the B tile source apart: two modules, two activation layouts
    key = ("mm_fp4", use_nvfp4, backend == "trtllm", a_layout)
    runner = Sm90Fp4DenseRunner(key, unpack, 6, 5, raw=raw)
    inputs = [
        a,
        b,
        a_descale,
        b_descale,
        alpha,
        out_dtype,
        out,
        block_size,
        use_nvfp4,
        workspace_buffer,
    ]
    return _tune("fp4_gemm", runner, tuning_config, inputs, out)


# ---------------------------------------------------------------------------------------------
# mm_mxfp8 (MXFP8 x MXFP8)
# ---------------------------------------------------------------------------------------------


def sm90_mxfp8_runner(
    device: torch.device, use_shuffled_weight: bool, use_8x4_sf_layout: bool
) -> Sm90Fp4DenseRunner:
    """The runner of every ``mm_mxfp8`` backend on SM90 (after the backend's requirement
    check): the raw e4m3 wgmma GEMM of ``a`` ``(M, K)`` against the weight ``b`` ``(K, N)``,
    the column-major view of ``(N, K)`` bytes. ``use_shuffled_weight``: ``b`` and its scales
    in the trtllm backend's row shuffle. Only that backend takes 8x4 activation scales."""
    if use_8x4_sf_layout and not use_shuffled_weight:
        raise ValueError(
            "mm_mxfp8 on SM90 takes 8x4-swizzled activation scales with the 'trtllm' "
            "backend only; use mxfp8_quantize(..., is_sf_swizzled_layout=True)."
        )
    a_fmt = AFmt.MXFP8_TRTLLM_SHUFFLED if use_shuffled_weight else AFmt.MXFP8_SWZ128X4
    a_layout = "8x4" if use_8x4_sf_layout else "128x4"
    _ones(device)  # the constant alpha exists before any CUDA graph capture

    def unpack(inputs):
        a, b, a_sf, b_sf = inputs[:4]
        codes = b.t()
        if not codes.is_contiguous():
            raise ValueError(
                "SM90 mm_mxfp8 requires b as the column-major (K, N) view of a contiguous "
                "(N, K) weight (pass w_mx.t())"
            )
        if b_sf.dim() != 1 or not b_sf.is_contiguous():
            raise ValueError("SM90 mm_mxfp8 requires contiguous 1D swizzled b_descale")
        w = sm90_dense_weight_view(
            "mm_mxfp8", a_fmt, codes, b_sf, int(b.shape[1]), int(b.shape[0])
        )
        return a, a_sf, w, None, a_layout

    # inputs: a, b, a_descale, b_descale, out_dtype, out, workspace
    key = ("mm_mxfp8", use_shuffled_weight, a_layout)
    return Sm90Fp4DenseRunner(key, unpack, 5, 4, raw=True)


# ---------------------------------------------------------------------------------------------
# mm_fp8 backend "trtllm_low_latency"
# ---------------------------------------------------------------------------------------------


def sm90_trtllm_fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out: torch.Tensor,
) -> torch.Tensor:
    """``out = alpha * a @ W^T`` for e4m3 ``a`` ``(M, K)`` and the weight ``W`` ``(N, K)`` that
    ``prepare_low_latency_gemm_weights`` laid out as ``b`` ``(K / 128, N, 128)``; ``alpha`` is
    a scalar (1 when None). The raw e4m3 wgmma GEMM with block scales of 1."""
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise ValueError("trtllm_low_latency mm_fp8 requires e4m3 operands")
    if a.dim() != 2 or b.dim() != 3 or b.shape[2] != 128:
        raise ValueError(
            "trtllm_low_latency mm_fp8 requires a (M, K) and the weight prepared by "
            "prepare_low_latency_gemm_weights, shape (k // 128, n, 128)"
        )
    k, n = a.shape[1], b.shape[1]
    if b.shape[0] * 128 != k:
        raise ValueError(f"a has K = {k} but the weight has K = {b.shape[0] * 128}")
    if n % 32:
        raise ValueError(f"trtllm_low_latency mm_fp8 requires N % 32 == 0, got N = {n}")
    if not a.is_contiguous():
        raise ValueError("trtllm_low_latency mm_fp8 on SM90 requires contiguous a")
    if alpha is not None and alpha.numel() != 1:
        raise ValueError("FP8 GEMM scales must be scalar (tensorwide FP32)")
    device = a.device
    _ones(device)  # the constant alpha exists before any CUDA graph capture

    def unpack(inputs):
        a, b, alpha = inputs[:3]
        m, k = a.shape
        cols = _pad(-(-k // 32), 4)
        sf = _unit_sf(device, max(_pad(m, 128), _pad(b.shape[1], 128)) * cols)
        w = sm90_dense_weight_view(
            "mm_fp8", AFmt.MXFP8_TRTLLM_BLOCKED, b, sf, int(b.shape[1]), int(k)
        )
        return a, sf, w, alpha, "128x4"

    inputs = [a, b, _ones(device) if alpha is None else alpha, out, out.dtype]
    runner = Sm90Fp4DenseRunner(
        ("mm_fp8", "trtllm_low_latency"), unpack, 3, 4, raw=True
    )
    return _tune("mm_fp8_sm90_trtllm", runner, _LLGEMM_TUNING_CONFIG, inputs, out)


# ---------------------------------------------------------------------------------------------
# grouped_mm_fp4 (W4A4, one weight per group)
# ---------------------------------------------------------------------------------------------


# block_scale_type: a's x format and b's weight kind
_SCALED_KINDS = {
    "nvfp4": (XFmt.NVFP4_SWZ128X4, "nvfp4"),
    "mxfp4": (XFmt.MXFP4_SWZ128X4, "mxfp4"),
    "mxfp8": (XFmt.MXFP8_SWZ128X4, "mxfp8"),
    "mixed": (XFmt.MXFP8_SWZ128X4, "mxfp4"),
}


def _sm90_rows_gemm(
    block_scale_type: str,
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    ids: torch.Tensor,
    alpha: torch.Tensor,
    out: torch.Tensor,
    lead_unrouted: bool,
    shuffled: bool = False,
) -> None:
    """``out``'s rows ``alpha[g] * (a[t] @ b[g]^T)`` with ``g = ids[t]`` (ids in group order):
    the FP4 MoE GEMM1 (``sm90_fp4_moe_raw_g1``, identity activation, one group per row).
    ``a`` ``(M, K_A)`` and ``b`` ``(G, N, K_B)`` as ``block_scale_type`` packs them, ``a_sf`` and
    ``b_sf`` their 128x4-swizzled scale bytes, each group's ``pad128(N) * pad4(K / VEC)``. An id
    outside ``[0, G)`` gets no output row (``lead_unrouted``: leading ones keep theirs).
    ``shuffled`` (MXFP8 ``b`` only): ``b`` and its scales in the trtllm row shuffle."""
    from ..fused_moe.sm90.raw import sm90_fp4_moe_raw_g1
    from ..fused_moe.sm90.weights import sm90_weight_view
    from ..tllm_enums import ActivationType

    x_fmt, kind = _SCALED_KINDS[block_scale_type]
    if x_fmt == XFmt.MXFP8_SWZ128X4:
        k = int(a.shape[1])
    else:
        a, k = a.view(torch.uint8), 2 * int(a.shape[1])
    groups, n, m = int(b.shape[0]), int(b.shape[1]), int(a.shape[0])
    per = _pad(n, 128) * _pad(k // (16 if kind == "nvfp4" else 32), 4)
    b_sf = b_sf.reshape(-1)[: groups * per].view(torch.uint8)
    if kind == "mxfp8":
        w = Sm90WeightView(
            "grouped_mm_mxfp8",
            AFmt.MXFP8_TRTLLM_SHUFFLED if shuffled else AFmt.MXFP8_SWZ128X4,
            Pair.NONE,
            codes=b.contiguous(),
            sf=b_sf,
            num_experts=groups,
            rows=n,
            rows_phys=n,
            k=k,
            k_phys=k,
            codes_expert_stride=n * k,
            sf_expert_stride=per,
        )
    else:
        w = sm90_weight_view(
            "cute_dsl",
            b.contiguous().view(torch.uint8),
            b_sf.reshape(groups, per),
            rows=n,
            k=k,
            gated=False,
            scale_kind=kind,
        )
    sm90_fp4_moe_raw_g1(
        ActivationType.Identity,
        a.contiguous(),
        a_sf.reshape(-1),
        x_fmt,
        ids.to(torch.int32)[:, None],
        groups,
        0,
        w,
        alpha,
        None,
        torch.empty(m, dtype=torch.int32, device=a.device),
        out,
        lead_unrouted=lead_unrouted,
    )


def sm90_masked_rows_gemm(
    block_scale_type: str,
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    masked_m: torch.Tensor,
    alpha: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[q, :masked_m[q]] = alpha[q] * (a[q] @ b[q]^T)`` into the contiguous ``out``
    ``(Q, M, N)``, whose other rows get arbitrary values. The operands as ``_sm90_rows_gemm``
    takes them: ``a`` ``(Q * M, K_A)``, its scales those of the stacked rows."""
    q, m, n = out.shape
    steps = functools.partial(torch.arange, device=out.device)
    valid = (steps(m) < masked_m.long()[:, None]).reshape(-1)
    ids = torch.where(valid, steps(q).repeat_interleave(m), -1)
    # the GEMM writes the valid rows next to each other; put each back at its own row
    packed = torch.empty((q * m, n), dtype=out.dtype, device=out.device)
    packed[:1].zero_()  # the rows before the first valid one read it, written or not
    _sm90_rows_gemm(
        block_scale_type, a, b, a_sf, b_sf, ids, alpha, packed, lead_unrouted=False
    )
    slot = (valid.cumsum(0) - 1).clamp_(min=0)
    torch.index_select(packed, 0, slot, out=out.view(q * m, n))


def sm90_masked_scaled_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    block_scale_type: str,
    max_m_device: Optional[torch.Tensor],
    transpose_a: bool,
    transpose_b: bool,
    out_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """``masked_scaled_bmm`` on SM90, as ``sm8x_masked_scaled_bmm``: ``c[q, :masked_m[q]] =
    a[q] @ b[q]^T``, ``c[q]``'s other rows unwritten."""
    from .fp8_gemm_sm8x import _masked_scaled_operands

    c, t, masked_m, sf = _masked_scaled_operands(
        a, b, a_scale, b_scale, masked_m, block_scale_type, max_m_device,
        transpose_a, transpose_b, out_dtype,
    )  # fmt: skip
    if c.numel() == 0:
        return c
    q, m, n = c.shape
    sm90_masked_rows_gemm(
        block_scale_type,
        a.reshape(q * m, a.shape[2]),
        b,
        *sf,
        masked_m,
        torch.ones(q, dtype=torch.float32, device=a.device),
        t.view(q, m, n),
    )
    if t is not c:
        c.copy_(t)
    return c


def sm90_ragged_scaled_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    block_scale_type: str,
    transpose_a: bool,
    transpose_b: bool,
    swizzled_layout_a: bool,
    a_global_scale: Optional[torch.Tensor],
    b_global_scale: Optional[torch.Tensor],
) -> torch.Tensor:
    """``ragged_scaled_bmm`` on SM90, as ``sm8x_ragged_scaled_bmm``: FP32 ``c[m_indptr[q] :
    m_indptr[q + 1]] = (a @ b[q]^T) / (a_global_scale b_global_scale[q])``, the other rows
    unwritten."""
    from .fp8_gemm_sm8x import _ragged_scaled_operands

    c, ip, gs, sf = _ragged_scaled_operands(
        a, b, a_scale, b_scale, m_indptr, block_scale_type, transpose_a,
        transpose_b, swizzled_layout_a, a_global_scale, b_global_scale,
    )  # fmt: skip
    if ip is None:
        return c
    rows = torch.arange(c.shape[0], device=a.device)
    ids = torch.searchsorted(ip, rows, right=True) - 1  # -1 before ip[0], Q after ip[Q]
    _sm90_rows_gemm(block_scale_type, a, b, *sf, ids, gs, c, lead_unrouted=True)
    return c


def sm90_grouped_mm_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    block_size: int,
) -> torch.Tensor:
    """``grouped_mm_fp4`` on SM90, as ``sm8x_grouped_mm_fp4``: ``alpha * (a @ b[e]^T)`` over
    cuDNN's MOE segments (``block_size`` 16: NVFP4, 32: MXFP4; an e4m3 ``a`` runs against MXFP4
    weights), the rows before ``m_indptr[0]`` unwritten. The GEMM is the FP4 MoE GEMM1
    (``sm90_fp4_moe_raw_g1``, identity activation, one group per row): the rows are already in
    group order, so it writes ``out`` in place."""
    from .fp8_gemm_sm8x import _DEV_GROUPED, _grouped_mm_rows, _one_device

    _one_device(_DEV_GROUPED, a, alpha)
    fp8_a = a.dtype != torch.uint8 and a.dtype != torch.float4_e2m1fn_x2
    if fp8_a and (a.dtype != torch.float8_e4m3fn or block_size != 32):
        raise ValueError(
            "SM90 grouped_mm_fp4 takes FP4 codes, or an e4m3 (float8_e4m3fn) activation "
            f"against MXFP4 weights (block_size 32); got {a.dtype}, block_size {block_size}"
        )
    groups = int(b.shape[0])
    k = int(a.shape[1]) * (1 if fp8_a else 2)
    out, ip = _grouped_mm_rows(
        a, b, a_descale, b_descale, m_indptr, k, block_size, out_dtype, out
    )
    if ip is None:
        return out
    if not b.is_contiguous():
        raise ValueError("SM90 grouped_mm_fp4 takes a contiguous weight b")
    # the group of each row; -1 (unrouted, unwritten) before m_indptr[0]
    m = int(a.shape[0])
    ids = torch.searchsorted(ip, torch.arange(m, device=a.device), right=True) - 1
    gs = (
        torch.ones(groups, dtype=torch.float32, device=a.device)
        if alpha is None
        else alpha.reshape(-1).expand(groups).contiguous()
    )
    kind = "mixed" if fp8_a else "nvfp4" if block_size == 16 else "mxfp4"
    _sm90_rows_gemm(
        kind, a.contiguous(), b, a_descale, b_descale, ids, gs, out, lead_unrouted=True
    )
    return out


def sm90_grouped_mm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    m_indptr: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    use_shuffled_weight: bool = False,
) -> torch.Tensor:
    """``grouped_mm_mxfp8`` on SM90, as ``sm8x_grouped_mm_mxfp8``: ``a @ b[e]^T`` over cuDNN's
    MOE segments, the rows before ``m_indptr[0]`` unwritten. The GEMM is the FP4 MoE GEMM1's
    MXFP8-weight variant (the hardware FP8 wgmma, identity activation, one group per row): the
    rows are already in group order, so it writes ``out`` in place."""
    from .fp8_gemm_sm8x import _grouped_mm_rows

    fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
    if a.dtype not in fp8 or b.dtype not in fp8:
        raise ValueError(
            f"SM90 grouped_mm_mxfp8 takes e4m3 or e5m2 a and b, got {a.dtype} and {b.dtype}"
        )
    groups, n, k = int(b.shape[0]), int(b.shape[1]), int(a.shape[1])
    if use_shuffled_weight and n % 32:
        raise ValueError(f"a shuffled weight needs N % 32 == 0, got N = {n}")
    out, ip = _grouped_mm_rows(
        a, b, a_descale, b_descale, m_indptr, k, 32, out_dtype, out
    )
    if ip is None:
        return out
    # the group of each row; -1 (unrouted, unwritten) before m_indptr[0]
    m = int(a.shape[0])
    ids = torch.searchsorted(ip, torch.arange(m, device=a.device), right=True) - 1
    gs = torch.ones(groups, dtype=torch.float32, device=a.device)
    _sm90_rows_gemm(
        "mxfp8",
        a.contiguous(),
        b,
        a_descale,
        b_descale,
        ids,
        gs,
        out,
        lead_unrouted=True,
        shuffled=use_shuffled_weight,
    )
    return out


def sm90_grouped_mm_trtllm_fp8(
    a: torch.Tensor, b: torch.Tensor, m_indptr: torch.Tensor
) -> torch.Tensor:
    """The FP32 product of ``sm90_grouped_mm_mxfp8`` for the TRT-LLM per-tensor FP8 MoE
    weight (e4m3, rows in the trtllm shuffle): the same GEMM with block scales of 1."""
    m, k = int(a.shape[0]), int(a.shape[1])
    cols = _pad(-(-k // 32), 4)
    a_bytes = _pad(m, 128) * cols
    b_bytes = int(b.shape[0]) * _pad(int(b.shape[1]), 128) * cols
    sf = _unit_sf(a.device, max(a_bytes, b_bytes))
    return sm90_grouped_mm_mxfp8(
        a,
        b,
        sf[:a_bytes],
        sf[:b_bytes],
        m_indptr,
        torch.float32,
        None,
        use_shuffled_weight=True,
    )


def sm90_bmm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``bmm_mxfp8`` on SM90: ``a`` ``(batch, M, K)``, ``b`` the column-major ``(batch, K, N)``
    view of a contiguous ``(batch, N, K)`` weight, scales as ``mxfp8_quantize`` of the 3-D
    operands (128x4 over the stacked rows). ``grouped_mm_mxfp8`` with one group per batch;
    that reads each group's weight scales at a 128-row atom, so ``batch > 1`` with
    ``N % 128`` restacks them."""
    from .fp8_gemm_sm8x import _restack

    batches, m, k = (int(x) for x in a.shape)
    n = int(b.shape[2])
    w = b.transpose(1, 2)
    if not w.is_contiguous():
        raise ValueError(
            "SM90 bmm_mxfp8 requires b as the column-major (batch, K, N) view of a "
            "contiguous (batch, N, K) weight"
        )
    if batches > 1 and n % 128:
        b_scale = _restack(b_scale, batches, n, -(-k // 128), 128)
    res = out
    if not out.is_contiguous():  # empty_like would keep out's strides
        res = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    sm90_grouped_mm_mxfp8(
        a.contiguous().view(batches * m, k),
        w,
        a_scale,
        b_scale,
        torch.arange(batches + 1, dtype=torch.int32, device=a.device) * m,
        res.dtype,
        res.view(batches * m, n),
    )
    if res is not out:
        out.copy_(res)
    return out


def sm90_group_gemm_mxfp8_mxfp4_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``group_gemm_mxfp8_mxfp4_nt_groupwise`` on SM90 after its problem-size check (the tile
    arguments select no SM90 kernel), with the scale layouts of
    ``sm8x_group_gemm_mxfp8_mxfp4_nt_groupwise``: ``b_scale`` group ``i``'s 128x4 at
    ``i pad(N, 128)`` rows, ``a_scale`` group ``i``'s rows from
    ``(m_indptr[i] + 127 i) // 128 * 128``. The GEMM is the FP4 MoE GEMM1
    (``sm90_fp4_moe_raw_g1``, identity activation, one group per row): the rows are already in
    group order, so it writes ``out`` in place, rows outside ``m_indptr`` unwritten."""
    from ..fused_moe.sm90.raw import sm90_fp4_moe_raw_g1
    from ..fused_moe.sm90.weights import sm90_weight_view
    from ..tllm_enums import ActivationType
    from .fp8_gemm_sm8x import _DEV_MXFP4_GROUP, _one_device

    cum_m, groups = int(a.shape[0]), int(b.shape[0])
    _one_device(_DEV_MXFP4_GROUP, a, b, a_scale, b_scale, m_indptr, out)
    if cum_m == 0 or groups == 0:
        return
    n, k = int(b.shape[1]), int(a.shape[1])
    need = (cum_m + 127 * groups) // 128 * 128 * -(-k // 128) * 4
    if a_scale.numel() < need:
        raise ValueError(f"a_scale must hold {need} scales, got {a_scale.numel()}")
    per = _pad(n, 128) * _pad(k // 32, 4)
    if b_scale.numel() < groups * per:
        raise ValueError(
            f"b_scale must hold {groups * per} scales, got {b_scale.numel()}"
        )
    if not (b.is_contiguous() and out.is_contiguous()):
        raise ValueError("SM90 MXFP4 group GEMM takes a contiguous weight b and out")
    w = sm90_weight_view(
        "cute_dsl",
        b,
        b_scale.reshape(-1)[: groups * per].reshape(groups, per),
        rows=n,
        k=k,
        gated=False,
        scale_kind="mxfp4",
    )
    device = a.device
    ip = torch.cummax(m_indptr.clamp(0, cum_m).long(), 0).values
    # the group of each row; -1 / ``groups`` (unrouted, unwritten) outside [ip[0], ip[groups])
    ids = torch.searchsorted(ip, torch.arange(cum_m, device=device), right=True) - 1
    sf_off = (ip[:-1] + 127 * torch.arange(groups, device=device)) // 128 * 128
    sm90_fp4_moe_raw_g1(
        ActivationType.Identity,
        a.contiguous(),
        a_scale.reshape(-1),
        XFmt.MXFP8_SWZ128X4,
        ids.to(torch.int32)[:, None],
        groups,
        0,
        w,
        torch.ones(groups, dtype=torch.float32, device=device),
        None,
        torch.empty(cum_m, dtype=torch.int32, device=device),
        out,
        lead_unrouted=True,
        x_sf_row_off=(sf_off - ip[:-1]).to(torch.int32),
    )
