# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM90 FP8 block-scaled GEMMs (``gemm_fp8_nt_groupwise``, ``group_gemm_fp8_nt_groupwise`` and
the ``*_deepgemm_fp8_nt_groupwise`` entry points) on the DeepGEMM kernels behind
``fp8_blockscale_gemm_sm90``: E4M3 operands, FP32 ``a`` scales per row and ``b`` scales per 128
rows, both per 128-element k step, and a BF16, FP16 or FP32 result (DeepGEMM writes BF16; the
CUTLASS kernel writes the other two). The operand contracts are SM8x's (``fp8_gemm_sm8x``); only
the scales are re-laid."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .fp8_gemm_sm8x import (
    _DEV_FP8,
    _E4M3,
    _group_groupwise_operands,
    _groupwise_operands,
    _ragged_block_operands,
    _one_device,
    _ue8m0,
)


def _check(a, b, a_scale: torch.Tensor, b_scale: torch.Tensor, k: int, n: int):
    if a.dtype != _E4M3 or b.dtype != _E4M3:
        raise ValueError(
            f"SM90 FP8 block-scaled GEMM requires e4m3 operands, got {a.dtype} and {b.dtype}"
        )
    if k % 128 or n % 64:
        raise ValueError(
            f"SM90 FP8 block-scaled GEMM requires K % 128 == 0 and N % 64 == 0, got K={k}, N={n}"
        )
    if a_scale.dtype != torch.float32 or b_scale.dtype != torch.float32:
        raise ValueError(
            f"SM90 FP8 block-scaled GEMM requires FP32 scales, got {a_scale.dtype} and "
            f"{b_scale.dtype}"
        )


def _check_shape(name: str, t: torch.Tensor, shape: Tuple[int, ...]) -> None:
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must be {shape}; got {tuple(t.shape)}")


def _contiguous_out(out: torch.Tensor) -> torch.Tensor:
    """``out``, or the buffer of its dtype the kernels write in its place (they take contiguous
    outputs)."""
    if out.is_contiguous():
        return out
    return torch.empty_like(out, memory_format=torch.contiguous_format)


def _a_rows(a_scale: torch.Tensor, m: int, gm: int) -> torch.Tensor:
    """``a``'s scales per row, from its scales per ``gm`` rows."""
    a_scale = a_scale[: -(-m // gm)]
    return a_scale if gm == 1 else a_scale.repeat_interleave(gm, 0)[:m]


def sm90_gemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    scale_major_mode: Optional[str],
    mma_sm: int,
    scale_granularity_mnk: Tuple[int, int, int],
    backend: str,
) -> None:
    """``gemm_fp8_nt_groupwise`` (``gemm_fp8_nt_blockscaled``) on SM90, with the operand contract
    of ``sm8x_gemm_fp8_nt_groupwise``."""
    from .gemm_base import (
        fp8_blockscale_gemm_sm90,
        get_fp8_blockscale_gemm_runner_sm90,
    )

    a_scale, b_scale = _groupwise_operands(
        a, b, a_scale, b_scale, out, scale_major_mode, mma_sm, scale_granularity_mnk, backend
    )  # fmt: skip
    (m, k), n = a.shape, b.shape[0]
    gm = int(scale_granularity_mnk[0])
    _check(a, b, a_scale, b_scale, k, n)
    if m == 0 or n == 0:
        return
    rows = _a_rows(a_scale, m, gm)
    _check_shape("a_scale's rows", rows, (m, k // 128))
    _check_shape("b_scale", b_scale, (-(-n // 128), k // 128))
    # DeepGEMM's A scales: column-major, M padded to 4
    col = F.pad(rows.t(), (0, -m % 4)).contiguous()
    dst = _contiguous_out(out)
    a, b, b_scale = a.contiguous(), b.contiguous(), b_scale.contiguous()
    if dst.dtype == torch.bfloat16:
        fp8_blockscale_gemm_sm90(a, b, col, b_scale, out=dst, backend="deepgemm")
    else:  # fp8_blockscale_gemm_sm90 takes BF16 outputs (and FP16 ones, as BF16 bits)
        get_fp8_blockscale_gemm_runner_sm90().run_gemm(a, b, dst, col, b_scale)
    if dst is not out:
        out.copy_(dst)


def _grouped(
    a: torch.Tensor,
    b: torch.Tensor,
    rows: torch.Tensor,
    b_scale: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[offsets[g] : offsets[g + 1]]`` from those rows of ``a`` ``(M, K)`` and ``b[g]``
    ``(N, K)``; ``rows`` ``(M, K / 128)`` holds ``a``'s scales per row, ``b_scale`` ``(G, N /
    128, K / 128)`` ``b``'s. Rows outside every group keep ``out``."""
    from .gemm_base import get_fp8_blockscale_gemm_runner_sm90

    (m, k), (groups, n) = a.shape, b.shape[:2]
    _check(a, b, rows, b_scale, k, n)
    if m == 0 or n == 0 or groups == 0:
        return
    _check_shape("a_scale's rows", rows, (m, k // 128))
    _check_shape("b_scale", b_scale, (groups, -(-n // 128), k // 128))
    # The kernel reads group g's A scales from row (offsets[g] + 31 g) // 32 * 32 of a
    # column-major (K / 128, padded) array; the last slot takes the rows of no group.
    offsets = offsets.long()
    start = offsets[:-1]
    shift = (start + 31 * torch.arange(groups, device=a.device)) // 32 * 32 - start
    padded = (m + 31 * groups) // 32 * 32
    row = torch.arange(m, device=a.device)
    group = torch.searchsorted(offsets, row, right=True) - 1
    valid = (group >= 0) & (group < groups)
    slot = torch.where(valid, row + shift[group.clamp(0, groups - 1)], padded)
    scales = rows.new_zeros(padded + 1, k // 128).index_copy_(0, slot, rows)
    dst = _contiguous_out(out)
    if dst is not out:  # rows outside every group keep out's
        dst.copy_(out)
    get_fp8_blockscale_gemm_runner_sm90().run_grouped_gemm(
        a.contiguous(),
        b.contiguous(),
        dst,
        scales[:padded].t().contiguous(),
        b_scale.contiguous(),
        offsets.contiguous(),
        max(m // groups, 1),
    )
    if dst is not out:
        out.copy_(dst)


def _keyed(
    a: torch.Tensor,
    b: torch.Tensor,
    rows: torch.Tensor,
    b_scale: torch.Tensor,
    keys: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``_grouped`` over rows in any order, ``keys`` ``(M,)`` their groups: the rows of a key
    outside ``0 .. G - 1`` keep ``out``."""
    m, groups = a.shape[0], b.shape[0]
    if m == 0 or groups == 0:
        return
    keys = torch.where((keys >= 0) & (keys < groups), keys.long(), groups)
    order = torch.argsort(keys, stable=True)
    offsets = torch.searchsorted(keys[order], torch.arange(groups + 1, device=a.device))
    packed = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    _grouped(a[order], b, rows[order], b_scale, offsets, packed)
    result = torch.empty_like(packed).index_copy_(0, order, packed)
    out.copy_(torch.where((keys < groups)[:, None], result, out))


def sm90_group_gemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    out: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int],
    scale_major_mode: str,
    backend: str,
) -> None:
    """``group_gemm_fp8_nt_groupwise`` on SM90, with the operand contract of
    ``sm8x_group_gemm_fp8_nt_groupwise``."""
    a_scale, b_scale = _group_groupwise_operands(
        a, b, a_scale, b_scale, m_indptr, out, scale_granularity_mnk, scale_major_mode, backend
    )  # fmt: skip
    rows = _a_rows(a_scale, a.shape[0], int(scale_granularity_mnk[0]))
    _grouped(a, b, rows, b_scale, m_indptr, out)


def sm90_deepgemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    keys: torch.Tensor,
    out: torch.Tensor,
    recipe: Optional[Tuple[int, int, int]],
) -> None:
    """``group_deepgemm_fp8_nt_groupwise`` (``a`` ``(M, K)``, ``keys`` the ``m_indices``) and
    ``batch_deepgemm_fp8_nt_groupwise`` (``a`` ``(G, M, K)``, ``keys`` the ``masked_m``) on SM90,
    with the scale contract of ``sm8x_deepgemm_fp8_nt_groupwise`` (UE8M0). The kernel has one
    ``b`` scale per 128 rows, so per-row ``b`` scales are not supported."""
    masked = a.dim() == 3
    m, k = int(a.shape[-2]), int(a.shape[-1])
    groups, n = int(b.shape[0]), int(b.shape[1])
    if m == 0:
        return
    _one_device(_DEV_FP8, a, b, a_scale, b_scale, keys, out)
    if recipe is None:  # the SM100 default recipe
        assert a_scale.dtype in (torch.float, torch.int)
        recipe = (1, 128, 128) if b_scale.dtype == torch.float else (1, 1, 128)
    if b_scale.dtype != torch.float or recipe[1] != 128:
        raise ValueError(
            "SM90 FP8 block-scaled GEMM takes FP32 b scales per 128 rows and 128 k elements, "
            f"got {b_scale.dtype} of granularity {tuple(recipe)}"
        )
    stacked = groups if masked else None
    a_e = _ue8m0(a_scale, m, k, recipe, stacked, True)
    b_e = _ue8m0(b_scale, n, k, recipe, groups, False)[..., ::128, :]

    def fp32(e: torch.Tensor) -> torch.Tensor:  # 2 ** (e - 127)
        return (e.contiguous().to(torch.int32) << 23).view(torch.float32)

    rows = fp32(a_e).reshape(-1, -(-k // 128))
    flat = out.reshape(-1, n)
    if masked:
        group = torch.arange(groups, device=a.device)[:, None]
        row = torch.arange(m, device=a.device)
        keys = torch.where(row < keys[:, None], group, groups).reshape(-1)
    _keyed(a.reshape(-1, k), b, rows, fp32(b_e), keys, flat)
    if flat.data_ptr() != out.data_ptr():
        out.copy_(flat.view(out.shape))


def sm90_ragged_block_scaled_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: Optional[torch.Tensor],
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m_device: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    segment_alignment: int,
) -> torch.Tensor:
    """``ragged_block_scaled_bmm`` on SM90 after its requirement check, with the operand
    contract of ``sm8x_ragged_block_scaled_bmm``. e4m3 operands, K a multiple of 128, a
    bfloat16, float16 or float32 output."""
    out, scales = _ragged_block_operands(
        a, b, a_scale, b_scale, m_indptr, max_m_device, out_dtype, segment_alignment
    )
    if scales is not None:
        _grouped(a, b, *scales, m_indptr, out)
    return out
