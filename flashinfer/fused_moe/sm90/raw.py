#
# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""SM90 raw-code MoE: two independent routed GEMMs of pre-quantized FP4 / FP8 activations.

Opt-in, not part of ``trtllm_fp4_block_scale_moe`` / ``cutlass_fused_moe``. The FP4 codes of
weights and activations enter the FP16 wgmma as they are (bit embedding, no dequantization, no
scale multiply in the operands); the kernel applies ``sw * sa`` to every k16 partial in FP32.
MXFP4 weights (UE8M0 scales per 32) take MXFP8 or MXFP4 activations through the e4m3 k32 wgmma
(the "q8" module, chosen by the weights' format): FP4 and FP8 codes are embedded as e4m3 bytes
and the kernel applies ``2^(e_w + e_a + c - 254)`` to every k32 partial in FP32.
Each call builds its own routing schedule from ``topk_ids`` (a deterministic sort), so the
expanded rows of :func:`sm90_fp4_moe_raw_g1` and :func:`sm90_fp4_moe_raw_g2` correspond, and
both return the flat (token, slot) -> expanded row map as ``src_permuted`` (-1: not local).
``tactic=-1`` (the default) takes the autotuner's cached tactic of the GEMM (``Sm90RawMoeRunner``,
its own cache keys, op names ``flashinfer::sm90_fp4_moe_raw_g1`` / ``_g2``) or, untuned, the built
shape nearest ``default_sm90_fp4_tactic``; only the n1 A path (``a_path`` 0) is a candidate of the
MXFP4-weight module (it builds no n2 shape).
"""

from __future__ import annotations

import functools
from typing import List, Optional, Sequence, Tuple, Union

import torch

from ...autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from ...jit.fused_moe import gen_fp4_moe_sm90_module
from ..utils import make_hybrid_bucket_mapper, map_to_hybrid_bucket
from .driver import _bytes, _device_fp32, _geometry, default_sm90_fp4_tactic
from .spec import SM90_TACTIC, AFmt, Sm90WeightView, XFmt

_MXFP4_WEIGHTS = (AFmt.MXFP4_TRTLLM_SHUFFLED, AFmt.MXFP4_SWZ128X4)
_MXFP8_WEIGHTS = (AFmt.MXFP8_SWZ128X4, AFmt.MXFP8_TRTLLM_SHUFFLED)
_Q8_X_FMTS = (XFmt.MXFP4_SWZ128X4, XFmt.MXFP8_SWZ128X4)
_NVFP4_X_FMTS = (XFmt.NVFP4_LINEAR, XFmt.NVFP4_SWZ128X4)


@functools.cache
def get_fp4_moe_sm90_raw_module(
    act: int,
    q8: bool = False,
    f32_out: bool = False,
    e5m2: bool = False,
    fp8w: bool = False,
    w_e5m2: bool = False,
):
    """The raw-code module of an ``ActivationType`` (built on first use, not ahead of time);
    ``q8``: the MXFP4-weight module (e4m3 wgmma, MXFP8 / MXFP4 activations); ``f32_out``: the
    variant whose GEMM1 writes FP32 rows; ``e5m2``: the one whose GEMM1 reads e5m2 MXFP8
    activations; ``fp8w``: the q8 one of 128x4 MXFP8 weights (GEMM1), ``w_e5m2``: e5m2 ones."""
    return gen_fp4_moe_sm90_module(
        act=int(act),
        raw=True,
        q8=q8,
        f32_out=f32_out,
        e5m2=e5m2,
        fp8w=fp8w,
        w_e5m2=w_e5m2,
    ).build_and_load()


def _fp8_weight(w: Sm90WeightView) -> Tuple[bool, bool]:
    """``(fp8w, w_e5m2)`` of ``get_fp4_moe_sm90_raw_module``: MXFP8 weights (their codes the
    FP8 bytes), e5m2 ones by the codes' dtype."""
    return AFmt(w.a_fmt) in _MXFP8_WEIGHTS, w.codes.dtype == torch.float8_e5m2


def _is_q8(w1: Sm90WeightView, w2: Sm90WeightView) -> bool:
    """MXFP4 weights select the q8 module; both GEMMs' weights must be of one family."""
    q8 = AFmt(w1.a_fmt) in _MXFP4_WEIGHTS
    if q8 != (AFmt(w2.a_fmt) in _MXFP4_WEIGHTS):
        raise ValueError(
            f"w1 ({AFmt(w1.a_fmt).name}) and w2 ({AFmt(w2.a_fmt).name}) must both be MXFP4 or "
            "both NVFP4 weights"
        )
    return q8


def sm90_fp4_moe_raw_tactics(
    act: int, w1: Sm90WeightView, w2: Sm90WeightView, a_path: int = 0, gemm: int = 0
) -> List[Tuple[int, int, int]]:
    """Built (cta_m, n, stages) shapes of the raw module: ``gemm`` 0 both GEMMs, 1 GEMM1, 2 GEMM2."""
    flat = get_fp4_moe_sm90_raw_module(act, _is_q8(w1, w2)).fp4_moe_sm90_tactics(
        True, int(w1.a_fmt), int(w2.a_fmt), int(a_path), int(gemm)
    )
    return [tuple(flat[i : i + 3]) for i in range(0, len(flat), 3)]


def sm90_fp4_moe_raw_workspace(
    act: int,
    tokens: int,
    top_k: int,
    num_local_experts: int,
    k: int,
    n: int,
    with_tok: bool,
    device: torch.device,
    q8: bool = False,
    f32_out: bool = False,
    e5m2: bool = False,
    fp8w: bool = False,
    w_e5m2: bool = False,
) -> torch.Tensor:
    """Workspace bytes of one raw call (``k``: GEMM K, ``n``: its tactic's N tile; ``q8``: the
    MXFP4-weight module; ``f32_out`` / ``e5m2``: its GEMM1 variants)."""
    module = get_fp4_moe_sm90_raw_module(act, q8, f32_out, e5m2, fp8w, w_e5m2)
    size = module.fp4_moe_sm90_raw_workspace_bytes(
        tokens, top_k, num_local_experts, k, n, with_tok
    )
    return torch.empty(size + 256, dtype=torch.uint8, device=device)[:size]


_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

Tactic = Union[int, Sequence[int], None]


def _explicit(tactic: Tactic) -> SM90_TACTIC:
    """``(cta_m, n, stages)`` of a given tactic (not -1: the callers resolve that)."""
    if tactic is None or isinstance(tactic, int):
        raise ValueError(f"tactic must be -1 or (cta_m, n, stages), got {tactic!r}")
    cta_m, n, stages = (int(v) for v in tactic)
    return cta_m, n, stages


@functools.cache
def _stage_tactics(
    act: int,
    q8: bool,
    a_fmt: int,
    a_path: int,
    stage: int,
    f32_out: bool = False,
    e5m2: bool = False,
    w_e5m2: bool = False,
) -> Tuple[SM90_TACTIC, ...]:
    """Built (cta_m, n, stages) shapes of one GEMM of the raw module (``stage`` 1 or 2); the
    weights' format picks the module's variant, the A path its shapes (none for the n2 path of
    the MXFP4-weight module)."""
    flat = [
        int(v)
        for v in get_fp4_moe_sm90_raw_module(
            act, q8, f32_out, e5m2, a_fmt in _MXFP8_WEIGHTS, w_e5m2
        ).fp4_moe_sm90_tactics(True, a_fmt, a_fmt, a_path, stage)
    ]
    return tuple((flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat), 3))


def default_sm90_raw_moe_tactic(
    tactics: Sequence[SM90_TACTIC], num_tokens: int, top_k: int, num_local_experts: int
) -> SM90_TACTIC:
    """Untuned tactic of a raw GEMM: of its built shapes the one whose n is nearest that of
    ``default_sm90_fp4_tactic`` (CTA_M 128 first, then list order)."""
    if not tactics:
        raise RuntimeError(
            "SM90 raw MoE: the module builds no shape of this GEMM and A path "
            "(the MXFP4-weight module builds the n1 path only)"
        )
    cta_m, n, _ = default_sm90_fp4_tactic(num_tokens, top_k, num_local_experts)
    return min(
        tactics, key=lambda t: (abs(t[1].bit_length() - n.bit_length()), t[0] != cta_m)
    )


def _tokens_top_k(topk_ids: torch.Tensor) -> Tuple[int, int]:
    if topk_ids.dim() != 2:
        raise ValueError(
            f"topk_ids must be [num_tokens, top_k], got {tuple(topk_ids.shape)}"
        )
    return int(topk_ids.shape[0]), int(topk_ids.shape[1])


class Sm90RawMoeRunner(TunableRunner):
    """One GEMM of the raw path as an autotuner candidate (its own cache keys: ``"raw"``, the
    stage, the activation, the weights' geometry and the dtypes of the inputs). ``stage`` 1:
    GEMM1 + activation, inputs ``[x, x_sf, topk_ids, rows_out]``; ``stage`` 2: GEMM2, inputs
    ``[fc2_codes, fc2_sf, topk_ids, y, fc2_tok, topk_weights, out]`` (the last three may be
    None). Each launch carves its own workspace and routing map; tactic (cta_m, n, stages) of
    ``a_path``'s built shapes."""

    def __init__(
        self,
        stage: int,
        act: int,
        w: Sm90WeightView,
        alpha: torch.Tensor,
        x_fmt: XFmt,
        num_experts: int,
        local_expert_offset: int,
        a_path: int = 0,
        keep_unrouted: bool = False,
    ):
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        self.stage, self.act, self.w, self.alpha = stage, int(act), w, alpha
        self.x_fmt, self.num_experts = x_fmt, num_experts
        self.local_expert_offset, self.a_path = local_expert_offset, int(a_path)
        self.keep_unrouted = keep_unrouted
        self.fp8w, self.w_e5m2 = _fp8_weight(w)
        self.q8 = self.fp8w or AFmt(w.a_fmt) in _MXFP4_WEIGHTS
        self.key = (
            "sm90_raw_moe",
            stage,
            self.act,
            int(x_fmt),
            tuple(_geometry(w)),
            num_experts,
            local_expert_offset,
            self.a_path,
            keep_unrouted,
        ) + (("w_e5m2",) if self.w_e5m2 else ())

    def __hash__(self) -> int:
        return hash(self.key)

    def get_cache_key_extras(self, inputs) -> tuple:
        # Persisted keys omit the runner hash: what changes the tactics' meaning, the module and
        # the launch (not the local expert offset, which only shifts timings).
        return (
            "raw",
            self.stage,
            self.act,
            int(self.x_fmt),
            tuple(_geometry(self.w)),
            self.num_experts,
            self.a_path,
            self.keep_unrouted,
            tuple(None if t is None else t.dtype for t in inputs),
        ) + (("w_e5m2",) if self.w_e5m2 else ())

    def get_valid_tactics(
        self, inputs, profile: Optional[OptimizationProfile] = None
    ) -> List[SM90_TACTIC]:
        f32_out = self.stage == 1 and inputs[3].dtype == torch.float32
        e5m2 = self.stage == 1 and inputs[0].dtype == torch.float8_e5m2
        return list(
            _stage_tactics(
                self.act,
                self.q8,
                int(self.w.a_fmt),
                self.a_path,
                self.stage,
                f32_out,
                e5m2,
                self.w_e5m2,
            )
        )

    def choose(self, inputs, tune_max_num_tokens: int = 8192) -> SM90_TACTIC:
        """The cached tactic of the call's token bucket, else the untuned default."""
        tactics = self.get_valid_tactics(inputs)
        tokens, top_k = _tokens_top_k(inputs[2])
        if not tactics:  # raises the reason
            default_sm90_raw_moe_tactic(tactics, tokens, top_k, self.w.num_experts)
        _, tactic = AutoTuner.get().choose_one(
            f"flashinfer::sm90_fp4_moe_raw_g{self.stage}",
            [self],
            _raw_tuning(self, inputs, tune_max_num_tokens),
            inputs,
        )
        if tactic is None or tactic == -1:
            return default_sm90_raw_moe_tactic(
                tactics, tokens, top_k, self.w.num_experts
            )
        return _explicit(tactic)

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        ids = inputs[2]
        tokens, top_k = _tokens_top_k(ids)
        if tactic is None or tactic == -1:
            tactic = default_sm90_raw_moe_tactic(
                self.get_valid_tactics(inputs), tokens, top_k, self.w.num_experts
            )
        tactic = _explicit(tactic)
        src = torch.empty(tokens * top_k, dtype=torch.int32, device=ids.device)
        if self.stage == 1:
            x, x_sf, _, rows_out = inputs
            sm90_fp4_moe_raw_g1(
                self.act,
                x,
                x_sf,
                self.x_fmt,
                ids,
                self.num_experts,
                self.local_expert_offset,
                self.w,
                self.alpha,
                None,
                src,
                rows_out,
                tactic,
                self.a_path,
            )
            return rows_out
        codes, sf, _, y, tok, weights, out = inputs
        sm90_fp4_moe_raw_g2(
            self.act,
            codes,
            sf,
            tok,
            ids,
            weights,
            self.num_experts,
            self.local_expert_offset,
            self.w,
            self.alpha,
            None,
            src,
            y,
            out,
            tactic,
            self.a_path,
            self.keep_unrouted,
            self.x_fmt,
        )
        return y if out is None else out


def _raw_tuning(
    runner: Sm90RawMoeRunner,
    inputs: Sequence[Optional[torch.Tensor]],
    tune_max_num_tokens: int,
) -> TuningConfig:
    """Tuning of ``Sm90RawMoeRunner``'s inputs at the bucket of the call's token count: seeded
    codes, ids, scales and weights (E4M3 scale bytes in [2^-1, 2^2); UE8M0 in [2^-7, 2^6]), the
    outputs unset, cold L2. The scales and flat row buffers follow the tokens by constraint."""
    num_tokens = inputs[2].shape[0]
    q8, stage = runner.q8, runner.stage
    mx8 = runner.x_fmt == XFmt.MXFP8_SWZ128X4
    granule = 32 if q8 else 16
    sf_rank = inputs[1].dim()

    def seeded(fn, *args):
        def init(shape, dtype, device):
            generator = torch.Generator(device).manual_seed(515)
            return fn(*args, shape, dtype=dtype, device=device, generator=generator)

        return init

    def empty(shape, dtype, device):
        return torch.empty(shape, dtype=dtype, device=device)

    lo, hi = (120, 134) if q8 else (48, 72)
    scale_bytes = seeded(torch.randint, lo, hi)

    def scales(shape, dtype, device):
        return scale_bytes(shape, torch.uint8, device).view(dtype)

    # the FP4 codes take any byte; MXFP8 bytes stay finite (no e4m3 NaN, e5m2 Inf / NaN)
    def codes(shape, dtype, device):
        high = (0x7C if dtype == torch.float8_e5m2 else 0x7F) if mx8 else 256
        return seeded(torch.randint, 0, high)(shape, torch.uint8, device).view(dtype)

    initializers = [
        (0, codes),
        (1, scales),
        (2, seeded(torch.randint, 0, runner.num_experts)),
    ]
    dynamic = [0, 2]
    constraints = []

    def values(s):  # values per row of the codes
        return s[0][-1] * (1 if mx8 else 2)

    def rows(s):  # rows of the scales: tokens (GEMM1), flat (token, slot) rows (GEMM2)
        return s[0][0] if stage == 1 else s[0][0] * s[0][1]

    def tile_rows(s):  # 128x4 tiles of a [rows, values / granule] scale matrix
        return -(-rows(s) // 128) * 128

    def tile_cols(s):
        return -(-(values(s) // granule) // 4) * 4

    if q8 or runner.x_fmt == XFmt.NVFP4_SWZ128X4:
        constraints.append(
            ConstraintSpec(
                1,
                0,
                tile_rows if sf_rank > 1 else lambda s: tile_rows(s) * tile_cols(s),
            )
        )
    elif sf_rank == 1:  # NVFP4, linear scales, one flat buffer
        constraints.append(
            ConstraintSpec(1, 0, lambda s: rows(s) * (values(s) // granule))
        )
    else:
        dynamic.append(1)
    constraints.append(ConstraintSpec(3, 0, lambda s: s[2][0] * s[2][1]))
    initializers.append((3, empty))
    if stage == 2:
        for i, init in ((4, seeded(torch.rand)), (5, seeded(torch.rand)), (6, empty)):
            if inputs[i] is not None:
                dynamic.append(i)
                initializers.append((i, init))
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                tuple(sorted(dynamic)),
                (0,) * len(dynamic),
                (map_to_hybrid_bucket(num_tokens, tune_max_num_tokens),),
                make_hybrid_bucket_mapper(tune_max_num_tokens),
            ),
        ),
        constraint_specs=tuple(constraints),
        tensor_initializers=tuple(initializers),
        use_cold_l2_cache=True,
    )


def sm90_fp4_moe_raw_g1(
    act: int,
    x: torch.Tensor,
    x_sf: torch.Tensor,
    x_fmt: XFmt,
    topk_ids: torch.Tensor,
    num_experts: int,
    local_expert_offset: int,
    w1: Sm90WeightView,
    alpha1: torch.Tensor,
    workspace: Optional[torch.Tensor],
    src_permuted: torch.Tensor,
    rows_out: torch.Tensor,
    tactic: Tactic = -1,
    a_path: int = 0,
    tune_max_num_tokens: int = 8192,
    lead_unrouted: bool = False,
    x_sf_row_off: Optional[torch.Tensor] = None,
    act_params: Tuple[Optional[torch.Tensor], ...] = (None, None, None),
    bias: Optional[torch.Tensor] = None,
    alpha_up: Optional[torch.Tensor] = None,
    lora: Optional[torch.Tensor] = None,
) -> None:
    """GEMM1 + activation of pre-quantized ``x`` into ``rows_out`` ([T * top_k, I] FP16/BF16 or
    FP32, expert-sorted expanded rows) and ``src_permuted`` (int32 [T * top_k]). NVFP4 weights take NVFP4
    ``x`` (codes ``[T, H/2]``, E4M3 scales linear or 128x4); MXFP4 weights take MXFP4 (codes
    ``[T, H/2]``) or MXFP8 (e4m3 bytes ``[T, H]``) ``x`` with 128x4-swizzled UE8M0 scales.
    MXFP8 ``x`` may also be e5m2: pass it as a float8_e5m2 tensor (the dtype picks the module).
    MXFP8 weights (128x4, ``w1.codes`` e4m3 bytes or a float8_e5m2 tensor) take MXFP8 ``x``.
    ``alpha1`` FP32 [num_local_experts]. ``tactic`` -1: the autotuner's (see the module
    docstring); ``workspace`` None: allocated for the tactic. ``lead_unrouted``: the unrouted
    entries' rows come first, so with ``top_k`` 1, expert-sorted ids and only leading ones
    unrouted, row ``t`` of ``rows_out`` is token ``t``'s. ``x_sf_row_off`` (int32 [E], MXFP4
    weights): token ``t`` of expert ``e`` reads scale row ``t + x_sf_row_off[e]`` of ``x_sf``.
    ``act_params``: the activation's per-expert parameters, FP32 [num_local_experts] (None: its
    default). ``bias``: per expert on ``w1``'s rows, BF16 / FP16 in output units or TRT-LLM's
    FP32 on the shuffled rows in accumulator units. ``alpha_up`` (gated): the linear half's alpha,
    ``alpha1`` then the gate's; FP32 [num_local_experts]. ``lora`` (gated): gemm1_lora_delta, BF16
    contiguous [T, top_k, 2 * I] by (token, slot), [up; gate], added before the activation."""
    fp8w, w_e5m2 = _fp8_weight(w1)
    q8 = fp8w or AFmt(w1.a_fmt) in _MXFP4_WEIGHTS
    x_fmts = (XFmt.MXFP8_SWZ128X4,) if fp8w else _Q8_X_FMTS if q8 else _NVFP4_X_FMTS
    if x_fmt not in x_fmts:
        raise ValueError(
            f"{AFmt(w1.a_fmt).name} weights take "
            f"{[f.name for f in x_fmts]} activations, got {x_fmt!r}"
        )
    e5m2 = x.dtype == torch.float8_e5m2
    if e5m2 and x_fmt != XFmt.MXFP8_SWZ128X4:
        raise ValueError(f"an e5m2 x is an MXFP8 input, got x_fmt {x_fmt!r}")
    tokens, top_k = _tokens_top_k(topk_ids)
    alpha = _device_fp32(alpha1, "alpha1")
    if tactic is None or tactic == -1:
        tactic = Sm90RawMoeRunner(
            1, act, w1, alpha, x_fmt, num_experts, local_expert_offset, a_path
        ).choose([x, x_sf, topk_ids, rows_out], tune_max_num_tokens)
    tactic = _explicit(tactic)
    f32_out = rows_out.dtype == torch.float32
    if workspace is None:
        workspace = sm90_fp4_moe_raw_workspace(
            act,
            tokens,
            top_k,
            w1.num_experts,
            w1.k,
            tactic[1],
            False,
            x.device,
            q8,
            f32_out,
            e5m2,
            fp8w,
            w_e5m2,
        )
    module = get_fp4_moe_sm90_raw_module(act, q8, f32_out, e5m2, fp8w, w_e5m2)
    module.fp4_moe_sm90_run_raw_g1(
        x.view(torch.uint8) if x.dtype in _FP8_DTYPES else x,  # bytes
        _bytes(x_sf),
        int(x_fmt),
        topk_ids,
        num_experts,
        local_expert_offset,
        w1.num_experts,
        _bytes(w1.codes),
        _bytes(w1.sf),
        _geometry(w1),
        alpha,
        int(act),
        workspace,
        src_permuted,
        rows_out,
        *tactic,
        int(a_path),
        bool(lead_unrouted),
        x_sf_row_off,
        *(None if p is None else _device_fp32(p, "act_params") for p in act_params),
        bias,
        None if alpha_up is None else _device_fp32(alpha_up, "alpha_up"),
        lora,
    )


def sm90_fp4_moe_raw_g2(
    act: int,
    fc2_codes: torch.Tensor,
    fc2_sf: torch.Tensor,
    fc2_tok: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    num_experts: int,
    local_expert_offset: int,
    w2: Sm90WeightView,
    alpha2: torch.Tensor,
    workspace: Optional[torch.Tensor],
    src_permuted: torch.Tensor,
    y: torch.Tensor,
    out: Optional[torch.Tensor],
    tactic: Tactic = -1,
    a_path: int = 0,
    keep_unrouted: bool = False,
    x_fmt: XFmt = XFmt.NVFP4_LINEAR,
    tune_max_num_tokens: int = 8192,
    bias: Optional[torch.Tensor] = None,
) -> None:
    """GEMM2 of GEMM2-input codes ``[T, top_k, I/2]`` + linear E4M3 scales ``[T, top_k, I/16]`` +
    optional FP32 row scales ``[T, top_k]`` (the ``fc2_input_out`` format) into ``y``
    (contiguous 2-D ``[T * top_k, hidden]``, expanded rows) and, when ``out`` is given (2-D
    ``[T, <= hidden]``, unit column stride, rows not overlapping), the ordered top-k sum.
    MXFP4 weights (``x_fmt`` MXFP4 / MXFP8) take codes ``[T, top_k, I/2]`` (MXFP8: ``[T, top_k, I]``)
    and 128x4-swizzled UE8M0 scales over the flat (token, slot) row index. ``tactic`` -1: the
    autotuner's (see the module docstring); ``workspace`` None: allocated for the tactic."""
    q8 = AFmt(w2.a_fmt) in _MXFP4_WEIGHTS
    if x_fmt not in (_Q8_X_FMTS if q8 else (XFmt.NVFP4_LINEAR,)):
        raise ValueError(f"{AFmt(w2.a_fmt).name} weights do not take x_fmt {x_fmt!r}")
    tokens, top_k = _tokens_top_k(topk_ids)
    alpha = _device_fp32(alpha2, "alpha2")
    if tactic is None or tactic == -1:
        tactic = Sm90RawMoeRunner(
            2,
            act,
            w2,
            alpha,
            x_fmt,
            num_experts,
            local_expert_offset,
            a_path,
            keep_unrouted,
        ).choose(
            [fc2_codes, fc2_sf, topk_ids, y, fc2_tok, topk_weights, out],
            tune_max_num_tokens,
        )
    tactic = _explicit(tactic)
    if workspace is None:
        workspace = sm90_fp4_moe_raw_workspace(
            act,
            tokens,
            top_k,
            w2.num_experts,
            w2.k,
            tactic[1],
            fc2_tok is not None,
            fc2_codes.device,
            q8,
        )
    get_fp4_moe_sm90_raw_module(act, q8).fp4_moe_sm90_run_raw_g2(
        fc2_codes,
        _bytes(fc2_sf),
        fc2_tok,
        topk_ids,
        topk_weights,
        num_experts,
        local_expert_offset,
        w2.num_experts,
        _bytes(w2.codes),
        _bytes(w2.sf),
        _geometry(w2),
        alpha,
        workspace,
        src_permuted,
        y,
        out,
        *tactic,
        int(a_path),
        keep_unrouted,
        int(x_fmt),
        bias,
    )
