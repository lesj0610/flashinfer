"""cutlass_fused_moe MXFP4 weights x MXFP8 activations (W4A8) on SM90's e4m3 wgmma.

The SM100 contract of ``test_moe_mxfp8_mxfp4`` (``test_trtllm_cutlass_fused_moe.py``) on SM90: the
same ``mxfp8_quantize`` input, int64 weight views and int32 scale views, compared with the
dequantized reference. The reference does not quantize the intermediate activation, which the
kernels quantize to MXFP8 (the tolerance covers it); the gate/up order is checked by a control that
must fail.
"""

import pytest
import torch

import flashinfer.fused_moe as fused_moe
from flashinfer import mxfp4_dequantize, mxfp8_dequantize_host, mxfp8_quantize
from flashinfer.fused_moe.core import ActivationType
from flashinfer.utils import get_compute_capability

from .test_trtllm_cutlass_fused_moe import (
    compute_routing,
    compute_with_experts,
    quant_mxfp4_batches,
)

pytestmark = [
    pytest.mark.skipif(
        get_compute_capability(torch.device("cuda"))[0] != 9,
        reason="MXFP4 x MXFP8 on the e4m3 wgmma is the SM90 path",
    ),
]

REL_L2_MAX = 0.08
REL_L2_CONTROL_MIN = 0.3


def _dequant_experts(w_fp4, w_sf, dtype):
    sf = w_sf.view(w_fp4.shape[0], -1)
    return torch.stack(
        [mxfp4_dequantize(w_fp4[i], sf[i]) for i in range(w_fp4.shape[0])]
    ).to(dtype)


def _build(m, hidden, inter, experts, top_k, otype, seed=7):
    torch.manual_seed(seed)
    x = torch.randn(m, hidden, dtype=otype, device="cuda")
    w1 = torch.randn(experts, 2 * inter, hidden, dtype=otype, device="cuda") / 10
    w2 = torch.randn(experts, hidden, inter, dtype=otype, device="cuda") / 10
    w1_q, w1_sf = quant_mxfp4_batches(w1, experts)
    w2_q, w2_sf = quant_mxfp4_batches(w2, experts)
    logits = torch.randn(m, experts, dtype=otype, device="cuda")
    weights, ids = compute_routing(logits, top_k)
    return x, w1_q, w1_sf, w2_q, w2_sf, weights, ids.to(torch.int)


def _run(
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled=True, sf_cut=0, **kw
):
    experts = w1_q.shape[0]
    x8, x8_sf = mxfp8_quantize(x, swizzled, 32)
    ones = torch.ones(experts, device=x.device)
    out = torch.zeros_like(x)
    fused_moe.cutlass_fused_moe(
        x8,
        ids,
        weights,
        w1_q.contiguous().view(torch.long),
        w2_q.contiguous().view(torch.long),
        otype,
        quant_scales=[w1_sf.view(torch.int32), ones, w2_sf.view(torch.int32), ones],
        input_sf=x8_sf.reshape(-1)[: x8_sf.numel() - sf_cut],  # sf_cut > 0: too short
        use_mxfp8_act_scaling=True,
        swizzled_input_sf=swizzled,
        output=out,
        **kw,
    )
    dq_x = (
        mxfp8_dequantize_host(
            x8.cpu().view(torch.uint8),
            x8_sf.cpu().view(torch.uint8).reshape(-1),
            swizzled,
        )
        .cuda()
        .to(otype)
    )
    return out, dq_x


def _rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp(min=1e-12)).item()


@pytest.mark.parametrize(
    "m,hidden,inter,experts,top_k",
    [(1, 256, 256, 4, 2), (17, 512, 256, 4, 2), (130, 256, 512, 8, 2)],
)
@pytest.mark.parametrize("otype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("swizzled", [True, False])
def test_sm90_mxfp4_mxfp8_matches_dequant_reference(
    m, hidden, inter, experts, top_k, otype, swizzled
):
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    out, dq_x = _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled)
    dq_w1 = _dequant_experts(w1_q.cpu().view(torch.uint8), w1_sf.cpu(), otype).cuda()
    dq_w2 = _dequant_experts(w2_q.cpu().view(torch.uint8), w2_sf.cpu(), otype).cuda()
    ref = compute_with_experts(experts, dq_x, dq_w1, dq_w2, ids, weights)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)
    # the control: the reference with gate and up swapped is a different function
    swapped = torch.cat([dq_w1[:, inter:], dq_w1[:, :inter]], dim=1)
    ref_swapped = compute_with_experts(experts, dq_x, swapped, dq_w2, ids, weights)
    assert _rel_l2(out, ref_swapped) >= REL_L2_CONTROL_MIN


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_sm90_mxfp4_mxfp8_expert_parallel(ep_rank):
    m, hidden, inter, local, top_k, ep_size = 33, 256, 256, 4, 2, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, _, _ = _build(m, hidden, inter, local, top_k, otype)
    torch.manual_seed(11)
    logits = torch.randn(m, local * ep_size, dtype=otype, device="cuda")
    weights, ids = compute_routing(logits, top_k)
    ids = ids.to(torch.int)
    out, dq_x = _run(
        x,
        w1_q,
        w1_sf,
        w2_q,
        w2_sf,
        weights,
        ids,
        otype,
        ep_size=ep_size,
        ep_rank=ep_rank,
    )
    dq_w1 = _dequant_experts(w1_q.cpu().view(torch.uint8), w1_sf.cpu(), otype).cuda()
    dq_w2 = _dequant_experts(w2_q.cpu().view(torch.uint8), w2_sf.cpu(), otype).cuda()
    # a global id of another rank is outside [0, local) after the shift and is not computed
    ref = compute_with_experts(
        local, dq_x, dq_w1, dq_w2, ids - local * ep_rank, weights
    )
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)
    assert ref.float().norm() > 0


def test_sm90_mxfp4_mxfp8_rejects_what_it_cannot_run():
    m, hidden, inter, experts, top_k = 4, 256, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    bias = torch.zeros(experts, 2 * inter, dtype=otype, device="cuda")
    with pytest.raises(NotImplementedError, match="fc1_expert_biases"):
        _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, fc1_expert_biases=bias)
    with pytest.raises(NotImplementedError, match="SwigluBias|SwigluStep|activation"):
        _run(
            x,
            w1_q,
            w1_sf,
            w2_q,
            w2_sf,
            weights,
            ids,
            otype,
            activation_type=ActivationType.SwigluBias,
        )
    for flag in ("use_wfp4afp8_humming", "use_w4_group_scaling"):
        with pytest.raises(NotImplementedError, match=flag):
            _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, **{flag: True})


@pytest.mark.parametrize("swizzled", [True, False])
def test_sm90_mxfp4_mxfp8_rejects_a_short_input_sf(swizzled):
    m, hidden, inter, experts, top_k = 4, 256, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    with pytest.raises(ValueError, match="input_sf must hold"):
        _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled, sf_cut=1)
