"""cutlass_fused_moe MXFP4 weights x MXFP8 activations (W4A8) on SM90's e4m3 wgmma.

The SM100 contract of ``test_moe_mxfp8_mxfp4`` (``test_trtllm_cutlass_fused_moe.py``) on SM90: the
same MXFP8 input, int64 weight views and int32 scale views, compared with the dequantized reference.
The operands are built on the host (SM90 has no public block-scale quantization on the device).
The reference does not quantize the intermediate activation, which the
kernels quantize to MXFP8 (the tolerance covers it); the gate/up order is checked by a control that
must fail.
"""

import pytest
import torch

import flashinfer.fused_moe as fused_moe
import flashinfer.fused_moe.core as fused_moe_core
from flashinfer import (
    block_scale_interleave,
    mxfp4_dequantize,
    mxfp8_dequantize_host,
    mxfp8_quantize,
)
from flashinfer.fused_moe import (
    BackendOptions,
    CutlassMxfp8Mxfp4Config,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    SwiGLU,
)
from flashinfer.fused_moe.core import ActivationType
from flashinfer.utils import get_compute_capability

from .test_trtllm_cutlass_fused_moe import (
    compute_routing,
    compute_with_experts,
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


def _quant_mxfp4_experts(w):
    """e2m1 codes with a UE8M0 scale per 32, each expert's scales swizzled 128x4."""
    experts, rows, cols = w.shape
    blocks = w.float().cpu().view(experts, rows, cols // 32, 32)
    # the smallest power of two that keeps the block within e2m1's +-6
    exp = torch.log2(blocks.abs().amax(-1).clamp(min=1e-4) / 6.0).ceil()
    scaled = blocks / torch.exp2(exp).unsqueeze(-1)
    steps = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    mag = torch.bucketize(scaled.abs(), steps)
    code = mag | (((scaled < 0) & (mag > 0)).long() << 3)
    code = code.to(torch.uint8).view(experts, rows, cols)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    sf = (exp + 127).to(torch.uint8).cuda()
    return packed.cuda(), torch.stack([block_scale_interleave(s) for s in sf])


def _build(m, hidden, inter, experts, top_k, otype, seed=7):
    torch.manual_seed(seed)
    x = torch.randn(m, hidden, dtype=otype, device="cuda")
    w1 = torch.randn(experts, 2 * inter, hidden, dtype=otype, device="cuda") / 10
    w2 = torch.randn(experts, hidden, inter, dtype=otype, device="cuda") / 10
    w1_q, w1_sf = _quant_mxfp4_experts(w1)
    w2_q, w2_sf = _quant_mxfp4_experts(w2)
    logits = torch.randn(m, experts, dtype=otype, device="cuda")
    weights, ids = compute_routing(logits, top_k)
    return x, w1_q, w1_sf, w2_q, w2_sf, weights, ids.to(torch.int)


def _run(
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled=True, sf_cut=0, **kw
):
    experts = w1_q.shape[0]
    x8, x8_sf = mxfp8_quantize(x.float().cpu(), swizzled, 32)
    x8, x8_sf = x8.view(torch.float8_e4m3fn).cuda(), x8_sf.cuda()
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
def test_sm90_mxfp4_mxfp8_unified_layer_takes_prepared_packs(swizzled):
    """The unified backend runs prepared packs on SM90 and matches the flat call."""
    m, hidden, inter, experts, top_k = 130, 256, 512, 8, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    flat, _ = _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled)
    x8, x8_sf = mxfp8_quantize(x.float().cpu(), swizzled, 32)
    x8_sf = x8_sf.view(torch.uint8)
    x8_sf = x8_sf.reshape(-1) if swizzled else x8_sf.reshape(m, hidden // 32)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=experts, top_k=top_k),
        quant=QuantConfig(
            weight=QuantFormat.MXFP4,
            activation=QuantFormat.MXFP8,
            swizzled_scale_factors=swizzled,
        ),
        experts=ExpertConfig(intermediate_size=inter),
        activation=SwiGLU(),
        backend=BackendOptions((CutlassMxfp8Mxfp4Config(),)),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=m),
    )
    ones = torch.ones(experts, device="cuda")
    pack = MoEWeightPack()
    pack.prepare_for(
        "cutlass_mxfp8_mxfp4",
        dict(
            fc1_expert_weights=w1_q.contiguous(),
            fc2_expert_weights=w2_q.contiguous(),
            fc1_expert_scales=w1_sf.contiguous(),
            fc2_expert_scales=w2_sf.contiguous(),
            fc1_input_scale=ones,
            fc2_input_scale=ones.clone(),
        ),
    )
    act = MoEActivationPack(
        x8.view(torch.float8_e4m3fn).cuda(), x8_sf.cuda(), ids, weights
    )
    out = MoELayer(config, device=torch.device("cuda"))(act, pack)
    assert _rel_l2(out, flat) < 1e-2
    assert flat.float().norm() > 0


def test_sm90_mxfp4_mxfp8_unified_preparers_reject_sm90():
    w1 = torch.randn(2, 512, 256, dtype=torch.bfloat16, device="cuda") / 10
    w2 = torch.randn(2, 256, 256, dtype=torch.bfloat16, device="cuda") / 10
    with pytest.raises(RuntimeError, match="SM90"):
        CutlassMxfp8Mxfp4Config.prepare_weights(
            w1, w2, num_local_experts=2, hidden_size=256, intermediate_size=256
        )
    with pytest.raises(RuntimeError, match="SM90"):
        CutlassMxfp8Mxfp4Config.prepare_activations(w1[0])


@pytest.mark.parametrize("swizzled", [True, False])
def test_sm90_mxfp4_mxfp8_rejects_a_short_input_sf(swizzled):
    m, hidden, inter, experts, top_k = 4, 256, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    with pytest.raises(ValueError, match="input_sf must hold"):
        _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled, sf_cut=1)


@pytest.mark.parametrize("humming", [False, True])
def test_sm90_mxfp4_16bit_input_stays_on_cutlass_kernels(monkeypatch, humming):
    """uint8 MXFP4 weights with BF16 input (W4A16, Humming FP8 x MXFP4) are not W4A8: the call
    reaches the CUTLASS SM90 module."""
    archs = []

    class Module:
        def cutlass_fused_moe(self, *args, **kwargs):
            return "cutlass"

    def module_for(arch):
        archs.append(arch)
        return Module()

    monkeypatch.setattr(fused_moe_core, "get_cutlass_fused_moe_module", module_for)
    m, hidden, inter, experts, top_k = 4, 256, 256, 4, 2
    ones = torch.ones(experts, device="cuda")
    out = fused_moe.cutlass_fused_moe(
        torch.zeros(m, hidden, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(m, top_k, dtype=torch.int, device="cuda"),
        torch.zeros(m, top_k, device="cuda"),
        torch.zeros(experts, 2 * inter, hidden // 2, dtype=torch.uint8, device="cuda"),
        torch.zeros(experts, hidden, inter // 2, dtype=torch.uint8, device="cuda"),
        torch.bfloat16,
        quant_scales=[ones, ones],
        use_w4_group_scaling=True,
        use_wfp4afp8_humming=humming,
    )
    assert out == "cutlass" and archs == ["90"]
