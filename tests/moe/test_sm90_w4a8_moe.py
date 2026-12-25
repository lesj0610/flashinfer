"""cutlass_fused_moe MXFP4 weights x MXFP8 activations (W4A8) on SM90's e4m3 wgmma.

The SM100 contract of ``test_moe_mxfp8_mxfp4`` (``test_trtllm_cutlass_fused_moe.py``) on SM90: the
same MXFP8 input, int64 weight views and int32 scale views, compared with the dequantized reference.
The operands are built on the host (SM90 has no public block-scale quantization on the device).
The reference does not quantize the intermediate activation, which the
kernels quantize to MXFP8 (the tolerance covers it); the gate/up order is checked by a control that
must fail.
"""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

import flashinfer.fused_moe as fused_moe
import flashinfer.fused_moe.api as fused_moe_api
import flashinfer.fused_moe.core as fused_moe_core
from flashinfer import (
    SfLayout,
    block_scale_interleave,
    mxfp4_dequantize,
    mxfp4_quantize,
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
from .utils import powlu_ref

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


def _ref_params(x, w1, w2, ids, weights, act, params, biases):
    """The dequantized reference with per-expert activation parameters and biases: fc1 rows are
    [up; gate], fc2's bias is added before the routing weights."""
    a, b, z = params
    b1, b2 = biases
    ref = torch.zeros_like(x, dtype=torch.float32)
    for e in range(w1.shape[0]):
        tok, slot = torch.where(ids == e)
        if not tok.numel():
            continue
        pre = x[tok].float() @ w1[e].float().t()
        if b1 is not None:
            pre = pre + b1[e].float()
        u, g = pre.chunk(2, dim=1)
        if act == ActivationType.SwigluBias:
            gc = g.clamp(max=z[e].item())
            h = gc * torch.sigmoid(a[e] * gc)
            h = h * (u.clamp(-z[e].item(), z[e].item()) + b[e])
        elif act == ActivationType.SwigluStep:
            h = F.silu(g).clamp(max=z[e].item()) * u.clamp(-z[e].item(), z[e].item())
        elif act == ActivationType.Situ:
            h = a[e] * torch.tanh(g / a[e]) * torch.sigmoid(g)
            h = h * (b[e] * torch.tanh(u / b[e]))
        else:  # PowLU
            h = powlu_ref(g, a[e].item()).clamp(max=z[e].item())
            h = h * u.clamp(-z[e].item(), z[e].item())
        y = h.to(x.dtype).float() @ w2[e].float().t()
        if b2 is not None:
            y = y + b2[e].float()
        ref.index_add_(0, tok, weights[tok, slot, None].float() * y)
    return ref


@pytest.mark.parametrize(
    "act",
    [
        ActivationType.SwigluBias,
        ActivationType.SwigluStep,
        ActivationType.Situ,
        ActivationType.PowLU,
    ],
    ids=["swiglubias", "swiglustep", "situ", "powlu"],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_sm90_mxfp4_mxfp8_params_and_biases(act, with_bias):
    m, hidden, inter, experts, top_k = 130, 512, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )

    def per_expert(lo, hi):
        return torch.linspace(lo, hi, experts, dtype=torch.float32, device="cuda")

    kw = {}
    if act == ActivationType.SwigluBias:  # Swiglu with parameters, as cutlass_fused_moe
        a, b, z = per_expert(0.8, 1.8), per_expert(-0.3, 0.3), per_expert(2.0, 5.0)
        kw.update(swiglu_alpha=a, swiglu_beta=b, swiglu_limit=z)
        call_act = ActivationType.Swiglu
    elif act == ActivationType.SwigluStep:
        a, b, z = None, None, per_expert(1.5, 4.0)
        kw.update(swiglu_limit=z)
        call_act = act
    elif act == ActivationType.Situ:
        a, b, z = per_expert(3.0, 6.0), per_expert(8.0, 25.0), None
        kw.update(situ_beta=a, situ_linear_beta=b)
        call_act = act
    else:
        a, b, z = per_expert(2.0, 3.0), None, per_expert(2.0, 6.0)
        kw.update(swiglu_alpha=a, swiglu_limit=z)
        call_act = act
    biases = (None, None)
    if with_bias:
        torch.manual_seed(13)
        biases = tuple(
            torch.randn(experts, n, dtype=otype, device="cuda") * 1.5
            for n in (2 * inter, hidden)
        )
        kw.update(fc1_expert_biases=biases[0], fc2_expert_biases=biases[1])
    out, dq_x = _run(
        x,
        w1_q,
        w1_sf,
        w2_q,
        w2_sf,
        weights,
        ids,
        otype,
        activation_type=call_act,
        **kw,
    )
    dq_w1 = _dequant_experts(w1_q.cpu().view(torch.uint8), w1_sf.cpu(), otype).cuda()
    dq_w2 = _dequant_experts(w2_q.cpu().view(torch.uint8), w2_sf.cpu(), otype).cuda()
    ref = _ref_params(dq_x, dq_w1, dq_w2, ids, weights, act, (a, b, z), biases)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)
    if with_bias:  # the control: without the biases it is a different function
        plain = _ref_params(
            dq_x, dq_w1, dq_w2, ids, weights, act, (a, b, z), (None, None)
        )
        assert _rel_l2(out, plain) >= REL_L2_CONTROL_MIN


def test_sm90_mxfp4_mxfp8_rejects_what_it_cannot_run():
    m, hidden, inter, experts, top_k = 4, 256, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    with pytest.raises(NotImplementedError, match="num_active_tokens"):
        _run(
            x,
            w1_q,
            w1_sf,
            w2_q,
            w2_sf,
            weights,
            ids,
            otype,
            num_active_tokens=torch.tensor([m], dtype=torch.int32, device="cuda"),
        )
    bias = torch.zeros(experts, 2 * inter, dtype=otype, device="cuda")
    with pytest.raises(ValueError, match="go together"):
        _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, fc1_expert_biases=bias)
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


@pytest.mark.parametrize("swizzled", [True, False])
def test_sm90_mxfp4_mxfp8_unified_preparers(swizzled):
    """The config's own preparers run on SM90 and their packs match the dequantized
    reference."""
    m, hidden, inter, experts, top_k = 37, 256, 256, 4, 2
    otype = torch.bfloat16
    torch.manual_seed(5)
    x = torch.randn(m, hidden, dtype=otype, device="cuda")
    w1 = torch.randn(experts, 2 * inter, hidden, dtype=otype, device="cuda") / 10
    w2 = torch.randn(experts, hidden, inter, dtype=otype, device="cuda") / 10
    logits = torch.randn(m, experts, dtype=otype, device="cuda")
    weights, ids = compute_routing(logits, top_k)
    ids = ids.to(torch.int)
    quant = QuantConfig(
        weight=QuantFormat.MXFP4,
        activation=QuantFormat.MXFP8,
        swizzled_scale_factors=swizzled,
    )
    view = CutlassMxfp8Mxfp4Config.prepare_weights(
        w1,
        w2,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    x8, x8_sf = CutlassMxfp8Mxfp4Config.prepare_activations(x, quant=quant)
    pack = MoEWeightPack()
    pack.prepare_for("cutlass_mxfp8_mxfp4", view)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=experts, top_k=top_k),
        quant=quant,
        experts=ExpertConfig(intermediate_size=inter),
        activation=SwiGLU(),
        backend=BackendOptions((CutlassMxfp8Mxfp4Config(),)),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=m),
    )
    out = MoELayer(config, device=torch.device("cuda"))(
        MoEActivationPack(x8, x8_sf, ids, weights), pack
    )

    dq_x = mxfp8_dequantize_host(
        x8.cpu().view(torch.uint8),
        x8_sf.cpu().view(torch.uint8).reshape(-1),
        swizzled,
    )
    dq_w1, dq_w2 = (
        _dequant_experts(
            view[f"{fc}_expert_weights"].cpu(), view[f"{fc}_expert_scales"].cpu(), otype
        ).cuda()
        for fc in ("fc1", "fc2")
    )
    ref = compute_with_experts(
        experts, dq_x.cuda().to(otype), dq_w1, dq_w2, ids, weights
    )
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)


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


def _trtllm(x, x_sf, w1_q, w1_sf, w2_q, w2_sf, weights, ids, s1, s_gate, s2, **kw):
    """TRT-LLM's routed block-scale MoE on MXFP4 weights (unit weight scalars)."""
    experts, _, k2 = w2_q.shape
    ones = torch.ones(experts, device="cuda")
    return fused_moe.trtllm_fp4_block_scale_routed_moe(
        (ids, weights),
        None,
        x,
        x_sf,
        w1_q.contiguous(),
        w1_sf.contiguous(),
        None,
        None,
        None,
        None,
        w2_q.contiguous(),
        w2_sf.contiguous(),
        None,
        ones if s1 is None else s1,
        ones if s_gate is None else s_gate,
        ones if s2 is None else s2,
        experts,
        ids.shape[1],
        None,
        None,
        2 * k2,
        0,
        experts,
        None,
        **kw,
    )


@pytest.mark.parametrize(
    "m,hidden,inter,experts,top_k",
    [(1, 256, 256, 4, 2), (130, 512, 256, 4, 2)],
)
def test_sm90_mxfp4_mxfp8_trtllm_matches_cutlass(m, hidden, inter, experts, top_k):
    """TRT-LLM's MXFP4 x MXFP8 (linear block scales) is CUTLASS's, byte for byte."""
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    flat, _ = _run(x, w1_q, w1_sf, w2_q, w2_sf, weights, ids, otype, swizzled=False)
    x8, x8_sf = mxfp8_quantize(x.float().cpu(), False, 32)
    out = _trtllm(
        x8.view(torch.float8_e4m3fn).cuda(),
        x8_sf.view(torch.float8_e4m3fn).cuda(),
        w1_q,
        w1_sf,
        w2_q,
        w2_sf,
        weights,
        ids,
        None,
        None,
        None,
    )[0]
    assert flat.float().norm() > 0
    assert torch.equal(out, flat)


@pytest.mark.parametrize("m", [1, 130])
def test_sm90_mxfp4_mxfp8_alpha1_per_half(m):
    """alpha1 [E, 2]: the linear (up) half of w1's rows takes column 0 and the gate column 1,
    both before the activation."""
    hidden, inter, experts, top_k = 512, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    x8, x8_sf = mxfp8_quantize(x.float().cpu(), False, 32)
    x8, x8_sf = x8.view(torch.float8_e4m3fn).cuda(), x8_sf.cuda()
    alpha1 = torch.tensor(
        [[0.25, 4.0], [0.5, 2.0], [4.0, 0.25], [2.0, 0.5]], device="cuda"
    )
    ones = torch.ones(experts, device="cuda")

    def cutlass(a1):
        out = torch.zeros_like(x)
        fused_moe.cutlass_fused_moe(
            x8,
            ids,
            weights,
            w1_q.contiguous().view(torch.long),
            w2_q.contiguous().view(torch.long),
            otype,
            quant_scales=[w1_sf.view(torch.int32), a1, w2_sf.view(torch.int32), ones],
            input_sf=x8_sf.reshape(-1),
            use_mxfp8_act_scaling=True,
            swizzled_input_sf=False,
            output=out,
        )
        return out

    out = cutlass(alpha1)
    dq_x = (
        mxfp8_dequantize_host(
            x8.cpu().view(torch.uint8),
            x8_sf.cpu().view(torch.uint8).reshape(-1),
            False,
        )
        .cuda()
        .to(otype)
    )
    dq_w1 = _dequant_experts(w1_q.cpu().view(torch.uint8), w1_sf.cpu(), otype).cuda()
    dq_w2 = _dequant_experts(w2_q.cpu().view(torch.uint8), w2_sf.cpu(), otype).cuda()
    per_row = alpha1.repeat_interleave(inter, dim=1)[..., None].to(otype)
    ref = compute_with_experts(experts, dq_x, dq_w1 * per_row, dq_w2, ids, weights)
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)
    # the control: the columns swapped are a different function
    assert _rel_l2(cutlass(alpha1.flip(1).contiguous()), ref) >= REL_L2_CONTROL_MIN


@pytest.mark.parametrize("m", [1, 130])
def test_sm90_mxfp4_fp8_per_tensor(m):
    """FP8 input under one scale q1, GEMM2's input FP8 under q2: CUTLASS against the
    dequantized reference, TRT-LLM equal to CUTLASS."""
    hidden, inter, experts, top_k = 512, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    q1 = 448 / x.float().abs().amax()
    q2 = torch.tensor([4.0], device="cuda")
    x8 = (x.float() * q1).to(torch.float8_e4m3fn)
    ones = torch.ones(experts, device="cuda")
    a1, a2 = ones / q1, ones / q2

    def cutlass(scale2):
        out = torch.zeros_like(x)
        fused_moe.cutlass_fused_moe(
            x8,
            ids,
            weights,
            w1_q.contiguous().view(torch.long),
            w2_q.contiguous().view(torch.long),
            otype,
            quant_scales=[
                w1_sf.view(torch.int32),
                a1,
                scale2,
                w2_sf.view(torch.int32),
                a2,
            ],
            output=out,
        )
        return out

    out = cutlass(q2)
    dq_w1 = _dequant_experts(w1_q.cpu().view(torch.uint8), w1_sf.cpu(), otype).cuda()
    dq_w2 = _dequant_experts(w2_q.cpu().view(torch.uint8), w2_sf.cpu(), otype).cuda()
    dq_x = (x8.float() / q1).to(otype)
    ref = compute_with_experts(experts, dq_x, dq_w1, dq_w2, ids, weights)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)
    # the control: q2 is read (a too large one saturates GEMM2's input)
    assert _rel_l2(cutlass(q2 * 4096), ref) >= REL_L2_CONTROL_MIN
    # TRT-LLM's scalars: output1_scale_scalar is q2 * alpha1 on a gated activation
    trt = _trtllm(x8, None, w1_q, w1_sf, w2_q, w2_sf, weights, ids, q2 * a1, a1, a2)[0]
    assert torch.equal(trt, out)


def test_sm90_mxfp4_mxfp8_trtllm_contract():
    """Unfinalized rows, no tokens, and SwigluStep's NVFP4-only contract."""
    m, hidden, inter, experts, top_k = 33, 256, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    x8, x8_sf = mxfp8_quantize(x.float().cpu(), False, 32)
    x8 = x8.view(torch.float8_e4m3fn).cuda()
    x8_sf = x8_sf.view(torch.float8_e4m3fn).cuda()
    ops = (w1_q, w1_sf, w2_q, w2_sf)
    full = _trtllm(x8, x8_sf, *ops, weights, ids, None, None, None)[0]

    y, scales, src = _trtllm(
        x8, x8_sf, *ops, weights, ids, None, None, None, do_finalize=False
    )[:3]
    rows = (scales.reshape(-1, 1).float() * y.float()[src.reshape(-1).long()]).view(
        m, top_k, hidden
    )
    assert _rel_l2(rows.sum(1), full) <= 2e-2

    empty = _trtllm(x8[:0], x8_sf[:0], *ops, weights[:0], ids[:0], None, None, None)[0]
    assert empty.shape == (0, hidden)

    with pytest.raises(RuntimeError, match="SwigluStep requires NVFP4"):
        _trtllm(
            x8,
            x8_sf,
            *ops,
            weights,
            ids,
            None,
            None,
            None,
            activation_type=int(ActivationType.SwigluStep),
        )


def test_sm90_mxfp4_mxfp8_trtllm_valid_hidden_size():
    """valid_hidden_size: only the leading columns of the padded input and weights are read."""
    m, hidden, valid, inter, experts, top_k = 33, 512, 384, 256, 4, 2
    otype = torch.bfloat16
    x, w1_q, w1_sf, w2_q, w2_sf, weights, ids = _build(
        m, hidden, inter, experts, top_k, otype
    )
    x8, x8_sf = mxfp8_quantize(x.float().cpu(), False, 32)
    out = _trtllm(
        x8.view(torch.float8_e4m3fn).cuda(),
        x8_sf.view(torch.float8_e4m3fn).cuda(),
        w1_q,
        w1_sf,
        w2_q,
        w2_sf,
        weights,
        ids,
        None,
        None,
        None,
        valid_hidden_size=valid,
    )[0]
    dq_x = mxfp8_dequantize_host(
        x8.view(torch.uint8), x8_sf.view(torch.uint8).reshape(-1), False
    )
    dq_w1 = _dequant_experts(w1_q.cpu().view(torch.uint8), w1_sf.cpu(), otype).cuda()
    dq_w2 = _dequant_experts(w2_q.cpu().view(torch.uint8), w2_sf.cpu(), otype).cuda()
    ref = compute_with_experts(
        experts,
        dq_x.cuda().to(otype)[:, :valid],
        dq_w1[:, :, :valid],
        dq_w2[:, :valid],
        ids,
        weights,
    )
    assert out.shape == (m, valid)
    assert _rel_l2(out, ref) <= REL_L2_MAX, _rel_l2(out, ref)


@pytest.mark.parametrize("tokens", [1, 37])
def test_sm90_unified_mxfp4_mxfp4(tokens):
    """SM80Mxfp4Config's MXFP4 x MXFP4 on SM90: BF16 input and GEMM1's output quantized to
    MXFP4 inside; the default backends select it."""
    experts, hidden, inter, top_k = 4, 512, 256, 2
    torch.manual_seed(0)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    weights, ids = compute_routing(torch.randn(tokens, experts, device="cuda"), top_k)
    ids, weights = ids.to(torch.int), weights.float()

    def codes(rows, cols):
        u8 = {"dtype": torch.uint8, "device": "cuda"}
        return (
            torch.randint(256, (experts, rows, cols // 2), **u8),
            torch.randint(118, 124, (experts, rows, cols // 32), **u8),
        )

    (w1, s1), (w2, s2) = codes(2 * inter, hidden), codes(hidden, inter)
    backend = fused_moe.SM80Mxfp4Config()
    view = backend.prepare_weights(
        w1, s1, w2, s2, num_local_experts=experts, hidden_size=hidden,
        intermediate_size=inter,
    )  # fmt: skip
    pack = MoEWeightPack()
    pack.prepare_for("sm80_mxfp4", view)
    config = MoEConfig(
        routing=RoutingConfig(
            num_experts=experts,
            top_k=top_k,
            method=fused_moe.RoutingMethodType.Default,
        ),
        quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
        experts=ExpertConfig(intermediate_size=inter, local_num_experts=None),
        activation=SwiGLU(),
        backend=BackendOptions(candidates=(backend,)),
        execution=ExecutionConfig(tune_max_num_tokens=tokens),
    )
    act = MoEActivationPack(x, None, ids, weights)
    out = MoELayer(config, device=torch.device("cuda"))(act, pack)

    def deq(w, sf):  # the dequantized experts, from linear UE8M0 scales
        linear = SfLayout.layout_linear
        return torch.stack(
            [mxfp4_dequantize(w[i].cpu(), sf[i].cpu(), linear) for i in range(len(w))]
        ).cuda()

    def mxfp4(a):  # the dequantized MXFP4 a of the CUDA quantizer
        q, sf = mxfp4_quantize(a.bfloat16(), sfLayout=SfLayout.layout_linear)
        return deq(q[None], sf.view(torch.uint8)[None])[0]

    dq_w1, dq_w2 = deq(w1, s1), deq(w2, s2)
    dq_x = mxfp4(x).float()
    y = torch.zeros(tokens * top_k, hidden, device="cuda")
    flat = ids.flatten()
    for e in range(experts):
        sel = (flat == e).nonzero().squeeze(1)
        if sel.numel():
            up, gate = (dq_x[sel // top_k] @ dq_w1[e].float().T).split(inter, -1)
            y[sel] = mxfp4(F.silu(gate) * up).float() @ dq_w2[e].float().T
    ref = (y.view(tokens, top_k, hidden) * weights[..., None]).sum(1)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= 3e-2, _rel_l2(out, ref)

    default = MoELayer(
        replace(config, backend=fused_moe_api._DEFAULT_BACKEND), torch.device("cuda")
    )
    assert torch.equal(default(act, pack), out)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = MoELayer(config, device=torch.device("cuda"))(act, pack)
    graph.replay()
    assert torch.equal(replayed, out)
