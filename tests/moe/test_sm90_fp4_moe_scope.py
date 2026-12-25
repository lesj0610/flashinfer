"""CPU-only tests of the SM90 FP4 MoE entry points' input checks.

Each entry point of ``flashinfer.fused_moe.sm90`` checks its inputs as the SM100 op does, in the
same order and with the same exception type and wording, before it launches anything. These
tests reach only those checks, with CPU tensors, so they run without a GPU.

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

from types import SimpleNamespace

import pytest
import torch

from flashinfer import utils
from flashinfer.fused_moe import core, w4a16_moe_sm80
from flashinfer.fused_moe.cute_dsl.fused_moe import _check_clamped_relu2_supported
from flashinfer.fused_moe.sm90 import driver
from flashinfer.gemm import gemm_base, sm90_fp4_dense
from flashinfer.tllm_enums import (
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
    ActivationType,
)

_TOKENS, _HIDDEN, _TOP_K = 4, 128, 2


def _trtllm_args(**overrides):
    """``trtllm_fp4_sm90_moe``'s arguments up to its output check (CPU tensors)."""
    ones = torch.ones(8, dtype=torch.float32)
    args = dict(
        hidden_states=torch.zeros(_TOKENS, _HIDDEN // 2, dtype=torch.uint8),
        hidden_states_scale=torch.zeros(_TOKENS * (_HIDDEN // 16), dtype=torch.uint8),
        per_token_scale=None,
        activation_type=int(ActivationType.Relu2),
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        nvfp4_4over6=None,
        gemm1_weights=torch.zeros(8, 256, _HIDDEN // 2, dtype=torch.uint8),
        intermediate_size=256,
        local_num_experts=8,
        num_experts=8,
        do_finalize=True,
        output=None,
    )
    args.update(overrides)
    return args


def _trtllm_call(**overrides):
    ids = torch.zeros(_TOKENS, _TOP_K, dtype=torch.int32)
    weights = torch.ones(_TOKENS, _TOP_K, dtype=torch.bfloat16)
    return driver.trtllm_fp4_sm90_moe(_trtllm_args(**overrides), ids, weights)


def _cute_dsl_args(**overrides):
    """``cute_dsl_fp4_sm90_moe``'s arguments (CPU tensors), per tensor."""
    args = dict(
        x=torch.zeros(_TOKENS, _HIDDEN // 2, dtype=torch.uint8),
        x_sf=torch.zeros(_TOKENS * (_HIDDEN // 16), dtype=torch.uint8),
        per_token_scale=None,
        nvfp4_4over6=None,
        swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
        swiglu_beta=DEFAULT_SWIGLU_BETA,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        output_dtype=torch.bfloat16,
        quant_mode="w4a4",
        fc2_input_scale=torch.ones(1, dtype=torch.float32),
        situ_beta=None,
        clamped_relu2_limit=None,
        routing_weights_before_fc2=False,
        localized_weights=None,
    )
    args.update(overrides)
    return args


class TestLocalizedWeights:
    def test_routing_metadata_is_rejected_first(self, monkeypatch):
        """core.py's check of the SM100 op comes before every other localized check."""
        monkeypatch.setattr(
            core, "_flatten_localized_moe_args", lambda *_: ([torch.zeros(1)], [1], 1)
        )
        with pytest.raises(
            ValueError, match="localized_weights does not support routing_metadata"
        ):
            driver._check_localized(
                {"routing_metadata": object(), "workspace_buffer": object()},
                torch.zeros(1, dtype=torch.uint8),
            )


class TestTrtllmOutput:
    """``output`` of a finalized call, checked as core.py's SM100 op does."""

    def test_dtype(self):
        output = torch.zeros(_TOKENS, _HIDDEN, dtype=torch.float16)
        with pytest.raises(ValueError, match="Invalid dtype of output"):
            _trtllm_call(output=output)

    def test_rows(self):
        output = torch.zeros(_TOKENS + 1, _HIDDEN, dtype=torch.bfloat16)
        with pytest.raises(
            AssertionError,
            match=rf"output.shape\[0\]={_TOKENS + 1} must be equal to {_TOKENS}",
        ):
            _trtllm_call(output=output)

    def test_columns(self):
        output = torch.zeros(_TOKENS, _HIDDEN + 1, dtype=torch.bfloat16)
        with pytest.raises(
            AssertionError,
            match=rf"output.shape\[1\]={_HIDDEN + 1} must be less than or equal to "
            rf"{_HIDDEN}",
        ):
            _trtllm_call(output=output)

    def test_dtype_is_checked_before_rows(self):
        output = torch.zeros(_TOKENS + 1, _HIDDEN, dtype=torch.float16)
        with pytest.raises(ValueError, match="Invalid dtype of output"):
            _trtllm_call(output=output)


class TestTrtllmIgnoredActivationParameters:
    """Non-gated activations ignore gemm1_alpha, gemm1_beta and gemm1_clamp_limit."""

    @pytest.mark.parametrize(
        "activation", [ActivationType.Relu2, ActivationType.Identity]
    )
    @pytest.mark.parametrize("name", ["gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"])
    def test_not_rejected_as_unsupported(self, activation, name):
        # The call stops at the output check, past the check that rejects parameters.
        output = torch.zeros(_TOKENS, _HIDDEN, dtype=torch.float16)
        with pytest.raises(ValueError, match="Invalid dtype of output"):
            _trtllm_call(
                activation_type=int(activation),
                output=output,
                **{name: torch.ones(8, dtype=torch.float32)},
            )

    @pytest.mark.parametrize("name", ["gemm1_bias", "gemm2_bias"])
    def test_biases_are_unchanged(self, name):
        output = torch.zeros(_TOKENS, _HIDDEN, dtype=torch.float16)
        with pytest.raises(ValueError, match="Invalid dtype of output"):
            _trtllm_call(output=output, **{name: torch.ones(8, 256)})

    def test_other_unsupported_input_is_still_rejected(self):
        with pytest.raises(NotImplementedError, match="routing_metadata"):
            _trtllm_call(routing_metadata=object())


class TestCuteDslW4A4Checks:
    """W4A4 inputs, checked in SM100's order (TypeError, then the two ValueErrors)."""

    def _call(self, **overrides):
        return driver.cute_dsl_fp4_sm90_moe(
            _cute_dsl_args(**overrides), ActivationType.Swiglu, False
        )

    def test_packed_input(self):
        x = torch.zeros(_TOKENS, _HIDDEN, dtype=torch.bfloat16)
        with pytest.raises(
            TypeError, match="quant_mode='w4a4' requires packed uint8 input"
        ):
            self._call(x=x)

    def test_input_scale(self):
        with pytest.raises(ValueError, match="x_sf is required for block-scaled MoE"):
            self._call(x_sf=None)

    def test_fc2_input_scale(self):
        with pytest.raises(
            ValueError, match="fc2_input_scale is required when quant_mode='w4a4'"
        ):
            self._call(fc2_input_scale=None)

    def test_order(self):
        x = torch.zeros(_TOKENS, _HIDDEN, dtype=torch.bfloat16)
        with pytest.raises(TypeError):
            self._call(x=x, x_sf=None, fc2_input_scale=None)
        with pytest.raises(ValueError, match="x_sf is required"):
            self._call(x_sf=None, fc2_input_scale=None)

    @pytest.mark.parametrize(
        "per_token", [False, True], ids=["per-tensor", "per-token"]
    )
    def test_empty_fc2_input_scale(self, per_token):
        """An empty scale fails in ``reshape(1)``, as SM100's per-token quantizer's does
        (SM100's per-tensor path has no check of its own)."""
        pt = torch.ones(_TOKENS, dtype=torch.float32) if per_token else None
        with pytest.raises(
            RuntimeError, match=r"shape '\[1\]' is invalid for input of size 0"
        ):
            self._call(fc2_input_scale=torch.ones(0), per_token_scale=pt)

    @pytest.mark.parametrize(
        "scale",
        [1.0, torch.ones(1, dtype=torch.bfloat16), torch.ones(1, dtype=torch.float64)],
        ids=["float", "bf16", "fp64"],
    )
    def test_per_tensor_fc2_input_scale_type(self, scale):
        """Per tensor, SM100 reads a float32 pointer: no float, no other dtype."""
        with pytest.raises(TypeError, match="must be a float32 tensor"):
            self._call(fc2_input_scale=scale)

    def test_per_tensor_fc2_input_scale_device(self):
        with pytest.raises(ValueError, match="must be on the input device"):
            self._call(fc2_input_scale=torch.ones(1, device="meta"))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e4m3fn])
    def test_intermediate_dtype(self, dtype):
        with pytest.raises(
            ValueError,
            match="supports only torch.float16 and torch.bfloat16 intermediate dtypes",
        ):
            self._call(output_dtype=dtype)

    @pytest.mark.parametrize(
        "activation", [ActivationType.SwigluStep, ActivationType.Geglu]
    )
    def test_unsupported_activation_is_not_implemented(self, activation):
        with pytest.raises(NotImplementedError, match="SM90 FP4 MoE"):
            driver.cute_dsl_fp4_sm90_moe(_cute_dsl_args(), activation, False)

    def test_localized_weights_are_not_implemented(self):
        with pytest.raises(NotImplementedError, match="SM90 FP4 MoE"):
            self._call(localized_weights=[object()])


class TestCuteDslSm90Activation:
    """SM100's activation scalars as the SM90 epilogue's per-expert (x, y, z)."""

    def _run(self, activation, local=3, **overrides):
        a = _cute_dsl_args(**overrides)
        return driver._cute_dsl_sm90_activation(a, activation, local, a["x"].device)

    @pytest.mark.parametrize(
        "activation",
        [ActivationType.Swiglu, ActivationType.GegluTanh, ActivationType.Relu2],
    )
    def test_default_parameters_pass_through(self, activation):
        assert self._run(activation) == (activation, (None, None, None))

    @pytest.mark.parametrize("name", ["swiglu_alpha", "swiglu_beta", "swiglu_limit"])
    def test_non_default_swiglu_is_swiglu_bias(self, name):
        act, params = self._run(ActivationType.Swiglu, **{name: 2.0})
        assert act == ActivationType.SwigluBias
        a = _cute_dsl_args(**{name: 2.0})
        for got, key in zip(
            params, ("swiglu_alpha", "swiglu_beta", "swiglu_limit"), strict=True
        ):
            assert got.tolist() == [pytest.approx(a[key])] * 3

    @pytest.mark.parametrize("linear", [None, 25.0])
    def test_situ(self, linear):
        act, (x, y, z) = self._run(
            ActivationType.Swiglu, situ_beta=4.0, situ_linear_beta=linear
        )
        assert act == ActivationType.Situ and z is None
        assert x.tolist() == [4.0] * 3
        assert y.tolist() == [float("inf") if linear is None else linear] * 3

    def test_clamped_relu2_limit_per_expert(self):
        act, (x, y, z) = self._run(
            ActivationType.ClampedRelu2, clamped_relu2_limit=torch.tensor([6.0])
        )
        assert act == ActivationType.ClampedRelu2 and x is None and y is None
        assert z.tolist() == [6.0] * 3 and z.is_contiguous()


def _mxfp4_scales(weight):
    """A weight's E8M0 scales in the CuTe DSL MMA layout ``validate_w4a8_inputs`` takes."""
    experts, rows, cols = weight.shape[0], weight.shape[1], weight.shape[2] * 2
    m, k = (rows + 127) // 128, (cols + 127) // 128
    storage = torch.zeros(experts * m * k * 512, dtype=torch.uint8)
    shape = (32, 4, m, 4, k, experts)
    return storage.as_strided(shape, (16, 4, k * 512, 1, 512, m * k * 512))


def _cute_dsl_w4a8_args(**overrides):
    """``cute_dsl_fp4_sm90_moe``'s W4A8 arguments (CPU tensors)."""
    experts, hidden, inter = 2, _HIDDEN, 256
    w1 = torch.zeros(experts, 2 * inter, hidden // 2, dtype=torch.uint8)
    w2 = torch.zeros(experts, hidden, inter // 2, dtype=torch.uint8)
    args = _cute_dsl_args(
        x=torch.zeros(_TOKENS, hidden, dtype=torch.float8_e4m3fn),
        x_sf=torch.zeros(_TOKENS, hidden // 32, dtype=torch.uint8),
        quant_mode="w4a8",
        fc2_input_scale=None,
        token_final_scales=torch.ones(_TOKENS, _TOP_K, dtype=torch.float32),
        token_selected_experts=torch.zeros(_TOKENS, _TOP_K, dtype=torch.int32),
        w1_weight=w1,
        w1_weight_sf=_mxfp4_scales(w1),
        w2_weight=w2,
        w2_weight_sf=_mxfp4_scales(w2),
        num_experts=experts,
        num_local_experts=None,
        top_k=_TOP_K,
        use_fused_finalize=True,
    )
    args.update(overrides)
    return args


class TestCuteDslW4A8Checks:
    """W4A8's inputs, checked in SM100's order before anything launches."""

    def _call(self, swap_ab=False, **overrides):
        return driver.cute_dsl_fp4_sm90_moe(
            _cute_dsl_w4a8_args(**overrides), ActivationType.Swiglu, swap_ab
        )

    def test_localized_weights(self):
        with pytest.raises(NotImplementedError, match="fc2_split='k' only"):
            self._call(localized_weights=[object()], x_sf=None)

    def test_input_dtype(self):
        x = torch.zeros(_TOKENS, _HIDDEN, dtype=torch.bfloat16)
        with pytest.raises(TypeError, match="requires float8_e4m3fn input"):
            self._call(x=x, x_sf=None)

    def test_swap_ab_weight_dtype(self):
        w1 = torch.zeros(2, 512, _HIDDEN // 2, dtype=torch.float8_e4m3fn)
        with pytest.raises(TypeError, match="GEMM1 and GEMM2 weights"):
            self._call(swap_ab=True, w1_weight=w1)

    @pytest.mark.parametrize(
        "overrides, error, match",
        [
            ({"x_sf": None}, ValueError, "x_sf is required"),
            (
                {"fc2_input_scale": torch.ones(1)},
                ValueError,
                "fc2_input_scale must be None",
            ),
            (
                {"per_token_scale": torch.ones(_TOKENS)},
                ValueError,
                "per_token_scale is not supported",
            ),
            ({"output_dtype": torch.float16}, ValueError, "only torch.bfloat16"),
            ({"use_fused_finalize": False}, ValueError, "require fused finalize"),
            ({"situ_beta": 1.0}, ValueError, "requires swap_ab=True"),
            (
                {"x_sf": torch.zeros(_TOKENS, _HIDDEN // 16, dtype=torch.uint8)},
                ValueError,
                "x_sf must have shape",
            ),
            (
                {"token_final_scales": torch.ones(_TOKENS, _TOP_K).bfloat16()},
                TypeError,
                "token_final_scales",
            ),
            ({"tactic": (512, 8, 3)}, NotImplementedError, "with a tactic"),
            ({"num_local_experts": 3}, ValueError, "num_local_experts"),
            ({"top_k": _TOP_K + 1}, ValueError, r"\[num_tokens, top_k\]"),
        ],
    )
    def test_checks(self, overrides, error, match):
        with pytest.raises(error, match=match):
            self._call(**overrides)


class TestCutlassNumActiveTokens:
    """``cutlass_fp4_sm90_moe`` routes and finalizes every row, so a device token count is
    rejected up front (CPU tensors: the check precedes every other argument)."""

    def test_rejected(self):
        a = {"num_active_tokens": torch.ones(1, dtype=torch.int32)}
        with pytest.raises(NotImplementedError, match="num_active_tokens"):
            driver.cutlass_fp4_sm90_moe(a, None)

    def test_none_is_not_rejected(self):
        # Without a count the call proceeds to the next argument check (the missing key).
        with pytest.raises(KeyError, match="quant_scales"):
            driver.cutlass_fp4_sm90_moe({"num_active_tokens": None}, None)


_INTER, _EXPERTS = 256, 8
_LOG2E = 1.4426950408889634


def _w4a16_args(**overrides):
    """``cute_dsl_fp4_sm90_moe``'s arguments for ``quant_mode="w4a16"`` (CPU tensors): BF16 ``x``
    and no activation scales, up to the checks the CPU reaches (before the weight views)."""
    args = _cute_dsl_args(
        x=torch.zeros(_TOKENS, _HIDDEN, dtype=torch.bfloat16),
        x_sf=None,
        fc2_input_scale=None,
        quant_mode="w4a16",
        situ_linear_beta=None,
        token_selected_experts=torch.zeros(_TOKENS, _TOP_K, dtype=torch.int32),
        token_final_scales=torch.ones(_TOKENS, _TOP_K, dtype=torch.float32),
        w1_weight=torch.zeros(_EXPERTS, 2 * _INTER, _HIDDEN // 2, dtype=torch.uint8),
        w2_weight=torch.zeros(_EXPERTS, _HIDDEN, _INTER // 2, dtype=torch.uint8),
        moe_output=None,
        num_experts=_EXPERTS,
        num_local_experts=None,
        local_expert_offset=0,
        tactic=None,
        use_fused_finalize=True,
    )
    args.update(overrides)
    return args


class TestCuteDslW4A16Checks:
    """W4A16 inputs, checked in SM100's order and wording (``cute_dsl_fused_moe``'s)."""

    def _call(self, activation=ActivationType.Swiglu, **overrides):
        return driver.cute_dsl_fp4_sm90_moe(_w4a16_args(**overrides), activation, False)

    def test_localized_weights(self):
        with pytest.raises(
            NotImplementedError,
            match="locality-domain localization is implemented for the W4A4 path only",
        ):
            self._call(localized_weights=object())

    @pytest.mark.parametrize(
        "name,value",
        [
            ("x_sf", torch.zeros(_TOKENS, dtype=torch.uint8)),
            ("fc2_input_scale", torch.ones(1, dtype=torch.float32)),
            ("per_token_scale", torch.ones(_TOKENS, dtype=torch.float32)),
        ],
    )
    def test_activation_scales(self, name, value):
        with pytest.raises(
            ValueError,
            match="x_sf, fc2_input_scale, and per_token_scale must be None "
            "when quant_mode='w4a16'",
        ):
            self._call(**{name: value})

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_output_dtype(self, dtype):
        with pytest.raises(ValueError, match="W4A16 only supports BF16 output"):
            self._call(output_dtype=dtype)

    def test_fp16_input(self):
        with pytest.raises(TypeError, match="W4A16 requires x.dtype=torch.bfloat16"):
            self._call(x=torch.zeros(_TOKENS, _HIDDEN, dtype=torch.float16))

    def test_packed_input(self):
        with pytest.raises(TypeError, match="W4A16 requires x.dtype=torch.bfloat16"):
            self._call(x=torch.zeros(_TOKENS, _HIDDEN // 2, dtype=torch.uint8))

    def test_token_final_scales_dtype(self):
        with pytest.raises(
            TypeError, match="W4A16 requires token_final_scales.dtype=torch.float32"
        ):
            self._call(
                token_final_scales=torch.ones(_TOKENS, _TOP_K, dtype=torch.bfloat16)
            )

    def test_input_shape(self):
        with pytest.raises(ValueError, match="x must have shape"):
            self._call(x=torch.zeros(_TOKENS, _HIDDEN // 2, dtype=torch.bfloat16))

    def test_output_shape(self):
        with pytest.raises(ValueError, match="moe_output must have shape"):
            self._call(
                moe_output=torch.zeros(_TOKENS, _HIDDEN // 2, dtype=torch.bfloat16)
            )

    @pytest.mark.parametrize(
        "activation,rows",
        [
            (ActivationType.Swiglu, _INTER),
            (ActivationType.GegluTanh, _INTER),
            (ActivationType.Relu2, 2 * _INTER),
        ],
    )
    def test_gemm1_rows(self, activation, rows):
        """The last check the CPU reaches: GEMM1's rows follow the activation's gating."""
        w1 = torch.zeros(_EXPERTS, rows, _HIDDEN // 2, dtype=torch.uint8)
        with pytest.raises(ValueError, match="w1_weight dim 1 must be"):
            self._call(activation, w1_weight=w1)

    def test_order(self):
        """localization, scales, output dtype, ``x`` dtype, then the routing weights' dtype."""
        bad = dict(
            localized_weights=object(),
            x_sf=torch.zeros(1, dtype=torch.uint8),
            output_dtype=torch.float16,
            x=torch.zeros(_TOKENS, _HIDDEN, dtype=torch.float16),
            token_final_scales=torch.ones(_TOKENS, _TOP_K, dtype=torch.bfloat16),
        )
        for name, error in [
            ("localized_weights", NotImplementedError),
            ("x_sf", ValueError),
            ("output_dtype", ValueError),
            ("x", TypeError),
            ("token_final_scales", TypeError),
        ]:
            with pytest.raises(error):
                self._call(**bad)
            del bad[name]

    def test_clamped_relu2(self):
        """The hook's rejection, ahead of every check above (SM100's place and wording)."""
        with pytest.raises(
            ValueError,
            match="ActivationType.ClampedRelu2 is not supported when quant_mode='w4a16'",
        ):
            _check_clamped_relu2_supported(
                ActivationType.ClampedRelu2, "w4a16", torch.device("cpu")
            )

    def test_clamped_relu2_is_not_a_w4a16_activation(self):
        assert not driver.sm90_fp4_moe_supports(
            "cute_dsl",
            per_token=False,
            activation_type=int(ActivationType.ClampedRelu2),
            w4a16=True,
        )


class TestW4A16Constants:
    """``Sm90W4A16``: SM100's FP32 activation constants (host double) and flags."""

    def _epilogue(self, activation=ActivationType.Swiglu, **overrides):
        args = _w4a16_args(**overrides)
        return driver._w4a16_epilogue(activation, args)

    def test_swiglu_default(self):
        """The plain SwiGLU reads no constants."""
        act, w4a16 = self._epilogue()
        assert act == ActivationType.Swiglu and w4a16 == driver.Sm90W4A16(None, 0)

    @pytest.mark.parametrize(
        "name,value",
        [("swiglu_alpha", 1.702), ("swiglu_beta", 1.0), ("swiglu_limit", 7.0)],
    )
    def test_swiglu_parameters(self, name, value):
        act, w4a16 = self._epilogue(**{name: value})
        assert act == ActivationType.Swiglu
        assert w4a16.flags == driver.W4A16_FLAG_SWIGLU_PARAMS
        alpha = value if name == "swiglu_alpha" else DEFAULT_SWIGLU_ALPHA
        assert w4a16.consts[0] == -alpha * _LOG2E

    @pytest.mark.parametrize(
        "activation", [ActivationType.GegluTanh, ActivationType.Relu2]
    )
    def test_no_constants(self, activation):
        act, w4a16 = self._epilogue(activation, swiglu_alpha=1.702)
        assert act == activation
        assert w4a16 == driver.Sm90W4A16(None, 0)

    def test_situ(self):
        act, w4a16 = self._epilogue(situ_beta=4.0, swiglu_alpha=1.702)
        assert (
            act == ActivationType.Situ
        )  # SiTU is Swiglu with situ_beta; swiglu_* unread
        assert w4a16 == driver.Sm90W4A16((4.0, 1.0 / 4.0, 0.0, 0.0), 0)

    def test_situ_linear_beta(self):
        act, w4a16 = self._epilogue(situ_beta=4.0, situ_linear_beta=25.0)
        assert act == ActivationType.Situ
        assert w4a16 == driver.Sm90W4A16(
            (4.0, 1.0 / 4.0, 25.0, 1.0 / 25.0), driver.W4A16_FLAG_SITU_LINEAR_BETA
        )

    @pytest.mark.parametrize("use_fused_finalize", [False, True])
    def test_fused_finalize_flag(self, monkeypatch, use_fused_finalize):
        """``use_fused_finalize`` (SM100's default) sets flag bit 2 beside the activation's."""
        seen = {}
        monkeypatch.setattr(driver, "sm90_weight_view", lambda *_, **__: None)
        monkeypatch.setattr(driver, "sm90_fp4_moe", lambda *_, **kw: seen.update(kw))
        args = _w4a16_args(
            use_fused_finalize=use_fused_finalize,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            w1_weight_sf=None,
            w2_weight_sf=None,
            w1_alpha=None,
            w2_alpha=None,
        )
        driver._cute_dsl_w4a16_sm90_moe(args, ActivationType.Swiglu, False)
        fused = driver.W4A16_FLAG_FUSED_FINALIZE if use_fused_finalize else 0
        assert seen["w4a16"] == driver.Sm90W4A16(
            (4.0, 1.0 / 4.0, 25.0, 1.0 / 25.0),
            driver.W4A16_FLAG_SITU_LINEAR_BETA | fused,
        )

    def test_constants_tensor(self):
        t = driver._w4a16_consts_tensor((-_LOG2E, 0.0, 7.0, 0.0))
        assert t.device.type == "cpu" and t.dtype == torch.float32
        assert t.shape == (4,) and t.is_contiguous()
        assert t[0].item() == torch.tensor(-_LOG2E, dtype=torch.float32).item()

    @pytest.mark.parametrize(
        "activation,expected",
        [
            (ActivationType.Swiglu, True),
            (ActivationType.Situ, True),
            (ActivationType.GegluTanh, True),
            (ActivationType.Relu2, True),
            (ActivationType.ClampedRelu2, False),
            (ActivationType.Geglu, False),
        ],
    )
    def test_supports(self, activation, expected):
        # CuTe DSL NVFP4 x BF16 runs its activations; TRT-LLM MxE2m1 x BF16 runs SwiGLU only.
        want = {
            "trtllm": activation == ActivationType.Swiglu,
            "cutlass": False,
            "cute_dsl": expected,
        }
        for entry, ok in want.items():
            assert (
                driver.sm90_fp4_moe_supports(
                    entry, per_token=False, activation_type=int(activation), w4a16=True
                )
                is ok
            )


class TestMoeModuleOperandType:
    """NVFP4 x NVFP4 runs the FP16 wgmma (FP4 codes scaled to FP16 exactly); only W4A16 (BF16
    activations) builds the BF16 one."""

    @pytest.fixture
    def build(self, monkeypatch):
        from flashinfer.jit import fused_moe as jit_moe

        seen = {}

        def gen_jit_spec(name, sources, **kwargs):
            seen.update(name=name, flags=kwargs["extra_cuda_cflags"])
            return None

        monkeypatch.setattr(jit_moe, "gen_jit_spec", gen_jit_spec)

        def run(*args, **kwargs):
            seen.clear()
            jit_moe.gen_fp4_moe_sm90_module(*args, **kwargs)
            return seen["name"], seen["flags"]

        return run

    @pytest.mark.parametrize("exact", [False, True])
    def test_nvfp4_module_is_fp16(self, build, exact):
        name, flags = build(None, exact, int(ActivationType.Swiglu))
        assert name.endswith("_f16")
        assert "-DFP4_SM90_F16=1" in flags
        assert "-DFP4_SM90_W4A16=1" not in flags

    @pytest.mark.parametrize(
        "act",
        [
            ActivationType.Swiglu,
            ActivationType.Situ,
            ActivationType.GegluTanh,
            ActivationType.Relu2,
        ],
    )
    def test_w4a16_module_is_bf16(self, build, act):
        name, flags = build(None, False, int(act), w4a16=True)
        assert name.startswith("fp4_moe_sm90_w4a16_")
        assert "-DFP4_SM90_F16=0" in flags
        assert "-DFP4_SM90_W4A16=1" in flags

    def test_old_positional_f16_is_rejected(self, build):
        import inspect

        from flashinfer.jit import fused_moe as jit_moe

        gen = jit_moe.gen_fp4_moe_sm90_module
        params = inspect.signature(gen).parameters
        assert "f16" not in params
        act = int(ActivationType.Swiglu)
        # `w4a16`, `raw` and `q8` are keyword-only: the old positional `f16` / `w4a16`
        # arguments cannot silently select another module.
        with pytest.raises(TypeError):
            build(None, False, act, True)
        with pytest.raises(TypeError):
            build(None, False, act, f16=False)
        for kw in ("w4a16", "raw", "q8"):
            assert params[kw].kind is inspect.Parameter.KEYWORD_ONLY

    def test_driver_helper_w4a16_is_keyword_only(self):
        import inspect

        helper = driver.get_fp4_moe_sm90_module
        assert (
            inspect.signature(helper).parameters["w4a16"].kind
            is inspect.Parameter.KEYWORD_ONLY
        )
        # The helper's old fourth positional argument was `f16`: it must not select the
        # W4A16 module (a TypeError, before anything is built).
        with pytest.raises(TypeError):
            helper(None, False, int(ActivationType.Swiglu), True)

    def test_w4a16_takes_no_recipe_or_exact(self, build):
        act = int(ActivationType.Swiglu)
        with pytest.raises(ValueError):
            build(None, True, act, w4a16=True)
        with pytest.raises(ValueError):
            build(None, False, int(ActivationType.SwigluStep), w4a16=True)


class TestW4A8Supports:
    """``sm90_fp4_moe_supports(..., w4a8=True)``: MXFP4 x MXFP8 / FP8 per tensor on CUTLASS,
    TRT-LLM and CuTe DSL."""

    @pytest.mark.parametrize("activation", driver.SM90_FP4_ACTIVATIONS)
    def test_cutlass_runs_the_sm90_activations(self, activation):
        assert driver.sm90_fp4_moe_supports(
            "cutlass", per_token=False, activation_type=int(activation), w4a8=True
        )

    def test_cutlass_rejects_clamped_relu2(self):
        assert not driver.sm90_fp4_moe_supports(
            "cutlass",
            per_token=False,
            activation_type=int(ActivationType.ClampedRelu2),
            w4a8=True,
        )

    @pytest.mark.parametrize("activation", driver._ENTRY_ACTIVATIONS["trtllm"])
    def test_trtllm_runs_its_activations_but_swiglu_step(self, activation):
        assert driver.sm90_fp4_moe_supports(
            "trtllm", per_token=False, activation_type=int(activation), w4a8=True
        ) == (activation != ActivationType.SwigluStep)

    @pytest.mark.parametrize("activation", driver._ENTRY_ACTIVATIONS["cute_dsl"])
    def test_cute_dsl_runs_its_activations(self, activation):
        assert driver.sm90_fp4_moe_supports(
            "cute_dsl", per_token=False, activation_type=int(activation), w4a8=True
        )

    @pytest.mark.parametrize("entry", ["cutlass", "trtllm", "cute_dsl"])
    def test_w4a8_is_not_per_token(self, entry):
        assert not driver.sm90_fp4_moe_supports(
            entry,
            per_token=True,
            activation_type=int(ActivationType.Swiglu),
            w4a8=True,
        )


class _Args(dict):
    """The arguments of a gate body, the unset ones None."""

    def __missing__(self, key):
        return None


class TestSm90DispatchByWeightFormat:
    """On SM90 the SM100 weights run ``sm90.driver``; the packed weights of ``prepare_sm80_*``
    (uint8 bytes in the block-scale slots) raise: they run the SM80 kernels below SM90 only."""

    _E, _TOKENS_N = 8, 4

    @staticmethod
    def _scales(packed):
        if packed:  # the per-expert bytes of prepare_sm80_*: Relu2, _HIDDEN by _HIDDEN
            size = w4a16_moe_sm80._w4a16_sm80_geometry(_HIDDEN, _HIDDEN, False)[3]
            return torch.zeros(8, size, dtype=torch.uint8), torch.zeros(
                8, size, dtype=torch.uint8
            )
        return torch.zeros(8, 4, 16, dtype=torch.float8_e4m3fn), torch.zeros(
            8, 4, 16, dtype=torch.float8_e4m3fn
        )

    @staticmethod
    def _targets(monkeypatch):
        seen = []
        monkeypatch.setattr(
            w4a16_moe_sm80, "get_compute_capability", lambda _device: (9, 0)
        )
        monkeypatch.setattr(w4a16_moe_sm80, "_check_sm80_device", lambda *_: None)
        monkeypatch.setattr(
            w4a16_moe_sm80,
            "_trtllm_routing_sm80",
            lambda logits, *_: (
                torch.zeros(logits.shape[0], 2, dtype=torch.int32),
                torch.ones(logits.shape[0], 2, dtype=torch.bfloat16),
            ),
        )
        monkeypatch.setattr(
            driver,
            "trtllm_fp4_sm90_moe",
            lambda *_, **__: seen.append("sm90") or ["sm90"],
        )
        monkeypatch.setattr(
            w4a16_moe_sm80,
            "_trtllm_fp4_sm80_moe",
            lambda *_, **__: seen.append("sm80") or ["sm80"],
        )
        return seen

    def _routed_args(self, packed):
        s1, s2 = self._scales(packed)
        return _Args(
            _nfse=0,
            activation_type=int(ActivationType.Relu2),
            hidden_states=torch.zeros(self._TOKENS_N, _HIDDEN // 2, dtype=torch.uint8),
            num_experts=self._E,
            top_k=2,
            topk_ids_tensor=torch.zeros(self._TOKENS_N, 2, dtype=torch.int32),
            topk_weights=torch.ones(self._TOKENS_N, 2, dtype=torch.bfloat16),
            intermediate_size=_HIDDEN,
            gemm1_weights_scale=s1,
            gemm2_weights_scale=s2,
        )

    def _flat_args(self, packed):
        s1, s2 = self._scales(packed)
        return _Args(
            _nfse=0,
            activation_type=int(ActivationType.Relu2),
            hidden_states=torch.zeros(self._TOKENS_N, _HIDDEN // 2, dtype=torch.uint8),
            local_expert_offset=0,
            local_num_experts=self._E,
            num_experts=self._E,
            routing_logits=torch.zeros(self._TOKENS_N, self._E),
            top_k=2,
            do_finalize=True,
            intermediate_size=_HIDDEN,
            gemm1_weights_scale=s1,
            gemm2_weights_scale=s2,
        )

    def test_routed(self, monkeypatch):
        seen = self._targets(monkeypatch)
        w4a16_moe_sm80._trtllm_fp4_block_scale_routed_sm80(self._routed_args(False))
        assert seen == ["sm90"]

    def test_flat(self, monkeypatch):
        seen = self._targets(monkeypatch)
        w4a16_moe_sm80._trtllm_fp4_block_scale_sm80(self._flat_args(False))
        assert seen == ["sm90"]

    def test_routed_packed_is_rejected(self, monkeypatch):
        seen = self._targets(monkeypatch)
        with pytest.raises(NotImplementedError, match="SM80 to SM89 only"):
            w4a16_moe_sm80._trtllm_fp4_block_scale_routed_sm80(self._routed_args(True))
        assert seen == []

    def test_flat_packed_is_rejected(self, monkeypatch):
        seen = self._targets(monkeypatch)
        with pytest.raises(NotImplementedError, match="SM80 to SM89 only"):
            w4a16_moe_sm80._trtllm_fp4_block_scale_sm80(self._flat_args(True))
        assert seen == []

    @pytest.mark.parametrize("flat", [False, True])
    def test_native_mxfp4_uint8_scales(self, monkeypatch, flat):
        """MXFP4's E8M0 weight scales are 2-D uint8 too: they reach the SM90 driver."""
        seen = self._targets(monkeypatch)
        args = (self._flat_args if flat else self._routed_args)(False)
        args.update(
            hidden_states=torch.zeros(
                self._TOKENS_N, _HIDDEN, dtype=torch.float8_e4m3fn
            ),
            gemm1_weights_scale=torch.zeros(8, 128 * 4, dtype=torch.uint8),
            gemm2_weights_scale=torch.zeros(8, 128 * 4, dtype=torch.uint8),
        )
        if flat:
            w4a16_moe_sm80._trtllm_fp4_block_scale_sm80(args)
        else:
            w4a16_moe_sm80._trtllm_fp4_block_scale_routed_sm80(args)
        assert seen == ["sm90"]

    def test_packed_of_the_valid_sizes_is_rejected(self, monkeypatch):
        """With valid sizes the packed weights are unpadded: sized by those."""
        seen = self._targets(monkeypatch)
        args = self._routed_args(True)
        args.update(
            hidden_states=torch.zeros(self._TOKENS_N, 2 * _HIDDEN, dtype=torch.uint8),
            intermediate_size=2 * _HIDDEN,
            valid_hidden_size=_HIDDEN,
            valid_intermediate_size=_HIDDEN,
        )
        with pytest.raises(NotImplementedError, match="SM80 to SM89 only"):
            w4a16_moe_sm80._trtllm_fp4_block_scale_routed_sm80(args)
        assert seen == []

    def test_cutlass_weight_format(self):
        f32 = torch.zeros(8, dtype=torch.float32)
        native = torch.zeros(8, 128, 4, dtype=torch.int32)
        packed = torch.zeros(8, 4096, dtype=torch.uint8)
        native_w4a4 = [f32, native, f32, f32, native, f32]
        assert w4a16_moe_sm80._sm90_native_weights(*native_w4a4)
        assert not w4a16_moe_sm80._sm90_native_weights(
            f32, packed, f32, f32, packed, f32
        )
        assert not w4a16_moe_sm80._sm90_native_weights(packed, f32, packed, f32)
        assert w4a16_moe_sm80._sm90_native_weights()
        with pytest.raises(NotImplementedError, match="SM80 to SM89 only"):
            w4a16_moe_sm80._reject_packed_on_sm90(packed, f32, packed, f32)
        w4a16_moe_sm80._reject_packed_on_sm90(*native_w4a4)


class TestSm90Nvfp44Over6Validation:
    """The recipe check of the flat FP4 MoE APIs: SM8x and SM90 quantize BF16 hidden states
    per token, SM100+ does not."""

    @staticmethod
    def _code(monkeypatch, arch, hidden_dtype=torch.bfloat16, per_token=True):
        monkeypatch.setattr(core, "get_compute_capability", lambda _device: arch)
        return core._trtllm_fp4_nvfp4_4over6_code(
            core.NVFP44Over6Config(),
            torch.ones(4) if per_token else None,
            torch.zeros(4, _HIDDEN, dtype=hidden_dtype),
        )

    def test_sm100_bf16_is_rejected(self, monkeypatch):
        with pytest.raises(ValueError, match="nvfp4_4over6 requires per_token_scale"):
            self._code(monkeypatch, (10, 0))

    def test_sm90_bf16(self, monkeypatch):
        assert self._code(monkeypatch, (9, 0)) != 0

    def test_sm90_uint8(self, monkeypatch):
        assert self._code(monkeypatch, (9, 0), hidden_dtype=torch.uint8) != 0

    def test_sm8x_bf16(self, monkeypatch):
        assert self._code(monkeypatch, (8, 0)) != 0

    def test_sm90_without_per_token_scale_is_rejected(self, monkeypatch):
        with pytest.raises(ValueError, match="nvfp4_4over6 requires per_token_scale"):
            self._code(monkeypatch, (9, 0), per_token=False)

    @pytest.mark.parametrize("recipe", [core.NVFP44Over6Config(), None])
    def test_uint8_meta_hidden_states_skip_the_capability_lookup(self, recipe):
        """The routing-tile query takes meta tensors: a uint8 one needs no device capability."""
        hidden = torch.empty(4, _HIDDEN, dtype=torch.uint8, device="meta")
        core._trtllm_fp4_nvfp4_4over6_code(recipe, torch.ones(4), hidden)


class TestSm90CuteDslFlatDispatch:
    """``cute_dsl_fused_moe``'s SM8x body on SM90: the SM100 weights run ``sm90.driver``, the
    packed weights of ``prepare_sm80_*`` raise."""

    _E = 8

    @staticmethod
    def _targets(monkeypatch):
        seen = []
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
        # the CPU operands stand for SM90 ones
        monkeypatch.setattr(
            w4a16_moe_sm80, "get_compute_capability", lambda _device: (9, 0)
        )
        monkeypatch.setattr(
            driver,
            "cute_dsl_fp4_sm90_moe",
            lambda *_, **__: seen.append("sm90") or "sm90",
        )
        monkeypatch.setattr(
            w4a16_moe_sm80,
            "_sm80_moe",
            lambda *_, **__: seen.append("sm80") or "sm80",
        )
        return seen

    # The weights of _args: Relu2 (not gated), K = _HIDDEN and intermediate size 128.
    _PACKED_BYTES = (9216, 9216)  # _w4a16_sm80_geometry(128, 128, False)[3], twice
    _NATIVE_BYTES = (128 * 8, 128 * 8)  # pad128(rows) * pad4(K / 16)

    def _args(self, packed, flat=False, **overrides):
        """``packed``: prepare_sm80_* bytes; else the SM100 weights, ``flat`` their uint8 bytes."""
        if packed or flat:
            sizes = self._PACKED_BYTES if packed else self._NATIVE_BYTES
            w1_sf = torch.zeros(self._E, sizes[0], dtype=torch.uint8)
            w2_sf = torch.zeros(self._E, sizes[1], dtype=torch.uint8)
        else:
            w1_sf = torch.zeros(self._E, 4, 16, dtype=torch.float8_e4m3fn)
            w2_sf = torch.zeros(self._E, 4, 16, dtype=torch.float8_e4m3fn)
        args = _Args(
            activation_type=int(ActivationType.Relu2),
            local_expert_offset=0,
            num_experts=self._E,
            output_dtype=torch.bfloat16,
            quant_mode="w4a16",
            routing_weights_before_fc2=False,
            swap_ab=False,
            swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
            swiglu_beta=DEFAULT_SWIGLU_BETA,
            swiglu_limit=DEFAULT_SWIGLU_LIMIT,
            token_final_scales=torch.ones(_TOKENS, _TOP_K),
            token_selected_experts=torch.zeros(_TOKENS, _TOP_K, dtype=torch.int32),
            top_k=_TOP_K,
            w1_weight_sf=w1_sf,
            w2_weight=torch.zeros(self._E, _HIDDEN, 64, dtype=torch.uint8),
            w2_weight_sf=w2_sf,
            x=torch.zeros(_TOKENS, _HIDDEN, dtype=torch.bfloat16),
        )
        args.update(overrides)
        return args

    @staticmethod
    def _run(args):
        from flashinfer.fused_moe.w4a16_moe_sm80 import (
            sm8x_cute_dsl_fused_moe_nvfp4,
        )

        return sm8x_cute_dsl_fused_moe_nvfp4(args)

    def test_weight_format(self, monkeypatch):
        seen = self._targets(monkeypatch)
        self._run(self._args(False))
        assert seen == ["sm90"]

    def test_packed_is_rejected(self, monkeypatch):
        seen = self._targets(monkeypatch)
        with pytest.raises(NotImplementedError, match="SM80 to SM89 only"):
            self._run(self._args(True))
        assert seen == []

    def test_native_flat_uint8_scales(self, monkeypatch):
        """Flat uint8 scale bytes of the SM100 weights are 2D uint8 too, but not the packed ones."""
        assert (
            w4a16_moe_sm80._w4a16_sm80_geometry(128, 128, False)[3]
            == (self._PACKED_BYTES[0])
        )
        seen = self._targets(monkeypatch)
        self._run(self._args(False, flat=True))
        assert seen == ["sm90"]

    def test_packed_and_native_bytes_differ(self):
        """The per-expert bytes tell the two 2D uint8 formats apart for every shape."""

        def native(rows, k):
            return -(-rows // 128) * 128 * (-(-(k // 16) // 4) * 4)

        geometry = w4a16_moe_sm80._w4a16_sm80_geometry
        for gated in (False, True):
            for inter in range(16, 2049, 16):
                for hidden in range(16, 2049, 16):
                    rows1 = inter * (2 if gated else 1)
                    assert geometry(rows1, hidden, gated)[3] != native(rows1, hidden)
                    assert geometry(hidden, inter, False)[3] != native(hidden, inter)

    def test_sm80_tactic_on_native_is_rejected(self, monkeypatch):
        from flashinfer.fused_moe.prepare import W4A16_SM80_TACTICS

        seen = self._targets(monkeypatch)
        with pytest.raises(ValueError, match="takes an SM90 tactic"):
            self._run(self._args(False, tactic=W4A16_SM80_TACTICS[3]))
        assert seen == []

    @pytest.mark.parametrize("tactic", [(128, 8, 0), None])
    def test_tactic_of_the_weight_format(self, monkeypatch, tactic):
        seen = self._targets(monkeypatch)
        self._run(self._args(False, tactic=tactic))
        assert seen == ["sm90"]

    def test_wrapper_tactics_on_sm90_are_the_sm90_ones(self, monkeypatch):
        """``get_valid_tactics`` has no weights: on SM90 it lists ``SM90_FP4_TACTICS``."""
        from types import SimpleNamespace

        from flashinfer.fused_moe.cute_dsl.fused_moe import CuteDslMoEWrapper
        from flashinfer.fused_moe.sm90.driver import SM90_FP4_TACTICS

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
        wrapper = SimpleNamespace(
            device="cuda", quant_mode="w4a16", routing_weights_before_fc2=False
        )
        assert CuteDslMoEWrapper.get_valid_tactics(wrapper) == list(SM90_FP4_TACTICS)

    @pytest.mark.parametrize(
        "tactic, valid",
        [
            ((256, 24, 7), True),
            ((256, 24, 5), False),  # tuned before the stage table changed
            ([256, 24, 7], True),  # a JSON cache returns lists
            ([256, 24, 5], False),
            (-1, True),
            # an explicit pair is not a cache entry
            (((256, 8, 4), (256, 16, 0)), True),
            ([256, "x", 7], False),  # malformed entry
        ],
    )
    def test_cached_tactic_revalidation(self, tactic, valid):
        """A cache entry outside the built shapes is a miss, not an execute-time error.

        JSON cache files give lists, the in-memory cache tuples; both must validate alike.
        """
        from types import SimpleNamespace

        runner = SimpleNamespace(_module_tactics=lambda: ((256, 24, 7), (128, 8, 10)))
        assert driver.Sm90Fp4MoeRunner.validate_tactic(runner, [], tactic) is valid

    def test_native_swap_ab(self, monkeypatch):
        from flashinfer.fused_moe import prepare

        seen = self._targets(monkeypatch)
        monkeypatch.setattr(prepare, "get_compute_capability", lambda _device: (9, 0))
        self._run(self._args(False, swap_ab=True))
        assert seen == ["sm90"]

    def test_clamped_relu2(self, monkeypatch):
        """W4A16 ClampedRelu2 is rejected where ``sm90.driver`` runs."""
        seen = self._targets(monkeypatch)
        args = self._args(
            False,
            activation_type=int(ActivationType.ClampedRelu2),
            clamped_relu2_limit=torch.ones(1, dtype=torch.float32),
        )
        with pytest.raises(ValueError, match="not supported when quant_mode"):
            self._run(args)
        assert seen == []


class TestSM80Configs:
    """The SM80 configs are supported on SM80 to SM89 (the packed weights of ``prepare_sm80_*``);
    SM90 runs the SM100 weights on ``flashinfer.fused_moe.sm90`` instead."""

    @pytest.mark.parametrize("arch", [80, 86, 87, 89])
    @pytest.mark.parametrize(
        "name", ["SM80Nvfp4Bf16Config", "SM80Nvfp4Config", "SM80Mxfp4Config"]
    )
    def test_supported(self, name, arch):
        from flashinfer.fused_moe import api

        assert getattr(api, name).supported(arch)

    @pytest.mark.parametrize("arch", [75, 90, 100, 103, 120])
    def test_unsupported(self, arch):
        from flashinfer.fused_moe import api

        assert not api.SM80Nvfp4Bf16Config.supported(arch)

    def test_mxfp4_on_sm90(self):
        from flashinfer.fused_moe import api

        assert api.SM80Mxfp4Config.supported(90)
        assert not api.SM80Nvfp4Config.supported(90)


class TestSm90Mxfp4Runner:
    """``SM80Mxfp4Runner`` on SM90: MXFP4 x MXFP4 only, and SM90's (x, y, z) activation
    parameters from the (alpha, beta, limit) slots."""

    @staticmethod
    def _runner(activation, activation_fmt=None):
        from flashinfer.fused_moe import runners
        from flashinfer.fused_moe.api import QuantFormat

        r = runners.SM80Mxfp4Runner.__new__(runners.SM80Mxfp4Runner)
        fmt = activation_fmt or QuantFormat.MXFP4
        r.config = SimpleNamespace(
            activation=activation,
            routing=SimpleNamespace(num_experts=3),
            quant=SimpleNamespace(
                activation=fmt,
                weight=QuantFormat.MXFP4,
                swizzled_scale_factors=None,
                nvfp4_4over6=None,
                per_token_scale=False,
            ),
            experts=SimpleNamespace(
                local_expert_offset=0,
                local_num_experts=None,
                num_fused_shared_experts=0,
            ),
            finalize=SimpleNamespace(do_finalize=True),
        )
        r.device, r._typed = torch.device("cpu"), {}
        r._mx4 = fmt is QuantFormat.MXFP4
        return r

    @pytest.mark.parametrize("fmt", ["MXFP8", "BF16"])
    def test_other_pairs_are_rejected(self, monkeypatch, fmt):
        from flashinfer.fused_moe import runners
        from flashinfer.fused_moe.api import SwiGLU
        from flashinfer.fused_moe.api import QuantFormat

        monkeypatch.setattr(runners.MoERunner, "_check_support", lambda _self: None)
        monkeypatch.setattr(runners, "get_compute_capability", lambda _d: (9, 0))
        with pytest.raises(NotImplementedError, match="only MXFP4 x MXFP4 on SM90"):
            self._runner(SwiGLU(), getattr(QuantFormat, fmt))._check_support()
        self._runner(SwiGLU())._check_support()

    def test_default_swiglu_takes_no_parameters(self):
        from flashinfer.fused_moe.api import SwiGLU

        code, params = self._runner(SwiGLU())._sm90_activation((None, None, None))
        assert code == int(ActivationType.Swiglu) and params == (None, None, None)

    def test_view_limit_runs_swiglu_bias(self):
        from flashinfer.fused_moe.api import SwiGLU

        limit = torch.tensor([1.0, 2.0, 3.0])
        code, (x, y, z) = self._runner(SwiGLU())._sm90_activation((None, None, limit))
        assert code == int(ActivationType.SwigluBias)
        assert x.tolist() == [1.0] * 3 and y.tolist() == [0.0] * 3
        assert z.tolist() == limit.tolist()

    def test_situ_without_linear_scale(self):
        from flashinfer.fused_moe.api import SiTU

        act = SiTU(gate_scale=4.0, linear_scale=None)
        code, (x, y, _) = self._runner(act)._sm90_activation((None, None, None))
        assert code == int(ActivationType.Situ)
        assert x.tolist() == [4.0] * 3 and y.tolist() == [float("inf")] * 3

    def test_geglu_parameters_are_rejected(self):
        from flashinfer.fused_moe.api import GeGLU

        with pytest.raises(NotImplementedError, match="no per-expert parameters"):
            self._runner(GeGLU())._sm90_activation((torch.ones(3), None, None))


class TestLoraActivationDtype:
    """gemm1_lora_delta's activation output is checked against the module's operand type: FP16
    from the FP16 module's per-tensor run, BF16 for per-token and for W4A16."""

    @pytest.mark.parametrize(
        ("per_token", "w4a16", "dtype"),
        [
            (False, None, torch.float16),
            (True, None, torch.bfloat16),
            (False, object(), torch.bfloat16),
            (True, object(), torch.bfloat16),
        ],
    )
    def test_dtype(self, per_token, w4a16, dtype):
        from flashinfer.fused_moe.sm90.driver import _lora_act_dtype

        assert _lora_act_dtype(per_token, w4a16) == dtype

    def test_matches_the_kernels_check(self):
        import pathlib

        import flashinfer

        src = (
            pathlib.Path(flashinfer.__file__).parent
            / "data"
            / "csrc"
            / "fp4_moe_sm90.cu"
        )
        if not src.exists():
            src = pathlib.Path(__file__).parents[2] / "csrc" / "fp4_moe_sm90.cu"
        assert (
            "CHECK_INPUT_AND_TYPE(o, kModuleF16 && (!per_token || kModuleW4a16) ? dl_float16 : dl_bfloat16);"
            in src.read_text()
        )


class TestSm90MmFp4SkipCheck:
    """``mm_fp4(skip_check=True)`` on SM90 bypasses the requirement checks; operands the
    wgmma GEMM would misread must still raise."""

    @staticmethod
    def _call(monkeypatch, backend, use_8x4_sf_layout):
        monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _d: (9, 0))
        # "auto" picks its names by the capability the decorator reads
        monkeypatch.setattr(utils, "get_compute_capability", lambda _d: (9, 0))
        monkeypatch.setattr(gemm_base, "_get_stream_cache_buf", lambda *_: None)
        monkeypatch.setattr(sm90_fp4_dense, "sm90_mm_fp4", lambda *_, **__: "sm90")
        a = torch.zeros(_TOKENS, 64, dtype=torch.uint8)
        b = torch.zeros(64, 128, dtype=torch.uint8)
        scales = torch.zeros(128 * 8, dtype=torch.float8_e4m3fn)
        return gemm_base.mm_fp4(
            a,
            b,
            scales,
            scales,
            use_8x4_sf_layout=use_8x4_sf_layout,
            backend=backend,
            skip_check=True,
        )

    @pytest.mark.parametrize(
        "backend, use_8x4_sf_layout",
        [
            ("auto", False),
            ("cudnn", False),
            ("cutlass", False),
            ("cute-dsl", False),
            ("trtllm", False),
            ("trtllm", True),
        ],
    )
    def test_served_names_reach_the_wgmma_gemm(
        self, monkeypatch, backend, use_8x4_sf_layout
    ):
        assert self._call(monkeypatch, backend, use_8x4_sf_layout) == "sm90"

    @pytest.mark.parametrize(
        "backend, use_8x4_sf_layout",
        [("b12x", False), ("cute-dsl", True)],
    )
    def test_misread_operands_raise(self, monkeypatch, backend, use_8x4_sf_layout):
        with pytest.raises(ValueError, match="mm_fp4 on SM90"):
            self._call(monkeypatch, backend, use_8x4_sf_layout)


def test_split_alpha1():
    """alpha1 [E, 2] is the linear (up) half's column then the gate's, gated only."""
    pairs = torch.arange(8.0).view(4, 2)
    gate, up = driver._split_alpha1(pairs, 4, True)
    assert torch.equal(gate, pairs[:, 1]) and torch.equal(up, pairs[:, 0])
    flat = torch.ones(4)
    same, none = driver._split_alpha1(flat, 4, False)
    assert same is flat and none is None
    with pytest.raises(ValueError, match="takes a gated activation"):
        driver._split_alpha1(pairs, 4, False)
