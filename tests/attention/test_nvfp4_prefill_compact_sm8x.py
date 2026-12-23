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

import math

import pytest
import torch

import flashinfer

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="SM8x GPU is required",
)


def _bits_eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    view_dt = torch.uint32 if a.element_size() == 4 else torch.uint16
    return bool(torch.equal(a.contiguous().view(view_dt), b.contiguous().view(view_dt)))


def _assert_out_and_lse_bitwise_equal(
    out_ref: torch.Tensor,
    out_cand: torch.Tensor,
    lse_ref: torch.Tensor,
    lse_cand: torch.Tensor,
    allow_nan: bool = False,
) -> None:
    if not allow_nan:
        assert torch.isfinite(out_ref).all()
        assert torch.isfinite(out_cand).all()
        assert torch.isfinite(lse_ref).all()
        assert torch.isfinite(lse_cand).all()
    assert _bits_eq(out_ref, out_cand), (
        f"output mismatch: max_abs={(out_ref.float() - out_cand.float()).abs().max().item()}"
    )
    assert _bits_eq(lse_ref, lse_cand), (
        f"lse mismatch: max_abs={(lse_ref - lse_cand).abs().max().item()}"
    )


def _make_misaligned_view(tensor: torch.Tensor, byte_offset: int = 8) -> torch.Tensor:
    n = tensor.numel()
    raw = torch.empty(n + byte_offset + 16, device=tensor.device, dtype=torch.uint8)
    view = raw[byte_offset : byte_offset + n].view(tensor.shape)
    view.copy_(tensor)
    assert view.data_ptr() % 16 == byte_offset % 16
    return view


def _make_pitched_view(tensor: torch.Tensor, extra_bytes: int) -> torch.Tensor:
    shape = tensor.shape
    raw = torch.zeros(
        (*shape[:-1], shape[-1] + extra_bytes),
        device=tensor.device,
        dtype=torch.uint8,
    )
    raw[..., : shape[-1]].copy_(tensor)
    view = raw[..., : shape[-1]]
    assert view.stride(-2) % 16 == (shape[-1] + extra_bytes) % 16
    return view


def _gen_e4m3_sf(shape, device: torch.device, mode: str, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    if mode == "full_e4m3":
        vals = torch.tensor(
            [i for i in range(256) if i not in (0x7F, 0xFF)],
            device=device,
            dtype=torch.uint8,
        )
        idx = torch.randint(0, vals.numel(), shape, device=device, generator=gen)
        sf = vals[idx]
        # Ensure 0x00 and subnormals appear when the tensor is large enough.
        if sf.numel() >= 8:
            flat = sf.reshape(-1)
            flat[:8] = torch.tensor(
                [0x00, 0x01, 0x02, 0x07, 0x80, 0x81, 0x7E, 0xFE],
                device=device,
                dtype=torch.uint8,
            )
        return sf
    if mode == "with_nan":
        sf = torch.randint(
            0x28, 0x49, shape, device=device, dtype=torch.uint8, generator=gen
        )
        flat = sf.reshape(-1)
        if flat.numel() >= 4:
            flat[0] = 0x7F
            flat[1] = 0xFF
            flat[2] = 0x00
            flat[3] = 0x01
        return sf
    raise ValueError(f"Unknown sf mode: {mode}")


@pytest.mark.parametrize(
    "head_dim,q_dtype,num_qo_heads",
    [(128, torch.bfloat16, 32), (128, torch.float16, 32), (256, torch.bfloat16, 16)],
)
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sf_mode", ["full_e4m3", "with_nan"])
def test_single_nvfp4_compact_vs_fallback(
    head_dim: int,
    q_dtype: torch.dtype,
    num_qo_heads: int,
    kv_layout: str,
    causal: bool,
    sf_mode: str,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(11)
    qo_len, kv_len, num_kv_heads = 137, 438, 2
    q = (
        torch.randn(
            (qo_len, num_qo_heads, head_dim),
            device=device,
            dtype=q_dtype,
            generator=gen,
        )
        * 0.2
    )
    kv_shape = (
        (kv_len, num_kv_heads, head_dim // 2)
        if kv_layout == "NHD"
        else (num_kv_heads, kv_len, head_dim // 2)
    )
    sf_shape = (
        (kv_len, num_kv_heads, head_dim // 16)
        if kv_layout == "NHD"
        else (num_kv_heads, kv_len, head_dim // 16)
    )
    k = torch.randint(0, 256, kv_shape, device=device, dtype=torch.uint8, generator=gen)
    v = torch.randint(0, 256, kv_shape, device=device, dtype=torch.uint8, generator=gen)
    k_sf = _gen_e4m3_sf(sf_shape, device, sf_mode, 12)
    v_sf = _gen_e4m3_sf(sf_shape, device, sf_mode, 13)

    # Aligned inputs use compact 128b SMEM; +8B base views force the padded 8B fallback.
    # This checks same-chunk kernel computation bitwise; split-KV merge coverage lives in
    # test_paged_nvfp4_split_kv_compact_vs_fallback.
    out_compact, lse_compact = flashinfer.single_prefill_with_kv_cache(
        q,
        k,
        v,
        causal=causal,
        kv_layout=kv_layout,
        backend="fa2",
        return_lse=True,
        kv_cache_sf=(k_sf, v_sf),
    )
    out_fb_k, lse_fb_k = flashinfer.single_prefill_with_kv_cache(
        q,
        _make_misaligned_view(k, 8),
        v,
        causal=causal,
        kv_layout=kv_layout,
        backend="fa2",
        return_lse=True,
        kv_cache_sf=(k_sf, v_sf),
    )
    out_fb_v, lse_fb_v = flashinfer.single_prefill_with_kv_cache(
        q,
        k,
        _make_misaligned_view(v, 8),
        causal=causal,
        kv_layout=kv_layout,
        backend="fa2",
        return_lse=True,
        kv_cache_sf=(k_sf, v_sf),
    )
    allow_nan = sf_mode == "with_nan"
    _assert_out_and_lse_bitwise_equal(
        out_fb_k, out_compact, lse_fb_k, lse_compact, allow_nan=allow_nan
    )
    _assert_out_and_lse_bitwise_equal(
        out_fb_v, out_compact, lse_fb_v, lse_compact, allow_nan=allow_nan
    )


@pytest.mark.parametrize(
    "head_dim,q_dtype,num_qo_heads",
    [(128, torch.bfloat16, 32), (128, torch.float16, 32), (256, torch.bfloat16, 16)],
)
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sf_mode", ["full_e4m3", "with_nan"])
def test_ragged_nvfp4_compact_vs_fallback(
    head_dim: int,
    q_dtype: torch.dtype,
    num_qo_heads: int,
    kv_layout: str,
    causal: bool,
    sf_mode: str,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(21)
    num_kv_heads = 2
    qo_lens = [137, 255]
    kv_lens = [437, 755]
    total_q, total_kv = sum(qo_lens), sum(kv_lens)
    qo_indptr = torch.tensor([0, qo_lens[0], total_q], device=device, dtype=torch.int32)
    kv_indptr = torch.tensor(
        [0, kv_lens[0], total_kv], device=device, dtype=torch.int32
    )

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws, kv_layout, backend="fa2"
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=causal,
        q_data_type=q_dtype,
        kv_data_type=torch.uint8,
    )
    q = (
        torch.randn(
            (total_q, num_qo_heads, head_dim),
            device=device,
            dtype=q_dtype,
            generator=gen,
        )
        * 0.2
    )
    kv_shape = (
        (total_kv, num_kv_heads, head_dim // 2)
        if kv_layout == "NHD"
        else (num_kv_heads, total_kv, head_dim // 2)
    )
    sf_shape = (
        (total_kv, num_kv_heads, head_dim // 16)
        if kv_layout == "NHD"
        else (num_kv_heads, total_kv, head_dim // 16)
    )
    k = torch.randint(0, 256, kv_shape, device=device, dtype=torch.uint8, generator=gen)
    v = torch.randint(0, 256, kv_shape, device=device, dtype=torch.uint8, generator=gen)
    k_sf = _gen_e4m3_sf(sf_shape, device, sf_mode, 22)
    v_sf = _gen_e4m3_sf(sf_shape, device, sf_mode, 23)

    out_compact, lse_compact = wrapper.run(
        q,
        k,
        v,
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    out_fb, lse_fb = wrapper.run(
        q,
        _make_misaligned_view(k, 8),
        v,
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    out_fb_v, lse_fb_v = wrapper.run(
        q,
        k,
        _make_misaligned_view(v, 8),
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    allow_nan = sf_mode == "with_nan"
    _assert_out_and_lse_bitwise_equal(
        out_fb, out_compact, lse_fb, lse_compact, allow_nan=allow_nan
    )
    _assert_out_and_lse_bitwise_equal(
        out_fb_v, out_compact, lse_fb_v, lse_compact, allow_nan=allow_nan
    )


@pytest.mark.parametrize(
    "head_dim,q_dtype,num_qo_heads",
    [(128, torch.bfloat16, 32), (128, torch.float16, 32), (256, torch.bfloat16, 16)],
)
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("sf_mode", ["full_e4m3", "with_nan"])
def test_paged_nvfp4_compact_vs_fallback(
    head_dim: int,
    q_dtype: torch.dtype,
    num_qo_heads: int,
    kv_layout: str,
    sf_mode: str,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(31)
    num_kv_heads, page_size = 2, 64
    qo_lens = [137, 255]
    ctx_lens = [301, 2000]
    total_kv = [c + q_ for c, q_ in zip(ctx_lens, qo_lens, strict=True)]
    ppr = [math.ceil(t / page_size) for t in total_kv]
    total_pages = sum(ppr)
    total_q = sum(qo_lens)

    qo_indptr = torch.tensor([0, qo_lens[0], total_q], device=device, dtype=torch.int32)
    kv_indptr = torch.tensor([0, ppr[0], total_pages], device=device, dtype=torch.int32)
    kv_indices = torch.randperm(
        total_pages,
        device=device,
        dtype=torch.int32,
        generator=torch.Generator(device=device).manual_seed(42),
    )
    last_page_len = torch.tensor(
        [(t - 1) % page_size + 1 for t in total_kv], device=device, dtype=torch.int32
    )

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws, kv_layout, backend="fa2"
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=q_dtype,
        kv_data_type=torch.uint8,
    )
    q = (
        torch.randn(
            (total_q, num_qo_heads, head_dim),
            device=device,
            dtype=q_dtype,
            generator=gen,
        )
        * 0.2
    )
    kv_shape = (
        (total_pages, page_size, num_kv_heads, head_dim // 2)
        if kv_layout == "NHD"
        else (total_pages, num_kv_heads, page_size, head_dim // 2)
    )
    sf_shape = (
        (total_pages, page_size, num_kv_heads, head_dim // 16)
        if kv_layout == "NHD"
        else (total_pages, num_kv_heads, page_size, head_dim // 16)
    )
    k = torch.randint(0, 256, kv_shape, device=device, dtype=torch.uint8, generator=gen)
    v = torch.randint(0, 256, kv_shape, device=device, dtype=torch.uint8, generator=gen)
    k_sf = _gen_e4m3_sf(sf_shape, device, sf_mode, 32)
    v_sf = _gen_e4m3_sf(sf_shape, device, sf_mode, 33)

    allow_nan = sf_mode == "with_nan"
    out_compact, lse_compact = wrapper.run(
        q,
        (k, v),
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    out_fb_base, lse_fb_base = wrapper.run(
        q,
        (_make_misaligned_view(k, 8), v),
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    _assert_out_and_lse_bitwise_equal(
        out_fb_base, out_compact, lse_fb_base, lse_compact, allow_nan=allow_nan
    )

    # Unequal K/V strides: +16B (80B aligned) stays compact; +8B (72B misaligned) falls back.
    v_uneq_aligned = _make_pitched_view(v, 16)
    v_uneq_misaligned = _make_pitched_view(v, 8)
    out_uneq_ok, lse_uneq_ok = wrapper.run(
        q,
        (k, v_uneq_aligned),
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    out_uneq_fb, lse_uneq_fb = wrapper.run(
        q,
        (k, v_uneq_misaligned),
        kv_cache_sf=(k_sf, v_sf),
        return_lse=True,
    )
    _assert_out_and_lse_bitwise_equal(
        out_uneq_ok, out_compact, lse_uneq_ok, lse_compact, allow_nan=allow_nan
    )
    _assert_out_and_lse_bitwise_equal(
        out_uneq_fb, out_compact, lse_uneq_fb, lse_compact, allow_nan=allow_nan
    )


def test_paged_nvfp4_split_kv_compact_vs_fallback():
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(41)
    num_qo_heads, num_kv_heads, head_dim, page_size, num_pages = 32, 2, 128, 64, 256
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
    wrapper.plan(
        torch.tensor([0, 64], device=device, dtype=torch.int32),
        torch.tensor([0, num_pages], device=device, dtype=torch.int32),
        torch.randperm(
            num_pages,
            device=device,
            dtype=torch.int32,
            generator=torch.Generator(device=device).manual_seed(9),
        ),
        torch.tensor([53], device=device, dtype=torch.int32),
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.uint8,
    )
    q = (
        torch.randn(
            (64, num_qo_heads, head_dim),
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        * 0.2
    )
    k = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        device=device,
        dtype=torch.uint8,
        generator=gen,
    )
    v = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        device=device,
        dtype=torch.uint8,
        generator=gen,
    )
    k_sf = _gen_e4m3_sf(
        (num_pages, page_size, num_kv_heads, head_dim // 16), device, "full_e4m3", 42
    )
    v_sf = _gen_e4m3_sf(
        (num_pages, page_size, num_kv_heads, head_dim // 16), device, "full_e4m3", 43
    )

    out_compact, lse_compact = wrapper.run(
        q, (k, v), kv_cache_sf=(k_sf, v_sf), return_lse=True
    )
    out_fb, lse_fb = wrapper.run(
        q, (_make_misaligned_view(k, 8), v), kv_cache_sf=(k_sf, v_sf), return_lse=True
    )
    _assert_out_and_lse_bitwise_equal(
        out_fb, out_compact, lse_fb, lse_compact, allow_nan=False
    )


def _collect_cuda_kernel_names(fn) -> list[str]:
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    names = [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(names) > 0, "Profiler captured zero CUDA kernel events"
    return names


@pytest.mark.parametrize(
    "head_dim,q_dtype,num_qo_heads",
    [(128, torch.bfloat16, 32), (128, torch.float16, 32), (256, torch.bfloat16, 16)],
)
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_compact_fp4_kernel_dispatch_sm8x(
    head_dim: int,
    q_dtype: torch.dtype,
    num_qo_heads: int,
    kv_layout: str,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(51)
    num_kv_heads, page_size = 2, 64

    # Single
    qo_len, kv_len = 137, 438
    q_s = (
        torch.randn(
            (qo_len, num_qo_heads, head_dim),
            device=device,
            dtype=q_dtype,
            generator=gen,
        )
        * 0.2
    )
    s_kv_shape = (
        (kv_len, num_kv_heads, head_dim // 2)
        if kv_layout == "NHD"
        else (num_kv_heads, kv_len, head_dim // 2)
    )
    s_sf_shape = (
        (kv_len, num_kv_heads, head_dim // 16)
        if kv_layout == "NHD"
        else (num_kv_heads, kv_len, head_dim // 16)
    )
    k_s = torch.randint(
        0, 256, s_kv_shape, device=device, dtype=torch.uint8, generator=gen
    )
    v_s = torch.randint(
        0, 256, s_kv_shape, device=device, dtype=torch.uint8, generator=gen
    )
    ksf_s = _gen_e4m3_sf(s_sf_shape, device, "full_e4m3", 52)
    vsf_s = _gen_e4m3_sf(s_sf_shape, device, "full_e4m3", 53)
    k_s_mis = _make_misaligned_view(k_s, 8)
    v_s_mis = _make_misaligned_view(v_s, 8)

    names = _collect_cuda_kernel_names(
        lambda: flashinfer.single_prefill_with_kv_cache(
            q_s,
            k_s,
            v_s,
            causal=True,
            kv_layout=kv_layout,
            backend="fa2",
            return_lse=True,
            kv_cache_sf=(ksf_s, vsf_s),
        )
    )
    assert any("CompactFp4KernelTraits" in n for n in names), names

    for km, vm in [(k_s_mis, v_s), (k_s, v_s_mis)]:
        names = _collect_cuda_kernel_names(
            lambda: flashinfer.single_prefill_with_kv_cache(
                q_s,
                km,
                vm,
                causal=True,
                kv_layout=kv_layout,
                backend="fa2",
                return_lse=True,
                kv_cache_sf=(ksf_s, vsf_s),
            )
        )
        assert not any("CompactFp4KernelTraits" in n for n in names), names
        assert any("SinglePrefillWithKVCacheKernel" in n for n in names), names

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    # Ragged
    qo_lens, kv_lens = [137, 255], [437, 755]
    total_q, total_kv = sum(qo_lens), sum(kv_lens)
    wr = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, kv_layout, backend="fa2")
    wr.plan(
        torch.tensor([0, qo_lens[0], total_q], device=device, dtype=torch.int32),
        torch.tensor([0, kv_lens[0], total_kv], device=device, dtype=torch.int32),
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=q_dtype,
        kv_data_type=torch.uint8,
    )
    q_r = (
        torch.randn(
            (total_q, num_qo_heads, head_dim),
            device=device,
            dtype=q_dtype,
            generator=gen,
        )
        * 0.2
    )
    r_kv_shape = (
        (total_kv, num_kv_heads, head_dim // 2)
        if kv_layout == "NHD"
        else (num_kv_heads, total_kv, head_dim // 2)
    )
    r_sf_shape = (
        (total_kv, num_kv_heads, head_dim // 16)
        if kv_layout == "NHD"
        else (num_kv_heads, total_kv, head_dim // 16)
    )
    k_r = torch.randint(
        0, 256, r_kv_shape, device=device, dtype=torch.uint8, generator=gen
    )
    v_r = torch.randint(
        0, 256, r_kv_shape, device=device, dtype=torch.uint8, generator=gen
    )
    ksf_r = _gen_e4m3_sf(r_sf_shape, device, "full_e4m3", 54)
    vsf_r = _gen_e4m3_sf(r_sf_shape, device, "full_e4m3", 55)
    k_r_mis = _make_misaligned_view(k_r, 8)
    v_r_mis = _make_misaligned_view(v_r, 8)

    names = _collect_cuda_kernel_names(
        lambda: wr.run(q_r, k_r, v_r, kv_cache_sf=(ksf_r, vsf_r), return_lse=True)
    )
    assert any("CompactFp4KernelTraits" in n for n in names), names

    for km, vm in [(k_r_mis, v_r), (k_r, v_r_mis)]:
        names = _collect_cuda_kernel_names(
            lambda: wr.run(q_r, km, vm, kv_cache_sf=(ksf_r, vsf_r), return_lse=True)
        )
        assert not any("CompactFp4KernelTraits" in n for n in names), names
        assert any("BatchPrefillWithRaggedKVCacheKernel" in n for n in names), names

    # Paged
    ctx_lens = [301, 500]
    total_kv_p = [c + q_ for c, q_ in zip(ctx_lens, qo_lens, strict=True)]
    ppr = [math.ceil(t / page_size) for t in total_kv_p]
    total_pages = sum(ppr)
    wp = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout, backend="fa2")
    wp.plan(
        torch.tensor([0, qo_lens[0], total_q], device=device, dtype=torch.int32),
        torch.tensor([0, ppr[0], total_pages], device=device, dtype=torch.int32),
        torch.randperm(
            total_pages,
            device=device,
            dtype=torch.int32,
            generator=torch.Generator(device=device).manual_seed(56),
        ),
        torch.tensor(
            [(t - 1) % page_size + 1 for t in total_kv_p],
            device=device,
            dtype=torch.int32,
        ),
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=q_dtype,
        kv_data_type=torch.uint8,
    )
    p_kv_shape = (
        (total_pages, page_size, num_kv_heads, head_dim // 2)
        if kv_layout == "NHD"
        else (total_pages, num_kv_heads, page_size, head_dim // 2)
    )
    p_sf_shape = (
        (total_pages, page_size, num_kv_heads, head_dim // 16)
        if kv_layout == "NHD"
        else (total_pages, num_kv_heads, page_size, head_dim // 16)
    )
    k_p = torch.randint(
        0, 256, p_kv_shape, device=device, dtype=torch.uint8, generator=gen
    )
    v_p = torch.randint(
        0, 256, p_kv_shape, device=device, dtype=torch.uint8, generator=gen
    )
    ksf_p = _gen_e4m3_sf(p_sf_shape, device, "full_e4m3", 57)
    vsf_p = _gen_e4m3_sf(p_sf_shape, device, "full_e4m3", 58)
    k_p_mis = _make_misaligned_view(k_p, 8)
    k_p_pitch72 = _make_pitched_view(k_p, 8)
    v_p_pitch72 = _make_pitched_view(v_p, 8)
    v_p_pitch80 = _make_pitched_view(v_p, 16)

    for (kp, vp), expect_compact in [
        ((k_p, v_p), True),
        ((k_p_mis, v_p), False),
        ((k_p_pitch72, v_p_pitch72), False),
        ((k_p, v_p_pitch80), True),
        ((k_p, v_p_pitch72), False),
    ]:
        names = _collect_cuda_kernel_names(
            lambda: wp.run(q_r, (kp, vp), kv_cache_sf=(ksf_p, vsf_p), return_lse=True)
        )
        has_compact = any("CompactFp4KernelTraits" in n for n in names)
        if expect_compact:
            assert has_compact, names
        else:
            assert not has_compact, names
            assert any("BatchPrefillWithPagedKVCacheKernel" in n for n in names), names


@pytest.mark.parametrize("head_dim_qk,head_dim_vo", [(128, 256), (256, 128)])
def test_asymmetric_head_dim_nvfp4_compact_vs_fallback(
    head_dim_qk: int, head_dim_vo: int
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(100 + head_dim_qk)
    num_qo_heads, num_kv_heads, page_size = 16, 2, 64
    qo_len, kv_len = 137, 438
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    # Single
    q_s = (
        torch.randn(
            (qo_len, num_qo_heads, head_dim_qk),
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        * 0.2
    )
    k_s = torch.randint(
        0,
        256,
        (kv_len, num_kv_heads, head_dim_qk // 2),
        device=device,
        dtype=torch.uint8,
        generator=gen,
    )
    v_s = torch.randint(
        0,
        256,
        (kv_len, num_kv_heads, head_dim_vo // 2),
        device=device,
        dtype=torch.uint8,
        generator=gen,
    )
    ksf_s = _gen_e4m3_sf(
        (kv_len, num_kv_heads, head_dim_qk // 16), device, "full_e4m3", 101
    )
    vsf_s = _gen_e4m3_sf(
        (kv_len, num_kv_heads, head_dim_vo // 16), device, "full_e4m3", 102
    )
    oc, lc = flashinfer.single_prefill_with_kv_cache(
        q_s,
        k_s,
        v_s,
        causal=True,
        kv_layout="NHD",
        backend="fa2",
        return_lse=True,
        kv_cache_sf=(ksf_s, vsf_s),
    )
    ofb, lfb = flashinfer.single_prefill_with_kv_cache(
        q_s,
        _make_misaligned_view(k_s, 8),
        v_s,
        causal=True,
        kv_layout="NHD",
        backend="fa2",
        return_lse=True,
        kv_cache_sf=(ksf_s, vsf_s),
    )
    _assert_out_and_lse_bitwise_equal(ofb, oc, lfb, lc, allow_nan=False)

    # Ragged
    wr = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa2")
    wr.plan(
        torch.tensor([0, qo_len], device=device, dtype=torch.int32),
        torch.tensor([0, kv_len], device=device, dtype=torch.int32),
        num_qo_heads,
        num_kv_heads,
        head_dim_qk,
        head_dim_vo=head_dim_vo,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.uint8,
    )
    oc, lc = wr.run(q_s, k_s, v_s, kv_cache_sf=(ksf_s, vsf_s), return_lse=True)
    ofb, lfb = wr.run(
        q_s,
        _make_misaligned_view(k_s, 8),
        v_s,
        kv_cache_sf=(ksf_s, vsf_s),
        return_lse=True,
    )
    _assert_out_and_lse_bitwise_equal(ofb, oc, lfb, lc, allow_nan=False)

    # Paged
    num_pages = math.ceil(kv_len / page_size)
    wp = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
    wp.plan(
        torch.tensor([0, qo_len], device=device, dtype=torch.int32),
        torch.tensor([0, num_pages], device=device, dtype=torch.int32),
        torch.randperm(
            num_pages,
            device=device,
            dtype=torch.int32,
            generator=torch.Generator(device=device).manual_seed(103),
        ),
        torch.tensor([(kv_len - 1) % page_size + 1], device=device, dtype=torch.int32),
        num_qo_heads,
        num_kv_heads,
        head_dim_qk,
        page_size,
        head_dim_vo=head_dim_vo,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.uint8,
    )
    k_p = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, head_dim_qk // 2),
        device=device,
        dtype=torch.uint8,
        generator=gen,
    )
    v_p = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, head_dim_vo // 2),
        device=device,
        dtype=torch.uint8,
        generator=gen,
    )
    ksf_p = _gen_e4m3_sf(
        (num_pages, page_size, num_kv_heads, head_dim_qk // 16),
        device,
        "full_e4m3",
        104,
    )
    vsf_p = _gen_e4m3_sf(
        (num_pages, page_size, num_kv_heads, head_dim_vo // 16),
        device,
        "full_e4m3",
        105,
    )
    oc, lc = wp.run(q_s, (k_p, v_p), kv_cache_sf=(ksf_p, vsf_p), return_lse=True)
    ofb, lfb = wp.run(
        q_s,
        (_make_misaligned_view(k_p, 8), v_p),
        kv_cache_sf=(ksf_p, vsf_p),
        return_lse=True,
    )
    _assert_out_and_lse_bitwise_equal(ofb, oc, lfb, lc, allow_nan=False)
