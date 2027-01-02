"""Unit tests for SM90 fidelity enhancements:
- setmaxnreg static validation & check-mode regpool calls
- check-mode proxy 3-state & wgmma-live hooks
- E4 cvta.shared / cvta.to.shared / isspacep.shared
- non-E4 64-bit .shared address normalization
- sm90_audit.py & sm90_diag.py --audit integration
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ptxemu.core import TranslateError, translate  # noqa: E402
import sm90_audit  # noqa: E402
import sm90_diag  # noqa: E402

E4_MIN_LIB = """
.version 8.0
.target sm_80
.address_size 64
.visible .shared .align 16 .b8 __wgemu_e4_hdr_v1[32];
.visible .func wgemu_e4_enter(.param .b64 a, .param .b32 b, .param .b64 c, .param .b64 d, .param .b64 e, .param .b32 f) { ret; }
.visible .func wgemu_e4_exit() { ret; }
.visible .func (.param .b32 r) wgemu_e4_dyn_smem() { .reg .b32 %t; ld.shared.u32 %t, [__wgemu_e4_hdr_v1+12]; st.param.b32 [r], %t; ret; }
.visible .func (.param .b32 r) wgemu_e4_total_smem() { .reg .b32 %t; ld.shared.u32 %t, [__wgemu_e4_hdr_v1+8]; st.param.b32 [r], %t; ret; }
"""


def _wrap_entry(body: str, directives: str = "") -> str:
    return f"""
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_test(.param .u64 p)
{directives}
{{
{body}
    ret;
}}
"""


@pytest.mark.parametrize("bad_imm", [16, 30, 300])
@pytest.mark.parametrize("mode", ["exact", "check"])
def test_setmaxnreg_static_validation(bad_imm: int, mode: str):
    src = _wrap_entry(f"\tsetmaxnreg.dec.sync.aligned.u32 \t{bad_imm};\n")
    with pytest.raises(TranslateError):
        translate(src, mode=mode, warn_stream=None)


def test_setmaxnreg_emission_modes():
    src = _wrap_entry(
        "\tsetmaxnreg.dec.sync.aligned.u32 \t40;\n"
        "\tsetmaxnreg.inc.sync.aligned.u32 \t96;\n",
        directives=".maxnreg 80\n.maxntid 384, 1, 1\n",
    )
    for m in ("exact", "fast"):
        out = translate(src, mode=m, warn_stream=None)
        assert "wgemu_regpool_" not in out
    out_chk = translate(src, mode="check", warn_stream=None)
    assert "wgemu_regpool_init" in out_chk
    assert "wgemu_regpool_dec" in out_chk
    assert "wgemu_regpool_inc" in out_chk


def test_check_mode_proxy_and_wgmma_hooks():
    body = """
    .shared .align 128 .b8 smem[4096];
    .reg .u32 %r<8>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<8>;
    .reg .pred %p<2>;
    mov.u32 %r0, smem;
    mov.u64 %rd0, 0;
    mov.u64 %rd1, 0;
    st.shared.u32 [%r0], %r1;
    fence.proxy.async.shared::cta;
    bar.sync 0;
    mbarrier.init.shared::cta.b64 [%r0], 1;
    mbarrier.arrive.shared::cta.b64 %rd2, [%r0];
    mbarrier.test_wait.shared::cta.b64 %p0, [%r0], %rd2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f0,%f1,%f2,%f3}, %rd0, %rd1, 0, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
"""
    src = _wrap_entry(body)
    for m in ("exact", "fast"):
        out = translate(src, mode=m, warn_stream=None)
        assert "wgemu_chk_" not in out
    out_chk = translate(src, mode="check", warn_stream=None)
    for fn in (
        "wgemu_chk_init",
        "wgemu_chk_exit",
        "wgemu_chk_generic_write",
        "wgemu_chk_proxy_fence",
        "wgemu_chk_sync_release",
        "wgemu_chk_bar_post",
        "wgemu_chk_wgmma_issue",
        "wgemu_chk_wgmma_commit",
        "wgemu_chk_wgmma_wait",
        "wgemu_chk_mbar_arrive",
        "wgemu_chk_mbar_wait",
    ):
        assert fn in out_chk, f"missing {fn} in check-mode output"


def test_check_mode_smem_race_hooks():
    body = """
    .shared .align 16 .b8 smem[256];
    .reg .u32 %r<8>;
    mov.u32 %r0, smem;
    st.shared.u32 [%r0], %r1;
    bar.warp.sync 0xffffffff;
    ld.shared.u32 %r2, [%r0];
    ld.acquire.cta.shared::cta.u32 %r3, [%r0+4];
    st.release.cta.shared::cta.u32 [%r0+4], %r3;
    bar.sync 0;
"""
    src = _wrap_entry(body)
    for m in ("exact", "fast"):
        out = translate(src, mode=m, warn_stream=None)
        assert "wgemu_chk_smem_read" not in out
        assert "wgemu_chk_warp_sync" not in out
        assert "wgemu_chk_bar_post" not in out
    out_chk = translate(src, mode="check", warn_stream=None)
    calls = [ln.strip() for ln in out_chk.splitlines()]
    assert sum(1 for ln in calls if ln.startswith("wgemu_chk_smem_read,")) == 1
    assert sum(1 for ln in calls if ln.startswith("wgemu_chk_warp_sync,")) == 1
    assert sum(1 for ln in calls if ln.startswith("wgemu_chk_bar_post,")) == 1
    # plain st.shared passes flags|1, release st.shared passes flags (no bit 0)
    assert "0x80000001" in out_chk
    assert "0x80000000" in out_chk


def test_e4_cvta_and_isspacep_shared_passes_selfcheck():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 buf[512];
.visible .entry k_e4(.param .u64 p) {
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .pred %p<2>;
    mov.u32 %r0, buf;
    cvta.shared.u64 %rd0, %r0;
    cvta.shared.u64 %rd1, buf;
    cvta.to.shared.u64 %rd2, %rd0;
    isspacep.shared %p0, %rd0;
    st.shared.u32 [%r0], %r1;
    ret;
}
"""
    out = translate(src, lib_src=E4_MIN_LIB, smem_global=True, warn_stream=None)
    assert "cvta.shared" not in out
    assert "cvta.to.shared" not in out
    assert "isspacep.shared" not in out


def test_non_e4_shared64_operand_normalized_and_shared32_untouched():
    src = _wrap_entry(
        """
    .reg .u32 %r<4>;
    .reg .u64 %rd<4>;
    ld.shared.u32 %r0, [%rd0+8];
    st.shared.u32 [%rd0], %r0;
    ld.shared.u32 %r1, [%r2+8];
"""
    )
    out = translate(src, mode="exact", warn_stream=None)
    assert out.count("isspacep.shared") == 2
    assert out.count("cvta.to.shared.u64") == 2
    assert "ld.shared.u32 %r1, [%r2+8];" in out


def test_sm90_audit_and_diag_join(tmp_path: Path):
    ptxas = "/usr/local/cuda-13.0/bin/ptxas"
    if not Path(ptxas).is_file():
        ptxas = shutil.which("ptxas") or ""
    if not ptxas:
        pytest.skip("ptxas not available")
    ptx = tmp_path / "sample.ptx"
    ptx.write_text(
        """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_ok(.param .u64 p)
.maxnreg 80
.maxntid 384, 1, 1
{
    .shared .align 16 .b8 s[65536];
    .reg .u32 %r<4>;
    setmaxnreg.dec.sync.aligned.u32 40;
    setmaxnreg.inc.sync.aligned.u32 96;
    ret;
}
.visible .entry k_bad(.param .u64 p)
.maxnreg 80
.maxntid 384, 1, 1
{
    .shared .align 16 .b8 s[65536];
    .reg .u32 %r<4>;
    setmaxnreg.inc.sync.aligned.u32 104;
    ret;
}
"""
    )
    res = sm90_audit.audit_ptx(ptx, ptxas=ptxas)
    assert res["ptxas_rc"] == 0
    assert res["summary"]["entry_count"] == 2
    assert res["summary"]["fatal_count"] == 1
    assert "SETMAXNREG_UNBALANCED" in res["summary"]["flags"]
    audit_map = {e["name"]: e for e in res["entries"]}
    assert audit_map["k_ok"]["threads"] == 384
    assert audit_map["k_ok"]["threads_assumed"] is False
    assert audit_map["k_ok"]["theoretical_ctas_per_sm"] == 2
    assert audit_map["k_ok"]["risk_flags"] == []
    assert "SETMAXNREG_UNBALANCED" in audit_map["k_bad"]["fatal_flags"]

    prof_line = (
        "WGEMU-PROFILE kernel=k_ok grid=256,1,1 block=384,1,1 smem=65536 "
        "bulk_bytes=0 tma_bytes=0 cpasync_bytes=0 ldg_bytes=1024 stg_bytes=0 "
        "lds_bytes=0 sts_bytes=0 mbar_waits=0 mbar_spins=0 bar_warps=0 bar_ctas=0 wgmma_waits=0"
    )
    diag = sm90_diag.analyze_lines([prof_line], sms=132, bw_tb=3.9, tflops=989.0, audit=audit_map)
    item = diag["items"][0]
    assert item["audit_regs"] == audit_map["k_ok"]["eff_regs"]
    assert item["audit_ctas_per_sm"] == audit_map["k_ok"]["theoretical_ctas_per_sm"]
    assert item["audit_occ_pct"] == audit_map["k_ok"]["occupancy_pct"]
    assert item["audit_eff_waves"] >= 1


def test_check_mode_chk_slots_configurable():
    import pytest
    from ptxemu.core import TranslateError
    from ptxemu.instrument import CHK_SLOT_BYTES, CHK_SLOTS_DEFAULT

    body = """
    .shared .align 16 .b8 smem[64];
    .reg .u32 %r<4>;
    mov.u32 %r0, smem;
    st.shared.u32 [%r0], %r1;
"""
    src = _wrap_entry(body)
    out_def = translate(src, mode="check", warn_stream=None)
    assert f"__wgemu_global_chk_pool[{CHK_SLOTS_DEFAULT * CHK_SLOT_BYTES}]" in out_def
    assert f"{CHK_SLOTS_DEFAULT}" in out_def

    out_64 = translate(src, mode="check", chk_slots=64, warn_stream=None)
    assert f"__wgemu_global_chk_pool[{64 * CHK_SLOT_BYTES}]" in out_64

    with pytest.raises(TranslateError):
        translate(src, mode="check", chk_slots=0, warn_stream=None)
    with pytest.raises(TranslateError):
        translate(src, mode="check", chk_slots=70000, warn_stream=None)


def test_check_mode_defaults_and_layout_parity():
    import inspect
    import re
    from pathlib import Path
    from ptxemu import cli, core, instrument

    root = Path(__file__).resolve().parents[2]
    hdr = (root / "include" / "wgmma_emu" / "async_device.cuh").read_text()
    rt = (root / "runtime" / "lib_async.cu").read_text()

    m_slots = re.search(r"#define\s+WGEMU_CHK_SLOTS_DEFAULT\s+(\d+)u", hdr)
    m_forbid = re.search(r"#define\s+WGEMU_CHK_FORBID_CAP\s+(\d+)u", hdr)
    m_slot_bytes = re.search(r"#define\s+WGEMU_CHK_SLOT_BYTES\s+(\d+)u", hdr)
    assert m_slots and int(m_slots.group(1)) == instrument.CHK_SLOTS_DEFAULT == 320
    assert m_forbid and int(m_forbid.group(1)) == 8
    assert m_slot_bytes and int(m_slot_bytes.group(1)) == instrument.CHK_SLOT_BYTES == 2256640

    # CLI and core.translate share instrument's single-source defaults.
    args = cli.build_parser().parse_args(["in.ptx", "-o", "out.ptx"])
    assert args.chk_slots == instrument.CHK_SLOTS_DEFAULT
    assert args.dl_slots == instrument.DL_SLOTS_DEFAULT == 512
    sig = inspect.signature(core.translate)
    assert sig.parameters["chk_slots"].default == instrument.CHK_SLOTS_DEFAULT
    assert sig.parameters["dl_slots"].default == instrument.DL_SLOTS_DEFAULT

    # Regression checks for 68 B forbid stride, chk_lock in write-overlap, and range coalescing.
    assert "WGEMU_CHK_S_FORBID + (4ull + 8ull * WGEMU_CHK_FORBID_CAP) * tid" in rt
    ovf_fn = rt.split("void chk_check_write_overlap(")[1].split("\n__device__")[0]
    assert "chk_lock(slot);" in ovf_fn and "chk_unlock(slot);" in ovf_fn
    assert "chk_add_range_merged(" in rt
    assert "rseq == seq && rlo <= hi && lo <= rhi" in rt
