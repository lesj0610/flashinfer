#!/usr/bin/env python3
"""Parse WGEMU-PROFILE lines and emit SM90 roofline / hazard diagnostics.

Usage:
  sm90_diag.py [log_file] [--sms 132] [--bw-tb 3.9] [--tflops 989.0] [--json] [--audit audit.json ...]
  sm90_diag.py --compare base.log new.log [--sms 132] [--bw-tb 3.9] [--tflops 989.0] [--json] [--audit audit.json ...]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_LINE_RE = re.compile(r"^\s*WGEMU-PROFILE\s+(.*)$")
_WGMMA_RE = re.compile(r"^wgmma\[(?:sp\.)?m(\d+)n(\d+)k(\d+)\.[^\]]+\]$")
_KV_RE = re.compile(r"([^\s=]+)=(\S+)")


def _prod3(s: str) -> int:
    parts = [int(x) for x in s.split(",")]
    out = 1
    for p in parts:
        out *= p
    return out


def parse_line(line: str) -> dict[str, Any] | None:
    m = _LINE_RE.match(line)
    if not m:
        return None
    kv: dict[str, str] = {}
    for k, v in _KV_RE.findall(m.group(1)):
        kv[k] = v
    if "kernel" not in kv or "grid" not in kv or "block" not in kv:
        return None
    ctas = _prod3(kv["grid"])
    threads = _prod3(kv["block"])
    smem = int(kv.get("smem", "0"))
    ldg = int(kv.get("ldg_bytes", "0"))
    stg = int(kv.get("stg_bytes", "0"))
    tma = int(kv.get("tma_bytes", "0"))
    cpasync = int(kv.get("cpasync_bytes", "0"))
    bulk = int(kv.get("bulk_bytes", "0"))
    lds = int(kv.get("lds_bytes", "0"))
    sts = int(kv.get("sts_bytes", "0"))
    mbar_waits = int(kv.get("mbar_waits", "0"))
    mbar_spins = int(kv.get("mbar_spins", "0"))
    bar_warps = int(kv.get("bar_warps", "0"))
    bar_ctas = int(kv.get("bar_ctas", "0"))
    wgmma_waits = int(kv.get("wgmma_waits", "0"))

    wgmma_flops = 0
    wgmma_ops = 0
    for k, v in kv.items():
        wm = _WGMMA_RE.match(k)
        if wm:
            mm, nn, kk = int(wm.group(1)), int(wm.group(2)), int(wm.group(3))
            cnt = int(v)
            wgmma_flops += 2 * mm * nn * kk * cnt
            wgmma_ops += cnt

    return {
        "kernel": kv["kernel"],
        "grid": kv["grid"],
        "block": kv["block"],
        "ctas": ctas,
        "threads": threads,
        "smem": smem,
        "smem_kb": smem / 1024.0,
        "ldg_bytes": ldg,
        "stg_bytes": stg,
        "tma_bytes": tma,
        "cpasync_bytes": cpasync,
        "bulk_bytes": bulk,
        "global_bytes": ldg + stg + tma + cpasync + bulk,
        "lds_bytes": lds,
        "sts_bytes": sts,
        "smem_bytes": lds + sts,
        "wgmma_ops": wgmma_ops,
        "wgmma_flops": wgmma_flops,
        "mbar_waits": mbar_waits,
        "mbar_spins": mbar_spins,
        "bar_warps": bar_warps,
        "bar_ctas": bar_ctas,
        "wgmma_waits": wgmma_waits,
    }


def load_audit(paths: list[str]) -> dict[str, dict[str, Any]]:
    """Load sm90_audit.py JSON outputs, keyed by entry name (later files win)."""
    entries: dict[str, dict[str, Any]] = {}
    for p in paths:
        data = json.loads(Path(p).read_text())
        for e in data.get("entries", []):
            entries[e["name"]] = e
    return entries


def _audit_for(audit: dict[str, dict[str, Any]], kernel: str) -> dict[str, Any] | None:
    e = audit.get(kernel)
    if e is None:
        e = audit.get(kernel.strip())
    return e


def enrich(rec: dict[str, Any], sms: int, bw_tb: float, tflops: float, audit: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    ctas = max(rec["ctas"], 1)
    sm_util = min(rec["ctas"], sms) / max(sms, 1)
    waves = math.ceil(rec["ctas"] / max(sms, 1))
    gbytes = rec["global_bytes"]
    flops = rec["wgmma_flops"]
    ai = flops / max(gbytes, 1)
    mem_us = gbytes / (bw_tb * 1e6) if bw_tb > 0 else 0.0
    cmp_us = flops / (tflops * 1e6) if tflops > 0 else 0.0
    roof_us = max(mem_us, cmp_us)
    bar_warps_per_cta = rec["bar_warps"] / ctas
    bar_ctas_per_cta = rec["bar_ctas"] / ctas
    mbar_per_cta = rec["mbar_waits"] / ctas

    flags: list[str] = []
    if rec["ctas"] < 16 and gbytes >= 65536:
        flags.append("SERIAL_BOTTLENECK")
    elif 16 <= rec["ctas"] < (sms // 2) and gbytes >= 262144:
        flags.append("LOW_GRID")
    if flops > 0 and bar_ctas_per_cta >= 8.0:
        flags.append("BARRIER_HEAVY")

    out = {
        **rec,
        "sm_util": sm_util,
        "waves": waves,
        "ai": ai,
        "mem_us": mem_us,
        "cmp_us": cmp_us,
        "roofline_us": roof_us,
        "bar_warps_per_cta": bar_warps_per_cta,
        "bar_ctas_per_cta": bar_ctas_per_cta,
        "mbar_per_cta": mbar_per_cta,
        "flags": flags,
    }
    if audit is not None:
        a = _audit_for(audit, rec["kernel"])
        theo = (a or {}).get("theoretical_ctas_per_sm") or 0
        out["audit_regs"] = (a or {}).get("registers")
        out["audit_spill"] = (
            ((a or {}).get("spill_stores") or 0) + ((a or {}).get("spill_loads") or 0)
            if a
            else None
        )
        out["audit_ctas_per_sm"] = theo or None
        out["audit_occ_pct"] = (a or {}).get("occupancy_pct")
        out["audit_eff_waves"] = (
            math.ceil(rec["ctas"] / max(sms * theo, 1)) if a else None
        )
        out["audit_flags"] = (a or {}).get("risk_flags") or []
    return out


def analyze_lines(lines: list[str], sms: int, bw_tb: float, tflops: float, audit: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    items = []
    for ln in lines:
        r = parse_line(ln)
        if r is not None:
            items.append(enrich(r, sms, bw_tb, tflops, audit))
    totals = {
        "launches": len(items),
        "global_bytes": sum(x["global_bytes"] for x in items),
        "ldg_bytes": sum(x["ldg_bytes"] for x in items),
        "stg_bytes": sum(x["stg_bytes"] for x in items),
        "tma_bytes": sum(x["tma_bytes"] for x in items),
        "cpasync_bytes": sum(x["cpasync_bytes"] for x in items),
        "bulk_bytes": sum(x["bulk_bytes"] for x in items),
        "smem_bytes": sum(x["smem_bytes"] for x in items),
        "wgmma_flops": sum(x["wgmma_flops"] for x in items),
        "bar_warps": sum(x["bar_warps"] for x in items),
        "bar_ctas": sum(x["bar_ctas"] for x in items),
        "mbar_waits": sum(x["mbar_waits"] for x in items),
        "mbar_spins": sum(x["mbar_spins"] for x in items),
        "wgmma_waits": sum(x["wgmma_waits"] for x in items),
        "roofline_us": sum(x["roofline_us"] for x in items),
        "flags": sorted({f for x in items for f in x["flags"]}),
    }
    return {"items": items, "totals": totals, "hw": {"sms": sms, "bw_tb": bw_tb, "tflops": tflops}, "audit": audit is not None}


def _short_name(name: str, width: int = 44) -> str:
    return name if len(name) <= width else name[: width - 3] + "..."


def _fmt_report(data: dict[str, Any]) -> str:
    out = []
    hw = data["hw"]
    out.append(
        f"SM90 Diagnostics (SM={hw['sms']}, BW={hw['bw_tb']:.2f} TB/s, Peak={hw['tflops']:.1f} TFLOPS)"
    )
    with_audit = bool(data.get("audit"))
    header = (
        f"{'kernel':<44} {'grid':>10} {'blk':>4} {'smemKB':>6} {'SM%':>5} {'wv':>2} "
        f"{'gByte':>10} {'sByte':>10} {'GFLOP':>7} {'AI':>6} {'roofus':>7} "
        f"{'bW/C':>6} {'bC/C':>5} {'mb/C':>5} flags"
    )
    if with_audit:
        header += (
            f" {'regs':>5} {'spill':>6} {'cta/SM':>6} {'occ%':>5} {'effwv':>5} audit_flags"
        )
    out.append(header)
    out.append("-" * max(155, len(header)))
    for x in data["items"]:
        line = (
            f"{_short_name(x['kernel']):<44} {x['grid']:>10} {x['threads']:>4} {x['smem_kb']:>6.1f} "
            f"{x['sm_util']*100:>5.1f} {x['waves']:>2} "
            f"{x['global_bytes']:>10} {x['smem_bytes']:>10} {x['wgmma_flops']/1e9:>7.3f} "
            f"{x['ai']:>6.1f} {x['roofline_us']:>7.2f} "
            f"{x['bar_warps_per_cta']:>6.1f} {x['bar_ctas_per_cta']:>5.1f} {x['mbar_per_cta']:>5.1f} "
            f"{','.join(x['flags']) or '-'}"
        )
        if with_audit:
            line += (
                f" {str(x.get('audit_regs')):>5} {str(x.get('audit_spill')):>6} "
                f"{str(x.get('audit_ctas_per_sm')):>6} {str(x.get('audit_occ_pct')):>5} "
                f"{str(x.get('audit_eff_waves')):>5} "
                f"{','.join(x.get('audit_flags') or []) or '-'}"
            )
        out.append(line)
    t = data["totals"]
    out.append("-" * max(155, len(header)))
    out.append(
        f"TOTAL launches={t['launches']} global={t['global_bytes']}B "
        f"(ldg={t['ldg_bytes']} stg={t['stg_bytes']} tma={t['tma_bytes']} "
        f"cpasync={t['cpasync_bytes']} bulk={t['bulk_bytes']}) "
        f"smem={t['smem_bytes']}B flops={t['wgmma_flops']/1e9:.3f}G "
        f"bar_warps={t['bar_warps']} bar_ctas={t['bar_ctas']} "
        f"mbar_waits={t['mbar_waits']} mbar_spins={t['mbar_spins']} "
        f"wgmma_waits={t['wgmma_waits']} roofline_sum={t['roofline_us']:.2f}us "
        f"flags={','.join(t['flags']) or '-'}"
    )
    return "\n".join(out)


def _fmt_compare(base: dict[str, Any], new: dict[str, Any]) -> str:
    bt, nt = base["totals"], new["totals"]
    keys = [
        ("global_bytes", "B"),
        ("smem_bytes", "B"),
        ("wgmma_flops", "FLOP"),
        ("bar_warps", "warp"),
        ("bar_ctas", "cta"),
        ("mbar_waits", "cnt"),
        ("wgmma_waits", "cnt"),
        ("roofline_us", "us"),
    ]
    out = [f"{'metric':<16} {'base':>14} {'new':>14} {'ratio(new/base)':>16} unit"]
    out.append("-" * 68)
    for k, unit in keys:
        bv, nv = bt[k], nt[k]
        ratio = f"{nv / bv:.3f}x" if bv else ("-" if nv == 0 else "inf")
        if isinstance(bv, float) or isinstance(nv, float):
            out.append(f"{k:<16} {bv:>14.2f} {nv:>14.2f} {ratio:>16} {unit}")
        else:
            out.append(f"{k:<16} {bv:>14d} {nv:>14d} {ratio:>16} {unit}")
    added = sorted(set(nt["flags"]) - set(bt["flags"]))
    removed = sorted(set(bt["flags"]) - set(nt["flags"]))
    out.append(f"flags_base: {','.join(bt['flags']) or '-'}")
    out.append(f"flags_new : {','.join(nt['flags']) or '-'}")
    out.append(f"flags_added  : {','.join(added) or '-'}")
    out.append(f"flags_removed: {','.join(removed) or '-'}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Diagnose SM90 kernels from WGEMU-PROFILE output.")
    ap.add_argument("log", nargs="?", help="Input log file (omit for stdin)")
    ap.add_argument("--sms", type=int, default=132, help="SM count (default 132 for H100)")
    ap.add_argument("--bw-tb", type=float, default=3.9, help="Peak HBM bandwidth TB/s (default 3.9)")
    ap.add_argument("--tflops", type=float, default=989.0, help="Peak FP16/BF16 TFLOPS (default 989)")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_LOG", "NEW_LOG"), help="Compare two logs")
    ap.add_argument(
        "--audit",
        action="append",
        default=[],
        metavar="AUDIT_JSON",
        help="sm90_audit.py JSON output; may be repeated. WGEMU-PROFILE rows are joined "
        "with audit entries by kernel name and extra columns are shown",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    audit = load_audit(args.audit) if args.audit else None

    if args.compare:
        b = analyze_lines(Path(args.compare[0]).read_text().splitlines(), args.sms, args.bw_tb, args.tflops, audit)
        n = analyze_lines(Path(args.compare[1]).read_text().splitlines(), args.sms, args.bw_tb, args.tflops, audit)
        if args.json:
            print(json.dumps({"base": b, "new": n}, indent=2))
        else:
            print(_fmt_compare(b, n))
        return 0

    lines = Path(args.log).read_text().splitlines() if args.log else sys.stdin.read().splitlines()
    data = analyze_lines(lines, args.sms, args.bw_tb, args.tflops, audit)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(_fmt_report(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
