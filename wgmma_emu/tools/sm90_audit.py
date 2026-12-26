#!/usr/bin/env python3
"""Static SM90 (H100) audit of an sm_90a PTX file.

Runs ptxas in verbose mode to collect per-entry-function register / spill /
shared-memory statistics, parses the PTX source directly for entry blocks
(.maxnreg, .maxntid, .minnctapersm, setmaxnreg, wgmma/TMA hints), and computes
a simple static occupancy / hazard model for SM90.

Usage:
  sm90_audit.py <orig_sm90a.ptx> [--ptxas /usr/local/cuda-13.0/bin/ptxas]
                [--dyn-smem BYTES] [--json] [--strict]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# SM90 (H100) static hardware model constants
# ---------------------------------------------------------------------------

HW = {
    "REGS_PER_SM": 65536,
    "MAX_REGS_PER_THREAD": 255,
    "REG_ALLOC_GRAN": 256,
    "SMEM_PER_SM": 233472,
    "SMEM_OPTIN_MAX": 232448,
    "SMEM_RESERVED": 1024,
    "MAX_WARPS_PER_SM": 64,
    "MAX_CTAS_PER_SM": 32,
    "WARP_SIZE": 32,
    "DEFAULT_THREADS": 128,
}

REGS_PER_SM = HW["REGS_PER_SM"]
REG_ALLOC_GRAN = HW["REG_ALLOC_GRAN"]
SMEM_PER_SM = HW["SMEM_PER_SM"]
SMEM_OPTIN_MAX = HW["SMEM_OPTIN_MAX"]
SMEM_RESERVED = HW["SMEM_RESERVED"]
MAX_WARPS_PER_SM = HW["MAX_WARPS_PER_SM"]
MAX_CTAS_PER_SM = HW["MAX_CTAS_PER_SM"]
WARP_SIZE = HW["WARP_SIZE"]

# ---------------------------------------------------------------------------
# ptxas stderr parsing
# ---------------------------------------------------------------------------

_RE_COMPILING = re.compile(r"Compiling entry function '([^']+)' for 'sm_90a'")
_RE_func_props = re.compile(r"Function properties for (\S+)")
_RE_stack = re.compile(
    r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads"
)
_RE_regs = re.compile(r"(\d+) registers?,\s*(\d+) barriers?")
_RE_used_regs = re.compile(r"Used (\d+) registers?,\s*used (\d+) barriers?")
_RE_smem = re.compile(r"(\d+) bytes smem")
_RE_cmem = re.compile(r"(\d+) bytes cmem\[0\]")
_RE_warning = re.compile(r"ptxas warning\s*:\s*(.*)")


def _default_ptxas() -> str:
    return shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"


def run_ptxas(ptx_path: str | Path, ptxas: str, ) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [ptxas, "-arch=sm_90a", "-v", "-o", "/dev/null", str(ptx_path)],
        capture_output=True,
        text=True,
    )


def parse_ptxas_stderr(stderr: str) -> tuple[dict[str, Any], list[str]]:
    """Parse `ptxas -v` stderr into {entry_name: stats} plus a warning list."""
    entries: dict[str, Any] = {}
    warnings: list[str] = []
    current: str | None = None

    def entry(name: str) -> dict[str, Any]:
        return entries.setdefault(
            name,
            {
                "name": name,
                "registers": None,
                "barriers": None,
                "stack_frame": None,
                "spill_stores": 0,
                "spill_loads": 0,
                "smem_static": 0,
                "cmem": 0,
                "warnings": [],
            },
        )

    for line in stderr.splitlines():
        m = _RE_warning.search(line)
        if m:
            warnings.append(m.group(1).strip())
            # Attribute the warning to the entry being compiled, if any; a
            # warning that names another function is still recorded globally.
            if current is not None:
                entry(current)["warnings"].append(m.group(1).strip())
            continue
        m = _RE_COMPILING.search(line)
        if m:
            current = m.group(1)
            entry(current)
            continue
        m = _RE_func_props.search(line)
        if m:
            current = m.group(1)
            entry(current)
            continue
        if current is None:
            continue
        e = entry(current)
        m = _RE_stack.search(line)
        if m:
            e["stack_frame"] = int(m.group(1))
            e["spill_stores"] = int(m.group(2))
            e["spill_loads"] = int(m.group(3))
            continue
        m = _RE_used_regs.search(line) or _RE_regs.search(line)
        if m:
            e["registers"] = int(m.group(1))
            e["barriers"] = int(m.group(2))
            # Optional trailing smem / cmem on the same or following lines.
            rest = line[m.end():]
            ms = _RE_smem.search(rest)
            mc = _RE_cmem.search(rest)
            if ms:
                e["smem_static"] = int(ms.group(1))
            if mc:
                e["cmem"] = int(mc.group(1))
            continue
        # Separate "N bytes smem, M bytes cmem[0]" lines.
        ms = _RE_smem.search(line)
        if ms:
            e["smem_static"] = int(ms.group(1))
            mc = _RE_cmem.search(line)
            if mc:
                e["cmem"] = int(mc.group(1))
            continue
        mc = _RE_cmem.search(line)
        if mc:
            e["cmem"] = int(mc.group(1))
    return entries, warnings


# ---------------------------------------------------------------------------
# PTX source parsing
# ---------------------------------------------------------------------------

_RE_entry_header = re.compile(
    r"^\s*(?:\.(?:visible|weak|extern)\s+)*\.entry\s+([A-Za-z_][\w.$]*)"
)
_RE_maxnreg = re.compile(r"\.maxnreg\s+(\d+)")
_RE_maxntid = re.compile(r"\.maxntid\s+(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
_RE_reqntid = re.compile(r"\.reqntid\s+(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
_RE_minnctapersm = re.compile(r"\.minnctapersm\s+(\d+)")
_RE_setmaxnreg = re.compile(r"setmaxnreg\.(dec|inc)([\w.]*)\s+([^;]*);")
_RE_num = re.compile(r"\d+")


def _extract_entry_blocks(text: str) -> list[tuple[str, str]]:
    """Return [(name, body)] for each .entry block, brace-balanced."""
    blocks: list[tuple[str, str]] = []
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        m = _RE_entry_header.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        # Directives may appear between the header and the opening brace.
        j = i
        depth = 0
        started = False
        body_lines: list[str] = []
        while j < n:
            line = lines[j]
            # Strip comments for brace counting.
            code = line.split("//", 1)[0]
            for ch in code:
                if ch == "{":
                    depth += 1
                    started = True
                elif ch == "}":
                    depth -= 1
            if started:
                body_lines.append(line)
            else:
                # Include directives placed between the .entry header and '{'.
                body_lines.append(line)
            if started and depth == 0:
                break
            j += 1
        blocks.append((name, "\n".join(body_lines)))
        i = j + 1
    return blocks


def parse_ptx_source(text: str) -> dict[str, Any]:
    """Parse each .entry block's directives and instruction hints."""
    result: dict[str, Any] = {}
    for name, body in _extract_entry_blocks(text):
        e: dict[str, Any] = {
            "name": name,
            "maxnreg": None,
            "maxntid": None,
            "threads": None,
            "minnctapersm": None,
            "setmaxnreg": {"dec": {}, "inc": {}},
            "has_wgmma": False,
            "wgmma_count": 0,
            "has_cp_async_bulk_tensor": False,
            "cp_async_bulk_tensor_count": 0,
            "has_cp_async_bulk": False,
            "cp_async_bulk_count": 0,
        }
        m = _RE_maxnreg.search(body)
        if m:
            e["maxnreg"] = int(m.group(1))
        m = _RE_maxntid.search(body) or _RE_reqntid.search(body)
        if m:
            tid = [int(m.group(1)), int(m.group(2)), int(m.group(3))]
            e["maxntid"] = tid
            e["threads"] = tid[0] * tid[1] * tid[2]
        m = _RE_minnctapersm.search(body)
        if m:
            e["minnctapersm"] = int(m.group(1))
        for sm in _RE_setmaxnreg.finditer(body):
            kind = sm.group(1)
            nums = _RE_num.findall(sm.group(3))
            if not nums:
                continue
            imm = nums[-1]
            counts = e["setmaxnreg"][kind]
            counts[imm] = counts.get(imm, 0) + 1
        e["wgmma_count"] = len(re.findall(r"wgmma\.mma_async", body))
        e["has_wgmma"] = e["wgmma_count"] > 0
        e["cp_async_bulk_tensor_count"] = len(
            re.findall(r"cp\.async\.bulk\.tensor", body)
        )
        e["has_cp_async_bulk_tensor"] = e["cp_async_bulk_tensor_count"] > 0
        # cp.async.bulk excluding the .tensor form.
        e["cp_async_bulk_count"] = len(
            re.findall(r"cp\.async\.bulk(?!\.tensor)", body)
        )
        e["has_cp_async_bulk"] = e["cp_async_bulk_count"] > 0
        result[name] = e
    return result


# ---------------------------------------------------------------------------
# SM90 static hardware model
# ---------------------------------------------------------------------------


def compute_hw_model(e: dict[str, Any], dyn_smem: int) -> dict[str, Any]:
    registers = e.get("registers")
    maxnreg = e.get("maxnreg")

    if registers is not None:
        eff_regs = max(registers, maxnreg or 0)
    else:
        eff_regs = maxnreg

    threads = e.get("threads")
    threads_assumed = False
    if threads is None:
        threads = HW["DEFAULT_THREADS"]
        threads_assumed = True

    warps_per_cta = math.ceil(threads / WARP_SIZE)

    if eff_regs is not None and eff_regs > 0:
        regs_per_warp_alloc = (
            math.ceil((eff_regs * WARP_SIZE) / REG_ALLOC_GRAN) * REG_ALLOC_GRAN
        )
        regs_per_cta = regs_per_warp_alloc * warps_per_cta
        ctas_per_sm_regs = min(MAX_CTAS_PER_SM, REGS_PER_SM // regs_per_cta)
    else:
        regs_per_cta = 0
        ctas_per_sm_regs = MAX_CTAS_PER_SM

    smem_static = e.get("smem_static") or 0
    smem_total = smem_static + dyn_smem
    smem_per_cta = math.ceil((smem_total + SMEM_RESERVED) / 128) * 128
    needs_optin_smem = smem_total > 49152
    exceeds_sm90_smem = smem_total > SMEM_OPTIN_MAX
    if exceeds_sm90_smem:
        ctas_per_sm_smem = 0
    else:
        ctas_per_sm_smem = min(MAX_CTAS_PER_SM, SMEM_PER_SM // max(smem_per_cta, 1))
    ctas_per_sm_warps = min(MAX_CTAS_PER_SM, MAX_WARPS_PER_SM // warps_per_cta)

    theoretical = min(ctas_per_sm_regs, ctas_per_sm_smem, ctas_per_sm_warps)
    occupancy_pct = round(
        100.0 * (theoretical * warps_per_cta) / MAX_WARPS_PER_SM, 1
    )

    return {
        "eff_regs": eff_regs,
        "threads": threads,
        "threads_assumed": threads_assumed,
        "warps_per_cta": warps_per_cta,
        "regs_per_cta": regs_per_cta,
        "ctas_per_sm_regs": ctas_per_sm_regs,
        "smem_static": smem_static,
        "smem_total": smem_total,
        "smem_per_cta": smem_per_cta,
        "needs_optin_smem": needs_optin_smem,
        "exceeds_sm90_smem": exceeds_sm90_smem,
        "ctas_per_sm_smem": ctas_per_sm_smem,
        "ctas_per_sm_warps": ctas_per_sm_warps,
        "theoretical_ctas_per_sm": theoretical,
        "occupancy_pct": occupancy_pct,
    }


# ---------------------------------------------------------------------------
# Risk flags
# ---------------------------------------------------------------------------


def compute_risk_flags(
    e: dict[str, Any], model: dict[str, Any], module_warnings: list[str]
) -> tuple[list[str], list[str]]:
    flags: list[str] = []

    if (e.get("spill_stores") or 0) > 0 or (e.get("spill_loads") or 0) > 0:
        flags.append("SPILL")

    entry_warnings = e.get("warnings") or []
    if any("C7517" in w for w in entry_warnings) or any(
        "C7517" in w for w in module_warnings
    ):
        flags.append("C7517")

    if model["exceeds_sm90_smem"]:
        flags.append("SMEM_OVERFLOW")

    sm = e.get("setmaxnreg") or {"dec": {}, "inc": {}}
    inc = sm.get("inc") or {}
    dec = sm.get("dec") or {}
    maxnreg = e.get("maxnreg")
    unbalanced = False
    if inc and not dec:
        unbalanced = True
    elif maxnreg is not None and inc and max(int(k) for k in inc) > maxnreg and not dec:
        unbalanced = True
    if unbalanced:
        flags.append("SETMAXNREG_UNBALANCED")

    if (
        model["theoretical_ctas_per_sm"] == 1
        and model["ctas_per_sm_regs"] == 1
        and min(model["ctas_per_sm_smem"], model["ctas_per_sm_warps"]) > 1
    ):
        flags.append("REG_BOUND_1CTA")

    fatal = [f for f in flags if f in ("SMEM_OVERFLOW", "SETMAXNREG_UNBALANCED")]
    return flags, fatal


# ---------------------------------------------------------------------------
# Top-level audit
# ---------------------------------------------------------------------------


def audit_ptx(
    ptx_path: str | Path, ptxas: str | None = None, dyn_smem: int = 0
) -> dict[str, Any]:
    ptx_path = Path(ptx_path)
    if ptxas is None:
        ptxas = _default_ptxas()

    proc = run_ptxas(ptx_path, ptxas)
    ptxas_entries, warnings = parse_ptxas_stderr(proc.stderr or "")

    text = ptx_path.read_text()
    src_entries = parse_ptx_source(text)

    # Union of entry names from ptxas and from the PTX source.
    names: list[str] = []
    for n in list(ptxas_entries) + list(src_entries):
        if n not in names:
            names.append(n)

    entries: list[dict[str, Any]] = []
    all_flags: set[str] = set()
    fatal_count = 0
    for name in names:
        pe = ptxas_entries.get(name, {})
        se = src_entries.get(name, {})
        e: dict[str, Any] = {
            "name": name,
            "registers": pe.get("registers"),
            "barriers": pe.get("barriers"),
            "stack_frame": pe.get("stack_frame"),
            "spill_stores": pe.get("spill_stores", 0),
            "spill_loads": pe.get("spill_loads", 0),
            "smem_static": pe.get("smem_static", 0),
            "cmem": pe.get("cmem", 0),
            "maxnreg": se.get("maxnreg"),
            "maxntid": se.get("maxntid"),
            "threads": se.get("threads"),
            "minnctapersm": se.get("minnctapersm"),
            "setmaxnreg": se.get("setmaxnreg", {"dec": {}, "inc": {}}),
            "has_wgmma": se.get("has_wgmma", False),
            "wgmma_count": se.get("wgmma_count", 0),
            "has_cp_async_bulk_tensor": se.get("has_cp_async_bulk_tensor", False),
            "cp_async_bulk_tensor_count": se.get("cp_async_bulk_tensor_count", 0),
            "has_cp_async_bulk": se.get("has_cp_async_bulk", False),
            "cp_async_bulk_count": se.get("cp_async_bulk_count", 0),
            "warnings": pe.get("warnings", []),
        }
        model = compute_hw_model(e, dyn_smem)
        e.update(model)
        flags, fatal = compute_risk_flags(e, model, warnings)
        e["risk_flags"] = flags
        e["fatal_flags"] = fatal
        all_flags.update(flags)
        if fatal:
            fatal_count += 1
        entries.append(e)

    return {
        "ptx_path": str(ptx_path),
        "ptxas": ptxas,
        "ptxas_rc": proc.returncode,
        "dyn_smem": dyn_smem,
        "hw": HW,
        "warnings": warnings,
        "entries": entries,
        "summary": {
            "entry_count": len(entries),
            "fatal_count": fatal_count,
            "flags": sorted(all_flags),
        },
    }


# ---------------------------------------------------------------------------
# Human-readable output
# ---------------------------------------------------------------------------


def _fmt_table(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"PTX: {result['ptx_path']}")
    lines.append(f"ptxas: {result['ptxas']} (rc={result['ptxas_rc']})")
    lines.append(f"dyn_smem: {result['dyn_smem']}")
    if result["warnings"]:
        lines.append("warnings:")
        for w in result["warnings"]:
            lines.append(f"  ptxas warning : {w}")
    lines.append("")
    header = (
        f"{'entry':<40} {'regs':>5} {'maxnreg':>7} {'threads':>7} "
        f"{'smem':>7} {'w/cta':>5} {'CTAs(r/s/w)':>11} {'occ%':>5}  flags"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for e in result["entries"]:
        ctas = f"{e['ctas_per_sm_regs']}/{e['ctas_per_sm_smem']}/{e['ctas_per_sm_warps']}"
        lines.append(
            f"{e['name']:<40} "
            f"{str(e['registers']):>5} "
            f"{str(e['maxnreg']):>7} "
            f"{str(e['threads']):>7} "
            f"{e['smem_total']:>7} "
            f"{e['warps_per_cta']:>5} "
            f"{ctas:>11} "
            f"{e['occupancy_pct']:>5}  "
            f"{','.join(e['risk_flags'])}"
        )
    s = result["summary"]
    lines.append("")
    lines.append(
        f"summary: entries={s['entry_count']} fatal={s['fatal_count']} "
        f"flags={s['flags']}"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ptx_path", help="Path to the sm_90a PTX file")
    ap.add_argument(
        "--ptxas",
        default=None,
        help="Path to ptxas (default: auto-detect)",
    )
    ap.add_argument("--dyn-smem", type=int, default=0, help="Dynamic smem bytes")
    ap.add_argument("--json", action="store_true", help="Emit JSON")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on ptxas failure or fatal/SPILL flags",
    )
    args = ap.parse_args(argv)

    ptxas = args.ptxas or _default_ptxas()
    result = audit_ptx(args.ptx_path, ptxas=ptxas, dyn_smem=args.dyn_smem)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_fmt_table(result))

    if args.strict:
        s = result["summary"]
        bad = {"SPILL", "SMEM_OVERFLOW", "SETMAXNREG_UNBALANCED"}
        if (
            result["ptxas_rc"] != 0
            or s["fatal_count"] > 0
            or bad.intersection(s["flags"])
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
