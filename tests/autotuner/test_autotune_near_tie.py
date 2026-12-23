"""Settling near-tied tactics with tie_tolerance and reconfirm_margin."""

import json
from pathlib import Path
import sys

import pytest
import torch

from flashinfer import autotune
from flashinfer.autotuner import AutoTuner, TuningConfig
from flashinfer.autotuner import autotuner as autotuner_module

from .distributed_utils import run_rank_workers
from .utils import DummyRunner, reset_autotuner

INPUTS = [torch.empty((16, 32), dtype=torch.float32)]


@pytest.fixture
def same_environment(monkeypatch):
    monkeypatch.setattr(
        autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
    )


def _saved_selection(path):
    saved = json.loads(path.read_text())
    entries = [v for k, v in saved.items() if not k.startswith("_")]
    assert len(entries) == 1
    return entries[0][3]


def _choose(
    monkeypatch,
    times,
    *,
    tuning_config=None,
    cache_path=None,
    **autotune_kwargs,
):
    """Tune with each tactic's measurements in call order (the last repeats;
    an exception is raised by its call). Returns (tactic, profiled tactics)
    or (tactic, profiled tactics, selection_record) when cache_path is set."""
    remaining = {tactic: list(seq) for tactic, seq in times.items()}
    calls = []

    def profile(self, runner, inputs, tactic, *args, **kwargs):
        calls.append(tactic)
        seq = remaining[tactic]
        value = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=tuple(times))
    config = TuningConfig() if tuning_config is None else tuning_config
    cache_kw = {"cache": str(cache_path)} if cache_path is not None else {}
    with autotune(True, **cache_kw, **autotune_kwargs):
        _, tactic = tuner.choose_one("near_tie_op", [runner], config, INPUTS)
    if cache_path is not None:
        return tactic, calls, _saved_selection(cache_path)
    return tactic, calls


@pytest.mark.parametrize(
    "times, tolerance, kept, retimed",
    [
        # Without a tolerance the fastest stands.
        ({0: [1.003], 1: [1.0], 2: [1.001]}, 0, 1, []),
        # 0 and 2 are within 0.5% of the fastest, 1, and 3 is not: the earliest
        # is re-timed against 1, alternating over two rounds, and kept.
        ({0: [1.004], 1: [1.0], 2: [1.002], 3: [1.5]}, 0.005, 0, [0, 1, 1, 0]),
        # Within the tolerance by chance: it re-times 2% slower.
        ({0: [1.004, 1.02], 1: [1.0]}, 0.005, 1, [0, 1, 1, 0]),
        # The fastest comes first, or wins clearly: nothing is re-timed.
        ({0: [1.0], 1: [1.002], 2: [1.1]}, 0.005, 0, []),
        ({0: [1.2], 1: [1.0], 2: [1.1]}, 0.005, 1, []),
        # A contender whose re-timing fails, out of memory included, is not kept.
        ({0: [1.001, RuntimeError("lost")], 1: [1.0]}, 0.005, 1, [0, 1, 1, 0]),
        (
            {0: [1.001, torch.cuda.OutOfMemoryError("re-timing")], 1: [1.0]},
            0.005,
            1,
            [0, 1, 1, 0],
        ),
    ],
)
def test_near_tie_settling(monkeypatch, times, tolerance, kept, retimed):
    tactic, calls = _choose(monkeypatch, times, tie_tolerance=tolerance)
    assert tactic == kept
    assert calls == [*times, *retimed]


def test_at_most_four_contenders_are_re_timed(monkeypatch):
    count = AutoTuner._TIE_MAX_CONTENDERS + 2
    fastest = count - 1
    # Every tactic before the fastest, the last one, measures within the
    # tolerance once and re-times outside it.
    times = {t: [1.003, 1.02] for t in range(fastest)}
    times[fastest] = [1.0]

    tactic, calls = _choose(monkeypatch, times, tie_tolerance=0.005)
    assert tactic == fastest
    expected = []
    for t in range(AutoTuner._TIE_MAX_CONTENDERS):
        expected += [t, fastest, fastest, t]
    assert calls[count:] == expected


def test_tie_tolerance_is_inherited_and_validated():
    tuner = reset_autotuner()
    with autotune(True, tie_tolerance=0.01):
        with autotune(True, cuda_graph_profile_replays=2):
            assert tuner._tie_tolerance == 0.01
        with autotune(True, tie_tolerance=0):
            assert tuner._tie_tolerance == 0
    assert tuner._tie_tolerance == 0
    for bad in (-0.01, 1.0, float("nan")):
        with pytest.raises(ValueError), autotune(True, tie_tolerance=bad):
            pass


@pytest.mark.parametrize(
    "times, margin, kept, retimed",
    [
        # Disabled by default: fastest from the initial sweep stands.
        ({0: [1.05], 1: [1.0], 2: [1.2]}, 0.0, 1, []),
        # Reverse-order drift: later tactic (1) falsely fastest; earlier (0) wins ABBA.
        ({0: [1.04, 0.99, 0.99], 1: [1.0, 1.05, 1.05]}, 0.05, 0, [1, 0, 0, 1]),
        # Forward-order drift: earlier tactic (0) falsely fastest; later (1) wins ABBA.
        ({0: [1.0, 1.05, 1.05], 1: [1.04, 0.98, 0.98]}, 0.05, 1, [0, 1, 1, 0]),
        # Clear winner: no contender within margin, zero extra measurements.
        ({0: [1.2], 1: [1.0], 2: [1.06]}, 0.05, 1, []),
        # Three-way pool runs ABCCBA ordered by (initial_time, enumeration_index).
        (
            {0: [1.03, 1.02], 1: [1.0, 1.04], 2: [1.02, 0.97], 3: [1.5]},
            0.05,
            2,
            [1, 2, 0, 0, 2, 1],
        ),
        # Single contender failure during reconfirmation disqualifies only that contender.
        ({0: [1.0, 1.02], 1: [1.02, RuntimeError("lost")]}, 0.05, 0, [0, 1, 1, 0]),
        (
            {
                0: [1.0, torch.cuda.OutOfMemoryError("oom")],
                1: [1.02, 1.01],
            },
            0.05,
            1,
            [0, 1, 1, 0],
        ),
        # Every candidate in the pool failing falls back to the initial sweep.
        (
            {
                0: [1.0, RuntimeError("oom0")],
                1: [1.02, RuntimeError("oom1")],
                2: [1.5],
            },
            0.05,
            0,
            [0, 1, 1, 0],
        ),
    ],
)
def test_reconfirm_near_fastest(monkeypatch, times, margin, kept, retimed):
    tactic, calls = _choose(monkeypatch, times, reconfirm_margin=margin)
    assert tactic == kept
    assert calls == [*times, *retimed]


def test_reconfirm_caps_contenders_and_breaks_ties_by_index(monkeypatch):
    # Fastest is tactic 5; tactics 1..4 all sit at 1.03, so tie-breaking picks 1, 2, 3.
    times = {
        0: [1.04, 0.90],  # slightly slower than 1.03, must be excluded by cap
        1: [1.03, 1.02],
        2: [1.03, 0.99],
        3: [1.03, 1.01],
        4: [1.03, 0.91],  # excluded by cap (fourth tied contender)
        5: [1.00, 1.05],
    }
    tactic, calls = _choose(monkeypatch, times, reconfirm_margin=0.05)
    assert tactic == 2
    assert calls == [*times, 5, 1, 2, 3, 3, 2, 1, 5]


def test_reconfirm_isolates_pool_from_phase1_thermal_drift(
    monkeypatch, tmp_path, same_environment
):
    # Non-pool tactic 2 measured 1.12 in phase 1. Between phases clocks drop so
    # pool [0, 1] re-times at 1.25 and 1.20. Tactic 2 must NOT falsely win.
    times = {
        0: [1.00, 1.25],
        1: [1.04, 1.20],
        2: [1.12],
    }
    tactic, calls, selection = _choose(
        monkeypatch,
        times,
        reconfirm_margin=0.05,
        cache_path=tmp_path / "configs.json",
    )
    assert tactic == 1
    assert calls == [0, 1, 2, 0, 1, 1, 0]
    assert selection == {
        "time_ms": 1.2,
        "runner_up_ms": 1.25,
        "margin": round(1.25 / 1.2 - 1.0, 6),
        "candidates": 3,
    }


def test_reconfirm_single_survivor_records_pool_only_metadata(
    monkeypatch, tmp_path, same_environment
):
    # Non-pool tactic 2 measured 1.12 in phase 1 (below reconfirmed survivor 1.20).
    # Metadata must remain pool-only (runner_up_ms/margin = None) rather than
    # synthesizing a fake negative margin against a stale phase-1 measurement.
    times = {
        0: [1.00, RuntimeError("boom")],
        1: [1.03, 1.20],
        2: [1.12],
    }
    tactic, _, selection = _choose(
        monkeypatch,
        times,
        reconfirm_margin=0.05,
        cache_path=tmp_path / "configs.json",
    )
    assert tactic == 1
    assert selection == {
        "time_ms": 1.2,
        "runner_up_ms": None,
        "margin": None,
        "candidates": 2,
    }


def test_reconfirm_margin_and_tie_tolerance_order(
    monkeypatch, tmp_path, same_environment
):
    # Phase 1 picks 2 as fastest (1.00) with 0 at 1.04. Unbiased reconfirmation
    # flips the pool to 0=1.002, 2=1.000; tie_tolerance=0.01 then settles the
    # remaining 0.2% gap in favor of earlier-enumerated 0 with negative margin.
    times = {
        0: [1.04, 1.002, 1.002, 1.002],
        1: [1.50],
        2: [1.00, 1.000, 1.000, 1.000],
    }
    tactic, calls, selection = _choose(
        monkeypatch,
        times,
        reconfirm_margin=0.05,
        tie_tolerance=0.01,
        cache_path=tmp_path / "configs.json",
    )
    assert tactic == 0
    assert calls == [0, 1, 2, 2, 0, 0, 2, 0, 2, 2, 0]
    assert selection["time_ms"] == 1.002
    assert selection["runner_up_ms"] == 1.0
    assert selection["margin"] < 0
    assert selection["candidates"] == 3


def test_reconfirm_margin_inheritance_config_and_validation(monkeypatch):
    tuner = reset_autotuner()
    with autotune(True, reconfirm_margin=0.05):
        with autotune(True, cuda_graph_profile_replays=2):
            assert tuner._override_reconfirm_margin == 0.05
        with autotune(True, reconfirm_margin=0.0):
            assert tuner._override_reconfirm_margin == 0.0
    assert tuner._override_reconfirm_margin is None

    # TuningConfig.reconfirm_margin is used when context does not override it.
    times = {0: [1.0, 1.05], 1: [1.03, 0.99]}
    tactic, calls = _choose(
        monkeypatch, times, tuning_config=TuningConfig(reconfirm_margin=0.05)
    )
    assert tactic == 1
    assert calls == [0, 1, 0, 1, 1, 0]

    # Explicit context reconfirm_margin=0 overrides TuningConfig.
    tactic, calls = _choose(
        monkeypatch,
        times,
        tuning_config=TuningConfig(reconfirm_margin=0.05),
        reconfirm_margin=0.0,
    )
    assert tactic == 0
    assert calls == [0, 1]

    for bad in (-0.01, 1.0, float("nan")):
        with pytest.raises(ValueError), autotune(True, reconfirm_margin=bad):
            pass
        with pytest.raises(ValueError):
            TuningConfig(reconfirm_margin=bad)


def test_override_stack_four_tuple_compatibility():
    tuner = reset_autotuner()
    stack = tuner._get_override_stack()
    # flashinfer/mla/_core.py may push a 4-tuple when the stack was empty.
    stack.append((None, False, None, 0.01))
    try:
        assert tuner._tuning_overrides_active is False
        assert tuner._tie_tolerance == 0.01
        assert tuner._override_reconfirm_margin is None
        with autotune(True, reconfirm_margin=0.05):
            assert tuner._tie_tolerance == 0.01
            assert tuner._override_reconfirm_margin == 0.05
        assert tuner._override_reconfirm_margin is None
    finally:
        stack.pop()
    assert stack == []


_DIST_WORKER = r"""
import datetime, os
import torch
import torch.distributed as dist
from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)
from flashinfer.autotuner.autotuner import _TuningGroupError

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
dist.init_process_group(
    "gloo",
    init_method="file://" + os.environ["STORE"],
    rank=rank,
    world_size=world,
    timeout=datetime.timedelta(seconds=25),
)
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.empty_cache = lambda: None
set_autotune_process_group(dist.group.WORLD)

calls = []
remaining = {}


class Runner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [0, 1]

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


def fake_profile(self, runner, inputs, tactic, *args, **kwargs):
    calls.append(tactic)
    seq = remaining[tactic]
    local_time = seq.pop(0) if len(seq) > 1 else seq[0]
    t = torch.tensor([local_time], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.item() / world


AutoTuner._profile_single_kernel = fake_profile

try:
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    for case in (
        "reconfirm_mismatch",
        "tie_mismatch",
        "reconfirm_agree",
        "reconfirm_int_float_agree",
    ):
        calls.clear()
        if case == "reconfirm_agree":
            # Skewed per-rank initial timings reduce to 0=1.00, 1=1.04;
            # alternating ABBA reconfirmation reduces to 0=1.05, 1=0.98 -> tactic 1.
            remaining = (
                {0: [0.90, 1.00], 1: [1.04, 0.96]}
                if rank == 0
                else {0: [1.10, 1.10], 1: [1.04, 1.00]}
            )
            rm, tt = 0.05, 0.0
            expect_fail = False
        elif case == "reconfirm_int_float_agree":
            # int 0 on rank 0 and float 0.0 on rank 1 must agree cleanly.
            remaining = {0: [1.0], 1: [1.02]}
            rm, tt = (0 if rank == 0 else 0.0), (0 if rank == 1 else 0.0)
            expect_fail = False
        elif case == "reconfirm_mismatch":
            remaining = {0: [1.0], 1: [1.02]}
            rm, tt = (0.0 if rank == 0 else 0.05), 0.0
            expect_fail = True
        else:
            remaining = {0: [1.0], 1: [1.02]}
            rm, tt = 0.0, (0.0 if rank == 0 else 0.05)
            expect_fail = True

        tuner = AutoTuner(warmup=1, repeat=1)
        AutoTuner._instance = tuner
        runner = Runner()
        failed = False
        try:
            with autotune(True, reconfirm_margin=rm, tie_tolerance=tt):
                _, tactic = tuner.choose_one(f"dist_{case}", [runner], TuningConfig(), inputs)
        except _TuningGroupError as exc:
            failed = True
            assert "mismatch" in str(exc), str(exc)

        assert failed == expect_fail, (rank, case, failed)
        if expect_fail:
            assert not calls, (rank, case, calls)
        elif case == "reconfirm_int_float_agree":
            assert tactic == 0, (rank, case, tactic)
            assert calls == [0, 1], (rank, case, calls)
        else:
            assert tactic == 1, (rank, case, tactic)
            assert calls == [0, 1, 0, 1, 1, 0], (rank, case, calls)
        dist.barrier()
        print("OK", rank, case, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_distributed_reconfirm_and_tie_phase_agreement(tmp_path):
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _DIST_WORKER]] * 2,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
        CUDA_VISIBLE_DEVICES="",
        STORE=str(tmp_path / "rendezvous"),
        FLASHINFER_AUTOTUNER_LOAD_FROM_FILE="0",
    )
    for rank, output in enumerate(outputs):
        for case in (
            "reconfirm_mismatch",
            "tie_mismatch",
            "reconfirm_agree",
            "reconfirm_int_float_agree",
        ):
            assert f"OK {rank} {case}" in output, diagnostic
