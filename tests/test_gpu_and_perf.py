"""GPU-only validation (auto-skipped without CUDA), API-compatibility checks, and a throughput floor."""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import pytest

from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.gpu
def test_micro_benchmarks_match_pre_registered_predictions(tmp_path: Path) -> None:
    """The first cluster job: every op of every case equals the committed prediction."""
    from frag_tax.microbench.gpu_runner import main

    assert main(["--predictions", str(ROOT / "predictions"), "--out", str(tmp_path / "r.json")]) == 0


@pytest.mark.gpu
def test_validate_a_real_recorded_trace(tmp_path: Path) -> None:
    import torch

    from frag_tax.capture.recorder import CaptureConfig, TraceRecorder

    rec = TraceRecorder(CaptureConfig(max_entries=100_000, checkpoint_every=1), torch)
    keep = []
    with rec:
        for i in range(12):
            keep.append(torch.empty((i + 1) * 1_000_003, dtype=torch.uint8, device="cuda"))
            rec.step(i)
            if i % 3 == 0:
                keep.pop(0)
        torch.cuda.empty_cache()
    assert rec.trace is not None
    conf = rec.trace.meta.get("alloc_conf", "")
    res = replay(rec.trace, NativeAllocator(conf), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""


def test_recorder_arguments_match_the_installed_torch_signature() -> None:
    """If torch is installed, the kwargs we pass exist in its ``_record_memory_history`` (pinned: 2.15)."""
    torch = pytest.importorskip("torch")
    mem = torch.cuda.memory
    params = inspect.signature(mem._record_memory_history_impl).parameters
    for name in ("enabled", "context", "stacks", "max_entries", "clear_history"):
        assert name in params, f"torch.cuda.memory._record_memory_history lost the {name!r} argument"
    for fn in ("_snapshot", "_dump_snapshot", "_set_memory_metadata", "_get_memory_metadata"):
        assert callable(getattr(mem, fn))


@pytest.mark.slow
def test_replay_throughput_floor() -> None:
    """Replaying hundreds of thousands of events must take seconds, not minutes."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("bench_replay", ROOT / "scripts" / "bench_replay.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_replay"] = mod
    spec.loader.exec_module(mod)
    tr = mod.make_trace(60_000)
    t0 = time.perf_counter()
    replay(tr, NativeAllocator("", debug=False), ReplayOptions(frag_samples=50))
    rate = len(tr.events) / (time.perf_counter() - t0)
    assert rate > 20_000, f"only {rate:.0f} events/s"
