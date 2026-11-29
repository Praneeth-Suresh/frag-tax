"""Capture code, tested on CPU against a fake ``torch.cuda.memory`` (see tests/fake_torch.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from frag_tax.capture.convert import RingBufferOverflowError
from frag_tax.capture.metadata import collect_metadata, driver_version, repo_git_sha
from frag_tax.capture.recorder import CaptureConfig, TraceRecorder
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.trace.io import read_trace
from frag_tax.trace.schema import EventKind
from frag_tax.units import MiB
from tests.fake_torch import FakeTorch


def drive(ft: FakeTorch, rec: TraceRecorder | None, steps: int = 6) -> None:
    keep = []
    for step in range(steps):
        hs = [ft.malloc((step + 1) * MiB + 512 * i, i % 2) for i in range(5)]
        for h in hs[:3]:
            ft.mem.free(h)
        keep += hs[3:]
        if step == 2:
            ft.cuda.empty_cache()
        h = ft.malloc(12 * MiB)
        ft.mem.free(h, defer=True)
        ft.mem.complete(h)
        if rec:
            rec.step(step)


@pytest.mark.parametrize("conf", ["", "expandable_segments:True", "max_split_size_mb:40"])
def test_recorded_trace_replays_with_no_mismatch_including_initial_state(conf: str, tmp_path: Path) -> None:
    ft = FakeTorch(conf)
    pre = [
        ft.malloc(5 * MiB),
        ft.malloc(100),
        ft.malloc(30 * MiB, 1),
    ]  # live before recording starts
    ft.mem.free(pre[0])
    rec = TraceRecorder(CaptureConfig(max_entries=10_000, checkpoint_every=2), ft, {"k": "v"})
    with rec:
        drive(ft, rec)
    path = rec.save(tmp_path / "t.ftrace")
    tr = read_trace(path)
    assert tr.initial and len(tr.checkpoints) == 3
    assert any(e.kind is EventKind.EMPTY_CACHE for e in tr.events)
    res = replay(tr, NativeAllocator(conf), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""
    assert res.checkpoints_checked == 3
    assert tr.meta["workload_config"] == {"k": "v"} and tr.meta["torch_version"] == "2.15.0+fake"


def test_recorder_calls_pinned_api_and_restores_empty_cache() -> None:
    ft = FakeTorch()
    orig = ft.cuda.empty_cache
    rec = TraceRecorder(CaptureConfig(stack_level="all", stacks="all", max_entries=5000), ft)
    rec.start()
    assert ft.cuda.empty_cache is not orig
    first = ft.mem.calls[0]
    assert first["enabled"] == "all" and first["context"] == "all" and first["stacks"] == "all"
    assert first["max_entries"] == 5000 and first["clear_history"] is True
    rec.stop()
    assert ft.cuda.empty_cache is orig and ft.mem.calls[-1]["enabled"] is None
    assert TraceRecorder(CaptureConfig(), FakeTorch()).cfg.stack_level == "none"


def test_default_stack_level_is_cheap() -> None:
    ft = FakeTorch()
    TraceRecorder(CaptureConfig(), ft).start()
    assert ft.mem.calls[0]["context"] is None


def test_ring_buffer_overflow_detected_not_silently_accepted() -> None:
    ft = FakeTorch()
    rec = TraceRecorder(CaptureConfig(max_entries=1000), ft)
    rec.cfg = rec.cfg.model_copy(update={"max_entries": 1000})
    rec.start()
    ft.mem.max_entries = 20  # simulate a tiny ring buffer
    rec.cfg = rec.cfg.model_copy(update={"max_entries": 20})
    drive(ft, None)
    with pytest.raises(RingBufferOverflowError):
        rec.stop()


def test_stop_before_start_and_save_before_stop() -> None:
    rec = TraceRecorder(CaptureConfig(), FakeTorch())
    with pytest.raises(RuntimeError, match="before start"):
        rec.stop()
    with pytest.raises(RuntimeError, match="nothing recorded"):
        rec.save("x")


def test_exception_inside_with_block_is_not_masked() -> None:
    ft = FakeTorch()
    orig = ft.cuda.empty_cache
    with pytest.raises(ZeroDivisionError), TraceRecorder(CaptureConfig(), ft):
        1 / 0
    assert ft.cuda.empty_cache is orig


def test_checkpoint_every_zero_disables_stats() -> None:
    ft = FakeTorch()
    rec = TraceRecorder(CaptureConfig(checkpoint_every=0), ft)
    with rec:
        drive(ft, rec, 3)
    assert rec.trace is not None and rec.trace.checkpoints == []


def test_metadata_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    m = collect_metadata(FakeTorch(), {"a": 1})
    for key in (
        "torch_version",
        "torch_git_version",
        "cuda_version",
        "driver_version",
        "gpu_name",
        "gpu_total_memory",
        "PYTORCH_CUDA_ALLOC_CONF",
        "world_size",
        "rank",
        "workload_config",
        "repo_git_sha",
        "timestamp_utc",
    ):
        assert key in m
    assert m["world_size"] == 4 and m["rank"] == 2 and m["alloc_conf"] == "expandable_segments:True"
    assert m["gpu_total_memory"] == 80 * 2**30 and m["torch_git_version"] == "deadbeef"
    assert repo_git_sha() is None or len(repo_git_sha() or "") == 40
    assert driver_version() is None or isinstance(driver_version(), str)


def test_metadata_without_cuda() -> None:
    ft = FakeTorch()
    ft.cuda.is_available = lambda: False
    m = collect_metadata(ft)
    assert m["gpu_name"] is None and m["gpu_total_memory"] is None


def test_metadata_tolerates_missing_git_and_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def boom(*a: object, **k: object) -> None:
        raise OSError("no such binary")

    monkeypatch.setattr(subprocess, "run", boom)
    assert repo_git_sha() is None and driver_version() is None


def test_checkpoint_right_before_empty_cache_is_placed_before_the_release() -> None:
    """Regression: ``empty_cache()`` replaced the checkpoint tag with its own, so the checkpoint landed on
    the first event *after* the release and ``validate`` compared the pre-release stats (50 MiB reserved)
    with the post-release state (30 MiB)."""
    from frag_tax.sim.engine import ReplayOptions, replay
    from frag_tax.sim.native import NativeAllocator
    from frag_tax.units import MiB

    ft = FakeTorch("")
    rec = TraceRecorder(CaptureConfig(max_entries=10_000, checkpoint_every=0), ft)
    with rec:
        a = ft.malloc(5 * MiB)
        ft.malloc(30 * MiB)
        ft.mem.free(a)
        rec.checkpoint(1)  # reserved: 20 + 30 MiB
        ft.cuda.empty_cache()  # releases the 20 MiB segment
        ft.malloc(3 * MiB)
    tr = rec.trace
    assert tr is not None
    kinds = [e.kind.name for e in tr.events]
    (cp,) = tr.checkpoints
    assert (
        cp.reserved_bytes == 50 * MiB and kinds[cp.event_index] == "SEGMENT_FREE"
    )  # the start of the release
    res = replay(tr, NativeAllocator(""), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""
    assert res.checkpoints_checked == 1


def test_empty_cache_keeps_the_current_metadata_after_it_returns() -> None:
    ft = FakeTorch("")
    rec = TraceRecorder(CaptureConfig(checkpoint_every=0), ft)
    with rec:
        rec.checkpoint(4)
        ft.cuda.empty_cache()
        assert ft.mem.metadata == "ftax:cp:4"
