"""Replay engine behaviour: inference rules, OOM handling, validation and mismatch reports."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

import frag_tax.sim.policies  # noqa: F401
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayError, ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import create_policy
from frag_tax.sim.record import record_with_native
from frag_tax.sim.trace_inference import sync_inferred_mask as _sync_inferred_mask
from frag_tax.trace import synthetic
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Checkpoint, Event, EventKind, InitialBlock, InitialSegment, Trace
from frag_tax.trace.validate import validate_trace
from frag_tax.units import MiB
from tests.fake_torch import FakeTorch


def test_replay_basic_result_fields() -> None:
    b = TraceBuilder()
    b.alloc("a", 5 * MiB)
    b.alloc("b", 3 * MiB)
    b.free("a")
    res = replay(b.build(), NativeAllocator(""), ReplayOptions(frag_samples=5))
    assert res.peak_reserved == 20 * MiB and res.peak_allocated == 8 * MiB and res.peak_requested == 8 * MiB
    assert res.final_reserved == 20 * MiB and res.n_events == 4 and res.n_oom == 0
    assert len(res.reserved) == len(res.event_index) == 5 and res.peak_event_index == 0
    assert res.frag_index and all(0 <= x <= 1 for x in res.external_fragmentation())
    assert res.policy_stats["num_ooms"] == 0


def test_replay_without_free_completed_frees_immediately() -> None:
    b = TraceBuilder(completed=False)
    b.alloc("a", 5 * MiB)
    b.free("a")
    b.alloc("c", 5 * MiB)
    res = replay(b.build(), NativeAllocator(""))
    assert res.peak_reserved == 20 * MiB


def test_on_oom_stop_and_skip() -> None:
    b = TraceBuilder()
    b.alloc("a", 30 * MiB)
    b.alloc("big", 50 * MiB)
    b.free("big")  # its free must be ignored when the alloc was dropped
    b.alloc("c", 5 * MiB)
    b.free("a")
    tr = b.build()
    dev = DeviceModel(capacity_bytes=64 * MiB)
    stop = replay(tr, NativeAllocator("", dev), ReplayOptions(on_oom="stop"))
    assert stop.first_oom_index == 1 and stop.n_oom == 1 and len(stop.reserved) == 2
    skip = replay(tr, NativeAllocator("", dev), ReplayOptions(on_oom="skip"))
    assert skip.n_oom == 1 and skip.n_dropped_allocs == 1 and skip.peak_reserved == 50 * MiB
    # a completed-pairs trace: dropped frees are discarded for both events
    assert skip.n_events == 7


def test_private_pools_error_or_skip() -> None:
    tr = Trace([Event(1, EventKind.ALLOC, 0, 16, 100, pool="1:2")])
    with pytest.raises(ReplayError, match="pool 1:2"):
        replay(tr, NativeAllocator(""))
    res = replay(tr, NativeAllocator(""), ReplayOptions(private_pools="skip"))
    assert res.n_skipped_pool == 1 and res.peak_reserved == 0


def test_double_alloc_address_is_an_error() -> None:
    tr = Trace([Event(1, EventKind.ALLOC, 0, 16, 100), Event(2, EventKind.ALLOC, 0, 16, 100)])
    with pytest.raises(ReplayError, match="allocated twice"):
        replay(tr, NativeAllocator(""))


def test_validate_requires_native() -> None:
    with pytest.raises(ReplayError, match="pytorch_native"):
        replay(Trace(), create_policy("buddy"), ReplayOptions(validate=True))


def test_sync_inference_mask() -> None:

    def fc(a: int) -> Event:
        return Event(1, EventKind.FREE_COMPLETED, 0, a, 1)

    seq = [
        fc(1),
        fc(2),
        Event(1, EventKind.SEGMENT_FREE, 0, 1, 1),
        fc(3),
        Event(1, EventKind.ALLOC, 0, 9, 1),
        fc(4),
        Event(1, EventKind.OOM, 0, 0, 1),
    ]
    assert _sync_inferred_mask(seq) == [True, True, False, False, False, True, False]
    fr = Event(1, EventKind.FREE_REQUESTED, 0, 7, 1)
    imm = [fr, fc(7), Event(1, EventKind.OOM, 0, 0, 1)]  # an immediate free is an input, not a sync
    assert _sync_inferred_mask(imm) == [False, False, False]


def make_fake_with_sync_and_empty(conf: str = "") -> Trace:
    from frag_tax.capture.recorder import CaptureConfig, TraceRecorder

    ft = FakeTorch(conf, capacity=64 * MiB)
    rec = TraceRecorder(CaptureConfig(max_entries=10_000), ft)
    with rec:
        a = ft.malloc(30 * MiB)
        ft.mem.free(a, defer=True)  # pending: cannot be reused
        tmp = ft.malloc(MiB)  # something between the free and the sync
        ft.mem.free(tmp)
        b = ft.malloc(40 * MiB)  # triggers sync + release + retry
        ft.mem.free(b)
        ft.cuda.empty_cache()
        c = ft.malloc(5 * MiB)
        ft.mem.free(c)
        try:
            ft.malloc(100 * MiB)  # OOM
        except Exception:
            pass
    assert rec.trace is not None
    return rec.trace


def test_sync_empty_cache_and_oom_probe_validate_cleanly() -> None:
    tr = make_fake_with_sync_and_empty()
    kinds = {e.kind for e in tr.events}
    assert {
        EventKind.OOM,
        EventKind.EMPTY_CACHE,
        EventKind.SEGMENT_FREE,
        EventKind.FREE_COMPLETED,
    } <= kinds
    res = replay(tr, NativeAllocator("", DeviceModel(capacity_bytes=64 * MiB)), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""
    assert res.n_oom == 1
    other = replay(tr, create_policy("buddy"), ReplayOptions())  # non-native: OOM events are skipped
    assert other.n_oom == 0


def test_oom_probe_success_is_a_mismatch() -> None:
    ev = [
        Event(1, EventKind.SEGMENT_ALLOC, 0, 0x1000, 30 * MiB),
        Event(2, EventKind.ALLOC, 0, 0x1000, 30 * MiB),
        Event(3, EventKind.OOM, 0, 123, 100 * MiB),
    ]
    tr = Trace(ev)
    ok = replay(tr, NativeAllocator("", DeviceModel(capacity_bytes=64 * MiB)), ReplayOptions(validate=True))
    assert ok.mismatch is None and ok.n_oom == 1
    res = replay(
        tr,
        NativeAllocator("", DeviceModel(capacity_bytes=10 * 2**30)),
        ReplayOptions(validate=True),
    )
    assert res.mismatch is not None and "failed on the real device" in res.mismatch.what


def corrupt(tr: Trace, idx: int, **changes: Any) -> Trace:
    ev = list(tr.events)
    ev[idx] = dataclasses.replace(ev[idx], **changes)
    return dataclasses.replace(tr, events=ev)


def test_validate_reports_first_divergence_with_state_dump() -> None:
    ft = FakeTorch()
    from frag_tax.capture.recorder import CaptureConfig, TraceRecorder

    rec = TraceRecorder(CaptureConfig(max_entries=10_000), ft)
    with rec:
        for i in range(6):
            ft.malloc((i + 1) * MiB)
    tr = rec.trace
    assert tr is not None
    seg_i = next(i for i, e in enumerate(tr.events) if e.kind is EventKind.SEGMENT_ALLOC)
    bad = replay(
        corrupt(tr, seg_i, size=tr.events[seg_i].size + 2 * MiB),
        NativeAllocator(""),
        ReplayOptions(validate=True),
    )
    assert bad.mismatch is not None and bad.mismatch.event_index == seg_i
    text = bad.mismatch.render()
    assert (
        "first mismatch at event" in text
        and "simulated segments" in text
        and "trace-derived segments" in text
    )
    alloc_i = next(i for i, e in enumerate(tr.events) if e.kind is EventKind.ALLOC and i > seg_i + 2)
    bad2 = replay(
        corrupt(tr, alloc_i, addr=tr.events[alloc_i].addr + 4096),
        NativeAllocator(""),
        ReplayOptions(validate=True),
    )
    assert bad2.mismatch is not None and "offset" in bad2.mismatch.what
    ev = list(tr.events)
    del ev[seg_i]
    bad3 = replay(dataclasses.replace(tr, events=ev), NativeAllocator(""), ReplayOptions(validate=True))
    assert bad3.mismatch is not None and "number of allocator output events" in bad3.mismatch.what


def test_segment_address_drift_is_detected() -> None:
    tr = record_with_native(synthetic.training_like(layers=2, iters=2), "expandable_segments:True")
    maps = [i for i, e in enumerate(tr.events) if e.kind is EventKind.SEGMENT_MAP]
    bad = corrupt(tr, maps[1], addr=tr.events[maps[1]].addr + 2 * MiB)
    res = replay(bad, NativeAllocator("expandable_segments:True"), ReplayOptions(validate=True))
    assert res.mismatch is not None and "segment address differs" in res.mismatch.what


def test_checkpoint_mismatch_is_reported() -> None:
    tr = record_with_native(synthetic.training_like(layers=2, iters=2), "", checkpoint_every=20)
    cps = list(tr.checkpoints)
    cps[1] = dataclasses.replace(cps[1], reserved_bytes=cps[1].reserved_bytes + 512)
    res = replay(dataclasses.replace(tr, checkpoints=cps), NativeAllocator(""), ReplayOptions(validate=True))
    assert (
        res.mismatch is not None
        and "checkpoint" in res.mismatch.what
        and "reserved_bytes" in res.mismatch.what
    )
    cps = [Checkpoint(5, 1, 0, 0, 0, 0)]
    res = replay(dataclasses.replace(tr, checkpoints=cps), NativeAllocator(""), ReplayOptions(validate=True))
    assert res.mismatch is not None


def test_initial_state_restore_plain_and_expandable() -> None:
    seg_plain = InitialSegment(
        0x1000_0000,
        20 * MiB,
        0,
        True,
        False,
        (
            InitialBlock(5 * MiB, 4 * MiB, "active_allocated"),
            InitialBlock(5 * MiB, 5 * MiB, "active_pending_free"),
            InitialBlock(10 * MiB, 0, "inactive"),
        ),
    )
    seg_exp = InitialSegment(
        0x2000_0000,
        40 * MiB,
        0,
        True,
        True,
        (
            InitialBlock(16 * MiB, 16 * MiB, "active_allocated"),
            InitialBlock(24 * MiB, 0, "inactive"),
        ),
    )
    seg_gap = InitialSegment(
        0x2000_0000 + 100 * MiB,
        20 * MiB,
        0,
        True,
        True,
        (InitialBlock(20 * MiB, 20 * MiB, "active_allocated"),),
    )
    small = InitialSegment(0x3000_0000, 2 * MiB, 0, False, False, (InitialBlock(2 * MiB, 0, "inactive"),))
    ev = [
        Event(1, EventKind.FREE_REQUESTED, 0, 0x1000_0000, 4 * MiB),
        Event(2, EventKind.FREE_COMPLETED, 0, 0x1000_0000, 4 * MiB),
        Event(3, EventKind.FREE_COMPLETED, 0, 0x1000_0000 + 5 * MiB, 5 * MiB),
        Event(4, EventKind.FREE_REQUESTED, 0, 0x2000_0000, 16 * MiB),
        Event(5, EventKind.FREE_COMPLETED, 0, 0x2000_0000, 16 * MiB),
    ]
    tr = Trace(ev, initial=[seg_plain, seg_exp, seg_gap, small])
    sim = NativeAllocator("expandable_segments:True")
    res = replay(tr, sim, ReplayOptions(check_every=1))
    assert res.final_reserved == sim.reserved_bytes()
    sim.check_invariants()
    plain_only = Trace(ev[:3], initial=[seg_plain, small])
    sim2 = NativeAllocator("")
    replay(plain_only, sim2, ReplayOptions(check_every=1))
    assert sim2.layout()[0][3][0][2] == "inactive" and len(sim2.layout()[0][3]) == 1  # fully merged
    # other policies treat initial live blocks as ordinary allocations
    other = replay(plain_only, create_policy("size_classes"), ReplayOptions())
    assert other.peak_reserved > 0
    bad = InitialSegment(0x10, 10 * MiB, 0, True, False, (InitialBlock(5 * MiB, 0, "inactive"),))
    with pytest.raises(ValueError, match="sum to total_size"):
        NativeAllocator("").load_initial_state([bad])
    with pytest.raises(ValueError, match="unknown block state"):
        NativeAllocator("").load_initial_state(
            [InitialSegment(0x10, MiB, 0, True, False, (InitialBlock(MiB, 1, "weird"),))]
        )


def test_implicit_empty_cache_inference_without_tags() -> None:
    ft = FakeTorch()
    a = ft.malloc(5 * MiB)
    b = ft.malloc(15 * MiB, 1)
    ft.mem.free(a)
    from frag_tax.capture.recorder import CaptureConfig, TraceRecorder

    rec = TraceRecorder(CaptureConfig(max_entries=1000), ft)
    rec.start()
    ft.mem.sim.empty_cache(0)  # an empty_cache that bypassed the tagged wrapper
    ft.mem._flush_sim([])
    ft.mem.free(b)
    ft.malloc(MiB)
    tr = rec.stop()
    res = replay(tr, NativeAllocator(""), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""
    off = replay(tr, NativeAllocator(""), ReplayOptions(validate=True, infer_sync=False))
    assert off.mismatch is not None


def test_timeline_off_and_check_invariants_option() -> None:
    tr = synthetic.training_like(layers=2, iters=2)
    res = replay(tr, NativeAllocator(""), ReplayOptions(timeline=False, frag_samples=0, check_every=10))
    assert len(res.reserved) == 0 and not res.frag_index


def test_all_policies_replay_a_synthetic_fsdp_trace() -> None:
    tr = synthetic.fsdp_like(layers=4, iters=3)
    for name in (
        "pytorch_native",
        "bestfit_global",
        "size_classes",
        "buddy",
        "learned",
        "offline_packer",
    ):
        r = replay(tr, create_policy(name), ReplayOptions(frag_samples=10))
        assert r.peak_reserved >= r.peak_allocated > 0, name


# -- pending frees completed by the allocator itself (synchronize) ----------------------------------------
def _entry(action: str, addr: int, size: int, t: int, tag: str = "") -> dict[str, Any]:
    return {"action": action, "addr": addr, "size": size, "stream": 0, "time_us": t, "user_metadata": tag}


A, B = 0x7000_0000, 0x7200_0000


def _sync_then_reuse_trace() -> Trace:
    """A real-trace shape (capacity 24 MiB): a 3 MiB block is pending (``record_stream``); a 18 MiB
    request fails cudaMalloc (20 + 2 + 18 > 24), the retry synchronizes (``FREE_COMPLETED``), releases
    both now-empty segments and allocates 18 MiB at the same address. A later request reuses it again."""
    from frag_tax.capture.convert import snapshot_to_events

    raw = [
        _entry("segment_alloc", A, 20 * MiB, 1),
        _entry("alloc", A, 3 * MiB, 1),
        _entry("free_requested", A, 3 * MiB, 2),
        _entry("segment_alloc", B, 2 * MiB, 2),
        _entry("alloc", B, 512, 2),  # something between the request and the sync
        _entry("free_requested", B, 512, 2),
        _entry("free_completed", B, 512, 2),
        _entry("free_completed", A, 3 * MiB, 3),  # caused by the allocator's synchronize
        _entry("segment_free", A, 20 * MiB, 3),
        _entry("segment_free", B, 2 * MiB, 3),
        _entry("segment_alloc", A, 18 * MiB, 3),
        _entry("alloc", A, 18 * MiB, 3),
        _entry("free_requested", A, 18 * MiB, 4),
        _entry("free_completed", A, 18 * MiB, 4),
        _entry("alloc", A, 3 * MiB, 5),
    ]
    events, _ = snapshot_to_events({"device_traces": [raw]})
    return Trace(events=events)


def test_sync_completed_block_whose_address_is_reused_replays() -> None:
    tr = _sync_then_reuse_trace()
    assert _sync_inferred_mask(tr.events)[7]  # the 3 MiB completion is read as sync-caused
    sim = NativeAllocator("", DeviceModel(capacity_bytes=24 * MiB))
    res = replay(tr, sim, ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""
    assert sim.pending_handles() == [] and res.final_reserved == 18 * MiB


def test_sync_completion_is_applied_even_when_the_model_did_not_synchronize() -> None:
    """Unlimited capacity: the model's cudaMalloc never fails, so it never synchronizes. The real device
    did, so the block must still become free (it used to stay pending for the rest of the replay)."""
    tr = _sync_then_reuse_trace()
    sim = NativeAllocator("")
    res = replay(tr, sim, ReplayOptions())
    assert sim.pending_handles() == []
    # 20 MiB + 2 MiB (small pool) + 18 MiB, and the last 3 MiB request reuses the freed block
    assert res.final_reserved == 40 * MiB and res.policy_stats["num_device_alloc"] == 3


def _tagged_empty_cache_trace() -> Trace:
    """A pending free, a tagged ``empty_cache()`` (whose FREE_COMPLETED the converter drops), then the
    same address is allocated again; at the end everything is freed and the cache emptied."""
    from frag_tax.capture.convert import TAG_EMPTY_CACHE, snapshot_to_events

    raw = [
        _entry("segment_alloc", B, 2 * MiB, 0),
        _entry("alloc", B, 512, 0),
        _entry("free_requested", B, 512, 0),
        _entry("free_completed", B, 512, 0),
        _entry("segment_alloc", A, 20 * MiB, 1),
        _entry("alloc", A, 3 * MiB, 1),
        _entry("free_requested", A, 3 * MiB, 2),
        _entry("free_completed", A, 3 * MiB, 3, TAG_EMPTY_CACHE),
        _entry("segment_free", A, 20 * MiB, 3, TAG_EMPTY_CACHE),
        _entry("segment_free", B, 2 * MiB, 3, TAG_EMPTY_CACHE),
        _entry("segment_alloc", A, 20 * MiB, 4),
        _entry("alloc", A, 3 * MiB, 4),
        _entry("free_requested", A, 3 * MiB, 5),
        _entry("free_completed", A, 3 * MiB, 5),
        _entry("segment_free", A, 20 * MiB, 6, TAG_EMPTY_CACHE),
    ]
    events, _ = snapshot_to_events({"device_traces": [raw]})
    return Trace(events=events)


@pytest.mark.parametrize("spec", ["pytorch_native", "bestfit_global", "size_classes", "buddy", "learned"])
def test_empty_cache_completes_pending_frees_for_every_policy(spec: str) -> None:
    """``empty_cache`` synchronizes the device (L4218-4262 -> L4440-4482), so every pending free has
    completed afterwards, whatever the allocator. The converter therefore drops those completions."""
    tr = _tagged_empty_cache_trace()
    pol = create_policy(spec)
    res = replay(tr, pol, ReplayOptions(validate=spec == "pytorch_native"))
    assert res.mismatch is None
    if pol.empty_cache_releases_all:
        assert pol.reserved_bytes() == 0 and pol.allocated_bytes() == 0
    if isinstance(pol, NativeAllocator):
        assert pol.pending_handles() == []


@pytest.mark.parametrize("spec", ["bestfit_global", "size_classes", "buddy"])
def test_untagged_empty_cache_is_inferred_for_every_policy(spec: str) -> None:
    """A release run that no allocation explains is an ``empty_cache()`` call for all policies, so they
    are compared on the same program (it used to be replayed only for the native model)."""
    b = TraceBuilder()
    b.alloc("a", 5 * MiB)
    b.free("a")
    recorded = record_with_native(Trace(events=[*b.build().events, Event(9, EventKind.EMPTY_CACHE, 0, 0, 0)]))
    assert EventKind.EMPTY_CACHE not in {e.kind for e in recorded.events}  # untagged, as in a real trace
    pol = create_policy(spec)
    replay(recorded, pol, ReplayOptions())
    assert pol.reserved_bytes() == 0


def test_record_with_native_emits_sync_completions_where_the_allocator_synchronizes() -> None:
    """Like a real trace, the completion caused by the retry's synchronize precedes the releases, and
    the program's later completion of the same block is not repeated."""
    b = TraceBuilder()
    b.alloc("a", 3 * MiB)  # 20 MiB segment, 17 MiB free remainder
    b.free_requested("a")  # pending (record_stream)
    b.alloc("tmp", 512)  # 2 MiB small segment; keeps the sync completion from looking like an immediate free
    b.free("tmp")
    b.alloc("b", 18 * MiB)  # 17 < 18 and 22 + 18 > 24 MiB: cudaMalloc fails -> synchronize, release, retry
    b.free_completed("a")
    b.free("b")
    tr = record_with_native(b.build(), "", DeviceModel(capacity_bytes=24 * MiB))
    kinds = [e.kind for e in tr.events]
    i = kinds.index(EventKind.SEGMENT_FREE)
    assert kinds[i - 1] is EventKind.FREE_COMPLETED and tr.events[i - 1].size == 3 * MiB
    assert kinds[i : i + 4] == [EventKind.SEGMENT_FREE] * 2 + [EventKind.SEGMENT_ALLOC, EventKind.ALLOC]
    assert sum(1 for e in tr.events if e.kind is EventKind.FREE_COMPLETED and e.size == 3 * MiB) == 1
    for cap in (24 * MiB, None):
        sim = NativeAllocator("", DeviceModel(capacity_bytes=cap))
        res = replay(tr, sim, ReplayOptions(validate=cap is not None))
        assert res.mismatch is None and sim.pending_handles() == []
    small = replay(tr, NativeAllocator("", DeviceModel(capacity_bytes=4 * MiB)), ReplayOptions(on_oom="skip"))
    assert (
        small.n_dropped_allocs == 2
    )  # the 3 MiB (20 MiB segment) and 18 MiB requests; their frees are skipped


def test_record_with_native_forgets_a_sync_completion_when_the_address_is_reused() -> None:
    """A block completed by the allocator's own synchronize is remembered so the program's later completion
    is not written twice. If the program never sends one, the memory must not swallow the completion of a
    *different* allocation that reuses the address."""
    A_ = 0x1000
    ev = [
        Event(1, EventKind.ALLOC, 0, A_, 3 * MiB),
        Event(2, EventKind.FREE_REQUESTED, 0, A_, 3 * MiB),  # pending (record_stream)
        Event(
            3, EventKind.ALLOC, 0, 0x9000, 18 * MiB
        ),  # cudaMalloc fails -> synchronize completes the 3 MiB block
        Event(
            4, EventKind.ALLOC, 0, A_, 512
        ),  # the address is used again; no completion was ever sent for the first
        Event(5, EventKind.FREE_REQUESTED, 0, A_, 512),
        Event(6, EventKind.FREE_COMPLETED, 0, A_, 512),  # belongs to the second allocation
    ]
    tr = record_with_native(Trace(events=ev), "", DeviceModel(capacity_bytes=24 * MiB))
    sim_completions = [e.size for e in tr.events if e.kind is EventKind.FREE_COMPLETED]
    assert sim_completions == [
        3 * MiB,
        512,
    ]  # one caused by the synchronize, one by the program (lost before)
    validate_trace(tr)  # every completion matches a requested free
