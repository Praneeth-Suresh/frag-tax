"""Targeted tests for rarely taken simulator branches (keeps simulator branch coverage at 100%)."""

from __future__ import annotations

import dataclasses

import pytest

import frag_tax.sim.policies  # noqa: F401
from frag_tax.sim.blocks import Stat
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policies.learned import LearnedPlanAllocator, find_period, solve_cyclic_plan
from frag_tax.sim.policies.offline_packer import alloc_order_items
from frag_tax.sim.policy import AllocatorPolicy, OutOfMemory, create_policy
from frag_tax.sim.record import record_with_native
from frag_tax.sim.validate import trace_segments
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Event, EventKind, InitialBlock, InitialSegment, Trace
from frag_tax.units import MiB
from tests.test_engine import make_fake_with_sync_and_empty


def test_trace_segments_tracks_maps_unmaps_frees() -> None:
    b = TraceBuilder()
    hs = [f"x{i}" for i in range(4)]
    for h in hs:
        b.alloc(h, 16 * MiB)
    for h in hs:
        b.free(h)
    b.empty_cache()
    tr = record_with_native(b.build(), "expandable_segments:True")
    kinds = {e.kind for e in tr.events}
    assert {EventKind.SEGMENT_MAP, EventKind.SEGMENT_UNMAP} <= kinds
    mid = next(i for i, e in enumerate(tr.events) if e.kind is EventKind.SEGMENT_UNMAP) + 1
    rows = trace_segments(tr, mid)
    assert all("mapped" in r or "segment" in r for r in rows)
    plain = record_with_native(b.build(), "")
    free_i = next(i for i, e in enumerate(plain.events) if e.kind is EventKind.SEGMENT_FREE) + 1
    assert len(trace_segments(plain, free_i)) < len(trace_segments(plain, 0) + [""] * 10)


def test_second_oom_and_non_validating_oom_probe() -> None:
    tr = make_fake_with_sync_and_empty()
    extra = list(tr.events)
    extra.append(dataclasses.replace(next(e for e in tr.events if e.kind is EventKind.OOM), t_us=10**9))
    t2 = dataclasses.replace(tr, events=extra)
    dev = DeviceModel(capacity_bytes=64 * MiB)
    res = replay(t2, NativeAllocator("", dev), ReplayOptions())  # not validating
    assert res.n_oom == 2
    ok = replay(t2, NativeAllocator("", dev), ReplayOptions(validate=True))
    assert ok.mismatch is None and ok.n_oom == 2


def test_oom_output_mismatch_is_reported() -> None:
    tr = make_fake_with_sync_and_empty()
    i = next(k for k, e in enumerate(tr.events) if e.kind is EventKind.OOM)
    j = max(k for k in range(i) if tr.events[k].kind is EventKind.SEGMENT_FREE)  # output preceding the OOM
    ev = list(tr.events)
    ev[j] = dataclasses.replace(ev[j], size=ev[j].size + 2 * MiB)
    bad = dataclasses.replace(tr, events=ev)
    res = replay(bad, NativeAllocator("", DeviceModel(capacity_bytes=64 * MiB)), ReplayOptions(validate=True))
    assert res.mismatch is not None and "differs" in res.mismatch.what


def test_validate_with_smaller_capacity_hits_the_alloc_oom_path() -> None:
    b = TraceBuilder()
    b.alloc("a", 30 * MiB)
    b.alloc("b", 30 * MiB)
    b.free("a")
    b.free("b")
    tr = record_with_native(b.build(), "")
    res = replay(
        tr,
        NativeAllocator("", DeviceModel(capacity_bytes=40 * MiB)),
        ReplayOptions(validate=True, on_oom="skip"),
    )
    assert res.n_oom == 1 and res.mismatch is not None


def test_expandable_blocks_skipped_when_expandable_is_turned_off() -> None:
    exp = InitialSegment(
        0x1000_0000,
        40 * MiB,
        0,
        True,
        True,
        (InitialBlock(10 * MiB, 0, "inactive"), InitialBlock(30 * MiB, 0, "inactive")),
    )
    plain = InitialSegment(0x9000_0000, 12 * MiB, 0, True, False, (InitialBlock(12 * MiB, 0, "inactive"),))
    a = NativeAllocator("")  # expandable_segments off, but the state contains expandable blocks
    a.load_initial_state([exp, plain])
    a.check_invariants()
    h = a.malloc(8 * MiB, 0)
    assert a.address_of(h) == 0x9000_0000  # skipped the 10 MiB expandable block, took the plain 12 MiB
    only = NativeAllocator("")
    only.load_initial_state([exp])
    h2 = only.malloc(8 * MiB, 0)  # no non-expandable block: falls through to a fresh cudaMalloc
    assert only.reserved_bytes() == 40 * MiB + 20 * MiB and only.address_of(h2) != 0x1000_0000
    short = NativeAllocator("")
    short.load_initial_state([dataclasses.replace(exp, blocks=(InitialBlock(40 * MiB, 0, "inactive"),))])
    short.malloc(50 * MiB, 0)  # lower_bound lands past every block of this stream


def test_memory_fraction_blocks_allocation_without_gc() -> None:
    a = NativeAllocator("per_process_memory_fraction:0.3", DeviceModel(capacity_bytes=100 * MiB))
    a.malloc(5 * MiB, 0)
    with pytest.raises(OutOfMemory):
        a.malloc(20 * MiB, 0)  # a second 20 MiB segment would exceed the 30 MiB allowed


def test_expandable_first_map_failure_is_an_oom() -> None:
    a = NativeAllocator("expandable_segments:True", DeviceModel(capacity_bytes=10 * MiB))
    with pytest.raises(OutOfMemory):
        a.malloc(16 * MiB, 0)  # not even one 20 MiB page fits


def test_release_available_with_expandable_and_mixed_blocks() -> None:
    a = NativeAllocator("expandable_segments:True,max_split_size_mb:40", DeviceModel(capacity_bytes=60 * MiB))
    h = a.malloc(50 * MiB, 0)  # maps 60 MiB
    a.free(h)
    with pytest.raises(OutOfMemory):
        a.malloc(70 * MiB, 0)  # release_available sees the expandable block but must not release it
    b = NativeAllocator("max_split_size_mb:40", DeviceModel(capacity_bytes=100 * MiB))
    big, small = b.malloc(50 * MiB, 0), b.malloc(10 * MiB, 0)
    b.free(big)
    b.free(small)
    with pytest.raises(OutOfMemory):
        b.malloc(120 * MiB, 0)  # releases the oversize block, stops at the smaller one, still too small


def test_buddy_find_prefers_smallest_fit_across_regions() -> None:
    p = create_policy("buddy", min_region=2 * MiB)
    a = p.malloc(MiB, 0)
    p.malloc(1500 * 1024, 0)  # second region
    p.free(a)
    h = p.malloc(MiB, 0)
    assert p.reserved_bytes() == 4 * MiB and h


def test_learned_relocks_the_same_plan_from_another_phase() -> None:
    b = TraceBuilder()
    n = 0

    def one_iter(tag: str) -> None:
        b.alloc(f"a{tag}", 4 * MiB)
        b.alloc(f"b{tag}", 2 * MiB)
        b.free(f"b{tag}")
        b.free(f"a{tag}")

    for it in range(40):
        one_iter(str(it))
        n += 1
    b.alloc("odd", 3 * MiB)  # break the pattern
    b.free("odd")
    b.alloc("half", 4 * MiB)  # resume in the middle of an iteration (different phase)
    b.alloc("half2", 2 * MiB)
    b.free("half2")
    b.free("half")
    for it in range(40, 100):
        one_iter(str(it))
    pol = LearnedPlanAllocator()
    replay(b.build(), pol, ReplayOptions(frag_samples=0))
    assert pol.stats()["desyncs"] >= 1 and pol.stats()["locks"] >= 2 and pol.stats()["hit_rate"] > 0.6


def test_learned_free_only_period_and_free_mismatch() -> None:
    assert solve_cyclic_plan([(1, 100, 0), (1, 100, 0)]) == ([], [], 0)
    b = TraceBuilder()
    for i in range(120):
        b.alloc(f"p{i}", 3 * MiB)  # a long run of allocations...
    for i in range(120):
        b.free(f"p{i}")  # ...freed in the same order: constant (free, 100+) tokens
    pol = LearnedPlanAllocator(min_repeats=3)
    replay(b.build(), pol, ReplayOptions(frag_samples=0))
    assert pol.stats()["locks"] <= 1
    # once synced, a free token that differs from the plan desyncs
    c = TraceBuilder()
    for it in range(60):
        c.alloc(f"a{it}", 4 * MiB)
        c.alloc(f"b{it}", 2 * MiB)
        if it == 50:
            c.free(f"a{it}")  # swapped free order
            c.free(f"b{it}")
        else:
            c.free(f"b{it}")
            c.free(f"a{it}")
    p2 = LearnedPlanAllocator()
    replay(c.build(), p2, ReplayOptions(frag_samples=0))
    assert p2.stats()["desyncs"] >= 1


def test_learned_fallback_oom_propagates() -> None:
    pol = LearnedPlanAllocator(device=DeviceModel(capacity_bytes=4 * MiB))
    with pytest.raises(OutOfMemory):
        pol.malloc(100 * MiB, 0)
    assert pol.drain_events()[-1].kind is EventKind.OOM


def test_find_period_with_too_few_tokens() -> None:
    assert find_period([(0, 1, 0)] * 3, 5, 10) is None


def test_offline_packer_skips_private_pools() -> None:
    tr = Trace([Event(1, EventKind.ALLOC, 0, 16, 100, pool="3:4"), Event(2, EventKind.ALLOC, 0, 32, 100)])
    assert len(alloc_order_items(tr)) == 1


def test_size_classes_oom_when_even_a_slab_does_not_fit() -> None:
    p = create_policy("size_classes", device=DeviceModel(capacity_bytes=MiB))
    with pytest.raises(OutOfMemory):
        p.malloc(100, 0)


class Minimal(AllocatorPolicy):
    """A policy that only implements the abstract interface: hooks keep their defaults."""

    online = True
    name = "minimal"

    def malloc(self, size: int, stream: int, t: int = 0) -> int:
        return 1

    def free_requested(self, h: int, t: int = 0) -> None: ...
    def free_completed(self, h: int, t: int = 0) -> None: ...
    def empty_cache(self, t: int = 0) -> None: ...
    def reserved_bytes(self) -> int:
        return 0

    def allocated_bytes(self) -> int:
        return 0

    def requested_live_bytes(self) -> int:
        return 0

    def free_block_sizes(self) -> list[int]:
        return []


def test_policy_default_hooks() -> None:
    p = Minimal()
    p.prepare(Trace())
    p.finish()
    assert p.stats() == {} and p.drain_events() == []
    p.free(p.malloc(1, 0))


def test_record_with_native_oom_and_empty_cache_inputs() -> None:
    b = TraceBuilder()
    b.alloc("a", 30 * MiB)
    b.alloc("big", 50 * MiB)  # fails at capacity 64 MiB
    b.free("big")
    b.free("a")
    b.empty_cache()
    rec = record_with_native(b.build(), "", DeviceModel(capacity_bytes=64 * MiB))
    kinds = [e.kind for e in rec.events]
    assert EventKind.OOM in kinds and kinds.count(EventKind.ALLOC) == 1 and EventKind.SEGMENT_FREE in kinds
    res = replay(rec, NativeAllocator("", DeviceModel(capacity_bytes=64 * MiB)), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""


def test_only_the_first_mismatch_is_kept() -> None:
    b = TraceBuilder()
    for i in range(6):
        b.alloc(f"x{i}", 12 * MiB)
    tr = record_with_native(b.build(), "")
    ev = list(tr.events)
    segs = [i for i, e in enumerate(ev) if e.kind is EventKind.SEGMENT_ALLOC]
    for i in segs[1:3]:
        ev[i] = dataclasses.replace(ev[i], size=ev[i].size + 2 * MiB)
    res = replay(dataclasses.replace(tr, events=ev), NativeAllocator(""), ReplayOptions(validate=True))
    assert res.mismatch is not None and res.mismatch.event_index == segs[1]


def test_two_failed_allocations_with_skip_and_checkpoints_without_validation() -> None:
    b = TraceBuilder()
    b.alloc("a", 30 * MiB)
    b.alloc("big1", 50 * MiB)
    b.alloc("big2", 50 * MiB)
    tr = b.build()
    res = replay(tr, NativeAllocator("", DeviceModel(capacity_bytes=64 * MiB)), ReplayOptions(on_oom="skip"))
    assert res.n_oom == 2 and res.first_oom_index == 1 and res.n_dropped_allocs == 2
    rec = record_with_native(synthetic_small(), "", checkpoint_every=5)
    assert rec.checkpoints
    assert replay(rec, NativeAllocator(""), ReplayOptions()).checkpoints_checked == 0


def synthetic_small() -> Trace:
    from frag_tax.trace import synthetic

    return synthetic.training_like(layers=2, iters=2)


def test_record_with_native_ignores_non_input_events() -> None:
    once = record_with_native(synthetic_small(), "")
    twice = record_with_native(once, "")  # SEGMENT_* events in the input are outputs, not inputs
    assert [e.kind for e in twice.events if e.kind is EventKind.ALLOC] == [
        e.kind for e in once.events if e.kind is EventKind.ALLOC
    ]


def test_expandable_best_fit_prefers_a_fixed_hole_over_a_growable_tail() -> None:
    a = NativeAllocator("expandable_segments:True")
    ha = a.malloc(6 * MiB, 0)
    hb = a.malloc(2 * MiB, 0)
    hc = a.malloc(8 * MiB, 0)  # 16 MiB used of the 20 MiB page: a 4 MiB tail that can still grow
    a.free(ha)  # a 6 MiB hole at the start of the segment
    addr_hole = a.address_of(hb) - 6 * MiB
    h = a.malloc(3 * MiB, 0)  # the 4 MiB tail is "smaller" but can grow: the fixed 6 MiB hole is preferred
    assert a.address_of(h) == addr_hole and a.reserved_bytes() == 20 * MiB
    assert hc and sorted(s for _, s, _ in a.iter_blocks())  # iter_blocks skips unmapped blocks
    a.empty_cache()
    a.check_invariants()


def test_size_classes_empty_cache_and_record_immediate_free() -> None:
    p = create_policy("size_classes")
    h = p.malloc(100 * 1024, 0)
    p.free(h)
    p.empty_cache()
    assert p.reserved_bytes() == 0
    b = TraceBuilder(completed=False)
    b.alloc("x", 3 * MiB)
    b.free("x")
    rec = record_with_native(b.build(), "")
    assert [e.kind for e in rec.events if e.kind in (EventKind.FREE_REQUESTED, EventKind.FREE_COMPLETED)] == [
        EventKind.FREE_REQUESTED,
        EventKind.FREE_COMPLETED,
    ]


def test_debug_flag_checks_invariants_after_every_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    """``debug=True`` (or FTAX_SIM_DEBUG=1) runs the consistency check; corrupt state is caught at once."""
    assert NativeAllocator("").debug is True  # the test suite turns it on globally (tests/conftest.py)
    assert NativeAllocator("", debug=False).debug is False
    monkeypatch.setenv("FTAX_SIM_DEBUG", "0")
    assert NativeAllocator("").debug is False
    a = NativeAllocator("", debug=True)
    h = a.malloc(5 * MiB, 0)
    a.stats_cur[Stat.ALLOCATED][0] += 1  # corrupt a statistic
    with pytest.raises(AssertionError):
        a.free(h)
    quiet = NativeAllocator("", debug=False)
    h = quiet.malloc(5 * MiB, 0)
    quiet.total_allocated += 1
    quiet.free(h)  # not checked when debug is off
