"""Policy-specific behaviour (size classes, buddy, best-fit-global, learned plan, offline packer)."""

from __future__ import annotations

import pytest

import frag_tax.sim.policies  # noqa: F401
from frag_tax.bounds.instance import Item
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policies.learned import LearnedPlanAllocator, find_period, solve_cyclic_plan
from frag_tax.sim.policies.offline_packer import OfflinePacker, alloc_order_items
from frag_tax.sim.policies.size_classes import size_class
from frag_tax.sim.policy import OutOfMemory, create_policy
from frag_tax.trace import synthetic
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Event, EventKind, InitialBlock, InitialSegment, Trace
from frag_tax.units import KiB, MiB


def test_online_flags() -> None:
    online = {
        n: create_policy(n).online
        for n in (
            "pytorch_native",
            "bestfit_global",
            "size_classes",
            "buddy",
            "learned",
            "offline_packer",
        )
    }
    assert online == {
        "pytorch_native": True,
        "bestfit_global": True,
        "size_classes": True,
        "buddy": True,
        "learned": True,
        "offline_packer": False,
    }
    for n in online:
        doc = (sys.modules[create_policy(n).__module__].__doc__ or "").lower()
        assert create_policy(n).__class__.__doc__ and ("online" in doc or "offline" in doc)


import sys  # noqa: E402


def test_size_class_rounding() -> None:
    assert size_class(1) == 512 and size_class(512) == 512
    assert size_class(513) == 640 and size_class(1000) == 1024 and size_class(1025) == 1280
    assert size_class(5 * MiB) == 5 * MiB and size_class(5 * MiB + 1) == 6 * MiB
    for s in (3, 777, 12345, 3_000_001):
        c = size_class(s)
        assert s <= c <= max(512, s * 1.25 + 512)


def test_size_classes_slabs_chunks_and_oom_retry() -> None:
    p = create_policy("size_classes", device=DeviceModel(capacity_bytes=10 * MiB))
    hs = [p.malloc(100 * KiB, 0) for _ in range(20)]  # 20 slots of 128 KiB... slab of 2 MiB = 16 slots
    assert p.reserved_bytes() == 4 * MiB
    for h in hs:
        p.free(h)
    assert p.reserved_bytes() == 4 * MiB and p.stats()["idle_slabs"] == 2
    big = p.malloc(5 * MiB, 0)  # chunk of 6 MiB next to 4 MiB of idle slabs: exactly fits 10 MiB
    assert p.reserved_bytes() == 10 * MiB
    p.free(big)
    p.malloc(5 * MiB, 0)  # served from the class free list
    assert p.reserved_bytes() == 10 * MiB
    with pytest.raises(OutOfMemory):
        p.malloc(9 * MiB, 0)
    assert p.drain_events()[-1].kind is EventKind.OOM
    # the failed 9 MiB request first released the idle slabs (retry), leaving only the live 6 MiB chunk
    assert p.reserved_bytes() == 6 * MiB and p.stats()["idle_slabs"] == 0 and p.free_block_sizes() == []


def test_size_classes_slab_reuse_across_classes() -> None:
    p = create_policy("size_classes")
    a = p.malloc(1000, 0)
    p.free(a)
    p.malloc(5000, 0)  # different class reuses the idle slab
    assert p.reserved_bytes() == 2 * MiB


def test_size_classes_partial_slab_bookkeeping() -> None:
    p = create_policy("size_classes", slab_bytes=64 * KiB)
    cap = (64 * KiB) // 512
    hs = [p.malloc(512, 0) for _ in range(cap + 1)]  # fills one slab, opens another
    p.free(hs[0])  # full slab becomes partial again
    p.free(hs[cap])
    assert p.reserved_bytes() == 2 * 64 * KiB and sum(p.free_block_sizes()) > 0


def test_buddy_split_merge_and_regions() -> None:
    p = create_policy("buddy", min_region=2 * MiB)
    a = p.malloc(600 * KiB, 0)  # order 20 (1 MiB) in a 2 MiB region
    b = p.malloc(600 * KiB, 0)
    assert p.reserved_bytes() == 2 * MiB and p.allocated_bytes() == 2 * MiB
    c = p.malloc(MiB, 0)  # no free block in the region: new region
    assert p.reserved_bytes() == 4 * MiB
    p.free(a)
    p.free(b)  # buddies merge back into a 2 MiB block
    assert sorted(p.free_block_sizes()) == [MiB, 2 * MiB]  # c's region keeps a free 1 MiB buddy
    p.free(c)
    p.empty_cache()
    assert p.reserved_bytes() == 0 and p.stats()["regions"] == 0


def test_buddy_oom_and_cache_release() -> None:
    p = create_policy("buddy", device=DeviceModel(capacity_bytes=8 * MiB))
    h = p.malloc(3 * MiB, 0)  # 4 MiB region
    p.free(h)
    p.malloc(8 * MiB, 0)  # needs to drop the cached region first
    assert p.reserved_bytes() == 8 * MiB
    with pytest.raises(OutOfMemory):
        p.malloc(2 * MiB, 0)


def test_bestfit_global_ignores_streams_and_pools() -> None:
    b = create_policy("bestfit_global")
    n = create_policy("pytorch_native")
    for pol in (b, n):
        h = pol.malloc(2 * MiB, 0)
        pol.free(h)
        pol.malloc(512, 1)
    assert b.reserved_bytes() == 20 * MiB  # small request reuses the freed large block, other stream or not
    assert n.reserved_bytes() == 22 * MiB


def test_period_detection() -> None:
    toks = [(0, i % 3 + 1, 0) for i in range(30)]
    assert find_period(toks, 3, 100) == 3
    assert find_period([(0, i, 0) for i in range(30)], 3, 100) is None
    assert find_period(toks[:5], 3, 100) is None


def test_cyclic_plan_places_wrapping_items_without_conflict() -> None:
    # alloc A, alloc B, free A (dist 1), alloc C, free B (dist 2) ... periodic with wrap-around lifetimes
    period = [(0, 4 * MiB, 0), (0, 2 * MiB, 0), (1, 1, 0), (0, 3 * MiB, 0), (1, 2, 0), (1, 1, 0)]
    allocs, offs, arena = solve_cyclic_plan(period)
    assert len(allocs) == 3 and arena >= 4 * MiB
    assert all(o >= 0 and o + size <= arena for o, (size, _stream) in zip(offs, allocs, strict=True))
    leak = solve_cyclic_plan([(0, 1024, 0), (0, 2048, 0)])  # never freed in the period: whole cycle
    assert leak[2] == 1024 + 2048


def training_trace(iters: int = 30) -> Trace:
    return synthetic.training_like(layers=4, iters=iters, jitter=False)


def test_learned_locks_and_serves_from_plan() -> None:
    tr = training_trace()
    pol = LearnedPlanAllocator()
    res = replay(tr, pol, ReplayOptions(frag_samples=10))
    s = pol.stats()
    assert s["locks"] >= 1 and s["hits"] > 0 and s["hit_rate"] > 0.5
    assert s["hits"] + s["fallbacks"] == sum(1 for e in tr.events if e.kind is EventKind.ALLOC)
    assert res.peak_reserved > 0
    assert sum(pol.free_block_sizes()) <= pol.reserved_bytes() - pol.allocated_bytes()
    pol.empty_cache()


def test_learned_falls_back_and_resyncs_when_the_pattern_changes() -> None:
    tr = synthetic.training_like(layers=3, iters=40, seed=5, jitter=True)  # sizes jitter per step
    pol = LearnedPlanAllocator()
    replay(tr, pol, ReplayOptions(frag_samples=0))
    s = pol.stats()
    assert s["fallbacks"] > 0 and s["fallback_unplanned"] > 0


def test_learned_mismatch_and_occupied_paths() -> None:
    b = TraceBuilder()
    for it in range(40):  # period: alloc 4MiB, alloc 2MiB, free both
        b.alloc(f"a{it}", 4 * MiB)
        b.alloc(f"b{it}", 2 * MiB)
        b.free(f"b{it}")
        b.free(f"a{it}")
    b.alloc("odd", 3 * MiB)  # breaks the pattern -> mismatch + fallback
    b.free("odd")
    for it in range(40, 80):
        b.alloc(f"a{it}", 4 * MiB)
        b.alloc(f"b{it}", 2 * MiB)
        b.free(f"b{it}")
        b.free(f"a{it}")
    pol = LearnedPlanAllocator()
    replay(b.build(), pol, ReplayOptions(frag_samples=0))
    s = pol.stats()
    assert s["locks"] >= 2 and s["desyncs"] >= 1 and s["fallback_mismatch"] >= 1
    # a plan slot that is still occupied must fall back instead of overlapping
    p2 = LearnedPlanAllocator(min_repeats=2)
    live = []
    for it in range(5):
        h1 = p2.malloc(4 * MiB, 0)
        h2 = p2.malloc(2 * MiB, 0)
        p2.free(h2)
        live.append(h1)  # leak a: its slot stays occupied next period
    assert p2.stats()["hits"] + p2.stats()["fallbacks"] == 10


def test_learned_respects_capacity_for_the_arena() -> None:
    tr = training_trace(12)
    pol = LearnedPlanAllocator(device=DeviceModel(capacity_bytes=600 * MiB))
    res = replay(tr, pol, ReplayOptions(frag_samples=0))
    assert res.peak_reserved <= 600 * MiB
    tiny = LearnedPlanAllocator(device=DeviceModel(capacity_bytes=400 * MiB))
    res2 = replay(tr, tiny, ReplayOptions(frag_samples=0, on_oom="skip"))
    assert res2.peak_reserved <= 400 * MiB


def test_offline_packer_is_a_lower_peak_than_online_and_marked_offline() -> None:
    tr = training_trace(10)
    off = OfflinePacker()
    r = replay(tr, off, ReplayOptions(frag_samples=3))
    nat = replay(tr, NativeAllocator(""), ReplayOptions(frag_samples=0))
    assert not off.online and r.peak_reserved <= nat.peak_reserved
    assert off.stats()["packing_peak"] > 0 and off.free_block_sizes()
    with pytest.raises(RuntimeError, match="more allocations"):
        OfflinePacker().malloc(1, 0)
    off.empty_cache()


def test_offline_packer_oom_and_items() -> None:
    b = TraceBuilder()
    b.alloc("a", 30 * MiB)
    b.alloc("b", 30 * MiB)
    res = replay(b.build(), OfflinePacker(DeviceModel(capacity_bytes=40 * MiB)), ReplayOptions(on_oom="skip"))
    assert res.n_oom == 1
    seg = InitialSegment(
        100,
        2 * MiB,
        0,
        False,
        False,
        (InitialBlock(512, 100, "active_allocated"), InitialBlock(MiB, 0, "inactive")),
    )
    ev = TraceBuilder()
    ev.alloc("x", 5)
    t = ev.build()
    t.initial = [seg]
    items = alloc_order_items(t)
    assert items[0] == Item(0, 1, 512, 0) or items[0].size == 512
    assert len(items) == 2


def test_offline_items_hold_pending_initial_blocks_until_their_completion_is_seen() -> None:
    """A block freed before recording is pending: the lower bounds may treat it as already gone (the
    earliest any allocator could reuse it), but a packing that must be feasible cannot assume the stream
    finished. It is held until a ``FREE_COMPLETED`` or ``EMPTY_CACHE`` (which synchronizes) ends it."""
    seg = InitialSegment(
        100,
        2 * MiB,
        0,
        False,
        False,
        (
            InitialBlock(512, 100, "active_pending_free"),
            InitialBlock(512, 100, "active_allocated"),
            InitialBlock(MiB, 0, "inactive"),
        ),
    )
    b = TraceBuilder()
    b.alloc("x", 5)
    t = b.build()
    t.initial = [seg]
    items = alloc_order_items(t)
    assert (items[0].start, items[0].end) == (0, len(t.events))  # pending, completion never recorded
    assert items[1].end == len(t.events)  # allocated at record start, never freed
    t.events.append(Event(9, EventKind.EMPTY_CACHE, 0, 0, 0))
    items = alloc_order_items(t)
    assert items[0].end == 1 and items[1].end == len(
        t.events
    )  # the empty_cache completes the pending one only


def test_bestfit_global_lists_each_free_block_once() -> None:
    """Regression: the single shared pool was visited twice (as small and as large), doubling the free
    bytes of the fragmentation metric. 2 MiB segment, one 512 B block allocated: 2 MiB - 512 B is free."""
    p = create_policy("bestfit_global")
    h = p.malloc(100, 0)
    assert p.free_block_sizes() == [2 * MiB - 512]
    big = p.malloc(30 * MiB, 0)  # a 30 MiB segment, fully used
    p.free(h)
    assert p.free_block_sizes() == [2 * MiB]
    p.free(big)
    assert sorted(p.free_block_sizes()) == [2 * MiB, 30 * MiB]
    res = replay(training_trace(10), create_policy("bestfit_global"), ReplayOptions(frag_samples=20))
    at = {e: (r, a) for e, r, a in zip(res.event_index, res.reserved, res.allocated, strict=True)}
    assert res.frag_index
    assert all(f <= at[i][0] - at[i][1] for i, f in zip(res.frag_index, res.frag_free_bytes, strict=True))
