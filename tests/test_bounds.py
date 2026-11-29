"""Lower bounds, packers and exact OPT: LB <= OPT <= heuristic (proofs in docs/lower-bounds.md)."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from frag_tax.bounds.exact import exact_opt
from frag_tax.bounds.instance import Instance, Item
from frag_tax.bounds.lower import (
    lb0,
    lb_granule,
    lb_window,
    load_profile,
    peak_time,
    window_items,
)
from frag_tax.bounds.packing import (
    InfeasiblePackingError,
    Packing,
    best_packing,
    pack_in_order,
    pack_sweep,
    verify_packing,
)
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Event, EventKind, InitialBlock, InitialSegment, Trace
from frag_tax.units import MiB

items_st = st.lists(
    st.tuples(st.integers(0, 12), st.integers(1, 8), st.integers(1, 9)), min_size=1, max_size=7
).map(lambda L: Instance(tuple(Item(s, s + d, z) for s, d, z in L), 30))


def test_instance_from_trace_lifetimes_and_sizes() -> None:
    b = TraceBuilder()
    b.alloc("a", 1000)
    b.alloc("b", 3000)
    b.free("a")
    tr = b.build()
    inst = Instance.from_trace(tr)
    sizes = sorted((it.size, it.start, it.end) for it in inst.items)
    assert sizes == [(1000, 0, 2), (3000, 1, len(tr.events))]  # b never freed: lives to the horizon
    r512 = Instance.from_trace(tr, lambda s: -(-s // 512) * 512)
    assert sorted(it.size for it in r512.items) == [1024, 3072]
    with pytest.raises(ValueError):
        Instance.from_trace(tr, free_at="never")


def test_free_at_requested_vs_completed() -> None:
    b = TraceBuilder()
    b.alloc("a", 1000)
    b.free_requested("a")
    b.alloc("b", 1000)
    b.free_completed("a")
    tr = b.build()
    req = Instance.from_trace(tr, free_at="requested")
    comp = Instance.from_trace(tr, free_at="completed")
    assert lb0(req) == 1000 and lb0(comp) == 2000  # delayed completion keeps both resident


def test_initial_blocks_and_private_pools_in_instances() -> None:
    seg = InitialSegment(
        100,
        2 * MiB,
        0,
        False,
        False,
        (
            InitialBlock(512, 500, "active_allocated"),
            InitialBlock(512, 400, "active_pending_free"),
            InitialBlock(MiB, 0, "inactive"),
        ),
    )
    ev = [
        Event(1, EventKind.FREE_REQUESTED, 0, 100, 500),
        Event(2, EventKind.FREE_COMPLETED, 0, 100, 500),
        Event(3, EventKind.FREE_COMPLETED, 0, 612, 400),
        Event(4, EventKind.ALLOC, 0, 9, 7, pool="1:1"),
    ]
    tr = Trace(ev, initial=[seg])
    assert lb0(Instance.from_trace(tr)) == 500
    assert lb0(Instance.from_trace(tr, free_at="completed")) == 900


def test_lb0_and_profile() -> None:
    inst = Instance((Item(0, 4, 5), Item(2, 6, 3), Item(5, 7, 10)), 8)
    assert lb0(inst) == 13 and peak_time(inst) == 5
    prof = load_profile(inst)
    assert prof[0] == (0, 5) and max(v for _, v in prof) == 13
    assert lb0(Instance((), 0)) == 0


def test_granule() -> None:
    assert lb_granule(1, 2 * MiB) == 2 * MiB and lb_granule(2 * MiB, 2 * MiB) == 2 * MiB
    assert lb_granule(0, 2 * MiB) == 0


def test_exact_opt_known_values() -> None:
    inst = Instance((Item(0, 2, 3), Item(1, 3, 2), Item(2, 4, 3)), 4)  # a chain: 3+2 and 2+3 live together
    assert lb0(inst) == 5 and exact_opt(inst) == 5 == best_packing(inst).peak


def test_exact_opt_limits_and_trivial() -> None:
    assert exact_opt(Instance((), 0)) == 0
    with pytest.raises(ValueError, match="limited"):
        exact_opt(Instance(tuple(Item(0, 1, 1) for _ in range(20)), 2))


@given(items_st)
def test_lb0_le_opt_le_heuristic(inst: Instance) -> None:
    opt = exact_opt(inst, max_items=9)
    pk = best_packing(inst)
    assert verify_packing(inst, pk.offsets) == pk.peak
    assert lb0(inst) <= opt <= pk.peak


@given(items_st)
def test_every_packer_is_feasible(inst: Instance) -> None:
    for pk in (
        pack_sweep(inst),
        pack_in_order(inst, range(len(inst.items))),
        pack_in_order(inst, range(len(inst.items)), best_fit=True),
    ):
        assert isinstance(pk, Packing) and verify_packing(inst, pk.offsets) == pk.peak >= lb0(inst)


def test_verify_packing_detects_overlap() -> None:
    inst = Instance((Item(0, 2, 4), Item(1, 3, 4)), 4)
    with pytest.raises(InfeasiblePackingError, match="overlaps"):
        verify_packing(inst, [0, 2])
    with pytest.raises(InfeasiblePackingError, match="offsets"):
        verify_packing(inst, [0])
    with pytest.raises(InfeasiblePackingError, match="negative"):
        verify_packing(inst, [0, -4])
    assert verify_packing(inst, [0, 4]) == 8


def test_verify_packing_still_checks_under_python_optimize() -> None:
    """``python -O`` strips ``assert``; the feasibility check must not depend on it."""
    import subprocess
    import sys

    code = (
        "from frag_tax.bounds.instance import Instance, Item\n"
        "from frag_tax.bounds.packing import verify_packing\n"
        "inst = Instance((Item(0, 2, 4), Item(1, 3, 4)), 3)\n"
        "try:\n    verify_packing(inst, [0, 2])\nexcept ValueError:\n    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    assert subprocess.run([sys.executable, "-O", "-c", code], check=False).returncode == 0


def test_best_packing_falls_back_to_sweep_for_huge_instances() -> None:
    inst = Instance(tuple(Item(i, i + 3, 5) for i in range(30)), 40)
    assert best_packing(inst, max_exact_items=5).method == "sweep"
    assert best_packing(inst).peak <= pack_sweep(inst).peak


def test_sweep_prefers_gap_with_soonest_freed_neighbour() -> None:
    inst = Instance((Item(0, 2, 4), Item(0, 10, 4), Item(1, 3, 2), Item(3, 4, 4)), 11)
    pk = pack_sweep(inst)
    verify_packing(inst, pk.offsets)


@pytest.mark.solver
def test_window_bound_is_valid_and_dominates_lb0() -> None:
    inst = Instance((Item(0, 2, 3), Item(1, 3, 2), Item(2, 4, 3)), 4)
    wb = lb_window(inst, max_items=10)
    assert wb.status == "optimal" and wb.bound == exact_opt(inst) >= lb0(inst) and wb.bound <= wb.upper
    assert lb_window(Instance((Item(0, 1, 7),), 2)).bound == 7  # single item: skipped
    no_overlap = Instance((Item(0, 1, 7), Item(1, 2, 3)), 3)
    assert lb_window(no_overlap).bound == 7


@pytest.mark.solver
@given(items_st)
def test_window_bound_never_exceeds_opt(inst: Instance) -> None:
    wb = lb_window(inst, max_items=8, time_limit=5)
    assert wb.bound <= exact_opt(inst, max_items=9)  # valid lower bound (sub-instance OPT <= OPT)
    assert wb.bound >= lb0(Instance(tuple(window_items(inst, 8)), inst.horizon))


@pytest.mark.solver
def test_window_time_limit_path() -> None:
    items = tuple(Item(i % 5, i % 5 + 6, 3 + (i * 7) % 11) for i in range(30))
    wb = lb_window(Instance(items, 12), max_items=30, time_limit=0.05)
    assert wb.status in {"optimal", "time_limit"} and wb.bound >= lb0(Instance(items, 12)) // 2


def test_window_items_prefers_live_at_peak() -> None:
    inst = Instance((Item(0, 5, 10), Item(0, 5, 10), Item(6, 9, 1), Item(2, 3, 1)), 10)
    picked = window_items(inst, 2)
    assert len(picked) == 2 and all(it.size == 10 for it in picked)
    picked = window_items(inst, 3)
    assert len(picked) == 3
    assert window_items(inst, 10, at=7) == [Item(6, 9, 1)]  # the only item live at 7; nothing overlaps it


def _pending_overlap_trace() -> Trace:
    """``a`` (stream 1) is freed with a ``record_stream`` use; ``b`` is allocated before the free completes."""
    b = TraceBuilder()
    b.alloc("a", 10 * MiB, 1)
    b.free_requested("a")
    b.alloc("b", 10 * MiB, 0)
    b.free_completed("a")
    b.free("b")
    return b.build()


def test_feasible_packing_does_not_reuse_a_block_before_its_free_completes() -> None:
    """The bound may use FREE_REQUESTED (nobody can reuse earlier), but a packing that an allocator
    could actually follow must keep ``a``'s bytes until the stream events completed."""
    from frag_tax.analysis.bounds_summary import compute_bounds

    tr = _pending_overlap_trace()
    bs = compute_bounds(tr, use_solver=False)
    assert bs.lb0_rounded == 10 * MiB  # at no instant do the *requested* lifetimes overlap
    assert bs.headline == 10 * MiB
    assert bs.best_found == 20 * MiB  # a and b are both held at b's allocation
    assert bs.headline <= bs.best_found


def test_offline_packer_keeps_pending_blocks_until_completed() -> None:
    from frag_tax.sim.policies.offline_packer import OfflinePacker, alloc_order_items

    tr = _pending_overlap_trace()
    items = alloc_order_items(tr)
    assert [(i.start, i.end) for i in items] == [
        (0, 3),
        (2, 5),
    ]  # ends at the FREE_COMPLETED events (3 and 5)
    res = replay_offline(tr)
    assert res == 20 * MiB
    assert not OfflinePacker.online


def replay_offline(tr: Trace) -> int:
    from frag_tax.sim.engine import ReplayOptions, replay
    from frag_tax.sim.policies.offline_packer import OfflinePacker

    return replay(tr, OfflinePacker(), ReplayOptions(frag_samples=0)).peak_reserved


def test_offline_packer_without_free_completed_still_ends_at_the_free() -> None:
    b = TraceBuilder(completed=False)
    b.alloc("a", 10 * MiB)
    b.free("a")
    b.alloc("b", 10 * MiB)
    assert replay_offline(b.build()) == 10 * MiB


def test_offline_packer_ends_pending_initial_blocks_when_the_trace_shows_the_completion() -> None:
    from frag_tax.sim.policies.offline_packer import alloc_order_items

    seg = InitialSegment(
        100,
        2 * MiB,
        0,
        False,
        False,
        (InitialBlock(512, 100, "active_pending_free"), InitialBlock(MiB, 0, "inactive")),
    )
    b = TraceBuilder()
    b.alloc("x", 5)
    t = b.build()
    t.initial = [seg]
    done = Trace(events=[*t.events, Event(9, EventKind.FREE_COMPLETED, 0, 100, 100)], initial=[seg])
    first = alloc_order_items(done)[0]
    assert (first.start, first.end) == (0, 1)  # completion is event 1
    unrecorded = alloc_order_items(t)[0]
    assert (unrecorded.start, unrecorded.end) == (
        0,
        len(t.events),
    )  # never completed in the trace: held to the end


# -- traces as the real converter produces them: empty_cache() drops the FREE_COMPLETED rows it caused -----------------------
def converted_trace_with_empty_cache() -> Trace:
    """A 10 MiB block freed with ``record_stream`` (pending), completed by the synchronize inside a tagged
    ``empty_cache()``, then an 18 MiB tensor. ``snapshot_to_events`` drops the completion row, so only the
    ``EMPTY_CACHE`` event says the block was released; ``record_with_native`` would have written it."""
    from frag_tax.capture.convert import snapshot_to_events

    def row(action: str, addr: int, size: int, t: int, tag: str = "") -> dict[str, object]:
        return {"action": action, "addr": addr, "size": size, "stream": 0, "time_us": t, "user_metadata": tag}

    x, y = 0x1000_0000, 0x2000_0000
    raw = [
        row("segment_alloc", x, 10 * MiB, 1),
        row("alloc", x, 10 * MiB, 1),
        row("free_requested", x, 10 * MiB, 2),
        row("free_completed", x, 10 * MiB, 3, "ftax:empty_cache"),
        row("segment_free", x, 10 * MiB, 3, "ftax:empty_cache"),
        row("segment_alloc", y, 18 * MiB, 4),
        row("alloc", y, 18 * MiB, 4),
        row("free_requested", y, 18 * MiB, 5),
        row("free_completed", y, 18 * MiB, 5),
    ]
    events, _ = snapshot_to_events({"device_traces": [raw]})
    assert (
        EventKind.EMPTY_CACHE in {e.kind for e in events}
        and [e.kind for e in events].count(EventKind.FREE_COMPLETED) == 1
    )
    return Trace(events=events)


def test_empty_cache_completes_pending_frees_in_the_feasible_packing() -> None:
    """Regression: the 10 MiB block stayed alive to the end of the trace, so ``best_found`` was 28 MiB and
    the offline policy's overhead 55% for a trace whose two tensors never coexist (18 MiB suffices)."""
    from frag_tax.analysis.bounds_summary import compute_bounds
    from frag_tax.sim.engine import ReplayOptions, replay
    from frag_tax.sim.policies.offline_packer import OfflinePacker, alloc_order_items

    tr = converted_trace_with_empty_cache()
    bs = compute_bounds(tr, use_solver=False)
    assert bs.headline == 18 * MiB and bs.best_found == 18 * MiB  # the largest tensor alone
    items = alloc_order_items(tr)
    assert [(it.start, it.end) for it in items] == [
        (1, 4),
        (6, 8),
    ]  # the first ends at the EMPTY_CACHE event (4)
    assert replay(tr, OfflinePacker(), ReplayOptions(frag_samples=0)).peak_reserved == 18 * MiB
    done = Instance.from_trace(tr, free_at="completed")
    assert [(it.start, it.end) for it in done.items] == [(1, 4), (6, 8)]


def test_empty_cache_only_completes_blocks_whose_free_was_requested() -> None:
    from frag_tax.sim.policies.offline_packer import alloc_order_items

    b = TraceBuilder()
    b.alloc("live", 4 * MiB)  # never freed: still live after the empty_cache
    b.alloc("pending", 4 * MiB)
    b.free_requested("pending")
    b.empty_cache()
    b.free_completed("pending")  # the program's own completion comes later in a synthetic trace
    tr = b.build()
    live, pending = alloc_order_items(tr)
    assert live.end == len(tr.events)  # untouched by empty_cache
    assert pending.end == 3  # the EMPTY_CACHE event; the later completion does not extend it
    inst = Instance.from_trace(tr, free_at="completed")
    assert sorted((it.start, it.end) for it in inst.items) == [
        (0, 5),
        (1, 3),
    ]  # events: 0,1 alloc; 2 free; 3 empty; 4 done


def test_pending_initial_blocks_need_a_recorded_completion_to_end() -> None:
    """A block pending at record start whose completion the trace never shows is held to the horizon (the
    packing must not assume the stream finished); the same convention as the completed-mode instance."""
    from frag_tax.sim.policies.offline_packer import alloc_order_items

    seg = InitialSegment(
        100,
        2 * MiB,
        0,
        False,
        False,
        (InitialBlock(512, 100, "active_pending_free"), InitialBlock(MiB, 0, "inactive")),
    )
    b = TraceBuilder()
    b.alloc("x", 5)
    t = b.build()
    t.initial = [seg]
    assert alloc_order_items(t)[0].end == len(t.events)
    assert Instance.from_trace(t, free_at="completed").items[0].end == len(t.events)
    t.events.append(Event(9, EventKind.EMPTY_CACHE, 0, 0, 0))
    assert alloc_order_items(t)[0].end == 1  # released by the empty_cache event
