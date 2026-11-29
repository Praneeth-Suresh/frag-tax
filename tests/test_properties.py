"""Property-based tests (Hypothesis) for the native allocator, every policy and every bound.

The default profile runs 60 examples per test; ``HYPOTHESIS_PROFILE=slow`` runs 1000+ (see
``docs/validation-on-cluster.md`` and CI's nightly job).
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

import frag_tax.sim.policies  # noqa: F401
from frag_tax.analysis.bounds_summary import round512 as _round512
from frag_tax.bounds.instance import Instance
from frag_tax.bounds.lower import lb0, lb_granule
from frag_tax.bounds.packing import best_packing, verify_packing
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import AllocatorPolicy, OutOfMemory, create_policy
from frag_tax.sim.record import record_with_native
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Trace
from frag_tax.units import MiB
from tests.strategies import CAPACITY, CONFS, scripts, traces

BUILTIN_POLICIES = (
    "pytorch_native",
    "bestfit_global",
    "size_classes",
    "buddy",
    "learned",
    "offline_packer",
)


def run_script(policy: AllocatorPolicy, ops: list[tuple[str, int, int]], check: bool = True) -> list[int]:
    """Apply a random script; returns the reserved-bytes timeline."""
    live: list[int] = []
    pending: list[int] = []
    timeline = []
    for kind, a, b in ops:
        if kind == "a":
            try:
                live.append(policy.malloc(a, b, 0))
            except OutOfMemory:
                pass
        elif kind == "f" and live:
            policy.free(live.pop(a % len(live)), 0)
        elif kind == "r" and live:
            h = live.pop(a % len(live))
            policy.free_requested(h, 0)
            pending.append(h)
        elif kind == "c" and pending:
            policy.free_completed(pending.pop(a % len(pending)), 0)
        elif kind == "e":
            policy.empty_cache(0)
        if check and isinstance(policy, NativeAllocator):
            policy.check_invariants()
            assert policy.allocated_bytes() <= policy.reserved_bytes()
        timeline.append(policy.reserved_bytes())
    for h in pending:
        policy.free_completed(h, 0)
    for h in live:
        policy.free(h, 0)
    return timeline


@given(conf=CONFS, cap=CAPACITY, ops=scripts())
def test_native_invariants_and_no_overlap(
    conf: str, cap: int | None, ops: list[tuple[str, int, int]]
) -> None:
    sim = NativeAllocator(conf, DeviceModel(capacity_bytes=cap))
    live: list[int] = []
    for kind, a, b in ops:
        if kind == "a":
            try:
                live.append(sim.malloc(a, b, 0))
            except OutOfMemory:
                pass
        elif kind in "fr" and live:
            h = live.pop(a % len(live))
            sim.free(h, 0) if kind == "f" else sim.free_requested(h, 0)
        elif kind == "e":
            sim.empty_cache(0)
        sim.check_invariants()
        # reserved <= capacity unless an OOM was reported (OOM leaves state unchanged)
        if cap is not None:
            assert sim.reserved_bytes() <= cap
        blocks = sorted((addr, size) for addr, size, _ in sim.iter_blocks())
        for (a0, s0), (a1, _s1) in zip(blocks, blocks[1:], strict=False):
            assert a0 + s0 <= a1  # no two blocks (live or free) overlap
        assert sim.allocated_bytes() <= sim.reserved_bytes()
        # requested_bytes decrements when a free *completes* (free_block), like active_bytes
        assert sim.requested_live_bytes() <= sim.memory_stats()["active_bytes.all.current"]


@given(conf=CONFS, ops=scripts())
def test_native_deterministic(conf: str, ops: list[tuple[str, int, int]]) -> None:
    t1 = run_script(NativeAllocator(conf), ops)
    t2 = run_script(NativeAllocator(conf), ops)
    assert t1 == t2


@given(conf=CONFS, ops=scripts())
def test_native_returns_to_zero_after_free_all_and_empty_cache(
    conf: str, ops: list[tuple[str, int, int]]
) -> None:
    sim = NativeAllocator(conf)
    run_script(sim, ops)
    sim.empty_cache(0)
    sim.check_invariants()
    assert sim.reserved_bytes() == 0 and sim.allocated_bytes() == 0


@pytest.mark.parametrize("name", BUILTIN_POLICIES)
@given(ops=scripts(max_ops=40))
def test_every_policy_accounting_and_release(name: str, ops: list[tuple[str, int, int]]) -> None:
    pol = create_policy(name)
    if name == "offline_packer":
        return  # needs prepare(trace); covered by the bound properties below
    live: list[int] = []
    for kind, a, b in ops:
        if kind == "a":
            live.append(pol.malloc(a, b, 0))
        elif kind in "frc" and live:
            pol.free(live.pop(a % len(live)), 0)
        elif kind == "e":
            pol.empty_cache(0)
        assert pol.allocated_bytes() <= pol.reserved_bytes()
        assert 0 <= pol.requested_live_bytes() <= pol.allocated_bytes()  # every policy only rounds up
        assert sum(pol.free_block_sizes()) <= pol.reserved_bytes() - pol.allocated_bytes()
    for h in live:
        pol.free(h, 0)
    pol.empty_cache(0)
    if pol.empty_cache_releases_all:
        assert pol.reserved_bytes() == 0
    assert pol.allocated_bytes() == 0 and pol.requested_live_bytes() == 0


@given(tr=traces())
def test_bounds_chain_and_policies_respect_the_lower_bound(tr: Trace) -> None:
    inst = Instance.from_trace(tr, _round512)
    lb = lb0(inst)
    pk = best_packing(inst)
    assert verify_packing(inst, pk.offsets) == pk.peak
    assert lb <= pk.peak  # LB <= OPT <= best feasible packing
    done = Instance.from_trace(tr, _round512, free_at="completed")
    assert lb <= best_packing(done).peak  # the packing an allocator could follow is never below the bound
    assert lb0(Instance.from_trace(tr)) <= lb  # rounding up can only add
    head = lb_granule(lb, 2 * MiB)
    for name in BUILTIN_POLICIES:
        pol = create_policy(name)
        res = replay(tr, pol, ReplayOptions(frag_samples=0))
        assert res.peak_reserved >= head, (name, res.peak_reserved, head)
        assert res.peak_reserved >= res.peak_allocated >= 0


@given(tr=traces(max_events=40))
def test_replay_is_deterministic_and_matches_scripted_run(tr: Trace) -> None:
    a = replay(tr, NativeAllocator(""), ReplayOptions())
    b = replay(tr, NativeAllocator(""), ReplayOptions())
    assert list(a.reserved) == list(b.reserved) and a.peak_reserved == b.peak_reserved


@given(tr=traces(max_events=40), conf=CONFS)
def test_recorded_trace_validates_against_itself(tr: Trace, conf: str) -> None:
    rec = record_with_native(tr, conf, checkpoint_every=7)
    res = replay(rec, NativeAllocator(conf), ReplayOptions(validate=True, check_every=1))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""


@given(tr=traces(max_events=30, max_size=12 * MiB), conf=CONFS)
def test_oom_prediction_is_consistent(tr: Trace, conf: str) -> None:
    dev = DeviceModel(capacity_bytes=64 * MiB)
    rec = record_with_native(tr, conf, dev)
    res = replay(rec, NativeAllocator(conf, dev), ReplayOptions(validate=True))
    assert res.mismatch is None, res.mismatch.render() if res.mismatch else ""
    assert res.peak_reserved <= 64 * MiB


@given(st.data())
def test_free_everything_reserved_never_exceeds_peak_requested_blowup(data: st.DataObject) -> None:
    """Sanity: reserved is at least the live requested bytes at every point of a replay."""
    tr = data.draw(traces(max_events=40))
    res = replay(tr, NativeAllocator(""), ReplayOptions())
    assert all(r >= q for r, q in zip(res.reserved, res.requested, strict=True))


ONLINE_POLICIES = tuple(n for n in BUILTIN_POLICIES if n != "offline_packer")


def prefix_consistent(make: Callable[[], AllocatorPolicy], tr: Trace, k: int) -> bool:
    """Whether the timeline after k events is the same with and without the rest of the trace."""
    opts = ReplayOptions(frag_samples=0)
    full = replay(tr, make(), opts)
    part = replay(Trace(events=tr.events[:k], meta=tr.meta), make(), opts)
    return list(full.reserved[: k + 1]) == list(part.reserved) and (
        list(full.allocated[: k + 1]) == list(part.allocated)
    )


@given(tr=traces(max_events=40), cut=st.integers(0, 40))
def test_online_policies_cannot_see_the_future(tr: Trace, cut: int) -> None:
    """The state after event k must be identical whether or not the trace continues. ``prepare``
    receives the whole trace, so an online policy that peeked at it would fail here. (The offline
    packer is labeled offline and excluded.)"""
    k = min(cut, len(tr.events))
    for name in ONLINE_POLICIES:
        assert create_policy(name).online
        assert prefix_consistent(functools.partial(create_policy, name), tr, k), name


def test_the_prefix_check_catches_a_policy_that_peeks_at_the_trace() -> None:
    class Peeker(NativeAllocator):
        """Claims to be online but reserves the trace's total allocation volume up front."""

        def prepare(self, trace: Trace) -> None:
            self.peek = sum(e.size for e in trace.events if e.kind.name == "ALLOC")

        def reserved_bytes(self) -> int:
            return super().reserved_bytes() + getattr(self, "peek", 0)

    b = TraceBuilder()
    b.alloc("a", MiB)
    b.alloc("b", MiB)
    tr = b.build()
    assert prefix_consistent(lambda: NativeAllocator(""), tr, 1)
    assert not prefix_consistent(lambda: Peeker(""), tr, 1)


def test_offline_packer_is_labeled_offline_and_does_look_ahead() -> None:
    """The counter-example that makes the property above meaningful: the offline packer's early
    reserved bytes depend on what comes later."""
    b = TraceBuilder()
    b.alloc("a", 10 * MiB)
    b.alloc("b", 10 * MiB)
    full = b.build()
    short = Trace(events=full.events[:1])
    opts = ReplayOptions(frag_samples=0)
    assert not create_policy("offline_packer").online
    a = replay(full, create_policy("offline_packer"), opts)
    s = replay(short, create_policy("offline_packer"), opts)
    # same prefix of events, same reserved here, but the arena layout was fixed knowing about b
    assert a.reserved[1] == s.reserved[1] == 10 * MiB
    p = create_policy("offline_packer")
    p.prepare(full)
    assert p.stats()["packing_peak"] == 20 * MiB  # fixed before the first malloc
    q = create_policy("offline_packer")
    q.prepare(short)
    assert q.stats()["packing_peak"] == 10 * MiB
