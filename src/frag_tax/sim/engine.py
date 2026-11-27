"""The replay engine: feed a trace through any :class:`AllocatorPolicy` and collect metrics.

Trace events fall in two groups. *Inputs* come from the program (``ALLOC``, ``FREE_REQUESTED``,
``FREE_COMPLETED``, ``EMPTY_CACHE``, and ``OOM`` as a failed allocation attempt). *Outputs* are
what the real allocator did in response (``SEGMENT_*``). The engine drives the policy with the
inputs; with ``validate=True`` it compares the policy's outputs and the ``memory_stats``
checkpoints with the recorded ones and reports the first disagreement.

Two inferences are needed because the PyTorch trace does not label causes (see
``docs/simulator.md``): ``FREE_COMPLETED`` entries that directly precede ``SEGMENT_FREE``,
``SEGMENT_UNMAP`` or ``OOM`` entries were caused by the allocator's own synchronize and are not
replayed as inputs; and a run of ``SEGMENT_FREE``/``SEGMENT_UNMAP`` not followed by a segment
allocation or OOM is an ``empty_cache()`` call.
"""

from __future__ import annotations

import logging
from array import array
from dataclasses import dataclass, field
from typing import Any

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory, SimEvent
from frag_tax.trace.schema import Event, EventKind, InitialSegment, Trace

log = logging.getLogger(__name__)

DEFAULT_POOL = "0:0"
_RELEASE_KINDS = frozenset({EventKind.SEGMENT_FREE, EventKind.SEGMENT_UNMAP})
_OUTPUT_KINDS = frozenset(
    {
        EventKind.SEGMENT_ALLOC,
        EventKind.SEGMENT_FREE,
        EventKind.SEGMENT_MAP,
        EventKind.SEGMENT_UNMAP,
    }
)


class ReplayError(RuntimeError):
    """The trace cannot be replayed (unsupported pool, inconsistent addresses, ...)."""


@dataclass
class ReplayOptions:
    """Knobs for :func:`replay`.

    Attributes:
        validate: Compare policy outputs/checkpoints with the trace (native policy only).
        on_oom: ``"stop"`` ends the replay at the first predicted OOM; ``"skip"`` drops the
            failed allocation (and its later free) and carries on.
        infer_sync: Apply the sync/empty_cache inferences described in the module docstring.
        private_pools: ``"error"`` or ``"skip"`` events whose pool id is not ``0:0``.
        frag_samples: Approximate number of fragmentation samples over the trace (0 disables).
        timeline: Keep per-event reserved/allocated/requested arrays.
        check_every: Run ``check_invariants`` on the policy every N input events (0 = never).
    """

    validate: bool = False
    on_oom: str = "stop"
    infer_sync: bool = True
    private_pools: str = "error"
    frag_samples: int = 400
    timeline: bool = True
    check_every: int = 0


@dataclass
class Mismatch:
    """The first disagreement between simulation and the recorded trace."""

    event_index: int
    what: str
    expected: str
    got: str
    sim_state: list[str] = field(default_factory=list)
    trace_state: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Human-readable report with both allocator states side by side."""
        lines = [
            f"first mismatch at event #{self.event_index}: {self.what}",
            f"  expected (trace): {self.expected}",
            f"  simulated:        {self.got}",
            "  --- simulated segments ---",
            *[f"  {x}" for x in self.sim_state],
            "  --- trace-derived segments ---",
            *[f"  {x}" for x in self.trace_state],
        ]
        return "\n".join(lines)


@dataclass
class ReplayResult:
    """Everything measured during one replay."""

    policy: str
    online: bool
    n_events: int = 0
    n_input_events: int = 0
    peak_reserved: int = 0
    peak_allocated: int = 0
    peak_requested: int = 0
    peak_event_index: int = -1
    final_reserved: int = 0
    first_oom_index: int | None = None
    n_oom: int = 0
    n_skipped_pool: int = 0
    n_dropped_allocs: int = 0
    reserved: array[int] = field(default_factory=lambda: array("q"))
    allocated: array[int] = field(default_factory=lambda: array("q"))
    requested: array[int] = field(default_factory=lambda: array("q"))
    event_index: array[int] = field(default_factory=lambda: array("q"))
    frag_index: list[int] = field(default_factory=list)
    frag_free_bytes: list[int] = field(default_factory=list)
    frag_largest_free: list[int] = field(default_factory=list)
    policy_stats: dict[str, Any] = field(default_factory=dict)
    mismatch: Mismatch | None = None
    checkpoints_checked: int = 0

    def external_fragmentation(self) -> list[float]:
        """``1 - largest_free_block / free_bytes`` at each sample (0 when nothing is free)."""
        return [
            0.0 if f == 0 else 1.0 - lf / f
            for f, lf in zip(self.frag_free_bytes, self.frag_largest_free, strict=True)
        ]


def _sync_inferred_mask(events: list[Event]) -> list[bool]:
    """Mark ``FREE_COMPLETED`` runs that directly precede release/OOM entries as sync-caused.

    A completion that directly follows its own ``FREE_REQUESTED`` is the program's immediate free
    (an input), never a synchronize.
    """
    n = len(events)
    mask = [False] * n
    i = 0
    while i < n:
        if events[i].kind is EventKind.FREE_COMPLETED:
            j = i
            while j < n and events[j].kind is EventKind.FREE_COMPLETED:
                j += 1
            if j < n and (events[j].kind in _RELEASE_KINDS or events[j].kind is EventKind.OOM):
                for k in range(i, j):
                    prev = events[k - 1] if k > 0 else None
                    immediate = (  # the program's own free: FREE_REQUESTED + FREE_COMPLETED back to back
                        prev is not None
                        and prev.kind is EventKind.FREE_REQUESTED
                        and prev.addr == events[k].addr
                    )
                    mask[k] = not immediate
            i = j
        else:
            i += 1
    return mask


def _initial_extents(initial: list[InitialSegment]) -> list[tuple[int, int, int, str]]:
    """Live initial blocks as ``(addr, requested, stream, state)``."""
    out = []
    for seg in initial:
        addr = seg.address
        for b in seg.blocks:
            if b.state != "inactive":
                out.append((addr, b.requested_size or b.size, seg.stream, b.state))
            addr += b.size
    return out


class _Validator:
    """Compares simulated segment events with the recorded ones, learning address offsets."""

    def __init__(self, sim: NativeAllocator, trace: Trace) -> None:
        self.sim = sim
        self.trace = trace
        self.tbase: dict[int, int] = {}
        for seg in trace.initial:
            self.tbase[seg.address] = seg.address
        self.live_trace: dict[int, tuple[int, int]] = {}

    def compare_outputs(
        self, expected: list[tuple[int, Event]], got: list[SimEvent]
    ) -> tuple[int, str, str, str] | None:
        """Return ``(event_index, what, expected, got)`` for the first difference, else None."""
        fmt_e = [f"{e.kind.name}({e.size})" for _, e in expected]
        fmt_g = [f"{g.kind.name}({g.size})" for g in got]
        idx0 = expected[0][0] if expected else -1
        if len(expected) != len(got):
            return idx0, "different number of allocator output events", str(fmt_e), str(fmt_g)
        for (idx, e), g in zip(expected, got, strict=True):
            if e.kind != g.kind or e.size != g.size or e.stream != g.stream:
                return (
                    idx,
                    "allocator output differs",
                    f"{e.kind.name} size={e.size} stream={e.stream}",
                    f"{g.kind.name} size={g.size} stream={g.stream}",
                )
            if e.kind is EventKind.OOM:
                continue
            off = g.addr - g.base
            known = self.tbase.get(g.base)
            if known is None:
                self.tbase[g.base] = e.addr - off
            elif known + off != e.addr:
                return (
                    idx,
                    "segment address differs",
                    f"{e.kind.name} at {e.addr:#x}",
                    f"{g.kind.name} at {known + off:#x}",
                )
        return None

    def check_alloc_addr(self, idx: int, ev: Event, h: Handle) -> tuple[int, str, str, str] | None:
        """The simulated block must sit at the recorded offset inside its segment."""
        sim_addr = self.sim.address_of(h)
        base = self.sim.segment_of(h)
        known = self.tbase.get(base)
        off = sim_addr - base
        if known is None:
            self.tbase[base] = ev.addr - off
            return None
        if known + off != ev.addr:
            return (
                idx,
                "block placed at a different offset in its segment",
                f"{ev.addr:#x} (offset {ev.addr - known:#x})",
                f"{known + off:#x} (offset {off:#x})",
            )
        return None

    def sim_state(self) -> list[str]:
        rows = []
        for s in self.sim.segments():
            blocks = " ".join(f"[{o:#x}+{sz // 1024}K {st[:1]}]" for o, sz, st in s["blocks"][:24])
            more = "" if len(s["blocks"]) <= 24 else f" ...(+{len(s['blocks']) - 24})"
            kind = "L" if s["is_large"] else "S"
            exp = "E" if s["is_expandable"] else "-"
            rows.append(f"seg {kind}{exp} stream={s['stream']} {s['total_size'] // 1024} KiB: {blocks}{more}")
        return rows[:40]


def trace_segments(trace: Trace, upto: int) -> list[str]:
    """Segments implied by the recorded events ``[0, upto)`` plus the initial state."""
    segs: dict[int, int] = {}
    for s in trace.initial:
        segs[s.address] = s.total_size
    mapped: dict[int, int] = {}
    for e in trace.events[:upto]:
        if e.kind is EventKind.SEGMENT_ALLOC:
            segs[e.addr] = e.size
        elif e.kind is EventKind.SEGMENT_FREE:
            segs.pop(e.addr, None)
        elif e.kind is EventKind.SEGMENT_MAP:
            mapped[e.addr] = e.size
        elif e.kind is EventKind.SEGMENT_UNMAP:
            mapped.pop(e.addr, None)
    rows = [f"segment @ {a:#x} size {sz // 1024} KiB" for a, sz in sorted(segs.items())]
    rows += [f"mapped   @ {a:#x} size {sz // 1024} KiB" for a, sz in sorted(mapped.items())]
    return rows[:40]


def replay(
    trace: Trace,
    policy: AllocatorPolicy,
    options: ReplayOptions | None = None,
) -> ReplayResult:
    """Replay ``trace`` through ``policy``.

    Args:
        trace: A validated trace.
        policy: A fresh policy instance (it is mutated).
        options: See :class:`ReplayOptions`.

    Returns:
        A :class:`ReplayResult`. With ``options.validate`` its ``mismatch`` is the first
        disagreement with the recorded allocator behaviour, or ``None`` when all agree.

    Raises:
        ReplayError: for events the engine cannot interpret (e.g. a private pool with
            ``private_pools="error"``) or when ``validate`` is requested for a non-native policy.
    """
    opt = options or ReplayOptions()
    events = trace.events
    res = ReplayResult(policy=policy.name, online=policy.online, n_events=len(events))
    native = policy if isinstance(policy, NativeAllocator) else None
    if opt.validate and native is None:
        raise ReplayError("validate=True needs the pytorch_native policy")
    val = _Validator(native, trace) if native is not None and opt.validate else None
    sync_mask = (
        _sync_inferred_mask(events) if opt.infer_sync and native is not None else [False] * len(events)
    )
    immediate_free = not trace.has_free_completed
    policy.prepare(trace)
    handles: dict[int, Handle] = {}
    dropped: set[int] = set()

    # -- initial state ----------------------------------------------------------------
    if trace.initial:
        if native is not None:
            native.load_initial_state(trace.initial)
            handles.update(native.live_handles())
        else:
            for addr, req, stream, state in _initial_extents(trace.initial):
                h = policy.malloc(req, stream, 0)
                handles[addr] = h
                if state == "active_pending_free":
                    policy.free_requested(h, 0)

    frag_every = max(1, len(events) // opt.frag_samples) if opt.frag_samples > 0 else 0
    pending_out: list[tuple[int, Event]] = []
    cps = sorted(trace.checkpoints, key=lambda c: c.event_index)
    cp_i = 0
    n_inputs = 0

    def sample(i: int) -> None:
        r = policy.reserved_bytes()
        a = policy.allocated_bytes()
        q = policy.requested_live_bytes()
        if r > res.peak_reserved:
            res.peak_reserved = r
            res.peak_event_index = i
        if a > res.peak_allocated:
            res.peak_allocated = a
        if q > res.peak_requested:
            res.peak_requested = q
        if opt.timeline:
            res.reserved.append(r)
            res.allocated.append(a)
            res.requested.append(q)
            res.event_index.append(i)
        if frag_every and i % frag_every == 0:
            sizes = policy.free_block_sizes()
            res.frag_index.append(i)
            res.frag_free_bytes.append(sum(sizes))
            res.frag_largest_free.append(max(sizes, default=0))

    def fail(idx: int, what: str, exp: str, got: str) -> None:
        if res.mismatch is None:
            res.mismatch = Mismatch(
                idx,
                what,
                exp,
                got,
                val.sim_state() if val else [],
                trace_segments(trace, idx),
            )

    sample(-1)
    for i, ev in enumerate(events):
        if ev.pool != DEFAULT_POOL:
            if opt.private_pools == "error":
                raise ReplayError(
                    f"event {i} uses memory pool {ev.pool}; private pools / MemPool are out of "
                    "scope (use private_pools='skip' to ignore them)"
                )
            res.n_skipped_pool += 1
            continue
        k = ev.kind
        if k in _OUTPUT_KINDS:
            pending_out.append((i, ev))
            continue
        if k is EventKind.FREE_COMPLETED and sync_mask[i]:
            continue
        # implicit empty_cache: released segments not followed by a re-allocation
        if (
            opt.infer_sync
            and native is not None
            and pending_out
            and k not in (EventKind.ALLOC, EventKind.OOM, EventKind.EMPTY_CACHE)
            and all(e.kind in _RELEASE_KINDS for _, e in pending_out)
        ):
            policy.empty_cache(ev.t_us)
            _finish_group(val, policy, pending_out, fail)
            pending_out = []
            n_inputs += 1
            sample(i)
        if k is EventKind.ALLOC:
            n_inputs += 1
            try:
                h = policy.malloc(ev.size, ev.stream, ev.t_us)
            except OutOfMemory:
                res.n_oom += 1
                if res.first_oom_index is None:
                    res.first_oom_index = i
                _finish_group(val, policy, pending_out, fail, oom_ok=True)
                pending_out = []
                if opt.on_oom == "stop":
                    break
                dropped.add(ev.addr)
                res.n_dropped_allocs += 1
                sample(i)
                continue
            if ev.addr in handles:
                raise ReplayError(f"event {i}: address {ev.addr:#x} allocated twice")
            handles[ev.addr] = h
            if val is not None:
                _finish_group(val, policy, pending_out, fail)
                bad = val.check_alloc_addr(i, ev, h)
                if bad:
                    fail(*bad)
            else:
                policy.drain_events()
            pending_out = []
        elif k is EventKind.FREE_REQUESTED:
            n_inputs += 1
            if ev.addr in dropped:
                continue
            h = handles[ev.addr]
            if immediate_free:
                policy.free(h, ev.t_us)
                del handles[ev.addr]
            else:
                policy.free_requested(h, ev.t_us)
        elif k is EventKind.FREE_COMPLETED:
            n_inputs += 1
            if ev.addr in dropped:
                dropped.discard(ev.addr)
                continue
            policy.free_completed(handles.pop(ev.addr), ev.t_us)
        elif k is EventKind.EMPTY_CACHE:
            n_inputs += 1
            policy.empty_cache(ev.t_us)
            _finish_group(val, policy, pending_out, fail)
            pending_out = []
        else:  # EventKind.OOM: a failed allocation attempt
            n_inputs += 1
            if native is None:
                pending_out = []
                continue
            # a failed allocation attempt: the simulator must fail too
            try:
                h = policy.malloc(ev.size, ev.stream, ev.t_us)
            except OutOfMemory:
                res.n_oom += 1
                if res.first_oom_index is None:
                    res.first_oom_index = i
                got = policy.drain_events()
                if val is not None:
                    expected = [*pending_out, (i, ev)]
                    bad = val.compare_outputs(expected, got)
                    if bad:
                        fail(*bad)
            else:
                policy.free(h, ev.t_us)
                policy.drain_events()
                fail(
                    i,
                    "simulator served an allocation that failed on the real device",
                    f"OOM for {ev.size} B",
                    "allocation succeeded",
                )
            pending_out = []
        while cp_i < len(cps) and cps[cp_i].event_index <= i + 1:
            if val is not None:
                _check_checkpoint(cps[cp_i], native, res, fail, i)
            cp_i += 1
        if opt.check_every and native is not None and n_inputs % opt.check_every == 0:
            native.check_invariants()
        sample(i)
    res.n_input_events = n_inputs
    policy.finish()
    res.final_reserved = policy.reserved_bytes()
    res.policy_stats = policy.stats()
    return res


def _finish_group(
    val: _Validator | None,
    policy: AllocatorPolicy,
    pending_out: list[tuple[int, Event]],
    fail: Any,
    oom_ok: bool = False,
) -> None:
    got = policy.drain_events()
    if val is None:
        return
    if oom_ok:
        got = [g for g in got if g.kind is not EventKind.OOM]
    bad = val.compare_outputs(pending_out, got)
    if bad:
        fail(*bad)


def _check_checkpoint(cp: Any, native: NativeAllocator | None, res: ReplayResult, fail: Any, i: int) -> None:
    assert native is not None
    st = native.memory_stats()
    pairs = [
        ("reserved_bytes", cp.reserved_bytes, st["reserved_bytes.all.current"]),
        ("allocated_bytes", cp.allocated_bytes, st["allocated_bytes.all.current"]),
        ("active_bytes", cp.active_bytes, st["active_bytes.all.current"]),
        ("inactive_split_bytes", cp.inactive_split_bytes, st["inactive_split_bytes.all.current"]),
    ]
    res.checkpoints_checked += 1
    for name, want, got in pairs:
        if want != got:
            fail(i, f"memory_stats checkpoint (step {cp.step}) {name} differs", str(want), str(got))
            return


__all__ = [
    "DeviceModel",
    "Mismatch",
    "ReplayError",
    "ReplayOptions",
    "ReplayResult",
    "replay",
    "trace_segments",
]
