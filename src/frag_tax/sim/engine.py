"""The replay engine: feed a trace through any :class:`AllocatorPolicy` and collect metrics.

Trace events fall in two groups. *Inputs* come from the program (``ALLOC``, ``FREE_REQUESTED``,
``FREE_COMPLETED``, ``EMPTY_CACHE``, and ``OOM`` as a failed allocation attempt). *Outputs* are
what the real allocator did in response (``SEGMENT_*``). The engine drives the policy with the
inputs; with ``validate=True`` it also compares the policy's outputs and the ``memory_stats``
checkpoints with the recorded ones and reports the first disagreement (:mod:`frag_tax.sim.validate`).
Inferring which entries are inputs is in :mod:`frag_tax.sim.trace_inference`.

Pending frees (``record_stream``): the engine tracks which recorded addresses have a requested
but not yet completed free. A synchronize inside the allocator (``empty_cache``, the OOM retry)
completes all of them. ``EMPTY_CACHE`` (tagged or inferred) therefore completes every pending free
for every policy before the cache is emptied, and a sync-caused ``FREE_COMPLETED`` (see
:mod:`frag_tax.sim.trace_inference`) is applied to the native model right after the input that
caused the synchronize, in case the model did not synchronize itself.

Flow of one event (see ``docs/code-tour.md``): :meth:`Replayer.run` -> :meth:`Replayer._step` ->
one ``_on_*`` handler -> the policy -> :meth:`Replayer._sample` records the metrics.
"""

from __future__ import annotations

import enum
import logging
from array import array
from dataclasses import dataclass, field
from typing import Any

from frag_tax.sim.native import NativeAllocator
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory
from frag_tax.sim.trace_inference import (
    IMPLICIT_EMPTY_CACHE_EXCLUDED,
    OUTPUT_KINDS,
    RELEASE_KINDS,
    initial_extents,
    sync_inferred_mask,
)
from frag_tax.sim.validate import (
    Discrepancy,
    Mismatch,
    OutputValidator,
    check_checkpoint,
    trace_segments,
)
from frag_tax.trace.schema import STATE_PENDING_FREE, Event, EventKind, Trace

log = logging.getLogger(__name__)

DEFAULT_POOL = "0:0"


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


class _Flow(enum.Enum):
    """What the main loop does after an event handler returns."""

    FINISH = "finish"  # run checkpoint checks, invariant checks and take a sample
    SKIP = "skip"  # nothing more to do for this event
    SAMPLE_ONLY = "sample"  # take a sample but skip checks (a dropped allocation)
    STOP = "stop"  # end the replay (first predicted OOM with on_oom="stop")


class Replayer:
    """Drives one policy through one trace. Use :func:`replay` rather than this class directly."""

    def __init__(self, trace: Trace, policy: AllocatorPolicy, options: ReplayOptions) -> None:
        self.trace = trace
        self.policy = policy
        self.opt = options
        self.events = trace.events
        self.res = ReplayResult(policy=policy.name, online=policy.online, n_events=len(self.events))
        self.native = policy if isinstance(policy, NativeAllocator) else None
        if options.validate and self.native is None:
            raise ReplayError("validate=True needs the pytorch_native policy")
        self.validator = OutputValidator(self.native, trace) if self.native and options.validate else None
        self.sync_mask = (
            sync_inferred_mask(self.events)
            if options.infer_sync and self.native is not None
            else [False] * len(self.events)
        )
        self.immediate_free = not trace.has_free_completed
        self.handles: dict[int, Handle] = {}  # recorded address -> policy handle
        self.pending: dict[int, Handle] = {}  # recorded address -> handle with a requested, open free
        self.deferred: list[Handle] = []  # sync-completed handles to complete after the next input
        self.dropped: set[int] = set()  # addresses whose allocation failed (on_oom="skip")
        self.pending_out: list[tuple[int, Event]] = []  # recorded outputs awaiting their input event
        self.checkpoints = sorted(trace.checkpoints, key=lambda c: c.event_index)
        self.next_checkpoint = 0
        self.frag_every = max(1, len(self.events) // options.frag_samples) if options.frag_samples > 0 else 0

    # -- driver -----------------------------------------------------------------------------
    def run(self) -> ReplayResult:
        """Replay every event and return the collected result."""
        self.policy.prepare(self.trace)
        self._load_initial_state()
        self._sample(-1)
        for i, ev in enumerate(self.events):
            flow = self._step(i, ev)
            if flow is _Flow.STOP:
                break
            if flow is _Flow.FINISH:
                self._check_checkpoints(i)
                if (
                    self.opt.check_every
                    and self.native
                    and self.res.n_input_events % self.opt.check_every == 0
                ):
                    self.native.check_invariants()
                self._sample(i)
            elif flow is _Flow.SAMPLE_ONLY:
                self._sample(i)
        else:
            self._maybe_implicit_empty_cache(len(self.events) - 1, None)  # a trailing release run
        self.policy.finish()
        self.res.final_reserved = self.policy.reserved_bytes()
        self.res.policy_stats = self.policy.stats()
        return self.res

    def _load_initial_state(self) -> None:
        """Put the allocator into the state recorded when tracing started."""
        if not self.trace.initial:
            return
        if self.native is not None:
            self.native.load_initial_state(self.trace.initial)
            self.handles.update(self.native.live_handles())
            open_frees = set(self.native.pending_handles())
            self.pending.update({a: h for a, h in self.handles.items() if h in open_frees})
            return
        for addr, requested, stream, state in initial_extents(self.trace.initial):
            h = self.policy.malloc(requested, stream, 0)  # other policies see them as ordinary allocations
            self.handles[addr] = h
            if state == STATE_PENDING_FREE:
                self.policy.free_requested(h, 0)
                self.pending[addr] = h

    def _step(self, i: int, ev: Event) -> _Flow:
        """Dispatch one event to its handler."""
        if ev.pool != DEFAULT_POOL:
            if self.opt.private_pools == "error":
                raise ReplayError(
                    f"event {i} uses memory pool {ev.pool}; private pools / MemPool are out of "
                    "scope (use private_pools='skip' to ignore them)"
                )
            self.res.n_skipped_pool += 1
            return _Flow.SKIP
        kind = ev.kind
        if kind in OUTPUT_KINDS:
            self.pending_out.append((i, ev))
            return _Flow.SKIP
        if kind is EventKind.FREE_COMPLETED and self.sync_mask[i]:
            return self._on_sync_completed(ev)
        self._maybe_implicit_empty_cache(i, ev)
        if kind is EventKind.ALLOC:
            flow = self._on_alloc(i, ev)
        elif kind is EventKind.FREE_REQUESTED:
            flow = self._on_free_requested(ev)
        elif kind is EventKind.FREE_COMPLETED:
            flow = self._on_free_completed(ev)
        elif kind is EventKind.EMPTY_CACHE:
            flow = self._on_empty_cache(ev)
        else:
            flow = self._on_oom_probe(i, ev)  # EventKind.OOM
        self._complete_deferred(ev.t_us)
        return flow

    # -- pending frees ---------------------------------------------------------------------------
    def _on_sync_completed(self, ev: Event) -> _Flow:
        """A completion caused by the allocator's synchronize: the address is free for reuse now, and the
        native model normally reproduces the completion itself inside the next input."""
        if ev.addr in self.dropped:
            self.dropped.discard(ev.addr)
            return _Flow.SKIP
        self.pending.pop(ev.addr, None)
        self.deferred.append(self.handles.pop(ev.addr))
        return _Flow.SKIP

    def _complete_deferred(self, t: int) -> None:
        """Complete sync-caused frees the policy has not completed itself (a no-op for those it has)."""
        for h in self.deferred:
            self.policy.free_completed(h, t)
        self.deferred = []

    def _complete_all_pending(self, t: int) -> None:
        """``empty_cache`` synchronizes the device first, which completes every pending free."""
        # src: c10/cuda/CUDACachingAllocator.cpp:4218-4262 release_cached_blocks
        self._complete_deferred(t)
        for addr, h in self.pending.items():
            self.policy.free_completed(h, t)
            del self.handles[addr]
        self.pending = {}

    # -- input handlers -----------------------------------------------------------------------
    def _maybe_implicit_empty_cache(self, i: int, ev: Event | None) -> None:
        """Released segments that no allocation explains are an ``empty_cache()`` call (all policies).

        ``ev`` is the next input event, or ``None`` at the end of the trace.
        """
        if (
            self.opt.infer_sync
            and self.pending_out
            and (ev is None or ev.kind not in IMPLICIT_EMPTY_CACHE_EXCLUDED)
            and all(e.kind in RELEASE_KINDS for _, e in self.pending_out)
        ):
            t = self.pending_out[-1][1].t_us
            self._complete_all_pending(t)
            self.policy.empty_cache(t)
            self._compare_outputs()
            self.res.n_input_events += 1
            self._sample(i)

    def _on_alloc(self, i: int, ev: Event) -> _Flow:
        self.res.n_input_events += 1
        try:
            h = self.policy.malloc(ev.size, ev.stream, ev.t_us)
        except OutOfMemory:
            self._record_oom(i)
            self._compare_outputs(ignore_oom=True)
            if self.opt.on_oom == "stop":
                return _Flow.STOP
            self.dropped.add(ev.addr)
            self.res.n_dropped_allocs += 1
            return _Flow.SAMPLE_ONLY
        if ev.addr in self.handles:
            raise ReplayError(f"event {i}: address {ev.addr:#x} allocated twice")
        self.handles[ev.addr] = h
        if self.validator is not None:
            self._compare_outputs()
            self._report(self.validator.check_alloc_addr(i, ev, h))
        else:
            self.policy.drain_events()
            self.pending_out = []
        return _Flow.FINISH

    def _on_free_requested(self, ev: Event) -> _Flow:
        self.res.n_input_events += 1
        if ev.addr in self.dropped:
            return _Flow.SKIP
        h = self.handles[ev.addr]
        if self.immediate_free:
            self.policy.free(h, ev.t_us)
            del self.handles[ev.addr]
        else:
            self.policy.free_requested(h, ev.t_us)
            self.pending[ev.addr] = h
        return _Flow.FINISH

    def _on_free_completed(self, ev: Event) -> _Flow:
        self.res.n_input_events += 1
        if ev.addr in self.dropped:
            self.dropped.discard(ev.addr)
            return _Flow.SKIP
        self.pending.pop(ev.addr, None)
        self.policy.free_completed(self.handles.pop(ev.addr), ev.t_us)
        return _Flow.FINISH

    def _on_empty_cache(self, ev: Event) -> _Flow:
        self.res.n_input_events += 1
        self._complete_all_pending(ev.t_us)
        self.policy.empty_cache(ev.t_us)
        self._compare_outputs()
        return _Flow.FINISH

    def _on_oom_probe(self, i: int, ev: Event) -> _Flow:
        """A recorded failed allocation: a native simulator must fail too (others ignore it)."""
        self.res.n_input_events += 1
        if self.native is None:
            self.pending_out = []
            return _Flow.SKIP
        try:
            h = self.policy.malloc(ev.size, ev.stream, ev.t_us)
        except OutOfMemory:
            self._record_oom(i)
            got = self.policy.drain_events()
            if self.validator is not None:
                self._report(self.validator.compare_outputs([*self.pending_out, (i, ev)], got))
        else:
            self.policy.free(h, ev.t_us)
            self.policy.drain_events()
            self._report(
                Discrepancy(
                    i,
                    "simulator served an allocation that failed on the real device",
                    f"OOM for {ev.size} B",
                    "allocation succeeded",
                )
            )
        self.pending_out = []
        return _Flow.FINISH

    # -- bookkeeping --------------------------------------------------------------------------
    def _record_oom(self, i: int) -> None:
        self.res.n_oom += 1
        if self.res.first_oom_index is None:
            self.res.first_oom_index = i

    def _compare_outputs(self, ignore_oom: bool = False) -> None:
        """Drain the policy's output events, compare them with the recorded ones, reset the buffer."""
        got = self.policy.drain_events()
        if self.validator is not None:
            if ignore_oom:
                got = [g for g in got if g.kind is not EventKind.OOM]
            self._report(self.validator.compare_outputs(self.pending_out, got))
        self.pending_out = []

    def _report(self, d: Discrepancy | None) -> None:
        """Keep only the first discrepancy, with both allocator states."""
        if d is not None and self.res.mismatch is None:
            self.res.mismatch = Mismatch(
                d.event_index,
                d.what,
                d.expected,
                d.got,
                self.validator.sim_state() if self.validator else [],
                trace_segments(self.trace, d.event_index),
            )

    def _check_checkpoints(self, i: int) -> None:
        """Compare every ``memory_stats()`` checkpoint recorded at or before this event."""
        while (
            self.next_checkpoint < len(self.checkpoints)
            and self.checkpoints[self.next_checkpoint].event_index <= i + 1
        ):
            if self.validator is not None and self.native is not None:
                self.res.checkpoints_checked += 1
                self._report(check_checkpoint(self.checkpoints[self.next_checkpoint], self.native, i))
            self.next_checkpoint += 1

    def _sample(self, i: int) -> None:
        """Record reserved/allocated/requested bytes (and a fragmentation sample) after event ``i``."""
        res, policy = self.res, self.policy
        r, a, q = policy.reserved_bytes(), policy.allocated_bytes(), policy.requested_live_bytes()
        if r > res.peak_reserved:
            res.peak_reserved = r
            res.peak_event_index = i
        res.peak_allocated = max(res.peak_allocated, a)
        res.peak_requested = max(res.peak_requested, q)
        if self.opt.timeline:
            res.reserved.append(r)
            res.allocated.append(a)
            res.requested.append(q)
            res.event_index.append(i)
        if self.frag_every and i % self.frag_every == 0:
            sizes = policy.free_block_sizes()
            res.frag_index.append(i)
            res.frag_free_bytes.append(sum(sizes))
            res.frag_largest_free.append(max(sizes, default=0))


def replay(trace: Trace, policy: AllocatorPolicy, options: ReplayOptions | None = None) -> ReplayResult:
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
    return Replayer(trace, policy, options or ReplayOptions()).run()


__all__ = ["Mismatch", "ReplayError", "ReplayOptions", "ReplayResult", "Replayer", "replay", "trace_segments"]
