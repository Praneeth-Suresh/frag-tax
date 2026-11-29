"""A dynamic-storage-allocation (DSA) instance extracted from a trace.

An instance is a set of items ``(start, end, size)``: the item occupies ``size`` bytes during the
half-open time interval ``[start, end)``. Time is the index of the trace event, so two items
overlap iff one is allocated before the other is freed. Items that are never freed end at
``horizon``; blocks live before the trace started begin at time ``-1``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from frag_tax.trace.schema import EventKind, Trace


@dataclass(frozen=True)
class Item:
    """One allocation: occupies ``size`` bytes over ``[start, end)``."""

    start: int
    end: int
    size: int
    stream: int = 0

    def overlaps(self, other: Item) -> bool:
        """Whether the two lifetimes share a moment."""
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class Instance:
    """A DSA instance."""

    items: tuple[Item, ...]
    horizon: int

    @classmethod
    def from_trace(
        cls,
        trace: Trace,
        size_fn: Callable[[int], int] | None = None,
        *,
        free_at: str = "requested",
    ) -> Instance:
        """Extract the instance from a trace.

        Args:
            trace: Source trace; events in non-default pools are ignored.
            size_fn: Maps requested bytes to the bytes an ideal allocator must give, e.g. rounding
                to 512 B. ``None`` keeps requested sizes.
            free_at: ``"requested"`` ends a lifetime when the program frees the tensor (the fair
                baseline: no allocator can reuse the bytes earlier). ``"completed"`` ends it when
                the free completes (valid only for allocators bound by the same stream events); an
                ``EMPTY_CACHE`` event completes every free requested before it.
        """
        if free_at not in ("requested", "completed"):
            raise ValueError("free_at must be 'requested' or 'completed'")
        completed_mode = free_at == "completed"
        end_kind = EventKind.FREE_COMPLETED if completed_mode else EventKind.FREE_REQUESTED
        fn = size_fn or (lambda s: s)
        open_: dict[int, tuple[int, int, int]] = {}
        pending: set[int] = set()  # freed by the program, completion not seen yet (completed mode)
        items: list[Item] = []
        for seg in trace.initial:
            addr = seg.address
            for b in seg.blocks:
                if b.state == "active_allocated" or (b.state == "active_pending_free" and completed_mode):
                    open_[addr] = (-1, fn(b.requested_size or b.size), seg.stream)
                    if b.state == "active_pending_free":
                        pending.add(addr)
                addr += b.size
        has_completed = trace.has_free_completed
        for i, e in enumerate(trace.events):
            if e.pool != "0:0":
                continue
            if e.kind is EventKind.ALLOC:
                open_[e.addr] = (i, fn(e.size), e.stream)
                pending.discard(e.addr)
            elif e.kind is EventKind.EMPTY_CACHE:
                # empty_cache() synchronizes the device, so every free requested so far has completed; the
                # converter drops the FREE_COMPLETED rows that synchronize caused, this event stands for them
                if completed_mode:
                    for addr in sorted(pending):
                        s, sz, st = open_.pop(addr)
                        items.append(Item(s, i, sz, st))
                    pending.clear()
            elif e.addr in open_ and (
                e.kind is end_kind or (not has_completed and e.kind is EventKind.FREE_REQUESTED)
            ):
                s, sz, st = open_.pop(e.addr)
                items.append(Item(s, i, sz, st))
                pending.discard(e.addr)
            elif e.kind is EventKind.FREE_REQUESTED and e.addr in open_:
                pending.add(e.addr)
        horizon = len(trace.events)
        items.extend(Item(s, horizon, sz, st) for s, sz, st in open_.values())
        return cls(tuple(sorted(items, key=lambda it: (it.start, it.end, it.size))), horizon)
