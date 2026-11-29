"""Offline heuristic packer: a feasible upper bound on OPT.

**Offline**: it reads the whole trace in :meth:`prepare` and fixes every offset in advance, so it
is *not* a runnable allocator. It runs the best-fit/first-fit-decreasing family
(:func:`frag_tax.bounds.packing.best_packing`) on the trace's lifetimes and replays the result:
``reserved`` is the high-water mark of the packing, rounded up to the driver granule.
"""

from __future__ import annotations

from typing import Any

from frag_tax.bounds.instance import Instance, Item
from frag_tax.bounds.packing import best_packing
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory, SimEvent, register_policy
from frag_tax.trace.schema import EventKind, Trace
from frag_tax.units import MiB

MIN_BLOCK = 512


def alloc_order_items(trace: Trace) -> list[Item]:
    """Items in the order the engine will call ``malloc`` (initial live blocks first).

    A block is unusable until its free *completes*, so lifetimes end at ``FREE_COMPLETED`` (at
    ``FREE_REQUESTED`` for traces that record no completions), at the ``EMPTY_CACHE`` event that follows
    the free (it synchronizes the device, and the converter drops the completions it caused), or at the
    end of the trace. Sizes are rounded to 512 B. A block that was already pending when recording
    started is held until its completion is seen: same convention as
    ``Instance.from_trace(free_at="completed")``.
    """

    def rnd(s: int) -> int:
        return -(-max(s, 1) // MIN_BLOCK) * MIN_BLOCK

    completed_mode = trace.has_free_completed
    end_kind = EventKind.FREE_COMPLETED if completed_mode else EventKind.FREE_REQUESTED
    n = len(trace.events)
    items: list[Item] = []
    open_: dict[int, int] = {}  # address -> index in items
    pending: set[int] = set()  # freed by the program, completion not seen yet

    def close(addr: int, at: int) -> None:
        k = open_.pop(addr)
        old = items[k]
        items[k] = Item(old.start, at, old.size, old.stream)

    for seg in trace.initial:
        a = seg.address
        for b in seg.blocks:
            if b.state != "inactive":
                open_[a] = len(items)
                items.append(Item(0, n, rnd(b.requested_size or b.size), seg.stream))
                if b.state == "active_pending_free":
                    pending.add(a)
            a += b.size
    for i, e in enumerate(trace.events):
        if e.pool != "0:0":
            continue
        if e.kind is EventKind.ALLOC:
            open_[e.addr] = len(items)
            items.append(Item(i, n, rnd(e.size), e.stream))
            pending.discard(e.addr)
        elif e.kind is EventKind.EMPTY_CACHE:
            for addr in sorted(pending):
                close(addr, i)
            pending.clear()
        elif e.kind is end_kind and e.addr in open_:
            close(e.addr, i)
            pending.discard(e.addr)
        elif completed_mode and e.kind is EventKind.FREE_REQUESTED and e.addr in open_:
            pending.add(e.addr)
    return items


@register_policy("offline_packer")
class OfflinePacker(AllocatorPolicy):
    """Replays a precomputed best-of-heuristics packing. Offline: sees the future."""

    online = False
    empty_cache_releases_all = False

    def __init__(
        self, device: DeviceModel | None = None, *, granule: int = 2 * MiB, conf: str | None = None
    ) -> None:
        super().__init__(device)
        self.granule = granule
        self._offsets: list[int] = []
        self._items: list[Item] = []
        self._k = 0
        self._live: dict[Handle, tuple[int, int, int]] = {}  # off, size, requested
        self._high = 0
        self._allocated = 0
        self._requested = 0
        self.method = ""
        self.packing_peak = 0

    def prepare(self, trace: Trace) -> None:
        """Pack the whole trace (the offline step)."""
        self._items = alloc_order_items(trace)
        pk = best_packing(Instance(tuple(self._items), len(trace.events)))
        self._offsets = list(pk.offsets)
        self.method = pk.method
        self.packing_peak = pk.peak

    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Return the next precomputed slot; the arena grows to the packing's high-water mark."""
        k = self._k
        if k >= len(self._items):
            raise RuntimeError("offline_packer replayed more allocations than prepare() saw")
        self._k += 1
        item, off = self._items[k], self._offsets[k]
        end = off + item.size
        high = max(self._high, end)
        avail = self.device.available
        if avail is not None and -(-high // self.granule) * self.granule > avail:
            self.sim_events.append(SimEvent(EventKind.OOM, 0, item.size, stream))
            raise OutOfMemory(item.size, self._high, self._allocated)
        self._high = high
        h = k + 1
        self._live[h] = (off, item.size, size)
        self._allocated += item.size
        self._requested += size
        return h

    def free_requested(self, h: Handle, t: int = 0) -> None:
        """Account the free; slots are conflict-free by construction."""
        _, sz, req = self._live[h]
        self._allocated -= sz
        self._requested -= req

    def free_completed(self, h: Handle, t: int = 0) -> None:
        """Forget the allocation."""
        del self._live[h]

    def empty_cache(self, t: int = 0) -> None:
        """No-op: the arena is a single static region."""

    def reserved_bytes(self) -> int:
        """High-water mark of the packing so far, rounded up to the granule."""
        return -(-self._high // self.granule) * self.granule

    def allocated_bytes(self) -> int:
        """Live bytes (512 B rounded)."""
        return self._allocated

    def requested_live_bytes(self) -> int:
        """Requested live bytes."""
        return self._requested

    def free_block_sizes(self) -> list[int]:
        """The packing is static: report one free region of the unused arena slack."""
        return [max(self.reserved_bytes() - self._allocated, 0)]

    def stats(self) -> dict[str, Any]:
        """Which heuristic won and the packing peak."""
        return {"method": self.method, "packing_peak": self.packing_peak}
