"""Binary buddy allocator.

**Online.** Device memory is taken in power-of-two *regions* (at least ``min_region``). Inside a
region, blocks split in halves down to ``min_block`` and a freed block merges with its buddy when
the buddy is free. Up to 50% internal fragmentation (a request just above a power of two), but
merging is cheap and exact. Fully free regions stay cached until ``empty_cache`` or an OOM retry.
"""

from __future__ import annotations

from typing import Any

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory, SimEvent, register_policy
from frag_tax.trace.schema import EventKind
from frag_tax.units import MiB


class _Region:
    """One power-of-two region with per-order free sets of offsets."""

    def __init__(self, order: int) -> None:
        self.order = order
        self.free: dict[int, set[int]] = {order: {0}}
        self.used = 0


@register_policy("buddy")
class BuddyAllocator(AllocatorPolicy):
    """Buddy system over power-of-two regions."""

    online = True

    def __init__(
        self,
        device: DeviceModel | None = None,
        *,
        min_block: int = 512,
        min_region: int = 2 * MiB,
        conf: str | None = None,
    ) -> None:
        super().__init__(device)
        self.min_order = min_block.bit_length() - 1
        self.min_region_order = min_region.bit_length() - 1
        self._regions: list[_Region] = []
        self._allocs: dict[Handle, tuple[_Region, int, int, int]] = {}  # region, off, order, req
        self._next = 1
        self._reserved = 0
        self._allocated = 0
        self._requested = 0

    @staticmethod
    def _order_for(size: int, min_order: int) -> int:
        return max((size - 1).bit_length(), min_order)

    def _take(self, region: _Region, order: int) -> int | None:
        k = order
        while k <= region.order and not region.free.get(k):
            k += 1
        if k > region.order:
            return None
        off = min(region.free[k])
        region.free[k].remove(off)
        while k > order:
            k -= 1
            region.free.setdefault(k, set()).add(off + (1 << k))
        return off

    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Best region first (smallest sufficient free block), else a new region."""
        order = self._order_for(size, self.min_order)
        for attempt in (0, 1):
            got = self._find(order)
            if got is None:
                r_order = max(order, self.min_region_order)
                avail = self.device.available
                if avail is None or self._reserved + (1 << r_order) <= avail:
                    reg = _Region(r_order)
                    self._regions.append(reg)
                    self._reserved += 1 << r_order
                    got = (reg, self._take(reg, order) or 0)
            if got is not None:
                break
            if attempt == 0:
                self.empty_cache()
        else:
            self.sim_events.append(SimEvent(EventKind.OOM, 0, 1 << order, 0))
            raise OutOfMemory(1 << order, self._reserved, self._allocated)
        reg, off = got
        reg.used += 1 << order
        h = self._next
        self._next += 1
        self._allocs[h] = (reg, off, order, size)
        self._allocated += 1 << order
        self._requested += size
        return h

    def _find(self, order: int) -> tuple[_Region, int] | None:
        best: tuple[int, _Region] | None = None
        for reg in self._regions:
            for k in range(order, reg.order + 1):
                if reg.free.get(k):
                    if best is None or k < best[0]:
                        best = (k, reg)
                    break
        if best is None:
            return None
        off = self._take(best[1], order)
        assert off is not None
        return best[1], off

    def free_requested(self, h: Handle, t: int = 0) -> None:
        """Program-level free (memory stays unusable until completion)."""
        _, _, order, req = self._allocs[h]
        self._allocated -= 1 << order
        self._requested -= req

    def free_completed(self, h: Handle, t: int = 0) -> None:
        """Merge the block with its buddy as far as possible."""
        reg, off, order, _ = self._allocs.pop(h)
        reg.used -= 1 << order
        while order < reg.order:
            buddy = off ^ (1 << order)
            if buddy in reg.free.get(order, ()):
                reg.free[order].remove(buddy)
                off = min(off, buddy)
                order += 1
            else:
                break
        reg.free.setdefault(order, set()).add(off)

    def empty_cache(self, t: int = 0) -> None:
        """Release regions that are entirely free."""
        keep = []
        for reg in self._regions:
            if reg.used == 0:
                self._reserved -= 1 << reg.order
            else:
                keep.append(reg)
        self._regions = keep

    def reserved_bytes(self) -> int:
        """Sum of region sizes."""
        return self._reserved

    def allocated_bytes(self) -> int:
        """Power-of-two-rounded bytes of live blocks."""
        return self._allocated

    def requested_live_bytes(self) -> int:
        """Requested bytes of live allocations."""
        return self._requested

    def free_block_sizes(self) -> list[int]:
        """Sizes of free buddy blocks."""
        return [1 << k for reg in self._regions for k, v in reg.free.items() for _ in v]

    def stats(self) -> dict[str, Any]:
        """Region count."""
        return {"regions": len(self._regions)}
