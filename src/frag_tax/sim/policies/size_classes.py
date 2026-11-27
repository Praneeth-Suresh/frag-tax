"""Segregated free lists in the style of jemalloc/TCMalloc.

**Online.** Requests are rounded up to a size class (``steps`` classes per power of two, at most
``1/steps`` internal waste). Small classes (up to ``slab_bytes / 8``) are carved from shared
``slab_bytes`` slabs; a slab whose objects are all free returns to a shared slab pool, so a class
cannot hoard memory. Large classes get one device chunk each (rounded to ``granule``), and a freed
chunk waits on its class free list. There is no splitting or coalescing of large chunks: external
fragmentation is traded for internal fragmentation. On a failed device allocation all idle slabs and
chunks are released and the allocation retried, like the native allocator's retry path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory, SimEvent, register_policy
from frag_tax.trace.schema import EventKind
from frag_tax.units import MiB


@dataclass(eq=False)
class _Slab:
    cls: int
    capacity: int
    used: int = 0


@dataclass(eq=False)
class _Alloc:
    cls: int
    requested: int
    slab: _Slab | None
    pending: bool = False


def size_class(size: int, steps: int = 4, minimum: int = 512) -> int:
    """Round ``size`` up to the next class: ``minimum`` then ``steps`` classes per doubling."""
    if size <= minimum:
        return minimum
    top = 1 << (size - 1).bit_length()  # next power of two >= size
    base = top >> 1
    quantum = base // steps
    return base + -(-(size - base) // quantum) * quantum


@register_policy("size_classes")
class SizeClassAllocator(AllocatorPolicy):
    """Segregated-fit allocator with slabs for small and chunks for large classes."""

    online = True

    def __init__(
        self,
        device: DeviceModel | None = None,
        *,
        steps: int = 4,
        slab_bytes: int = 2 * MiB,
        granule: int = 2 * MiB,
        conf: str | None = None,
    ) -> None:
        super().__init__(device)
        self.steps = steps
        self.slab_bytes = slab_bytes
        self.granule = granule
        self.small_max = slab_bytes // 8
        self._allocs: dict[Handle, _Alloc] = {}
        self._next = 1
        self._partial: dict[int, list[_Slab]] = {}  # class -> slabs with free slots
        self._idle_slabs = 0
        self._free_chunks: dict[int, int] = {}  # class chunk bytes -> count
        self._chunk_bytes = 0
        self._slabs = 0
        self._allocated = 0
        self._requested = 0

    def _reserve(self, nbytes: int) -> bool:
        avail = self.device.available
        return avail is None or self.reserved_bytes() + nbytes <= avail

    def _release_idle(self) -> None:
        self._slabs -= self._idle_slabs
        self._idle_slabs = 0
        for cls, n in list(self._free_chunks.items()):
            self._chunk_bytes -= n * self._chunk_size(cls)
            del self._free_chunks[cls]

    def _chunk_size(self, cls: int) -> int:
        return -(-cls // self.granule) * self.granule

    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Allocate from a slab (small) or chunk (large), growing the device footprint if needed."""
        cls = size_class(size, self.steps)
        for attempt in (0, 1):
            alloc = self._try_alloc(cls, size)
            if alloc is not None:
                break
            if attempt == 0:
                self._release_idle()
        else:
            self._emit_oom(cls)
            raise OutOfMemory(cls, self.reserved_bytes(), self._allocated)
        h = self._next
        self._next += 1
        self._allocs[h] = alloc
        self._allocated += cls
        self._requested += size
        return h

    def _emit_oom(self, cls: int) -> None:
        self.sim_events.append(SimEvent(EventKind.OOM, 0, cls, 0))

    def _try_alloc(self, cls: int, size: int) -> _Alloc | None:
        if cls <= self.small_max:
            slabs = self._partial.setdefault(cls, [])
            if not slabs:
                if self._idle_slabs:
                    self._idle_slabs -= 1
                elif self._reserve(self.slab_bytes):
                    self._slabs += 1
                else:
                    return None
                slabs.append(_Slab(cls, self.slab_bytes // cls))
            slab = slabs[-1]
            slab.used += 1
            if slab.used == slab.capacity:
                slabs.pop()
            return _Alloc(cls, size, slab)
        if self._free_chunks.get(cls, 0):
            self._free_chunks[cls] -= 1
        else:
            nbytes = self._chunk_size(cls)
            if not self._reserve(nbytes):
                return None
            self._chunk_bytes += nbytes
        return _Alloc(cls, size, None)

    def free_requested(self, h: Handle, t: int = 0) -> None:
        """Mark ``h`` freed by the program; its slot is reusable only after completion."""
        a = self._allocs[h]
        a.pending = True
        self._allocated -= a.cls
        self._requested -= a.requested

    def free_completed(self, h: Handle, t: int = 0) -> None:
        """Return the slot to its slab or the chunk to its class list."""
        a = self._allocs.pop(h)
        if a.slab is not None:
            slab = a.slab
            if slab.used == slab.capacity:
                self._partial.setdefault(a.cls, []).append(slab)
            slab.used -= 1
            if slab.used == 0:
                self._partial[a.cls].remove(slab)
                self._idle_slabs += 1
        else:
            self._free_chunks[a.cls] = self._free_chunks.get(a.cls, 0) + 1

    def empty_cache(self, t: int = 0) -> None:
        """Release idle slabs and cached chunks."""
        self._release_idle()

    def reserved_bytes(self) -> int:
        """Slabs plus large chunks currently obtained from the device."""
        return self._slabs * self.slab_bytes + self._chunk_bytes

    def allocated_bytes(self) -> int:
        """Class-rounded bytes of live allocations."""
        return self._allocated

    def requested_live_bytes(self) -> int:
        """Requested bytes of live allocations."""
        return self._requested

    def free_block_sizes(self) -> list[int]:
        """Idle slabs, cached chunks and free slots (each usable only for its own class)."""
        sizes = [self.slab_bytes] * self._idle_slabs
        for cls, n in self._free_chunks.items():
            sizes += [self._chunk_size(cls)] * n
        for cls, slabs in self._partial.items():
            sizes += [cls * (s.capacity - s.used) for s in slabs]
        return sizes

    def stats(self) -> dict[str, Any]:
        """Slab and chunk counters."""
        return {
            "slabs": self._slabs,
            "idle_slabs": self._idle_slabs,
            "chunk_bytes": self._chunk_bytes,
        }
