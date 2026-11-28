"""Worked example for docs/extending.md: a new allocator policy in one file.

``first_fit_arena`` keeps one growing arena (an ordered list of free ranges), serves each request
from the lowest free range that fits and merges neighbours on free. It is **online**: it uses only
the past. Register it by importing this module; ``create_policy("first_fit_arena")`` then works and
``ftax replay --plugin first_fit_policy --policy first_fit_arena`` imports and uses it.
"""

from __future__ import annotations

from frag_tax.sim.config import DeviceModel
from frag_tax.sim.policy import AllocatorPolicy, Handle, OutOfMemory, register_policy

ALIGN = 512


@register_policy("first_fit_arena")
class FirstFitArena(AllocatorPolicy):
    """One arena, first fit, coalescing. Reserved bytes = high-water mark of the arena."""

    online = True

    def __init__(self, device: DeviceModel | None = None, conf: str | None = None) -> None:
        super().__init__(device)
        self.free_ranges: list[tuple[int, int]] = []  # sorted (offset, size)
        self.top = 0
        self.live: dict[Handle, tuple[int, int, int]] = {}  # offset, rounded size, requested
        self._next = 1

    def malloc(self, size: int, stream: int, t: int = 0) -> Handle:
        """Lowest free range that fits, else extend the arena."""
        need = -(-size // ALIGN) * ALIGN
        for i, (off, sz) in enumerate(self.free_ranges):
            if sz >= need:
                if sz == need:
                    del self.free_ranges[i]
                else:
                    self.free_ranges[i] = (off + need, sz - need)
                break
        else:
            avail = self.device.available
            if avail is not None and self.top + need > avail:
                raise OutOfMemory(need, self.top, self.allocated_bytes())
            off, self.top = self.top, self.top + need
        h = self._next
        self._next += 1
        self.live[h] = (off, need, size)
        return h

    def free_requested(self, h: Handle, t: int = 0) -> None:
        """Nothing to do until the free completes."""

    def free_completed(self, h: Handle, t: int = 0) -> None:
        """Return the range and merge with neighbours."""
        off, sz, _ = self.live.pop(h)
        ranges = sorted([*self.free_ranges, (off, sz)])
        merged: list[tuple[int, int]] = []
        for o, s in ranges:
            if merged and merged[-1][0] + merged[-1][1] == o:
                merged[-1] = (merged[-1][0], merged[-1][1] + s)
            else:
                merged.append((o, s))
        self.free_ranges = merged

    def empty_cache(self, t: int = 0) -> None:
        """Shrink the arena by dropping a free range at its end."""
        if self.free_ranges and self.free_ranges[-1][0] + self.free_ranges[-1][1] == self.top:
            self.top = self.free_ranges.pop()[0]

    def reserved_bytes(self) -> int:
        """High-water mark of the arena."""
        return self.top

    def allocated_bytes(self) -> int:
        """Aligned bytes of live allocations."""
        return sum(sz for _, sz, _ in self.live.values())

    def requested_live_bytes(self) -> int:
        """Requested bytes of live allocations."""
        return sum(r for _, _, r in self.live.values())

    def free_block_sizes(self) -> list[int]:
        """Sizes of the free ranges."""
        return [sz for _, sz in self.free_ranges]
