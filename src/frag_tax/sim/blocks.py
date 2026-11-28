"""Data structures of the native allocator: blocks, block pools, expandable segments.

These mirror ``Block``, ``BlockPool`` and ``ExpandableSegment`` in ``CUDACachingAllocator.cpp``.
They hold state only; the rules that change it live in :mod:`frag_tax.sim.native`, the pure
decisions in :mod:`frag_tax.sim.rules`.

Invariants (checked by :func:`frag_tax.sim.inspect.check_invariants`):

* ``prev``/``next`` link the blocks of one segment in address order, and
  ``prev.addr + prev.size == addr``.
* A block is in ``BlockPool.blocks`` iff it is mapped, free (not allocated, not pending) and the
  allocator has not just taken it for a request.
* An unmapped block (expandable segments only) is in ``BlockPool.unmapped`` and never allocated.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from sortedcontainers import SortedKeyList


class PoolKind(enum.Enum):
    """``small_blocks`` (requests up to 1 MiB) or ``large_blocks``."""

    SMALL = "small"
    LARGE = "large"


class Stat(enum.StrEnum):
    """Statistics tracked per pool and in total (names follow ``torch.cuda.memory_stats``)."""

    RESERVED = "reserved"
    ALLOCATED = "allocated"
    ACTIVE = "active"
    REQUESTED = "requested"
    INACTIVE_SPLIT = "inactive_split"


class ExpandableSegment:
    """One expandable segment: a virtual reservation of ``pages`` pages of ``page`` bytes.

    Physical pages are mapped on demand; the mapped total is tracked by the allocator's
    ``reserved`` statistic, not here.
    """

    __slots__ = ("base", "page", "pages")

    def __init__(self, base: int, page: int, pages: int) -> None:
        self.base = base
        self.page = page
        self.pages = pages

    @property
    def size(self) -> int:
        """Reserved address space in bytes (``max_handles_ * segment_size_``)."""
        # src: c10/cuda/CUDACachingAllocator.cpp:893-895 size
        return self.pages * self.page


class Block:
    """A contiguous region of a segment.

    State: free (``allocated`` and ``pending`` both false), allocated, or pending free (freed by
    the program but still used on another stream, ``event_count > 0`` in PyTorch).
    """

    __slots__ = (
        "addr",
        "allocated",
        "counter",
        "gc_base",
        "mapped",
        "next",
        "pending",
        "pool",
        "prev",
        "requested",
        "seg",
        "size",
        "stream",
    )

    def __init__(self, stream: int, size: int, pool: BlockPool | None, addr: int) -> None:
        self.stream = stream
        self.size = size
        self.pool = pool
        self.addr = addr
        self.requested = 0
        self.allocated = False
        self.pending = False
        self.mapped = True
        self.prev: Block | None = None
        self.next: Block | None = None
        self.counter = -1
        self.gc_base = 0
        self.seg: ExpandableSegment | None = None

    def is_split(self) -> bool:
        """Whether the block has a neighbour in its segment."""
        return self.prev is not None or self.next is not None

    def splice(self, before: Block | None, after: Block | None) -> None:
        """Insert this block between ``before`` and ``after`` in the address-order list."""
        # src: c10/cuda/CUDACachingAllocator.cpp:283-293 splice
        if before:
            before.next = self
        self.prev = before
        if after:
            after.prev = self
        self.next = after


def _size_key(b: Block) -> tuple[int, int, int, int]:
    # src: c10/cuda/CUDACachingAllocator.cpp:1225-1237 BlockComparatorSizeCounterAddress
    return (b.stream, b.size, b.counter, b.addr)


def _addr_key(b: Block) -> tuple[int, int]:
    # src: c10/cuda/CUDACachingAllocator.cpp:1240-1245 BlockComparatorAddress
    return (b.stream, b.addr)


class BlockPool:
    """A ``BlockPool``: free blocks ordered by (stream, size, registration counter, address)."""

    def __init__(self, kind: PoolKind) -> None:
        self.kind = kind
        # src: c10/cuda/CUDACachingAllocator.cpp:204-221 BlockPool
        self.blocks: SortedKeyList[Block] = SortedKeyList(key=_size_key)
        self.unmapped: SortedKeyList[Block] = SortedKeyList(key=_addr_key)
        self.get_free_blocks_call_count = 0

    @property
    def is_small(self) -> bool:
        """Whether this is the small pool."""
        return self.kind is PoolKind.SMALL

    def insert(self, b: Block) -> None:
        """Add a free block and stamp its garbage-collection age base."""
        # src: c10/cuda/CUDACachingAllocator.cpp:297-304 insert_into_blocks
        b.gc_base = self.get_free_blocks_call_count
        self.blocks.add(b)

    def erase(self, b: Block) -> None:
        """Remove a free block (it must be in the pool)."""
        # src: c10/cuda/CUDACachingAllocator.cpp:306-311 erase_from_blocks
        self.blocks.remove(b)


@dataclass
class AllocParams:
    """``AllocParams``: what one ``malloc`` call is looking for."""

    stream: int
    size: int
    pool: BlockPool
    alloc_size: int
    expandable: bool
    block: Block | None = None
