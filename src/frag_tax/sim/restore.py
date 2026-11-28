"""Rebuild a :class:`~frag_tax.sim.native.NativeAllocator` from the state captured at record start.

Real traces begin with segments and blocks already in place (model weights, caches). Without
this state the first frees refer to blocks the simulator never saw.

Assumptions (the snapshot API does not expose more): non-expandable segments get registration
counters in address order; all contiguous mapped runs of one (pool, stream) belong to a single
expandable segment, with unmapped blocks filling the gaps between them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from frag_tax.sim.blocks import Block, ExpandableSegment, Stat
from frag_tax.sim.constants import ADDRESS_ALIGNMENT, SMALL_SEGMENT_SIZE
from frag_tax.trace.schema import STATE_ALLOCATED, STATE_FREE, STATE_PENDING_FREE, InitialSegment

if TYPE_CHECKING:
    from frag_tax.sim.native import NativeAllocator


# -- restoring an initial state -----------------------------------------------------------------
def restore_initial_state(alloc: NativeAllocator, segments: list[InitialSegment]) -> None:
    """Rebuild the allocator state captured when recording started.

    Non-expandable segments are restored one by one in address order (the registration
    counter that breaks size ties is not exposed by the snapshot API; address order is the
    best available proxy). Expandable runs of one (pool, stream) are restored into a single
    segment, with unmapped blocks filling the gaps. See ``docs/simulator.md``.
    """
    if alloc._blocks:
        raise RuntimeError("load_initial_state must be called on a fresh allocator")
    by_key: dict[tuple[bool, int], list[InitialSegment]] = {}
    for seg in sorted(segments, key=lambda s: s.address):
        if seg.is_expandable:
            by_key.setdefault((seg.is_large, seg.stream), []).append(seg)
        else:
            _restore_plain(alloc, seg)
    for (is_large, stream), runs in by_key.items():
        _restore_expandable(alloc, is_large, stream, runs)


def _restore_block_state(alloc: NativeAllocator, blk: Block, state: str, requested: int) -> None:
    pool = blk.pool
    assert pool is not None
    if state == STATE_FREE:
        return
    blk.requested = requested
    alloc._bump(Stat.ACTIVE, pool, blk.size)
    alloc._bump(Stat.REQUESTED, pool, requested)
    if state == STATE_ALLOCATED:
        blk.allocated = True
        alloc._bump(Stat.ALLOCATED, pool, blk.size)
        alloc._live[alloc._next_handle] = blk
        alloc._next_handle += 1
    elif state == STATE_PENDING_FREE:
        blk.pending = True
        alloc._live[alloc._next_handle] = blk
        alloc._next_handle += 1
    else:
        raise ValueError(f"unknown block state {state!r}")


def _restore_plain(alloc: NativeAllocator, seg: InitialSegment) -> None:
    pool = alloc.large if seg.is_large else alloc.small
    counter = alloc._fresh_counter()
    prev: Block | None = None
    addr = seg.address
    chain: list[tuple[Block, str, int]] = []
    for ib in seg.blocks:
        blk = alloc._new_block(seg.stream, ib.size, pool, addr)
        blk.counter = counter
        blk.splice(prev, None)
        chain.append((blk, ib.state, ib.requested_size))
        prev = blk
        addr += ib.size
    total = sum(ib.size for ib in seg.blocks)
    if total != seg.total_size:
        raise ValueError("initial segment blocks do not sum to total_size")
    alloc.total_allocated += total
    alloc._bump(Stat.RESERVED, pool, total)
    alloc.num_segments += 1
    alloc._next_base = max(alloc._next_base, addr + ADDRESS_ALIGNMENT)
    for blk, state, req in chain:
        if state == STATE_FREE:
            pool.insert(blk)
        _restore_block_state(alloc, blk, state, req)
    # inactive_split bytes of free blocks in multi-block segments
    if len(chain) > 1:
        for blk, state, _ in chain:
            if state == STATE_FREE:
                alloc._bump(Stat.INACTIVE_SPLIT, pool, blk.size)


def _restore_expandable(
    alloc: NativeAllocator, is_large: bool, stream: int, runs: list[InitialSegment]
) -> None:
    pool = alloc.large if is_large else alloc.small
    page = alloc.conf.large_segment_size if is_large else SMALL_SEGMENT_SIZE
    base = runs[0].address
    seg = ExpandableSegment(base, page, alloc._va_reserve_pages(page))
    counter = alloc._fresh_counter()
    alloc._next_base = max(alloc._next_base, base + seg.size + ADDRESS_ALIGNMENT)
    prev: Block | None = None
    cursor = base
    chain: list[tuple[Block, str, int]] = []

    def add_unmapped(upto: int) -> None:
        nonlocal prev, cursor
        if upto > cursor:
            u = alloc._new_block(stream, upto - cursor, pool, cursor)
            u.mapped = False
            u.seg = seg
            u.counter = counter
            u.splice(prev, None)
            pool.unmapped.add(u)
            prev = u
            cursor = upto

    for run in runs:
        add_unmapped(run.address)
        for ib in run.blocks:
            blk = alloc._new_block(stream, ib.size, pool, cursor)
            blk.seg = seg
            blk.counter = counter
            blk.splice(prev, None)
            chain.append((blk, ib.state, ib.requested_size))
            prev = blk
            cursor += ib.size
        alloc.total_allocated += sum(ib.size for ib in run.blocks)
        alloc._bump(Stat.RESERVED, pool, sum(ib.size for ib in run.blocks))
    add_unmapped(base + seg.size)
    for blk, state, req in chain:
        if state == STATE_FREE:
            pool.insert(blk)
        _restore_block_state(alloc, blk, state, req)
