"""Read-only views of a native allocator: snapshot-like segments and the consistency check.

``check_invariants`` is the debug check behind ``NativeAllocator(debug=True)`` (the test suite
turns it on for every allocator via ``FTAX_SIM_DEBUG=1``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from frag_tax.sim.blocks import Block, Stat
from frag_tax.trace.schema import STATE_ALLOCATED, STATE_FREE, STATE_PENDING_FREE

if TYPE_CHECKING:
    from frag_tax.sim.native import NativeAllocator


def segments(alloc: NativeAllocator) -> list[dict[str, Any]]:
    """A snapshot like ``torch.cuda.memory._snapshot()['segments']`` with *relative* offsets.

    One entry per segment, or per contiguous mapped range for expandable segments.
    ``blocks`` lists ``(offset, size, state)`` with ``offset`` relative to the entry start.
    """
    heads = [b for b in alloc._blocks if b.mapped and (b.prev is None or not b.prev.mapped)]
    heads.sort(key=lambda b: (b.counter, b.addr))
    out: list[dict[str, Any]] = []
    for h in heads:
        assert h.pool is not None
        blocks: list[tuple[int, int, str]] = []
        off = 0
        cur: Block | None = h
        while cur is not None and cur.mapped:
            state = STATE_ALLOCATED if cur.allocated else STATE_PENDING_FREE if cur.pending else STATE_FREE
            blocks.append((off, cur.size, state))
            off += cur.size
            cur = cur.next
        out.append(
            {
                "addr": h.addr,
                "total_size": off,
                "stream": h.stream,
                "is_large": not h.pool.is_small,
                "is_expandable": h.seg is not None,
                "blocks": blocks,
            }
        )
    return out


# -- invariants (used by tests and ``--check``) -----------------------------------------------
def check_invariants(alloc: NativeAllocator) -> None:
    """Assert linked-list, set and statistics consistency. Raises AssertionError."""
    allocated_sum = active = requested = inactive_split = 0
    for b in alloc._blocks:
        assert b.pool is not None
        if b.prev is not None:
            assert b.prev.next is b and b.prev.addr + b.prev.size == b.addr
        if b.next is not None:
            assert b.next.prev is b
        if not b.mapped:
            assert b in b.pool.unmapped and not b.allocated and not b.pending
        elif b.allocated or b.pending:
            assert b not in b.pool.blocks
            active += b.size
            requested += b.requested
            allocated_sum += b.size if b.allocated else 0
        else:
            assert b in b.pool.blocks
            if b.is_split() and b.seg is None:
                inactive_split += b.size
    # reserved: all mapped bytes of expandable segments + every non-expandable segment
    total = 0
    for b in alloc._blocks:
        if b.mapped:
            total += b.size
    assert total == alloc.total_allocated, (total, alloc.total_allocated)
    assert alloc.stats_cur[Stat.RESERVED][0] == alloc.total_allocated
    assert allocated_sum == alloc.stats_cur[Stat.ALLOCATED][0]
    assert active == alloc.stats_cur[Stat.ACTIVE][0], (active, alloc.stats_cur[Stat.ACTIVE][0])
    assert requested == alloc.stats_cur[Stat.REQUESTED][0]
    assert inactive_split == alloc.stats_cur[Stat.INACTIVE_SPLIT][0]
    for pool in (alloc.small, alloc.large):
        for b in pool.blocks:
            assert b.mapped and not b.allocated and not b.pending
