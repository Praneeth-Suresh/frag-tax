"""Reading causes out of an unlabeled trace.

PyTorch's trace records *what* the allocator did but not *why*. Two inferences recover the
program's own calls from it (see ``docs/simulator.md`` for the cases where they are ambiguous):

* A run of ``FREE_COMPLETED`` entries directly before a ``SEGMENT_FREE``, ``SEGMENT_UNMAP`` or
  ``OOM`` entry was caused by the allocator's own synchronize (the retry path or ``empty_cache``)
  and must not be replayed as program input. A completion that directly follows its own
  ``FREE_REQUESTED`` is the program's immediate free and is always input.
* A run of ``SEGMENT_FREE``/``SEGMENT_UNMAP`` that is not followed by a segment allocation or an
  OOM before the next input is an ``empty_cache()`` call.
"""

from __future__ import annotations

from frag_tax.trace.schema import STATE_FREE, Event, EventKind, InitialSegment

RELEASE_KINDS = frozenset({EventKind.SEGMENT_FREE, EventKind.SEGMENT_UNMAP})
OUTPUT_KINDS = frozenset(
    {EventKind.SEGMENT_ALLOC, EventKind.SEGMENT_FREE, EventKind.SEGMENT_MAP, EventKind.SEGMENT_UNMAP}
)
IMPLICIT_EMPTY_CACHE_EXCLUDED = frozenset({EventKind.ALLOC, EventKind.OOM, EventKind.EMPTY_CACHE})


def sync_inferred_mask(events: list[Event]) -> list[bool]:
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
            if j < n and (events[j].kind in RELEASE_KINDS or events[j].kind is EventKind.OOM):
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


def initial_extents(initial: list[InitialSegment]) -> list[tuple[int, int, int, str]]:
    """Live initial blocks as ``(addr, requested, stream, state)``."""
    out = []
    for seg in initial:
        addr = seg.address
        for b in seg.blocks:
            if b.state != STATE_FREE:
                out.append((addr, b.requested_size or b.size, seg.stream, b.state))
            addr += b.size
    return out
