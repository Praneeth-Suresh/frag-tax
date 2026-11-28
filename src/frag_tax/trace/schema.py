"""Versioned trace schema (see ``docs/trace-format.md``).

A trace is a list of allocator *events* plus the allocator's *initial state* at the moment
recording started, plus metadata. This module holds only plain Python types so that the
simulator and the bounds code stay importable without ``pyarrow`` or ``torch``.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 1
"""Bump on any incompatible change to columns, event codes or metadata semantics."""


class EventKind(enum.IntEnum):
    """Allocator event codes. Values are stored on disk; never renumber."""

    ALLOC = 0  #: a block was handed to the caller (``size`` = requested bytes, before rounding)
    FREE_REQUESTED = 1  #: the caller freed the tensor (``size`` = requested bytes)
    FREE_COMPLETED = 2  #: the block became reusable (after any recorded stream events)
    SEGMENT_ALLOC = 3  #: ``cudaMalloc`` of a segment (``size`` = segment bytes)
    SEGMENT_FREE = 4  #: ``cudaFree`` of a segment
    SEGMENT_MAP = 5  #: expandable segments: physical pages mapped (``size`` = bytes)
    SEGMENT_UNMAP = 6  #: expandable segments: physical pages unmapped
    OOM = 7  #: allocation failed (``addr`` = device free bytes, ``size`` = rounded request)
    EMPTY_CACHE = 8  #: ``torch.cuda.empty_cache()`` (synthetic traces and annotations only)


#: Kinds that are *inputs* from the program. The rest are allocator outputs used for validation.
INPUT_KINDS = frozenset(
    {EventKind.ALLOC, EventKind.FREE_REQUESTED, EventKind.FREE_COMPLETED, EventKind.EMPTY_CACHE}
)
SEGMENT_KINDS = frozenset(
    {
        EventKind.SEGMENT_ALLOC,
        EventKind.SEGMENT_FREE,
        EventKind.SEGMENT_MAP,
        EventKind.SEGMENT_UNMAP,
    }
)

STATE_ALLOCATED = "active_allocated"
STATE_PENDING_FREE = "active_pending_free"
STATE_FREE = "inactive"
BLOCK_STATES = (STATE_ALLOCATED, STATE_PENDING_FREE, STATE_FREE)
"""Block states as PyTorch's snapshot names them."""


@dataclass(frozen=True)
class Event:
    """One allocator event.

    Attributes:
        t_us: Timestamp in microseconds (monotonic within a stream; see ``validate_trace``).
        kind: Event type.
        stream: Opaque CUDA stream id.
        addr: Device address (for ``OOM``: device free bytes).
        size: Bytes; meaning depends on ``kind`` (see :class:`EventKind`).
        device: CUDA device index.
        pool: Memory pool id as ``"a:b"``; ``"0:0"`` is the default pool.
    """

    t_us: int
    kind: EventKind
    stream: int
    addr: int
    size: int
    device: int = 0
    pool: str = "0:0"


@dataclass(frozen=True)
class InitialBlock:
    """A block inside an initial segment."""

    size: int
    requested_size: int
    state: str  #: one of :data:`BLOCK_STATES`


@dataclass(frozen=True)
class InitialSegment:
    """A segment (or, for expandable segments, one contiguous mapped range) at record start."""

    address: int
    total_size: int
    stream: int
    is_large: bool
    is_expandable: bool
    blocks: tuple[InitialBlock, ...]
    device: int = 0
    pool: str = "0:0"


@dataclass
class Checkpoint:
    """A ``torch.cuda.memory_stats()`` reading at a known event index (independent check)."""

    event_index: int
    step: int
    reserved_bytes: int
    allocated_bytes: int
    active_bytes: int
    inactive_split_bytes: int
    requested_bytes: int = 0
    num_ooms: int = 0


@dataclass
class Trace:
    """An in-memory trace.

    Attributes:
        events: Events in recording order.
        initial: Allocator state when recording started (empty for synthetic traces).
        checkpoints: Optional ``memory_stats`` readings.
        meta: JSON-serialisable metadata (torch version, GPU, alloc conf, ...).
    """

    events: list[Event] = field(default_factory=list)
    initial: list[InitialSegment] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def has_free_completed(self) -> bool:
        """Whether the trace records ``FREE_COMPLETED`` (otherwise a free is immediate)."""
        return any(e.kind is EventKind.FREE_COMPLETED for e in self.events)
