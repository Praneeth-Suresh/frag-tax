"""Convert ``torch.cuda.memory._snapshot()`` dictionaries into :class:`~frag_tax.trace.schema.Trace`.

The snapshot layout (pinned in ``refs/pytorch-v2.15.0/torch/cuda_Module.cpp`` lines 770-1030)::

    {"segments": [{"address", "total_size", "stream", "segment_type": "small"|"large",
                   "is_expandable", "segment_pool_id": (a, b),
                   "blocks": [{"size", "requested_size", "state", "address"}]}],
     "device_traces": [[{"action", "addr", "size", "stream", "time_us", "pool_id",
                         "user_metadata", ...}]], "allocator_settings": {...}}
"""

from __future__ import annotations

from typing import Any

from frag_tax.trace.schema import (
    Checkpoint,
    Event,
    EventKind,
    InitialBlock,
    InitialSegment,
    Trace,
)

ACTIONS: dict[str, EventKind] = {
    "alloc": EventKind.ALLOC,
    "free_requested": EventKind.FREE_REQUESTED,
    "free_completed": EventKind.FREE_COMPLETED,
    "segment_alloc": EventKind.SEGMENT_ALLOC,
    "segment_free": EventKind.SEGMENT_FREE,
    "segment_map": EventKind.SEGMENT_MAP,
    "segment_unmap": EventKind.SEGMENT_UNMAP,
    "oom": EventKind.OOM,
}
IGNORED_ACTIONS = frozenset({"snapshot", "annotate", "workspace_snapshot", "device_free"})
TAG_EMPTY_CACHE = "ftax:empty_cache"
TAG_CHECKPOINT = "ftax:cp:"
TAG_SEPARATOR = "|"
"""Joins tags when one allocator event carries two: ``ftax:empty_cache|ftax:cp:7``."""


class RingBufferOverflowError(RuntimeError):
    """The allocator's history ring buffer may have overwritten events (trace is incomplete)."""


class SnapshotFormatError(ValueError):
    """The snapshot does not have the structure documented for the pinned PyTorch version."""


def pool_str(pool_id: Any) -> str:
    """Render a ``(a, b)`` mempool id as ``"a:b"``."""
    try:
        a, b = pool_id
    except (TypeError, ValueError):
        return "0:0"
    return f"{a}:{b}"


def initial_segments(snapshot: dict[str, Any], device: int = 0) -> list[InitialSegment]:
    """Extract the allocator's state (segments and blocks) from a snapshot."""
    try:
        segs = snapshot["segments"]
    except KeyError as e:
        raise SnapshotFormatError("snapshot has no 'segments'") from e
    out = []
    for s in segs:
        if s.get("device", device) != device:
            continue
        blocks = tuple(
            InitialBlock(int(b["size"]), int(b.get("requested_size", 0)), str(b["state"]))
            for b in s["blocks"]
        )
        out.append(
            InitialSegment(
                address=int(s["address"]),
                total_size=int(s["total_size"]),
                stream=int(s["stream"]),
                is_large=s.get("segment_type", "large") == "large",
                is_expandable=bool(s.get("is_expandable", False)),
                blocks=blocks,
                device=device,
                pool=pool_str(s.get("segment_pool_id", (0, 0))),
            )
        )
    return sorted(out, key=lambda s: s.address)


def check_ring_buffer(entries: list[dict[str, Any]], max_entries: int) -> None:
    """Fail loudly if the history buffer is full: older events were probably overwritten.

    PyTorch's ring buffer keeps the last ``max_entries`` events and does not report drops, so a
    buffer that holds exactly ``max_entries`` entries must be treated as overflowed.
    """
    if len(entries) >= max_entries:
        raise RingBufferOverflowError(
            f"allocator history holds {len(entries)} entries = max_entries ({max_entries}); "
            "events were probably dropped. Increase CaptureConfig.max_entries and re-run."
        )


def snapshot_to_events(snapshot: dict[str, Any], device: int = 0) -> tuple[list[Event], dict[int, int]]:
    """Convert ``device_traces[device]`` to events.

    Entries tagged ``ftax:empty_cache`` become their ``SEGMENT_*`` outputs followed by one
    ``EMPTY_CACHE`` event (inputs follow their outputs, as ``ALLOC`` follows ``SEGMENT_ALLOC``).
    Their synchronize-induced ``FREE_COMPLETED`` entries are dropped because the simulator
    reproduces them. Returns the events and a map ``checkpoint step -> first event index``.
    """
    try:
        raw = snapshot["device_traces"][device]
    except (KeyError, IndexError) as e:
        raise SnapshotFormatError(f"snapshot has no device_traces[{device}]") from e
    events: list[Event] = []
    cp_first: dict[int, int] = {}
    group: tuple[int, int] | None = None  # (time, stream) of an open empty_cache group

    def close_group() -> None:
        nonlocal group
        if group is not None:  # the input event follows its outputs, like ALLOC follows SEGMENT_ALLOC
            events.append(Event(group[0], EventKind.EMPTY_CACHE, group[1], 0, 0, device))
            group = None

    for row in raw:
        action = row["action"]
        if action in IGNORED_ACTIONS:
            continue
        kind = ACTIONS.get(action)
        if kind is None:
            raise SnapshotFormatError(f"unknown trace action {action!r}")
        parts = str(row.get("user_metadata", "") or "").split(TAG_SEPARATOR)
        for part in parts:
            if part.startswith(TAG_CHECKPOINT):
                cp_first.setdefault(int(part[len(TAG_CHECKPOINT) :]), len(events))
        tagged_empty = parts[0] == TAG_EMPTY_CACHE
        if not tagged_empty:
            close_group()
        t = int(row["time_us"])
        if tagged_empty:
            group = (t, int(row["stream"]))
            if kind is EventKind.FREE_COMPLETED:
                continue  # synchronize-induced; the simulator reproduces it
        addr = int(row["device_free"] if action == "oom" and "device_free" in row else row.get("addr", 0))
        events.append(
            Event(
                t,
                kind,
                int(row["stream"]),
                addr,
                int(row["size"]),
                device,
                pool_str(row.get("pool_id")),
            )
        )
    close_group()
    return events, cp_first


def snapshots_to_trace(
    initial: dict[str, Any],
    final: dict[str, Any],
    *,
    device: int = 0,
    max_entries: int,
    checkpoints: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> Trace:
    """Build a trace from the snapshot taken at record start and the one taken at the end.

    Args:
        initial: Snapshot right after recording started (its segments are the initial state).
        final: Snapshot at the end (its ``device_traces`` are the events).
        device: CUDA device index.
        max_entries: The ring-buffer size used when recording (for overflow detection).
        checkpoints: ``[{"step", "stats": memory_stats()}]`` readings tagged during the run.
        meta: Metadata to store.

    Raises:
        RingBufferOverflowError: if events may have been dropped.
    """
    try:
        raw = final["device_traces"][device]
    except (KeyError, IndexError) as e:
        raise SnapshotFormatError(f"snapshot has no device_traces[{device}]") from e
    check_ring_buffer(raw, max_entries)
    events, cp_first = snapshot_to_events(final, device)
    cps = []
    for cp in checkpoints or []:
        st = cp["stats"]
        cps.append(
            Checkpoint(
                event_index=cp_first.get(cp["step"], len(events)),
                step=cp["step"],
                reserved_bytes=int(st["reserved_bytes.all.current"]),
                allocated_bytes=int(st["allocated_bytes.all.current"]),
                active_bytes=int(st["active_bytes.all.current"]),
                inactive_split_bytes=int(st.get("inactive_split_bytes.all.current", 0)),
                requested_bytes=int(st.get("requested_bytes.all.current", 0)),
                num_ooms=int(st.get("num_ooms", 0)),
            )
        )
    m = dict(meta or {})
    m["allocator_settings"] = final.get("allocator_settings", {})
    return Trace(events=events, initial=initial_segments(initial, device), checkpoints=cps, meta=m)
