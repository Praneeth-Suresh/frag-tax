"""Checks run when a trace is loaded: monotonic time per stream, every free matches an alloc."""

from __future__ import annotations

from frag_tax.trace.schema import SCHEMA_VERSION, EventKind, Trace


class TraceError(ValueError):
    """A trace violates the schema or is internally inconsistent."""


def check_schema_version(version: int) -> None:
    """Raise :class:`TraceError` unless ``version`` is the one this code reads."""
    if version != SCHEMA_VERSION:
        raise TraceError(
            f"trace schema version {version} is not supported (this build reads {SCHEMA_VERSION})"
        )


def validate_trace(trace: Trace) -> None:
    """Validate ordering and pairing.

    Rules: (1) timestamps never decrease within one stream; (2) an ``ALLOC`` address must not be
    live; (3) every ``FREE_REQUESTED`` matches a live allocation (made earlier in the trace or in
    the initial state); (4) every ``FREE_COMPLETED`` matches a block whose free was requested.
    Events in non-default pools are checked in their own address space.

    Raises:
        TraceError: with the index of the first offending event.
    """
    live: dict[tuple[str, int], int] = {}  # (pool, addr) -> state 1=allocated 2=pending
    for seg in trace.initial:
        addr = seg.address
        for b in seg.blocks:
            if b.state == "active_allocated":
                live[(seg.pool, addr)] = 1
            elif b.state == "active_pending_free":
                live[(seg.pool, addr)] = 2
            addr += b.size
    last_t: dict[int, int] = {}
    for i, e in enumerate(trace.events):
        prev = last_t.get(e.stream)
        if prev is not None and e.t_us < prev:
            raise TraceError(f"event {i}: timestamp {e.t_us} goes back in time on stream {e.stream}")
        last_t[e.stream] = e.t_us
        key = (e.pool, e.addr)
        if e.kind is EventKind.ALLOC:
            if key in live:
                raise TraceError(f"event {i}: ALLOC at {e.addr:#x} but that address is still live")
            live[key] = 1
        elif e.kind is EventKind.FREE_REQUESTED:
            if live.get(key) != 1:
                raise TraceError(f"event {i}: FREE_REQUESTED at {e.addr:#x} matches no live alloc")
            live[key] = 2
        elif e.kind is EventKind.FREE_COMPLETED and live.get(key) != 2:
            raise TraceError(f"event {i}: FREE_COMPLETED at {e.addr:#x} matches no pending free")
        if e.kind is EventKind.FREE_COMPLETED:
            live.pop(key, None)
