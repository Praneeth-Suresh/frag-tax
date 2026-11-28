"""Trace schema, storage and validation (no torch, no simulator)."""

from frag_tax.trace.io import read_trace, write_trace
from frag_tax.trace.schema import (
    SCHEMA_VERSION,
    Checkpoint,
    Event,
    EventKind,
    InitialBlock,
    InitialSegment,
    Trace,
)
from frag_tax.trace.validate import TraceError, validate_trace

__all__ = [
    "SCHEMA_VERSION",
    "Checkpoint",
    "Event",
    "EventKind",
    "InitialBlock",
    "InitialSegment",
    "Trace",
    "TraceError",
    "read_trace",
    "validate_trace",
    "write_trace",
]
