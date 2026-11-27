# ADR-0004: Trace schema and storage

**Status:** accepted.

## Context
Raw PyTorch snapshots are pickles with stack frames: large, unsafe to load, and tied to one PyTorch
version.

## Options
Raw pickles; JSON lines; msgpack; Parquet.

## Choice
A versioned directory (`meta.json` + Parquet files): columnar, compressed (a multi-million-event
trace is tens of MB), typed, loadable without custom code. Events carry kind, stream, address, size,
timestamp, device and pool; the allocator's **initial state** is stored in its own table; checkpoints
in a third. `schema_version` is in `meta.json` and the Parquet schema; readers reject other versions.
Conversion from snapshots goes through a restricted unpickler (see [trace format](../trace-format.md)).
Stack frames are not stored: they are expensive to capture and irrelevant to fragmentation.

## Consequences
Format changes need a version bump and a migration note in the changelog. A directory is not a
single file; `tar` it for transport.

## Revisit when
Traces exceed what Parquet row-wise Python loading handles comfortably (then add a streaming reader).
