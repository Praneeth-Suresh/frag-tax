"""Read and write traces as a directory of Parquet files plus ``meta.json``.

Layout of ``<name>.ftrace/``::

    meta.json          schema_version + free-form metadata
    events.parquet     one row per event (columns documented in docs/trace-format.md)
    initial.parquet    one row per block of the initial allocator state
    checkpoints.parquet  memory_stats() readings (optional)
    SHA256SUMS         sha256 of the four files above, in ``sha256sum -c`` format (see verify_checksums)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from frag_tax.trace.schema import (
    BLOCK_STATES,
    SCHEMA_VERSION,
    Checkpoint,
    Event,
    EventKind,
    InitialBlock,
    InitialSegment,
    Trace,
)
from frag_tax.trace.validate import TraceError, check_schema_version, validate_trace

TRACE_FILES = ("meta.json", "events.parquet", "initial.parquet", "checkpoints.parquet")
CHECKSUM_FILE = "SHA256SUMS"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(directory: str | Path) -> Path:
    """Write ``SHA256SUMS`` for the trace files in ``directory`` (``sha256sum -c`` compatible)."""
    d = Path(directory)
    lines = [f"{_sha256(d / name)}  {name}" for name in TRACE_FILES if (d / name).is_file()]
    out = d / CHECKSUM_FILE
    out.write_text("\n".join(lines) + "\n")
    return out


def verify_checksums(directory: str | Path) -> list[str] | None:
    """Compare the files of a trace directory with its ``SHA256SUMS``.

    Returns the problems found (empty list: all files match), or ``None`` when the directory has no
    checksum file (a trace written before checksums existed).
    """
    d = Path(directory)
    sums = d / CHECKSUM_FILE
    if not sums.is_file():
        return None
    problems = []
    listed = set()
    for line in sums.read_text().splitlines():
        digest, _, name = line.partition("  ")
        if not digest or not name:
            problems.append(f"malformed line in {CHECKSUM_FILE}: {line!r}")
            continue
        listed.add(name)
        f = d / name
        if not f.is_file():
            problems.append(f"{name}: listed in {CHECKSUM_FILE} but missing")
        elif _sha256(f) != digest:
            problems.append(f"{name}: checksum differs (the file changed or was truncated in transfer)")
    problems += [
        f"{n}: present but not listed in {CHECKSUM_FILE}"
        for n in TRACE_FILES
        if (d / n).is_file() and n not in listed
    ]
    return problems


def _schema(fields: list[Any], **kw: Any) -> pa.Schema:
    return pa.schema(fields, **kw)


EVENTS_SCHEMA = _schema(
    [
        pa.field("t_us", pa.int64()),
        pa.field("kind", pa.int8()),
        pa.field("device", pa.int16()),
        pa.field("stream", pa.int64()),
        pa.field("addr", pa.uint64()),
        pa.field("size", pa.int64()),
        pa.field("pool", pa.dictionary(pa.int8(), pa.string())),
    ],
    metadata={b"frag_tax_schema_version": str(SCHEMA_VERSION).encode()},
)
INITIAL_SCHEMA = _schema(
    [
        pa.field("seg", pa.int32()),
        pa.field("seg_address", pa.uint64()),
        pa.field("seg_total_size", pa.int64()),
        pa.field("stream", pa.int64()),
        pa.field("is_large", pa.bool_()),
        pa.field("is_expandable", pa.bool_()),
        pa.field("device", pa.int16()),
        pa.field("pool", pa.string()),
        pa.field("block_size", pa.int64()),
        pa.field("block_requested", pa.int64()),
        pa.field("block_state", pa.string()),
    ]
)
CHECKPOINT_SCHEMA = _schema(
    [
        pa.field("event_index", pa.int64()),
        pa.field("step", pa.int64()),
        pa.field("reserved_bytes", pa.int64()),
        pa.field("allocated_bytes", pa.int64()),
        pa.field("active_bytes", pa.int64()),
        pa.field("inactive_split_bytes", pa.int64()),
        pa.field("requested_bytes", pa.int64()),
        pa.field("num_ooms", pa.int64()),
    ]
)


def write_trace(trace: Trace, path: str | Path, *, validate: bool = True) -> Path:
    """Write ``trace`` to the directory ``path`` (created if needed) and return it."""
    if validate:
        validate_trace(trace)
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    ev = trace.events
    events = pa.table(
        {
            "t_us": pa.array([e.t_us for e in ev], pa.int64()),
            "kind": pa.array([int(e.kind) for e in ev], pa.int8()),
            "device": pa.array([e.device for e in ev], pa.int16()),
            "stream": pa.array([e.stream for e in ev], pa.int64()),
            "addr": pa.array([e.addr for e in ev], pa.uint64()),
            "size": pa.array([e.size for e in ev], pa.int64()),
            "pool": pa.array([e.pool for e in ev], pa.string()).dictionary_encode(),
        }
    ).cast(EVENTS_SCHEMA)
    pq.write_table(events, out / "events.parquet", compression="zstd")
    rows: dict[str, list[Any]] = {n: [] for n in INITIAL_SCHEMA.names}
    for si, seg in enumerate(trace.initial):
        for b in seg.blocks:
            rows["seg"].append(si)
            rows["seg_address"].append(seg.address)
            rows["seg_total_size"].append(seg.total_size)
            rows["stream"].append(seg.stream)
            rows["is_large"].append(seg.is_large)
            rows["is_expandable"].append(seg.is_expandable)
            rows["device"].append(seg.device)
            rows["pool"].append(seg.pool)
            rows["block_size"].append(b.size)
            rows["block_requested"].append(b.requested_size)
            rows["block_state"].append(b.state)
    pq.write_table(pa.table(rows, schema=INITIAL_SCHEMA), out / "initial.parquet", compression="zstd")
    crow = {n: [getattr(c, n) for c in trace.checkpoints] for n in CHECKPOINT_SCHEMA.names}
    pq.write_table(pa.table(crow, schema=CHECKPOINT_SCHEMA), out / "checkpoints.parquet")
    meta = {"schema_version": SCHEMA_VERSION, **trace.meta}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str))
    write_checksums(out)
    return out


def read_trace(path: str | Path, *, validate: bool = True) -> Trace:
    """Read a trace directory.

    Raises:
        TraceError: unsupported schema version, missing files, or failed validation.
    """
    src = Path(path)
    try:
        meta = json.loads((src / "meta.json").read_text())
    except FileNotFoundError as e:
        raise TraceError(f"{src} is not a trace directory (no meta.json)") from e
    check_schema_version(int(meta.pop("schema_version", -1)))
    t = pq.read_table(src / "events.parquet").to_pydict()
    events = [
        Event(t_us, EventKind(k), s, a, sz, d, p)
        for t_us, k, d, s, a, sz, p in zip(
            t["t_us"],
            t["kind"],
            t["device"],
            t["stream"],
            t["addr"],
            t["size"],
            t["pool"],
            strict=True,
        )
    ]
    ini = pq.read_table(src / "initial.parquet").to_pydict()
    segs: dict[int, list[Any]] = {}
    for i in range(len(ini["seg"])):
        if ini["block_state"][i] not in BLOCK_STATES:
            raise TraceError(f"unknown block state {ini['block_state'][i]!r}")
        segs.setdefault(ini["seg"][i], []).append(i)
    initial = []
    for _, rows in sorted(segs.items()):
        r0 = rows[0]
        initial.append(
            InitialSegment(
                address=ini["seg_address"][r0],
                total_size=ini["seg_total_size"][r0],
                stream=ini["stream"][r0],
                is_large=ini["is_large"][r0],
                is_expandable=ini["is_expandable"][r0],
                device=ini["device"][r0],
                pool=ini["pool"][r0],
                blocks=tuple(
                    InitialBlock(ini["block_size"][i], ini["block_requested"][i], ini["block_state"][i])
                    for i in rows
                ),
            )
        )
    cp = pq.read_table(src / "checkpoints.parquet").to_pylist()
    trace = Trace(events, initial, [Checkpoint(**row) for row in cp], meta)
    if validate:
        validate_trace(trace)
    return trace
