"""Trace schema, IO, validation, restricted unpickling and snapshot conversion."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from frag_tax.capture.convert import (
    RingBufferOverflowError,
    SnapshotFormatError,
    check_ring_buffer,
    initial_segments,
    pool_str,
    snapshot_to_events,
    snapshots_to_trace,
)
from frag_tax.trace import synthetic
from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.io import read_trace, write_trace
from frag_tax.trace.safe_pickle import UnsafePickleError, load_snapshot_pickle, safe_loads
from frag_tax.trace.schema import (
    Checkpoint,
    Event,
    EventKind,
    InitialBlock,
    InitialSegment,
    Trace,
)
from frag_tax.trace.validate import TraceError, check_schema_version, validate_trace
from frag_tax.units import MiB


def small_trace() -> Trace:
    b = TraceBuilder()
    b.alloc("a", 1000)
    b.alloc("b", 3 * MiB, stream=2)
    b.free("a")
    b.free_requested("b")
    b.free_completed("b")
    t = b.build()
    t.initial = [
        InitialSegment(
            0x1000,
            4 * MiB,
            0,
            True,
            False,
            (InitialBlock(MiB, 1000, "active_allocated"), InitialBlock(3 * MiB, 0, "inactive")),
        )
    ]
    t.checkpoints = [Checkpoint(2, 1, 4 * MiB, MiB, MiB, 3 * MiB)]
    t.meta = {"workload": "unit", "alloc_conf": ""}
    return t


def test_roundtrip(tmp_path: Path) -> None:
    t = small_trace()
    t.events.insert(0, Event(0, EventKind.ALLOC, 0, 0x1000, 1000))  # initial block is live at 0x1000
    t.events[0] = Event(0, EventKind.FREE_REQUESTED, 0, 0x1000, 1000)
    t.events.insert(1, Event(0, EventKind.FREE_COMPLETED, 0, 0x1000, 1000))
    p = write_trace(t, tmp_path / "t.ftrace")
    back = read_trace(p)
    assert back.events == t.events and back.initial == t.initial
    assert back.checkpoints == t.checkpoints and back.meta["workload"] == "unit"
    assert back.has_free_completed


def test_read_errors(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="not a trace directory"):
        read_trace(tmp_path)
    p = write_trace(Trace(), tmp_path / "x.ftrace")
    meta = p / "meta.json"
    meta.write_text(meta.read_text().replace('"schema_version": 1', '"schema_version": 99'))
    with pytest.raises(TraceError, match="schema version 99"):
        read_trace(p)
    with pytest.raises(TraceError):
        check_schema_version(0)


def test_bad_block_state_rejected(tmp_path: Path) -> None:
    t = small_trace()
    t.events = []
    p = write_trace(t, tmp_path / "t.ftrace", validate=False)
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pq.read_table(p / "initial.parquet").to_pydict()
    tbl["block_state"][0] = "weird"
    from frag_tax.trace.io import INITIAL_SCHEMA

    pq.write_table(pa.table(tbl, schema=INITIAL_SCHEMA), p / "initial.parquet")
    with pytest.raises(TraceError, match="unknown block state"):
        read_trace(p)


def test_validation_rules() -> None:
    ok = Event(1, EventKind.ALLOC, 0, 16, 1)
    validate_trace(Trace([ok, Event(2, EventKind.FREE_REQUESTED, 0, 16, 1)]))
    with pytest.raises(TraceError, match="back in time"):
        validate_trace(Trace([Event(5, EventKind.ALLOC, 0, 16, 1), Event(4, EventKind.ALLOC, 0, 32, 1)]))
    validate_trace(
        Trace([Event(5, EventKind.ALLOC, 0, 16, 1), Event(4, EventKind.ALLOC, 1, 32, 1)])
    )  # other stream
    with pytest.raises(TraceError, match="still live"):
        validate_trace(Trace([ok, Event(2, EventKind.ALLOC, 0, 16, 1)]))
    with pytest.raises(TraceError, match="matches no live alloc"):
        validate_trace(Trace([Event(1, EventKind.FREE_REQUESTED, 0, 16, 1)]))
    with pytest.raises(TraceError, match="no pending free"):
        validate_trace(Trace([ok, Event(2, EventKind.FREE_COMPLETED, 0, 16, 1)]))
    # frees of blocks that were live in the initial state
    seg = InitialSegment(16, 2 * MiB, 0, False, False, (InitialBlock(2 * MiB, 5, "active_pending_free"),))
    validate_trace(Trace([Event(1, EventKind.FREE_COMPLETED, 0, 16, 5)], initial=[seg]))


def test_synthetic_traces_are_valid_and_deterministic() -> None:
    for kind in synthetic.KINDS:
        a, b = synthetic.make(kind, 3), synthetic.make(kind, 3)
        validate_trace(a)
        assert a.events == b.events and a.meta["workload"] == f"synthetic_{kind}"
    assert synthetic.fsdp_like().has_free_completed
    with pytest.raises(ValueError):
        synthetic.make("nope")  # type: ignore[arg-type]


def test_builder_errors() -> None:
    b = TraceBuilder()
    b.alloc("x", 1)
    with pytest.raises(ValueError):
        b.alloc("x", 1)
    b.empty_cache()
    assert b.build().events[-1].kind is EventKind.EMPTY_CACHE
    nb = TraceBuilder(completed=False)
    nb.alloc("y", 1)
    nb.free("y")
    assert not nb.build().has_free_completed


# -- restricted unpickler -----------------------------------------------------------------------
class Evil:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        import os

        return (os.system, ("echo pwned > /tmp/ftax_pwned",))


def test_safe_pickle_loads_plain_data() -> None:
    data = {
        "segments": [{"a": 1, "b": (1, 2), "c": {3, 4}, "d": frozenset({1}), "e": b"x"}],
        "t": 1.5,
    }
    assert safe_loads(pickle.dumps(data)) == data


def test_safe_pickle_refuses_code_execution(tmp_path: Path) -> None:
    payload = pickle.dumps(Evil())
    with pytest.raises(UnsafePickleError, match="posix.system|os.system|nt.system"):
        safe_loads(payload)
    assert not Path("/tmp/ftax_pwned").exists()
    f = tmp_path / "s.pkl"
    f.write_bytes(payload)
    with pytest.raises(UnsafePickleError):
        load_snapshot_pickle(f)
    f.write_bytes(pickle.dumps({"segments": []}))
    assert load_snapshot_pickle(f) == {"segments": []}


@pytest.mark.parametrize("protocol", [3, 4, 5])
def test_safe_pickle_keeps_bytearray_values(protocol: int) -> None:
    data = {"blob": bytearray(b"abc"), "empty": bytearray()}
    assert safe_loads(pickle.dumps(data, protocol=protocol)) == data


@pytest.mark.parametrize(
    "payload",
    [
        b"cbuiltins\nbytearray\nI1000000000000\n\x85R.",  # bytearray(10**12): 1 TB from 34 bytes
        b"cbuiltins\nbytearray\nI100\n\x85R.",  # any integer size, however small
        b"cbuiltins\nbytearray\nI01\n\x85R.",  # bool True is an int too
    ],
)
def test_safe_pickle_refuses_memory_amplification(payload: bytes) -> None:
    """``bytearray(n)`` is allow-listed for real bytearray values, but must not allocate ``n`` bytes."""
    with pytest.raises(UnsafePickleError, match="bytearray"):
        safe_loads(payload)


def test_safe_pickle_refuses_globals_reached_through_other_opcodes() -> None:
    import copyreg

    copyreg.add_extension("os", "system", 0x7FF0)  # EXT2 looks the global up via find_class too
    try:
        with pytest.raises(UnsafePickleError):
            safe_loads(b"\x80\x02\x83\xf0\x7f.")
    finally:
        copyreg.remove_extension("os", "system", 0x7FF0)
    with pytest.raises(pickle.UnpicklingError):
        safe_loads(b"\x80\x02X\x01\x00\x00\x00xQ.")  # BINPERSID: no persistent_load


# -- snapshot conversion ------------------------------------------------------------------------------
def snap(
    entries: list[dict[str, object]], segments: list[dict[str, object]] | None = None
) -> dict[str, object]:
    return {"segments": segments or [], "device_traces": [entries], "allocator_settings": {"x": 1}}


def entry(action: str, addr: int, size: int, t: int, **kw: object) -> dict[str, object]:
    return {
        "action": action,
        "addr": addr,
        "size": size,
        "stream": 7,
        "time_us": t,
        "pool_id": (0, 0),
        "user_metadata": "",
        **kw,
    }


def test_pool_str() -> None:
    assert pool_str((1, 2)) == "1:2" and pool_str(None) == "0:0"


def test_initial_segments_conversion() -> None:
    s = [
        {
            "address": 0x2000,
            "total_size": 2 * MiB,
            "stream": 7,
            "segment_type": "small",
            "is_expandable": False,
            "segment_pool_id": (0, 0),
            "device": 0,
            "blocks": [
                {"size": 512, "requested_size": 100, "state": "active_allocated"},
                {"size": 2 * MiB - 512, "requested_size": 0, "state": "inactive"},
            ],
        },
        {
            "address": 0x1000,
            "total_size": 4 * MiB,
            "stream": 7,
            "segment_type": "large",
            "device": 1,
            "blocks": [],
        },
    ]
    segs = initial_segments({"segments": s})
    assert len(segs) == 1 and segs[0].address == 0x2000 and not segs[0].is_large
    assert segs[0].blocks[0].requested_size == 100
    with pytest.raises(SnapshotFormatError):
        initial_segments({})


def test_snapshot_to_events_actions_and_tags() -> None:
    raw = [
        entry("segment_alloc", 0x10, 2 * MiB, 1),
        entry("alloc", 0x10, 100, 2, user_metadata="ftax:cp:5"),
        entry("snapshot", 0, 0, 3),
        entry("free_requested", 0x10, 100, 4),
        entry("free_completed", 0x10, 100, 5, user_metadata="ftax:empty_cache"),
        entry("segment_free", 0x10, 2 * MiB, 6, user_metadata="ftax:empty_cache"),
        entry("oom", 0, 64, 7, device_free=123),
        entry("annotate", 0, 0, 8),
    ]
    events, cp = snapshot_to_events(snap(raw))
    kinds = [e.kind for e in events]
    assert kinds == [
        EventKind.SEGMENT_ALLOC,
        EventKind.ALLOC,
        EventKind.FREE_REQUESTED,
        EventKind.SEGMENT_FREE,
        EventKind.EMPTY_CACHE,
        EventKind.OOM,
    ]  # empty_cache group: FREE_COMPLETED dropped
    assert cp == {5: 1} and events[-1].addr == 123
    with pytest.raises(SnapshotFormatError):
        snapshot_to_events(snap([entry("bogus", 0, 0, 1)]))
    with pytest.raises(SnapshotFormatError):
        snapshot_to_events({"device_traces": []})


def test_ring_buffer_overflow_fails_loudly() -> None:
    check_ring_buffer([{}] * 9, 10)
    with pytest.raises(RingBufferOverflowError, match="max_entries"):
        check_ring_buffer([{}] * 10, 10)


def test_snapshots_to_trace_with_checkpoints() -> None:
    raw = [
        entry("segment_alloc", 0x10, 2 * MiB, 1),
        entry("alloc", 0x10, 100, 2, user_metadata="ftax:cp:1"),
        entry("free_requested", 0x10, 100, 3, user_metadata="ftax:cp:1"),
        entry("free_completed", 0x10, 100, 4, user_metadata="ftax:cp:1"),
    ]
    stats = {
        "reserved_bytes.all.current": 2 * MiB,
        "allocated_bytes.all.current": 512,
        "active_bytes.all.current": 512,
        "inactive_split_bytes.all.current": 0,
    }
    tr = snapshots_to_trace(
        {"segments": []},
        snap(raw),
        max_entries=100,
        checkpoints=[{"step": 1, "stats": stats}, {"step": 99, "stats": stats}],
        meta={"k": 1},
    )
    assert tr.checkpoints[0].event_index == 1 and tr.checkpoints[1].event_index == len(tr.events)
    assert tr.meta["allocator_settings"] == {"x": 1}
    validate_trace(tr)
    with pytest.raises(RingBufferOverflowError):
        snapshots_to_trace({"segments": []}, snap(raw), max_entries=4)


def test_composite_empty_cache_and_checkpoint_tag() -> None:
    raw = [
        entry("segment_alloc", 0x10, 2 * MiB, 1),
        entry("alloc", 0x10, 100, 2),
        entry("free_requested", 0x10, 100, 3),
        entry("free_completed", 0x10, 100, 4, user_metadata="ftax:empty_cache|ftax:cp:7"),
        entry("segment_free", 0x10, 2 * MiB, 5, user_metadata="ftax:empty_cache|ftax:cp:7"),
        entry("segment_alloc", 0x20, 2 * MiB, 6, user_metadata="ftax:cp:7"),
    ]
    events, cp = snapshot_to_events(snap(raw))
    assert [e.kind for e in events] == [
        EventKind.SEGMENT_ALLOC,
        EventKind.ALLOC,
        EventKind.FREE_REQUESTED,
        EventKind.SEGMENT_FREE,
        EventKind.EMPTY_CACHE,
        EventKind.SEGMENT_ALLOC,
    ]
    assert cp == {
        7: 3
    }  # the first event of the empty_cache group (its dropped FREE_COMPLETED does not count)


def test_snapshots_to_trace_reports_a_changed_snapshot_layout_clearly() -> None:
    """A snapshot without ``device_traces`` (another PyTorch layout) raised a bare KeyError."""
    ok = snap([entry("segment_alloc", 0x10, 2 * MiB, 1)])
    finals: list[dict[str, object]] = [{"segments": []}, {"segments": [], "device_traces": []}]
    for final in finals:
        with pytest.raises(SnapshotFormatError, match=r"device_traces\[0\]"):
            snapshots_to_trace(ok, final, max_entries=1000)
