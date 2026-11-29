# Trace format (schema version 1)

A trace is a directory, conventionally `<name>.ftrace/`:

| file | content |
|---|---|
| `meta.json` | `schema_version` plus free-form metadata |
| `events.parquet` | one row per allocator event |
| `initial.parquet` | one row per block of the allocator state when recording started |
| `checkpoints.parquet` | `memory_stats()` readings at known points (optional, may be empty) |
| `SHA256SUMS` | sha256 of the four files above, in `sha256sum -c` format; written by every `write_trace`, checked by `ftax verify-traces` |

Parquet (zstd) keeps multi-million-event traces compact, loads column-wise, and is readable from
any language. The schema is versioned in `meta.json` and in the Parquet schema metadata; readers
refuse other versions ([ADR-0004](decisions/0004-trace-schema-and-storage.md)).

## `events.parquet`

| column | type | meaning |
|---|---|---|
| `t_us` | int64 | timestamp in microseconds; non-decreasing within a stream |
| `kind` | int8 | event code, see below (never renumbered) |
| `device` | int16 | CUDA device index (one device per trace) |
| `stream` | int64 | opaque CUDA stream id |
| `addr` | uint64 | device address; for `OOM`, the device's free bytes |
| `size` | int64 | bytes; meaning depends on `kind` |
| `pool` | dictionary(string) | memory pool id `"a:b"`; `"0:0"` is the default pool |

| code | kind | `size` | role |
|---|---|---|---|
| 0 | `ALLOC` | requested bytes (before rounding) | input |
| 1 | `FREE_REQUESTED` | requested bytes | input |
| 2 | `FREE_COMPLETED` | requested bytes | input (or allocator output, see below) |
| 3 | `SEGMENT_ALLOC` | segment bytes | output |
| 4 | `SEGMENT_FREE` | segment bytes | output |
| 5 | `SEGMENT_MAP` | mapped bytes (expandable segments) | output |
| 6 | `SEGMENT_UNMAP` | unmapped bytes | output |
| 7 | `OOM` | rounded request that failed | input (failed attempt) and output |
| 8 | `EMPTY_CACHE` | 0 | input; follows its `SEGMENT_*` outputs |

Order: outputs caused by a request come **before** the input that completes it, as the allocator
records them (`SEGMENT_ALLOC` then `ALLOC`). Traces without any `FREE_COMPLETED` (synthetic,
`skip_actions`) are replayed with immediate frees.

## `initial.parquet`

Columns `seg, seg_address, seg_total_size, stream, is_large, is_expandable, device, pool,
block_size, block_requested, block_state`; blocks of one segment share `seg` and are listed in
address order. `block_state` is `active_allocated`, `active_pending_free` or `inactive`. For
expandable segments one `seg` is one contiguous mapped range, as in PyTorch's snapshot.
**The initial state is required for correct replay**: without it the first frees refer to blocks the
simulator never saw.

## Validation on load

`read_trace` checks the schema version and then `validate_trace`: timestamps never decrease within a
stream; an `ALLOC` address is not already live; every `FREE_REQUESTED` matches a live allocation (in
the trace or the initial state); every `FREE_COMPLETED` matches a pending free. Violations raise
`TraceError` with the event index.

## Conversion from PyTorch snapshots

`torch.cuda.memory._snapshot()` returns `{"segments", "device_traces", "allocator_settings"}`.
`capture.convert` maps `device_traces[device]` actions one to one (`alloc`, `free_requested`,
`free_completed`, `segment_alloc|free|map|unmap`, `oom`) and drops `snapshot`/`annotate`. The
`segments` of a snapshot taken right after recording starts become `initial.parquet`.
`ftax convert final.pkl --initial initial.pkl --out run.ftrace` does this for files.

!!! warning "Snapshots are pickles"
    Never call `pickle.load` on a snapshot from an untrusted source. A pickle can run arbitrary
    code when loaded. `frag_tax.trace.safe_pickle` uses an unpickler whose `find_class` refuses every
    global except `set`, `frozenset`, `bytearray` and `collections.OrderedDict`. A snapshot is plain
    dicts, lists, strings and numbers, which pickle encodes without global lookups, so it loads; a
    pickle that imports `os.system` or anything else raises `UnsafePickleError` (tested).

**Ring buffer.** `_record_memory_history(max_entries=N)` keeps only the newest `N` events and does
not report drops. A snapshot with `N` entries is therefore treated as overflowed and conversion
fails with `RingBufferOverflowError`; the default is 20 million entries.
