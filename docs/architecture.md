# Architecture

## Data flow

```mermaid
flowchart LR
  W["workloads/<br/>(HF, FSDP2, inference, LoRA)"] --> C["capture/<br/>TraceRecorder + convert"]
  C --> T["trace/<br/>schema, Parquet IO, validation"]
  T --> E["sim/engine<br/>replay"]
  P["sim/policies + native<br/>AllocatorPolicy"] --> E
  B["bounds/<br/>LB0, granule, MIP window, packers"] --> A
  E --> A["analysis/<br/>tables, plots, report"]
  S["slurm/<br/>render + sweep"] -. launches .-> W
  CLI["cli (ftax)"] --> A
  CLI --> S
```

1. **Capture (GPU, on Slurm).** A workload runs under `TraceRecorder`, which turns on
   `torch.cuda.memory._record_memory_history`, takes an initial snapshot (the allocator's state when
   recording starts), tags `memory_stats()` checkpoints and `empty_cache()` calls with
   `_set_memory_metadata`, takes a final snapshot, and converts it to a trace. A full ring buffer is
   an error.
2. **Trace.** A directory of Parquet files plus `meta.json` ([format](trace-format.md)).
3. **Replay.** `sim.engine.replay` feeds the program's inputs (alloc, free requested, free
   completed, empty_cache, failed allocation) to any `AllocatorPolicy` and records reserved,
   allocated and requested bytes at every event.
4. **Bounds.** Lifetimes are extracted into a DSA instance; `bounds` computes lower bounds and the
   best feasible packing.
5. **Analysis.** `analysis.pipeline` joins both into tidy rows; `plots` and `report` render them.

## Module map and dependency rule

| package | role | may import |
|---|---|---|
| `trace` | schema, IO, validation, safe unpickling, synthetic traces | stdlib, pyarrow |
| `bounds` | DSA instance, lower bounds, packers, exact OPT (tests) | `trace` |
| `sim` | `AllocatorPolicy`, native allocator, engine, policies | `trace`, `bounds` |
| `analysis` | pipeline, plots, report | `sim`, `trace`, `bounds` |
| `capture` | recorder, snapshot conversion, metadata | `trace` |
| `config` | typed configs (pydantic) shared by workloads and Slurm | `capture` |
| `workloads` | the four workloads and their smoke modes | `config`, `capture`, `trace` |
| `slurm` | sbatch rendering, sweeps, manifests | `config` |
| `microbench` | pre-registered GPU micro-benchmarks and predictions | `sim` |
| `cli` | `ftax` | everything |

The rule is enforced by `tests/test_microbench_arch.py`. The core (`trace`, `bounds`, `sim`,
`analysis`) does not import `torch`; only `workloads` and the GPU micro-benchmark runner do, lazily.

## Key interfaces

* `AllocatorPolicy` (`sim/policy.py`): `malloc(size, stream, t) -> handle`,
  `free_requested`, `free_completed`, `free`, `empty_cache`, `reserved_bytes`, `allocated_bytes`,
  `requested_live_bytes`, `free_block_sizes`, optional `prepare(trace)`, `finish`, `stats`. A
  registry (`register_policy`, `create_policy("name@conf")`) makes a new policy one new file.
* `Trace`, `Event`, `EventKind` (`trace/schema.py`).
* `Instance`, `Item` (`bounds/instance.py`): `(start, end, size)` lifetimes.
* `ReplayResult` (`sim/engine.py`): per-event timelines, peaks, first OOM, first mismatch.
* `WorkloadConfig` (`config/workloads.py`): one pydantic model per workload, used by the workload,
  by `slurm.render_sbatch`, and by sweeps.

## Design rules

* One typed `AllocConf` parsed from `PYTORCH_CUDA_ALLOC_CONF` by a separately tested parser.
* No global mutable state; the registry is populated at import time only.
* Library code logs through `logging`, never `print`.
* Every simulator rule carries a `# src: file:first-last anchor` comment that a test checks against
  the vendored PyTorch source.
