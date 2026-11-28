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
3. **Replay.** `sim.engine.replay` (a `Replayer` with one handler per event kind) feeds the program's inputs (alloc, free requested, free
   completed, empty_cache, failed allocation) to any `AllocatorPolicy` and records reserved,
   allocated and requested bytes at every event.
4. **Bounds.** Lifetimes are extracted into a DSA instance; `bounds` computes lower bounds and the
   best feasible packing.
5. **Analysis.** `analysis.pipeline` joins both into tidy rows; `plots` and `report` render them.

## Module map and dependency rule

```mermaid
flowchart BT
  units["units"]
  trace["trace<br/>schema, IO, validation,<br/>safe_pickle, builder, synthetic"]
  bounds["bounds<br/>instance, lower, packing, exact"]
  sim["sim<br/>constants, rules, blocks, native,<br/>restore, views, engine,<br/>trace_inference, validate, policies/"]
  analysis["analysis<br/>bounds_summary, pipeline,<br/>plots, report"]
  capture["capture<br/>recorder, convert, metadata"]
  config["config"]
  workloads["workloads"]
  slurm["slurm"]
  microbench["microbench"]
  cli["cli (ftax)"]
  trace --> units
  bounds --> trace
  sim --> bounds
  sim --> trace
  analysis --> sim
  analysis --> bounds
  analysis --> trace
  capture --> trace
  config --> capture
  workloads --> config
  workloads --> capture
  slurm --> config
  microbench --> sim
  cli --> analysis
  cli --> slurm
  cli --> workloads
```

Arrows read "imports". `workloads` is imported only by `cli` (to run a smoke job) and by the
`python -m frag_tax.workloads.run` entry point. `tests/test_architecture.py` enforces the arrows,
checks that the core imports and runs with `torch`, `transformers` and `peft` blocked, and that every
package exports a short deliberate `__all__`.

| package | modules | role |
|---|---|---|
| `trace` | `schema`, `io`, `validate`, `safe_pickle`, `builder`, `synthetic` | data model and storage |
| `bounds` | `instance`, `lower`, `packing`, `exact` | lifetimes, lower bounds, offline packers |
| `sim` | `constants`, `config`, `rules`, `blocks`, `native`, `restore`, `views`, `policy`, `engine`, `trace_inference`, `validate`, `record`, `policies/*` | allocator model and replay |
| `analysis` | `bounds_summary`, `pipeline`, `plots`, `report` | metrics, tables, figures |
| `capture` | `recorder`, `convert`, `metadata` | GPU-side recording (torch injected) |
| `config`, `workloads`, `slurm` | typed configs, four workloads, sbatch rendering and sweeps | GPU jobs |
| `microbench` | `cases`, `predict`, `gpu_runner` | pre-registered cluster tests |

Separation inside `sim`: **`config`** parses strings; **`constants`** holds every allocator number with
its source citation; **`rules`** are pure decisions (rounding, thresholds); **`blocks`** are data
structures; **`native`** is the only module that mutates allocator state; **`restore`** and
**`views`** load and inspect state; **`engine`** replays events and measures; **`trace_inference`**
and **`validate`** interpret recorded outputs. Plotting is only in `analysis.plots`, parsing only in
`config`/`trace.io`, and the CLI only wires these together.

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
