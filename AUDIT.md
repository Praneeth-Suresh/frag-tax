# Audit (working file; deleted in the last commit)

Baseline: 387 passed, 2 skipped (GPU), 5 warnings; line coverage 97.7%, simulator 100% line+branch.

## Simulator fidelity (highest risk)
Every rule in `sim/native.py` was re-read against `refs/pytorch-v2.15.0/.../CUDACachingAllocator.cpp`
and `AllocatorConfig.*`, and the `# src:` ranges were re-checked by `tests/test_citations.py`.
To avoid trusting the implementation's own data structures, `tests/test_reference_model.py` adds a
naive list-based re-derivation (default path: rounding, pools, segment sizes, best fit with
(stream, size, segment order, offset) tie-break, split thresholds, coalescing, retry, empty_cache,
capacity); it agreed on 1000+ random scripts and on the boundary sizes 0, 1, 511, 512, 1 MiB,
1 MiB+1, 10 MiB-512, 10 MiB, 10 MiB+1. **No simulator bug found.** Not independently re-derived
(only hand-written known-answer tests): expandable segments, `max_split_size_mb` release paths,
GC, pending frees. Documented ambiguity (not a bug): see `docs/simulator.md`.

## Findings
| id | where | what | failing input | severity |
|---|---|---|---|---|
| F1 | `cli/main.py:report` | `--sweep` documented as sufficient but `traces` is a required argument | `ftax report --sweep m.json` -> "Missing argument 'traces'" | medium (documented workflow broken) |
| F2 | `analysis/plots.py:plot_overhead` | offline packer plotted in the same bar chart as online policies with no label; `next(...)` raises `StopIteration` if traces have different policy sets | analyses with different policy lists | low-medium (violates "never mix online/offline") |
| F3 | `sim/policies/offline_packer.py:alloc_order_items` | initial `active_pending_free` blocks get a lifetime to the end of the trace, but `Instance.from_trace` ends them at once (their free was already requested) | trace with a pending initial block | low (packing peak inflated, inconsistent with bounds) |
| F4 | `config/workloads.py`, `workloads/lora_swap.py` | `keep_resident: 0` is accepted but one adapter always stays resident | `keep_resident=0` | low |
| F5 | `slurm/sweep.py:expand_sweep` | overwrites the user's `slurm.job_name` with `ftax-NNN` | any sweep with a custom job name | low |
| F6 | `config/workloads.py:LengthDist` | `replay_lengths: []` / empty file passes validation, then `ZeroDivisionError` in `sample_lengths` | `kind: replay, replay_lengths: []` | low |
| F7 | `tests/test_properties.py:94` | assertion ends in `or True`: can never fail | n/a | test defect |
| F8 | repo root | four tracked directories literally named `"/tmp/smoke_*"` (smoke output written under a path whose JSON quotes were not stripped by an early version of the `--set` parser, then committed) | n/a | hygiene; cause already fixed in `workloads/run.py`, no regression test existed |
| F9 | docs | README/CONTRIBUTING say the suite takes ~15 s (now ~25 s); `docs/validation-on-cluster.md` teaches `--set run.out_dir='"..."'` (the pattern that produced F8); `docs/extending.md` says `ftax replay --policy first_fit_arena` works after importing a module, but the CLI cannot import user modules | n/a | low |

## Open questions (not changed)
* Slurm >= 22.05 stopped `srun` inheriting `--cpus-per-task` from `sbatch`; rendered scripts rely on inheritance. Unverified without a cluster.
* `ftax validate` uses `gpu_total_memory` as allocator capacity; the real available memory is lower (CUDA context), which only matters for traces that contain an OOM.
* `analysis` LB is computed on all ALLOC events, so with `on_oom="skip"` a policy can show negative overhead.

## Dead code / hygiene (stage 3 input)
vulture/ruff: unused `ReplayResult` counters are reported to users (kept); `_Validator.live_trace`,
`engine.DeviceModel` re-export, `config.common.JsonDict/SmokeKind`, `NativeAllocator.net_blocks`
tracking, `mapped_pages`, `_Seg.pages` bookkeeping (write-only), unused loop vars.
