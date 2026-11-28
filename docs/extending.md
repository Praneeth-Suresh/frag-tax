# Extending frag-tax

Each guide has a worked example that lives in the repository and is run by the test suite
(`tests/test_extending_examples.py`), so the steps cannot silently rot.

## Add a policy

1. Create `src/frag_tax/sim/policies/<name>.py` (or any module you import before use).
2. Subclass `AllocatorPolicy`, set `online = True/False`, decorate with `@register_policy("name")`.
   State in the docstring whether the policy is online or offline.
3. Implement `malloc`, `free_requested`, `free_completed`, `empty_cache`, `reserved_bytes`,
   `allocated_bytes`, `requested_live_bytes`, `free_block_sizes`. Raise `OutOfMemory` (after emitting
   a `SimEvent(EventKind.OOM, ...)` if you want it recorded) when the device capacity
   (`self.device.available`) would be exceeded.
4. Offline policies override `prepare(trace)` and must set `online = False`.
5. Add the module to `sim/policies/__init__.py`, add the name to `DEFAULT_POLICIES` if it belongs in
   reports, and add a line to [policies](policies.md).

The worked example is `examples/extending/first_fit_policy.py` (a 60-line first-fit arena):

```python
--8 < --"examples/extending/first_fit_policy.py"
```

Use it from the CLI with `ftax replay TRACE --plugin first_fit_policy -p first_fit_arena` (the module
is imported from the current directory or `PYTHONPATH`). The test checks that it replays real-shaped traces and never goes below the lower bound; the
generic property tests in `tests/test_properties.py` run over every registered policy
automatically.

## Add a workload

1. Add a config class with a `workload: Literal["name"]` field to `config/workloads.py`, add it to
   the `WorkloadConfig` union and the `WORKLOADS` tuple.
2. Add `src/frag_tax/workloads/<name>.py` with `run(cfg, recorder=None) -> RunSummary`. Take the
   recorder as a parameter (`NullRecorder` in smoke mode), call `rec.start()`, `rec.step(i)` once per
   step, `rec.stop()`, and `rec.save(trace_path(cfg, rank))`.
3. Support `cfg.run.smoke` with a tiny CPU model and add `configs/<name>.yaml`.
4. Add a smoke test next to the others in `tests/test_workloads.py`.

Worked example (`examples/extending/matmul_workload.py`, run in the tests):

```python
--8 < --"examples/extending/matmul_workload.py"
```

## Add a lower bound

1. Write `lb_x(inst: Instance) -> int` in `bounds/lower.py`.
2. Write the proof in [lower-bounds](lower-bounds.md): *why every allocator needs at least this
   many bytes*, and when it is tight.
3. Add a property test: `lb_x(inst) <= exact_opt(inst) <= best_packing(inst).peak` on random
   instances (see `tests/test_bounds.py`).
4. Include it in `analysis.pipeline.compute_bounds` and, if it is tighter than the headline, update
   [ADR-0002](decisions/0002-headline-lower-bound.md).

Worked example (`examples/extending/lower_bound_example.py`, tested against LB0 and the packer):

```python
--8 < --"examples/extending/lower_bound_example.py"
```

## Support a new PyTorch version

A diff-driven checklist (see also [ADR-0005](decisions/0005-pinned-pytorch-version.md)):

1. Check out the new release and record its **commit SHA**.
2. Run `python scripts/check_pin.py /path/to/new/pytorch`. It lists every `# src:` citation whose
   anchor moved or vanished. Fix the line numbers of the ones that merely moved.
3. For every function whose body changed (`git diff <old> <new> -- c10/cuda/CUDACachingAllocator.cpp
   c10/core/AllocatorConfig.*`), re-read it and update the simulator. Pay special attention to:
   `round_size`, `get_allocation_size`, `should_split`, `get_free_block`, `alloc_block`,
   `release_*`, `garbage_collect_cached_blocks`, `find_expandable_block`, `map_block`,
   `unmap_block`, the block comparator, and the config parser.
4. Copy the new files into `refs/pytorch-<version>/`, update `PIN.md`, `tests/test_citations.py`
   (`REF`), `scripts/*.py` and the SHA in `docs/` and `predictions/`.
5. Re-run the full suite, regenerate the rule table (`python scripts/gen_rule_table.py`) and
   predictions, then repeat [validation on the cluster](validation-on-cluster.md) Step 1 with the
   new torch.
6. Record disagreements between the documentation and the source in a new ADR.
