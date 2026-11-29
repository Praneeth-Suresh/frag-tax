# Code tour: one allocation, from trace event to metric

Follow a single `ALLOC` event of 3 MiB through `ftax replay trace.ftrace -p pytorch_native`.

1. **CLI** - `cli/main.py::replay` reads the trace (`trace.io.read_trace`, which runs
   `trace.validate.validate_trace`) and calls `analysis.pipeline.analyze_trace`.
2. **Policy** - `analyze_trace` builds the policy with `sim.policy.create_policy("pytorch_native")`,
   which returns a `sim.native.NativeAllocator` (the name comes from `@register_policy`). The
   configuration string was parsed once by `sim.config.parse_alloc_conf`.
3. **Engine** - `sim.engine.replay` creates a `Replayer` and calls `Replayer.run`. `run` loads the
   recorded initial state (`NativeAllocator.load_initial_state` -> `sim.restore`), takes a first
   sample, and calls `Replayer._step(i, event)` for every event.
4. **Dispatch** - `_step` skips private pools and output events (they are buffered in
   `pending_out`), defers completions the allocator caused itself (`trace_inference.sync_inferred_mask`)
   until after the next input (the native model normally reproduces them inside that input; if it
   did not synchronize, the deferred completion is applied then), then routes `EventKind.ALLOC` to `Replayer._on_alloc`.
5. **Allocation** - `_on_alloc` calls `policy.malloc(size, stream, t)`:
    1. `NativeAllocator.malloc` -> `_malloc`. `rules.round_size` turns 3 MiB into 3145728 B;
       `_pool_for` (-> `rules.pool_kind_for`) picks `large_blocks`;
       `rules.segment_size_for` says 20 MiB would be requested from the driver.
    2. `_get_free_block` looks for a cached block: it bisects the pool's sorted list on
       (stream, size, registration counter, address) and asks `rules.block_acceptable` whether the
       oversize rules allow it.
    3. On a miss: optional `_garbage_collect_cached_blocks`, then `_alloc_block`. Without expandable
       segments this reserves a segment (`SimEvent(SEGMENT_ALLOC)`, `total_allocated += 20 MiB`);
       with them `_try_allocate_expandable_block` -> `_find_expandable_block` -> `_map_block`
       maps whole pages. If the device is full, the retry chain runs
       (`_release_available_cached_blocks`, `_release_cached_blocks`, then `_alloc_block` again) and
       finally raises `OutOfMemory` after emitting an `OOM` event.
    4. `rules.should_split` decides whether the 17 MiB remainder becomes a free block;
       `_alloc_found_block` splits, marks the front block allocated and updates the statistics
       (`_bump(Stat.ALLOCATED, pool, ...)`). A handle is returned.
    5. With `debug` on, `_after_operation` runs `views.check_invariants`.
6. **Back in the engine** - the handle is stored under the recorded address. With `validate=True`,
   `_compare_outputs` compares the buffered recorded outputs (the `SEGMENT_ALLOC` that preceded this
   `ALLOC`) with the `SimEvent`s the policy emitted (`validate.OutputValidator.compare_outputs`), and
   `check_alloc_addr` checks the block's offset inside its segment. The first difference becomes a
   `validate.Mismatch`.
7. **Metrics** - `_Flow.FINISH` makes `run` check pending checkpoints (`validate.check_checkpoint`)
   and call `_sample(i)`, which appends `reserved_bytes()`, `allocated_bytes()` and
   `requested_live_bytes()` to the `ReplayResult` timelines, updates the peaks and, every few
   events, records free-block sizes for the fragmentation ratio.
8. **Report** - `analyze_trace` pairs the `ReplayResult` with `analysis.bounds_summary.compute_bounds`
   (lifetimes -> `bounds.lower.lb0`, `lb_window`, `bounds.packing.best_packing`) into one row per
   policy: overhead = `peak_reserved - lb_headline` in bytes and percent. `analysis.report` and
   `analysis.plots` render the rows; online and offline policies are shown separately.

A free follows the same path through `_on_free_requested`/`_on_free_completed` ->
`NativeAllocator.free_requested`/`free_completed` -> `_free_block` -> `_try_merge_blocks`.
