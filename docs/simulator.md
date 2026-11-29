# The simulator

`frag_tax.sim.native.NativeAllocator` re-implements `DeviceCachingAllocator` from PyTorch `v2.15.0`
(commit `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`) without CUDA. It is an
[`AllocatorPolicy`](policies.md), so the same engine drives it and every other policy.

## What is modelled

Request rounding (512 B minimum, `roundup_power2_divisions`), small and large pools, segment size by
request size, per-stream free lists with the exact ordering (stream, size, registration counter,
address), best fit, block splitting thresholds per pool, coalescing, `max_split_size_mb` and
`max_non_split_rounding_mb` oversize rules, `garbage_collection_threshold` (when a memory fraction
is set), the free-and-retry chain (`release_available_cached_blocks`, then `release_cached_blocks`),
expandable segments (page mapping, unmapping on `empty_cache`, address-space reserve including
`expandable_segments_reserve`, one segment per (pool, stream) until its reserve is used up), pending frees (`record_stream`) and the synchronize on retry, device capacity
and OOM, `empty_cache()`, and restoring an initial allocator state from a snapshot.

## What is not (v1)

Each item below is named so it can be added later; none is silently approximated.

| not modelled | consequence | where it would plug in |
|---|---|---|
| CUDA graph private pools | traces with graph pools are rejected (`private_pools="error"`) or skipped | a second `_Pool` set keyed by pool id in `NativeAllocator` |
| `MemPool` with a custom allocator | same | same, plus a pluggable backing allocator |
| NCCL memory registration, IPC sharing | their segments appear only as ordinary segments | `_Seg` handle sharing |
| `backend:cudaMallocAsync` | a different allocator: `UnsupportedConfError` | a new policy |
| `expandable_segments_reserve_by_class` | parsed and recorded in `AllocConf.ignored`. Reserve classes are attached to streams at run time through an API the trace does not record, so the simulator treats every stream as untagged. The global `expandable_segments_reserve` *is* modelled | `_va_reserve_pages` |
| `throw_on_cudamalloc_oom`, pinned-host options | recorded, not modelled | n/a |
| memory outside the allocator (CUDA context, cuBLAS workspace, NCCL buffers) | reported separately via `DeviceModel.non_allocator_bytes`, never folded into fragmentation | n/a |
| thread interleaving | the trace is one total order | n/a |

## Fidelity contract

See [ADR-0001](decisions/0001-simulator-exactness.md). Summary: reserved, allocated, active and
requested bytes and the offset of every block inside its segment match the real allocator at every
event. Absolute addresses and registration counters are not observable and may differ. A mismatch
fails `ftax validate` and names the first event where the two disagree, with both allocator states.

Known ambiguities when reading a real trace (the trace does not label causes):

* A `FREE_COMPLETED` immediately after its own `FREE_REQUESTED` is read as the program's immediate
  free. A deferred free that is *also* completed by a synchronize inside the very next `malloc` looks
  identical; if the real search would have failed without the merged block, `validate` reports a
  mismatch. The converter tags `empty_cache()` calls (`ftax:empty_cache`) to avoid the same problem
  there; allocator-internal synchronizes cannot be tagged.
* A run of `SEGMENT_FREE`/`SEGMENT_UNMAP` that is not followed by a segment allocation or OOM is read as
  an `empty_cache()` call when no tag is present, for every policy, so all policies replay the same
  program. Every `empty_cache()` (tagged or inferred) first completes all pending frees, because
  PyTorch synchronizes the device before releasing memory (`release_cached_blocks`).
* A sync-caused `FREE_COMPLETED` is not replayed as an input to the native model, which reproduces it
  inside the next `malloc`. If the model does not synchronize there (for example with a larger
  capacity than the real device), the completion is applied right after that input, so the block
  never stays pending longer than it did on the device.
* Restoring an initial state: PyTorch's size-tie-breaking counter is not in the snapshot, so
  segments get counters in address order, and all expandable runs of one (pool, stream) are one segment.

## Rules, sources and the tests that cover them

Pure rules are functions in `sim/rules.py`; stateful rules are methods of `NativeAllocator`
(`sim/native.py`). "Known answer" means a hand-derived JSON trace in `tests/data/known_answer/`.

| rule | explanation | PyTorch source (`CUDACachingAllocator.cpp`) | covered by |
|---|---|---|---|
| request rounding | at least 512 B, multiple of 512 B, or a power-2 division (`roundup_power2_divisions`) | `round_size` L3207, `roundup_power2_next_division` L3188 | `test_native_rules.py::test_round_size_*`, `test_rules.py`, known answer `roundup_power2_*` |
| pool choice | 1 MiB or less (after rounding) is small, else large | `get_pool` L3803 | `test_rules.py::test_pool_boundary_*`, `test_reference_model.py::test_boundary_sizes_*` |
| segment size | 2 MiB small; 20 MiB for requests below 10 MiB; else round up to 2 MiB | `get_allocation_size` L3857 | `test_rules.py::test_segment_size`, known answer `large_rounding_and_segment_size` |
| free-block search | smallest block on the stream, ties by registration counter then address | `get_free_block` L3867, comparator L1225 | `test_best_fit_tie_*`, known answer `best_fit_and_unsplit_remainder`, differential `test_reference_model.py` |
| oversize blocks | `max_split_size_mb`, `max_non_split_rounding_mb` | L3915-3922 | `test_rules.py::test_block_acceptable_*`, known answer `max_split_oversize` |
| split thresholds | small and expandable: remainder >= 512 B; large: remainder > 1 MiB and request < `max_split_size` | `should_split` L3837 | `test_rules.py::test_should_split_thresholds`, `test_native_rules.py::test_large_pool_needs_*` |
| coalescing | merge with free neighbours of the same segment, never across segments or pools | `free_block` L3664, `try_merge_blocks` L3742 | known answer `coalescing_and_inactive_split`, `test_reference_model.py` |
| garbage collection | with a memory fraction, free cached blocks older than the average age | `garbage_collect_cached_blocks` L3936 | known answers `gc_*`, `test_native_rules.py::test_gc_*` |
| retry after a failed segment allocation | release one oversize block, then all unsplit cached blocks, synchronize pending frees, retry | `malloc` L1877-1897, `release_*` L4161-4262 | known answers `retry_*`, `release_available_*`, `sync_on_oom` |
| pending frees | `record_stream`: the block stays unusable until its events complete | `free_locked` L2560, `process_events` L4538 | known answer `delayed_free`, `test_pending_free_blocks_*` |
| expandable segments | one segment per (pool, stream); map whole pages; best fit by growable size; unmap whole free pages on `empty_cache` | `find_expandable_block` L3490, `map_block` L3550, `unmap_block` L4330 | known answers `expandable_*`, devlog tests, `test_native_rules.py::test_expandable_*` |
| physical OOM | the driver refuses a page or a segment beyond the capacity | `alloc_block` L4003, `map` L538 | known answers `expandable_physical_oom`, `retry_after_failed_cudamalloc` |
| config parsing | `PYTORCH_CUDA_ALLOC_CONF` grammar | `AllocatorConfig.cpp` L267 | `test_config.py` |

Beyond per-rule tests: `tests/test_reference_model.py` re-derives the default path with plain
lists (1000+ random scripts agree), `tests/test_properties.py` checks invariants on random
scripts for every policy, `tests/test_golden_results.py` pins the output of every policy on a fixed
corpus (a refactor must not change a single value), and every allocator built in the test suite
runs `check_invariants()` after each operation (`FTAX_SIM_DEBUG=1`, or `NativeAllocator(debug=True)`).

## Rule-to-source table

Generated by `scripts/gen_rule_table.py` from the `# src:` comments in `src/frag_tax/sim`; a test
fails if it is stale and another checks each range and anchor against `refs/pytorch-v2.15.0`.

<!-- rule-table:begin -->
| Simulator code | Rule / function | PyTorch source at the pinned commit |
|---|---|---|
| `frag_tax/sim/blocks.py:58` | size | [`c10/cuda/CUDACachingAllocator.cpp` L893-895](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L893-L895) |
| `frag_tax/sim/blocks.py:106` | splice | [`c10/cuda/CUDACachingAllocator.cpp` L283-294](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L283-L294) |
| `frag_tax/sim/blocks.py:116` | BlockComparatorSizeCounterAddress | [`c10/cuda/CUDACachingAllocator.cpp` L1225-1238](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1225-L1238) |
| `frag_tax/sim/blocks.py:121` | BlockComparatorAddress | [`c10/cuda/CUDACachingAllocator.cpp` L1240-1245](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1240-L1245) |
| `frag_tax/sim/blocks.py:130` | BlockPool | [`c10/cuda/CUDACachingAllocator.cpp` L204-223](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L204-L223) |
| `frag_tax/sim/blocks.py:142` | insert_into_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L297-304](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L297-L304) |
| `frag_tax/sim/blocks.py:148` | erase_from_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L306-311](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L306-L311) |
| `frag_tax/sim/config.py:65` | ExpandableSegmentReserveSpec resolveBytes | [`c10/cuda/CUDAAllocatorConfig.h` L29-46](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDAAllocatorConfig.h#L29-L46) |
| `frag_tax/sim/config.py:81` | parseReserveSpec | [`c10/cuda/CUDAAllocatorConfig.cpp` L229-255](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDAAllocatorConfig.cpp#L229-L255) |
| `frag_tax/sim/config.py:143` | roundup_power2_divisions | [`c10/core/AllocatorConfig.cpp` L72-87](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L72-L87) |
| `frag_tax/sim/config.py:182` | ConfigTokenizer (constructor) | [`c10/core/AllocatorConfig.h` L33-51](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L33-L51) |
| `frag_tax/sim/config.py:211` | checkToken (returns bool; C++ ignores it) | [`c10/core/AllocatorConfig.h` L63-66](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L63-L66) |
| `frag_tax/sim/config.py:217` | toSizeT (std::stoull) | [`c10/core/AllocatorConfig.h` L68-71](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L68-L71) |
| `frag_tax/sim/config.py:224` | toDouble (std::stod) | [`c10/core/AllocatorConfig.h` L73-76](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L73-L76) |
| `frag_tax/sim/config.py:231` | toBool (only the exact strings True / False) | [`c10/core/AllocatorConfig.h` L78-91](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L78-L91) |
| `frag_tax/sim/config.py:240` | skipKey | [`c10/core/AllocatorConfig.h` L98-119](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L98-L119) |
| `frag_tax/sim/config.py:256` | parseRoundUpPower2Divisions | [`c10/core/AllocatorConfig.cpp` L161-227](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L161-L227) |
| `frag_tax/sim/config.py:330` | parseMaxSplitSize | [`c10/core/AllocatorConfig.cpp` L110-127](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L110-L127) |
| `frag_tax/sim/config.py:337` | parseMaxNonSplitRoundingSize | [`c10/core/AllocatorConfig.cpp` L129-146](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L129-L146) |
| `frag_tax/sim/config.py:344` | parseGarbageCollectionThreshold | [`c10/core/AllocatorConfig.cpp` L148-159](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L148-L159) |
| `frag_tax/sim/config.py:358` | parseExpandableSegments | [`c10/core/AllocatorConfig.cpp` L229-236](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L229-L236) |
| `frag_tax/sim/config.py:365` | parsePerProcessMemoryFraction | [`c10/cuda/CUDAAllocatorConfig.cpp` L166-176](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDAAllocatorConfig.cpp#L166-L176) |
| `frag_tax/sim/config.py:374` | parseExpandableSegmentsReserve | [`c10/cuda/CUDAAllocatorConfig.cpp` L257-270](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDAAllocatorConfig.cpp#L257-L270) |
| `frag_tax/sim/config.py:383` | parseAllocatorConfig | [`c10/cuda/CUDAAllocatorConfig.cpp` L30-73](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDAAllocatorConfig.cpp#L30-L73) |
| `frag_tax/sim/config.py:406` | parseArgs (large_segment_size_mb first) | [`c10/core/AllocatorConfig.cpp` L267-296](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L267-L296) |
| `frag_tax/sim/config.py:429` | parseArgs | [`c10/core/AllocatorConfig.cpp` L267-341](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L267-L341) |
| `frag_tax/sim/constants.py:11` | kSmallBuffer | [`c10/core/AllocatorConfig.h` L15-23](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L15-L23) |
| `frag_tax/sim/constants.py:22` | large_segment_size_ | [`c10/core/AllocatorConfig.h` L338-338](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.h#L338-L338) |
| `frag_tax/sim/constants.py:26` | kRoundUpPowerOfTwoIntervals | [`c10/core/AllocatorConfig.cpp` L12-17](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/core/AllocatorConfig.cpp#L12-L17) |
| `frag_tax/sim/constants.py:32` | growableReserveBytes | [`c10/cuda/CUDACachingAllocator.cpp` L418-457](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L418-L457) |
| `frag_tax/sim/engine.py:247` | release_cached_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L4218-4262](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4218-L4262) |
| `frag_tax/sim/native.py:96` | get_stat_types_for_pool | [`c10/cuda/CUDACachingAllocator.cpp` L3829-3835](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3829-L3835) |
| `frag_tax/sim/native.py:113` | registration_counter_global.fetch_add | [`c10/cuda/CUDACachingAllocator.cpp` L3544-3547](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3544-L3547) |
| `frag_tax/sim/native.py:137` | get_free_block (gc counter guard) | [`c10/cuda/CUDACachingAllocator.cpp` L3871-3878](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3871-L3878) |
| `frag_tax/sim/native.py:153` | malloc | [`c10/cuda/CUDACachingAllocator.cpp` L1825-2114](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1825-L2114) |
| `frag_tax/sim/native.py:159` | block_found = get_free_block || callbacks | [`c10/cuda/CUDACachingAllocator.cpp` L1852-1858](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1852-L1858) |
| `frag_tax/sim/native.py:163` | garbage_collect_cached_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L1861-1866](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1861-L1866) |
| `frag_tax/sim/native.py:166` | alloc_block | [`c10/cuda/CUDACachingAllocator.cpp` L1873-1873](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1873-L1873) |
| `frag_tax/sim/native.py:169` | retry chain | [`c10/cuda/CUDACachingAllocator.cpp` L1877-1897](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1877-L1897) |
| `frag_tax/sim/native.py:175` | OOM trace entry and counter | [`c10/cuda/CUDACachingAllocator.cpp` L1950-1962](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1950-L1962) |
| `frag_tax/sim/native.py:191` | get_free_block | [`c10/cuda/CUDACachingAllocator.cpp` L3867-3925](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3867-L3925) |
| `frag_tax/sim/native.py:203` | expandable_size best fit | [`c10/cuda/CUDACachingAllocator.cpp` L3886-3900](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3886-L3900) |
| `frag_tax/sim/native.py:217` | expandable turned off | [`c10/cuda/CUDACachingAllocator.cpp` L3901-3912](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3901-L3912) |
| `frag_tax/sim/native.py:224` | oversize rules | [`c10/cuda/CUDACachingAllocator.cpp` L3915-3922](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3915-L3922) |
| `frag_tax/sim/native.py:232` | alloc_found_block | [`c10/cuda/CUDACachingAllocator.cpp` L2234-2332](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L2234-L2332) |
| `frag_tax/sim/native.py:266` | alloc_block | [`c10/cuda/CUDACachingAllocator.cpp` L4003-4156](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4003-L4156) |
| `frag_tax/sim/native.py:294` | find_expandable_block | [`c10/cuda/CUDACachingAllocator.cpp` L3490-3548](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3490-L3548) |
| `frag_tax/sim/native.py:319` | es->size() < size -> nullptr | [`c10/cuda/CUDACachingAllocator.cpp` L3536-3540](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3536-L3540) |
| `frag_tax/sim/native.py:332` | map | [`c10/cuda/CUDACachingAllocator.cpp` L538-659](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L538-L659) |
| `frag_tax/sim/native.py:342` | map_block | [`c10/cuda/CUDACachingAllocator.cpp` L3550-3623](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3550-L3623) |
| `frag_tax/sim/native.py:377` | try_allocate_expandable_block | [`c10/cuda/CUDACachingAllocator.cpp` L3625-3661](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3625-L3661) |
| `frag_tax/sim/native.py:401` | free_locked (stream_uses non-empty branch) | [`c10/cuda/CUDACachingAllocator.cpp` L2560-2621](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L2560-L2621) |
| `frag_tax/sim/native.py:412` | process_events (event_count-- then free_block) | [`c10/cuda/CUDACachingAllocator.cpp` L4538-4575](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4538-L4575) |
| `frag_tax/sim/native.py:426` | free_block (else branch of free_locked) | [`c10/cuda/CUDACachingAllocator.cpp` L2611-2613](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L2611-L2613) |
| `frag_tax/sim/native.py:432` | free_locked (allocated=false; stats) | [`c10/cuda/CUDACachingAllocator.cpp` L2560-2575](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L2560-L2575) |
| `frag_tax/sim/native.py:439` | free_block | [`c10/cuda/CUDACachingAllocator.cpp` L3664-3738](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3664-L3738) |
| `frag_tax/sim/native.py:459` | try_merge_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L3742-3773](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3742-L3773) |
| `frag_tax/sim/native.py:488` | emptyCache | [`c10/cuda/CUDACachingAllocator.cpp` L2729-2733](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L2729-L2733) |
| `frag_tax/sim/native.py:492` | synchronize_and_free_events | [`c10/cuda/CUDACachingAllocator.cpp` L4440-4482](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4440-L4482) |
| `frag_tax/sim/native.py:501` | release_cached_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L4218-4262](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4218-L4262) |
| `frag_tax/sim/native.py:508` | release_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L4408-4432](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4408-L4432) |
| `frag_tax/sim/native.py:521` | release_expandable_segment | [`c10/cuda/CUDACachingAllocator.cpp` L4264-4276](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4264-L4276) |
| `frag_tax/sim/native.py:527` | release_block | [`c10/cuda/CUDACachingAllocator.cpp` L4278-4328](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4278-L4328) |
| `frag_tax/sim/native.py:539` | unmap_block | [`c10/cuda/CUDACachingAllocator.cpp` L4330-4407](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4330-L4407) |
| `frag_tax/sim/native.py:543` | unmap (whole free pages only) | [`c10/cuda/CUDACachingAllocator.cpp` L662-673](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L662-L673) |
| `frag_tax/sim/native.py:578` | release_available_cached_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L4161-4207](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L4161-L4207) |
| `frag_tax/sim/native.py:614` | garbage_collect_cached_blocks | [`c10/cuda/CUDACachingAllocator.cpp` L3936-3996](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3936-L3996) |
| `frag_tax/sim/rules.py:26` | roundup_power2_next_division | [`c10/cuda/CUDACachingAllocator.cpp` L3188-3205](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3188-L3205) |
| `frag_tax/sim/rules.py:41` | round_size | [`c10/cuda/CUDACachingAllocator.cpp` L3207-3219](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3207-L3219) |
| `frag_tax/sim/rules.py:52` | get_pool | [`c10/cuda/CUDACachingAllocator.cpp` L3803-3827](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3803-L3827) |
| `frag_tax/sim/rules.py:58` | get_allocation_size | [`c10/cuda/CUDACachingAllocator.cpp` L3857-3865](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3857-L3865) |
| `frag_tax/sim/rules.py:70` | should_split | [`c10/cuda/CUDACachingAllocator.cpp` L3837-3855](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3837-L3855) |
| `frag_tax/sim/rules.py:79` | oversize rules | [`c10/cuda/CUDACachingAllocator.cpp` L3915-3922](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3915-L3922) |
| `frag_tax/sim/rules.py:96` | setMemoryFraction (fraction < 1.0, std::round) | [`c10/cuda/CUDACachingAllocator.cpp` L2699-2710](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L2699-L2710) |
| `frag_tax/sim/rules.py:108` | growableReserveBytes | [`c10/cuda/CUDACachingAllocator.cpp` L418-457](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L418-L457) |
| `frag_tax/sim/rules.py:111` | clamp_reserve_bytes | [`c10/cuda/CUDAAllocatorConfig.h` L125-132](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDAAllocatorConfig.h#L125-L132) |
| `frag_tax/sim/rules.py:113` | numSegments | [`c10/cuda/CUDACachingAllocator.cpp` L1088-1090](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1088-L1090) |
| `frag_tax/sim/rules.py:119` | map (first and last page of the range) | [`c10/cuda/CUDACachingAllocator.cpp` L538-540](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L538-L540) |
| `frag_tax/sim/rules.py:125` | unmap (whole free pages only) | [`c10/cuda/CUDACachingAllocator.cpp` L662-673](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L662-L673) |
<!-- rule-table:end -->

## Open questions (need a cluster to settle)

* Slurm 22.05 and later stopped `srun` inheriting `--cpus-per-task` from `sbatch`; the rendered
  scripts rely on inheritance. If jobs run with one CPU, add `--cpus-per-task` to the `srun` line.
* `ftax validate` takes `gpu_total_memory` as the allocator capacity; the memory really available is
  lower by the CUDA context. It only matters for traces that contain an OOM; pass `--capacity` then.
* The overhead of a policy that dropped allocations (`on_oom="skip"` with a capacity) is measured
  against a lower bound that includes them, so it can be negative.
* `requested_live_bytes` follows PyTorch (decremented when a free completes) in the native model but
  at the free request in the other policies; compare it only within one policy.

## Performance

`NativeAllocator.malloc` costs `O(log n)` for the sorted free list (`sortedcontainers`) plus
`O(1)` splitting and coalescing, where `n` is the number of cached free blocks; `release_cached_blocks`
and garbage collection are `O(n)` and only run on the slow path. `replay` adds `O(1)` per event for
bookkeeping and `O(n)` every `len(events) / frag_samples` events for fragmentation samples.
Measured with `scripts/bench_replay.py` on the development machine (8 cores, Python 3.12): about
400 thousand events per second for the default and the expandable-segments configuration on a
churn-heavy synthetic trace (750 000 events in 1.8 s), i.e. a ten-million-event trace replays in
under a minute. Traces whose cache holds many thousands of free blocks make the `O(n)` slow paths
more frequent, so treat this as a best case. The offline packer is `O(items^2)` and falls back to an `O(items * live)` sweep
above 60 000 items.
