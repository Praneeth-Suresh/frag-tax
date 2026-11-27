# Allocator policies

Every policy implements `AllocatorPolicy` (`sim/policy.py`) and is registered by name. A spec like
`pytorch_native@expandable_segments:True` passes the text after `@` as the allocator configuration.
Results tables keep **online** and **offline** policies apart: only online ones could run inside a
real allocator.

| name | kind | idea | parameters | expected strength |
|---|---|---|---|---|
| `pytorch_native` | online | faithful model of PyTorch's allocator | `conf` (any `PYTORCH_CUDA_ALLOC_CONF`), `device` | the reference; variants below |
| `pytorch_native@expandable_segments:True` | online | one growing segment per (pool, stream) | page size via `large_segment_size_mb` | removes cross-segment gaps, keeps pool/stream splits |
| `pytorch_native@max_split_size_mb:N` | online | never split blocks >= N MiB | `N >= 20` | trades fragmentation inside large blocks for stranded oversize blocks |
| `pytorch_native@roundup_power2_divisions:K` | online | round sizes to 1/K of a power of two | `K` power of two | fewer distinct sizes, more reuse, some internal waste |
| `bestfit_global` | online | the same best fit and coalescing with **one pool and no stream split** | `conf`, `device` | isolates how much overhead comes from pools and streams |
| `size_classes` | online | segregated free lists (jemalloc/TCMalloc style): 4 classes per doubling, 2 MiB slabs for small classes, one chunk per large class, no coalescing | `steps`, `slab_bytes`, `granule` | no external fragmentation within a class; at most 25% internal waste; class lock-in for large chunks |
| `buddy` | online | binary buddy over power-of-two regions | `min_block`, `min_region` | exact merging; up to 50% internal waste |
| `learned` | online | detect the repeating step, plan one step offline, serve later steps from a fixed arena, fall back to best fit | `min_repeats`, `max_period` | near-LB for steady training loops; pays the learning phase; reports hits and fallbacks |
| `offline_packer` | **offline** | best of first/best-fit in decreasing size, area, duration and start order plus a time sweep | `granule` | feasible upper bound on OPT; sees the future |

## `learned` in detail

```mermaid
stateDiagram-v2
  [*] --> Watching
  Watching --> Locked: period found (3 repeats), plan packed, arena reserved
  Locked --> Watching: a token differs from the plan (desync)
  Watching --> Locked: same cycle seen again (any phase) or a new plan
```

Tokens are `(alloc, size, stream)` and `(free, distance in tokens since its alloc)`. Allocations
whose lifetime spills over the period boundary are packed with a *cyclic* instance (two occupancy
pieces) so a step never overlaps the previous one. A planned slot that is occupied at run time is
served by the fallback instead (never an overlap). `stats()` reports `hits`, `fallbacks` split by
cause (`unplanned`, `mismatch`, `occupied`), `hit_rate`, `locks`, `desyncs`, `arena_bytes`.

Memory handling: the fallback's cache is released when a plan locks, and the plan arena counts
against the device capacity (if it does not fit, no plan is made).

## Choosing policies for a study

Run the defaults (`analysis.pipeline.DEFAULT_POLICIES`): the four PyTorch configurations, then
`bestfit_global`, `size_classes`, `buddy`, `learned` (online) and `offline_packer` (offline).
