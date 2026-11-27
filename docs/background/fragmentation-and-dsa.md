# Fragmentation and dynamic storage allocation

## What "fragmentation" means here

Three different quantities get called fragmentation. This project separates them.

* **Reserved minus allocated** is memory the allocator holds but the program does not use. It
  includes memory that is perfectly reusable (cache) and memory that is not (stranded).
* **External fragmentation** `1 - largest_free_block / free_bytes`: free memory exists but is cut
  into pieces. This is what turns "plenty free" into an out-of-memory error.
* **Fragmentation overhead** (our headline): `peak_reserved - LB`, where `LB` is a provable lower
  bound on what *any* allocator needs for the same allocation and free sequence. It is the part of
  the reservation that a better allocator could, at least in principle, remove.

Memory outside the allocator (CUDA context, cuBLAS workspaces, NCCL buffers) is reported
separately ([`DeviceModel.non_allocator_bytes`](../simulator.md)) and never counted as fragmentation.

## The DSA problem

Given items `(start, end, size)`, assign each an address offset so that items alive at the same
time do not overlap, minimising the highest address used. This is **dynamic storage allocation**
(DSA), also called interval coloring with sizes or the memory-packing problem.

* The **max-load** bound `LB0 = max_t sum of live sizes` is always a lower bound, but not always
  reachable.
* DSA is **NP-hard in the strong sense** (Garey and Johnson list it as problem SR2; the proof
  reduces from 3-partition, attributed to Stockmeyer). So even deciding whether a given peak is
  achievable is hard.
* Offline constant-factor approximations exist (Gergov 1999; Buchsbaum et al. 2003/2004 reach
  `2 + eps`, see [references](../references.md)). In practice, best-fit-decreasing style heuristics
  and solvers such as TelaMalloc work well for tensor planning.

## Online versus offline

An **online** allocator answers each `malloc` knowing only the past. In the worst case its overhead
over the max load grows with the logarithm of the ratio of largest to smallest item size (Robson;
Luby, Naor and Orda), so some overhead is unavoidable for any online policy. An **offline** packer sees the entire trace and gives
a *feasible upper bound on OPT*. It is not a runnable allocator.

```mermaid
flowchart LR
  LB["LB0 / granule / MIP window<br/>(proved lower bounds)"] --> OPT["OPT (unknown)"]
  OPT --> OFF["offline packer<br/>(feasible, sees the future)"]
  OFF --> ON["online policies<br/>(buddy, size classes, learned, ...)"]
  ON --> PT["PyTorch native<br/>(peak reserved)"]
```

The arrows show the typical order, not a theorem: an online policy can beat a weak offline
heuristic, which is why results tables keep the two kinds apart and only the lower bounds are
guaranteed to sit below everything.

## Why PyTorch's design loses memory

Per-stream pools, the small/large split, 2 MiB and 20 MiB segment granularity, and the rule that
blocks in different segments never merge all trade packing quality for speed and safety. The
[worked examples](caching-allocator.md) show each effect on its own; real workloads
combine them with variable sizes (inference), layer-by-layer gather/scatter (FSDP) and long-lived
neighbours (LoRA adapters).
