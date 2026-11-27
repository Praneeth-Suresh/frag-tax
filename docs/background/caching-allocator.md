# How PyTorch's CUDA caching allocator works

Everything here is checked against the pinned source (PyTorch `v2.15.0`, commit
`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`, copied under `refs/`). Where the June 2026 devlog and
the source differ, the source wins ([ADR-0008](../decisions/0008-prompt-vs-source.md)).

## Segments, blocks, pools

`cudaMalloc` is slow, so PyTorch asks the driver for big **segments** and carves **blocks** out of
them. A block is free, allocated, or *pending free* (freed by the program but still used on another
stream).

```mermaid
flowchart LR
  subgraph small_blocks["small pool (requests <= 1 MiB)"]
    S1["segment 2 MiB<br/>[512 B live][free 1.99 MiB]"]
  end
  subgraph large_blocks["large pool (requests > 1 MiB)"]
    L1["segment 20 MiB (1-10 MiB requests)<br/>[3 MiB live][free 17 MiB]"]
    L2["segment 12 MiB (11 MiB request)<br/>[12 MiB live]"]
  end
  cudaMalloc --> S1
  cudaMalloc --> L1
  cudaMalloc --> L2
```

Rules (each is a numbered row in the [rule table](../simulator.md#rule-to-source-table)):

1. **Rounding.** Requests below 512 B become 512 B; otherwise round up to a multiple of 512 B. With
   `roundup_power2_divisions` they round to a division of the enclosing power of two.
2. **Pool.** At most 1 MiB goes to the small pool, everything else to the large pool.
3. **Segment size.** Small pool: 2 MiB. Large pool: 20 MiB for requests below 10 MiB, otherwise the
   request rounded up to 2 MiB.
4. **Search.** The free list is ordered by (stream, size, registration counter, address). The
   allocator takes the *smallest* block that is large enough, on the request's stream only.
5. **Splitting.** The front part serves the request. The remainder becomes a new free block if it is
   at least 512 B (small pool) or **more than** 1 MiB (large pool). `max_split_size_mb` forbids
   splitting blocks at or above that size.
6. **Coalescing.** Freeing a block merges it with a free neighbour *in the same segment*. Blocks in
   different segments never merge.
7. **Retry.** If no block fits and `cudaMalloc` fails, the allocator frees cached unsplit
   segments (first one oversize block if `max_split_size_mb` is set, then all) and tries again; if
   that fails too, it reports an out-of-memory error.

## Expandable segments

With `expandable_segments:True` there is one segment per (pool, stream). It reserves virtual
address space for 1 1/8 of the device memory and maps physical **pages** into it on demand: 2 MiB
pages for the small pool and 20 MiB pages (`large_segment_size_mb`) for the large pool. Because
everything lives in one address range, free blocks merge freely. `empty_cache()` unmaps pages that
are entirely free.

!!! note "Option name"
    The devlog calls the page-size option `expandable_segments_page_size`. The pinned source has no
    such key; the large-pool page size is `large_segment_size_mb`, which also sets the size of the
    segment used for 1-10 MiB requests when expandable segments are off.

## The devlog's examples, step by step

All numbers below are asserted in `tests/test_devlog_examples.py`.

**Splitting and merging.** Allocate 32 MiB (one 32 MiB block). Free it. Allocate 2 x 16 MiB: the
32 MiB segment splits in two. Free the first: `[16 free][16 live]`, no merge. Free the second: one
32 MiB free block.

**Small then large, no expandable segments (bad order).** 8 x 16 MiB makes eight separate 16 MiB
segments: 128 MiB. Free them: still 128 MiB, since segments cannot merge. 4 x 32 MiB needs four new
segments: **256 MiB**.

**Large then small (good order).** 4 x 32 MiB: 128 MiB. Free. 8 x 16 MiB: each 32 MiB segment is
split in two, no new `cudaMalloc`: **128 MiB**.

**Expandable segments, 8 x 16 MiB.**

| step | mapped | free tail | what happens |
|---|---|---|---|
| 1 | 20 MiB | 4 MiB | map one 20 MiB page, split 16 + 4 |
| 2 | 40 MiB | 8 MiB | 4 free + new 20 merge to 24, split 16 + 8 |
| 3 | 60 MiB | 12 MiB | same |
| 4 | 80 MiB | 16 MiB | same |
| 5 | 80 MiB | 0 | the 16 MiB tail fits exactly, no mapping |
| 6-8 | 100, 120, **140 MiB** | 4, 8, 12 MiB | the cycle repeats |

Freeing everything leaves one 140 MiB block, so 4 x 32 MiB fit without mapping anything.

**Live blocks pin the splits.** Keep blocks #1 and #3 of four 16 MiB blocks alive: the free blocks
between them cannot merge, so a 32 MiB request has to map more pages even though plenty of memory
is free.

**The 1 MiB loophole.** A 2 MiB tensor (large pool) freed and then a 0.5 MiB tensor (small pool)
cannot share memory: 22 MiB (20 + 2). Two 2 MiB tensors share: 20 MiB.
