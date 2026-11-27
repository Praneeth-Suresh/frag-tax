# Glossary

**Active (bytes)** Blocks that are allocated *or* pending free. `active_bytes` in `memory_stats`.
**Allocated (bytes)** Sum of the sizes of blocks currently handed to the program (after rounding).
**Block** A contiguous region inside a segment: allocated, pending free, or free (cached).
**Coalescing** Merging a freed block with free neighbours *in the same segment*.
**DSA** Dynamic storage allocation: assign offsets to `(start, end, size)` items to minimise the peak address.
**Event (trace)** One allocator action: alloc, free requested/completed, segment alloc/free/map/unmap, OOM.
**Expandable segment** One segment per (pool, stream) built from mapped physical pages in a large virtual range.
**External fragmentation** `1 - largest_free_block / free_bytes`.
**Fragmentation overhead** `peak_reserved - LB` in bytes or percent of `LB`.
**Frame condition** (Fomin et al.) An allocation's size does not depend on surrounding live memory; the caching allocator violates it.
**Granule** The driver's allocation unit (2 MiB): reserved bytes are multiples of it.
**Inactive split bytes** Free blocks that have a neighbour (cannot be returned to the driver).
**Initial state** Segments and blocks when recording starts; required for correct replay.
**Large pool** Requests above 1 MiB.
**LB0** Peak of the sum of live sizes; the max-load lower bound.
**Live bytes** Sum of requested sizes of live allocations.
**Offline policy** Sees the whole trace; not a runnable allocator.
**Online policy** Decides each `malloc` from the past only.
**OOM** Allocation failure after the free-and-retry chain.
**Oversize block** A block of at least `max_split_size_mb`; never split.
**Page** Unit of physical mapping in an expandable segment (2 MiB small, 20 MiB large).
**Pending free** Freed by the program but still used on another stream (`record_stream`); not reusable until its events complete.
**Pool** `small_blocks` (<= 1 MiB) or `large_blocks`; also a CUDA-graph private pool (out of scope).
**Registration counter** Per-segment creation order used to break size ties in the free list.
**Requested (bytes)** Bytes the program asked for before rounding.
**Reserved (bytes)** Bytes obtained from the driver: segments plus mapped pages.
**Segment** A region from `cudaMalloc` (or one expandable segment); blocks never merge across segments.
**Split** Carving the front of a free block for a request and keeping the remainder as a free block.
**Stream pool** The per-stream partition of the free list: blocks are only reused on their own stream.
**Trap bound** Lower bound on the best operator order (Fomin et al.); not applicable to a fixed trace.
