# ADR-0003: Which policy families to test

**Status:** accepted.

| family | why it is in |
|---|---|
| PyTorch native with `expandable_segments`, `max_split_size_mb`, `roundup_power2_divisions` | the knobs users actually tune; "what does the advice buy" |
| `bestfit_global` (no pool/stream split) | separates overhead caused by the pool and stream split from overhead of best fit itself |
| `size_classes` (jemalloc/TCMalloc style) | the standard systems answer: trade external for bounded internal fragmentation |
| `buddy` | exact, cheap merging with a known 50% worst case; a useful contrast |
| `learned` | training steps repeat; a fixed plan can approach the lower bound; reports hit and fallback rates |
| `offline_packer` | feasible upper bound on OPT; **offline**, kept in a separate table |

Excluded for v1: cudaMallocAsync (a different allocator), CUDA-graph private pools, a learned
*neural* allocator, solver-based online repacking. Each can be added with one file
([extending](../extending.md)). Online and offline policies are never ranked against each other.
