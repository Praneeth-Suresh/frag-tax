# ADR-0002: Which lower bound is the headline

**Status:** accepted.

## Context
Overhead is `peak_reserved - LB`. A weak `LB` overstates overhead; an invalid one is wrong.

## Options
1. LB0 on requested bytes.
2. LB0 on 512 B-rounded bytes.
3. Option 2 rounded up to the 2 MiB driver granule.
4. Option 3 combined with the MIP window bound.

## Choice
Headline = `max(granule(LB0_512), granule(window MIP bound))`, i.e. option 4 when the solver is
installed and option 3 otherwise. All components are always reported in the same table.

Why: requested bytes are unreachable (every allocator aligns); 512 B is the smallest unit any CUDA
allocator can serve, so it is the fair baseline. Rounding to the 2 MiB granule is valid for every
allocator that gets memory through `cudaMalloc`/`cuMemCreate` (all policies here). The `roundup_power2`
rounding and PyTorch's 2 MiB / 20 MiB segment sizes are *policy choices* and are counted as overhead.
The window bound only ever raises the number and carries a proof ([lower bounds](../lower-bounds.md)).

## Consequences
The headline is conservative: real optimal packings may need more, so reported overhead is a lower
bound on the recoverable memory. The chain `LB <= OPT <= best_found` is guaranteed; `best_found <=
PyTorch peak` is typical but not a theorem and the report says so.

## Revisit when
A tighter polynomial bound with a proof is found, or the trap bounds become applicable (they need a
free operator order, which a fixed trace does not have).
