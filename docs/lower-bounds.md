# Lower bounds

Setting: a trace gives items `i` with lifetime `[s_i, e_i)` (event indices) and size `z_i`. An
allocator assigns offsets `o_i >= 0`; items with overlapping lifetimes must occupy disjoint address
ranges `[o_i, o_i + z_i)`. `OPT` is the smallest possible `max_i (o_i + z_i)`. Every bound below is
a valid lower bound on `OPT` and on the reserved bytes of any allocator that obtains memory from
the driver and serves exactly these requests.

**Which free time?** By default `e_i` is `FREE_REQUESTED`, the earliest moment any allocator could
reuse the bytes. `free_at="completed"` uses `FREE_COMPLETED`; that is valid only for allocators
bound by the same stream events (it is reported separately, never as the headline).

**Feasible packings use the other end.** `best_found` and the `offline_packer` policy place items by
`FREE_COMPLETED` lifetimes (`FREE_REQUESTED` only for traces that record no completions): an
allocator must not hand out a block while another stream may still read it. The chain is therefore
`LB <= OPT(requested) <= OPT(completed) <= best_found`. Before this was fixed the packing used the
requested lifetimes and could reuse a block that was still pending, so it was not a packing any
allocator could follow.

## LB0: peak live bytes

`LB0 = max_t sum_{i live at t} z_i`.

*Proof.* At the peak time all live items are resident at once and pairwise disjoint in address, so
the highest address is at least their total size. *Tight* when the instance can be packed without
gaps, for example when lifetimes are nested like a stack.

*Which sizes?* We report both. **LB0 (requested)** uses the bytes the program asked for.
**LB0 (512 B)** rounds each request up to a multiple of 512 B. The second is the fair baseline: no
CUDA allocator can serve a smaller block than its alignment unit, whereas the extra rounding of
`roundup_power2_divisions` and the 2 MiB / 20 MiB segment sizes are *policy choices* and therefore
count as overhead, not as part of the bound.

## Granule bound

`LB_granule = ceil(LB / 2 MiB) * 2 MiB`.

*Proof.* `cudaMalloc` and `cuMemCreate` hand out whole allocation granules (2 MiB on current NVIDIA
GPUs), so the total reserved by any allocator that uses them is a multiple of the granule and at
least `LB`. It is the cheapest bound stronger than LB0 and is tight for large traces up to
rounding. (Valid for allocators using these APIs, which includes every policy in this repository.)

## Window bound (MIP dual bound)

Choose a subset `W` of items: all items live at the peak time, then context items that overlap them,
growing breadth-first along the "lifetimes overlap" graph. Solve the exact DSA integer program on
`W`:

```
minimise M   s.t.   o_i + z_i <= M            (all i in W)
                    o_i + z_i <= o_j + B(1 - y_ij)
                    o_j + z_j <= o_i + B y_ij   (overlapping pairs, y binary)
```

with big-M `B` = the peak of a feasible packing of `W`.

*Proof.* Restricting an optimal packing of the full instance to `W` is a feasible packing of `W`, so
`OPT(W) <= OPT`. The MIP's optimum is `OPT(W)`, and any dual bound reported by the solver (HiGHS
through `scipy.optimize.milp`) is `<= OPT(W)`. When the peak has at most `max_items` live items, `W` contains the whole peak and the result is
never below LB0; otherwise the largest live items are kept and the window bound can be lower than
the global LB0 (the headline always takes the maximum of all bounds). *Tight* when the window captures the structure that forces the gap;
random small instances almost never have `OPT > LB0` (a 60 000-instance search found none), so the
bound pays off mainly on large instances with many sizes.

## Exact OPT (tests only)

`bounds.exact.exact_opt` is a branch and bound for up to 9 items. Some optimal packing puts every item
at offset 0 or directly on top of an item it overlaps in time (push items down until they touch);
placing items in increasing-offset order makes that candidate set complete. Tests check
`LB0 <= window <= OPT <= best heuristic` with Hypothesis.

## Do the trap bounds of Fomin et al. apply?

arXiv 2610.23328 ("Peak-Memory Schedules You Can Trust") gives forward and reverse *trap bounds*
`F` and `R` with `G <= F, R <= OPT_order`, where `OPT_order` is the smallest peak of **logical live
bytes** over all topological *orders* of an operator graph, computed with `O(n^2)` minimum cuts.

They do **not** apply here, for a structural reason: they lower-bound the best *schedule*, while our
event order is fixed by the recorded trace. For a fixed order the logical peak is exactly LB0, and
no trap bound can exceed it. The paper's Section 5.6 is useful for the opposite reason: it shows
that logical (requested-bytes) peaks behave as predicted while allocator-reported peaks do not,
because the caching allocator violates the paper's frame condition. That is the gap this project
measures. The trap bounds would become relevant for a follow-up question, "how much could a better
operator order save before and after allocator effects", which needs the operator graph and is out of
scope here.

## When is each bound tight?

| bound | tight when |
|---|---|
| LB0 | the packing has no unavoidable gaps (stack-like lifetimes, tiny items) |
| granule | LB0 is within one granule of OPT (large traces) |
| window MIP | the forced gap lives in a small neighbourhood of the peak |
