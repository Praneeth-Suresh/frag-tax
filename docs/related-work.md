# Related work and how this project differs

| work | what it does | what it does not do |
|---|---|---|
| **xMem** (Stone-ResearchLife/xMem, Middleware '25, MIT) | CPU-only profiling of a training step plus a "two-layer" allocator simulator to **predict peak GPU memory** before scheduling | does not measure the gap between what the allocator *reserves* and what an optimal allocator could achieve; no lower bounds; no alternative policies |
| **VeritasEst** (Shi and Elkhatib, arXiv 2504.03887) | entirely CPU-based dynamic analysis predicting peak memory of DL training; reported to include (not verified here) a Python simulation of the caching allocator (best fit with coalescing) | same: an *estimator* of one number, validated against measured peaks; it does not bound fragmentation or compare policies (we read its abstract, not its code) |
| **Fomin et al.** (arXiv 2610.23328) | certifies optimal operator *orders* with trap lower bounds and shows (Section 5.6) that the caching allocator breaks the frame condition, so allocator-reported peaks are not predicted by logical peaks | bounds the best *schedule*, not the best *address assignment* for a fixed order ([why not applicable](lower-bounds.md)); no allocator replay |
| **TelaMalloc** (Maas et al., ASPLOS '23), **MODeL** (Steiner et al.) | offline memory planners for tensor lifetimes (solver-guided heuristics, ILP) | plan memory for a *compiled* graph; they are the right tools for the `offline_packer` upper bound, not measurements of an existing allocator |
| **PyTorch devlog** (Yang, June 2026) | explains when the caching allocator fragments with three small examples | qualitative; this project reproduces its numbers exactly and measures real workloads |

## This project

1. **Replays real allocation histories** (including the allocator's initial state, stream events and
   OOMs) through a byte-exact model of the pinned allocator instead of estimating a peak.
2. **Reports a range, not a point:** `LB <= OPT <= best feasible packing <= PyTorch reserved`, with
   proofs for the lower bounds, so "how much memory is lost" has an honest answer and an error bar.
3. **Compares alternative policies** on the same replay engine and keeps online and offline
   separate, which says how much of the loss a deployable allocator could recover.
4. **Treats validation as the product**: citations checked against source, known-answer traces,
   pre-registered GPU predictions, `ftax validate` on every real trace.

Estimators answer "will this job fit?". This project answers "how much of what the allocator holds
is avoidable, and by what design?".
