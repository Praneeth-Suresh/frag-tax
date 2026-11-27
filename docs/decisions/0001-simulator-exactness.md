# ADR-0001: How exact the simulator must be

**Status:** accepted.

## Context
Every number in the study is a replay result. An approximate simulator would make the
"fragmentation overhead" partly an artefact of the model.

## Options
1. Statistical agreement (peaks within a few percent).
2. Exact reserved bytes at every event.
3. Exact reserved/allocated/active/requested bytes **and** exact block layout (offset of every
   block inside its segment) at every event.

## Choice
Option 3. A run is trusted only if, for every event of a validation trace: (a) the sequence of
`SEGMENT_ALLOC/FREE/MAP/UNMAP` and `OOM` outputs equals the recorded one (kind, size, stream);
(b) every allocation lands at the recorded offset inside its segment; (c) at each recorded
`memory_stats()` checkpoint, reserved, allocated, active and inactive-split bytes are equal. Any
mismatch fails `ftax validate`, which prints the first event and both allocator states.

**Allowed to differ:** absolute addresses (the simulator hands out its own), the registration
counter (only its order matters; not exposed by the snapshot API), thread interleaving.
**Not allowed to differ:** everything listed above.

## Consequences
Replay results can be cited as "the allocator would reserve X". Without a GPU the claim rests on
hand-derived tests, the devlog numbers, and pre-registered predictions; the GPU runs in
[validation](../validation-on-cluster.md) turn it into a tested claim. Known ambiguities in reading
traces are documented in [the simulator page](../simulator.md).

## Revisit when
A cluster validation fails in a way the existing ambiguities do not explain, or PyTorch changes the
allocator (see ADR-0005).
