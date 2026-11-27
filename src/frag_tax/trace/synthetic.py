"""Seeded synthetic traces shaped like the four workloads (no GPU needed).

They are *input-only* traces (``ALLOC``/``FREE``); ``ftax synth --recorded`` turns them into
recorded-style traces with allocator events via the native simulator. They exist for the
quickstart, tests and benchmarks, never as evidence about real GPUs.
"""

from __future__ import annotations

import random
from typing import Literal

from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Trace
from frag_tax.units import KiB, MiB

Kind = Literal["training", "inference", "lora", "fsdp"]
KINDS: tuple[Kind, ...] = ("training", "inference", "lora", "fsdp")


def training_like(*, layers: int = 12, iters: int = 20, seed: int = 0, jitter: bool = True) -> Trace:
    """Persistent params/optimizer state, per-step activations freed in reverse, gradient buffers."""
    rng = random.Random(seed)
    b = TraceBuilder()
    for i in range(layers):
        b.alloc(f"w{i}", 24 * MiB + 4096 * i)
        b.alloc(f"m{i}", 24 * MiB + 4096 * i)
    for it in range(iters):
        scale = rng.choice([1.0, 1.0, 0.75, 1.25]) if jitter else 1.0
        acts = []
        for i in range(layers):
            for j, sz in enumerate((6 * MiB, 18 * MiB, 3 * MiB + 100, 700 * KiB)):
                name = f"a{it}_{i}_{j}"
                b.alloc(name, int(sz * scale))
                acts.append(name)
            tmp = f"t{it}_{i}"
            b.alloc(tmp, int(9 * MiB * scale))
            b.free(tmp)
        for i in reversed(range(layers)):
            g = f"g{it}_{i}"
            b.alloc(g, 24 * MiB + 4096 * i)
            for _ in range(4):
                b.free(acts.pop())
            b.free(g)
    return _tag(b.build(), "training", seed)


def inference_like(*, requests: int = 200, seed: int = 0) -> Trace:
    """Growing KV caches: each decode step reallocates a slightly larger buffer."""
    rng = random.Random(seed)
    b = TraceBuilder()
    b.alloc("weights", 900 * MiB)
    live: list[tuple[str, int]] = []
    for r in range(requests):
        plen = int(min(4096, max(16, rng.lognormvariate(5.0, 1.0))))
        kv = plen * 48 * KiB
        b.alloc(f"kv{r}_0", kv)
        cur = f"kv{r}_0"
        for s in range(1, 1 + rng.randint(4, 24)):
            kv = int(kv * 1.04) + 512
            b.alloc(f"kv{r}_{s}", kv)
            b.free(cur)
            cur = f"kv{r}_{s}"
            tmp = f"logit{r}_{s}"
            b.alloc(tmp, rng.randint(1, 64) * 32 * KiB)
            b.free(tmp)
        live.append((cur, r))
        if len(live) > 6:
            old, _ = live.pop(rng.randrange(len(live)))
            b.free(old)
    for name, _ in live:
        b.free(name)
    return _tag(b.build(), "inference", seed)


def lora_like(*, rounds: int = 60, seed: int = 0) -> Trace:
    """A frozen base model plus adapters of different ranks loaded and dropped in random order."""
    rng = random.Random(seed)
    b = TraceBuilder()
    b.alloc("base", 1200 * MiB)
    resident: list[str] = []
    for r in range(rounds):
        rank = rng.choice([8, 16, 32, 64, 128])
        parts = []
        for layer in range(24):
            n = f"ad{r}_{layer}"
            b.alloc(n, rank * 2 * 896 * 2 * 2 + 512 * layer)
            parts.append(n)
        act = f"act{r}"
        b.alloc(act, rng.randint(2, 40) * MiB)
        b.free(act)
        if len(resident) >= 2 and rng.random() < 0.7:
            for p in resident[: len(resident)]:
                b.free(p)
            resident = []
        resident += parts
    for p in resident:
        b.free(p)
    return _tag(b.build(), "lora", seed)


def fsdp_like(*, layers: int = 16, iters: int = 12, seed: int = 0) -> Trace:
    """All-gather buffers per layer on stream 0; reduce-scatter buffers on stream 1 with a delayed
    free (``record_stream``): ``FREE_REQUESTED`` now, ``FREE_COMPLETED`` a few events later."""
    rng = random.Random(seed)
    b = TraceBuilder()
    for i in range(layers):
        b.alloc(f"shard{i}", 12 * MiB)
        b.alloc(f"opt{i}", 24 * MiB)
    for it in range(iters):
        for i in range(layers):
            b.alloc(f"ag{it}_{i}", 96 * MiB + 1024 * (i % 3))
            b.alloc(f"act{it}_{i}", 20 * MiB + rng.randint(0, 3) * 2048)
            b.free(f"ag{it}_{i}")
        pending: list[str] = []
        for i in reversed(range(layers)):
            b.alloc(f"ag2{it}_{i}", 96 * MiB + 1024 * (i % 3))
            b.alloc(f"rs{it}_{i}", 96 * MiB, stream=1)
            b.free(f"ag2{it}_{i}")
            b.free(f"act{it}_{i}")
            b.free_requested(f"rs{it}_{i}")
            pending.append(f"rs{it}_{i}")
            if len(pending) > 2:
                b.free_completed(pending.pop(0))
        for n in pending:
            b.free_completed(n)
    return _tag(b.build(), "fsdp", seed)


def _tag(trace: Trace, kind: str, seed: int) -> Trace:
    trace.meta.update({"workload": f"synthetic_{kind}", "synthetic": True, "seed": seed})
    return trace


def make(kind: Kind, seed: int = 0) -> Trace:
    """Build one synthetic trace by name."""
    if kind == "training":
        return training_like(seed=seed)
    if kind == "inference":
        return inference_like(seed=seed)
    if kind == "lora":
        return lora_like(seed=seed)
    if kind == "fsdp":
        return fsdp_like(seed=seed)
    raise ValueError(f"unknown synthetic kind {kind!r}; choose from {KINDS}")
