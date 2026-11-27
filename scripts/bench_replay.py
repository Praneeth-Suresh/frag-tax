"""Measure replay throughput (events/second) of the native simulator on a large synthetic trace.

Usage: ``python scripts/bench_replay.py [n_events]``
"""

from __future__ import annotations

import random
import sys
import time

from frag_tax.sim.engine import ReplayOptions, replay
from frag_tax.sim.native import NativeAllocator
from frag_tax.trace.builder import TraceBuilder
from frag_tax.units import KiB, MiB


def make_trace(n_allocs: int, seed: int = 0):  # type: ignore[no-untyped-def]
    """Training-like churn: mixed sizes, ~64 live tensors, LIFO-ish frees."""
    rng = random.Random(seed)
    b = TraceBuilder()
    live: list[str] = []
    for i in range(n_allocs):
        if len(live) > 64 or (live and rng.random() < 0.45):
            b.free(live.pop(rng.randrange(max(0, len(live) - 16), len(live))))
        name = f"t{i}"
        b.alloc(
            name, rng.choice([300, 64 * KiB, 900 * KiB, 2 * MiB, 7 * MiB, 24 * MiB]) + rng.randint(0, 4096)
        )
        live.append(name)
    return b.build()


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 250_000
    tr = make_trace(n)
    for conf in ("", "expandable_segments:True"):
        t0 = time.perf_counter()
        res = replay(tr, NativeAllocator(conf), ReplayOptions(frag_samples=100, timeline=True))
        dt = time.perf_counter() - t0
        sys.stdout.write(
            f"{conf or 'default':28} {len(tr.events):>9} events {dt:7.1f} s "
            f"{len(tr.events) / dt:9.0f} events/s  peak {res.peak_reserved / MiB:9.0f} MiB\n"
        )


if __name__ == "__main__":
    main()
