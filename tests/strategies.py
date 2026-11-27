"""Hypothesis strategies: random allocator scripts and traces."""

from __future__ import annotations

from hypothesis import strategies as st

from frag_tax.trace.builder import TraceBuilder
from frag_tax.trace.schema import Trace
from frag_tax.units import KiB, MiB

SIZES = st.one_of(
    st.sampled_from(
        [
            1,
            100,
            511,
            512,
            513,
            64 * KiB,
            MiB - 1,
            MiB,
            MiB + 1,
            3 * MiB,
            5 * MiB,
            10 * MiB - 1,
            10 * MiB,
            11 * MiB,
            16 * MiB,
            33 * MiB,
        ]
    ),
    st.integers(1, 40 * MiB),
)
CONFS = st.sampled_from(
    [
        "",
        "expandable_segments:True",
        "max_split_size_mb:40",
        "roundup_power2_divisions:4",
        "roundup_power2_divisions:[1:2,>:8],max_split_size_mb:64",
        "expandable_segments:True,roundup_power2_divisions:4",
        "large_segment_size_mb:32",
    ]
)
CAPACITY = st.one_of(st.none(), st.sampled_from([64 * MiB, 200 * MiB, 600 * MiB]))


@st.composite
def scripts(draw: st.DrawFn, max_ops: int = 60) -> list[tuple[str, int, int]]:
    """Random op lists: ('a', size, stream), ('f', k), ('r', k) free_requested, ('c', k) completed,
    ('e',) empty_cache, where k indexes live allocations modulo their count."""
    n = draw(st.integers(1, max_ops))
    ops: list[tuple[str, int, int]] = []
    for _ in range(n):
        kind = draw(st.sampled_from("aaaaffrce"))
        if kind == "a":
            ops.append(("a", draw(SIZES), draw(st.sampled_from([0, 0, 0, 1]))))
        elif kind == "e":
            ops.append(("e", 0, 0))
        else:
            ops.append((kind, draw(st.integers(0, 10**6)), 0))
    return ops


@st.composite
def traces(draw: st.DrawFn, max_events: int = 50, max_size: int = 40 * MiB) -> Trace:
    """Random valid input traces (every free matches an earlier alloc)."""
    b = TraceBuilder(completed=draw(st.booleans()))
    live: list[str] = []
    for i in range(draw(st.integers(1, max_events))):
        pick_free = draw(st.booleans())
        if live and pick_free:
            b.free(live.pop(draw(st.integers(0, len(live) - 1))))
        else:
            b.alloc(f"x{i}", draw(st.integers(1, max_size)), draw(st.sampled_from([0, 0, 1])))
            live.append(f"x{i}")
    return b.build()
