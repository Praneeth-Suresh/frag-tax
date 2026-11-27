"""Micro-benchmark cases: deterministic ``torch.empty`` / ``del`` sequences, one allocator behaviour each.

A case is plain data, so the *same* definition drives (a) the simulator that writes the committed
predictions and (b) the GPU runner that checks them on a real device. Sizes are bytes of a uint8
tensor. Ops:

* ``{"op": "alloc", "id": "a", "size": N, "stream": 0}``
* ``{"op": "free", "id": "a"}``  (``del``; a block with a recorded stream use stays pending)
* ``{"op": "record_stream", "id": "a", "stream": 1}``
* ``{"op": "sync"}``  (``torch.cuda.synchronize()``: pending events complete at the next ``alloc``)
* ``{"op": "empty_cache"}``

Cases that depend on the device capacity (OOM, garbage collection) are deliberately absent; they
need ``per_process_memory_fraction`` and a per-GPU prediction and are listed as future work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from frag_tax.units import KiB, MiB

Op = dict[str, Any]


@dataclass(frozen=True)
class Case:
    """One micro-benchmark."""

    name: str
    doc: str
    conf: str = ""
    ops: tuple[Op, ...] = field(default_factory=tuple)


def A(i: str, size: int, stream: int = 0) -> Op:
    """Allocation op."""
    return {"op": "alloc", "id": i, "size": size, "stream": stream}


def F(i: str) -> Op:
    """Free op."""
    return {"op": "free", "id": i}


EMPTY: Op = {"op": "empty_cache"}
SYNC: Op = {"op": "sync"}


def _seq(prefix: str, n: int, size: int) -> list[Op]:
    return [A(f"{prefix}{i}", size) for i in range(n)]


def _frees(prefix: str, n: int) -> list[Op]:
    return [F(f"{prefix}{i}") for i in range(n)]


CASES: tuple[Case, ...] = (
    Case(
        "small_rounding",
        "100 B rounds to 512 B; 2 MiB small segment; split/no-split at 1 MiB",
        ops=(A("a", 100), A("b", 1 * MiB), A("c", 1 * MiB), F("a"), F("b"), F("c"), EMPTY),
    ),
    Case(
        "large_segment_sizes",
        "1 MiB+1 uses a 20 MiB segment, 10 MiB rounds to 2 MiB, 11 MiB -> 12 MiB",
        ops=(
            A("a", 1 * MiB + 1),
            A("b", 10 * MiB),
            A("c", 11 * MiB),
            F("c"),
            EMPTY,
            F("a"),
            F("b"),
            EMPTY,
        ),
    ),
    Case(
        "best_fit_holes",
        "smallest sufficient hole wins; 1 MiB remainder is not split",
        ops=(
            A("x1", 3 * MiB),
            A("x2", 4 * MiB),
            A("x3", 3 * MiB),
            A("x4", 6 * MiB),
            A("x5", 4 * MiB),
            F("x2"),
            F("x4"),
            A("y", 5 * MiB),
            A("z", 4 * MiB),
            A("w", 2 * MiB),
        ),
    ),
    Case(
        "coalescing",
        "free neighbours merge; free blocks between live blocks do not",
        ops=(A("a", 5 * MiB), A("b", 5 * MiB), A("c", 5 * MiB), F("b"), F("c"), F("a"), EMPTY),
    ),
    Case(
        "streams_do_not_share",
        "a freed block is reusable only on its own stream",
        ops=(A("a", 2 * MiB, 0), F("a"), A("b", 2 * MiB, 1), A("c", 2 * MiB, 0)),
    ),
    Case(
        "devlog_small_then_large",
        "devlog: 8x16 MiB then 4x32 MiB -> 256 MiB (no expandable)",
        conf="expandable_segments:False",
        ops=(*_seq("s", 8, 16 * MiB), *_frees("s", 8), *_seq("l", 4, 32 * MiB), *_frees("l", 4)),
    ),
    Case(
        "devlog_large_then_small",
        "devlog: 4x32 MiB then 8x16 MiB -> 128 MiB (no expandable)",
        conf="expandable_segments:False",
        ops=(*_seq("l", 4, 32 * MiB), *_frees("l", 4), *_seq("s", 8, 16 * MiB), *_frees("s", 8)),
    ),
    Case(
        "devlog_expandable_16mib",
        "devlog: 8x16 MiB under expandable segments maps 140 MiB",
        conf="expandable_segments:True",
        ops=(*_seq("s", 8, 16 * MiB), *_frees("s", 8), *_seq("l", 4, 32 * MiB), *_frees("l", 4)),
    ),
    Case(
        "devlog_expandable_pinned",
        "devlog: live blocks pin splits even with expandable segments",
        conf="expandable_segments:True",
        ops=(
            *_seq("t", 4, 16 * MiB),
            F("t0"),
            F("t2"),
            A("big", 32 * MiB),
            F("big"),
            F("t1"),
            F("t3"),
            A("big2", 32 * MiB),
            F("big2"),
        ),
    ),
    Case(
        "one_mib_loophole",
        "2 MiB then 0.5 MiB lands in another pool: 22 MiB with expandable segments",
        conf="expandable_segments:True",
        ops=(A("a", 2 * MiB), F("a"), A("b", MiB // 2), F("b")),
    ),
    Case(
        "expandable_empty_cache",
        "empty_cache unmaps only wholly free 20 MiB pages",
        conf="expandable_segments:True",
        ops=(*_seq("s", 8, 16 * MiB), *_frees("s", 4), EMPTY, *_frees("s", 8)[4:], EMPTY),
    ),
    Case(
        "max_split_oversize",
        "blocks >= max_split_size_mb are never split",
        conf="max_split_size_mb:40",
        ops=(A("a", 50 * MiB), F("a"), A("b", 10 * MiB), A("c", 45 * MiB), F("c"), F("b"), EMPTY),
    ),
    Case(
        "roundup_power2_scalar",
        "roundup_power2_divisions:4 rounds 3 MiB+1 to 3.5 MiB",
        conf="roundup_power2_divisions:4",
        ops=(A("a", 3 * MiB + 1), A("b", 3000), F("a"), F("b")),
    ),
    Case(
        "roundup_power2_list",
        "list form: 8 divisions above 1 MiB",
        conf="roundup_power2_divisions:[1:2,>:8]",
        ops=(A("a", 3 * MiB + 1), F("a")),
    ),
    Case(
        "large_segment_size_mb",
        "large_segment_size_mb:32 changes the 1-10 MiB segment size",
        conf="large_segment_size_mb:32",
        ops=(A("a", 2 * MiB), F("a")),
    ),
    Case(
        "delayed_free_record_stream",
        "record_stream keeps a block pending until the next malloc after a sync",
        ops=(
            A("a", 3 * MiB),
            A("b", 3 * MiB),
            {"op": "record_stream", "id": "a", "stream": 1},
            F("a"),
            F("b"),
            A("c", 2 * MiB),
            SYNC,
            A("d", 2 * MiB),
            F("c"),
            F("d"),
        ),
    ),
    Case(
        "small_many",
        "512 B..1 MiB sweep inside the small pool",
        ops=tuple(A(f"s{i}", 512 * (2**i)) for i in range(12))
        + tuple(F(f"s{i}") for i in range(12))
        + (EMPTY,),
    ),
    Case(
        "kib_sizes",
        "sizes just around 1 MiB boundaries",
        ops=(
            A("a", 1024 * KiB),
            A("b", 1024 * KiB + 1),
            A("c", 1023 * KiB),
            F("a"),
            F("b"),
            F("c"),
        ),
    ),
)


def by_name(name: str) -> Case:
    """Look a case up by name."""
    for c in CASES:
        if c.name == name:
            return c
    raise KeyError(name)
