"""Offline packers: feasible upper bounds on OPT for a DSA instance.

These see the whole instance (the future), so they are **not** runnable allocators. Every packing
returned here is checked by :func:`verify_packing`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from frag_tax.bounds.instance import Instance, Item

MAX_EXACT_ITEMS = 60_000
"""Above this many items the O(n^2) decreasing-size packers are skipped (sweep packer only)."""


class InfeasiblePackingError(ValueError):
    """Offsets that place two time-overlapping items on overlapping addresses (or are malformed)."""


@dataclass(frozen=True)
class Packing:
    """Offsets for every item of an instance and the resulting peak address."""

    offsets: tuple[int, ...]  # aligned with ``Instance.items``
    peak: int
    method: str


def verify_packing(inst: Instance, offsets: Sequence[int]) -> int:
    """Check that no two time-overlapping items overlap in address; return the peak.

    Uses a time sweep, so it is ``O(n log n + n * live)``. Raises an exception rather than using
    ``assert`` so the check also runs under ``python -O``.

    Raises:
        InfeasiblePackingError: on any conflict, a negative offset, or a wrong number of offsets.
    """
    items = inst.items
    if len(offsets) != len(items):
        raise InfeasiblePackingError(f"{len(offsets)} offsets for {len(items)} items")
    events = sorted(
        [(it.start, 1, i) for i, it in enumerate(items)] + [(it.end, 0, i) for i, it in enumerate(items)]
    )
    live: dict[int, tuple[int, int]] = {}
    peak = 0
    for _, kind, i in events:
        if kind == 0:
            live.pop(i, None)
            continue
        lo, hi = offsets[i], offsets[i] + items[i].size
        if lo < 0:
            raise InfeasiblePackingError(f"item {i} has a negative offset {lo}")
        for j, (a, b) in live.items():
            if not (hi <= a or b <= lo):
                raise InfeasiblePackingError(f"item {i} overlaps live item {j} in address space")
        live[i] = (lo, hi)
        peak = max(peak, hi)
    return peak


def _first_fit_offset(busy: list[tuple[int, int]], size: int) -> int:
    """Lowest offset >= 0 where ``size`` bytes fit between the sorted busy ranges."""
    pos = 0
    for lo, hi in busy:
        if lo - pos >= size:
            return pos
        pos = max(pos, hi)
    return pos


def _best_fit_offset(busy: list[tuple[int, int]], size: int) -> int:
    """Offset of the smallest gap (including the open end) that fits ``size``."""
    best_off, best_gap = -1, None
    pos = 0
    for lo, hi in busy:
        gap = lo - pos
        if gap >= size and (best_gap is None or gap < best_gap):
            best_off, best_gap = pos, gap
        pos = max(pos, hi)
    return best_off if best_gap is not None else pos


def pack_in_order(inst: Instance, order: Sequence[int], *, best_fit: bool = False) -> Packing:
    """Place items one by one in ``order`` at the lowest (first-fit) or tightest (best-fit) offset.

    Complexity ``O(n^2)`` with numpy-vectorised overlap tests.
    """
    items = inst.items
    n = len(items)
    start = np.array([it.start for it in items], dtype=np.int64)
    end = np.array([it.end for it in items], dtype=np.int64)
    off = np.zeros(n, dtype=np.int64)
    size = np.array([it.size for it in items], dtype=np.int64)
    placed = np.zeros(n, dtype=bool)
    fit = _best_fit_offset if best_fit else _first_fit_offset
    for i in order:
        mask = placed & (start < end[i]) & (start[i] < end)
        idx = np.nonzero(mask)[0]
        busy = sorted(zip(off[idx].tolist(), (off[idx] + size[idx]).tolist(), strict=True))
        merged: list[tuple[int, int]] = []
        for lo, hi in busy:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        off[i] = fit(merged, int(size[i]))
        placed[i] = True
    offsets = tuple(int(x) for x in off)
    peak = max((o + it.size for o, it in zip(offsets, items, strict=True)), default=0)
    return Packing(offsets, peak, "best_fit" if best_fit else "first_fit")


def pack_sweep(inst: Instance) -> Packing:
    """Time-ordered best-fit with lifetime knowledge; ``O(n * live)``, scales to large traces.

    Items are placed in start order. Among the gaps that fit, prefer the one whose lower
    neighbour is freed soonest (so holes reopen as a whole); ties go to the tightest gap.
    """
    items = inst.items
    events: list[tuple[int, int, int]] = []
    for i, it in enumerate(items):
        events.append((it.start, 1, i))
        events.append((it.end, 0, i))
    events.sort()
    live: list[tuple[int, int, int]] = []  # (lo, hi, item) sorted by lo
    offsets = [0] * len(items)
    peak = 0
    import bisect

    for _, kind, i in events:
        if kind == 0:
            for k, (_, _, j) in enumerate(live):
                if j == i:
                    del live[k]
                    break
            continue
        size = items[i].size
        best: tuple[int, int, int] | None = None
        pos = 0
        prev_end_time = -1
        for lo, hi, j in live:
            gap = lo - pos
            if gap >= size:
                key = (prev_end_time, gap, pos)
                if best is None or key < best:
                    best = key
            pos = max(pos, hi)
            prev_end_time = items[j].end
        off = best[2] if best is not None else pos
        offsets[i] = off
        bisect.insort(live, (off, off + size, i))
        peak = max(peak, off + size)
    return Packing(tuple(offsets), peak, "sweep")


ORDERS: dict[str, Callable[[Item], tuple[int, ...]]] = {
    "size_desc": lambda it: (-it.size, it.start, it.end),
    "area_desc": lambda it: (-(it.size * (it.end - it.start)), it.start),
    "duration_desc": lambda it: (-(it.end - it.start), -it.size, it.start),
    "start_asc": lambda it: (it.start, -it.size, it.end),
}


def best_packing(inst: Instance, *, max_exact_items: int = MAX_EXACT_ITEMS) -> Packing:
    """Best (lowest-peak) packing among several heuristics. Always feasible (verified).

    Heuristics: first- and best-fit in decreasing size, area and duration order and in start
    order (the classic best-fit-decreasing family used for tensor memory planning), plus the
    time-sweep packer. Falls back to the sweep packer alone for huge instances.
    """
    best = pack_sweep(inst)
    if len(inst.items) <= max_exact_items:
        idx = range(len(inst.items))
        for name, key in ORDERS.items():
            order = sorted(idx, key=lambda i: key(inst.items[i]))
            for bf in (False, True):
                p = pack_in_order(inst, order, best_fit=bf)
                if p.peak < best.peak:
                    best = Packing(p.offsets, p.peak, f"{p.method}:{name}")
    verify_packing(inst, best.offsets)
    return best
