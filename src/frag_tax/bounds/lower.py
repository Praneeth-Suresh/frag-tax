"""Lower bounds on the memory any allocator needs for an instance.

All bounds are proved in ``docs/lower-bounds.md``. In short: LB0 is the peak of the sum of live
sizes. The granularity bound rounds it up to the driver's allocation granule. The window bound
(``lb_window``) solves the exact DSA integer program on a sub-instance; a sub-instance can only
need less memory than the full one, so its optimum, or any dual bound of its MIP, is a valid lower
bound for the full instance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from frag_tax.bounds.instance import Instance, Item

log = logging.getLogger(__name__)


def load_profile(inst: Instance) -> list[tuple[int, int]]:
    """Step function of live bytes: ``(time, load_from_this_time_on)`` at every change."""
    deltas: dict[int, int] = {}
    for it in inst.items:
        deltas[it.start] = deltas.get(it.start, 0) + it.size
        deltas[it.end] = deltas.get(it.end, 0) - it.size
    load = 0
    out = []
    for t in sorted(deltas):
        load += deltas[t]
        out.append((t, load))
    return out


def lb0(inst: Instance) -> int:
    """LB0: peak of the sum of live item sizes (max-load bound).

    Proof: at the peak moment all live items are simultaneously resident and pairwise disjoint in
    the address space, so the highest address used is at least their total size.
    """
    return max((load for _, load in load_profile(inst)), default=0)


def peak_time(inst: Instance) -> int:
    """Earliest time at which the load equals LB0."""
    best, at = -1, 0
    for t, load in load_profile(inst):
        if load > best:
            best, at = load, t
    return at


def lb_granule(value: int, granule: int) -> int:
    """Round a bound up to a multiple of the driver's allocation ``granule``.

    Valid for any allocator that obtains device memory through ``cudaMalloc``/``cuMemCreate``,
    which hand out whole granules (2 MiB on current NVIDIA GPUs): reserved bytes are a multiple of
    the granule and at least ``value``.
    """
    return -(-value // granule) * granule


@dataclass(frozen=True)
class WindowBound:
    """Result of :func:`lb_window`."""

    bound: int
    n_items: int
    status: str  # "optimal", "time_limit", "skipped"
    upper: int  # best feasible packing found for the window


def window_items(inst: Instance, max_items: int, at: int | None = None) -> list[Item]:
    """Pick up to ``max_items`` items around the peak time: all items live at the peak first."""
    t = peak_time(inst) if at is None else at
    items = inst.items
    live_idx = [i for i, it in enumerate(items) if it.start <= t < it.end]
    live_idx.sort(key=lambda i: -items[i].size)
    if len(live_idx) >= max_items:
        return [items[i] for i in live_idx[:max_items]]
    chosen = list(live_idx)
    members = set(chosen)
    while len(chosen) < max_items:
        # grow the window breadth-first along the "lifetimes overlap" graph, most constraining first
        cand = [
            i for i, it in enumerate(items)
            if i not in members and any(it.overlaps(items[j]) for j in chosen)
        ]
        if not cand:
            break
        cand.sort(key=lambda i: -(items[i].size * (items[i].end - items[i].start)))
        for i in cand[: max_items - len(chosen)]:
            chosen.append(i)
            members.add(i)
    return [items[i] for i in chosen]


def lb_window(
    inst: Instance, *, max_items: int = 24, time_limit: float = 10.0, at: int | None = None
) -> WindowBound:
    """Dual bound of the exact DSA MIP on a window of items (needs ``scipy``).

    Soundness: restricting an optimal packing of the full instance to the chosen items gives a
    feasible packing of the sub-instance, so ``OPT(sub) <= OPT(full)``. A MIP's dual bound is a
    lower bound of ``OPT(sub)``, hence of ``OPT(full)``. Because the live-at-peak items are always
    included, the result is never below LB0 of the peak.
    """
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix
    except ImportError as e:  # pragma: no cover - exercised only without the solver extra
        raise RuntimeError("lb_window needs the 'solver' extra: pip install frag-tax[solver]") from e
    from frag_tax.bounds.packing import best_packing

    items = window_items(inst, max_items, at)
    n = len(items)
    sub = Instance(tuple(items), inst.horizon)
    base = lb0(sub)
    if n < 2:
        return WindowBound(base, n, "skipped", base)
    upper = best_packing(sub).peak
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if items[i].overlaps(items[j])]
    if not pairs:
        return WindowBound(base, n, "optimal", upper)
    big = upper
    nv = n + 1 + len(pairs)  # offsets, M, y
    m_idx = n
    c = np.zeros(nv)
    c[m_idx] = 1.0
    a = lil_matrix((n + 2 * len(pairs), nv))
    lo = np.full(n + 2 * len(pairs), -np.inf)
    hi = np.zeros(n + 2 * len(pairs))
    for i, it in enumerate(items):  # o_i + s_i - M <= 0
        a[i, i] = 1
        a[i, m_idx] = -1
        hi[i] = -it.size
    for k, (i, j) in enumerate(pairs):
        y = n + 1 + k
        r = n + 2 * k
        # y=1: i below j:  o_i + s_i <= o_j + big(1-y)  ->  o_i - o_j + big*y <= big - s_i
        a[r, i], a[r, j], a[r, y] = 1, -1, big
        hi[r] = big - items[i].size
        # y=0: j below i:  o_j + s_j <= o_i + big*y  ->  o_j - o_i - big*y <= -s_j
        a[r + 1, j], a[r + 1, i], a[r + 1, y] = 1, -1, -big
        hi[r + 1] = -items[j].size
    integrality = np.zeros(nv)
    integrality[n + 1 :] = 1
    lb_vec = np.zeros(nv)
    ub_vec = np.full(nv, float(big))
    ub_vec[n + 1 :] = 1
    lb_vec[m_idx] = float(base)
    res = milp(
        c,
        constraints=LinearConstraint(a.tocsr(), lo, hi),
        integrality=integrality,
        bounds=Bounds(lb_vec, ub_vec),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    dual = getattr(res, "mip_dual_bound", None)
    if res.status == 0 and res.x is not None:
        value = int(round(res.fun))
        return WindowBound(max(base, value), n, "optimal", upper)
    if dual is None or dual != dual:  # NaN
        return WindowBound(base, n, "time_limit", upper)
    return WindowBound(max(base, int(dual + 1e-6 - 1e-9) if dual > base else base), n, "time_limit", upper)
