"""Exact OPT for tiny instances by branch and bound (used only in tests and sanity checks).

Normal form: some optimal packing places every item at offset 0 or directly on top of another
item (``offset = offset_j + size_j``) it overlaps in time, because pushing an item down until it
touches the floor or an overlapping item never increases the peak. We branch over items in a fixed
order and over those candidate offsets.
"""

from __future__ import annotations

from frag_tax.bounds.instance import Instance


def exact_opt(inst: Instance, *, max_items: int = 9) -> int:
    """Smallest peak address over all feasible packings.

    Raises:
        ValueError: if the instance has more than ``max_items`` items (the search is exponential).
    """
    items = inst.items
    n = len(items)
    if n > max_items:
        raise ValueError(f"exact_opt is limited to {max_items} items, got {n}")
    if n == 0:
        return 0
    from frag_tax.bounds.lower import lb0
    from frag_tax.bounds.packing import best_packing

    best = best_packing(inst).peak
    floor = lb0(inst)
    order = sorted(range(n), key=lambda i: -items[i].size)
    offs: dict[int, int] = {}

    def rec(k: int, peak: int) -> None:
        nonlocal best
        if peak >= best:
            return
        if k == n:
            best = peak
            return
        i = order[k]
        it = items[i]
        cands = {0}
        for j, o in offs.items():
            if items[j].overlaps(it):
                cands.add(o + items[j].size)
        for o in sorted(cands):
            if o + it.size >= best:
                break
            if any(
                items[j].overlaps(it) and not (o + it.size <= oj or oj + items[j].size <= o)
                for j, oj in offs.items()
            ):
                continue
            offs[i] = o
            rec(k + 1, max(peak, o + it.size))
            del offs[i]
            if best == floor:
                return

    rec(0, 0)
    return best
