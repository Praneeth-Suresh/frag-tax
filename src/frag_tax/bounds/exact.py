"""Exact OPT for tiny instances by branch and bound (used only in tests and sanity checks).

Normal form: some optimal packing places every item at offset 0 or directly on top of another
item (``offset = offset_j + size_j``) it overlaps in time, because pushing an item down until it
touches the floor or an overlapping item never increases the peak. Items are placed in increasing
offset order, so we branch over *which* item comes next and over those candidate offsets.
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
    offs: dict[int, int] = {}
    todo = set(range(n))

    def rec(peak: int) -> None:
        nonlocal best
        if peak >= best:
            return
        if not todo:
            best = peak
            return
        # branch over WHICH item to place next: placing items in increasing-offset order is what
        # makes "offset 0 or on top of a placed overlapping item" a complete candidate set
        for i in sorted(todo, key=lambda k: -items[k].size):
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
                todo.discard(i)
                rec(max(peak, o + it.size))
                todo.add(i)
                del offs[i]
                if best == floor:
                    return

    rec(0)
    return best
