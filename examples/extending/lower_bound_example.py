"""Worked example for docs/extending.md: a new lower bound.

``lb_two_largest`` = the two largest items whose lifetimes overlap must be disjoint in address, so
``OPT >= z_a + z_b`` for any overlapping pair. It is dominated by LB0 (those two items are live
together at some time), so it is never *better*, but it shows the three steps: define the bound,
write the proof sketch, add a property test (see ``tests/test_extending_examples.py``).
"""

from __future__ import annotations

from frag_tax.bounds.instance import Instance


def lb_two_largest(inst: Instance) -> int:
    """Largest ``z_a + z_b`` over pairs with overlapping lifetimes (0 if no pair overlaps).

    Proof: overlapping items are resident at the same moment, so their address ranges are disjoint
    and the highest address is at least the sum of the two sizes.
    """
    best = 0
    items = inst.items
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            if a.overlaps(b):
                best = max(best, a.size + b.size)
    return best
