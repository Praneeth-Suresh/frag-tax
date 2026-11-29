"""Lower bounds and the best feasible packing for one trace, bundled for the result tables.

The headline bound is ``max(granule(LB0 on 512 B-rounded sizes), granule(window MIP bound))``
(ADR-0002). It is valid for any allocator that obtains memory in driver granules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from frag_tax.bounds.instance import Instance
from frag_tax.bounds.lower import lb0, lb_granule, lb_window
from frag_tax.bounds.packing import best_packing
from frag_tax.trace.schema import Trace
from frag_tax.units import MiB

log = logging.getLogger(__name__)

GRANULE = 2 * MiB
MIN_BLOCK = 512


def round512(s: int) -> int:
    """Round up to the 512 B unit that no CUDA allocator can serve a smaller block than."""
    return -(-max(s, 1) // MIN_BLOCK) * MIN_BLOCK


@dataclass
class BoundSet:
    """Lower bounds and the best feasible packing for one trace (all in bytes)."""

    lb0_requested: int
    lb0_rounded: int
    lb_granule: int
    lb_window: int | None
    window_status: str
    best_found: int
    best_found_method: str
    headline: int
    n_items: int

    def as_dict(self) -> dict[str, Any]:
        """Flat dict for table rows."""
        return {
            "lb0_requested": self.lb0_requested,
            "lb0_512": self.lb0_rounded,
            "lb_granule": self.lb_granule,
            "lb_window": self.lb_window,
            "window_status": self.window_status,
            "best_found": self.best_found,
            "best_found_method": self.best_found_method,
            "lb_headline": self.headline,
            "n_items": self.n_items,
        }


def compute_bounds(trace: Trace, *, use_solver: bool = True, window_items: int = 24) -> BoundSet:
    """LB0 (requested and 512 B rounded), the granule bound, the MIP window bound and best packing.

    The headline bound is ``max(granule(LB0_512), window)``; see ADR-0002 for why LB0 on 512 B
    rounded sizes is the fair base (no real allocator can serve a request in fewer bytes).
    ``best_found`` packs the lifetimes that end when the free *completes*, so it is feasible for an
    allocator bound by the same stream events.
    """
    inst_req = Instance.from_trace(trace)
    inst = Instance.from_trace(trace, round512)
    l_req = lb0(inst_req)
    l512 = lb0(inst)
    lg = lb_granule(l512, GRANULE)
    win: int | None = None
    status = "not_run"
    if use_solver and inst.items:
        try:
            wb = lb_window(inst, max_items=window_items)
            win, status = wb.bound, wb.status
        except RuntimeError as e:
            log.warning("window bound skipped: %s", e)
            status = "no_solver"
    # The bounds above use the earliest possible reuse (FREE_REQUESTED). A packing that an allocator
    # could follow must keep a block until its stream events completed (FREE_COMPLETED), so the
    # feasible side uses completed lifetimes: LB <= OPT(requested) <= OPT(completed) <= best_found.
    pk = best_packing(Instance.from_trace(trace, round512, free_at="completed"))
    headline = max(lg, lb_granule(win, GRANULE) if win else 0)
    return BoundSet(
        l_req,
        l512,
        lg,
        win,
        status,
        lb_granule(pk.peak, GRANULE),
        pk.method,
        headline,
        len(inst.items),
    )
