"""Traces -> replay across policies -> tidy result tables.

One call, :func:`analyze_trace`, produces the rows used by the plots and the Markdown report.
Everything is deterministic given the trace and the policy list.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import frag_tax.sim.policies  # noqa: F401  (registers the alternative policies)
from frag_tax.bounds.instance import Instance
from frag_tax.bounds.lower import lb0, lb_granule, lb_window, load_profile
from frag_tax.bounds.packing import best_packing
from frag_tax.sim.config import DeviceModel
from frag_tax.sim.engine import ReplayOptions, ReplayResult, replay
from frag_tax.sim.policy import create_policy
from frag_tax.trace.io import read_trace
from frag_tax.trace.schema import Trace
from frag_tax.units import MiB

log = logging.getLogger(__name__)

DEFAULT_POLICIES = (
    "pytorch_native",
    "pytorch_native@expandable_segments:True",
    "pytorch_native@max_split_size_mb:128",
    "pytorch_native@roundup_power2_divisions:4",
    "bestfit_global",
    "size_classes",
    "buddy",
    "learned",
    "offline_packer",
)
GRANULE = 2 * MiB
MIN_BLOCK = 512


def _round512(s: int) -> int:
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
    """
    inst_req = Instance.from_trace(trace)
    inst = Instance.from_trace(trace, _round512)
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
    pk = best_packing(inst)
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


@dataclass
class TraceAnalysis:
    """Everything computed for one trace."""

    name: str
    meta: dict[str, Any]
    bounds: BoundSet
    results: dict[str, ReplayResult]
    load_timeline: list[tuple[int, int]] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)


def analyze_trace(
    trace: Trace,
    name: str,
    policies: tuple[str, ...] | list[str] = DEFAULT_POLICIES,
    *,
    device: DeviceModel | None = None,
    use_solver: bool = True,
    private_pools: str = "skip",
    frag_samples: int = 200,
) -> TraceAnalysis:
    """Replay ``trace`` through every policy and compute the bounds."""
    bounds = compute_bounds(trace, use_solver=use_solver)
    results: dict[str, ReplayResult] = {}
    rows: list[dict[str, Any]] = []
    meta = trace.meta
    for spec in policies:
        t0 = time.perf_counter()
        pol = create_policy(spec, device=device) if device else create_policy(spec)
        res = replay(
            trace,
            pol,
            ReplayOptions(
                private_pools=private_pools,
                frag_samples=frag_samples,
                on_oom="skip" if device and device.capacity_bytes else "stop",
            ),
        )
        results[spec] = res
        overhead = res.peak_reserved - bounds.headline
        row = {
            "trace": name,
            "workload": meta.get("workload", "unknown"),
            "rank": meta.get("rank", 0),
            "alloc_conf": meta.get("alloc_conf", ""),
            "policy": spec,
            "online": res.online,
            "peak_reserved": res.peak_reserved,
            "peak_allocated": res.peak_allocated,
            "peak_requested": res.peak_requested,
            "overhead_bytes": overhead,
            "overhead_pct": 100.0 * overhead / bounds.headline if bounds.headline else 0.0,
            "n_oom": res.n_oom,
            "first_oom_event": res.first_oom_index,
            "capacity_bytes": device.capacity_bytes if device else None,
            "n_events": res.n_events,
            "replay_seconds": round(time.perf_counter() - t0, 3),
            "policy_stats": json.dumps(res.policy_stats, sort_keys=True, default=str),
            **bounds.as_dict(),
        }
        rows.append(row)
    inst = Instance.from_trace(trace, _round512)
    return TraceAnalysis(name, meta, bounds, results, load_profile(inst), rows)


def collect_traces(paths: list[Path]) -> list[Path]:
    """Expand directories: a trace dir has ``meta.json``; otherwise search below it."""
    out: list[Path] = []
    for p in paths:
        if (p / "meta.json").exists():
            out.append(p)
        else:
            out.extend(
                sorted(q.parent for q in p.rglob("meta.json") if (q.parent / "events.parquet").exists())
            )
    return out


def run_pipeline(
    trace_dirs: list[Path],
    out_dir: Path,
    policies: tuple[str, ...] | list[str] = DEFAULT_POLICIES,
    *,
    device: DeviceModel | None = None,
    use_solver: bool = True,
    make_plots: bool = True,
) -> list[TraceAnalysis]:
    """Analyze many traces and write ``results.csv``, ``results.parquet``, plots and ``report.md``."""
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    from frag_tax.analysis.report import write_report

    out_dir.mkdir(parents=True, exist_ok=True)
    analyses = []
    for d in collect_traces(trace_dirs):
        log.info("analyzing %s", d)
        analyses.append(analyze_trace(read_trace(d), d.name, policies, device=device, use_solver=use_solver))
    rows = [r for a in analyses for r in a.rows]
    if rows:
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, out_dir / "results.parquet")
        pacsv.write_csv(table, out_dir / "results.csv")
    if make_plots and analyses:
        from frag_tax.analysis.plots import make_all_plots

        make_all_plots(analyses, out_dir)
    write_report(analyses, out_dir / "report.md", plots_dir=out_dir if make_plots else None)
    return analyses
