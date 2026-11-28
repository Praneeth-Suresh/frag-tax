"""Plots. Colour-blind safe (Okabe-Ito) and readable in grayscale: every series also gets its own
line style / hatch, and heatmaps use a perceptually uniform, monotone-luminance colormap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from frag_tax.analysis.pipeline import TraceAnalysis
from frag_tax.units import GiB

OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (7, 2))]
HATCHES = ["", "//", "\\\\", "xx", "..", "++", "oo", "--"]


def _style(i: int) -> dict[str, Any]:
    return {"color": OKABE_ITO[i % 8], "linestyle": LINESTYLES[i % 8]}


def plot_timeline(a: TraceAnalysis, path: Path, policies: list[str] | None = None) -> Path:
    """Reserved memory of each policy against the lower bound over time (one trace)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = policies or list(a.results)[:6]
    for i, name in enumerate(names):
        r = a.results[name]
        ax.plot(list(r.event_index), [x / GiB for x in r.reserved], label=name, lw=1.4, **_style(i))
    if a.load_timeline:
        xs: list[int] = []
        ys: list[float] = []
        for t, load in a.load_timeline:
            xs += [t, t]
            ys += [(ys[-1] if ys else 0), load / GiB]
        ax.plot(xs, ys, color="red", lw=2.2, label="live bytes (LB0, 512 B rounded)", alpha=0.9)
    ax.axhline(a.bounds.headline / GiB, color="black", lw=1, ls="-", label="headline lower bound")
    ax.set_xlabel("event index")
    ax.set_ylabel("GiB")
    ax.set_title(f"Reserved memory vs lower bound: {a.name}")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def overhead_series(analyses: list[TraceAnalysis]) -> list[tuple[str, bool, list[float]]]:
    """One ``(label, online, overhead % per trace)`` series per policy seen in any trace.

    Online policies come first; offline ones (which see the future) follow and carry an explicit
    ``(offline)`` label so they are never read as deployable allocators. A trace that did not run a
    policy contributes ``nan`` (a gap) instead of failing.
    """
    nan = float("nan")
    online: dict[str, bool] = {}
    for a in analyses:
        for r in a.rows:
            online.setdefault(r["policy"], bool(r["online"]))
    ordered = sorted(online, key=lambda p: not online[p])  # stable: online first
    out = []
    for pol in ordered:
        ys = [next((r["overhead_pct"] for r in a.rows if r["policy"] == pol), nan) for a in analyses]
        out.append((pol if online[pol] else f"{pol} (offline)", online[pol], ys))
    return out


def plot_overhead(analyses: list[TraceAnalysis], path: Path) -> Path:
    """Fragmentation overhead (%) by trace (workload) and policy; hatches keep it grayscale-safe."""
    series = overhead_series(analyses)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(analyses) * 2), 4.5))
    width = 0.8 / max(len(series), 1)
    for pi, (label, online, ys) in enumerate(series):
        xs = [i + pi * width for i in range(len(analyses))]
        ax.bar(
            xs,
            ys,
            width,
            label=label,
            color=OKABE_ITO[pi % 8],
            hatch=HATCHES[pi % 8],
            edgecolor="black" if online else "red",
            linewidth=0.5 if online else 1.2,
        )
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(analyses))])
    ax.set_xticklabels([a.name for a in analyses], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("(peak reserved - lower bound) / lower bound  [%]")
    ax.set_title("Fragmentation overhead by workload and policy (red outline = offline)")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_frag_heatmap(a: TraceAnalysis, path: Path) -> Path:
    """External fragmentation ``1 - largest_free/free`` over time, one row per policy."""
    names = list(a.results)
    rows = [a.results[n].external_fragmentation() for n in names]
    width = min((len(r) for r in rows), default=0)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(names) + 1.8))
    if width:
        im = ax.imshow([r[:width] for r in rows], aspect="auto", cmap="cividis", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, label="external fragmentation (0 = none)")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("trace position (samples)")
    ax.set_title(f"Fragmentation heatmap: {a.name}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def make_all_plots(analyses: list[TraceAnalysis], out_dir: Path) -> list[Path]:
    """Write all plots into ``out_dir/plots`` and return their paths."""
    pdir = out_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    paths = [plot_overhead(analyses, pdir / "overhead_by_workload.png")]
    for a in analyses:
        paths.append(plot_timeline(a, pdir / f"timeline_{a.name}.png"))
        paths.append(plot_frag_heatmap(a, pdir / f"heatmap_{a.name}.png"))
    return paths
