"""Markdown report generation."""

from __future__ import annotations

from pathlib import Path

from frag_tax.analysis.pipeline import TraceAnalysis
from frag_tax.units import fmt_bytes


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def render_report(analyses: list[TraceAnalysis], plots_dir: Path | None = None) -> str:
    """Render the report as a Markdown string."""
    lines = ["# Fragmentation report", ""]
    if not analyses:
        return "\n".join([*lines, "No traces."])
    lines += [
        "Lower bounds are valid for *any* allocator serving the same allocation/free sequence "
        "(see `docs/lower-bounds.md`). **Online** policies could run inside a real allocator; "
        "**offline** ones see the future and only give a feasible upper bound on OPT.",
        "",
        "## Range per trace: LB <= OPT <= best feasible packing",
        "",
    ]
    head = [
        "trace",
        "LB0 (req)",
        "LB0 (512 B)",
        "LB headline",
        "window MIP",
        "best packing",
        "PyTorch peak reserved",
        "overhead",
    ]
    rows = []
    for a in analyses:
        native = a.results.get("pytorch_native")
        r = a.rows[0] if a.rows else {}
        rows.append(
            [
                a.name,
                fmt_bytes(a.bounds.lb0_requested),
                fmt_bytes(a.bounds.lb0_rounded),
                fmt_bytes(a.bounds.headline),
                f"{fmt_bytes(a.bounds.lb_window)} ({a.bounds.window_status})"
                if a.bounds.lb_window
                else a.bounds.window_status,
                f"{fmt_bytes(a.bounds.best_found)} ({a.bounds.best_found_method})",
                fmt_bytes(native.peak_reserved) if native else "n/a",
                (
                    f"{fmt_bytes(native.peak_reserved - a.bounds.headline)} "
                    f"({100 * (native.peak_reserved - a.bounds.headline) / a.bounds.headline:.1f}%)"
                )
                if native and a.bounds.headline
                else "n/a",
            ]
        )
        _ = r
    lines += [_table(head, rows), ""]
    for kind, title in (
        (True, "Online policies"),
        (False, "Offline policies (not runnable allocators)"),
    ):
        lines += [f"## {title}", ""]
        rows2 = []
        for a in analyses:
            for r in a.rows:
                if r["online"] is kind:
                    rows2.append(
                        [
                            a.name,
                            r["policy"],
                            fmt_bytes(r["peak_reserved"]),
                            fmt_bytes(r["peak_allocated"]),
                            f"{r['overhead_pct']:.1f}%",
                            str(r["n_oom"]),
                        ]
                    )
        lines += [
            _table(
                ["trace", "policy", "peak reserved", "peak allocated", "overhead vs LB", "OOMs"],
                rows2,
            ),
            "",
        ]
    if plots_dir is not None:
        lines += ["## Plots", ""]
        lines.append("![overhead](plots/overhead_by_workload.png)")
        for a in analyses:
            lines += [
                "",
                f"### {a.name}",
                f"![timeline](plots/timeline_{a.name}.png)",
                f"![heatmap](plots/heatmap_{a.name}.png)",
            ]
    return "\n".join(lines) + "\n"


def write_report(analyses: list[TraceAnalysis], path: Path, plots_dir: Path | None = None) -> Path:
    """Write the Markdown report to ``path``."""
    path.write_text(render_report(analyses, plots_dir))
    return path
