"""Did the traces arrive intact? Files, checksums and schema of every ``.ftrace`` directory.

Used by ``ftax verify-traces`` after copying results from the cluster (``rsync``), and before any
analysis: a truncated Parquet file or a half-copied directory must be caught here, not in the middle
of a replay. Pure Python (pyarrow only), no torch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frag_tax.trace.io import CHECKSUM_FILE, TRACE_FILES, read_trace, verify_checksums


@dataclass
class TraceReport:
    """Result for one trace directory."""

    path: Path
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_events: int | None = None
    checksums: str = "none"  #: ``ok`` | ``bad`` | ``none`` (the directory has no SHA256SUMS)

    @property
    def ok(self) -> bool:
        """No problem found (warnings do not count)."""
        return not self.problems


def find_traces(root: str | Path) -> list[Path]:
    """Every trace directory at or below ``root`` (directories named ``*.ftrace``), sorted."""
    r = Path(root)
    if r.name.endswith(".ftrace") and r.is_dir():
        return [r]
    return sorted(p for p in r.rglob("*.ftrace") if p.is_dir())


def verify_trace(path: str | Path, *, require_checksums: bool = False) -> TraceReport:
    """Check one trace directory: all files present, checksums match, the schema loads and validates."""
    p = Path(path)
    rep = TraceReport(p)
    missing = [n for n in TRACE_FILES if not (p / n).is_file()]
    rep.problems += [f"{n} is missing" for n in missing]
    sums = verify_checksums(p)
    if sums is None:
        rep.checksums = "none"
        msg = f"no {CHECKSUM_FILE}: transfer integrity cannot be checked"
        (rep.problems if require_checksums else rep.warnings).append(msg)
    elif sums:
        rep.checksums = "bad"
        rep.problems += sums
    else:
        rep.checksums = "ok"
    if missing:
        return rep  # nothing to load
    try:
        trace = read_trace(p)  # schema version, column types and the validity rules of validate_trace
    except Exception as e:  # a corrupt file can raise anything from pyarrow, json or the validator
        rep.problems.append(f"does not load: {type(e).__name__}: {e}")
        return rep
    rep.n_events = len(trace.events)
    if not trace.events:
        rep.warnings.append("the trace has no events")
    return rep


def verify_tree(root: str | Path, *, require_checksums: bool = False) -> list[TraceReport]:
    """Verify every trace below ``root``; an empty list means none were found."""
    return [verify_trace(t, require_checksums=require_checksums) for t in find_traces(root)]


def expected_ranks(entry: dict[str, Any]) -> int:
    """How many ``trace_rank*.ftrace`` a manifest entry should have produced."""
    cfg = entry.get("config", {})
    if entry.get("workload") != "fsdp":
        return 1
    slurm = cfg.get("slurm", {})
    return max(1, int(slurm.get("nodes", 1)) * int(slurm.get("gpus_per_node", 1)))


def verify_manifest(manifest_path: str | Path, root: Path | None = None) -> list[str]:
    """Problems in the set of traces a sweep manifest promises (missing or surplus rank directories).

    ``root`` re-bases the manifest's ``out_dir`` paths onto where the results were copied to: an
    entry's directory is looked up as ``root / <last component of out_dir>`` when it is given.
    """
    data = json.loads(Path(manifest_path).read_text())
    problems = []
    for e in data.get("entries", []):
        out = Path(e["out_dir"])
        base = root / out.name if root else out
        want = expected_ranks(e)
        got = sorted(p.name for p in base.glob("trace_rank*.ftrace")) if base.is_dir() else []
        if len(got) != want:
            extra = (
                " (more than the run produces: a leftover from an earlier run?)" if len(got) > want else ""
            )
            run = e.get("run_id", out.name)
            problems.append(f"{run}: expected {want} trace(s) in {base}, found {len(got)}{extra}")
    return problems
