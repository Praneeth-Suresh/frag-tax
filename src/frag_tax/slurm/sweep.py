"""Sweeps: workload x allocator settings x batch sizes (any dotted config keys) -> manifest."""

from __future__ import annotations

import itertools
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from frag_tax.cluster.profile import ClusterProfile, generic_profile
from frag_tax.config.common import Strict
from frag_tax.config.workloads import parse_config
from frag_tax.slurm.render import AnyConfig, render_sbatch, resolved_log_dir

log = logging.getLogger(__name__)

MANIFEST_VERSION = 1


class SweepSpec(Strict):
    """A grid over dotted config keys.

    Example::

        name: alloc-x-batch
        base: configs/hf_train.yaml
        grid:
          alloc.conf: ["", "expandable_segments:True", "max_split_size_mb:128"]
          batch_size: [2, 4, 8]
    """

    name: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    base: Path
    grid: dict[str, list[Any]]
    workload: str | None = None


def _set(data: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = data
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def _slug(overrides: dict[str, Any]) -> str:
    raw = "-".join(f"{k.split('.')[-1]}={v}" for k, v in overrides.items())
    return re.sub(r"[^A-Za-z0-9=._-]+", "_", raw).strip("_")[:80] or "base"


def expand_sweep(spec: SweepSpec, out_root: Path) -> list[dict[str, Any]]:
    """Expand the grid into manifest entries (config dict, paths, no job id yet)."""
    base = yaml.safe_load(spec.base.read_text()) or {}
    if spec.workload and "workload" not in base:
        base["workload"] = spec.workload
    keys = list(spec.grid)
    entries = []
    for i, values in enumerate(itertools.product(*(spec.grid[k] for k in keys))):
        overrides = dict(zip(keys, values, strict=True))
        data = json.loads(json.dumps(base))
        for k, v in overrides.items():
            _set(data, k, v)
        run_id = f"{spec.name}-{i:03d}-{_slug(overrides)}"
        run_dir = out_root / run_id
        _set(data, "run.out_dir", str(run_dir))
        base_name = (base.get("slurm") or {}).get("job_name", "ftax")
        _set(data, "slurm.job_name", f"{base_name}-{i:03d}"[:60])
        cfg = parse_config(data)  # validates every grid point up front
        entries.append(
            {
                "run_id": run_id,
                "index": i,
                "workload": cfg.workload,
                "overrides": overrides,
                "config": json.loads(cfg.model_dump_json()),
                "config_path": str(run_dir / "config.yaml"),
                "script_path": str(run_dir / "job.sbatch"),
                "out_dir": str(run_dir),
                "job_id": None,
            }
        )
    return entries


def write_entry(entry: dict[str, Any], cfg: AnyConfig, profile: ClusterProfile | None = None) -> str:
    """Write the entry's YAML config and script to disk; return the script text."""
    run_dir = Path(entry["out_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    # Slurm does not create the directory of --output; the job would fail silently without it.
    Path(resolved_log_dir(cfg.slurm, profile or generic_profile())).mkdir(parents=True, exist_ok=True)
    Path(entry["config_path"]).write_text(yaml.safe_dump(entry["config"], sort_keys=False))
    script = render_sbatch(cfg, entry["config_path"], entry["run_id"], profile)
    Path(entry["script_path"]).write_text(script)
    return script


def run_sbatch(script_path: str) -> str:
    """Submit with ``sbatch --parsable``; returns the job id.

    Raises:
        RuntimeError: if ``sbatch`` is missing or fails.
    """
    try:
        res = subprocess.run(
            ["sbatch", "--parsable", script_path],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"sbatch failed: {e}") from e
    return res.stdout.strip().split(";")[0]


def submit_sweep(
    spec: SweepSpec, out_root: Path, *, dry_run: bool, profile: ClusterProfile | None = None
) -> dict[str, Any]:
    """Expand, (optionally) write and submit every grid point, and write ``manifest.json``.

    With ``dry_run`` nothing is written or submitted; the returned manifest includes the scripts.
    """
    entries = expand_sweep(spec, out_root)
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "name": spec.name,
        "base": str(spec.base),
        "grid": spec.grid,
        "entries": entries,
    }
    for e in entries:
        cfg = parse_config(e["config"])
        if dry_run:
            e["script"] = render_sbatch(cfg, e["config_path"], e["run_id"], profile)
        else:
            write_entry(e, cfg, profile)
            e["job_id"] = run_sbatch(e["script_path"])
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / f"manifest-{spec.name}.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_manifest(path: Path) -> dict[str, Any]:
    """Read a sweep manifest and check its version."""
    data = json.loads(path.read_text())
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"unsupported manifest version {data.get('manifest_version')}")
    return data  # type: ignore[no-any-return]


def manifest_trace_dirs(manifest: dict[str, Any]) -> list[Path]:
    """All per-rank trace directories that exist for a manifest's entries."""
    found: list[Path] = []
    for e in manifest["entries"]:
        found.extend(sorted(Path(e["out_dir"]).glob("trace_rank*.ftrace")))
    return found
