"""``ftax`` command line interface."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from frag_tax.units import GiB, KiB, MiB, fmt_bytes

app = typer.Typer(
    help="Measure GPU memory lost to allocator fragmentation.",
    no_args_is_help=True,
    add_completion=False,
)
log = logging.getLogger("ftax")

_UNITS = {"": 1, "B": 1, "KIB": KiB, "MIB": MiB, "GIB": GiB, "K": KiB, "M": MiB, "G": GiB}


def parse_bytes(text: str) -> int:
    """Parse ``80GiB``, ``512MiB``, ``1.5G`` or a plain integer into bytes."""
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([A-Za-z]*)\s*", text)
    if not m or m.group(2).upper() not in _UNITS:
        raise typer.BadParameter(f"cannot parse size {text!r}")
    return int(float(m.group(1)) * _UNITS[m.group(2).upper()])


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


def _load_plugins(modules: list[str] | None) -> None:
    """Import user modules so their ``@register_policy`` classes become available by name."""
    import importlib
    import sys

    if modules and "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    for name in modules or []:
        importlib.import_module(name)


PROFILE_HELP = (
    "cluster profile YAML (default: $FTAX_CLUSTER_PROFILE, then cluster/profile.local.yaml, else generic)"
)


def _load_profile(path: Path | None) -> Any:
    """Load the cluster profile; a bad profile is a usage error that names the field to fix."""
    from frag_tax.cluster.profile import ProfileError, load_profile_or_generic

    try:
        return load_profile_or_generic(path)
    except ProfileError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e


def _guard(fn: Any) -> Any:
    """Run ``fn``; a request that does not fit the profile is a usage error, not a traceback."""
    from frag_tax.cluster.profile import ProfileError

    try:
        return fn()
    except ProfileError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e


def _device(capacity: str | None) -> Any:
    from frag_tax.sim.config import DeviceModel

    return DeviceModel(capacity_bytes=parse_bytes(capacity)) if capacity else None


@app.command()
def validate(
    trace: Annotated[Path, typer.Argument(help="trace directory")],
    alloc_conf: Annotated[str | None, typer.Option(help="override PYTORCH_CUDA_ALLOC_CONF")] = None,
    capacity: Annotated[str | None, typer.Option(help="device capacity, e.g. 80GiB")] = None,
) -> None:
    """Replay a recorded trace and report the first event where simulation and reality differ."""
    from frag_tax.sim.engine import ReplayOptions, replay
    from frag_tax.sim.native import NativeAllocator
    from frag_tax.trace.io import read_trace

    tr = read_trace(trace)
    conf = alloc_conf if alloc_conf is not None else tr.meta.get("alloc_conf", "")
    dev = _device(capacity)
    if dev is None and tr.meta.get("gpu_total_memory"):
        from frag_tax.sim.config import DeviceModel

        dev = DeviceModel(capacity_bytes=int(tr.meta["gpu_total_memory"]))
    res = replay(tr, NativeAllocator(conf, dev), ReplayOptions(validate=True, private_pools="skip"))
    if res.mismatch:
        typer.echo(res.mismatch.render())
        raise typer.Exit(1)
    typer.echo(
        f"OK: {res.n_events} events replayed; outputs and {res.checkpoints_checked} "
        f"checkpoints match. Peak reserved {fmt_bytes(res.peak_reserved)}."
    )


@app.command()
def replay(
    trace: Annotated[Path, typer.Argument()],
    policy: Annotated[
        list[str] | None, typer.Option("--policy", "-p", help="repeatable; name[@conf]")
    ] = None,
    capacity: Annotated[str | None, typer.Option()] = None,
    out: Annotated[Path | None, typer.Option(help="write a CSV of results")] = None,
    plugin: Annotated[
        list[str] | None, typer.Option(help="module to import first (registers policies)")
    ] = None,
) -> None:
    """Replay a trace through one or more allocator policies."""
    _load_plugins(plugin)
    from frag_tax.analysis.pipeline import DEFAULT_POLICIES, analyze_trace
    from frag_tax.trace.io import read_trace

    tr = read_trace(trace)
    an = analyze_trace(
        tr, trace.name, list(policy or DEFAULT_POLICIES), device=_device(capacity), use_solver=False
    )
    typer.echo(f"{'policy':48} {'online':6} {'peak reserved':>14} {'overhead':>9} OOMs")
    for r in an.rows:
        typer.echo(
            f"{r['policy']:48} {r['online']!s:6} {fmt_bytes(r['peak_reserved']):>14} "
            f"{r['overhead_pct']:8.1f}% {r['n_oom']}"
        )
    if out:
        import csv

        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(an.rows[0]))
            w.writeheader()
            w.writerows(an.rows)


@app.command()
def bounds(
    trace: Annotated[Path, typer.Argument()],
    no_solver: Annotated[bool, typer.Option(help="skip the MIP window bound")] = False,
) -> None:
    """Print the lower bounds and the best feasible packing for a trace."""
    from frag_tax.analysis.bounds_summary import compute_bounds
    from frag_tax.trace.io import read_trace

    b = compute_bounds(read_trace(trace), use_solver=not no_solver)
    for k, v in b.as_dict().items():
        typer.echo(f"{k:20} {fmt_bytes(v) if isinstance(v, int) and v > 4096 else v}")


@app.command()
def compare(
    traces: Annotated[list[Path], typer.Argument()],
    capacity: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Compare PyTorch's reserved memory with the bounds for several traces."""
    from frag_tax.analysis.pipeline import analyze_trace
    from frag_tax.trace.io import read_trace

    typer.echo(f"{'trace':36} {'LB':>12} {'best packing':>14} {'PyTorch':>12} {'overhead':>9}")
    for t in traces:
        an = analyze_trace(
            read_trace(t), t.name, ["pytorch_native"], device=_device(capacity), use_solver=False
        )
        r = an.rows[0]
        typer.echo(
            f"{t.name:36} {fmt_bytes(an.bounds.headline):>12} {fmt_bytes(an.bounds.best_found):>14} "
            f"{fmt_bytes(r['peak_reserved']):>12} {r['overhead_pct']:8.1f}%"
        )


@app.command()
def report(
    traces: Annotated[
        list[Path] | None, typer.Argument(help="trace dirs, or directories containing them")
    ] = None,
    out: Annotated[Path, typer.Option(help="output directory")] = Path("report"),
    capacity: Annotated[str | None, typer.Option()] = None,
    policy: Annotated[list[str] | None, typer.Option("--policy", "-p")] = None,
    no_solver: Annotated[bool, typer.Option()] = False,
    no_plots: Annotated[bool, typer.Option()] = False,
    sweep: Annotated[Path | None, typer.Option(help="sweep manifest: report on its traces")] = None,
) -> None:
    """Traces -> replay all policies -> tables, plots and ``report.md`` (one command)."""
    from frag_tax.analysis.pipeline import DEFAULT_POLICIES, run_pipeline
    from frag_tax.slurm.sweep import load_manifest, manifest_trace_dirs

    dirs = list(traces or [])
    if sweep:
        dirs += manifest_trace_dirs(load_manifest(sweep))
    if not dirs:
        raise typer.BadParameter("give at least one trace or --sweep")
    run_pipeline(
        dirs,
        out,
        tuple(policy or DEFAULT_POLICIES),
        device=_device(capacity),
        use_solver=not no_solver,
        make_plots=not no_plots,
    )
    typer.echo(f"wrote {out}/report.md, results.csv, results.parquet")


@app.command()
def convert(
    snapshot: Annotated[Path, typer.Argument(help="pickle from torch.cuda.memory._dump_snapshot")],
    out: Annotated[Path, typer.Option(help="output trace directory")],
    initial: Annotated[Path | None, typer.Option(help="snapshot taken when recording started")] = None,
    assume_empty_initial: Annotated[bool, typer.Option(help="recording began before any allocation")] = False,
    device: Annotated[int, typer.Option()] = 0,
    max_entries: Annotated[int, typer.Option(help="ring size used while recording")] = 20_000_000,
) -> None:
    """Convert a PyTorch snapshot pickle to a trace (restricted unpickler, see docs)."""
    from frag_tax.capture.convert import snapshots_to_trace
    from frag_tax.trace.io import write_trace
    from frag_tax.trace.safe_pickle import load_snapshot_pickle

    final = load_snapshot_pickle(snapshot)
    if initial:
        init = load_snapshot_pickle(initial)
    elif assume_empty_initial:
        init = {"segments": []}
    else:
        raise typer.BadParameter("pass --initial (state when recording started) or --assume-empty-initial")
    tr = snapshots_to_trace(
        init,
        final,
        device=device,
        max_entries=max_entries,
        meta={
            "source": str(snapshot),
            "alloc_conf": final.get("allocator_settings", {}).get("PYTORCH_CUDA_ALLOC_CONF", ""),
        },
    )
    write_trace(tr, out)
    typer.echo(f"wrote {out} ({len(tr.events)} events, {len(tr.initial)} initial segments)")


@app.command()
def synth(
    kind: Annotated[str, typer.Argument(help="training | inference | lora | fsdp")],
    out: Annotated[Path, typer.Option()],
    seed: Annotated[int, typer.Option()] = 0,
    recorded: Annotated[bool, typer.Option(help="add allocator events via the native simulator")] = True,
    alloc_conf: Annotated[str, typer.Option()] = "",
) -> None:
    """Write a seeded synthetic trace shaped like one of the workloads."""
    from frag_tax.sim.record import record_with_native
    from frag_tax.trace import synthetic
    from frag_tax.trace.io import write_trace

    if kind not in synthetic.KINDS:
        raise typer.BadParameter(f"kind must be one of {synthetic.KINDS}")
    tr = synthetic.make(kind, seed)
    if recorded:
        tr = record_with_native(tr, alloc_conf, checkpoint_every=500)
        tr.meta.update({"workload": f"synthetic_{kind}", "synthetic": True, "seed": seed})
    write_trace(tr, out)
    typer.echo(f"wrote {out} ({len(tr.events)} events)")


def _submit_job(kind: str, set_: list[str], out: Path, dry_run: bool, prof: Any) -> None:
    """``env-check`` and ``microbench``: one-GPU jobs rendered from the profile (no workload config)."""
    from pydantic import ValidationError

    from frag_tax.config.common import SlurmSettings
    from frag_tax.config.workloads import parse_overrides
    from frag_tax.slurm.jobs import JOB_RENDERERS, output_root
    from frag_tax.slurm.render import resolved_log_dir
    from frag_tax.slurm.sweep import run_sbatch

    raw = parse_overrides(set_)
    bad = [k for k in raw if not k.startswith("slurm.")]
    if bad:
        raise typer.BadParameter(f"{kind} only takes slurm settings: use --set slurm.KEY=VALUE, not {bad[0]}")
    try:
        slurm = SlurmSettings(**{k.removeprefix("slurm."): v for k, v in raw.items()})
    except ValidationError as e:
        raise typer.BadParameter(
            f"invalid slurm setting: {e.errors()[0]['loc'][0]}: {e.errors()[0]['msg']}"
        ) from e
    script = _guard(lambda: JOB_RENDERERS[kind](prof, slurm if raw else None, kind))
    if dry_run:
        typer.echo(script, nl=False)
        return
    root = Path(prof.rebase_output(out)) / kind
    root.mkdir(parents=True, exist_ok=True)
    Path(resolved_log_dir(slurm, prof)).mkdir(parents=True, exist_ok=True)
    path = root / "job.sbatch"
    path.write_text(script)
    job = run_sbatch(str(path))
    typer.echo(f"submitted job {job}; results will be in {output_root(prof, kind)}/{job}")


@app.command()
def submit(
    workload: Annotated[
        str, typer.Argument(help="hf_train | fsdp | inference | lora_swap | env-check | microbench")
    ],
    config: Annotated[
        Path | None, typer.Option(help="workload YAML (not used by env-check or microbench)")
    ] = None,
    sweep: Annotated[Path | None, typer.Option(help="sweep YAML (grid over dotted keys)")] = None,
    out: Annotated[Path, typer.Option(help="where to write configs/scripts/manifest")] = Path("results"),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="print the script(s); submit nothing")] = False,
    set_: Annotated[list[str] | None, typer.Option("--set", help="dotted override KEY=JSON")] = None,
    profile: Annotated[Path | None, typer.Option(help=PROFILE_HELP)] = None,
) -> None:
    """Render the sbatch script(s) and submit them (``--dry-run`` only prints)."""
    from frag_tax.config.workloads import WORKLOADS, load_config, parse_overrides
    from frag_tax.slurm.jobs import JOB_RENDERERS
    from frag_tax.slurm.render import render_sbatch
    from frag_tax.slurm.sweep import SweepSpec, run_sbatch, submit_sweep, write_entry

    prof = _load_profile(profile)
    if workload in JOB_RENDERERS:
        if sweep or config:
            raise typer.BadParameter(f"{workload} takes no --config or --sweep")
        _submit_job(workload, set_ or [], out, dry_run, prof)
        return
    if workload not in WORKLOADS:
        raise typer.BadParameter(f"workload must be one of {(*WORKLOADS, *JOB_RENDERERS)}")
    if config is None:
        raise typer.BadParameter(f"{workload} needs --config FILE")
    if sweep:
        spec = SweepSpec.model_validate(
            {**yaml.safe_load(sweep.read_text()), "base": str(config), "workload": workload}
        )
        out = prof.rebase_output(out)
        manifest = _guard(lambda: submit_sweep(spec, out, dry_run=dry_run, profile=prof))
        for e in manifest["entries"]:
            typer.echo(f"# ---- {e['run_id']} ({e['overrides']})")
            typer.echo(e["script"] if dry_run else f"submitted job {e['job_id']}")
        if not dry_run:
            typer.echo(f"manifest: {out}/manifest-{spec.name}.json")
        return
    overrides = parse_overrides(set_ or [])
    cfg = load_config(config, overrides, workload)
    run_dir = prof.rebase_output(cfg.run.out_dir)
    cfg.run.out_dir = run_dir
    cfg_path = str(run_dir / "config.yaml")
    script = _guard(lambda: render_sbatch(cfg, cfg_path, run_dir.name, prof))
    if dry_run:
        typer.echo(script, nl=False)
        return
    entry = {
        "out_dir": str(run_dir),
        "config_path": cfg_path,
        "script_path": str(run_dir / "job.sbatch"),
        "config": json.loads(cfg.model_dump_json()),
        "run_id": run_dir.name,
    }
    write_entry(entry, cfg, prof)
    typer.echo(f"submitted job {run_sbatch(entry['script_path'])}")


@app.command("check-env")
def check_env(
    json_out: Annotated[
        Path | None, typer.Option("--json", help="also write the result to this JSON file")
    ] = None,
    continue_on_mismatch: Annotated[
        bool,
        typer.Option("--continue-on-mismatch", help="exit 0 even on MISMATCH (the verdict is still printed)"),
    ] = False,
    profile: Annotated[Path | None, typer.Option(help=PROFILE_HELP)] = None,
) -> None:
    """Compare this node's PyTorch with the version the simulator is pinned to.

    Prints torch, CUDA, driver, GPU, Python, library versions, the allocator settings in effect and the
    frag-tax commit, then MATCH, MINOR MISMATCH or MISMATCH. Exits 1 on MISMATCH (simulator results
    must not be trusted) unless --continue-on-mismatch is given.
    """
    from frag_tax.cluster.envcheck import Verdict, render_report, run_check, to_dict

    prof = _load_profile(profile)
    facts, cmp, expected = run_check(prof.expected)
    typer.echo(render_report(facts, cmp, expected))
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(to_dict(facts, cmp, expected), indent=2) + "\n")
    if cmp.verdict is Verdict.MISMATCH and not continue_on_mismatch:
        raise typer.Exit(1)


def _workload_configs(given: list[Path] | None, prof: Any) -> list[Path]:
    """The workload config files to read model names from: ``--config``, else ``configs/*.yaml``."""
    if given:
        return list(given)
    for base in (Path(prof.paths.project_dir) if prof.paths.project_dir else None, Path.cwd()):
        if base and (base / "configs").is_dir():
            return sorted((base / "configs").glob("*.yaml"))
    return []


@app.command()
def preflight(
    profile: Annotated[Path | None, typer.Option(help=PROFILE_HELP)] = None,
    config: Annotated[
        list[Path] | None, typer.Option("--config", help="workload config(s) whose models must be cached")
    ] = None,
    create: Annotated[
        bool, typer.Option("--create", help="create missing project/scratch/trace/cache directories")
    ] = False,
    min_free_gb: Annotated[
        float | None, typer.Option(help="warn below this much free space (default: profile)")
    ] = None,
) -> None:
    """Login-node checks before the first job (Slurm, account, partitions, software, paths, models).

    One PASS, WARN or FAIL line per check and a summary. Needs no GPU. Exit status 1 when any check FAILs.
    """
    from frag_tax.cluster.assets import AssetError, assets_from_configs
    from frag_tax.cluster.preflight import Status, SystemProbe, render, run_preflight

    prof = _load_profile(profile)
    if min_free_gb is not None:
        prof.paths.min_free_gb = min_free_gb
    try:
        assets = assets_from_configs(_workload_configs(config, prof))
    except AssetError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e
    checks = run_preflight(SystemProbe(), prof, assets, create=create)
    typer.echo(render(checks))
    if any(c.status is Status.FAIL for c in checks):
        raise typer.Exit(1)


@app.command()
def prefetch(
    profile: Annotated[Path | None, typer.Option(help=PROFILE_HELP)] = None,
    config: Annotated[
        list[Path] | None, typer.Option("--config", help="workload config(s) to read models from")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="list what would be downloaded and its size; download nothing")
    ] = False,
) -> None:
    """Download the models the workload configs name into the Hugging Face cache (run on a login node).

    Compute nodes without internet need them cached beforehand. Files already cached are skipped.
    """
    from frag_tax.cluster.assets import (
        AssetError,
        HuggingFaceHub,
        assets_from_configs,
        execute_fetch,
        human_size,
        plan_fetch,
    )

    prof = _load_profile(profile)
    cache = prof.paths.cache_dir
    if not cache:
        typer.echo(
            "paths.cache_dir is not set in the cluster profile; set it (it becomes HF_HOME).", err=True
        )
        raise typer.Exit(2)
    try:
        assets = assets_from_configs(_workload_configs(config, prof))
        if not assets:
            typer.echo("no model names found in the workload configs (pass --config FILE)", err=True)
            raise typer.Exit(2)
        client = HuggingFaceHub()
        plans = plan_fetch(assets, cache, client)
        total = sum(p.size for p in plans)
        for p in plans:
            state = "cached" if p.cached else f"{len(p.files)} files, {human_size(p.size)}"
            typer.echo(f"{p.asset.kind} {p.asset.repo_id}: {state}  (used by {', '.join(p.asset.needed_by)})")
        typer.echo(f"to download: {human_size(total)} into {cache}")
        if dry_run:
            typer.echo("dry run: nothing downloaded")
            return
        done = execute_fetch(plans, cache, client)
        typer.echo(f"downloaded {len(done)} repositor{'y' if len(done) == 1 else 'ies'}")
    except AssetError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e


@app.command("verify-traces")
def verify_traces(
    roots: Annotated[list[Path], typer.Argument(help="directory (or .ftrace) to search for traces")],
    manifest: Annotated[
        Path | None, typer.Option(help="a sweep manifest: also check every promised trace exists")
    ] = None,
    require_checksums: Annotated[
        bool, typer.Option(help="treat a trace without SHA256SUMS as a failure")
    ] = False,
) -> None:
    """Check copied traces: all files present, SHA256SUMS match, the schema loads and validates.

    Exit status 1 when any trace has a problem, when none are found, or when the manifest promises
    traces that are missing.
    """
    from frag_tax.trace.verify import verify_manifest, verify_tree

    reports = [r for root in roots for r in verify_tree(root, require_checksums=require_checksums)]
    bad = 0
    for r in reports:
        if r.ok:
            typer.echo(f"OK    {r.path}  ({r.n_events} events, checksums {r.checksums})")
        else:
            bad += 1
            typer.echo(f"FAIL  {r.path}")
            for problem in r.problems:
                typer.echo(f"        - {problem}")
        for w in r.warnings:
            typer.echo(f"        ! {w}")
    problems = verify_manifest(manifest, roots[0]) if manifest else []
    for p in problems:
        typer.echo(f"FAIL  manifest: {p}")
    if not reports:
        typer.echo("FAIL  no .ftrace directories found under: " + ", ".join(str(r) for r in roots))
    typer.echo(f"{len(reports) - bad}/{len(reports)} traces intact")
    if bad or problems or not reports:
        raise typer.Exit(1)


@app.command()
def capture(
    workload: Annotated[str, typer.Argument()],
    config: Annotated[Path, typer.Option()],
    smoke: Annotated[bool, typer.Option(help="tiny CPU model, tracing mocked")] = False,
) -> None:
    """Run a workload locally with allocator tracing (needs the ``[gpu]`` extra; GPU unless --smoke)."""
    from frag_tax.workloads.run import main as run_main

    argv = ["--config", str(config), "--workload", workload]
    if smoke:
        argv.append("--smoke")
    raise typer.Exit(run_main(argv))


def run() -> None:  # pragma: no cover
    """Console-script entry."""
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
