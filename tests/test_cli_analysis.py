"""CLI commands, the analysis pipeline, plots and the report."""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import pytest
from typer.testing import CliRunner

from frag_tax.analysis.bounds_summary import compute_bounds
from frag_tax.analysis.pipeline import DEFAULT_POLICIES, analyze_trace, collect_traces, run_pipeline
from frag_tax.analysis.report import render_report
from frag_tax.cli.main import app, parse_bytes
from frag_tax.sim.config import DeviceModel
from frag_tax.trace import synthetic
from frag_tax.trace.io import read_trace, write_trace
from frag_tax.units import GiB, MiB
from tests.fake_torch import FakeTorch

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "synthetic_training.ftrace"
runner = CliRunner()


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("traces") / "small.ftrace"
    write_trace(synthetic.training_like(layers=3, iters=4), p)
    return p


def test_parse_bytes() -> None:
    assert (
        parse_bytes("80GiB") == 80 * GiB and parse_bytes("512M") == 512 * MiB and parse_bytes("1024") == 1024
    )
    assert parse_bytes("1.5G") == int(1.5 * GiB)
    import typer

    with pytest.raises(typer.BadParameter):
        parse_bytes("lots")


def test_bounds_and_analysis(small: Path) -> None:
    tr = read_trace(small)
    b = compute_bounds(tr, use_solver=True)
    assert b.lb0_requested <= b.lb0_rounded <= b.lb_granule <= b.headline <= b.best_found
    assert b.window_status in {"optimal", "time_limit", "skipped"}
    nb = compute_bounds(tr, use_solver=False)
    assert nb.lb_window is None and nb.window_status == "not_run"
    an = analyze_trace(tr, "small", ["pytorch_native", "offline_packer"], use_solver=False)
    native, off = an.rows
    assert native["online"] is True and off["online"] is False
    assert native["overhead_bytes"] == native["peak_reserved"] - native["lb_headline"]
    assert native["peak_reserved"] >= native["lb_headline"]
    capped = analyze_trace(
        tr,
        "small",
        ["pytorch_native"],
        device=DeviceModel(capacity_bytes=64 * MiB),
        use_solver=False,
    )
    assert capped.rows[0]["n_oom"] >= 1 and capped.rows[0]["first_oom_event"] is not None


def test_cli_replay_bounds_compare(small: Path, tmp_path: Path) -> None:
    out = tmp_path / "r.csv"
    r = runner.invoke(app, ["replay", str(small), "-p", "pytorch_native", "-p", "buddy", "--out", str(out)])
    assert r.exit_code == 0 and "pytorch_native" in r.output and "buddy" in r.output
    rows = list(csv.DictReader(out.open()))
    assert {x["policy"] for x in rows} == {"pytorch_native", "buddy"}
    r = runner.invoke(app, ["bounds", str(small), "--no-solver"])
    assert r.exit_code == 0 and "lb_headline" in r.output
    r = runner.invoke(app, ["compare", str(small), str(EXAMPLE), "--capacity", "80GiB"])
    assert r.exit_code == 0 and "small.ftrace" in r.output


def test_cli_validate_ok_and_failure(tmp_path: Path) -> None:
    r = runner.invoke(app, ["validate", str(EXAMPLE)])
    assert r.exit_code == 0 and "OK:" in r.output
    tr = read_trace(EXAMPLE)
    import dataclasses

    from frag_tax.trace.schema import EventKind

    i = next(k for k, e in enumerate(tr.events) if e.kind is EventKind.SEGMENT_ALLOC)
    tr.events[i] = dataclasses.replace(tr.events[i], size=tr.events[i].size + 2 * MiB)
    bad = write_trace(tr, tmp_path / "bad.ftrace", validate=False)
    r = runner.invoke(app, ["validate", str(bad)])
    assert r.exit_code == 1 and "first mismatch at event" in r.output
    r = runner.invoke(
        app,
        [
            "validate",
            str(EXAMPLE),
            "--alloc-conf",
            "expandable_segments:True",
            "--capacity",
            "80GiB",
        ],
    )
    assert r.exit_code == 1  # recorded with the default allocator: a different config must disagree


def test_cli_report_end_to_end_with_plots(tmp_path: Path) -> None:
    out = tmp_path / "rep"
    r = runner.invoke(app, ["report", str(EXAMPLE), "--out", str(out), "--no-solver"])
    assert r.exit_code == 0, r.output
    for f in ("report.md", "results.csv", "results.parquet", "plots/overhead_by_workload.png"):
        assert (out / f).exists(), f
    assert (out / "plots" / "timeline_synthetic_training.ftrace.png").stat().st_size > 5000
    assert (out / "plots" / "heatmap_synthetic_training.ftrace.png").exists()
    md = (out / "report.md").read_text()
    assert "Online policies" in md and "Offline policies" in md and "LB headline" in md
    assert all(p in md for p in ("pytorch_native", "learned", "offline_packer"))
    assert r.output.count("wrote") == 1
    bad = runner.invoke(app, ["report"])
    assert bad.exit_code != 0


def test_collect_traces_and_empty_report(tmp_path: Path, small: Path) -> None:
    assert collect_traces([small.parent]) == [small]
    assert collect_traces([tmp_path / "nothing"]) == []
    assert "No traces" in render_report([])
    run_pipeline([], tmp_path / "o", make_plots=False)
    assert (tmp_path / "o" / "report.md").exists()


def test_pipeline_policy_list_has_all_families() -> None:
    names = " ".join(DEFAULT_POLICIES)
    for fam in (
        "expandable_segments",
        "max_split_size_mb",
        "roundup_power2_divisions",
        "bestfit_global",
        "size_classes",
        "buddy",
        "learned",
        "offline_packer",
    ):
        assert fam in names


def test_cli_synth_and_convert(tmp_path: Path) -> None:
    out = tmp_path / "s.ftrace"
    assert runner.invoke(app, ["synth", "lora", "--out", str(out), "--no-recorded"]).exit_code == 0
    assert not read_trace(out).events[0].kind.name.startswith("SEGMENT")
    assert runner.invoke(app, ["synth", "bogus", "--out", str(out)]).exit_code != 0
    # convert a pickled snapshot produced by the fake torch
    from frag_tax.capture.recorder import CaptureConfig, TraceRecorder

    ft = FakeTorch()
    rec = TraceRecorder(CaptureConfig(max_entries=1000), ft)
    rec.start()
    initial = ft.mem._snapshot()
    h = ft.malloc(3 * MiB)
    ft.mem.free(h)
    final = ft.mem._snapshot()
    rec.stop()
    sp, ip = tmp_path / "final.pkl", tmp_path / "initial.pkl"
    sp.write_bytes(pickle.dumps(final))
    ip.write_bytes(pickle.dumps(initial))
    dst = tmp_path / "converted.ftrace"
    r = runner.invoke(app, ["convert", str(sp), "--initial", str(ip), "--out", str(dst)])
    assert r.exit_code == 0, r.output
    assert len(read_trace(dst).events) >= 4
    r = runner.invoke(
        app, ["convert", str(sp), "--assume-empty-initial", "--out", str(tmp_path / "c2.ftrace")]
    )
    assert r.exit_code == 0
    assert runner.invoke(app, ["convert", str(sp), "--out", str(tmp_path / "c3")]).exit_code != 0


def test_cli_capture_smoke(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    r = runner.invoke(
        app,
        ["capture", "inference", "--config", str(ROOT / "configs" / "inference.yaml"), "--smoke"],
    )
    assert r.exit_code == 0


def test_cli_verbose_flag_and_help() -> None:
    assert runner.invoke(app, ["--verbose", "bounds", "--help"]).exit_code == 0
    assert "submit" in runner.invoke(app, ["--help"]).output


def test_report_accepts_a_sweep_manifest_without_positional_traces(tmp_path: Path, small: Path) -> None:
    """Regression: docs say ``ftax report --sweep MANIFEST``; it used to demand a positional trace."""
    import json
    import shutil

    run = tmp_path / "run0"
    run.mkdir()
    shutil.copytree(small, run / "trace_rank0.ftrace")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"manifest_version": 1, "entries": [{"out_dir": str(run)}]}))
    out = tmp_path / "rep"
    r = runner.invoke(
        app, ["report", "--sweep", str(manifest), "--out", str(out), "--no-solver", "--no-plots"]
    )
    assert r.exit_code == 0, r.output
    assert "trace_rank0.ftrace" in (out / "report.md").read_text()


def test_overhead_series_separates_offline_and_tolerates_different_policy_sets(small: Path) -> None:
    """Regression: the overhead chart mixed offline policies in unlabeled and crashed on ragged sets."""
    from frag_tax.analysis.plots import overhead_series, plot_overhead

    tr = read_trace(small)
    a = analyze_trace(tr, "a", ["pytorch_native", "offline_packer"], use_solver=False)
    b = analyze_trace(tr, "b", ["pytorch_native", "buddy"], use_solver=False)
    series = overhead_series([a, b])
    assert [s[0] for s in series] == ["pytorch_native", "buddy", "offline_packer (offline)"]
    assert [s[1] for s in series] == [True, True, False]
    nan_free = {s[0]: [y == y for y in s[2]] for s in series}
    assert nan_free["buddy"] == [False, True] and nan_free["offline_packer (offline)"] == [True, False]
    assert plot_overhead([a, b], small.parent / "o.png").stat().st_size > 1000


def test_replay_plugin_option_registers_a_user_policy(small: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The extending guide's CLI command works: --plugin imports the module that registers the policy."""
    monkeypatch.chdir(ROOT / "examples" / "extending")
    r = runner.invoke(app, ["replay", str(small), "--plugin", "first_fit_policy", "-p", "first_fit_arena"])
    assert r.exit_code == 0, r.output
    assert "first_fit_arena" in r.output
