"""SHA256SUMS next to every trace, and ``ftax verify-traces`` on healthy and damaged copies."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.trace import synthetic
from frag_tax.trace.io import (
    CHECKSUM_FILE,
    TRACE_FILES,
    read_trace,
    verify_checksums,
    write_checksums,
    write_trace,
)
from frag_tax.trace.schema import Event, EventKind, Trace
from frag_tax.trace.verify import expected_ranks, find_traces, verify_manifest, verify_trace, verify_tree

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "synthetic_training.ftrace"
runner = CliRunner()


@pytest.fixture
def good(tmp_path: Path) -> Path:
    return write_trace(synthetic.training_like(layers=2, iters=3), tmp_path / "run" / "trace_rank0.ftrace")


# -- checksums ---------------------------------------------------------------------------------------------
def test_write_trace_adds_checksums_in_sha256sum_format(good: Path) -> None:
    lines = (good / CHECKSUM_FILE).read_text().splitlines()
    assert [ln.split("  ")[1] for ln in lines] == list(TRACE_FILES)
    assert all(len(ln.split("  ")[0]) == 64 for ln in lines)
    assert verify_checksums(good) == []
    if shutil.which("sha256sum"):  # the file is usable on the cluster with the standard tool
        assert (
            subprocess.run(["sha256sum", "-c", "--quiet", CHECKSUM_FILE], cwd=good, check=False).returncode
            == 0
        )
    read_trace(good)  # the extra file does not disturb loading


def test_checksum_problems_are_named(good: Path) -> None:
    ev = good / "events.parquet"
    data = ev.read_bytes()
    ev.write_bytes(data[: len(data) // 2])
    assert any("events.parquet: checksum differs" in p for p in verify_checksums(good) or [])
    ev.write_bytes(data)
    (good / "initial.parquet").unlink()
    assert "initial.parquet: listed in SHA256SUMS but missing" in (verify_checksums(good) or [])
    sums = good / CHECKSUM_FILE
    sums.write_text("garbage\n" + "\n".join(sums.read_text().splitlines()[:1]) + "\n")
    probs = verify_checksums(good) or []
    assert any("malformed line" in p for p in probs) and any("present but not listed" in p for p in probs)
    sums.unlink()
    assert verify_checksums(good) is None
    write_checksums(good)  # rewrites for the files that exist
    assert verify_checksums(good) == []


# -- one trace -------------------------------------------------------------------------------------------------
def test_a_healthy_trace_is_ok(good: Path) -> None:
    rep = verify_trace(good)
    assert rep.ok and rep.checksums == "ok" and rep.n_events and rep.warnings == []


def test_the_bundled_example_verifies_with_checksums() -> None:
    rep = verify_trace(EXAMPLE, require_checksums=True)
    assert rep.ok and rep.checksums == "ok", rep.problems


def test_truncated_file_from_an_interrupted_rsync(good: Path) -> None:
    ev = good / "events.parquet"
    ev.write_bytes(ev.read_bytes()[:200])
    rep = verify_trace(good)
    assert not rep.ok and rep.checksums == "bad"
    assert any("checksum differs" in p for p in rep.problems) and any(
        "does not load" in p for p in rep.problems
    )


def test_missing_files(good: Path) -> None:
    (good / "events.parquet").unlink()
    (good / "meta.json").unlink()
    rep = verify_trace(good)
    assert "events.parquet is missing" in rep.problems and "meta.json is missing" in rep.problems
    assert rep.n_events is None


def test_no_checksum_file_is_a_warning_unless_required(good: Path) -> None:
    (good / CHECKSUM_FILE).unlink()
    rep = verify_trace(good)
    assert rep.ok and rep.checksums == "none" and "cannot be checked" in rep.warnings[0]
    strict = verify_trace(good, require_checksums=True)
    assert not strict.ok and "cannot be checked" in strict.problems[0]


def test_schema_and_validity_failures(tmp_path: Path) -> None:
    wrong_version = write_trace(synthetic.training_like(layers=2, iters=2), tmp_path / "v.ftrace")
    meta = json.loads((wrong_version / "meta.json").read_text())
    meta["schema_version"] = 99
    (wrong_version / "meta.json").write_text(json.dumps(meta))
    write_checksums(wrong_version)  # consistent checksums: the schema check must catch it on its own
    rep = verify_trace(wrong_version)
    assert not rep.ok and rep.checksums == "ok" and "schema version 99" in rep.problems[0]

    bad = Trace(events=[Event(1, EventKind.FREE_REQUESTED, 0, 0x10, 5)])  # frees an address never allocated
    path = write_trace(bad, tmp_path / "bad.ftrace", validate=False)
    rep = verify_trace(path)
    assert not rep.ok and "matches no live alloc" in rep.problems[0]

    empty = write_trace(Trace(), tmp_path / "empty.ftrace")
    rep = verify_trace(empty)
    assert rep.ok and rep.n_events == 0 and "no events" in rep.warnings[0]

    (wrong_version / "meta.json").write_text("{not json")
    write_checksums(wrong_version)
    assert "does not load" in verify_trace(wrong_version).problems[0]


# -- trees and manifests ------------------------------------------------------------------------------------------------
def test_find_traces(good: Path, tmp_path: Path) -> None:
    assert find_traces(good) == [good]
    other = write_trace(synthetic.training_like(layers=2, iters=2), tmp_path / "deep" / "er" / "x.ftrace")
    assert find_traces(tmp_path) == sorted([good, other])
    (tmp_path / "plain.ftrace").write_text("a file, not a directory")
    assert find_traces(tmp_path) == sorted([good, other])
    assert find_traces(tmp_path / "nothing") == []
    assert [r.ok for r in verify_tree(tmp_path)] == [True, True]


def manifest(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"manifest_version": 1, "entries": entries}))
    return p


def test_manifest_promises(tmp_path: Path) -> None:
    run = tmp_path / "results" / "r1"
    write_trace(synthetic.training_like(layers=2, iters=2), run / "trace_rank0.ftrace")
    fsdp = {
        "run_id": "f",
        "workload": "fsdp",
        "out_dir": str(tmp_path / "results" / "f"),
        "config": {"slurm": {"nodes": 2, "gpus_per_node": 4}},
    }
    one = {
        "run_id": "r1",
        "workload": "hf_train",
        "out_dir": str(run),
        "config": {"slurm": {"nodes": 1, "gpus_per_node": 1}},
    }
    assert (
        expected_ranks(fsdp) == 8 and expected_ranks(one) == 1 and expected_ranks({"workload": "fsdp"}) == 1
    )
    p = manifest(tmp_path, [one, fsdp])
    problems = verify_manifest(p)
    assert len(problems) == 1 and "f: expected 8 trace(s)" in problems[0] and "found 0" in problems[0]
    moved = tmp_path / "copied"
    shutil.copytree(tmp_path / "results", moved)
    rebased = verify_manifest(p, moved)  # re-based onto the copy
    assert len(rebased) == 1 and "f: expected 8 trace(s)" in rebased[0] and str(moved) in rebased[0]
    assert verify_manifest(manifest(tmp_path, [one]), moved) == []


# -- the command ----------------------------------------------------------------------------------------------------------------------
def test_cli_ok_and_failures(good: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["verify-traces", str(tmp_path)])
    assert res.exit_code == 0 and "OK    " in res.output and "checksums ok" in res.output
    assert "1/1 traces intact" in res.output
    (good / "events.parquet").write_bytes(b"PAR1 truncated")
    res = runner.invoke(app, ["verify-traces", str(tmp_path)])
    assert res.exit_code == 1 and "FAIL  " in res.output and "checksum differs" in res.output
    assert "0/1 traces intact" in res.output


def test_cli_no_traces_and_warnings(tmp_path: Path, good: Path) -> None:
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    res = runner.invoke(app, ["verify-traces", str(empty)])
    assert res.exit_code == 1 and "no .ftrace directories found" in res.output
    (good / CHECKSUM_FILE).unlink()
    res = runner.invoke(app, ["verify-traces", str(good)])
    assert res.exit_code == 0 and "! no SHA256SUMS" in res.output
    res = runner.invoke(app, ["verify-traces", str(good), "--require-checksums"])
    assert res.exit_code == 1 and "no SHA256SUMS" in res.output


def test_cli_with_a_manifest(tmp_path: Path) -> None:
    run = tmp_path / "r1"
    write_trace(synthetic.training_like(layers=2, iters=2), run / "trace_rank0.ftrace")
    entry = {
        "run_id": "r1",
        "workload": "fsdp",
        "out_dir": str(run),
        "config": {"slurm": {"nodes": 1, "gpus_per_node": 2}},
    }
    res = runner.invoke(app, ["verify-traces", str(tmp_path), "--manifest", str(manifest(tmp_path, [entry]))])
    assert (
        res.exit_code == 1
        and "manifest: r1: expected 2 trace(s)" in res.output
        and "1/1 traces intact" in res.output
    )


def test_manifest_reports_leftover_rank_traces(tmp_path: Path) -> None:
    run = tmp_path / "r1"
    for rank in (0, 1):
        write_trace(synthetic.training_like(layers=2, iters=2), run / f"trace_rank{rank}.ftrace")
    entry = {
        "run_id": "r1",
        "workload": "hf_train",
        "out_dir": str(run),
        "config": {"slurm": {"nodes": 1, "gpus_per_node": 1}},
    }
    (problem,) = verify_manifest(manifest(tmp_path, [entry]))
    assert "expected 1 trace(s)" in problem and "found 2" in problem and "leftover" in problem
