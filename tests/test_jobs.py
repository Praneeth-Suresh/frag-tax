"""``ftax submit env-check`` and ``microbench``: scripts rendered from the profile, golden files, shellcheck."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.cluster.profile import ProfileError, generic_profile, load_profile, parse_profile
from frag_tax.config.common import SlurmSettings
from frag_tax.microbench.envtest import FAILURES
from frag_tax.slurm import jobs

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).parent / "data" / "golden"
EXAMPLE = ROOT / "cluster" / "profile.example.yaml"
SHELLCHECK = shutil.which("shellcheck") or str(ROOT / ".venv/bin/shellcheck")
runner = CliRunner()


def plain(text: str) -> str:
    """Typer renders usage errors in a rich box: drop colour codes and box drawing, join wrapped lines."""
    import re

    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split())


def example_with(**patch: Any) -> Any:
    data = yaml.safe_load(EXAMPLE.read_text())
    for dotted, value in patch.items():
        node = data
        *parents, last = dotted.split("__")
        for p in parents:
            node = node[p]
        node[last] = value
    return parse_profile(data, "patched")


CASES: dict[str, Any] = {
    "env_check_profile": lambda: jobs.render_env_check(load_profile(EXAMPLE)),
    "env_check_generic": lambda: jobs.render_env_check(generic_profile()),
    "env_check_apptainer": lambda: jobs.render_env_check(
        example_with(
            software__kind="container",
            software__modules=[],
            software__venv_path=None,
            software__container={
                "runtime": "apptainer",
                "image": "/scratch/example/frag-tax.sif",
                "binds": ["/scratch/example:/scratch/example"],
            },
        )
    ),
    "env_check_flag_style_override": lambda: jobs.render_env_check(
        example_with(slurm__gres_style="gpus_per_node_flag"),
        SlurmSettings(partition="gpu-short", time="00:10:00", account="other-acct"),
    ),
    "microbench_profile": lambda: jobs.render_microbench(load_profile(EXAMPLE)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_golden_job_scripts(case: str) -> None:
    text = CASES[case]()
    path = GOLDEN / f"{case}.sbatch"
    if os.environ.get("FTAX_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{case} differs from {path}; set FTAX_UPDATE_GOLDEN=1 to refresh"


@pytest.mark.parametrize("case", sorted(CASES))
def test_job_scripts_pass_shellcheck(case: str, tmp_path: Path) -> None:
    f = tmp_path / "job.sbatch"
    f.write_text(CASES[case]())
    res = subprocess.run([SHELLCHECK, "-s", "bash", str(f)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_the_env_check_script_does_what_the_task_lists() -> None:
    text = jobs.render_env_check(load_profile(EXAMPLE))
    lines = text.splitlines()
    assert (
        "#SBATCH --gres=gpu:a100:1" in lines
        and "#SBATCH --nodes=1" in lines
        and "#SBATCH --time=00:05:00" in lines
    )
    # 1. nvidia-smi and the Slurm environment, 2. check-env into a JSON file in the trace directory, 3-4. the test
    order = [
        next(i for i, ln in enumerate(lines) if needle in ln)
        for needle in ("env | grep '^SLURM_'", "srun nvidia-smi", "check-env --json", "envtest --out-dir")
    ]
    assert order == sorted(order)
    assert "OUT=/scratch/example/frag-tax-runs/results/env-check/${SLURM_JOB_ID:-manual}" in lines
    assert 'check-env --json "$OUT/check-env.json" --continue-on-mismatch' in text
    assert "SLURM_JOB_ID" in text and "SLURMD_NODENAME" in text and "SLURM_GPUS_ON_NODE" in text
    assert (
        lines[-1].startswith("srun python -m frag_tax.microbench.envtest") and "||" not in lines[-1]
    )  # decides the exit status
    assert (
        text.count("|| echo") == 2
    )  # nvidia-smi and check-env are diagnostics: they never end the job early


def test_the_generic_script_has_no_site_details() -> None:
    text = jobs.render_env_check(generic_profile())
    for forbidden in ("--account", "--partition", "module load", "activate", "/scratch"):
        assert forbidden not in text
    assert "#SBATCH --gres=gpu:1" in text and "mkdir -p slurm-logs results/env-check" in text


def test_overrides_and_the_microbench_job() -> None:
    text = CASES["env_check_flag_style_override"]()
    assert (
        "--gpus-per-node=a100:1" in text
        and "--partition=gpu-short" in text
        and "--account=other-acct" in text
    )
    assert "--time=00:10:00" in text
    mb = CASES["microbench_profile"]()
    assert "--time=00:20:00" in mb and "--job-name=ftax-microbench" in mb
    assert '--predictions /home/example/frag-tax/predictions --out "$OUT/microbench-result.json"' in mb
    assert "predictions" in jobs.render_microbench(generic_profile())


def test_a_request_that_does_not_fit_is_refused() -> None:
    prof = load_profile(EXAMPLE)
    with pytest.raises(ProfileError, match="exceeds the 'gpu-short' limit"):
        jobs.render_env_check(prof, SlurmSettings(partition="gpu-short", time="02:00:00"))
    with pytest.raises(ProfileError, match="v100"):
        jobs.render_env_check(prof, SlurmSettings(gpu_type="v100"))


# -- the command --------------------------------------------------------------------------------------------------------
def test_cli_dry_run_prints_the_script() -> None:
    res = runner.invoke(app, ["submit", "env-check", "--dry-run", "--profile", str(EXAMPLE)])
    assert res.exit_code == 0, res.output
    assert res.output == CASES["env_check_profile"]()
    res = runner.invoke(app, ["submit", "microbench", "--dry-run", "--profile", str(EXAMPLE)])
    assert res.exit_code == 0 and res.output == CASES["microbench_profile"]()


def test_cli_slurm_overrides_and_usage_errors() -> None:
    res = runner.invoke(
        app,
        [
            "submit",
            "env-check",
            "--dry-run",
            "--profile",
            str(EXAMPLE),
            "--set",
            "slurm.partition=gpu-short",
            "--set",
            "slurm.time=00:10:00",
        ],
    )
    assert res.exit_code == 0 and "--partition=gpu-short" in res.output and "--time=00:10:00" in res.output
    for args, needle in [
        (["--config", "configs/hf_train.yaml"], "takes no --config"),
        (["--set", "run.steps=3"], "only takes slurm settings"),
        (["--set", "slurm.nope=1"], "invalid slurm setting"),
        (["--set", "slurm.time=soon"], "invalid slurm setting"),
    ]:
        res = runner.invoke(app, ["submit", "env-check", "--dry-run", "--profile", str(EXAMPLE), *args])
        assert res.exit_code == 2 and needle in plain(res.output), (args, res.output)
    res = runner.invoke(app, ["submit", "hf_train", "--dry-run"])
    assert res.exit_code == 2 and "needs --config" in plain(res.output)
    res = runner.invoke(app, ["submit", "nope", "--dry-run", "--config", "x"])
    assert res.exit_code == 2 and "env-check" in plain(res.output)
    res = runner.invoke(
        app,
        [
            "submit",
            "env-check",
            "--dry-run",
            "--profile",
            str(EXAMPLE),
            "--set",
            "slurm.partition=gpu-short",
            "--set",
            "slurm.time=09:00:00",
        ],
    )
    assert res.exit_code == 2 and "exceeds the 'gpu-short' limit" in res.output


def test_cli_submit_writes_the_script_and_calls_sbatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    sbatch = bindir / "sbatch"
    sbatch.write_text(f'#!/bin/sh\ncp "$2" "{tmp_path}/submitted.sbatch"\necho 4242\n')
    sbatch.chmod(sbatch.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.chdir(tmp_path)
    prof = tmp_path / "p.yaml"
    prof.write_text(yaml.safe_dump({"paths": {"trace_dir": str(tmp_path / "scratch")}}))
    res = runner.invoke(app, ["submit", "env-check", "--profile", str(prof)])
    assert res.exit_code == 0, res.output
    assert f"submitted job 4242; results will be in {tmp_path}/scratch/results/env-check/4242" in res.output
    script = tmp_path / "scratch" / "results" / "env-check" / "job.sbatch"
    assert script.read_text() == (tmp_path / "submitted.sbatch").read_text()
    assert (tmp_path / "slurm-logs").is_dir()  # Slurm will not create the directory of --output
    res = runner.invoke(app, ["submit", "microbench", "--profile", str(prof), "--out", str(tmp_path / "r")])
    assert (
        res.exit_code == 0 and (tmp_path / "r" / "microbench" / "job.sbatch").is_file()
    )  # an absolute --out is used as given


def test_the_sbatch_failure_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))  # no sbatch anywhere
    monkeypatch.chdir(tmp_path)
    res = runner.invoke(app, ["submit", "env-check"])
    assert res.exit_code != 0


def test_failure_codes_are_all_documented_in_the_runbook() -> None:
    doc = ROOT / "docs" / "first-cluster-session.md"
    if not doc.exists():
        pytest.skip("runbook not written yet")
    text = doc.read_text()
    missing = [c for c in FAILURES if f"`{c}`" not in text]
    assert missing == []
