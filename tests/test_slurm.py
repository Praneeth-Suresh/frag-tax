"""Slurm rendering: golden files, shellcheck, validation, sweeps and ``--dry-run``."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.config.workloads import WORKLOADS, load_config, parse_config
from frag_tax.slurm import sweep as sweep_mod
from frag_tax.slurm.render import job_kind, render_sbatch
from frag_tax.slurm.sweep import (
    SweepSpec,
    expand_sweep,
    load_manifest,
    manifest_trace_dirs,
    submit_sweep,
)

GOLDEN = Path(__file__).parent / "data" / "golden"
CONFIGS = Path(__file__).resolve().parent.parent / "configs"
SHELLCHECK = shutil.which("shellcheck") or str(
    Path(__file__).resolve().parent.parent / ".venv/bin/shellcheck"
)

SITE = {
    "account": "proj-123",
    "partition": "gpu",
    "qos": "normal",
    "gpu_type": "a100",
    "mem_gb": 128,
    "constraint": "ib",
    "modules": ["cuda/12.4", "python/3.11"],
    "venv": "/opt/venvs/ftax",
    "setup_commands": ["export HF_HOME=/scratch/hf"],
    "extra_sbatch": ["#SBATCH --exclusive"],
}

CASES: dict[str, tuple[str, dict[str, Any]]] = {
    "hf_train_single_gpu": (
        "hf_train",
        {
            "slurm": {**SITE, "job_name": "ftax-hf", "time": "01:30:00"},
            "alloc": {"conf": "expandable_segments:True"},
        },
    ),
    "inference_minimal": ("inference", {"slurm": {"job_name": "ftax-inf"}}),
    "lora_single_gpu": ("lora_swap", {"slurm": {**SITE, "gpu_type": None}}),
    "fsdp_multi_gpu": ("fsdp", {"slurm": {**SITE, "gpus_per_node": 4, "job_name": "ftax-fsdp"}}),
    "fsdp_multi_node": (
        "fsdp",
        {"slurm": {**SITE, "nodes": 2, "gpus_per_node": 8, "rdzv_port": 29555}},
    ),
}


def render(case: str) -> str:
    workload, over = CASES[case]
    data = yaml.safe_load((CONFIGS / f"{workload}.yaml").read_text())
    for k, v in over.items():
        data[k] = {**data.get(k, {}), **v}
    cfg = parse_config(data)
    return render_sbatch(cfg, f"results/{workload}/config.yaml", "run-1")


@pytest.mark.parametrize("case", sorted(CASES))
def test_golden(case: str) -> None:
    text = render(case)
    path = GOLDEN / f"{case}.sbatch"
    if os.environ.get("FTAX_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{case} differs from {path}; set FTAX_UPDATE_GOLDEN=1 to refresh"


@pytest.mark.parametrize("case", sorted(CASES))
def test_shellcheck(case: str, tmp_path: Path) -> None:
    f = tmp_path / "job.sbatch"
    f.write_text(render(case))
    res = subprocess.run([SHELLCHECK, "-s", "bash", str(f)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_job_kinds_and_nothing_cluster_specific_by_default() -> None:
    kinds = {
        c: job_kind(
            parse_config(
                {
                    **yaml.safe_load((CONFIGS / f"{CASES[c][0]}.yaml").read_text()),
                    **{
                        k: {
                            **yaml.safe_load((CONFIGS / f"{CASES[c][0]}.yaml").read_text()).get(k, {}),
                            **v,
                        }
                        for k, v in CASES[c][1].items()
                    },
                }
            )
        )
        for c in CASES
    }
    assert kinds["hf_train_single_gpu"] == "single_gpu" and kinds["fsdp_multi_gpu"] == "multi_gpu"
    assert kinds["fsdp_multi_node"] == "multi_node"
    minimal = render("inference_minimal")
    for forbidden in ("--account", "--partition", "--qos", "module load", "activate"):
        assert forbidden not in minimal
    assert "srun torchrun" in render("fsdp_multi_node") and "--rdzv_endpoint" in render("fsdp_multi_node")
    assert "torchrun --standalone --nproc_per_node=4" in render("fsdp_multi_gpu")


@pytest.mark.parametrize(
    "bad",
    [
        {"job_name": "x; rm -rf /"},
        {"account": "$(whoami)"},
        {"time": "soon"},
        {"modules": ["a b"]},
        {"extra_sbatch": ["rm -rf /"]},
        {"gpu_type": "a100\nfoo"},
        {"nodes": 0},
    ],
)
def test_slurm_settings_reject_injection(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        parse_config({"workload": "inference", "slurm": bad})


def test_unknown_config_keys_are_errors() -> None:
    with pytest.raises(ValidationError):
        parse_config({"workload": "inference", "batchsize": 3})
    with pytest.raises(ValidationError):
        parse_config({"workload": "nope"})


def test_paths_with_spaces_are_quoted() -> None:
    cfg = parse_config({"workload": "inference", "run": {"out_dir": "my results/a$b;c"}})
    text = render_sbatch(cfg, "my results/config.yaml")
    assert "'my results/config.yaml'" in text and "'my results/a$b;c'" in text


@pytest.mark.parametrize("workload", WORKLOADS)
def test_cli_dry_run_for_every_workload(workload: str) -> None:
    res = CliRunner().invoke(
        app, ["submit", workload, "--config", str(CONFIGS / f"{workload}.yaml"), "--dry-run"]
    )
    assert res.exit_code == 0, res.output
    assert res.output.startswith("#!/usr/bin/env bash") and "frag_tax.workloads.run" in res.output


def write_sweep(tmp_path: Path) -> Path:
    spec = {
        "name": "alloc-x-batch",
        "grid": {"alloc.conf": ["", "expandable_segments:True"], "batch_size": [2, 4]},
    }
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(spec))
    return p


def test_sweep_expands_the_cartesian_product_and_dry_run_prints_every_script(
    tmp_path: Path,
) -> None:
    sp = write_sweep(tmp_path)
    res = CliRunner().invoke(
        app,
        [
            "submit",
            "hf_train",
            "--config",
            str(CONFIGS / "hf_train.yaml"),
            "--sweep",
            str(sp),
            "--out",
            str(tmp_path / "out"),
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert res.output.count("#!/usr/bin/env bash") == 4
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in res.output
    assert not (tmp_path / "out").exists()  # dry run writes nothing


def test_sweep_submit_writes_manifest_and_collects_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = iter(range(100, 200))
    monkeypatch.setattr(sweep_mod, "run_sbatch", lambda path: str(next(jobs)))
    spec = SweepSpec(
        name="s",
        base=CONFIGS / "inference.yaml",
        grid={"batch_size": [1, 2, 3]},
        workload="inference",
    )
    m = submit_sweep(spec, tmp_path, dry_run=False)
    assert [e["job_id"] for e in m["entries"]] == ["100", "101", "102"]
    path = tmp_path / "manifest-s.json"
    again = load_manifest(path)
    assert again["name"] == "s" and len(again["entries"]) == 3
    e0 = again["entries"][0]
    assert Path(e0["config_path"]).exists() and Path(e0["script_path"]).read_text().startswith(
        "#!/usr/bin/env bash"
    )
    assert yaml.safe_load(Path(e0["config_path"]).read_text())["batch_size"] == 1
    (Path(e0["out_dir"]) / "trace_rank0.ftrace").mkdir()
    assert manifest_trace_dirs(again) == [Path(e0["out_dir"]) / "trace_rank0.ftrace"]
    path.write_text(json.dumps({"manifest_version": 99}))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_expand_validates_every_grid_point(tmp_path: Path) -> None:
    spec = SweepSpec(
        name="bad", base=CONFIGS / "inference.yaml", grid={"batch_size": [0]}, workload="inference"
    )
    with pytest.raises(ValidationError):
        expand_sweep(spec, tmp_path)


def test_run_sbatch_reports_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("sbatch: command not found")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(RuntimeError, match="sbatch failed"):
        sweep_mod.run_sbatch("x.sbatch")

    class R:
        stdout = "12345;cluster\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert sweep_mod.run_sbatch("x.sbatch") == "12345"


def test_cli_submit_single_writes_files_and_calls_sbatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep_mod, "run_sbatch", lambda path: "777")
    monkeypatch.setattr("frag_tax.slurm.sweep.run_sbatch", lambda path: "777")
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(
        app,
        [
            "submit",
            "lora_swap",
            "--config",
            str(CONFIGS / "lora_swap.yaml"),
            "--set",
            f'run.out_dir="{tmp_path}/run"',
            "--set",
            "run.steps=7",
        ],
    )
    assert res.exit_code == 0 and "submitted job 777" in res.output, res.output
    cfg = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())
    assert cfg["run"]["steps"] == 7 and (tmp_path / "run" / "job.sbatch").exists()
    assert (tmp_path / "slurm-logs").is_dir()  # Slurm does not create the --output directory itself
    bad = CliRunner().invoke(app, ["submit", "nope", "--config", str(CONFIGS / "lora_swap.yaml")])
    assert bad.exit_code != 0


def test_load_config_overrides_and_workload_default(tmp_path: Path) -> None:
    f = tmp_path / "c.yaml"
    f.write_text("batch_size: 3\n")
    cfg = load_config(f, {"run.steps": 4, "alloc.conf": "expandable_segments:True"}, workload="inference")
    assert cfg.workload == "inference" and cfg.run.steps == 4 and cfg.alloc.conf == "expandable_segments:True"


def test_sweep_keeps_the_users_job_name_prefix(tmp_path: Path) -> None:
    """Regression: expand_sweep replaced slurm.job_name with 'ftax-NNN'."""
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"workload": "inference", "slurm": {"job_name": "mystudy"}}))
    spec = SweepSpec(name="s", base=base, grid={"batch_size": [1, 2]})
    names = [e["config"]["slurm"]["job_name"] for e in expand_sweep(spec, tmp_path)]
    assert names == ["mystudy-000", "mystudy-001"]


def test_override_quotes_are_stripped_so_no_quote_named_directories_appear(tmp_path: Path) -> None:
    """Regression: smoke output once landed in directories literally named '"/tmp/smoke_..."'."""
    from frag_tax.config.workloads import parse_overrides

    got = parse_overrides(
        ['run.out_dir="/tmp/x"', "run.out_dir2=/tmp/y", "run.steps=3", "alloc.conf=a:True", "flag=true"]
    )
    assert got == {
        "run.out_dir": "/tmp/x",
        "run.out_dir2": "/tmp/y",
        "run.steps": 3,
        "alloc.conf": "a:True",
        "flag": True,
    }
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_overrides(["nokey"])
    cfg = load_config(CONFIGS / "inference.yaml", parse_overrides(['run.out_dir="%s"' % (tmp_path / "o")]))
    assert str(cfg.run.out_dir) == str(tmp_path / "o")


@pytest.mark.parametrize(
    "field",
    ["run.out_dir", "slurm.log_dir", "slurm.venv"],
)
@pytest.mark.parametrize("bad", ['"/tmp/smoke_fsdp"', "'/tmp/x'", '/tmp/a"b', "/tmp/`id`", "/tmp/a\nb"])
def test_path_fields_reject_quote_characters(field: str, bad: str) -> None:
    """Regression: a value like ``"/tmp/smoke_fsdp"`` with its quotes kept is a *relative* path whose
    first component is ``"``, so smoke runs wrote a tree named ``"/tmp/smoke_*"`` into the repository."""
    from pydantic import ValidationError

    from frag_tax.config.workloads import parse_config

    section, key = field.split(".")
    with pytest.raises(ValidationError, match="quote|control"):
        parse_config({"workload": "inference", section: {key: bad}})


@pytest.mark.parametrize(
    ("override", "want"),
    [
        ('run.out_dir="/tmp/x"', "/tmp/x"),
        ("run.out_dir='/tmp/x'", "/tmp/x"),  # single quotes are not JSON; they used to survive
        ("run.out_dir=/tmp/x", "/tmp/x"),
        ("run.out_dir=it's", "it's"),  # an apostrophe inside a value is not a wrapping quote
        ("run.out_dir='", "'"),
    ],
)
def test_overrides_unwrap_one_level_of_matching_quotes(override: str, want: str) -> None:
    from frag_tax.config.workloads import parse_overrides

    assert parse_overrides([override])["run.out_dir"] == want


def test_a_quoted_path_in_a_yaml_config_is_rejected_not_created(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("workload: inference\nrun:\n  out_dir: '\"/tmp/smoke_inference\"'\n")
    with pytest.raises(ValueError, match="quote"):
        load_config(cfg)
    assert not (tmp_path / '"').exists()


def test_the_repository_ignores_and_does_not_track_quote_named_directories() -> None:
    import subprocess

    root = Path(__file__).resolve().parent.parent
    tracked = (
        subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
        .stdout.decode()
        .split("\0")
    )
    assert [t for t in tracked if '"' in t or "'" in t] == []
    for name in (
        '"/tmp/smoke_fsdp"/x',
        '"/tmp/smoke_hf_train"/x',
        '"/tmp/smoke_inference"/x',
        '"/tmp/smoke_lora_swap"/x',
    ):
        r = subprocess.run(["git", "check-ignore", "-q", "--no-index", name], cwd=root, check=False)
        assert r.returncode == 0, f"{name} is not git-ignored"
