"""The cluster profile: schema, error messages, discovery and the scripts rendered from it."""

from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.cluster.profile import (
    ClusterProfile,
    ProfileError,
    find_profile,
    generic_profile,
    load_profile,
    load_profile_or_generic,
    parse_profile,
    slurm_seconds,
)
from frag_tax.config.workloads import parse_config
from frag_tax.slurm.render import render_sbatch

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "cluster" / "profile.example.yaml"
GOLDEN = Path(__file__).parent / "data" / "golden"
CONFIGS = ROOT / "configs"
SHELLCHECK = shutil.which("shellcheck") or str(ROOT / ".venv/bin/shellcheck")


def example() -> dict[str, Any]:
    data = yaml.safe_load(EXAMPLE.read_text())
    assert isinstance(data, dict)
    return copy.deepcopy(data)


# -- the shipped example ------------------------------------------------------------------------
def test_example_profile_loads_and_is_complete() -> None:
    prof = load_profile(EXAMPLE)
    assert prof.slurm.partitions[0].name == "gpu" and prof.software.kind == "modules"
    assert prof.unknown_fields() == []  # the example states every fact the checks need


def _field_names(model: type[BaseModel]) -> set[str]:
    names: set[str] = set()
    for name, f in model.model_fields.items():
        names.add(name)
        ann = f.annotation
        for cand in [ann, *getattr(ann, "__args__", ())]:
            if isinstance(cand, type) and issubclass(cand, BaseModel):
                names |= _field_names(cand)
    return names


def test_every_profile_field_is_documented_in_the_example() -> None:
    text = EXAMPLE.read_text()
    missing = sorted(n for n in _field_names(ClusterProfile) if not re.search(rf"\b{n}\b", text))
    assert missing == []


def test_every_example_field_line_has_an_explanation() -> None:
    """'documented line by line': each `key: value` line carries a comment, or follows/precedes one."""
    lines = EXAMPLE.read_text().splitlines()
    bare = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not re.match(r"^[A-Za-z_]+:", stripped) or stripped.endswith(":"):
            continue
        near = " ".join(lines[max(0, i - 1) : i + 2])
        if "#" not in near:
            bare.append(stripped)
    assert bare == []


def test_local_profile_style_with_only_unknowns_loads_and_is_reported() -> None:
    prof = parse_profile({"profile_version": 1, "slurm": {"account": None, "partitions": []}})
    unknown = prof.unknown_fields()
    for needed in (
        "slurm.account",
        "slurm.partitions",
        "paths.cache_dir",
        "expected.torch",
        "expected.driver",
    ):
        assert needed in unknown
    assert prof.needs_prefetch() and not prof.offline_jobs()  # unknown internet: prefetch, but no env vars


def test_the_committed_tree_has_no_real_profile() -> None:
    tracked = subprocess.run(
        ["git", "ls-files", "cluster"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert tracked == ["cluster/profile.example.yaml"]
    assert (
        subprocess.run(
            ["git", "check-ignore", "-q", "cluster/anything.local.yaml"], cwd=ROOT, check=False
        ).returncode
        == 0
    )


# -- validation errors name the field and the fix -----------------------------------------------
def _bad(**patch: Any) -> dict[str, Any]:
    data = example()
    for dotted, value in patch.items():
        node = data
        *parents, last = dotted.split("__")
        for p in parents:
            node = node[p]
        node[last] = value
    return data


@pytest.mark.parametrize(
    ("data", "needles"),
    [
        (
            _bad(slurm__partitions=[{"name": "gpu", "max_time": "soon"}]),
            ["slurm.partitions.0.max_time", "HH:MM:SS"],
        ),
        (_bad(slurm__default_partition="nope"), ["default_partition", "'nope'", "partitions"]),
        (_bad(slurm__gres_style="weird"), ["slurm.gres_style"]),
        (_bad(software__modules=[], software__kind="modules"), ["software", "modules", "empty"]),
        (
            _bad(software__kind="venv", software__venv_path=None, software__modules=[]),
            ["venv_path", "missing"],
        ),
        (
            _bad(software__kind="container", software__modules=[], software__venv_path=None),
            ["container", "missing"],
        ),
        (_bad(paths__cache_dir='"/scratch/hf"'), ["paths.cache_dir", "quote"]),
        (_bad(launch__rdzv_port=80), ["launch.rdzv_port"]),
        (_bad(launch__network={"socket_ifname": "eth0; rm"}), ["socket_ifname"]),
        (_bad(slurm__account="a b"), ["slurm.account"]),
        (_bad(slurmm={}), ["slurmm", "unknown field", "profile.example.yaml"]),
        (_bad(profile_version=2), ["profile_version"]),
        (_bad(slurm__srun_extra_args=["--x=$(id)"]), ["srun_extra_args"]),
        (_bad(expected__torch=2.15), ["expected.torch"]),
    ],
)
def test_invalid_profiles_name_the_field_and_how_to_fix_it(data: dict[str, Any], needles: list[str]) -> None:
    with pytest.raises(ProfileError) as e:
        parse_profile(data, "test.yaml")
    msg = str(e.value)
    assert "test.yaml" in msg and "Fix the fields above" in msg
    for n in needles:
        assert n in msg, f"{n!r} not in:\n{msg}"


def test_file_level_errors(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="cannot read.*profile.example.yaml"):
        load_profile(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed")
    with pytest.raises(ProfileError, match="not valid YAML"):
        load_profile(bad)
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ProfileError, match="YAML mapping"):
        load_profile(bad)
    bad.write_text("")
    assert load_profile(bad) == generic_profile()  # an empty file is the generic profile


# -- discovery ------------------------------------------------------------------------------------
def test_profile_discovery_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FTAX_CLUSTER_PROFILE", raising=False)
    assert find_profile(cwd=tmp_path) is None
    local = tmp_path / "cluster" / "profile.local.yaml"
    local.parent.mkdir()
    local.write_text("profile_version: 1\n")
    assert find_profile(cwd=tmp_path) == local
    monkeypatch.setenv("FTAX_CLUSTER_PROFILE", "/env/p.yaml")
    assert find_profile(cwd=tmp_path) == Path("/env/p.yaml")
    assert find_profile("/flag/p.yaml", cwd=tmp_path) == Path("/flag/p.yaml")
    monkeypatch.delenv("FTAX_CLUSTER_PROFILE")
    monkeypatch.chdir(tmp_path)
    assert load_profile_or_generic() == generic_profile()


# -- Slurm syntax --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("style", "gpus", "gpu_type", "line"),
    [
        ("gpu_type_count", 4, "a100", "#SBATCH --gres=gpu:a100:4"),
        ("gpu_type_count", 4, None, "#SBATCH --gres=gpu:4"),
        ("gpu_count", 2, "a100", "#SBATCH --gres=gpu:2"),
        ("gpus_per_node_flag", 8, "h100", "#SBATCH --gpus-per-node=h100:8"),
        ("gpus_per_node_flag", 1, None, "#SBATCH --gpus-per-node=1"),
    ],
)
def test_gres_styles(style: str, gpus: int, gpu_type: str | None, line: str) -> None:
    prof = parse_profile({"slurm": {"gres_style": style}})
    assert prof.gres_lines(gpus, gpu_type) == [line]
    assert prof.gres_lines(0, gpu_type) == []


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("30", 1800),
        ("05:30", 330),
        ("01:00:00", 3600),
        ("2-00", 172800),
        ("1-12:30", 131400),
        ("1-01:02:03", 90123),
    ],
)
def test_slurm_seconds(text: str, seconds: int) -> None:
    assert slurm_seconds(text) == seconds


def test_check_request_finds_what_slurm_would_reject() -> None:
    prof = load_profile(EXAMPLE)
    ok = parse_config({"workload": "inference", "slurm": {"gpus_per_node": 4, "time": "02:00:00"}})
    assert prof.check_request(ok.slurm, "workload") == []
    bad = parse_config(
        {
            "workload": "inference",
            "slurm": {
                "gpus_per_node": 8,
                "nodes": 99,
                "time": "3-00:00:00",
                "gpu_type": "v100",
                "mem_gb": 9999,
                "cpus_per_task": 999,
            },
        }
    )
    problems = " | ".join(prof.check_request(bad.slurm, "workload"))
    for needle in ("v100", "8 GPUs per node", "99 nodes", "exceeds", "9999 GB", "999 CPUs"):
        assert needle in problems
    short = parse_config({"workload": "inference", "slurm": {"partition": "gpu-short"}})
    assert prof.check_request(short.slurm, "env_check") == []  # the 5 minute default fits a 1 hour limit
    long_default = parse_config(
        {"workload": "inference", "slurm": {"partition": "gpu-short", "time": "02:00:00"}}
    )
    assert "limit 01:00:00" in " ".join(prof.check_request(long_default.slurm, "workload"))
    unknown_part = parse_config({"workload": "inference", "slurm": {"partition": "elsewhere"}})
    assert prof.check_request(unknown_part.slurm, "workload") == []  # not described: nothing to compare


def test_rebase_output_goes_under_trace_dir_only_for_relative_paths() -> None:
    prof = load_profile(EXAMPLE)
    assert prof.rebase_output("results/x") == Path("/scratch/example/frag-tax-runs/results/x")
    assert prof.rebase_output("/abs/x") == Path("/abs/x")
    assert generic_profile().rebase_output("results/x") == Path("results/x")


# -- scripts rendered from a profile --------------------------------------------------------------
def workload_cfg(workload: str, **slurm: Any) -> Any:
    data = yaml.safe_load((CONFIGS / f"{workload}.yaml").read_text())
    data["slurm"] = {**data.get("slurm", {}), **slurm}
    return parse_config(data)


def with_profile(**patch: Any) -> ClusterProfile:
    data = example()
    for dotted, value in patch.items():
        node = data
        *parents, last = dotted.split("__")
        for p in parents:
            node = node[p]
        node[last] = value
    return parse_profile(data, "patched")


PROFILE_CASES: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
    # name: (workload, slurm overrides, profile patch)
    "profile_hf_single_gpu": ("hf_train", {"gpus_per_node": 1}, {}),
    "profile_fsdp_multi_gpu": ("fsdp", {"gpus_per_node": 4}, {}),
    "profile_fsdp_multi_node": ("fsdp", {"nodes": 2, "gpus_per_node": 4, "rdzv_port": 29555}, {}),
    "profile_fsdp_srun_launcher_ifname": (
        "fsdp",
        {"nodes": 2, "gpus_per_node": 4},
        {
            "launch__launcher": "srun",
            "launch__network": {"socket_ifname": "ib0", "extra_env": {"NCCL_IB_HCA": "mlx5"}},
        },
    ),
    "profile_hf_apptainer": (
        "hf_train",
        {},
        {
            "software__kind": "container",
            "software__modules": [],
            "software__venv_path": None,
            "software__container": {
                "runtime": "apptainer",
                "image": "/scratch/example/frag-tax.sif",
                "binds": ["/scratch/example:/scratch/example"],
            },
        },
    ),
    "profile_fsdp_enroot_multi_node": (
        "fsdp",
        {"nodes": 2, "gpus_per_node": 4},
        {
            "software__kind": "container",
            "software__modules": [],
            "software__venv_path": None,
            "software__container": {
                "runtime": "enroot",
                "image": "nvcr.io#nvidia/pytorch:24.05-py3",
                "binds": ["/scratch/example:/scratch/example"],
            },
        },
    ),
    "profile_hf_flag_style_online": (
        "hf_train",
        {},
        {
            "slurm__gres_style": "gpus_per_node_flag",
            "slurm__srun_extra_args": ["--cpus-per-task=8"],
            "paths__compute_internet": True,
            "paths__cache_dir": None,
        },
    ),
}


def render_case(case: str) -> str:
    workload, slurm, patch = PROFILE_CASES[case]
    return render_sbatch(
        workload_cfg(workload, **slurm), f"results/{workload}/config.yaml", "run-1", with_profile(**patch)
    )


@pytest.mark.parametrize("case", sorted(PROFILE_CASES))
def test_profile_golden_scripts(case: str) -> None:
    text = render_case(case)
    path = GOLDEN / f"{case}.sbatch"
    if os.environ.get("FTAX_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{case} differs from {path}; set FTAX_UPDATE_GOLDEN=1 to refresh"


@pytest.mark.parametrize("case", sorted(PROFILE_CASES))
def test_profile_scripts_pass_shellcheck(case: str, tmp_path: Path) -> None:
    f = tmp_path / "job.sbatch"
    f.write_text(render_case(case))
    res = subprocess.run([SHELLCHECK, "-s", "bash", str(f)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_profile_values_reach_the_script() -> None:
    text = render_case("profile_hf_single_gpu")
    for line in (
        "#SBATCH --account=example-account",
        "#SBATCH --partition=gpu",
        "#SBATCH --gres=gpu:a100:1",
        "#SBATCH --time=01:00:00",
        "module load cuda/12.4",
        "source /scratch/example/frag-tax-venv/bin/activate",
        "export HF_HOME=/scratch/example/hf",
        "export HF_HUB_OFFLINE=1",
    ):
        assert line in text
    assert "#SBATCH --mem" not in text  # a profile fact never becomes a request on its own


def test_job_settings_override_the_profile() -> None:
    cfg = workload_cfg(
        "hf_train", account="other-acct", partition="gpu-short", time="00:30:00", modules=["m/1"]
    )
    text = render_sbatch(cfg, "c.yaml", "r", load_profile(EXAMPLE))
    assert "--account=other-acct" in text and "--partition=gpu-short" in text and "--time=00:30:00" in text
    assert "module load m/1" in text and "cuda/12.4" not in text


def test_a_request_that_does_not_fit_the_profile_is_refused() -> None:
    cfg = workload_cfg("fsdp", gpus_per_node=16)
    with pytest.raises(ProfileError, match="16 GPUs per node"):
        render_sbatch(cfg, "c.yaml", "r", load_profile(EXAMPLE))


def test_the_default_time_comes_from_the_profile_per_job_type() -> None:
    prof = parse_profile({"slurm": {"time_limits": {"workload": "03:00:00"}}})
    cfg = parse_config({"workload": "inference"})
    assert "--time=03:00:00" in render_sbatch(cfg, "c.yaml", "r", prof)
    assert "--time=01:00:00" in render_sbatch(cfg, "c.yaml", "r")  # generic profile


def test_apptainer_and_enroot_wrap_the_launch() -> None:
    apptainer = render_case("profile_hf_apptainer")
    assert (
        "srun apptainer exec --nv --bind /scratch/example:/scratch/example /scratch/example/frag-tax.sif python -m"
        in apptainer
    )
    assert "module load" not in apptainer and "activate" not in apptainer
    enroot = render_case("profile_fsdp_enroot_multi_node")
    assert "--container-image=nvcr.io#nvidia/pytorch:24.05-py3" in enroot
    assert "--container-mounts=/scratch/example:/scratch/example" in enroot and "srun " in enroot


def test_srun_launcher_sets_rank_variables_inside_each_task() -> None:
    text = render_case("profile_fsdp_srun_launcher_ifname")
    assert "--ntasks-per-node=4" in text and "SLURM_PROCID" in text and "torchrun" not in text
    assert "export NCCL_SOCKET_IFNAME=ib0" in text and "export NCCL_IB_HCA=mlx5" in text
    assert "export MASTER_ADDR=$HEAD_NODE" in text


def test_nothing_cluster_specific_is_hard_coded_in_the_renderer() -> None:
    """Site facts live in the profile: the renderer source names no scheduler syntax of its own except
    through the profile's helpers, and no environment variable of a site."""
    src = (ROOT / "src" / "frag_tax" / "slurm" / "render.py").read_text()
    for forbidden in ("--gres", "scontrol", "NCCL_IB", "/scratch", "/home/"):
        assert forbidden not in src, forbidden
    assert not re.search(r"\bgpu:", src)  # the GPU request string is built by the profile


# -- the command line -----------------------------------------------------------------------------
def test_cli_submit_dry_run_uses_the_profile(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        [
            "submit",
            "hf_train",
            "--config",
            str(CONFIGS / "hf_train.yaml"),
            "--dry-run",
            "--profile",
            str(EXAMPLE),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "--account=example-account" in res.output and "module load cuda/12.4" in res.output
    assert "mkdir -p slurm-logs /scratch/example/frag-tax-runs/results/hf_train" in res.output


def test_cli_reports_a_bad_profile_without_a_traceback(tmp_path: Path) -> None:
    bad = tmp_path / "p.yaml"
    bad.write_text("slurm: {gres_style: nonsense}\n")
    res = CliRunner().invoke(
        app,
        [
            "submit",
            "hf_train",
            "--config",
            str(CONFIGS / "hf_train.yaml"),
            "--dry-run",
            "--profile",
            str(bad),
        ],
    )
    assert res.exit_code == 2 and "slurm.gres_style" in res.output and "Traceback" not in res.output
    res = CliRunner().invoke(
        app,
        [
            "submit",
            "fsdp",
            "--config",
            str(CONFIGS / "fsdp.yaml"),
            "--dry-run",
            "--profile",
            str(EXAMPLE),
            "--set",
            "slurm.gpus_per_node=16",
        ],
    )
    assert res.exit_code == 2 and "16 GPUs per node" in res.output


def test_cli_sweep_dry_run_uses_the_profile(tmp_path: Path) -> None:
    sweep = tmp_path / "s.yaml"
    sweep.write_text("name: s\ngrid:\n  batch_size: [1, 2]\n")
    res = CliRunner().invoke(
        app,
        [
            "submit",
            "hf_train",
            "--config",
            str(CONFIGS / "hf_train.yaml"),
            "--sweep",
            str(sweep),
            "--dry-run",
            "--out",
            "results/s",
            "--profile",
            str(EXAMPLE),
        ],
    )
    assert res.exit_code == 0, res.output
    assert res.output.count("--account=example-account") == 2


def test_srun_launcher_requests_one_task_per_gpu_in_the_header() -> None:
    """Regression (review): the header said --ntasks-per-node=1 while the step ran 4 tasks per node."""
    text = render_case("profile_fsdp_srun_launcher_ifname")
    assert "#SBATCH --ntasks-per-node=4" in text and "srun --ntasks-per-node=4" in text
    torchrun = render_case("profile_fsdp_multi_node")
    assert "#SBATCH --ntasks-per-node=1" in torchrun  # one torchrun per node
