"""Login-node preflight (Python and bash) and ``prefetch``, tested against canned Slurm output and failures."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from frag_tax.cli.main import app
from frag_tax.cluster import assets as assets_mod
from frag_tax.cluster import preflight as pf
from frag_tax.cluster.assets import Asset, AssetError, RemoteFile
from frag_tax.cluster.preflight import Check, CmdResult, Status, SystemProbe
from frag_tax.cluster.profile import ClusterProfile, parse_profile

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "preflight.sh"
SHELLCHECK = shutil.which("shellcheck") or str(ROOT / ".venv/bin/shellcheck")

SINFO_OK = (
    "gpu*|up|1-00:00:00|8|gpu:a100:4(S:0-1)\n"
    "gpu-short|up|01:00:00|2|gpu:a100:4(S:0-1)\n"
    "cpu|up|infinite|40|(null)\n"
)
SACCT_OK = "example-account\nother-account\n"


# -- parsing --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("gpu:a100:4(S:0-1)", {"a100": 4}),
        ("gpu:a100:4,gpu:h100:2", {"a100": 4, "h100": 2}),
        ("gpu:4", {None: 4}),
        ("(null)", {}),
        ("", {}),
        ("gpu:a100:2,gpu:a100:8", {"a100": 8}),
        ("gpu:1g.5gb:7(S:0)", {"1g.5gb": 7}),
        ("shard:a100:8,gpu:a100:4", {"a100": 4}),
        ("gres/gpu", {}),
    ],
)
def test_parse_gres(text: str, want: dict[str | None, int]) -> None:
    assert pf.parse_gres(text) == want


def test_parse_sinfo_merges_lines_of_one_partition() -> None:
    text = "gpu*|up|1-00:00:00|6|gpu:a100:4\ngpu*|up|1-00:00:00|2|gpu:a100:8\nbroken line\ncpu|down|infinite|3|(null)\n"
    parts = pf.parse_sinfo(text)
    assert set(parts) == {"gpu", "cpu"}
    assert parts["gpu"].nodes == 8 and parts["gpu"].gpus == {"a100": 8} and parts["gpu"].up
    assert not parts["cpu"].up and parts["cpu"].time_limit == "infinite"


# -- a scripted machine for the pure checks ------------------------------------------------------------------
class FakeProbe:
    """Canned answers keyed by the command's first words."""

    def __init__(self, **over: Any) -> None:
        self.answers: dict[str, CmdResult] = {
            "sinfo": CmdResult(0, SINFO_OK),
            "squeue": CmdResult(0, ""),
            "sacctmgr": CmdResult(0, SACCT_OK),
        }
        self.dirs: dict[str, float] = {}
        self.files: set[str] = set()
        self.unwritable: set[str] = set()
        self.made: list[str] = []
        self.modules_fail: set[str] = set()
        self.imports: dict[str, tuple[bool, str]] = {"frag_tax": (True, "0.1.0"), "torch": (True, "2.15.0")}
        self.python = (3, 12, 3)
        self.commands: list[list[str]] = []
        self.login = "alice"
        for k, v in over.items():
            setattr(self, k, v)

    def run(self, cmd: Sequence[str]) -> CmdResult:
        self.commands.append(list(cmd))
        if cmd[0] == "bash" and "module load" in cmd[2]:
            bad = [m for m in self.modules_fail if f"module load {m}" in cmd[2]]
            return CmdResult(1, "", f"Lmod error: unknown module {bad[0]}") if bad else CmdResult(0)
        if cmd[0] == "bash":
            return self.answers.get("bash:" + cmd[2].split()[0], CmdResult(0))
        return self.answers.get(cmd[0], CmdResult(127, "", f"{cmd[0]}: command not found"))

    def user(self) -> str | None:
        return self.login

    def exists(self, path: str) -> bool:
        return path in self.dirs or path in self.files

    def is_dir(self, path: str) -> bool:
        return path in self.dirs

    def writable_ancestor(self, path: str) -> bool:
        return not any(path.startswith(u) for u in self.unwritable)

    def free_gb(self, path: str) -> float | None:
        return self.dirs.get(path, 500.0)

    def make_dirs(self, path: str) -> None:
        self.made.append(path)
        self.dirs[path] = 500.0

    def python_version(self) -> tuple[int, int, int]:
        return self.python

    def import_module(self, name: str) -> tuple[bool, str]:
        return self.imports[name]


PROFILE_DATA: dict[str, Any] = {
    "slurm": {
        "account": "example-account",
        "partitions": [
            {"name": "gpu", "gpu_type": "a100", "gpus_per_node": 4, "max_time": "24:00:00", "nodes": 8},
            {"name": "gpu-short", "gpu_type": "a100", "gpus_per_node": 4, "max_time": "01:00:00"},
        ],
        "default_partition": "gpu",
    },
    "software": {"kind": "modules", "modules": ["cuda/12.4", "python/3.11"], "venv_path": "/v/venv"},
    "paths": {
        "project_dir": "/p/proj",
        "scratch_dir": "/p/scratch",
        "trace_dir": "/p/scratch/runs",
        "cache_dir": "/p/scratch/hf",
        "compute_internet": False,
        "min_free_gb": 20,
    },
    "expected": {"torch": "2.15.0", "cuda": "12.4", "driver": "550", "python": "3.11"},
}


def profile(**patch: Any) -> ClusterProfile:
    data = {k: dict(v) for k, v in PROFILE_DATA.items()}
    for dotted, value in patch.items():
        section, key = dotted.split("__")
        data[section][key] = value
    return parse_profile(data, "test")


def good_probe(**over: Any) -> FakeProbe:
    p = FakeProbe(**over)
    p.dirs = {"/p/proj": 300.0, "/p/scratch": 900.0, "/p/scratch/runs": 900.0, "/p/scratch/hf": 900.0}
    p.files = {"/v/venv/bin/activate"}
    return p


def by_name(checks: Sequence[Check]) -> dict[str, Check]:
    out: dict[str, Check] = {}
    for c in checks:
        out.setdefault(c.name, c)
    return out


def statuses(checks: Sequence[Check]) -> dict[str, str]:
    return {name: c.status.value for name, c in by_name(checks).items()}


CACHED = Asset("Qwen/Qwen2.5-0.5B", "model", ("hf_train.yaml",))


def make_cache(root: Path, asset: Asset = CACHED) -> None:
    snap = root / "hub" / asset.cache_folder / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")


def test_everything_in_order_is_all_pass(tmp_path: Path) -> None:
    make_cache(tmp_path)
    prof = profile(paths__cache_dir=str(tmp_path))
    probe = good_probe()
    probe.dirs[str(tmp_path)] = 900.0
    checks = pf.run_preflight(probe, prof, [CACHED])
    assert {c.status for c in checks} == {Status.PASS}, pf.render(checks)
    names = {c.name for c in checks}
    assert {
        "slurm",
        "account",
        "partition:gpu",
        "gres",
        "module:cuda/12.4",
        "venv",
        "dir:cache",
        "python",
        "torch",
    } <= names
    text = pf.render(checks)
    assert "READY: no FAIL lines." in text and "0 WARN, 0 FAIL" in text


# -- Slurm -----------------------------------------------------------------------------------------------------
def test_sinfo_missing_fails_and_skips_the_scheduler_checks() -> None:
    probe = good_probe()
    probe.answers.pop("sinfo")
    checks = pf.run_preflight(probe, profile())
    st = statuses(checks)
    assert st["slurm"] == "FAIL" and "command not found" in by_name(checks)["slurm"].message
    assert "account" not in st and not any(n.startswith("partition:") for n in st)
    assert "NOT READY" in pf.render(checks)


def test_squeue_failure_is_reported_after_trying_the_user_form() -> None:
    probe = good_probe()
    probe.answers["squeue"] = CmdResult(1, "", "slurm_load_jobs error: Unable to contact slurm controller")
    checks, _ = pf.check_slurm(probe)
    assert checks[0].status is Status.FAIL and "Unable to contact" in checks[0].message
    assert sum(1 for c in probe.commands if c[0] == "squeue") == 2  # --me, then -u alice
    assert ["squeue", "-h", "-o", "%i", "-u", "alice"] in probe.commands
    probe2 = good_probe(login=None)
    probe2.answers["squeue"] = CmdResult(1)
    assert pf.check_slurm(probe2)[0][0].message == "squeue failed: exit status 1"
    assert sum(1 for c in probe2.commands if c[0] == "squeue") == 1  # no user to retry with


def test_squeue_old_slurm_without_me_flag_falls_back() -> None:
    calls: list[list[str]] = []

    class Old(FakeProbe):
        def run(self, cmd: Sequence[str]) -> CmdResult:
            calls.append(list(cmd))
            if cmd[0] == "squeue" and "--me" in cmd:
                return CmdResult(1, "", "unrecognized option '--me'")
            return super().run(cmd)

    checks, parts = pf.check_slurm(Old())
    assert checks[0].status is Status.PASS and "gpu" in parts


# -- account ---------------------------------------------------------------------------------------------------
def test_account_checks() -> None:
    ok = pf.check_account(good_probe(), profile())
    assert ok[0].status is Status.PASS
    wrong = pf.check_account(good_probe(), profile(slurm__account="nope"))
    assert wrong[0].status is Status.FAIL and "example-account, other-account" in wrong[0].message
    blocked = good_probe()
    blocked.answers["sacctmgr"] = CmdResult(1, "", "sacctmgr: error: Access/permission denied")
    c = pf.check_account(blocked, profile())[0]
    assert c.status is Status.WARN and "permission denied" in c.message and "administrator" in c.fix
    missing = good_probe()
    missing.answers.pop("sacctmgr")
    assert pf.check_account(missing, profile())[0].status is Status.WARN
    none = pf.check_account(good_probe(), parse_profile({}))
    assert none[0].status is Status.WARN and "skipped" in none[0].message
    probe = good_probe()
    pf.check_account(probe, profile())
    assert ["sacctmgr", "-n", "-P", "show", "assoc", "user=alice", "format=account"] in probe.commands


# -- partitions and the GPU request ---------------------------------------------------------------------------------
def test_partition_checks_success_and_each_failure() -> None:
    _, parts = pf.check_slurm(good_probe())
    ok = pf.check_partitions(profile(), parts)
    assert statuses(ok) == {"partition:gpu": "PASS", "partition:gpu-short": "PASS"}

    missing = parse_profile({"slurm": {"partitions": [{"name": "ghost"}]}})
    c = pf.check_partitions(missing, parts)[0]
    assert c.status is Status.FAIL and "available: cpu, gpu, gpu-short" in c.message

    wrong_type = parse_profile({"slurm": {"partitions": [{"name": "gpu", "gpu_type": "h100"}]}})
    st = statuses(pf.check_partitions(wrong_type, parts))
    assert st["gpu-type:gpu"] == "FAIL"

    too_many = parse_profile(
        {"slurm": {"partitions": [{"name": "gpu", "gpu_type": "a100", "gpus_per_node": 8}]}}
    )
    c = by_name(pf.check_partitions(too_many, parts))["gpu-count:gpu"]
    assert c.status is Status.FAIL and "sinfo shows 4" in c.message

    wrong_limit = parse_profile({"slurm": {"partitions": [{"name": "gpu", "max_time": "12:00:00"}]}})
    c = by_name(pf.check_partitions(wrong_limit, parts))["time-limit:gpu"]
    assert c.status is Status.WARN and "sinfo says 1-00:00:00" in c.message
    infinite = parse_profile({"slurm": {"partitions": [{"name": "cpu", "max_time": "10:00:00"}]}})
    assert "time-limit:cpu" not in statuses(pf.check_partitions(infinite, parts))
    garbled = pf.parse_sinfo("gpu|up|weird|1|gpu:a100:1\n")
    assert statuses(pf.check_partitions(wrong_limit, garbled))["time-limit:gpu"] == "WARN"

    down = pf.parse_sinfo("gpu|down*|1-00:00:00|1|gpu:a100:4\n")
    assert statuses(
        pf.check_partitions(parse_profile({"slurm": {"partitions": [{"name": "gpu"}]}}), down)
    ) == {"partition:gpu": "WARN"}

    assert pf.check_partitions(parse_profile({}), parts)[0].status is Status.WARN


def test_gres_request_validity() -> None:
    _, parts = pf.check_slurm(good_probe())
    ok = pf.check_gres(profile(), parts)[0]
    assert ok.status is Status.PASS and "--gres=gpu:a100:1" in ok.message
    flag = parse_profile(
        {"slurm": {"gres_style": "gpus_per_node_flag", "partitions": [{"name": "gpu", "gpu_type": "a100"}]}}
    )
    assert "--gpus-per-node=a100:1" in pf.check_gres(flag, parts)[0].message
    wrong = parse_profile({"slurm": {"partitions": [{"name": "gpu", "gpu_type": "h100"}]}})
    c = pf.check_gres(wrong, parts)[0]
    assert c.status is Status.FAIL and "--gres=gpu:h100:1 is not valid" in c.message and "a100x4" in c.message
    untyped = parse_profile(
        {"slurm": {"gres_style": "gpu_count", "partitions": [{"name": "gpu", "gpu_type": "h100"}]}}
    )
    assert (
        pf.check_gres(untyped, parts)[0].status is Status.PASS
    )  # no type in the request: nothing to mismatch
    cpu_only = parse_profile({"slurm": {"partitions": [{"name": "cpu"}]}})
    assert pf.check_gres(cpu_only, parts)[0].status is Status.FAIL
    assert (
        pf.check_gres(parse_profile({"slurm": {"partitions": [{"name": "ghost"}, {"name": "x"}]}}), parts)[
            0
        ].status
        is Status.WARN
    )
    ghost = parse_profile({"slurm": {"partitions": [{"name": "ghost"}]}})
    assert pf.check_gres(ghost, parts)[0].status is Status.FAIL
    assert pf.check_gres(parse_profile({}), parts)[0].status is Status.WARN


# -- software ------------------------------------------------------------------------------------------------------------
def test_modules_load_in_order_and_stop_at_the_first_failure() -> None:
    probe = good_probe()
    ok = pf.check_software(probe, profile())
    assert statuses(ok)["module:cuda/12.4"] == "PASS" and statuses(ok)["module:python/3.11"] == "PASS"
    scripts = [c[2] for c in probe.commands if c[0] == "bash" and "module load" in c[2]]
    assert scripts == ["module load cuda/12.4", "module load cuda/12.4 && module load python/3.11"]

    bad = good_probe(modules_fail={"cuda/12.4"})
    checks = pf.check_software(bad, profile())
    assert statuses(checks)["module:cuda/12.4"] == "FAIL" and "module:python/3.11" not in statuses(checks)
    assert "unknown module cuda/12.4" in checks[0].message
    second = good_probe(modules_fail={"python/3.11"})
    st = statuses(pf.check_software(second, profile()))
    assert st["module:cuda/12.4"] == "PASS" and st["module:python/3.11"] == "FAIL"


def test_venv_and_container_checks() -> None:
    missing = good_probe()
    missing.files = set()
    assert statuses(pf.check_software(missing, profile()))["venv"] == "FAIL"
    broken = good_probe()
    broken.answers["bash:source"] = CmdResult(1, "", "No such file")
    assert statuses(pf.check_software(broken, profile()))["venv"] == "FAIL"

    cont = parse_profile(
        {"software": {"kind": "container", "container": {"runtime": "apptainer", "image": "/img/x.sif"}}}
    )
    ok = good_probe()
    ok.files = {"/img/x.sif"}
    assert statuses(pf.check_software(ok, cont)) == {"container": "PASS", "container-image": "PASS"}
    no_runtime = good_probe()
    no_runtime.files = {"/img/x.sif"}
    no_runtime.answers["bash:command"] = CmdResult(1)
    st = statuses(pf.check_software(no_runtime, cont))
    assert st["container"] == "FAIL" and st["container-image"] == "PASS"
    assert statuses(pf.check_software(good_probe(), cont))["container-image"] == "FAIL"
    registry = parse_profile(
        {
            "software": {
                "kind": "container",
                "container": {"runtime": "enroot", "image": "nvcr.io#nvidia/pytorch:24.05"},
            }
        }
    )
    assert statuses(pf.check_software(good_probe(), registry))["container-image"] == "WARN"
    assert statuses(pf.check_software(good_probe(), parse_profile({}))) == {"software": "WARN"}


# -- directories ---------------------------------------------------------------------------------------------------------
def test_directory_checks() -> None:
    probe = good_probe()
    st = statuses(pf.check_directories(probe, profile()))
    assert set(st.values()) == {"PASS"} and set(st) == {
        "dir:project",
        "dir:scratch",
        "dir:trace",
        "dir:cache",
    }

    probe = good_probe()
    del probe.dirs["/p/scratch/runs"]
    c = by_name(pf.check_directories(probe, profile()))["dir:trace"]
    assert c.status is Status.PASS and "can be created (run with --create)" in c.message and probe.made == []
    created = pf.check_directories(probe, profile(), create=True)
    assert "created" in by_name(created)["dir:trace"].message and probe.made == ["/p/scratch/runs"]

    probe = good_probe(unwritable={"/p/scratch"})
    del probe.dirs["/p/scratch/hf"]
    c = by_name(pf.check_directories(probe, profile()))["dir:cache"]
    assert c.status is Status.FAIL and "cannot be created" in c.message

    probe = good_probe()
    probe.files.add("/p/proj")
    del probe.dirs["/p/proj"]
    assert by_name(pf.check_directories(probe, profile()))["dir:project"].status is Status.FAIL

    low = good_probe()
    low.dirs["/p/scratch"] = 5.0
    c = by_name(pf.check_directories(low, profile()))["dir:scratch"]
    assert c.status is Status.WARN and "only 5.0 GiB free (limit 20 GiB)" in c.message
    assert (
        by_name(pf.check_directories(low, profile(paths__min_free_gb=1)))["dir:scratch"].status is Status.PASS
    )

    unknown_space = good_probe()
    unknown_space.free_gb = lambda path: None  # type: ignore[method-assign]
    assert by_name(pf.check_directories(unknown_space, profile()))["dir:cache"].status is Status.WARN

    unset = pf.check_directories(good_probe(), parse_profile({}))
    assert {c.status for c in unset} == {Status.WARN} and len(unset) == 4


# -- python, frag-tax, torch -------------------------------------------------------------------------------------------------
def test_python_and_imports() -> None:
    assert {c.status for c in pf.check_python(good_probe())} == {Status.PASS}
    old = pf.check_python(good_probe(python=(3, 10, 4)))
    assert old[0].status is Status.FAIL and "3.11 or newer" in old[0].fix
    broken = good_probe(
        imports={"frag_tax": (False, "ModuleNotFoundError: x"), "torch": (False, "ImportError: libcudart.so")}
    )
    st = pf.check_python(broken)
    assert [c.status for c in st] == [Status.PASS, Status.FAIL, Status.FAIL]
    assert "libcudart.so" in st[2].message and "uv sync" in st[1].fix


# -- cached models --------------------------------------------------------------------------------------------------------------
def test_cache_checks(tmp_path: Path) -> None:
    prof = profile(paths__cache_dir=str(tmp_path))
    miss = pf.check_assets(prof, [CACHED])[0]
    assert miss.status is Status.FAIL and "ftax prefetch" in miss.fix and "(internet" not in miss.message
    make_cache(tmp_path)
    assert pf.check_assets(prof, [CACHED])[0].status is Status.PASS
    online = profile(paths__compute_internet=True, paths__cache_dir=str(tmp_path))
    assert pf.check_assets(online, [Asset("not/cached")])[0].status is Status.PASS
    unknown_net = parse_profile({"paths": {"cache_dir": str(tmp_path)}})
    c = pf.check_assets(unknown_net, [Asset("not/cached")])[0]
    assert c.status is Status.FAIL and "unknown: treated as none" in c.message
    assert pf.check_assets(parse_profile({}), [CACHED])[0].status is Status.WARN
    assert pf.check_assets(prof, [])[0].status is Status.WARN


def test_unknown_profile_facts_are_a_warning_not_a_guess() -> None:
    c = pf.check_profile(parse_profile({}))[0]
    assert c.status is Status.WARN and "slurm.account" in c.message and "expected.driver" in c.message
    assert pf.check_profile(profile())[0].status is Status.PASS


def test_render_and_summary() -> None:
    checks = [
        Check(Status.PASS, "a", "fine"),
        Check(Status.WARN, "b", "meh", "do x"),
        Check(Status.FAIL, "c", "bad", "do y"),
    ]
    assert pf.summarize(checks) == {"PASS": 1, "WARN": 1, "FAIL": 1}
    text = pf.render(checks)
    assert "WARN  b: meh\n      -> do x" in text and "FAIL  c: bad\n      -> do y" in text
    assert "PASS  a: fine\n" in text and "SUMMARY: 1 PASS, 1 WARN, 1 FAIL" in text and "NOT READY" in text


# -- the real probe -----------------------------------------------------------------------------------------------------------------
def test_system_probe(tmp_path: Path) -> None:
    probe = SystemProbe()
    assert probe.run(["definitely-not-a-command-xyz"]).rc == 127
    assert probe.run([sys.executable, "-c", "print('hi')"]) == CmdResult(0, "hi\n", "")
    assert probe.run([sys.executable, "-c", "import sys; sys.exit(4)"]).rc == 4
    assert probe.run([str(tmp_path)]).rc in (126, 127)  # a directory is not executable
    assert (
        probe.exists(str(tmp_path)) and probe.is_dir(str(tmp_path)) and not probe.is_dir(str(tmp_path / "x"))
    )
    deep = str(tmp_path / "a" / "b" / "c")
    assert probe.writable_ancestor(deep) and (probe.free_gb(deep) or 0) > 0
    probe.make_dirs(deep)
    assert Path(deep).is_dir()
    assert probe.python_version()[:2] == sys.version_info[:2]
    assert (
        probe.import_module("json")[0] and "ModuleNotFoundError" in probe.import_module("no_such_mod_xyz")[1]
    )
    os.environ["USER"] = "tester"
    assert probe.user() == "tester"


# -- fake Slurm commands on the PATH: the real probe and the bash script ------------------------------------------------------------------
def make_fakes(tmp: Path, **over: str) -> Path:
    """Executables named sinfo, squeue, sacctmgr and module that print canned text."""
    bindir = tmp / "bin"
    bindir.mkdir()
    spec: dict[str, tuple[str, int]] = {
        "sinfo": (SINFO_OK, 0),
        "squeue": ("", 0),
        "sacctmgr": (SACCT_OK, 0),
    }
    for k, v in over.items():
        spec[k] = (v, 1 if k.endswith("_fail") else 0)
    for name in ("sinfo", "squeue", "sacctmgr"):
        text, rc = spec[name]
        if f"{name}_fail" in over:
            text, rc = over[f"{name}_fail"], 1
        body = (
            f"#!/bin/sh\ncat <<'EOF'\n{text}EOF\nexit {rc}\n"
            if rc == 0
            else f"#!/bin/sh\necho '{text}' >&2\nexit {rc}\n"
        )
        (bindir / name).write_text(body)
    (bindir / "module").write_text(
        '#!/bin/sh\nif [ "$2" = "$FAKE_BAD_MODULE" ]; then echo "Lmod has detected the following error: unknown module $2" >&2; exit 1; fi\nexit 0\n'
    )
    for f in bindir.iterdir():
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return bindir


def fake_torch(tmp: Path) -> Path:
    """A ``torch`` package on a PYTHONPATH so the import check passes without PyTorch."""
    pkg = tmp / "pylib" / "torch"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text('__version__ = "2.15.0"\n')
    return tmp / "pylib"


class World:
    """Directories and a profile for one scenario."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.project = tmp / "proj"
        self.scratch = tmp / "scratch"
        self.cache = self.scratch / "hf"
        self.trace = self.scratch / "runs"
        self.venv = tmp / "venv"
        for d in (self.project, self.scratch, self.cache, self.trace):
            d.mkdir(parents=True, exist_ok=True)
        (self.venv / "bin").mkdir(parents=True)
        (self.venv / "bin" / "activate").write_text("true\n")
        make_cache(self.cache)

    def profile_dict(self, **over: Any) -> dict[str, Any]:
        d: dict[str, Any] = {
            "slurm": PROFILE_DATA["slurm"],
            "software": {
                "kind": "modules",
                "modules": ["cuda/12.4", "python/3.11"],
                "venv_path": str(self.venv),
            },
            "paths": {
                "project_dir": str(self.project),
                "scratch_dir": str(self.scratch),
                "trace_dir": str(self.trace),
                "cache_dir": str(self.cache),
                "compute_internet": False,
                "min_free_gb": 0.001,
            },
            "expected": PROFILE_DATA["expected"],
        }
        for k, v in over.items():
            section, key = k.split("__")
            d[section] = {**d[section], key: v}
        return d

    def profile_file(self, **over: Any) -> Path:
        import yaml

        path = self.tmp / "profile.yaml"
        path.write_text(yaml.safe_dump(self.profile_dict(**over)))
        return path


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def script_env(tmp: Path, bindir: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        PATH=f"{bindir}:{os.environ['PATH']}",
        FTAX_BASH_FLAGS="-c",
        FTAX_PYTHON=sys.executable,
        PYTHONPATH=f"{fake_torch(tmp)}{os.pathsep}{ROOT / 'src'}",
        USER="alice",
        **extra,
    )
    return env


def run_script(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, check=False)


def parse_report(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^(PASS|WARN|FAIL)\s+(\S+): ", line)
        if m:
            out.setdefault(m.group(2), m.group(1))
    return out


def test_the_script_passes_shellcheck() -> None:
    res = subprocess.run([SHELLCHECK, "-s", "bash", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_script_help() -> None:
    res = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "--profile" in res.stdout and "--partition" in res.stdout
    bad = subprocess.run(["bash", str(SCRIPT), "--nonsense"], capture_output=True, text=True, check=False)
    assert bad.returncode == 2 and "unknown option" in bad.stderr


def test_script_all_good_with_a_profile(world: World) -> None:
    bindir = make_fakes(world.tmp)
    res = run_script(
        script_env(world.tmp, bindir), "--profile", str(world.profile_file()), "--model", "Qwen/Qwen2.5-0.5B"
    )
    assert res.returncode == 0, res.stdout + res.stderr
    st = parse_report(res.stdout)
    assert set(st.values()) == {"PASS"}, res.stdout
    assert {
        "slurm",
        "account",
        "partition:gpu",
        "gres",
        "module:cuda/12.4",
        "venv",
        "dir:cache",
        "python",
        "frag-tax",
        "torch",
    } <= set(st)
    assert "SUMMARY: " in res.stdout and "0 WARN, 0 FAIL" in res.stdout and "READY" in res.stdout


def test_script_and_python_agree_on_every_check(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Same machine, same profile: the bash script and ``run_preflight`` give the same status per check."""
    bindir = make_fakes(
        world.tmp, sinfo="gpu*|up|1-00:00:00|8|gpu:a100:4\ngpu-short|up|01:00:00|2|gpu:a100:4\n"
    )
    scenarios: list[dict[str, Any]] = [
        {},
        {"slurm__account": "nope"},
        {"software__modules": ["cuda/12.4", "bad/1"]},
        {"paths__min_free_gb": 10**9},
    ]
    for over in scenarios:
        if "slurm__account" in over:
            profile_over = {"slurm": {**PROFILE_DATA["slurm"], "account": over["slurm__account"]}}
            pdict = {**world.profile_dict(), **profile_over}
            import yaml

            path = world.tmp / "p2.yaml"
            path.write_text(yaml.safe_dump(pdict))
        else:
            path = world.profile_file(**over)
        env = script_env(world.tmp, bindir, FAKE_BAD_MODULE="bad/1")
        sh = parse_report(run_script(env, "--profile", str(path), "--model", "Qwen/Qwen2.5-0.5B").stdout)
        for k in ("PATH", "FAKE_BAD_MODULE", "FTAX_BASH_FLAGS"):
            monkeypatch.setenv(k, env[k])

        class Probe(SystemProbe):
            def import_module(self, name: str) -> tuple[bool, str]:
                return True, "x"

        from frag_tax.cluster.profile import load_profile

        py = statuses(pf.run_preflight(Probe(), load_profile(path), [CACHED]))
        assert py == sh, (over, set(py.items()) ^ set(sh.items()))


@pytest.mark.parametrize(
    ("scenario", "needle", "failing"),
    [
        ("sinfo_missing", "sinfo failed", "slurm"),
        ("bad_account", "not among your accounts", "account"),
        ("no_partition", "not listed by sinfo", "partition:ghost"),
        ("wrong_gpu_type", "is not a GPU type of the partition", "gpu-type:gpu"),
        ("bad_module", "'module load python/3.11' failed", "module:python/3.11"),
        ("no_venv", "does not exist", "venv"),
        ("file_for_dir", "exists but is not a directory", "dir:project"),
        ("no_torch", "cannot import", "torch"),
        ("not_cached", "not in ", "cache:other/model"),
    ],
)
def test_script_failure_cases(world: World, scenario: str, needle: str, failing: str) -> None:
    fakes: dict[str, str] = {}
    prof: dict[str, Any] = {}
    extra: dict[str, str] = {}
    args: list[str] = ["--model", "Qwen/Qwen2.5-0.5B"]
    env_over: dict[str, str] = {}
    if scenario == "sinfo_missing":
        fakes["sinfo_fail"] = "sinfo: error: unable to contact slurm controller"
    elif scenario == "bad_account":
        prof["slurm__account"] = "nope"
    elif scenario == "no_partition":
        prof["slurm__partitions"] = [{"name": "ghost"}]
        prof["slurm__default_partition"] = None
    elif scenario == "wrong_gpu_type":
        prof["slurm__partitions"] = [{"name": "gpu", "gpu_type": "h100"}]
        prof["slurm__default_partition"] = "gpu"
    elif scenario == "bad_module":
        extra["FAKE_BAD_MODULE"] = "python/3.11"
    elif scenario == "no_venv":
        shutil.rmtree(world.venv)
    elif scenario == "file_for_dir":
        shutil.rmtree(world.project)
        world.project.write_text("not a directory")
    elif scenario == "no_torch":
        env_over["PYTHONPATH"] = str(ROOT / "src")
    elif scenario == "not_cached":
        args = ["--model", "other/model"]
    bindir = make_fakes(world.tmp, **fakes)
    import yaml

    pdict = world.profile_dict()
    for k, v in prof.items():
        section, key = k.split("__")
        pdict[section] = {**pdict[section], key: v}
    path = world.tmp / "p.yaml"
    path.write_text(yaml.safe_dump(pdict))
    env = script_env(world.tmp, bindir, **extra)
    env.update(env_over)
    res = run_script(env, "--profile", str(path), *args)
    assert res.returncode == 1, res.stdout + res.stderr
    st = parse_report(res.stdout)
    assert st.get(failing) == "FAIL", res.stdout
    line = next(line for line in res.stdout.splitlines() if line.startswith("FAIL") and f"{failing}:" in line)
    assert needle in line
    assert "NOT READY" in res.stdout and re.search(r"[1-9]\d* FAIL", res.stdout)


def test_script_warnings_do_not_fail_the_run(world: World) -> None:
    bindir = make_fakes(world.tmp, sacctmgr_fail="sacctmgr: error: Access/permission denied")
    res = run_script(
        script_env(world.tmp, bindir),
        "--profile",
        str(world.profile_file(paths__min_free_gb=10**9)),
        "--model",
        "Qwen/Qwen2.5-0.5B",
    )
    assert res.returncode == 0, res.stdout
    st = parse_report(res.stdout)
    assert st["account"] == "WARN" and st["dir:cache"] == "WARN" and "only " in res.stdout
    assert "permission denied" in res.stdout.lower()


def test_script_without_a_profile_and_with_unknowns(world: World) -> None:
    bindir = make_fakes(world.tmp)
    res = run_script(script_env(world.tmp, bindir))
    st = parse_report(res.stdout)
    assert (
        res.returncode == 0
        and st["profile"] == "WARN"
        and "unknown, so some checks are skipped" in res.stdout
    )
    assert st["account"] == "WARN" and st["partition"] == "WARN" and st["software"] == "WARN"
    assert st["dir:project"] == "WARN" and st["cache"] == "WARN"


def test_script_creates_missing_directories_only_when_asked(world: World) -> None:
    bindir = make_fakes(world.tmp)
    target = world.scratch / "new" / "runs"
    args = ["--dir", f"trace={target}", "--min-free-gb", "0.001"]
    res = run_script(script_env(world.tmp, bindir), *args)
    assert "can be created (run with --create)" in res.stdout and not target.exists()
    res = run_script(script_env(world.tmp, bindir), *args, "--create")
    assert target.is_dir() and "created" in res.stdout
    bad = run_script(script_env(world.tmp, bindir), "--dir", "bogus=/x")
    assert bad.returncode == 2 and "--dir expects" in bad.stderr


def test_script_profile_errors(world: World) -> None:
    bindir = make_fakes(world.tmp)
    res = run_script(script_env(world.tmp, bindir), "--profile", str(world.tmp / "missing.yaml"))
    assert res.returncode == 2 and "not found" in res.stderr


# -- the command and the profile together ---------------------------------------------------------------------------------------------------
def test_cli_preflight_exit_codes(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    bindir = make_fakes(world.tmp)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("FTAX_BASH_FLAGS", "-c")
    monkeypatch.setenv("USER", "alice")
    monkeypatch.setattr(SystemProbe, "import_module", lambda self, name: (True, "x"))
    cfg = world.tmp / "wl.yaml"
    cfg.write_text("workload: hf_train\nmodel_name: Qwen/Qwen2.5-0.5B\n")
    res = CliRunner().invoke(app, ["preflight", "--profile", str(world.profile_file()), "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "SUMMARY: " in res.output and "0 FAIL" in res.output and "cache:Qwen/Qwen2.5-0.5B" in res.output
    cfg.write_text("workload: hf_train\nmodel_name: other/model\n")
    res = CliRunner().invoke(app, ["preflight", "--profile", str(world.profile_file()), "--config", str(cfg)])
    assert res.exit_code == 1 and "FAIL  cache:other/model" in res.output and "ftax prefetch" in res.output
    cfg.write_text("- not a mapping\n")
    res = CliRunner().invoke(app, ["preflight", "--profile", str(world.profile_file()), "--config", str(cfg)])
    assert res.exit_code == 2 and "not a YAML mapping" in res.output
    cfg.write_text("workload: hf_train\nmodel_name: Qwen/Qwen2.5-0.5B\n")
    low = CliRunner().invoke(
        app,
        [
            "preflight",
            "--profile",
            str(world.profile_file()),
            "--min-free-gb",
            "1000000000",
            "--config",
            str(cfg),
        ],
    )
    assert "only " in low.output and "(limit 1e+09 GiB)" in low.output


def test_cli_preflight_discovers_the_configs_directory(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    bindir = make_fakes(world.tmp)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("FTAX_BASH_FLAGS", "-c")
    monkeypatch.setattr(SystemProbe, "import_module", lambda self, name: (True, "x"))
    (world.project / "configs").mkdir()
    (world.project / "configs" / "a.yaml").write_text("model_name: Qwen/Qwen2.5-0.5B\n")
    (world.project / "configs" / "b.yaml").write_text("model_name: Qwen/Qwen2.5-0.5B\n")
    res = CliRunner().invoke(app, ["preflight", "--profile", str(world.profile_file())])
    assert res.exit_code == 0 and res.output.count("cache:Qwen/Qwen2.5-0.5B") == 1  # two configs, one model


# -- prefetch ---------------------------------------------------------------------------------------------------------------------------------------
class FakeHub:
    """An in-memory Hub: repository -> files, recording what is downloaded."""

    def __init__(self, repos: dict[str, list[RemoteFile]]) -> None:
        self.repos = repos
        self.downloads: list[tuple[str, list[str]]] = []

    def list_files(self, asset: Asset) -> list[RemoteFile]:
        if asset.repo_id not in self.repos:
            raise AssetError(f"cannot list model {asset.repo_id!r} on the Hub: 404")
        return self.repos[asset.repo_id]

    def download(self, asset: Asset, files: Sequence[str], hub_cache: Path) -> None:
        self.downloads.append((asset.repo_id, list(files)))
        snap = hub_cache / asset.cache_folder / "snapshots" / "rev"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")


MB = 10**6
QWEN_FILES = [
    RemoteFile("config.json", 700),
    RemoteFile("model.safetensors", 988 * MB),
    RemoteFile("pytorch_model.bin", 988 * MB),
    RemoteFile("tf_model.h5", 988 * MB),
    RemoteFile("onnx/model.onnx", 5 * MB),
    RemoteFile("original/params.json", 10),
    RemoteFile("tokenizer.json", 7 * MB),
    RemoteFile("vocab.json", 2 * MB),
    RemoteFile("merges.txt", MB),
    RemoteFile("README.md", 5000),
    RemoteFile(".gitattributes", 100),
]


def test_select_files_takes_weights_and_tokenizers_only() -> None:
    names = {f.name for f in assets_mod.select_files(QWEN_FILES)}
    assert names == {"config.json", "model.safetensors", "tokenizer.json", "vocab.json", "merges.txt"}
    bin_only = [
        RemoteFile("pytorch_model.bin", 5),
        RemoteFile("config.json", 1),
        RemoteFile("flax_model.msgpack", 9),
    ]
    assert {f.name for f in assets_mod.select_files(bin_only)} == {"pytorch_model.bin", "config.json"}


def test_plan_and_execute_fetch(tmp_path: Path) -> None:
    hub = FakeHub(
        {"a/one": QWEN_FILES, "b/two": [RemoteFile("config.json", 5), RemoteFile("w.safetensors", 100)]}
    )
    assets = [Asset("a/one"), Asset("b/two")]
    make_cache(tmp_path, assets[1])
    plans = assets_mod.plan_fetch(assets, tmp_path, hub)
    assert [p.cached for p in plans] == [False, True] and plans[1].size == 0
    assert plans[0].size == 700 + 988 * MB + 7 * MB + 2 * MB + MB and hub.downloads == []
    done = assets_mod.execute_fetch(plans, tmp_path, hub)
    assert [a.repo_id for a in done] == ["a/one"] and hub.downloads[0][0] == "a/one"
    assert "model.safetensors" in hub.downloads[0][1] and "pytorch_model.bin" not in hub.downloads[0][1]
    assert assets_mod.is_cached(assets[0], tmp_path)
    assert (
        assets_mod.execute_fetch(assets_mod.plan_fetch(assets, tmp_path, hub), tmp_path, hub) == []
    )  # now a no-op


def test_dataset_assets_and_cache_layout(tmp_path: Path) -> None:
    ds = Asset("org/data", "dataset")
    assert ds.cache_folder == "datasets--org--data" and not assets_mod.is_cached(ds, tmp_path)
    snap = tmp_path / "hub" / ds.cache_folder / "snapshots" / "r"
    snap.mkdir(parents=True)
    assert not assets_mod.is_cached(ds, tmp_path)  # an empty snapshot is not a dataset
    (snap / "train.parquet").write_text("x")
    assert assets_mod.is_cached(ds, tmp_path)
    assert Asset("Qwen/Qwen2.5-0.5B").cache_folder == "models--Qwen--Qwen2.5-0.5B"


def test_assets_from_configs(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("model_name: x/y\n")
    (tmp_path / "b.yaml").write_text("model_name: x/y\nbatch_size: 1\n")
    (tmp_path / "c.yaml").write_text("model_name: z/w\n")
    (tmp_path / "d.yaml").write_text("batch_size: 1\n")
    got = assets_mod.assets_from_configs(sorted(tmp_path.glob("*.yaml")))
    assert [(a.repo_id, a.needed_by) for a in got] == [("x/y", ("a.yaml", "b.yaml")), ("z/w", ("c.yaml",))]
    with pytest.raises(AssetError, match="cannot read"):
        assets_mod.assets_from_configs([tmp_path / "missing.yaml"])
    (tmp_path / "e.yaml").write_text("[1, 2]")
    with pytest.raises(AssetError, match="not a YAML mapping"):
        assets_mod.assets_from_configs([tmp_path / "e.yaml"])
    (tmp_path / "f.yaml").write_text("a: [unclosed")
    with pytest.raises(AssetError, match="cannot read"):
        assets_mod.assets_from_configs([tmp_path / "f.yaml"])


def test_human_size() -> None:
    assert [assets_mod.human_size(n) for n in (0, 1023, 1024, 5 * 2**20, 3 * 2**30, 2000 * 2**30)] == [
        "0 B",
        "1023 B",
        "1.00 KiB",
        "5.00 MiB",
        "3.00 GiB",
        "2000.00 GiB",
    ]


def test_the_real_hub_client_needs_huggingface_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(AssetError, match="uv sync --extra gpu"):
        assets_mod.HuggingFaceHub()

    class Sibling:
        def __init__(self, name: str, size: int | None) -> None:
            self.rfilename, self.size = name, size

    class Api:
        def repo_info(self, repo: str, repo_type: str, files_metadata: bool) -> Any:
            if repo == "bad":
                raise RuntimeError("401 Unauthorized")
            assert files_metadata and repo_type == "model"
            return type("I", (), {"siblings": [Sibling("config.json", 12), Sibling("x.safetensors", None)]})()

    calls: list[dict[str, Any]] = []

    def snapshot_download(repo: str, **kw: Any) -> None:
        if repo == "bad":
            raise RuntimeError("disk full")
        calls.append({"repo": repo, **kw})

    fake = type("HF", (), {"HfApi": Api, "snapshot_download": staticmethod(snapshot_download)})
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    hub = assets_mod.HuggingFaceHub()
    assert hub.list_files(Asset("good/repo")) == [
        RemoteFile("config.json", 12),
        RemoteFile("x.safetensors", 0),
    ]
    with pytest.raises(AssetError, match="401 Unauthorized"):
        hub.list_files(Asset("bad"))
    hub.download(Asset("good/repo"), ["config.json"], Path("/c/hub"))
    assert calls == [
        {"repo": "good/repo", "repo_type": "model", "cache_dir": "/c/hub", "allow_patterns": ["config.json"]}
    ]
    with pytest.raises(AssetError, match="disk full"):
        hub.download(Asset("bad"), [], Path("/c/hub"))


def test_cli_prefetch(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub({"Qwen/Qwen2.5-1.5B": QWEN_FILES})
    monkeypatch.setattr(assets_mod, "HuggingFaceHub", lambda: hub)
    cfg = world.tmp / "wl.yaml"
    cfg.write_text("model_name: Qwen/Qwen2.5-1.5B\n")
    prof = str(world.profile_file())
    dry = CliRunner().invoke(app, ["prefetch", "--profile", prof, "--config", str(cfg), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "model Qwen/Qwen2.5-1.5B: 5 files, 951.77 MiB  (used by wl.yaml)" in dry.output
    assert (
        f"into {world.cache}" in dry.output
        and "dry run: nothing downloaded" in dry.output
        and hub.downloads == []
    )
    real = CliRunner().invoke(app, ["prefetch", "--profile", prof, "--config", str(cfg)])
    assert real.exit_code == 0 and "downloaded 1 repository" in real.output and len(hub.downloads) == 1
    again = CliRunner().invoke(app, ["prefetch", "--profile", prof, "--config", str(cfg)])
    assert (
        "cached" in again.output
        and "to download: 0 B" in again.output
        and "downloaded 0 repositories" in again.output
    )


def test_cli_prefetch_errors(world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = world.tmp / "wl.yaml"
    cfg.write_text("model_name: ghost/model\n")
    no_cache = tmp_path / "nc.yaml"
    no_cache.write_text("slurm: {}\n")
    res = CliRunner().invoke(app, ["prefetch", "--profile", str(no_cache), "--config", str(cfg)])
    assert res.exit_code == 2 and "paths.cache_dir is not set" in res.output
    monkeypatch.setattr(assets_mod, "HuggingFaceHub", lambda: FakeHub({}))
    res = CliRunner().invoke(app, ["prefetch", "--profile", str(world.profile_file()), "--config", str(cfg)])
    assert res.exit_code == 1 and "404" in res.output
    empty = world.tmp / "e.yaml"
    empty.write_text("batch_size: 1\n")
    res = CliRunner().invoke(
        app, ["prefetch", "--profile", str(world.profile_file()), "--config", str(empty)]
    )
    assert res.exit_code == 2 and "no model names" in res.output

    def no_hub() -> Any:
        raise AssetError("huggingface_hub is not installed: run 'uv sync --extra gpu' first")

    monkeypatch.setattr(assets_mod, "HuggingFaceHub", no_hub)
    res = CliRunner().invoke(app, ["prefetch", "--profile", str(world.profile_file()), "--config", str(cfg)])
    assert res.exit_code == 1 and "uv sync --extra gpu" in res.output


def test_script_and_python_agree_without_a_default_partition(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (review): with several partitions and no default the job has no --partition line, so
    the GPU request cannot be checked against one; bash checked the first partition and could FAIL."""
    import yaml

    from frag_tax.cluster.profile import load_profile

    bindir = make_fakes(world.tmp)
    pdict = world.profile_dict()
    pdict["slurm"] = {**pdict["slurm"], "default_partition": None}
    pdict["slurm"]["partitions"] = [
        {"name": "gpu-short", "gpu_type": "h100"},
        {"name": "gpu", "gpu_type": "a100"},
    ]
    path = world.tmp / "nodefault.yaml"
    path.write_text(yaml.safe_dump(pdict))
    env = script_env(world.tmp, bindir)
    sh = parse_report(run_script(env, "--profile", str(path), "--model", "Qwen/Qwen2.5-0.5B").stdout)
    for k in ("PATH", "FTAX_BASH_FLAGS"):
        monkeypatch.setenv(k, env[k])
    monkeypatch.setattr(SystemProbe, "import_module", lambda self, name: (True, "x"))
    py = statuses(pf.run_preflight(SystemProbe(), load_profile(path), [CACHED]))
    assert sh["gres"] == py["gres"] == "WARN"
    assert py == sh
