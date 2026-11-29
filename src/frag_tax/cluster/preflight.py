"""Login-node preflight: is this cluster ready for the first job? One PASS, WARN or FAIL line per check.

Everything that touches the machine goes through a :class:`Probe` (run a command, look at a path, free
disk space, import a module), so the checks are plain functions of the probe's answers and the tests
feed them canned ``sinfo``, ``sacctmgr`` and ``module`` output, failures included. The real probe is
:class:`SystemProbe`. A GPU is never needed.

``module`` is a shell function that login shells define, so module checks run ``bash -lc``; set
``FTAX_BASH_FLAGS`` (for example to ``-c``) to change that, as the tests do.

The same checks, in plain bash for a machine where Python and frag-tax are not installed yet, are in
``scripts/preflight.sh``; check names and wording agree.
"""

from __future__ import annotations

import enum
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

from frag_tax.cluster.assets import Asset, is_cached
from frag_tax.cluster.profile import ClusterProfile, PartitionSpec, slurm_seconds

MIN_PYTHON = (3, 11)


class Status(enum.Enum):
    """Result of one check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Check:
    """One line of the report. ``fix`` says what to do when the status is not PASS."""

    status: Status
    name: str
    message: str
    fix: str = ""


@dataclass(frozen=True)
class CmdResult:
    """A finished command. ``rc`` is 127 when the program does not exist and 124 on a timeout."""

    rc: int
    out: str = ""
    err: str = ""


class Probe(Protocol):
    """Everything the checks ask of the machine."""

    def run(self, cmd: Sequence[str]) -> CmdResult:
        """Run a command (no shell) and capture its output."""
        ...

    def user(self) -> str | None:
        """The login name, or ``None``."""
        ...

    def exists(self, path: str) -> bool:
        """Whether a file or directory exists."""
        ...

    def is_dir(self, path: str) -> bool:
        """Whether ``path`` is a directory."""
        ...

    def writable_ancestor(self, path: str) -> bool:
        """Whether the nearest existing ancestor of ``path`` is writable (so ``mkdir -p`` can work)."""
        ...

    def free_gb(self, path: str) -> float | None:
        """Free space, in GiB, on the file system holding ``path`` (or its nearest ancestor)."""
        ...

    def make_dirs(self, path: str) -> None:
        """Create ``path`` and its parents."""
        ...

    def python_version(self) -> tuple[int, int, int]:
        """The interpreter running the checks."""
        ...

    def import_module(self, name: str) -> tuple[bool, str]:
        """``(imported, version or error text)``."""
        ...


class SystemProbe:
    """The real machine."""

    def run(self, cmd: Sequence[str]) -> CmdResult:
        """Run a command with a 60 s limit."""
        try:
            r = subprocess.run(list(cmd), capture_output=True, text=True, check=False, timeout=60)
        except FileNotFoundError:
            return CmdResult(127, "", f"{cmd[0]}: command not found")
        except subprocess.TimeoutExpired:
            return CmdResult(124, "", f"{cmd[0]}: timed out after 60 s")
        except OSError as e:
            return CmdResult(126, "", str(e))
        return CmdResult(r.returncode, r.stdout, r.stderr)

    def user(self) -> str | None:
        """``$USER`` or ``$LOGNAME``."""
        return os.environ.get("USER") or os.environ.get("LOGNAME")

    def exists(self, path: str) -> bool:
        """``os.path.exists``."""
        return os.path.exists(path)

    def is_dir(self, path: str) -> bool:
        """``os.path.isdir``."""
        return os.path.isdir(path)

    def _ancestor(self, path: str) -> str:
        p = Path(path).absolute()
        while not p.exists() and p != p.parent:
            p = p.parent
        return str(p)

    def writable_ancestor(self, path: str) -> bool:
        """Write permission on the nearest existing ancestor."""
        return os.access(self._ancestor(path), os.W_OK)

    def free_gb(self, path: str) -> float | None:
        """Free GiB on the file system of ``path``."""
        try:
            return shutil.disk_usage(self._ancestor(path)).free / 2**30
        except OSError:
            return None

    def make_dirs(self, path: str) -> None:
        """``mkdir -p``."""
        os.makedirs(path, exist_ok=True)

    def python_version(self) -> tuple[int, int, int]:
        """``sys.version_info``."""
        v = sys.version_info
        return v.major, v.minor, v.micro

    def import_module(self, name: str) -> tuple[bool, str]:
        """Import a module and report its version."""
        try:
            mod = import_module(name)
        except Exception as e:  # a broken install can raise more than ImportError
            return False, f"{type(e).__name__}: {e}"
        return True, str(getattr(mod, "__version__", "unknown version"))


# -- sinfo / GRES parsing ------------------------------------------------------------------------------
SINFO_FORMAT = "%P|%a|%l|%D|%G"
_GRES = re.compile(r"^gpu:(?:(?P<type>[^:()]+):)?(?P<n>\d+)(?:\(.*\))?$")


def parse_gres(text: str) -> dict[str | None, int]:
    """GPUs in a ``sinfo %G`` value as ``{type: max per node}``; the key ``None`` is an untyped ``gpu:N``.

    ``gpu:a100:4(S:0-1),gpu:h100:2`` gives ``{"a100": 4, "h100": 2}``; ``(null)`` gives ``{}``.
    """
    out: dict[str | None, int] = {}
    for item in text.split(","):
        m = _GRES.match(item.strip())
        if m:
            key = m.group("type")
            out[key] = max(out.get(key, 0), int(m.group("n")))
    return out


@dataclass
class PartitionInfo:
    """One partition as ``sinfo`` reports it (lines of the same partition are merged)."""

    name: str
    up: bool
    time_limit: str
    nodes: int
    gpus: dict[str | None, int]


def parse_sinfo(text: str) -> dict[str, PartitionInfo]:
    """Parse ``sinfo -h -o '%P|%a|%l|%D|%G'`` output."""
    out: dict[str, PartitionInfo] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 5 or not parts[0]:
            continue
        name = parts[0].rstrip("*")
        nodes = int(parts[3]) if parts[3].isdigit() else 0
        info = out.setdefault(name, PartitionInfo(name, False, parts[2], 0, {}))
        info.up = info.up or parts[1] == "up"
        info.nodes += nodes
        for k, v in parse_gres(parts[4]).items():
            info.gpus[k] = max(info.gpus.get(k, 0), v)
    return out


def _gpu_summary(gpus: dict[str | None, int]) -> str:
    items = sorted(gpus.items(), key=lambda kv: str(kv[0]))
    return ", ".join(f"{k or 'untyped'}x{v}" for k, v in items) or "no GPUs"


# -- the checks ----------------------------------------------------------------------------------------------
def check_profile(profile: ClusterProfile) -> list[Check]:
    """Facts the checks need but the profile leaves unknown (they are never guessed)."""
    unknown = profile.unknown_fields()
    if not unknown:
        return [Check(Status.PASS, "profile", "every fact the checks need is stated")]
    return [
        Check(
            Status.WARN,
            "profile",
            f"{len(unknown)} fact(s) unknown, so some checks are skipped: {', '.join(unknown)}",
            "fill them in cluster/profile.local.yaml (see cluster/profile.example.yaml)",
        )
    ]


def check_slurm(probe: Probe) -> tuple[list[Check], dict[str, PartitionInfo]]:
    """``sinfo`` and ``squeue`` answer; returns the parsed partitions for the later checks."""
    sinfo = probe.run(["sinfo", "-h", "-o", SINFO_FORMAT])
    if sinfo.rc != 0:
        why = sinfo.err.strip() or f"exit status {sinfo.rc}"
        fix = "run this on a login node with Slurm on the PATH"
        return [Check(Status.FAIL, "slurm", f"sinfo failed: {why}", fix)], {}
    squeue = probe.run(["squeue", "-h", "-o", "%i", "--me"])
    user = probe.user()
    if squeue.rc != 0 and user:
        squeue = probe.run(["squeue", "-h", "-o", "%i", "-u", user])
    if squeue.rc != 0:
        why = squeue.err.strip() or f"exit status {squeue.rc}"
        return [Check(Status.FAIL, "slurm", f"squeue failed: {why}", "the Slurm controller may be down")], {}
    parts = parse_sinfo(sinfo.out)
    return [Check(Status.PASS, "slurm", f"sinfo and squeue respond ({len(parts)} partitions)")], parts


def check_account(probe: Probe, profile: ClusterProfile) -> list[Check]:
    """The configured account is one the user may submit with (``sacctmgr``)."""
    account = profile.slurm.account
    if not account:
        return [Check(Status.WARN, "account", "no account in the profile; skipped", "set slurm.account")]
    res = probe.run(["sacctmgr", "-n", "-P", "show", "assoc", f"user={probe.user() or ''}", "format=account"])
    if res.rc != 0:
        why = res.err.strip() or f"exit status {res.rc}"
        msg = f"cannot verify {account!r}: sacctmgr failed ({why})"
        return [Check(Status.WARN, "account", msg, "some sites block sacctmgr; ask your administrator")]
    accounts = sorted({a.strip() for a in res.out.splitlines() if a.strip()})
    if account in accounts:
        return [Check(Status.PASS, "account", f"{account!r} is one of your accounts")]
    msg = f"{account!r} is not among your accounts ({', '.join(accounts) or 'none'})"
    return [Check(Status.FAIL, "account", msg, "set slurm.account to one of them")]


def _check_partition(spec: PartitionSpec, parts: dict[str, PartitionInfo]) -> list[Check]:
    name = f"partition:{spec.name}"
    info = parts.get(spec.name)
    if info is None:
        msg = f"not listed by sinfo (available: {', '.join(sorted(parts)) or 'none'})"
        return [Check(Status.FAIL, name, msg, "fix slurm.partitions[].name")]
    if info.up:
        out = [Check(Status.PASS, name, f"up; {_gpu_summary(info.gpus)}")]
    else:
        out = [
            Check(
                Status.WARN,
                name,
                "state is not 'up' (jobs queue but will not start)",
                "pick another partition",
            )
        ]
    if spec.gpu_type is not None:
        if spec.gpu_type not in info.gpus:
            msg = f"{spec.gpu_type!r} is not a GPU type of the partition ({_gpu_summary(info.gpus)})"
            fix = "fix gpu_type, or use gres_style: gpu_count if the cluster has untyped GPUs"
            out.append(Check(Status.FAIL, f"gpu-type:{spec.name}", msg, fix))
        elif spec.gpus_per_node and spec.gpus_per_node > info.gpus[spec.gpu_type]:
            msg = f"profile says {spec.gpus_per_node} GPUs per node, sinfo shows {info.gpus[spec.gpu_type]}"
            out.append(Check(Status.FAIL, f"gpu-count:{spec.name}", msg, "fix gpus_per_node"))
    if spec.max_time and info.time_limit not in ("infinite", "UNLIMITED"):
        try:
            if slurm_seconds(spec.max_time) != slurm_seconds(info.time_limit):
                msg = f"profile says {spec.max_time}, sinfo says {info.time_limit}"
                out.append(Check(Status.WARN, f"time-limit:{spec.name}", msg, "fix max_time"))
        except ValueError:
            msg = f"cannot read the time limit {info.time_limit!r} that sinfo reports"
            out.append(Check(Status.WARN, f"time-limit:{spec.name}", msg))
    return out


def check_partitions(profile: ClusterProfile, parts: dict[str, PartitionInfo]) -> list[Check]:
    """Each configured partition exists, is up, has the GPU type and GPU count, and the time limit."""
    if not profile.slurm.partitions:
        return [
            Check(Status.WARN, "partition", "no partitions in the profile; skipped", "set slurm.partitions")
        ]
    out: list[Check] = []
    for spec in profile.slurm.partitions:
        out += _check_partition(spec, parts)
    return out


def check_gres(profile: ClusterProfile, parts: dict[str, PartitionInfo]) -> list[Check]:
    """The GPU request string of the one-GPU test job is valid for the default partition."""
    part = profile.slurm.partition(None)
    if part is None:
        return [
            Check(
                Status.WARN,
                "gres",
                "no default partition; cannot check the GPU request",
                "set default_partition",
            )
        ]
    info = parts.get(part.name)
    if info is None:
        return [
            Check(
                Status.FAIL,
                "gres",
                f"partition {part.name!r} is not listed by sinfo",
                "fix default_partition",
            )
        ]
    request = profile.gres_lines(1, part.gpu_type)[0].removeprefix("#SBATCH ")
    typed = profile.slurm.gres_style != "gpu_count" and part.gpu_type is not None
    if typed and part.gpu_type not in info.gpus:
        msg = f"{request} is not valid on {part.name!r}: it offers {_gpu_summary(info.gpus)}"
        return [Check(Status.FAIL, "gres", msg, "fix gpu_type or gres_style")]
    if not info.gpus:
        return [Check(Status.FAIL, "gres", f"{request}: {part.name!r} has no GPUs", "pick a GPU partition")]
    return [Check(Status.PASS, "gres", f"{request} is valid on {part.name!r}")]


def check_software(probe: Probe, profile: ClusterProfile) -> list[Check]:
    """The configured modules, container image or virtualenv exist and load."""
    sw = profile.software
    if sw.kind == "none":
        return [
            Check(
                Status.WARN,
                "software",
                "no modules, container or virtualenv in the profile",
                "set software.kind",
            )
        ]
    out: list[Check] = []
    for i, m in enumerate(sw.modules):
        script = " && ".join(f"module load {x}" for x in sw.modules[: i + 1])
        res = probe.run(["bash", os.environ.get("FTAX_BASH_FLAGS", "-lc"), script])
        if res.rc == 0:
            out.append(Check(Status.PASS, f"module:{m}", "loads"))
            continue
        why = (res.err or res.out).strip().splitlines()[-1:] or [f"exit status {res.rc}"]
        out.append(
            Check(Status.FAIL, f"module:{m}", f"'module load {m}' failed: {why[0]}", "check 'module avail'")
        )
        break  # later modules would only repeat the failure
    if sw.venv_path:
        act = f"{sw.venv_path}/bin/activate"
        if not probe.exists(act):
            fix = "create the virtualenv (uv sync) or fix venv_path"
            out.append(Check(Status.FAIL, "venv", f"{act} does not exist", fix))
        else:
            res = probe.run(["bash", "-c", f"source '{act}' && python -c 'import sys'"])
            if res.rc == 0:
                out.append(Check(Status.PASS, "venv", "activates and runs python"))
            else:
                msg = f"activation failed: {res.err.strip() or res.rc}"
                out.append(Check(Status.FAIL, "venv", msg, "recreate the virtualenv"))
    if sw.container is not None:
        c = sw.container
        if probe.run(["bash", "-c", f"command -v {c.runtime}"]).rc != 0:
            out.append(
                Check(
                    Status.FAIL,
                    "container",
                    f"{c.runtime} is not on the PATH",
                    f"load its module or install {c.runtime}",
                )
            )
        else:
            out.append(Check(Status.PASS, "container", f"{c.runtime} found"))
        if c.image.startswith("/"):
            ok = probe.exists(c.image)
            msg = c.image if ok else f"{c.image} does not exist"
            out.append(
                Check(
                    Status.PASS if ok else Status.FAIL,
                    "container-image",
                    msg,
                    "" if ok else "build or copy the image",
                )
            )
        else:
            out.append(
                Check(Status.WARN, "container-image", f"{c.image} is a registry reference; not checked here")
            )
    return out


def check_directories(probe: Probe, profile: ClusterProfile, *, create: bool = False) -> list[Check]:
    """Project, scratch, trace and cache directories exist or can be created, with enough free space."""
    paths = profile.paths
    named = [
        ("project", paths.project_dir),
        ("scratch", paths.scratch_dir),
        ("trace", paths.trace_dir),
        ("cache", paths.cache_dir),
    ]
    out: list[Check] = []
    for label, path in named:
        name = f"dir:{label}"
        if not path:
            out.append(Check(Status.WARN, name, "not set in the profile; skipped", f"set paths.{label}_dir"))
            continue
        if probe.is_dir(path):
            note = "exists"
        elif probe.exists(path):
            out.append(
                Check(
                    Status.FAIL, name, f"{path} exists but is not a directory", "remove it or change the path"
                )
            )
            continue
        elif probe.writable_ancestor(path):
            if create:
                probe.make_dirs(path)
                note = "created"
            else:
                note = "does not exist yet but can be created (run with --create)"
        else:
            msg = f"{path} does not exist and cannot be created (no write access)"
            out.append(Check(Status.FAIL, name, msg, "fix the path or the permissions"))
            continue
        free = probe.free_gb(path)
        if free is None:
            out.append(Check(Status.WARN, name, f"{path} {note}; free space unknown"))
        elif free < paths.min_free_gb:
            msg = f"{path} {note}; only {free:.1f} GiB free (limit {paths.min_free_gb:g} GiB)"
            out.append(Check(Status.WARN, name, msg, "free some space or use another file system"))
        else:
            out.append(Check(Status.PASS, name, f"{path} {note}; {free:.1f} GiB free"))
    return out


def check_python(probe: Probe) -> list[Check]:
    """Python version, frag-tax and torch (importing torch needs no GPU)."""
    v = probe.python_version()
    ok = v[:2] >= MIN_PYTHON
    fix = "" if ok else f"frag-tax needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer"
    out = [Check(Status.PASS if ok else Status.FAIL, "python", f"Python {v[0]}.{v[1]}.{v[2]}", fix)]
    for module, label, how in (
        ("frag_tax", "frag-tax", "uv sync --extra gpu --extra solver"),
        ("torch", "torch", "install PyTorch in this environment (uv sync --extra gpu)"),
    ):
        imported, info = probe.import_module(module)
        if imported:
            out.append(Check(Status.PASS, label, f"imports ({info})"))
        else:
            out.append(Check(Status.FAIL, label, f"cannot import: {info}", how))
    return out


def check_assets(profile: ClusterProfile, assets: Sequence[Asset]) -> list[Check]:
    """With no internet on compute nodes, every model must already be in the cache."""
    if not profile.needs_prefetch():
        return [
            Check(Status.PASS, "cache", "compute nodes have internet; nothing has to be cached beforehand")
        ]
    cache = profile.paths.cache_dir
    if not cache:
        return [
            Check(
                Status.WARN,
                "cache",
                "paths.cache_dir is not set, so cached models cannot be checked",
                "set paths.cache_dir",
            )
        ]
    note = (
        ""
        if profile.paths.compute_internet is False
        else " (internet on compute nodes is unknown: treated as none)"
    )
    out = []
    for a in assets:
        if is_cached(a, cache):
            out.append(Check(Status.PASS, f"cache:{a.repo_id}", f"cached{note}"))
        else:
            out.append(
                Check(
                    Status.FAIL,
                    f"cache:{a.repo_id}",
                    f"not in {cache}{note}",
                    "run 'ftax prefetch' on the login node",
                )
            )
    return out or [Check(Status.WARN, "cache", "no model names found in the workload configs")]


def run_preflight(
    probe: Probe, profile: ClusterProfile, assets: Sequence[Asset] = (), *, create: bool = False
) -> list[Check]:
    """Every check, in the order a person would fix them."""
    out = check_profile(profile)
    slurm, parts = check_slurm(probe)
    out += slurm
    if slurm[0].status is Status.PASS:
        out += check_account(probe, profile)
        out += check_partitions(profile, parts)
        out += check_gres(profile, parts)
    out += check_software(probe, profile)
    out += check_directories(probe, profile, create=create)
    out += check_python(probe)
    out += check_assets(profile, assets)
    return out


def summarize(checks: Sequence[Check]) -> dict[str, int]:
    """Counts of PASS, WARN and FAIL."""
    return {s.value: sum(1 for c in checks if c.status is s) for s in Status}


def render(checks: Sequence[Check]) -> str:
    """The report: one line per check, the fix under each non-PASS line, then the summary."""
    lines = []
    for c in checks:
        lines.append(f"{c.status.value:4}  {c.name}: {c.message}")
        if c.fix and c.status is not Status.PASS:
            lines.append(f"      -> {c.fix}")
    n = summarize(checks)
    lines.append("")
    lines.append(f"SUMMARY: {n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL")
    lines.append(
        "NOT READY: fix the FAIL lines above and run again." if n["FAIL"] else "READY: no FAIL lines."
    )
    return "\n".join(lines)
