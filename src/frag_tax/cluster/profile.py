"""The cluster profile: everything that is specific to one cluster, in one typed file.

``cluster/profile.example.yaml`` documents every field. A real profile (``cluster/*.local.yaml``) is
never committed. Every Slurm template, the login-node preflight and ``check-env`` read this object,
so nothing about a site is hard-coded elsewhere. A field the user does not know stays ``None`` and is
reported as unknown by the checks; it is never guessed.

Validation errors name the field (``slurm.partitions[0].max_time``) and say how to fix it
(:class:`ProfileError`).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from frag_tax.config.common import SlurmSettings, check_path_text

PROFILE_ENV_VAR = "FTAX_CLUSTER_PROFILE"
DEFAULT_PROFILE_PATHS = ("cluster/profile.local.yaml",)
JobType = Literal["workload", "env_check", "microbench"]
JOB_TYPES: tuple[JobType, ...] = ("workload", "env_check", "microbench")

_WORD = r"[A-Za-z0-9._,|&()-]+"
_TIME = re.compile(r"(\d+-)?\d{1,3}(:\d{2}){0,2}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SAFE_ARG = re.compile(r"[A-Za-z0-9._:,/@+=%-]+")


class ProfileError(ValueError):
    """The profile file is missing, unreadable or invalid. The message says what to change."""


class Strict(BaseModel):
    """Unknown keys are errors: a typo in a profile must not silently drop a setting."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _check_word(value: str | None, what: str) -> str | None:
    if value is not None and not re.fullmatch(_WORD, value):
        raise ValueError(f"{value!r}: {what} may only use letters, digits and . _ , | & ( ) -")
    return value


def slurm_seconds(text: str) -> int:
    """Convert a Slurm ``--time`` value to seconds (``MM``, ``MM:SS``, ``HH:MM:SS``, ``D-HH[:MM[:SS]]``)."""
    if "-" in text:
        days, rest = text.split("-", 1)
        h, *tail = [int(p) for p in rest.split(":")]
        m, s = ([*tail, 0, 0])[:2]
        return int(days) * 86400 + h * 3600 + m * 60 + s
    parts = [int(p) for p in text.split(":")]
    if len(parts) == 1:
        return parts[0] * 60
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


class ClusterInfo(Strict):
    """Free-text facts used in messages and reports. Never enters a script."""

    name: str | None = Field(None, description="site name, for reports")
    login_host: str | None = Field(None, description="documentation only; never used by any command")
    notes: str | None = None


class PartitionSpec(Strict):
    """One Slurm partition and the GPUs behind it."""

    name: str
    gpu_type: str | None = Field(None, description="the <type> in --gres=gpu:<type>:<n>")
    gpus_per_node: int | None = Field(None, ge=1)
    cpus_per_node: int | None = Field(None, ge=1)
    mem_gb_per_node: int | None = Field(None, ge=1)
    max_time: str | None = Field(None, description="the partition's time limit, Slurm format")
    nodes: int | None = Field(None, ge=1, description="how many nodes the partition has")

    @field_validator("name", "gpu_type")
    @classmethod
    def _words(cls, v: str | None) -> str | None:
        return _check_word(v, "a partition name and GPU type")

    @field_validator("max_time")
    @classmethod
    def _time(cls, v: str | None) -> str | None:
        if v is not None and not _TIME.fullmatch(v):
            raise ValueError("must look like MM, HH:MM:SS or D-HH:MM:SS (for example 12:00:00)")
        return v


class TimeLimits(Strict):
    """Default ``--time`` per job type."""

    env_check: str = "00:05:00"
    microbench: str = "00:20:00"
    workload: str = "01:00:00"

    @field_validator("env_check", "microbench", "workload")
    @classmethod
    def _time(cls, v: str) -> str:
        if not _TIME.fullmatch(v):
            raise ValueError("must look like MM, HH:MM:SS or D-HH:MM:SS (for example 00:05:00)")
        return v


class SlurmProfile(Strict):
    """Scheduler settings."""

    account: str | None = None
    partitions: list[PartitionSpec] = Field(default_factory=list)
    default_partition: str | None = Field(None, description="used when a job does not name one")
    qos: str | None = None
    constraint: str | None = None
    gres_style: Literal["gpu_type_count", "gpu_count", "gpus_per_node_flag"] = Field(
        "gpu_type_count",
        description="gpu_type_count: --gres=gpu:<type>:<n>; gpu_count: --gres=gpu:<n>; "
        "gpus_per_node_flag: --gpus-per-node=[<type>:]<n>",
    )
    ntasks_per_node: int = Field(1, ge=1)
    srun_extra_args: list[str] = Field(default_factory=list)
    extra_sbatch: list[str] = Field(default_factory=list, description="raw '#SBATCH ...' lines")
    time_limits: TimeLimits = Field(default_factory=TimeLimits)

    @field_validator("account", "qos", "constraint", "default_partition")
    @classmethod
    def _words(cls, v: str | None) -> str | None:
        return _check_word(v, "this value")

    @field_validator("srun_extra_args")
    @classmethod
    def _srun(cls, v: list[str]) -> list[str]:
        for a in v:
            if not re.fullmatch(r"--?[A-Za-z0-9-]+([= ][A-Za-z0-9._:,/@+=$%{}-]+)?", a):
                raise ValueError(f"{a!r}: use '--option=value' with no shell metacharacters")
        return v

    @field_validator("extra_sbatch")
    @classmethod
    def _sbatch(cls, v: list[str]) -> list[str]:
        for line in v:
            if not re.fullmatch(r"#SBATCH --?[A-Za-z0-9-]+([= ][A-Za-z0-9._:,/@+-]+)?", line):
                raise ValueError(f"{line!r}: must be '#SBATCH --option[=value]'")
        return v

    @model_validator(mode="after")
    def _default_partition_exists(self) -> SlurmProfile:
        names = [p.name for p in self.partitions]
        if self.default_partition and names and self.default_partition not in names:
            raise ValueError(
                f"default_partition {self.default_partition!r} is not in partitions {names}; "
                "add it to 'partitions' or fix the name"
            )
        return self

    def partition(self, name: str | None) -> PartitionSpec | None:
        """The named partition, or the default one, or the only one; ``None`` when unknown."""
        want = (
            name or self.default_partition or (self.partitions[0].name if len(self.partitions) == 1 else None)
        )
        return next((p for p in self.partitions if p.name == want), None)


class ContainerSpec(Strict):
    """Run jobs inside a container."""

    runtime: Literal["apptainer", "enroot"]
    image: str = Field(description="path or URI of the image")
    binds: list[str] = Field(default_factory=list, description="'host:container[:ro]' mounts")
    extra_args: list[str] = Field(default_factory=list)

    @field_validator("image")
    @classmethod
    def _image(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9._:/@#+=%~-]+", v):
            raise ValueError(
                f"{v!r}: an image path or URI may not contain spaces, quotes or shell characters"
            )
        return v

    @field_validator("binds")
    @classmethod
    def _binds(cls, v: list[str]) -> list[str]:
        for b in v:
            if not re.fullmatch(r"[A-Za-z0-9._/~+=-]+(:[A-Za-z0-9._/~+=-]+)?(:(ro|rw))?", b):
                raise ValueError(f"{b!r}: use 'host_path:container_path[:ro]'")
        return v

    @field_validator("extra_args")
    @classmethod
    def _args(cls, v: list[str]) -> list[str]:
        for a in v:
            if not _SAFE_ARG.fullmatch(a):
                raise ValueError(f"{a!r}: no spaces, quotes or shell characters")
        return v


class SoftwareProfile(Strict):
    """How a job gets Python, CUDA and frag-tax."""

    kind: Literal["modules", "venv", "container", "none"] = Field(
        "none",
        description="which of modules / venv_path / container is used (modules + venv_path may be combined)",
    )
    modules: list[str] = Field(default_factory=list, description="'module load' lines, in order")
    venv_path: str | None = Field(None, description="virtualenv to activate (its bin/activate)")
    container: ContainerSpec | None = None
    setup_commands: list[str] = Field(
        default_factory=list, description="shell lines run before the job body; a shell by design"
    )

    @field_validator("modules")
    @classmethod
    def _modules(cls, v: list[str]) -> list[str]:
        for m in v:
            if not re.fullmatch(r"[A-Za-z0-9._/+-]+", m):
                raise ValueError(f"bad module name {m!r}: letters, digits and . _ / + - only")
        return v

    @field_validator("venv_path")
    @classmethod
    def _venv(cls, v: str | None) -> str | None:
        return v if v is None else check_path_text(v, "software.venv_path")

    @model_validator(mode="after")
    def _kind_matches_fields(self) -> SoftwareProfile:
        if self.kind == "modules" and not self.modules:
            raise ValueError(
                "kind is 'modules' but 'modules' is empty; list the module names or use kind: none"
            )
        if self.kind == "venv" and not self.venv_path:
            raise ValueError("kind is 'venv' but 'venv_path' is missing; set software.venv_path")
        if self.kind == "container" and self.container is None:
            raise ValueError(
                "kind is 'container' but 'container' is missing; set software.container.runtime/image"
            )
        if self.kind != "container" and self.container is not None:
            raise ValueError(
                f"'container' is set but kind is {self.kind!r}; set kind: container or remove it"
            )
        if self.kind in ("container", "none") and (self.modules or self.venv_path):
            raise ValueError(
                f"modules / venv_path are ignored with kind {self.kind!r}; set kind to modules or venv"
            )
        return self


class PathsProfile(Strict):
    """Directories. All may be unknown (``None``); the preflight reports which."""

    project_dir: str | None = Field(None, description="where the frag-tax checkout lives")
    scratch_dir: str | None = None
    trace_dir: str | None = Field(None, description="where jobs write traces and result files")
    cache_dir: str | None = Field(None, description="Hugging Face cache (HF_HOME)")
    log_dir: str = "slurm-logs"
    compute_internet: bool | None = Field(
        None, description="can compute nodes reach the internet? null = unknown, treated as no"
    )
    min_free_gb: float = Field(20.0, ge=0, description="the preflight warns below this much free space")

    @field_validator("project_dir", "scratch_dir", "trace_dir", "cache_dir", "log_dir")
    @classmethod
    def _paths(cls, v: str | None, info: Any) -> str | None:
        return v if v is None else check_path_text(v, f"paths.{info.field_name}")


class NetworkProfile(Strict):
    """Interface settings some clusters need for NCCL / Gloo."""

    socket_ifname: str | None = Field(None, description="NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME")
    extra_env: dict[str, str] = Field(default_factory=dict, description="more exports, e.g. NCCL_IB_HCA")

    @field_validator("socket_ifname")
    @classmethod
    def _if(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"[A-Za-z0-9._,^=:-]+", v):
            raise ValueError(f"{v!r}: an interface name such as ib0 or eth0")
        return v

    @field_validator("extra_env")
    @classmethod
    def _env(cls, v: dict[str, str]) -> dict[str, str]:
        for k, val in v.items():
            if not _ENV_NAME.fullmatch(k):
                raise ValueError(f"{k!r} is not a valid environment variable name")
            if not _SAFE_ARG.fullmatch(val):
                raise ValueError(f"{k}={val!r}: no spaces, quotes or shell characters")
        return v


class LaunchProfile(Strict):
    """Multi-GPU and multi-node launch."""

    launcher: Literal["torchrun", "srun"] = Field(
        "torchrun",
        description="torchrun: one torchrun per node; srun: one task per GPU, RANK from SLURM_PROCID",
    )
    head_node_cmd: str = Field(
        'scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1',
        description="prints the head node's host name; the rendezvous host",
    )
    rdzv_port: int = Field(29500, ge=1024, le=65535)
    network: NetworkProfile = Field(default_factory=NetworkProfile)


class ExpectedVersions(Strict):
    """Facts the project checks against the node, not assumes. ``None`` = not known yet."""

    torch: str | None = Field(None, description="for example 2.15.0")
    cuda: str | None = Field(None, description="CUDA runtime torch was built for, for example 12.4")
    driver: str | None = Field(None, description="NVIDIA driver version, for example 550.54.15")
    python: str | None = Field(None, description="for example 3.11")


class ClusterProfile(Strict):
    """The whole profile."""

    profile_version: Literal[1] = 1
    cluster: ClusterInfo = Field(default_factory=ClusterInfo)
    slurm: SlurmProfile = Field(default_factory=SlurmProfile)
    software: SoftwareProfile = Field(default_factory=SoftwareProfile)
    paths: PathsProfile = Field(default_factory=PathsProfile)
    launch: LaunchProfile = Field(default_factory=LaunchProfile)
    expected: ExpectedVersions = Field(default_factory=ExpectedVersions)

    # -- derived facts ---------------------------------------------------------------------------
    def needs_prefetch(self) -> bool:
        """Models and datasets must be cached before the job: unknown counts as no internet (safe)."""
        return self.paths.compute_internet is not True

    def offline_jobs(self) -> bool:
        """Set the Hugging Face offline variables in job scripts: only when the profile says so."""
        return self.paths.compute_internet is False

    def rebase_output(self, path: str | Path) -> Path:
        """Put a relative output path under ``paths.trace_dir`` (scratch) when the profile names one."""
        p = Path(path)
        return p if p.is_absolute() or not self.paths.trace_dir else Path(self.paths.trace_dir) / p

    def unknown_fields(self) -> list[str]:
        """Names of facts the checks need that are still unknown (reported, never guessed)."""
        wanted = {
            "slurm.account": self.slurm.account,
            "slurm.partitions": self.slurm.partitions or None,
            "software (modules, venv or container)": None if self.software.kind == "none" else True,
            "paths.project_dir": self.paths.project_dir,
            "paths.scratch_dir": self.paths.scratch_dir,
            "paths.trace_dir": self.paths.trace_dir,
            "paths.cache_dir": self.paths.cache_dir,
            "paths.compute_internet": self.paths.compute_internet,
            "expected.torch": self.expected.torch,
            "expected.cuda": self.expected.cuda,
            "expected.driver": self.expected.driver,
        }
        return [k for k, v in wanted.items() if v is None]

    # -- merging with a job's own Slurm block -----------------------------------------------------
    def effective_partition(self, slurm: SlurmSettings) -> PartitionSpec | None:
        """The partition a job will use (its own choice wins over the profile's default)."""
        return self.slurm.partition(slurm.partition)

    def check_request(self, slurm: SlurmSettings, job_type: JobType) -> list[str]:
        """Problems that would make Slurm reject the request, found before submitting.

        Compares GPUs, GPU type, node count and time with the partition the profile describes. Facts
        the profile does not state cannot be checked and are skipped.
        """
        out: list[str] = []
        part = self.effective_partition(slurm)
        if part is None:
            return out
        if slurm.gpu_type and part.gpu_type and slurm.gpu_type != part.gpu_type:
            out.append(
                f"GPU type {slurm.gpu_type!r} is not the type of partition {part.name!r} ({part.gpu_type!r})"
            )
        if part.gpus_per_node and slurm.gpus_per_node > part.gpus_per_node:
            out.append(
                f"{slurm.gpus_per_node} GPUs per node requested; {part.name!r} has {part.gpus_per_node}"
            )
        if part.nodes and slurm.nodes > part.nodes:
            out.append(f"{slurm.nodes} nodes requested; {part.name!r} has {part.nodes}")
        limit = part.max_time
        want = slurm.time or getattr(self.slurm.time_limits, job_type)
        if limit and slurm_seconds(want) > slurm_seconds(limit):
            out.append(f"time {want} exceeds the {part.name!r} limit {limit}")
        if part.mem_gb_per_node and slurm.mem_gb and slurm.mem_gb > part.mem_gb_per_node:
            out.append(f"{slurm.mem_gb} GB requested; {part.name!r} nodes have {part.mem_gb_per_node}")
        if part.cpus_per_node and slurm.cpus_per_task > part.cpus_per_node:
            out.append(
                f"{slurm.cpus_per_task} CPUs per task; {part.name!r} has {part.cpus_per_node} per node"
            )
        return out

    def gres_lines(self, gpus: int, gpu_type: str | None) -> list[str]:
        """The ``#SBATCH`` line that requests ``gpus`` GPUs per node, in this cluster's style."""
        if gpus <= 0:
            return []
        style = self.slurm.gres_style
        if style == "gpus_per_node_flag":
            return [f"#SBATCH --gpus-per-node={gpu_type + ':' if gpu_type else ''}{gpus}"]
        if style == "gpu_count" or not gpu_type:
            return [f"#SBATCH --gres=gpu:{gpus}"]
        return [f"#SBATCH --gres=gpu:{gpu_type}:{gpus}"]


def generic_profile() -> ClusterProfile:
    """The profile used when none is given: no site facts, the defaults of the pre-profile scripts."""
    return ClusterProfile()


def _describe(err: ValidationError, source: str) -> str:
    lines = [f"invalid cluster profile {source}:"]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "(top level)"
        msg = e["msg"].removeprefix("Value error, ")
        if e["type"] == "extra_forbidden":
            msg = "unknown field; check the spelling against cluster/profile.example.yaml"
        elif e["type"] in ("missing", "literal_error", "enum"):
            msg = f"{msg} ({e['type']})"
        lines.append(f"  - {loc}: {msg}")
    lines.append("Fix the fields above in the profile; cluster/profile.example.yaml documents every field.")
    return "\n".join(lines)


def parse_profile(data: object, source: str = "<dict>") -> ClusterProfile:
    """Validate a dict (the YAML content).

    Raises:
        ProfileError: naming every invalid field and how to fix it.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ProfileError(
            f"invalid cluster profile {source}: the file must be a YAML mapping, got {type(data).__name__}"
        )
    try:
        return ClusterProfile.model_validate(data)
    except ValidationError as e:
        raise ProfileError(_describe(e, source)) from e


def load_profile(path: str | Path) -> ClusterProfile:
    """Read and validate a profile file.

    Raises:
        ProfileError: file missing, not YAML, or invalid.
    """
    p = Path(path)
    try:
        text = p.read_text()
    except OSError as e:
        raise ProfileError(
            f"cannot read the cluster profile {p}: {e.strerror or e}. "
            "Copy cluster/profile.example.yaml to cluster/profile.local.yaml and edit it."
        ) from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ProfileError(f"{p} is not valid YAML: {e}") from e
    return parse_profile(data, str(p))


def find_profile(explicit: str | Path | None = None, *, cwd: Path | None = None) -> Path | None:
    """The profile file: ``--profile``, else ``$FTAX_CLUSTER_PROFILE``, else ``cluster/profile.local.yaml``"""
    if explicit:
        return Path(explicit)
    env = os.environ.get(PROFILE_ENV_VAR)
    if env:
        return Path(env)
    base = cwd or Path.cwd()
    for rel in DEFAULT_PROFILE_PATHS:
        if (base / rel).is_file():
            return base / rel
    return None


def load_profile_or_generic(explicit: str | Path | None = None) -> ClusterProfile:
    """Load the discovered profile, or the generic one when there is none (an explicit path must exist)."""
    path = find_profile(explicit)
    return load_profile(path) if path else generic_profile()


__all__ = [
    "ClusterProfile",
    "ContainerSpec",
    "ExpectedVersions",
    "JobType",
    "LaunchProfile",
    "PartitionSpec",
    "PathsProfile",
    "ProfileError",
    "SlurmProfile",
    "SoftwareProfile",
    "find_profile",
    "generic_profile",
    "load_profile",
    "load_profile_or_generic",
    "parse_profile",
    "slurm_seconds",
]
