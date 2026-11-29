"""Settings shared by every workload and by the Slurm renderer."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from frag_tax.capture.recorder import CaptureConfig


class Strict(BaseModel):
    """Base model: unknown keys are errors (typos in YAML must not pass silently)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


_PATH_FORBIDDEN = re.compile(r"[\"'`\x00-\x1f\x7f]")


def check_path_text(value: str, field: str) -> str:
    """Reject quote, backtick and control characters in a path-valued setting.

    A leading ``"`` makes a *relative* path whose first component is ``"``: ``"/tmp/x"`` once
    created a directory tree named ``"/tmp/x"`` inside the repository. The characters are never
    part of a legitimate path here, so fail with a clear message instead of creating it.
    """
    bad = _PATH_FORBIDDEN.search(value)
    if bad:
        raise ValueError(
            f"{field}={value!r} contains a quote or control character ({bad.group()!r}). "
            "Remove the quotes: pass --set run.out_dir=results/x (the shell already strips quotes)."
        )
    return value


class RunSettings(Strict):
    """Reproducibility and output settings."""

    seed: int = 1234
    deterministic: bool = True
    smoke: bool = Field(False, description="tiny random-init model on CPU, tracing mocked out")
    out_dir: Path = Path("results/run")
    steps: int = Field(20, ge=1)

    @field_validator("out_dir", mode="before")
    @classmethod
    def _out_dir(cls, v: object) -> object:
        check_path_text(str(v), "run.out_dir")
        return v


class AllocSettings(Strict):
    """Value for ``PYTORCH_CUDA_ALLOC_CONF`` (empty = PyTorch defaults)."""

    conf: str = ""


class SlurmSettings(Strict):
    """Cluster-independent Slurm request. Nothing here is specific to one site."""

    job_name: str = "ftax"
    account: str | None = None
    partition: str | None = None
    qos: str | None = None
    time: str | None = Field(
        None, description="--time; None = the cluster profile's default for the job type"
    )
    nodes: int = Field(1, ge=1)
    gpus_per_node: int = Field(1, ge=0)
    gpu_type: str | None = None
    cpus_per_task: int = Field(8, ge=1)
    mem_gb: int | None = None
    constraint: str | None = None
    log_dir: str | None = Field(None, description="None = paths.log_dir of the cluster profile")
    modules: list[str] = Field(default_factory=list)
    venv: str | None = Field(None, description="path of a virtualenv to activate")
    setup_commands: list[str] = Field(default_factory=list)
    extra_sbatch: list[str] = Field(default_factory=list, description="raw '#SBATCH ...' options")
    rdzv_port: int | None = Field(None, description="None = the cluster profile's rendezvous port")

    @field_validator("job_name", "account", "partition", "qos", "gpu_type", "constraint")
    @classmethod
    def _word(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"[A-Za-z0-9._,|&()-]+", v):
            raise ValueError(f"{v!r}: only letters, digits and . _ , | & ( ) - are allowed")
        return v

    @field_validator("log_dir", "venv")
    @classmethod
    def _paths(cls, v: str | None, info: ValidationInfo) -> str | None:
        return v if v is None else check_path_text(v, f"slurm.{info.field_name}")

    @field_validator("time")
    @classmethod
    def _time(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"(\d+-)?\d{1,3}(:\d{2}){0,2}", v):
            raise ValueError("time must look like MM, HH:MM:SS or D-HH:MM:SS")
        return v

    @field_validator("modules")
    @classmethod
    def _modules(cls, v: list[str]) -> list[str]:
        for m in v:
            if not re.fullmatch(r"[A-Za-z0-9._/+-]+", m):
                raise ValueError(f"bad module name {m!r}")
        return v

    @field_validator("extra_sbatch")
    @classmethod
    def _sbatch(cls, v: list[str]) -> list[str]:
        for line in v:
            if not re.fullmatch(r"#SBATCH --?[A-Za-z0-9-]+([= ][A-Za-z0-9._:,/@+-]+)?", line):
                raise ValueError(f"extra_sbatch entries must be '#SBATCH --opt[=value]': {line!r}")
        return v


class WorkloadBase(Strict):
    """Fields every workload config has."""

    run: RunSettings = Field(default_factory=RunSettings)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    alloc: AllocSettings = Field(default_factory=AllocSettings)
    slurm: SlurmSettings = Field(default_factory=SlurmSettings)
