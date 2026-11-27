"""Settings shared by every workload and by the Slurm renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from frag_tax.capture.recorder import CaptureConfig


class Strict(BaseModel):
    """Base model: unknown keys are errors (typos in YAML must not pass silently)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RunSettings(Strict):
    """Reproducibility and output settings."""

    seed: int = 1234
    deterministic: bool = True
    smoke: bool = Field(False, description="tiny random-init model on CPU, tracing mocked out")
    out_dir: Path = Path("results/run")
    steps: int = Field(20, ge=1)


class AllocSettings(Strict):
    """Value for ``PYTORCH_CUDA_ALLOC_CONF`` (empty = PyTorch defaults)."""

    conf: str = ""


class SlurmSettings(Strict):
    """Cluster-independent Slurm request. Nothing here is specific to one site."""

    job_name: str = "ftax"
    account: str | None = None
    partition: str | None = None
    qos: str | None = None
    time: str = "01:00:00"
    nodes: int = Field(1, ge=1)
    gpus_per_node: int = Field(1, ge=0)
    gpu_type: str | None = None
    cpus_per_task: int = Field(8, ge=1)
    mem_gb: int | None = None
    constraint: str | None = None
    log_dir: str = "slurm-logs"
    modules: list[str] = Field(default_factory=list)
    venv: str | None = Field(None, description="path of a virtualenv to activate")
    setup_commands: list[str] = Field(default_factory=list)
    extra_sbatch: list[str] = Field(default_factory=list, description="raw '#SBATCH ...' options")
    rdzv_port: int = 29500


class WorkloadBase(Strict):
    """Fields every workload config has."""

    run: RunSettings = Field(default_factory=RunSettings)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    alloc: AllocSettings = Field(default_factory=AllocSettings)
    slurm: SlurmSettings = Field(default_factory=SlurmSettings)


JsonDict = dict[str, Any]
SmokeKind = Literal["tiny_llama"]
