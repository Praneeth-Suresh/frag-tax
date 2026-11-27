"""Render ``sbatch`` scripts from the same config objects the workloads read.

Nothing here is specific to one cluster: account, partition, QOS, GPU type, modules and virtualenv
all come from :class:`~frag_tax.config.common.SlurmSettings`. User-controlled strings are either
validated by the config schema or passed through :func:`shlex.quote`.
"""

from __future__ import annotations

import shlex
from typing import Literal

from frag_tax.config.workloads import FSDPConfig, HFTrainConfig, InferenceConfig, LoraSwapConfig

AnyConfig = HFTrainConfig | FSDPConfig | InferenceConfig | LoraSwapConfig
JobKind = Literal["single_gpu", "multi_gpu", "multi_node"]


def job_kind(cfg: AnyConfig) -> JobKind:
    """Pick the launch style: multi-node, multi-GPU on one node, or a plain single-GPU job."""
    s = cfg.slurm
    if s.nodes > 1:
        return "multi_node"
    if s.gpus_per_node > 1 or cfg.workload == "fsdp":
        return "multi_gpu"
    return "single_gpu"


def _header(cfg: AnyConfig) -> list[str]:
    s = cfg.slurm
    gres = f"gpu:{s.gpu_type}:{s.gpus_per_node}" if s.gpu_type else f"gpu:{s.gpus_per_node}"
    lines = [
        f"#SBATCH --job-name={s.job_name}",
        f"#SBATCH --nodes={s.nodes}",
        "#SBATCH --ntasks-per-node=1",
        f"#SBATCH --cpus-per-task={s.cpus_per_task}",
        f"#SBATCH --time={s.time}",
        f"#SBATCH --output={s.log_dir}/%x-%j.out",
        f"#SBATCH --error={s.log_dir}/%x-%j.err",
    ]
    if s.gpus_per_node:
        lines.append(f"#SBATCH --gres={gres}")
    for flag, val in (("account", s.account), ("partition", s.partition), ("qos", s.qos),
                      ("constraint", s.constraint)):
        if val:
            lines.append(f"#SBATCH --{flag}={val}")
    if s.mem_gb:
        lines.append(f"#SBATCH --mem={s.mem_gb}G")
    lines += s.extra_sbatch
    return lines


def render_sbatch(cfg: AnyConfig, config_path: str, run_id: str = "manual") -> str:
    """Return the text of an ``sbatch`` script that runs ``cfg``.

    Args:
        cfg: Validated workload config.
        config_path: Path of the YAML the job will read (written by ``ftax submit``).
        run_id: Label stored in ``FTAX_RUN_ID`` and the log.
    """
    s = cfg.slurm
    kind = job_kind(cfg)
    cfg_q = shlex.quote(config_path)
    out: list[str] = ["#!/usr/bin/env bash", *_header(cfg), "", "set -euo pipefail", ""]
    out.append(f"mkdir -p {shlex.quote(s.log_dir)} {shlex.quote(str(cfg.run.out_dir))}")
    for m in s.modules:
        out.append(f"module load {shlex.quote(m)}")
    if s.venv:
        out.append("# shellcheck source=/dev/null")
        out.append(f"source {shlex.quote(s.venv)}/bin/activate")
    out.extend(s.setup_commands)
    out += [
        f"export FTAX_RUN_ID={shlex.quote(run_id)}",
        "export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}",
        "export PYTHONUNBUFFERED=1",
    ]
    if cfg.alloc.conf:
        out.append(f"export PYTORCH_CUDA_ALLOC_CONF={shlex.quote(cfg.alloc.conf)}")
    out.append("")
    module = "frag_tax.workloads.run"
    if kind == "single_gpu":
        out.append(f"srun python -m {module} --config {cfg_q}")
    elif kind == "multi_gpu":
        out.append(
            f"torchrun --standalone --nproc_per_node={s.gpus_per_node} -m {module} --config {cfg_q}"
        )
    else:
        out += [
            'HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)',
            f"export RDZV_ENDPOINT=${{HEAD_NODE}}:{s.rdzv_port}",
            'srun torchrun --nnodes="$SLURM_NNODES" '
            f"--nproc_per_node={s.gpus_per_node} --rdzv_backend=c10d "
            f'--rdzv_id="$SLURM_JOB_ID" --rdzv_endpoint="$RDZV_ENDPOINT" -m {module} --config {cfg_q}',
        ]
    return "\n".join(out) + "\n"
