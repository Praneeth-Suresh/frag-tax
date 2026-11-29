"""Render ``sbatch`` scripts from the workload config and the cluster profile.

Nothing here is specific to one cluster. Account, partition, QOS, GPU type and request style,
modules, virtualenv or container, cache and trace paths, the launcher, the rendezvous and the
network interface all come from the :class:`~frag_tax.cluster.profile.ClusterProfile`. The per-job
:class:`~frag_tax.config.common.SlurmSettings` may override a value for one job. Without a profile
the generic one is used, which reproduces the scripts written before profiles existed.

User-controlled strings are validated by the config and profile schemas or passed through
:func:`shlex.quote`.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Literal

from frag_tax.cluster.profile import ClusterProfile, JobType, ProfileError, generic_profile
from frag_tax.config.common import SlurmSettings
from frag_tax.config.workloads import FSDPConfig, HFTrainConfig, InferenceConfig, LoraSwapConfig

AnyConfig = HFTrainConfig | FSDPConfig | InferenceConfig | LoraSwapConfig
JobKind = Literal["single_gpu", "multi_gpu", "multi_node"]
FALLBACK_TIME = "01:00:00"


def job_kind(cfg: AnyConfig) -> JobKind:
    """Pick the launch style: multi-node, multi-GPU on one node, or a plain single-GPU job."""
    s = cfg.slurm
    if s.nodes > 1:
        return "multi_node"
    if s.gpus_per_node > 1 or cfg.workload == "fsdp":
        return "multi_gpu"
    return "single_gpu"


def kind_of(slurm: SlurmSettings, force_multi_gpu: bool = False) -> JobKind:
    """Launch style from a Slurm block alone (workloads that always use several processes force it)."""
    if slurm.nodes > 1:
        return "multi_node"
    return "multi_gpu" if slurm.gpus_per_node > 1 or force_multi_gpu else "single_gpu"


def resolved_log_dir(slurm: SlurmSettings, profile: ClusterProfile) -> str:
    """Where Slurm writes ``--output``/``--error``: the job's own setting, else the profile's."""
    return slurm.log_dir or profile.paths.log_dir


@dataclass(frozen=True)
class Step:
    """One titled command of a multi-step job (``python ...`` or ``nvidia-smi``), launched like the body.

    ``tolerate`` lets the job go on when the step fails (diagnostics such as ``nvidia-smi``); the last
    step decides the job's exit status.
    """

    title: str
    command: str  #: already quoted
    tolerate: bool = False


@dataclass
class JobSpec:
    """One job to render: its Slurm block, what to run and what to create and export first."""

    slurm: SlurmSettings
    job_type: JobType
    run_id: str
    module_args: str  # everything after ``python`` (``-m pkg.mod --flag value``), already quoted
    kind: JobKind = "single_gpu"
    mkdirs: list[str] = field(default_factory=list)
    exports: dict[str, str] = field(default_factory=dict)  # name -> already quoted value
    alloc_conf: str = ""
    preamble: list[str] = field(default_factory=list)  #: raw bash lines run once before the steps
    steps: list[Step] = field(default_factory=list)  #: when given, these replace the single workload command


def _partition_name(slurm: SlurmSettings, profile: ClusterProfile) -> str | None:
    if slurm.partition:
        return slurm.partition
    part = profile.slurm.partition(None)
    return part.name if part else None


def _tasks_per_node(spec: JobSpec, profile: ClusterProfile) -> int:
    """One task per GPU for the ``srun`` launcher (each GPU is a Slurm task); else the profile's value."""
    multi = spec.kind != "single_gpu" and not spec.steps
    if multi and profile.launch.launcher == "srun":
        return max(spec.slurm.gpus_per_node, 1)
    return profile.slurm.ntasks_per_node


def _header(spec: JobSpec, profile: ClusterProfile) -> list[str]:
    s = spec.slurm
    part = profile.effective_partition(s)
    gpu_type = s.gpu_type or (part.gpu_type if part else None)
    time = s.time or getattr(profile.slurm.time_limits, spec.job_type) or FALLBACK_TIME
    log_dir = resolved_log_dir(s, profile)
    lines = [
        f"#SBATCH --job-name={s.job_name}",
        f"#SBATCH --nodes={s.nodes}",
        f"#SBATCH --ntasks-per-node={_tasks_per_node(spec, profile)}",
        f"#SBATCH --cpus-per-task={s.cpus_per_task}",
        f"#SBATCH --time={time}",
        f"#SBATCH --output={log_dir}/%x-%j.out",
        f"#SBATCH --error={log_dir}/%x-%j.err",
        *profile.gres_lines(s.gpus_per_node, gpu_type),
    ]
    for flag, val in (
        ("account", s.account or profile.slurm.account),
        ("partition", _partition_name(s, profile)),
        ("qos", s.qos or profile.slurm.qos),
        ("constraint", s.constraint or profile.slurm.constraint),
    ):
        if val:
            lines.append(f"#SBATCH --{flag}={val}")
    if s.mem_gb:
        lines.append(f"#SBATCH --mem={s.mem_gb}G")
    lines += profile.slurm.extra_sbatch
    lines += s.extra_sbatch
    return lines


def _software(spec: JobSpec, profile: ClusterProfile) -> list[str]:
    s, sw = spec.slurm, profile.software
    out: list[str] = []
    for m in s.modules or sw.modules:
        out.append(f"module load {shlex.quote(m)}")
    venv = s.venv or sw.venv_path
    if venv:
        out.append("# shellcheck source=/dev/null")
        out.append(f"source {shlex.quote(venv)}/bin/activate")
    out.extend(sw.setup_commands)
    out.extend(s.setup_commands)
    return out


def _environment(spec: JobSpec, profile: ClusterProfile) -> list[str]:
    paths, net = profile.paths, profile.launch.network
    env: list[str] = []
    if paths.cache_dir:
        env.append(f"export HF_HOME={shlex.quote(paths.cache_dir)}")
    if profile.offline_jobs():
        env += ["export HF_HUB_OFFLINE=1", "export TRANSFORMERS_OFFLINE=1", "export HF_DATASETS_OFFLINE=1"]
    if net.socket_ifname:
        env += [
            f"export NCCL_SOCKET_IFNAME={shlex.quote(net.socket_ifname)}",
            f"export GLOO_SOCKET_IFNAME={shlex.quote(net.socket_ifname)}",
        ]
    env += [f"export {k}={shlex.quote(v)}" for k, v in net.extra_env.items()]
    return env


def _container_prefix(profile: ClusterProfile) -> tuple[list[str], list[str]]:
    """``(srun flags, command prefix)`` that run the next command inside the container, if any."""
    c = profile.software.container
    if c is None:
        return [], []
    if c.runtime == "enroot":  # Pyxis: srun starts the container
        flags = [f"--container-image={c.image}"]
        if c.binds:
            flags.append(f"--container-mounts={','.join(c.binds)}")
        return [*flags, *c.extra_args], []
    cmd = ["apptainer", "exec", "--nv"]
    for b in c.binds:
        cmd += ["--bind", b]
    return [], [*cmd, *c.extra_args, c.image]


def _step_lines(spec: JobSpec, profile: ClusterProfile) -> list[str]:
    """Titled steps, each one task on the allocation, inside the container if the profile has one."""
    srun_flags, prefix = _container_prefix(profile)
    base = " ".join(["srun", *profile.slurm.srun_extra_args, *srun_flags, *prefix])
    out: list[str] = []
    for st in spec.steps:
        out.append(f"echo {shlex.quote(f'== {st.title} ==')}")
        tail = f' || echo "{st.title} failed (exit $?)"' if st.tolerate else ""
        out.append(f"{base} {st.command}{tail}")
    return out


def _launch(spec: JobSpec, profile: ClusterProfile) -> list[str]:
    if spec.steps:
        return _step_lines(spec, profile)
    s = spec.slurm
    srun_flags, prefix = _container_prefix(profile)
    srun_base = " ".join(["srun", *profile.slurm.srun_extra_args, *srun_flags])
    wrap = " ".join(prefix)
    wrapped = f"{wrap} " if wrap else ""
    ma = spec.module_args
    port = s.rdzv_port or profile.launch.rdzv_port
    gpus = max(s.gpus_per_node, 1)
    launcher = profile.launch.launcher
    if spec.kind == "single_gpu":
        return [f"{srun_base} {wrapped}python {ma}"]
    head = ["HEAD_NODE=$(" + profile.launch.head_node_cmd + ")"]
    if launcher == "srun":
        inner = (
            f"export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS; exec python {ma}"
        )
        return [
            *head,
            "export MASTER_ADDR=$HEAD_NODE",
            f"export MASTER_PORT={port}",
            "# shellcheck disable=SC2016  # the variables must expand inside each task, not here",
            f"{srun_base} --ntasks-per-node={gpus} {wrapped}bash -c {shlex.quote(inner)}",
        ]
    if spec.kind == "multi_gpu":
        cmd = f"{wrapped}torchrun --standalone --nproc_per_node={gpus} {ma}"
        if srun_flags:  # Pyxis needs srun to start the container even on one node
            return [f"{srun_base} --ntasks=1 {cmd}"]
        return [cmd]
    return [
        *head,
        f"export RDZV_ENDPOINT=${{HEAD_NODE}}:{port}",
        f'{srun_base} {wrapped}torchrun --nnodes="$SLURM_NNODES" '
        f"--nproc_per_node={gpus} --rdzv_backend=c10d "
        f'--rdzv_id="$SLURM_JOB_ID" --rdzv_endpoint="$RDZV_ENDPOINT" {ma}',
    ]


def render_job(spec: JobSpec, profile: ClusterProfile | None = None) -> str:
    """Return the text of an ``sbatch`` script for ``spec``.

    Raises:
        ProfileError: when the request does not fit the partition the profile describes.
    """
    prof = profile or generic_profile()
    problems = prof.check_request(spec.slurm, spec.job_type)
    if problems:
        raise ProfileError("the request does not fit the cluster profile: " + "; ".join(problems))
    out: list[str] = ["#!/usr/bin/env bash", *_header(spec, prof), "", "set -euo pipefail", ""]
    out.append(
        "mkdir -p " + " ".join(shlex.quote(d) for d in [resolved_log_dir(spec.slurm, prof), *spec.mkdirs])
    )
    out.extend(_software(spec, prof))
    out.extend(_environment(spec, prof))
    out.append(f"export FTAX_RUN_ID={shlex.quote(spec.run_id)}")
    out += ["export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}", "export PYTHONUNBUFFERED=1"]
    for k, v in spec.exports.items():
        out.append(f"export {k}={v}")
    if spec.alloc_conf:
        out.append(f"export PYTORCH_CUDA_ALLOC_CONF={shlex.quote(spec.alloc_conf)}")
    out.extend(spec.preamble)
    out.append("")
    out.extend(_launch(spec, prof))
    return "\n".join(out) + "\n"


def render_sbatch(
    cfg: AnyConfig, config_path: str, run_id: str = "manual", profile: ClusterProfile | None = None
) -> str:
    """Return the text of an ``sbatch`` script that runs the workload ``cfg``.

    Args:
        cfg: Validated workload config.
        config_path: Path of the YAML the job will read (written by ``ftax submit``).
        run_id: Label stored in ``FTAX_RUN_ID`` and the log.
        profile: The cluster profile; ``None`` renders the generic script.
    """
    spec = JobSpec(
        slurm=cfg.slurm,
        job_type="workload",
        run_id=run_id,
        module_args=f"-m frag_tax.workloads.run --config {shlex.quote(config_path)}",
        kind=job_kind(cfg),
        mkdirs=[str(cfg.run.out_dir)],
        alloc_conf=cfg.alloc.conf,
    )
    return render_job(spec, profile)
