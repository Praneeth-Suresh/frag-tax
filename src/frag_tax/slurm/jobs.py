"""Jobs that are not workloads: the one-minute environment test and the micro-benchmark suite.

Both are single-GPU jobs built from the cluster profile like every other script (account, partition,
GPU request style, modules or container, default time per job type). The scripts only call
``python -m frag_tax...``; all logic lives in :mod:`frag_tax.microbench.envtest` and
:mod:`frag_tax.microbench.gpu_runner`.
"""

from __future__ import annotations

import shlex

from frag_tax.cluster.profile import ClusterProfile, JobType, generic_profile
from frag_tax.config.common import SlurmSettings
from frag_tax.slurm.render import JobSpec, Step, render_job

ENV_CHECK_NAME = "ftax-envcheck"
MICROBENCH_NAME = "ftax-microbench"
CLI = "python -m frag_tax.cli.main"
"""The command line is run as a module, so the job needs no console script on the PATH."""


def single_gpu(name: str, overrides: SlurmSettings | None = None) -> SlurmSettings:
    """A one-node, one-GPU request; ``overrides`` (from ``--set slurm.KEY=VALUE``) win field by field."""
    base = SlurmSettings(job_name=name, nodes=1, gpus_per_node=1, cpus_per_task=4)
    if overrides is None:
        return base
    given = overrides.model_dump(exclude_unset=True)
    return SlurmSettings(**{**base.model_dump(), **given})


def output_root(profile: ClusterProfile, kind: str) -> str:
    """Where a job's results go: below ``paths.trace_dir`` when known, else below ``results/``."""
    return str(profile.rebase_output(f"results/{kind}"))


def _out_lines(root: str) -> list[str]:
    return [
        f"OUT={shlex.quote(root)}/${{SLURM_JOB_ID:-manual}}",
        'mkdir -p "$OUT"',
        'echo "results: $OUT"',
    ]


JOB_INFO = [
    'echo "job ${SLURM_JOB_ID:-unknown} on node ${SLURMD_NODENAME:-unknown}; '
    'GPUs on node: ${SLURM_GPUS_ON_NODE:-unknown}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"',
    "env | grep '^SLURM_' | sort || true",
]


def render_env_check(
    profile: ClusterProfile | None = None, slurm: SlurmSettings | None = None, run_id: str = "env-check"
) -> str:
    """The one-minute environment test as an ``sbatch`` script.

    It prints the Slurm environment and ``nvidia-smi``, runs ``check-env`` into ``$OUT/check-env.json``
    (never failing the job by itself), then runs :mod:`frag_tax.microbench.envtest`, whose exit status
    is the job's.
    """
    prof = profile or generic_profile()
    spec = JobSpec(
        slurm=single_gpu(ENV_CHECK_NAME, slurm),
        job_type="env_check",
        run_id=run_id,
        module_args="",
        mkdirs=[output_root(prof, "env-check")],
        preamble=[*_out_lines(output_root(prof, "env-check")), *JOB_INFO],
        steps=[
            Step("nvidia-smi", "nvidia-smi", tolerate=True),
            Step(
                "check-env",
                f'{CLI} check-env --json "$OUT/check-env.json" --continue-on-mismatch',
                tolerate=True,
            ),
            Step("environment test", 'python -m frag_tax.microbench.envtest --out-dir "$OUT"'),
        ],
    )
    return render_job(spec, prof)


def render_microbench(
    profile: ClusterProfile | None = None, slurm: SlurmSettings | None = None, run_id: str = "microbench"
) -> str:
    """The pre-registered micro-benchmark suite as an ``sbatch`` script (one GPU)."""
    prof = profile or generic_profile()
    predictions = f"{prof.paths.project_dir}/predictions" if prof.paths.project_dir else "predictions"
    spec = JobSpec(
        slurm=single_gpu(MICROBENCH_NAME, slurm),
        job_type="microbench",
        run_id=run_id,
        module_args="",
        mkdirs=[output_root(prof, "microbench")],
        preamble=[*_out_lines(output_root(prof, "microbench")), *JOB_INFO],
        steps=[
            Step(
                "micro-benchmarks",
                "python -m frag_tax.microbench.gpu_runner "
                f'--predictions {shlex.quote(predictions)} --out "$OUT/microbench-result.json"',
            )
        ],
    )
    return render_job(spec, prof)


JOB_RENDERERS = {"env-check": render_env_check, "microbench": render_microbench}
JOB_TYPES_OF: dict[str, JobType] = {"env-check": "env_check", "microbench": "microbench"}
