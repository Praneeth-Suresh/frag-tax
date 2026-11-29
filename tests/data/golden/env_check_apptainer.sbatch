#!/usr/bin/env bash
#SBATCH --job-name=ftax-envcheck
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --account=example-account
#SBATCH --partition=gpu

set -euo pipefail

mkdir -p slurm-logs /scratch/example/frag-tax-runs/results/env-check
export HF_HOME=/scratch/example/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export FTAX_RUN_ID=env-check
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
OUT=/scratch/example/frag-tax-runs/results/env-check/${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
echo "results: $OUT"
echo "job ${SLURM_JOB_ID:-unknown} on node ${SLURMD_NODENAME:-unknown}; GPUs on node: ${SLURM_GPUS_ON_NODE:-unknown}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
env | grep '^SLURM_' | sort || true

echo '== nvidia-smi =='
srun apptainer exec --nv --bind /scratch/example:/scratch/example /scratch/example/frag-tax.sif nvidia-smi || echo "nvidia-smi failed (exit $?)"
echo '== check-env =='
srun apptainer exec --nv --bind /scratch/example:/scratch/example /scratch/example/frag-tax.sif python -m frag_tax.cli.main check-env --json "$OUT/check-env.json" --continue-on-mismatch || echo "check-env failed (exit $?)"
echo '== environment test =='
srun apptainer exec --nv --bind /scratch/example:/scratch/example /scratch/example/frag-tax.sif python -m frag_tax.microbench.envtest --out-dir "$OUT"
