#!/usr/bin/env bash
#SBATCH --job-name=ftax-inf
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:1

set -euo pipefail

mkdir -p slurm-logs results/inference
export FTAX_RUN_ID=run-1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1

srun python -m frag_tax.workloads.run --config results/inference/config.yaml
