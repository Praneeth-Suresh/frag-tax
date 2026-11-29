#!/usr/bin/env bash
#SBATCH --job-name=ftax-hf
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --account=example-account
#SBATCH --partition=gpu

set -euo pipefail

mkdir -p slurm-logs results/hf_train
export HF_HOME=/scratch/example/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export FTAX_RUN_ID=run-1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1

srun apptainer exec --nv --bind /scratch/example:/scratch/example /scratch/example/frag-tax.sif python -m frag_tax.workloads.run --config results/hf_train/config.yaml
