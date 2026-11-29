#!/usr/bin/env bash
#SBATCH --job-name=ftax-fsdp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:a100:4
#SBATCH --account=example-account
#SBATCH --partition=gpu

set -euo pipefail

mkdir -p slurm-logs results/fsdp
module load cuda/12.4
module load python/3.11
# shellcheck source=/dev/null
source /scratch/example/frag-tax-venv/bin/activate
export HF_HOME=/scratch/example/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export FTAX_RUN_ID=run-1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1

torchrun --standalone --nproc_per_node=4 -m frag_tax.workloads.run --config results/fsdp/config.yaml
