#!/usr/bin/env bash
#SBATCH --job-name=ftax-hf
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --account=proj-123
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --constraint=ib
#SBATCH --mem=128G
#SBATCH --exclusive

set -euo pipefail

mkdir -p slurm-logs results/hf_train
module load cuda/12.4
module load python/3.11
# shellcheck source=/dev/null
source /opt/venvs/ftax/bin/activate
export HF_HOME=/scratch/hf
export FTAX_RUN_ID=run-1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun python -m frag_tax.workloads.run --config results/hf_train/config.yaml
