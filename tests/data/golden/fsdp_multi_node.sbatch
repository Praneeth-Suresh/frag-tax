#!/usr/bin/env bash
#SBATCH --job-name=ftax-fsdp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:a100:8
#SBATCH --account=proj-123
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --constraint=ib
#SBATCH --mem=128G
#SBATCH --exclusive

set -euo pipefail

mkdir -p slurm-logs results/fsdp
module load cuda/12.4
module load python/3.11
# shellcheck source=/dev/null
source /opt/venvs/ftax/bin/activate
export HF_HOME=/scratch/hf
export FTAX_RUN_ID=run-1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1

HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export RDZV_ENDPOINT=${HEAD_NODE}:29555
srun torchrun --nnodes="$SLURM_NNODES" --nproc_per_node=8 --rdzv_backend=c10d --rdzv_id="$SLURM_JOB_ID" --rdzv_endpoint="$RDZV_ENDPOINT" -m frag_tax.workloads.run --config results/fsdp/config.yaml
