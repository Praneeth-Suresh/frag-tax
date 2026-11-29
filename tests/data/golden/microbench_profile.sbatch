#!/usr/bin/env bash
#SBATCH --job-name=ftax-microbench
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --account=example-account
#SBATCH --partition=gpu

set -euo pipefail

mkdir -p slurm-logs /scratch/example/frag-tax-runs/results/microbench
module load cuda/12.4
module load python/3.11
# shellcheck source=/dev/null
source /scratch/example/frag-tax-venv/bin/activate
export HF_HOME=/scratch/example/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export FTAX_RUN_ID=microbench
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
OUT=/scratch/example/frag-tax-runs/results/microbench/${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
echo "results: $OUT"
echo "job ${SLURM_JOB_ID:-unknown} on node ${SLURMD_NODENAME:-unknown}; GPUs on node: ${SLURM_GPUS_ON_NODE:-unknown}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
env | grep '^SLURM_' | sort || true

echo '== micro-benchmarks =='
srun python -m frag_tax.microbench.gpu_runner --predictions /home/example/frag-tax/predictions --out "$OUT/microbench-result.json"
