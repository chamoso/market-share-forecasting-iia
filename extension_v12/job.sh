#!/bin/bash
#SBATCH --job-name=share-v12
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%4
#SBATCH --output=extension_v12/logs/v12-%A_%a.out
#SBATCH --error=extension_v12/logs/v12-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# 10 tasks, three per array element on one GPU
pids=()
for k in 0 1 2; do
  id=$((3 * SLURM_ARRAY_TASK_ID + k))
  [ "$id" -lt 10 ] || continue
  .venv/bin/python -u extension_v12/run.py --task "$id" &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
