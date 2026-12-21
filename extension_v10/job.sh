#!/bin/bash
#SBATCH --job-name=share-v10
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-63%4
#SBATCH --output=extension_v10/logs/v10-%A_%a.out
#SBATCH --error=extension_v10/logs/v10-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# 190 tasks, three per array element on one GPU
pids=()
for k in 0 1 2; do
  id=$((3 * SLURM_ARRAY_TASK_ID + k))
  [ "$id" -lt 190 ] || continue
  .venv/bin/python -u extension_v10/run.py --task "$id" &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
